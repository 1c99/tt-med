"""tt-med bench: the card's warm p50 speed rows per port, against a committed per-port baseline.

Each bench run is a port command (its manifest's argv, with the card's N) that writes a result file; the metrics are
read back from it. A metric is a REGRESSION when it is more than THRESHOLD slower than its baseline, and the run fails
when a metric has no baseline. Every run records the chip's AICLK (sampled from sysfs while it runs) and the host
load before and after. With --repeat 2 or more the runs are an A/A pair: the spread between repeats is the noise
floor, and a metric whose floor reaches THRESHOLD is NOISY (the gate cannot resolve it) and fails.
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import threading
import time
from pathlib import Path

from tt_med.ci_device import tt_metal_check
from tt_med.runner import held, python_argv, run_logged, scrub, scrub_file
from tt_med.suite import BASELINE_FILE, BASELINE_SCHEMA, BenchRun, Suite, load_baseline, read_doc, select

THRESHOLD = 0.15
LOAD_CEILING = 2.0
QUIET_WAIT_S = 240
AICLK_GLOB = "/sys/class/tenstorrent/tenstorrent!*/tt_aiclk"
SAMPLE_S = 0.25
FAILING = ("REGRESSION", "NO_BASELINE", "ERROR", "INCONCLUSIVE", "NOISY")


def _read_int(path: str) -> int | None:
    try:
        return int(Path(path).read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def aiclk_mhz() -> int | None:
    paths = sorted(glob.glob(AICLK_GLOB))
    return _read_int(paths[0]) if paths else None


def loadavg() -> list[float] | None:
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


class Telemetry:
    """AICLK samples every SAMPLE_S while a run executes, in a background thread."""

    def __init__(self, read=aiclk_mhz, period: float = SAMPLE_S):
        self.read, self.period, self.samples = read, period, []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            v = self.read()
            if v is not None:
                self.samples.append(v)
            self._stop.wait(self.period)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    def summary(self) -> dict:
        s = self.samples
        if not s:
            return {"n": 0, "min": None, "p50": None, "max": None, "at_max_fraction": None}
        top = max(s)
        return {"n": len(s), "min": min(s), "p50": statistics.median(s), "max": top,
                "at_max_fraction": round(sum(v == top for v in s) / len(s), 3)}


def wait_quiet(ceiling: float, max_wait_s: float, load=loadavg, sleep=time.sleep) -> list[float] | None:
    """Wait (up to max_wait_s) for the 1-minute load average to fall to `ceiling`; the load when it stops waiting."""
    deadline = time.monotonic() + max_wait_s
    cur = load()
    while cur is not None and cur[0] > ceiling and time.monotonic() < deadline:
        sleep(5)
        cur = load()
    return cur


def slowdown(value: float, base: float, better: str) -> float:
    """How many times slower than the baseline (above 1 is slower), whichever way the unit points."""
    return value / base if better == "lower" else base / value


def verdict(value: float | None, base: dict | None, better: str, spread: float | None, load_ok: bool) -> tuple:
    if value is None:
        return "ERROR", None
    if base is None:
        return "NO_BASELINE", None
    ratio = round(slowdown(value, base["value"], better), 4)
    if not load_ok:
        return "INCONCLUSIVE", ratio
    floor = (base.get("aa_noise") or {}).get("spread")
    if (spread is not None and spread >= THRESHOLD) or (floor is not None and floor >= THRESHOLD):
        return "NOISY", ratio
    return ("REGRESSION" if ratio > 1 + THRESHOLD else "PASS"), ratio


def _one_run(suite: Suite, b: BenchRun, out: Path, repeat: int, locks: tuple, host_label: str, run,
             ceiling: float, quiet_wait_s: float, telemetry, load, sleep) -> dict:
    reps = []
    with held(*locks):
        for i in range(repeat):
            res = out / "results" / f"{suite.port}.{b.name}.{i}.json"
            res.parent.mkdir(parents=True, exist_ok=True)
            res.unlink(missing_ok=True)
            before = wait_quiet(ceiling, quiet_wait_s, load, sleep)
            idle = telemetry().read()
            t0 = time.monotonic()
            with telemetry() as tel:
                rc = run(python_argv([suite.expand(a, res) for a in b.argv]), suite.environ(b.env, res), suite.repo,
                         b.timeout_min * 60, out / "logs" / f"{suite.port}.{b.name}.{i}.log")
            values = {}
            if rc == 0 and res.is_file():
                scrub_file(res, host_label)
                doc = read_doc(res)
                for m in b.metrics:
                    try:
                        values[m.name] = round(select(doc, m.path) * m.scale, 4)
                    except KeyError as e:
                        values[m.name] = None
                        values.setdefault("_errors", []).append(str(e))
            scrub_file(out / "logs" / f"{suite.port}.{b.name}.{i}.log", host_label)
            reps.append({"repeat": i, "exit_code": rc, "seconds": round(time.monotonic() - t0, 1),
                         "result": f"results/{res.name}" if res.is_file() else None, "values": values,
                         "load_before": before, "load_after": load(), "load_ok": before is None or before[0] <= ceiling,
                         "aiclk_idle_mhz": idle, "aiclk_mhz": tel.summary()})
    return {"run": b.name, "repeats": reps}


def run_bench(suites: list[Suite], out: Path, lock: str | None, host_label: str, repeat: int = 1, run=run_logged,
              metal: dict | None = None, ceiling: float = LOAD_CEILING, quiet_wait_s: float = QUIET_WAIT_S,
              telemetry=Telemetry, load=loadavg, sleep=time.sleep, ram_lock: str | None = None) -> dict:
    metal = metal or tt_metal_check()
    summary = {"schema": "tt-med-bench/1", "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "host": host_label, "tt_metal": metal, "threshold": THRESHOLD, "load_ceiling": ceiling,
               "repeat": repeat, "ports": {}, "verdict": "FAIL"}
    if metal["level"] != "PASS":
        summary["refused"] = f"tt-metal is not the pinned {metal['pinned'][:8]}: {metal['found']}"
        _write(out, summary)
        return summary
    for suite in suites:
        if not suite.bench:
            continue
        baseline = (load_baseline(suite.repo) or {}).get("metrics", {})
        port = {"verdict": "PASS", "runs": [], "metrics": []}
        for b in suite.bench:
            locks = (ram_lock if b.ram else None, lock)
            r = _one_run(suite, b, out, repeat, locks, host_label, run, ceiling, quiet_wait_s, telemetry, load, sleep)
            port["runs"].append(r)
            load_ok = all(x["load_ok"] for x in r["repeats"])
            for m in b.metrics:
                vals = [x["values"].get(m.name) for x in r["repeats"]]
                ok = [v for v in vals if v is not None]
                value = round(statistics.median(ok), 4) if len(ok) == len(vals) else None
                spread = (round((max(ok) - min(ok)) / value, 4) if value and len(ok) > 1 else None)
                base = baseline.get(b.key(m))
                v, ratio = verdict(value, base, m.better, spread, load_ok)
                port["metrics"].append({"key": b.key(m), "unit": m.unit, "better": m.better, "n": m.n,
                                        "values": vals, "value": value, "baseline": base and base["value"],
                                        "slowdown": ratio, "aa_spread": spread, "verdict": v})
                if v in FAILING:
                    port["verdict"] = "FAIL"
        summary["ports"][suite.port] = port
    summary["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    ports = summary["ports"].values()
    summary["verdict"] = "PASS" if ports and all(p["verdict"] == "PASS" for p in ports) else "FAIL"
    _write(out, summary)
    return summary


def markdown(summary: dict) -> str:
    lines = [f"# tt-med bench: {summary['verdict']}", "",
             f"Started {summary['started']} on {summary['host']}; tt-metal {summary['tt_metal']['found']}; "
             f"threshold {summary['threshold']:.0%} slower than baseline; repeats {summary['repeat']}.", ""]
    if "refused" in summary:
        return "\n".join(lines + [f"Refused: {summary['refused']}", ""])
    lines += ["| port | metric | value | baseline | slowdown | A/A spread | verdict |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for port, p in summary["ports"].items():
        for m in p["metrics"]:
            spread = "-" if m["aa_spread"] is None else f"{m['aa_spread']:.2%}"
            value = None if m["value"] is None else round(m["value"], 4)
            lines.append(f"| {port} | {m['key']} | {value} {m['unit']} | {m['baseline']} | {m['slowdown']} | "
                         f"{spread} | {m['verdict']} |")
    lines += ["", "| port | run | repeat | exit | s | load before | load after | AICLK idle | AICLK min / p50 / max MHz |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for port, p in summary["ports"].items():
        for r in p["runs"]:
            for x in r["repeats"]:
                a = x["aiclk_mhz"]
                lines.append(f"| {port} | {r['run']} | {x['repeat']} | {x['exit_code']} | {x['seconds']} | "
                             f"{x['load_before']} | {x['load_after']} | {x['aiclk_idle_mhz']} | "
                             f"{a['min']} / {a['p50']} / {a['max']} |")
    return "\n".join(lines) + "\n"


def _write(out: Path, summary: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(scrub(json.dumps(summary, indent=1) + "\n", summary["host"]))
    (out / "summary.md").write_text(scrub(markdown(summary), summary["host"]))


def seed_baselines(suites: list[Suite], host_label: str) -> list[Path]:
    """Write each port's baseline file from the committed evidence its manifest cites (no device needed). An A/A
    noise floor already recorded for a metric is kept."""
    written = []
    for suite in suites:
        if not suite.bench:
            continue
        old = (load_baseline(suite.repo) or {}).get("metrics", {})
        metrics = {}
        for b in suite.bench:
            for m in b.metrics:
                doc = read_doc(suite.repo / m.evidence)
                metrics[b.key(m)] = {"value": round(select(doc, m.path) * m.scale, 4), "unit": m.unit,
                                     "better": m.better, "n": m.n, "evidence": m.evidence, "path": m.path,
                                     "aiclk_mhz": None, "aa_noise": (old.get(b.key(m)) or {}).get("aa_noise")}
        path = suite.repo / BASELINE_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"schema": BASELINE_SCHEMA, "port": suite.port, "host": host_label,
                                    "threshold": THRESHOLD, "source": "committed p150a evidence; AICLK was not "
                                    "recorded in those runs", "metrics": metrics}, indent=1) + "\n")
        written.append(path)
    return written


def record_floor(suites: list[Suite], summary: dict) -> list[Path]:
    """Store an A/A run's per-metric spread in each baseline file as its noise floor."""
    if summary.get("repeat", 1) < 2:
        raise ValueError("a noise floor needs --repeat 2 or more")
    written = []
    for suite in suites:
        port = summary["ports"].get(suite.port)
        base = load_baseline(suite.repo)
        if not port or not base:
            continue
        for m in port["metrics"]:
            if m["key"] in base["metrics"] and m["aa_spread"] is not None:
                runs = {r["run"]: r for r in port["runs"]}
                reps = runs[m["key"].split("/")[0]]["repeats"]
                base["metrics"][m["key"]]["aa_noise"] = {
                    "spread": m["aa_spread"], "values": m["values"], "recorded": summary["started"][:10],
                    "aiclk_mhz_max": max((x["aiclk_mhz"]["max"] or 0) for x in reps) or None}
        path = suite.repo / BASELINE_FILE
        path.write_text(json.dumps(base, indent=1) + "\n")
        written.append(path)
    return written


def plan(suites: list[Suite]) -> str:
    lines = []
    for s in suites:
        base = (load_baseline(s.repo) or {}).get("metrics", {})
        for b in s.bench:
            lines.append(f"{s.port}  {b.name}{'  (RAM lock)' if b.ram else ''}  {' '.join(b.argv)}")
            lines += [f"    {b.key(m)}  N={m.n}  baseline={(base.get(b.key(m)) or {}).get('value', 'NONE')} {m.unit}"
                      for m in b.metrics]
    return "\n".join(lines)
