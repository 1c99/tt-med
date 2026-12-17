"""tt-med ci-device: every port's device suite on the pinned tt-metal, as junit plus one summary.

A failing test is EXPECTED only when the port's manifest lists it with the card limitation that says so. A test that
records the gates it missed (junit property `failing`) is EXPECTED only when its entry lists every one of them. Any
other failure, any error (a listed test's included), crash, timeout or missing junit is UNEXPECTED and fails the run.
An expected failure that passed, or a listed gate that no longer misses, is reported (the card may be stale) but does
not fail the run.
"""
from __future__ import annotations

import json
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tt_med.preflight import TESTED, Host, check_tt_metal
from tt_med.runner import TIMEOUT_RC, held, python_argv, run_logged, scrub, scrub_file
from tt_med.suite import Step, Suite

OUTCOMES = ("passed", "failed", "error", "skipped", "xfailed")


@dataclass(frozen=True)
class Case:
    classname: str
    name: str
    outcome: str
    message: str = ""
    failing: tuple[str, ...] | None = None

    @property
    def nodeid(self) -> str:
        return f"{self.classname}::{self.name}"


@dataclass
class StepResult:
    port: str
    step: str
    exit_code: int
    seconds: float
    junit: str | None
    counts: dict = field(default_factory=dict)
    expected: list = field(default_factory=list)
    unexpected: list = field(default_factory=list)
    expected_but_passed: list = field(default_factory=list)


def parse_junit(path: Path) -> list[Case]:
    cases = []
    for tc in ET.parse(path).getroot().iter("testcase"):
        outcome, message = "passed", ""
        for child in tc:
            if child.tag in ("failure", "error"):
                outcome, message = ("failed" if child.tag == "failure" else "error"), child.get("message") or ""
            elif child.tag == "skipped":
                outcome = "xfailed" if child.get("type") == "pytest.xfail" else "skipped"
                message = child.get("message") or ""
        prop = tc.find("properties/property[@name='failing']")
        failing = tuple(json.loads(prop.get("value") or "[]")) if prop is not None else None
        cases.append(Case(tc.get("classname") or "", tc.get("name") or "", outcome, message[:300], failing))
    return cases


def classify(suite: Suite, step: Step, exit_code: int, cases: list[Case] | None) -> StepResult:
    r = StepResult(suite.port, step.name, exit_code, 0.0, None)
    if cases is None:
        r.unexpected.append(f"{step.name}: no junit written (exit {exit_code})")
        return r
    r.counts = {o: sum(c.outcome == o for c in cases) for o in OUTCOMES}
    rules = [x for x in suite.expected if x.step == step.name]
    for c in cases:
        hit = next((x for x in rules if x.matches(step.name, c.classname, c.name)), None)
        if c.outcome in ("failed", "error"):
            if hit and c.outcome == "failed":  # an error (setup, teardown) is not the failure the card describes
                why = _unlisted(hit.failing, c.failing)
                if why:
                    r.unexpected.append(f"{c.nodeid}: failed: {why}")
                    continue
                r.expected.append({"test": c.nodeid, "card": hit.card, **({"failing": list(c.failing)} if hit.failing else {})})
                r.expected_but_passed += [f"{c.nodeid} {g}" for g in hit.failing if g not in c.failing]
            else:
                r.unexpected.append(f"{c.nodeid}: {c.outcome}: {c.message}")
        elif hit and c.outcome == "passed":
            r.expected_but_passed.append(c.nodeid)
    if exit_code == TIMEOUT_RC:
        r.unexpected.append(f"{step.name}: timed out after {step.timeout_min} min")
    elif exit_code not in (0, 1):
        r.unexpected.append(f"{step.name}: pytest exit {exit_code} (5: no tests collected; 2-4: interrupted or "
                            "internal error)")
    elif exit_code == 1 and not (r.expected or r.unexpected):
        r.unexpected.append(f"{step.name}: pytest exit 1 with no failing test in the junit")
    if not cases:
        r.unexpected.append(f"{step.name}: no test ran")
    return r


def _unlisted(listed: tuple[str, ...], missed: tuple[str, ...] | None) -> str | None:
    """Why a listed test's failure is not the one its entry describes, or None when it is."""
    if missed is None:
        return "the entry lists failing gates but the test recorded none (junit property 'failing')" if listed else None
    if not listed:
        return f"the test missed {len(missed)} gates and its entry lists none: {', '.join(missed)}"
    extra = [g for g in missed if g not in listed]
    return f"{len(extra)} gates missed that the entry does not list: {', '.join(extra)}" if extra else None


def tt_metal_check(host: Host | None = None) -> dict:
    """The pinned tt-metal is the one TT_METAL_HOME points at; anything else refuses the run."""
    res = check_tt_metal(host or Host())
    return {"pinned": TESTED["tt_metal_sha"], "level": res.level, "found": res.found, "fix": res.fix}


def run_ci(suites: list[Suite], out: Path, lock: str | None, host_label: str, run=run_logged,
           metal: dict | None = None, ram_lock: str | None = None) -> dict:
    metal = metal or tt_metal_check()
    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summary = {"schema": "tt-med-ci-device/1", "started": started, "host": host_label, "tt_metal": metal,
               "ports": {}, "verdict": "FAIL"}
    if metal["level"] != "PASS":
        summary["refused"] = f"tt-metal is not the pinned {metal['pinned'][:8]}: {metal['found']}"
        _write(out, summary, [])
        return summary
    results = []
    for suite in suites:
        for step in suite.steps:
            stem = f"{suite.port}.{step.name}"
            xml = out / "junit" / f"{stem}.xml"
            xml.parent.mkdir(parents=True, exist_ok=True)
            xml.unlink(missing_ok=True)
            step_out = out / "artifacts" / stem
            step_out.mkdir(parents=True, exist_ok=True)
            argv = python_argv(("python", "-m", "pytest", "-p", "no:cacheprovider", "-rA", f"--junitxml={xml}",
                                *(suite.expand(a, step_out) for a in step.pytest)))
            t0 = time.monotonic()
            with held(ram_lock if step.ram else None, lock):
                rc = run(argv, suite.environ(step.env, step_out), Path(suite.expand(step.cwd, step_out)),
                         step.timeout_min * 60, out / "logs" / f"{stem}.log")
            for f in (xml, out / "logs" / f"{stem}.log"):
                scrub_file(f, host_label)
            cases = parse_junit(xml) if xml.is_file() else None
            r = classify(suite, step, rc, cases)
            r.seconds = round(time.monotonic() - t0, 1)
            r.junit = f"junit/{xml.name}" if xml.is_file() else None
            results.append(r)
    for r in results:
        p = summary["ports"].setdefault(r.port, {"verdict": "PASS", "steps": []})
        p["steps"].append(asdict(r))
        if r.unexpected:
            p["verdict"] = "FAIL"
    summary["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summary["verdict"] = "PASS" if results and all(p["verdict"] == "PASS" for p in summary["ports"].values()) else "FAIL"
    _write(out, summary, results)
    return summary


def _merge_junit(out: Path, results: list[StepResult]) -> None:
    root = ET.Element("testsuites", name="tt-med ci-device")
    for r in results:
        if r.junit:
            for ts in ET.parse(out / r.junit).getroot().iter("testsuite"):
                ts.set("name", f"{r.port}.{r.step}")
                root.append(ts)
    ET.ElementTree(root).write(out / "junit.xml", encoding="utf-8", xml_declaration=True)


def markdown(summary: dict) -> str:
    lines = [f"# tt-med ci-device: {summary['verdict']}", "",
             f"Started {summary['started']} on {summary['host']}; tt-metal {summary['tt_metal']['found']}.", ""]
    if "refused" in summary:
        return "\n".join(lines + [f"Refused: {summary['refused']}", ""])
    lines += ["| port | step | exit | passed | failed | error | xfailed | skipped | expected | unexpected | s |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for port, p in summary["ports"].items():
        for s in p["steps"]:
            c = s["counts"]
            lines.append(f"| {port} | {s['step']} | {s['exit_code']} | {c.get('passed', 0)} | {c.get('failed', 0)} | "
                         f"{c.get('error', 0)} | {c.get('xfailed', 0)} | {c.get('skipped', 0)} | {len(s['expected'])} | "
                         f"{len(s['unexpected'])} | {s['seconds']} |")
    notes = [(port, s) for port, p in summary["ports"].items() for s in p["steps"]
             if s["unexpected"] or s["expected"] or s["expected_but_passed"]]
    for port, s in notes:
        lines += ["", f"## {port} {s['step']}"]
        lines += [f"- UNEXPECTED {u}" for u in s["unexpected"]]
        lines += [f"- EXPECTED {e['test']} (card: \"{e['card']}\")" for e in s["expected"]]
        lines += [f"- expected to fail but passed: {t}" for t in s["expected_but_passed"]]
    return "\n".join(lines) + "\n"


def _write(out: Path, summary: dict, results: list[StepResult]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(scrub(json.dumps(summary, indent=1) + "\n", summary["host"]))
    (out / "summary.md").write_text(scrub(markdown(summary), summary["host"]))
    if results:
        _merge_junit(out, results)


def plan(suites: list[Suite]) -> str:
    return "\n".join(f"{s.port}  {st.name}  ({st.timeout_min} min{', RAM lock' if st.ram else ''})  cwd={st.cwd}  "
                     f"pytest {' '.join(st.pytest)}" for s in suites for st in s.steps)
