"""tt-med ci-device and tt-med bench against fake ports and a fake runner: no card, no pytest subprocess."""
import json
from pathlib import Path

import pytest
import yaml

from tt_med import bench, ci_device
from tt_med.cli import main
from tt_med.suite import BASELINE_FILE, SUITE_FILE, SuiteError, load_suite, read_doc, select, suites

PINNED = {"pinned": "18b718f8cc9c9f15ecec754e28489d1dc915dd81", "level": "PASS", "found": "18b718f8", "fix": None}
OTHER = {**PINNED, "level": "WARN", "found": "deadbeef (tested: 18b718f8)"}


def make_port(root: Path, name="demo-p150", expected=None, bench_runs=None, evidence=None) -> Path:
    repo = root / name
    (repo / "packaging/ci").mkdir(parents=True)
    doc = {"schema": "tt-med-ci/1", "port": name, "env": {"DEMO_DATA": "{data}"},
           "device_suite": [{"step": "e2e", "pytest": ["-m", "device", "tests"], "env": {"OUT": "{out}"}}],
           "expected_failures": expected or [], "bench": bench_runs or []}
    (repo / SUITE_FILE).write_text(yaml.safe_dump(doc))
    for rel, content in (evidence or {}).items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(content)
    return repo


def junit(cases) -> str:
    body = ""
    for cls, name, outcome, *failing in cases:
        inner = {"failed": '<failure message="boom"/>', "error": '<error message="setup"/>',
                 "xfailed": '<skipped type="pytest.xfail" message="target"/>',
                 "skipped": '<skipped type="pytest.skip" message="no data"/>'}.get(outcome, "")
        if failing:
            value = json.dumps(failing[0]).replace('"', "&quot;")
            inner = f'<properties><property name="failing" value="{value}"/></properties>' + inner
        body += f'<testcase classname="{cls}" name="{name}">{inner}</testcase>'
    return f'<?xml version="1.0"?><testsuites><testsuite name="pytest" hostname="h">{body}</testsuite></testsuites>'


def fake_pytest(cases, rc):
    calls = []

    def run(argv, env, cwd, timeout_s, log):
        calls.append({"argv": argv, "env": env, "cwd": cwd})
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("ran\n")
        xml = next(a.split("=", 1)[1] for a in argv if a.startswith("--junitxml="))
        if cases is not None:
            Path(xml).parent.mkdir(parents=True, exist_ok=True)
            Path(xml).write_text(junit(cases))
        return rc
    return run, calls


CARD_QUOTE = "fast misses the frozen gate on 2 of 100 slices"
EXPECTED = [{"step": "e2e", "test": "test_e2e_device::test_split[fast-*]", "card": CARD_QUOTE}]


def test_expected_failure_passes_the_run(tmp_path):
    suite = load_suite(make_port(tmp_path, expected=EXPECTED))
    run, calls = fake_pytest([("code.pkg.tests.test_e2e_device", "test_split[fast-gate]", "failed"),
                              ("code.pkg.tests.test_e2e_device", "test_split[accurate-gate]", "passed"),
                              ("code.pkg.tests.test_e2e_device", "test_gap", "xfailed")], 1)
    s = ci_device.run_ci([suite], tmp_path / "out", None, "host", run=run, metal=PINNED)
    step = s["ports"]["demo-p150"]["steps"][0]
    assert s["verdict"] == "PASS"
    assert step["expected"] == [{"test": "code.pkg.tests.test_e2e_device::test_split[fast-gate]", "card": CARD_QUOTE}]
    assert step["counts"] == {"passed": 1, "failed": 1, "error": 0, "skipped": 0, "xfailed": 1}
    assert calls[0]["env"]["DEMO_DATA"].endswith("/demo-p150") and calls[0]["env"]["OUT"].endswith("demo-p150.e2e")
    assert "-p" in calls[0]["argv"] and "no:cacheprovider" in calls[0]["argv"]
    assert (tmp_path / "out/junit.xml").is_file() and "PASS" in (tmp_path / "out/summary.md").read_text()


@pytest.mark.parametrize("cases,rc,why", [
    ([("code.pkg.tests.test_e2e_device", "test_split[accurate-gate]", "failed")], 1, "failed"),
    ([("code.pkg.tests.test_pcc_device", "test_split[fast-gate]", "failed")], 1, "failed"),
    ([("code.pkg.tests.test_e2e_device", "test_split[fast-gate]", "error")], 1, "error"),
    ([], 5, "exit 5"),
    (None, 3, "no junit"),
    ([("code.pkg.tests.test_e2e_device", "test_ok", "passed")], 124, "timed out"),
    ([("code.pkg.tests.test_e2e_device", "test_ok", "passed")], 1, "no failing test"),
])
def test_anything_not_listed_fails_the_run(tmp_path, cases, rc, why):
    suite = load_suite(make_port(tmp_path, expected=EXPECTED))
    run, _ = fake_pytest(cases, rc)
    s = ci_device.run_ci([suite], tmp_path / "out", None, "host", run=run, metal=PINNED)
    assert s["verdict"] == "FAIL"
    assert any(why in u for u in s["ports"]["demo-p150"]["steps"][0]["unexpected"])


def test_expected_failure_that_passes_is_reported_not_failed(tmp_path):
    suite = load_suite(make_port(tmp_path, expected=EXPECTED))
    run, _ = fake_pytest([("code.pkg.tests.test_e2e_device", "test_split[fast-gate]", "passed")], 0)
    s = ci_device.run_ci([suite], tmp_path / "out", None, "host", run=run, metal=PINNED)
    assert s["verdict"] == "PASS"
    assert s["ports"]["demo-p150"]["steps"][0]["expected_but_passed"] == [
        "code.pkg.tests.test_e2e_device::test_split[fast-gate]"]


GATES_TEST = ("code.pkg.tests.test_e2e_device", "test_e2e_gates")
LISTED = [{"step": "e2e", "test": "test_e2e_device::test_e2e_gates", "card": CARD_QUOTE, "failing": ["g.a", "g.b"]}]


def _gates_run(tmp_path, expected, failing):
    suite = load_suite(make_port(tmp_path, expected=expected))
    run, _ = fake_pytest([(*GATES_TEST, "failed", *([failing] if failing is not None else []))], 1)
    s = ci_device.run_ci([suite], tmp_path / "out", None, "host", run=run, metal=PINNED)
    return s["verdict"], s["ports"]["demo-p150"]["steps"][0]


def test_listed_gate_misses_are_expected_and_a_recovered_gate_is_reported(tmp_path):
    verdict, step = _gates_run(tmp_path, LISTED, ["g.a"])
    assert verdict == "PASS"
    assert step["expected"] == [{"test": "code.pkg.tests.test_e2e_device::test_e2e_gates", "card": CARD_QUOTE,
                                 "failing": ["g.a"]}]
    assert step["expected_but_passed"] == ["code.pkg.tests.test_e2e_device::test_e2e_gates g.b"]


@pytest.mark.parametrize("expected,failing,why", [
    (LISTED, ["g.a", "g.b", "g.c"], "1 gates missed that the entry does not list: g.c"),
    (LISTED, None, "recorded none"),
    ([{k: v for k, v in LISTED[0].items() if k != "failing"}], ["g.a"], "its entry lists none: g.a"),
])
def test_a_gate_miss_the_entry_does_not_list_fails_the_run(tmp_path, expected, failing, why):
    verdict, step = _gates_run(tmp_path, expected, failing)
    assert verdict == "FAIL" and step["expected"] == []
    assert any(why in u for u in step["unexpected"]), step["unexpected"]


def test_other_tt_metal_refuses_before_running(tmp_path):
    suite = load_suite(make_port(tmp_path))
    run, calls = fake_pytest([], 0)
    s = ci_device.run_ci([suite], tmp_path / "out", None, "host", run=run, metal=OTHER)
    assert s["verdict"] == "FAIL" and "refused" in s and not calls


def test_outputs_carry_no_home_or_hostname(tmp_path, monkeypatch):
    monkeypatch.setattr("socket.gethostname", lambda: "secret-box")
    suite = load_suite(make_port(tmp_path))
    home = str(Path.home())

    def run(argv, env, cwd, timeout_s, log):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"{home}/x on secret-box\n")
        xml = next(a.split("=", 1)[1] for a in argv if a.startswith("--junitxml="))
        Path(xml).write_text(junit([("m.test_e2e_device", "test_ok", "failed")]).replace('"h"', '"secret-box"')
                             .replace('message="boom"', f'message="at {home}/tt-metal/x.cpp on secret-box"'))
        return 1
    ci_device.run_ci([suite], tmp_path / "out", None, "wavefive", run=run, metal=PINNED)
    for f in (tmp_path / "out").rglob("*"):
        if f.is_file():
            text = f.read_text()
            assert "secret-box" not in text and home not in text, f


def test_manifest_errors(tmp_path):
    repo = make_port(tmp_path, expected=[{"step": "nope", "test": "m::t", "card": "x"}])
    with pytest.raises(SuiteError, match="unknown step"):
        load_suite(repo)
    with pytest.raises(SuiteError, match="no packaging/ci/suite.yaml"):
        suites(tmp_path, ["missing-p150"])


ROWS = [{"key": "device_trace", "batch": 64, "p50_ms": 600.0, "tiles_per_s": 100.0},
        {"key": "device_trace", "batch": 1, "p50_ms": 20.0, "tiles_per_s": 50.0}]


def test_select_paths(tmp_path):
    doc = {"rows": ROWS, "decode": {"p50": 0.0231}}
    assert select(doc, ["rows", {"key": "device_trace", "batch": 64}, "tiles_per_s"]) == 100.0
    assert select(doc, ["decode", "p50"]) == 0.0231
    assert select([{"row": "a, b (c.d)", "ms": {"p50": 1}}, {"row": "a, b (c.d)", "ms": {"p50": 2}}],
                  [{"row": "a, b (c.d)"}, "ms", "p50"]) == 2
    with pytest.raises(KeyError):
        select(doc, ["rows", {"key": "served"}, "p50_ms"])
    (tmp_path / "x.jsonl").write_text('{"a": 1}\n{"a": 2}\n')
    assert read_doc(tmp_path / "x.jsonl") == [{"a": 1}, {"a": 2}]


BENCH = [{"run": "fast", "argv": ["python", "bench.py", "--out", "{out}"], "metrics": [
    {"name": "b64_tiles_per_s", "path": ["rows", {"key": "device_trace", "batch": 64}, "tiles_per_s"], "unit": "tiles/s",
     "better": "higher", "n": 50, "evidence": "ev/speed.json"},
    {"name": "b1_p50", "path": ["rows", {"key": "device_trace", "batch": 1}, "p50_ms"], "unit": "ms", "better": "lower",
     "n": 50,
     "evidence": "ev/speed.json"}]}]


class FakeTel:
    def __init__(self):
        self.samples = [800, 1350, 1350]

    def read(self):
        return 800

    def __enter__(self):
        return self

    def __exit__(self, *e):
        pass

    def summary(self):
        return {"n": 3, "min": 800, "p50": 1350, "max": 1350, "at_max_fraction": 0.667}


def fake_bench(scales):
    it = iter(scales)

    def run(argv, env, cwd, timeout_s, log):
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("ok\n")
        k = next(it)
        out = Path(argv[argv.index("--out") + 1])
        out.write_text(json.dumps({"rows": [{**ROWS[0], "tiles_per_s": 100.0 / k}, {**ROWS[1], "p50_ms": 20.0 * k}]}))
        return 0
    return run


def bench_port(tmp_path, seed=True):
    repo = make_port(tmp_path, bench_runs=BENCH, evidence={"ev/speed.json": json.dumps({"rows": ROWS})})
    suite = load_suite(repo)
    if seed:
        bench.seed_baselines([suite], "wavefive")
    return suite


def run_b(tmp_path, suite, scales, repeat=1, load=lambda: [0.5, 0.5, 0.5]):
    return bench.run_bench([suite], tmp_path / "out", None, "host", repeat=repeat, run=fake_bench(scales),
                           metal=PINNED, telemetry=FakeTel, load=load, sleep=lambda s: None, quiet_wait_s=0)


def test_seeded_baseline_comes_from_the_evidence(tmp_path):
    suite = bench_port(tmp_path)
    base = json.loads((suite.repo / BASELINE_FILE).read_text())
    assert base["metrics"]["fast/b64_tiles_per_s"]["value"] == 100.0
    assert base["metrics"]["fast/b1_p50"] == {**base["metrics"]["fast/b1_p50"], "value": 20.0, "n": 50,
                                              "aiclk_mhz": None}


@pytest.mark.parametrize("scale,want", [(1.0, "PASS"), (1.14, "PASS"), (1.16, "REGRESSION"), (0.5, "PASS")])
def test_threshold_is_15_percent_slower_either_way_the_unit_points(tmp_path, scale, want):
    s = run_b(tmp_path, bench_port(tmp_path), [scale])
    assert {m["verdict"] for m in s["ports"]["demo-p150"]["metrics"]} == {want}
    assert s["verdict"] == ("PASS" if want == "PASS" else "FAIL")


def test_no_baseline_fails(tmp_path):
    s = run_b(tmp_path, bench_port(tmp_path, seed=False), [1.0])
    assert {m["verdict"] for m in s["ports"]["demo-p150"]["metrics"]} == {"NO_BASELINE"} and s["verdict"] == "FAIL"


def test_busy_host_is_inconclusive_and_telemetry_is_recorded(tmp_path):
    s = run_b(tmp_path, bench_port(tmp_path), [1.0], load=lambda: [6.0, 5.0, 4.0])
    port = s["ports"]["demo-p150"]
    assert {m["verdict"] for m in port["metrics"]} == {"INCONCLUSIVE"}
    rep = port["runs"][0]["repeats"][0]
    assert rep["load_before"] == [6.0, 5.0, 4.0] and rep["aiclk_mhz"]["max"] == 1350 and rep["aiclk_idle_mhz"] == 800


def test_aa_run_records_the_floor_and_a_noisy_metric_fails(tmp_path):
    suite = bench_port(tmp_path)
    s = run_b(tmp_path, suite, [1.0, 1.02], repeat=2)
    assert s["verdict"] == "PASS"
    m = {x["key"]: x for x in s["ports"]["demo-p150"]["metrics"]}
    assert m["fast/b1_p50"]["aa_spread"] == pytest.approx(0.4 / 20.2, abs=1e-4)
    bench.record_floor([suite], s)
    base = json.loads((suite.repo / BASELINE_FILE).read_text())["metrics"]["fast/b1_p50"]
    assert base["aa_noise"]["spread"] == m["fast/b1_p50"]["aa_spread"] and base["value"] == 20.0
    bench.seed_baselines([suite], "wavefive")  # re-seeding keeps the floor
    assert json.loads((suite.repo / BASELINE_FILE).read_text())["metrics"]["fast/b1_p50"]["aa_noise"]
    noisy = run_b(tmp_path, suite, [1.0, 1.3], repeat=2)
    assert "NOISY" in {x["verdict"] for x in noisy["ports"]["demo-p150"]["metrics"]}


def test_cli_list_and_seed(tmp_path, monkeypatch, capsys):
    bench_port(tmp_path, seed=False)
    monkeypatch.setenv("TT_MED_PORTS_ROOT", str(tmp_path))
    assert main(["ci-device", "--list"]) == 0
    assert "demo-p150  e2e" in capsys.readouterr().out
    assert main(["bench", "--seed-baselines"]) == 0
    assert main(["bench", "--list"]) == 0
    assert "fast/b1_p50  N=50  baseline=20.0 ms" in capsys.readouterr().out
    assert main(["bench", "--record-floor"]) == 2
