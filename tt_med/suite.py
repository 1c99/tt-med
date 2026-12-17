"""A port's device CI manifest (packaging/ci/suite.yaml) and its speed baseline (packaging/ci/bench_baseline.json).

The manifest is the one place a port says how its device suite runs, which failures its card already lists, and
which card speed rows are benched. tt-med ci-device and tt-med bench read it; neither holds per-port knowledge.

Placeholders in argv, env and cwd values: {repo} the port clone, {data} $TT_MED_DATA_ROOT/<port> (default
~/data/<port>), {out} the output directory of a step or the result file of a bench run; $VAR is the environment's.
A step or run marked `ram: true` also holds the host RAM lock (a job that may use more than about 12 GB).
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

SCHEMA = "tt-med-ci/1"
BASELINE_SCHEMA = "tt-med-bench-baseline/1"
SUITE_FILE = "packaging/ci/suite.yaml"
BASELINE_FILE = "packaging/ci/bench_baseline.json"
BETTER = ("lower", "higher")


class SuiteError(ValueError):
    pass


@dataclass(frozen=True)
class Step:
    """One pytest invocation of the device suite. tt-med adds -p no:cacheprovider, -rA and --junitxml."""
    name: str
    pytest: tuple[str, ...]
    env: dict
    cwd: str = "{repo}"
    timeout_min: int = 30
    ram: bool = False


@dataclass(frozen=True)
class ExpectedFailure:
    """A device test the card already says fails: `test` is '<module>::<name, * wildcard>' in step `step`, and `card` is
    quoted verbatim from the card's limitations (a host test keeps the two in step). A test that checks many gates
    records the names it missed as the junit property `failing` (a JSON list); its entry lists in `failing` the only
    names it may miss."""
    step: str
    test: str
    card: str
    failing: tuple[str, ...] = ()

    def matches(self, step: str, classname: str, name: str) -> bool:
        """`*` is the only wildcard; brackets match themselves, as in pytest parameter ids."""
        module, _, pattern = self.test.partition("::")
        regex = "".join(".*" if ch == "*" else re.escape(ch) for ch in pattern)
        return step == self.step and module in classname.split(".") and re.fullmatch(regex, name) is not None


@dataclass(frozen=True)
class Metric:
    """One card speed number read from a bench result: `path` selects it (see select), `scale` converts it to
    `unit`, `n` is the sample count the card quotes, and `evidence` is the committed file the baseline comes from."""
    name: str
    path: tuple
    unit: str
    better: str
    n: int
    evidence: str
    scale: float = 1.0


@dataclass(frozen=True)
class BenchRun:
    """One command that writes a result file ({out}) holding one or more metrics."""
    name: str
    argv: tuple[str, ...]
    env: dict
    metrics: tuple[Metric, ...]
    timeout_min: int = 30
    ram: bool = False

    def key(self, m: Metric) -> str:
        return f"{self.name}/{m.name}"


@dataclass(frozen=True)
class Suite:
    port: str
    repo: Path
    env: dict
    steps: tuple[Step, ...]
    expected: tuple[ExpectedFailure, ...]
    bench: tuple[BenchRun, ...]

    def data_dir(self) -> Path:
        return Path(os.environ.get("TT_MED_DATA_ROOT") or "~/data").expanduser() / self.port

    def expand(self, text: str, out: Path | str = "") -> str:
        return os.path.expandvars(text.replace("{repo}", str(self.repo)).replace("{data}", str(self.data_dir()))
                                  .replace("{out}", str(out)))

    def environ(self, extra: dict, out: Path | str = "") -> dict:
        return {k: self.expand(str(v), out) for k, v in {**self.env, **extra}.items()}


def _need(d: dict, key: str, where: str):
    if key not in d:
        raise SuiteError(f"{where}: missing '{key}'")
    return d[key]


def _strs(v, where: str) -> tuple[str, ...]:
    if not isinstance(v, list) or not v or not all(isinstance(x, str) for x in v):
        raise SuiteError(f"{where}: expected a non-empty list of strings")
    return tuple(v)


def _path(v, where: str) -> tuple:
    if not isinstance(v, list) or not v or not all(isinstance(x, str) or (isinstance(x, dict) and x) for x in v):
        raise SuiteError(f"{where}: path must be a non-empty list of field names and row matches")
    return tuple(v)


def _metric(d: dict, where: str) -> Metric:
    m = Metric(name=_need(d, "name", where), path=_path(_need(d, "path", where), where), unit=_need(d, "unit", where),
               better=_need(d, "better", where), n=int(_need(d, "n", where)), evidence=_need(d, "evidence", where),
               scale=float(d.get("scale", 1.0)))
    if m.better not in BETTER:
        raise SuiteError(f"{where}: better must be one of {BETTER}")
    return m


def load_suite(repo: Path) -> Suite:
    path = repo / SUITE_FILE
    try:
        doc = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError) as e:
        raise SuiteError(f"{path}: {e}") from e
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise SuiteError(f"{path}: schema must be {SCHEMA}")
    port = _need(doc, "port", str(path))
    if port != repo.name:
        raise SuiteError(f"{path}: port {port!r} is not the directory name {repo.name!r}")
    steps = tuple(Step(name=_need(s, "step", f"{path} step"), pytest=_strs(_need(s, "pytest", str(path)), str(path)),
                       env=dict(s.get("env") or {}), cwd=s.get("cwd", "{repo}"), timeout_min=int(s.get("timeout_min", 30)),
                       ram=bool(s.get("ram", False)))
                  for s in doc.get("device_suite") or [])
    if not steps:
        raise SuiteError(f"{path}: device_suite is empty")
    names = [s.name for s in steps]
    if len(set(names)) != len(names):
        raise SuiteError(f"{path}: duplicate step names")
    expected = tuple(ExpectedFailure(step=_need(x, "step", str(path)), test=_need(x, "test", str(path)),
                                     card=_need(x, "card", str(path)),
                                     failing=_strs(x["failing"], f"{path} failing") if "failing" in x else ())
                     for x in doc.get("expected_failures") or [])
    for x in expected:
        if x.step not in names:
            raise SuiteError(f"{path}: expected failure {x.test!r} names unknown step {x.step!r}")
        if "::" not in x.test:
            raise SuiteError(f"{path}: expected failure {x.test!r} must be '<module>::<test name glob>'")
    bench = tuple(BenchRun(name=_need(b, "run", str(path)), argv=_strs(_need(b, "argv", str(path)), str(path)),
                           env=dict(b.get("env") or {}), timeout_min=int(b.get("timeout_min", 30)),
                           ram=bool(b.get("ram", False)),
                           metrics=tuple(_metric(m, f"{path} run {b.get('run')}") for m in _need(b, "metrics", str(path))))
                  for b in doc.get("bench") or [])
    for b in bench:
        if not any("{out}" in a for a in b.argv):
            raise SuiteError(f"{path}: bench run {b.name!r} argv must write its result to {{out}}")
    return Suite(port=port, repo=repo, env=dict(doc.get("env") or {}), steps=steps, expected=expected, bench=bench)


def suites(root: Path, only: list[str] | None = None) -> list[Suite]:
    """Every port under `root` with a manifest, in name order; `only` (port names) must all have one."""
    found = {p.parent.parent.parent.name: p.parent.parent.parent
             for p in sorted(root.glob(f"*/{SUITE_FILE}"))}
    if only:
        missing = [p for p in only if p not in found]
        if missing:
            raise SuiteError(f"no {SUITE_FILE} under {root} for: {', '.join(missing)}")
        found = {p: found[p] for p in only}
    return [load_suite(found[p]) for p in sorted(found)]


def read_doc(path: Path):
    """A JSON file, or a JSON-lines file as a list of its rows."""
    text = path.read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def select(doc, path) -> float:
    """A number from `doc` by `path`, a list whose items are a field name, or a mapping that picks from the current
    list the LAST row whose fields equal the mapping's values (compared as text): result files are appended to, so
    the last matching row is the newest run."""
    cur = doc
    for seg in path:
        if isinstance(seg, dict):
            cur = [cur] if isinstance(cur, dict) else cur  # a JSON-lines file with one row reads as that row
            if not isinstance(cur, list):
                raise KeyError(f"{list(path)}: {seg} needs a list")
            hits = [row for row in cur if isinstance(row, dict)
                    and all(str(row.get(k)) == str(v) for k, v in seg.items())]
            if not hits:
                raise KeyError(f"{list(path)}: no row with {seg}")
            cur = hits[-1]
        elif isinstance(cur, dict) and seg in cur:
            cur = cur[seg]
        else:
            raise KeyError(f"{list(path)}: no field {seg!r}")
    if isinstance(cur, bool) or not isinstance(cur, (int, float)):
        raise KeyError(f"{list(path)}: {cur!r} is not a number")
    return float(cur)


def load_baseline(repo: Path) -> dict | None:
    path = repo / BASELINE_FILE
    if not path.is_file():
        return None
    doc = json.loads(path.read_text())
    if doc.get("schema") != BASELINE_SCHEMA:
        raise SuiteError(f"{path}: schema must be {BASELINE_SCHEMA}")
    return doc
