"""The model registry: tt_med/registry.yaml loaded into validated ModelEntry records."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from tt_med.adapters import ADAPTERS, TASKS

REGISTRY_FILE = Path(__file__).with_name("registry.yaml")
BACKENDS = ("cpu_fp32", "tt")
STATUSES = {  # status -> what it means; the public label comes from PUBLIC_LABELS
    "runs-on-p150": "runs on p150",
    "runs-on-p150-with-gaps": "runs on p150, gate gaps",
    "stand-in-weights": "stand-in weights",
    "in-progress": "in progress",
}
VALIDATION_STATES = ("coming-soon", "published")
PUBLIC_LABELS = {  # (status, validation state) -> the one label every README, badge and table shows
    ("runs-on-p150", "coming-soon"): "Runs on p150a",
    ("runs-on-p150-with-gaps", "coming-soon"): "Runs on p150a",
    ("stand-in-weights", "coming-soon"): "Runs on p150a (stand-in weights)",
    ("in-progress", "coming-soon"): "In progress",
    ("runs-on-p150", "published"): "PASS",
    ("runs-on-p150-with-gaps", "published"): "PARTIAL ({passed}/{total} gates)",
    ("stand-in-weights", "published"): "Not rated (stand-in weights)",
    ("in-progress", "published"): "In progress",
}
NEEDS_EVIDENCE = ("runs-on-p150", "runs-on-p150-with-gaps", "stand-in-weights")
# Accuracy check v2 (docs/GATES_V2_PREREG.md). An entry with validation: published carries its port's result, copied
# from the port's results.json by scripts/sync_accuracy.py; the global validation switch above stays coming-soon,
# so the v1 labels of PUBLIC_LABELS never show.
V2_VERDICTS = ("PASS", "FAIL", "INCONCLUSIVE", "NO-DATA", "NOT-GATED")
V2_PROFILES = ("accurate", "fast")
V2_RESULTS = "packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json"
# A port whose own runner writes another schema to results.json also ships the same rows, not re-scored, in tt-med's
# schema here; tt-med reads it when the port has it.
V2_RESULTS_TT_MED = "packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.tt-med.json"
IN_PROGRESS = "in progress"      # no accuracy check v2 result at all
UNPUBLISHED = "not published"    # scored (v2_record) with no page given: the rows are not shown
NO_GATE = "no gate result"       # a port_gate measured the accurate profile only
EVIDENCE_DIR = "packaging/evidence/p150/wavefive-r7-9700x/"
DOMAINS = ("medical", "general")
LOAD_KINDS = ("from_pretrained", "init", "open")
REQUIRED = ("key", "port", "task", "modality", "licence", "licence_url", "status")


class RegistryError(ValueError):
    pass


@dataclass(frozen=True)
class Accuracy:
    """A port's accuracy check v2 result: its verdict, the day it was scored, the results file inside the port and
    the row count per verdict for each profile. splits: the results rows of this entry, for a port with more than
    one checkpoint (each entry shows its own rows); empty means every row of the port."""
    verdict: str
    scored: str
    results: str
    counts: dict  # profile -> {verdict: rows}
    splits: tuple[str, ...] = ()

    def cell(self, profile: str) -> str:
        c = self.counts.get(profile) or {}
        return ", ".join(f"{c[v]} {v}" for v in V2_VERDICTS if c.get(v)) or "no rows"


@dataclass(frozen=True)
class PortGate:
    """A result of the v2 rule that a port ran as its own gate, so it is not in cleanroom-v2/results.json: the v2
    verdict, the day it was scored, the port's results files, the page that shows the rows, and the accurate profile's
    row counts. check names the check the rows belong to when the verdict is not theirs; note is what must be read
    with the verdict."""
    verdict: str
    scored: str
    results: tuple[str, ...]
    page: str
    accurate: dict  # {verdict: rows}
    check: str = ""
    note: str = ""

    @property
    def rows(self) -> str:
        cell = ", ".join(f"{self.accurate[v]} {v}" for v in V2_VERDICTS if self.accurate.get(v))
        return f"{cell} ({self.check})" if self.check else cell


def _port_gate(raw: dict, where: str) -> PortGate | None:
    gate = raw.get("port_gate")
    if gate is None:
        return None
    if raw.get("validation") is not None or raw.get("v2_record") is not None:
        raise RegistryError(f"{where}: port_gate does not go with validation or v2_record")
    need = {"verdict", "scored", "results", "page", "accurate"}
    if not isinstance(gate, dict) or not need <= set(gate) <= need | {"check", "note"}:
        raise RegistryError(f"{where}: port_gate needs {sorted(need)}, and may have check and note")
    results, counts = gate["results"], gate["accurate"]
    if not isinstance(results, list) or not results or not all(
            isinstance(r, str) and r.startswith(EVIDENCE_DIR) and r.endswith(".json") for r in results):
        raise RegistryError(f"{where}: port_gate.results must list JSON files under {EVIDENCE_DIR}")
    if not isinstance(counts, dict) or not counts or set(counts) - set(V2_VERDICTS) \
            or not all(isinstance(n, int) and n > 0 for n in counts.values()):
        raise RegistryError(f"{where}: port_gate.accurate must map verdicts {V2_VERDICTS} to row counts > 0")
    verdict, note = gate["verdict"], str(gate.get("note") or "")
    stricter = verdict == "NO-DATA" and note and set(counts) <= {"PASS", "NO-DATA"}   # never hides a FAIL or INCONCLUSIVE row
    if verdict != port_verdict({"accurate": counts}) and not stricter:
        raise RegistryError(f"{where}: port_gate verdict {verdict!r} does not fit its rows")
    if not str(gate["scored"] or "").strip() or not str(gate["page"] or "").strip():
        raise RegistryError(f"{where}: port_gate needs scored and page")
    if raw["status"] not in NEEDS_EVIDENCE:
        raise RegistryError(f"{where}: an accuracy result needs a status that ran on the card")
    return PortGate(verdict=verdict, scored=str(gate["scored"]), results=tuple(results), page=gate["page"],
                    accurate=dict(counts), check=str(gate.get("check") or ""), note=note)


@dataclass(frozen=True)
class V2Record:
    """A scored accuracy check v2 result that is not in the tt-med results schema: the port verdict on record, the day
    it was scored and how many of its rows pass. page and rows are set once the port's page shows the rows: the page,
    and the row count per verdict for each profile. A FAIL is shown as a FAIL whether or not the rows are public."""
    verdict: str
    scored: str
    passed: int
    total: int
    page: str = ""
    rows: dict | None = None  # profile -> {verdict: rows}

    def cell(self, profile: str) -> str:
        c = (self.rows or {}).get(profile) or {}
        return ", ".join(f"{c[v]} {v}" for v in V2_VERDICTS if c.get(v)) or "no rows"

    @property
    def said(self) -> str:
        """The result in words that cannot be read the wrong way round: how many rows pass, how many fail. Rows with
        no verdict (NO-DATA, NOT-GATED) are named as such, never counted as fails."""
        other = {v: sum(c.get(v, 0) for c in (self.rows or {}).values()) for v in V2_VERDICTS[2:]}
        parts = [f"{self.total - self.passed - sum(other.values())} fail", *(f"{n} {v}" for v, n in other.items() if n)]
        fails = f" ({', '.join(parts)})" if self.verdict == "FAIL" else ""
        return f"{self.verdict}: {self.passed} of {self.total} rows pass{fails}"


def _v2_record(raw: dict, where: str) -> V2Record | None:
    rec = raw.get("v2_record")
    if rec is None:
        return None
    if raw.get("validation") == "published":
        raise RegistryError(f"{where}: v2_record does not go with validation: published")
    need, published = {"verdict", "scored", "passed", "total"}, {"page", "accurate", "fast"}
    if not isinstance(rec, dict) or set(rec) not in (need, need | published):
        raise RegistryError(f"{where}: v2_record needs exactly verdict, scored, passed and total, "
                            "and with published rows also page, accurate and fast")
    verdict, passed, total = rec["verdict"], rec["passed"], rec["total"]
    if not (isinstance(passed, int) and isinstance(total, int) and 0 <= passed <= total and total > 0):
        raise RegistryError(f"{where}: v2_record needs integers 0 <= passed <= total, total > 0")
    if verdict not in V2_VERDICTS[:4] or (verdict == "FAIL" and passed == total) or not str(rec["scored"] or "").strip():
        raise RegistryError(f"{where}: v2_record verdict {verdict!r} does not fit {passed} of {total} rows")
    if raw["status"] not in NEEDS_EVIDENCE:
        raise RegistryError(f"{where}: an accuracy result needs a status that ran on the card")
    page, rows = str(rec.get("page") or ""), None
    if "page" in rec:
        rows = {p: rec[p] for p in ("accurate", "fast")}
        if not page.strip() or not all(isinstance(c, dict) and not set(c) - set(V2_VERDICTS) for c in rows.values()):
            raise RegistryError(f"{where}: v2_record with a page needs the page and rows per verdict for each profile")
        if any(type(n) is not int or n < 0 for c in rows.values() for n in c.values()):
            raise RegistryError(f"{where}: v2_record row counts need non-negative integers")
        if sum(c.get("PASS", 0) for c in rows.values()) != passed \
                or sum(n for c in rows.values() for n in c.values()) != total:
            raise RegistryError(f"{where}: v2_record rows per profile do not add up to {passed} of {total}")
    return V2Record(verdict=verdict, scored=str(rec["scored"]), passed=passed, total=total, page=page, rows=rows)


def v2_results(port: Path) -> str:
    """The results file of a port inside its directory: the tt-med-schema copy when the port ships one."""
    return V2_RESULTS_TT_MED if (port / V2_RESULTS_TT_MED).is_file() else V2_RESULTS


def port_verdict(counts: dict) -> str:
    """The pre-registered roll-up over all rows (GATES_V2_PREREG.md section 4)."""
    total = {v: sum((c or {}).get(v, 0) for c in counts.values()) for v in V2_VERDICTS}
    if total["FAIL"]:
        return "FAIL"
    if total["INCONCLUSIVE"]:
        return "INCONCLUSIVE"
    return "PASS" if total["PASS"] else "NO-DATA"


def _accuracy(raw: dict, where: str) -> Accuracy | None:
    validation, acc = raw.get("validation"), raw.get("accuracy")
    if validation not in (None, "published"):
        raise RegistryError(f"{where}: validation {validation!r} must be published or absent")
    if (validation == "published") != (acc is not None):
        raise RegistryError(f"{where}: validation: published and an accuracy result go together")
    if acc is None:
        return None
    unknown = set(acc) - {"verdict", "scored", "results", "splits", *V2_PROFILES}
    if unknown:
        raise RegistryError(f"{where}: accuracy has unknown fields {sorted(unknown)}")
    splits = acc.get("splits") or []
    if not isinstance(splits, list) or not all(isinstance(s, str) and s for s in splits) \
            or len(set(splits)) != len(splits):
        raise RegistryError(f"{where}: accuracy.splits must list distinct split names")
    counts = {}
    for p in V2_PROFILES:
        c = acc.get(p) or {}
        if set(c) - set(V2_VERDICTS) or not all(isinstance(n, int) and n > 0 for n in c.values()):
            raise RegistryError(f"{where}: accuracy.{p} must map verdicts {V2_VERDICTS} to row counts > 0")
        counts[p] = dict(c)
    if not any(counts.values()):
        raise RegistryError(f"{where}: accuracy has no rows")
    if acc.get("verdict") not in V2_VERDICTS[:4] or acc["verdict"] != port_verdict(counts):
        raise RegistryError(f"{where}: accuracy verdict {acc.get('verdict')!r} is not the roll-up of its rows "
                            f"({port_verdict(counts)})")
    if not str(acc.get("scored") or "").strip() or acc.get("results") not in (V2_RESULTS, V2_RESULTS_TT_MED):
        raise RegistryError(f"{where}: accuracy needs scored and results: {V2_RESULTS} or {V2_RESULTS_TT_MED}")
    if raw["status"] not in NEEDS_EVIDENCE:
        raise RegistryError(f"{where}: an accuracy result needs a status that ran on the card")
    return Accuracy(verdict=acc["verdict"], scored=str(acc["scored"]), results=acc["results"], counts=counts,
                    splits=tuple(splits))


@dataclass(frozen=True)
class Load:
    """How tt-med builds the port's model object. kind: Class.from_pretrained(...), Class(...) or the context
    manager Class.open(...). backends: tt-med backend name -> the port's name for it (None: send no backend
    keyword). env: set before the port loads (for example the checkpoint a port picks from an environment variable).
    device: 'module:function' in the port that opens the p150 as a context manager, for a port whose constructor
    takes an open device instead of opening one itself; tt-med opens it for the tt backend and passes device=."""
    kind: str = "from_pretrained"
    backends: dict = field(default_factory=lambda: {b: b for b in BACKENDS})
    env: dict = field(default_factory=dict)
    device: str | None = None


@dataclass(frozen=True)
class ModelEntry:
    key: str
    port: str
    task: str
    modality: str
    licence: str
    licence_url: str
    status: str
    import_path: str | None = None
    adapter: str | None = None
    sample: str | None = None
    sample_licence: str | None = None
    blocked_on: str | None = None
    evidence: str | None = None
    headline: str | None = None
    gaps: tuple[str, ...] = ()
    gated: bool = False
    noncommercial: bool = False
    domain: str = "medical"
    parity: str = "not rated"
    aliases: tuple[str, ...] = ()
    options: dict = field(default_factory=dict)
    load: Load = field(default_factory=Load)
    card_licence_override: dict | None = None
    speed: str | None = None
    gates: tuple[int, int] | None = None  # (passed, total) frozen gates on the p150a
    accuracy: Accuracy | None = None  # accuracy check v2, present only when the entry's validation is published
    v2_record: V2Record | None = None  # scored outside tt-med's schema; rows on the port page if page set
    port_gate: PortGate | None = None  # the v2 rule run as the port's own gate
    hf_package: str | None = None  # the port's container package on the Hugging Face Hub: 1c99/<port>

    @property
    def runnable(self) -> bool:
        return self.adapter is not None


def _load(raw: dict, where: str) -> Load:
    unknown = set(raw) - {"kind", "backends", "env", "device"}
    if unknown:
        raise RegistryError(f"{where}: load has unknown fields {sorted(unknown)}")
    kind = raw.get("kind", "from_pretrained")
    if kind not in LOAD_KINDS:
        raise RegistryError(f"{where}: load kind {kind!r} is not one of {LOAD_KINDS}")
    backends = dict(raw.get("backends") or {b: b for b in BACKENDS})
    if not set(backends) <= set(BACKENDS):
        raise RegistryError(f"{where}: load backends {sorted(backends)} must be among {BACKENDS}")
    device = raw.get("device")
    if device is not None and not all(str(device).partition(":")[::2]):
        raise RegistryError(f"{where}: load device {device!r} must be 'package.module:function'")
    return Load(kind=kind, backends=backends, env={str(k): str(v) for k, v in (raw.get("env") or {}).items()},
                device=device)


def _entry(raw: dict) -> ModelEntry:
    where = f"registry entry {raw.get('key', '?')!r}"
    for name in REQUIRED:
        if not str(raw.get(name) or "").strip():
            raise RegistryError(f"{where}: {name} is missing or empty")
    if raw["task"] not in TASKS:
        raise RegistryError(f"{where}: task {raw['task']!r} is not one of {tuple(TASKS)}")
    if raw["status"] not in STATUSES:
        raise RegistryError(f"{where}: status {raw['status']!r} is not one of {tuple(STATUSES)}")
    if raw["status"] in NEEDS_EVIDENCE and not raw.get("evidence"):
        raise RegistryError(f"{where}: status {raw['status']!r} needs an evidence path inside the port")
    domain = raw.get("domain", "medical")
    if domain not in DOMAINS:
        raise RegistryError(f"{where}: domain {domain!r} is not one of {DOMAINS}")
    hf = raw.get("hf_package")
    if hf is not None and hf != f"1c99/{raw['port']}":
        raise RegistryError(f"{where}: hf_package {hf!r} must be the port's own package, '1c99/{raw['port']}'")
    if raw.get("adapter"):
        _check_runnable(raw, where)
    elif not str(raw.get("blocked_on") or "").strip():
        raise RegistryError(f"{where}: an entry without an adapter must say what blocks it (blocked_on)")
    return ModelEntry(key=raw["key"], port=raw["port"], task=raw["task"], modality=raw["modality"],
                      licence=raw["licence"], licence_url=raw["licence_url"], status=raw["status"],
                      import_path=raw.get("import"), adapter=raw.get("adapter"), sample=raw.get("sample"),
                      sample_licence=raw.get("sample_licence"), blocked_on=raw.get("blocked_on"),
                      evidence=raw.get("evidence"), headline=raw.get("headline"),
                      gaps=tuple(raw.get("gaps") or ()), gated=bool(raw.get("gated", False)),
                      noncommercial=bool(raw.get("noncommercial", False)), domain=domain,
                      parity=str(raw.get("parity") or "not rated"), aliases=tuple(raw.get("aliases") or ()),
                      options=dict(raw.get("options") or {}), load=_load(raw.get("load") or {}, where),
                      card_licence_override=raw.get("card_licence_override"), speed=raw.get("speed"),
                      gates=_gates(raw.get("gates"), where), accuracy=_accuracy(raw, where),
                      v2_record=_v2_record(raw, where), port_gate=_port_gate(raw, where),
                      hf_package=hf)


def _gates(raw, where: str) -> tuple[int, int] | None:
    if raw is None:
        return None
    passed, total = raw.get("passed"), raw.get("total")
    if not (isinstance(passed, int) and isinstance(total, int) and 0 <= passed <= total and total > 0):
        raise RegistryError(f"{where}: gates needs integers 0 <= passed <= total, total > 0; got {raw!r}")
    return passed, total


def _check_runnable(raw: dict, where: str) -> None:
    if raw["adapter"] not in ADAPTERS:
        raise RegistryError(f"{where}: adapter {raw['adapter']!r} is not one of {sorted(ADAPTERS)}")
    adapter = ADAPTERS[raw["adapter"]]
    if adapter.task != raw["task"]:
        raise RegistryError(f"{where}: adapter {raw['adapter']!r} serves task {adapter.task!r}, not {raw['task']!r}")
    mod, _, attr = str(raw.get("import") or "").partition(":")
    if not mod or not attr:
        raise RegistryError(f"{where}: import {raw.get('import')!r} must be 'package.module:Class'")
    if adapter.needs_input:
        for name in ("sample", "sample_licence"):
            if not str(raw.get(name) or "").strip():
                raise RegistryError(f"{where}: {name} is missing or empty")


def load_registry(path: Path | None = None, entries: list[dict] | None = None) -> dict[str, ModelEntry]:
    if entries is None:
        entries = yaml.safe_load(Path(path or REGISTRY_FILE).read_text())["models"]
    reg: dict[str, ModelEntry] = {}
    names: set[str] = set()
    for raw in entries:
        e = _entry(raw)
        for name in (e.key, *e.aliases):
            if name in names:
                raise RegistryError(f"duplicate model name {name!r}")
            names.add(name)
        reg[e.key] = e
    return reg


def validation_state(path: Path | None = None) -> str:
    """Whether accuracy validation results are public yet. One switch for every README and table."""
    state = yaml.safe_load(Path(path or REGISTRY_FILE).read_text()).get("validation", "coming-soon")
    if state not in VALIDATION_STATES:
        raise RegistryError(f"validation {state!r} is not one of {VALIDATION_STATES}")
    return state


def public_label(e: ModelEntry, state: str | None = None) -> str:
    state = state or validation_state()
    label = PUBLIC_LABELS[(e.status, state)]
    if "{passed}" in label:
        if e.gates is None:
            raise RegistryError(f"{e.key}: a PARTIAL label needs exact gate counts (gates: passed, total)")
        label = label.format(passed=e.gates[0], total=e.gates[1])
    return label


def accuracy_cells(e: ModelEntry) -> tuple[str, str, str]:
    """The README table's accuracy check v2 cells: port verdict, accurate rows, fast rows. A v2_record shows its
    verdict and pass count, and its rows per profile once the port's page shows them; a port_gate shows its note with
    its verdict; "in progress" only when there is no result."""
    if e.port_gate is not None:
        g = e.port_gate
        return (f"{g.verdict} ({g.note})" if g.note else g.verdict), g.rows, NO_GATE
    if e.accuracy is None:
        r = e.v2_record
        if r is None:
            return IN_PROGRESS, IN_PROGRESS, IN_PROGRESS
        if r.page:
            return r.said, r.cell("accurate"), r.cell("fast")
        return (f"{r.said}, results not published yet",
                UNPUBLISHED, UNPUBLISHED)
    return e.accuracy.verdict, e.accuracy.cell("accurate"), e.accuracy.cell("fast")


def lookup(reg: dict[str, ModelEntry], name: str) -> ModelEntry:
    for e in reg.values():
        if name == e.key or name in e.aliases:
            return e
    raise RegistryError(f"unknown model {name!r}; known: {', '.join(sorted(reg))}")
