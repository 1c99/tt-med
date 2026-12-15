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
DOMAINS = ("medical", "general")
LOAD_KINDS = ("from_pretrained", "init", "open")
REQUIRED = ("key", "port", "task", "modality", "licence", "licence_url", "status")


class RegistryError(ValueError):
    pass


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
                      gates=_gates(raw.get("gates"), where))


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


def lookup(reg: dict[str, ModelEntry], name: str) -> ModelEntry:
    for e in reg.values():
        if name == e.key or name in e.aliases:
            return e
    raise RegistryError(f"unknown model {name!r}; known: {', '.join(sorted(reg))}")
