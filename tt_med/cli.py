"""tt-med: one CLI over the Tenstorrent Blackhole p150 medical-model ports. Research use only; not a medical device."""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import inspect
import json
import os
import sys
from pathlib import Path

from tt_med import __version__
from tt_med.adapters import (ADAPTERS, FLAGS, TASKS, Request, RequestError, prepare, task_flags, task_needs_input,
                             task_required)
from tt_med.cards import read_port
from tt_med.ports import load_attr, load_class, port_dir, ports_root
from tt_med.preflight import Host, as_rows, exit_code, format_text, preflight
from tt_med.registry import (BACKENDS, ModelEntry, RegistryError, load_registry, lookup, public_label,
                             validation_state)

NOTICE = ("Research use only. Not a medical device, not for diagnosis or any clinical decision. "
          "Unofficial; not affiliated with Tenstorrent. Device evidence per model: 'tt-med info --model <name>' "
          "and the port's card.")
PROFILES = ("fast", "accurate")
LOAD_FLAG = {"backend": "--backend", "profile": "--profile", "device_id": "--device-id",
             "weights_dir": "--weights-dir", "warmup": "--no-warmup"}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="tt-med", description=NOTICE)
    ap.add_argument("--version", action="version", version=f"tt-med {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    ls = sub.add_parser("list", help="every model: task, licence, p150 status")
    fmt = ls.add_mutually_exclusive_group()
    fmt.add_argument("--json", action="store_true", help="one JSON row per model")
    fmt.add_argument("--markdown", action="store_true", help="the README model table")
    pre = sub.add_parser("preflight", help="check driver, firmware, card, hugepages, tt-metal and Python")
    pre.add_argument("--json", action="store_true", help="one JSON row per check")
    inf = sub.add_parser("info", help="one model's row as JSON: evidence, speed, what blocks it")
    inf.add_argument("--model", required=True)

    for task, help_text in TASKS.items():
        p = sub.add_parser(task, help=help_text)
        p.add_argument("--model", required=True)
        if task_needs_input(task):
            p.add_argument("--input", required=True, help="a file, or 'sample' for the port's shipped sample")
        p.add_argument("--backend", choices=BACKENDS, help="default: the port's")
        p.add_argument("--profile", choices=PROFILES, help="default: the card's default_profile")
        p.add_argument("--device-id", type=int)
        p.add_argument("--weights-dir", help="local weights instead of the Hugging Face download")
        p.add_argument("--no-warmup", action="store_true", help="skip the warm-up call")
        p.add_argument("--out", help="write the JSON here instead of stdout")
        for dest in task_flags(task):
            flag, kwargs = FLAGS[dest]
            p.add_argument(flag, dest=dest, required=dest in task_required(task), **kwargs)
    return ap


def _tags(e: ModelEntry) -> str:
    tags = [t for t, on in (("gated", e.gated), ("non-commercial", e.noncommercial),
                            ("general", e.domain == "general")) if on]
    return "".join(f" [{t}]" for t in tags)


def _row(e: ModelEntry, state: str) -> dict:
    """One model's public row. Accuracy verdicts and numbers (parity, gaps, headline) appear only once the registry's
    validation switch is published; until then status is the public label and speed is the speed cell."""
    info = read_port(port_dir(e))
    row = {"model": e.key, "task": e.task, "status": public_label(e, state), "runnable": e.runnable,
           "modality": e.modality, "licence": e.licence, "licence_url": e.licence_url,
           "card_licence_id": info.licence_id, "gated": e.gated, "noncommercial": e.noncommercial,
           "domain": e.domain, "speed": e.speed,
           "evidence": f"{e.port}/{e.evidence}" if e.evidence else None, "blocked_on": e.blocked_on,
           "profiles": list(info.profiles), "default_profile": info.default_profile,
           "backends": sorted(e.load.backends), "checker": info.checker, "weights": info.weights, "port": e.port}
    if state == "published":
        row |= {"parity": e.parity, "headline": e.headline, "gaps": list(e.gaps)}
    else:
        row["validation"] = "Accuracy validation results: coming soon."
    return row


def markdown_table(reg: dict[str, ModelEntry]) -> str:
    """The README model table. Status is the public label (registry.public_label); speed is copied from the card."""
    lines = ["| model | modality | task | status | speed on p150a |", "| --- | --- | --- | --- | --- |"]
    for e in reg.values():
        name = f"[`{e.key}`](https://github.com/1c99/{e.port})"
        lines.append(f"| {name} | {e.modality} | {e.task} | {public_label(e)} | {e.speed or 'not measured'} |")
    return "\n".join(lines)


def _list(reg: dict[str, ModelEntry], as_json: bool, as_markdown: bool = False) -> int:
    if as_markdown:
        print(markdown_table(reg))
        return 0
    state = validation_state()
    rows = [_row(e, state) for e in reg.values()]
    if as_json:
        print(json.dumps(rows, indent=1))
        return 0
    cols = ("model", "task", "status", *(("parity",) if state == "published" else ()), "profiles", "licence")
    cells = [[r["model"], r["task"], r["status"], *((r["parity"],) if state == "published" else ()),
              ",".join(f"{p}*" if p == r["default_profile"] else p for p in r["profiles"]),
              r["licence"] + _tags(reg[r["model"]])] for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(cols)]
    for row in [list(cols), *cells]:
        print("  ".join(v.ljust(w) for v, w in zip(row, widths)).rstrip())
    if state == "published":
        print("\n* default profile. status: PASS when every frozen gate passes on one Blackhole p150a, PARTIAL with the\n"
              "frozen-gate counts otherwise (stand-in weights: not rated; in progress: listed, not runnable in tt-med).\n"
              "parity: the worst verdict per profile in docs/implementation-parity.md.\n"
              "'tt-med info --model <name>' gives the evidence path, the key numbers and the gaps.")
    else:
        print("\n* default profile. status: what ran on one Blackhole p150a (stand-in weights: same architecture, not\n"
              "the model's weights; in progress: listed, not runnable in tt-med). Accuracy validation results: coming\n"
              "soon. 'tt-med info --model <name>' gives the evidence path and the speed.")
    print(NOTICE)
    return 0


def _resolve_input(entry: ModelEntry, text: str) -> Path:
    path = port_dir(entry) / entry.sample if text == "sample" else Path(text).expanduser()
    if not path.is_file():
        raise RequestError(f"input {path} not found")
    return path.resolve()


def _constructor(entry: ModelEntry, cls):
    return cls if entry.load.kind == "init" else getattr(cls, entry.load.kind)


def load_kwargs(entry: ModelEntry, ctor, sent: dict) -> dict:
    """The keywords for the port's constructor: unset values are left to the port, the backend is renamed to the
    port's own name, and a value the constructor cannot take, or a parameter it needs that is missing, is refused
    before it runs."""
    params = inspect.signature(ctor).parameters
    open_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    out = {}
    for name, value in sent.items():
        if name == "backend" and value is not None:
            value = entry.load.backends[value]
        if value is None:
            continue
        if not open_kw and name not in params:
            raise RequestError(f"{LOAD_FLAG.get(name, name)} does not apply to model {entry.key!r}")
        out[name] = value
    missing = [n for n, p in params.items() if p.default is p.empty and n not in out
               and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    if missing:
        raise RequestError(f"model {entry.key!r} needs {', '.join(LOAD_FLAG.get(n, n) for n in missing)}")
    return out


def _session(model):
    if hasattr(model, "__enter__"):
        return model
    if hasattr(model, "close"):
        return contextlib.closing(model)
    return contextlib.nullcontext(model)


@contextlib.contextmanager
def _stdout_to_stderr():
    """Ports print load and warm-up progress, from Python and from native code; stdout carries only the JSON."""
    libc_fflush = ctypes.CDLL(None).fflush
    sys.stdout.flush()
    libc_fflush(None)
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        sys.stdout.flush()
        libc_fflush(None)
        os.dup2(saved, 1)
        os.close(saved)


def _opens_device(entry: ModelEntry, ctor, kwargs: dict) -> bool:
    """The port takes an open device and will run on tt: the backend sent, else the constructor's default."""
    if not entry.load.device:
        return False
    param = inspect.signature(ctor).parameters.get("backend")
    backend = kwargs.get("backend", None if param is None else param.default)
    return backend == entry.load.backends.get("tt")


def run(entry: ModelEntry, req: Request, pretrained: dict, loader=load_class) -> dict:
    os.environ.update(entry.load.env)
    adapter = ADAPTERS[entry.adapter]
    with _stdout_to_stderr(), contextlib.ExitStack() as stack:
        ctor = _constructor(entry, loader(entry))
        sent = {**pretrained, **adapter.load_kwargs(req)}
        device_id = sent.pop("device_id", None) if entry.load.device else None
        kwargs = load_kwargs(entry, ctor, sent)
        opens = _opens_device(entry, ctor, kwargs)
        if device_id is not None and not opens:
            raise RequestError(f"--device-id does not apply to model {entry.key!r} with backend "
                               f"{pretrained.get('backend') or 'default'}: it opens no device")
        if opens:
            opener = load_attr(entry, entry.load.device)
            kwargs["device"] = stack.enter_context(opener() if device_id is None else opener(device_id=device_id))
        model = stack.enter_context(_session(ctor(**kwargs)))
        result = adapter.call(model, req)
        info = getattr(model, "info", None)
        info = info if isinstance(info, dict) else {}
        backend = info.get("backend", getattr(model, "backend", pretrained.get("backend")))
        profile = info.get("profile", getattr(model, "profile", pretrained.get("profile")))
    return {"tt_med": __version__, "model": entry.key, "port": entry.port, "task": entry.task,
            "backend": backend if isinstance(backend, str) else pretrained.get("backend"),
            "profile": profile if isinstance(profile, str) else pretrained.get("profile"),
            "input": None if req.input is None else str(req.input), "notice": NOTICE, "result": result}


def _request(entry: ModelEntry, args) -> Request:
    if not entry.runnable:
        raise RequestError(f"model {entry.key!r} cannot run in tt-med yet: {entry.blocked_on}. "
                           f"See 'tt-med info --model {entry.key}'")
    if entry.task != args.command:
        raise RequestError(f"model {entry.key!r} is a {entry.task!r} model; use 'tt-med {entry.task}'")
    if args.backend and args.backend not in entry.load.backends:
        raise RequestError(f"--backend {args.backend} is not available for {entry.key!r}; "
                           f"available: {', '.join(entry.load.backends)}")
    needs_input = ADAPTERS[entry.adapter].needs_input
    req = Request(input=_resolve_input(entry, args.input) if needs_input else None,
                  opts={d: getattr(args, d, None) for d in FLAGS})
    return prepare(entry, req, port_dir(entry))


def _preflight(host: Host | None, as_json: bool) -> int:
    results = preflight(host or Host(), ports_root())
    print(json.dumps(as_rows(results), indent=1) if as_json else format_text(results))
    return exit_code(results)


def main(argv: list[str] | None = None, *, registry: dict | None = None, loader=load_class,
         host: Host | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "preflight":
        return _preflight(host, args.json)
    try:
        reg = registry if registry is not None else load_registry()
        if args.command == "list":
            return _list(reg, args.json, args.markdown)
        entry = lookup(reg, args.model)
        if args.command == "info":
            print(json.dumps(_row(entry, validation_state()), indent=1))
            return 0
        req = _request(entry, args)
    except (RegistryError, RequestError) as e:
        print(f"tt-med: error: {e}", file=sys.stderr)
        return 2
    pretrained = {"backend": args.backend, "profile": args.profile or read_port(port_dir(entry)).default_profile,
                  "device_id": args.device_id, "weights_dir": args.weights_dir,
                  "warmup": False if args.no_warmup else None}
    try:
        doc = run(entry, req, pretrained, loader=loader)
    except RequestError as e:
        print(f"tt-med: error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # the port's own error (bad image, non-finite output, device failure)
        print(f"tt-med: {entry.key} failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    text = json.dumps(doc, indent=1) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
