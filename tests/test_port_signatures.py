"""The keywords cli.run sends must bind to each runnable port's real constructor, checked without loading weights.

The recorder borrows the real constructor's signature, so tt-med's own keyword filter sees the port's parameters,
then records what it would send and stops before anything loads."""
import contextlib
import inspect
from types import SimpleNamespace

import pytest

from tt_med import cli
from tt_med.ports import load_class
from tt_med.registry import load_registry

TASK_ARGS = {"segment": ["--input", "sample"], "embed": ["--input", "sample"], "policy": ["--input", "sample"],
             "worldmodel": ["--input", "sample"], "describe": ["--input", "sample", "--prompt", "q"],
             "llm": ["--prompt", "q"]}
ADAPTER_ARGS = {"segment_boxes": ["--box", "77,186,140.5,292.5"]}  # MedSAM's public quickstart box; v0.3 ships no box file
LOAD_FLAGS = {"device_id": ["--device-id", "0"], "weights_dir": ["--weights-dir", "/w"], "warmup": ["--no-warmup"]}
OPENS_OWN_DEVICE = {"gr00t-h", "cosmos-h-dreams"}  # from_pretrained(device=None) opens a p150 itself
RUNNABLE = sorted(k for k, e in load_registry().items() if e.runnable)


def _real_ctor(entry):
    cls = load_class(entry)
    return cls if entry.load.kind == "init" else getattr(cls, entry.load.kind)


@contextlib.contextmanager
def _no_device(**kw):
    yield "DEVICE"


def _sent_kwargs(entry, real) -> dict:
    seen = {}

    def record(**kw):
        seen.update(kw)
        raise RuntimeError("recorded")

    record.__signature__ = inspect.signature(real)
    fake = record if entry.load.kind == "init" else SimpleNamespace(**{entry.load.kind: record})
    params = inspect.signature(real).parameters
    argv = [entry.task, "--model", entry.key, *TASK_ARGS[entry.task], *ADAPTER_ARGS.get(entry.adapter, []),
            "--backend", "tt", "--profile", "fast",
            *[a for name, flag in LOAD_FLAGS.items() if name in params for a in flag]]
    assert cli.main(argv, loader=lambda e: fake) == 1
    return seen


@pytest.mark.parametrize("key", RUNNABLE)
def test_cli_kwargs_bind_to_the_port_constructor(ports_root, key, capsys, monkeypatch):
    entry = load_registry()[key]
    if entry.load.device:
        assert callable(cli.load_attr(entry, entry.load.device))
    monkeypatch.setattr(cli, "load_attr", lambda e, path: _no_device)
    real = _real_ctor(entry)
    kw = _sent_kwargs(entry, real)
    inspect.signature(real).bind(**kw)
    assert kw["profile"] == "fast"
    assert ("backend" in kw) == (entry.load.backends.get("tt") is not None)
    if key in OPENS_OWN_DEVICE:
        assert "device" not in kw and not entry.load.device
    elif "device" in inspect.signature(real).parameters:
        assert kw.get("device") == "DEVICE", "the tt backend would build the port with device=None"
    for name in LOAD_FLAGS:
        assert (name in kw) == (name in inspect.signature(real).parameters), name
