"""Where the ports live and how their model classes are imported, without copying their code."""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

from tt_med.registry import ModelEntry

DEV_ROOT = Path(__file__).resolve().parents[2] / "ports"  # a source checkout next to the ports


def ports_root() -> Path:
    """TT_MED_PORTS_ROOT; else ../ports next to a source checkout; else the current directory, so a pip install
    finds port clones made side by side in the directory it runs from."""
    if os.environ.get("TT_MED_PORTS_ROOT"):
        return Path(os.environ["TT_MED_PORTS_ROOT"]).expanduser()
    return DEV_ROOT if DEV_ROOT.is_dir() else Path.cwd()


def port_dir(entry: ModelEntry, root: Path | None = None) -> Path:
    return (root or ports_root()) / entry.port


def load_class(entry: ModelEntry, root: Path | None = None):
    return load_attr(entry, entry.import_path, root)


def load_attr(entry: ModelEntry, path: str, root: Path | None = None):
    """'module:name' from the port: the installed package first (pip install -e <port>); else
    <ports_root>/<port>/code on sys.path."""
    module, _, attr = path.partition(":")
    top = module.split(".")[0]
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as e:
        if e.name != top:
            raise
        code = port_dir(entry, root) / "code"
        if not (code / top).is_dir():
            raise ModuleNotFoundError(
                f"{top} is not installed and {code / top} does not exist; pip install -e {port_dir(entry, root)} "
                f"or set TT_MED_PORTS_ROOT") from e
        sys.path.insert(0, str(code))
        mod = importlib.import_module(module)
    return getattr(mod, attr)
