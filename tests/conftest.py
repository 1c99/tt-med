import sys
from pathlib import Path

import pytest

from tt_med.ports import ports_root as _ports_root

sys.dont_write_bytecode = True  # importing a port from its code/ directory must not write into the port repo


@pytest.fixture
def ports_root() -> Path:
    root = _ports_root()
    if not (root / "medsam-p150").is_dir():
        pytest.skip(f"ports not found under {root} (set TT_MED_PORTS_ROOT)")
    return root
