"""What ci-device and bench share: the card lock, running one command into a log, and scrubbing host detail."""
from __future__ import annotations

import contextlib
import fcntl
import os
import socket
import subprocess
import sys
from pathlib import Path

DEFAULT_LOCK = "~/.p150.lock"
DEFAULT_RAM_LOCK = "~/.ram.lock"
TIMEOUT_RC = 124


@contextlib.contextmanager
def held(*paths: str | None):
    """Hold an exclusive flock on each path in order (the lock `flock <path> <cmd>` takes) for the `with` body."""
    with contextlib.ExitStack() as stack:
        for path in paths:
            if path:
                f = stack.enter_context(open(Path(path).expanduser(), "a"))
                fcntl.flock(f, fcntl.LOCK_EX)
                stack.callback(fcntl.flock, f, fcntl.LOCK_UN)
        yield


def python_argv(argv: tuple[str, ...] | list[str]) -> list[str]:
    """A manifest's leading 'python' is the interpreter tt-med runs in (tt-metal's python_env on a device host)."""
    argv = list(argv)
    return [sys.executable, *argv[1:]] if argv and argv[0] == "python" else argv


def run_logged(argv: list[str], env: dict, cwd: Path, timeout_s: float, log: Path) -> int:
    """Run `argv` with stdout and stderr into `log`; the exit code, or TIMEOUT_RC when it ran past `timeout_s`."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        f.write(f"# {' '.join(argv)}\n")
        f.flush()
        try:
            return subprocess.run(argv, env={**os.environ, **env}, cwd=cwd, stdout=f, stderr=subprocess.STDOUT,
                                  timeout=timeout_s, check=False).returncode
        except subprocess.TimeoutExpired:
            f.write(f"\n# timed out after {timeout_s:.0f} s\n")
            return TIMEOUT_RC


def scrub(text: str, host_label: str) -> str:
    """Home directory to ~, and this host's name to `host_label`, before anything is written to evidence."""
    home = str(Path.home())
    out = text.replace(home, "~")
    name = socket.gethostname()
    for n in {name, name.split(".")[0]}:
        if n and n != host_label:
            out = out.replace(n, host_label)
    return out


def scrub_file(path: Path, host_label: str) -> None:
    if path.is_file():
        path.write_text(scrub(path.read_text(errors="replace"), host_label))
