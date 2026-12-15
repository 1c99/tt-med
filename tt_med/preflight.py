"""tt-med preflight: is this host ready to run the ports on a Tenstorrent p150?

Each check reads the host through a Host object, so the tests replace it with a fake. Expected values are the ones
every published device number was measured with (the WAVEFIVE test PC). A different value is a WARN, not a FAIL:
it may work, it is just not what was measured. FAIL means the tt backend cannot run. Nothing here opens the card.
"""
from __future__ import annotations

import glob
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

TESTED = {
    "tt_kmd": "2.11.0",
    "fw_bundle": "19.17.1.0",
    "hugepages_1g": 4,
    "cmdline": ("iommu=pt", "pcie_aspm=off"),
    "tt_metal_sha": "18b718f8cc9c9f15ecec754e28489d1dc915dd81",
    "tt_metal_version": "v0.81.0-rc1",
    "python": (3, 12),
}
MIN_PYTHON = (3, 10)
LEVELS = ("PASS", "WARN", "FAIL")

KMD_VERSION = "/sys/module/tenstorrent/version"
FW_BUNDLE = "/sys/class/tenstorrent/tenstorrent!*/tt_fw_bundle_ver"
DEVICES = "/dev/tenstorrent/[0-9]*"  # by-id/ holds links to the same cards
HUGEPAGES_1G = "/sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages"
CMDLINE = "/proc/cmdline"


@dataclass(frozen=True)
class Result:
    check: str
    level: str
    found: str
    fix: str | None = None


@dataclass
class Host:
    """The parts of the host the checks read. Every field has a real default; tests pass fakes."""
    system: str = field(default_factory=platform.system)
    python: tuple[int, int, int] = tuple(sys.version_info[:3])
    env: Mapping[str, str] = field(default_factory=lambda: dict(os.environ))
    read: Callable[[str], str | None] = None
    glob: Callable[[str], list[str]] = glob.glob
    which: Callable[[str], str | None] = shutil.which
    run: Callable[[list[str]], str | None] = None
    has_module: Callable[[str], bool] = lambda name: importlib.util.find_spec(name) is not None
    is_dir: Callable[[str], bool] = os.path.isdir

    def __post_init__(self):
        self.read = self.read or _read
        self.run = self.run or _run


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _run(argv: list[str]) -> str | None:
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _version(found: str | None, name: str, want: str, missing: Result, fix: str) -> Result:
    if not found:
        return missing
    if found == want:
        return Result(name, "PASS", found)
    return Result(name, "WARN", f"{found} (tested: {want})", fix)


def check_platform(h: Host) -> Result:
    if h.system == "Linux":
        return Result("platform", "PASS", "Linux")
    return Result("platform", "WARN", f"{h.system}: the device checks are skipped",
                  "The p150 runs on Linux only. On this host only '--backend cpu_fp32' works.")


def check_driver(h: Host) -> Result:
    return _version(h.read(KMD_VERSION), "driver", TESTED["tt_kmd"],
                    Result("driver", "FAIL", "tt-kmd is not loaded",
                           "Install tt-kmd (github.com/tenstorrent/tt-kmd), then 'sudo modprobe tenstorrent'."),
                    f"Install tt-kmd {TESTED['tt_kmd']} (github.com/tenstorrent/tt-kmd).")


def check_firmware(h: Host) -> Result:
    found = sorted({v for p in h.glob(FW_BUNDLE) if (v := h.read(p))})
    return _version(", ".join(found), "firmware", TESTED["fw_bundle"],
                    Result("firmware", "WARN", "firmware bundle version not readable",
                           "Load tt-kmd, then check with 'tt-smi'."),
                    f"Flash firmware bundle {TESTED['fw_bundle']} with tt-flash (github.com/tenstorrent/tt-flash).")


def check_card(h: Host) -> Result:
    devices = sorted(h.glob(DEVICES))
    if not devices:
        return Result("card", "FAIL", "no device under /dev/tenstorrent",
                      "Check the card is seated ('lspci -d 1e52:') and that tt-kmd is loaded.")
    smi = h.which("tt-smi")
    found = f"{len(devices)} card(s): {', '.join(devices)}"
    if not smi:
        return Result("card", "WARN", f"{found}; tt-smi not on PATH",
                      "Install tt-smi (github.com/tenstorrent/tt-smi) to see and reset the card.")
    return Result("card", "PASS", f"{found}; tt-smi found")


def check_hugepages(h: Host) -> Result:
    raw = h.read(HUGEPAGES_1G)
    count = int(raw) if raw and raw.isdigit() else 0
    fix = (f"Reserve 1G hugepages (tested: {TESTED['hugepages_1g']}). Tenstorrent's tt-installer sets them up, or "
           "boot with 'hugepagesz=1G hugepages=4'.")
    if count == 0:
        return Result("hugepages", "FAIL", "no 1G hugepages reserved", fix)
    if count < TESTED["hugepages_1g"]:
        return Result("hugepages", "WARN", f"{count} x 1G (tested: {TESTED['hugepages_1g']})", fix)
    return Result("hugepages", "PASS", f"{count} x 1G")


def check_cmdline(h: Host) -> Result:
    args = (h.read(CMDLINE) or "").split()
    missing = [flag for flag in TESTED["cmdline"] if flag not in args]
    if not missing:
        return Result("cmdline", "PASS", " ".join(TESTED["cmdline"]))
    return Result("cmdline", "WARN", f"missing {' '.join(missing)}",
                  f"The tested host boots with '{' '.join(TESTED['cmdline'])}'. Add them to GRUB_CMDLINE_LINUX in "
                  "/etc/default/grub, run 'sudo update-grub' and reboot, if the card is unstable without them.")


def check_tt_metal(h: Host) -> Result:
    want = TESTED["tt_metal_sha"]
    home = h.env.get("TT_METAL_HOME")
    pin = f"tt-metal {TESTED['tt_metal_version']} ({want[:8]})"
    if not home or not h.is_dir(home):
        return Result("tt-metal", "WARN", "TT_METAL_HOME is not set or does not exist",
                      f"The tt backend needs {pin}: build it and export TT_METAL_HOME.")
    sha = h.run(["git", "-C", home, "rev-parse", "HEAD"])
    if not sha:
        return Result("tt-metal", "WARN", f"{home} is not a git checkout", f"Use a git checkout of {pin}.")
    if sha != want:
        return Result("tt-metal", "WARN", f"{sha[:8]} (tested: {want[:8]})",
                      f"Every port was measured with {pin}: 'git -C $TT_METAL_HOME checkout {want[:8]}', rebuild.")
    return Result("tt-metal", "PASS", f"{want[:8]} ({TESTED['tt_metal_version']})")


def check_python(h: Host) -> Result:
    found = ".".join(map(str, h.python))
    if h.python[:2] < MIN_PYTHON:
        return Result("python", "FAIL", found, f"tt-med needs Python {'.'.join(map(str, MIN_PYTHON))} or newer.")
    if not h.has_module("ttnn"):
        return Result("python", "WARN", f"{found}; ttnn not importable",
                      "The tt backend needs ttnn: activate tt-metal's python_env, then install tt-med into it.")
    if h.python[:2] != TESTED["python"]:
        tested = ".".join(map(str, TESTED["python"]))
        return Result("python", "WARN", f"{found}; ttnn found (tested: {tested})",
                      f"The ports were measured on Python {tested}.")
    return Result("python", "PASS", f"{found}; ttnn found")


def check_ports(h: Host, root: Path) -> Result:
    found = sorted(p.rsplit("/", 1)[-1] for p in h.glob(f"{root}/*-p150"))
    if not found:
        return Result("ports", "WARN", f"no port clone under {root}",
                      "Clone the ports you want into one directory and set TT_MED_PORTS_ROOT to it. "
                      "'--input sample' and 'tt-med list' read the clones.")
    return Result("ports", "PASS", f"{len(found)} port(s) under {root}")


DEVICE_CHECKS = (check_driver, check_firmware, check_card, check_hugepages, check_cmdline)
HOST_CHECKS = (check_tt_metal, check_python)


def preflight(h: Host, ports_root: Path) -> list[Result]:
    results = [check_platform(h)]
    if h.system == "Linux":
        results += [c(h) for c in DEVICE_CHECKS]
    results += [c(h) for c in HOST_CHECKS]
    results.append(check_ports(h, ports_root))
    return results


def exit_code(results: list[Result]) -> int:
    return 1 if any(r.level == "FAIL" for r in results) else 0


def as_rows(results: list[Result]) -> list[dict]:
    return [asdict(r) for r in results]


def format_text(results: list[Result]) -> str:
    width = max(len(r.check) for r in results)
    lines = []
    for r in results:
        lines.append(f"{r.level:<4}  {r.check:<{width}}  {r.found}")
        if r.fix and r.level != "PASS":
            lines.append(f"{'':<4}  {'':<{width}}  fix: {r.fix}")
    counts = {lvl: sum(r.level == lvl for r in results) for lvl in LEVELS}
    lines.append("\n" + ", ".join(f"{n} {lvl}" for lvl, n in counts.items()) + ". "
                 + ("Not ready: fix every FAIL." if counts["FAIL"] else "Ready." if not counts["WARN"]
                    else "Ready, with differences from the tested host."))
    return "\n".join(lines)
