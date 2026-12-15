"""The tracked tree must carry no private host, person or network detail.

Only generic patterns live in git. The names, handles and hosts to keep out are themselves private, so they live
one regex per line in an untracked file: TT_MED_PRIVATE_PATTERNS, else .private-patterns at the repo root
(gitignored). Without that file the literal check is skipped."""
import os
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GENERIC = [re.compile(p) for p in (
    r"/User[s]/[^/\s]+", r"/hom[e]/[^/\s]+", r"/var/folder[s]/",
    r"\b192\.168\.\d", r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d",
    r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b",
    r"[\w.%+-]+@(?!users\.noreply\.github\.com)[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}")]


def _tracked() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=REPO, capture_output=True, text=True, check=True).stdout
    return [REPO / p for p in out.split("\0") if p]


def _private_file() -> Path:
    return Path(os.environ.get("TT_MED_PRIVATE_PATTERNS") or REPO / ".private-patterns").expanduser()


def _hits(patterns) -> list[str]:
    hits = []
    for f in _tracked():
        if f.is_file():
            text = f.read_bytes().decode("utf-8", "replace")
            hits += [f"{f.relative_to(REPO)}: {p.pattern}" for p in patterns if p.search(text)]
    return hits


@pytest.mark.parametrize("text", [
    "/User" "s/Alice/x", "/hom" "e/John/x", "/hom" "e/_svc/x", "/var/folder" "s/ab/x", "1" "72.16.0.1", "1" "72.31.255.9",
    "1" "0.1.2.3", "1" "92.168.4.2", "1" "00.93.4.5", "1" "00.65.0.1", "a.b" "@example.org"])
def test_generic_patterns_flag_private_details(text):
    assert any(p.search(text) for p in GENERIC)


@pytest.mark.parametrize("text", ["v10.1.2", "torch 2.10.0", "172.32.0.1", "100.128.0.1",
                                  "1c99@users.noreply.github.com"])
def test_generic_patterns_pass_public_text(text):
    assert not any(p.search(text) for p in GENERIC)


def test_tracked_files_hold_no_home_path_private_address_or_mail_address():
    assert not _hits(GENERIC)


def test_tracked_files_hold_none_of_the_private_literals():
    path = _private_file()
    if not path.is_file():
        pytest.skip(f"no private pattern file ({path}); set TT_MED_PRIVATE_PATTERNS")
    lines = [ln.strip() for ln in path.read_text().splitlines()]
    patterns = [re.compile(ln, re.I) for ln in lines if ln and not ln.startswith("#")]
    assert patterns and not _hits(patterns)


def test_the_private_pattern_file_is_never_tracked():
    ignored = subprocess.run(["git", "check-ignore", "-q", ".private-patterns"], cwd=REPO).returncode == 0
    assert ignored and REPO / ".private-patterns" not in _tracked()


def test_internal_agent_plans_are_not_in_the_tree():
    assert not [f for f in _tracked() if "docs/plans/" in str(f.relative_to(REPO))]
