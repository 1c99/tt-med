"""Read a port's card (tt-model.yaml) and its checker line into one PortInfo for `tt-med list`."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class PortInfo:
    found: bool = False
    profiles: tuple[str, ...] = ()
    default_profile: str | None = None
    licence_id: str | None = None
    weights: str | None = None
    checker: str | None = None


def _checker(path: Path) -> str | None:
    f = path / "packaging" / "check.txt"
    if not f.is_file():
        return None
    lines = [ln.strip() for ln in f.read_text().splitlines() if ln.strip()]
    return lines[-1] if lines else None


def read_port(path: Path) -> PortInfo:
    card_file = path / "tt-model.yaml"
    if not card_file.is_file():
        return PortInfo()
    card = yaml.safe_load(card_file.read_text()) or {}
    w = card.get("weights") or {}
    lic = (card.get("card") or {}).get("license") or {}
    return PortInfo(found=True, profiles=tuple(p["name"] for p in card.get("serve_profiles") or ()),
                    default_profile=card.get("default_profile"), licence_id=lic.get("id"),
                    weights=f"{w.get('repo')}@{w['revision']}" if w.get("revision") else w.get("repo"),
                    checker=_checker(path))
