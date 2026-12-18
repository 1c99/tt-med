#!/usr/bin/env python3
"""sync_accuracy.py: copy each published port's accuracy check v2 result into tt_med/registry.yaml.

  python scripts/sync_accuracy.py [--ports-root DIR] [--publish PORT ...] [--check]

For every registry entry with `validation: published` (and every entry of a port named with --publish, which this
marks published), it reads <ports root>/<port>/packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json, or
results.tt-med.json next to it (the same rows in tt-med's schema) when the port ships one, and writes the entry's
`accuracy` block: the verdict, the day it was scored, the results path and the row count per verdict for each
profile. An entry whose block lists `splits` (one checkpoint of a port with several) keeps them and counts only those
rows; its verdict is their roll-up. Nothing is typed by hand, and a test (tests/test_registry.py) keeps the registry
equal to the ports' results. --check writes nothing and exits 1 when the registry differs.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tt_med.ports import ports_root  # noqa: E402
from tt_med.registry import (REGISTRY_FILE, V2_PROFILES, V2_VERDICTS, load_registry, port_verdict,  # noqa: E402
                             v2_results)


def accuracy_block(results: dict, results_path: str, splits: list[str] | None = None) -> list[str]:
    rows = results["rows"]
    if splits:
        missing = sorted(set(splits) - {r["split"] for r in rows})
        if missing:
            raise SystemExit(f"sync_accuracy: {results['port']} results have no split {missing}")
        rows = [r for r in rows if r["split"] in splits]
    counts = {p: Counter(r["verdict"] for r in rows if r["profile"] == p) for p in V2_PROFILES}
    verdict = port_verdict(counts) if splits else results["verdict"]
    out = ["    validation: published", "    accuracy:", f"      verdict: {verdict}",
           f'      scored: "{results["scored"][:10]}"', f"      results: {results_path}"]
    if splits:
        out.append(f"      splits: [{', '.join(splits)}]")
    for p in V2_PROFILES:
        if counts[p]:
            out.append(f"      {p}: {{" + ", ".join(f"{v}: {counts[p][v]}" for v in V2_VERDICTS if counts[p][v]) + "}")
    return out


def sync(text: str, root: Path, publish: set[str]) -> str:
    lines = text.split("\n")
    starts = [i for i, ln in enumerate(lines) if ln.startswith("  - key: ")] + [len(lines)]
    out = lines[:starts[0]]
    for a, b in zip(starts, starts[1:]):
        entry = lines[a:b]
        port = next(ln.split(":", 1)[1].strip() for ln in entry if ln.startswith("    port:"))
        published = any(ln == "    validation: published" for ln in entry) or port in publish
        kept, skip, splits = [], False, None
        for ln in entry:
            m = re.fullmatch(r"      splits: \[(.*)\]", ln)
            if m:
                splits = [s.strip() for s in m.group(1).split(",") if s.strip()]   # drop the old validation and accuracy fields
            key = re.match(r"    (\w+):", ln)
            if key:
                skip = key.group(1) in ("validation", "accuracy")
            elif not ln.startswith("      "):
                skip = False
            if not skip:
                kept.append(ln)
        if published:
            rel = v2_results(root / port)
            f = root / port / rel
            if not f.is_file():
                raise SystemExit(f"sync_accuracy: {f} not found")
            results = json.loads(f.read_text())
            if results.get("port") != port:
                raise SystemExit(f"sync_accuracy: {f} is for {results.get('port')}")
            at = next(i for i, ln in enumerate(kept) if ln.startswith("    evidence:")) + 1
            kept[at:at] = accuracy_block(results, rel, splits)
        out += kept
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ports-root", type=Path, default=None)
    ap.add_argument("--publish", nargs="*", default=[], help="ports whose accuracy check v2 results to publish")
    ap.add_argument("--check", action="store_true", help="write nothing; exit 1 when the registry differs")
    args = ap.parse_args(argv)
    root = args.ports_root or ports_root()
    text = REGISTRY_FILE.read_text()
    new = sync(text, root, set(args.publish))
    if args.check:
        if new != text:
            print("sync_accuracy: tt_med/registry.yaml differs from the ports' results.json; run without --check")
            return 1
        print("sync_accuracy: registry equals the ports' results")
        return 0
    REGISTRY_FILE.write_text(new)
    load_registry()   # the new registry must load
    n = sum(1 for ln in new.split("\n") if ln == "    validation: published")
    print(f"sync_accuracy: {n} entries publish accuracy check v2 results")
    return 0


if __name__ == "__main__":
    sys.exit(main())
