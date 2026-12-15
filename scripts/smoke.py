"""End-to-end smoke: run the real `tt-med` CLI on a port's shipped sample and compare with the port's committed
fp32 reference for that sample. A wrong reference must fail the same check (negative control).

    .venv/bin/python scripts/smoke.py --model rad-dino [--backend cpu_fp32|tt] [--profile fast|accurate]
                                      [--out-dir docs/evidence/smoke]

cpu_fp32 must reproduce the reference exactly. tt (a p150) is scored with the port's own frozen sample gates
(code/<package>/tests/test_e2e_device.gates.json), for the models in DEVICE_CHECKS.
Writes <out-dir>/<model>.<backend>[.<profile>].json (the CLI output) and the matching .check.json, prints one
PASS/FAIL line, and exits 0 only on PASS with the negative control failing.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tt_med.ports import port_dir  # noqa: E402
from tt_med.registry import load_registry  # noqa: E402


def _medsam(doc, ref):
    m, r = doc["result"]["masks"][0], ref["reference"]
    d = abs(m["iou_pred"] - r["iou_pred"])
    return {"mask_sha256_equal": m["mask_sha256"] == r["mask_sha256"], "area_px": m["area_px"],
            "area_px_ref": r["mask_area_px"], "iou_pred_abs_delta": d,
            "pass": m["mask_sha256"] == r["mask_sha256"] and d <= 1e-4}


def _medsam_bad(ref):
    ref["reference"]["mask_sha256"] = "0" * 64


def _totalseg(doc, ref):
    res = doc["result"]
    counts, want = res["voxel_counts"], ref["voxel_counts"]
    differing = sum(abs(counts.get(k, 0) - want.get(k, 0)) for k in set(counts) | set(want))
    return {"label_image_sha256_equal": res["label_image_sha256"] == ref["label_image_sha256"],
            "n_labels": res["n_labels"], "n_labels_ref": ref["n_labels"], "voxel_count_abs_diff_sum": differing,
            "pass": res["label_image_sha256"] == ref["label_image_sha256"] and differing == 0}


def _totalseg_bad(ref):
    ref["voxel_counts"]["liver"] += 1


def _rad_dino(doc, ref):
    got, want = doc["result"]["cls"], ref["cls"]["values"]
    dot = sum(a * b for a, b in zip(got, want))
    cos = dot / (math.sqrt(sum(a * a for a in got)) * math.sqrt(sum(b * b for b in want)))
    max_abs = max(abs(a - b) for a, b in zip(got, want))
    p_err = abs(doc["result"]["probe"]["p_pneumonia"] - ref["probe"]["p_pneumonia"])
    return {"cls_cosine": cos, "cls_max_abs": max_abs, "p_pneumonia_abs_err": p_err,
            "pass": len(got) == len(want) == 768 and cos >= 0.99999 and max_abs <= 1e-4 and p_err <= 1e-5}


def _rad_dino_bad(ref):
    ref["cls"]["values"] = [v + 1e-3 for v in ref["cls"]["values"]]


def _medgemma(doc, ref):
    res = doc["result"]
    return {"text": res["text"], "text_ref": ref["text"], "token_ids_equal": res["token_ids"] == ref["token_ids"],
            "pass": res["text"] == ref["text"] and res["token_ids"] == ref["token_ids"]}


def _medgemma_bad(ref):
    ref["token_ids"] = list(ref["token_ids"])[:-1] + [0]


def _nnunet(doc, ref):
    res = doc["result"]
    return {"label_image_sha256_equal": res["label_image_sha256"] == ref["label_image_sha256"],
            "voxel_counts": res["voxel_counts"], "voxel_counts_ref": ref["voxel_counts"],
            "pass": res["label_image_sha256"] == ref["label_image_sha256"] and res["voxel_counts"] == ref["voxel_counts"]}


def _nnunet_bad(ref):
    ref["voxel_counts"] = {k: v + 1 for k, v in ref["voxel_counts"].items()}


def rle_bits(rle: dict) -> bytes:
    """The port's row-major run-length mask (0-run first) as one 0/1 byte per pixel, the bytes its mask_sha256 hashes."""
    return b"".join(bytes([i % 2]) * n for i, n in enumerate(rle["counts"]))


def dice(a: bytes, b: bytes) -> float:
    inter, total = sum(x & y for x, y in zip(a, b)), sum(a) + sum(b)
    return 1.0 if total == 0 else 2 * inter / total


def _medsam_tt(doc, ref):
    m, g = doc["result"]["masks"][0], ref["gates"]
    d, iou_err = dice(rle_bits(m["mask_rle"]), ref["mask_bits"]), abs(m["iou_pred"] - ref["iou_pred"])
    return {"mask_dice_vs_fp32": d, "iou_pred_abs_err_vs_fp32": iou_err, "gates": g,
            "pass": d >= g["sample.mask_dice_vs_fp32"] and iou_err <= g["sample.iou_pred_abs_err_vs_fp32"]}


def _medsam_tt_bad(ref):
    """The fp32 mask moved by a quarter of the image (128 rows of a 512 x 512 slice)."""
    bits, k = ref["mask_bits"], len(ref["mask_bits"]) // 4
    return {**ref, "mask_bits": bits[k:] + bits[:k]}


def _cosine(a, b) -> float:
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def _rad_dino_tt(doc, ref):
    got, g = doc["result"], ref["gates"]
    cos = _cosine(got["cls"], ref["cls"]["values"])
    p_err = abs(got["probe"]["p_pneumonia"] - ref["probe"]["p_pneumonia"])
    return {"cls_cosine": cos, "p_pneumonia_abs_err": p_err, "gates": g,
            "pass": len(got["cls"]) == 768 and cos >= g["sample.cls_cosine"] and p_err <= g["sample.p_pneumonia_abs_err"]}


def _rad_dino_tt_bad(ref):
    """The other shipped sample's fp32 reference."""
    return {**ref, **ref["other"]}


DEVICE_CHECKS = {"medsam": (_medsam_tt, _medsam_tt_bad), "rad-dino": (_rad_dino_tt, _rad_dino_tt_bad)}


def _sample_gates(entry, port: Path, names) -> dict:
    pkg = entry.import_path.split(":")[0].split(".")[0]
    gates = json.loads((port / "code" / pkg / "tests" / "test_e2e_device.gates.json").read_text())["gates"]
    return {n: gates[n]["threshold"] for n in names}


def device_reference(entry, port: Path, ref_file: Path) -> dict:
    """What a device output is scored against: the port's fp32 reference plus its frozen sample gates."""
    ref = json.loads(ref_file.read_text())
    if entry.key == "medsam":
        # The fp32 mask itself: tt-med's own cpu_fp32 run, accepted only if it hashes to the port's reference.
        cpu = json.loads((REPO / "docs" / "evidence" / "smoke" / "medsam.cpu_fp32.json").read_text())
        m = cpu["result"]["masks"][0]
        bits = rle_bits(m["mask_rle"])
        if hashlib.sha256(bits).hexdigest() != ref["reference"]["mask_sha256"]:
            raise SystemExit("medsam: docs/evidence/smoke/medsam.cpu_fp32.json does not hash to the port reference")
        return {"mask_bits": bits, "iou_pred": ref["reference"]["iou_pred"],
                "gates": _sample_gates(entry, port, ("sample.mask_dice_vs_fp32", "sample.iou_pred_abs_err_vs_fp32"))}
    if entry.key == "rad-dino":
        other = json.loads(ref_file.with_name("cxr_pneumonia.reference.json").read_text())
        return {**ref, "other": {"cls": other["cls"], "probe": other["probe"]},
                "gates": _sample_gates(entry, port, ("sample.cls_cosine", "sample.p_pneumonia_abs_err"))}
    raise SystemExit(f"no device check for {entry.key}")


CHECKS = {"medsam": (_medsam, _medsam_bad), "totalseg": (_totalseg, _totalseg_bad),
          "rad-dino": (_rad_dino, _rad_dino_bad), "medgemma": (_medgemma, _medgemma_bad),
          "nnunet-resenc": (_nnunet, _nnunet_bad)}


def _rel(path: Path) -> str:
    """A repo-relative path when the file is inside the repo (the CLI runs with cwd=REPO)."""
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def scrub(text: str, ports: Path) -> str:
    """Host paths out of committed evidence: the repo becomes '.', the ports root '$TT_MED_PORTS_ROOT', home '~'."""
    for path, name in ((REPO, "."), (ports, "$TT_MED_PORTS_ROOT"), (Path.home(), "~")):
        text = text.replace(str(path.resolve()) + "/", name + "/").replace(str(path.resolve()), name)
    return text


def _command(entry, port: Path, backend: str, profile: str | None, out: Path) -> tuple[list[str], Path]:
    exe = Path(sys.executable).with_name("tt-med")
    cli = [_rel(exe)] if exe.is_file() else [_rel(Path(sys.executable)), "-m", "tt_med.cli"]
    cmd = [*cli, entry.task, "--model", entry.key, "--input", "sample", "--backend", backend, "--out", _rel(out)]
    if profile:
        cmd += ["--profile", profile]
    sample = port / entry.sample
    ref = sample.with_name(sample.name.removesuffix(".nii.gz").removesuffix(sample.suffix) + ".reference.json")
    if entry.key == "medgemma":
        spec = json.loads(sample.with_name(sample.stem + ".request.json").read_text())
        cmd += ["--prompt", spec["prompt"], "--system", spec["system"], "--max-new-tokens", str(spec["max_new_tokens"])]
    if entry.key == "totalseg":
        cmd += ["--variant", "total/fast"]
    if entry.key == "nnunet-resenc":
        ref = sample.with_name("sample.reference.json")
    return cmd, ref


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(CHECKS))
    ap.add_argument("--backend", default="cpu_fp32", choices=["cpu_fp32", "tt"])
    ap.add_argument("--profile", choices=["fast", "accurate"], help="default: the card's")
    ap.add_argument("--out-dir", default="docs/evidence/smoke")
    args = ap.parse_args()
    if args.backend == "tt" and args.model not in DEVICE_CHECKS:
        ap.error(f"no device check for {args.model}; device checks: {sorted(DEVICE_CHECKS)}")
    entry = load_registry()[args.model]
    port = port_dir(entry)
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = ".".join(filter(None, (entry.key, args.backend, args.profile)))
    out = out_dir / f"{stem}.json"
    cmd, ref_file = _command(entry, port, args.backend, args.profile, out)
    env = {**os.environ, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4")}
    # Both clocks: the first medgemma run reported perf_counter 31.6 s for a run whose files span 135 s.
    t0, p0 = time.time(), time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=REPO)
    wall, perf = time.time() - t0, time.perf_counter() - p0
    sys.stderr.write(scrub(proc.stderr[-4000:], port.parent))
    check, bad = (DEVICE_CHECKS if args.backend == "tt" else CHECKS)[entry.key]
    report = {"model": entry.key, "backend": args.backend, "profile": args.profile, "command": cmd, "exit": proc.returncode,
              "wall_s_host": round(wall, 1), "perf_counter_s": round(perf, 1), "omp_num_threads": env["OMP_NUM_THREADS"],
              "reference": str(ref_file.relative_to(port.parent))}
    if proc.returncode == 0:
        doc = json.loads(out.read_text())
        ref = device_reference(entry, port, ref_file) if args.backend == "tt" else json.loads(ref_file.read_text())
        report["check"] = check(doc, ref)
        wrong = copy.deepcopy(ref)
        wrong = bad(wrong) or wrong
        report["negative_control"] = check(doc, wrong)
        ok = report["check"]["pass"] and not report["negative_control"]["pass"]
    else:
        ok = False
    report["result"] = "PASS" if ok else "FAIL"
    (out_dir / f"{stem}.check.json").write_text(scrub(json.dumps(report, indent=1), port.parent) + "\n")
    if out.is_file():
        out.write_text(scrub(out.read_text(), port.parent))
    summary = {k: v for k, v in (report.get("check") or {}).items() if k not in ("pass", "gates")}
    print(f"{report['result']} {entry.key} backend={args.backend} profile={args.profile} exit={proc.returncode} wall_s_host={wall:.1f} "
          f"{json.dumps(summary)} negative_control_fails={not (report.get('negative_control') or {}).get('pass', True)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
