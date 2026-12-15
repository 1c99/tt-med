import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _smoke():
    import importlib.util
    spec = importlib.util.spec_from_file_location("smoke", REPO / "scripts" / "smoke.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_smoke_all_exits_nonzero_when_a_smoke_fails(tmp_path):
    env = {**os.environ, "SMOKE_DIR": str(tmp_path)}
    p = subprocess.run(["bash", "scripts/smoke_all.sh", "no-such-model"], cwd=REPO, env=env,
                       capture_output=True, text=True, timeout=60)
    assert (tmp_path / "no-such-model.cpu_fp32.exit").read_text().strip() != "0"
    assert p.returncode != 0, p.stdout + p.stderr


def test_committed_evidence_has_no_host_paths():
    home = str(Path.home())
    leaks = [p.name for p in (REPO / "docs" / "evidence").rglob("*") if p.is_file() and home in p.read_text()]
    assert not leaks


def test_scrub_replaces_repo_ports_and_home():
    mod = _smoke()
    ports = REPO.parent / "ports"
    text = f"{REPO}/docs/x.json {ports}/medsam-p150/s.png {Path.home()}/.cache/w"
    assert mod.scrub(text, ports) == "./docs/x.json $TT_MED_PORTS_ROOT/medsam-p150/s.png ~/.cache/w"


def test_nnunet_check_passes_its_reference_and_fails_the_negative_control():
    import copy
    mod = _smoke()
    check, bad = mod.CHECKS["nnunet-resenc"]
    ref = {"label_image_sha256": "ab", "voxel_counts": {"spleen": 5}}
    doc = {"result": {"label_image_sha256": "ab", "voxel_counts": {"spleen": 5}}}
    wrong = copy.deepcopy(ref)
    bad(wrong)
    assert check(doc, ref)["pass"] and not check(doc, wrong)["pass"]


def _rle(bits: list[int]) -> dict:
    counts, cur, n = [], 0, 0
    for b in bits:
        if b != cur:
            counts.append(n)
            cur, n = b, 0
        n += 1
    counts.append(n)
    return {"size": [1, len(bits)], "order": "C", "counts": counts}


def test_rle_decode_matches_the_port_mask_hash():
    import hashlib
    mod = _smoke()
    bits = [0, 0, 1, 1, 1, 0, 1]
    assert mod.rle_bits(_rle(bits)) == bytes(bits)
    assert hashlib.sha256(mod.rle_bits(_rle(bits))).hexdigest() == hashlib.sha256(bytes(bits)).hexdigest()
    assert mod.dice(bytes(bits), bytes(bits)) == 1.0 and mod.dice(bytes([1, 0]), bytes([0, 1])) == 0.0


def test_device_checks_use_the_port_gates_and_fail_their_negative_control():
    mod = _smoke()
    gates = {"sample.mask_dice_vs_fp32": 0.99, "sample.iou_pred_abs_err_vs_fp32": 0.02}
    fp32 = [0] * 40 + [1] * 200 + [0] * 60
    ref = {"mask_bits": bytes(fp32), "iou_pred": 0.5, "gates": gates}
    near = fp32[:]
    near[40] = 0
    doc = {"result": {"masks": [{"mask_rle": _rle(near), "iou_pred": 0.51}]}}
    check, bad = mod.DEVICE_CHECKS["medsam"]
    got = check(doc, ref)
    assert got["pass"] and 0.98 < got["mask_dice_vs_fp32"] < 1.0
    assert not check(doc, bad(ref))["pass"]
    assert not check({"result": {"masks": [{"mask_rle": _rle(near), "iou_pred": 0.6}]}}, ref)["pass"]


def test_rad_dino_device_check_scores_cosine_and_probe_against_the_gates():
    mod = _smoke()
    gates = {"sample.cls_cosine": 0.999, "sample.p_pneumonia_abs_err": 0.05}
    want = [1.0] * 768
    ref = {"cls": {"values": want}, "probe": {"p_pneumonia": 0.9}, "gates": gates,
           "other": {"cls": {"values": [(-1.0) ** i for i in range(768)]}, "probe": {"p_pneumonia": 0.9}}}
    doc = {"result": {"cls": [1.0] * 767 + [0.99], "probe": {"p_pneumonia": 0.91}}}
    check, bad = mod.DEVICE_CHECKS["rad-dino"]
    assert check(doc, ref)["pass"]
    assert not check(doc, bad(ref))["pass"]
