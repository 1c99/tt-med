import contextlib
import ctypes
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tt_med import cli
from tt_med.registry import load_registry

CALLS: list = []


class _Out:
    def __init__(self, payload):
        self.payload = payload
        self.actions = {"psm1_pose": np.ones((2, 3), np.float32)}
        self.seed = payload.get("seed", 0)

    def to_dict(self, **kw):
        return {**self.payload, **({"to_dict_kw": kw} if kw else {})}

    def save(self, path):
        Path(path).write_bytes(b"seg")


class FakeModel:
    def __init__(self, **kw):
        self.kw = kw
        self.info = {"backend": kw.get("backend") or "tt", "profile": kw.get("profile") or "fast"}

    @classmethod
    def from_pretrained(cls, **kw):
        CALLS.append(("from_pretrained", kw, dict(os.environ)))
        return cls(**kw)

    @classmethod
    @contextlib.contextmanager
    def open(cls, weights_dir, profile=None, trace=True):
        CALLS.append(("open", {"weights_dir": weights_dir, "profile": profile}))
        try:
            yield cls(profile=profile)
        finally:
            CALLS.append(("close",))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        CALLS.append(("close",))

    def __call__(self, *args, **kw):
        CALLS.append(("call", args, kw))
        return _Out({"args": [str(a)[:40] for a in args], "kw": {k: str(v) for k, v in kw.items()},
                     "seed": kw.get("seed", 0)})

    def chat(self, messages, max_tokens=128):
        CALLS.append(("chat", messages, max_tokens))
        return {"text": "ok", "completion_tokens": 1}

    def reset(self, image, seed=1):
        CALLS.append(("reset", image.shape, image.dtype, seed))
        return image

    def step(self, actions):
        CALLS.append(("step", actions.shape, actions.dtype))
        return np.zeros((9, 4, 6, 3), np.uint8)


class FakeTile:
    """A port built with __init__(backend, profile, device): no from_pretrained, no context manager, no device_id."""

    def __init__(self, backend="tt", profile="fast", device=None):
        CALLS.append(("init", {"backend": backend, "profile": profile, "device": device}))
        self.backend, self.profile = backend, profile

    def embed_tiles(self, tiles):
        CALLS.append(("embed_tiles", [(t.shape, t.dtype) for t in tiles]))
        return np.full((len(tiles), 4), 0.5, np.float32)


def _reg():
    base = {"modality": "m", "licence": "L", "licence_url": "u", "sample_licence": "S", "port": "p",
            "status": "runs-on-p150", "evidence": "ev/"}
    return load_registry(entries=[
        {**base, "key": "boxes", "import": "x:Y", "task": "segment", "adapter": "segment_boxes", "sample": "s.png"},
        {**base, "key": "vol", "import": "x:Y", "task": "segment", "adapter": "segment_volume", "sample": "s.nii.gz",
         "parity": "fast GAP", "status": "runs-on-p150-with-gaps", "gaps": ["fast gate miss"],
         "gates": {"passed": 3, "total": 4}, "speed": "1.0 s per volume", "headline": "1.0 s per volume; Dice 0.9",
         "options": {"variants_file": "variants.json"}},
        {**base, "key": "xray", "import": "x:Y", "task": "segment", "adapter": "segment_xray", "sample": "s.png"},
        {**base, "key": "emb", "import": "x:Y", "task": "embed", "adapter": "embed_image", "sample": "s.png"},
        {**base, "key": "tile", "import": "x:Y", "task": "embed", "adapter": "embed_tile", "sample": "s.png",
         "load": {"kind": "init", "backends": {"cpu_fp32": "cpu", "tt": "tt"}}},
        {**base, "key": "tiledev", "import": "x:Y", "task": "embed", "adapter": "embed_tile", "sample": "s.png",
         "load": {"kind": "init", "backends": {"cpu_fp32": "cpu", "tt": "tt"}, "device": "x.dev:open_p150"}},
        {**base, "key": "vlm", "import": "x:Y", "task": "describe", "adapter": "describe_image", "sample": "s.png",
         "gated": True, "load": {"env": {"TT_MED_TEST_CHECKPOINT": "b"}}},
        {**base, "key": "pol", "import": "x:Y", "task": "policy", "adapter": "policy_request", "sample": "s.json"},
        {**base, "key": "wm", "import": "x:Y", "task": "worldmodel", "adapter": "worldmodel_rollout",
         "sample": "s.json"},
        {**base, "key": "llm", "import": "x:Y", "task": "llm", "adapter": "llm_chat", "domain": "general",
         "load": {"kind": "open", "backends": {"tt": None}},
         "v2_record": {"verdict": "FAIL", "scored": "2026-12-17", "passed": 8, "total": 12}},
        {**base, "key": "pub", "import": "x:Y", "task": "embed", "adapter": "embed_image", "sample": "s.png",
         "validation": "published", "accuracy": {"verdict": "FAIL", "scored": "2026-12-15",
                                                 "results": "packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json",
                                                 "accurate": {"PASS": 9}, "fast": {"PASS": 7, "FAIL": 2}}},
        {**base, "key": "wip", "task": "segment", "status": "in-progress", "blocked_on": "no from_pretrained yet"},
        {**base, "key": "cellx", "task": "cell", "status": "in-progress", "blocked_on": "no card yet"},
    ])


@pytest.fixture
def run(tmp_path, capsys, monkeypatch):
    CALLS.clear()
    monkeypatch.setenv("TT_MED_TEST_CHECKPOINT", "")
    monkeypatch.delenv("TT_MED_TEST_CHECKPOINT")
    monkeypatch.setenv("TT_MED_PORTS_ROOT", str(tmp_path / "no-ports"))
    img = tmp_path / "img.png"
    Image.new("RGB", (224, 224), (10, 20, 30)).save(img)

    def _run(*argv):
        argv = [a.replace("IMG", str(img)).replace("TMP", str(tmp_path)) for a in argv]
        rc = cli.main(list(argv), registry=_reg(),
                      loader=lambda entry: FakeTile if entry.load.kind == "init" else FakeModel)
        cap = capsys.readouterr()
        return rc, cap.out, cap.err

    _run.tmp = tmp_path
    _run.img = img
    return _run


@pytest.fixture
def ports(run, monkeypatch):
    """A ports root holding the fake 'p' port with its served-variant list."""
    port = run.tmp / "ports" / "p"
    port.mkdir(parents=True)
    (port / "variants.json").write_text(json.dumps({"variants": [{"name": "total/fast"}, {"name": "total/fastest"}]}))
    monkeypatch.setenv("TT_MED_PORTS_ROOT", str(run.tmp / "ports"))
    return port


def _calls(kind):
    return [c for c in CALLS if c[0] == kind]


def test_embed_dispatches_backend_and_profile(run):
    rc, out, _ = run("embed", "--model", "emb", "--input", "IMG", "--backend", "cpu_fp32", "--profile", "accurate")
    assert rc == 0
    doc = json.loads(out)
    assert doc["model"] == "emb" and doc["task"] == "embed"
    assert doc["backend"] == "cpu_fp32" and doc["profile"] == "accurate"
    assert "not a medical device" in doc["notice"].lower()
    kw = CALLS[0][1]
    assert kw["backend"] == "cpu_fp32" and kw["profile"] == "accurate"
    assert CALLS[-1] == ("close",)


def test_backend_and_profile_are_left_to_the_port_without_a_card(run):
    rc, _, _ = run("embed", "--model", "emb", "--input", "IMG")
    assert rc == 0 and "backend" not in CALLS[0][1] and "profile" not in CALLS[0][1]


def test_profile_defaults_to_the_card_default_profile(run, ports):
    (ports / "tt-model.yaml").write_text("serve_profiles: [{name: fast}, {name: accurate}]\ndefault_profile: accurate\n")
    rc, out, _ = run("embed", "--model", "emb", "--input", "IMG")
    assert rc == 0 and CALLS[0][1]["profile"] == "accurate" and json.loads(out)["profile"] == "accurate"


@pytest.mark.parametrize("flag, value", [("--backend", "gpu"), ("--profile", "medium")])
def test_bad_backend_or_profile_is_a_usage_error(run, flag, value):
    with pytest.raises(SystemExit) as e:
        run("embed", "--model", "emb", "--input", "IMG", flag, value)
    assert e.value.code == 2 and not CALLS


def test_model_of_another_task_is_refused_before_loading(run):
    rc, _, err = run("embed", "--model", "vlm", "--input", "IMG")
    assert rc == 2 and "describe" in err and not CALLS


def test_unknown_model_is_refused(run):
    rc, _, err = run("embed", "--model", "nope", "--input", "IMG")
    assert rc == 2 and "known" in err and not CALLS


def test_missing_input_file_is_refused_before_loading(run):
    rc, _, err = run("embed", "--model", "emb", "--input", "/no/such.png")
    assert rc == 2 and "not found" in err and not CALLS


def test_segment_boxes_passes_boxes(run):
    rc, out, _ = run("segment", "--model", "boxes", "--input", "IMG", "--box", "1,2,30,40", "--box", "5,6,7,8")
    assert rc == 0
    assert _calls("call")[0][1][1] == [[1.0, 2.0, 30.0, 40.0], [5.0, 6.0, 7.0, 8.0]]


def test_segment_boxes_without_box_or_sidecar_is_refused(run):
    rc, _, err = run("segment", "--model", "boxes", "--input", "IMG")
    assert rc == 2 and "--box" in err and not CALLS


def test_segment_boxes_reads_the_sample_sidecar_box(run):
    (run.tmp / "img.reference.json").write_text(json.dumps({"box_xyxy": [1, 2, 3, 4]}))
    rc, _, _ = run("segment", "--model", "boxes", "--input", "IMG")
    assert rc == 0 and _calls("call")[0][1][1] == [[1.0, 2.0, 3.0, 4.0]]


@pytest.mark.parametrize("box", ["1,2,3", "a,b,c,d", "5,2,3,4"])
def test_malformed_box_is_a_usage_error(run, box):
    with pytest.raises(SystemExit) as e:
        run("segment", "--model", "boxes", "--input", "IMG", "--box", box)
    assert e.value.code == 2


def test_segment_volume_passes_variant_and_writes_label_map(run, ports):
    seg = run.tmp / "o" / "seg.nii.gz"
    rc, out, _ = run("segment", "--model", "vol", "--input", "IMG", "--variant", "total/fast", "--seg-out", str(seg))
    assert rc == 0 and seg.read_bytes() == b"seg"
    doc = json.loads(out)
    assert doc["result"]["segmentation_file"] == str(seg)
    assert doc["result"]["to_dict_kw"] == {"include_segmentation": False}
    assert _calls("call")[0][2] == {"variant": "total/fast"}


def test_segment_xray_sends_the_file_bytes(run):
    rc, out, _ = run("segment", "--model", "xray", "--input", "IMG")
    sent = _calls("call")[0][1][0]
    assert rc == 0 and isinstance(sent, bytes) and sent == run.img.read_bytes()


def test_describe_passes_prompt_image_and_options(run):
    rc, out, _ = run("describe", "--model", "vlm", "--input", "IMG", "--prompt", "what?", "--system", "sys",
                     "--max-new-tokens", "8")
    assert rc == 0
    call = _calls("call")[0]
    assert call[1] == ("what?",) and call[2]["system"] == "sys" and call[2]["max_new_tokens"] == 8
    assert call[2]["image"].endswith("img.png")


def test_describe_requires_prompt(run):
    with pytest.raises(SystemExit) as e:
        run("describe", "--model", "vlm", "--input", "IMG")
    assert e.value.code == 2


def test_entry_env_selects_the_checkpoint_before_the_port_loads(run):
    rc, _, _ = run("describe", "--model", "vlm", "--input", "IMG", "--prompt", "q")
    assert rc == 0 and _calls("from_pretrained")[0][2].get("TT_MED_TEST_CHECKPOINT") == "b"


def test_out_file_receives_the_json(run):
    out_file = run.tmp / "r" / "out.json"
    rc, out, _ = run("embed", "--model", "emb", "--input", "IMG", "--out", str(out_file))
    assert rc == 0 and json.loads(out_file.read_text())["model"] == "emb"


def test_no_warmup_device_and_weights_dir_reach_from_pretrained(run):
    run("embed", "--model", "emb", "--input", "IMG", "--no-warmup", "--device-id", "3", "--weights-dir", "/w")
    kw = CALLS[0][1]
    assert kw["warmup"] is False and kw["device_id"] == 3 and kw["weights_dir"] == "/w"


def test_embed_tile_builds_an_init_port_with_its_backend_name(run):
    rc, out, _ = run("embed", "--model", "tile", "--input", "IMG", "--backend", "cpu_fp32", "--profile", "fast")
    assert rc == 0 and CALLS[0] == ("init", {"backend": "cpu", "profile": "fast", "device": None})
    assert _calls("embed_tiles")[0][1] == [((224, 224, 3), np.dtype("uint8"))]
    assert json.loads(out)["result"] == {"embedding": [0.5] * 4, "dim": 4}


def test_embed_tile_refuses_an_image_that_is_not_a_224_tile(run):
    big = run.tmp / "big.png"
    Image.new("RGB", (300, 224)).save(big)
    rc, _, err = run("embed", "--model", "tile", "--input", str(big))
    assert rc == 2 and "224" in err and not CALLS


def test_a_load_flag_the_port_does_not_take_is_refused_before_it_is_built(run):
    rc, _, err = run("embed", "--model", "tile", "--input", "IMG", "--device-id", "1")
    assert rc == 2 and "--device-id" in err and "tile" in err and not CALLS


def test_a_backend_the_port_does_not_offer_is_refused(run):
    rc, _, err = run("llm", "--model", "llm", "--prompt", "hi", "--backend", "cpu_fp32", "--weights-dir", "/w")
    assert rc == 2 and "cpu_fp32" in err and "tt" in err and not CALLS


def test_llm_chat_opens_the_port_and_sends_messages(run):
    rc, out, _ = run("llm", "--model", "llm", "--prompt", "hi", "--system", "be brief", "--max-new-tokens", "5",
                     "--weights-dir", "/w", "--backend", "tt")
    assert rc == 0, out
    assert CALLS[0] == ("open", {"weights_dir": "/w", "profile": None})
    assert _calls("chat")[0][1:] == ([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}], 5)
    assert json.loads(out)["result"]["text"] == "ok" and CALLS[-1] == ("close",)


def test_llm_without_a_required_load_argument_names_the_flag(run):
    rc, _, err = run("llm", "--model", "llm", "--prompt", "hi")
    assert rc == 2 and "--weights-dir" in err and not CALLS


def _policy_request(tmp: Path, **over) -> Path:
    Image.new("RGB", (8, 6), (1, 2, 3)).save(tmp / "frame.png")
    req = {"images": {"camera_left": "frame.png"}, "state": {"psm1_joints": [0.1, 0.2]},
           "instruction": "debride", "seed": 3, **over}
    (tmp / "req.json").write_text(json.dumps(req))
    return tmp / "req.json"


def test_policy_reads_the_request_and_returns_the_action_chunk(run):
    _policy_request(run.tmp)
    rc, out, _ = run("policy", "--model", "pol", "--input", "TMP/req.json")
    assert rc == 0, out
    (frames, state, instruction), kw = _calls("call")[0][1], _calls("call")[0][2]
    assert frames["camera_left"].shape == (6, 8, 3) and frames["camera_left"].dtype == np.uint8
    assert state["psm1_joints"].dtype == np.float32 and instruction == "debride" and kw == {"seed": 3}
    assert json.loads(out)["result"]["actions"] == {"psm1_pose": [[1.0] * 3] * 2}


@pytest.mark.parametrize("over, word", [({"instruction": " "}, "instruction"),
                                        ({"images": {"camera_left": "missing.png"}}, "missing.png"),
                                        ({"state": {"psm1_joints": ["x"]}}, "state")])
def test_bad_policy_request_is_refused_before_loading(run, over, word):
    _policy_request(run.tmp, **over)
    rc, _, err = run("policy", "--model", "pol", "--input", "TMP/req.json")
    assert rc == 2 and word in err and not CALLS


def test_worldmodel_resets_on_the_frame_and_steps_the_actions(run):
    Image.new("RGB", (16, 8)).save(run.tmp / "f.png")
    (run.tmp / "wm.json").write_text(json.dumps({"frame": "f.png", "seed": 7, "actions": [[0.0] * 44] * 8}))
    frames = run.tmp / "o" / "frames.npy"
    rc, out, _ = run("worldmodel", "--model", "wm", "--input", "TMP/wm.json", "--frames-out", str(frames))
    assert rc == 0, out
    assert _calls("reset")[0][1:] == ((8, 16, 3), np.dtype("uint8"), 7)
    assert _calls("step")[0][1] == (8, 44)
    assert np.load(frames).shape == (9, 4, 6, 3)
    assert json.loads(out)["result"] == {"frames": 9, "frame_shape": [4, 6, 3], "seed": 7,
                                         "frames_file": str(frames)}


def test_sample_input_resolves_inside_the_port(run, ports):
    port = ports
    Image.new("RGB", (4, 4)).save(port / "s.png")
    rc, out, _ = run("embed", "--model", "emb", "--input", "sample")
    assert rc == 0 and json.loads(out)["input"] == str(port / "s.png")


def test_model_error_is_reported_with_exit_1(run, monkeypatch):
    def boom(*a, **k):
        raise FloatingPointError("non-finite output: cls")
    monkeypatch.setattr(FakeModel, "__call__", boom)
    rc, _, err = run("embed", "--model", "emb", "--input", "IMG")
    assert rc == 1 and "non-finite" in err


def test_list_prints_every_model_with_status_and_no_host_path(run):
    rc, out, _ = run("list", "--json")
    rows = json.loads(out)
    assert rc == 0 and [r["model"] for r in rows] == [
        "boxes", "vol", "xray", "emb", "tile", "tiledev", "vlm", "pol", "wm", "llm", "pub", "wip", "cellx"]
    by = {r["model"]: r for r in rows}
    assert by["vlm"]["gated"] is True and by["llm"]["domain"] == "general"
    assert by["vol"]["status"] == "Runs on p150a" and by["emb"]["status"] == "Runs on p150a"
    assert by["vol"]["speed"] == "1.0 s per volume" and "coming soon" in by["vol"]["validation"]
    assert not any(k in r for r in rows for k in ("parity", "gaps", "headline"))
    assert all(r["port"] == "p" for r in rows)
    assert [r["model"] for r in rows if "accuracy" in r] == ["pub"]


def test_v2_accuracy_shows_only_for_published_entries(run):
    """Release v0.2: the accuracy check v2 result shows on an entry with validation: published, in list --json, info,
    the text list and the README table; a scored entry whose rows are not published (v2_record) shows its verdict and
    pass count; an entry with neither reads "in progress" and keeps the coming-soon note."""
    by = {r["model"]: r for r in json.loads(run("list", "--json")[1])}
    assert by["pub"]["accuracy"] == {"check": "v2", "verdict": "FAIL", "scored": "2026-12-15",
                                     "results": "p/packaging/evidence/p150/wavefive-r7-9700x/cleanroom-v2/results.json",
                                     "accurate": {"PASS": 9}, "fast": {"PASS": 7, "FAIL": 2}}
    assert "validation" not in by["pub"] and by["pub"]["status"] == "Runs on p150a"
    assert "accuracy" not in by["emb"] and "coming soon" in by["emb"]["validation"]
    info = json.loads(run("info", "--model", "pub")[1])
    assert info["accuracy"]["verdict"] == "FAIL" and info["accuracy"]["fast"] == {"PASS": 7, "FAIL": 2}
    assert "accuracy" not in json.loads(run("info", "--model", "emb")[1])
    text = run("list")[1].splitlines()
    assert "FAIL" in next(ln for ln in text if ln.startswith("pub "))
    assert "in progress" in next(ln for ln in text if ln.startswith("emb "))
    table = cli.markdown_table(_reg()).splitlines()
    assert table[0] == ("| model | modality | task | status | accuracy check v2 | `accurate` rows | `fast` rows | "
                        "speed on p150a |")
    pub = next(ln for ln in table if "`pub`" in ln)
    assert "| Runs on p150a | [FAIL](https://github.com/1c99/" in pub and "/blob/main/docs/ACCURACY.md) | 9 PASS | 7 PASS, 2 FAIL |" in pub
    assert "| in progress | in progress | in progress |" in next(ln for ln in table if "`emb`" in ln)
    unpublished = "FAIL: 8 of 12 rows pass (4 fail), results not published yet"
    assert f"| {unpublished} | not published | not published |" in next(ln for ln in table if "`llm`" in ln)
    assert unpublished in next(ln for ln in text if ln.startswith("llm "))
    assert by["llm"]["v2_record"] == {"verdict": "FAIL", "scored": "2026-12-17", "passed": 8, "total": 12}
    assert "accuracy" not in by["llm"] and unpublished in by["llm"]["validation"]
    assert "coming soon" not in by["llm"]["validation"]


def test_list_shows_verdicts_and_gaps_only_once_validation_is_published(run, monkeypatch):
    monkeypatch.setattr(cli, "validation_state", lambda: "published")
    rc, out, _ = run("list", "--json")
    by = {r["model"]: r for r in json.loads(out)}
    assert rc == 0 and by["vol"]["status"] == "PARTIAL (3/4 gates)" and by["emb"]["status"] == "PASS"
    assert by["vol"]["parity"] == "fast GAP" and by["vol"]["gaps"] == ["fast gate miss"]
    assert by["vol"]["headline"] == "1.0 s per volume; Dice 0.9" and "validation" not in by["vol"]


def test_list_json_shows_the_in_progress_entry_and_blocker(run):
    rows = {r["model"]: r for r in json.loads(run("list", "--json")[1])}
    assert rows["wip"]["runnable"] is False and rows["wip"]["status"] == "In progress"
    assert rows["wip"]["blocked_on"] == "no from_pretrained yet" and rows["emb"]["runnable"] is True


@pytest.mark.parametrize("cmd", ["segment", "cell"])
def test_in_progress_model_is_refused_before_anything_loads(run, cmd):
    model = "wip" if cmd == "segment" else "cellx"
    argv = [cmd, "--model", model] + (["--input", "sample"] if cmd == "segment" else [])
    rc, out, err = run(*argv)
    assert rc == 2 and out == "" and CALLS == []
    assert f"{model!r} cannot run in tt-med yet" in err and f"tt-med info --model {model}" in err


def test_info_prints_one_model_row(run):
    rc, out, _ = run("info", "--model", "wip")
    row = json.loads(out)
    assert rc == 0 and row["model"] == "wip" and row["status"] == "In progress" and row["licence"] == "L"
    assert run("info", "--model", "emb")[0] == 0


def test_info_on_an_unknown_model_is_refused(run):
    rc, _, err = run("info", "--model", "nope")
    assert rc == 2 and "unknown model" in err


def test_segment_volume_builds_the_requested_variant_only(run, ports):
    rc, _, _ = run("segment", "--model", "vol", "--input", "IMG", "--variant", "total/fastest")
    kw = CALLS[0][1]
    assert rc == 0 and kw["variant"] == "total/fastest" and kw["preload"] == ["total/fastest"]


def test_segment_volume_without_variant_leaves_the_port_default(run, ports):
    rc, _, _ = run("segment", "--model", "vol", "--input", "IMG")
    assert rc == 0 and "variant" not in CALLS[0][1] and "preload" not in CALLS[0][1]


def test_unknown_variant_is_refused_before_loading(run, ports):
    rc, _, err = run("segment", "--model", "vol", "--input", "IMG", "--variant", "total/nope")
    assert rc == 2 and "total/nope" in err and "total/fast" in err and not CALLS


def test_variants_file_keyed_by_name_is_read(run, ports):
    (ports / "variants.json").write_text(json.dumps({"default": "a", "variants": {"a": {}, "b": {}}}))
    rc, _, err = run("segment", "--model", "vol", "--input", "IMG", "--variant", "c")
    assert rc == 2 and "known: a, b" in err
    assert run("segment", "--model", "vol", "--input", "IMG", "--variant", "b")[0] == 0


@pytest.mark.parametrize("model, extra, flag", [
    ("boxes", ["--box", "1,2,3,4", "--variant", "total/fast"], "--variant"),
    ("boxes", ["--box", "1,2,3,4", "--seg-out", "o.nii.gz"], "--seg-out"),
    ("vol", ["--box", "1,2,3,4"], "--box"),
    ("xray", ["--variant", "total/fast"], "--variant"),
])
def test_a_flag_the_model_ignores_is_refused_before_loading(run, ports, model, extra, flag):
    rc, _, err = run("segment", "--model", model, "--input", "IMG", *extra)
    assert rc == 2 and flag in err and model in err and not CALLS


@pytest.mark.parametrize("n", ["0", "-3"])
def test_non_positive_max_new_tokens_is_refused(run, n):
    rc, _, err = run("describe", "--model", "vlm", "--input", "IMG", "--prompt", "q", "--max-new-tokens", n)
    assert rc == 2 and "--max-new-tokens" in err and not CALLS


@pytest.mark.parametrize("sidecar", ["{not json", json.dumps({"box_xyxy": ["a", 2, 3, 4]}),
                                     json.dumps({"box_xyxy": [1, 2, 3]}), json.dumps({"box_xyxy": [5, 2, 3, 4]})])
def test_bad_sidecar_box_is_a_request_error(run, sidecar):
    (run.tmp / "img.reference.json").write_text(sidecar)
    rc, _, err = run("segment", "--model", "boxes", "--input", "IMG")
    assert rc == 2 and "img.reference.json" in err and not CALLS


def test_list_table_on_the_shipped_registry(ports_root, capsys):
    assert cli.main(["list"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    for key in load_registry():
        assert any(ln.startswith(key + " ") for ln in lines), key
    row = {k: next(ln for ln in lines if ln.startswith(k + " ")) for k in ("rad-dino", "flexray", "h-optimus-0",
                                                                          "medgemma-2", "cellgemma", "qwen4")}
    assert "Runs on p150a" in row["rad-dino"] and "Runs on p150a" in row["flexray"]
    assert "stand-in weights" in row["h-optimus-0"] and "Runs on p150a" in row["cellgemma"]
    assert "[gated]" in row["medgemma-2"] and "[general]" not in row["medgemma-2"]
    assert "[general]" in row["qwen4"] and "[non-commercial]" in row["flexray"]
    assert "[general]" in next(ln for ln in lines if ln.startswith("fast-foundationstereo "))
    # v1 labels never show; accuracy check v2 verdicts show only on the entries whose results are published.
    assert not any(w in out for w in ("PARTIAL", "GAP", "gate gaps", "implementation-parity.md"))
    reg = load_registry()
    table = out.split("\n\n", 1)[0].splitlines()[1:]
    for ln in table:
        key = ln.split()[0]
        verdict = re.search(r"\b(PASS|FAIL|NO-DATA|INCONCLUSIVE)\b", ln)
        result = reg[key].accuracy or reg[key].v2_record or reg[key].port_gate
        assert result and verdict and verdict.group(1) == result.verdict, ln   # every shipped entry has been scored
        assert ("not published" in ln) == (reg[key].v2_record is not None and not reg[key].v2_record.page), ln
        assert "in progress" not in ln, ln
    assert {e.key for e in reg.values() if e.status == "in-progress"} == set()
    assert "research use only" in out.lower() and "'not published' marks a scored result" in out
    assert "simulator only" not in out.lower()


def test_list_json_carries_the_card_licence_id(ports_root, capsys):
    assert cli.main(["list", "--json"]) == 0
    rows = {r["model"]: r for r in json.loads(capsys.readouterr().out)}
    assert rows["rad-dino"]["card_licence_id"] == "mit" and rows["medsam"]["card_licence_id"] == "apache-2.0"


@pytest.mark.parametrize("task, model", [("cell", "cellgemma"), ("stereo", "fast-foundationstereo")])
def test_shipped_registry_refuses_a_model_with_no_adapter(ports_root, capsys, task, model):
    called = []
    rc = cli.main([task, "--model", model], loader=lambda e: called.append(e))
    err = capsys.readouterr().err
    assert rc == 2 and called == [] and f"'{model}' cannot run in tt-med yet" in err


def test_info_says_medgemma_2_serves_the_gated_medgemma_2_weights(ports_root, capsys):
    assert cli.main(["info", "--model", "medgemma-2"]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["runnable"] and row["blocked_on"] is None and row["domain"] == "medical" and row["gated"]
    assert row["weights"].startswith("google/medgemma-2-26B-A4B-it@") and "headline" not in row
    assert "Gemma-4" not in row["speed"]


def test_info_headline_names_no_stand_in_once_validation_is_published(ports_root, capsys, monkeypatch):
    monkeypatch.setattr(cli, "validation_state", lambda: "published")
    assert cli.main(["info", "--model", "medgemma-2"]) == 0
    row = json.loads(capsys.readouterr().out)
    assert row["status"].startswith("PARTIAL (") and "Gemma-4" not in row["headline"]


def test_segment_volume_sends_every_channel_file_in_order(run, ports):
    dwi = run.tmp / "dwi.png"
    dwi.write_bytes(b"x")
    rc, _, _ = run("segment", "--model", "vol", "--input", "IMG", "--channel", str(dwi))
    assert rc == 0 and _calls("call")[0][1][0] == [str(run.img.resolve()), str(dwi.resolve())]


def test_missing_channel_file_is_refused_before_loading(run, ports):
    rc, _, err = run("segment", "--model", "vol", "--input", "IMG", "--channel", "/no/dwi.nii.gz")
    assert rc == 2 and "/no/dwi.nii.gz" in err and not CALLS


@pytest.mark.parametrize("doc, word", [
    ({"frame": "f.png", "seed": "abc", "actions": [[0.0] * 44] * 8}, "seed"),
    ({"frame": "f.png", "seed": 1, "actions": [[0.0] * 44, [0.0] * 3]}, "actions"),
])
def test_malformed_worldmodel_request_is_a_request_error(run, doc, word):
    Image.new("RGB", (16, 8)).save(run.tmp / "f.png")
    (run.tmp / "wm.json").write_text(json.dumps(doc))
    rc, _, err = run("worldmodel", "--model", "wm", "--input", "TMP/wm.json")
    assert rc == 2 and word in err and not CALLS


def test_malformed_policy_seed_is_a_request_error(run):
    _policy_request(run.tmp, seed="abc")
    rc, _, err = run("policy", "--model", "pol", "--input", "TMP/req.json")
    assert rc == 2 and "seed" in err and not CALLS


def test_frames_out_must_be_an_npy_file(run):
    Image.new("RGB", (16, 8)).save(run.tmp / "f.png")
    (run.tmp / "wm.json").write_text(json.dumps({"frame": "f.png", "seed": 7, "actions": [[0.0] * 44] * 8}))
    rc, _, err = run("worldmodel", "--model", "wm", "--input", "TMP/wm.json", "--frames-out", "TMP/frames.bin")
    assert rc == 2 and ".npy" in err and not CALLS


@contextlib.contextmanager
def _fake_open_p150(**kw):
    CALLS.append(("device_open", kw))
    try:
        yield "DEVICE"
    finally:
        CALLS.append(("device_close",))


@pytest.fixture
def device(monkeypatch):
    opened = []

    def load_attr(entry, path):
        opened.append(path)
        return _fake_open_p150
    monkeypatch.setattr(cli, "load_attr", load_attr)
    return opened


@pytest.mark.parametrize("backend", [[], ["--backend", "tt"]])
def test_tt_backend_opens_the_device_and_hands_it_to_the_port(run, device, backend):
    rc, out, err = run("embed", "--model", "tiledev", "--input", "IMG", *backend)
    assert rc == 0, err
    assert device == ["x.dev:open_p150"]
    assert [c[0] for c in CALLS] == ["device_open", "init", "embed_tiles", "device_close"]
    assert CALLS[1][1]["device"] == "DEVICE"


def test_device_id_goes_to_the_device_opener(run, device):
    rc, _, err = run("embed", "--model", "tiledev", "--input", "IMG", "--backend", "tt", "--device-id", "2")
    assert rc == 0, err
    assert CALLS[0] == ("device_open", {"device_id": 2}) and CALLS[1][1]["device"] == "DEVICE"


def test_cpu_backend_opens_no_device(run, device):
    rc, _, err = run("embed", "--model", "tiledev", "--input", "IMG", "--backend", "cpu_fp32")
    assert rc == 0, err
    assert device == [] and CALLS[0] == ("init", {"backend": "cpu", "profile": "fast", "device": None})


def test_device_id_is_refused_when_the_backend_opens_no_device(run, device):
    rc, _, err = run("embed", "--model", "tiledev", "--input", "IMG", "--backend", "cpu_fp32", "--device-id", "1")
    assert rc == 2 and "--device-id" in err and "cpu_fp32" in err and not CALLS and device == []


def test_device_is_closed_when_the_port_fails(run, device, monkeypatch):
    def boom(self, tiles):
        raise RuntimeError("device fault")
    monkeypatch.setattr(FakeTile, "embed_tiles", boom)
    rc, _, err = run("embed", "--model", "tiledev", "--input", "IMG", "--backend", "tt")
    assert rc == 1 and "device fault" in err and CALLS[-1] == ("device_close",)


class NoisyModel(FakeModel):
    """A port that prints progress to stdout from Python and from native code (raw and buffered C stdio) while it
    loads and runs."""

    @classmethod
    def from_pretrained(cls, **kw):
        print("Loading weights: 1/2")
        os.write(1, b"native warm-up line\n")
        return cls(**kw)

    def __call__(self, *args, **kw):
        print("warm-up call")
        os.write(1, b"native call line\n")
        ctypes.CDLL(None).printf(b"buffered C stdio line\n")
        return super().__call__(*args, **kw)


def test_stdout_holds_only_the_json_document_when_the_port_prints(tmp_path, capfd, monkeypatch):
    monkeypatch.setenv("TT_MED_PORTS_ROOT", str(tmp_path / "no-ports"))
    img = tmp_path / "img.png"
    Image.new("RGB", (224, 224)).save(img)
    rc = cli.main(["embed", "--model", "emb", "--input", str(img), "--no-warmup"], registry=_reg(),
                  loader=lambda e: NoisyModel)
    cap = capfd.readouterr()
    assert rc == 0, cap.err
    assert json.loads(cap.out)["model"] == "emb"
    assert "Loading weights" in cap.err and "native call line" in cap.err and "buffered C stdio line" in cap.err


def test_readme_model_table_is_the_registry_rendering():
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text()
    assert cli.markdown_table(load_registry()) in readme, "run 'tt-med list --markdown' and paste it into README.md"
