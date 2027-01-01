import re
from pathlib import Path

import pytest
import yaml

from tt_med import registry
from tt_med.registry import RegistryError, load_registry, public_label, validation_state

PORT_DIRS = {"rad-dino-p150", "medsam-p150", "medgemma-4b-p150", "totalsegmentator-p150", "flexray-p150",
             "h-optimus-0-p150", "gr00t-h-p150", "cosmos-h-dreams-p150", "midnight-p150", "nnunet-resenc-p150",
             "qwen4-35b-a3b-p150", "medgemma-2-p150", "cellgemma-p150", "fast-foundationstereo-p150",
             "nv-segment-ct-p150", "monai-pack-p150", "vsharp-p150", "medasr-p150", "holoct-p150"}


def _entry(**over):
    e = {"key": "m", "port": "m-p150", "import": "pkg.mod:Model", "task": "embed", "adapter": "embed_image",
         "modality": "chest X-ray", "licence": "MIT", "licence_url": "https://x", "sample": "s.png",
         "sample_licence": "CC0-1.0", "gated": False, "status": "runs-on-p150", "evidence": "packaging/evidence/p150/"}
    e.update(over)
    return e


PORT_GATED = {"nv-segment-ct": ("PASS", "11 PASS, 2 NO-DATA"), "monai-swin-unetr": ("PASS", "6 PASS"),
              "monai-retinanet-lung": ("PASS", "5 PASS"), "vsharp": ("NO-DATA", "8 PASS (M4Raw)"),
              "medasr": ("PASS", "14 PASS")}


def _keys(reg, **match):
    return {k for k, e in reg.items() if all(getattr(e, a) == v for a, v in match.items())}


def test_shipped_registry_has_one_entry_per_checkpoint():
    reg = load_registry()
    assert {e.port for e in reg.values()} == PORT_DIRS
    assert [k for k, e in reg.items() if e.port == "medgemma-4b-p150"] == ["medgemma", "medgemma-1.5-4b"]
    assert [k for k, e in reg.items() if e.port == "monai-pack-p150"] == ["monai-swin-unetr", "monai-retinanet-lung"]


def test_shipped_registry_states_an_honest_status_per_model():
    reg = load_registry()
    assert _keys(reg, status="runs-on-p150") == {"totalseg", "rad-dino", "medgemma", "medgemma-1.5-4b",
                                                 "midnight", "nnunet-resenc", "gr00t-h", "cosmos-h-dreams", "qwen4",
                                                 "fast-foundationstereo", "holoct"}
    assert _keys(reg, status="runs-on-p150-with-gaps") == {"medsam", "flexray", "medgemma-2", "cellgemma"}
    assert _keys(reg, status="stand-in-weights") == {"h-optimus-0"}
    assert _keys(reg, status="in-progress") == set()
    assert {k for k, e in reg.items() if not e.runnable} == {"cellgemma", "fast-foundationstereo", "holoct",
                                                              *PORT_GATED}


def test_shipped_registry_maps_each_port_to_a_task():
    reg = load_registry()
    assert {t: _keys(reg, task=t) for t in registry.TASKS} == {
        "segment": {"medsam", "totalseg", "flexray", "nnunet-resenc", "nv-segment-ct", "monai-swin-unetr"},
        "embed": {"rad-dino", "h-optimus-0", "midnight"},
        "describe": {"medgemma", "medgemma-1.5-4b", "medgemma-2", "holoct"},
        "policy": {"gr00t-h"}, "worldmodel": {"cosmos-h-dreams"}, "llm": {"qwen4"}, "cell": {"cellgemma"},
        "stereo": {"fast-foundationstereo"}, "detect": {"monai-retinanet-lung"}, "reconstruct": {"vsharp"},
        "transcribe": {"medasr"}}


def test_shipped_registry_tags_licence_and_domain():
    reg = load_registry()
    assert _keys(reg, noncommercial=True) == {"flexray"}
    assert _keys(reg, gated=True) == {"medgemma", "medgemma-1.5-4b", "medgemma-2", "h-optimus-0", "medasr"}
    assert _keys(reg, domain="general") == {"qwen4", "fast-foundationstereo"}


def test_every_gap_status_names_its_gaps():
    for key, e in load_registry().items():
        if e.status in ("runs-on-p150-with-gaps", "stand-in-weights"):
            assert e.gaps, key


def test_listed_only_entry_needs_no_adapter_or_sample():
    e = load_registry(entries=[{"key": "x", "port": "x-p150", "task": "cell", "modality": "m", "licence": "MIT",
                                "licence_url": "u", "status": "in-progress", "blocked_on": "weights pending"}])["x"]
    assert e.adapter is None and not e.runnable and e.blocked_on == "weights pending"


def test_listed_only_entry_must_say_what_blocks_it():
    with pytest.raises(RegistryError, match="blocked_on"):
        load_registry(entries=[_entry(adapter=None, status="in-progress")])


def test_device_status_needs_an_evidence_pointer():
    with pytest.raises(RegistryError, match="evidence"):
        load_registry(entries=[_entry(evidence=None)])


@pytest.mark.parametrize("bad, msg", [
    ({"task": "predict"}, "task"),
    ({"adapter": "nope"}, "adapter"),
    ({"import": "no_colon"}, "import"),
    ({"licence": ""}, "licence"),
    ({"status": "shipped"}, "status"),
    ({"domain": "veterinary"}, "domain"),
    ({"load": {"kind": "build"}}, "kind"),
    ({"load": {"backends": {"gpu": "cuda"}}}, "backends"),
    ({"load": {"colour": 1}}, "load"),
    ({"load": {"device": "no_colon"}}, "device"),
    ({"hf_package": "1c99/other-p150"}, "hf_package"),
    ({"hf_package": "someone/m-p150"}, "hf_package"),
])
def test_invalid_entry_is_rejected(bad, msg):
    with pytest.raises(RegistryError, match=msg):
        load_registry(entries=[_entry(**bad)])


def test_adapter_must_fit_task():
    with pytest.raises(RegistryError, match="adapter"):
        load_registry(entries=[_entry(task="segment", adapter="embed_image")])


def test_runnable_entry_with_an_input_needs_a_sample_but_llm_does_not():
    with pytest.raises(RegistryError, match="sample"):
        load_registry(entries=[_entry(sample=None)])
    e = load_registry(entries=[_entry(task="llm", adapter="llm_chat", sample=None, sample_licence=None)])["m"]
    assert e.runnable and e.sample is None


def test_alias_resolves_to_entry():
    assert registry.lookup(load_registry(), "totalsegmentator").key == "totalseg"


def test_unknown_model_lists_known_ones():
    with pytest.raises(RegistryError, match="medsam"):
        registry.lookup(load_registry(), "nope")


def test_duplicate_key_or_alias_is_rejected():
    with pytest.raises(RegistryError, match="duplicate"):
        load_registry(entries=[_entry(), _entry()])
    with pytest.raises(RegistryError, match="duplicate"):
        load_registry(entries=[_entry(), _entry(key="n", aliases=["m"])])


def test_every_port_with_a_card_has_a_registry_entry(ports_root):
    carded = {p.parent.name for p in ports_root.glob("*/tt-model.yaml")}
    assert carded <= {e.port for e in load_registry().values()}


def test_every_evidence_pointer_is_the_test_pc_evidence():
    for key, e in load_registry().items():
        assert e.evidence and e.evidence.startswith("packaging/evidence/p150/wavefive-r7-9700x/"), key


def test_every_evidence_pointer_exists_in_its_port(ports_root):
    for key, e in load_registry().items():
        if e.evidence:
            assert (ports_root / e.port / e.evidence).exists(), (key, e.evidence)


def test_shipped_variants_files_list_the_default_variant(ports_root):
    from tt_med.adapters import served_variants
    from tt_med.ports import port_dir
    reg = load_registry()
    names = served_variants(reg["totalseg"], port_dir(reg["totalseg"]))
    assert names is not None and "total/fast" in names and "total_v3/fastest" in names
    assert set(served_variants(reg["nnunet-resenc"], port_dir(reg["nnunet-resenc"]))) == {
        "msd-spleen", "spider", "isles2022"}


RANK = {"GAP": 0, "PASS-partial": 1, "PASS": 2}


def _doc_verdicts() -> dict[str, dict[str, str]]:
    """Worst verdict per model and profile in the parity doc's p150a results table."""
    path = Path(__file__).resolve().parents[1] / "docs" / "implementation-parity.md"
    if not path.is_file():
        pytest.skip("docs/implementation-parity.md ships once the registry's validation switch is published")
    doc = path.read_text()
    out: dict[str, dict[str, str]] = {}
    for line in doc.split("## Results", 1)[1].split("\n## ", 1)[0].splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 6 or cells[0] in ("model", "---"):
            continue
        model, profile, verdict = cells[0].split()[0].strip("`"), cells[1], cells[-1].split()[0]
        cur = out.setdefault(model, {}).get(profile)
        if cur is None or RANK[verdict] < RANK[cur]:
            out[model][profile] = verdict
    return out


def test_registry_parity_matches_the_parity_doc():
    verdicts = _doc_verdicts()
    for key, e in load_registry().items():
        want = ", ".join(f"{p} {v}" for p, v in verdicts[key].items()) if key in verdicts else "not rated"
        assert e.parity == want, key


def test_parity_doc_reader_sees_the_p150_gaps():
    v = _doc_verdicts()
    assert v["flexray"] == {"fast": "PASS", "accurate": "GAP"}
    assert v["medsam"] == {"fast": "GAP", "accurate": "PASS"}
    assert v["totalseg"] == {"fast": "PASS-partial", "accurate": "PASS"}
    assert v["qwen4"] == {"fast": "PASS", "accurate": "PASS"}
    assert v["medgemma-2"] == {"fast": "GAP", "accurate": "GAP"}
    assert v["cellgemma"] == {"fast": "GAP", "accurate": "GAP"}
    assert v["rad-dino"] == {"fast": "PASS", "accurate": "PASS"}


def test_a_gap_in_the_parity_doc_is_a_gap_status():
    for key, e in load_registry().items():
        assert ("GAP" in e.parity) == (e.status == "runs-on-p150-with-gaps"), key


def test_registry_licence_agrees_with_each_port_card(ports_root):
    for key, e in load_registry().items():
        card = ports_root / e.port / "tt-model.yaml"
        if not card.is_file():
            continue
        lic = yaml.safe_load(card.read_text())["card"]["license"]
        if e.card_licence_override:
            assert lic["id"] == e.card_licence_override["card_id"], f"{key}: card fixed; drop the override"
            continue
        if lic["id"] == "other":
            assert lic["link"] == e.licence_url, key
        else:
            assert lic["id"].lower() in e.licence.lower(), key


def test_load_device_is_read():
    e = load_registry(entries=[_entry(load={"kind": "init", "device": "pkg.tt.device:open_p150"})])["m"]
    assert e.load.device == "pkg.tt.device:open_p150"
    assert load_registry(entries=[_entry()])["m"].load.device is None


def test_every_speed_number_is_copied_from_its_headline():
    for e in load_registry().values():
        assert e.speed, f"{e.key}: the README table needs a speed cell"
        missing = [n for n in re.findall(r"\d+(?:\.\d+)?", e.speed) if n not in re.findall(r"\d+(?:\.\d+)?", e.headline)]
        assert not missing, f"{e.key}: speed numbers {missing} are not in its headline"


def test_public_label_hides_gate_results_until_validation_is_published():
    reg = load_registry()
    assert validation_state() == "coming-soon"
    assert {public_label(e, "coming-soon") for e in reg.values()} <= {"Runs on p150a", "Runs on p150a (stand-in weights)"}
    assert public_label(reg["medgemma-2"], "published") == "PARTIAL (350/353 gates)"
    assert public_label(reg["rad-dino"], "published") == "PASS"
    assert public_label(reg["h-optimus-0"], "published") == "Not rated (stand-in weights)"


def test_a_partial_label_without_exact_counts_is_refused():
    e = load_registry(entries=[_entry(status="runs-on-p150-with-gaps", gaps=["g"])])["m"]
    with pytest.raises(RegistryError, match="exact gate counts"):
        public_label(e, "published")
    with pytest.raises(RegistryError, match="gates needs integers"):
        load_registry(entries=[_entry(gates={"passed": 5, "total": 3})])


def _published(**acc):
    a = {"verdict": "PASS", "scored": "2026-12-15", "results": registry.V2_RESULTS, "accurate": {"PASS": 3},
         "fast": {"PASS": 2, "NOT-GATED": 1}}
    a.update(acc)
    return _entry(validation="published", accuracy=a)


def test_a_published_v2_result_is_read_and_rolled_up():
    e = load_registry(entries=[_published()])["m"]
    assert e.accuracy.verdict == "PASS" and e.accuracy.cell("fast") == "2 PASS, 1 NOT-GATED"
    assert registry.accuracy_cells(e) == ("PASS", "3 PASS", "2 PASS, 1 NOT-GATED")
    assert registry.accuracy_cells(load_registry(entries=[_entry()])["m"]) == ("in progress",) * 3
    assert public_label(e) == "Runs on p150a"   # the v1 label switch stays coming-soon


@pytest.mark.parametrize("over, msg", [
    ({"verdict": "PASS", "fast": {"PASS": 1, "FAIL": 1}}, "roll-up"),
    ({"verdict": "NO-DATA", "accurate": {"NO-DATA": 2}}, "roll-up"),
    ({"accurate": {"MAYBE": 1}}, "row counts"),
    ({"accurate": {"PASS": 0}}, "row counts"),
    ({"results": "eval/other.json"}, "results"),
    ({"extra": 1}, "unknown fields"),
    ({"splits": "gate"}, "distinct split names"),
    ({"splits": ["gate", "gate"]}, "distinct split names"),
])
def test_a_v2_result_that_does_not_add_up_is_refused(over, msg):
    with pytest.raises(RegistryError, match=msg):
        load_registry(entries=[_published(**over)])


def test_published_and_an_accuracy_result_go_together():
    with pytest.raises(RegistryError, match="go together"):
        load_registry(entries=[_entry(validation="published")])
    with pytest.raises(RegistryError, match="go together"):
        load_registry(entries=[_entry(accuracy={"verdict": "PASS"})])
    with pytest.raises(RegistryError, match="published or absent"):
        load_registry(entries=[_entry(validation="coming-soon")])


def test_registry_accuracy_equals_each_port_results(ports_root):
    """Every published entry's verdict, date and rows per profile are copied from the port's results.json; an entry
    with splits counts only its own rows, and its verdict is their roll-up."""
    import json
    from collections import Counter
    published = [e for e in load_registry().values() if e.accuracy]
    assert published, "no entry publishes accuracy check v2 results"
    for e in published:
        f = ports_root / e.port / e.accuracy.results
        if not f.is_file():
            pytest.skip(f"{f} not found")
        res = json.loads(f.read_text())
        rows = [r for r in res["rows"] if not e.accuracy.splits or r["split"] in e.accuracy.splits]
        assert rows and {r["split"] for r in rows} >= set(e.accuracy.splits), e.key
        counts = {p: dict(Counter(r["verdict"] for r in rows if r["profile"] == p)) for p in registry.V2_PROFILES}
        verdict = registry.port_verdict(counts) if e.accuracy.splits else res["verdict"]
        assert res["port"] == e.port and e.accuracy.verdict == verdict, e.key
        assert e.accuracy.scored == res["scored"][:10], e.key
        for p in registry.V2_PROFILES:
            assert e.accuracy.counts.get(p, {}) == counts[p], (e.key, p)


def test_the_checkpoints_of_one_port_show_their_own_rows_and_together_cover_the_port(ports_root):
    import json
    from collections import defaultdict
    by_port = defaultdict(list)
    for e in load_registry().values():
        if e.accuracy:
            by_port[e.port].append(e)
    for port, entries in by_port.items():
        if len(entries) < 2:
            assert not entries[0].accuracy.splits, port
            continue
        f = ports_root / port / entries[0].accuracy.results
        if not f.is_file():
            pytest.skip(f"{f} not found")
        splits = [s for e in entries for s in e.accuracy.splits]
        assert all(e.accuracy.splits for e in entries) and len(splits) == len(set(splits)), port
        assert set(splits) == {r["split"] for r in json.loads(f.read_text())["rows"]}, port


def test_sync_accuracy_finds_the_registry_current(ports_root):
    import subprocess
    import sys
    script = Path(__file__).resolve().parents[1] / "scripts" / "sync_accuracy.py"
    out = subprocess.run([sys.executable, str(script), "--ports-root", str(ports_root), "--check"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_every_shipped_entry_shows_its_scored_verdict():
    reg = load_registry()
    assert not [k for k, e in reg.items() if e.accuracy is None and e.v2_record is None and e.port_gate is None]
    assert {k: (e.port_gate.verdict, e.port_gate.rows) for k, e in reg.items() if e.port_gate} == PORT_GATED
    assert {k: (e.v2_record.verdict, e.v2_record.passed, e.v2_record.total) for k, e in reg.items() if e.v2_record} == {
        "qwen4": ("FAIL", 8, 12), "cellgemma": ("FAIL", 25, 50), "holoct": ("FAIL", 22, 42)}


def test_unpublished_v2_records_equal_each_port_results(ports_root):
    """A v2_record's verdict, date and pass count are the port's results.json, where the port folder has one (the
    public port trees do not ship unpublished results)."""
    import json
    from collections import Counter
    checked = 0
    for e in load_registry().values():
        f = ports_root / e.port / registry.v2_results(ports_root / e.port)
        if e.v2_record is None or not f.is_file():
            continue
        res, r = json.loads(f.read_text()), e.v2_record
        if "profiles" in res:   # a port's own layout (holoct): rows per profile and port_verdict, no port name or date
            rows = [x for block in res["profiles"].values() for x in block["rows"]]
            assert res["port_verdict"] == r.verdict, e.key
            assert {p: dict(Counter(x["verdict"] for x in res["profiles"][p]["rows"])) for p in r.rows} == r.rows, e.key
        else:
            rows = res["rows"]
            assert (res["port"], res["verdict"], res["scored"][:10]) == (e.port, r.verdict, r.scored), e.key
            if r.verdict == "FAIL":   # the cell says "(n fail)": every row that does not pass is a FAIL
                assert sum(x["verdict"] == "FAIL" for x in rows) == r.total - r.passed, e.key
        assert (sum(x["verdict"] == "PASS" for x in rows), len(rows)) == (r.passed, r.total), e.key
        checked += 1
    if not checked:
        pytest.skip("no unpublished results in the ports folder")


@pytest.mark.parametrize("over, msg", [
    ({"passed": 12}, "does not fit"), ({"passed": 13}, "integers"), ({"verdict": "NOPE"}, "does not fit"),
    ({"scored": ""}, "does not fit"), ({"extra": 1}, "needs exactly"),
])
def test_a_v2_record_that_does_not_add_up_is_refused(over, msg):
    rec = {"verdict": "FAIL", "scored": "2026-12-17", "passed": 8, "total": 12, **over}
    with pytest.raises(RegistryError, match=msg):
        load_registry(entries=[_entry(v2_record=rec)])


def test_a_v2_record_with_a_page_needs_rows_that_add_up():
    base = {"verdict": "FAIL", "scored": "2026-12-17", "passed": 8, "total": 12, "page": "docs/VALIDATION.md"}
    good = {**base, "accurate": {"PASS": 4, "FAIL": 2}, "fast": {"PASS": 4, "FAIL": 2}}
    rec = load_registry(entries=[_entry(v2_record=good)])["m"].v2_record
    assert (rec.cell("accurate"), rec.cell("fast")) == ("4 PASS, 2 FAIL", "4 PASS, 2 FAIL")
    for bad, msg in (({**good, "fast": {"PASS": 6}}, "do not add up"), (base, "needs exactly")):
        with pytest.raises(RegistryError, match=msg):
            load_registry(entries=[_entry(v2_record=bad)])


def test_a_v2_record_never_counts_a_row_without_a_verdict_as_a_fail():
    rec = {"verdict": "FAIL", "scored": "date not stated", "passed": 22, "total": 42, "page": "README.md",
           "accurate": {"PASS": 12, "FAIL": 3, "NO-DATA": 6}, "fast": {"PASS": 10, "FAIL": 5, "NO-DATA": 6}}
    assert load_registry(entries=[_entry(v2_record=rec)])["m"].v2_record.said == \
        "FAIL: 22 of 42 rows pass (8 fail, 12 NO-DATA)"


@pytest.mark.parametrize("accurate", [
    {"PASS": 4, "FAIL": 3, "NO-DATA": -1}, {"PASS": 4, "FAIL": 1.5, "NO-DATA": 0.5}, {"PASS": 4, "FAIL": "2"},
    {"PASS": 4, "FAIL": True, "NO-DATA": 1},
])
def test_a_v2_record_row_count_must_be_a_non_negative_integer(accurate):
    rec = {"verdict": "FAIL", "scored": "2026-12-17", "passed": 8, "total": 12, "page": "docs/VALIDATION.md",
           "accurate": accurate, "fast": {"PASS": 4, "FAIL": 2}}
    with pytest.raises(RegistryError, match="non-negative integers"):
        load_registry(entries=[_entry(v2_record=rec)])


def test_the_rows_on_a_port_page_match_its_v2_record(ports_root):
    """A v2_record with a page: the page's row table has the record's rows per profile and verdict."""
    checked = 0
    for e in load_registry().values():
        r = e.v2_record
        if r is None or not r.page or not (ports_root / e.port / r.page).is_file():
            continue
        rows = re.findall(r"(?m)^\| `(accurate|fast)` \|.*\| \**(PASS|FAIL)\** \|$",
                          (ports_root / e.port / r.page).read_text())
        if not rows:   # a port checkout from before the rows were published
            continue
        for profile, counts in r.rows.items():
            assert {v: rows.count((profile, v)) for v in counts} == counts, (e.key, profile)
        assert len(rows) == r.total, e.key
        checked += 1
    if not checked:
        pytest.skip("no port page with v2_record rows in the ports folder")


def test_a_v2_record_and_published_rows_do_not_go_together():
    e = _published()
    e["v2_record"] = {"verdict": "FAIL", "scored": "2026-12-17", "passed": 8, "total": 12}
    with pytest.raises(RegistryError, match="does not go with validation"):
        load_registry(entries=[e])


def test_hf_package_is_the_ports_own_package():
    e = load_registry(entries=[_entry(hf_package="1c99/m-p150")])["m"]
    assert e.hf_package == "1c99/m-p150"
    assert load_registry(entries=[_entry()])["m"].hf_package is None


def test_shipped_hf_packages_are_each_ports_own():
    reg = load_registry()
    # the 8 packages live on the Hub: 7 checked on its API on 2026-12-23, medgemma-2 published on 2026-12-24
    assert {k: e.hf_package for k, e in reg.items() if e.hf_package} == {
        "totalseg": "1c99/totalsegmentator-p150", "nnunet-resenc": "1c99/nnunet-resenc-p150",
        "rad-dino": "1c99/rad-dino-p150", "midnight": "1c99/midnight-p150", "gr00t-h": "1c99/gr00t-h-p150",
        "cosmos-h-dreams": "1c99/cosmos-h-dreams-p150", "fast-foundationstereo": "1c99/fast-foundationstereo-p150",
        "medgemma-2": "1c99/medgemma-2-p150"}
    assert all(e.hf_package == f"1c99/{e.port}" for e in reg.values() if e.hf_package)


def _gated(**over):
    g = {"verdict": "PASS", "scored": "2026-12-25", "results": [registry.EVIDENCE_DIR + "m3/r.json"],
         "page": "docs/M3.md", "accurate": {"PASS": 3}}
    g.update(over)
    return _entry(port_gate=g)


def test_a_port_gate_shows_its_note_with_its_verdict_and_no_fast_result():
    e = load_registry(entries=[_gated(note="word error rate 0.47")])["m"]
    assert registry.accuracy_cells(e) == ("PASS (word error rate 0.47)", "3 PASS", "no gate result")


@pytest.mark.parametrize("over, msg", [
    ({"accurate": {"PASS": 2, "FAIL": 1}}, "does not fit"),
    ({"verdict": "NO-DATA"}, "does not fit"),
    ({"verdict": "NO-DATA", "note": "n", "accurate": {"FAIL": 1}}, "does not fit"),
    ({"verdict": "NO-DATA", "note": "n", "accurate": {"PASS": 2, "INCONCLUSIVE": 1}}, "does not fit"),
    ({"accurate": {}}, "row counts"),
    ({"results": ["eval/r.json"]}, "results"),
    ({"page": ""}, "scored and page"),
    ({"fast": {"PASS": 1}}, "port_gate needs"),
])
def test_a_port_gate_that_does_not_add_up_is_refused(over, msg):
    with pytest.raises(RegistryError, match=msg):
        load_registry(entries=[_gated(**over)])


def test_port_gate_counts_equal_each_port_results(ports_root):
    """A port_gate's row counts are the rows of the port's results files, and no row in them is left out."""
    import json
    from collections import Counter
    checked = 0
    for key, e in load_registry().items():
        if e.port_gate is None or not (ports_root / e.port).is_dir():
            continue
        rows = []
        for name in e.port_gate.results:
            doc = json.loads((ports_root / e.port / name).read_text())
            rows += doc["rows"] if "rows" in doc else doc["profiles"]["accurate"]
        assert dict(Counter(r["verdict"] for r in rows)) == e.port_gate.accurate, key
        checked += 1
    if not checked:
        pytest.skip("no port with its own gate in the ports folder")

