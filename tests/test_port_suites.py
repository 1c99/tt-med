"""Every port's packaging/ci manifest agrees with its card and its committed evidence (needs the port clones)."""
import re

import pytest
import yaml

from tt_med.registry import load_registry
from tt_med.suite import load_baseline, read_doc, select, suites


def _flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


@pytest.fixture
def port_suites(ports_root):
    return suites(ports_root)


def test_every_registered_runnable_port_has_a_manifest_and_a_baseline(port_suites):
    have = {s.port for s in port_suites}
    want = {e.port for e in load_registry().values() if e.runnable}
    assert want <= have, f"no packaging/ci/suite.yaml: {sorted(want - have)}"
    for s in port_suites:
        assert s.bench, f"{s.port}: no bench run"
        assert load_baseline(s.repo), f"{s.port}: no baseline (tt-med bench --seed-baselines)"


def test_expected_failures_quote_the_card_limitations(port_suites):
    for s in port_suites:
        card = yaml.safe_load((s.repo / "tt-model.yaml").read_text())["card"]["limitations"]
        for x in s.expected:
            assert _flat(x.card) in _flat(card), f"{s.port}: {x.test} cites text not in the card: {x.card!r}"


def test_baselines_equal_the_committed_evidence(port_suites):
    for s in port_suites:
        base = load_baseline(s.repo)["metrics"]
        keys = {b.key(m) for b in s.bench for m in b.metrics}
        assert set(base) == keys, f"{s.port}: baseline keys {sorted(base)} != manifest {sorted(keys)}"
        for b in s.bench:
            for m in b.metrics:
                value = round(select(read_doc(s.repo / m.evidence), m.path) * m.scale, 4)
                row = base[b.key(m)]
                assert (row["value"], row["unit"], row["better"], row["n"]) == (value, m.unit, m.better, m.n), \
                    f"{s.port}: {b.key(m)}"
                assert "wavefive-r7-9700x" in m.evidence, f"{s.port}: {b.key(m)} must come from the test PC's evidence"
