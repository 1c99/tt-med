from pathlib import Path

from tt_med.cards import read_port

CARD = """schema: "5.1"
name: "x-p150"
weights: {repo: "org/x", revision: "abc123"}
serve_profiles:
  - name: fast
    env: {}
  - name: accurate
    env: {}
default_profile: fast
card:
  license:
    id: mit
"""


def _port(tmp_path: Path, check: str | None = "PASS: 80 ok, 0 warn, 0 fail\n") -> Path:
    p = tmp_path / "x-p150"
    (p / "packaging").mkdir(parents=True)
    (p / "tt-model.yaml").write_text(CARD)
    if check is not None:
        (p / "packaging" / "check.txt").write_text("ok   something\n" + check)
    return p


def test_reads_profiles_licence_weights_and_checker(tmp_path):
    info = read_port(_port(tmp_path))
    assert info.found and info.profiles == ("fast", "accurate") and info.default_profile == "fast"
    assert info.licence_id == "mit" and info.weights == "org/x@abc123"
    assert info.checker == "PASS: 80 ok, 0 warn, 0 fail"


def test_missing_checker_output_is_none(tmp_path):
    assert read_port(_port(tmp_path, check=None)).checker is None


def test_missing_port_dir_is_reported_not_raised(tmp_path):
    info = read_port(tmp_path / "absent")
    assert not info.found and info.profiles == () and info.default_profile is None


def test_every_carded_port_reads(ports_root):
    for card in ports_root.glob("*/tt-model.yaml"):
        info = read_port(card.parent)
        assert set(info.profiles) == {"fast", "accurate"}, card.parent.name
        assert info.default_profile in info.profiles, card.parent.name
