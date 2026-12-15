import json
from fnmatch import fnmatch
from pathlib import Path

import pytest

from tt_med import cli
from tt_med.preflight import (CMDLINE, FW_BUNDLE, HUGEPAGES_1G, KMD_VERSION, TESTED, Host, exit_code, format_text,
                              preflight)

TT_METAL = "/opt/tt-metal"
GOOD_FILES = {
    KMD_VERSION: "2.11.0",
    "/sys/class/tenstorrent/tenstorrent!0/tt_fw_bundle_ver": "19.17.1.0",
    HUGEPAGES_1G: "4",
    CMDLINE: "BOOT_IMAGE=/vmlinuz root=UUID=x ro iommu=pt pcie_aspm=off quiet",
}


def fake_host(files=None, *, system="Linux", python=(3, 12, 12), env=None, devices=("/dev/tenstorrent/0",),
              smi="/usr/local/bin/tt-smi", sha=TESTED["tt_metal_sha"], ttnn=True, ports=("rad-dino-p150",)):
    files = dict(GOOD_FILES if files is None else files)

    def glob(pattern):
        if pattern == FW_BUNDLE:
            return [p for p in files if p.endswith("/tt_fw_bundle_ver")]
        if pattern.startswith("/dev/tenstorrent"):
            return [d for d in devices if fnmatch(d, pattern)]
        if pattern.endswith("/*-p150"):
            return [f"{pattern.rsplit('/', 1)[0]}/{p}" for p in ports]
        return []

    return Host(system=system, python=python, env={"TT_METAL_HOME": TT_METAL} if env is None else env,
                read=files.get, glob=glob, which=lambda name: smi if name == "tt-smi" else None,
                run=lambda argv: sha, has_module=lambda name: ttnn and name == "ttnn",
                is_dir=lambda path: path == TT_METAL)


def levels(host) -> dict:
    return {r.check: r.level for r in preflight(host, Path("/ports"))}


def test_the_tested_host_passes_every_check():
    results = preflight(fake_host(), Path("/ports"))
    assert {r.level for r in results} == {"PASS"}
    assert [r.check for r in results] == ["platform", "driver", "firmware", "card", "hugepages", "cmdline",
                                          "tt-metal", "python", "ports"]
    assert exit_code(results) == 0
    assert format_text(results).endswith("Ready.")


@pytest.mark.parametrize("change, check, level", [
    ({KMD_VERSION: None}, "driver", "FAIL"),
    ({KMD_VERSION: "2.9.0"}, "driver", "WARN"),
    ({"/sys/class/tenstorrent/tenstorrent!0/tt_fw_bundle_ver": "18.8.0.0"}, "firmware", "WARN"),
    ({"/sys/class/tenstorrent/tenstorrent!0/tt_fw_bundle_ver": None}, "firmware", "WARN"),
    ({HUGEPAGES_1G: "0"}, "hugepages", "FAIL"),
    ({HUGEPAGES_1G: None}, "hugepages", "FAIL"),
    ({HUGEPAGES_1G: "1"}, "hugepages", "WARN"),
    ({CMDLINE: "ro quiet iommu=pt"}, "cmdline", "WARN"),
])
def test_a_host_value_off_the_tested_one_is_named(change, check, level):
    files = {k: v for k, v in {**GOOD_FILES, **change}.items() if v is not None}
    results = preflight(fake_host(files), Path("/ports"))
    hit = next(r for r in results if r.check == check)
    assert hit.level == level
    assert hit.fix
    assert exit_code(results) == (1 if level == "FAIL" else 0)


def test_the_by_id_directory_is_not_counted_as_a_card():
    card = next(r for r in preflight(fake_host(devices=("/dev/tenstorrent/0", "/dev/tenstorrent/by-id")), Path("/p"))
                if r.check == "card")
    assert card.found.startswith("1 card(s): /dev/tenstorrent/0;")


def test_no_card_visible_fails_and_missing_tt_smi_warns():
    assert levels(fake_host(devices=()))["card"] == "FAIL"
    assert levels(fake_host(smi=None))["card"] == "WARN"


def test_tt_metal_off_the_pinned_sha_or_unset_warns():
    assert levels(fake_host(sha="0123456789abcdef"))["tt-metal"] == "WARN"
    assert levels(fake_host(sha=None))["tt-metal"] == "WARN"
    assert levels(fake_host(env={}))["tt-metal"] == "WARN"


def test_python_too_old_fails_and_missing_ttnn_warns():
    assert levels(fake_host(python=(3, 9, 18)))["python"] == "FAIL"
    assert levels(fake_host(ttnn=False))["python"] == "WARN"
    assert levels(fake_host(python=(3, 11, 9)))["python"] == "WARN"


def test_no_port_clone_warns():
    assert levels(fake_host(ports=()))["ports"] == "WARN"


def test_a_host_without_linux_skips_the_device_checks():
    results = preflight(fake_host(system="Darwin"), Path("/ports"))
    assert [r.check for r in results] == ["platform", "tt-metal", "python", "ports"]
    assert results[0].level == "WARN"
    assert exit_code(results) == 0


def test_cli_prints_json_and_exits_1_on_a_fail(capsys):
    assert cli.main(["preflight", "--json"], host=fake_host({**GOOD_FILES, HUGEPAGES_1G: "0"})) == 1
    rows = json.loads(capsys.readouterr().out)
    assert {"check": "hugepages", "level": "FAIL"}.items() <= next(r for r in rows if r["check"] == "hugepages").items()


def test_cli_text_shows_each_fix_under_its_check(capsys):
    assert cli.main(["preflight"], host=fake_host({**GOOD_FILES, KMD_VERSION: "2.9.0"})) == 0
    out = capsys.readouterr().out
    assert "WARN  driver" in out and "fix: Install tt-kmd 2.11.0" in out
    assert "Ready, with differences from the tested host." in out
