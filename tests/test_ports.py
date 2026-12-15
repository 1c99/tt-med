import pytest

from tt_med.ports import load_class
from tt_med.registry import load_registry


def _entry(module="fakeport_pkg_xyz"):
    return load_registry(entries=[{"key": "f", "port": "f-p150", "import": f"{module}:Model", "task": "embed",
                                   "adapter": "embed_image", "modality": "m", "licence": "L", "licence_url": "u",
                                   "sample": "s", "sample_licence": "S",
                                   "status": "runs-on-p150", "evidence": "e/"}])["f"]


def test_uninstalled_port_is_imported_from_its_code_dir(tmp_path):
    pkg = tmp_path / "f-p150" / "code" / "fakeport_pkg_xyz"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("class Model:\n    pass\n")
    assert load_class(_entry(), root=tmp_path).__name__ == "Model"


def test_missing_port_names_the_install_command(tmp_path):
    with pytest.raises(ModuleNotFoundError, match="pip install -e"):
        load_class(_entry("absent_pkg_xyz"), root=tmp_path)


def test_installed_ports_import(ports_root):
    for key, entry in load_registry().items():
        if not entry.runnable:
            continue
        cls = load_class(entry)
        assert entry.load.kind == "init" or hasattr(cls, entry.load.kind), key
