import pytest
import yaml

from mm_neuro import registry
from mm_neuro.config import load_config


def test_register_build_and_errors():
    @registry.register("model", "_test_dummy")
    class Dummy:
        def __init__(self, a=1, b=2):
            self.a, self.b = a, b

    m = registry.build("model", {"type": "_test_dummy", "a": 5})
    assert (m.a, m.b) == (5, 2)
    assert "_test_dummy" in registry.available("model")
    with pytest.raises(ValueError):
        registry.register("model", "_test_dummy")(Dummy)
    with pytest.raises(KeyError):
        registry.build("model", {"type": "_does_not_exist"})
    with pytest.raises(ValueError):
        registry.build("model", {"a": 1})
    with pytest.raises(ValueError):
        registry.register("not_a_kind", "x")


def _write(path, data):
    path.write_text(yaml.safe_dump(data))
    return path


def test_load_config_merges_dataset_file_and_defaults(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "configs").mkdir()
    _write(tmp_path / "configs" / "ds.yaml", {"type": "manifest", "n_rois": 200, "id_column": "subject_id"})
    cfg_path = _write(tmp_path / "configs" / "exp.yaml", {
        "dataset": {"file": "configs/ds.yaml", "n_rois": 400},
        "model": {"type": "cpm"}, "task": {"type": "regression"},
        "protocol": {"type": "kfold"}, "output_dir": "work_dirs/exp",
    })
    cfg = load_config(cfg_path)
    assert cfg["dataset"] == {"type": "manifest", "n_rois": 400, "id_column": "subject_id",
                              "path_root": str(tmp_path)}  # unset path_root defaults to the project root
    assert cfg["harmonizer"] == {"type": "none"}
    assert cfg["output_dir"] == str(tmp_path / "work_dirs" / "exp")
    assert cfg["log_dir"] == str(tmp_path / "work_dirs" / "exp" / "logs")
    assert cfg["fig_dir"] == str(tmp_path / "work_dirs" / "exp" / "figures")


def test_load_config_rejects_missing_sections(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    cfg_path = _write(tmp_path / "exp.yaml", {"model": {"type": "cpm"}})
    with pytest.raises(ValueError, match="missing required"):
        load_config(cfg_path)
