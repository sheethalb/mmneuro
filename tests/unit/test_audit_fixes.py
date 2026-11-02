"""One regression test per finding of the external audit (mm-neuro audit notes, 2026-11-01)."""
import logging

import numpy as np
import pandas as pd
import pytest
import yaml

from mm_neuro import runner
from mm_neuro.cli import cmd_check
from mm_neuro.datasets.base import Data
from mm_neuro.models.linear import Logistic
from mm_neuro.models.literature import GicaLogReg, PLSR, RidgeModel
from mm_neuro.protocols.base import Split


def _cohort(tmp_path, n=40, labels=None, folds=2, split_edit=None, label_rows=None):
    """Features (6 values), a label table and `folds` split files (folds <= 5); test sets are
    disjoint."""
    rng = np.random.default_rng(0)
    ids = [f"s{i}" for i in range(n)]
    rows = []
    for i, s in enumerate(ids):
        p = tmp_path / f"{s}.npy"
        np.save(p, rng.normal(size=6))
        rows.append({"subject_id": s, "fc_path": str(p)})
    pd.DataFrame(rows).to_csv(tmp_path / "features.csv", index=False)
    y = (np.arange(n) % 2).astype(float) if labels is None else labels
    lab = pd.DataFrame({"subject_id": ids, "y": y})
    if label_rows is not None:
        lab = pd.concat([lab, lab.iloc[label_rows]], ignore_index=True)
    lab.to_csv(tmp_path / "labels.csv", index=False)
    for k in range(folds):
        # roles cycle over i % 5, so every role holds both labels of y = i % 2
        role = ["test" if i % 5 == k else ("val" if i % 5 == (k + 1) % 5 else "train") for i in range(n)]
        sp = pd.DataFrame({"subject_id": ids, "split": role})
        (split_edit(sp, k) if split_edit else sp).to_csv(tmp_path / f"split_{k}.csv", index=False)


def _config(tmp_path, task="classification", model="logistic", stats=(), folds=2):
    (tmp_path / "pyproject.toml").write_text("")
    cfg = {"dataset": {"type": "manifest", "features_manifest": str(tmp_path / "features.csv"),
                       "tables": [str(tmp_path / "labels.csv")], "edge_mask": "none"},
           "model": {"type": model}, "task": {"type": task, "targets": ["y"]},
           "protocol": {"type": "kfold", "splits": str(tmp_path / "split_{fold}.csv"), "folds": list(range(folds))},
           "stats": list(stats), "output_dir": str(tmp_path / "out")}
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return str(path)


def test_c1_cache_never_returns_a_freed_datasets_features():
    cfg = {"harmonizer": {"type": "none"}, "features": []}

    class DS:
        def clean(self, X, meta):
            return X
    split = Split(name="f", group="f", train=np.arange(3), val=None, test=np.arange(3, 4))
    meta = pd.DataFrame({"subject_id": list("abcd")})
    for _ in range(200):  # without the fix, id() reuse returned the old features in some trials
        cache = {}
        old = Data(X=np.zeros((4, 2)), Y=np.zeros((4, 1)), targets=["y"], ids=np.array(list("abcd")), meta=meta)
        runner.split_features(cfg, DS(), old, split, cache)
        del old
        new = Data(X=np.ones((4, 2)), Y=np.zeros((4, 1)), targets=["y"], ids=np.array(list("abcd")), meta=meta)
        assert runner.split_features(cfg, DS(), new, split, cache)[0, 0] == 1.0


def test_c2_repeated_subject_ids_are_rejected(tmp_path):
    _cohort(tmp_path, label_rows=[0, 1])
    with pytest.raises(ValueError, match="repeated subject_id"):
        runner.run(_config(tmp_path))


@pytest.mark.parametrize("bad", ["validation", "Test", "train "])
def test_c3_unknown_split_labels_are_rejected_naming_the_file(tmp_path, bad):
    good = bad.strip().lower().replace("validation", "val")
    _cohort(tmp_path, split_edit=lambda sp, k: sp.assign(split=sp.split.replace(good, bad)))
    with pytest.raises(ValueError, match=r"split_0\.csv: unknown split labels"):
        runner.run(_config(tmp_path))


def test_c4_subject_listed_twice_is_rejected(tmp_path):
    def dup(sp, k):
        return pd.concat([sp, sp[sp.split == "test"].iloc[:1].assign(split="train")], ignore_index=True)
    _cohort(tmp_path, split_edit=dup)
    with pytest.raises(ValueError, match="listed more than once"):
        runner.run(_config(tmp_path))


def test_c4_overlapping_test_sets_warn(tmp_path, caplog):
    first = {}

    def same_test(sp, k):
        first.setdefault("sp", sp)
        return first["sp"]
    _cohort(tmp_path, split_edit=same_test)
    with caplog.at_level(logging.WARNING, logger="mm_neuro"):
        runner.run(_config(tmp_path))
    assert "more than one fold's test set" in caplog.text
    assert "never in a test set" in caplog.text


def test_c5_fallbacks_warn_and_selection_is_recorded(caplog):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 4))
    y = (X[:, 0] > 0).astype(float)
    with caplog.at_level(logging.WARNING, logger="mm_neuro"):
        m = Logistic().fit(X[:40], y[:40], X[40:], np.zeros(20))
        r = RidgeModel().fit(X[:40], X[:40, 1], None, None)
    assert m.selected == {"C": 1e-5} and r.selected == {"alpha": 0.1}
    assert "validation set has one class" in caplog.text and "ridge: no validation set" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="mm_neuro"):
        Logistic().fit(X[:40], y[:40], X[40:], y[40:])
    assert caplog.text == ""


def test_c5_selected_value_is_logged_per_split(tmp_path, caplog):
    _cohort(tmp_path)
    with caplog.at_level(logging.INFO, logger="mm_neuro"):
        runner.run(_config(tmp_path))
    assert "selected {'all targets'" in caplog.text or "selected {'y': {'C':" in caplog.text


def test_c6_regression_stats_are_refused_for_classification(tmp_path):
    _cohort(tmp_path)
    with pytest.raises(ValueError, match="not defined for a classification task"):
        runner.run(_config(tmp_path, stats=["bootstrap_ci"]))


def test_c7_labels_not_coded_0_1_are_rejected_naming_the_column(tmp_path):
    _cohort(tmp_path, labels=(np.arange(40) % 2 + 1).astype(float))
    with pytest.raises(ValueError, match="'y' must be coded 0/1"):
        runner.run(_config(tmp_path))


def test_r6_single_class_or_constant_validation_target_gives_a_clear_error():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 30))
    y = (X[:, 0] > 0).astype(float)
    with pytest.raises(ValueError, match="validation target is constant"):
        GicaLogReg().fit(X[:40], y[:40], X[40:], np.zeros(20))
    with pytest.raises(ValueError, match="validation target is constant"):
        PLSR().fit(X[:40], X[:40, 0], X[40:], np.ones(20))


def test_r4_check_loads_the_feature_extractors_columns(tmp_path, capsys):
    _cohort(tmp_path)
    pd.read_csv(tmp_path / "labels.csv").assign(age=50.0).to_csv(tmp_path / "labels.csv", index=False)
    path = _config(tmp_path, task="regression", model="ridge")
    cfg = yaml.safe_load(open(path))
    cfg["features"] = [{"type": "covariates", "columns": ["age"]}]
    yaml.safe_dump(cfg, open(path, "w"))

    class Args:
        config = path
    cmd_check(Args())
    assert "config ok" in capsys.readouterr().out


def test_r5_config_outside_a_project_resolves_paths_against_its_own_folder(tmp_path, monkeypatch):
    _cohort(tmp_path)
    cfg = {"dataset": {"type": "manifest", "features_manifest": "features.csv", "tables": ["labels.csv"],
                       "edge_mask": "none"},
           "model": {"type": "logistic"}, "task": {"type": "classification", "targets": ["y"]},
           "protocol": {"type": "kfold", "splits": "split_{fold}.csv", "folds": [0]}, "output_dir": "out"}
    (tmp_path / "exp.yaml").write_text(yaml.safe_dump(cfg))  # no pyproject.toml anywhere above tmp_path
    monkeypatch.chdir("/")
    runner.run(str(tmp_path / "exp.yaml"))
    assert (tmp_path / "out" / "summary.json").exists()
