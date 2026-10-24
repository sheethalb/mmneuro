"""The runner must never let a harmonizer or a group-fitted feature extractor fit on test subjects."""
import numpy as np
import pandas as pd
import yaml

from mm_neuro import runner
from mm_neuro.features.base import FeatureExtractor, register_feature
from mm_neuro.harmonizers.base import Harmonizer
from mm_neuro.registry import register

SEEN = {"harmonizer": [], "feature": []}


@register("harmonizer", "_spy")
class SpyHarmonizer(Harmonizer):
    def fit_transform(self, X, meta, train_mask):
        SEEN["harmonizer"].append(set(meta["subject_id"][np.asarray(train_mask)]))
        return X


@register_feature("_spy_group", "GROUP_FITTED", requires=[])
class SpyGroupFeature(FeatureExtractor):
    def fit(self, subjects):
        SEEN["feature"].append({s["subject_id"] for s in subjects})
        self._fitted = True
        return self

    def transform(self, subject):
        return np.array([float(subject["x0"])])

    def feature_names(self):
        return ["x0"]


def _cohort(tmp_path, n=30):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        path = tmp_path / f"s{i}.npy"
        np.save(path, rng.normal(size=6))
        rows.append({"subject_id": f"s{i}", "fc_path": str(path), "x0": i, "y": float(i % 7)})
    pd.DataFrame(rows).to_csv(tmp_path / "features.csv", index=False)
    sp = pd.DataFrame({"subject_id": [f"s{i}" for i in range(n)],
                       "split": ["test" if i % 5 == 0 else ("val" if i % 5 == 1 else "train") for i in range(n)]})
    sp.to_csv(tmp_path / "split_0.csv", index=False)
    return set(sp.subject_id[sp.split == "test"])


def _run(tmp_path, extra):
    (tmp_path / "pyproject.toml").write_text("")
    cfg = {"dataset": {"type": "manifest", "features_manifest": str(tmp_path / "features.csv"), "edge_mask": "none"},
           "model": {"type": "ridge"}, "task": {"type": "regression", "targets": ["y"]},
           "protocol": {"type": "kfold", "splits": str(tmp_path / "split_{fold}.csv"), "folds": [0]},
           "output_dir": str(tmp_path / "out"), **extra}
    (tmp_path / "exp.yaml").write_text(yaml.safe_dump(cfg))
    runner.run(str(tmp_path / "exp.yaml"))


def test_harmonizer_never_fits_on_test_subjects(tmp_path):
    test_ids = _cohort(tmp_path)
    SEEN["harmonizer"].clear()
    _run(tmp_path, {"harmonizer": {"type": "_spy"}})
    assert SEEN["harmonizer"] and all(not (fit & test_ids) for fit in SEEN["harmonizer"])


def test_group_feature_never_fits_on_test_subjects(tmp_path):
    test_ids = _cohort(tmp_path)
    SEEN["feature"].clear()
    _run(tmp_path, {"features": [{"type": "_spy_group"}]})
    assert SEEN["feature"] and all(not (fit & test_ids) for fit in SEEN["feature"])
