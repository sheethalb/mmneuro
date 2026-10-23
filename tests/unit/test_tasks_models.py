import math

import numpy as np
import pytest
import yaml

from mm_neuro import runner
from mm_neuro.models.linear import Logistic
from mm_neuro.tasks.classification import classification_metrics


def test_classification_metrics_basic_and_single_class():
    m = classification_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    assert m["auc"] == pytest.approx(0.75)
    assert m["acc"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5) and m["specificity"] == pytest.approx(0.5)
    single = classification_metrics([1, 1, 1], [0.2, 0.7, 0.9])
    assert math.isnan(single["auc"]) and math.isnan(single["bal_acc"])


def test_logistic_separates_easy_data():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 40)
    X = rng.normal(size=(80, 5)) + y[:, None] * 2.0
    model = Logistic(C_grid=[0.1, 1.0]).fit(X[::2], y[::2], X[1::2], y[1::2])
    p = model.predict(X)
    assert p.min() >= 0 and p.max() <= 1
    assert classification_metrics(y, p)["auc"] > 0.95


def test_runner_rejects_model_task_mismatch(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(yaml.safe_dump({
        "dataset": {"type": "manifest", "features_manifest": "x.csv"},
        "model": {"type": "logistic"}, "task": {"type": "regression", "targets": ["y"]},
        "protocol": {"type": "loocv"}, "output_dir": "out"}))
    with pytest.raises(ValueError, match="supports"):
        runner.run(str(cfg))
