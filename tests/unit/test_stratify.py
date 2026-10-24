import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score, roc_auc_score

from mm_neuro.stratify import assign_strata, stratified_metrics
from mm_neuro.tasks.classification import Classification
from mm_neuro.tasks.regression import Regression


def test_bins_are_right_inclusive_and_missing_is_labelled():
    s = assign_strata([1.5, 2.0, 2.01, 3.0, np.nan, 99], bins=[0, 2.0, 10], labels=["1.5T", "3T"])
    assert list(s) == ["1.5T", "1.5T", "3T", "3T", "missing", "missing"]


def test_categorical_names_and_float_ints():
    assert list(assign_strata([1.0, 2.0, np.nan], names={1: "male", 2: "female"})) == ["male", "female", "missing"]
    assert list(assign_strata([1.0, 2.0])) == ["1", "2"]


def _preds(n=60, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n)
    return pd.DataFrame({"target": "y", "group": [f"fold{i % 3}" for i in range(n)],
                         "subject_id": [f"s{i}" for i in range(n)], "y_true": y,
                         "y_pred": y + rng.normal(scale=0.5, size=n), "sex": np.where(np.arange(n) % 2, 1, 2)})


def test_regression_strata_match_direct_computation_and_counts_add_up():
    p = _preds()
    out = stratified_metrics(p, Regression(["y"]), by="sex", names={1: "male", 2: "female"}, min_n=5)
    assert out["n"].sum() == len(p)
    for label, code in (("male", 1), ("female", 2)):
        g = p[p.sex == code]
        assert out.set_index("stratum").loc[label, "r2"] == pytest.approx(r2_score(g.y_true, g.y_pred))


def test_covariates_merge_small_strata_and_classification():
    p = _preds().drop(columns="sex")
    p["y_true"] = (p["y_true"] > 0).astype(int)
    cov = pd.DataFrame({"subject_id": p.subject_id, "age": np.linspace(50, 90, len(p))})
    out = stratified_metrics(p, Classification(["y"]), by="age", bins=[0, 85, 120], covariates=cov, min_n=15)
    small = out[out.stratum == "(85, 120]"].iloc[0]
    assert small["too_small"] and pd.isna(small.get("auc"))
    big = out[out.stratum == "(0, 85]"].iloc[0]
    g = p.merge(cov, on="subject_id").query("age <= 85")
    assert big["auc"] == pytest.approx(roc_auc_score(g.y_true, g.y_pred))
    with pytest.raises(KeyError):
        stratified_metrics(p, Regression(["y"]), by="not_there")
