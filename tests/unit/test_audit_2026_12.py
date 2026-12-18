"""Regression tests for the external code audit of 2026-12-18 (mm-neuro 0.1.2 -> 0.1.3).
One test per probe in the audit's mmneuro-probes.py; each failed (or gave the wrong outcome) on 0.1.2."""

import json

import numpy as np
import pandas as pd
import pytest

from mm_neuro import replication, runner, stats
from mm_neuro.datasets.manifest import ManifestDataset, edge_validity_mask, parse_dropped_ids
from mm_neuro.models.baselines import RidgeVal
from mm_neuro.protocols.standard import stratified_subsample
from mm_neuro.tasks.regression import Regression
from mm_neuro.writers import write_outputs


def _manifest(tmp_path):
    np.save(tmp_path / "x.npy", [1.0, 2.0, 3.0])  # 3 edges = 3 parcels
    (tmp_path / "m.csv").write_text("subject_id,fc_path,dropped_parcel_ids,y,split\n"
                                    "001,x.npy,2,4,train\n002,x.npy,,5,test\n")
    return ManifestDataset("m.csv", path_root=str(tmp_path))


def test_single_dropped_parcel_is_masked_and_ids_keep_leading_zeros(tmp_path):
    ds = _manifest(tmp_path)
    data = ds.load(["y"])
    assert list(data.ids) == ["001", "002"]
    # parcel 2 dropped: edges (1,2) and (2,3) are zeroed, edge (1,3) kept
    assert ds.clean(data.X, data.meta)[0].tolist() == [0.0, 2.0, 0.0]
    assert ds.clean(data.X, data.meta)[1].tolist() == [1.0, 2.0, 3.0]


def test_parse_dropped_ids_scalars_and_malformed():
    assert parse_dropped_ids(None) == [] and parse_dropped_ids(float("nan")) == [] and parse_dropped_ids("") == []
    assert parse_dropped_ids(2) == [2] and parse_dropped_ids(2.0) == [2] and parse_dropped_ids("3, 5") == [3, 5]
    for bad in ("2.5", "a", 2.5, "-1"):
        with pytest.raises(ValueError):
            parse_dropped_ids(bad)
    with pytest.raises(ValueError):
        edge_validity_mask([4], n_rois=3)


def test_infinite_features_are_rejected(tmp_path):
    ds = _manifest(tmp_path)
    data = ds.load(["y"])
    X = data.X.copy()
    X[0, 1] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        ds.clean(X, data.meta)


@pytest.mark.filterwarnings("ignore")
def test_permutation_rejects_undefined_observed_statistic():
    with pytest.raises(ValueError, match="undefined"):
        runner.STATS["permutation_pearson"](np.arange(12.0), np.ones(12), n_permutations=99)


def test_corrected_ttest_zero_variance_follows_the_alternative():
    assert stats.corrected_resampled_ttest([-1] * 5, 20, 80, "greater")[1] == 1.0
    assert stats.corrected_resampled_ttest([1] * 5, 20, 80, "greater")[1] == 0.0
    assert stats.corrected_resampled_ttest([1] * 5, 20, 80, "less")[1] == 1.0
    assert stats.corrected_resampled_ttest([0] * 5, 20, 80, "greater")[1] == 1.0


def test_bootstrap_drops_undefined_resamples_and_flags_unassessable():
    # 4 subjects, perfect prediction: about 1 in 64 resamples has constant y_true (undefined R^2)
    point, lo, hi, n_valid = stats.bootstrap_ci(np.arange(4.0), np.arange(4.0), n_bootstrap=1000,
                                                return_n_valid=True)
    assert point == 1.0 and lo == 1.0 and hi == 1.0 and 900 < n_valid < 1000
    # 2 subjects: about half the resamples are undefined -> not assessable
    res = replication.ci_test(np.array([0.0, 1.0]), np.array([0.0, 1.0]), dict(metric="r2", value=0.9),
                              n_bootstrap=200)
    assert res["n_valid_resamples"] < 200
    assert res["assessable"] == (res["n_valid_resamples"] >= 100)
    assert res["assessable"] or res["claim_in_ci"] is None


def test_verdict_distinguishes_direction_sign_and_unassessable():
    v = replication.classify_verdict
    ci = lambda lo, hi, est: {"large_N_estimate": est, "CI_low": lo, "CI_high": hi}
    assert v({"faithful": True, "value": 0.2}, ci(0.7, 0.9, 0.8)) == replication.LARGER_THAN_CLAIMED
    assert v({"faithful": True, "value": 0.49}, ci(0.21, 0.34, 0.28)) == replication.INFLATED
    assert v({"faithful": True, "value": 0.3}, ci(0.21, 0.34, 0.28)) == replication.CONSISTENT
    assert v({"faithful": True, "value": 0.3}, ci(-0.4, -0.1, -0.2)) == replication.OPPOSITE_SIGN
    assert v({"faithful": True, "value": 0.3}, ci(-0.1, 0.2, 0.05)) == replication.ABSENT
    assert v({"faithful": True, "value": 0.3}, ci(float("nan"), float("nan"), 1.0)) == replication.NOT_ASSESSABLE


def test_exact_allocation_is_opt_in():
    labels = np.repeat([0, 1, 2], 100)
    assert len(stratified_subsample(labels, 59)) == 60  # default reproduces rsfmri's rounding
    for n in (29, 30, 59, 100):
        assert len(stratified_subsample(labels, n, allocation="exact")) == n


def test_subject_cache_sees_changed_metadata(tmp_path):
    ds = _manifest(tmp_path)
    data = ds.load(["y"], columns=["split"])
    cfg = {"features": [{"type": "covariates", "columns": ["age"]}]}
    cache = {}
    out = []
    for age in (24, 66):
        data.meta["age"] = age
        out.append(runner.extract_features(cfg, data, None, cache)[0, 0])
    assert out == [24, 66]


def test_ridge_val_raises_when_no_alpha_is_valid():
    X = np.arange(12.0).reshape(6, 2)
    with pytest.raises(ValueError, match="no alpha"):
        RidgeVal(alpha_grid=[1, 10]).fit(X, X, X, np.column_stack([np.ones(6), np.ones(6)]))
    with pytest.raises(ValueError, match="validation"):
        RidgeVal(alpha_grid=[1, 10]).fit(X, X)


def test_selection_record_reads_selected_attributes():
    X = np.random.default_rng(0).normal(size=(30, 3))
    Y = X[:, :2] + 0.1
    m = RidgeVal(alpha_grid=[0.1, 1.0]).fit(X[:20], Y[:20], X[20:], Y[20:])
    assert set(runner.selection_of(m)) == {"alpha"}


def test_pooled_stats_reject_repeated_subjects():
    y = np.arange(12, dtype=float)
    p = y + np.sin(y) * 3
    rows = pd.DataFrame({"target": "score", "level": 12, "subject_id": np.tile(y, 10),
                         "group": np.repeat(np.arange(10), 12), "y_true": np.tile(y, 10), "y_pred": np.tile(p, 10)})
    pg = runner.score(rows, Regression(["score"]))
    with pytest.raises(ValueError, match="one\\s+out-of-fold prediction per subject"):
        runner.summarize(pg, rows, [dict(type="bootstrap_ci", n_bootstrap=100)])
    one = rows[rows.group == 0]
    out = runner.summarize(runner.score(one, Regression(["score"])), one, [dict(type="bootstrap_ci", n_bootstrap=100)])
    assert np.isfinite(out["score"]["stats"]["bootstrap_ci"]["ci_low"])


def test_writer_marker_is_last_and_nonfinite_is_null(tmp_path):
    out = tmp_path / "run"
    write_outputs({}, pd.DataFrame(), pd.DataFrame(), {"x": float("nan"), "git_commit": "abc"}, str(out))
    assert (out / "DONE").exists()
    assert json.load(open(out / "summary.json"))["x"] is None
    # a later failing run must not leave the earlier marker behind
    with pytest.raises(Exception):
        write_outputs({}, None, pd.DataFrame(), {}, str(out))
    assert not (out / "DONE").exists()


def test_reserved_stratify_names_and_conflicting_covariates_rejected():
    from mm_neuro.stratify import stratified_metrics
    preds = pd.DataFrame({"target": "t", "group": "g", "subject_id": ["a", "b"], "y_true": [1.0, 2.0],
                          "y_pred": [1.0, 2.0]})
    cov = pd.DataFrame({"subject_id": ["a", "a", "b"], "site": ["X", "Y", "X"]})
    with pytest.raises(ValueError, match="more than one"):
        stratified_metrics(preds, Regression(["t"]), by="site", covariates=cov)
    cfg = {"harmonizer": {"type": "none"}, "features": [], "stratify": [{"column": "y_pred"}], "model": {}}
    with pytest.raises(ValueError, match="clash"):
        runner.predict_all(cfg, None, None, None, None)
