import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats

from mm_neuro.association import (_cos, _norm, _rows, _sort_order, _xi, associate, ksg_mi, polyserial,
                                   run_associate)


def _cos1(x, y, kind):
    Rx = _rows(x[:, None], kind)
    return float(_cos(Rx, _norm(Rx), _rows(y[:, None], kind))[0, 0])


def _dcor_naive(x, y):
    def dc(v):
        D = np.abs(v[:, None] - v[None, :])
        return D - D.mean(0) - D.mean(1)[:, None] + D.mean()
    A, B = dc(x), dc(y)
    return np.sqrt((A * B).mean() / np.sqrt((A * A).mean() * (B * B).mean()))


def _cka_naive(x, y):
    def k(v):
        D = np.abs(v[:, None] - v[None, :])
        s = np.median(D[np.triu_indices(len(v), 1)])
        K = np.exp(-D ** 2 / (2 * s ** 2))
        H = np.eye(len(v)) - 1 / len(v)
        return H @ K @ H
    K, L = k(x), k(y)
    return (K * L).sum() / np.sqrt((K * K).sum() * (L * L).sum())


def _xi_naive(x, y):
    """Chatterjee (2021) eq. for ties in y; x without ties."""
    n = len(x)
    ys = y[np.argsort(x)]
    r = np.array([(ys <= v).sum() for v in ys])
    l = np.array([(ys >= v).sum() for v in ys])
    return 1 - n * np.abs(np.diff(r)).sum() / (2 * (l * (n - l)).sum())


def test_measures_match_reference_implementations():
    rng = np.random.default_rng(0)
    x = rng.normal(size=80)
    y = np.round(np.sin(2 * x) + 0.5 * rng.normal(size=80))  # ties in y
    assert np.isclose(_cos1(x, y, "lin"), stats.pearsonr(x, y)[0], atol=1e-10)
    assert np.isclose(_cos1(x, y, "sign"), stats.kendalltau(x, y)[0], atol=1e-6)
    assert np.isclose(np.sqrt(_cos1(x, y, "dist")), _dcor_naive(x, y), atol=1e-5)
    assert np.isclose(_cos1(x, y, "rbf"), _cka_naive(x, y), atol=1e-5)
    got = _xi(_sort_order(x[:, None], np.random.RandomState(0)), y[:, None])[0, 0]
    assert np.isclose(got, _xi_naive(x, y))


def test_ksg_recovers_gaussian_mi():
    rng = np.random.default_rng(1)
    rho = 0.6
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=3000)
    assert abs(ksg_mi(z[:, 0], z[:, 1]) - (-0.5 * np.log(1 - rho ** 2))) < 0.03


ALL = ["pearson", "spearman", "kendall", "dcor", "hsic", "xi", "mi"]


def _p(X, y, C, measures=ALL, n_perm=499):
    return {m: r["p"] for m, r in associate(X, y, C, measures, n_perm=n_perm, seed=0, batch=100).items()}


def test_linear_nonmonotone_and_null_dependence():
    rng = np.random.default_rng(2)
    n = 200
    x = rng.uniform(-1, 1, size=n)
    X = np.column_stack([x, x, rng.normal(size=n)])
    C = np.ones((n, 1))
    lin = _p(X[:, :1], x + 0.5 * rng.normal(size=n), C)
    assert all(lin[m][0] < 0.01 for m in ALL), lin
    quad = _p(X[:, :1], x ** 2 + 0.1 * rng.normal(size=n), C)
    assert all(quad[m][0] > 0.05 for m in ("pearson", "spearman", "kendall")), quad
    assert all(quad[m][0] < 0.01 for m in ("dcor", "hsic", "xi", "mi")), quad
    null = _p(X[:, 2:], rng.normal(size=n), C)
    # one null feature x 7 measures at 0.05 fails ~30% of seeds by chance; calibration is tested below
    assert all(null[m][0] > 0.01 for m in ALL), null


def test_null_p_values_are_roughly_uniform():
    rng = np.random.default_rng(3)
    n = 120
    X = rng.normal(size=(n, 200))
    p = _p(X, rng.normal(size=n), np.ones((n, 1)), ["pearson", "xi", "mi"], n_perm=199)
    for m, v in p.items():
        assert 0.02 < np.mean(v < 0.05) < 0.10, (m, np.mean(v < 0.05))


def test_adjustment_removes_confounded_association():
    rng = np.random.default_rng(4)
    n = 300
    z = rng.normal(size=n)
    X = (z + 0.5 * rng.normal(size=n))[:, None]
    y = z + 0.5 * rng.normal(size=n)
    whole = _p(X, y, np.ones((n, 1)), ["pearson", "dcor"])
    adj = _p(X, y, np.column_stack([np.ones(n), z]), ["pearson", "dcor"])
    assert whole["pearson"][0] < 0.01 and whole["dcor"][0] < 0.01
    assert adj["pearson"][0] > 0.05 and adj["dcor"][0] > 0.05


def test_freedman_lane_p_close_to_parametric_partial_r():
    rng = np.random.default_rng(5)
    n = 250
    z = rng.normal(size=(n, 2))
    X = z @ [0.5, -0.3] + rng.normal(size=n)
    y = z @ [0.4, 0.2] + 0.18 * X + rng.normal(size=n)
    C = np.column_stack([np.ones(n), z])
    r = associate(X[:, None], y, C, ["pearson"], n_perm=4999, seed=0)["pearson"]
    H = C @ np.linalg.pinv(C)
    rr, _ = stats.pearsonr(X - H @ X, y - H @ y)
    t = rr * np.sqrt((n - 3 - 2) / (1 - rr ** 2))
    p_param = 2 * stats.t.sf(abs(t), n - 3 - 2)
    assert np.isclose(r["value"][0], rr)
    assert abs(r["p"][0] - p_param) < 0.01, (r["p"][0], p_param)


def test_bootstrap_ci_brackets_estimate_and_constant_feature_is_nan():
    rng = np.random.default_rng(6)
    n = 150
    x = rng.normal(size=n)
    X = np.column_stack([x, np.full(n, 2.0)])
    r = associate(X, x + rng.normal(size=n), np.ones((n, 1)), ["pearson", "dcor"], n_perm=99, n_boot=200,
                  boot_measures=("pearson", "dcor"))
    for m in ("pearson", "dcor"):
        assert r[m]["ci_lo"][0] < r[m]["value"][0] < r[m]["ci_hi"][0]
        assert np.isnan(r[m]["value"][1]) and np.isnan(r[m]["p"][1])
    with pytest.raises(ValueError):
        associate(X, x, np.ones((n, 1)), ["xi"], n_perm=9, n_boot=10, boot_measures=("xi",))


def test_ordinal_logit_detects_ordinal_dependence():
    rng = np.random.default_rng(7)
    n = 300
    x = rng.normal(size=n)
    y = np.digitize(x + rng.logistic(size=n), [-1, 0.5, 1.5])  # 4 ordered categories
    X = np.column_stack([x, rng.normal(size=n)])
    r = associate(X, y, np.ones((n, 1)), ["pearson"], n_perm=9, ordinal=True)["ordinal_logit"]
    assert r["value"][0] > 0.5 and r["p"][0] < 1e-6
    assert r["p"][1] > 0.01


def test_polyserial_recovers_latent_correlation():
    rng = np.random.default_rng(9)
    rho = 0.6
    z = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=20000)
    y = np.digitize(z[:, 1], [-0.5, 0.3, 1.2]) * 2.0  # 4 ordered categories, codes 0, 2, 4, 6
    assert abs(polyserial(z[:, :1], y)[0] - rho) < 0.03
    r = associate(z[:500, :1], y[:500], np.ones((500, 1)), ["pearson"], n_perm=9, ordinal=True)["polyserial"]
    assert r["value"][0] > stats.pearsonr(z[:500, 0], y[:500])[0] > 0  # corrects the attenuation of coarse categories
    assert np.isnan(r["p"][0])


def test_cli_chunked_run_matches_single_run(tmp_path):
    rng = np.random.default_rng(8)
    n = 90
    ids = [f"s{i:03d}" for i in range(n)]
    dx = rng.choice(["CN", "MCI"], size=n)
    age = rng.normal(70, 5, size=n)
    f1 = rng.normal(size=n)
    # f2 also in the table (a stale copy): the block's copy must win
    pd.DataFrame({"subject_id": ids, "diagnosis": dx, "age": age, "f2": 0.0}).to_csv(tmp_path / "cov.csv", index=False)
    pd.DataFrame({"subject_id": ids, "score_a": f1 + rng.normal(size=n), "rest_a": rng.normal(size=n),
                  "score_b": rng.integers(0, 4, size=n).astype(float)}).to_csv(tmp_path / "tg.csv", index=False)
    feat = pd.DataFrame({"subject_id": ids, "f1": f1, "f2": rng.normal(size=n), "other": rng.normal(size=n)})
    feat.loc[3, "f2"] = np.nan
    feat.to_csv(tmp_path / "feat.csv", index=False)
    cfg = {"table": str(tmp_path / "cov.csv"), "targets_table": str(tmp_path / "tg.csv"),
           "targets": {"fam": ["score_a", "score_b"]},
           "blocks": {"b1": {"table": str(tmp_path / "feat.csv"), "prefixes": ["f"]}},
           "levels": {"whole": {"covariates": ["age"]}, "adj": {"covariates": ["age"], "factors": ["diagnosis"]},
                      "MCI": {"covariates": ["age"], "subset": {"diagnosis": ["MCI"]}},
                      "rest": {"covariates": ["age"], "target_covariates": {"score_a": ["rest_a"]}}},
           "measures": ["pearson", "xi", "mi"], "n_permutations": 99, "min_n": 20,
           "ordinal": {"targets": ["score_b"]}}
    single = dict(cfg, output_dir=str(tmp_path / "single"))
    chunked = dict(cfg, output_dir=str(tmp_path / "chunked"))
    for name, c in (("single", single), ("chunked", chunked)):
        with open(tmp_path / f"{name}.yaml", "w") as fh:
            yaml.safe_dump(c, fh)
    a = run_associate(str(tmp_path / "single.yaml"))
    for k in range(4):
        run_associate(str(tmp_path / "chunked.yaml"), task=k, ntasks=4)
    b = run_associate(str(tmp_path / "chunked.yaml"), merge=True)
    key = ["level", "block", "family", "target", "feature", "measure"]
    a, b = a.sort_values(key).reset_index(drop=True), b.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    assert set(a.feature) == {"f1", "f2"} and (a.n == a.groupby("level").n.transform("first")).all()
    assert (a[a.level == "whole"].n == n - 1).all()
    assert set(a.measure) == {"pearson", "xi", "mi", "ordinal_logit", "polyserial"}
    assert a.loc[a.measure != "polyserial", "q"].notna().all() and a.loc[a.measure == "polyserial", "q"].isna().all()
    assert set(a[a.level == "rest"].target) == {"score_a"}
    top = a[(a.level == "whole") & (a.target == "score_a") & (a.feature == "f1") & (a.measure == "pearson")]
    assert top.p.iloc[0] < 0.02
