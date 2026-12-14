import numpy as np

from mm_neuro.agreement import bh_q, icc_3_1, identification


def _icc_anova(a, b):
    """ICC(3,1) from the two-way ANOVA mean squares (Shrout & Fleiss 1979)."""
    Y = np.stack([a, b], axis=1)
    n, k = Y.shape
    gm = Y.mean()
    msr = k * ((Y.mean(axis=1) - gm) ** 2).sum() / (n - 1)
    ssc = n * ((Y.mean(axis=0) - gm) ** 2).sum()
    sst = ((Y - gm) ** 2).sum()
    mse = (sst - msr * (n - 1) - ssc) / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse)


def test_icc_matches_anova_form():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(40, 5))
    b = a + rng.normal(scale=0.7, size=(40, 5)) + 0.3
    got = icc_3_1(a, b)
    want = [_icc_anova(a[:, j], b[:, j]) for j in range(5)]
    assert np.allclose(got, want)


def test_identical_pipelines_agree_perfectly():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 200))
    assert np.allclose(icc_3_1(X, X), 1.0)
    assert identification(X, X) == 100.0


def test_bh_matches_scipy():
    from scipy import stats
    p = np.random.default_rng(2).uniform(size=50) ** 3
    assert np.allclose(bh_q(p), stats.false_discovery_control(p))
