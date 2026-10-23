"""Tests for fc_repro_harness/eval/stats.py (REVISION_PLAN task C3).

Run:
    /home/woody/iwi5/iwi5145h/software/private/conda/envs/mri/bin/python tests/test_stats.py

The load-bearing tests are the ones with an independent reference: the
Nadeau-Bengio correction is checked against a hand-computed value from the
formula, and the permutation test against a case whose answer is known by
construction. Tests that only check the module against itself would pass even
if the statistics were wrong.
"""

import numpy as np
from scipy import stats as sps

from mm_neuro import stats as S

FAILURES = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def test_corrected_ttest_matches_hand_computation():
    """Independent check of the formula, computed by hand rather than by
    calling the function under test."""
    d = np.array([0.02, 0.05, -0.01, 0.03, 0.04])
    n_test, n_train = 175, 700          # a 5-fold split of 875 subjects

    J = len(d)
    var_d = d.var(ddof=1)
    var_corr = var_d * (1.0 / J + n_test / n_train)
    t_expected = d.mean() / np.sqrt(var_corr)
    p_expected = 2 * sps.t.sf(abs(t_expected), J - 1)

    t, p, dof = S.corrected_resampled_ttest(d, n_test, n_train)
    check("corrected t matches hand-computed formula", abs(t - t_expected) < 1e-12,
          f"{t:.6f} vs {t_expected:.6f}")
    check("corrected p matches hand-computed formula", abs(p - p_expected) < 1e-12)
    check("dof = J-1", dof == J - 1)


def test_correction_is_conservative():
    """The whole point: the corrected test must be strictly LESS significant
    than the naive one, for any non-degenerate input."""
    rng = np.random.default_rng(0)
    for trial in range(5):
        d = rng.normal(0.03, 0.02, size=5)
        _, p_naive = sps.ttest_1samp(d, 0.0)
        _, p_corr, _ = S.corrected_resampled_ttest(d, 175, 700)
        if not p_corr > p_naive:
            check(f"corrected p > naive p (trial {trial})", False,
                  f"naive={p_naive:.4g} corrected={p_corr:.4g}")
            return
    check("corrected p > naive p across trials", True)

    # And the penalty must not vanish as the number of folds grows -- that is
    # the property that makes 'just run more folds' an invalid fix.
    d_many = rng.normal(0.03, 0.02, size=200)
    _, p_naive_many = sps.ttest_1samp(d_many, 0.0)
    _, p_corr_many, _ = S.corrected_resampled_ttest(d_many, 175, 700)
    check("overlap penalty persists at large J", p_corr_many > p_naive_many,
          f"J=200: naive={p_naive_many:.3g} corrected={p_corr_many:.3g}")


def test_permutation_null_is_calibrated():
    """Under genuinely random data the p-value should be roughly uniform, so a
    single random case should only rarely be significant. Checks the null is
    not accidentally easy to beat."""
    rng = np.random.default_rng(1)
    y = rng.normal(size=200)
    yhat = rng.normal(size=200)          # unrelated by construction
    res = S.permutation_test(y, yhat, n_permutations=2000, seed=0, alternative="two-sided")
    check("unrelated data gives non-significant permutation p", res["p_value"] > 0.05,
          f"p={res['p_value']:.3f}")
    check("null centred near zero", abs(res["null_mean"]) < 0.05,
          f"null_mean={res['null_mean']:.4f}")

    # Strong true association must be detected.
    y2 = rng.normal(size=200)
    yhat2 = y2 + rng.normal(scale=0.5, size=200)
    res2 = S.permutation_test(y2, yhat2, n_permutations=2000, seed=0)
    check("strong association is detected", res2["p_value"] < 0.001,
          f"p={res2['p_value']:.5f}, observed={res2['observed']:.3f}")


def test_permutation_p_never_zero():
    """p must be (hits+1)/(n+1), so it can never be exactly 0 -- reporting
    p=0 from a finite permutation test is a category error."""
    rng = np.random.default_rng(2)
    y = rng.normal(size=300)
    yhat = y * 3 + rng.normal(scale=0.01, size=300)   # near-perfect
    res = S.permutation_test(y, yhat, n_permutations=500, seed=0)
    check("permutation p is bounded below by 1/(n+1)",
          res["p_value"] >= 1 / 501 - 1e-12 and res["p_value"] > 0,
          f"p={res['p_value']:.6f}")


def test_grouped_permutation_respects_groups():
    """With group-confounded data, an unrestricted shuffle should look
    significant while a within-group shuffle should not -- that difference is
    the entire reason the `groups` argument exists."""
    rng = np.random.default_rng(3)
    g = np.repeat([0, 1], 100)
    y = np.where(g == 0, rng.normal(-2, 0.5, 200), rng.normal(2, 0.5, 200))
    yhat = np.where(g == 0, rng.normal(-2, 0.5, 200), rng.normal(2, 0.5, 200))

    free = S.permutation_test(y, yhat, n_permutations=1000, seed=0)
    grouped = S.permutation_test(y, yhat, n_permutations=1000, seed=0, groups=g)
    check("unrestricted shuffle finds group-driven 'signal'", free["p_value"] < 0.01,
          f"p={free['p_value']:.4f}")
    check("within-group shuffle removes it", grouped["p_value"] > 0.05,
          f"p={grouped['p_value']:.4f}")


def test_random_effects_summary():
    est = [0.30, 0.25, 0.35, 0.28]
    var = [0.01, 0.01, 0.01, 0.01]
    r = S.random_effects_summary(est, var)
    check("pooled estimate lies within the range of inputs",
          min(est) <= r["pooled"] <= max(est), f"pooled={r['pooled']:.4f}")
    check("tau2 is non-negative", r["tau2"] >= 0, f"tau2={r['tau2']:.5f}")
    check("k counts the sites", r["k"] == 4)

    # Highly heterogeneous inputs must yield a wider interval than homogeneous
    # ones with identical within-site variance.
    het = S.random_effects_summary([0.0, 0.6, -0.3, 0.9], var)
    width_hom = r["CI_high"] - r["CI_low"]
    width_het = het["CI_high"] - het["CI_low"]
    check("heterogeneity widens the pooled CI", width_het > width_hom,
          f"{width_het:.3f} vs {width_hom:.3f}, I2={het['I2']:.0f}%")


if __name__ == "__main__":
    test_corrected_ttest_matches_hand_computation()
    test_correction_is_conservative()
    test_permutation_null_is_calibrated()
    test_permutation_p_never_zero()
    test_grouped_permutation_respects_groups()
    test_random_effects_summary()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        sys.exit(1)
    print("all stats tests passed")
