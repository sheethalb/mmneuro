"""Statistical inference for cross-validated model comparison (REVISION_PLAN task C3).

Three problems with the inference this project used before, all fixed here:

1. **The paired t-test across CV folds is anti-conservative.** eval/compare.py
   used scipy.stats.ttest_rel on per-fold metrics. That test assumes
   independent observations, but CV folds share training data -- any two folds
   of a 5-fold split have 3/4 of their training sets in common -- so the
   variance of the fold-to-fold difference is underestimated and p-values come
   out too small. Nadeau & Bengio (2003) give the correction, implemented in
   corrected_resampled_ttest below. Every paired comparison in the paper should
   use it rather than ttest_rel.

2. **No null distribution.** A metric being "positive" says nothing without
   knowing what the metric does under no association. permutation_test builds
   that null directly.

3. **Point estimates without intervals.** Handled by eval/metrics.py's
   bootstrap_ci, which is already validated; the helpers here reuse it rather
   than reimplementing.

Reference: Nadeau C, Bengio Y. Inference for the Generalization Error.
Machine Learning 52:239-281, 2003.
"""

import numpy as np
from scipy import stats


def corrected_resampled_ttest(diffs, n_test, n_train, alternative="two-sided"):
    """Nadeau & Bengio (2003) corrected resampled t-test for CV-fold differences.

    `diffs`: per-split differences (b - a), one per fold (or per repeat x fold).
    `n_test`, `n_train`: sizes of a single split's test and train sets.

    The ordinary paired t-test uses Var(mean_d) = sigma^2 / J. Because CV
    training sets overlap, that understates the true variance. The correction
    replaces it with

        Var_corrected = sigma^2 * (1/J + n_test/n_train)

    The second term is the overlap penalty and does NOT vanish as J grows,
    which is exactly why running more folds or more repeats cannot rescue the
    naive test. For standard k-fold, n_test/n_train = 1/(k-1), so a 5-fold
    comparison carries a 0.25 penalty on top of 1/J.

    Returns (t_stat, p_value, dof).
    """
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    J = len(d)
    if J < 2:
        return float("nan"), float("nan"), 0
    if n_train <= 0:
        raise ValueError("n_train must be positive")

    mean_d = d.mean()
    var_d = d.var(ddof=1)
    if var_d == 0:
        # Identical across every split: the t statistic is +-inf (or undefined at 0). The p-value
        # follows the direction of the alternative: a constant difference against the
        # alternative's direction is no evidence for it (p=1), never p=0.
        if mean_d == 0:
            return 0.0, 1.0, J - 1
        t = float(np.sign(mean_d) * np.inf)
        if alternative == "two-sided":
            return t, 0.0, J - 1
        if alternative == "greater":
            return t, (0.0 if mean_d > 0 else 1.0), J - 1
        if alternative == "less":
            return t, (0.0 if mean_d < 0 else 1.0), J - 1
        raise ValueError(f"unknown alternative {alternative!r}")

    var_corrected = var_d * (1.0 / J + n_test / n_train)
    t = mean_d / np.sqrt(var_corrected)
    dof = J - 1
    if alternative == "two-sided":
        p = 2 * stats.t.sf(abs(t), dof)
    elif alternative == "greater":
        p = stats.t.sf(t, dof)
    elif alternative == "less":
        p = stats.t.cdf(t, dof)
    else:
        raise ValueError(f"unknown alternative {alternative!r}")
    return float(t), float(p), int(dof)


def naive_vs_corrected(diffs, n_test, n_train):
    """Both p-values side by side, for reporting how much the correction
    mattered. Any comparison whose significance depends on which test is used
    should be described as inconclusive, not as a positive result."""
    d = np.asarray(diffs, dtype=float)
    d = d[~np.isnan(d)]
    _, p_naive = stats.ttest_1samp(d, 0.0)
    t_c, p_c, dof = corrected_resampled_ttest(d, n_test, n_train)
    return {
        "mean_diff": float(d.mean()),
        "n_splits": int(len(d)),
        "p_naive": float(p_naive),
        "p_corrected": p_c,
        "t_corrected": t_c,
        "dof": dof,
        "inflation_factor": float(p_c / p_naive) if p_naive > 0 else float("nan"),
        "conclusion_changes_at_0.05": bool((p_naive < 0.05) != (p_c < 0.05)),
    }


def permutation_test(y_true, y_pred, metric_fn=None, n_permutations=10000,
                     groups=None, seed=0, alternative="greater"):
    """Permutation null for an out-of-sample metric.

    Shuffles `y_pred` against `y_true` to build the distribution of the metric
    under no association, then reports where the observed value falls.

    `groups`: if given, permutation is restricted WITHIN each group (e.g. site
    or scanner). This matters whenever the target varies systematically by
    group -- an unrestricted shuffle would let group structure alone generate
    apparent signal, making the null too easy to beat.

    SCOPE, state this whenever the p-value is reported: this permutes
    already-out-of-sample predictions, so it tests the association between
    predictions and truth. It does NOT re-run model fitting under shuffled
    labels, which would additionally capture selection effects inside the
    pipeline but costs a full re-fit per permutation.

    Returns dict with observed, p_value, null mean/sd/max.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if metric_fn is None:
        def metric_fn(a, b):
            return stats.spearmanr(a, b).statistic

    observed = float(metric_fn(y_true, y_pred))
    if not np.isfinite(observed):
        raise ValueError(f"permutation test: the observed statistic is {observed} (constant predictions "
                         f"or targets?); a p-value is undefined")
    rng = np.random.default_rng(seed)

    if groups is not None:
        groups = np.asarray(groups)
        idx_by_group = [np.flatnonzero(groups == g) for g in np.unique(groups)]

    null = np.empty(n_permutations)
    for i in range(n_permutations):
        if groups is None:
            shuffled = rng.permutation(y_pred)
        else:
            shuffled = y_pred.copy()
            for idx in idx_by_group:
                shuffled[idx] = rng.permutation(y_pred[idx])
        null[i] = metric_fn(y_true, shuffled)

    n_nonfinite = int((~np.isfinite(null)).sum())
    if n_nonfinite:
        raise ValueError(f"permutation test: {n_nonfinite} of {n_permutations} null statistics are not "
                         f"finite; the p-value would be biased")
    if alternative == "greater":
        hits = int((null >= observed).sum())
    elif alternative == "two-sided":
        hits = int((np.abs(null) >= abs(observed)).sum())
    else:
        raise ValueError(f"unknown alternative {alternative!r}")
    # +1 in both terms: the observed value is itself one realisation under the
    # null, so a p-value of exactly 0 is not attainable and should not be printed.
    p = (hits + 1) / (n_permutations + 1)

    return {
        "observed": observed,
        "p_value": float(p),
        "n_permutations": int(n_permutations),
        "null_mean": float(null.mean()),
        "null_sd": float(null.std()),
        "null_max_abs": float(np.abs(null).max()),
        "grouped": groups is not None,
    }


def paired_bootstrap_auc(y_true, prob_a, prob_b, n_bootstrap=10000, seed=0):
    """Paired bootstrap for the AUC difference between two models scored on the
    SAME subjects. Resamples subjects (not predictions independently), which
    preserves the pairing -- the alternative of bootstrapping each model
    separately would discard exactly the correlation that makes the comparison
    powerful.

    Used instead of DeLong here because it extends unchanged to any metric and
    needs no closed-form variance.
    """
    from sklearn.metrics import roc_auc_score

    y_true = np.asarray(y_true)
    prob_a = np.asarray(prob_a, dtype=float)
    prob_b = np.asarray(prob_b, dtype=float)
    n = len(y_true)

    obs = float(roc_auc_score(y_true, prob_b) - roc_auc_score(y_true, prob_a))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue  # a resample with one class has no defined AUC
        diffs.append(roc_auc_score(y_true[idx], prob_b[idx])
                     - roc_auc_score(y_true[idx], prob_a[idx]))
    diffs = np.asarray(diffs)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {
        "auc_diff": obs,
        "CI_low": float(np.percentile(diffs, 2.5)),
        "CI_high": float(np.percentile(diffs, 97.5)),
        "p_value": float(min(p, 1.0)),
        "n_valid_bootstraps": int(len(diffs)),
    }


def random_effects_summary(estimates, variances):
    """DerSimonian-Laird random-effects pooling, for aggregating across
    leave-one-site-out folds.

    A fixed-effect average would assume every site estimates the same
    underlying quantity and weight purely by precision. Across sites that
    assumption is exactly what is in question, so the between-site variance
    tau^2 is estimated and added to each weight.

    Returns pooled estimate, CI, tau^2, and I^2 (share of total variance that
    is between-site rather than sampling noise).
    """
    y = np.asarray(estimates, dtype=float)
    v = np.asarray(variances, dtype=float)
    keep = ~(np.isnan(y) | np.isnan(v) | (v <= 0))
    y, v = y[keep], v[keep]
    k = len(y)
    if k == 0:
        return {"pooled": float("nan"), "k": 0}

    w = 1.0 / v
    fixed = np.sum(w * y) / np.sum(w)
    Q = float(np.sum(w * (y - fixed) ** 2))
    df = k - 1
    C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0

    w_re = 1.0 / (v + tau2)
    pooled = float(np.sum(w_re * y) / np.sum(w_re))
    se = float(np.sqrt(1.0 / np.sum(w_re)))
    return {
        "pooled": pooled,
        "se": se,
        "CI_low": pooled - 1.96 * se,
        "CI_high": pooled + 1.96 * se,
        "tau2": float(tau2),
        "Q": Q,
        "I2": float(max(0.0, (Q - df) / Q) * 100) if Q > 0 else 0.0,
        "k": int(k),
    }


def bootstrap_ci(y_true, y_pred, metric_fn=None, n_bootstrap=1000, ci=0.95, seed=0, return_n_valid=False):
    """Percentile bootstrap CI via subject-index resampling (with
    replacement). `metric_fn(y_true, y_pred) -> float`; defaults to R^2.
    Returns (point_estimate, lower, upper), plus the number of finite resamples if
    `return_n_valid`. Undefined resamples (e.g. a draw with constant y_true) are dropped; if fewer
    than half remain, the interval is NaN (not assessable).

    Validated 2026-08-08 against sota/runs_faithful/cpm_full/test_predictions.csv
    (real n=770): the point estimate matches the published R^2=0.043617 exactly,
    95% CI [-0.0167, 0.0991], stable across n_bootstrap settings and seeds. See
    fc_repro_harness/STATUS.md. tests/test_replication.py re-checks this as a
    regression anchor. (This docstring previously said "not yet validated" --
    that was stale, corrected 2026-09-22.)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    if metric_fn is None:
        def metric_fn(yt, yp):
            ss_res = np.sum((yt - yp) ** 2)
            ss_tot = np.sum((yt - yt.mean()) ** 2)
            return 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    point = metric_fn(y_true, y_pred)
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_vals[b] = metric_fn(y_true[idx], y_pred[idx])
    valid = boot_vals[np.isfinite(boot_vals)]
    if len(valid) < max(1, n_bootstrap // 2):
        lower = upper = float("nan")
    else:
        alpha = (1 - ci) / 2
        lower, upper = np.percentile(valid, [100 * alpha, 100 * (1 - alpha)])
    return (point, lower, upper, int(len(valid))) if return_n_valid else (point, lower, upper)
