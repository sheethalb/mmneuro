"""Top-N ranking (by |correlation with the continuous regression target|) +
Cauchy-robust linear regression (LLSR) on gICA-FC features -- see
archs/E3_gica_llsr_arch.md's "Gap analysis" section, options 1-2.

History (2026-07-28/30): the original implementation used SVM-RFE ranked on
AD-vs-CN classification accuracy (matching Duc et al.'s literal method), but
diagnosis showed two decisive negative results on the clean-replication
cohort:
1. The classification-accuracy selection criterion is unstable at the
   available validation-set size (10-27 minority-class subjects) -- whichever
   feature count gets lucky on those few subjects "wins," dragging the
   downstream regression around unpredictably (5 to 165 selected features
   across folds, wildly different R2).
2. Direct train-vs-test capacity checks showed the resulting model actually
   UNDERFITS (train R2=0.03-0.12 with 5 selected features) while feeding ALL
   378 features (no selection) causes catastrophic overfitting instead
   (train R2=1.000 exact interpolation since p>n, test R2=-0.86/-0.56 --
   worse than either alternative). The right feature count is somewhere
   between the two extremes, chosen by a criterion stable at this N.

Fix: rank all edges by |Pearson r| with the continuous regression target,
computed on the FULL training pool in one pass (no repeated small-sample
accuracy comparisons -- this is what made the classification-based approach
unstable), then sweep a small grid of candidate counts (well below n_train,
to avoid the p>n interpolation regime) chosen by validation R2.

Cauchy-robust LLSR unchanged from the prior implementation: IRLS with the
Cauchy weight function, tuning constant 2.385 (MATLAB robustfit(...,'cauchy')
default, which Duc et al. name explicitly) -- "LLSR" in the paper is robust
regression, not plain OLS.
"""

import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression


def cauchy_robust_regression(X, y, c=2.385, max_iter=50, tol=1e-6):
    """IRLS linear regression with the Cauchy weight function
    w_i = 1 / (1 + u_i^2), u_i = resid_i / (c * robust_scale) -- MATLAB's
    robustfit(...,'cauchy') with its default tuning constant, reproducing
    Duc et al.'s stated LLSR model (they name this constant, 2.385,
    directly). robust_scale is MAD/0.6745, the usual normal-consistent
    scale estimate used by IRLS M-estimators.
    """
    model = LinearRegression()
    model.fit(X, y)
    prev_coef = None
    for _ in range(max_iter):
        resid = y - model.predict(X)
        mad = np.median(np.abs(resid - np.median(resid)))
        scale = mad / 0.6745
        if scale < 1e-8:
            break
        u = resid / (c * scale)
        w = 1.0 / (1.0 + u ** 2)
        model = LinearRegression()
        model.fit(X, y, sample_weight=w)
        coef = np.concatenate([[model.intercept_], np.ravel(model.coef_)])
        if prev_coef is not None and np.max(np.abs(coef - prev_coef)) < tol:
            break
        prev_coef = coef
    return model


def rank_edges_by_target_correlation(X_train, y_train):
    """Returns edge indices sorted by |Pearson r| with y_train, descending
    -- computed once on the full training pool (no repeated small-sample
    evaluation, unlike the wrapper-RFE approach this replaces)."""
    corrs = np.zeros(X_train.shape[1])
    for j in range(X_train.shape[1]):
        col = X_train[:, j]
        if np.std(col) < 1e-9:
            continue
        r, _ = pearsonr(col, y_train)
        corrs[j] = abs(r) if np.isfinite(r) else 0.0
    return np.argsort(-corrs)


def fit_gica_topn_llsr(X_train, y_train, X_val, y_val, n_features_grid):
    """Rank edges by |correlation| with y_train (single pass over all
    training subjects), then pick n_features_to_select by validation R2
    over a small grid, then fit Cauchy-robust LLSR on the selected features.
    """
    ranked = rank_edges_by_target_correlation(X_train, y_train)

    best_r2, best_indices, best_model, best_n = -np.inf, None, None, None
    for n in n_features_grid:
        if n >= X_train.shape[1]:
            continue
        indices = ranked[:n]
        model = cauchy_robust_regression(X_train[:, indices], y_train)
        y_val_pred = model.predict(X_val[:, indices])
        ss_res = np.sum((y_val - y_val_pred) ** 2)
        ss_tot = np.sum((y_val - y_val.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else -np.inf
        if r2 > best_r2:
            best_r2, best_indices, best_model, best_n = r2, indices, model, n

    return best_indices, best_model, best_n


def predict_gica_topn_llsr(fitted, X_test):
    indices, model, _ = fitted
    return model.predict(X_test[:, indices])
