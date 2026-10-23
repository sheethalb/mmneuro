"""Faithful CPM protocol, matching Lin et al. 2018's exact statistical
recipe (see papers/lin2018_cpm.md, extracted from the real paper via
markitdown -- not the one-paragraph summary in archs/E1_cpm_arch.md).

Two deviations from sota/cpm.py (kept separate, not overwritten -- that
file serves the existing SOTA-comparison tables and CPM deep-dive page):

1. Edge selection uses SPEARMAN rank correlation, not Pearson (paper:
   "Spearman's rank correlation between each... edge... and ADAS11").
2. The paper fits TWO SEPARATE single-predictor linear models (positive
   network alone, negative network alone) and reports each separately --
   not a combined 2-predictor regression.
"""

import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression


def _vectorized_spearman(X, y):
    """Spearman rho and two-sided p-value for every column of X against y,
    vectorized (rank-transform once, then Pearson-on-ranks math -- Spearman
    IS Pearson computed on ranks, this is the standard fast vectorization,
    not an approximation)."""
    n = X.shape[0]
    X_ranked = stats.rankdata(X, axis=0)
    y_ranked = stats.rankdata(y)
    Xc = X_ranked - X_ranked.mean(axis=0, keepdims=True)
    yc = y_ranked - y_ranked.mean()
    denom_x = np.sqrt((Xc ** 2).sum(axis=0))
    denom_y = np.sqrt((yc ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = (Xc.T @ yc) / (denom_x * denom_y)
    rho = np.nan_to_num(rho, nan=0.0)
    rho_clipped = np.clip(rho, -0.999999, 0.999999)
    df = n - 2
    t_stat = rho_clipped * np.sqrt(df / (1 - rho_clipped ** 2))
    p = 2 * stats.t.sf(np.abs(t_stat), df=df)
    return rho, p


def fit_cpm_faithful(X_train, y_train, p_thresh=0.01):
    """Returns (pos_mask, neg_mask, pos_reg, neg_reg) -- two SEPARATE
    single-predictor LinearRegression models, matching the paper's own
    reporting of positive-network-alone and negative-network-alone results
    (not a combined model)."""
    rho, p = _vectorized_spearman(X_train, y_train)
    pos_mask = (rho > 0) & (p < p_thresh)
    neg_mask = (rho < 0) & (p < p_thresh)

    pos_score = X_train[:, pos_mask].sum(axis=1)
    neg_score = X_train[:, neg_mask].sum(axis=1)

    pos_reg = LinearRegression().fit(pos_score.reshape(-1, 1), y_train)
    neg_reg = LinearRegression().fit(neg_score.reshape(-1, 1), y_train)
    return pos_mask, neg_mask, pos_reg, neg_reg


def predict_cpm_faithful(X_test, pos_mask, neg_mask, pos_reg, neg_reg):
    """Returns (pred_pos, pred_neg) -- predictions from each single-predictor
    model separately, matching the paper's own separate reporting."""
    pos_score = X_test[:, pos_mask].sum(axis=1)
    neg_score = X_test[:, neg_mask].sum(axis=1)
    pred_pos = pos_reg.predict(pos_score.reshape(-1, 1))
    pred_neg = neg_reg.predict(neg_score.reshape(-1, 1))
    return pred_pos, pred_neg
