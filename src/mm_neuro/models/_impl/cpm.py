"""Connectome-based Predictive Modeling (Lin et al. 2018; Shen et al. 2017
protocol) -- see archs/E1_cpm_arch.md.

fit_cpm/predict_cpm are single-target: CPM is inherently single-target
(edge selection is a per-target correlation), unlike this project's own
multi-output FC-MLP/GNN.
"""

import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression


def _vectorized_pearson(X, y):
    """Pearson r and two-sided p-value for every column of X against y,
    computed in one vectorized pass (not a per-edge python loop -- this runs
    per fold x feature_set x target, so needs to be fast over ~19900 edges).
    """
    n = X.shape[0]
    Xc = X - X.mean(axis=0, keepdims=True)
    yc = y - y.mean()
    denom_x = np.sqrt((Xc ** 2).sum(axis=0))
    denom_y = np.sqrt((yc ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (Xc.T @ yc) / (denom_x * denom_y)
    r = np.nan_to_num(r, nan=0.0)
    r = np.clip(r, -0.999999, 0.999999)
    df = n - 2
    t_stat = r * np.sqrt(df / (1 - r ** 2))
    p = 2 * stats.t.sf(np.abs(t_stat), df=df)
    return r, p


def fit_cpm(X_train, y_train, p_thresh=0.01):
    """X_train: (n_train, n_edges). y_train: (n_train,).
    Returns (pos_mask, neg_mask, lin_reg) -- all fit on train only, to be
    applied unchanged to test (the leakage-safety contract).
    """
    r, p = _vectorized_pearson(X_train, y_train)
    pos_mask = (r > 0) & (p < p_thresh)
    neg_mask = (r < 0) & (p < p_thresh)

    pos_score = X_train[:, pos_mask].sum(axis=1)
    neg_score = X_train[:, neg_mask].sum(axis=1)
    lin_reg = LinearRegression()
    lin_reg.fit(np.column_stack([pos_score, neg_score]), y_train)
    return pos_mask, neg_mask, lin_reg


def predict_cpm(X_test, pos_mask, neg_mask, lin_reg):
    pos_score = X_test[:, pos_mask].sum(axis=1)
    neg_score = X_test[:, neg_mask].sum(axis=1)
    return lin_reg.predict(np.column_stack([pos_score, neg_score]))
