"""PLSR on accordance/discordance FC (Meskaldji et al. 2016) --
see archs/E2_plsr_accordance_arch.md.

n_components selected via inner CV on the fold's own train/val split (not
fixed) -- the original paper's own finding was that component count matters.
"""

import numpy as np
from sklearn.cross_decomposition import PLSRegression


def fit_plsr(X_train, y_train, X_val, y_val, max_components=10):
    """Selects n_components in [1, max_components] by val R^2, fit on train
    only (val used purely for model selection, never for fitting weights --
    same leakage contract as everything else in this project)."""
    best_r2, best_model, best_n = -np.inf, None, None
    for n in range(1, max_components + 1):
        if n >= min(X_train.shape[0], X_train.shape[1]):
            break
        model = PLSRegression(n_components=n)
        model.fit(X_train, y_train)
        y_val_pred = model.predict(X_val).ravel()
        ss_res = np.sum((y_val - y_val_pred) ** 2)
        ss_tot = np.sum((y_val - y_val.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else -np.inf
        if r2 > best_r2:
            best_r2, best_model, best_n = r2, model, n
    if best_model is None:
        raise ValueError("PLSR: no n_components gave a finite validation R^2 (constant validation "
                         "target, or too few training subjects/features)")
    return best_model, best_n


def predict_plsr(model, X_test):
    return model.predict(X_test).ravel()
