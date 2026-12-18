"""Ridge regression on Forman-Ricci curvature features (E5, see
archs/E5_ricci_curvature_arch.md). Simplest standard regressor for a
moderate-dimension (200) dense vector -- the source paper never regresses
on curvature at all, so no method-specific choice is implied.

Curvature values have a much larger, more variable raw scale than the
Pearson-correlation-based features every other method in this project uses
(std ~19-25 per feature, unbounded, vs. Pearson r's [-1, 1]) -- StandardScaler
(fit train-only, applied frozen to test) is standard practice for Ridge.

alpha is selected via the fold's own val split (same leakage-safe
model-selection convention as sota/plsr_accordance.py's n_components search)
rather than fixed at sklearn's default of 1.0 -- verified that alpha=1.0 on
these features gives severely overfit, deeply negative test R2 (200
features / ~526 train subjects), improving monotonically up to alpha~1000
before over-regularizing back toward 0. A fixed default was not a safe
choice for this feature type the way it was for lower-dimension methods.
"""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ALPHA_GRID = (1.0, 10.0, 100.0, 1000.0, 10000.0)


def fit_ridge(X_train, y_train, X_val, y_val, alpha_grid=ALPHA_GRID):
    """Selects alpha by val R^2, fit on train only (val used purely for
    model selection, never for fitting weights)."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    best_r2, best_model, best_alpha = -np.inf, None, None
    for alpha in alpha_grid:
        model = Ridge(alpha=alpha)
        model.fit(X_train_scaled, y_train)
        y_val_pred = model.predict(X_val_scaled)
        ss_res = np.sum((y_val - y_val_pred) ** 2)
        ss_tot = np.sum((y_val - y_val.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else -np.inf
        if r2 > best_r2:
            best_r2, best_model, best_alpha = r2, model, alpha
    if best_model is None:
        raise ValueError("curvature ridge: no alpha gave a finite validation R^2 (constant validation target?)")
    return scaler, best_model, best_alpha


def predict_ridge(fitted, X_test):
    scaler, model, _ = fitted
    return model.predict(scaler.transform(X_test))
