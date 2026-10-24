"""Ridge and gradient-boosting baselines, copied from the rsfmri scripts that produced the paper's
runs (baseline/train_ridge.py, baseline/train_xgboost.py). Inputs there were float32
[FC zeroed by mask, mask] vectors and raw targets (dataset: append_mask, dtype float32)."""

import numpy as np
from sklearn.linear_model import Ridge

from mm_neuro.models.base import Model
from mm_neuro.registry import register


@register("model", "ridge_fixed")
class RidgeFixed(Model):
    """Unscaled ridge with a fixed penalty (default alpha=1), fit jointly on all targets: the
    paper's appendix Ridge rows (baseline/train_ridge.py before val selection existed)."""
    multi_output = True

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.state = Ridge(alpha=self.cfg.get("alpha", 1.0)).fit(X_train, y_train)
        return self

    def predict(self, X_test):
        return self.state.predict(X_test)


@register("model", "ridge_val")
class RidgeVal(Model):
    """Unscaled ridge, one penalty shared by all targets, chosen by mean validation R^2 over
    `alpha_grid` (default logspace(-3, 5, 30)); refit on train only. baseline/train_ridge.py
    after 2026-09-24 (the tuned baseline)."""
    multi_output = True

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        grid = self.cfg.get("alpha_grid") or list(np.logspace(-3, 5, 30))
        best_a, best_v = None, -np.inf
        for a in grid:
            v_pred = Ridge(alpha=a).fit(X_train, y_train).predict(X_val)
            ss_res = np.sum((y_val - v_pred) ** 2, axis=0)
            ss_tot = np.sum((y_val - y_val.mean(axis=0)) ** 2, axis=0)
            v = float(np.mean(1 - ss_res / np.where(ss_tot == 0, np.nan, ss_tot)))
            if v > best_v:
                best_v, best_a = v, a
        self.selected_alpha = best_a
        self.state = Ridge(alpha=best_a).fit(X_train, y_train)
        return self

    def predict(self, X_test):
        return self.state.predict(X_test)


@register("model", "xgboost")
class XGBoostRegressor(Model):
    """XGBRegressor per target with fixed n_estimators (200) and max_depth (3), library defaults
    otherwise: the paper's appendix XGBoost rows (baseline/train_xgboost.py, fixed mode)."""

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        from xgboost import XGBRegressor
        self.state = XGBRegressor(n_estimators=self.cfg.get("n_estimators", 200),
                                  max_depth=self.cfg.get("max_depth", 3)).fit(X_train, y_train)
        return self

    def predict(self, X_test):
        return self.state.predict(X_test)
