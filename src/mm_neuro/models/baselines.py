"""Ridge and gradient-boosting baselines, copied from the rsfmri scripts that produced the paper's
runs (baseline/train_ridge.py, baseline/train_xgboost.py). Inputs there were float32
[FC zeroed by mask, mask] vectors and raw targets (dataset: append_mask, dtype float32)."""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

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
        if X_val is None or y_val is None or len(y_val) == 0:
            raise ValueError("ridge_val selects alpha on validation subjects, but the split has none")
        best_a, best_v = None, -np.inf
        for a in grid:
            v_pred = Ridge(alpha=a).fit(X_train, y_train).predict(X_val)
            ss_res = np.sum((y_val - v_pred) ** 2, axis=0)
            ss_tot = np.sum((y_val - y_val.mean(axis=0)) ** 2, axis=0)
            v = float(np.mean(1 - ss_res / np.where(ss_tot == 0, np.nan, ss_tot)))
            if v > best_v:
                best_v, best_a = v, a
        if best_a is None:
            raise ValueError("ridge_val: no alpha gave a finite mean validation R^2 (a target is constant "
                             "on the validation subjects)")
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


@register("model", "ridge_abide")
class RidgeABIDE(Model):
    """Standardized ridge, alpha from `alpha_grid` (default 1e2..1e6) by validation R^2, then
    refit (scaler and model) on train + validation: rsfmri scripts/abide_baselines.py and
    abide_loso.py fit_predict (regression branch).
    `block_sizes` (optional): widths of the trailing feature blocks; the leading remainder is one
    more block. After standardizing, each block is scaled by 1/sqrt(its width), so every block
    carries the same total variance and a wide block (e.g. 19,900 FC edges) does not set the
    shared penalty alone."""

    def _weights(self, p):
        sizes = list(self.cfg.get("block_sizes") or [])
        if not sizes:
            return np.ones(p)
        lead = p - sum(sizes)
        if lead < 0:
            raise ValueError(f"block_sizes {sizes} sum to more than the {p} features")
        sizes = ([lead] if lead else []) + sizes
        return np.concatenate([np.full(n, 1 / np.sqrt(n)) for n in sizes])

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        grid = list(self.cfg.get("alpha_grid", (1e2, 1e3, 1e4, 1e5, 1e6)))
        w = self._weights(X_train.shape[1])
        sc = StandardScaler().fit(X_train)
        best = max(grid, key=lambda a: r2_score(
            y_val, Ridge(alpha=a).fit(sc.transform(X_train) * w, y_train).predict(sc.transform(X_val) * w)))
        X_all, y_all = np.concatenate([X_train, X_val]), np.concatenate([y_train, y_val])
        scaler = StandardScaler().fit(X_all)
        self.state = (scaler, w, Ridge(alpha=best).fit(scaler.transform(X_all) * w, y_all))
        self.selected_alpha = best
        return self

    def predict(self, X_test):
        scaler, w, model = self.state
        return model.predict(scaler.transform(X_test) * w)


@register("model", "train_mean")
class TrainMean(Model):
    """Predicts the training subjects' mean target for everyone (with `include_val`, the mean over
    training plus validation subjects, i.e. all training sites in leave-one-site-out)."""

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        y = y_train if not self.cfg.get("include_val", True) or y_val is None else np.concatenate([y_train, y_val])
        self.state = float(np.mean(y))
        return self

    def predict(self, X_test):
        return np.full(len(X_test), self.state)


@register("model", "logistic_fixed")
class LogisticFixed(Model):
    """Unscaled logistic regression, C=1, lbfgs, max_iter=1000: the paper's AD-vs-CN 'Ridge'
    classification row (rsfmri baseline/train_ridge_classify.py). Returns P(class 1)."""
    supported_tasks = ("classification",)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        from sklearn.linear_model import LogisticRegression
        self.state = LogisticRegression(C=self.cfg.get("C", 1.0), max_iter=self.cfg.get("max_iter", 1000)).fit(X_train, y_train)
        return self

    def predict(self, X_test):
        return self.state.predict_proba(X_test)[:, 1]


@register("model", "xgboost_clf")
class XGBoostClassifier(Model):
    """XGBClassifier (200 trees, depth 3, library defaults otherwise): the paper's AD-vs-CN
    XGBoost row (rsfmri baseline/train_xgboost_classify.py). Returns P(class 1)."""
    supported_tasks = ("classification",)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        from xgboost import XGBClassifier
        self.state = XGBClassifier(n_estimators=self.cfg.get("n_estimators", 200),
                                   max_depth=self.cfg.get("max_depth", 3)).fit(X_train, y_train)
        return self

    def predict(self, X_test):
        return self.state.predict_proba(X_test)[:, 1]
