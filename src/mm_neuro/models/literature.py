"""Literature methods. Each wraps fit/predict functions copied unchanged from rsfmri `sota/`
(now in `models/_impl/`), with the same config keys and defaults as rsfmri's fc_repro_harness."""

import logging

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from mm_neuro.models._impl.cpm import fit_cpm, predict_cpm
from mm_neuro.models._impl.cpm_faithful import fit_cpm_faithful, predict_cpm_faithful
from mm_neuro.models._impl.curvature_ridge import ALPHA_GRID as CURVATURE_ALPHA_GRID
from mm_neuro.models._impl.curvature_ridge import fit_ridge, predict_ridge
from mm_neuro.models._impl.gica_llsr import (fit_gica_topn_llsr, predict_gica_topn_llsr,
                                             rank_edges_by_target_correlation)
from mm_neuro.models._impl.plsr_accordance import fit_plsr, predict_plsr
from mm_neuro.models._impl.svr_fc import fit_svr, predict_svr
from mm_neuro.models.base import Model
from mm_neuro.registry import register


def _require_val(name, X_val, y_val):
    if X_val is None or y_val is None:
        raise ValueError(f"{name} needs a validation split for model selection")
    if np.ptp(np.asarray(y_val, dtype=float)) == 0:
        raise ValueError(f"{name}: the validation target is constant (one class), so no candidate "
                         f"can be scored for model selection")


@register("model", "cpm")
class CPM(Model):
    """Pearson-selected positive/negative networks, combined 2-predictor regression."""

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.state = fit_cpm(X_train, y_train, p_thresh=self.cfg.get("p_thresh", 0.01))
        return self

    def predict(self, X_test):
        return predict_cpm(X_test, *self.state)


@register("model", "cpm_faithful")
class CPMFaithful(Model):
    """Lin et al. 2018: Spearman edge selection, separate positive- and negative-network models.
    `network: positive|negative` picks which prediction `predict` returns (default positive)."""

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.state = fit_cpm_faithful(X_train, y_train, p_thresh=self.cfg.get("p_thresh", 0.01))
        return self

    def predict(self, X_test):
        pred_pos, pred_neg = predict_cpm_faithful(X_test, *self.state)
        return pred_neg if self.cfg.get("network", "positive") == "negative" else pred_pos


@register("model", "plsr")
class PLSR(Model):
    """n_components (1..max_components) re-selected per split by validation R^2."""

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        _require_val("plsr", X_val, y_val)
        self.state, self.selected_n_components = fit_plsr(
            X_train, y_train, X_val, y_val, max_components=self.cfg.get("max_components", 10))
        return self

    def predict(self, X_test):
        return predict_plsr(self.state, X_test)


@register("model", "plsr_faithful")
class PLSRFaithful(Model):
    """Meskaldji et al. 2016: fixed n_components (default 5), no re-selection."""

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.state = PLSRegression(n_components=self.cfg.get("n_components", 5)).fit(X_train, y_train)
        return self

    def predict(self, X_test):
        return self.state.predict(X_test).ravel()


@register("model", "svr")
class SVR(Model):
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.state = fit_svr(X_train, y_train, C=self.cfg.get("C", 1.0),
                             kernel=self.cfg.get("kernel", "linear"))
        return self

    def predict(self, X_test):
        return predict_svr(self.state, X_test)


def feature_grid_for(n_edges, n_train=None):
    """Every 5 features up to n_edges, capped at n_train // 2 (copied from rsfmri
    sota/train_gica.py)."""
    cap = n_edges
    if n_train is not None:
        cap = min(cap, max(5, n_train // 2))
    grid = list(range(5, cap, 5))
    if not grid or grid[-1] != cap - 1:
        grid.append(cap - 1)
    return grid


@register("model", "gica_llsr")
class GicaLLSR(Model):
    """Duc et al. 2020: top-N edges by target correlation + Cauchy-robust regression."""

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        _require_val("gica_llsr", X_val, y_val)
        grid = self.cfg.get("n_features_grid") or feature_grid_for(X_train.shape[1], n_train=len(X_train))
        self.state = fit_gica_topn_llsr(X_train, y_train, X_val, y_val, grid)
        self.selected_n_features = self.state[2]
        return self

    def predict(self, X_test):
        return predict_gica_topn_llsr(self.state, X_test)


@register("model", "curvature")
class Curvature(Model):
    """Ridge on curvature features, alpha selected by validation R^2."""

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        _require_val("curvature", X_val, y_val)
        self.state = fit_ridge(X_train, y_train, X_val, y_val,
                               alpha_grid=self.cfg.get("alpha_grid", CURVATURE_ALPHA_GRID))
        return self

    def predict(self, X_test):
        return predict_ridge(self.state, X_test)


RIDGE_ALPHA_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


@register("model", "ridge")
class RidgeModel(Model):
    """Standardized ridge, alpha selected by validation R^2 (first grid value without val)."""

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        alpha_grid = self.cfg.get("alpha_grid", RIDGE_ALPHA_GRID)
        scaler = StandardScaler().fit(X_train)
        Xtr = scaler.transform(X_train)
        best_alpha = alpha_grid[0]
        if (X_val is None or y_val is None) and len(alpha_grid) > 1:
            logging.getLogger("mm_neuro").warning(
                f"ridge: no validation set, so alpha was not selected; using the first grid value alpha={best_alpha}")
        if X_val is not None and y_val is not None and len(alpha_grid) > 1:
            Xv = scaler.transform(X_val)
            best_r2 = -np.inf
            for a in alpha_grid:
                r2 = r2_score(y_val, Ridge(alpha=a).fit(Xtr, y_train).predict(Xv))
                if r2 > best_r2:
                    best_alpha, best_r2 = a, r2
        self.state = {"scaler": scaler, "model": Ridge(alpha=best_alpha).fit(Xtr, y_train),
                      "alpha": best_alpha}
        self.selected = {"alpha": best_alpha}
        return self

    def predict(self, X_test):
        return self.state["model"].predict(self.state["scaler"].transform(X_test))


@register("model", "gica_logreg")
class GicaLogReg(Model):
    """AD-vs-CN on gICA-FC: edges ranked by |point-biserial correlation| with the label, top-N
    (grid as gica_llsr) chosen by validation AUC, logistic regression (max_iter=1000). Copied from
    rsfmri sota/gica_classify.py::fit_gica_topn_logreg. Returns P(class 1)."""
    supported_tasks = ("classification",)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        _require_val("gica_logreg", X_val, y_val)
        y_train, y_val = np.asarray(y_train).astype(np.int64), np.asarray(y_val).astype(np.int64)
        ranked = rank_edges_by_target_correlation(X_train, y_train.astype(np.float64))
        best_auc, best = -np.inf, None
        for n in self.cfg.get("n_features_grid") or feature_grid_for(X_train.shape[1], n_train=len(X_train)):
            if n >= X_train.shape[1]:
                continue
            idx = ranked[:n]
            model = LogisticRegression(max_iter=1000).fit(X_train[:, idx], y_train)
            if len(np.unique(y_val)) < 2:
                continue
            auc = roc_auc_score(y_val, model.predict_proba(X_val[:, idx])[:, 1])
            if auc > best_auc:
                best_auc, best = auc, (idx, model, n)
        if best is None:
            raise ValueError("gica_logreg: no feature count could be scored on the validation set")
        self.state = best
        self.selected_n_features = best[2]
        return self

    def predict(self, X_test):
        idx, model, _ = self.state
        return model.predict_proba(X_test[:, idx])[:, 1]
