"""Linear baselines for classification."""

import logging

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from mm_neuro.models.base import Model
from mm_neuro.registry import register

C_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


@register("model", "logistic")
class Logistic(Model):
    """Standardized L2 logistic regression. C is chosen by validation AUC (first grid value without
    a validation set), then the model is refit on train + validation. Same procedure as rsfmri
    scripts/abide_loso.py::fit_predict. `predict` returns P(class 1)."""
    supported_tasks = ("classification",)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        grid = list(self.cfg.get("C_grid", C_GRID))
        max_iter = self.cfg.get("max_iter", 2000)
        best = grid[0]
        log = logging.getLogger("mm_neuro")
        if X_val is None or y_val is None:
            log.warning(f"logistic: no validation set, so C was not selected; using the first grid value C={best}")
        elif len(set(y_val)) < 2:
            log.warning(f"logistic: the validation set has one class, so C was not selected; "
                        f"using the first grid value C={best}")
        if X_val is not None and y_val is not None:
            sc = StandardScaler().fit(X_train)

            def val_auc(c):
                m = LogisticRegression(C=c, max_iter=max_iter).fit(sc.transform(X_train), y_train)
                return roc_auc_score(y_val, m.decision_function(sc.transform(X_val))) if len(set(y_val)) > 1 else 0.0
            best = max(grid, key=val_auc)
            X_train = np.concatenate([X_train, X_val])
            y_train = np.concatenate([y_train, y_val])
        scaler = StandardScaler().fit(X_train)
        self.state = (scaler, LogisticRegression(C=best, max_iter=max_iter).fit(scaler.transform(X_train), y_train))
        self.selected_C = best
        self.selected = {"C": best}
        return self

    def predict(self, X_test):
        scaler, model = self.state
        return model.predict_proba(scaler.transform(X_test))[:, 1]
