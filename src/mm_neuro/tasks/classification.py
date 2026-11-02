import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from mm_neuro.registry import register
from mm_neuro.tasks.base import Task


def classification_metrics(y_true, y_score, threshold=0.5):
    """Binary metrics from a continuous score (positive class = 1). AUC is NaN when a group has
    only one class. fp_rate_pct: % of negatives scored above the threshold. Metric set generalized
    from rsfmri common/metrics.py::full_metrics."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score > threshold).astype(int)
    two_classes = len(np.unique(y_true)) > 1
    return {
        "auc": roc_auc_score(y_true, y_score) if two_classes else float("nan"),
        "acc": accuracy_score(y_true, y_pred),
        "bal_acc": balanced_accuracy_score(y_true, y_pred) if two_classes else float("nan"),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
        "fp_rate_pct": 100.0 * float(y_pred[y_true == 0].mean()) if (y_true == 0).any() else float("nan"),
    }


@register("task", "classification")
class Classification(Task):
    """Binary classification. Targets must be 0/1 (or boolean); models return a score, and
    `threshold` turns it into a predicted class (0.5 for probabilities)."""
    name = "classification"
    primary_metric = "auc"

    def __init__(self, targets, joint_targets=True, threshold=0.5):
        super().__init__(targets, joint_targets)
        self.threshold = threshold

    def check_targets(self, Y, targets):
        for j, t in enumerate(targets):
            vals = np.unique(Y[~np.isnan(Y[:, j]), j])
            if not set(vals.tolist()) <= {0.0, 1.0}:
                raise ValueError(f"classification target {t!r} must be coded 0/1; found values "
                                 f"{vals[:6].tolist()}{' ...' if len(vals) > 6 else ''}")

    def metrics(self, y_true, y_pred):
        return classification_metrics(y_true, y_pred, threshold=self.threshold)
