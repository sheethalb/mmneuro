import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from mm_neuro.registry import register
from mm_neuro.tasks.base import Task


def regression_metrics(y_true, y_pred):
    """MAE, RMSE, MSE, median/P90/max AE, R2, Pearson r, Spearman r
    (copied from rsfmri common/metrics_regression.py)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    abs_err = np.abs(y_true - y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)
    pr, _ = pearsonr(y_true, y_pred)
    sr, _ = spearmanr(y_true, y_pred)
    return {
        "mae": mae, "rmse": rmse, "mse": mse,
        "median_ae": float(np.median(abs_err)),
        "p90_ae": float(np.percentile(abs_err, 90)),
        "max_ae": float(np.max(abs_err)),
        "r2": r2, "pearson_r": pr, "spearman_r": sr,
    }


@register("task", "regression")
class Regression(Task):
    name = "regression"
    primary_metric = "r2"

    def metrics(self, y_true, y_pred):
        return regression_metrics(y_true, y_pred)
