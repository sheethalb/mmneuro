"""Figures drawn from a run's standard outputs, selected by name in a config's `figures:` list.

Each function takes (outputs, task, fig_dir) and returns the paths it wrote; `outputs` holds the
run's `predictions`, `per_group` and `stratified` DataFrames. A new figure is a new function
added to FIGURES.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402


def _save(fig, fig_dir, name):
    os.makedirs(fig_dir, exist_ok=True)
    path = os.path.join(fig_dir, f"{name}.pdf")
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path[:-4] + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def group_metrics(outputs, task, fig_dir):
    """Primary metric per protocol group (fold / site / draw), one panel per target."""
    pg = outputs["per_group"]
    pm = task.primary_metric
    paths = []
    for target, g in pg.groupby("target", sort=False):
        fig, ax = plt.subplots(figsize=(max(4, 0.45 * len(g) + 2), 3.2))
        ax.bar(g["group"].astype(str), g[pm], color="#1f5fa8")
        ax.axhline(g[pm].mean(), color="#c0392b", linestyle="--", linewidth=1, label=f"mean {g[pm].mean():.3f}")
        ax.axhline(0.5 if pm == "auc" else 0.0, color="grey", linewidth=0.8)
        ax.set_ylabel(pm)
        ax.set_title(f"{target}: {pm} per group")
        ax.tick_params(axis="x", rotation=60)
        ax.legend(fontsize=8)
        paths.append(_save(fig, fig_dir, f"group_metrics_{target}"))
    return paths


def pred_vs_true(outputs, task, fig_dir):
    """Regression: predicted vs. true scatter. Classification: pooled ROC curve."""
    pr = outputs["predictions"]
    paths = []
    for target, g in pr.groupby("target", sort=False):
        fig, ax = plt.subplots(figsize=(4, 4))
        if task.name == "classification":
            fpr, tpr, _ = roc_curve(g["y_true"].astype(int), g["y_pred"])
            ax.plot(fpr, tpr, color="#1f5fa8", label=f"pooled AUC {task.metrics(g['y_true'], g['y_pred'])['auc']:.3f}")
            ax.plot([0, 1], [0, 1], color="grey", linewidth=0.8)
            ax.set_xlabel("false-positive rate")
            ax.set_ylabel("true-positive rate")
            ax.legend(fontsize=8)
        else:
            ax.scatter(g["y_true"], g["y_pred"], s=8, alpha=0.5, color="#1f5fa8")
            lo, hi = np.nanmin(g["y_true"]), np.nanmax(g["y_true"])
            ax.plot([lo, hi], [lo, hi], color="grey", linewidth=0.8)
            ax.set_xlabel(f"true {target}")
            ax.set_ylabel(f"predicted {target}")
        ax.set_title(f"{target}: pooled out-of-group predictions")
        paths.append(_save(fig, fig_dir, f"pred_vs_true_{target}"))
    return paths


def strata(outputs, task, fig_dir):
    """Primary metric per stratum, one panel per (stratify column, target); n under each bar."""
    st = outputs.get("stratified")
    if st is None or not len(st):
        return []
    pm = task.primary_metric
    paths = []
    for (by, target), g in st.groupby(["by", "target"], sort=False):
        g = g[~g["too_small"]]
        if not len(g):
            continue
        fig, ax = plt.subplots(figsize=(max(3.5, 0.6 * len(g) + 2), 3.2))
        ax.bar([f"{s}\nn={n}" for s, n in zip(g["stratum"], g["n"])], g[pm], color="#2e8b57")
        ax.axhline(0.5 if pm == "auc" else 0.0, color="grey", linewidth=0.8)
        ax.set_ylabel(f"{pm} (pooled within stratum)")
        ax.set_title(f"{target} by {by}")
        paths.append(_save(fig, fig_dir, f"strata_{by}_{target}"))
    return paths


def level_curve(outputs, task, fig_dir):
    """Primary metric vs. protocol level (e.g. sample size N of a power curve), mean +/- SD."""
    pg = outputs["per_group"]
    if pg["level"].isna().all():
        return []
    pm = task.primary_metric
    paths = []
    for target, g in pg.groupby("target", sort=False):
        agg = g.groupby("level")[pm].agg(["mean", "std"]).sort_index()
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.plot(agg.index, agg["mean"], "o-", color="#1f5fa8")
        ax.fill_between(agg.index, agg["mean"] - agg["std"], agg["mean"] + agg["std"], color="#1f5fa8", alpha=0.2)
        ax.set_xscale("log")
        ax.set_xlabel("level (e.g. N)")
        ax.set_ylabel(pm)
        ax.set_title(f"{target}: {pm} vs level")
        paths.append(_save(fig, fig_dir, f"level_curve_{target}"))
    return paths


FIGURES = {"group_metrics": group_metrics, "pred_vs_true": pred_vs_true, "strata": strata,
           "level_curve": level_curve}
