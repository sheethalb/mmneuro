"""Stratified evaluation: score a run's predictions separately within subgroups (scanner, site,
age band, sex, diagnosis, ...).

Usable inside a run (the config's `stratify:` list) or afterwards on any `predictions.csv`:

    preds = pd.read_csv("work_dirs/<run>/predictions.csv")
    stratified_metrics(preds, Regression(targets=[...]), by="age", bins=[0, 65, 75, 120],
                       covariates=pd.read_csv("demographics.csv"))

Note for regression: R^2 within a stratum is measured against that stratum's own mean, so it is
usually lower than the overall R^2 when strata differ in mean score.
"""

import numpy as np
import pandas as pd

MISSING = "missing"


def assign_strata(values, bins=None, labels=None, names=None):
    """Stratum label (str) per value.
    Categorical (no `bins`): the value itself, optionally renamed via `names` ({1: "male"}).
    Numeric (`bins`): right-inclusive intervals, so bins [0, 2.0, 10] give (0, 2] and (2, 10],
    i.e. <=2.0 and >2.0; `labels` names the intervals. Missing or out-of-range -> "missing"."""
    s = pd.Series(values).reset_index(drop=True)
    if bins is not None:
        cut = pd.cut(pd.to_numeric(s, errors="coerce"), bins=bins, labels=labels, right=True)
        return cut.astype(object).where(cut.notna(), MISSING).astype(str)
    if names:
        s = s.map(lambda v: names.get(v, names.get(str(v), v)) if pd.notna(v) else v)
    return s.astype(object).where(s.notna(), MISSING).map(
        lambda v: str(int(v)) if isinstance(v, float) and v.is_integer() else str(v))


def stratified_metrics(predictions, task, by, bins=None, labels=None, names=None, covariates=None,
                       min_n=10, min_group_n=3, id_column="subject_id"):
    """One row per (target, stratum): n, the task's metrics on all of the stratum's pooled test
    predictions, and the primary metric's mean/SD across protocol groups (folds, sites, ...) that
    have at least `min_group_n` subjects in the stratum. Strata smaller than `min_n` are listed
    with `too_small=True` and no metrics.

    `predictions`: a run's predictions (target, group, subject_id, y_true, y_pred, ...). The
    stratifying column `by` is taken from it, or else from `covariates` (merged on `id_column`)."""
    df = predictions.copy()
    if by not in df.columns:
        if covariates is None or by not in covariates.columns:
            raise KeyError(f"stratify column {by!r} is in neither the predictions nor the covariates")
        cov = covariates[[id_column, by]].drop_duplicates()
        conflict = cov[id_column][cov[id_column].duplicated()]
        if len(conflict):
            raise ValueError(f"covariates give {id_column} {conflict.head(3).tolist()} more than one "
                             f"{by!r} value")
        df = df.merge(cov, on=id_column, how="left")
    df["stratum"] = assign_strata(df[by].to_numpy(), bins=bins, labels=labels, names=names).to_numpy()
    pm = task.primary_metric
    rows = []
    for (target, stratum), g in df.groupby(["target", "stratum"], sort=True):
        row = {"by": by, "target": target, "stratum": stratum, "n": len(g), "too_small": len(g) < min_n}
        if not row["too_small"]:
            row.update(task.metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy()))
            per_group = [task.metrics(gg["y_true"].to_numpy(), gg["y_pred"].to_numpy())[pm]
                         for _, gg in g.groupby("group") if len(gg) >= min_group_n]
            per_group = np.array([v for v in per_group if np.isfinite(v)])
            row[f"{pm}_group_mean"] = float(per_group.mean()) if len(per_group) else np.nan
            row[f"{pm}_group_sd"] = float(per_group.std(ddof=1)) if len(per_group) > 1 else np.nan
            row["n_groups"] = len(per_group)
        rows.append(row)
    return pd.DataFrame(rows)


def stratify_all(predictions, task, specs, covariates=None):
    """Apply every spec of a config's `stratify:` list; specs are dicts with `column` plus any of
    bins / labels / names / min_n / min_group_n."""
    out = []
    for spec in specs:
        spec = dict(spec)
        out.append(stratified_metrics(predictions, task, by=spec.pop("column"), covariates=covariates, **spec))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
