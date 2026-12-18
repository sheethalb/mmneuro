"""Standard run outputs, the same for every experiment:

  config.yaml            the configuration as run (paths resolved)
  predictions.csv        one row per test prediction: target, group, level, split, subject, y_true, y_pred
  per_group_metrics.csv  task metrics per group (a fold, a site, a power-curve draw, or the pooled LOOCV set)
  summary.json           per target (and level): mean, sd_pop, sd_sample and n_groups of every metric,
                         plus any configured stats, the mm-neuro git commit and the run time
  stratified_metrics.csv only when `stratify:` is configured: metrics per (column, target, stratum)
  selection.csv          what each fitted model chose on the validation set (penalty, components, ...)
  DONE                   written last; its absence means the run did not finish
"""

import json
import math
import os
import subprocess

import yaml


def git_commit():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        return subprocess.run(["git", "-C", here, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _finite_or_null(v):
    """JSON value: numpy scalars as Python numbers, NaN/inf as null (undefined, not a number)."""
    if isinstance(v, dict):
        return {k: _finite_or_null(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite_or_null(x) for x in v]
    if hasattr(v, "item") and not isinstance(v, str):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def write_outputs(cfg, predictions, per_group, summary, output_dir, stratified=None, selection=None):
    """Write the standard outputs. A `DONE` marker is removed first and written last, so a run that
    fails part-way never leaves a directory that looks complete (even if an earlier run there did)."""
    os.makedirs(output_dir, exist_ok=True)
    done = os.path.join(output_dir, "DONE")
    if os.path.exists(done):
        os.remove(done)
    with open(os.path.join(output_dir, "config.yaml"), "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    predictions.to_csv(os.path.join(output_dir, "predictions.csv"), index=False)
    per_group.to_csv(os.path.join(output_dir, "per_group_metrics.csv"), index=False)
    if stratified is not None and len(stratified):
        stratified.to_csv(os.path.join(output_dir, "stratified_metrics.csv"), index=False)
    if selection is not None and len(selection):
        selection.to_csv(os.path.join(output_dir, "selection.csv"), index=False)
    with open(os.path.join(output_dir, "summary.json"), "w") as fh:
        json.dump(_finite_or_null(summary), fh, indent=2, default=str)
    with open(done, "w") as fh:
        fh.write(f"{summary.get('git_commit')}\n")
