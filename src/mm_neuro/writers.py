"""Standard run outputs, the same for every experiment:

  config.yaml            the configuration as run (paths resolved)
  predictions.csv        one row per test prediction: target, group, level, split, subject, y_true, y_pred
  per_group_metrics.csv  task metrics per group (a fold, a site, a power-curve draw, or the pooled LOOCV set)
  summary.json           per target (and level): mean, sd_pop, sd_sample and n_groups of every metric,
                         plus any configured stats, the mm-neuro git commit and the run time
  stratified_metrics.csv only when `stratify:` is configured: metrics per (column, target, stratum)
"""

import json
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


def write_outputs(cfg, predictions, per_group, summary, output_dir, stratified=None):
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "config.yaml"), "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    predictions.to_csv(os.path.join(output_dir, "predictions.csv"), index=False)
    per_group.to_csv(os.path.join(output_dir, "per_group_metrics.csv"), index=False)
    if stratified is not None and len(stratified):
        stratified.to_csv(os.path.join(output_dir, "stratified_metrics.csv"), index=False)
    with open(os.path.join(output_dir, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=lambda v: v.item() if hasattr(v, "item") else str(v))
