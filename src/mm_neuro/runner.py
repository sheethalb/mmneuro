"""Runner: build every part from one config, run the protocol, score, write, log.

For each split: fit the harmonizer on the training rows and transform all rows, then for each
target fit the model on train (validation for model selection only) and predict the test rows.
Predictions are pooled within each protocol group and scored by the task.

Usage: python -m mm_neuro.runner <config.yaml>
"""

import logging
import os
import sys
import time

import numpy as np
import pandas as pd

import mm_neuro.datasets.manifest  # noqa: F401  (registers parts)
import mm_neuro.harmonizers.base  # noqa: F401
import mm_neuro.models.linear  # noqa: F401
import mm_neuro.models.literature  # noqa: F401
import mm_neuro.protocols.standard  # noqa: F401
import mm_neuro.tasks.classification  # noqa: F401
import mm_neuro.tasks.regression  # noqa: F401
from mm_neuro import stats
from mm_neuro.config import load_config
from mm_neuro.registry import build, get
from mm_neuro.writers import git_commit, write_outputs

# Stats that can be listed in a config's `stats:`; each takes pooled (y_true, y_pred) for one target.
STATS = {
    "bootstrap_ci": lambda yt, yp: dict(zip(("r2", "ci_low", "ci_high"), stats.bootstrap_ci(yt, yp))),
    "permutation": lambda yt, yp: stats.permutation_test(yt, yp),
}


def setup_logging(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    log = logging.getLogger("mm_neuro")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(os.path.join(log_dir, "run.log")), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def predict_all(cfg, dataset, task, protocol, log):
    if cfg["features"]:
        raise NotImplementedError("feature extractors in the fold loop arrive in step 4")
    rows = []
    for targets in task.target_groups():
        for data, split in protocol.splits(dataset, targets):
            harmonizer = build("harmonizer", cfg["harmonizer"])
            harmonizer.fit(data.X[split.train], data.meta.iloc[split.train])
            X = harmonizer.transform(data.X, data.meta)
            for j, target in enumerate(targets):
                model = build("model", cfg["model"])
                has_val = split.val is not None
                model.fit(X[split.train], data.Y[split.train, j],
                          X[split.val] if has_val else None, data.Y[split.val, j] if has_val else None)
                y_pred = model.predict(X[split.test])
                for sid, yt, yp in zip(data.ids[split.test], data.Y[split.test, j], y_pred):
                    rows.append({"target": target, "group": split.group, "level": split.level,
                                 "split": split.name, "subject_id": sid, "y_true": yt, "y_pred": yp})
            log.info(f"{split.name}: train={len(split.train)} "
                     f"val={0 if split.val is None else len(split.val)} test={len(split.test)}")
    return pd.DataFrame(rows)


def score(predictions, task):
    rows = []
    for (target, group), g in predictions.groupby(["target", "group"], sort=False):
        rows.append({"target": target, "group": group, "level": g["level"].iloc[0], "n": len(g),
                     **task.metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy())})
    return pd.DataFrame(rows)


def summarize(per_group, predictions, stat_names):
    metric_cols = [c for c in per_group.columns if c not in ("target", "group", "level", "n")]
    summary = {}
    for target, g in per_group.groupby("target", sort=False):
        levels = [None] if g["level"].isna().all() else sorted(g["level"].dropna().unique())
        out = {}
        for level in levels:
            gl = g if level is None else g[g["level"] == level]
            out["all" if level is None else str(level)] = {
                m: {"mean": float(gl[m].mean()), "sd_pop": float(gl[m].std(ddof=0)),
                    "sd_sample": float(gl[m].std(ddof=1)) if gl[m].count() > 1 else None,
                    "n_groups": int(gl[m].count())}
                for m in metric_cols}
        pt = predictions[predictions["target"] == target]
        for name in stat_names:
            out.setdefault("stats", {})[name] = STATS[name](pt["y_true"].to_numpy(), pt["y_pred"].to_numpy())
        summary[target] = out
    return summary


def run(config_path):
    cfg = load_config(config_path)
    log = setup_logging(cfg["log_dir"])
    log.info(f"config {config_path} -> {cfg['output_dir']}")
    np.random.seed(cfg["seed"])
    t0 = time.time()
    dataset = build("dataset", cfg["dataset"])
    task = build("task", cfg["task"])
    protocol = build("protocol", cfg["protocol"])
    model_cls = get("model", cfg["model"]["type"])
    if task.name not in model_cls.supported_tasks:
        raise ValueError(f"model {cfg['model']['type']!r} supports {model_cls.supported_tasks}, "
                         f"not task {task.name!r}")
    predictions = predict_all(cfg, dataset, task, protocol, log)
    per_group = score(predictions, task)
    summary = {"targets": summarize(per_group, predictions, cfg["stats"]),
               "git_commit": git_commit(), "seconds": round(time.time() - t0, 1)}
    write_outputs(cfg, predictions, per_group, summary, cfg["output_dir"])
    for target, s in summary["targets"].items():
        for level, m in s.items():
            if level != "stats":
                pm = task.primary_metric
                log.info(f"{target} [{level}]: {pm} {m[pm]['mean']:.3f} "
                         f"(sd_pop {m[pm]['sd_pop']:.3f}, n_groups {m[pm]['n_groups']})")
    return summary


if __name__ == "__main__":
    run(sys.argv[1])
