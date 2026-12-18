"""Runner: build every part from one config, run the protocol, score, write, log.

For each split, in order:
  1. feature extractors (optional): group-fitted ones are fit on the split's training subjects only;
  2. harmonizer: estimated from the training rows, applied to all rows;
  3. dataset.clean: NaN handling / masking of the dataset's own features;
  4. per target: fit the model on training rows that have the target (validation for model
     selection only) and predict the test rows that have it.
Predictions are pooled within each protocol group and scored by the task. With `seeds: [...]`
the whole protocol runs once per seed (passed to the model as `seed`); metrics are scored per seed
and averaged over seeds within each group before groups are summarized (rsfmri's convention for
its neural models: per fold, mean over seeds; then mean and SD over folds).

Usage: python -m mm_neuro.runner <config.yaml>
"""

import importlib.util
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

import mm_neuro.datasets.manifest  # noqa: F401  (registers parts)
import mm_neuro.features.base  # noqa: F401
import mm_neuro.features.tabular  # noqa: F401
import mm_neuro.harmonizers.base  # noqa: F401
import mm_neuro.harmonizers.combat  # noqa: F401
import mm_neuro.models.baselines  # noqa: F401
import mm_neuro.models.linear  # noqa: F401
import mm_neuro.models.literature  # noqa: F401
if importlib.util.find_spec("torch") is not None:  # optional dependency (neural models)
    import mm_neuro.models.neural  # noqa: F401
import mm_neuro.protocols.standard  # noqa: F401
import mm_neuro.tasks.classification  # noqa: F401
import mm_neuro.tasks.regression  # noqa: F401
from mm_neuro import stats
from mm_neuro.config import load_config
from mm_neuro.figures import FIGURES
from mm_neuro.registry import build, get
from mm_neuro.stratify import stratify_all
from mm_neuro.writers import git_commit, write_outputs

def _r2(y, p):
    ss_tot = np.sum((y - y.mean()) ** 2)
    return 1 - np.sum((y - p) ** 2) / ss_tot if ss_tot > 0 else float("nan")


def _pearson(y, p):
    from scipy.stats import pearsonr
    return pearsonr(y, p).statistic


# Stats a config can list under `stats:`, as a name or {type: name, ...parameters}. Each takes the
# pooled out-of-fold (y_true, y_pred) of one target, in fold order. Defaults match rsfmri
# scripts/run_main_table_inference.py (10,000 bootstrap resamples / permutations, seed 0).
STATS = {
    "bootstrap_ci": lambda yt, yp, n_bootstrap=10000, seed=0: dict(zip(
        ("r2", "ci_low", "ci_high"), stats.bootstrap_ci(yt, yp, metric_fn=_r2, n_bootstrap=n_bootstrap, seed=seed))),
    "permutation_pearson": lambda yt, yp, n_permutations=10000, seed=0: stats.permutation_test(
        yt, yp, metric_fn=_pearson, n_permutations=n_permutations, seed=seed, alternative="two-sided"),
}


def _stat_spec(entry):
    spec = {"type": entry} if isinstance(entry, str) else dict(entry)
    return spec.pop("type"), spec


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


def extract_features(cfg, data, split, cache):
    """Run the configured feature extractors on every subject of `data`. GROUP_FITTED extractors
    are fit on the split's training subjects only, or on training plus validation subjects if the
    extractor says `fit_on = "train_val"` (never on test subjects); SUBJECT_LEVEL outputs are
    cached across splits."""
    rows = data.meta.to_dict("records")
    blocks = []
    for k, fcfg in enumerate(cfg["features"]):
        ext = build("feature", fcfg)
        if ext.leakage_class == "GROUP_FITTED":
            fit_idx = split.train
            if getattr(ext, "fit_on", "train") == "train_val" and split.val is not None:
                fit_idx = np.concatenate([split.train, split.val])
            ext.fit([rows[i] for i in fit_idx])
            blocks.append(np.stack([ext.transform_checked(r) for r in rows]))
        else:
            # keyed by the subjects AND the values of the columns the extractor reads, so a later
            # split whose metadata differ for the same subjects is not served stale features
            src = data.meta[[c for c in ext.requires if c in data.meta.columns]]
            key = (k, tuple(data.ids), int(pd.util.hash_pandas_object(src, index=False).sum()))
            if key not in cache:
                cache[key] = np.stack([ext.transform_checked(r) for r in rows])
            blocks.append(cache[key])
    return np.hstack(blocks)


def split_features(cfg, dataset, data, split, cache):
    """Steps 1-3 for one split: the model-ready feature matrix for every row of `data`. Cached
    when nothing depends on the split (no harmonizer, no feature extractors)."""
    static = cfg["harmonizer"]["type"] == "none" and not cfg["features"]
    if static:
        # keyed by identity with the Data object held, not by id(): a freed fold's id() can be
        # reused by the next fold's Data, which would return the earlier fold's features
        hit = cache.get("static")
        if hit is not None and hit[0] is data:
            return hit[1]
    X = data.X
    n_own = X.shape[1]
    if cfg["features"]:
        F = extract_features(cfg, data, split, cache)
        X = np.hstack([X, F]) if cfg.get("features_mode", "replace") == "append" else F
        n_own = data.X.shape[1] if cfg.get("features_mode", "replace") == "append" else 0
    train_mask = np.zeros(len(X), bool)
    train_mask[split.train] = True
    X = np.asarray(build("harmonizer", cfg["harmonizer"]).fit_transform(X, data.meta, train_mask))
    if np.isinf(X).any():
        raise ValueError(f"{split.name}: {int(np.isinf(X).sum())} infinite feature values after "
                         f"harmonization; NaN marks an expected missing edge, infinity is an error")
    if n_own:
        X = np.hstack([dataset.clean(X[:, :n_own], data.meta), X[:, n_own:]])
    X = np.nan_to_num(X, nan=0.0)
    if static:
        cache["static"] = (data, X)
    return X


RESERVED = ("target", "group", "level", "split", "subject_id", "y_true", "y_pred", "seed")


def selection_of(model):
    """What the model chose on the validation set: its `selected` dict, else its selected_* attributes."""
    sel = getattr(model, "selected", None)
    if sel:
        return dict(sel)
    return {k[len("selected_"):]: v for k, v in vars(model).items() if k.startswith("selected_")}


def predict_all(cfg, dataset, task, protocol, log, selections=None):
    """Test predictions for every split. If `selections` is a list, one record per fitted model
    (split, target(s), chosen settings) is appended to it."""
    columns = list(build("harmonizer", cfg["harmonizer"]).required_columns)
    for fcfg in cfg["features"]:
        columns += list(build("feature", fcfg).requires)
    strat_cols = [s["column"] for s in cfg["stratify"]]
    clash = [c for c in strat_cols if c in RESERVED]
    if clash:
        raise ValueError(f"stratify column(s) {clash} clash with prediction columns {RESERVED}")
    columns += strat_cols
    rows, cache = [], {}
    for targets in task.target_groups():
        for data, split in protocol.splits(dataset, targets, columns=list(dict.fromkeys(columns))):
            task.check_targets(data.Y, targets)
            X = split_features(cfg, dataset, data, split, cache)
            selected = {}
            ok = ~np.isnan(data.Y).any(axis=1)  # subjects with every target of this group
            tr, te = split.train[ok[split.train]], split.test[ok[split.test]]
            va = None if split.val is None else split.val[ok[split.val]]
            strata = data.meta.iloc[te][strat_cols].to_dict("records") if strat_cols else [{}] * len(te)
            preds = None
            if getattr(get("model", cfg["model"]["type"]), "multi_output", False):
                # one fit on the whole target block (rsfmri's multi-target ridge, FC-MLP)
                model = build("model", cfg["model"])
                model.fit(X[tr], data.Y[tr], None if va is None else X[va], None if va is None else data.Y[va])
                preds = np.asarray(model.predict(X[te])).reshape(len(te), len(targets))
                if selection_of(model):
                    selected["all targets"] = selection_of(model)
            for j, target in enumerate(targets):
                if preds is None:
                    model = build("model", cfg["model"])
                    model.fit(X[tr], data.Y[tr, j], None if va is None else X[va],
                              None if va is None else data.Y[va, j])
                    if selection_of(model):
                        selected[target] = selection_of(model)
                y_hat = model.predict(X[te]) if preds is None else preds[:, j]
                for sid, yt, yp, st in zip(data.ids[te], data.Y[te, j], y_hat, strata):
                    rows.append({"target": target, "group": split.group, "level": split.level,
                                 "split": split.name, "subject_id": sid, "y_true": yt, "y_pred": yp, **st})
            if selections is not None:
                for tgt, sel in selected.items():
                    selections.append({"split": split.name, "group": split.group, "level": split.level,
                                       "target": tgt, "seed": cfg["model"].get("seed"), **sel})
            log.info(f"{split.name}: train={len(tr)} (harmonizer/features: {len(split.train)}) "
                     f"val={0 if va is None else len(va)} test={len(te)}"
                     + (f" selected {selected}" if selected else ""))
    return pd.DataFrame(rows)


def score(predictions, task):
    keys = ["target", "group"] + (["seed"] if "seed" in predictions.columns else [])
    rows = []
    for key, g in predictions.groupby(keys, sort=False):
        rows.append({**dict(zip(keys, key)), "level": g["level"].iloc[0], "n": len(g),
                     **task.metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy())})
    return pd.DataFrame(rows)


def seed_mean(per_group):
    """Per-group metrics averaged over seeds (unchanged when there is one run per group)."""
    if "seed" not in per_group.columns:
        return per_group
    return (per_group.drop(columns="seed").groupby(["target", "group", "level"], sort=False, dropna=False)
            .mean(numeric_only=True).reset_index())


def summarize(per_group, predictions, stat_names):
    per_group = seed_mean(per_group)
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
        if stat_names and pt["subject_id"].duplicated().any():
            raise ValueError(f"{target}: pooled stats {[_stat_spec(e)[0] for e in stat_names]} need one "
                             f"out-of-fold prediction per subject, but {int(pt['subject_id'].duplicated().sum())} "
                             f"subjects repeat (levels, draws or overlapping folds); analyse per level instead")
        for entry in stat_names:
            name, params = _stat_spec(entry)
            out.setdefault("stats", {})[name] = STATS[name](pt["y_true"].to_numpy(float), pt["y_pred"].to_numpy(float), **params)
        summary[target] = out
    return summary


def run(config_path):
    cfg = load_config(config_path)
    for kind, names, known in (("figure", cfg["figures"], FIGURES),
                               ("stat", [_stat_spec(e)[0] for e in cfg["stats"]], STATS)):
        unknown = [n for n in names if n not in known]
        if unknown:
            raise ValueError(f"unknown {kind}(s) {unknown}; available: {sorted(known)}")
    log = setup_logging(cfg["log_dir"])
    log.info(f"config {config_path} -> {cfg['output_dir']}")
    np.random.seed(cfg["seed"])
    t0 = time.time()
    dataset = build("dataset", cfg["dataset"])
    task = build("task", cfg["task"])
    protocol = build("protocol", cfg["protocol"])
    if cfg["stats"] and task.name != "regression":
        raise ValueError(f"stats {[_stat_spec(e)[0] for e in cfg['stats']]} are R^2/Pearson statistics of "
                         f"continuous predictions; they are not defined for a {task.name} task")
    model_cls = get("model", cfg["model"]["type"])
    if task.name not in model_cls.supported_tasks:
        raise ValueError(f"model {cfg['model']['type']!r} supports {model_cls.supported_tasks}, "
                         f"not task {task.name!r}")
    seeds = cfg.get("seeds")
    if seeds and (cfg["stats"] or cfg["stratify"]):
        raise ValueError("stats and stratify pool predictions, which `seeds:` would mix across seeds")
    selections = []
    if seeds:
        parts = []
        for s in seeds:
            log.info(f"seed {s}")
            cfg["model"]["seed"] = s
            parts.append(predict_all(cfg, dataset, task, protocol, log, selections).assign(seed=s))
        predictions = pd.concat(parts, ignore_index=True)
    else:
        predictions = predict_all(cfg, dataset, task, protocol, log, selections)
    per_group = score(predictions, task)
    stratified = stratify_all(predictions, task, cfg["stratify"])
    summary = {"targets": summarize(per_group, predictions, cfg["stats"]),
               "git_commit": git_commit(), "seconds": round(time.time() - t0, 1)}
    if len(stratified):
        pm = task.primary_metric
        summary["strata"] = [{k: r[k] for k in ("by", "target", "stratum", "n", "too_small", pm) if k in r}
                             for r in stratified.to_dict("records")]
    write_outputs(cfg, predictions, per_group, summary, cfg["output_dir"], stratified=stratified,
                  selection=pd.DataFrame(selections))
    outputs = {"predictions": predictions, "per_group": per_group, "stratified": stratified}
    for name in cfg["figures"]:
        for path in FIGURES[name](outputs, task, cfg["fig_dir"]):
            log.info(f"figure {path}")
    for target, s in summary["targets"].items():
        for level, m in s.items():
            if level != "stats":
                pm = task.primary_metric
                sd_s = m[pm]["sd_sample"]
                log.info(f"{target} [{level}]: mean {pm} over {m[pm]['n_groups']} groups {m[pm]['mean']:.3f} "
                         f"(sd_pop {m[pm]['sd_pop']:.3f}, sd_sample "
                         f"{'n/a' if sd_s is None else format(sd_s, '.3f')}); pooled metrics are in figures")
    return summary


if __name__ == "__main__":
    run(sys.argv[1])
