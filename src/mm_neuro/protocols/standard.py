"""k-fold, leave-one-out, leave-one-site-out and power-curve protocols.

Each reproduces its rsfmri fc_repro_harness / sota counterpart: the same subject sets, split
assignment, validation selection and random seeds.
"""

import logging
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold as SKKFold
from sklearn.model_selection import train_test_split

from mm_neuro.datasets.manifest import read_table
from mm_neuro.protocols.base import Protocol, Split, has_targets
from mm_neuro.registry import register

ROLES = ("train", "val", "test")


def _check_split_labels(labels, ids, source):
    """Reject labels other than train/val/test and subjects listed more than once."""
    roles = pd.Series(labels).dropna().astype(str)
    bad = sorted(set(roles) - set(ROLES))
    if bad:
        raise ValueError(f"{source}: unknown split labels {bad}; expected train, val, test")
    dup = pd.Series(ids).duplicated()
    if dup.any():
        raise ValueError(f"{source}: {int(dup.sum())} subjects listed more than once, "
                         f"e.g. {pd.Series(ids)[dup].head(3).tolist()}")


@register("protocol", "kfold")
class KFold(Protocol):
    """Versioned split files, one per fold, with a train/val/test label per subject.
    `splits`: path with `{fold}`, or null to read the labels from the dataset's own `split_column`
    (per-fold feature manifests that carry their split, e.g. rsfmri's gICA features);
    `folds`: fold indices. Subjects without a label are left out of that fold. The dataset is
    reloaded per fold when its features differ by fold."""

    def __init__(self, splits=None, folds=(0, 1, 2, 3, 4), split_column="split"):
        self.splits_template = splits
        self.folds = list(folds)
        self.split_column = split_column

    def splits(self, dataset, targets, columns=()):
        log = logging.getLogger("mm_neuro")
        cached = None
        per_fold = "{fold}" in getattr(dataset, "features_manifest", "")
        tested, labelled = Counter(), set()
        for k in self.folds:
            data = dataset.load(targets, fold=k, columns=columns) if per_fold or cached is None else cached
            cached = data
            if self.splits_template is None:
                _check_split_labels(data.meta[self.split_column], data.ids, f"fold {k} column {self.split_column!r}")
                label = dict(zip(data.ids, data.meta[self.split_column]))
            else:
                path = dataset.resolve(self.splits_template.format(fold=k))
                sp = read_table(path, dataset.id_column)
                _check_split_labels(sp[self.split_column], sp[dataset.id_column], path)
                label = dict(zip(sp[dataset.id_column], sp[self.split_column]))
            lab = np.array([label.get(i) for i in data.ids], dtype=object)
            idx = {s: np.where(lab == s)[0] for s in ROLES}
            n_unlabelled = len(lab) - sum(len(v) for v in idx.values())
            if n_unlabelled:
                log.info(f"fold {k}: {n_unlabelled} loaded subjects have no split label and are left out")
            labelled |= {i for i, l in zip(data.ids, lab) if l in ROLES}
            tested.update(data.ids[idx["test"]])
            yield data, Split(name=f"fold{k}", group=f"fold{k}", train=idx["train"],
                              val=idx["val"] if len(idx["val"]) else None, test=idx["test"])
        twice = [i for i, c in tested.items() if c > 1]
        if twice:
            log.warning(f"k-fold: {len(twice)} subjects are in more than one fold's test set, "
                        f"e.g. {twice[:3]}; folds are not disjoint")
        never = labelled - set(tested)
        if never:
            log.warning(f"k-fold: {len(never)} labelled subjects are never in a test set over folds "
                        f"{self.folds}, e.g. {sorted(never)[:3]}")


@register("protocol", "loocv")
class LeaveOneOut(Protocol):
    """True leave-one-out over every loaded subject; predictions are pooled into one group."""

    def splits(self, dataset, targets, columns=()):
        data = dataset.load(targets, columns=columns)
        avail = has_targets(data)
        for i in range(len(avail)):
            yield data, Split(name=f"loo{i}", group="all", train=np.delete(avail, i), val=None,
                              test=avail[i:i + 1])


@register("protocol", "loso")
class LeaveOneSiteOut(Protocol):
    """Hold out each site with at least `min_group_n` subjects (after dropping subjects missing
    the targets); a random `val_frac` of the remaining sites' subjects is the validation set,
    stratified by the (single) target when `stratify_val` is true (for classification)."""

    def __init__(self, group_column, min_group_n=15, val_frac=0.2, seed=42, stratify_val=False):
        self.group_column = group_column
        self.min_group_n = min_group_n
        self.val_frac = val_frac
        self.seed = seed
        self.stratify_val = stratify_val

    def splits(self, dataset, targets, columns=()):
        data = dataset.load(targets, columns=[self.group_column, *columns])
        avail = has_targets(data)
        groups = data.meta[self.group_column].to_numpy()[avail]
        counts = {g: int((groups == g).sum()) for g in np.unique(groups)}
        for site in sorted(g for g, n in counts.items() if n >= self.min_group_n):
            te = avail[groups == site]
            rest = avail[groups != site]
            strat = data.Y[rest, 0] if self.stratify_val else None
            try:
                tr, va = train_test_split(rest, test_size=self.val_frac, random_state=self.seed, stratify=strat)
            except ValueError:  # a class too small to stratify: fall back to a plain random split
                tr, va = train_test_split(rest, test_size=self.val_frac, random_state=self.seed)
            yield data, Split(name=str(site), group=str(site), train=tr, val=va, test=te)


def _exact_allocation(counts, target_n):
    """Largest-remainder allocation of target_n over strata of size `counts` (sums to target_n)."""
    quota = np.asarray(counts, float) / np.sum(counts) * target_n
    n = np.floor(quota).astype(int)
    for i in np.argsort(-(quota - n), kind="stable")[: target_n - n.sum()]:
        n[i] += 1
    return n


def stratified_subsample(labels, target_n, seed=0, allocation="rounded"):
    """Draw target_n subjects keeping label proportions (copied from rsfmri
    fc_repro_harness/eval/power_curve.py, same rng calls and rounding).
    allocation "rounded" (default, reproduces rsfmri): each stratum rounded on its own, so the
    total can differ from target_n by one or two (e.g. 60 for 59 in three equal strata); the
    achieved n is the `n` column of per_group_metrics.csv. "exact": largest remainder, sums to
    target_n."""
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(labels))
    chosen = []
    labs = np.unique(labels)
    if allocation == "exact":
        exact = dict(zip(labs, _exact_allocation([np.sum(labels == l) for l in labs], target_n)))
    elif allocation != "rounded":
        raise ValueError(f"allocation must be 'rounded' or 'exact', got {allocation!r}")
    for lab in labs:
        idx_lab = idx_all[labels == lab]
        n_lab = exact[lab] if allocation == "exact" else max(1, round(len(idx_lab) / len(labels) * target_n))
        chosen.extend(rng.choice(idx_lab, size=min(n_lab, len(idx_lab)), replace=False))
    return np.array(sorted(chosen))


@register("protocol", "power_curve")
class PowerCurve(Protocol):
    """Sample-size sweep: for each N, several stratified draws, each evaluated by leave-one-out
    (N <= loocv_max_n) or shuffled k-fold, with fewer draws as N grows (rsfmri
    fc_repro_harness/eval/power_curve.py's compute-budget policy). Groups are (N, draw); `level`
    is N."""

    def __init__(self, n_list, stratify_column="diagnosis", n_bootstrap_max=20, n_bootstrap_min=3,
                 loocv_max_n=150, kfold_k=5, base_seed=0, allocation="rounded"):
        self.n_list = list(n_list)
        self.allocation = allocation
        self.stratify_column = stratify_column
        self.n_bootstrap_max = n_bootstrap_max
        self.n_bootstrap_min = n_bootstrap_min
        self.loocv_max_n = loocv_max_n
        self.kfold_k = kfold_k
        self.base_seed = base_seed

    def n_draws_for(self, n):
        if n <= 100:
            return self.n_bootstrap_max
        if n <= 300:
            return max(self.n_bootstrap_min, self.n_bootstrap_max // 2)
        if n <= 600:
            return max(self.n_bootstrap_min, self.n_bootstrap_max // 4)
        return self.n_bootstrap_min

    def splits(self, dataset, targets, columns=()):
        data = dataset.load(targets, columns=[self.stratify_column, *columns])
        avail = has_targets(data)
        labels = data.meta[self.stratify_column].to_numpy()[avail]
        for n in self.n_list:
            for d in range(self.n_draws_for(n)):
                seed = self.base_seed * 1000 + d
                idx = avail[stratified_subsample(labels, n, seed=seed, allocation=self.allocation)]
                group = f"N{n}_draw{d}"
                if n <= self.loocv_max_n:
                    for i in range(len(idx)):
                        yield data, Split(name=f"{group}_loo{i}", group=group,
                                          train=np.delete(idx, i), val=None, test=idx[i:i + 1], level=n)
                else:
                    kf = SKKFold(n_splits=min(self.kfold_k, len(idx)), shuffle=True, random_state=seed)
                    for f, (tr, te) in enumerate(kf.split(idx)):
                        yield data, Split(name=f"{group}_fold{f}", group=group, train=idx[tr],
                                          val=None, test=idx[te], level=n)
