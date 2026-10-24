"""Check the neural models' inputs against rsfmri's own dataset class, item by item (fold 0).

For three paper configs (flat FC-MLP with 5-parcel dropout and 5 covariates; dense-GCN graph input
with dropout; AD/CN classification with covariates) this builds rsfmri pipeline/dataset.py
FCRegressionDataset exactly as the original training scripts did, and mm-neuro's items through
the normal dataset -> runner feature path -> model, then requires every train/val/test item's x,
y and covariates to be identical. Training items are read twice, so the per-item dropout draws
are compared over two epochs' worth of the random stream.

Usage: python tools/check_neural_items.py
"""

import os
import sys

import numpy as np

RSFMRI = "/home/woody/iwi5/iwi5145h/MRI/rsfmri"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from mm_neuro.config import load_config  # noqa: E402
from mm_neuro.registry import build  # noqa: E402
from mm_neuro.runner import split_features  # noqa: E402

sys.path.insert(0, RSFMRI)
from pipeline.dataset import FCRegressionDataset  # noqa: E402
from pipeline.decoder import PerTargetStandardizer  # noqa: E402

SEED = 42
CASES = [  # (mm-neuro config, rsfmri dataset kwargs, rsfmri manifest_csv or None)
    ("fc_mlp_cov_apoe4_group", dict(features_manifest_csv="data/features_manifest_combat_fold0.csv",
                                    split_csv="splits/split_cv_fold0.csv",
                                    covariates_csv="data/demographics_covariates.csv"), None),
    ("gcn_group", dict(features_manifest_csv="data/features_manifest_combat_fold0.csv",
                       split_csv="splits/split_cv_fold0.csv", as_graph=True), None),
    ("fc_mlp_cov_classify", dict(features_manifest_csv="data/features_manifest_combat_adcn_fold0.csv",
                                 split_csv="splits/split_cv_adcn_fold0.csv",
                                 covariates_csv="data/demographics_covariates.csv"),
     "data/manifest_with_adlabel.csv"),
]

os.chdir(RSFMRI)  # the original scripts ran from the rsfmri root (relative fc_path values)
fails = 0
for name, kw, manifest_csv in CASES:
    cfg = load_config(os.path.join(ROOT, "configs/paper/deep", f"{name}.yaml"))
    dataset, task, protocol = build("dataset", cfg["dataset"]), build("task", cfg["task"]), build("protocol", cfg["protocol"])
    targets = task.targets
    columns = [c for f in cfg["features"] for c in build("feature", f).requires]
    data, split = next(protocol.splits(dataset, targets, columns=columns))
    X = split_features(cfg, dataset, data, split, {})
    ok = ~np.isnan(data.Y).any(axis=1)
    idx = {s: getattr(split, s)[ok[getattr(split, s)]] for s in ("train", "val", "test")}
    model = build("model", {**cfg["model"], "seed": SEED})
    y_tr = model._targets(data.Y[idx["train"]], fit=True)
    mine = {"train": model._items(X[idx["train"]], y_tr, fit=True, rng=np.random.default_rng(SEED)),
            "val": model._items(X[idx["val"]], model._targets(data.Y[idx["val"]])),
            "test": model._items(X[idx["test"]], model._targets(data.Y[idx["test"]]))}

    regression = cfg["model"]["type"] == "neural_regressor"
    standardizer = PerTargetStandardizer() if regression else None
    common = dict(kw, targets=targets, standardizer=standardizer)
    if manifest_csv:
        common["manifest_csv"] = manifest_csv
    dropout_n = cfg["model"].get("train_dropout_n_parcels", 0)
    theirs = {"train": FCRegressionDataset(**common, split="train", train_dropout_n_parcels=dropout_n, seed=SEED)}
    stats = theirs["train"].covariate_stats
    for s in ("val", "test"):
        extra = {"covariate_stats": stats} if kw.get("covariates_csv") else {}
        theirs[s] = FCRegressionDataset(**common, split=s, **extra)

    for s in ("train", "val", "test"):
        ids_same = list(data.ids[idx[s]]) == list(theirs[s].df["subject_id"])
        n_bad = 0 if ids_same else len(mine[s])
        bad_parts = {}
        passes = 2 if s == "train" else 1
        for _ in range(passes):
            for i in range(len(mine[s]) if ids_same else 0):
                a, b = mine[s][i], theirs[s][i]
                same = (np.array_equal(a["x"].numpy(), b["x"].numpy())
                        and np.array_equal(a["y"].numpy(), b["y"].numpy())
                        and (("covariates" in a) == ("covariates" in b))
                        and ("covariates" not in a or np.array_equal(a["covariates"].numpy(), b["covariates"].numpy())))
                n_bad += not same
                for part in ("x", "y", "covariates"):
                    if part in a and part in b and not np.array_equal(a[part].numpy(), b[part].numpy()):
                        diff = np.abs(a[part].numpy().astype(np.float64) - b[part].numpy())
                        bad_parts[part] = max(bad_parts.get(part, 0.0), float(diff.max()))
        n_items = len(mine[s]) * passes
        status = "ok  " if n_bad == 0 else "FAIL"
        fails += n_bad > 0
        print(f"{status} {name:24s} {s:5s} subjects/order identical={ids_same}  "
              f"{n_items - n_bad}/{n_items} items identical (x, y, covariates)"
              + (f"  [dropout {dropout_n} parcels, {passes} passes]" if s == "train" and dropout_n else "")
              + (f"  differing parts (max |diff|): {bad_parts}" if bad_parts else ""))

print(f"\n{'all items identical' if not fails else f'{fails} item set(s) differ'}")
sys.exit(1 if fails else 0)
