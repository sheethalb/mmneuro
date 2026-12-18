"""Size of ComBat's train/held-out transformation mismatch on ADNI (audit 2026-12-18, item 3).

With diagnosis protected, training rows are harmonized with their own diagnosis term, while
held-out rows (neuroCombatFromTraining) get the average training covariate contribution. Held-out
diagnosis cannot be used, so this is the deployed behaviour; here we only measure it. Each fold's
training rows are sent through both paths (fit on the first copy only) and compared, as a fraction
of each edge's SD across harmonized training rows."""
import os
import sys

import numpy as np
import pandas as pd

from mm_neuro.datasets.manifest import ManifestDataset
from mm_neuro.harmonizers.combat import ComBat

R = "/home/woody/iwi5/iwi5145h/MRI/rsfmri"
ds = ManifestDataset("data/features_manifest.csv", tables=["/home/vault/iwi5/iwi5145h/ADNI/mri_rsfmri_multimodal/manifest.csv"],
                     path_root=R)
data = ds.load([], columns=["tr", "diagnosis"])
rows = []
for k in range(5):
    sp = pd.read_csv(os.path.join(R, f"splits/split_cv_fold{k}.csv"), dtype={"subject_id": str})
    label = dict(zip(sp.subject_id, sp.split))
    tr = np.array([label.get(s) == "train" for s in data.ids])
    X, meta = data.X[tr], data.meta[tr].reset_index(drop=True)
    Z = ComBat("tr", batch_rule="tr_group", protected=["diagnosis"], float32=True).fit_transform(
        np.vstack([X, X]), pd.concat([meta, meta], ignore_index=True), np.r_[np.ones(len(X), bool), np.zeros(len(X), bool)])
    a, b = Z[: len(X)].astype(float), Z[len(X):].astype(float)
    ok = ~(np.isnan(a) | np.isnan(b))
    sd = np.nanstd(a, axis=0)
    d = np.abs(a - b)
    rel = np.where(ok & (sd > 0), d / sd, np.nan)
    by_dx = {dx: float(np.nanmedian(rel[(meta.diagnosis == dx).to_numpy()])) for dx in sorted(meta.diagnosis.dropna().unique())}
    rows.append({"fold": k, "n_train": len(X), "max_abs": float(np.nanmax(np.where(ok, d, np.nan))),
                 "median_abs": float(np.nanmedian(np.where(ok, d, np.nan))),
                 "median_rel_sd": float(np.nanmedian(rel)), "p99_rel_sd": float(np.nanpercentile(rel, 99)),
                 **{f"median_rel_sd_{dx}": v for dx, v in by_dx.items()}})
    print(rows[-1], flush=True)
out = pd.DataFrame(rows)
print(out.to_string(index=False))
if len(sys.argv) > 1:
    out.to_csv(sys.argv[1], index=False)
