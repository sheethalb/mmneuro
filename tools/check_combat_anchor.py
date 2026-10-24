"""A5: in-fold ComBat from raw ADNI FC must reproduce rsfmri's stored per-fold harmonized features
(data/fc_features_combat_cv/fold{k}/<id>.npy, written by scripts/apply_combat.py)."""
import os

import numpy as np
import pandas as pd

from mm_neuro.datasets.manifest import ManifestDataset
from mm_neuro.harmonizers.combat import ComBat

R = "/home/woody/iwi5/iwi5145h/MRI/rsfmri"
ds = ManifestDataset("data/features_manifest.csv", tables=["/home/vault/iwi5/iwi5145h/ADNI/mri_rsfmri_multimodal/manifest.csv"],
                     path_root=R)
data = ds.load([], columns=["tr", "diagnosis"])
worst_all = 0.0
for k in range(5):
    sp = pd.read_csv(os.path.join(R, f"splits/split_cv_fold{k}.csv"))
    label = dict(zip(sp.subject_id, sp.split))
    in_split = np.array([s in label for s in data.ids])
    train = np.array([label.get(s) == "train" for s in data.ids])
    X = ComBat("tr", batch_rule="tr_group", protected=["diagnosis"], float32=True).fit_transform(
        data.X[in_split], data.meta[in_split].reset_index(drop=True), train[in_split])
    ids = data.ids[in_split]
    worst, nan_mismatch = 0.0, 0
    for i, sid in enumerate(ids):
        stored = np.load(os.path.join(R, f"data/fc_features_combat_cv/fold{k}/{sid}.npy")).astype(np.float64)
        nan_mismatch += int((np.isnan(stored) != np.isnan(X[i])).sum())
        both = ~np.isnan(stored)
        worst = max(worst, float(np.max(np.abs(stored[both] - X[i][both]))))
    worst_all = max(worst_all, worst)
    print(f"fold{k}: {len(ids)} subjects, max |diff| = {worst:.3e}, NaN-position mismatches = {nan_mismatch}")
print(f"A5 {'ok' if worst_all <= 1e-12 else 'FAIL'}: max |diff| over all folds = {worst_all:.3e} (threshold 1e-12)")
