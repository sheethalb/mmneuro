"""ComBat harmonization (neuroCombat), fit on training rows only, applied to all rows.

`impute_with_train_mean` and the fit/apply logic are copied from rsfmri pipeline/combat.py:
missing values are filled with the training-row column mean before ComBat (neuroCombat does not
handle NaN) and set back to NaN afterwards.
"""

import numpy as np
import pandas as pd

from mm_neuro.harmonizers.base import Harmonizer
from mm_neuro.registry import register


def impute_with_train_mean(X, train_mask):
    X = np.asarray(X, dtype=np.float64).copy()
    train_col_means = np.nanmean(X[train_mask], axis=0)
    train_col_means = np.nan_to_num(train_col_means, nan=0.0)
    nan_mask = np.isnan(X)
    X[nan_mask] = train_col_means[np.where(nan_mask)[1]]
    return X, train_col_means


def tr_group(tr):
    """ADNI TR clusters (copied from rsfmri scripts/apply_combat.py)."""
    for center, name in [(0.61, "0.61s"), (0.79, "0.79s"), (1.5, "1.5s"), (3.0, "3.0s"), (6.02, "6.02s")]:
        if abs(tr - center) < 0.15:
            return name
    return "other"


def tr_group_merged(tr):
    """ADNI TR clusters merged so every batch spans every diagnosis (rsfmri scripts/apply_combat.py)."""
    if tr < 1.0:
        return "0.61s+0.79s"
    if tr < 2.5:
        return "1.5s+2.25s"
    return "3.0s+6.02s"


BATCH_RULES = {None: lambda v: v, "tr_group": tr_group, "tr_group_merged": tr_group_merged}


@register("harmonizer", "combat")
class ComBat(Harmonizer):
    """
    batch_column: per-subject column defining batches (e.g. "tr", "site").
    batch_rule: optional mapping applied to that column ("tr_group", "tr_group_merged").
    protected: categorical columns whose effects ComBat keeps (missing -> "unknown").
    protected_continuous: continuous columns whose effects ComBat keeps.
    float32: round the output to float32, as rsfmri saved its harmonized features.
    """

    def __init__(self, batch_column, batch_rule=None, protected=(), protected_continuous=(), float32=False):
        if batch_rule not in BATCH_RULES:
            raise ValueError(f"unknown batch_rule {batch_rule!r}; available: {sorted(k for k in BATCH_RULES if k)}")
        self.batch_column = batch_column
        self.batch_rule = batch_rule
        self.protected = list(protected)
        self.protected_continuous = list(protected_continuous)
        self.float32 = float32

    @property
    def required_columns(self):
        return [self.batch_column, *self.protected, *self.protected_continuous]

    def _covars(self, meta):
        cov = pd.DataFrame({"batch": meta[self.batch_column].map(BATCH_RULES[self.batch_rule]).to_numpy()})
        for c in self.protected:
            cov[c] = meta[c].fillna("unknown").astype(str).to_numpy()
        for c in self.protected_continuous:
            cov[c] = meta[c].to_numpy(dtype=np.float64)
        return cov

    def fit_transform(self, X, meta, train_mask):
        """Fit on X[train_mask]; training rows get ComBat's own fitted output, all other rows are
        harmonized with neuroCombatFromTraining (exactly as rsfmri pipeline/combat.py did)."""
        from neuroCombat import neuroCombat, neuroCombatFromTraining
        train_mask = np.asarray(train_mask, dtype=bool)
        nan_mask = np.isnan(np.asarray(X, dtype=np.float64))
        X_imp, _ = impute_with_train_mean(X, train_mask)
        cov = self._covars(meta)
        result = neuroCombat(dat=X_imp[train_mask].T, covars=cov[train_mask].reset_index(drop=True),
                             batch_col="batch", categorical_cols=self.protected or None,
                             continuous_cols=self.protected_continuous or None)
        out = np.empty_like(X_imp)
        out[train_mask] = result["data"].T
        other = ~train_mask
        if other.any():
            out[other] = neuroCombatFromTraining(dat=X_imp[other].T, batch=cov["batch"].to_numpy()[other],
                                                 estimates=result["estimates"])["data"].T
        out[nan_mask] = np.nan
        return out.astype(np.float32).astype(np.float64) if self.float32 else out
