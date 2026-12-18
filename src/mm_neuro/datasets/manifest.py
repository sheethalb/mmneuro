"""ManifestDataset: features listed in a CSV (one row per subject, one column holding the path to
that subject's .npy feature vector), targets and other columns merged in from further CSVs.

Merge order and filters reproduce rsfmri's sota/_common.py and fc_repro_harness/data/loaders.py
exactly: drop excluded subjects, optionally keep only full-coverage subjects, inner-merge each
table that contributes a needed column, then drop subjects missing any requested target.
"""

import os

import numpy as np
import pandas as pd

from mm_neuro.datasets.base import Data, Dataset
from mm_neuro.registry import register


def read_table(path, id_column="subject_id", **kw):
    """pd.read_csv with the subject ID and dropped-parcel columns kept as text, so IDs such as
    001 keep their leading zeros and a manifest whose only drops are single parcels ("2") is not
    read as numbers."""
    return pd.read_csv(path, dtype={id_column: str, "dropped_parcel_ids": str}, **kw)


def parse_dropped_ids(field):
    """Comma-separated 1-indexed parcel IDs -> list[int] (from rsfmri pipeline/dataset.py).
    Missing (None/NaN/empty) means no drops; an integral number is one parcel ID; anything that
    is not a whole number raises."""
    if field is None or (isinstance(field, float) and np.isnan(field)):
        return []
    if isinstance(field, (int, np.integer)) and not isinstance(field, bool):
        return [int(field)]
    if isinstance(field, (float, np.floating)):
        if not float(field).is_integer():
            raise ValueError(f"dropped_parcel_ids: {field!r} is not a whole parcel ID")
        return [int(field)]
    if not isinstance(field, str):
        raise ValueError(f"dropped_parcel_ids: cannot parse {field!r}")
    out = []
    for x in field.split(","):
        x = x.strip()
        if not x:
            continue
        if not x.isdigit():
            raise ValueError(f"dropped_parcel_ids: {x!r} in {field!r} is not a whole parcel ID")
        out.append(int(x))
    return out


def edge_validity_mask(dropped_parcel_ids, n_rois=200):
    """True where both endpoint parcels are valid, in upper-triangle edge order
    (from rsfmri pipeline/features.py)."""
    valid_parcel = np.ones(n_rois, dtype=bool)
    for pid in dropped_parcel_ids:
        if not 1 <= pid <= n_rois:
            raise ValueError(f"dropped parcel ID {pid} is outside 1..{n_rois}")
        valid_parcel[pid - 1] = False
    iu = np.triu_indices(n_rois, k=1)
    return valid_parcel[iu[0]] & valid_parcel[iu[1]]


def n_rois_from_edges(n_edges):
    """Inverse of n*(n-1)/2, so edge masking works for any atlas (from rsfmri sota/_common.py)."""
    n = round((1 + (1 + 8 * n_edges) ** 0.5) / 2)
    if n * (n - 1) // 2 != n_edges:
        raise ValueError(f"{n_edges} is not a triangular number; is this really an edge vector?")
    return n


def check_unique_ids(df, id_column, name):
    """Raise if `id_column` repeats: a repeated subject is scored twice under k-fold and can sit
    in its own training set under LOOCV, LOSO and the power curve."""
    dup = df[id_column].duplicated()
    if dup.any():
        raise ValueError(f"{name}: {int(dup.sum())} repeated {id_column} values, "
                         f"e.g. {df.loc[dup, id_column].head(3).tolist()}")


@register("dataset", "manifest")
class ManifestDataset(Dataset):
    """
    features_manifest: CSV path; may contain `{fold}` for per-fold feature files.
    tables: further CSVs merged on `id_column` (targets, site, diagnosis, ...). Only tables that
        contribute a needed column are merged: inner join if they supply a target (subjects need
        it), left join otherwise (covariates never drop subjects).
    path_root: base folder for relative paths (manifests and the per-subject files they list).
    feature_column: manifest column holding each subject's .npy path.
    edge_mask: "dropped_parcels" (zero edges touching a dropped parcel, using the manifest's
        `dropped_parcel_ids`) or "none".
    exclude_column: boolean manifest column of subjects to drop (skipped if absent).
    full_coverage_n_rois: if set, keep only subjects with `n_parcels_present` equal to it.
    meta_columns: extra per-subject columns to carry into `Data.meta`.
    derive: new columns extracted from an existing one by regex (first capture group), e.g.
        {site: {from: subject_id, regex: "^(\\d+)_S_"}} for ADNI's site prefix.
    order_by_table: order subjects as the first table lists them instead of as the features
        manifest does. Row order matters only for seeded random splits (e.g. LOSO's validation
        draw); rsfmri scripts/abide_loso.py ordered by the phenotype table.
    require_columns: drop subjects missing any of these columns (e.g. rsfmri's gICA
        classification kept only subjects with an MMSE score).
    append_mask: after cleaning, append the edge-validity mask as extra features (the input
        rsfmri's baseline/_common.py and FC-MLP used: [FC zeroed by mask, mask]).
    dtype: "float64" (default) or "float32" for features and targets (rsfmri's ridge/XGBoost
        baselines ran in float32).
    """

    def __init__(self, features_manifest, tables=(), path_root=None, id_column="subject_id",
                 feature_column="fc_path", edge_mask="dropped_parcels", exclude_column="excluded_qc",
                 full_coverage_n_rois=None, meta_columns=(), derive=None, order_by_table=False,
                 append_mask=False, dtype="float64", require_columns=(), name=None):
        if edge_mask not in ("dropped_parcels", "none"):
            raise ValueError(f"edge_mask must be 'dropped_parcels' or 'none', got {edge_mask!r}")
        self.features_manifest = features_manifest
        self.tables = list(tables)
        self.path_root = path_root
        self.id_column = id_column
        self.feature_column = feature_column
        self.edge_mask = edge_mask
        self.exclude_column = exclude_column
        self.full_coverage_n_rois = full_coverage_n_rois
        self.meta_columns = list(meta_columns)
        self.derive = dict(derive or {})
        self.order_by_table = order_by_table
        self.append_mask = append_mask
        self.require_columns = list(require_columns)
        self.dtype = np.dtype(dtype)
        self.name = name

    def resolve(self, p):
        """Absolute path for `p` (relative paths resolve against `path_root`)."""
        if os.path.isabs(p) or self.path_root is None:
            return p
        return os.path.join(self.path_root, p)

    def table(self, fold=None):
        """The merged per-subject table (before loading feature vectors)."""
        path = self.resolve(self.features_manifest.format(fold=fold))
        df = read_table(path, self.id_column)
        check_unique_ids(df, self.id_column, path)
        if self.exclude_column and self.exclude_column in df.columns:
            df = df[~df[self.exclude_column].fillna(False).astype(bool)].reset_index(drop=True)
        if self.full_coverage_n_rois is not None:
            df = df[df["n_parcels_present"] == self.full_coverage_n_rois].reset_index(drop=True)
        return df

    def load(self, targets, fold=None, columns=()):
        df = self.table(fold)
        wanted = list(dict.fromkeys([*targets, *self.meta_columns, *self.require_columns, *columns]))
        sources = [d["from"] for d in self.derive.values()]
        needed = [c for c in dict.fromkeys([*wanted, *sources]) if c not in df.columns and c not in self.derive]
        for t in self.tables:
            if not needed:
                break
            tab = read_table(self.resolve(t), self.id_column)
            cols = [c for c in needed if c in tab.columns]
            if cols:
                check_unique_ids(tab, self.id_column, self.resolve(t))
                # a table supplying a target restricts to its subjects; one supplying only other
                # columns (covariates, strata) must not drop anyone
                how = "inner" if any(c in targets for c in cols) else "left"
                df = df.merge(tab[[self.id_column, *cols]], on=self.id_column, how=how)
                needed = [c for c in needed if c not in cols]
        if needed:
            raise KeyError(f"columns {needed} not found in the features manifest or any table")
        for name, d in self.derive.items():
            df[name] = df[d["from"]].astype(str).str.extract(d["regex"], expand=False)
        if self.require_columns:
            df = df.dropna(subset=self.require_columns).reset_index(drop=True)
        check_unique_ids(df, self.id_column, "merged subject table")
        if self.order_by_table:
            first = read_table(self.resolve(self.tables[0]), self.id_column, usecols=[self.id_column])[self.id_column]
            rank = {sid: i for i, sid in enumerate(first)}
            df = df.iloc[np.argsort([rank[s] for s in df[self.id_column]], kind="stable")].reset_index(drop=True)

        X = np.stack([np.load(self.resolve(p)).astype(self.dtype) for p in df[self.feature_column]])
        Y = df[list(targets)].to_numpy(dtype=self.dtype)
        meta = df.drop(columns=[c for c in targets if c in df.columns])
        return Data(X=X, Y=Y, targets=list(targets), ids=df[self.id_column].to_numpy(), meta=meta)

    def clean(self, X, meta):
        """NaN -> 0, then (edge_mask: dropped_parcels) zero every edge touching a dropped parcel;
        with append_mask, the mask itself is appended as extra columns."""
        X = np.asarray(X, dtype=self.dtype)
        if np.isinf(X).any():
            raise ValueError(f"{int(np.isinf(X).sum())} infinite feature values; NaN marks an expected "
                             f"missing edge, infinity is an error upstream")
        X = np.nan_to_num(X, nan=0.0)
        if self.edge_mask == "none":
            return X
        n_rois = n_rois_from_edges(X.shape[1])
        fields = meta["dropped_parcel_ids"] if "dropped_parcel_ids" in meta else [None] * len(X)
        masks = np.stack([edge_validity_mask(parse_dropped_ids(f), n_rois=n_rois) for f in fields])
        X = X * masks.astype(self.dtype)
        return np.hstack([X, masks.astype(self.dtype)]) if self.append_mask else X
