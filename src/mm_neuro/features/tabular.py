"""Tabular feature extractors: per-subject columns as model inputs (demographics, motion, site)."""

import numpy as np

from mm_neuro.features.base import FeatureExtractor, register_feature


def _spec(c):
    return {"column": c} if isinstance(c, str) else dict(c)


@register_feature("covariates", "SUBJECT_LEVEL")
class Covariates(FeatureExtractor):
    """Raw per-subject columns, in the order given. An entry can be a column name or
    {column: sex, equals: 2} to encode a 0/1 indicator (rsfmri scripts/abide_baselines.py's
    sex==2)."""

    def __init__(self, columns, **cfg):
        super().__init__(cfg)
        self.specs = [_spec(c) for c in columns]
        self.requires = [s["column"] for s in self.specs]

    def transform(self, subject):
        vals = []
        for s in self.specs:
            v = subject[s["column"]]
            vals.append(float(v == s["equals"]) if "equals" in s else float(v))
        return np.array(vals, dtype=np.float64)

    def feature_names(self):
        return [s["column"] if "equals" not in s else f"{s['column']}=={s['equals']}" for s in self.specs]


@register_feature("onehot", "GROUP_FITTED")
class OneHot(FeatureExtractor):
    """One indicator per category of `column`, categories (sorted) learned from the subjects it is
    fit on. With `fit_on: train_val` (set below) the runner fits it on training plus validation
    subjects, never test. A category with no rows in the fitted set gets no column; rsfmri's
    scripts kept such columns, but they are all-zero in training, so ridge/logistic give them zero
    weight and predictions are unchanged.
    The default `fit_on: train_val` is the one exception to the training-only rule: validation
    subjects' categories are seen (never their targets, never test subjects). Set `fit_on: train`
    for strict model selection."""

    def __init__(self, column, fit_on="train_val", **cfg):
        super().__init__(cfg)
        self.column = column
        self.fit_on = fit_on
        self.requires = [column]
        self.categories = None

    def fit(self, subjects):
        self.categories = sorted({str(s[self.column]) for s in subjects})
        self._fitted = True
        return self

    def transform(self, subject):
        v = str(subject[self.column])
        return np.array([float(v == c) for c in self.categories], dtype=np.float64)

    def feature_names(self):
        return [f"{self.column}={c}" for c in self.categories]
