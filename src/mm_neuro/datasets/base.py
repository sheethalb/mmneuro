"""Dataset interface: turn a cohort's files into one feature matrix plus targets."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Data:
    """X: (n, p) features. Y: (n, len(targets)). ids: (n,) subject IDs.
    meta: per-subject columns the dataset was asked to carry (e.g. site, diagnosis, TR)."""
    X: np.ndarray
    Y: np.ndarray
    targets: list
    ids: np.ndarray
    meta: pd.DataFrame


class Dataset(ABC):
    @abstractmethod
    def load(self, targets, fold=None, columns=()):
        """Return a `Data` with every subject (targets may be missing, NaN in Y) and the raw
        feature values (NaN kept, so a harmonizer can handle them). `fold` selects a per-fold
        feature file when features differ by fold (e.g. fold-wise harmonized). `columns`: extra
        per-subject columns to carry in `Data.meta` (e.g. a site column a protocol needs)."""
        raise NotImplementedError

    def clean(self, X, meta):
        """Make raw feature values model-ready (e.g. NaN handling, masking). Called after
        harmonization. Default: no change."""
        return X

    def resolve(self, path):
        """Absolute path for a file the dataset's configuration refers to."""
        return path
