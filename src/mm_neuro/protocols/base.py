"""Protocol interface: how subjects are divided into train / validation / test.

A protocol yields `Split`s. Predictions are pooled within each `group` and scored once per group:
k-fold has one group per fold, leave-one-out a single pooled group, leave-one-site-out one group
per site, the power curve one group per (N, draw). `level` (optional) labels groups that should be
summarized together, e.g. the sample size N of a power curve.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


def has_targets(data):
    """Row indices of subjects with every target present."""
    return np.where(~np.isnan(data.Y).any(axis=1))[0]


@dataclass
class Split:
    name: str
    group: str
    train: np.ndarray
    val: object  # np.ndarray, or None when the protocol has no validation set
    test: np.ndarray
    level: object = None


class Protocol(ABC):
    @abstractmethod
    def splits(self, dataset, targets, columns=()):
        """Yield (data, Split) pairs. `data` is the Data the split's indices refer to (a protocol
        reloads it when features differ per fold); `columns` are extra per-subject columns other
        parts need. Subjects missing a target may appear in train (a harmonizer can use them);
        the runner drops them before fitting and scoring the model."""
        raise NotImplementedError
