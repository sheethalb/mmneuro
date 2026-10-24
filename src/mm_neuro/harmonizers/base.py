"""Harmonizer interface: remove site/scanner effects, estimated from training subjects only.

The runner calls `fit_transform(X, meta, train_mask)` once per split with every row of that split's
data; the harmonizer must estimate its parameters from `X[train_mask]` only and return all rows
harmonized. `required_columns` names the per-subject columns it needs in `meta`.
"""

from abc import ABC, abstractmethod

from mm_neuro.registry import register


class Harmonizer(ABC):
    required_columns = ()

    @abstractmethod
    def fit_transform(self, X, meta, train_mask):
        raise NotImplementedError


@register("harmonizer", "none")
class NoHarmonization(Harmonizer):
    def fit_transform(self, X, meta, train_mask):
        return X
