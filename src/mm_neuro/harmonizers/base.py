"""Harmonizer interface: remove site/scanner effects, fit on training subjects only.

The runner calls `fit` with the training rows of each split and `transform` on every row, so a
harmonizer can never see test subjects while fitting.
"""

from abc import ABC, abstractmethod

from mm_neuro.registry import register


class Harmonizer(ABC):
    @abstractmethod
    def fit(self, X_train, meta_train):
        raise NotImplementedError

    @abstractmethod
    def transform(self, X, meta):
        raise NotImplementedError


@register("harmonizer", "none")
class NoHarmonization(Harmonizer):
    def fit(self, X_train, meta_train):
        return self

    def transform(self, X, meta):
        return X
