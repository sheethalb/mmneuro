"""Model interface: fit on training subjects (validation only for model selection), predict.

A model is built from its config section with every key except `type` passed as a keyword
argument, kept in `self.cfg`. `supported_tasks` lists the task types it can serve.
"""

from abc import ABC, abstractmethod


class Model(ABC):
    supported_tasks = ("regression",)

    def __init__(self, **cfg):
        self.cfg = cfg
        self.state = None

    @abstractmethod
    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Fit on train only; X_val/y_val, when a model needs them, are for model selection only.
        Returns self."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, X_test):
        """Regression: predicted values. Classification: a continuous score (higher = positive)."""
        raise NotImplementedError
