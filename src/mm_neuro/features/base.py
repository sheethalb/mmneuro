"""FeatureExtractor: the common interface every new feature-family extractor
implements (copied from rsfmri fc_repro_harness/features/base.py).

Two leakage classes:
  SUBJECT_LEVEL -- computed from one subject's data alone. `fit` is a no-op;
    `transform` can be called on any subject at any time, precomputed once
    and cached.
  GROUP_FITTED -- needs parameters learned across subjects (e.g. LEiDA
    centroids, a group-ICA decomposition). `fit` MUST be called on the
    training fold's subjects only, before `transform` is ever called on any
    subject (train or test). Calling `transform` before `fit` raises.
"""

from abc import ABC, abstractmethod

from mm_neuro.registry import register


class FeatureExtractor(ABC):
    leakage_class = None  # "SUBJECT_LEVEL" or "GROUP_FITTED", set by subclasses
    requires = []  # manifest columns this extractor needs, e.g. ["ts_path", "censor_path", "tr"]

    def __init__(self, cfg=None):
        self.cfg = cfg or {}
        self._fitted = self.leakage_class == "SUBJECT_LEVEL"  # SUBJECT_LEVEL needs no fit step

    def fit(self, subjects):
        """No-op for SUBJECT_LEVEL. GROUP_FITTED subclasses override this to
        learn parameters from `subjects` (an iterable of manifest rows/dicts
        for the TRAINING FOLD ONLY -- never pass test subjects here) and must
        set `self._fitted = True` at the end."""
        self._fitted = True
        return self

    @abstractmethod
    def transform(self, subject):
        """`subject`: one manifest row (dict-like) with at least the columns
        in `self.requires`. Returns a fixed-length 1D np.ndarray."""
        raise NotImplementedError

    @abstractmethod
    def feature_names(self):
        """Returns a list[str] the same length as `transform`'s output."""
        raise NotImplementedError

    def transform_checked(self, subject):
        """Wraps `transform` with the leakage guard: a
        GROUP_FITTED extractor refuses to run before `fit` has been called.
        Callers (the eval engine) should use this, not `transform` directly."""
        if not self._fitted:
            raise RuntimeError(
                f"{type(self).__name__} is GROUP_FITTED and `fit()` has not been called yet -- "
                "fit on the training fold's subjects first, then transform any subject."
            )
        return self.transform(subject)


def register_feature(name, leakage_class, requires=None):
    """Decorator: @register_feature("name", "SUBJECT_LEVEL" or "GROUP_FITTED", requires=[...])."""
    if leakage_class not in ("SUBJECT_LEVEL", "GROUP_FITTED"):
        raise ValueError(f"leakage_class must be 'SUBJECT_LEVEL' or 'GROUP_FITTED', got {leakage_class!r}")

    def _decorator(cls):
        cls.leakage_class = leakage_class
        cls.requires = list(requires or [])
        return register("feature", name)(cls)
    return _decorator
