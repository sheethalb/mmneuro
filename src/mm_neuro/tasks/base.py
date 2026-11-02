"""Task interface: what is predicted and how a set of predictions is scored."""

from abc import ABC, abstractmethod


class Task(ABC):
    """`targets`: target columns. `joint_targets=True` keeps only subjects that have every target
    (one shared subject set); False evaluates each target on its own subjects."""
    name = None
    primary_metric = None

    def __init__(self, targets, joint_targets=True):
        self.targets = list(targets)
        self.joint_targets = joint_targets

    def target_groups(self):
        """Lists of targets loaded together: one group if joint, else one per target."""
        return [self.targets] if self.joint_targets else [[t] for t in self.targets]

    def check_targets(self, Y, targets):
        """Raise if loaded target values are invalid for this task. Default: no check."""

    @abstractmethod
    def metrics(self, y_true, y_pred):
        """dict of metric name -> float for one set of predictions."""
        raise NotImplementedError
