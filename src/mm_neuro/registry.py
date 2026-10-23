"""One registry for every swappable part.

Each part kind (dataset, harmonizer, feature, model, task, protocol) maps a name to a class.
A class registers itself with `@register(kind, name)`; a config names it with `type: <name>`
and `build(kind, cfg)` constructs it with the remaining config keys as keyword arguments.
"""

KINDS = ("dataset", "harmonizer", "feature", "model", "task", "protocol")
_REGISTRY = {kind: {} for kind in KINDS}


def register(kind, name):
    if kind not in _REGISTRY:
        raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")

    def _decorator(cls):
        if name in _REGISTRY[kind]:
            raise ValueError(f"{kind} {name!r} is already registered")
        _REGISTRY[kind][name] = cls
        return cls
    return _decorator


def get(kind, name):
    if kind not in _REGISTRY:
        raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")
    if name not in _REGISTRY[kind]:
        raise KeyError(f"no {kind} registered as {name!r}; available: {sorted(_REGISTRY[kind])}")
    return _REGISTRY[kind][name]


def build(kind, cfg):
    """`cfg` is a dict with a `type` key; every other key is passed to the constructor."""
    if not isinstance(cfg, dict) or "type" not in cfg:
        raise ValueError(f"{kind} config must be a mapping with a 'type' key, got {cfg!r}")
    params = {k: v for k, v in cfg.items() if k != "type"}
    return get(kind, cfg["type"])(**params)


def available(kind=None):
    if kind is None:
        return {k: sorted(v) for k, v in _REGISTRY.items()}
    if kind not in _REGISTRY:
        raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")
    return sorted(_REGISTRY[kind])
