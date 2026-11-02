"""Load and validate one experiment config (plain YAML, no inheritance).

Required sections: dataset, model, task, protocol, output_dir.
Optional: harmonizer (default none), features (default []), stratify (default []), stats,
figures, log_dir, fig_dir, seed, seeds (one protocol run per model seed).

`dataset.file` may point to a separate dataset YAML; its keys are merged under the inline ones
(inline keys win). Relative paths in a config (`dataset.file`, `output_dir`, `log_dir`, `fig_dir`)
resolve against the mm-neuro project root, the nearest parent folder holding `pyproject.toml`, or
the config's own folder when there is none. A manifest dataset without `path_root` gets the same
folder as its `path_root`, so its paths no longer depend on the working directory.
"""

import os

import yaml

REQUIRED = ("dataset", "model", "task", "protocol", "output_dir")


def project_root(start):
    d = os.path.dirname(os.path.abspath(start))
    while True:
        if os.path.exists(os.path.join(d, "pyproject.toml")):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return os.path.dirname(os.path.abspath(start))  # no project: the config's own folder
        d = parent


def _resolve(root, path):
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(root, path))


def load_config(path):
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    missing = [k for k in REQUIRED if k not in cfg]
    if missing:
        raise ValueError(f"{path}: missing required section(s) {missing}")
    root = project_root(path)

    dataset = dict(cfg["dataset"])
    if "file" in dataset:
        with open(_resolve(root, dataset.pop("file"))) as fh:
            dataset = {**(yaml.safe_load(fh) or {}), **dataset}
    if dataset.get("type") == "manifest":
        dataset.setdefault("path_root", root)
    cfg["dataset"] = dataset

    cfg.setdefault("harmonizer", {"type": "none"})
    cfg.setdefault("features", [])
    cfg.setdefault("stratify", [])
    for spec in cfg["stratify"]:
        if not isinstance(spec, dict) or "column" not in spec:
            raise ValueError(f"{path}: each stratify entry needs a 'column', got {spec!r}")
    cfg.setdefault("stats", [])
    cfg.setdefault("figures", [])
    cfg.setdefault("seed", 0)
    cfg["output_dir"] = _resolve(root, cfg["output_dir"])
    cfg["log_dir"] = _resolve(root, cfg.get("log_dir", os.path.join(cfg["output_dir"], "logs")))
    cfg["fig_dir"] = _resolve(root, cfg.get("fig_dir", os.path.join(cfg["output_dir"], "figures")))

    for section in ("dataset", "harmonizer", "model", "task", "protocol"):
        if not isinstance(cfg[section], dict) or "type" not in cfg[section]:
            raise ValueError(f"{path}: section {section!r} must be a mapping with a 'type' key")
    return cfg
