"""mm-neuro command line.

  mm-neuro run <config.yaml>               run one experiment
  mm-neuro check <config.yaml>             build every part and load the first split; fit nothing
  mm-neuro list [kind]                     list registered parts (dataset, model, task, ...)
  mm-neuro agree <config.yaml>             FC agreement between preprocessing pipelines
  mm-neuro ignition <config.yaml> [--start S --end E | --summarize]   intrinsic ignition per subject
  mm-neuro compare <config.yaml>           group-difference tests (Freedman-Lane permutation, FDR)
  mm-neuro associate <config.yaml> [--task K --ntasks N | --merge]   feature-score dependence
  mm-neuro stratify <run_dir> --by COL     stratify a finished run's predictions
      [--bins 0 65 75 120] [--labels a b c] [--covariates table.csv] [--min-n 10]
"""

import argparse
import json
import os

import pandas as pd
import yaml

from mm_neuro import runner
from mm_neuro.agreement import run_agreement
from mm_neuro.association import run_associate
from mm_neuro.config import load_config
from mm_neuro.features.ignition import run_ignition
from mm_neuro.group_comparison import run_compare
from mm_neuro.figures import FIGURES
from mm_neuro.registry import available, build
from mm_neuro.stratify import stratified_metrics


def cmd_list(args):
    for kind, names in available().items():
        if args.kind in (None, kind):
            print(f"{kind}: {', '.join(names)}")
    if args.kind in (None, "figure"):
        print(f"figure: {', '.join(sorted(FIGURES))}")
    if args.kind in (None, "stat"):
        print(f"stat: {', '.join(sorted(runner.STATS))}")


def cmd_check(args):
    cfg = load_config(args.config)
    dataset = build("dataset", cfg["dataset"])
    task = build("task", cfg["task"])
    protocol = build("protocol", cfg["protocol"])
    harmonizer = build("harmonizer", cfg["harmonizer"])
    model = build("model", cfg["model"])
    if task.name not in type(model).supported_tasks:
        raise SystemExit(f"model {cfg['model']['type']!r} does not support task {task.name!r}")
    columns = list(harmonizer.required_columns) + [s["column"] for s in cfg["stratify"]]
    for fcfg in cfg["features"]:  # the same columns the runner loads
        columns += list(build("feature", fcfg).requires)
    columns = list(dict.fromkeys(columns))
    data, split = next(iter(protocol.splits(dataset, task.target_groups()[0], columns=columns)))
    print(f"config ok: {args.config}")
    print(f"  dataset   {cfg['dataset']['type']}: {len(data.ids)} subjects, {data.X.shape[1]} features")
    print(f"  targets   {task.targets} ({task.name}); first group {data.targets} "
          f"complete for {int((~pd.isna(data.Y)).all(axis=1).sum())} subjects")
    print(f"  protocol  {cfg['protocol']['type']}: first split {split.name}: train {len(split.train)}, "
          f"val {0 if split.val is None else len(split.val)}, test {len(split.test)}")
    print(f"  model     {cfg['model']['type']}; harmonizer {cfg['harmonizer']['type']}; "
          f"features {[f['type'] for f in cfg['features']]}")
    print(f"  outputs   {cfg['output_dir']} (logs {cfg['log_dir']}, figures {cfg['fig_dir']})")


def cmd_stratify(args):
    with open(os.path.join(args.run_dir, "config.yaml")) as fh:
        task = build("task", yaml.safe_load(fh)["task"])
    preds = pd.read_csv(os.path.join(args.run_dir, "predictions.csv"), dtype={"subject_id": str})
    cov = pd.read_csv(args.covariates, dtype={"subject_id": str}) if args.covariates else None
    out = stratified_metrics(preds, task, by=args.by, bins=args.bins, labels=args.labels,
                             covariates=cov, min_n=args.min_n)
    path = os.path.join(args.run_dir, f"stratified_by_{args.by}.csv")
    out.to_csv(path, index=False)
    pm = task.primary_metric
    print(out[[c for c in ("target", "stratum", "n", "too_small", pm) if c in out]].to_string(index=False))
    print(f"wrote {path}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="mm-neuro", description="config-driven evaluation harness")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run", help="run one experiment config")
    s.add_argument("config")
    s = sub.add_parser("check", help="build every part and load the first split, without fitting")
    s.add_argument("config")
    s = sub.add_parser("agree", help="FC agreement between preprocessing pipelines")
    s.add_argument("config")
    s = sub.add_parser("ignition", help="intrinsic ignition per subject")
    s.add_argument("config")
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--end", type=int)
    s.add_argument("--summarize", action="store_true")
    s = sub.add_parser("compare", help="group-difference tests on per-subject measures")
    s.add_argument("config")
    s = sub.add_parser("associate", help="feature-score dependence (permutation, FDR)")
    s.add_argument("config")
    s.add_argument("--task", type=int)
    s.add_argument("--ntasks", type=int)
    s.add_argument("--merge", action="store_true")
    s = sub.add_parser("list", help="list registered parts")
    s.add_argument("kind", nargs="?")
    s = sub.add_parser("stratify", help="stratify a finished run's predictions")
    s.add_argument("run_dir")
    s.add_argument("--by", required=True)
    s.add_argument("--bins", type=float, nargs="+")
    s.add_argument("--labels", nargs="+")
    s.add_argument("--covariates")
    s.add_argument("--min-n", type=int, default=10)
    args = p.parse_args(argv)
    if args.cmd == "run":
        print(json.dumps(runner.run(args.config)["targets"], indent=1, default=str)[:2000])
    else:
        {"check": cmd_check, "list": cmd_list, "stratify": cmd_stratify,
         "agree": lambda a: run_agreement(a.config),
         "ignition": lambda a: run_ignition(a.config, a.start, a.end, a.summarize),
         "compare": lambda a: run_compare(a.config),
         "associate": lambda a: run_associate(a.config, a.task, a.ntasks, a.merge)}[args.cmd](args)


if __name__ == "__main__":
    main()
