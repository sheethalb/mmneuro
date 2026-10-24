"""Compare mm-neuro paper runs (work_dirs/paper/...) with the stored rsfmri runs that produced the
paper's numbers. Expected values are read from rsfmri's own result files (test_metrics.json per
fold, results/*.csv), so this is an independent check by a second code path, not a comparison
with numbers copied from the paper.

Deterministic results must match per fold to `TOL`. Usage: python tools/check_paper.py [group ...]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = "/home/woody/iwi5/iwi5145h/MRI/rsfmri"
TOL = 1e-6
# float32 ridge is not reproducible beyond ~1e-4 even with rsfmri's own code: on identical data,
# changing the BLAS thread count from 1 to 8 moves its predictions by up to 1.4e-4 (job 4671902).
# These runs are checked per fold at that level, and at the paper's 3 decimals like every run.
TOL_RUN = {"ridge_fixed_group": 1e-4, "ridge_fixed_individualized": 1e-4, "ridge_tuned": 1e-4}
TARGETS = ["mmse_mmscore", "adas_total13"]

# group -> {mm-neuro run name: rsfmri per-fold run template}
FOLD_RUNS = {
    "adni_kfold": {
        "ridge_fixed_group": "study_cv/runs/ridge_group_fold{k}",
        "ridge_fixed_individualized": "study_cv/runs/ridge_individualized_fold{k}",
        "xgboost_group": "study_cv/runs/xgboost_group_fold{k}",
        "xgboost_individualized": "study_cv/runs/xgboost_individualized_fold{k}",
        "ridge_tuned": "baseline/runs_tuned/ridge_fold{k}",
        "cpm_group": "sota/runs/cpm_group_fold{k}",
        "cpm_individualized": "sota/runs/cpm_individualized_fold{k}",
        "svr_group": "sota/runs/svr_group_fold{k}",
        "svr_individualized": "sota/runs/svr_individualized_fold{k}",
        "plsr_accordance": "sota/runs/plsr_accordance_fold{k}",
        "plsr_discordance": "sota/runs/plsr_discordance_fold{k}",
        "gica_llsr": "sota/runs/gica_llsr_fold{k}",
        "cpm_trmerged": "sota/runs/cpm_group_trmerged_fold{k}",
        "svr_trmerged": "sota/runs/svr_group_trmerged_fold{k}",
        "plsr_accordance_trmerged": "sota/runs/plsr_accordance_trmerged_fold{k}",
        "curvature_trmerged": "sota/runs/curvature_group_frconly_trmerged_fold{k}",
    },
}
# group -> {mm-neuro run name: method label in rsfmri results/main_table_inference.csv}
INFERENCE = {
    "adni_kfold": {"cpm_group": "CPM", "plsr_accordance": "PLSR accordance",
                   "plsr_discordance": "PLSR discordance", "svr_group": "SVR", "gica_llsr": "gICA+LLSR"},
}

fails, checks = 0, 0


def check(label, got, want, tol=TOL):
    global fails, checks
    checks += 1
    ok = abs(got - want) <= tol
    fails += not ok
    if not ok:
        print(f"FAIL {label}: mm-neuro {got:+.8f}  rsfmri {want:+.8f}  diff {got - want:+.2e}")
    return ok


groups = sys.argv[1:] or list(FOLD_RUNS)
for group in groups:
    for run, template in FOLD_RUNS.get(group, {}).items():
        pg_path = os.path.join(ROOT, "work_dirs/paper", group, run, "per_group_metrics.csv")
        if not os.path.exists(pg_path):
            print(f"MISSING {group}/{run}")
            fails += 1
            continue
        pg = pd.read_csv(pg_path)
        n_ok = n = 0
        worst = 0.0
        tol = TOL_RUN.get(run, TOL)
        r2_stored = {t: [] for t in TARGETS}
        for k in range(5):
            stored = json.load(open(os.path.join(R, template.format(k=k), "test_metrics.json")))
            for t in TARGETS:
                for m in ("r2", "pearson_r", "mae"):
                    if m not in stored[t]:
                        continue
                    got = float(pg[(pg.group == f"fold{k}") & (pg.target == t)][m].iloc[0])
                    n += 1
                    worst = max(worst, abs(got - stored[t][m]))
                    n_ok += check(f"{run} fold{k} {t} {m}", got, stored[t][m], tol)
                r2_stored[t].append(stored[t]["r2"])
        for t in TARGETS:  # the paper reports fold mean +/- population SD at 3 decimals
            mine = pg[pg.target == t].sort_values("group")["r2"].to_numpy()
            for stat, f in (("mean", np.mean), ("sd_pop", np.std)):
                n += 1
                n_ok += check(f"{run} {t} r2 {stat} (3 decimals)", round(float(f(mine)), 3),
                              round(float(f(r2_stored[t])), 3), 0.0)
        print(f"{'ok  ' if n_ok == n else 'FAIL'} {group}/{run:28s} {n_ok}/{n} checks (per fold, tol {tol:g}; "
              f"3-decimal mean/SD) max |diff| {worst:.1e}  <- rsfmri {template.format(k='{k}')}")
    inf = pd.read_csv(os.path.join(R, "results/main_table_inference.csv"))
    for run, label in INFERENCE.get(group, {}).items():
        summ = json.load(open(os.path.join(ROOT, "work_dirs/paper", group, run, "summary.json")))
        n_ok = n = 0
        for t in TARGETS:
            row = inf[(inf.method == label) & (inf.target == t)].iloc[0]
            st = summ["targets"][t]["stats"]
            for got, want, name in ((st["bootstrap_ci"]["r2"], row.r2, "r2"),
                                    (st["bootstrap_ci"]["ci_low"], row.r2_CI_low, "ci_low"),
                                    (st["bootstrap_ci"]["ci_high"], row.r2_CI_high, "ci_high"),
                                    (st["permutation_pearson"]["p_value"], row.perm_p_pearson, "perm_p")):
                n += 1
                n_ok += check(f"{run} {t} inference {name}", got, want)
        print(f"{'ok  ' if n_ok == n else 'FAIL'} {group}/{run:28s} {n_ok}/{n} inference values match "
              f"<- rsfmri results/main_table_inference.csv [{label}]")
print(f"\n{checks - fails}/{checks} checks passed, {fails} failure(s)")
sys.exit(1 if fails else 0)
