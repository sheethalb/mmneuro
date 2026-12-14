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
TOL_RUN = {"ridge_fixed_group": 1e-4, "ridge_fixed_individualized": 1e-4, "ridge_tuned": 1e-4,
           # float32 lbfgs logistic converges only to its tolerance (1e-4): thread count alone moves
           # its P(AD) by up to 9.2e-5 on fold 4 (job 4674559); checked per subject at 5e-4, and its
           # thresholded metrics (balanced accuracy, F1, recall) exactly.
           "ridge_classify": 5e-4}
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
        "curvature_group": "sota/runs/curvature_group_frconly_fold{k}",
    },
}
FOLD_RUNS["adcn"] = {
    "cpm_group": "sota/runs_adcn/cpm_group_fold{k}",
    "svr_group": "sota/runs_adcn/svr_group_fold{k}",
    "plsr_accordance": "sota/runs_adcn/plsr_accordance_fold{k}",
    "plsr_discordance": "sota/runs_adcn/plsr_discordance_fold{k}",
    "gica_llsr": "sota/runs_adcn/gica_llsr_fold{k}",
}
FOLD_RUNS["atlas"] = {f"{tag}_{m}": f"sota/runs_adcn/{m}_{atlas}_fold{{k}}"
                      for atlas, tag in (("aal", "aal"), ("schaefer400", "sch400"))
                      for m in ("cpm", "svr", "plsr_accordance", "plsr_discordance")}
FOLD_RUNS["pipeline"] = {"deepprep_gica_llsr": "sota/runs_adcn/gica_llsr_deepprep_fold{k}"}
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


def per_group(group, run):
    path = os.path.join(ROOT, "work_dirs/paper", group, run, "per_group_metrics.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


def report(group, run, n_ok, n, source):
    print(f"{'ok  ' if n_ok == n else 'FAIL'} {group}/{run:28s} {n_ok}/{n} checks  <- rsfmri {source}")


def missing(group, run):
    global fails
    print(f"MISSING {group}/{run}")
    fails += 1


if "faithful" in groups:
    g = "faithful"
    # pooled leave-one-out reproductions: one group 'all'
    for run, path, key in (("cpm_faithful_positive", "sota/runs_faithful/cpm_full/test_metrics.json", "positive_network"),
                           ("cpm_faithful_negative", "sota/runs_faithful/cpm_full/test_metrics.json", "negative_network"),
                           ("plsr_faithful_accordance", "sota/runs_faithful/plsr_full/accordance/test_metrics.json", None),
                           ("plsr_faithful_discordance", "sota/runs_faithful/plsr_full/discordance/test_metrics.json", None)):
        pg = per_group(g, run)
        if pg is None:
            missing(g, run); continue
        st = json.load(open(os.path.join(R, path)))
        st = st[key] if key else st
        row = pg.iloc[0]
        n_ok = sum(check(f"{run} {m}", float(row[mine]), st[m]) for m, mine in
                   (("spearman_rho", "spearman_r"), ("pearson_r", "pearson_r"), ("r2", "r2"), ("n", "n")))
        report(g, run, n_ok, 4, path)
    # N-sweep: every one of the 500 draws per N
    for n_sub in (30, 45, 59, 100, 150, 200, 300, 400, 600, 770):
        run = f"nsweep_N{n_sub:03d}"
        pg = per_group(g, run)
        if pg is None:
            missing(g, run); continue
        st = json.load(open(os.path.join(R, f"results/power_sweep/cpm_faithful_N{n_sub:03d}.json")))
        mine = pg.set_index("group")["spearman_r"]
        vals = [float(mine[f"N{n_sub}_draw{d}"]) for d in range(len(st["values"]))]
        n_ok = sum(check(f"{run} draw{d}", v, w) for d, (v, w) in enumerate(zip(vals, st["values"])))
        n_ok += check(f"{run} mean", float(np.mean(vals)), st["mean"]) + check(f"{run} sd", float(np.std(vals)), st["sd"])
        n_ok += check(f"{run} pct2.5", float(np.percentile(vals, 2.5)), st["pct2_5"])
        n_ok += check(f"{run} P(>=0.49)", float(np.mean(np.array(vals) >= 0.49)), st["p_ge_claimed"])
        report(g, run, n_ok, len(vals) + 4, f"results/power_sweep/cpm_faithful_N{n_sub:03d}.json")
    # N=59 leave-one-out replication draws (draws 0-4 are the published five-draw ablation)
    rec = json.load(open(os.path.join(R, "results/replication_draws/cpm_faithful_draws_000.json")))["records"]
    for net, key in (("positive", "spearman_rho_pos"), ("negative", "spearman_rho_neg")):
        run = f"replication_N059_{net}"
        pg = per_group(g, run)
        if pg is None:
            missing(g, run); continue
        mine = pg.set_index("group")["spearman_r"]
        n_ok = sum(check(f"{run} draw{r['seed']}", float(mine[f"N59_draw{r['seed']}"]), r[key]) for r in rec)
        abl = ["cpm_ablation_n59"] + [f"cpm_ablation_n59_seed{i}" for i in range(1, 5)]
        for d, dname in enumerate(abl):
            st = json.load(open(os.path.join(R, "sota/runs_faithful", dname, "test_metrics.json")))
            n_ok += check(f"{run} published ablation {dname}", float(mine[f"N59_draw{d}"]),
                          st[f"{net}_network"]["spearman_rho"])
        report(g, run, n_ok, len(rec) + 5, "results/replication_draws/cpm_faithful_draws_000.json + 5 ablation runs")

if "tr" in groups:
    g = "tr"
    for tag in ("tr3only", "tr0607only", "tr3only_duration290s", "tr0607only_duration290s", "trslow", "trfast"):
        csv = pd.read_csv(os.path.join(R, f"study9/runs/harness_methods_{tag}.csv"))
        for method in csv.method.unique():
            run = f"{tag}_{method}"
            pg = per_group(g, run)
            if pg is None:
                missing(g, run); continue
            n_ok = n = 0
            for t in TARGETS:
                row = csv[(csv.method == method) & (csv.target == t)].iloc[0]
                sub = pg[pg.target == t]
                for col, m, f in (("r2_mean", "r2", np.mean), ("r2_sd", "r2", np.std),
                                  ("pearson_mean", "pearson_r", np.mean), ("pearson_sd", "pearson_r", np.std)):
                    n += 1
                    n_ok += check(f"{run} {t} {col}", float(f(sub[m])), float(row[col]))
            report(g, run, n_ok, n, f"study9/runs/harness_methods_{tag}.csv [{method}]")
    for tag in ("tr3only", "trslow", "trfast"):
        run = f"cpm_faithful_{tag}"
        pg = per_group(g, run)
        if pg is None:
            missing(g, run); continue
        st = json.load(open(os.path.join(R, f"study9/runs/cpm_faithful_{tag}/test_metrics.json")))["positive_network"]
        row = pg.iloc[0]
        n_ok = sum(check(f"{run} {m}", float(row[mine]), st[m]) for m, mine in
                   (("spearman_rho", "spearman_r"), ("r2", "r2"), ("n", "n")))
        report(g, run, n_ok, 3, f"study9/runs/cpm_faithful_{tag}/test_metrics.json")


if "abide" in groups:
    g = "abide"
    MODEL = {"fc": "fc", "demo": "demo", "demo_motion": "demo+motion"}
    MET = {"dx": (("auc", "auc"), ("acc", "acc"), ("bal_acc", "bal_acc")),
           "iq": (("r2", "r2"), ("pearson", "pearson_r"), ("mae", "mae"))}
    kf = pd.read_csv(os.path.join(R, "study_abide/baselines_all.csv"))
    lo = pd.read_csv(os.path.join(R, "study_abide/loso_results.csv"))
    for proto, table, unit in (("kfold", kf, "fold"), ("loso", lo, "site")):
        for task in ("dx", "iq"):
            for feat, model in MODEL.items():
                run = f"{proto}_{task}_{feat}"
                pg = per_group(g, run)
                if pg is None:
                    missing(g, run); continue
                sub = table[(table.model == model) & ((table.task == "dx") if task == "dx" else (table.task != "dx"))]
                n_ok = n = 0
                for _, row in sub.iterrows():
                    grp = f"fold{row.fold}" if unit == "fold" else row.site
                    target = "dx_autism" if task == "dx" else row.task
                    mine = pg[(pg.group == grp) & (pg.target == target)]
                    for col, m in MET[task]:
                        if pd.isna(row[col]):
                            continue
                        n += 1
                        if len(mine) == 0:
                            check(f"{run} {grp} {target} {col} (missing in mm-neuro)", float("nan"), row[col])
                            continue
                        n_ok += check(f"{run} {grp} {target} {col}", float(mine[m].iloc[0]), float(row[col]))
                n += 1  # same set of folds/sites evaluated
                n_ok += check(f"{run} number of (unit,target) groups", len(pg), len(sub), 0)
                report(g, run, n_ok, n, f"study_abide/{'baselines_all' if proto == 'kfold' else 'loso_results'}.csv [{model}]")
    # harness literature methods under LOSO (tab:abide-loso-harness): per site, then the table's
    # mean and sample SD across held-out sites at 3 decimals
    hl = pd.read_csv(os.path.join(R, "study_abide/harness_loso_results.csv"))
    for run, method in (("loso_harness_cpm", "cpm"), ("loso_harness_plsr_accordance", "plsr"),
                        ("loso_harness_svr", "svr")):
        pg = per_group(g, run)
        if pg is None:
            missing(g, run); continue
        sub = hl[hl.method == method]
        n_ok = n = 0
        for _, row in sub.iterrows():
            mine = pg[(pg.group == row.site) & (pg.target == row.target)]
            for m in ("r2", "pearson_r", "mae"):
                n += 1
                n_ok += check(f"{run} {row.site} {row.target} {m}",
                              float(mine[m].iloc[0]) if len(mine) else float("nan"), float(row[m]))
        for t in ("fiq", "viq", "piq"):
            for m in ("r2", "pearson_r"):
                for stat, ddof in (("mean", None), ("sd_sample", 1)):
                    f = (lambda v: v.mean()) if ddof is None else (lambda v: v.std(ddof=1))
                    n += 1
                    n_ok += check(f"{run} {t} {m} {stat} (3 decimals)", round(float(f(pg[pg.target == t][m])), 3),
                                  round(float(f(sub[sub.target == t][m])), 3), 0.0)
        n += 1
        n_ok += check(f"{run} number of (site,target) groups", len(pg), len(sub), 0)
        report(g, run, n_ok, n, f"study_abide/harness_loso_results.csv [{method}]")
    # training-sites mean: recomputed here directly from abide_manifest.csv (no mm-neuro code)
    run = "loso_iq_train_mean"
    pg, pr = per_group(g, run), None
    if pg is None:
        missing(g, run)
    else:
        pr = pd.read_csv(os.path.join(ROOT, "work_dirs/paper", g, run, "predictions.csv"))
        man = pd.read_csv(os.path.join(R, "data/abide_manifest.csv"))
        feat = pd.read_csv(os.path.join(R, "data/features_manifest_deepprep_abide.csv"))[["subject_id"]]
        d = man.merge(feat, on="subject_id")
        n_ok = n = 0
        for (t, site), grp in pr.groupby(["target", "group"]):
            pool = d[(d.site_batch != site) & d[t].notna()][t]
            yt = grp.y_true.to_numpy()
            r2 = 1 - np.sum((yt - pool.mean()) ** 2) / np.sum((yt - yt.mean()) ** 2)
            n += 1
            n_ok += check(f"{run} {site} {t} r2", float(pg[(pg.group == site) & (pg.target == t)].r2.iloc[0]), r2)
        report(g, run, n_ok, n, "independent pandas recomputation from data/abide_manifest.csv")


if "adcn" in groups:
    from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
    g = "adcn"
    for run, template in (("ridge_classify", "study_cv/runs/ridge_classify_adcn_fold{k}"),
                          ("xgboost_classify", "study_cv/runs/xgboost_classify_adcn_fold{k}"),
                          ("gica_classify", "sota/runs_adcn/gica_classify_fold{k}")):
        path = os.path.join(ROOT, "work_dirs/paper", g, run, "predictions.csv")
        if not os.path.exists(path):
            missing(g, run); continue
        mine_all = pd.read_csv(path)
        pg = per_group(g, run)
        n_ok = n = 0
        worst = 0.0
        tol = TOL_RUN.get(run, TOL)
        for k in range(5):
            st = pd.read_csv(os.path.join(R, template.format(k=k), "test_predictions.csv"))
            mine = mine_all[mine_all.group == f"fold{k}"].set_index("subject_id")
            n += 1
            n_ok += check(f"{run} fold{k} same test subjects", float(set(mine.index) == set(st.subject_id)), 1.0, 0)
            for sid, yt, prob in zip(st.subject_id, st.y_true, st.prob_AD):
                if sid not in mine.index:
                    continue
                n += 2
                worst = max(worst, abs(float(mine.loc[sid, "y_pred"]) - prob))
                n_ok += check(f"{run} fold{k} {sid} P(AD)", float(mine.loc[sid, "y_pred"]), prob, tol)
                n_ok += check(f"{run} fold{k} {sid} label", float(mine.loc[sid, "y_true"]), float(yt), 0)
            row = pg[pg.group == f"fold{k}"].iloc[0]
            yhat = (st.prob_AD > 0.5).astype(int)  # the paper's threshold (logs/_audit_appendix_tables.py)
            for name, mine_v, want in (("AUC", row.auc, roc_auc_score(st.y_true, st.prob_AD)),
                                       ("bal_acc", row.bal_acc, balanced_accuracy_score(st.y_true, yhat)),
                                       ("F1", row.f1, f1_score(st.y_true, yhat, zero_division=0)),
                                       ("recall", row.recall, recall_score(st.y_true, yhat, zero_division=0))):
                n += 1
                n_ok += check(f"{run} fold{k} {name}", float(mine_v), float(want))
        print(f"{'ok  ' if n_ok == n else 'FAIL'} {g}/{run:28s} {n_ok}/{n} checks (per-subject P(AD), max |diff| {worst:.1e})"
              f"  <- rsfmri {template.format(k='{k}')}/test_predictions.csv")

# mm-neuro deep config -> rsfmri run base (dirs <base>_fold{k}_seed{S}); the paper's deep rows
DEEP_RUNS = {
    "fc_mlp_group": "study_cv/runs/fc_mlp_group_fixed",
    "fc_mlp_individualized": "study_cv/runs/fc_mlp_individualized_fixed",
    "fc_mlp_cov_group": "study_cv/runs/fc_mlp_covariates_group_fixed",
    "fc_mlp_cov_apoe4_group": "study_cv/runs/fc_mlp_covariates_apoe4_group_fixed",
    "fc_mlp_trmerged": "study_cv/runs/fc_mlp_group_trmerged",
    "gcn_group": "study_cv/runs/fc_gnn_group_fixed",
    "gcn_individualized": "study_cv/runs/gnn_individualized_fixed",
    "gcn_attn_group": "study6/runs/fc_gnn_attn_group_fixed",
    "gcn_sparse_group": "study7/runs/fc_gnn_sparse_cv_fixed",
    "fc_mlp_adcn": "study_cv/runs/fc_mlp_group_adcn_fixed",
    "fc_mlp_cov_apoe4_adcn": "study_cv/runs/fc_mlp_covariates_apoe4_adcn_fixed",
    "gcn_adcn": "study_cv/runs/fc_gnn_group_adcn_fixed",
    "gcn_attn_adcn": "study6/runs/fc_gnn_attn_adcn_fixed",
    "gcn_sparse_adcn": "study7/runs/fc_gnn_sparse_adcn_fixed",
    "fc_mlp_classify": "study1/runs_adcn_classify/fc_mlp_fixed",
    "fc_mlp_cov_classify": "study1/runs_adcn_classify/fc_mlp_covariates_fixed",
    "gcn_classify": "study2/runs_adcn_classify/fc_gnn_fixed",
    "gcn_attn_classify": "study6/runs_adcn_classify/fc_gnn_attn_fixed",
    "gcn_sparse_classify": "study7/runs_adcn_classify/fc_gnn_sparse_fixed",
}

DEEP_GROUPS = {
    "deep": DEEP_RUNS,
    "atlas_deep": {"aal_fc_mlp": "study_cv/runs/fc_mlp_aal_fixed",
                   "sch400_fc_mlp": "study_cv/runs/fc_mlp_schaefer400_fixed"},
    # own pipeline vs the fixed rsfmri rerun; DeepPrep vs the rsfmri rerun after the 2026-10-07
    # early-stopping fix (the 2026-08-20 *_deepprep runs predate it)
    "pipeline_deep": {"own_fc_mlp_cov_severity": "study_cv/runs/fc_mlp_covariates_severity_alpha5.0_adcn_fixed",
                      "deepprep_fc_mlp_cov_severity": "study_cv/runs/fc_mlp_covariates_severity_alpha5.0_deepprep_fixed"},
}
for deep_group in [g_ for g_ in DEEP_GROUPS if g_ in groups]:
        # Neural models are stochastic. Criterion (user, 2026-10-24: "within seed noise"): for every
        # target and paper metric, |mm-neuro fold mean - rsfmri fold mean| (each fold's value the mean
        # over seeds 42/123/7, as the paper) must be <= the seed noise of the rsfmri runs: the sample SD
        # over the 3 seeds within a fold, averaged over the 5 folds. Stored regression metrics are read
        # from each run's test_metrics.json (what the paper used); classification metrics are computed
        # from its test_predictions.csv at threshold 0.5 (logs/_audit_appendix_tables.py). Per-subject
        # prediction differences are printed too: 0 would mean the original run was reproduced exactly.
        from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score, roc_auc_score
        SEEDS = (42, 123, 7)
        for run, base in DEEP_GROUPS[deep_group].items():
            d = os.path.join(ROOT, "work_dirs/paper", deep_group, run)
            if not os.path.exists(os.path.join(d, "per_group_metrics.csv")):
                missing(deep_group, run); continue
            pg, pred = pd.read_csv(os.path.join(d, "per_group_metrics.csv")), pd.read_csv(os.path.join(d, "predictions.csv"))
            classify = "auc" in pg.columns
            pairs = [("ad_label", m) for m in ("auc", "bal_acc", "f1", "recall")] if classify else \
                    [(t, m) for t in TARGETS for m in ("r2", "pearson_r")]
            stored = {p: np.zeros((5, 3)) for p in pairs}
            mine = {p: np.zeros((5, 3)) for p in pairs}
            n_ok = n = 0
            worst = 0.0
            for k in range(5):
                for j, seed in enumerate(SEEDS):
                    rd = os.path.join(R, f"{base}_fold{k}_seed{seed}")
                    st = pd.read_csv(os.path.join(rd, "test_predictions.csv"))
                    if classify:
                        yhat = (st.prob_AD > 0.5).astype(int)
                        want = {"auc": roc_auc_score(st.y_true, st.prob_AD), "bal_acc": balanced_accuracy_score(st.y_true, yhat),
                                "f1": f1_score(st.y_true, yhat, zero_division=0), "recall": recall_score(st.y_true, yhat, zero_division=0)}
                        stored_vals = {("ad_label", m): v for m, v in want.items()}
                        pred_cols = {"ad_label": "prob_AD"}
                    else:
                        tm = json.load(open(os.path.join(rd, "test_metrics.json")))
                        stored_vals = {(t, m): tm[t][m] for t, m in pairs}
                        pred_cols = {t: f"pred_{t}" for t in TARGETS}
                    for p in pairs:
                        stored[p][k, j] = stored_vals[p]
                        row = pg[(pg.group == f"fold{k}") & (pg.seed == seed) & (pg.target == p[0])]
                        mine[p][k, j] = float(row[p[1]].iloc[0])
                    for t, col in pred_cols.items():
                        m = pred[(pred.group == f"fold{k}") & (pred.seed == seed) & (pred.target == t)].set_index("subject_id")
                        n += 1
                        n_ok += check(f"{run} fold{k} seed{seed} {t} same test subjects", float(set(m.index) == set(st.subject_id)), 1.0, 0)
                        common = [s for s in st.subject_id if s in m.index]
                        worst = max(worst, float(np.max(np.abs(m.loc[common, "y_pred"].to_numpy() - st.set_index("subject_id").loc[common, col].to_numpy()))))
            lines = []
            for p in pairs:
                noise = float(np.mean(np.std(stored[p], axis=1, ddof=1)))
                got, want = mine[p].mean(axis=1), stored[p].mean(axis=1)  # per fold, mean over seeds
                n += 1
                ok = check(f"{run} {p[0]} {p[1]} fold mean vs seed noise", float(got.mean()), float(want.mean()), noise)
                n_ok += ok
                lines.append(f"    {'ok  ' if ok else 'FAIL'} {p[0]:13s} {p[1]:9s} mm-neuro {got.mean():+.3f}+/-{got.std():.3f}  "
                             f"rsfmri {want.mean():+.3f}+/-{want.std():.3f}  |diff| {abs(got.mean() - want.mean()):.3f}  seed noise {noise:.3f}")
            print(f"{'ok  ' if n_ok == n else 'FAIL'} {deep_group}/{run:24s} {n_ok}/{n} checks; max per-subject |pred diff| {worst:.1e}"
                  f"  <- rsfmri {base}_fold{{k}}_seed{{S}}")
            print("\n".join(lines))

if "agreement" in groups:
    # rsfmri results/traditional_fc_agreement/*.csv (scripts/traditional/fc_agreement.py, job 4947318) store
    # values rounded to 3 decimals: mm-neuro's value, rounded the same way, must equal them.
    g, run = "agreement", "pipelines_tr3_subset100"
    d = os.path.join(ROOT, "work_dirs/paper", g, run)
    src = os.path.join(R, "results/traditional_fc_agreement")
    if not os.path.exists(os.path.join(d, "pairwise_agreement.csv")):
        missing(g, run)
    else:
        for fname, key in (("pairwise_agreement.csv", ["pair"]), ("per_pipeline.csv", ["pipeline"]),
                           ("network_blocks.csv", ["pair", "block"])):
            mine = pd.read_csv(os.path.join(d, fname)).set_index(key)
            want = pd.read_csv(os.path.join(src, fname)).set_index(key)
            n_ok = n = 0
            for idx in want.index:
                for col in want.columns:
                    w = want.loc[idx, col]
                    if pd.isna(w):
                        continue
                    n += 1
                    if isinstance(w, str):
                        ok = str(mine.loc[idx, col]) == w
                        checks_ok = check(f"{fname} {idx} {col} (text)", float(ok), 1.0, 0)
                    else:
                        checks_ok = check(f"{fname} {idx} {col}", round(float(mine.loc[idx, col]), 3), float(w), 1e-9)
                    n_ok += checks_ok
            report(g, f"{run}/{fname}", n_ok, n, f"results/traditional_fc_agreement/{fname}")

if "ignition" in groups:
    g = "ignition"
    J = "/home/woody/iwi5/iwi5145h/MRI/ismrm_journals/results"
    W = os.path.join(ROOT, "work_dirs/paper", g)
    # per-subject node vectors, ADNI: every array of every subject (ismrm_journals job 4924774)
    import glob as _glob
    stored = {os.path.basename(f)[:-4]: f for f in _glob.glob(os.path.join(J, "phase6/subjects_min3/*.npz"))}
    mine_f = {os.path.basename(f)[:-4]: f for f in _glob.glob(os.path.join(W, "adni/subjects/*.npz"))}
    n = n_ok = 0
    worst = 0.0
    n += 1
    n_ok += check("adni same subjects", float(set(stored) == set(mine_f)), 1.0, 0)
    for sid in sorted(set(stored) & set(mine_f)):
        a, b = np.load(stored[sid]), np.load(mine_f[sid])
        for key in ("ign_event", "meta_event", "ign_phase", "meta_phase", "n_events", "n_samples"):
            x, y = np.asarray(b[key], float), np.asarray(a[key], float)
            same_nan = bool(np.array_equal(np.isnan(x), np.isnan(y)))
            diff = float(np.nanmax(np.abs(x - y))) if np.isfinite(x).any() else 0.0
            worst = max(worst, diff)
            n += 1
            n_ok += check(f"adni {sid} {key}", float(same_nan and diff <= 1e-9), 1.0, 0)
    report(g, "adni per-subject vectors", n_ok, n, f"ismrm_journals phase6/subjects_min3 ({len(stored)} subjects, max |diff| {worst:.1e})")
    # OASIS-3 whole-brain event node-metastability per subject (job 4929489)
    sec = pd.read_csv(os.path.join(J, "phase5/secondary_subject_measures.csv"))
    sec = sec[sec.group.isin(["Dementia", "CN"])].set_index("subject_id")["ign_meta_event_whole"]
    mo = pd.read_csv(os.path.join(W, "oasis3/subject_measures.csv")).set_index("subject_id")["meta_event_whole"]
    n = n_ok = 0
    for sid, w in sec.items():
        n += 1
        if sid not in mo.index:
            n_ok += check(f"oasis3 {sid} present", float(pd.isna(w)), 1.0, 0)
        else:
            n_ok += check(f"oasis3 {sid}", float(mo[sid]), float(w), 1e-9)
    report(g, "oasis3 per-subject meta_event_whole", n_ok, n, "ismrm_journals phase5/secondary_subject_measures.csv")
    # group tests (job 5064678 ADNI; 4929489 OASIS-3)
    gt = pd.read_csv(os.path.join(W, "adni_compare/group_tests.csv")).set_index(["model", "measure"])
    st = pd.read_csv(os.path.join(J, "phase6/phase6_group_tests.csv")).set_index(["model", "measure"])
    n = n_ok = 0
    for idx, w in st.iterrows():
        for mine_c, want_c, tol in (("n_pos", "n_dem", 0), ("n_neg", "n_cn", 0), ("d", "d", 1e-9), ("t", "t", 1e-8),
                                    ("p_fl", "p_fl", 1e-12), ("p_fdr", "p_fdr", 1e-12)):
            n += 1
            n_ok += check(f"adni {idx} {mine_c}", float(gt.loc[idx, mine_c]), float(w[want_c]), tol)
    report(g, "adni group tests (6 models x 14 measures)", n_ok, n, "phase6/phase6_group_tests.csv")
    for mine_name, want_name, key, cols in (
            ("strata.csv", "phase6_tr_strata.csv", ["stratum", "measure"], [("d", "d"), ("n_pos", "n_dem"), ("n_neg", "n_cn")]),
            ("spearman.csv", "phase6_kuramoto_corr.csv", None, [("spearman", "spearman")]),
            ("partial_r.csv", "phase6_amyloid.csv", None, [("partial_r", "partial_r"), ("p_fdr", "p_fdr"), ("n", "n")]),
            ("size_null.csv", "phase6_size_null.csv", ["set"], [("t_obs", "t_obs"), ("null_mean", "null_mean"), ("p_two_sided", "p_two_sided")])):
        mine = pd.read_csv(os.path.join(W, "adni_compare", mine_name))
        want = pd.read_csv(os.path.join(J, "phase6", want_name))
        if mine_name == "spearman.csv":
            mine, want = mine.set_index(["measure", "with"]), want.set_index(["ignition_measure", "kuramoto_measure"])
        elif mine_name == "partial_r.csv":
            mine, want = mine.set_index(["within", "measure"]), want.set_index(["diagnosis", "measure"])
        else:
            mine, want = mine.set_index(key), want.set_index(key)
        n = n_ok = 0
        for idx in want.index:
            for mc, wc in cols:
                n += 1
                n_ok += check(f"{mine_name} {idx} {mc}", float(mine.loc[idx, mc]), float(want.loc[idx, wc]), 1e-8)
        report(g, f"adni {mine_name}", n_ok, n, f"phase6/{want_name}")
    o3 = pd.read_csv(os.path.join(W, "oasis3_compare/group_tests.csv")).iloc[0]
    w = pd.read_csv(os.path.join(J, "phase5/secondary_tests.csv")).query("analysis == 'S5_ignition'").iloc[0]
    n_ok = sum(check(f"oasis3 S5 {a}", float(o3[a]), float(w[b]), tol) for a, b, tol in
               (("n_pos", "n_a", 0), ("n_neg", "n_cn", 0), ("d", "d", 1e-9), ("t", "t", 1e-8), ("p_fl", "p_fl", 1e-12)))
    report(g, "oasis3 S5 group test", n_ok, 5, "phase5/secondary_tests.csv S5_ignition")

print(f"\n{checks - fails}/{checks} checks passed, {fails} failure(s)")
sys.exit(1 if fails else 0)
