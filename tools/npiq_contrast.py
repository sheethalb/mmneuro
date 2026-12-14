"""NPI-Q benchmark analysis from saved predictions (second code path: reads predictions.csv only,
recomputes every metric, and checks the runner's per_group_metrics.csv against it).

Usage: python tools/npiq_contrast.py {kfold,loso}
Writes rsfmri/study_npiq/RESULTS_<protocol>.md (aggregates only).

Primary contrast: dMAE = MAE(Clinical+T1) - MAE(Clinical+T1+FC), NPI-Q points; > 0 favours FC.
  kfold: 95% bootstrap over subjects of the pooled out-of-fold absolute-error differences
         (fixed predictions, no refit: captures test-sample variation only, not training
         variation), plus the Nadeau-Bengio corrected t-test over the 5 per-fold dMAEs.
  loso:  per-site dMAE with n; site-cluster bootstrap (resample sites) if >= 5 sites.
"""

import os
import sys

import numpy as np
import pandas as pd

from mm_neuro.stats import corrected_resampled_ttest

RS = "/home/woody/iwi5/iwi5145h/MRI/rsfmri"
WD = "/home/woody/iwi5/iwi5145h/MRI/mm-neuro/work_dirs/paper/npiq"
MODELS = {"clinical": "Clinical", "clin_t1": "Clinical + T1", "clin_t1_fc": "Clinical + T1 + FC"}
NB, SEED = 10000, 0


def metrics(y, p):
    e = y - p
    return {"n": len(y), "mae": np.mean(np.abs(e)),
            "r2": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2), "r": np.corrcoef(y, p)[0, 1]}


def boot_subjects(d, rng):
    idx = rng.integers(0, len(d), size=(NB, len(d)))
    return np.percentile(d[idx].mean(axis=1), [2.5, 97.5])


def boot_sites(d, site, rng):
    sites = np.unique(site)
    groups = [d[site == s] for s in sites]
    stats = []
    for _ in range(NB):
        pick = rng.integers(0, len(sites), len(sites))
        stats.append(np.concatenate([groups[i] for i in pick]).mean())
    return np.percentile(stats, [2.5, 97.5])


def main(proto, wd=WD, cohort=f"{RS}/data/npiq_cohort_adni.csv", out_dir=f"{RS}/study_npiq"):
    global WD
    WD = wd
    preds, checks = {}, []
    for m in MODELS:
        p = pd.read_csv(f"{WD}/{proto}_{m}/predictions.csv")
        p = p[p["target"] == "npiq_sev_total"].sort_values(["group", "subject_id"]).reset_index(drop=True)
        preds[m] = p
        # runner metrics vs recomputed
        pg = pd.read_csv(f"{WD}/{proto}_{m}/per_group_metrics.csv").set_index("group")
        worst = 0.0
        for g, sub in p.groupby("group"):
            mm = metrics(sub["y_true"].to_numpy(float), sub["y_pred"].to_numpy(float))
            worst = max(worst, abs(mm["mae"] - pg.loc[g, "mae"]), abs(mm["r2"] - pg.loc[g, "r2"]))
        checks.append(f"{m}: per-group MAE/R2 recomputed vs runner per_group_metrics.csv, max |diff| = {worst:.2e}")
        assert worst < 1e-4, f"{m}: recomputed metrics disagree with the runner ({worst})"
    base = preds["clinical"][["group", "subject_id", "y_true"]]
    for m in MODELS:
        same = preds[m][["group", "subject_id", "y_true"]].equals(base)
        assert same, f"{m}: rows (group, subject, target) differ from the clinical model"
    checks.append(f"identical (group, subject_id, y_true) rows across the 3 models: {len(base)} rows")

    coh = pd.read_csv(cohort, dtype={"site": str}).set_index("subject_id")
    if proto == "kfold":
        for g, sub in base.groupby("group"):
            sp = pd.read_csv(f"{RS}/splits/split_cv_{g}.csv").set_index("subject_id")["split"]
            assert (sp.reindex(sub["subject_id"]) == "test").all(), f"{g}: a predicted subject is not 'test'"
        assert not base["subject_id"].duplicated().any(), "a subject is tested in more than one fold"
        checks.append("every predicted subject is labelled 'test' in its fold's split file; "
                      "each subject tested exactly once, so never in its own training set")
    else:
        site = coh.loc[base["subject_id"], "site"].astype(int).to_numpy()
        assert (site == base["group"].astype(int).to_numpy()).all(), "a subject is tested outside its site's fold"
        assert not base["subject_id"].duplicated().any()
        checks.append("every subject is tested only in the fold holding out its own site "
                      "(training never contains the test site)")
    assert len(base) == len(coh), f"{len(base)} predictions vs {len(coh)} cohort subjects"
    checks.append(f"all {len(coh)} cohort subjects predicted once")

    y = base["y_true"].to_numpy(float)
    ae = {m: np.abs(y - preds[m]["y_pred"].to_numpy(float)) for m in MODELS}
    grp = base["group"].to_numpy()
    dx = coh.loc[base["subject_id"], "diagnosis"].to_numpy()
    rng = np.random.default_rng(SEED)

    L = [f"# NPI-Q benchmark results ({proto})", "",
         f"Source: `{WD}/{proto}_*/predictions.csv`; analysis `mm-neuro/tools/npiq_contrast.py`, SLURM job "
         f"{os.environ.get('SLURM_JOB_ID', 'n/a')}.", "", "## Integrity checks", ""] + [f"- {c}" for c in checks]
    L += ["", "## Per model (pooled held-out predictions)", "",
          "| model | n | MAE | per-group MAE mean ± SD | R² (pooled) | Pearson r |", "|---|---|---|---|---|---|"]
    for m, name in MODELS.items():
        mm = metrics(y, preds[m]["y_pred"].to_numpy(float))
        g_mae = pd.Series(ae[m]).groupby(grp).mean()
        L.append(f"| {name} | {mm['n']} | {mm['mae']:.3f} | {g_mae.mean():.3f} ± {g_mae.std(ddof=0):.3f} "
                 f"({len(g_mae)} groups) | {mm['r2']:.3f} | {mm['r']:.3f} |")
    L.append(f"\nTrain-free reference: MAE of predicting the cohort median ({np.median(y):.0f}) = "
             f"{np.mean(np.abs(y - np.median(y))):.3f} (in-sample, not a model).")

    def contrast(a, b, label, mask=None):
        mask = np.ones(len(y), bool) if mask is None else mask
        d = ae[a][mask] - ae[b][mask]
        out = [f"### {label}", "", f"- n = {mask.sum()}; dMAE = {d.mean():+.3f} NPI-Q points "
               f"(MAE {ae[a][mask].mean():.3f} -> {ae[b][mask].mean():.3f})"]
        g = grp[mask]
        per = pd.Series(d).groupby(g)
        if proto == "kfold":
            lo, hi = boot_subjects(d, rng)
            out.append(f"- 95% CI (bootstrap over subjects, {NB}, fixed predictions, no refit): [{lo:+.3f}, {hi:+.3f}]")
            fd = per.mean().to_numpy()
            t, pval, _ = corrected_resampled_ttest(fd, n_test=1, n_train=4)
            out.append(f"- per-fold dMAE: {', '.join(f'{x:+.3f}' for x in fd)}; folds favouring the larger model: "
                       f"{int((fd > 0).sum())}/{len(fd)}; Nadeau-Bengio t = {t:.2f}, p = {pval:.3f}")
        else:
            tab = per.agg(["mean", "size"])
            out.append("- per site (site: dMAE, n): " + ", ".join(
                f"{s}: {r['mean']:+.3f} ({int(r['size'])})" for s, r in tab.iterrows()))
            out.append(f"- sites favouring the larger model: {int((tab['mean'] > 0).sum())}/{len(tab)}")
            if len(tab) >= 5:
                lo, hi = boot_sites(d, g, rng)
                out.append(f"- 95% CI (site-cluster bootstrap, {NB}, fixed predictions, no refit): [{lo:+.3f}, {hi:+.3f}]")
            else:
                out.append(f"- only {len(tab)} sites: no interval, per-site results only")
        return out + [""]

    L += ["", "## Primary contrast: Clinical + T1 vs Clinical + T1 + FC (positive favours FC)", ""]
    L += contrast("clin_t1", "clin_t1_fc", "All subjects")
    L += ["## Secondary", ""]
    L += contrast("clinical", "clin_t1", "Clinical vs Clinical + T1 (positive favours T1)")
    n_mci = int((dx == "MCI").sum())
    if n_mci >= 100:
        L += contrast("clin_t1", "clin_t1_fc", f"Primary contrast within MCI", dx == "MCI")
    else:
        L += [f"- MCI-only contrast skipped: n_MCI = {n_mci} < 100", ""]
    L += ["### MAE by observed score (diagnostic)", "", "| model | MAE, score 0 | MAE, score > 0 |", "|---|---|---|"]
    z = y == 0
    for m, name in MODELS.items():
        L.append(f"| {name} | {ae[m][z].mean():.3f} (n={z.sum()}) | {ae[m][~z].mean():.3f} (n={(~z).sum()}) |")
    out = f"{out_dir}/RESULTS_{proto}.md"
    with open(out, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:])
