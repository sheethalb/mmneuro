"""Clinical-targets benchmark analysis from saved predictions (second code path: reads predictions.csv
only, recomputes every metric, and checks the runner's per_group_metrics.csv against it).

Usage: python tools/clinical_targets_analysis.py
Writes rsfmri/study_npiq/clinical_targets/RESULTS_<target>.md and SUMMARY.md (aggregates only).

Per target (5-fold CV, identical rows across models):
  mean baseline  per fold, the mean target over that fold's train+val subjects (what a model with no
                 features would predict; the runner also refits on train+val)
  contrasts      dMAE = MAE(smaller) - MAE(larger), > 0 favours the larger model; 95% bootstrap over
                 subjects (10,000, fixed predictions, no refit) and the Nadeau-Bengio corrected t-test
                 over the 5 per-fold dMAEs. Holm adjustment across the 8 targets within each contrast.
    A  Clinical+T1 -> Clinical+T1+FC   (FC beyond clinical and structure; primary)
    B  Clinical    -> Clinical+FC      (FC beyond clinical)
    C  Clinical    -> Clinical+T1      (structure beyond clinical)
    D  mean        -> FC only          (does FC carry any signal on its own)
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from npiq_contrast import NB, SEED, metrics  # noqa: E402
from mm_neuro.stats import corrected_resampled_ttest  # noqa: E402

RS = "/home/woody/iwi5/iwi5145h/MRI/rsfmri"
WD = "/home/woody/iwi5/iwi5145h/MRI/mm-neuro/work_dirs/paper/clinical_targets"
OUT = f"{RS}/study_npiq/clinical_targets"
COHORT = f"{RS}/data/clinical_targets_cohort_adni.csv"
TARGETS = {"npi_sev_total": "NPI severity total", "phc_exf": "ADSP executive function", "phc_mem": "ADSP memory",
           "phc_lan": "ADSP language", "phc_vsp": "ADSP visuospatial", "cdr_sb": "CDR-SB",
           "faq_total": "FAQ total", "adas13": "ADAS-Cog13"}
MODELS = {"mean": "Train-fold mean (no features)", "clinical": "Clinical", "clin_t1": "Clinical + T1",
          "clin_t1_fc": "Clinical + T1 + FC", "clin_fc": "Clinical + FC", "fc": "FC only"}
CONTRASTS = {"A": ("clin_t1", "clin_t1_fc", "FC beyond Clinical + T1"),
             "B": ("clinical", "clin_fc", "FC beyond Clinical"),
             "C": ("clinical", "clin_t1", "T1 beyond Clinical"),
             "D": ("mean", "fc", "FC alone vs train-fold mean")}


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        adj[k] = run
    return adj


def analyse(t, coh, rng):
    preds, checks = {}, []
    for m in MODELS:
        if m == "mean":
            continue
        p = pd.read_csv(f"{WD}/{t}/kfold_{m}/predictions.csv")
        p = p[p["target"] == t].sort_values(["group", "subject_id"]).reset_index(drop=True)
        pg = pd.read_csv(f"{WD}/{t}/kfold_{m}/per_group_metrics.csv").set_index("group")
        worst = 0.0
        for g, sub in p.groupby("group"):
            mm = metrics(sub["y_true"].to_numpy(float), sub["y_pred"].to_numpy(float))
            worst = max(worst, abs(mm["mae"] - pg.loc[g, "mae"]), abs(mm["r2"] - pg.loc[g, "r2"]))
        assert worst < 1e-4, f"{t}/{m}: recomputed metrics disagree with the runner ({worst})"
        checks.append(f"{m}: per-fold MAE/R² recomputed vs runner, max |diff| = {worst:.1e}")
        preds[m] = p
    base = preds["clinical"][["group", "subject_id", "y_true"]]
    for m, p in preds.items():
        assert p[["group", "subject_id", "y_true"]].equals(base), f"{t}/{m}: rows differ from the clinical model"
    c = coh.dropna(subset=[t]).set_index("subject_id")
    assert not base["subject_id"].duplicated().any(), f"{t}: a subject is tested in more than one fold"
    assert len(base) == len(c), f"{t}: {len(base)} predictions vs {len(c)} cohort subjects with the target"
    assert np.allclose(c.loc[base["subject_id"], t].to_numpy(float), base["y_true"].to_numpy(float))
    mean_pred = np.empty(len(base))
    for g, sub in base.groupby("group"):
        sp = pd.read_csv(f"{RS}/splits/split_cv_{g}.csv").set_index("subject_id")["split"]
        assert (sp.reindex(sub["subject_id"]) == "test").all(), f"{t}/{g}: a predicted subject is not 'test'"
        trv = c.index[sp.reindex(c.index).isin(["train", "val"]).to_numpy()]
        mean_pred[sub.index] = c.loc[trv, t].mean()
    checks.append(f"identical (fold, subject, target) rows across the 5 models; all {len(c)} subjects with the "
                  f"target tested exactly once, each labelled 'test' in its fold's split file")
    y = base["y_true"].to_numpy(float)
    yp = {"mean": mean_pred, **{m: p["y_pred"].to_numpy(float) for m, p in preds.items()}}
    ae = {m: np.abs(y - v) for m, v in yp.items()}
    grp = base["group"].to_numpy()
    idx = rng.integers(0, len(y), size=(NB, len(y)))

    L = [f"# {TARGETS[t]} (`{t}`): 5-fold CV, n = {len(y)}", "",
         f"Predictions: `{WD}/{t}/kfold_*/predictions.csv`; analysis `mm-neuro/tools/clinical_targets_analysis.py`, "
         f"SLURM job {os.environ.get('SLURM_JOB_ID', 'n/a')}.", "", "## Integrity checks", ""]
    L += [f"- {x}" for x in checks]
    L += ["", "## Per model (pooled held-out predictions)", "",
          "| model | MAE | R² (pooled) [95% CI] | Pearson r | per-fold R² |", "|---|---|---|---|---|"]
    row = {"target": t, "n": len(y)}
    for m, name in MODELS.items():
        mm = metrics(y, yp[m])
        ss = ((y[idx] - y[idx].mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        r2b = 1 - ((y[idx] - yp[m][idx]) ** 2).sum(axis=1) / ss
        lo, hi = np.percentile(r2b, [2.5, 97.5])
        fr2 = [metrics(y[grp == g], yp[m][grp == g])["r2"] for g in np.unique(grp)]
        r_txt = "n/a (constant within fold)" if m == "mean" else f"{mm['r']:.3f}"
        L.append(f"| {name} | {mm['mae']:.3f} | {mm['r2']:.3f} [{lo:.3f}, {hi:.3f}] | {r_txt} | "
                 f"{', '.join(f'{x:.2f}' for x in fr2)} |")
        row[f"r2_{m}"], row[f"r2lo_{m}"], row[f"r2hi_{m}"], row[f"mae_{m}"] = mm["r2"], lo, hi, mm["mae"]
    L += ["", "## Contrasts (dMAE > 0 favours the larger model)", "",
          "| contrast | MAE small -> large | dMAE [95% CI] | dMAE as % of mean-baseline MAE | per-fold dMAE | folds favouring | NB t | NB p |",
          "|---|---|---|---|---|---|---|---|"]
    for k, (a, b, label) in CONTRASTS.items():
        d = ae[a] - ae[b]
        lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
        fd = pd.Series(d).groupby(grp).mean().to_numpy()
        tt, pv, _ = corrected_resampled_ttest(fd, n_test=1, n_train=4)
        pct = 100 * d.mean() / ae["mean"].mean()
        L.append(f"| {k}: {label} | {ae[a].mean():.3f} -> {ae[b].mean():.3f} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | "
                 f"{pct:+.1f}% | {', '.join(f'{x:+.3f}' for x in fd)} | {int((fd > 0).sum())}/{len(fd)} | {tt:.2f} | {pv:.3f} |")
        row.update({f"d_{k}": d.mean(), f"dlo_{k}": lo, f"dhi_{k}": hi, f"pct_{k}": pct, f"p_{k}": pv,
                    f"folds_{k}": int((fd > 0).sum())})
    if (y == 0).mean() > 0.2:
        z = y == 0
        L += ["", "## MAE by observed score (floor diagnostic)", "", "| model | MAE, score 0 | MAE, score > 0 |", "|---|---|---|"]
        L += [f"| {MODELS[m]} | {ae[m][z].mean():.3f} (n={z.sum()}) | {ae[m][~z].mean():.3f} (n={(~z).sum()}) |" for m in MODELS]
    with open(f"{OUT}/RESULTS_{t}.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L) + "\n")
    return row


def main():
    os.makedirs(OUT, exist_ok=True)
    coh = pd.read_csv(COHORT, dtype={"site": str})
    rng = np.random.default_rng(SEED)
    rows = pd.DataFrame([analyse(t, coh, rng) for t in TARGETS])
    for k in CONTRASTS:
        rows[f"pholm_{k}"] = holm(rows[f"p_{k}"])
    L = ["# Clinical targets: what does rs-fMRI FC add? (5-fold CV, ADNI MCI/Dementia)", "",
         f"Analysis `mm-neuro/tools/clinical_targets_analysis.py`, SLURM job {os.environ.get('SLURM_JOB_ID', 'n/a')}; "
         "per-target detail in `RESULTS_<target>.md`. Holm adjustment over the 8 targets within each contrast.", "",
         "## Pooled held-out R² [95% bootstrap CI over subjects]", "",
         "| target | n | Clinical | Clinical + T1 | Clinical + T1 + FC | Clinical + FC | FC only |", "|---|---|---|---|---|---|---|"]
    for _, r in rows.iterrows():
        L.append(f"| {TARGETS[r.target]} | {r.n} | " + " | ".join(
            f"{r[f'r2_{m}']:.3f} [{r[f'r2lo_{m}']:.3f}, {r[f'r2hi_{m}']:.3f}]"
            for m in ("clinical", "clin_t1", "clin_t1_fc", "clin_fc", "fc")) + " |")
    for k, (a, b, label) in CONTRASTS.items():
        L += ["", f"## Contrast {k}: {label} (dMAE > 0 favours {MODELS[b]})", "",
              "| target | dMAE [95% CI] | % of mean-baseline MAE | folds favouring | NB p | Holm p |", "|---|---|---|---|---|---|"]
        for _, r in rows.iterrows():
            L.append(f"| {TARGETS[r.target]} | {r[f'd_{k}']:+.3f} [{r[f'dlo_{k}']:+.3f}, {r[f'dhi_{k}']:+.3f}] | "
                     f"{r[f'pct_{k}']:+.1f}% | {r[f'folds_{k}']}/5 | {r[f'p_{k}']:.3f} | {r[f'pholm_{k}']:.3f} |")
    with open(f"{OUT}/SUMMARY.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
