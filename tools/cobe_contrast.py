"""COBE FC vs matched no-removal FC (C=0, identical pipeline) from saved predictions (second code path:
reads predictions.csv only, recomputes every metric, checks the runner's per_group_metrics.csv).

Usage: python tools/cobe_contrast.py <variant tag, e.g. cobe_c1r20> [baseline tag, default cobe_c0]
Writes rsfmri/study_cobe/PREDICTION_<variant>.md (aggregates only).

dMAE = MAE(C=0 FC) - MAE(COBE FC), > 0 favours COBE; 95% bootstrap over subjects (10,000, fixed predictions,
no refit) and the Nadeau-Bengio corrected t-test over the 5 per-fold dMAEs; Holm over targets within each
model. (a) clinical targets, MCI/Dementia: FC only, Clinical+FC, Clinical+T1+FC; (b) full cohort, FC-only
ridge (adni_kfold/ridge_tuned copy) on MMSE and ADAS-Cog13. Original stored-FC results shown for reference.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clinical_targets_analysis import TARGETS, holm  # noqa: E402
from npiq_contrast import NB, SEED, metrics  # noqa: E402
from mm_neuro.stats import corrected_resampled_ttest  # noqa: E402

WD = "/home/woody/iwi5/iwi5145h/MRI/mm-neuro/work_dirs/paper"
OUT = "/home/woody/iwi5/iwi5145h/MRI/rsfmri/study_cobe"
FC_MODELS = {"fc": "FC only", "clin_fc": "Clinical + FC", "clin_t1_fc": "Clinical + T1 + FC"}


def load(d, target):
    p = pd.read_csv(f"{d}/predictions.csv")
    p = p[p["target"] == target].sort_values(["group", "subject_id"]).reset_index(drop=True)
    pg = pd.read_csv(f"{d}/per_group_metrics.csv")
    pg = pg[pg["target"] == target].set_index("group")
    worst = 0.0
    for g, sub in p.groupby("group"):
        mm = metrics(sub["y_true"].to_numpy(float), sub["y_pred"].to_numpy(float))
        worst = max(worst, abs(mm["mae"] - pg.loc[g, "mae"]), abs(mm["r2"] - pg.loc[g, "r2"]))
    assert worst < 1e-4, f"{d} {target}: recomputed metrics disagree with the runner ({worst})"
    return p, worst


def compare(dirs, target, rng):
    """dirs: {label: run dir}; labels 'base' (C=0) and 'cobe' required. Returns row dict."""
    P, worst = {}, 0.0
    for k, d in dirs.items():
        P[k], w = load(d, target)
        worst = max(worst, w)
    keys = P["base"][["group", "subject_id", "y_true"]]
    for k, p in P.items():
        assert p[["group", "subject_id", "y_true"]].equals(keys), f"{target}: rows differ between {k} and base"
    assert not keys["subject_id"].duplicated().any()
    y = keys["y_true"].to_numpy(float)
    grp = keys["group"].to_numpy()
    ae = {k: np.abs(y - p["y_pred"].to_numpy(float)) for k, p in P.items()}
    d = ae["base"] - ae["cobe"]
    idx = rng.integers(0, len(y), size=(NB, len(y)))
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    fd = pd.Series(d).groupby(grp).mean().to_numpy()
    t, pv, _ = corrected_resampled_ttest(fd, n_test=1, n_train=4)
    row = {"n": len(y), "d": d.mean(), "lo": lo, "hi": hi, "pct": 100 * d.mean() / ae["base"].mean(),
           "folds": int((fd > 0).sum()), "p": pv, "worst": worst}
    for k, p in P.items():
        row[f"r2_{k}"] = metrics(y, p["y_pred"].to_numpy(float))["r2"]
        row[f"mae_{k}"] = ae[k].mean()
    return row


def table(rows, names, label_col):
    L = [f"| {label_col} | n | R² stored FC | R² C=0 | R² COBE | MAE C=0 -> COBE | dMAE [95% CI] | % of C=0 MAE | folds favouring COBE | NB p | Holm p |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ref = f"{r['r2_orig']:.3f}" if "r2_orig" in r else "n/a"
        L.append(f"| {names[r['key']]} | {r['n']} | {ref} | {r['r2_base']:.3f} | {r['r2_cobe']:.3f} | "
                 f"{r['mae_base']:.3f} -> {r['mae_cobe']:.3f} | {r['d']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | "
                 f"{r['pct']:+.1f}% | {r['folds']}/5 | {r['p']:.3f} | {r['pholm']:.3f} |")
    return L


def main(variant, base="cobe_c0"):
    rng = np.random.default_rng(SEED)
    L = [f"# COBE FC ({variant}) vs matched C=0 FC ({base}): prediction", "",
         f"Analysis `mm-neuro/tools/cobe_contrast.py`, SLURM job {os.environ.get('SLURM_JOB_ID', 'n/a')}. "
         "dMAE > 0 favours COBE. Holm over targets within each block. 'Stored FC' = the original fold-ComBat FC "
         "(reference only: different censoring implementation, see RELIABILITY.md sanity note).", ""]
    worst = 0.0
    for m, mname in FC_MODELS.items():
        rows = []
        for t in TARGETS:
            dirs = {"base": f"{WD}/clinical_targets_{base}/{t}/kfold_{m}",
                    "cobe": f"{WD}/clinical_targets_{variant}/{t}/kfold_{m}",
                    "orig": f"{WD}/clinical_targets/{t}/kfold_{m}"}
            r = compare(dirs, t, rng)
            r["key"] = t
            rows.append(r)
            worst = max(worst, r["worst"])
        for r, ph in zip(rows, holm([r["p"] for r in rows])):
            r["pholm"] = ph
        L += [f"## (a) Clinical targets, MCI/Dementia: {mname}", ""] + table(rows, TARGETS, "target") + [""]
    rows = []
    full = {"mmse_mmscore": "MMSE", "adas_total13": "ADAS-Cog13"}
    for t in full:
        dirs = {"base": f"{WD}/cobe/full_ridge_{base}", "cobe": f"{WD}/cobe/full_ridge_{variant}"}
        r = compare(dirs, t, rng)
        o, _ = load(f"{WD}/adni_kfold/ridge_tuned", t)
        r["r2_orig"] = metrics(o["y_true"].to_numpy(float), o["y_pred"].to_numpy(float))["r2"]
        r["key"] = t
        rows.append(r)
        worst = max(worst, r["worst"])
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["pholm"] = ph
    L += ["## (b) Full cohort (CN/MCI/Dementia), FC-only ridge", "",
          "Stored-FC R² is from `work_dirs/paper/adni_kfold/ridge_tuned` (its subject set may differ slightly; "
          "reference only).", ""] + table(rows, full, "target") + [""]
    L += ["## Integrity", "", f"- every metric recomputed from predictions.csv matches the runner (max |diff| {worst:.1e}); "
          "identical (fold, subject, target) rows between COBE, C=0 and stored-FC runs within each comparison; "
          "each subject tested once"]
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/PREDICTION_{variant}.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:])
