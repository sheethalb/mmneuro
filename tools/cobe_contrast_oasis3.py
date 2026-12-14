"""OASIS-3 COBE FC vs matched C=0 FC, FC-only tuned ridge (configs/paper/cobe_oasis3/). Port of
tools/cobe_contrast.py; its compare()/table() are imported unchanged (second code path: reads predictions.csv only,
recomputes every metric, checks the runner's per_group_metrics.csv, asserts identical rows across runs).

Usage: python tools/cobe_contrast_oasis3.py <set: primary|secondary>
Writes rsfmri/study_cobe/PREDICTION_oasis3_<set>.md (aggregates only).

dMAE = MAE(C=0 FC) - MAE(COBE FC), > 0 favours COBE; 95% bootstrap over subjects (10,000, seed 0), Nadeau-Bengio
corrected t-test over the 5 per-fold dMAEs (n_test=1, n_train=4); Holm over the 2 targets within each variant.
Positive = CI excludes 0 favouring COBE AND NB-Holm p < 0.05 on >= 1 target.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clinical_targets_analysis import holm  # noqa: E402
from cobe_contrast import compare, table  # noqa: E402
from npiq_contrast import SEED  # noqa: E402

WD = "/home/woody/iwi5/iwi5145h/MRI/mm-neuro/work_dirs/paper/cobe_oasis3"
OUT = "/home/woody/iwi5/iwi5145h/MRI/rsfmri/study_cobe"
TARGETS = {"mmse_mmscore": "MMSE", "cdr_cdrsb": "CDR-SB"}
DESC = {"primary": ("cobe_oasis3_", "Trio + TR 2.2 s homogeneous subset, no ComBat"),
        "secondary": ("cobe_oasis3_full_", "full cohort (Trio/mMR/Vida), ComBat batch = scanner, fit per fold on train")}


def main(which):
    pre, desc = DESC[which]
    rng = np.random.default_rng(SEED)
    L = [f"# OASIS-3 COBE FC vs matched C=0 FC: prediction ({which}: {desc})", "",
         f"Analysis `mm-neuro/tools/cobe_contrast_oasis3.py`, SLURM job {os.environ.get('SLURM_JOB_ID', 'n/a')}. "
         "FC-only tuned ridge (`configs/paper/cobe_oasis3/`, mirror of adni_kfold/ridge_tuned), 5 folds "
         "(`splits/split_cv_oasis3_fold{0-4}.csv` restricted to the subject set). dMAE > 0 favours COBE. "
         "Holm over the 2 targets within each variant. Stored-FC column n/a (no stored-FC run on this subject set).", ""]
    worst, positive = 0.0, []
    for v, vname in [("c4r40", "C = 4, rank 40"), ("c1r40", "C = 1, rank 40")]:
        rows = []
        for t in TARGETS:
            dirs = {"base": f"{WD}/ridge_{pre}c0", "cobe": f"{WD}/ridge_{pre}{v}"}
            r = compare(dirs, t, rng)
            r["key"] = t
            rows.append(r)
            worst = max(worst, r["worst"])
        for r, ph in zip(rows, holm([r["p"] for r in rows])):
            r["pholm"] = ph
            if r["lo"] > 0 and ph < 0.05:
                positive.append(f"{vname} / {TARGETS[r['key']]}")
        L += [f"## {vname} vs C = 0", ""] + table(rows, TARGETS, "target") + [""]
    L += ["## Verdict", "", f"- positive criterion (CI excludes 0 favouring COBE AND NB-Holm p < 0.05) met on: "
          f"{', '.join(positive) if positive else 'none'}", "",
          "## Integrity", "", f"- every metric recomputed from predictions.csv matches the runner (max |diff| {worst:.1e}); "
          "identical (fold, subject, target) rows between COBE and C=0 runs; each subject tested once"]
    with open(f"{OUT}/PREDICTION_oasis3_{which}.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:])
