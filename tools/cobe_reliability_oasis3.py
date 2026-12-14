"""COBE reliability grid on OASIS-3 (primary homogeneous subset: Trio, TR 2.2 s, no ComBat; no clinical
labels). Port of tools/cobe_reliability.py; its helpers are imported unchanged, so the ADNI tool is untouched.

Rules (same as ADNI, fixed before running):
  subjects     rsfmri/data/features_manifest_cobe_oasis3_base_primary.csv (scripts/cobe_oasis3_cohort.py;
               dropped_parcel_ids = listed dropped UNION empty parcels), fold-0 split
               (splits/split_cv_oasis3_fold0.csv). Basis fit on fold-0 'train' subjects only (whole retained
               series, T_retained > rank); metrics on fold-0 'test' subjects only.
  split-half   test subjects with >= 120 retained frames (60 per half), first / second half.
  metrics      identification %, Idiff (x100), median edge ICC(3,1); edges = parcels present in every
               evaluated test subject.
  grid         C in {0..4} x rank in {10, 20, 40}.
  prediction   NOT re-picked here: C=4 and C=1 at rank 40 (ADNI frozen choice, job 5186765, and the ADNI
               second variant) are used for prediction. The OASIS-3 grid's own best (C > 0) is reported only.
  paired CI    per-subject idiff difference vs C=0 for (4, 40), (1, 40) and the OASIS-3 best; bootstrap over
               subjects (10,000, seed 0).
  sanity       C=0 whole-series FC vs the stored in-house FC (fc_path of features_manifest_oasis3.csv).
Writes rsfmri/study_cobe/RELIABILITY_oasis3.md (aggregates) and reliability_grid_oasis3.csv.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cobe_reliability import CS, MIN_HALF, NB, RANKS, RS, SEED, dropped, fc_vec, idiff_terms, load_block, zscore  # noqa: E402
from mm_neuro.agreement import icc_3_1, identification  # noqa: E402
from mm_neuro.cobe import cobe_fit, cobe_remove  # noqa: E402

OUT = f"{RS}/study_cobe"
PRED_CHOICES = [(4, 40), (1, 40)]


def boot_ci(d):
    rng = np.random.default_rng(SEED)
    boot = d[rng.integers(0, len(d), size=(NB, len(d)))].mean(axis=1)
    return np.percentile(boot, [2.5, 97.5])


def main():
    m = pd.read_csv(f"{RS}/data/features_manifest_cobe_oasis3_base_primary.csv")
    sp = pd.read_csv(f"{RS}/splits/split_cv_oasis3_fold0.csv")
    m = m.merge(sp[["subject_id", "split"]], on="subject_id", how="inner").reset_index(drop=True)
    notes = [f"subjects in the primary subset (Trio, TR 2.2 s, >= 100 retained frames) with a fold-0 label: "
             f"{len(m)} ({ {k: int(v) for k, v in m['split'].value_counts().items()} })"]

    train = m[m["split"] == "train"]
    assert (sp.set_index("subject_id").loc[train["subject_id"], "split"] == "train").all()
    blocks = {r.subject_id: zscore(load_block(r)).T for r in train.itertuples()}
    bases = {}
    for R in RANKS:
        fit = [Y for Y in blocks.values() if Y.shape[1] > R]
        A, com = cobe_fit(fit, max(CS), R)
        bases[R] = A
        notes.append(f"rank {R}: basis fit on {len(fit)}/{len(blocks)} train subjects (T_retained > rank); "
                     f"commonness of components 1..{max(CS)} = {', '.join(f'{x:.3f}' for x in com)}")
    del blocks

    test = m[m["split"] == "test"]
    halves, ids, drops, whole0 = [], [], [], []
    n_short = 0
    for r in test.itertuples():
        X = load_block(r)
        if len(X) < 2 * MIN_HALF:
            n_short += 1
            continue
        h = len(X) // 2
        halves.append((zscore(X[:h]), zscore(X[h:])))
        ids.append(r.subject_id)
        drops.append(set(dropped(r.dropped_parcel_ids)))
        whole0.append(zscore(X))
    keep_p = np.array(sorted(set(range(200)) - set().union(*drops)))
    iu_full = np.triu_indices(200, k=1)
    pmask = np.zeros(200, bool)
    pmask[keep_p] = True
    emask = pmask[iu_full[0]] & pmask[iu_full[1]]
    iu = (iu_full[0][emask], iu_full[1][emask])
    hl = [len(a) for a, _ in halves]
    notes.append(f"test subjects evaluated: {len(ids)} of {len(test)} ({n_short} excluded: < {2 * MIN_HALF} "
                 f"retained frames); half length median {np.median(hl):.0f} (min {min(hl)}) frames; parcels present "
                 f"in all of them: {len(keep_p)}/200 -> {emask.sum()} edges")

    orig = pd.read_csv(f"{RS}/data/features_manifest_oasis3.csv").set_index("subject_id")["fc_path"]
    rs_, mx = [], 0.0
    for sid, X in zip(ids, whole0):
        mine = fc_vec(X, iu)
        stored = np.load(orig[sid])[emask]
        ok = np.isfinite(stored)
        rs_.append(np.corrcoef(mine[ok], stored[ok])[0, 1])
        mx = max(mx, np.max(np.abs(mine[ok] - stored[ok])))
    notes.append(f"sanity, C=0 whole-series FC vs stored in-house OASIS-3 FC on common edges: per-subject r median "
                 f"{np.median(rs_):.4f} (min {np.min(rs_):.4f}), max |diff| {mx:.3g} (C=0 here is the reference)")

    rows, per_subj = [], {}
    for R in RANKS:
        for C in CS:
            if C == 0 and R != RANKS[0]:
                rows.append(dict(rows[0], rank=R))
                per_subj[(C, R)] = per_subj[(0, RANKS[0])]
                continue
            Ab = bases[R][:, :C]
            FA = np.stack([fc_vec(cobe_remove(a.T, Ab).T, iu) for a, _ in halves])
            FB = np.stack([fc_vec(cobe_remove(b.T, Ab).T, iu) for _, b in halves])
            terms, idiff = idiff_terms(FA, FB)
            per_subj[(C, R)] = terms
            rows.append({"C": C, "rank": R, "identification_pct": identification(FA, FB), "Idiff": idiff,
                         "median_edge_icc": float(np.median(icc_3_1(FA, FB)))})
    grid = pd.DataFrame(rows)
    grid.to_csv(f"{OUT}/reliability_grid_oasis3.csv", index=False)
    best = grid[grid["C"] > 0].sort_values("Idiff", ascending=False).iloc[0]
    bC, bR = int(best["C"]), int(best["rank"])

    L = ["# COBE reliability grid (OASIS-3 primary subset: Trio, TR 2.2 s, no ComBat; fold-0 test subjects, "
         "no clinical labels)", "",
         f"Script `mm-neuro/tools/cobe_reliability_oasis3.py`, SLURM job {os.environ.get('SLURM_JOB_ID', 'n/a')}. "
         "Basis fit on fold-0 train subjects of the subset; split-half metrics on fold-0 test subjects of the subset.",
         "", "| C | rank | identification % | Idiff (x100) | median edge ICC(3,1) |", "|---|---|---|---|---|"]
    L += [f"| {int(r.C)} | {int(r['rank'])} | {r.identification_pct:.1f} | {r.Idiff:.2f} | {r.median_edge_icc:.3f} |"
          for _, r in grid.iterrows()]
    L += ["", "## Per-subject idiff vs C = 0 (paired bootstrap over subjects, 10,000, seed 0)", "",
          "| (C, rank) | role | mean difference (x100) | 95% CI | subjects improved |", "|---|---|---|---|---|"]
    for (C, R), role in [((4, 40), "used for prediction (ADNI frozen choice)"),
                         ((1, 40), "used for prediction (second variant)"),
                         ((bC, bR), "OASIS-3 grid's own best Idiff (C > 0); reported only, not used")]:
        d = per_subj[(C, R)] - per_subj[(0, RANKS[0])]
        lo, hi = boot_ci(d)
        L.append(f"| ({C}, {R}) | {role} | {100 * d.mean():+.2f} | [{100 * lo:+.2f}, {100 * hi:+.2f}] | "
                 f"{int((d > 0).sum())}/{len(d)} |")
    L += ["", f"The OASIS-3 grid would have chosen C = {bC}, rank = {bR} (highest Idiff, C > 0). Not used: "
          "prediction uses C = 4 and C = 1 at rank 40, as for ADNI.", "", "## Notes", ""] + [f"- {x}" for x in notes]
    with open(f"{OUT}/RELIABILITY_oasis3.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
