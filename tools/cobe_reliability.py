"""COBE reliability grid on ADNI (no clinical labels): does removing the group-common subspace make FC
more individual-specific? Also picks (C, rank) for the prediction runs, before any target is seen.

Rules (fixed 2026-12-14, before running):
  subjects     fold-0 split (rsfmri/splits/split_cv_fold0.csv), restricted to subjects in the fold-0 ComBat
               manifest and not excluded_qc. COBE basis fit on fold-0 'train' subjects only (whole retained
               series); metrics on fold-0 'test' subjects only.
  per subject  ts (T x 200, denoised, full length) -> drop censored frames (censor True = high motion)
               -> dropped parcels set to 0 -> z-score each parcel; block = (200 x T_retained).
               Fit subjects need T_retained > rank.
  split-half   test subjects with >= 120 retained frames: first / second half of the retained frames, each
               z-scored, common part removed (Y - Abar Abar^T Y), Pearson FC -> Fisher z.
               Edges: parcels present (not dropped) in every evaluated test subject.
  metrics      identification % (mm_neuro.agreement.identification: group mean removed);
               Idiff (Amico & Goni 2018) on raw FC: mean_i r(A_i,B_i) - mean_{i!=j} r(A_i,B_j), x100;
               per-subject idiff_i = r(A_i,B_i) - mean_{j!=i} r(A_i,B_j) (its mean = Idiff/100);
               median edge ICC(3,1) between halves.
  grid         C in {0..4} x rank in {10, 20, 40}; C=0 is the identical pipeline without removal.
  choice       the (C, rank) with the highest Idiff; paired bootstrap (subjects, 10,000, seed 0) of the
               per-subject idiff difference vs C=0 reported for it.
  sanity       C=0 whole-series FC vs the stored fc_features_v2 vectors (test subjects, common edges).
Writes rsfmri/study_cobe/RELIABILITY.md (aggregates) and reliability_grid.csv.
"""

import json
import os

import numpy as np
import pandas as pd

from mm_neuro.agreement import icc_3_1, identification
from mm_neuro.cobe import cobe_fit, cobe_remove

RS = "/home/woody/iwi5/iwi5145h/MRI/rsfmri"
OUT = f"{RS}/study_cobe"
CS, RANKS = [0, 1, 2, 3, 4], [10, 20, 40]
MIN_HALF = 60
NB, SEED = 10000, 0


def dropped(s):
    return [int(x) - 1 for x in str(s).split(",") if x.strip() and x != "nan"]  # parcel ids are 1-based


def zscore(X):
    X = X - X.mean(axis=0)
    sd = X.std(axis=0)
    return np.where(sd > 1e-8, X / np.where(sd > 1e-8, sd, 1), 0.0)


def load_block(row):
    ts = np.load(row.ts_path).astype(float)
    keep = ~np.load(row.censor_path).astype(bool)
    X = ts[keep]
    X[:, dropped(row.dropped_parcel_ids)] = 0.0
    return X  # T_retained x 200, not yet z-scored


def fc_vec(X, iu):
    """X: T x P (already common-removed); Pearson -> clip -> arctanh on the edges iu."""
    r = np.corrcoef(X, rowvar=False)[iu]
    return np.arctanh(np.clip(r, -0.999999, 0.999999))


def idiff_terms(A, B):
    A = (A - A.mean(axis=1, keepdims=True)) / A.std(axis=1, keepdims=True)
    B = (B - B.mean(axis=1, keepdims=True)) / B.std(axis=1, keepdims=True)
    S = A @ B.T / A.shape[1]
    n = len(S)
    self_r = np.diag(S)
    other = (S.sum(axis=1) - self_r) / (n - 1)
    return self_r - other, 100 * (self_r.mean() - S[~np.eye(n, dtype=bool)].mean())


def main():
    os.makedirs(OUT, exist_ok=True)
    v2 = pd.read_csv(f"{RS}/data/features_manifest_v2.csv")
    c0 = pd.read_csv(f"{RS}/data/features_manifest_combat_fold0.csv")
    ok = set(c0.loc[~c0["excluded_qc"].fillna(False).astype(bool), "subject_id"])
    sp = pd.read_csv(f"{RS}/splits/split_cv_fold0.csv")
    m = v2.merge(sp[["subject_id", "split"]], on="subject_id")
    m = m[m["subject_id"].isin(ok) & m["ts_path"].notna()].reset_index(drop=True)
    notes = [f"subjects in v2 + fold-0 split + fold-0 ComBat manifest (not excluded_qc): {len(m)} "
             f"({dict(m['split'].value_counts())})"]

    train = m[m["split"] == "train"]
    blocks = {}
    for r in train.itertuples():
        blocks[r.subject_id] = zscore(load_block(r)).T
    bases, commonness = {}, {}
    for R in RANKS:
        fit = [Y for Y in blocks.values() if Y.shape[1] > R]
        A, com = cobe_fit(fit, max(CS), R)
        bases[R], commonness[R] = A, com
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
    notes.append(f"test subjects evaluated: {len(ids)} ({n_short} excluded: < {2 * MIN_HALF} retained frames); "
                 f"parcels present in all of them: {len(keep_p)}/200 -> {emask.sum()} edges")

    # sanity: C=0 whole-series FC vs stored fc_features_v2
    rs_, mx = [], 0.0
    vpath = test.set_index("subject_id")["fc_path"]
    for sid, X in zip(ids, whole0):
        mine = fc_vec(X, iu)
        stored = np.load(vpath[sid])[emask]
        rs_.append(np.corrcoef(mine, stored)[0, 1])
        mx = max(mx, np.nanmax(np.abs(mine - stored)))
    notes.append(f"sanity, C=0 whole-series FC vs stored fc_features_v2 on common edges: per-subject r median "
                 f"{np.median(rs_):.4f} (min {np.min(rs_):.4f}), max |diff| {mx:.3g} "
                 "(stored FC used interpolate-then-drop censoring; differences expected, C=0 here is the reference)")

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
    grid.to_csv(f"{OUT}/reliability_grid.csv", index=False)
    best = grid[grid["C"] > 0].sort_values("Idiff", ascending=False).iloc[0]
    bC, bR = int(best["C"]), int(best["rank"])
    d = per_subj[(bC, bR)] - per_subj[(0, RANKS[0])]
    rng = np.random.default_rng(SEED)
    boot = d[rng.integers(0, len(d), size=(NB, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])

    L = ["# COBE reliability grid (ADNI, fold-0 test subjects, no clinical labels)", "",
         f"Script `mm-neuro/tools/cobe_reliability.py`, SLURM job {os.environ.get('SLURM_JOB_ID', 'n/a')}. "
         "Basis fit on fold-0 train subjects; split-half metrics on fold-0 test subjects.", "",
         "| C | rank | identification % | Idiff (x100) | median edge ICC(3,1) |", "|---|---|---|---|---|"]
    L += [f"| {int(r.C)} | {int(r['rank'])} | {r.identification_pct:.1f} | {r.Idiff:.2f} | {r.median_edge_icc:.3f} |"
          for _, r in grid.iterrows()]
    L += ["", f"**Frozen choice (highest Idiff, C > 0): C = {bC}, rank = {bR}.** Per-subject idiff vs C = 0: "
          f"mean difference {100 * d.mean():+.2f} (x100), 95% bootstrap CI [{100 * lo:+.2f}, {100 * hi:+.2f}], "
          f"subjects improved {int((d > 0).sum())}/{len(d)}.", "", "## Notes", ""] + [f"- {x}" for x in notes]
    with open(f"{OUT}/RELIABILITY.md", "w") as f:
        f.write("\n".join(L) + "\n")
    with open(f"{OUT}/frozen_choice.json", "w") as f:
        json.dump({"C": bC, "rank": bR, "job": os.environ.get("SLURM_JOB_ID")}, f)
    print("\n".join(L))


if __name__ == "__main__":
    main()
