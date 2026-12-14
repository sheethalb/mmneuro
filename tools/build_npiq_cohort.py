"""Build the ADNI NPI-Q cohort table for configs/paper/npiq/ and write an aggregate audit.

Rules (fixed before any model was run, 2026-12-13):
  population  paired T1 + rs-fMRI, not excluded_qc in any ComBat fold manifest, present in the
              unharmonized features_manifest_v2.csv, manifest diagnosis MCI or Dementia
  clinical    age/sex/education present; MMSE within +-30 days of the scan (manifest columns)
  T1          ADSP PHC FreeSurfer row: same LONI image id as the manifest T1, else the row whose
              scan date is closest to the rs-fMRI date within +-30 days; raw (not _combat)
              columns; 68 regional thicknesses, 68 cortical + 18 subcortical/ventricle volumes
              divided by eTIV, plus eTIV
  NPI-Q       closest NPIQ assessment within +-30 days of the rs-fMRI date (ties: earlier one).
              Per domain: screen 0 -> 0 (confirmed absent), screen 1 + severity 1..3 -> severity,
              anything else (N/A=2, missing, negative codes) -> missing. Total = sum of the 12
              domains, only if all 12 are valid. Caregiver distress is never read.
Without an NPIQ table (--npiq not found) only the pre-target audit is written.

Subject-level output stays on disk (rsfmri/data/); the audit .md holds aggregates only.
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

RS = "/home/woody/iwi5/iwi5145h/MRI/rsfmri"
VAULT = "/home/vault/iwi5/iwi5145h/ADNI"
MANIFEST = f"{VAULT}/mri_rsfmri_multimodal/manifest.csv"
FS = f"{VAULT}/ADNIMERGE2/data/download_04Nov2026/ADSP_PHC_T1_FS_04Nov2026.csv"
DOMAINS = "ABCDEFGHIJKL"
WINDOW = 30

SUBCORT = [f"{h}_{s}" for h in ("Left", "Right") for s in
           ("Thalamus_Proper", "Caudate", "Putamen", "Pallidum", "Hippocampus", "Amygdala",
            "Accumbens_area", "Lateral_Ventricle", "Inf_Lat_Vent")]
REGIONS = ["bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "cuneus", "entorhinal",
           "fusiform", "inferiorparietal", "inferiortemporal", "isthmuscingulate", "lateraloccipital",
           "lateralorbitofrontal", "lingual", "medialorbitofrontal", "middletemporal",
           "parahippocampal", "paracentral", "parsopercularis", "parsorbitalis", "parstriangularis",
           "pericalcarine", "postcentral", "posteriorcingulate", "precentral", "precuneus",
           "rostralanteriorcingulate", "rostralmiddlefrontal", "superiorfrontal", "superiorparietal",
           "superiortemporal", "supramarginal", "frontalpole", "temporalpole", "transversetemporal",
           "insula"]
THICK = [f"{h}_{r}_thickness" for h in ("lh", "rh") for r in REGIONS]
CORTVOL = [f"{h}_{r}_volume" for h in ("lh", "rh") for r in REGIONS]
ICV = "EstimatedTotalIntraCranialVol"
CLINICAL = ["age", "sex", "education", "dx_dementia", "mmse", "mean_fd"]
T1_COLS = [f"t1_{c}" for c in THICK + CORTVOL + SUBCORT] + ["t1_icv"]


def find_npiq(path):
    if path:
        return path if os.path.exists(path) else None
    hits = sorted(glob.glob(f"{VAULT}/ADNIMERGE2/data/**/NPIQ*.csv", recursive=True))
    return hits[-1] if hits else None


def step(log, name, df):
    log.append((name, len(df), int((df["diagnosis"] == "MCI").sum()), int((df["diagnosis"] == "Dementia").sum())))
    return df


def closest(cands, sid_col, date_col, ref):
    """Per subject, the candidate row with the smallest |date - rs-fMRI date| <= WINDOW (earlier on ties)."""
    m = cands.merge(ref, on=sid_col)
    m["days"] = (pd.to_datetime(m[date_col]) - m["rs_date"]).dt.days
    m = m[m["days"].abs() <= WINDOW].copy()
    m["absd"] = m["days"].abs()
    return m.sort_values([sid_col, "absd", "days"]).drop_duplicates(sid_col)


def npiq_scores(q):
    total = np.zeros(len(q))
    valid = np.ones(len(q), bool)
    for d in DOMAINS:
        scr = pd.to_numeric(q[f"NPI{d}"], errors="coerce")
        sev = pd.to_numeric(q[f"NPI{d}SEV"], errors="coerce")
        v = np.where(scr == 0, 0.0, np.where((scr == 1) & sev.isin([1, 2, 3]), sev, np.nan))
        valid &= ~np.isnan(v)
        total += np.nan_to_num(v)
    return np.where(valid, total, np.nan)


def base_cohort(log, notes):
    """Pre-target cohort: every rule above except the target step (shared with build_clinical_targets.py)."""
    man = pd.read_csv(MANIFEST)
    df = step(log, "manifest rows", man)
    df = step(log, "paired T1 + rs-fMRI", df[df["paired"].astype(str) == "True"])
    combat = [pd.read_csv(f"{RS}/data/features_manifest_combat_fold{k}.csv") for k in range(5)]
    ok = set.intersection(*[set(c.loc[~c["excluded_qc"].fillna(False).astype(bool), "subject_id"]) for c in combat])
    df = step(log, "in all 5 ComBat fold manifests, not excluded_qc", df[df["subject_id"].isin(ok)])
    v2 = pd.read_csv(f"{RS}/data/features_manifest_v2.csv")
    df = step(log, "in unharmonized features_manifest_v2", df[df["subject_id"].isin(set(v2["subject_id"]))])
    df = step(log, "diagnosis MCI or Dementia", df[df["diagnosis"].isin(["MCI", "Dementia"])].copy())

    demo = pd.read_csv(f"{RS}/data/demographics_covariates.csv")[["subject_id", "age", "sex", "education"]]
    df = df.merge(demo, on="subject_id", how="left")
    df = step(log, "age/sex/education present", df.dropna(subset=["age", "sex", "education"]))
    df = step(log, f"MMSE within +-{WINDOW} days", df[df["mmse_days_from_scan"].abs() <= WINDOW].copy())
    df["mmse"] = df["mmse_mmscore"]
    df["dx_dementia"] = (df["diagnosis"] == "Dementia").astype(int)
    fd0 = combat[0].set_index("subject_id")["mean_fd"]
    df["mean_fd"] = df["subject_id"].map(fd0)
    fd_v2 = v2.set_index("subject_id")["mean_fd"].reindex(df["subject_id"]).to_numpy()
    notes.append(f"mean_fd ComBat-fold0 manifest vs v2 manifest: max |diff| = "
                 f"{np.nanmax(np.abs(df['mean_fd'].to_numpy() - fd_v2)):.3g}")
    df["rs_date"] = pd.to_datetime(df["rsfmri_scan_date"])

    # T1: FreeSurfer
    fs = pd.read_csv(FS, usecols=["PTID", "PHC_LONIUID", "PHC_SCANDATE", ICV] + THICK + CORTVOL + SUBCORT)
    fs = fs.rename(columns={"PTID": "subject_id"})
    fs["img"] = fs["PHC_LONIUID"].astype(str).str.replace(r"\.0$", "", regex=True)
    fs["img"] = np.where(fs["img"].str.startswith("I"), fs["img"], "I" + fs["img"])
    by_img = fs.merge(df[["subject_id", "t1_image_id", "rs_date"]], left_on=["subject_id", "img"],
                      right_on=["subject_id", "t1_image_id"])
    by_img["days"] = (pd.to_datetime(by_img["PHC_SCANDATE"]) - by_img["rs_date"]).dt.days
    by_img = by_img.drop_duplicates("subject_id").assign(fs_match="image_id")
    rest = df[~df["subject_id"].isin(by_img["subject_id"])][["subject_id", "rs_date"]]
    by_date = closest(fs, "subject_id", "PHC_SCANDATE", rest).assign(fs_match="date")
    fsm = pd.concat([by_img, by_date], ignore_index=True)
    feat = pd.DataFrame({"subject_id": fsm["subject_id"], "fs_days": fsm["days"], "fs_match": fsm["fs_match"]})
    for c in THICK:
        feat[f"t1_{c}"] = fsm[c].to_numpy()
    for c in CORTVOL + SUBCORT:
        feat[f"t1_{c}"] = (fsm[c] / fsm[ICV]).to_numpy()
    feat["t1_icv"] = fsm[ICV].to_numpy()
    df = df.merge(feat, on="subject_id", how="inner")
    df = step(log, f"FreeSurfer row matched (image id, else date +-{WINDOW} d)", df)
    df = step(log, "all T1 features non-missing", df.dropna(subset=T1_COLS))
    notes.append(f"FreeSurfer match: {dict(df['fs_match'].value_counts())}; "
                 f"|scan-date offset| median {df['fs_days'].abs().median():.0f} d, max {df['fs_days'].abs().max():.0f} d")

    df["site"] = df["subject_id"].str.extract(r"^(\d+)_S_", expand=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npiq", default=None, help="NPIQ csv (default: newest ADNIMERGE2/data/**/NPIQ*.csv)")
    ap.add_argument("--out", default=f"{RS}/data/npiq_cohort_adni.csv")
    ap.add_argument("--audit-dir", default=f"{RS}/study_npiq")
    a = ap.parse_args()
    os.makedirs(a.audit_dir, exist_ok=True)
    log, notes = [], []

    df = base_cohort(log, notes)
    npiq_path = find_npiq(a.npiq)
    target_dist = None
    if npiq_path is None:
        notes.append("NPIQ table not found: target step skipped, no cohort csv written (pre-target audit only)")
        out_md = os.path.join(a.audit_dir, "COHORT_AUDIT_pre_npiq.md")
    else:
        q = pd.read_csv(npiq_path, low_memory=False)
        notes.append(f"NPIQ table: {npiq_path} ({len(q)} rows)")
        date_col = next(c for c in ("NPDATE", "VISDATE", "EXAMDATE", "USERDATE") if c in q.columns)
        if "NPDATE" in q.columns and "VISDATE" in q.columns:
            q["qdate"] = q["NPDATE"].fillna(q["VISDATE"])
            date_col = "qdate"
        notes.append(f"NPI-Q date column: {date_col}")
        q = q.rename(columns={"PTID": "subject_id"})
        q["npiq_sev_total"] = npiq_scores(q)
        if "NPISCORE" in q.columns:
            rec = pd.to_numeric(q["NPISCORE"], errors="coerce")
            both = q["npiq_sev_total"].notna() & rec.notna()
            notes.append(f"derived total vs recorded NPISCORE: {int(both.sum())} rows with both, "
                         f"{int((q.loc[both, 'npiq_sev_total'] != rec[both]).sum())} disagree")
        q = q.dropna(subset=[date_col])
        anyq = closest(q[["subject_id", date_col, "npiq_sev_total"]], "subject_id", date_col,
                       df[["subject_id", "rs_date"]])
        df = df.merge(anyq[["subject_id", "npiq_sev_total", "days"]].rename(columns={"days": "npiq_days"}),
                      on="subject_id", how="inner")
        df = step(log, f"NPI-Q assessment within +-{WINDOW} days", df)
        df = step(log, "NPI-Q total valid (all 12 domains)", df.dropna(subset=["npiq_sev_total"]))
        cols = ["subject_id", "site", "diagnosis", "npiq_sev_total", "npiq_days", "fs_days", "fs_match",
                *CLINICAL, *T1_COLS]
        df[cols].to_csv(a.out, index=False)
        notes.append(f"cohort written: {a.out}")
        target_dist = df["npiq_sev_total"]
        out_md = os.path.join(a.audit_dir, "COHORT_AUDIT.md")

    with open(os.path.join(a.audit_dir, "feature_blocks.json"), "w") as f:
        json.dump({"clinical": CLINICAL, "t1": T1_COLS}, f, indent=1)

    L = ["# ADNI NPI-Q cohort audit", "", f"Script: `mm-neuro/tools/build_npiq_cohort.py`; SLURM job "
         f"{os.environ.get('SLURM_JOB_ID', 'n/a')}.", "", "## Filter steps", "",
         "| step | n | MCI | Dementia |", "|---|---|---|---|"]
    L += [f"| {s} | {n} | {m} | {d} |" for s, n, m, d in log]
    L += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    L += ["", f"## Blocks", "", f"- clinical: {len(CLINICAL)} columns ({', '.join(CLINICAL)})",
          f"- T1: {len(T1_COLS)} columns (68 thickness, 68 cortical + 18 subcortical/ventricle volumes / eTIV, eTIV)"]
    sites = df["site"].value_counts()
    L += ["", "## Sites (final set)", "", f"- {len(sites)} sites; sites with n>=15: {int((sites >= 15).sum())} "
          f"(covering {int(sites[sites >= 15].sum())} subjects)",
          "- per-site n (site: n MCI/Dementia): " + ", ".join(
              f"{s}: {int(n)} ({int(((df.site == s) & (df.diagnosis == 'MCI')).sum())}/"
              f"{int(((df.site == s) & (df.diagnosis == 'Dementia')).sum())})" for s, n in sites.items())]
    L += ["", "## Intervals (days, signed = assessment minus rs-fMRI)", "",
          f"- MMSE: median |d| {df['mmse_days_from_scan'].abs().median():.0f}, max {df['mmse_days_from_scan'].abs().max():.0f}",
          f"- FreeSurfer: median |d| {df['fs_days'].abs().median():.0f}, max {df['fs_days'].abs().max():.0f}"]
    if target_dist is not None:
        L += [f"- NPI-Q: median |d| {df['npiq_days'].abs().median():.0f}, max {df['npiq_days'].abs().max():.0f}",
              "", "## NPI-Q total severity (final set)", "",
              f"- n={len(target_dist)}, mean {target_dist.mean():.2f}, SD {target_dist.std(ddof=0):.2f}, "
              f"median {target_dist.median():.0f}, max {target_dist.max():.0f}",
              f"- score 0: {(target_dist == 0).mean() * 100:.1f}%",
              "- by diagnosis: " + "; ".join(
                  f"{g}: n={len(s)}, mean {s.mean():.2f}, 0s {(s == 0).mean() * 100:.0f}%"
                  for g, s in df.groupby("diagnosis")["npiq_sev_total"]),
              "- histogram (score: n): " + ", ".join(
                  f"{int(k)}: {int(v)}" for k, v in target_dist.value_counts().sort_index().items())]
    with open(out_md, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
