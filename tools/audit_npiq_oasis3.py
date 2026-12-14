"""OASIS-3 feasibility audit for locked external validation of the ADNI NPI-Q models (aggregates only).

Same rules as tools/build_npiq_cohort.py where the data allow:
  rs-fMRI   the session converted to BIDS (bids_oasis3/conversion_log.csv, status ok) with a
            Schaefer-200 time-series entry (features_manifest_oasis3_schaefer200_ts_chunks)
  NPI-Q     UDS Form B5 within +-30 days of that session; per domain screen 0 -> 0, screen 1 +
            severity 1..3 -> severity, else missing; total only if all 12 domains are valid
  diagnosis UDS Form D1 within +-30 days: DEMENTED==1 -> Dementia; any MCI* flag ==1 -> MCI
            (clinician diagnosis, not CDR 0.5); NORMCOG -> CN (excluded)
  MMSE      B4 export (MMSE column) within +-30 days
  T1        FreeSurfer row for the same MR session, else the closest within +-30 days
Wider windows (90/180 d) are shown for information only; the analysis rule stays +-30 d.
"""

import glob
import os

import numpy as np
import pandas as pd

B = "/home/vault/iwi5/iwi5145h/OASIS/oasis3/OASIS3_data_files/extracted/OASIS3_data_files/scans"
RS = "/home/woody/iwi5/iwi5145h/MRI/rsfmri"
DOM = ["DEL", "HALL", "AGIT", "DEPD", "ANX", "ELAT", "APA", "DISN", "IRR", "MOT", "NITE", "APP"]
MCI = ["MCIAMEM", "MCIAPLUS", "MCINON1", "MCINON2"]


def form(pattern):
    return pd.read_csv(glob.glob(f"{B}/{pattern}/resources/csv/files/*.csv")[0], low_memory=False)


def day(s):
    return pd.to_numeric(s.astype(str).str.extract(r"_d(\d+)$", expand=False), errors="coerce")


def nearest(left, right, win):
    """Per OASISID in `left` (column rs_day), the `right` row with the smallest |day - rs_day| <= win."""
    m = left[["OASISID", "rs_day"]].merge(right, on="OASISID")
    m["dd"] = m["day"] - m["rs_day"]
    m = m[m["dd"].abs() <= win].assign(a=lambda x: x["dd"].abs())
    return m.sort_values(["OASISID", "a", "dd"]).drop_duplicates("OASISID")


def main():
    L = ["# OASIS-3 NPI-Q feasibility audit", "",
                f"Script: `mm-neuro/tools/audit_npiq_oasis3.py`; SLURM job {os.environ.get('SLURM_JOB_ID', 'n/a')}.", ""]
    conv = pd.read_csv(f"{RS}/data/bids_oasis3/conversion_log.csv")
    conv = conv[conv["status"] == "ok"].copy()
    conv["OASISID"] = conv["participant_id"].str.replace("sub-", "", regex=False)
    conv["rs_day"] = pd.to_numeric(conv["session_day"].str.lstrip("d"), errors="coerce")
    conv["mr_session"] = conv["raw_session"]
    ts = pd.concat([pd.read_csv(f) for f in glob.glob(f"{RS}/data/features_manifest_oasis3_schaefer200_ts_chunks/*.csv")])
    ts["OASISID"] = ts["subject_id"].str.split("_").str[0]
    df = conv[conv["OASISID"].isin(set(ts["OASISID"]))].drop_duplicates("OASISID")

    d1 = form("UDSd1*")
    d1["day"] = pd.to_numeric(d1["days_to_visit"], errors="coerce")
    d1["dx"] = np.where(d1["DEMENTED"] == 1, "Dementia",
                        np.where((d1[MCI] == 1).any(axis=1), "MCI", np.where(d1["NORMCOG"] == 1, "CN", "other")))
    b5 = form("UDSb5*")
    b5["day"] = pd.to_numeric(b5["days_to_visit"], errors="coerce")
    tot, ok = np.zeros(len(b5)), np.ones(len(b5), bool)
    for d in DOM:
        scr, sev = pd.to_numeric(b5[d], errors="coerce"), pd.to_numeric(b5[f"{d}SEV"], errors="coerce")
        v = np.where(scr == 0, 0.0, np.where((scr == 1) & sev.isin([1, 2, 3]), sev, np.nan))
        ok &= ~np.isnan(v)
        tot += np.nan_to_num(v)
    b5["npiq"] = np.where(ok, tot, np.nan)
    L += [f"- B5 coding check: screen values {sorted(pd.to_numeric(b5['DEL'], errors='coerce').dropna().unique().tolist())}, "
          f"severity values {sorted(pd.to_numeric(b5['DELSEV'], errors='coerce').dropna().unique().tolist())} (DEL shown); "
          f"{ok.mean() * 100:.1f}% of B5 rows have all 12 domains valid"]
    b4 = form("UDSb4*")
    b4["day"] = pd.to_numeric(b4["days_to_visit"], errors="coerce")
    fs = form("FS-*")
    fs["OASISID"] = fs["Subject"]
    fs["day"] = day(fs["MR_session"])

    info = []
    for win in (30, 90, 180):
        x = nearest(df, d1[["OASISID", "day", "dx"]], win)
        x = x[x["dx"].isin(["MCI", "Dementia"])]
        y = nearest(df, b5.dropna(subset=["npiq"])[["OASISID", "day", "npiq"]], win)
        z = nearest(df, b4.dropna(subset=["MMSE"])[["OASISID", "day", "MMSE"]], win)
        f = nearest(df, fs[["OASISID", "day", "version"]], win)
        keep = set(x["OASISID"]) & set(y["OASISID"]) & set(z["OASISID"]) & set(f["OASISID"])
        info.append((win, len(x), len(y), len(z), len(f), len(keep),
                     int(x[x["OASISID"].isin(keep)]["dx"].eq("MCI").sum()), int(x[x["OASISID"].isin(keep)]["dx"].eq("Dementia").sum())))
        if win == 30:
            final = x[x["OASISID"].isin(keep)].merge(y[["OASISID", "npiq"]], on="OASISID").merge(
                f[["OASISID", "version"]], on="OASISID")
    L += ["", "## Coverage of rs-fMRI subjects by window (each form matched to the rs-fMRI session day)", "",
          "| window (days) | D1 MCI/Dementia | B5 valid total | MMSE (B4) | FreeSurfer | all four | MCI | Dementia |",
          "|---|---|---|---|---|---|---|---|"]
    L += [f"| ±{w}{' (rule)' if w == 30 else ' (info only)'} | {a} | {b} | {c} | {d} | {e} | {m} | {de} |"
          for w, a, b, c, d, e, m, de in info]
    L += [f"", f"- rs-fMRI subjects (converted + time series): {len(df)}"]
    if len(final):
        s = final["npiq"]
        L += [f"- ±30 d final set: n={len(final)}, NPI-Q mean {s.mean():.2f}, median {s.median():.0f}, "
              f"score 0 {(s == 0).mean() * 100:.0f}%",
              f"- FreeSurfer versions in the final set: {final['version'].value_counts().to_dict()}"]
    ign = "/home/woody/iwi5/iwi5145h/MRI/ismrm_journals/results/phase5/oasis3_subject_measures.csv"
    if os.path.exists(ign):
        ig = pd.read_csv(ign)
        col = next(c for c in ig.columns if "subject" in c.lower() or c == "OASISID")
        ids = set(ig[col].astype(str).str.split("_").str[0])
        L.append(f"- overlap of the ±30 d final set with the ignition sample ({len(ids)} subjects): "
                 f"{len(set(final['OASISID']) & ids) if len(final) else 0}")
    L += ["", "## Known incompatibilities with the ADNI models (for the go/no-go decision)", "",
          "- OASIS-3 FreeSurfer is v5.x (table above); ADNI T1 features come from the ADSP PHC FreeSurfer table "
          "(version per `ADNI_ADSP_PHC_T1_FS_MUSE_METHODS_20260521.pdf`). Regional thickness/volume differ "
          "systematically across FreeSurfer versions.",
          "- The ADNI k-fold FC is ComBat-harmonized per fold on ADNI TR batches; a locked model must use the "
          "unharmonized FC variant (as in LOSO) for an unseen cohort.",
          "- mm-neuro has no train-on-cohort-A / test-on-cohort-B protocol yet (new code).",
          "- Diagnosis: D1 clinician MCI/dementia flags, not CDR 0.5."]
    out = f"{RS}/study_npiq/OASIS3_FEASIBILITY.md"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
