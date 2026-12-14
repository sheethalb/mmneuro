"""Build the ADNI clinical-targets cohort: one table, the pre-target cohort of build_npiq_cohort.py
(identical rules, imported) plus one column per clinically determined target, and an aggregate audit.

Rules (fixed 2026-12-13, before any model on these targets was run):
  population/clinical/T1   exactly build_npiq_cohort.base_cohort (MCI/Dementia, MMSE +-30 d, FreeSurfer match)
  every target             the assessment closest to the rs-fMRI date within +-30 days (ties: earlier one);
                           missing if none; each model set uses the rows where its target is present
  npi_sev_total   full NPI (NPI_04Nov2026), 12 domains: screen 0 -> 0, screen 1 + severity 1..3 -> severity,
                  else missing; sum only if all 12 valid (same coding as the NPI-Q table; frequency and
                  caregiver distress never read). Not the NPI-Q: named "NPI severity total".
  phc_exf/mem/lan/vsp   ADSP PHC harmonized cognitive composites (ADSP_PHC_COGN_04Nov2026), EXAMDATE;
                  all scores kept, PreciseFilter (SE <= 0.6) failures counted in the audit only
  cdr_sb, adas13  manifest columns (cdr_cdrsb, adas_total13) with their own days-from-scan <= 30
  faq_total       FAQ_04Nov2026 FAQTOTAL (0..30), VISDATE
Writes rsfmri/data/clinical_targets_cohort_adni.csv (subject-level, stays on disk) and
rsfmri/study_npiq/TARGETS_AUDIT.md (aggregates only).
"""

import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_npiq_cohort import (CLINICAL, MANIFEST, RS, T1_COLS, VAULT, WINDOW, base_cohort, closest,  # noqa: E402
                               npiq_scores, step)

D4 = f"{VAULT}/ADNIMERGE2/data/download_04Nov2026"
TARGETS = {"npi_sev_total": "NPI severity total (full NPI, 0-36)",
           "phc_exf": "ADSP PHC executive function", "phc_mem": "ADSP PHC memory",
           "phc_lan": "ADSP PHC language", "phc_vsp": "ADSP PHC visuospatial",
           "cdr_sb": "CDR sum of boxes", "faq_total": "FAQ total", "adas13": "ADAS-Cog13"}


def nearest(df, tab, date_col, val, name):
    t = tab[["subject_id", date_col, val]].copy()
    t[val] = pd.to_numeric(t[val], errors="coerce")
    t = t.dropna(subset=[date_col, val])
    m = closest(t, "subject_id", date_col, df[["subject_id", "rs_date"]])
    return m[["subject_id", val, "days"]].rename(columns={val: name, "days": f"{name}_days"})


def main(out=f"{RS}/data/clinical_targets_cohort_adni.csv", audit=f"{RS}/study_npiq/TARGETS_AUDIT.md"):
    log, notes = [], []
    df = base_cohort(log, notes)
    parts = []

    n = pd.read_csv(f"{D4}/NPI_04Nov2026.csv", low_memory=False).rename(columns={"PTID": "subject_id"})
    for d in "ABCDEFGHIJKL":
        sev = [c for c in n.columns if re.fullmatch(rf"NPI{d}\d+B", c)]
        assert len(sev) == 1, (d, sev)
        n[f"NPI{d}SEV"] = n[sev[0]]
        notes.append(f"NPI domain {d}: severity column {sev[0]}")
    n["npi_sev_total"] = npiq_scores(n)
    parts.append(nearest(df, n, "EXAMDATE", "npi_sev_total", "npi_sev_total"))

    pc = pd.read_csv(f"{D4}/ADSP_PHC_COGN_04Nov2026.csv").rename(columns={"PTID": "subject_id"})
    for k in ("EXF", "MEM", "LAN", "VSP"):
        part = nearest(df, pc, "EXAMDATE", f"PHC_{k}", f"phc_{k.lower()}")
        # PreciseFilter of the matched row (audit only)
        chk = closest(pc.dropna(subset=[f"PHC_{k}"])[["subject_id", "EXAMDATE", f"PHC_{k}_PreciseFilter"]],
                      "subject_id", "EXAMDATE", df[["subject_id", "rs_date"]])
        notes.append(f"phc_{k.lower()}: matched rows failing PreciseFilter (SE > 0.6): "
                     f"{int((chk[f'PHC_{k}_PreciseFilter'] == 0).sum())}/{len(chk)} (kept)")
        parts.append(part)

    faq = pd.read_csv(f"{D4}/FAQ_04Nov2026.csv").rename(columns={"PTID": "subject_id"})
    faq["FAQTOTAL"] = pd.to_numeric(faq["FAQTOTAL"], errors="coerce").where(lambda s: s.between(0, 30))
    parts.append(nearest(df, faq, "VISDATE", "FAQTOTAL", "faq_total"))

    man = pd.read_csv(MANIFEST).set_index("subject_id")
    for name, val, days in (("cdr_sb", "cdr_cdrsb", "cdr_days_from_scan"),
                            ("adas13", "adas_total13", "adas_days_from_scan")):
        s = man.loc[df["subject_id"]]
        ok = s[days].abs() <= WINDOW
        parts.append(pd.DataFrame({"subject_id": df["subject_id"].to_numpy(),
                                   name: np.where(ok, s[val], np.nan), f"{name}_days": np.where(ok, s[days], np.nan)}))

    for p in parts:
        df = df.merge(p, on="subject_id", how="left")
    cols = ["subject_id", "site", "diagnosis", *TARGETS, *[f"{t}_days" for t in TARGETS], *CLINICAL, *T1_COLS]
    df[cols].to_csv(out, index=False)

    L = ["# ADNI clinical-targets cohort audit", "",
         f"Script: `mm-neuro/tools/build_clinical_targets.py`; SLURM job {os.environ.get('SLURM_JOB_ID', 'n/a')}.",
         f"Cohort table: `{out}` ({len(df)} subjects; each target uses the rows where it is present).", "",
         "## Pre-target filter steps (shared with the NPI-Q builder)", "",
         "| step | n | MCI | Dementia |", "|---|---|---|---|"]
    L += [f"| {s} | {k} | {m} | {d} |" for s, k, m, d in log]
    L += ["", "## Targets (within +-30 days of the rs-fMRI scan)", "",
          "| target | n | MCI | Dementia | mean | SD | % at minimum | median abs days | max abs days | Spearman with MMSE |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for t, label in TARGETS.items():
        s = df[t].dropna()
        dd = df.loc[s.index, "diagnosis"]
        L.append(f"| {label} (`{t}`) | {len(s)} | {int((dd == 'MCI').sum())} | {int((dd == 'Dementia').sum())} | "
                 f"{s.mean():.2f} | {s.std():.2f} | {100 * (s == s.min()).mean():.0f}% | "
                 f"{df.loc[s.index, f'{t}_days'].abs().median():.0f} | {df.loc[s.index, f'{t}_days'].abs().max():.0f} | "
                 f"{s.corr(df.loc[s.index, 'mmse'], method='spearman'):.2f} |")
    L += ["", "## Notes", ""] + [f"- {x}" for x in notes]
    with open(audit, "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:])
