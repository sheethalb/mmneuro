"""Independent check of stratified_metrics.csv for the two example runs: recompute per-stratum
metrics from predictions.csv joined to the ORIGINAL tables with plain pandas/sklearn (no
mm_neuro.stratify), and confirm the run's overall numbers are unchanged by stratification."""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = "/home/woody/iwi5/iwi5145h/MRI/rsfmri"
fails = 0


def check(name, got, want, tol=1e-9):
    global fails
    ok = (np.isnan(got) and np.isnan(want)) or abs(got - want) <= tol
    fails += not ok
    print(f"{'ok  ' if ok else 'FAIL'} {name:55s} run {got:+.6f}  independent {want:+.6f}")


# ABIDE: AUC per sex and per age band, from abide_manifest.csv directly
run = os.path.join(ROOT, "work_dirs/examples/abide_dx_loso_stratified")
p = pd.read_csv(os.path.join(run, "predictions.csv")).drop(columns=["sex", "age"])
s = pd.read_csv(os.path.join(run, "stratified_metrics.csv"))
m = p.merge(pd.read_csv(f"{R}/data/abide_manifest.csv")[["subject_id", "sex", "age"]], on="subject_id")
for code, label in ((1, "male"), (2, "female")):
    g = m[m.sex == code]
    check(f"ABIDE dx AUC sex={label} (n={len(g)})", s.query("by=='sex' and stratum==@label").auc.iloc[0],
          roc_auc_score(g.y_true, g.y_pred))
g = m[(m.age > 12) & (m.age <= 18)]
check(f"ABIDE dx AUC age (12,18] (n={len(g)})", s.query("by=='age' and stratum=='adolescent'").auc.iloc[0],
      roc_auc_score(g.y_true, g.y_pred))
check("ABIDE strata n sum (sex) == predictions", s.query("by=='sex'").n.sum(), len(p), tol=0)
a6 = json.load(open(os.path.join(ROOT, "work_dirs/anchors/A6_logistic_abide_dx_loso/summary.json")))
ex = json.load(open(os.path.join(run, "summary.json")))
check("ABIDE overall AUC unchanged vs anchor A6", ex["targets"]["dx_autism"]["all"]["auc"]["mean"],
      a6["targets"]["dx_autism"]["all"]["auc"]["mean"])

# ADNI: R2 per diagnosis and per derived site, from the vault manifest directly
run = os.path.join(ROOT, "work_dirs/examples/adni_cpm_kfold_stratified")
p = pd.read_csv(os.path.join(run, "predictions.csv"))
s = pd.read_csv(os.path.join(run, "stratified_metrics.csv"))
man = pd.read_csv("/home/vault/iwi5/iwi5145h/ADNI/mri_rsfmri_multimodal/manifest.csv")[["subject_id", "diagnosis"]]
m = p.drop(columns=["diagnosis"]).merge(man, on="subject_id")
for dx in ("CN", "MCI", "Dementia"):
    g = m[(m.diagnosis == dx) & (m.target == "adas_total13")]
    check(f"ADNI CPM ADAS R2 diagnosis={dx} (n={len(g)})",
          s.query("by=='diagnosis' and target=='adas_total13' and stratum==@dx").r2.iloc[0], r2_score(g.y_true, g.y_pred))
m["site_indep"] = m.subject_id.str.split("_").str[0]
check("ADNI derived site == subject_id prefix (mismatches)", float((m.site.astype(str).str.zfill(3) != m.site_indep).sum()), 0.0, tol=0)
check("ADNI strata n sum (diagnosis) == predictions", s.query("by=='diagnosis'").n.sum(), len(p), tol=0)
a1 = json.load(open(os.path.join(ROOT, "work_dirs/anchors/A1_cpm_kfold/summary.json")))
ex = json.load(open(os.path.join(run, "summary.json")))
for t in ("mmse_mmscore", "adas_total13"):
    check(f"ADNI overall {t} R2 unchanged vs anchor A1", ex["targets"][t]["all"]["r2"]["mean"], a1["targets"][t]["all"]["r2"]["mean"])
print(s[s.by.isin(["protocol_field_strength", "sex", "age"])][["by", "target", "stratum", "n", "r2"]].to_string(index=False))
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
