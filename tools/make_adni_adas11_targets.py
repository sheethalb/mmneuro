"""Write data/targets/adni_adas11.csv: ADAS-11 (ADAS.csv TOTSCORE) matched to each subject's
ADAS-Cog13 visit in the ADNI manifest. Reproduces rsfmri sota/train_cpm_faithful.py::load_data's
target merge exactly (same filters, same merge keys)."""
import os

import pandas as pd

MANIFEST = "/home/vault/iwi5/iwi5145h/ADNI/mri_rsfmri_multimodal/manifest.csv"
ADAS = "/home/vault/iwi5/iwi5145h/ADNI/ADNIMERGE2/data/ADAS.csv"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/targets/adni_adas11.csv")

man = pd.read_csv(MANIFEST).dropna(subset=["adas_total13", "adas_visit_date"]).copy()
man["adas_visit_date"] = pd.to_datetime(man["adas_visit_date"])
adas = pd.read_csv(ADAS)
adas["VISDATE"] = pd.to_datetime(adas["VISDATE"])
man = man.merge(adas[["PTID", "VISDATE", "TOTSCORE"]], left_on=["subject_id", "adas_visit_date"],
                right_on=["PTID", "VISDATE"], how="left")
man = man.rename(columns={"TOTSCORE": "adas11"}).dropna(subset=["adas11"])
os.makedirs(os.path.dirname(OUT), exist_ok=True)
man[["subject_id", "adas11", "diagnosis"]].to_csv(OUT, index=False)
print(f"wrote {OUT}: {len(man)} rows, {man['subject_id'].nunique()} unique subjects")
