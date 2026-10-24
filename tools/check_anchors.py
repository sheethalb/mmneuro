"""Compare anchor runs (work_dirs/anchors/*/summary.json) with the paper's verified numbers.
Prints computed vs expected for every value; exits non-zero if any differs at 3 decimals."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# anchor -> [(target, metric, statistic, expected)]
EXPECTED = {
    "A1_cpm_kfold": [("mmse_mmscore", "r2", "mean", 0.019), ("mmse_mmscore", "r2", "sd_pop", 0.030),
                     ("adas_total13", "r2", "mean", 0.088), ("adas_total13", "r2", "sd_pop", 0.056)],
    "A2a_plsr_accordance_kfold": [("mmse_mmscore", "r2", "mean", -0.023), ("mmse_mmscore", "r2", "sd_pop", 0.035),
                                  ("adas_total13", "r2", "mean", 0.050), ("adas_total13", "r2", "sd_pop", 0.065)],
    "A2b_svr_kfold": [("mmse_mmscore", "r2", "mean", -0.066), ("mmse_mmscore", "r2", "sd_pop", 0.074),
                      ("adas_total13", "r2", "mean", 0.030), ("adas_total13", "r2", "sd_pop", 0.052)],
    "A2c_curvature_kfold": [("mmse_mmscore", "r2", "mean", 0.000), ("mmse_mmscore", "r2", "sd_pop", 0.011),
                            ("adas_total13", "r2", "mean", 0.036), ("adas_total13", "r2", "sd_pop", 0.040)],
    "A3_cpm_faithful_loocv": [("adas11", "spearman_r", "mean", 0.278)],
    "A4_cpm_abide_loso": [("fiq", "r2", "mean", -0.226), ("fiq", "r2", "sd_sample", 0.135),
                          ("viq", "r2", "mean", -0.327), ("viq", "r2", "sd_sample", 0.252),
                          ("piq", "r2", "mean", -0.301), ("piq", "r2", "sd_sample", 0.274),
                          ("fiq", "pearson_r", "mean", 0.103)],
    "A4_svr_abide_loso": [("fiq", "r2", "mean", -0.467), ("fiq", "r2", "sd_sample", 0.431),
                          ("viq", "r2", "mean", -0.652), ("viq", "r2", "sd_sample", 0.507),
                          ("piq", "r2", "mean", -0.559), ("piq", "r2", "sd_sample", 0.444),
                          ("fiq", "pearson_r", "mean", 0.151)],
    "A5_cpm_kfold_infold_combat": [("mmse_mmscore", "r2", "mean", 0.019), ("mmse_mmscore", "r2", "sd_pop", 0.030),
                                   ("adas_total13", "r2", "mean", 0.088), ("adas_total13", "r2", "sd_pop", 0.056)],
    "A6_logistic_abide_dx_loso": [("dx_autism", "auc", "mean", 0.687), ("dx_autism", "auc", "sd_sample", 0.110)],
}

failures = 0
for anchor, checks in EXPECTED.items():
    path = os.path.join(ROOT, "work_dirs/anchors", anchor, "summary.json")
    if not os.path.exists(path):
        print(f"MISSING  {anchor}")
        failures += len(checks)
        continue
    targets = json.load(open(path))["targets"]
    for target, metric, stat, expected in checks:
        got = targets[target]["all"][metric][stat]
        ok = round(got, 3) == round(expected, 3) or abs(got - expected) < 5e-4
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'}  {anchor:27s} {target:13s} {metric:10s} {stat:9s} "
              f"computed {got:+.4f}  expected {expected:+.3f}")
print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
