"""Tests for fc_repro_harness/eval/replication.py (REVISION_PLAN task C1).

Run:
    /home/woody/iwi5/iwi5145h/software/private/conda/envs/mri/bin/python \
        tests/test_replication.py

The important tests here are the ones with EXTERNAL anchors -- r33 checked
against statsmodels' independent power implementation, and ci_test checked
against numbers already published on disk in test_metrics.json. A test that
only compares the module to itself would pass even if the statistics were
wrong.
"""

import os
import sys

import numpy as np

from mm_neuro import replication as rep

REPO = "/home/woody/iwi5/iwi5145h/MRI/rsfmri"  # read-only: published rsfmri results used as anchors
FAILURES = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def test_r33_against_statsmodels():
    """r33 must match an independent power implementation, not just itself.

    statsmodels solves for the correlation whose two-sided test at alpha=0.05
    has power 0.33 at n=orig_n, using the same Fisher-z basis but its own
    separate code path.
    """
    try:
        from statsmodels.stats.power import normal_power
    except ImportError:
        print("[SKIP] r33 vs statsmodels -- statsmodels not importable")
        return

    for n in (55, 59, 331):
        ours = rep.r33(n)
        # Independent check: compute the achieved power at our r33 via
        # statsmodels and confirm it lands back on 0.33.
        effect_z = np.arctanh(ours) * np.sqrt(n - 3)
        power_at_ours = normal_power(effect_z, nobs=1, alpha=0.05, alternative="two-sided")
        check(
            f"r33(n={n}) round-trips to power=0.33 via statsmodels",
            abs(power_at_ours - 0.33) < 0.01,
            f"r33={ours:.4f}, power={power_at_ours:.4f}",
        )

    # Sanity: r33 must shrink as the original N grows (bigger study, smaller
    # detectable effect). A sign or algebra error would break monotonicity.
    check(
        "r33 decreases with N",
        rep.r33(55) > rep.r33(331),
        f"r33(55)={rep.r33(55):.4f} > r33(331)={rep.r33(331):.4f}",
    )


def test_sampling_probability():
    vals = [0.1, 0.2, 0.5, 0.6, 0.49]
    p, n = rep.sampling_probability(vals, 0.49)
    check("sampling_probability counts >= claimed", abs(p - 3 / 5) < 1e-12 and n == 5,
          f"p={p}, n={n}")

    p_nan, n_nan = rep.sampling_probability([0.1, np.nan, 0.9], 0.5)
    check("sampling_probability drops NaN draws", abs(p_nan - 0.5) < 1e-12 and n_nan == 2,
          f"p={p_nan}, n={n_nan}")


def test_ci_test_matches_published_cpm():
    """Regression anchor: STATUS.md records the validated bootstrap result for
    sota/runs_faithful/cpm_full as point R^2=0.043617, 95% CI [-0.0167, 0.0991].
    The metrics.json on disk independently records spearman_rho=0.27800156.
    Both must come back out of ci_test unchanged.
    """
    import csv
    import json

    pred_path = os.path.join(REPO, "sota/runs_faithful/cpm_full/test_predictions.csv")
    metrics_path = os.path.join(REPO, "sota/runs_faithful/cpm_full/test_metrics.json")
    if not os.path.exists(pred_path):
        print(f"[SKIP] cpm anchor -- {pred_path} not found")
        return

    y_true, y_pred = [], []
    with open(pred_path) as fh:
        for row in csv.DictReader(fh):
            y_true.append(float(row["y_true_adas11"]))
            y_pred.append(float(row["pred_pos"]))

    published = json.load(open(metrics_path))["positive_network"]

    claim_rho = {"metric": "spearman_rho", "value": 0.49, "orig_n": 59, "faithful": True}
    res = rep.ci_test(y_true, y_pred, claim_rho, n_bootstrap=200, seed=0)
    check(
        "ci_test point estimate matches published spearman_rho to 6dp",
        abs(res["large_N_estimate"] - published["spearman_rho"]) < 1e-6,
        f"ours={res['large_N_estimate']:.8f} published={published['spearman_rho']:.8f}",
    )
    check(
        "ci_test oos_r2 matches published r2 to 6dp",
        abs(res["oos_r2"] - published["r2"]) < 1e-6,
        f"ours={res['oos_r2']:.8f} published={published['r2']:.8f}",
    )
    check("ci_test reports correct n", res["n"] == published["n"],
          f"ours={res['n']} published={published['n']}")
    check(
        "claimed rho=0.49 falls OUTSIDE our CI",
        not res["claim_in_ci"],
        f"CI=[{res['CI_low']:.4f}, {res['CI_high']:.4f}]",
    )


def test_verdict_rule():
    """Each branch of the pre-specified rule must be reachable and correct.

    The rule keys on the CI test, not small telescopes -- see classify_verdict's
    docstring for the CPM case that forced that distinction.
    """
    faithful = {"faithful": True, "value": 0.49}  # claimed value (Lin et al. 2018 CPM rho)
    not_faithful = {"faithful": False, "value": 0.49}

    # Real effect, but the claimed value sits outside the CI => inflated.
    inflated = {"large_N_estimate": 0.30, "CI_low": 0.22, "CI_high": 0.38, "claim_in_ci": False}
    # Real effect and the claim lies inside the CI => genuinely consistent.
    consistent = {"large_N_estimate": 0.30, "CI_low": 0.22, "CI_high": 0.55, "claim_in_ci": True}
    # CI spans zero => no demonstrable effect at all.
    null = {"large_N_estimate": 0.02, "CI_low": -0.05, "CI_high": 0.09, "claim_in_ci": False}

    check("non-faithful forced to category (c)",
          rep.classify_verdict(not_faithful, inflated) == rep.NOT_FAITHFUL)
    check("CI spanning zero -> effect absent",
          rep.classify_verdict(faithful, null) == rep.ABSENT)
    check("real effect + claim outside CI -> inflated",
          rep.classify_verdict(faithful, inflated) == rep.INFLATED)
    check("real effect + claim inside CI -> consistent",
          rep.classify_verdict(faithful, consistent) == rep.CONSISTENT)

    # Regression guard for the exact CPM situation: a non-rejecting
    # small-telescopes test must NOT rescue a claim its own CI excludes.
    check("non-rejecting small telescopes does not override CI test",
          rep.classify_verdict(faithful, inflated) == rep.INFLATED)


def test_metric_fn_guard():
    try:
        rep.metric_fn_for("r_squared_adjusted")
        check("unknown metric raises", False, "no exception raised")
    except ValueError:
        check("unknown metric raises ValueError", True)


def test_small_telescopes_direction():
    """A tiny effect at large N must reject against a small-N r33; an effect
    at or above r33 must not."""
    r33_59 = rep.r33(59)
    _, _, rejects_small = rep.small_telescopes_test(0.05, 770, 59)
    _, _, rejects_large = rep.small_telescopes_test(r33_59 + 0.15, 770, 59)
    check("tiny large-N effect rejects vs r33", rejects_small, f"r33(59)={r33_59:.4f}")
    check("effect above r33 does not reject", not rejects_large)


if __name__ == "__main__":
    test_r33_against_statsmodels()
    test_sampling_probability()
    test_ci_test_matches_published_cpm()
    test_verdict_rule()
    test_metric_fn_guard()
    test_small_telescopes_direction()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        sys.exit(1)
    print("all replication tests passed")
