"""Pre-specified replication criteria for literature claims (REVISION_PLAN task C1).

The point of this module is that the decision rule is fixed BEFORE looking at
results, and is applied mechanically. Without that, "this claim didn't
replicate" is just an eyeballed gap between two numbers, and the size of gap
that counts as failure can drift to suit the narrative.

Three tests per claim, each answering a different question:

  1. CI test            -- does the 95% bootstrap CI of our large-N estimate
                           contain the claimed value? (Is the claim compatible
                           with our data at all?)
  2. Small telescopes   -- Simonsohn 2015. Is our large-N estimate
     (Simonsohn 2015)     significantly SMALLER than the effect the original
                           study had 33% power to detect at its own N? This is
                           the test that distinguishes "effect is smaller than
                           claimed" from "effect is absent", which a raw
                           significance test cannot do.
  3. Sampling probability -- P(observed >= claimed | N = original N), taken from
                           the per-draw distribution of power_curve. This is the
                           inflation argument's core evidence: if a sizeable
                           fraction of draws at the original N reach the claimed
                           value, sampling variance alone explains the claim.

Every test is computed in the PAPER'S OWN metric (Spearman rho / Pearson r /
R^2), never a substituted one -- see metric_fn_for. Out-of-sample R^2 is
reported alongside regardless, per C1's spec.

Verdict categories follow REVISION_PLAN W1, plus an explicit "consistent with
claim" outcome so the criteria are not rigged to only ever produce failures.
"""

import os

import numpy as np
import yaml
from scipy import stats

from mm_neuro.stats import bootstrap_ci

# Verdict categories (REVISION_PLAN W1 + an explicit success outcome).
ABSENT = "a_effect_absent"
INFLATED = "b_present_but_inflated"
NOT_FAITHFUL = "c_not_a_faithful_reproduction"
CONSISTENT = "d_consistent_with_claim"
LARGER_THAN_CLAIMED = "e_present_larger_than_claimed"
OPPOSITE_SIGN = "f_opposite_sign"
NOT_ASSESSABLE = "g_interval_not_assessable"


def _r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def _spearman(y_true, y_pred):
    return stats.spearmanr(y_true, y_pred).statistic


def _pearson(y_true, y_pred):
    return stats.pearsonr(y_true, y_pred).statistic


_METRIC_FNS = {"spearman_rho": _spearman, "pearson_r": _pearson, "r2": _r2}


def metric_fn_for(claim_metric):
    """The claim's metric decides how we score ourselves -- never the other way
    round. Comparing our R^2 against a paper's rank correlation (or vice versa)
    is the single easiest way to manufacture a non-replication."""
    if claim_metric not in _METRIC_FNS:
        raise ValueError(
            f"unknown claim metric {claim_metric!r}; expected one of {sorted(_METRIC_FNS)}"
        )
    return _METRIC_FNS[claim_metric]


def load_claim(config_path):
    """Read the `claim:` block from a method config. Fails loudly when absent:
    a missing claim must never silently default to something plausible."""
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)
    if "claim" not in cfg:
        raise KeyError(f"{config_path} has no `claim:` block (required for replication testing)")
    claim = dict(cfg["claim"])
    for required in ("metric", "value", "orig_n", "faithful"):
        if required not in claim:
            raise KeyError(f"{config_path} claim block is missing required field {required!r}")
    claim["config_path"] = config_path
    claim.setdefault("method", cfg.get("method"))
    claim.setdefault("paper", cfg.get("paper"))
    return claim


def ci_test(y_true, y_pred, claim, n_bootstrap=1000, ci=0.95, seed=0):
    """Bootstrap CI of our large-N estimate, in the claim's own metric.

    Delegates to eval/metrics.py::bootstrap_ci, which was validated 2026-08-08
    against sota/runs_faithful/cpm_full (see STATUS.md) -- do not reimplement.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    fn = metric_fn_for(claim["metric"])
    point, lo, hi, n_valid = bootstrap_ci(y_true, y_pred, metric_fn=fn, n_bootstrap=n_bootstrap,
                                          ci=ci, seed=seed, return_n_valid=True)
    assessable = bool(np.isfinite(lo) and np.isfinite(hi))
    return {
        "large_N_estimate": float(point),
        "CI_low": float(lo),
        "CI_high": float(hi),
        "assessable": assessable,
        "n_valid_resamples": n_valid,
        "claim_in_ci": bool(lo <= claim["value"] <= hi) if assessable else None,
        "n": int(len(y_true)),
        "oos_r2": float(_r2(y_true, y_pred)),
    }


def r33(orig_n, alpha=0.05, power=0.33):
    """Simonsohn (2015) 'small telescopes': the correlation the original study
    had `power` (33%) probability of detecting at its own sample size.

    Analytic, via the Fisher z-transform: for a two-sided test at `alpha`, the
    detectable effect at a given power satisfies
        z_r * sqrt(n - 3) = z_{1-alpha/2} + z_{power_quantile}
    Note the second term is NEGATIVE for power < 0.5, which is what makes r33
    a deliberately small ("small telescope") benchmark rather than a
    conventional 80%-power one.

    Cross-checked against statsmodels' independent power implementation in
    tests/test_replication.py.
    """
    if orig_n <= 3:
        raise ValueError("orig_n must exceed 3 for the Fisher z approximation")
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_power = stats.norm.ppf(power)
    z_r = (z_alpha + z_power) / np.sqrt(orig_n - 3)
    return float(np.tanh(z_r))


def small_telescopes_test(observed_r, n_obs, orig_n, alpha=0.05, power=0.33):
    """One-sided test that our large-N estimate is significantly SMALLER than
    r33 -- i.e. the effect is too small for the original study to have
    plausibly detected it, which is what "the published effect is inflated"
    means operationally.

    Returns (r33, p_value, rejects). `rejects=True` => the claim's effect size
    is significantly overstated relative to what its own N could support.
    """
    r33_val = r33(orig_n, alpha=alpha, power=power)
    # Fisher z difference, one-sided (H1: observed < r33).
    observed_r = float(np.clip(observed_r, -0.999999, 0.999999))
    z_obs = np.arctanh(observed_r)
    z_r33 = np.arctanh(r33_val)
    se = 1.0 / np.sqrt(n_obs - 3)
    z_stat = (z_obs - z_r33) / se
    p = float(stats.norm.cdf(z_stat))  # P(observed this small or smaller | true = r33)
    return r33_val, p, bool(p < alpha)


def sampling_probability(draw_values, claimed_value):
    """P(observed >= claimed | N = original N), straight from the per-draw
    distribution produced by eval/power_curve.py (its `values` list)."""
    vals = np.asarray(draw_values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return float("nan"), 0
    return float(np.mean(vals >= claimed_value)), int(len(vals))


def significantly_positive(estimate, ci_low, ci_high):
    """Our own effect is 'real' iff its bootstrap CI excludes zero. Uses the CI
    we already computed rather than a second, differently-specified test."""
    return bool(ci_low > 0) if estimate > 0 else bool(ci_high < 0)


def inference_strength(claim):
    """How much weight a verdict can actually carry -- reported alongside every
    verdict so a weak one is never read as a strong one.

    The dominant factor is whether the original claim was made on the SAME
    dataset we are testing on. Only Lin et al. 2018 (CPM) drew its cohort from
    ADNI; Meskaldji et al. used a separate MCI cohort, Duc et al. a Korean
    non-ADNI cohort, and the Ricci-curvature paper the healthy MPI-LEMON
    sample. For those, failing to reach the published number on ADNI is only
    weak evidence about the claim: cohort composition, scanner protocol and
    target instrument all differ simultaneously, and none of it is controlled.
    Falling short of a number obtained elsewhere is an expected outcome of
    cross-dataset transfer, not a demonstration that the original was wrong.
    """
    if not claim.get("same_dataset"):
        return "weak_cross_dataset"
    if claim.get("gap_reasons"):
        return "moderate_same_dataset_with_gaps"
    return "strong_same_dataset"


def classify_verdict(claim, ci_result, st_rejects=None):
    """The pre-specified rule, applied mechanically. Order matters.

    Deliberately keyed on the CI test, NOT on small telescopes -- these answer
    different questions and conflating them mislabels real cases. Worked
    example that forced this distinction (CPM/Lin 2018): our estimate
    rho=0.278 at N=770, CI [0.211, 0.342], claimed 0.49, r33(59)=0.200.
      - Claimed value is outside the CI     -> the claimed MAGNITUDE is not
                                               supported  => inflated.
      - Small telescopes does NOT reject    -> but the effect is still larger
        (p=0.99)                               than what Lin et al. had 33%
                                               power to detect, so their study
                                               was not "detecting" something
                                               too small to be real.
    Both facts are true simultaneously. The verdict records the first; the
    small-telescope columns record the second, and the two must be read
    together. Treating a non-rejecting small-telescopes test as "consistent
    with the claim" would silently endorse a value our own CI excludes.
    """
    if not claim["faithful"]:
        return NOT_FAITHFUL
    lo, hi = ci_result["CI_low"], ci_result["CI_high"]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return NOT_ASSESSABLE
    if hi < 0:
        return OPPOSITE_SIGN
    if lo <= 0:
        # The CI includes zero: no evidence of an effect. This is inconclusive, not proof that
        # the effect is absent; the label is kept for compatibility with earlier outputs.
        return ABSENT
    # the claimed value decides the direction: above the interval is inflation, below it means
    # our estimate is larger than claimed (previously both were labelled inflated)
    if claim["value"] > hi:
        return INFLATED
    if claim["value"] < lo:
        return LARGER_THAN_CLAIMED
    return CONSISTENT


def evaluate_claim(claim, y_true, y_pred, draw_values=None, n_bootstrap=1000, seed=0):
    """Run all three tests for one claim and return a flat summary row."""
    ci_result = ci_test(y_true, y_pred, claim, n_bootstrap=n_bootstrap, seed=seed)

    # The small-telescopes benchmark is defined for correlations. An R^2 claim
    # is converted via r = sqrt(R^2), which is only exact for simple linear
    # association -- flagged explicitly rather than applied silently.
    r33_approximated = claim["metric"] == "r2"
    if r33_approximated:
        est_as_r = float(np.sqrt(max(ci_result["large_N_estimate"], 0.0)))
    else:
        est_as_r = ci_result["large_N_estimate"]
    r33_val, st_p, st_rejects = small_telescopes_test(
        est_as_r, ci_result["n"], claim["orig_n"]
    )
    # Reported alongside the verdict, never folded into it -- see classify_verdict.
    # True = the effect is ALSO too small for the original N to have plausibly
    # detected it, a strictly stronger failure than magnitude inflation alone.

    p_at_orig_n, n_draws = (float("nan"), 0)
    if draw_values is not None:
        p_at_orig_n, n_draws = sampling_probability(draw_values, claim["value"])

    return {
        "method": claim.get("method"),
        "paper": claim.get("paper"),
        "claim": f"{claim['metric']}={claim['value']}",
        "claim_metric": claim["metric"],
        "claim_scope": claim.get("scope"),
        "claimed_value": claim["value"],
        "orig_N": claim["orig_n"],
        "orig_dataset": claim.get("orig_dataset"),
        "same_dataset": claim.get("same_dataset"),
        "gap_reasons": ";".join(claim.get("gap_reasons") or []),
        "inference_strength": inference_strength(claim),
        "faithful": claim["faithful"],
        "our_N": ci_result["n"],
        "large_N_estimate": ci_result["large_N_estimate"],
        "CI_low": ci_result["CI_low"],
        "CI_high": ci_result["CI_high"],
        "claim_in_ci": ci_result["claim_in_ci"],
        "oos_r2": ci_result["oos_r2"],
        "r33": r33_val,
        "r33_approximated": r33_approximated,
        "p_small_telescope": st_p,
        "small_telescope_rejects": st_rejects,
        "P_at_origN": p_at_orig_n,
        "n_draws_at_origN": n_draws,
        "verdict": classify_verdict(claim, ci_result),
    }


SUMMARY_COLUMNS = [
    "method", "paper", "claim", "claim_metric", "claim_scope", "claimed_value", "orig_N",
    "orig_dataset", "same_dataset", "gap_reasons", "inference_strength",
    "faithful", "our_N", "large_N_estimate", "CI_low", "CI_high", "claim_in_ci", "oos_r2",
    "r33", "r33_approximated", "p_small_telescope", "small_telescope_rejects",
    "P_at_origN", "n_draws_at_origN", "verdict",
]


def replication_summary(rows, out_csv):
    """Write results/replication_summary.csv with the columns C1 specifies."""
    import csv

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in SUMMARY_COLUMNS})
    return out_csv
