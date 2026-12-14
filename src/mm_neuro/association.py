"""Feature-score dependence with permutation inference (`mm-neuro associate <config>`).

For every level x block x target, on the subjects of the level that have every covariate, the target
and every feature of the block:
  - each feature and the score are residualised on the design (intercept + covariates + factor
    dummies, drop-first). Spearman ranks both first. Every measure is computed on these residuals,
    so at an adjusted level it is the covariate-residual (partial) version of the measure.
  - measures:
      pearson, spearman   correlation of the residuals (point-biserial when the score is 0/1)
      kendall             tau-b of the residuals
      dcor                distance correlation (V-statistic; reported as dCor, not dCor^2)
      hsic                normalised HSIC (centred kernel alignment), Gaussian kernels with the
                          median pairwise distance as bandwidth
      xi                  Chatterjee's xi of the score on the feature (ties in the feature broken
                          at random, the general formula for ties in the score)
      mi                  KSG mutual information (k=3, max-norm, nats) of the normal scores of the
                          residual ranks (ties broken at random)
  - p: Freedman-Lane permutation with one permutation order (numpy RandomState(seed).permutation per
    draw) shared by every feature and measure: the score residuals are permuted, re-residualised on
    the design and the measure recomputed. Two-sided for pearson/spearman/kendall, upper tail for the
    others. mi: the score's normal scores are permuted without the refit, so the null is the same for
    every feature and one null of n_permutations draws serves the whole block.
  - q: Benjamini-Hochberg within level x block x family x measure (over features and targets).
  - optional percentile bootstrap CI: subjects' (feature, score) residual pairs are resampled; the
    design is not refitted. Not offered for xi, where the bootstrap is inconsistent.
  - optional ordinal logistic regression (statsmodels OrderedModel) for listed targets: the raw
    score on the design + the z-scored feature; reported as the feature's log odds ratio per SD with
    an asymptotic likelihood-ratio p (no permutation). For the same targets, the polyserial correlation of the
    feature's residual with the raw score (Olsson 1982 two-step estimate, r * sd(y) / sum_j phi(tau_j) * gap_j),
    as an effect size only: its test would be the Pearson test of the same pair, so p is left empty.
Subjects missing anything are dropped per level x block x target. Features constant after
residualisation get NaN.

Config:
  table: csv with subject_id, covariates and subset columns
  targets_table: csv with subject_id and the scores (optional; columns already in table are dropped)
  targets: {family: [score columns]}
  blocks: {name: {table: csv, columns: [...] | prefixes: [...], exclude: [...],
                  covariates: [...], factors: [...]}}     # block covariates are added to the level's
  levels: {name: {covariates: [...], factors: [...], subset: {column: [values]},
                  target_covariates: {target: [...]}}}     # extra covariates per target; a level with
                                                           # target_covariates runs only the targets listed
  measures: [pearson, spearman, kendall, dcor, hsic, xi, mi]
  n_permutations: 5000, seed: 0, batch: 50, min_n: 30
  bootstrap: {n: 1000, measures: [pearson, spearman], seed: 1}     (optional)
  ordinal: {targets: [...]}                                          (optional)
  output_dir
Writes association.csv: level, block, family, target, feature, n, measure, value, p, q, ci_lo, ci_hi.
With --task k --ntasks N only every N-th level x block x target (from k) is run and written to
output_dir/parts/part_k.csv; --merge then joins the parts and adds q.
"""

import glob
import os
import time

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from scipy.spatial import cKDTree
from scipy.special import digamma

from mm_neuro.agreement import bh_q

SIGNED = {"pearson", "spearman", "kendall"}
GRAM = {"pearson": "lin", "spearman": "lin", "kendall": "sign", "dcor": "dist", "hsic": "rbf"}
MEASURES = list(GRAM) + ["xi", "mi"]


def _rows(V, kind):
    """One row per column of V (n x m) such that row_a . row_b / (|row_a| |row_b|) is the measure:
    lin   centred vector                                    -> Pearson r
    sign  sign(v_i - v_j), i < j                            -> Kendall tau-b
    dist  double-centred |v_i - v_j|, upper triangle with
          the off-diagonal weighted sqrt(2)                 -> dCor^2
    rbf   double-centred Gaussian kernel, same layout       -> centred kernel alignment"""
    n, m = V.shape
    if kind == "lin":
        return (V - V.mean(axis=0)).T
    i, j = np.triu_indices(n, 1 if kind == "sign" else 0)
    off = i != j
    sw = np.where(off, np.sqrt(2.0), 1.0)
    out = np.empty((m, len(i)), np.float32)
    for k in range(0, m, 16):
        v = V[:, k:k + 16].T
        if kind == "sign":
            out[k:k + 16] = np.sign(v[:, i] - v[:, j])
            continue
        D = np.abs(v[:, :, None] - v[:, None, :])
        if kind == "rbf":
            sig = np.median(D[:, i[off], j[off]], axis=1)
            sig = np.where(sig > 0, sig, D.mean(axis=(1, 2)))
            D = np.exp(-D ** 2 / (2 * sig[:, None, None] ** 2))
        D = D - D.mean(axis=1, keepdims=True) - D.mean(axis=2, keepdims=True) + D.mean(axis=(1, 2), keepdims=True)
        out[k:k + 16] = D[:, i, j] * sw
    return out


def _norm(R):
    return np.sqrt((R.astype(np.float64) ** 2).sum(axis=1))


def _cos(Rx, nx, Ry):
    """(F, P) cosine between feature rows Rx (norms nx) and score rows Ry."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (Rx @ Ry.T.astype(Rx.dtype)) / (nx[:, None] * _norm(Ry)[None, :])


def _xi(order, Y):
    """Chatterjee's xi of each column of Y (n x P) on each feature; order[f] sorts feature f."""
    n = len(Y)
    r = stats.rankdata(Y, method="max", axis=0)          # #{j: y_j <= y_i}
    l = n + 1 - stats.rankdata(Y, method="min", axis=0)  # #{j: y_j >= y_i}
    den = 2.0 * (l * (n - l)).sum(axis=0)
    out = np.empty((len(order), Y.shape[1]))
    with np.errstate(invalid="ignore", divide="ignore"):
        for p in range(Y.shape[1]):
            out[:, p] = 1 - n * np.abs(np.diff(r[:, p][order], axis=1)).sum(axis=1) / den[p]
    return out


def _sort_order(V, rng):
    """Per column of V, the ascending order with ties broken at random."""
    return np.stack([np.lexsort((rng.random_sample(len(V)), V[:, f])) for f in range(V.shape[1])])


def _nscore(v, rng):
    """Normal scores of the ranks of v, ties broken at random."""
    r = np.empty(len(v))
    r[np.lexsort((rng.random_sample(len(v)), v))] = np.arange(1, len(v) + 1)
    return stats.norm.ppf(r / (len(v) + 1))


def ksg_mi(x, y, k=3):
    """Kraskov-Stoegbauer-Grassberger estimator 1 of I(x; y) in nats, max-norm."""
    n = len(x)
    xy = np.column_stack([x, y])
    eps = np.nextafter(cKDTree(xy).query(xy, k=k + 1, p=np.inf)[0][:, -1], 0)
    xs, ys = np.sort(x), np.sort(y)
    nx = np.searchsorted(xs, x + eps, "right") - np.searchsorted(xs, x - eps, "left") - 1
    ny = np.searchsorted(ys, y + eps, "right") - np.searchsorted(ys, y - eps, "left") - 1
    return digamma(k) + digamma(n) - np.mean(digamma(nx + 1) + digamma(ny + 1))


def _report(m, v):
    return np.sqrt(np.clip(v, 0, None)) if m == "dcor" else v


def _ordinal(X, y, C):
    """Log odds ratio per SD of each feature and LR p, ordinal logit of y on C (+ feature)."""
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    Z = C[:, 1:]  # OrderedModel has no constant: the thresholds take its place
    Z = Z[:, Z.std(axis=0) > 0]
    if Z.shape[1] == 0:
        _, cnt = np.unique(y, return_counts=True)
        ll0 = float((cnt * np.log(cnt / len(y))).sum())
    else:
        ll0 = OrderedModel(y, Z, distr="logit").fit(method="bfgs", disp=False, maxiter=2000).llf
    coef, p = np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan)
    for f in range(X.shape[1]):
        x = (X[:, f] - X[:, f].mean()) / X[:, f].std()
        r = OrderedModel(y, np.column_stack([Z, x]), distr="logit").fit(method="bfgs", disp=False, maxiter=2000)
        coef[f] = r.params[Z.shape[1]]
        p[f] = stats.chi2.sf(2 * (r.llf - ll0), 1)
    return coef, p


def polyserial(R, y):
    """Olsson's two-step polyserial correlation of each column of R with the ordinal y (codes = its values)."""
    vals, cnt = np.unique(y, return_counts=True)
    if len(vals) < 2:
        return np.full(R.shape[1], np.nan)
    tau = stats.norm.ppf(np.cumsum(cnt)[:-1] / len(y))
    Rc, yc = R - R.mean(axis=0), y - y.mean()
    r = (Rc * yc[:, None]).sum(axis=0) / np.sqrt((Rc ** 2).sum(axis=0) * (yc ** 2).sum())
    return r * y.std() / (stats.norm.pdf(tau) * np.diff(vals)).sum()


def associate(X, y, C, measures, n_perm=5000, seed=0, batch=50, n_boot=0, boot_measures=(), boot_seed=1,
              ordinal=False):
    """Dependence of y on each column of X given design C (with intercept column).
    Returns {measure: {"value", "p", "ci_lo", "ci_hi"}} with one entry per column of X."""
    X, y, C = np.asarray(X, float), np.asarray(y, float), np.asarray(C, float)
    n, F = X.shape
    bad = [m for m in measures if m not in MEASURES]
    if bad or "xi" in boot_measures:
        raise ValueError(f"unknown measure {bad}" if bad else "no bootstrap for xi (inconsistent)")
    H = C @ np.linalg.pinv(C)
    res = {"raw": (X - H @ X, y - H @ y)}
    if "spearman" in measures:
        Xr, yr = stats.rankdata(X, axis=0), stats.rankdata(y)
        res["rank"] = (Xr - H @ Xr, yr - H @ yr)
    keep = res["raw"][0].std(axis=0) > 1e-10 * (1 + X.std(axis=0))
    rng = np.random.RandomState(seed)
    perms = np.array([rng.permutation(n) for _ in range(n_perm)])
    boots = np.random.RandomState(boot_seed).randint(0, n, size=(n_boot, n))
    tie_rng = np.random.RandomState(seed + 1)
    out = {}
    for m in measures:
        rx, ry = res["rank" if m == "spearman" else "raw"]
        rx = rx[:, keep]
        if m == "mi":
            zx = np.column_stack([_nscore(rx[:, f], tie_rng) for f in range(rx.shape[1])])
            zy = _nscore(ry, tie_rng)
            obs = np.array([ksg_mi(zx[:, f], zy) for f in range(zx.shape[1])])
            z0 = stats.norm.ppf(np.arange(1, n + 1) / (n + 1))
            null = np.array([ksg_mi(z0, zy[q]) for q in perms])
            exceed = (null[None, :] >= obs[:, None]).sum(axis=1)
            vf = lambda a, b: np.array([ksg_mi(_nscore(a[:, f], tie_rng), _nscore(b, tie_rng))
                                        for f in range(a.shape[1])])
        else:
            if m == "xi":
                order = _sort_order(rx, tie_rng)
                stat = lambda Y: _xi(order, Y)
                vf = None
            else:
                Rx = _rows(rx, GRAM[m])
                nx = _norm(Rx)
                stat = lambda Y: _cos(Rx, nx, _rows(Y, GRAM[m]))
                vf = lambda a, b: _cos(_rows(a, GRAM[m]), _norm(_rows(a, GRAM[m])), _rows(b[:, None], GRAM[m]))[:, 0]
            obs = stat(ry[:, None])[:, 0]
            exceed = np.zeros(len(obs))
            for b in range(0, n_perm, batch):
                E = ry[perms[b:b + batch]].T
                s = stat(E - H @ E)
                exceed += ((np.abs(s) >= np.abs(obs)[:, None]) if m in SIGNED else (s >= obs[:, None])).sum(axis=1)
            if m in GRAM:
                del Rx
        r = {k: np.full(F, np.nan) for k in ("value", "p", "ci_lo", "ci_hi")}
        r["value"][keep] = _report(m, obs)
        r["p"][keep] = (exceed + 1) / (n_perm + 1)
        if n_boot and m in boot_measures:
            bv = np.array([_report(m, vf(rx[i], ry[i])) for i in boots])
            r["ci_lo"][keep], r["ci_hi"][keep] = np.nanpercentile(bv, [2.5, 97.5], axis=0)
        out[m] = r
    if ordinal:
        coef, p = np.full(F, np.nan), np.full(F, np.nan)
        coef[keep], p[keep] = _ordinal(X[:, keep], y, C)
        out["ordinal_logit"] = {"value": coef, "p": p, "ci_lo": np.full(F, np.nan), "ci_hi": np.full(F, np.nan)}
        ps = np.full(F, np.nan)
        ps[keep] = polyserial(res["raw"][0][:, keep], y)
        out["polyserial"] = {"value": ps, "p": np.full(F, np.nan), "ci_lo": np.full(F, np.nan),
                             "ci_hi": np.full(F, np.nan)}
    return out


def _design(s, covariates, factors):
    cols = [np.ones((len(s), 1)), s[covariates].to_numpy(float).reshape(len(s), -1)]
    for f in factors:
        cols.append(pd.get_dummies(s[f].astype(str), drop_first=True).to_numpy(float))
    return np.column_stack(cols)


def _block_columns(bt, b):
    cols = [c for c in bt.columns if c != "subject_id"]
    if b.get("columns"):
        cols = list(b["columns"])
    elif b.get("prefixes"):
        cols = [c for c in cols if c.startswith(tuple(b["prefixes"]))]
    return [c for c in cols if c not in set(b.get("exclude") or [])]


def _combos(cfg):
    return [(lv, bk, fam, t) for lv, L in cfg["levels"].items() for bk in cfg["blocks"]
            for fam, ts in cfg["targets"].items() for t in ts
            if "target_covariates" not in L or t in L["target_covariates"]]


def _load(cfg):
    df = pd.read_csv(cfg["table"], dtype={"subject_id": str})
    if cfg.get("targets_table"):
        t = pd.read_csv(cfg["targets_table"], dtype={"subject_id": str})
        df = df.merge(t.drop(columns=[c for c in t.columns if c != "subject_id" and c in df.columns]), on="subject_id")
    blocks = {}
    for name, b in cfg["blocks"].items():
        bt = pd.read_csv(b["table"], dtype={"subject_id": str})
        feats = _block_columns(bt, b)
        extra = [c for c in (b.get("covariates") or []) + (b.get("factors") or []) if c in bt.columns]
        bt = bt[["subject_id"] + feats + [c for c in extra if c not in feats]]
        bt = bt.drop(columns=[c for c in extra if c in df.columns])  # table's copy wins for covariates
        blocks[name] = (df.drop(columns=[c for c in feats if c in df.columns]).merge(bt, on="subject_id"), feats)
    return blocks


def _run_combos(cfg, combos):
    blocks = _load(cfg)
    boot = cfg.get("bootstrap") or {}
    ordinal = set((cfg.get("ordinal") or {}).get("targets") or [])
    rows = []
    for lv, bk, fam, target in combos:
        t0 = time.time()
        L, B = cfg["levels"][lv], cfg["blocks"][bk]
        d, feats = blocks[bk]
        for col, vals in (L.get("subset") or {}).items():
            d = d[d[col].isin(vals if isinstance(vals, list) else [vals])]
        covs = (list(L.get("covariates") or []) + list(B.get("covariates") or [])
                + list((L.get("target_covariates") or {}).get(target, [])))
        facs = list(L.get("factors") or []) + list(B.get("factors") or [])
        s = d.dropna(subset=covs + facs + [target] + feats)
        if len(s) < cfg.get("min_n", 30):
            print(f"skip {lv} {bk} {target}: n={len(s)}", flush=True)
            continue
        res = associate(s[feats].to_numpy(float), s[target].to_numpy(float), _design(s, covs, facs),
                        cfg.get("measures", MEASURES), cfg.get("n_permutations", 5000), cfg.get("seed", 0),
                        cfg.get("batch", 50), boot.get("n", 0), boot.get("measures", ()), boot.get("seed", 1),
                        target in ordinal)
        for m, r in res.items():
            for f, feat in enumerate(feats):
                rows.append({"level": lv, "block": bk, "family": fam, "target": target, "feature": feat,
                             "n": len(s), "measure": m, "value": r["value"][f], "p": r["p"][f],
                             "ci_lo": r["ci_lo"][f], "ci_hi": r["ci_hi"][f]})
        print(f"{lv} {bk} {target}: n={len(s)}, {len(feats)} features, {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def _add_q(res):
    res = res.reset_index(drop=True)
    res["q"] = np.nan
    for _, idx in res.groupby(["level", "block", "family", "measure"]).groups.items():
        ok = res.loc[idx, "p"].notna()
        res.loc[ok[ok].index, "q"] = bh_q(res.loc[ok[ok].index, "p"].to_numpy())
    return res[["level", "block", "family", "target", "feature", "n", "measure", "value", "p", "q", "ci_lo", "ci_hi"]]


def _write(res, out):
    res.to_csv(os.path.join(out, "association.csv"), index=False)
    sig = res[res.q < 0.05].groupby(["level", "block", "family", "measure"]).size()
    print("q < 0.05 by level x block x family x measure:", "none" if sig.empty else "\n" + sig.to_string())
    print(f"wrote {out}/association.csv ({len(res)} rows)")


def run_associate(config_path, task=None, ntasks=None, merge=False):
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)
    out = cfg["output_dir"]
    os.makedirs(os.path.join(out, "parts"), exist_ok=True)
    combos = _combos(cfg)
    if merge:
        parts = pd.concat([pd.read_csv(f, dtype={"target": str}) for f in sorted(glob.glob(f"{out}/parts/part_*.csv"))],
                          ignore_index=True)  # one index: q is written back by index label
        done = parts.groupby(["level", "block", "target"]).ngroups
        dup = parts.duplicated(["level", "block", "family", "target", "feature", "measure"]).sum()
        print(f"merge: {len(combos)} level x block x target in config, {done} in parts, {dup} duplicate rows")
        if dup:
            raise SystemExit("duplicate rows in parts: remove stale part files")
        res = _add_q(parts)
        _write(res, out)
        return res
    if task is not None:
        res = _run_combos(cfg, combos[task::ntasks])
        res.to_csv(os.path.join(out, "parts", f"part_{task}.csv"), index=False)
        print(f"wrote part {task} ({len(res)} rows)")
        return res
    res = _add_q(_run_combos(cfg, combos))
    _write(res, out)
    return res
