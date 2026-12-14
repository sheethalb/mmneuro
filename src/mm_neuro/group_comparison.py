"""Group-difference tests on per-subject measures (`mm-neuro compare <config>`).

For each covariate model: the t of a group indicator in measure ~ covariates (+ site dummies) +
group, on z-scored measures, with a Freedman-Lane permutation p (residuals of the reduced model
permuted; one permutation order shared by all measures, numpy RandomState(seed).permutation per
draw) and Benjamini-Hochberg FDR across measures within the model. Cohen's d is unadjusted (pooled
SD). Subjects missing any covariate or measure of a model are dropped for that model.

Config:
  table: csv of per-subject covariates (and anything else); measures_table (optional): csv whose
    measure columns replace same-named columns in `table` (merge on subject_id), after
    `rename_measures: {old: new}`
  group: {column: diagnosis, positive: Dementia, negative: CN}
  measures: [...]
  models: {M1: {covariates: [...], site_column: null | site}}
  n_permutations: 5000, seed: 0
  strata (optional): {column: tr_group, values: [...], measures: [...]}  -> Cohen's d per stratum
  spearman (optional): {measures: [...], with: [...]}                    -> on all subjects
  partial_r (optional): {within: {diagnosis: [CN, MCI]}, target: PHC_CENTILOIDS, covariates: [...],
                         measures: [...]}                                -> FDR per subgroup
  size_null (optional): {nodes_dir: .../subjects, key: meta_event, labels_file: ..., covariates: [...],
                         sets: {dmn: Default, sn: SalVentAttn}, require: [meta_event_dmn, ...],
                         n_draws: 1000, seed: 4}
  output_dir
"""

import os

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from mm_neuro.agreement import bh_q


def freedman_lane(Y, X_reduced, g, n_perm, seed):
    """t of g in Y ~ X_reduced + g and two-sided Freedman-Lane p per column of Y."""
    rng = np.random.RandomState(seed)
    X = np.column_stack([X_reduced, g])
    fitted = X_reduced @ np.linalg.lstsq(X_reduced, Y, rcond=None)[0]
    resid = Y - fitted
    c = np.linalg.pinv(X.T @ X)[-1, -1]
    dof = X.shape[0] - X.shape[1]
    proj = np.linalg.pinv(X)

    def t_of(Yy):
        beta = proj @ Yy
        e = Yy - X @ beta
        return beta[-1] / np.sqrt((e ** 2).sum(axis=0) / dof * c)

    t_obs = t_of(Y)
    exceed = np.zeros(Y.shape[1])
    for _ in range(n_perm):
        exceed += np.abs(t_of(fitted + resid[rng.permutation(len(Y))])) >= np.abs(t_obs)
    return t_obs, (exceed + 1) / (n_perm + 1)


def cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp


def _design(s, covariates, site_column=None):
    cols = [np.ones(len(s)), s[covariates].to_numpy(float)]
    if site_column:
        cols.append(pd.get_dummies(s[site_column], drop_first=True).to_numpy(float))
    return np.column_stack(cols)


def _residual(y, C):
    return y - C @ np.linalg.lstsq(C, y, rcond=None)[0]


def run_compare(config_path):
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)
    df = pd.read_csv(cfg["table"])
    if cfg.get("measures_table"):
        m = pd.read_csv(cfg["measures_table"]).rename(columns=cfg.get("rename_measures") or {})
        df = df.drop(columns=[c for c in m.columns if c != "subject_id" and c in df.columns]).merge(m, on="subject_id")
    g = cfg["group"]
    meas = cfg["measures"]
    two = df[df[g["column"]].isin([g["positive"], g["negative"]])]
    out = cfg["output_dir"]
    os.makedirs(out, exist_ok=True)
    print(f"{len(df)} subjects; {g['positive']} {int((df[g['column']] == g['positive']).sum())}, "
          f"{g['negative']} {int((df[g['column']] == g['negative']).sum())}", flush=True)

    rows = []
    for name, mcfg in cfg["models"].items():
        covs = mcfg["covariates"]
        s = two.dropna(subset=covs + meas).reset_index(drop=True)
        pos = (s[g["column"]] == g["positive"]).to_numpy()
        Y = s[meas].to_numpy(float)
        t, p = freedman_lane((Y - Y.mean(axis=0)) / Y.std(axis=0), _design(s, covs, mcfg.get("site_column")),
                             pos.astype(float), cfg.get("n_permutations", 5000), cfg.get("seed", 0))
        q = bh_q(p)
        for j, col in enumerate(meas):
            a, b = s.loc[pos, col], s.loc[~pos, col]
            rows.append({"model": name, "measure": col, "n_pos": len(a), "n_neg": len(b), "mean_pos": a.mean(),
                         "mean_neg": b.mean(), "d": cohen_d(a, b), "t": t[j], "p_fl": p[j], "p_fdr": q[j]})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out, "group_tests.csv"), index=False)
    with pd.option_context("display.width", 250):
        print(res.pivot(index="measure", columns="model", values="t").round(3).to_string(), flush=True)

    if cfg.get("strata"):
        st = cfg["strata"]
        rows = []
        for v in st["values"]:
            s = two[two[st["column"]] == v]
            for col in st["measures"]:
                a = s.loc[s[g["column"]] == g["positive"], col].dropna()
                b = s.loc[s[g["column"]] == g["negative"], col].dropna()
                rows.append({"stratum": v, "measure": col, "n_pos": len(a), "n_neg": len(b), "d": cohen_d(a, b)})
        pd.DataFrame(rows).to_csv(os.path.join(out, "strata.csv"), index=False)

    if cfg.get("spearman"):
        sp = cfg["spearman"]
        rows = []
        for col in sp["measures"]:
            for w in sp["with"]:
                ok = df[[col, w]].dropna()
                r, p = stats.spearmanr(ok[col], ok[w])
                rows.append({"measure": col, "with": w, "n": len(ok), "spearman": r, "p": p})
        pd.DataFrame(rows).to_csv(os.path.join(out, "spearman.csv"), index=False)

    if cfg.get("partial_r"):
        pr = cfg["partial_r"]
        (col_w, groups), = pr["within"].items()
        rows = []
        for grp in groups:
            s = df[df[col_w] == grp].dropna(subset=pr["covariates"] + [pr["target"]] + pr["measures"])
            C = np.column_stack([np.ones(len(s)), s[pr["covariates"]].to_numpy(float)])
            ry = _residual(s[pr["target"]].to_numpy(float), C)
            sub = []
            for col in pr["measures"]:
                r, p = stats.pearsonr(_residual(s[col].to_numpy(float), C), ry)
                sub.append({"within": grp, "measure": col, "n": len(s), "partial_r": r, "p": p})
            q = bh_q([x["p"] for x in sub])
            rows += [{**x, "p_fdr": qq} for x, qq in zip(sub, q)]
        pd.DataFrame(rows).to_csv(os.path.join(out, "partial_r.csv"), index=False)

    if cfg.get("size_null"):
        sn = cfg["size_null"]
        labels = [x.strip() for x in open(sn["labels_file"]) if x.strip()]
        net = np.array([lab.split("_")[2] for lab in labels])
        hemi = np.array([lab.split("_")[1] for lab in labels])
        lh, rh = np.flatnonzero(hemi == "LH"), np.flatnonzero(hemi == "RH")
        s = two.dropna(subset=sn["covariates"] + sn.get("require", [])).reset_index(drop=True)
        X = np.column_stack([np.ones(len(s)), s[sn["covariates"]].to_numpy(float),
                             (s[g["column"]] == g["positive"]).to_numpy(float)])
        proj, c = np.linalg.pinv(X), np.linalg.pinv(X.T @ X)[-1, -1]
        V = np.array([np.load(os.path.join(sn["nodes_dir"], f"{sid}.npz"))[sn["key"]] for sid in s.subject_id])
        V = np.where(np.isfinite(V), V, np.nanmean(V, axis=0))

        def t_of(y):
            beta = proj @ y
            e = y - X @ beta
            return float(beta[-1] / np.sqrt((e ** 2).sum() / (X.shape[0] - X.shape[1]) * c))

        rng = np.random.RandomState(sn.get("seed", 4))
        rows = []
        for short, name in sn["sets"].items():
            idx = np.flatnonzero(net == name)
            obs = t_of(np.nanmean(V[:, idx], axis=1))
            nl, nr = int(np.isin(idx, lh).sum()), int(np.isin(idx, rh).sum())
            null = np.array([t_of(np.nanmean(V[:, np.concatenate([rng.choice(lh, nl, replace=False),
                                                                   rng.choice(rh, nr, replace=False)])], axis=1))
                             for _ in range(sn.get("n_draws", 1000))])
            k = int((np.abs(null - null.mean()) >= abs(obs - null.mean())).sum())
            rows.append({"set": short, "t_obs": obs, "null_mean": null.mean(), "null_lo95": np.percentile(null, 2.5),
                         "null_hi95": np.percentile(null, 97.5), "p_two_sided": (k + 1) / (len(null) + 1)})
        pd.DataFrame(rows).to_csv(os.path.join(out, "size_null.csv"), index=False)
    print(f"wrote {out}")
    return res
