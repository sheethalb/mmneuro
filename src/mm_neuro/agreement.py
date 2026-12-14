"""Agreement of connectivity between preprocessing pipelines (`mm-neuro agree <config>`).

Each pipeline gives one FC vector (upper triangle, Fisher z) per subject for the same subjects and
atlas. For every pipeline pair, on subjects present in both and edges finite in all of them:
  - same-subject similarity: Pearson r of a subject's two FC vectors (median, quartiles)
  - identification: % of subjects whose FC in one pipeline (group mean removed) correlates best
    with their own FC in the other; both directions averaged
  - edge ICC(3,1) across subjects; for two raters this equals (var(a+b) - var(a-b)) /
    (var(a+b) + var(a-b))
  - network blocks (every within- and between-network pair of the atlas's networks): r of the
    group-mean block FC, and the median over blocks of the across-subject r of block FC
  - group contrast (positive vs other group): r between the two pipelines' Cohen's d maps (edges
    and blocks), Dice of the top `top_fraction` edges by |d|
Per pipeline: QC-FC (median |r| between edge FC and a motion summary, % edges with p < .05) and the
number of edges with a group difference at p < .05 and at Benjamini-Hochberg q < .05.

Config:
  path_root: base for relative paths
  subjects: text file, one subject ID per line
  n_rois: 200
  networks: {labels_file: ..., field: 2}     # network = label.split("_")[field]
  group: {table: ..., column: diagnosis, positive: Dementia}
  motion: {type: fsl_par, path: ".../{subject}/bold_mc.par"}   # mean Power FD (rotations x 50 mm)
  pipelines: {name: {type: manifest, manifest: ..., column: fc_path}
                    | {type: conn_roi, path: ".../{subject}/...mat"}      # CONN ROI-to-ROI Z
                    | {type: roi_timeseries, path: ".../{subject}/roi_ts.txt"}}
  top_fraction: 0.05
  output_dir: ...
Writes pairwise_agreement.csv, per_pipeline.csv and network_blocks.csv to output_dir.
"""

import itertools
import os

import numpy as np
import pandas as pd
import yaml
from scipy import stats


def icc_3_1(a, b):
    """Per-column ICC(3,1) for two raters; rows are subjects."""
    vs, vd = np.var(a + b, axis=0, ddof=1), np.var(a - b, axis=0, ddof=1)
    return (vs - vd) / (vs + vd)


def cohen_d(X, pos):
    a, b = X[pos], X[~pos]
    pooled = ((len(a) - 1) * a.var(axis=0, ddof=1) + (len(b) - 1) * b.var(axis=0, ddof=1)) / (len(a) + len(b) - 2)
    return (a.mean(axis=0) - b.mean(axis=0)) / np.sqrt(pooled)


def identification(A, B):
    """% of subjects best matched to themselves, after removing each pipeline's group mean."""
    A, B = A - A.mean(axis=0), B - B.mean(axis=0)
    A = (A - A.mean(axis=1, keepdims=True)) / A.std(axis=1, keepdims=True)
    B = (B - B.mean(axis=1, keepdims=True)) / B.std(axis=1, keepdims=True)
    S = A @ B.T / A.shape[1]  # subject x subject Pearson r
    idx = np.arange(len(S))
    return 50.0 * (np.mean(S.argmax(axis=1) == idx) + np.mean(S.argmax(axis=0) == idx))


def bh_q(p):
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out


def fisher_from_timeseries(ts, iu):
    ts = np.asarray(ts, float)
    n = ts.shape[1]
    keep = ts.std(axis=0) > 0
    r = np.full((n, n), np.nan)
    r[np.ix_(keep, keep)] = np.corrcoef(ts[:, keep], rowvar=False)
    return np.arctanh(np.clip(r, -0.999999, 0.999999))[iu]


class Agreement:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = cfg.get("path_root", ".")
        self.n = cfg.get("n_rois", 200)
        self.iu = np.triu_indices(self.n, k=1)

    def path(self, p, subject=None):
        p = p.format(subject=subject) if subject is not None else p
        return p if os.path.isabs(p) else os.path.join(self.root, p)

    def load(self):
        c = self.cfg
        self.subjects = [s.strip() for s in open(self.path(c["subjects"])) if s.strip()]
        labels = [s.strip() for s in open(self.path(c["networks"]["labels_file"])) if s.strip()]
        self.labels = labels
        net = [lab.split("_")[c["networks"].get("field", 2)] for lab in labels]
        self.net_order = list(dict.fromkeys(net))
        g = c["group"]
        tab = pd.read_csv(self.path(g["table"])).set_index("subject_id")
        self.pos = np.array([tab.loc[s, g["column"]] == g["positive"] for s in self.subjects])
        # each edge belongs to one network block: (net_i, net_j) ordered as in net_order
        rank = {n: k for k, n in enumerate(self.net_order)}
        ni = np.array([rank[net[i]] for i in self.iu[0]])
        nj = np.array([rank[net[j]] for j in self.iu[1]])
        lo, hi = np.minimum(ni, nj), np.maximum(ni, nj)
        self.blocks = []
        for i, j in itertools.combinations_with_replacement(range(len(self.net_order)), 2):
            name = self.net_order[i] if i == j else f"{self.net_order[i]}-{self.net_order[j]}"
            self.blocks.append((name, (lo == i) & (hi == j)))
        self.fc = {name: self._load_pipeline(p) for name, p in c["pipelines"].items()}
        self.has = {name: ~np.all(np.isnan(X), axis=1) for name, X in self.fc.items()}
        m = c.get("motion")
        self.motion = None if m is None else np.array([self._fd(self.path(m["path"], s)) for s in self.subjects])

    def _load_pipeline(self, p):
        e = len(self.iu[0])
        if p["type"] == "manifest":
            man = pd.read_csv(self.path(p["manifest"])).set_index("subject_id")
            col = p.get("column", "fc_path")
            return np.stack([np.load(self.path(man.loc[s, col])).astype(float).ravel() if s in man.index
                             else np.full(e, np.nan) for s in self.subjects])
        if p["type"] == "roi_timeseries":
            return np.stack([fisher_from_timeseries(np.loadtxt(self.path(p["path"], s)), self.iu)
                             for s in self.subjects])
        if p["type"] == "conn_roi":
            from scipy.io import loadmat
            out = []
            for s in self.subjects:
                res = loadmat(self.path(p["path"], s))
                rows = self._match([x[0] for x in np.ravel(res["names"])])
                cols = self._match([x[0] for x in np.ravel(res["names2"])])
                out.append(np.asarray(res["Z"], float)[np.ix_(rows, cols)][self.iu])
            return np.stack(out)
        raise ValueError(f"unknown pipeline type {p['type']!r}")

    def _match(self, names):
        """Index of each atlas label in a CONN name list (CONN prefixes labels with 'atlas.')."""
        names = [str(n) for n in names]
        return [next(k for k, n in enumerate(names) if n == lab or n.endswith("." + lab)) for lab in self.labels]

    @staticmethod
    def _fd(par_path):
        par = np.loadtxt(par_path)  # MCFLIRT: 3 rotations (rad), 3 translations (mm)
        step = np.abs(np.diff(par, axis=0))
        fd = 50.0 * step[:, :3].sum(axis=1) + step[:, 3:].sum(axis=1)
        return float(np.concatenate([[0.0], fd]).mean())

    def block_means(self, X):
        return np.stack([np.nanmean(X[:, mask], axis=1) for _, mask in self.blocks], axis=1)

    def run(self):
        top_frac = self.cfg.get("top_fraction", 0.05)
        pairs, block_rows, per_pipe = [], [], []
        for a, b in itertools.combinations(self.fc, 2):
            m = self.has[a] & self.has[b]
            A, B, pos = self.fc[a][m], self.fc[b][m], self.pos[m]
            same = []
            for x, y in zip(A, B):
                ok = np.isfinite(x) & np.isfinite(y)
                same.append(stats.pearsonr(x[ok], y[ok])[0])
            same = np.array(same)
            edges = np.isfinite(A).all(axis=0) & np.isfinite(B).all(axis=0)
            Ae, Be = A[:, edges], B[:, edges]
            icc = icc_3_1(Ae, Be)
            BA, BB = self.block_means(A), self.block_means(B)
            block_r = []
            for k, (name, _) in enumerate(self.blocks):
                r = stats.pearsonr(BA[:, k], BB[:, k])[0]
                block_r.append(r)
                block_rows.append({"pair": f"{a}-{b}", "block": name, "r_subject": r,
                                   f"mean_{a}": BA[:, k].mean(), f"mean_{b}": BB[:, k].mean()})
            dA, dB = cohen_d(Ae, pos), cohen_d(Be, pos)
            top = int(top_frac * edges.sum())
            ta, tb = set(np.argsort(-np.abs(dA))[:top]), set(np.argsort(-np.abs(dB))[:top])
            pairs.append({
                "pair": f"{a}-{b}", "n": int(m.sum()), "n_edges": int(edges.sum()),
                "within_subj_r_median": np.median(same), "within_subj_r_q25": np.quantile(same, 0.25),
                "within_subj_r_q75": np.quantile(same, 0.75), "identification_pct": identification(Ae, Be),
                "icc_median": np.median(icc), "icc_pct_gt_0.4": 100 * np.mean(icc > 0.4),
                "icc_pct_gt_0.6": 100 * np.mean(icc > 0.6),
                "group_block_fc_r": stats.pearsonr(BA.mean(axis=0), BB.mean(axis=0))[0],
                "block_subject_r_median": np.median(block_r),
                "adcn_d_map_r": stats.pearsonr(dA, dB)[0], "adcn_top5pct_dice": len(ta & tb) / top,
                "adcn_block_d_r": stats.pearsonr(cohen_d(BA, pos), cohen_d(BB, pos))[0]})
        for p, X in self.fc.items():
            m = self.has[p]
            edges = np.isfinite(X[m]).all(axis=0)
            Xe, pos = X[m][:, edges], self.pos[m]
            row = {"pipeline": p, "n": int(m.sum()), "n_edges": int(edges.sum())}
            if self.motion is not None:
                fd = self.motion[m]
                xc, fc = Xe - Xe.mean(axis=0), fd - fd.mean()
                r = (xc * fc[:, None]).sum(axis=0) / np.sqrt((xc ** 2).sum(axis=0) * (fc ** 2).sum())
                df = len(fd) - 2
                pv = 2 * stats.t.sf(np.abs(r) * np.sqrt(df / (1 - r ** 2)), df)
                row.update({"qcfc_median_abs_r": np.median(np.abs(r)), "qcfc_pct_p05": 100 * np.mean(pv < 0.05)})
            pv = stats.ttest_ind(Xe[pos], Xe[~pos]).pvalue
            bd = cohen_d(self.block_means(X[m]), pos)
            names = [n for n, _ in self.blocks]
            row.update({"adcn_edges_p05": int(np.sum(pv < 0.05)), "adcn_edges_fdr05": int(np.sum(bh_q(pv) < 0.05)),
                        "adcn_abs_d_median": np.median(np.abs(cohen_d(Xe, pos))),
                        "adcn_top3_blocks": ", ".join(f"{names[i]} ({bd[i]:+.2f})" for i in np.argsort(-np.abs(bd))[:3])})
            per_pipe.append(row)
        return pd.DataFrame(pairs), pd.DataFrame(per_pipe), pd.DataFrame(block_rows)


def run_agreement(config_path):
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)
    ag = Agreement(cfg)
    ag.load()
    print("subjects per pipeline:", {p: int(h.sum()) for p, h in ag.has.items()},
          f"| positive group {int(ag.pos.sum())} / other {int((~ag.pos).sum())}")
    pairs, per_pipe, blocks = ag.run()
    out = cfg["output_dir"]
    os.makedirs(out, exist_ok=True)
    pairs.to_csv(os.path.join(out, "pairwise_agreement.csv"), index=False)
    per_pipe.to_csv(os.path.join(out, "per_pipeline.csv"), index=False)
    blocks.to_csv(os.path.join(out, "network_blocks.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(pairs.round(3).T.to_string())
        print(per_pipe.round(3).T.to_string())
    print(f"wrote {out}")
    return pairs, per_pipe, blocks
