"""Intrinsic ignition and node-metastability per subject (Deco et al. 2017), following the reference
implementation github.com/dagush/WholeBrain WholeBrain/Observables/intrinsicIgnition.py, as used
in the ADNI / OASIS-3 replication of Patow et al. (ismrm_journals scripts/phase6_ignition.py).

Per subject: take the longest run of uncensored frames, resample to `tr` (2 s), band-pass
0.01-0.09 Hz. Events are upward crossings of mean + 1 SD per node. Integration at each sample is
  - event-based: the fraction of nodes with a simultaneous event onset (co-onset nodes form one
    clique, so the largest component is max(k, 1) of N nodes);
  - phase-based: the mean over 100 thresholds of the largest connected component of the phase
    coherence graph exp(-3 |dphase|) (Hilbert phase, 0.04-0.07 Hz), divided by N.
Per node, for its events (an onset inside a running window is not counted again; at least
`min_events`), the integration maximum over the `window` samples from each onset is taken; node
ignition is its mean and node-metastability its SD. Summaries: whole-brain and per-network means,
and the hierarchy (SD of node ignition across nodes).

`mm-neuro ignition <config> [--start S --end E]` writes one .npz per subject to
`<output_dir>/subjects/`; `--summarize` writes `<output_dir>/subject_measures.csv`.
Config: manifest (csv or glob; columns subject_id, ts_path, censor_path, tr), id_split (optional
separator: subject_id = first token), subjects (optional csv with subject_id[, group column] and
`subject_filter: {column: [values]}`), labels_file (Schaefer labels, network = field 2),
networks {dmn: Default, sn: SalVentAttn}, tr 2.0, window 4, min_events 3, min_samples 20,
output_dir.
"""

import glob
import os
from fractions import Fraction

import numpy as np
import pandas as pd
import yaml
from scipy import signal
from scipy.sparse.csgraph import connected_components

THRESHOLDS = np.arange(0, 0.99, 0.01)


def longest_uncensored_run(censor):
    """(start, end) of the longest run of retained frames (censor False)."""
    keep = np.concatenate([[False], ~np.asarray(censor, bool), [False]])
    edges = np.flatnonzero(keep[1:] != keep[:-1])
    if len(edges) == 0:
        return 0, 0
    starts, ends = edges[0::2], edges[1::2]
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k])


def resample(ts, tr_in, tr_out):
    if abs(tr_in - tr_out) < 1e-6:
        return ts
    f = Fraction(tr_in / tr_out).limit_denominator(1000)
    return signal.resample_poly(ts, f.numerator, f.denominator, axis=0)


def bandpass(x, lo, hi, tr):
    nyq = 0.5 / tr
    b, a = signal.butter(2, [lo / nyq, hi / nyq], btype="band")
    return signal.filtfilt(b, a, x, axis=0, padlen=3 * (max(len(a), len(b)) - 1))


def event_onsets(x):
    above = x > x.mean(axis=0) + x.std(axis=0)
    prev = np.vstack([np.zeros((1, x.shape[1]), bool), above[:-1]])
    return above & ~prev


def event_integration(onsets):
    return np.maximum(onsets.sum(axis=1), 1) / onsets.shape[1]


def phase_integration(phase):
    T, N = phase.shape
    out = np.zeros(T)
    for t in range(T):
        d = np.abs(phase[t][:, None] - phase[t][None, :])
        d = np.minimum(d, 2 * np.pi - d)
        coh = np.exp(-3 * d) - np.eye(N)
        sizes = [np.bincount(connected_components(np.abs(coh) > th, directed=False)[1]).max() for th in THRESHOLDS]
        out[t] = np.sum(sizes) / 100 / N
    return out


def node_ignition(onsets, integration, window, min_events):
    T, N = onsets.shape
    ign, meta, n_ev = np.full(N, np.nan), np.full(N, np.nan), np.zeros(N, int)
    for i in range(N):
        kept, last = [], -window
        for o in np.flatnonzero(onsets[:, i]):
            if o >= last + window and o + window <= T:
                kept.append(o)
                last = o
        if len(kept) < min_events:
            continue
        peaks = np.array([integration[o:o + window].max() for o in kept])
        ign[i], meta[i], n_ev[i] = peaks.mean(), peaks.std(), len(kept)
    return ign, meta, n_ev


def subject_ignition(ts, censor, tr_in, tr=2.0, window=4, min_events=3, min_samples=20):
    s, e = longest_uncensored_run(censor)
    x = resample(np.asarray(ts)[s:e], float(tr_in), tr)
    if x.shape[0] < min_samples:
        return None
    onsets = event_onsets(bandpass(x, 0.01, 0.09, tr))
    ign_e, meta_e, n_ev = node_ignition(onsets, event_integration(onsets), window, min_events)
    phase = np.angle(signal.hilbert(bandpass(x, 0.04, 0.07, tr), axis=0))
    ign_p, meta_p, _ = node_ignition(onsets, phase_integration(phase), window, min_events)
    return {"ign_event": ign_e, "meta_event": meta_e, "ign_phase": ign_p, "meta_phase": meta_p,
            "n_events": n_ev, "n_samples": x.shape[0]}


def summarize(res, networks):
    """networks: {short name: node indices}."""
    out = {"median_events": float(np.median(res["n_events"])),
           "frac_valid_nodes": float(np.isfinite(res["meta_event"]).mean())}
    for kind in ("event", "phase"):
        for q in ("meta", "ign"):
            v = res[f"{q}_{kind}"]
            out[f"{q}_{kind}_whole"] = np.nanmean(v)
            for short, idx in networks.items():
                out[f"{q}_{kind}_{short}"] = np.nanmean(v[idx])
        out[f"hier_{kind}"] = np.nanstd(res[f"ign_{kind}"])
    return out


class IgnitionRun:
    def __init__(self, cfg):
        self.cfg = cfg
        self.out = cfg["output_dir"]
        files = sorted(glob.glob(cfg["manifest"]))
        man = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        if cfg.get("id_split"):
            man["subject_id"] = man.subject_id.str.split(cfg["id_split"]).str[0]
        man = man.drop_duplicates("subject_id")
        if cfg.get("subjects"):
            sub = pd.read_csv(cfg["subjects"])
            for col, vals in (cfg.get("subject_filter") or {}).items():
                sub = sub[sub[col].isin(vals)]
            man = sub[["subject_id"]].drop_duplicates().merge(man, on="subject_id")
        self.manifest = man.reset_index(drop=True)
        labels = [s.strip() for s in open(cfg["labels_file"]) if s.strip()]
        net = np.array([lab.split("_")[2] for lab in labels])
        self.networks = {short: np.flatnonzero(net == name) for short, name in cfg.get("networks", {}).items()}

    def compute(self, start=0, end=None):
        os.makedirs(os.path.join(self.out, "subjects"), exist_ok=True)
        c = self.cfg
        for _, r in self.manifest.iloc[start:end].iterrows():
            dst = os.path.join(self.out, "subjects", f"{r.subject_id}.npz")
            if os.path.exists(dst):
                continue
            res = subject_ignition(np.load(r.ts_path), np.load(r.censor_path).astype(bool), r.tr,
                                   tr=c.get("tr", 2.0), window=c.get("window", 4),
                                   min_events=c.get("min_events", 3), min_samples=c.get("min_samples", 20))
            if res is None:
                print(f"[skip] {r.subject_id}: uncensored segment too short", flush=True)
                continue
            np.savez(dst, **res)
            print(f"[ok] {r.subject_id} T={res['n_samples']}", flush=True)

    def summarize(self):
        rows = []
        for f in sorted(glob.glob(os.path.join(self.out, "subjects", "*.npz"))):
            z = np.load(f)
            rows.append({"subject_id": os.path.basename(f)[:-4], **summarize(z, self.networks)})
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(self.out, "subject_measures.csv"), index=False)
        print(f"{len(df)} subjects -> {os.path.join(self.out, 'subject_measures.csv')}")
        return df


def run_ignition(config_path, start=0, end=None, summarize_only=False):
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)
    run = IgnitionRun(cfg)
    print(f"{len(run.manifest)} subjects in manifest; networks {{k: len(v)}}: "
          f"{ {k: len(v) for k, v in run.networks.items()} }", flush=True)
    if not summarize_only:
        run.compute(start, end)
    else:
        run.summarize()
