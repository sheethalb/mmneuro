"""Neural models: rsfmri's FC-MLP and dense-GCN encoders (plain, attention-pooled, top-K sparse)
with its MLP decoder, for regression (Huber loss on train-standardized targets) and binary
classification (BCE on a logit).

Training is copied from rsfmri study1/train_fc_mlp_v1.py, study2/6/7 train_fc_gnn*_v1.py and
their *_classify*_v1.py variants: Adam, early stopping on validation loss with a deep-copied best
state, train-only random parcel dropout. The originals' random-number order is kept (seeding, the
FC-MLP scripts' extra dropout draw for item 0, module initialisation, per-epoch shuffling), so the
same seed on the same hardware and library versions can reproduce an original run.

Input X: [FC edges zeroed by the edge mask, edge mask] (dataset `append_mask: true`,
`dtype: float32`), optionally followed by `n_covariates` columns that enter at the decoder,
z-scored with training-subject statistics unless the column is 0/1 on training subjects (rsfmri
pipeline/dataset.py). Each subject's dropped parcels are read back from its edge mask; GNN
encoders get the adjacency rebuilt per subject, as pipeline/dataset.py did with `as_graph=True`.

Config: encoder {name: fc_mlp|fc_gnn|fc_gnn_attn|fc_gnn_sparse, d_embed, hidden, dropout[, topk]},
decoder {hidden, dropout}, train {batch_size, lr, weight_decay, epochs, patience[, huber_delta]},
train_dropout_n_parcels (default 0), n_covariates (default 0), seed (set per run by `seeds:`),
severity_oversample_alpha (default 0; needs target_names: [mmse_mmscore, adas_total13], the task's
targets in that order).
"""

import copy
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from mm_neuro.datasets.manifest import n_rois_from_edges
from mm_neuro.models._impl import nn_modules as M
from mm_neuro.models.base import Model
from mm_neuro.registry import register

GRAPH_ENCODERS = {"fc_gnn": M.FCGNNEncoder, "fc_gnn_attn": M.FCGNNAttnEncoder,
                  "fc_gnn_sparse": M.FCGNNSparseEncoder}


class _Items(Dataset):
    """One subject per item, built as rsfmri pipeline/dataset.py FCRegressionDataset.__getitem__."""

    def __init__(self, fc, valid, y, cov, as_graph, dropout_n=0, rng=None):
        self.fc, self.valid, self.y, self.cov = fc, valid, y, cov
        self.as_graph, self.dropout_n, self.rng = as_graph, dropout_n, rng
        self.n_rois = valid.shape[1]
        self.iu = np.triu_indices(self.n_rois, k=1)

    def __len__(self):
        return len(self.fc)

    def __getitem__(self, i):
        valid = self.valid[i]
        if self.dropout_n > 0:
            candidates = [p for p in range(1, self.n_rois + 1) if valid[p - 1]]
            extra = self.rng.choice(candidates, size=min(self.dropout_n, len(candidates)), replace=False)
            valid = valid.copy()
            valid[np.asarray(extra) - 1] = False
        fc = self.fc[i]
        if self.as_graph:
            node_mask = valid.astype(np.float32)
            adj = np.zeros((self.n_rois, self.n_rois), dtype=fc.dtype)
            adj[self.iu] = fc
            adj = adj + adj.T
            adj = adj * node_mask[:, None] * node_mask[None, :]
            x = np.concatenate([adj.reshape(-1), node_mask])
        else:
            mask = (valid[self.iu[0]] & valid[self.iu[1]]).astype(np.float32)
            x = np.concatenate([fc * mask, mask])
        item = {"x": torch.from_numpy(x), "y": torch.from_numpy(self.y[i])}
        if self.cov is not None:
            item["covariates"] = torch.from_numpy(self.cov[i])
        return item


class _Neural(Model):
    multi_output = True
    objective = None  # "regression" or "classification"

    def _split(self, X):
        """X -> (FC edges, per-parcel validity read from the edge mask, raw covariates)."""
        X = np.asarray(X)
        n_cov = self.cfg.get("n_covariates", 0)
        n_edges = (X.shape[1] - n_cov) // 2
        n_rois = n_rois_from_edges(n_edges)
        fc = X[:, :n_edges].astype(np.float32)
        edge_ok = X[:, n_edges:2 * n_edges] > 0
        iu = np.triu_indices(n_rois, k=1)
        pair = np.zeros((len(X), n_rois, n_rois), dtype=bool)
        pair[:, iu[0], iu[1]] = edge_ok
        valid = (pair | pair.transpose(0, 2, 1)).any(axis=2)
        cov = X[:, 2 * n_edges:].astype(np.float32) if n_cov else None
        return fc, valid, cov

    def _scale_cov(self, cov, fit=False):
        """z-score non-binary columns with training statistics (rsfmri pipeline/dataset.py)."""
        if cov is None:
            return None
        if fit:
            self.cov_stats = []
            for j in range(cov.shape[1]):
                vals = cov[:, j]
                binary = bool(set(np.unique(vals)).issubset({0.0, 1.0}))
                self.cov_stats.append(None if binary else (vals.mean(), vals.std() or 1.0))
        cols = [cov[:, j] if s is None else (cov[:, j] - s[0]) / s[1] for j, s in enumerate(self.cov_stats)]
        return np.stack(cols, axis=1).astype(np.float32)

    def _items(self, X, y, fit=False, rng=None):
        fc, valid, cov = self._split(X)
        enc = self.cfg["encoder"]["name"]
        dropout_n = self.cfg.get("train_dropout_n_parcels", 0) if fit else 0
        return _Items(fc, valid, y, self._scale_cov(cov, fit=fit), enc in GRAPH_ENCODERS, dropout_n, rng)

    def _run_epoch(self, loader, criterion, optimizer=None):
        train_mode = optimizer is not None
        self.encoder.train(train_mode)
        self.decoder.train(train_mode)
        total_loss, n = 0.0, 0
        with torch.set_grad_enabled(train_mode):
            for batch in loader:
                x, y = batch["x"].to(self.device), batch["y"].to(self.device)
                covariates = batch["covariates"].to(self.device) if "covariates" in batch else None
                loss = criterion(self.decoder(self.encoder(x), covariates), y)
                if train_mode:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                total_loss += loss.item() * x.size(0)
                n += x.size(0)
        return total_loss / n

    def _targets(self, y, fit=False):
        y = np.asarray(y, dtype=np.float32).reshape(len(y), -1)
        if self.objective != "regression":
            return y
        if fit:
            # column-major, as rsfmri's targets came from DataFrame.to_numpy: float32 means over the
            # two layouts round differently (by ~1e-6 after standardization)
            self.standardizer = M.PerTargetStandardizer().fit(np.asfortranarray(y))
        return self.standardizer.transform(y)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        if X_val is None or y_val is None:
            raise ValueError("neural models need a validation split for early stopping")
        seed = self.cfg.get("seed", 42)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        enc_cfg = dict(self.cfg["encoder"])
        name = enc_cfg.pop("name")
        dec_cfg, tr = self.cfg["decoder"], self.cfg["train"]

        y_train = self._targets(y_train, fit=True)
        train_ds = self._items(X_train, y_train, fit=True, rng=np.random.default_rng(seed))
        val_ds = self._items(X_val, self._targets(y_val))
        if name == "fc_mlp":
            # the original scripts read the input size from item 0, spending one dropout draw
            encoder = M.FCMLPEncoder(n_features=train_ds[0]["x"].shape[0], **enc_cfg)
        else:
            encoder = GRAPH_ENCODERS[name](n_rois=train_ds.n_rois, **enc_cfg)
        sampler = None
        alpha = self.cfg.get("severity_oversample_alpha", 0.0)
        if alpha > 0:
            # rsfmri study1/train_fc_mlp_v1.py --severity-oversample-alpha: draw training subjects with
            # weight 1 + alpha * max(severity, 0), severity = mean(-z_mmse, z_adas) on standardized targets
            if list(self.cfg.get("target_names", [])) != ["mmse_mmscore", "adas_total13"]:
                raise ValueError("severity_oversample_alpha needs targets [mmse_mmscore, adas_total13] in that order")
            severity = (-y_train[:, 0] + y_train[:, 1]) / 2.0
            weight = 1.0 + alpha * np.maximum(severity, 0.0)
            sampler = torch.utils.data.WeightedRandomSampler(torch.from_numpy(weight), num_samples=len(train_ds),
                                                             replacement=True)
        train_loader = DataLoader(train_ds, batch_size=tr["batch_size"], shuffle=sampler is None, sampler=sampler)
        val_loader = DataLoader(val_ds, batch_size=tr["batch_size"])
        self.encoder = encoder.to(self.device)
        self.decoder = M.MLPRegressionDecoder(
            d_embed=enc_cfg["d_embed"], n_targets=y_train.shape[1],
            n_covariates=self.cfg.get("n_covariates", 0), hidden=dec_cfg["hidden"],
            dropout=dec_cfg["dropout"]).to(self.device)

        criterion = (nn.HuberLoss(delta=tr["huber_delta"]) if self.objective == "regression"
                     else nn.BCEWithLogitsLoss())
        optimizer = torch.optim.Adam(list(self.encoder.parameters()) + list(self.decoder.parameters()),
                                     lr=tr["lr"], weight_decay=tr["weight_decay"])
        best_val, best_state, patience_left = float("inf"), None, tr["patience"]
        self.epochs_run = 0
        for epoch in range(tr["epochs"]):
            self._run_epoch(train_loader, criterion, optimizer)
            val_loss = self._run_epoch(val_loader, criterion)
            self.epochs_run = epoch + 1
            if val_loss < best_val:
                best_val = val_loss
                best_state = copy.deepcopy({"encoder": self.encoder.state_dict(),
                                            "decoder": self.decoder.state_dict()})
                patience_left = tr["patience"]
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break
        if best_state is None:
            raise ValueError("neural model: no epoch gave a finite validation loss, so there is no best state")
        self.encoder.load_state_dict(best_state["encoder"])
        self.decoder.load_state_dict(best_state["decoder"])
        self.best_val_loss = best_val
        return self

    @torch.no_grad()
    def predict(self, X_test):
        n_targets = self.decoder.n_targets
        ds = self._items(X_test, np.zeros((len(X_test), n_targets), dtype=np.float32))
        self.encoder.eval()
        self.decoder.eval()
        outs = []
        for batch in DataLoader(ds, batch_size=self.cfg["train"]["batch_size"]):
            covariates = batch["covariates"].to(self.device) if "covariates" in batch else None
            out = self.decoder(self.encoder(batch["x"].to(self.device)), covariates).cpu().numpy()
            outs.append(self.standardizer.inverse_transform(out) if self.objective == "regression"
                        else 1.0 / (1.0 + np.exp(-out)))
        return np.concatenate(outs)


@register("model", "neural_regressor")
class NeuralRegressor(_Neural):
    """Huber loss on train-standardized targets, fit jointly on all targets; predictions are
    returned in the original target units."""
    objective = "regression"


@register("model", "neural_classifier")
class NeuralClassifier(_Neural):
    """BCE on the decoder's logit; returns P(class 1)."""
    supported_tasks = ("classification",)
    objective = "classification"
