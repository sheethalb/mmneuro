"""Encoders and decoder copied unchanged from rsfmri pipeline/encoder.py and pipeline/decoder.py
(only the rsfmri registry import and @register decorators removed; the original module docstrings
follow as comments). Used by mm_neuro.models.neural."""

import torch
import torch.nn as nn

# """FC feature encoders. Contract: encoder(x) -> z in R^d_embed.
# 
# Default is the simplest viable encoder (MLP over the vectorized FC upper
# triangle) per pipeline_architecture.md's build order: get an honest baseline working
# end-to-end before swapping in a GNN/transformer. The registry lets a future
# GNN-over-connectome encoder be added as `@register("encoder", "fc_gnn")`
# without touching dataset/decoder code.
# """

class FCMLPEncoder(nn.Module):
    def __init__(self, n_features, d_embed=128, hidden=(256,), dropout=0.3):
        super().__init__()
        dims = [n_features, *hidden, d_embed]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers += [nn.LayerNorm(dims[i + 1]), nn.GELU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*layers)
        self.d_embed = d_embed

    def forward(self, x):
        return self.net(x)

class DenseGCNLayer(nn.Module):
    """One dense-graph GCN layer: H' = GELU(LayerNorm(D^-1/2 A_hat D^-1/2 H W)).

    Hand-rolled rather than using torch_geometric/dgl (neither installed in
    the `mri` env; checked 2026-07-23) -- the graph here is small (200 nodes)
    and dense (a full correlation matrix, not a sparse graph), so a plain
    batched matmul is simpler and avoids a new dependency + torch-version
    compatibility risk (torch is 2.10.0+cu128, a very new build).

    `A_hat = A + I` (self-loops). Degree computed from `abs(A_hat)` since FC
    edge weights are signed (Fisher-z correlations, not a binary/nonnegative
    adjacency) -- a real-valued degree from signed weights doesn't make
    sense, but its magnitude does.
    """

    def __init__(self, in_dim, out_dim, dropout=0.3):
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, a_hat, deg_inv_sqrt):
        # normalized_adj = D^-1/2 A_hat D^-1/2, applied via broadcasted mults
        # (avoids materializing the (batch, N, N) diagonal degree matrices).
        norm_a = a_hat * deg_inv_sqrt.unsqueeze(-1) * deg_inv_sqrt.unsqueeze(-2)
        h = torch.bmm(norm_a, h)
        h = self.lin(h)
        h = self.norm(h)
        h = self.act(h)
        return self.dropout(h)

class FCGNNEncoder(nn.Module):
    """GNN encoder over the FC graph (study2) -- treats the n_rois Schaefer
    parcels as nodes, the FC matrix itself as a dense weighted adjacency, and
    each node's initial feature as its own row of the FC matrix (its
    connectivity profile to every other parcel -- no other per-node feature
    is retained after feature extraction).

    Input contract: `x` is a single flat tensor of shape
    (batch, n_rois*n_rois + n_rois) -- the flattened adjacency followed by
    the per-node validity mask, produced by
    `pipeline/dataset.py: FCRegressionDataset` when constructed with
    `as_graph=True`. Kept as one flat tensor (rather than a dict/tuple) so
    the existing generic training loop (`batch["x"].to(device)`,
    `z = encoder(x)`) needs no changes at all.

    Invalid (dropped-parcel) nodes are zeroed and excluded from graph-level
    pooling -- mean and max computed over valid nodes only, then
    concatenated and projected to `d_embed`.
    """

    def __init__(self, n_rois=200, d_embed=128, hidden=(128, 128), dropout=0.3):
        super().__init__()
        self.n_rois = n_rois
        dims = [n_rois, *hidden]
        self.layers = nn.ModuleList([
            DenseGCNLayer(dims[i], dims[i + 1], dropout=dropout)
            for i in range(len(dims) - 1)
        ])
        self.readout = nn.Linear(2 * dims[-1], d_embed)
        self.d_embed = d_embed

    def forward(self, x):
        n = self.n_rois
        batch = x.shape[0]
        adj = x[:, :n * n].view(batch, n, n)
        mask = x[:, n * n:]  # (batch, n), 1.0 = valid node, 0.0 = dropped

        # zero out any row/col touching an invalid node -- the adjacency
        # itself already has these edges masked out upstream (dataset.py),
        # this is a defensive re-mask in case of any float noise.
        node_mask = mask.unsqueeze(-1)  # (batch, n, 1)
        adj = adj * node_mask * node_mask.transpose(1, 2)

        eye = torch.eye(n, device=x.device).unsqueeze(0)
        a_hat = adj + eye
        deg = a_hat.abs().sum(dim=-1).clamp(min=1e-6)
        deg_inv_sqrt = deg.pow(-0.5)

        h = adj  # initial node feature = own row of the FC matrix
        for layer in self.layers:
            h = layer(h, a_hat, deg_inv_sqrt)
            h = h * node_mask  # keep invalid nodes at exactly 0 between layers

        valid_count = mask.sum(dim=1, keepdim=True).clamp(min=1)
        mean_pool = (h * node_mask).sum(dim=1) / valid_count
        h_for_max = h.masked_fill(node_mask == 0, -1e9)
        max_pool = h_for_max.max(dim=1).values

        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.readout(pooled)

class FCGNNAttnEncoder(nn.Module):
    """Track B, Phase 1 (docs/rsfmri_next_steps.md's "Decision" section):
    same dense-GCN message passing as FCGNNEncoder above, but replaces
    mean+max pooling with attention-based pooling, and makes per-node
    coverage a first-class INPUT rather than only a defensive post-hoc
    zero-mask. Targets two specific, named weaknesses of FCGNNEncoder
    (study2/STUDY_PLAN.md's "Next steps"): (1) mean+max pooling discards
    node identity -- a symmetric aggregation can't distinguish "network X
    mattered because of node A" from "...because of node B"; (2) no
    attention-based or coverage-first-class-signal design exists anywhere
    in this project yet. Everything else (GCN layer count/width, decoder,
    training hyperparameters, targets, split, seeds) is kept identical to
    Study 2's config -- a clean, one-variable comparison, not a redesign.

    Same input contract as FCGNNEncoder: flat (batch, n_rois*n_rois + n_rois)
    tensor (flattened adjacency + per-node validity mask) from
    `pipeline/dataset.py: FCRegressionDataset(as_graph=True)` -- no dataset
    changes needed.
    """

    def __init__(self, n_rois=200, d_embed=128, hidden=(128, 128), dropout=0.3):
        super().__init__()
        self.n_rois = n_rois
        # +1: each node's own validity bit is concatenated to its initial
        # feature (own adjacency row) so message-passing itself can condition
        # on which neighbors are trustworthy, not just exclude them after the
        # fact -- coverage as an input, not only a pooling-time gate.
        dims = [n_rois + 1, *hidden]
        self.layers = nn.ModuleList([
            DenseGCNLayer(dims[i], dims[i + 1], dropout=dropout)
            for i in range(len(dims) - 1)
        ])
        self.query = nn.Parameter(torch.randn(dims[-1]) * (dims[-1] ** -0.5))
        self.readout = nn.Linear(dims[-1], d_embed)
        self.d_embed = d_embed

    def forward(self, x):
        n = self.n_rois
        batch = x.shape[0]
        adj = x[:, :n * n].view(batch, n, n)
        mask = x[:, n * n:]  # (batch, n), 1.0 = valid node, 0.0 = dropped

        node_mask = mask.unsqueeze(-1)  # (batch, n, 1)
        adj = adj * node_mask * node_mask.transpose(1, 2)

        eye = torch.eye(n, device=x.device).unsqueeze(0)
        a_hat = adj + eye
        deg = a_hat.abs().sum(dim=-1).clamp(min=1e-6)
        deg_inv_sqrt = deg.pow(-0.5)

        h = torch.cat([adj, mask.unsqueeze(-1)], dim=-1)  # coverage as input feature
        for layer in self.layers:
            h = layer(h, a_hat, deg_inv_sqrt)
            h = h * node_mask  # keep invalid nodes at exactly 0 between layers

        # Coverage-aware attention pooling: invalid nodes get -inf logits
        # before softmax (same masking convention FCGNNEncoder's max-pool
        # already uses, applied to attention logits instead) -- coverage
        # directly gates which nodes contribute to the graph-level readout,
        # as an integral part of pooling rather than a defensive afterthought.
        scores = (h @ self.query) / (h.shape[-1] ** 0.5)  # (batch, n)
        scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=1)  # (batch, n)
        pooled = (attn.unsqueeze(-1) * h).sum(dim=1)  # (batch, hidden[-1])
        return self.readout(pooled)

class FCGNNSparseEncoder(nn.Module):
    """Track B, Phase 2 (docs/rsfmri_next_steps.md's "Decision" section):
    identical to FCGNNEncoder (mean+max pooling, unchanged) EXCEPT the
    adjacency is sparsified via per-node top-K thresholding before any GCN
    layer runs. Targets study2/STUDY_PLAN.md's other named weakness (not
    combined with Study 6's attention pooling, so a negative result here
    isolates sparsification's own effect): the dense, all-to-all FC graph
    gives message passing less to work with than a genuinely sparse graph
    would -- every node already sees every other node's edge weight
    directly in the flat FC-MLP vector too.

    Sparsification: for each node, keep only its `topk` strongest edges by
    |weight| (Fisher-z magnitude), symmetrized via UNION (an edge survives
    if it's in the top-K for EITHER endpoint -- per-node top-K alone gives
    an asymmetric matrix; union is the standard connectomics-thresholding
    convention). `topk=20` is one reasonable default (~10% density out of
    199 possible neighbors per node, a standard sparsification level in the
    functional-connectivity literature) -- not swept in this pass.

    Same input contract as FCGNNEncoder: flat (batch, n_rois*n_rois + n_rois)
    tensor from `pipeline/dataset.py: FCRegressionDataset(as_graph=True)`.
    """

    def __init__(self, n_rois=200, d_embed=128, hidden=(128, 128), dropout=0.3, topk=20):
        super().__init__()
        self.n_rois = n_rois
        self.topk = topk
        dims = [n_rois, *hidden]
        self.layers = nn.ModuleList([
            DenseGCNLayer(dims[i], dims[i + 1], dropout=dropout)
            for i in range(len(dims) - 1)
        ])
        self.readout = nn.Linear(2 * dims[-1], d_embed)
        self.d_embed = d_embed

    def forward(self, x):
        n = self.n_rois
        batch = x.shape[0]
        adj = x[:, :n * n].view(batch, n, n)
        mask = x[:, n * n:]  # (batch, n), 1.0 = valid node, 0.0 = dropped

        node_mask = mask.unsqueeze(-1)  # (batch, n, 1)
        adj = adj * node_mask * node_mask.transpose(1, 2)

        # Per-node top-K sparsification, union-symmetrized. topk() over the
        # off-diagonal magnitude ranks each node's strongest connections;
        # threshold is that node's k-th largest |weight|, so "keep" is a
        # simple >= comparison (ties beyond k are rare with continuous
        # Fisher-z values, and harmless either way).
        abs_adj = adj.abs()
        k = min(self.topk, n - 1)
        kth_vals = abs_adj.topk(k, dim=-1).values[:, :, -1:]  # (batch, n, 1)
        topk_mask = abs_adj >= kth_vals
        keep = topk_mask | topk_mask.transpose(1, 2)
        adj = adj * keep

        eye = torch.eye(n, device=x.device).unsqueeze(0)
        a_hat = adj + eye
        deg = a_hat.abs().sum(dim=-1).clamp(min=1e-6)
        deg_inv_sqrt = deg.pow(-0.5)

        h = adj  # initial node feature = own row of the (now sparse) FC matrix
        for layer in self.layers:
            h = layer(h, a_hat, deg_inv_sqrt)
            h = h * node_mask  # keep invalid nodes at exactly 0 between layers

        valid_count = mask.sum(dim=1, keepdim=True).clamp(min=1)
        mean_pool = (h * node_mask).sum(dim=1) / valid_count
        h_for_max = h.masked_fill(node_mask == 0, -1e9)
        max_pool = h_for_max.max(dim=1).values

        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        return self.readout(pooled)
# """Regression decoder. Contract: decode(z [, covariates]) -> y_hat in R^n_targets.
# 
# Covariate injection (age/sex/education, per docs/habilitation_paper_plan.md section 4.5)
# is supported but off by default: this project's manifest currently has no
# demographic columns (checked 2026-07-20 -- ADNIMERGE2/data/ only has
# ADAS/CDR/DXSUM/MMSE). Pass `n_covariates=0` (default) until that data exists.
# """

class MLPRegressionDecoder(nn.Module):
    def __init__(self, d_embed, n_targets, n_covariates=0, hidden=(64,), dropout=0.3):
        super().__init__()
        in_dim = d_embed + n_covariates
        dims = [in_dim, *hidden, n_targets]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers += [nn.GELU(), nn.Dropout(dropout)]
        self.net = nn.Sequential(*layers)
        self.n_targets = n_targets

    def forward(self, z, covariates=None):
        if covariates is not None:
            z = torch.cat([z, covariates], dim=-1)
        return self.net(z)

class PerTargetStandardizer:
    """Fit on train targets only; transform/inverse_transform elsewhere.

    Per-target z-score so Huber loss weighs every target comparably (e.g.
    MMSE 0-30 vs ADAS-Cog13 0-85) -- must be fit on train split only (see
    00_CONVENTIONS.md leakage warnings).
    """

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, y):
        self.mean_ = y.mean(axis=0)
        self.std_ = y.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, y):
        return (y - self.mean_) / self.std_

    def inverse_transform(self, y):
        return y * self.std_ + self.mean_
