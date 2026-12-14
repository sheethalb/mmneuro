"""COBE: common orthogonal basis extraction (Zhou, Cichocki, Zhang, Mandic, IEEE TNNLS 27(11), 2016,
arXiv:1212.3913), as used for fMRI by Kashyap et al. 2019 (NeuroImage 189:804).

Blocks Y_n are (D x J_n) with the row dimension D shared (here: parcels; columns are a subject's frames,
no temporal correspondence needed). Each block is first reduced to an orthonormal basis Q_n of its
top-`rank` left singular vectors (the paper requires R_n < min(D, J_n): a full-rank Q_n spans R^D and no
common subspace is defined). With the number of common components C fixed (the paper's COBEc), the
common basis solves

    min_{Abar, Z_n} sum_n || Q_n Z_n - Abar ||_F^2   s.t.  Abar^T Abar = I_C,

whose optimum is Z_n = Q_n^T Abar and Abar = the top-C eigenvectors of M = sum_n Q_n Q_n^T
(the objective equals N*C - trace(Abar^T M Abar)). `cobe_fit` solves this exactly by eigendecomposition;
`cobe_als` is the paper's alternating update (Algorithm 2: P = sum_n Q_n Z_n, Abar = polar factor of P,
Z_n = Q_n^T Abar), kept as an independent reference for tests.

The individual part of a block is Y_n - Abar Abar^T Y_n (paper Eq. 40).
"""

import numpy as np


def block_basis(Y, rank):
    """Orthonormal (D x rank) basis of Y's top-`rank` left singular vectors."""
    Y = np.asarray(Y, float)
    if not 0 < rank < min(Y.shape):
        raise ValueError(f"rank must satisfy 0 < rank < min(D, J) = {min(Y.shape)}, got {rank}")
    U, _, _ = np.linalg.svd(Y, full_matrices=False)
    return U[:, :rank]


def cobe_fit(blocks, n_common, rank):
    """Common basis Abar (D x n_common, orthonormal columns) of `blocks` (iterable of D x J_n arrays).

    Returns (Abar, commonness): commonness[c] = mean_n ||Q_n^T a_c||^2 in [0, 1], 1 meaning a_c lies in
    every block's rank-`rank` subspace (the paper's per-component error is N * (1 - commonness))."""
    M, n = None, 0
    for Y in blocks:
        Q = block_basis(Y, rank)
        M = Q @ Q.T if M is None else M + Q @ Q.T
        n += 1
    if n == 0:
        raise ValueError("no blocks")
    if n_common == 0:
        return np.zeros((M.shape[0], 0)), np.zeros(0)
    w, V = np.linalg.eigh(M)
    order = np.argsort(w)[::-1][:n_common]
    return V[:, order], w[order] / n


def cobe_als(blocks, n_common, rank, n_iter=500, tol=1e-12, seed=0):
    """Reference implementation of the paper's COBEc alternating update (for tests)."""
    Qs = [block_basis(Y, rank) for Y in blocks]
    rng = np.random.default_rng(seed)
    Z = [rng.standard_normal((Q.shape[1], n_common)) for Q in Qs]
    prev = np.inf
    for _ in range(n_iter):
        P = sum(Q @ z for Q, z in zip(Qs, Z))
        E, _, Vt = np.linalg.svd(P, full_matrices=False)
        A = E @ Vt
        Z = [Q.T @ A for Q in Qs]
        f = sum(np.sum((Q @ z - A) ** 2) for Q, z in zip(Qs, Z))
        if prev - f < tol:
            break
        prev = f
    return A


def cobe_remove(Y, Abar):
    """Individual part of a (D x J) block: Y - Abar Abar^T Y. Abar with 0 columns returns Y unchanged."""
    Y = np.asarray(Y, float)
    return Y - Abar @ (Abar.T @ Y)
