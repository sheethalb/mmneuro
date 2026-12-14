import numpy as np
import pytest

from mm_neuro.cobe import block_basis, cobe_als, cobe_fit, cobe_remove


def subspace_angle_deg(A, B):
    s = np.linalg.svd(A.T @ B, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s.min(), -1, 1)))


def planted(n=40, D=50, C=2, R=8, T=120, noise=0.05, seed=1):
    """Blocks sharing a C-dim common spatial subspace plus (R-C) block-specific directions."""
    rng = np.random.default_rng(seed)
    A, _ = np.linalg.qr(rng.standard_normal((D, C)))
    blocks = []
    for _ in range(n):
        Ai, _ = np.linalg.qr(rng.standard_normal((D, R - C)))
        Ai -= A @ (A.T @ Ai)
        Ai, _ = np.linalg.qr(Ai)
        S = np.hstack([A, Ai]) @ (rng.standard_normal((R, T)) * 3) + noise * rng.standard_normal((D, T))
        blocks.append(S)
    return A, blocks


def test_recovers_planted_common_subspace():
    A, blocks = planted()
    Abar, common = cobe_fit(blocks, n_common=2, rank=8)
    assert subspace_angle_deg(A, Abar) < 5
    assert np.allclose(Abar.T @ Abar, np.eye(2), atol=1e-10)
    assert common.min() > 0.95


def test_eigen_solution_matches_paper_als():
    A, blocks = planted(seed=3)
    Abar, _ = cobe_fit(blocks, n_common=2, rank=8)
    Aals = cobe_als(blocks, n_common=2, rank=8)
    assert subspace_angle_deg(Abar, Aals) < 1e-3


def test_sequential_equals_joint():
    # Kashyap et al.: C=1 applied twice ~ C=2 applied once
    A, blocks = planted(seed=5)
    a1, _ = cobe_fit(blocks, 1, 8)
    resid = [cobe_remove(Y, a1) for Y in blocks]
    a2, _ = cobe_fit(resid, 1, 7)
    joint, _ = cobe_fit(blocks, 2, 8)
    assert subspace_angle_deg(np.hstack([a1, a2]), joint) < 5


def test_remove_is_orthogonal_and_c0_identity():
    _, blocks = planted(seed=7)
    Abar, _ = cobe_fit(blocks, 2, 8)
    Y = blocks[0]
    assert np.abs(Abar.T @ cobe_remove(Y, Abar)).max() < 1e-9
    A0, c0 = cobe_fit(blocks, 0, 8)
    assert A0.shape == (50, 0) and len(c0) == 0
    assert np.array_equal(cobe_remove(Y, A0), Y)


def test_rank_must_be_below_min_dim():
    with pytest.raises(ValueError):
        block_basis(np.ones((10, 5)), 5)
    assert block_basis(np.random.default_rng(0).standard_normal((10, 5)), 4).shape == (10, 4)
