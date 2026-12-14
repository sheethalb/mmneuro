import numpy as np
import pytest

from mm_neuro.models.baselines import RidgeABIDE


def _data(p=12, n=90, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = X[:, 0] - 0.5 * X[:, -1] + rng.normal(scale=0.5, size=n)
    return X[:60], y[:60], X[60:75], y[60:75], X[75:]


def test_no_block_sizes_is_unchanged_behaviour():
    Xtr, ytr, Xva, yva, Xte = _data()
    a = RidgeABIDE(alpha_grid=[1.0, 10.0]).fit(Xtr, ytr, Xva, yva).predict(Xte)
    b = RidgeABIDE(alpha_grid=[1.0, 10.0], block_sizes=[]).fit(Xtr, ytr, Xva, yva).predict(Xte)
    np.testing.assert_array_equal(a, b)


def test_equal_blocks_equal_a_rescaled_alpha():
    # two blocks of 6: every column is scaled by 1/sqrt(6), i.e. plain ridge with alpha*6
    Xtr, ytr, Xva, yva, Xte = _data()
    blk = RidgeABIDE(alpha_grid=[2.0], block_sizes=[6]).fit(Xtr, ytr, Xva, yva).predict(Xte)
    plain = RidgeABIDE(alpha_grid=[12.0]).fit(Xtr, ytr, Xva, yva).predict(Xte)
    np.testing.assert_allclose(blk, plain, rtol=1e-10, atol=1e-10)


def test_block_weights_and_bad_sizes():
    m = RidgeABIDE(block_sizes=[2, 1])
    np.testing.assert_allclose(m._weights(7), [0.5] * 4 + [2 ** -0.5] * 2 + [1.0])
    with pytest.raises(ValueError):
        m._weights(2)
