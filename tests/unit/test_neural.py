import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from mm_neuro.datasets.manifest import edge_validity_mask  # noqa: E402
from mm_neuro.models.neural import NeuralClassifier, NeuralRegressor  # noqa: E402
from mm_neuro.runner import seed_mean  # noqa: E402

N_ROIS = 8


def _inputs(n, rng, dropped=()):
    """[FC zeroed by mask, mask] rows; subject i drops the parcels in dropped[i] (1-indexed)."""
    rows = []
    for i in range(n):
        mask = edge_validity_mask(list(dropped[i]) if i < len(dropped) else [], n_rois=N_ROIS).astype(np.float32)
        fc = rng.normal(size=mask.size).astype(np.float32)
        rows.append(np.concatenate([fc * mask, mask]))
    return np.stack(rows)


def _cfg(**kw):
    return dict(encoder={"name": "fc_mlp", "d_embed": 4, "hidden": [8], "dropout": 0.0},
                decoder={"hidden": [4], "dropout": 0.0},
                train={"batch_size": 4, "lr": 0.01, "weight_decay": 0.0, "epochs": 3, "patience": 2,
                       "huber_delta": 1.0}, **kw)


def test_parcel_validity_is_read_back_from_the_edge_mask():
    X = _inputs(3, np.random.default_rng(0), dropped=[(2,), (), (1, 8)])
    _, valid, _ = NeuralRegressor(**_cfg())._split(X)
    assert valid.shape == (3, N_ROIS)
    assert list(np.where(~valid[0])[0] + 1) == [2]
    assert valid[1].all()
    assert list(np.where(~valid[2])[0] + 1) == [1, 8]


def test_train_dropout_only_removes_valid_parcels_and_keeps_fc_masked():
    rng = np.random.default_rng(1)
    X = _inputs(2, rng, dropped=[(3,)])
    m = NeuralRegressor(**_cfg(train_dropout_n_parcels=2))
    items = m._items(X, np.zeros((2, 1), np.float32), fit=True, rng=np.random.default_rng(0))
    x = items[0]["x"].numpy()
    n_edges = X.shape[1] // 2
    mask = x[n_edges:]
    assert mask.sum() < X[0, n_edges:].sum()  # two more parcels dropped
    assert np.all(mask <= X[0, n_edges:])  # never re-enables an edge
    assert np.array_equal(x[:n_edges], X[0, :n_edges] * mask)


def test_regressor_and_classifier_fit_predict_shapes_and_seed_determinism():
    rng = np.random.default_rng(2)
    X, Xv, Xt = _inputs(12, rng), _inputs(6, rng), _inputs(5, rng)
    y = rng.normal(size=(12, 2)).astype(np.float32)
    p1 = NeuralRegressor(**_cfg(seed=7)).fit(X, y, Xv, y[:6]).predict(Xt)
    p2 = NeuralRegressor(**_cfg(seed=7)).fit(X, y, Xv, y[:6]).predict(Xt)
    assert p1.shape == (5, 2) and np.array_equal(p1, p2)
    lab = (np.arange(12) % 2).astype(np.float32)
    p = NeuralClassifier(**_cfg(seed=7)).fit(X, lab, Xv, lab[:6]).predict(Xt)
    assert p.shape == (5, 1) and np.all((p > 0) & (p < 1))


def test_covariates_are_zscored_on_train_unless_binary():
    rng = np.random.default_rng(3)
    X = np.hstack([_inputs(4, rng), np.array([[60, 1], [70, 0], [80, 1], [90, 0]], np.float32)])
    m = NeuralRegressor(**_cfg(n_covariates=2))
    items = m._items(X, np.zeros((4, 1), np.float32), fit=True)
    cov = np.stack([items[i]["covariates"].numpy() for i in range(4)])
    assert abs(cov[:, 0].mean()) < 1e-6 and abs(cov[:, 0].std() - 1) < 1e-6  # float32
    assert list(cov[:, 1]) == [1, 0, 1, 0]


def test_seed_mean_averages_seeds_within_each_group():
    pg = pd.DataFrame({"target": ["t"] * 4, "group": ["fold0", "fold0", "fold1", "fold1"],
                       "seed": [1, 2, 1, 2], "level": [None] * 4, "n": [10] * 4, "r2": [0.1, 0.3, 0.5, 0.7]})
    out = seed_mean(pg)
    assert list(out["group"]) == ["fold0", "fold1"]
    assert np.allclose(out["r2"], [0.2, 0.6]) and "seed" not in out
