import numpy as np
import statsmodels.api as sm

from mm_neuro.features.ignition import event_integration, event_onsets, longest_uncensored_run, node_ignition
from mm_neuro.group_comparison import freedman_lane


def test_longest_uncensored_run():
    censor = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0], bool)
    assert longest_uncensored_run(censor) == (4, 7)
    assert longest_uncensored_run(np.ones(5, bool)) == (0, 0)


def test_event_onsets_and_integration():
    x = np.zeros((10, 3))
    x[4, :2] = 5.0  # nodes 0 and 1 cross mean + 1 SD at t=4, node 2 never
    on = event_onsets(x)
    assert on[4, 0] and on[4, 1] and not on[:, 2].any()
    integ = event_integration(on)
    assert np.isclose(integ[4], 2 / 3) and np.isclose(integ[0], 1 / 3)


def test_node_ignition_needs_min_events():
    on = np.zeros((30, 2), bool)
    on[[0, 10, 20], 0] = True
    ign, meta, n = node_ignition(on, np.linspace(0, 1, 30), window=4, min_events=3)
    assert n[0] == 3 and np.isnan(ign[1])
    assert np.isclose(ign[0], np.mean([np.linspace(0, 1, 30)[o + 3] for o in (0, 10, 20)]))


def test_freedman_lane_t_matches_ols():
    rng = np.random.default_rng(0)
    n = 80
    C = np.column_stack([np.ones(n), rng.normal(size=(n, 2))])
    g = (rng.uniform(size=n) > 0.5).astype(float)
    Y = rng.normal(size=(n, 3)) + 0.5 * g[:, None]
    t, p = freedman_lane(Y, C, g, 200, seed=0)
    for j in range(3):
        assert np.isclose(t[j], sm.OLS(Y[:, j], np.column_stack([C, g])).fit().tvalues[-1])
    assert ((p > 0) & (p <= 1)).all()
