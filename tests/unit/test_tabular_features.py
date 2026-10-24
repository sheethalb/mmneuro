import numpy as np

from mm_neuro.features.tabular import Covariates, OneHot
from mm_neuro.models.baselines import TrainMean


def test_covariates_raw_columns_and_indicator():
    c = Covariates(columns=["age", {"column": "sex", "equals": 2}])
    assert c.requires == ["age", "sex"]
    assert list(c.transform_checked({"age": 30.0, "sex": 2})) == [30.0, 1.0]
    assert list(c.transform_checked({"age": 7.5, "sex": 1})) == [7.5, 0.0]
    assert c.feature_names() == ["age", "sex==2"]


def test_onehot_learns_categories_only_from_fitted_subjects():
    oh = OneHot(column="site")
    try:
        oh.transform_checked({"site": "A"})
        raise AssertionError("transform before fit must raise")
    except RuntimeError:
        pass
    oh.fit([{"site": "B"}, {"site": "A"}, {"site": "B"}])
    assert oh.categories == ["A", "B"]
    assert list(oh.transform_checked({"site": "B"})) == [0.0, 1.0]
    assert list(oh.transform_checked({"site": "C"})) == [0.0, 0.0]  # unseen (e.g. held-out) site


def test_train_mean_includes_validation_by_default():
    m = TrainMean().fit(np.zeros((2, 1)), np.array([1.0, 3.0]), np.zeros((2, 1)), np.array([5.0, 7.0]))
    assert np.allclose(m.predict(np.zeros((3, 1))), 4.0)
    m = TrainMean(include_val=False).fit(np.zeros((2, 1)), np.array([1.0, 3.0]), np.zeros((2, 1)), np.array([5.0, 7.0]))
    assert np.allclose(m.predict(np.zeros((1, 1))), 2.0)
