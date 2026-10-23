"""Linear-kernel SVR on FC edges (Hua et al. 2023 / Yang et al. 2025) --
see archs/E4_individualized_svr_arch.md. Single-target, matching both papers.
"""

from sklearn.svm import SVR


def fit_svr(X_train, y_train, C=1.0, kernel="linear"):
    model = SVR(C=C, kernel=kernel)
    model.fit(X_train, y_train)
    return model


def predict_svr(model, X_test):
    return model.predict(X_test)
