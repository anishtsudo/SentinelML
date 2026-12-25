"""Tests for the from-scratch logistic regression (stdlib only, synthetic data)."""

from __future__ import annotations

import math

import pytest

from sentinelml.models.baseline import Classifier, NotFittedError
from sentinelml.models.linear import LogisticRegression, _sigmoid
from sentinelml.models.metrics import classification_report


def _separable() -> tuple[list[list[float]], list[str]]:
    """Two well-separated clusters with features on very different scales.

    The second feature is in the thousands, the first in single digits — the
    case standardisation exists to handle. ``benign`` sits low, ``attack`` high.
    """
    X: list[list[float]] = []
    y: list[str] = []
    for i in range(20):
        X.append([float(i % 5), 1000.0 + i])
        y.append("benign")
    for i in range(20):
        X.append([10.0 + float(i % 5), 5000.0 + i])
        y.append("attack")
    return X, y


# -- interface & basic behaviour -------------------------------------------


def test_satisfies_classifier_protocol() -> None:
    assert isinstance(LogisticRegression(), Classifier)


def test_fit_returns_self() -> None:
    model = LogisticRegression()
    X, y = _separable()
    assert model.fit(X, y) is model


def test_predict_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        LogisticRegression().predict([[1.0, 2.0]])


def test_proba_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        LogisticRegression().predict_proba([[1.0, 2.0]])


# -- learning ---------------------------------------------------------------


def test_separates_scaled_data_perfectly() -> None:
    X, y = _separable()
    model = LogisticRegression(learning_rate=0.5, n_iterations=500).fit(X, y)
    preds = model.predict(X)
    report = classification_report(y, preds)
    assert report.accuracy == 1.0
    assert report.macro_f1 == 1.0


def test_proba_in_unit_interval() -> None:
    X, y = _separable()
    model = LogisticRegression().fit(X, y)
    for p in model.predict_proba(X):
        assert 0.0 <= p <= 1.0


def test_proba_orders_classes() -> None:
    # classes_[1] is the positive class; its members should score above 0.5.
    X, y = _separable()
    model = LogisticRegression(learning_rate=0.5, n_iterations=500).fit(X, y)
    neg, pos = model.classes_
    for row, label in zip(X, y, strict=True):
        p = model.predict_proba([row])[0]
        if label == pos:
            assert p >= 0.5
        else:
            assert p < 0.5
    assert {neg, pos} == {"attack", "benign"}


def test_classes_sorted_deterministically() -> None:
    X, y = _separable()
    model = LogisticRegression().fit(X, y)
    # sorted order: "attack" < "benign", so positive class is "benign".
    assert model.classes_ == ("attack", "benign")


def test_deterministic_across_fits() -> None:
    X, y = _separable()
    a = LogisticRegression(learning_rate=0.3, n_iterations=200).fit(X, y)
    b = LogisticRegression(learning_rate=0.3, n_iterations=200).fit(X, y)
    assert a.weights_ == b.weights_
    assert a.bias_ == b.bias_


# -- standardisation --------------------------------------------------------


def test_stores_train_statistics() -> None:
    X, y = _separable()
    model = LogisticRegression().fit(X, y)
    assert len(model._mean) == 2
    assert len(model._scale) == 2
    # Feature 1 mean should be the mean of the raw column.
    col0 = [row[0] for row in X]
    assert model._mean[0] == pytest.approx(sum(col0) / len(col0))


def test_zero_variance_feature_does_not_crash() -> None:
    # Third feature is constant -> variance 0 -> scale forced to 1.0 (no div by 0).
    X = [[0.0, 1.0, 7.0], [1.0, 2.0, 7.0], [5.0, 9.0, 7.0], [6.0, 10.0, 7.0]]
    y = ["a", "a", "b", "b"]
    model = LogisticRegression().fit(X, y)
    assert model._scale[2] == 1.0
    preds = model.predict(X)
    assert len(preds) == 4


# -- regularisation ---------------------------------------------------------


def test_l2_shrinks_weight_norm() -> None:
    X, y = _separable()
    no_reg = LogisticRegression(learning_rate=0.3, n_iterations=300, l2=0.0).fit(X, y)
    reg = LogisticRegression(learning_rate=0.3, n_iterations=300, l2=10.0).fit(X, y)

    def norm(w: list[float]) -> float:
        return math.sqrt(sum(v * v for v in w))

    assert norm(reg.weights_) < norm(no_reg.weights_)


# -- validation -------------------------------------------------------------


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="rows"):
        LogisticRegression().fit([[1.0], [2.0]], ["a"])


def test_empty_fit_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        LogisticRegression().fit([], [])


def test_non_binary_raises() -> None:
    X = [[0.0], [1.0], [2.0]]
    y = ["a", "b", "c"]
    with pytest.raises(ValueError, match="binary"):
        LogisticRegression().fit(X, y)


def test_ragged_rows_raise() -> None:
    X = [[0.0, 1.0], [2.0]]
    y = ["a", "b"]
    with pytest.raises(ValueError, match="same length"):
        LogisticRegression().fit(X, y)


def test_predict_wrong_feature_count_raises() -> None:
    X, y = _separable()
    model = LogisticRegression().fit(X, y)
    with pytest.raises(ValueError, match="features per row"):
        model.predict([[1.0]])  # model expects 2 features


@pytest.mark.parametrize(
    "kwargs",
    [
        {"learning_rate": 0.0},
        {"learning_rate": -1.0},
        {"n_iterations": 0},
        {"l2": -0.5},
    ],
)
def test_invalid_hyperparameters_raise(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        LogisticRegression(**kwargs)


# -- sigmoid helper ---------------------------------------------------------


def test_sigmoid_known_values() -> None:
    assert _sigmoid(0.0) == pytest.approx(0.5)
    assert _sigmoid(100.0) == pytest.approx(1.0)
    assert _sigmoid(-100.0) == pytest.approx(0.0)


def test_sigmoid_no_overflow_on_extremes() -> None:
    # Must not raise OverflowError for large-magnitude inputs.
    assert _sigmoid(1000.0) == pytest.approx(1.0)
    assert _sigmoid(-1000.0) == pytest.approx(0.0)
