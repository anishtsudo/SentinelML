"""Tests for the scikit-learn / XGBoost model zoo.

Skipped entirely when the scientific stack is not installed (the stdlib-only
path), so this file is safe to collect under any interpreter.
"""

from __future__ import annotations

import pytest

pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from sentinelml.models.baseline import Classifier  # noqa: E402
from sentinelml.models.metrics import classification_report  # noqa: E402


def _separable() -> tuple[list[list[float]], list[str]]:
    """Two well-separated clusters on different scales; binary benign/attack."""
    X: list[list[float]] = []
    y: list[str] = []
    for i in range(40):
        X.append([float(i % 5), 1000.0 + i, -3.0 + i * 0.1])
        y.append("benign")
    for i in range(40):
        X.append([20.0 + float(i % 5), 6000.0 + i, 50.0 + i * 0.1])
        y.append("attack")
    return X, y


def _supervised_models():
    from sentinelml.models.zoo import MLP, RandomForest, SklearnLogisticRegression

    models = [
        ("sklearn_logreg", SklearnLogisticRegression(max_iter=500)),
        ("random_forest", RandomForest(n_estimators=25)),
        ("mlp", MLP(epochs=60, batch_size=16)),
    ]
    try:
        from sentinelml.models.zoo import XGBoost

        models.append(("xgboost", XGBoost(n_estimators=25, max_depth=3)))
    except ImportError:  # xgboost optional relative to the rest of the stack
        pass
    return models


@pytest.mark.parametrize("name_model", _supervised_models(), ids=lambda nm: nm[0])
def test_supervised_model_learns_separable(name_model) -> None:
    _, model = name_model
    assert isinstance(model, Classifier)
    X, y = _separable()
    model.fit(X, y)
    preds = model.predict(X)
    assert set(preds) <= {"benign", "attack"}
    report = classification_report(y, preds, labels=["attack", "benign"])
    assert report.accuracy == 1.0  # trivially separable


def test_predictions_are_strings_in_label_space() -> None:
    from sentinelml.models.zoo import RandomForest

    X, y = _separable()
    preds = RandomForest(n_estimators=10).fit(X, y).predict(X[:5])
    assert all(isinstance(p, str) for p in preds)


def test_isolation_forest_detects_attacks() -> None:
    from sentinelml.models.zoo import IsolationForest

    X, y = _separable()
    model = IsolationForest(benign_label="benign", n_estimators=50).fit(X, y)
    assert isinstance(model, Classifier)
    preds = model.predict(X)
    report = classification_report(y, preds, labels=["attack", "benign"])
    # Benign-trained anomaly detector should recover most attacks and keep benign.
    attack_recall = next(c.recall for c in report.per_class if c.label == "attack")
    assert attack_recall >= 0.8


def test_isolation_forest_requires_attack_label() -> None:
    from sentinelml.models.zoo import IsolationForest

    X = [[0.0, 1.0], [1.0, 2.0]]
    y = ["benign", "benign"]
    with pytest.raises(ValueError, match="non-benign"):
        IsolationForest().fit(X, y)


def test_predict_before_fit_raises() -> None:
    from sentinelml.models.zoo import SklearnLogisticRegression

    with pytest.raises(RuntimeError, match="fitted"):
        SklearnLogisticRegression().predict([[1.0, 2.0, 3.0]])
