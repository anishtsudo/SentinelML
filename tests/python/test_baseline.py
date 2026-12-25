"""Tests for the baseline classifiers (sentinelml.models.baseline)."""

from __future__ import annotations

import pytest

from sentinelml.models.baseline import (
    Classifier,
    ConstantClassifier,
    MostFrequentClassifier,
    NotFittedError,
)


def test_most_frequent_predicts_majority() -> None:
    X = [[0.0], [1.0], [2.0], [3.0]]
    y = ["benign", "benign", "attack", "benign"]
    model = MostFrequentClassifier().fit(X, y)
    assert model.predict([[9.0], [9.0]]) == ["benign", "benign"]


def test_most_frequent_tie_break_is_first_seen() -> None:
    # 'attack' and 'benign' tie at 2 each; 'attack' appears first -> wins.
    y = ["attack", "benign", "attack", "benign"]
    model = MostFrequentClassifier().fit([[0.0]] * 4, y)
    assert model.predict([[0.0]]) == ["attack"]


def test_most_frequent_predict_count_matches_input() -> None:
    model = MostFrequentClassifier().fit([[0.0]], ["x"])
    assert model.predict([[1.0]] * 5) == ["x"] * 5


def test_most_frequent_empty_fit_raises() -> None:
    with pytest.raises(ValueError, match="empty labels"):
        MostFrequentClassifier().fit([], [])


def test_predict_before_fit_raises() -> None:
    with pytest.raises(NotFittedError):
        MostFrequentClassifier().predict([[0.0]])


def test_constant_classifier() -> None:
    model = ConstantClassifier("attack").fit([[0.0]], ["benign"])
    assert model.predict([[1.0], [2.0], [3.0]]) == ["attack", "attack", "attack"]


def test_baselines_satisfy_classifier_protocol() -> None:
    assert isinstance(MostFrequentClassifier(), Classifier)
    assert isinstance(ConstantClassifier("x"), Classifier)


def test_fit_returns_self_for_chaining() -> None:
    model = MostFrequentClassifier()
    assert model.fit([[0.0]], ["a"]) is model
