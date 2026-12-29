"""Tests for score-based metrics, the numpy table loader and the zoo's attack scores."""

from __future__ import annotations

import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from sentinelml.data.table import FlowTable, load_tables  # noqa: E402
from sentinelml.models.dataset import load_split  # noqa: E402
from sentinelml.models.scoring import (  # noqa: E402
    BUDGETS,
    budget_thresholds,
    recall_at,
    roc_auc,
    roc_auc_interval,
    serving_threshold,
    threshold_at_fpr,
)


def test_threshold_never_exceeds_the_false_positive_budget():
    scores = np.arange(1000) / 1000
    assert (scores > threshold_at_fpr(scores, 0.01)).mean() == pytest.approx(0.01)
    tied = np.array([0.0] * 90 + [0.5] * 10)  # a tie wider than the budget
    assert (tied > threshold_at_fpr(tied, 0.05)).mean() <= 0.05


def test_budget_thresholds_are_the_single_thresholds_in_one_go():
    benign = np.random.default_rng(1).normal(size=20_000).round(3)  # rounding creates ties
    thresholds = budget_thresholds(benign)
    assert thresholds.tolist() == [threshold_at_fpr(benign, fpr) for fpr in BUDGETS]
    assert (BUDGETS[0], BUDGETS[-1]) == pytest.approx((1e-4, 1e-2))
    # A flow exactly on a threshold is not flagged.
    assert recall_at(np.array([1.0, 2.0]), np.array([0.0, 1.0, 2.0, 3.0])).tolist() == [0.5, 0.25]


def test_serving_threshold_flags_the_same_flows_but_sits_on_none():
    rng = np.random.default_rng(3)
    scores = rng.normal(size=5000).round(2).astype(np.float32)  # rounding creates ties
    for fpr in (0.001, 0.01, 0.2):
        chosen, serving = threshold_at_fpr(scores, fpr), serving_threshold(scores, fpr)
        assert ((scores > serving) == (scores > chosen)).all()
        assert (scores > serving).any()
        assert not (scores == np.float32(serving)).any()
        assert serving == float(np.float32(serving))  # survives being stored as float32


def test_serving_threshold_with_nothing_above_it():
    scores = np.zeros(10, np.float32)  # any alert would flag every flow
    assert serving_threshold(scores, 0.01) == 0.0
    # Neighbouring floats leave no room between them; the budget must still hold.
    low = np.float32(1.0)
    scores = np.array([low] * 99 + [np.nextafter(low, np.float32(2.0))], np.float32)
    assert (scores > serving_threshold(scores, 0.01)).mean() <= 0.01


def test_roc_auc_matches_sklearn_with_ties():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    is_attack = rng.random(500) < 0.3
    scores = np.round(rng.random(500) + 0.3 * is_attack, 1)  # rounding creates ties
    expected = roc_auc_score(is_attack, scores)
    auc, (low, high) = roc_auc_interval(scores, is_attack)
    assert auc == pytest.approx(expected)
    assert roc_auc(scores[is_attack], scores[~is_attack]) == pytest.approx(expected)
    assert low < auc < high


def _write_split(out, split, rows, labels):
    np.asarray(rows, dtype="<f4").tofile(out / f"{split}.f32")
    (out / f"{split}.labels").write_text("".join(f"{label}\n" for label in labels))


def test_tables_match_the_stdlib_loader(tmp_path):
    manifest = {"feature_names": ["a", "b"], "n_features": 2}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    for i, split in enumerate(("train", "val", "test")):
        _write_split(tmp_path, split, [[i, 0.5], [2.0, -i]], ["Benign", "DoS-Hulk"])
    tables = load_tables(tmp_path)
    for split, table in tables.items():
        reference = load_split(tmp_path, split)
        assert table.feature_names == reference.feature_names
        assert table.X.tolist() == reference.X
        assert table.y.tolist() == reference.y

    _write_split(tmp_path, "val", [[1, 2]], ["Benign", "Benign"])
    with pytest.raises(ValueError, match="val: 1 feature rows but 2 labels"):
        load_tables(tmp_path)


def test_selecting_every_feature_does_not_copy():
    table = FlowTable(["a", "b"], np.zeros((3, 2), np.float32), np.array(["Benign"] * 3))
    assert table.select(["a", "b"]) is table
    assert table.select(["b"]).X.shape == (3, 1)


def test_attack_scores_agree_with_predictions():
    from sentinelml.models.zoo import (
        MLP,
        IsolationForest,
        RandomForest,
        SklearnLogisticRegression,
        XGBoost,
    )

    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 3))
    y = np.where(X[:, 0] > 0, "attack", "benign")
    for model in (
        SklearnLogisticRegression(),
        RandomForest(n_estimators=11),  # odd, so no 50/50 ties
        XGBoost(),
        MLP(epochs=20, batch_size=32),
        IsolationForest(n_estimators=25),
    ):
        model.fit(X, y)
        predicted = np.array(model.predict(X)) == "attack"
        assert ((model.attack_scores(X) > model.default_threshold) == predicted).all()
        assert 0 < predicted.sum() < len(X)


def test_attack_scores_do_not_saturate_on_confident_rows():
    """Regression: probabilities round to 1.0, which tied every confident attack."""
    from sentinelml.models.zoo import SklearnLogisticRegression, XGBoost

    X = np.concatenate([np.linspace(-1, 0, 200), np.linspace(1, 2, 200)])[:, None]
    y = np.array(["benign"] * 200 + ["attack"] * 200)
    model = SklearnLogisticRegression()
    model.fit(X, y)
    extreme = np.array([[200.0], [400.0], [800.0]])
    assert (model._model.predict_proba(extreme)[:, 0] == 1.0).all()  # what used to be ranked
    assert (np.diff(model.attack_scores(extreme)) > 0).all()

    with pytest.raises(ValueError, match="binary"):
        multi = XGBoost(n_estimators=2)
        multi.fit(X, np.array(["a"] * 100 + ["attack"] * 100 + ["benign"] * 200))
        multi.attack_scores(X)
