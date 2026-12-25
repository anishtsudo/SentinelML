"""Tests for the CIC-UNSW-NB15 loader and the cross-dataset experiment (E5)."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from sentinelml.data.unsw import (  # noqa: E402
    FlowTable,
    drop_duplicates,
    load_unsw,
    stratified_split,
)
from sentinelml.experiments.e5 import (  # noqa: E402
    evaluate,
    pool,
    roc_auc_interval,
    run_cross,
    threshold_at_fpr,
)


def _table(rows, labels, names=("a", "b")) -> FlowTable:
    return FlowTable(list(names), np.array(rows, dtype=np.float32), np.array(labels))


def test_load_maps_class_ids_and_strips_headers(tmp_path):
    (tmp_path / "Data.csv").write_text(" a,b \n1,2.5\n3,4\n")
    (tmp_path / "Lable.csv").write_text("Label\n0\n9\n")
    table = load_unsw(tmp_path)
    assert table.feature_names == ["a", "b"]
    assert table.X.dtype == np.float32
    assert table.y.tolist() == ["Benign", "Worms"]


@pytest.mark.parametrize("labels", ["0\n", "0\n10\n", "0\n-1\n"])
def test_load_rejects_misaligned_or_unknown_labels(tmp_path, labels):
    (tmp_path / "Data.csv").write_text("a,b\n1,2\n3,4\n")
    (tmp_path / "Lable.csv").write_text("Label\n" + labels)
    with pytest.raises(ValueError):
        load_unsw(tmp_path)


def test_duplicates_keep_first_and_conflicts_are_dropped_entirely():
    table = _table(
        [[1, 1], [2, 2], [1, 1], [3, 3], [2, 2], [0.0, 5], [-0.0, 5]],
        ["Benign", "DoS", "Benign", "Benign", "Benign", "DoS", "DoS"],
    )
    clean = drop_duplicates(table)
    # [2,2] is both DoS and Benign, so both rows go; -0.0 and 0.0 are the same value.
    assert clean.X.tolist() == [[1, 1], [3, 3], [0, 5]]
    assert clean.y.tolist() == ["Benign", "Benign", "DoS"]


def test_split_is_stratified_disjoint_complete_and_repeatable():
    table = _table([[i, 0] for i in range(150)], ["Benign"] * 100 + ["DoS"] * 50)
    parts = stratified_split(table, seed=3)
    assert {k: (v.y == "DoS").sum() for k, v in parts.items()} == {
        "train": 30,
        "val": 10,
        "test": 10,
    }
    ids = np.concatenate([p.X[:, 0] for p in parts.values()])
    assert sorted(ids.tolist()) == list(range(150))
    again = stratified_split(table, seed=3)
    assert all((parts[k].X == again[k].X).all() for k in parts)


def test_select_reorders_and_rejects_unknown_features():
    table = _table([[1, 2]], ["Benign"])
    assert table.select(["b", "a"]).X.tolist() == [[2, 1]]
    with pytest.raises(KeyError):
        table.select(["c"])
    with pytest.raises(ValueError):
        pool(table, table.select(["b", "a"]))


def test_threshold_never_exceeds_the_false_positive_budget():
    scores = np.arange(1000) / 1000
    assert (scores > threshold_at_fpr(scores, 0.01)).mean() == pytest.approx(0.01)
    tied = np.array([0.0] * 90 + [0.5] * 10)  # a tie wider than the budget
    assert (tied > threshold_at_fpr(tied, 0.05)).mean() <= 0.05


def test_roc_auc_matches_sklearn_with_ties():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    is_attack = rng.random(500) < 0.3
    scores = np.round(rng.random(500) + 0.3 * is_attack, 1)  # rounding creates ties
    auc, (low, high) = roc_auc_interval(scores, is_attack)
    assert auc == pytest.approx(roc_auc_score(is_attack, scores))
    assert low < auc < high


def test_evaluate_uses_the_given_threshold_for_deployed_numbers():
    labels = np.array(["Benign"] * 100 + ["DoS", "DoS", "Worms", "Worms"])
    scores = np.concatenate([np.linspace(0, 0.6, 100), [0.9, 0.4, 0.95, 0.99]])
    result = evaluate(scores, labels, 0.5, model="m", trained_on="a", tested_on="b", n_boot=5)
    assert result.deployed_recall == 0.75
    assert result.recall_by_class == {"DoS": 0.5, "Worms": 1.0}
    assert result.deployed_fpr == pytest.approx((np.linspace(0, 0.6, 100) > 0.5).mean())


def test_run_cross_exposes_a_shortcut_that_does_not_transfer():
    """Attacks sit high on feature 0 in one network and low in the other."""
    from sentinelml.models.zoo import SklearnLogisticRegression

    rng = np.random.default_rng(1)

    def network(sign: float) -> dict[str, FlowTable]:
        out = {}
        for split in ("train", "val", "test"):
            y = np.array(["Benign"] * 200 + ["DoS"] * 200)
            X = rng.normal(size=(400, 2)).astype(np.float32)
            X[200:, 0] += sign * 6
            out[split] = FlowTable(["a", "b"], X, y)
        return out

    results = run_cross(
        {"A": network(1.0), "B": network(-1.0)}, {"lr": SklearnLogisticRegression}, n_boot=5
    )
    auc = {(r.trained_on, r.tested_on): r.roc_auc for r in results}
    assert len(results) == 6
    assert auc["A", "A"] > 0.99 and auc["B", "B"] > 0.99
    assert auc["A", "B"] < 0.05 and auc["B", "A"] < 0.05


def test_attack_scores_agree_with_predictions():
    from sentinelml.models.zoo import RandomForest, SklearnLogisticRegression, XGBoost

    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 3))
    y = np.where(X[:, 0] > 0, "attack", "benign")
    for model in (SklearnLogisticRegression(), RandomForest(n_estimators=11), XGBoost()):
        model.fit(X, y)
        predicted = np.array(model.predict(X)) == "attack"
        assert ((model.attack_scores(X) > 0.5) == predicted).all()
