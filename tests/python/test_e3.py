"""Tests for the leave-one-family-out experiment (E3)."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from sentinelml.data.table import FlowTable  # noqa: E402
from sentinelml.experiments.e3 import (  # noqa: E402
    HEADLINE,
    PAYLOAD_FEATURE,
    apply_attempt_policy,
    family_labels,
    format_pairs,
    format_results,
    run_pairs,
    run_unseen,
)

FEATURES = ["volume", "url_length", PAYLOAD_FEATURE]
LABELS = {"Benign": 0, "DoS-Hulk": 1, "DDoS": 2, "WebAttack-XSS": 3, "Heartbleed": 4}


def _splits(n: int = 300, seed: int = 0) -> dict[str, FlowTable]:
    """Floods share a signature (high volume); web attacks have their own.

    Half of the web attacks carry no payload. Heartbleed exists only in train.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for split in ("train", "val", "test"):
        names = [k for k in LABELS if k != "Heartbleed" or split == "train"]
        parts, labels = [], []
        for name in names:
            count = 5 if name == "Heartbleed" else n
            X = rng.normal(size=(count, 3)).astype(np.float32)
            X[:, 2] = 100
            if name in ("DoS-Hulk", "DDoS"):
                X[:, 0] += 12
            if name == "WebAttack-XSS":
                X[:, 1] += 12
                X[: count // 2, 2] = 0
            parts.append(X)
            labels += [name] * count
        out[split] = FlowTable(FEATURES, np.concatenate(parts), np.array(labels))
    return out


def _logreg():
    from sentinelml.models.zoo import SklearnLogisticRegression

    return SklearnLogisticRegression()


class Spy:
    """Records what it was fitted on; scores by the first feature."""

    default_threshold = 0.0
    uses_attack_labels = True
    log: list[tuple[np.ndarray, np.ndarray]] = []

    def fit(self, X, y):
        type(self).log.append((np.array(X), np.array(y)))

    def attack_scores(self, X):
        return np.asarray(X)[:, 0]


def test_lookalike_family_is_caught_and_a_novel_one_is_missed():
    results = {r.family: r for r in run_unseen(_splits(), {"lr": _logreg})}
    assert set(results) == {"DoS", "DDoS", "WebAttack", "Heartbleed"}
    for family in ("DoS", "DDoS", "WebAttack"):
        assert results[family].seen.recall[HEADLINE] > 0.99
        assert results[family].seen.budget_recall > 0.99
    # DDoS teaches the model what DoS looks like; nothing teaches it web attacks. They
    # are not missed completely, because no fitted weight is exactly zero.
    assert results["DoS"].unseen.recall[HEADLINE] > 0.99
    assert results["WebAttack"].unseen.recall[HEADLINE] < 0.5
    assert results["WebAttack"].unseen.budget_recall <= results["WebAttack"].unseen.recall[HEADLINE]
    assert results["WebAttack"].recall_by_label["WebAttack-XSS"] < 0.5
    assert results["WebAttack"].unseen.auc < 0.9 < results["DoS"].unseen.auc


def test_held_out_family_never_reaches_training():
    splits = _splits(n=20)
    # Tag every row with its label id so leaked rows can be recognised.
    for table in splits.values():
        table.X[:, 1] = [LABELS[label] for label in table.y]
    Spy.log = []
    results = run_unseen(splits, {"spy": Spy})
    control, *held_out = Spy.log
    assert set(control[0][:, 1]) == set(LABELS.values())
    ids = {"DoS": 1, "DDoS": 2, "WebAttack": 3, "Heartbleed": 4}
    for result, (X, y) in zip(results, held_out, strict=True):
        assert set(X[:, 1]) == set(LABELS.values()) - {ids[result.family]}
        assert ((y == "benign") == (X[:, 1] == 0)).all()


def test_thresholds_come_from_benign_validation_flows_only():
    splits = _splits(n=1000)
    # Attacks in validation score far above anything benign. If they influenced the
    # threshold, almost no benign flow would be flagged.
    splits["val"].X[splits["val"].y != "Benign", 0] = 1e6
    result = run_unseen(splits, {"spy": Spy})[0]
    assert 0.002 < result.benign_fpr[HEADLINE] < 0.03
    assert result.benign_fpr["0.1% FPR"] <= result.benign_fpr[HEADLINE]


def test_family_without_test_flows_is_scored_on_its_training_flows():
    result = next(r for r in run_unseen(_splits(), {"lr": _logreg}) if r.family == "Heartbleed")
    assert result.seen is None and result.unseen is None
    assert result.unseen_all.n == 5
    assert "Heartbleed" in format_results([result])


def test_counts_cover_every_split_and_payload_flows():
    result = next(r for r in run_unseen(_splits(n=40), {"lr": _logreg}) if r.family == "WebAttack")
    assert (result.unseen.n, result.unseen_all.n, result.unseen_payload.n) == (40, 120, 60)


def test_payload_column_can_be_left_out_of_training():
    results = run_unseen(_splits(n=40), {"spy": Spy}, features=["volume"])
    assert Spy.log[-1][0].shape[1] == 1
    assert next(r for r in results if r.family == "WebAttack").unseen_payload.n == 60


def test_model_that_ignores_attacks_is_fitted_once():
    class Unsupervised(Spy):
        uses_attack_labels = False
        log = []

    results = run_unseen(_splits(n=20), {"u": Unsupervised})
    assert len(Unsupervised.log) == 1
    assert all(r.seen == r.unseen for r in results)


def test_fit_rows_limits_training_but_not_evaluation():
    splits = _splits(n=40)
    keep = np.arange(len(splits["train"].y)) % 2 == 0
    Spy.log = []
    result = run_unseen(splits, {"spy": Spy}, fit_rows=keep)[0]
    assert len(Spy.log[0][0]) == keep.sum()
    assert result.unseen_all.n == 120


def test_pairs_show_which_known_family_covers_which_unknown_one():
    matrix = run_pairs(_splits(), _logreg)
    assert matrix["DDoS"]["DoS"] > 0.99 and matrix["DoS"]["DDoS"] > 0.99
    assert matrix["DDoS"]["WebAttack"] < 0.1 and matrix["WebAttack"]["DoS"] < 0.1
    assert "Heartbleed" not in matrix["Heartbleed"]  # no test flows left to score
    assert "WebAttack" in format_pairs(matrix)


def test_needs_two_families_and_known_labels():
    splits = _splits(n=10)
    one = {
        s: FlowTable(t.feature_names, t.X[m], t.y[m])
        for s, t in splits.items()
        for m in [np.isin(t.y, ["Benign", "DDoS"])]
    }
    with pytest.raises(ValueError, match="two attack families"):
        run_unseen(one, {"spy": Spy})
    with pytest.raises(KeyError):
        family_labels(np.array(["Benign", "Ransomware"]))


def test_attempt_policy_exempts_scans_and_benign_flows():
    labels = ["Benign", "PortScan", "Infiltration-PortScan", "WebAttack-XSS", "WebAttack-XSS"]
    X = np.array([[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 10]], dtype=np.float32)
    table = FlowTable(FEATURES, X, np.array(labels))
    assert apply_attempt_policy(table, "attack") is table
    dropped = apply_attempt_policy(table, "drop")
    assert dropped.X[:, 0].tolist() == [1, 2, 3, 5]
    assert dropped.y.tolist() == labels[:3] + ["WebAttack-XSS"]
    relabelled = apply_attempt_policy(table, "benign")
    assert relabelled.y.tolist() == labels[:3] + ["Benign", "WebAttack-XSS"]
    assert table.y.tolist() == labels  # the input is untouched
    with pytest.raises(ValueError, match="policy"):
        apply_attempt_policy(table, "ignore")


def test_families_limits_what_is_held_out():
    results = run_unseen(_splits(n=20), {"spy": Spy}, families=["DDoS"])
    assert [r.family for r in results] == ["DDoS"]
    with pytest.raises(ValueError, match="no such attack family"):
        run_unseen(_splits(n=20), {"spy": Spy}, families=["Ransomware"])
