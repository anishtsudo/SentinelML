"""Tests for the feature ablations (E6)."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")
pytest.importorskip("xgboost")

from sentinelml.data.table import FlowTable  # noqa: E402
from sentinelml.experiments.e6 import (  # noqa: E402
    BASELINE,
    FINGERPRINTS,
    PORT,
    RESETS,
    STRICTEST,
    new_flows,
    run_ablation,
    variants,
)
from sentinelml.models.zoo import XGBoost  # noqa: E402

NAMES = ["Flow Duration", *PORT, *FINGERPRINTS, *RESETS, "Protocol"]


def _table(rows: list[tuple[float, float, str]]) -> FlowTable:
    """Rows of (Flow Duration, Dst Port, label); everything else is constant."""
    X = np.zeros((len(rows), len(NAMES)), np.float32)
    X[:, 0], X[:, 1] = [r[0] for r in rows], [r[1] for r in rows]
    return FlowTable(NAMES, X, np.array([r[2] for r in rows]))


def test_variants_partition_the_features():
    v = variants(NAMES)
    assert v[BASELINE] == NAMES
    assert v[STRICTEST] == ["Flow Duration", "Protocol"]
    assert not set(v["without resets"]) & set(RESETS)
    assert len(v["only port + TCP stack"]) == 4
    for group in ("port", "port + fingerprints"):
        assert sorted(v[f"without {group}"] + v[f"only {group}"]) == sorted(NAMES)
    with pytest.raises(KeyError, match="Dst Port"):
        variants([n for n in NAMES if n not in PORT])


def test_a_flow_that_differs_only_in_a_dropped_feature_is_not_new():
    train = _table([(1, 80, "Benign"), (0, 21, "PortScan")])
    test = _table([(0, 22, "PortScan"), (5, 22, "PortScan"), (1, 80, "Benign")])
    v = variants(NAMES)
    assert new_flows(train, test, v[BASELINE]).tolist() == [True, True, False]
    assert new_flows(train, test, v["without port"]).tolist() == [False, True, False]


class ByDuration:
    """Scores by the first column it is given."""

    default_threshold = 5.0
    uses_attack_labels = True

    def fit(self, X, y):
        type(self).fitted_on = len(X)

    def attack_scores(self, X):
        return np.asarray(X)[:, 0]


def test_no_splits_means_no_gain_to_share():
    table = _table([(0, 80, "Benign"), (0, 80, "DDoS")] * 20)  # identical apart from the label
    splits = {name: table for name in ("train", "val", "test")}
    result = run_ablation(splits, lambda: XGBoost(n_estimators=2), BASELINE, np.ones(40, bool))
    assert set(result.gain_share.values()) == {0.0}


def test_counts_on_all_and_on_new_flows():
    splits = {
        "train": _table([(0, 1, "Benign"), (9, 1, "DDoS"), (8, 1, "DDoS")]),
        "val": _table([(i / 100, 1, "Benign") for i in range(100)] + [(99, 1, "DDoS")]),
        "test": _table(
            [(0, 1, "Benign"), (6, 1, "Benign"), (7, 1, "DDoS"), (2, 1, "DDoS"), (3, 1, "Bot")]
        ),
    }
    is_new = np.array([True, False, True, True, True])
    rows = np.array([True, True, False])
    result = run_ablation(splits, ByDuration, "without port", is_new, fit_rows=rows)
    assert ByDuration.fitted_on == 2
    every, new = result.all_flows, result.new_flows
    assert (every.attacks, every.benign, every.missed, every.false_alarms) == (3, 2, 2, 1)
    assert (new.attacks, new.benign, new.missed, new.false_alarms) == (3, 1, 2, 0)
    assert every.family_recall == {"Bot": 0.0, "DDoS": 0.5}
    assert every.recall["1% FPR"] == 1.0  # the threshold comes from quiet validation flows
    assert result.n_features == len(NAMES) - 1 and result.gain_share == {}


def test_an_attack_that_only_the_port_gives_away_is_lost_without_it():
    rng = np.random.default_rng(0)

    def table() -> FlowTable:
        benign = [(d, 80, "Benign") for d in rng.normal(size=400)]
        return _table(benign + [(d, 21, "FTP-Patator") for d in rng.normal(size=400)])

    splits = {name: table() for name in ("train", "val", "test")}
    is_new = np.ones(800, bool)
    found = {
        v: run_ablation(splits, lambda: XGBoost(n_estimators=20), v, is_new)
        for v in (BASELINE, "without port", "only port", "without port + fingerprints")
    }
    assert found[BASELINE].all_flows.family_recall == {"BruteForce": 1.0}
    assert found[BASELINE].gain_share["Dst Port"] == pytest.approx(1.0, abs=0.01)
    assert found["only port"].all_flows.pr_auc == 1.0
    for blind in ("without port", "without port + fingerprints"):
        assert found[blind].all_flows.pr_auc < 0.65
