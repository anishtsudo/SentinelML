"""Tests for the comparison of our split with random splits."""

from __future__ import annotations

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")

from sentinelml.data.table import SPLITS, FlowTable  # noqa: E402
from sentinelml.experiments.random_split import (  # noqa: E402
    N_FOLDS,
    OURS,
    RANDOM,
    Run,
    flatters,
    judge,
    on_same_flows,
    random_folds,
    split_rows,
    take,
    train_and_score,
)

THRESHOLDS = {"default": 0.5, "0.1% FPR": 0.9, "1% FPR": 0.9}


def _tables(sizes=(60, 20, 20)) -> dict[str, FlowTable]:
    """One feature that numbers the flows through all splits; every fifth is an attack."""
    tables, start = {}, 0
    for split, n in zip(SPLITS, sizes, strict=True):
        ids = np.arange(start, start + n)
        y = np.where(ids % 5 == 0, "DDoS", "Benign")
        tables[split] = FlowTable(["id"], ids[:, None].astype(np.float32), y)
        start += n
    return tables


def test_folds_spread_every_class_evenly_and_repeat():
    y = np.array(["Benign"] * 1000 + ["Bot"] * 11)
    folds = random_folds(y)
    assert np.bincount(folds[y == "Benign"]).tolist() == [200] * N_FOLDS
    assert sorted(np.bincount(folds[y == "Bot"], minlength=N_FOLDS)) == [2, 2, 2, 2, 3]
    assert (folds == random_folds(y)).all()
    assert (folds != random_folds(y, seed=1)).any()


def test_every_flow_is_a_test_flow_in_exactly_one_random_split():
    tables = _tables()
    tested = []
    for k in range(N_FOLDS):
        rows = split_rows(tables, RANDOM, k)
        assert [len(rows[s]) for s in SPLITS] == [60, 20, 20]
        assert np.sort(np.concatenate(list(rows.values()))).tolist() == list(range(100))
        tested.append(rows["test"])
    assert np.sort(np.concatenate(tested)).tolist() == list(range(100))


def test_take_returns_the_flows_with_those_row_numbers():
    tables = _tables()
    rows = np.array([0, 59, 60, 79, 80, 99])
    flows = take(tables, rows)
    assert flows.X[:, 0].tolist() == rows.tolist()
    assert flows.y.tolist() == ["DDoS", "Benign", "DDoS", "Benign", "DDoS", "Benign"]
    ours = split_rows(tables, OURS, 3)
    for split in SPLITS:
        assert (take(tables, ours[split]).X == tables[split].X).all()


def _run(split: str, seed: int, rows, is_attack, scores) -> Run:
    return Run("m", split, seed, *map(np.array, (rows, is_attack, scores)), THRESHOLDS)


def test_judge_counts_mistakes_and_real_false_alarm_rates():
    run = _run(OURS, 0, [0, 1, 2, 3], [True, True, False, False], [0.95, 0.4, 0.6, 0.1])
    v = judge(run)
    assert (v.attacks, v.benign, v.missed, v.false_alarms) == (2, 2, 1, 1)
    assert v.macro_f1 == pytest.approx(0.5)
    assert v.recall == {"default": 0.5, "0.1% FPR": 0.5, "1% FPR": 0.5}
    assert v.benign_fpr == {"default": 0.5, "0.1% FPR": 0.0, "1% FPR": 0.0}
    some = judge(run, np.array([0, 3, 77]))
    assert (some.attacks, some.benign, some.missed, some.false_alarms) == (1, 1, 0, 0)


def test_same_flows_are_compared_with_the_run_of_the_same_seed():
    ours = [
        _run(OURS, 0, [6, 7, 8, 9], [True, False, True, False], [0.9, 0.1, 0.9, 0.1]),
        _run(OURS, 1, [6, 7, 8, 9], [True, False, True, False], [0.1, 0.9, 0.1, 0.9]),
    ]
    random = [
        _run(RANDOM, 0, [1, 6, 7], [True, True, False], [0.1, 0.1, 0.1]),
        _run(RANDOM, 1, [2, 8, 9], [True, True, False], [0.1, 0.9, 0.1]),
    ]
    pairs = on_same_flows(ours, random)
    assert [(o.missed, o.false_alarms) for o, _ in pairs] == [(0, 0), (1, 1)]
    assert [(r.missed, r.false_alarms) for _, r in pairs] == [(1, 0), (0, 0)]
    only = on_same_flows(ours[:1], random)
    assert [(o.missed, o.false_alarms) for o, _ in only] == [(0, 0), (0, 0)]


class FlagsUnfamiliarNumbers:
    """Flags a flow whose number is not within 3 of a benign flow it has trained on."""

    default_threshold = 0.5
    uses_attack_labels = True

    def fit(self, X, y):
        self.known = X[y == "benign", 0]

    def attack_scores(self, X):
        return (np.abs(X[:, :1] - self.known).min(axis=1) > 3).astype(float)


def test_a_model_that_only_knows_its_neighbours_is_flattered_by_a_random_split():
    tables = _tables((600, 200, 200))
    build = FlagsUnfamiliarNumbers
    ours = [train_and_score(tables, build, "m", OURS, 0)]
    random = [train_and_score(tables, build, "m", RANDOM, k) for k in range(N_FOLDS)]
    assert judge(ours[0]).false_alarms == 160  # every later benign flow is unfamiliar
    assert flatters([judge(r) for r in ours], [judge(r) for r in random])
    assert not flatters([judge(r) for r in random], [judge(r) for r in ours])
    pairs = on_same_flows(ours, random)
    assert sum(o.benign for o, _ in pairs) == 160
    assert all(r.false_alarms < o.false_alarms for o, r in pairs)
