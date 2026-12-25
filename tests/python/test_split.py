"""Tests for the temporal block split (``sentinelml.data.split``)."""

from __future__ import annotations

import pytest

from sentinelml.data.split import (
    DROP,
    TEST,
    TRAIN,
    VAL,
    SplitConfig,
    assign_grouped,
    assign_sorted,
    assign_splits,
    split_counts,
)

# --- config validation ------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"train_frac": 0.0},
        {"train_frac": 1.0},
        {"val_frac": -0.1},
        {"train_frac": 0.8, "val_frac": 0.2},  # leaves no test
        {"embargo": -1.0},
    ],
)
def test_invalid_config_raises(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        SplitConfig(**kwargs)


def test_default_config_is_60_20_20() -> None:
    cfg = SplitConfig()
    assert (cfg.train_frac, cfg.val_frac) == (0.6, 0.2)


# --- assign_sorted ----------------------------------------------------------


def test_counts_without_embargo() -> None:
    ts = [t * 10 for t in range(10)]  # 0,10,...,90
    out = assign_sorted(ts, SplitConfig(embargo=0))
    assert split_counts(out) == {TRAIN: 6, VAL: 2, TEST: 2, DROP: 0}
    assert out[:6] == [TRAIN] * 6
    assert out[6:8] == [VAL, VAL]
    assert out[8:] == [TEST, TEST]


def test_embargo_drops_only_boundary_flows() -> None:
    # Widely spaced so each cut touches exactly one flow.
    ts = [t * 1000 for t in range(10)]  # 0,1000,...,9000
    out = assign_sorted(ts, SplitConfig(embargo=120))
    # cuts at index 6 (train|val) and 8 (val|test)
    assert out[6] == DROP
    assert out[8] == DROP
    assert split_counts(out) == {TRAIN: 6, VAL: 1, TEST: 1, DROP: 2}


def test_embargo_drops_straddling_connection() -> None:
    # A connection split into two consecutive flows 10 s apart straddles the
    # train|val cut (indices 4 and 5); neighbours are far away. The 120 s
    # embargo drops exactly the straddling pair, and distant flows survive.
    ts = [0, 1000, 2000, 3000, 3990, 4000, 5000, 6000, 7000, 8000]
    out = assign_sorted(ts, SplitConfig(train_frac=0.5, val_frac=0.25, embargo=120))
    # train_end=5 (cut at t=4000), val_end=7 (cut at t=6000)
    assert out[4] == DROP  # last train flow, 10 s before the cut
    assert out[5] == DROP  # first val flow, at the cut
    assert out[3] == TRAIN  # 1000 s before the cut -> kept
    assert out[6] == VAL  # 1000 s after the cut -> kept
    assert out[7] == DROP  # at the val|test cut (t=6000)
    assert out[8] == TEST


def test_assign_sorted_empty() -> None:
    assert assign_sorted([], SplitConfig()) == []


# --- assign_splits ----------------------------------------------------------


def test_assign_splits_groups_and_preserves_order() -> None:
    # Episode A: 10 flows (shuffled input order); episode B: 5 flows.
    a_times = [50, 0, 90, 20, 70, 10, 80, 30, 60, 40]
    records: list[tuple[str, float]] = [("A", t) for t in a_times]
    records += [("B", t) for t in [4, 1, 3, 2, 0]]

    out = assign_splits(records, SplitConfig(embargo=0))

    # Map each A time to its assignment (order preserved -> index 0..9).
    a = {t: out[i] for i, t in enumerate(a_times)}
    assert a[0] == TRAIN and a[50] == TRAIN  # first 60%: t 0..50
    assert a[60] == VAL and a[70] == VAL  # next 20%
    assert a[80] == TEST and a[90] == TEST  # last 20%

    # Episode B (5 flows): train=int(5*.6)=3, val=int(5*.8)-3=1, test=1.
    b = {records[10 + i][1]: out[10 + i] for i in range(5)}
    assert b[0] == TRAIN and b[2] == TRAIN
    assert b[3] == VAL
    assert b[4] == TEST


def test_assign_splits_counts_total() -> None:
    records = [("A", float(t)) for t in range(10)]
    out = assign_splits(records, SplitConfig(embargo=0))
    assert len(out) == len(records)
    assert split_counts(out)[TRAIN] == 6


def test_split_counts_includes_all_keys() -> None:
    assert split_counts([TRAIN, TRAIN]) == {TRAIN: 2, VAL: 0, TEST: 0, DROP: 0}


# --- group-aware stratified split (assign_grouped) --------------------------


def test_assign_grouped_empty() -> None:
    assert assign_grouped([]) == []


def test_assign_grouped_no_drop_and_hits_fractions() -> None:
    # 10 single-flow groups -> exactly 6/2/2 regardless of hash order.
    out = assign_grouped([f"g{i}" for i in range(10)])
    assert DROP not in out
    counts = split_counts(out)
    assert (counts[TRAIN], counts[VAL], counts[TEST]) == (6, 2, 2)


def test_assign_grouped_keeps_groups_together() -> None:
    # Every flow of a given group must land in the same split.
    keys = ["a", "b", "a", "c", "b", "a", "d", "e", "c", "f"]
    out = assign_grouped(keys)
    by_group: dict[str, set[str]] = {}
    for key, assignment in zip(keys, out, strict=True):
        by_group.setdefault(key, set()).add(assignment)
    assert all(len(splits) == 1 for splits in by_group.values())


def test_assign_grouped_is_deterministic() -> None:
    keys = ["x", "y", "z", "x", "w", "y", "v", "u"]
    assert assign_grouped(keys) == assign_grouped(keys)


def test_assign_grouped_single_group_all_train() -> None:
    # A one-connection episode (e.g. Heartbleed) cannot be split: all to train.
    out = assign_grouped(["only"] * 5)
    assert set(out) == {TRAIN}


def test_assign_grouped_large_group_stays_intact() -> None:
    # One big group plus small ones: the big group is never split across bins.
    keys = ["big"] * 50 + [f"s{i}" for i in range(50)]
    out = assign_grouped(keys)
    big_splits = {a for k, a in zip(keys, out, strict=True) if k == "big"}
    assert len(big_splits) == 1
    assert DROP not in out
