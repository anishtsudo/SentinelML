"""Tests for the §3.7 duplicate policy (src/sentinelml/data/dedup.py)."""

from __future__ import annotations

from sentinelml.data.dedup import (
    CONFLICTING,
    DROP,
    EXACT_DUPLICATE,
    KEEP,
    dedup,
    dropped_manifest,
    float32_induced_duplicates,
)


def test_empty_input() -> None:
    result = dedup([])
    assert result.decisions == []
    assert result.reasons == []
    assert result.total == 0
    assert result.kept == 0
    assert result.dropped == 0
    assert result.per_label == {}


def test_all_unique_rows_are_kept() -> None:
    records = [("a", "Benign"), ("b", "DoS"), ("c", "PortScan")]
    result = dedup(records)
    assert result.decisions == [KEEP, KEEP, KEEP]
    assert result.reasons == [None, None, None]
    assert result.kept == 3
    assert result.dropped_exact == 0
    assert result.dropped_conflicting == 0


def test_exact_duplicate_keeps_earliest() -> None:
    # Three rows share features + label; only the first survives.
    records = [("x", "DoS"), ("x", "DoS"), ("x", "DoS")]
    result = dedup(records)
    assert result.decisions == [KEEP, DROP, DROP]
    assert result.reasons == [None, EXACT_DUPLICATE, EXACT_DUPLICATE]
    assert result.kept == 1
    assert result.dropped_exact == 2
    assert result.dropped_conflicting == 0


def test_earliest_kept_is_by_input_order_not_key_order() -> None:
    # The kept row is the first occurrence in the input, regardless of position.
    records = [("a", "Benign"), ("k", "DoS"), ("a", "Benign"), ("k", "DoS")]
    result = dedup(records)
    assert result.decisions == [KEEP, KEEP, DROP, DROP]
    assert result.reasons[2] == EXACT_DUPLICATE
    assert result.reasons[3] == EXACT_DUPLICATE
    assert result.kept == 2
    assert result.dropped_exact == 2


def test_conflicting_group_drops_every_member() -> None:
    # Same features, different labels -> label is unknowable, drop all.
    records = [("x", "Benign"), ("x", "DoS")]
    result = dedup(records)
    assert result.decisions == [DROP, DROP]
    assert result.reasons == [CONFLICTING, CONFLICTING]
    assert result.kept == 0
    assert result.dropped_exact == 0
    assert result.dropped_conflicting == 2


def test_conflicting_drops_all_even_with_repeats() -> None:
    # A conflicting key with repeated members: all three go, none counted exact.
    records = [("x", "Benign"), ("x", "DoS"), ("x", "Benign")]
    result = dedup(records)
    assert result.decisions == [DROP, DROP, DROP]
    assert all(r == CONFLICTING for r in result.reasons)
    assert result.dropped_exact == 0
    assert result.dropped_conflicting == 3


def test_mixed_scenario_counts_and_decisions() -> None:
    records = [
        ("u", "Benign"),  # 0 unique -> keep
        ("d", "DoS"),  # 1 first of exact pair -> keep
        ("d", "DoS"),  # 2 exact dup -> drop
        ("c", "Benign"),  # 3 conflicting -> drop
        ("c", "PortScan"),  # 4 conflicting -> drop
        ("v", "Bot"),  # 5 unique -> keep
    ]
    result = dedup(records)
    assert result.decisions == [KEEP, KEEP, DROP, DROP, DROP, KEEP]
    assert result.kept == 3
    assert result.dropped_exact == 1
    assert result.dropped_conflicting == 2
    assert result.total == 6
    assert result.dropped == 3


def test_per_label_breakdown() -> None:
    records = [
        ("u", "Benign"),  # keep
        ("d", "DoS"),  # keep
        ("d", "DoS"),  # exact dup
        ("c", "Benign"),  # conflicting
        ("c", "DoS"),  # conflicting
    ]
    result = dedup(records)
    assert result.per_label["Benign"] == {
        "input": 2,
        "kept": 1,
        "dropped_exact": 0,
        "dropped_conflicting": 1,
    }
    assert result.per_label["DoS"] == {
        "input": 3,
        "kept": 1,
        "dropped_exact": 1,
        "dropped_conflicting": 1,
    }


def test_per_label_totals_reconcile() -> None:
    records = [
        ("u", "Benign"),
        ("d", "DoS"),
        ("d", "DoS"),
        ("c", "Benign"),
        ("c", "PortScan"),
        ("v", "Bot"),
    ]
    result = dedup(records)
    for bucket in result.per_label.values():
        assert bucket["input"] == (
            bucket["kept"] + bucket["dropped_exact"] + bucket["dropped_conflicting"]
        )
    assert sum(b["input"] for b in result.per_label.values()) == result.total
    assert sum(b["kept"] for b in result.per_label.values()) == result.kept


def test_dedup_before_split_leaves_no_cross_split_identical_vector() -> None:
    # After dedup, each surviving feature key is unique, so an identical vector
    # can never land in two different splits.
    records = [("x", "DoS"), ("x", "DoS"), ("y", "Benign"), ("y", "Benign")]
    result = dedup(records)
    kept_keys = [records[i][0] for i, d in enumerate(result.decisions) if d == KEEP]
    assert len(kept_keys) == len(set(kept_keys))


def test_manifest_lists_every_removal_in_order() -> None:
    records = [
        ("u", "Benign"),
        ("d", "DoS"),
        ("d", "DoS"),
        ("c", "Benign"),
        ("c", "PortScan"),
    ]
    result = dedup(records)
    manifest = dropped_manifest(records, result)
    assert manifest == [
        {"index": 2, "label": "DoS", "reason": EXACT_DUPLICATE},
        {"index": 3, "label": "Benign", "reason": CONFLICTING},
        {"index": 4, "label": "PortScan", "reason": CONFLICTING},
    ]


def test_manifest_empty_when_nothing_dropped() -> None:
    records = [("a", "Benign"), ("b", "DoS")]
    result = dedup(records)
    assert dropped_manifest(records, result) == []


def test_manifest_length_mismatch_raises() -> None:
    records = [("a", "Benign"), ("b", "DoS")]
    result = dedup(records)
    try:
        dropped_manifest([("a", "Benign")], result)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError on length mismatch")


def test_feature_keys_can_be_integers() -> None:
    # Real callers pass a 64-bit hash of the float32 bytes, not a string.
    records = [(123, "DoS"), (123, "DoS"), (456, "Benign")]
    result = dedup(records)
    assert result.decisions == [KEEP, DROP, KEEP]
    assert result.dropped_exact == 1


def test_float32_induced_duplicates_none() -> None:
    # Raw keys already distinct and stay distinct after rounding.
    records = [
        ("r1", "f1", "DoS"),
        ("r2", "f2", "DoS"),
        ("r3", "f3", "Benign"),
    ]
    assert float32_induced_duplicates(records) == 0


def test_float32_induced_duplicates_counts_only_new_collisions() -> None:
    # r1 and r2 differ raw but collapse to the same float32 key with same label
    # -> one new exact duplicate. r3/r4 were already duplicates raw -> not new.
    records = [
        ("r1", "f_same", "DoS"),
        ("r2", "f_same", "DoS"),
        ("r3", "f_dup", "Benign"),
        ("r3", "f_dup", "Benign"),
    ]
    # by raw: (r3,Benign) pair -> 1 exact dup. by f32: (f_same,DoS) pair + (f_dup,Benign) pair -> 2.
    assert float32_induced_duplicates(records) == 1


def test_float32_induced_ignores_cross_label_collisions() -> None:
    # Same float32 key but different labels is a conflict, not an exact dup, so
    # it adds nothing to the induced exact-duplicate count.
    records = [
        ("r1", "f", "DoS"),
        ("r2", "f", "Benign"),
    ]
    assert float32_induced_duplicates(records) == 0
