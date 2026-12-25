"""Temporally-blocked split per attack episode (methodology §3.1 primary).

An *episode* is all flows of one class on one day (benign is one episode per
day). Within each episode, flows are sorted by start time and cut by count into
train / val / test; flows that start within an embargo window of a cut are
dropped, so a single connection split by the 120 s flow timeout into
consecutive flows cannot land on both sides of a boundary.

This module is pure and deterministic (no RNG, standard library only). It works
on abstract episode keys and numeric timestamps, so it has no dependency on the
label module or on any particular dataset: the caller supplies, per flow, an
episode key (e.g. ``(day, class)``) and a start time.

Timestamps and ``embargo`` must share a unit; the default ``embargo=120``
assumes **seconds** (the CICIDS2017 flow timeout).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

TRAIN = "train"
VAL = "val"
TEST = "test"
DROP = "drop"


@dataclass(frozen=True)
class SplitConfig:
    """Fractions and embargo for the temporal block split.

    ``test_frac`` is implied as ``1 - train_frac - val_frac``.
    """

    train_frac: float = 0.6
    val_frac: float = 0.2
    embargo: float = 120.0

    def __post_init__(self) -> None:
        if not (0.0 < self.train_frac < 1.0):
            raise ValueError("train_frac must be in (0, 1)")
        if not (0.0 <= self.val_frac < 1.0):
            raise ValueError("val_frac must be in [0, 1)")
        if self.train_frac + self.val_frac >= 1.0:
            raise ValueError("train_frac + val_frac must be < 1 (test needs > 0)")
        if self.embargo < 0.0:
            raise ValueError("embargo must be >= 0")


def assign_sorted(
    timestamps: Sequence[float],
    config: SplitConfig = SplitConfig(),
) -> list[str]:
    """Assign splits for one already-sorted episode.

    ``timestamps`` must be non-decreasing. Returns a list of
    ``train``/``val``/``test``/``drop`` aligned to it. The cut positions are by
    count; a flow within ``config.embargo`` of a boundary (measured from the
    first flow of the later block, on either side) is dropped.
    """
    n = len(timestamps)
    if n == 0:
        return []

    train_end = int(n * config.train_frac)
    val_end = int(n * (config.train_frac + config.val_frac))

    assignment = [TRAIN] * train_end
    assignment += [VAL] * (val_end - train_end)
    assignment += [TEST] * (n - val_end)

    if config.embargo > 0:
        for boundary in (train_end, val_end):
            if 0 < boundary < n:
                cut_time = timestamps[boundary]
                for i in range(n):
                    if abs(timestamps[i] - cut_time) <= config.embargo:
                        assignment[i] = DROP
    return assignment


def assign_splits(
    records: Sequence[tuple[Hashable, float]],
    config: SplitConfig = SplitConfig(),
) -> list[str]:
    """Assign splits for flows across many episodes, preserving input order.

    Each record is ``(episode_key, timestamp)`` for one flow, in file order.
    Flows are grouped by ``episode_key``, each episode is sorted by
    ``(timestamp, original_index)`` for determinism, split with
    :func:`assign_sorted`, and the results are scattered back to input order.
    """
    by_episode: dict[Hashable, list[int]] = {}
    for idx, (episode, _t) in enumerate(records):
        by_episode.setdefault(episode, []).append(idx)

    out: list[str] = [DROP] * len(records)
    for indices in by_episode.values():
        order = sorted(indices, key=lambda i: (records[i][1], i))
        sorted_ts = [records[i][1] for i in order]
        for local, assignment in enumerate(assign_sorted(sorted_ts, config)):
            out[order[local]] = assignment
    return out


def assign_grouped(
    group_keys: Sequence[Hashable],
    config: SplitConfig = SplitConfig(),
) -> list[str]:
    """Group-aware stratified split: flows sharing a group key stay together.

    For a one-shot attack episode a temporal cut is ill-posed — the whole attack
    is a single short burst, so there is no "later time" to generalise to, and a
    120 s embargo around the cuts erases the middle (validation) slice entirely.
    Instead we keep each connection (``group_key``, e.g. the 5-tuple / Flow ID)
    intact and spread **whole groups** across train/val/test.

    Groups are ordered by a stable hash of the key — not by time, so no split is
    biased toward the start or end of the burst, and the result is reproducible
    without an RNG — then filled by cumulative flow count to hit the train/val
    fractions. There is **no embargo and no DROP**: keeping each connection whole
    is exactly what stops a connection fragmented across the flow timeout from
    landing on both sides of a boundary. Returns a list aligned to ``group_keys``.
    """
    n = len(group_keys)
    if n == 0:
        return []

    members: dict[Hashable, list[int]] = {}
    for i, g in enumerate(group_keys):
        members.setdefault(g, []).append(i)

    ordered = sorted(
        members,
        key=lambda g: hashlib.blake2b(repr(g).encode("utf-8"), digest_size=8).digest(),
    )
    train_target = n * config.train_frac
    val_target = n * (config.train_frac + config.val_frac)

    out = [TEST] * n
    cumulative = 0
    for g in ordered:
        if cumulative < train_target:
            label = TRAIN
        elif cumulative < val_target:
            label = VAL
        else:
            label = TEST
        for i in members[g]:
            out[i] = label
        cumulative += len(members[g])
    return out


def split_counts(assignments: Sequence[str]) -> dict[str, int]:
    """Count assignments, always including all four keys (0 when absent)."""
    counts = Counter(assignments)
    return {name: counts.get(name, 0) for name in (TRAIN, VAL, TEST, DROP)}
