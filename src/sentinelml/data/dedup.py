"""Duplicate policy (methodology §3.7), standard library only.

The model only ever sees the **float32 feature bytes**, so two flows with the
same feature bytes are indistinguishable to it. Keeping such repeats in the data
inflates class priors and, worse, lets an identical vector appear in both train
and test. Dedup therefore runs **before** the split (see :mod:`.split`).

Policy (methodology §3.7):

* group rows by their feature key (a hash/identity of the float32 feature bytes);
* a group whose rows all carry the **same label** is a set of *exact
  duplicates* — keep the earliest (first in input order), drop the rest;
* a group whose rows carry **more than one label** is a *conflicting group* —
  drop every member, because the true label cannot be recovered from the
  features alone;
* record every removal so the manifest can be written out.

This module is pure, deterministic and dependency-free. It works on abstract,
hashable feature keys and labels, so it owns no opinion about how the float32
bytes are hashed (that belongs to the ingest stage, which has the typed data):
the caller supplies, per row, ``(feature_key, label)`` in file order.

:func:`float32_induced_duplicates` is the separate profiling count of §3.7
item 3 — exact duplicates that exist only after the float32 rounding — and
needs both the raw and the float32 feature key per row.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

KEEP = "keep"
DROP = "drop"

# Drop reasons (``reasons[i]`` is one of these for a dropped row, else ``None``).
EXACT_DUPLICATE = "exact_duplicate"
CONFLICTING = "conflicting"


@dataclass(frozen=True)
class DedupResult:
    """Per-row keep/drop decisions and aggregate + per-label counts.

    ``decisions`` and ``reasons`` are aligned to the input rows. ``reasons[i]``
    is :data:`EXACT_DUPLICATE` or :data:`CONFLICTING` when the row is dropped,
    and ``None`` when it is kept. ``per_label`` maps each label to a dict with
    ``input`` / ``kept`` / ``dropped_exact`` / ``dropped_conflicting`` counts.
    """

    decisions: list[str]
    reasons: list[str | None]
    kept: int
    dropped_exact: int
    dropped_conflicting: int
    per_label: dict[Hashable, dict[str, int]] = field(default_factory=dict)

    @property
    def total(self) -> int:
        """Number of input rows."""
        return len(self.decisions)

    @property
    def dropped(self) -> int:
        """Total rows dropped (exact duplicates plus conflicting members)."""
        return self.dropped_exact + self.dropped_conflicting


def dedup(records: Sequence[tuple[Hashable, Hashable]]) -> DedupResult:
    """Apply the §3.7 duplicate policy to ``(feature_key, label)`` rows.

    Rows are grouped by ``feature_key`` preserving first-seen (input) order.
    A single-label group keeps its earliest row and drops the rest as exact
    duplicates; a multi-label group drops all its rows as conflicting. Returns
    a :class:`DedupResult` with decisions aligned to ``records``.
    """
    groups: dict[Hashable, list[int]] = {}
    for idx, (key, _label) in enumerate(records):
        groups.setdefault(key, []).append(idx)

    decisions: list[str] = [KEEP] * len(records)
    reasons: list[str | None] = [None] * len(records)
    dropped_exact = 0
    dropped_conflicting = 0

    for indices in groups.values():
        labels = {records[i][1] for i in indices}
        if len(labels) > 1:
            for i in indices:
                decisions[i] = DROP
                reasons[i] = CONFLICTING
            dropped_conflicting += len(indices)
        else:
            # indices is already in input order; keep the first, drop the rest.
            for i in indices[1:]:
                decisions[i] = DROP
                reasons[i] = EXACT_DUPLICATE
            dropped_exact += len(indices) - 1

    per_label: dict[Hashable, dict[str, int]] = {}
    for idx, (_key, label) in enumerate(records):
        bucket = per_label.setdefault(
            label,
            {"input": 0, "kept": 0, "dropped_exact": 0, "dropped_conflicting": 0},
        )
        bucket["input"] += 1
        if decisions[idx] == KEEP:
            bucket["kept"] += 1
        elif reasons[idx] == EXACT_DUPLICATE:
            bucket["dropped_exact"] += 1
        else:
            bucket["dropped_conflicting"] += 1

    kept = len(records) - dropped_exact - dropped_conflicting
    return DedupResult(
        decisions=decisions,
        reasons=reasons,
        kept=kept,
        dropped_exact=dropped_exact,
        dropped_conflicting=dropped_conflicting,
        per_label=per_label,
    )


def dropped_manifest(
    records: Sequence[tuple[Hashable, Hashable]],
    result: DedupResult,
) -> list[dict[str, object]]:
    """List every removal as ``{"index", "label", "reason"}``, in input order.

    This is the §3.7 removal manifest. ``result`` must come from
    :func:`dedup` on the same ``records``.
    """
    if len(result.decisions) != len(records):
        raise ValueError("result does not match records (different lengths)")
    manifest: list[dict[str, object]] = []
    for idx, (_key, label) in enumerate(records):
        if result.decisions[idx] == DROP:
            manifest.append({"index": idx, "label": label, "reason": result.reasons[idx]})
    return manifest


def _exact_duplicate_count(
    records: Sequence[tuple[Hashable, Hashable]],
) -> int:
    """Exact duplicates when grouping by ``(feature_key, label)``.

    Counts, per identical ``(key, label)`` group, every member beyond the first.
    Conflicting (multi-label) feature keys do not merge across labels here, so
    this isolates same-label repeats only.
    """
    group_sizes: dict[tuple[Hashable, Hashable], int] = {}
    for key, label in records:
        group_sizes[(key, label)] = group_sizes.get((key, label), 0) + 1
    return sum(size - 1 for size in group_sizes.values())


def float32_induced_duplicates(
    records: Sequence[tuple[Hashable, Hashable, Hashable]],
) -> int:
    """Count exact duplicates created by the float32 conversion (§3.7 item 3).

    Each record is ``(raw_key, float32_key, label)``: a key over the raw feature
    bytes, a key over the rounded float32 bytes, and the label. The result is
    the number of same-label exact duplicates present under the float32 key but
    not under the raw key — flows that collapse onto each other only after
    rounding. Always ``>= 0``, since float32 rounding can only merge rows.
    """
    by_f32 = _exact_duplicate_count([(f32, label) for _raw, f32, label in records])
    by_raw = _exact_duplicate_count([(raw, label) for raw, _f32, label in records])
    return by_f32 - by_raw
