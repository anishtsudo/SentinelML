"""Stage 2 ingest scaffolding: compose profile -> labels -> dedup -> split.

This wires the stage-1/2 pieces into one streaming, low-footprint pipeline. It
is **standard library only** and is written so the real CICIDS2017 CSVs never
have to be extracted or held in memory:

* :func:`iter_members` reads rows straight out of a ``.zip`` (via
  :mod:`zipfile`), a directory of CSVs, or a single CSV — one row at a time, so
  peak disk is the archive itself and peak RAM is one row.
* Per row it computes a **float32 feature key** (``struct.pack('<f', ...)`` then
  :func:`hashlib.blake2b`) — the bytes the model would actually see — maps the
  label with :mod:`.labels`, and records a timestamp and episode key.
* :func:`run_ingest` keeps the per-row columns in :mod:`array` buffers (≈32 B a
  row, so ~90 MB for the whole 2.8 M-row dataset), runs the §3.7 duplicate
  policy (:mod:`.dedup`), then the §3.1 temporal split (:mod:`.split`) over the
  survivors only — dedup strictly before split, as the methodology requires.

Nothing here downloads or needs the dataset: it runs on tiny synthetic CSV/zip
fixtures. Column selection, timestamp parsing and the episode key are all
injectable, because their exact form is a ``[VERIFY]`` item that only the real
header resolves (see ``research/dataset_analysis.md``).
"""

from __future__ import annotations

import array
import csv
import hashlib
import io
import json
import struct
import zipfile
from collections.abc import Callable, Hashable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .dedup import CONFLICTING, EXACT_DUPLICATE, KEEP, DedupResult, dedup
from .dedup import DROP as DEDUP_DROP
from .labels import map_label
from .split import DROP as SPLIT_DROP
from .split import SplitConfig, assign_grouped, assign_sorted

csv.field_size_limit(10_000_000)

_NAN_F32 = struct.pack("<f", float("nan"))
_POS_INF_F32 = struct.pack("<f", float("inf"))
_NEG_INF_F32 = struct.pack("<f", float("-inf"))

_SECONDS_PER_DAY = 86_400.0


def _f32_bytes(cell: str) -> bytes:
    """Four bytes a column cell contributes to the float32 feature key.

    Empty/whitespace -> canonical NaN. A value outside float32 range saturates
    to the signed infinity (what a float32 cast would do). A non-numeric cell
    (should not occur in feature columns) contributes a stable hash of its text,
    so the key stays deterministic rather than raising.
    """
    token = cell.strip()
    if token == "":
        return _NAN_F32
    try:
        value = float(token)
    except ValueError:
        return _text_bytes(token)
    if value != value:  # NaN
        return _NAN_F32
    try:
        return struct.pack("<f", value)
    except (OverflowError, struct.error):
        return _POS_INF_F32 if value > 0 else _NEG_INF_F32


def _text_bytes(text: str) -> bytes:
    """Stable 4-byte digest for a non-numeric feature cell."""
    return hashlib.blake2b(text.encode("latin-1"), digest_size=4).digest()


def feature_key(cells: Iterable[str]) -> int:
    """64-bit key over the float32 bytes of the feature cells (order matters)."""
    digest = hashlib.blake2b(digest_size=8)
    for cell in cells:
        digest.update(_f32_bytes(cell))
    return int.from_bytes(digest.digest(), "big")


def default_episode_key(canonical: str, timestamp: float) -> tuple[int, str]:
    """Episode = (day bucket, canonical class) — methodology §3.1.

    The day bucket assumes ``timestamp`` is in seconds; override
    :attr:`IngestConfig.episode_key` if the real timestamps are parsed
    differently.
    """
    day = int(timestamp // _SECONDS_PER_DAY)
    return (day, canonical)


@dataclass(frozen=True)
class IngestConfig:
    """How to read one dataset version into feature keys, labels and episodes.

    Everything here is injectable because the real header, timestamp format and
    identifier columns are ``[VERIFY]`` items. By default the label is the last
    column, there is no timestamp column (row order is used), and every column
    except the label / timestamp / ``exclude_columns`` is a feature.

    Split strategy is hybrid (decision D12): episodes whose family is in
    ``temporal_families`` use the temporal block split + embargo (:mod:`.split`
    :func:`~sentinelml.data.split.assign_sorted`); all others — the one-shot
    attack bursts — use the group-aware stratified split
    (:func:`~sentinelml.data.split.assign_grouped`) keyed by ``group_columns``
    (default: ``Flow ID`` if present, else the 5-tuple Src/Dst IP+Port+Protocol),
    so connections stay intact and dense attacks still get non-empty val/test.
    """

    feature_columns: Sequence[str] | None = None
    label_column: str | None = None
    timestamp_column: str | None = None
    exclude_columns: Sequence[str] = ()
    parse_timestamp: Callable[[str], float] = float
    episode_key: Callable[[str, float], Hashable] = default_episode_key
    split: SplitConfig = field(default_factory=SplitConfig)
    group_columns: Sequence[str] | None = None
    temporal_families: frozenset[str] = frozenset({"Benign"})


@dataclass(frozen=True)
class IngestRecord:
    """One parsed flow (before dedup/split)."""

    member: str
    row_index: int
    feature_key: int
    raw_label: str
    canonical: str
    family: str
    timestamp: float
    episode: Hashable
    group: Hashable  # connection key for the grouped split; None if unavailable


class _Selector:
    """Resolves feature/label/timestamp column positions from a header once."""

    def __init__(self, header: Sequence[str], config: IngestConfig) -> None:
        lower = [h.strip().lower() for h in header]

        def find(name: str) -> int:
            want = name.strip().lower()
            for i, h in enumerate(lower):
                if h == want:
                    return i
            raise ValueError(f"column {name!r} not found in header {list(header)!r}")

        self.n_cols = len(header)
        self.label_index = (
            find(config.label_column) if config.label_column is not None else len(header) - 1
        )
        self.ts_index = (
            find(config.timestamp_column) if config.timestamp_column is not None else None
        )
        if config.feature_columns is not None:
            self.feature_indices = [find(c) for c in config.feature_columns]
        else:
            skip = {self.label_index, *(find(c) for c in config.exclude_columns)}
            if self.ts_index is not None:
                skip.add(self.ts_index)
            self.feature_indices = [i for i in range(len(header)) if i not in skip]

        # Connection-group columns for the grouped split. Explicit if given;
        # else the Flow ID column; else the 5-tuple; else none (each flow alone).
        def maybe(name: str) -> int | None:
            w = name.strip().lower()
            return next((i for i, h in enumerate(lower) if h == w), None)

        if config.group_columns is not None:
            self.group_indices = [find(c) for c in config.group_columns]
        else:
            flow_id = maybe("Flow ID")
            if flow_id is not None:
                self.group_indices = [flow_id]
            else:
                five = [maybe(c) for c in ("Src IP", "Dst IP", "Src Port", "Dst Port", "Protocol")]
                self.group_indices = (
                    [i for i in five if i is not None] if any(v is not None for v in five) else []
                )


def iter_members(source: str | Path) -> Iterator[tuple[str, list[str], Iterator[list[str]]]]:
    """Yield ``(member_name, header, row_iterator)`` for each CSV in ``source``.

    ``source`` may be a ``.zip`` (members streamed, never extracted), a directory
    of ``*.csv`` (recursively, sorted), or a single CSV. Files are read as
    latin-1 so every byte round-trips (matching the profiler). Consume each
    ``row_iterator`` before the next member is requested; rows are ``csv.reader``
    lists (positional, so the dataset's duplicated column survives).
    """
    path = Path(source)
    if path.is_dir():
        for csv_path in sorted(path.rglob("*.csv")):
            yield from _iter_csv_file(csv_path)
    elif path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for name in sorted(zf.namelist()):
                if name.endswith("/") or not name.lower().endswith(".csv"):
                    continue
                with zf.open(name) as raw:
                    text = io.TextIOWrapper(raw, encoding="latin-1", newline="")
                    reader = csv.reader(text)
                    header = next(reader, None)
                    if header is None:
                        continue
                    yield (name, header, reader)
    else:
        yield from _iter_csv_file(path)


def _iter_csv_file(path: Path) -> Iterator[tuple[str, list[str], Iterator[list[str]]]]:
    with path.open("r", encoding="latin-1", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            return
        yield (path.name, header, reader)


def stream_records(
    source: str | Path,
    config: IngestConfig = IngestConfig(),
    *,
    on_malformed: Callable[[str, int], None] | None = None,
) -> Iterator[IngestRecord]:
    """Parse ``source`` into :class:`IngestRecord` objects, one row at a time.

    Malformed rows (wrong column count) are skipped; ``on_malformed`` is called
    with ``(member, row_index)`` for each so callers can count them. An unmapped
    label raises :class:`~sentinelml.data.labels.LabelError` (the pipeline fails
    loudly, per methodology §3.8).
    """
    for member, header, rows in iter_members(source):
        sel = _Selector(header, config)
        for idx, cells in enumerate(rows):
            if len(cells) != sel.n_cols:
                if on_malformed is not None:
                    on_malformed(member, idx)
                continue
            raw_label = cells[sel.label_index]
            canonical, family = map_label(raw_label)
            if sel.ts_index is not None:
                timestamp = config.parse_timestamp(cells[sel.ts_index])
            else:
                timestamp = float(idx)
            key = feature_key(cells[i] for i in sel.feature_indices)
            group = tuple(cells[i] for i in sel.group_indices) if sel.group_indices else None
            yield IngestRecord(
                member=member,
                row_index=idx,
                feature_key=key,
                raw_label=raw_label,
                canonical=canonical,
                family=family,
                timestamp=timestamp,
                episode=config.episode_key(canonical, timestamp),
                group=group,
            )


class _KeyLabelView(Sequence[tuple[int, int]]):
    """Zero-copy ``(feature_key, label_id)`` view over two array buffers."""

    def __init__(self, keys: array.array, label_ids: array.array) -> None:
        self._keys = keys
        self._label_ids = label_ids

    def __len__(self) -> int:
        return len(self._keys)

    def __getitem__(self, index: int) -> tuple[int, int]:  # type: ignore[override]
        return (self._keys[index], self._label_ids[index])


@dataclass(frozen=True)
class IngestResult:
    """Outcome of :func:`run_ingest`.

    ``assignments`` is the final per-row label aligned to ingest order: a
    dedup-dropped row is ``"drop"``; a survivor gets its split
    (``train``/``val``/``test``/``drop`` where ``drop`` is the embargo).
    """

    n_rows: int
    n_malformed: int
    dedup: DedupResult
    assignments: list[str]
    members: list[str]
    provenance: list[tuple[int, int]]  # (member_id, row_index) per row
    raw_labels: list[str]
    canonical: list[str]

    def summary(self) -> dict[str, Any]:
        """JSON-serialisable counts that never conflate dedup- and embargo-drops.

        Per class (by canonical name): ``input`` rows, ``dropped_exact`` /
        ``dropped_conflicting`` (dedup, §3.7), then among the survivors
        ``train`` / ``val`` / ``test`` / ``embargo_drop`` (§3.1). The top-level
        ``split`` block is the sum over classes.
        """

        def _bucket() -> dict[str, int]:
            return {
                "input": 0,
                "dropped_exact": 0,
                "dropped_conflicting": 0,
                "train": 0,
                "val": 0,
                "test": 0,
                "embargo_drop": 0,
            }

        per_class: dict[str, dict[str, int]] = {}
        for canon, reason, assign in zip(
            self.canonical, self.dedup.reasons, self.assignments, strict=True
        ):
            b = per_class.setdefault(canon, _bucket())
            b["input"] += 1
            if reason == EXACT_DUPLICATE:
                b["dropped_exact"] += 1
            elif reason == CONFLICTING:
                b["dropped_conflicting"] += 1
            elif assign == SPLIT_DROP:
                b["embargo_drop"] += 1
            else:
                b[assign] += 1

        split = {"train": 0, "val": 0, "test": 0, "embargo_drop": 0}
        for b in per_class.values():
            for k in split:
                split[k] += b[k]

        return {
            "n_rows": self.n_rows,
            "n_malformed": self.n_malformed,
            "dedup": {
                "kept": self.dedup.kept,
                "dropped_exact": self.dedup.dropped_exact,
                "dropped_conflicting": self.dedup.dropped_conflicting,
            },
            "split": split,
            "per_class": per_class,
        }

    def dropped_manifest(self) -> list[dict[str, Any]]:
        """Every removed row: ingest index, provenance, label and reason."""
        manifest: list[dict[str, Any]] = []
        for idx, assign in enumerate(self.assignments):
            reason = self.dedup.reasons[idx]
            if reason in (EXACT_DUPLICATE, CONFLICTING):
                stage = "dedup"
            elif assign == SPLIT_DROP:
                stage = "embargo"
            else:
                continue
            member_id, row_index = self.provenance[idx]
            manifest.append(
                {
                    "index": idx,
                    "member": self.members[member_id],
                    "row_index": row_index,
                    "label": self.raw_labels[idx],
                    "stage": stage,
                    "reason": reason if stage == "dedup" else SPLIT_DROP,
                }
            )
        return manifest


def run_ingest(
    source: str | Path,
    config: IngestConfig = IngestConfig(),
) -> IngestResult:
    """Stream ``source``, apply the §3.7 dedup policy, then the hybrid split.

    Dedup runs over every row; the split runs over the survivors only, so no
    identical float32 vector can appear in two splits. Each surviving episode is
    then split by strategy (D12): temporal block + embargo if its family is in
    ``config.temporal_families`` (Benign), otherwise group-aware stratified by
    connection. Returns an :class:`IngestResult`; writing artifacts is
    :func:`write_report`.
    """
    keys = array.array("Q")
    label_ids = array.array("i")
    timestamps = array.array("d")
    member_ids: list[int] = []
    row_indices: list[int] = []
    raw_labels: list[str] = []
    canonical: list[str] = []
    episodes: list[Hashable] = []

    members: list[str] = []
    member_index: dict[str, int] = {}
    label_index: dict[str, int] = {}
    canon_family: dict[str, str] = {}
    group_of: dict[int, Hashable] = {}  # only for grouped (non-temporal) rows

    malformed = [0]

    def _count_malformed(_member: str, _idx: int) -> None:
        malformed[0] += 1

    for i, rec in enumerate(stream_records(source, config, on_malformed=_count_malformed)):
        keys.append(rec.feature_key)
        label_ids.append(label_index.setdefault(rec.canonical, len(label_index)))
        timestamps.append(rec.timestamp)
        if rec.member not in member_index:
            member_index[rec.member] = len(members)
            members.append(rec.member)
        member_ids.append(member_index[rec.member])
        row_indices.append(rec.row_index)
        raw_labels.append(rec.raw_label)
        canonical.append(rec.canonical)
        episodes.append(rec.episode)
        canon_family.setdefault(rec.canonical, rec.family)
        if rec.family not in config.temporal_families:
            # group key for the stratified split; fall back to the row's own
            # identity when no group columns exist (each flow its own group).
            group_of[i] = rec.group if rec.group is not None else i

    n_rows = len(keys)
    dedup_result = dedup(_KeyLabelView(keys, label_ids))

    # Split survivors per episode, choosing temporal vs grouped by family.
    survivors_by_episode: dict[Hashable, list[int]] = {}
    for i in range(n_rows):
        if dedup_result.decisions[i] == KEEP:
            survivors_by_episode.setdefault(episodes[i], []).append(i)

    assignments = [DEDUP_DROP] * n_rows
    for idxs in survivors_by_episode.values():
        family = canon_family[canonical[idxs[0]]]
        if family in config.temporal_families:
            order = sorted(idxs, key=lambda i: (timestamps[i], i))
            sub = assign_sorted([timestamps[i] for i in order], config.split)
            for local, i in enumerate(order):
                assignments[i] = sub[local]
        else:
            sub = assign_grouped([group_of[i] for i in idxs], config.split)
            for local, i in enumerate(idxs):
                assignments[i] = sub[local]

    return IngestResult(
        n_rows=n_rows,
        n_malformed=malformed[0],
        dedup=dedup_result,
        assignments=assignments,
        members=members,
        provenance=list(zip(member_ids, row_indices, strict=True)),
        raw_labels=raw_labels,
        canonical=canonical,
    )


def write_report(
    result: IngestResult,
    out_dir: str | Path,
    *,
    version: str = "unknown",
    write_manifest: bool = False,
) -> dict[str, Path]:
    """Write the compact summary JSON; the per-row manifest only on request.

    The summary (a few KB) carries every count. The full dropped-row manifest is
    one entry per removed flow — hundreds of MB on the real dataset — so it is
    **opt-in** (``write_manifest=True``); the per-row split assignment belongs
    with the materialised features in a later stage, not here.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    summary_path = out / f"ingest_{version}.json"
    summary = {"tool": "sentinelml.data.ingest", "version": version, **result.summary()}
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    written["summary"] = summary_path

    if write_manifest:
        manifest_path = out / f"ingest_{version}_dropped.json"
        manifest_path.write_text(
            json.dumps(result.dropped_manifest(), indent=2) + "\n", encoding="utf-8"
        )
        written["manifest"] = manifest_path

    return written
