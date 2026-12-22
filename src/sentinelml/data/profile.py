"""Stage 1: read-only dataset profiler (standard library only).

This is the first pipeline stage from ``research/methodology.md`` §3.2. It makes
one streaming pass over each CSV and records, without ever holding a whole file
in memory, the facts needed to justify every later cleaning rule and to resolve
the ``[VERIFY]`` items in ``research/dataset_analysis.md``.

Design constraints (see ``docs/decisions.md`` D8):

* **No third-party dependencies.** Uses only ``csv``, ``hashlib``, ``json`` and
  friends, so it runs on any CPython ≥ 3.11 with nothing installed. The
  methodology originally proposed ``pyarrow.csv``; we defer that to the ingest
  stage and keep profiling installable-free on purpose.
* **Bounded memory.** Per-column accumulators and (optionally) row-hash sets are
  the only state. Distinct-value sets are capped. Peak RSS is reported so the
  <4 GB target is checked, not assumed.
* **Byte-faithful.** Files are read as latin-1, which maps every byte 1:1 to a
  code point and never raises. Label bytes are reported as hex so encoding
  quirks (e.g. the 0x96 dash in "Web Attack 0x96 Brute Force") are visible
  rather than lost or guessed.

Run it with::

    python -m sentinelml.data.profile data/raw/<version> --version <version>
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import resource
import sys
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# csv fields in CICIDS2017 can be long; lift the default limit defensively.
csv.field_size_limit(10_000_000)

_NAN_TOKENS = {"nan", "na", "n/a", "null", "none"}
_POS_INF_TOKENS = {"inf", "+inf", "infinity", "+infinity"}
_NEG_INF_TOKENS = {"-inf", "-infinity"}


def peak_rss_bytes() -> int:
    """Peak resident set size of this process, in bytes.

    ``ru_maxrss`` is bytes on macOS (the reference machine) and kibibytes on
    Linux, so normalise to bytes.
    """
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(maxrss if sys.platform == "darwin" else maxrss * 1024)


def classify_value(raw: str) -> tuple[str, float | None]:
    """Classify one raw cell.

    Returns ``(category, number)`` where category is one of
    ``empty``, ``nan``, ``pos_inf``, ``neg_inf``, ``number`` or ``string``.
    ``number`` is the parsed float only for the ``number`` category.
    """
    token = raw.strip().lower()
    if token == "":
        return ("empty", None)
    if token in _NAN_TOKENS:
        return ("nan", None)
    if token in _POS_INF_TOKENS:
        return ("pos_inf", None)
    if token in _NEG_INF_TOKENS:
        return ("neg_inf", None)
    try:
        value = float(raw)
    except ValueError:
        return ("string", None)
    if value != value:  # NaN
        return ("nan", None)
    if value == float("inf"):
        return ("pos_inf", None)
    if value == float("-inf"):
        return ("neg_inf", None)
    return ("number", value)


def _as_number(value: float) -> int | float:
    """Render a whole float as int for tidy JSON, else keep the float."""
    return int(value) if float(value).is_integer() else value


@dataclass
class ColumnProfile:
    """Streaming accumulator for one column, addressed by position."""

    name: str
    index: int
    distinct_cap: int = 1024
    n_total: int = 0
    n_empty: int = 0
    n_nan: int = 0
    n_pos_inf: int = 0
    n_neg_inf: int = 0
    n_string: int = 0
    n_number: int = 0
    n_int: int = 0
    n_negative: int = 0
    n_zero: int = 0
    _min: float | None = None
    _max: float | None = None
    _distinct: set[str] = field(default_factory=set)
    _distinct_overflow: bool = False

    @property
    def normalized_name(self) -> str:
        return self.name.strip().lower().replace(" ", "_").replace("/", "_")

    def update(self, raw: str) -> None:
        self.n_total += 1
        category, value = classify_value(raw)
        if category == "empty":
            self.n_empty += 1
            return
        if category == "nan":
            self.n_nan += 1
            return
        if category == "pos_inf":
            self.n_pos_inf += 1
            return
        if category == "neg_inf":
            self.n_neg_inf += 1
            return
        if category == "string":
            self.n_string += 1
            if not self._distinct_overflow:
                self._distinct.add(raw)
                if len(self._distinct) > self.distinct_cap:
                    self._distinct_overflow = True
                    self._distinct.clear()
            return
        # category == "number"
        assert value is not None
        self.n_number += 1
        if value.is_integer():
            self.n_int += 1
        if value < 0:
            self.n_negative += 1
        elif value == 0:
            self.n_zero += 1
        self._min = value if self._min is None else min(self._min, value)
        self._max = value if self._max is None else max(self._max, value)

    @property
    def inferred_type(self) -> str:
        if self.n_string > 0:
            return "string"
        if self.n_number > self.n_int:
            return "float"
        if self.n_int > 0:
            return "int"
        return "empty"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "normalized_name": self.normalized_name,
            "index": self.index,
            "inferred_type": self.inferred_type,
            "count": self.n_total,
            "empty": self.n_empty,
            "nan": self.n_nan,
            "pos_inf": self.n_pos_inf,
            "neg_inf": self.n_neg_inf,
            "negative": self.n_negative,
            "zero": self.n_zero,
            "string": self.n_string,
            "number": self.n_number,
            "int_valued": self.n_int,
            "has_nan": self.n_nan > 0,
            "has_inf": (self.n_pos_inf + self.n_neg_inf) > 0,
        }
        out["min"] = None if self._min is None else _as_number(self._min)
        out["max"] = None if self._max is None else _as_number(self._max)
        if self._distinct_overflow:
            out["distinct"] = f">{self.distinct_cap} (capped)"
        else:
            out["distinct"] = len(self._distinct)
        return out


def _label_record(raw: str) -> dict[str, Any]:
    byte_seq = raw.encode("latin-1")
    try:
        byte_seq.decode("ascii")
        is_ascii = True
    except UnicodeDecodeError:
        is_ascii = False
    return {"bytes_hex": byte_seq.hex(), "ascii": is_ascii}


def _resolve_label_index(header: Sequence[str], label_column: str | None) -> int:
    """Index of the label column: explicit match, else the last column."""
    if label_column is not None:
        want = label_column.strip().lower()
        for i, name in enumerate(header):
            if name.strip().lower() == want:
                return i
        raise ValueError(f"label column {label_column!r} not found in header")
    return len(header) - 1


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _row_hash(cells: Iterable[str]) -> bytes:
    joined = "\x1f".join(cells).encode("latin-1")
    return hashlib.blake2b(joined, digest_size=8).digest()


def profile_file(
    path: str | Path,
    *,
    label_column: str | None = None,
    distinct_cap: int = 1024,
    dedup: bool = True,
    max_rows: int | None = None,
    sha256: bool = True,
) -> dict[str, Any]:
    """Profile a single CSV and return a JSON-serialisable summary.

    The file is read as latin-1 so every byte round-trips. ``dedup`` adds exact
    and label-conflicting duplicate counts over the feature columns (all columns
    except the label); disable it to keep memory flat on very large files.
    """
    path = Path(path)
    with path.open("r", encoding="latin-1", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:  # empty file
            raise ValueError(f"{path} is empty") from exc

        label_index = _resolve_label_index(header, label_column)
        columns = [
            ColumnProfile(name=name, index=i, distinct_cap=distinct_cap)
            for i, name in enumerate(header)
        ]
        n_cols = len(header)

        rows = 0
        malformed = 0
        labels: dict[str, int] = {}
        seen_full: set[bytes] = set()
        feat_to_label: dict[bytes, str] = {}
        exact_dups = 0
        conflicts = 0

        for row in reader:
            if max_rows is not None and rows >= max_rows:
                break
            rows += 1
            if len(row) != n_cols:
                malformed += 1
                continue
            for col, cell in zip(columns, row, strict=True):
                col.update(cell)

            label = row[label_index]
            labels[label] = labels.get(label, 0) + 1

            if dedup:
                feature_cells = [c for i, c in enumerate(row) if i != label_index]
                feat_hash = _row_hash(feature_cells)
                full_hash = _row_hash(row)
                if full_hash in seen_full:
                    exact_dups += 1
                else:
                    seen_full.add(full_hash)
                prior = feat_to_label.get(feat_hash)
                if prior is None:
                    feat_to_label[feat_hash] = label
                elif prior != label:
                    conflicts += 1

    result: dict[str, Any] = {
        "name": path.name,
        "path": str(path),
        "bytes": path.stat().st_size,
        "rows": rows,
        "malformed_rows": malformed,
        "n_columns": n_cols,
        "label_column": header[label_index],
        "label_column_index": label_index,
        "columns": [col.to_dict() for col in columns],
        "labels": {
            raw: {"count": count, **_label_record(raw)}
            for raw, count in sorted(labels.items(), key=lambda kv: -kv[1])
        },
    }
    if sha256:
        result["sha256"] = _sha256(path)
    if dedup:
        result["dedup"] = {
            "distinct_feature_vectors": len(feat_to_label),
            "exact_duplicate_rows": exact_dups,
            "label_conflicting_rows": conflicts,
        }
    return result


def _iter_csv_paths(inputs: Sequence[str | Path]) -> Iterator[Path]:
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            yield from sorted(p.rglob("*.csv"))
        else:
            yield p


def profile_paths(
    inputs: Sequence[str | Path],
    *,
    version: str = "unknown",
    label_column: str | None = None,
    distinct_cap: int = 1024,
    dedup: bool = True,
    max_rows: int | None = None,
    sha256: bool = True,
) -> dict[str, Any]:
    """Profile every CSV under ``inputs`` (files or directories)."""
    paths = list(_iter_csv_paths(inputs))
    files = [
        profile_file(
            p,
            label_column=label_column,
            distinct_cap=distinct_cap,
            dedup=dedup,
            max_rows=max_rows,
            sha256=sha256,
        )
        for p in paths
    ]
    total_rows = sum(f["rows"] for f in files)
    total_labels: dict[str, int] = {}
    for f in files:
        for raw, rec in f["labels"].items():
            total_labels[raw] = total_labels.get(raw, 0) + rec["count"]
    return {
        "tool": "sentinelml.data.profile",
        "method": "stdlib-csv-streaming",
        "version": version,
        "generated_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "n_files": len(files),
        "total_rows": total_rows,
        "total_labels": dict(sorted(total_labels.items(), key=lambda kv: -kv[1])),
        "peak_rss_bytes": peak_rss_bytes(),
        "files": files,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sentinelml.data.profile",
        description="Read-only, dependency-free CSV profiler (pipeline stage 1).",
    )
    parser.add_argument("inputs", nargs="+", help="CSV files or directories")
    parser.add_argument("--version", default="unknown", help="dataset version tag")
    parser.add_argument(
        "--out",
        default=None,
        help="output JSON path (default results/profile_<version>.json)",
    )
    parser.add_argument("--label-column", default=None)
    parser.add_argument("--distinct-cap", type=int, default=1024)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="skip duplicate counting (lowest memory)",
    )
    parser.add_argument("--no-sha256", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    report = profile_paths(
        args.inputs,
        version=args.version,
        label_column=args.label_column,
        distinct_cap=args.distinct_cap,
        dedup=not args.no_dedup,
        max_rows=args.max_rows,
        sha256=not args.no_sha256,
    )

    out_path = (
        Path(args.out) if args.out is not None else Path("results") / f"profile_{args.version}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    mib = report["peak_rss_bytes"] / (1024 * 1024)
    print(
        f"profiled {report['n_files']} file(s), {report['total_rows']} rows; "
        f"peak RSS {mib:.1f} MiB; wrote {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
