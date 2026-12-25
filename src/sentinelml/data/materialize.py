"""Stage 3 materialisation: write the split flows as a typed float32 matrix.

Ingest (:mod:`.ingest`) decides, per flow, keep/drop and train/val/test. This
stage turns the **kept** flows into the model-ready arrays Phase 3 will load:
one little-endian ``float32`` matrix per split plus a sidecar of labels and a
JSON manifest describing the schema.

It is standard-library only and streams: it makes a second pass over the source
(the first is ingest's) and writes each kept row's features straight to the
split's file, so peak memory is one row, not the matrix. The output format is
deliberately trivial so Phase 3 can load it without pandas —
``numpy.fromfile("train.f32", dtype="<f4").reshape(-1, n_features)`` — but is
written here with nothing but :mod:`array` and :mod:`struct`.

Determinism links the two passes: :func:`~sentinelml.data.ingest.stream_records`
yields rows in a fixed order with a fixed malformed-row skip, so the i-th row of
this pass is row ``i`` of ``result.assignments``; a final count guard catches any
drift. The float32 values written here match the bytes the dedup feature key was
built from (same rounding and saturation).
"""

from __future__ import annotations

import array
import json
import math
import sys
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .ingest import IngestConfig, IngestResult, _Selector, iter_members, run_ingest
from .split import TEST, TRAIN, VAL

# Largest finite magnitude representable in IEEE-754 binary32.
_F32_MAX = 3.4028234663852886e38


def f32_value(cell: str) -> float:
    """The float32 value a feature cell contributes (mirrors the dedup key).

    Empty/whitespace and non-numeric cells become NaN; magnitudes beyond the
    float32 range saturate to the signed infinity (what a float32 cast does).
    The returned float is always safe to append to an ``array('f')``.
    """
    token = cell.strip()
    if token == "":
        return math.nan
    try:
        value = float(token)
    except ValueError:
        return math.nan
    if value != value:  # NaN
        return math.nan
    if value > _F32_MAX:
        return math.inf
    if value < -_F32_MAX:
        return -math.inf
    return value


@dataclass(frozen=True)
class MaterializeResult:
    """Paths written and per-split row counts."""

    out_dir: Path
    manifest_path: Path
    feature_names: list[str]
    n_features: int
    counts: dict[str, int]
    paths: dict[str, dict[str, Path]]  # split -> {"features": .f32, "labels": .labels}


def materialize(
    source: str | Path,
    out_dir: str | Path,
    config: IngestConfig = IngestConfig(),
    *,
    result: IngestResult | None = None,
    splits: Sequence[str] = (TRAIN, VAL, TEST),
) -> MaterializeResult:
    """Write kept flows as per-split float32 matrices + labels + manifest.

    ``result`` may be a pre-computed :func:`~sentinelml.data.ingest.run_ingest`
    output; if omitted it is computed here. Only rows assigned to one of
    ``splits`` are written (dropped rows — dedup and embargo — are excluded).
    """
    if result is None:
        result = run_ingest(source, config)
    assignments = result.assignments
    canonical = result.canonical
    want = set(splits)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {s: {"features": out / f"{s}.f32", "labels": out / f"{s}.labels"} for s in splits}
    counts = dict.fromkeys(splits, 0)
    big_endian = sys.byteorder == "big"

    feature_names: list[str] | None = None
    n_features: int | None = None
    pos = 0  # index into result.assignments (ingest order)

    with ExitStack() as stack:
        f32_out = {s: stack.enter_context(paths[s]["features"].open("wb")) for s in splits}
        lbl_out = {
            s: stack.enter_context(paths[s]["labels"].open("w", encoding="utf-8")) for s in splits
        }
        for _member, header, rows in iter_members(source):
            sel = _Selector(header, config)
            names = [header[i] for i in sel.feature_indices]
            if feature_names is None:
                feature_names = names
                n_features = len(names)
            elif names != feature_names:
                raise ValueError(
                    f"feature columns differ across members: {feature_names!r} vs {names!r}"
                )
            for _idx, cells in enumerate(rows):
                if len(cells) != sel.n_cols:
                    continue  # identical skip to stream_records -> positions stay aligned
                assignment = assignments[pos]
                row_canonical = canonical[pos]
                pos += 1
                if assignment not in want:
                    continue
                vec = array.array("f", (f32_value(cells[i]) for i in sel.feature_indices))
                if big_endian:
                    vec.byteswap()  # always write little-endian
                f32_out[assignment].write(vec.tobytes())
                lbl_out[assignment].write(row_canonical + "\n")
                counts[assignment] += 1

    if pos != len(assignments):
        raise RuntimeError(
            f"row drift: materialise saw {pos} rows but ingest recorded "
            f"{len(assignments)} (non-deterministic stream?)"
        )
    if feature_names is None:  # empty source
        feature_names, n_features = [], 0

    manifest_path = out / "manifest.json"
    manifest: dict[str, Any] = {
        "tool": "sentinelml.data.materialize",
        "dtype": "float32",
        "byte_order": "little",
        "layout": "row-major (n_rows, n_features)",
        "n_features": n_features,
        "feature_names": feature_names,
        "splits": {s: {"n_rows": counts[s]} for s in splits},
        "classes": sorted(set(canonical)),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return MaterializeResult(
        out_dir=out,
        manifest_path=manifest_path,
        feature_names=feature_names,
        n_features=n_features or 0,
        counts=counts,
        paths=paths,
    )
