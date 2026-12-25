#!/usr/bin/env python3
"""Reproducible driver: ingest + materialise the CICIDS2017 (CNS2022 improved) zip.

Encodes the dataset-specific configuration that decisions D9-D13 fixed, so the
Phase 2 real-data run is no longer ad-hoc:

* label column ``Label`` (col 89); ``Attempted Category`` (col 90) is not a feature
* timestamp column ``Timestamp``, format ``%Y-%m-%d %H:%M:%S.%f``
* identifiers dropped (D11): ``id``, ``Flow ID``, ``Src IP``, ``Dst IP``,
  ``Src Port`` — but ``Dst Port`` and ``Protocol`` are kept as features
* hybrid split (D13): temporal block + embargo for Benign, group-aware stratified
  (whole connections held out) for the one-shot attack bursts — both from the
  default :class:`IngestConfig` (``temporal_families={"Benign"}``)

Standard-library only. Usage:

    PYTHONPATH=src python scripts/materialize_cicids2017.py \\
        data/raw/cicids2017_improved/CICIDS2017_improved.zip \\
        data/processed/cicids2017_improved \\
        --ingest-summary results/ingest_cicids2017_improved.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

from sentinelml.data.ingest import IngestConfig, run_ingest
from sentinelml.data.materialize import materialize

TS_FORMAT = "%Y-%m-%d %H:%M:%S.%f"
LABEL_COLUMN = "Label"
TIMESTAMP_COLUMN = "Timestamp"
# Identifier / metadata columns that are not behavioural features (D11).
# Dst Port and Protocol are deliberately NOT here — they are kept as features.
IDENTIFIER_CANDIDATES = (
    "id",
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Src Port",
    "Attempted Category",
)


def _parse_timestamp(raw: str) -> float:
    return datetime.strptime(raw.strip(), TS_FORMAT).timestamp()


def _first_header(source: Path) -> list[str]:
    """Read the header row of the first CSV member (zip or directory or file)."""
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as zf:
            for name in sorted(zf.namelist()):
                if name.lower().endswith(".csv") and not name.endswith("/"):
                    with zf.open(name) as raw:
                        line = raw.readline().decode("latin-1")
                        return next(csv.reader([line]))
    raise SystemExit(f"no CSV member found in {source}")


def build_config(header: list[str]) -> IngestConfig:
    """Build the CICIDS2017-improved IngestConfig, excluding only present columns."""
    lower = {h.strip().lower() for h in header}
    exclude = tuple(c for c in IDENTIFIER_CANDIDATES if c.strip().lower() in lower)
    return IngestConfig(
        label_column=LABEL_COLUMN,
        timestamp_column=TIMESTAMP_COLUMN,
        exclude_columns=exclude,
        parse_timestamp=_parse_timestamp,
        # group_columns default (Flow ID, else 5-tuple); temporal_families default {"Benign"}
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="CICIDS2017_improved.zip (or CSV dir)")
    parser.add_argument("out_dir", type=Path, help="materialisation output directory")
    parser.add_argument(
        "--ingest-summary", type=Path, default=None, help="write the ingest summary JSON here"
    )
    args = parser.parse_args(argv)

    header = _first_header(args.source)
    config = build_config(header)
    print(f"header: {len(header)} columns; excluding identifiers {list(config.exclude_columns)}")

    t0 = time.monotonic()
    result = run_ingest(args.source, config)
    t1 = time.monotonic()
    print(
        f"ingest: {result.n_rows} rows, {result.n_malformed} malformed, "
        f"kept {result.dedup.kept} ({t1 - t0:.1f}s)"
    )
    if args.ingest_summary:
        summary = {"tool": "sentinelml.data.ingest", "version": "cicids2017_improved"}
        summary.update(result.summary())
        args.ingest_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.ingest_summary}")

    mres = materialize(args.source, args.out_dir, config, result=result)
    t2 = time.monotonic()
    print(
        f"materialise: {mres.n_features} features, "
        f"counts {dict(mres.counts)} ({t2 - t1:.1f}s) -> {args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
