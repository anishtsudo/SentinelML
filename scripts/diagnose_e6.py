#!/usr/bin/env python3
"""Why do a few testbed features go so far in E6? The side checks behind its write-up.

1. What the TCP-stack features contain, by family.
2. How far a plain lookup gets, without any model: flag a test flow if its port, windows
   and smallest header occur together in training on attacks and never on benign flows.
3. Which benign flows the model without port, fingerprints and resets raises alarms on.

    PYTHONPATH=src $PY scripts/diagnose_e6.py data/processed/cicids2017_improved
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from sentinelml.data.table import FlowTable, load_tables, row_keys
from sentinelml.experiments.e3 import family_labels
from sentinelml.experiments.e6 import PORT, STRICTEST, TCP_STACK, variants
from sentinelml.models.dataset import BENIGN
from sentinelml.models.scoring import binary_labels
from sentinelml.models.zoo import XGBoost

SCAN_WINDOW = 1024  # the first window of most port-scan probes


def scan_from_the_wrong_side(table: FlowTable) -> np.ndarray:
    """Empty, reset connections in which the *replying* side opened with a scan's window."""

    def column(name: str) -> np.ndarray:
        return np.asarray(table.X[:, table.feature_names.index(name)])

    empty = (column("Total Length of Fwd Packet") == 0) & (
        column("Total Length of Bwd Packet") == 0
    )
    windows = (column("FWD Init Win Bytes") == 0) & (column("Bwd Init Win Bytes") == SCAN_WINDOW)
    return empty & windows & (column("RST Flag Count") > 0) & (column("Dst Port") > 1023)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cic_dir", type=Path)
    args = parser.parse_args(argv)
    tables = load_tables(args.cic_dir)
    train, test = tables["train"], tables["test"]
    names = train.feature_names
    family = {split: family_labels(table.y) for split, table in tables.items()}
    families = np.unique(family["test"]).tolist()

    packets = train.X[:, names.index("Total Fwd Packet")]
    per_packet = train.X[:, names.index("Fwd Header Length")] / np.maximum(packets, 1)
    low, high = np.percentile(per_packet, [1, 99])
    print(f"Fwd Header Length per forward packet, 1st to 99th percentile: {low:.0f}-{high:.0f}")
    for feature in TCP_STACK:
        print(f"\n{feature}, three most common values, share of training flows")
        column = train.X[:, names.index(feature)]
        for name in families:
            values, counts = np.unique(column[family["train"] == name], return_counts=True)
            top = np.argsort(-counts)[:3]
            cells = ", ".join(f"{values[i]:.0f}: {counts[i] / counts.sum():.1%}" for i in top)
            print(f"  {name:13}{cells}")

    signature = [*PORT, *TCP_STACK]
    train_keys, test_keys = (row_keys(t.select(signature).X) for t in (train, test))
    is_benign = family["train"] == BENIGN
    only_attacks = np.setdiff1d(train_keys[~is_benign], train_keys[is_benign])
    hit = np.isin(test_keys, only_attacks)
    print(f"\nlookup on {', '.join(signature)}: share of test flows flagged")
    for name in families:
        mine = family["test"] == name
        print(f"  {name:13}{hit[mine].mean():>8.1%}  ({hit[mine].sum():,} flows)")

    print("\nflows that look like a port scan recorded from the wrong side:")
    for split, table in tables.items():
        labels, counts = np.unique(
            family[split][scan_from_the_wrong_side(table)], return_counts=True
        )
        print(f"  {split:6}{dict(zip(labels.tolist(), counts.tolist(), strict=True))}")
    first = test.X[:, names.index("FWD Init Win Bytes")] == SCAN_WINDOW
    for name in ("PortScan", BENIGN):
        share = first[family["test"] == name].mean()
        print(f"  own first window is {SCAN_WINDOW}, {name}: {share:.3%}")
    features = variants(names)[STRICTEST]
    model = XGBoost().fit(train.select(features).X, binary_labels(train.y))
    alarm = (model.attack_scores(test.select(features).X) > 0) & (family["test"] == BENIGN)
    alike = int((alarm & scan_from_the_wrong_side(test)).sum())
    print(f"  false alarms {STRICTEST} groups: {alarm.sum()}, of which such flows: {alike}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
