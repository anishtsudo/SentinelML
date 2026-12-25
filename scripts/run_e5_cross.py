#!/usr/bin/env python3
"""E5: train on one network, test on another (CICIDS2017 vs UNSW-NB15).

    PYTHONPATH=src $PY scripts/run_e5_cross.py data/processed/cicids2017_improved \\
        data/raw/cic_unsw_nb15 --json results/e5.json

``--drop`` removes features by name (comma-separated) for ablations.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from sentinelml.data.unsw import FlowTable, _row_keys, drop_duplicates, load_unsw, stratified_split
from sentinelml.experiments.e5 import format_results, run_cross
from sentinelml.models.dataset import load_manifest


def load_cic(out_dir: Path) -> dict[str, FlowTable]:
    """The materialised CICIDS2017 splits as numpy tables (memory-mapped)."""
    names = list(load_manifest(out_dir)["feature_names"])
    tables = {}
    for split in ("train", "val", "test"):
        X = np.memmap(out_dir / f"{split}.f32", dtype="<f4", mode="r").reshape(-1, len(names))
        y = np.array((out_dir / f"{split}.labels").read_text(encoding="utf-8").splitlines())
        tables[split] = FlowTable(names, X, y)
    return tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cic_dir", type=Path)
    parser.add_argument("unsw_dir", type=Path)
    parser.add_argument("--models", default="xgboost,random_forest,sklearn_logreg")
    parser.add_argument("--drop", default="", help="feature names to leave out")
    parser.add_argument("--seed", type=int, default=0, help="UNSW split seed")
    parser.add_argument("--json", dest="json_out", type=Path)
    args = parser.parse_args(argv)

    from sentinelml.models.zoo import RandomForest, SklearnLogisticRegression, XGBoost

    builders = {
        "xgboost": lambda: XGBoost(n_estimators=200, max_depth=6),
        "random_forest": lambda: RandomForest(n_estimators=100),
        "sklearn_logreg": SklearnLogisticRegression,
    }
    start = time.perf_counter()

    def log(message: str) -> None:
        print(f"[{time.perf_counter() - start:6.1f}s] {message}", file=sys.stderr, flush=True)

    raw = load_unsw(args.unsw_dir)
    clean = drop_duplicates(raw)
    log(f"UNSW: {len(raw.y):,} rows, {len(clean.y):,} after removing duplicates and conflicts")
    unsw = stratified_split(clean, seed=args.seed)
    cic = load_cic(args.cic_dir)

    dropped = {name.strip() for name in args.drop.split(",") if name.strip()}
    unknown = dropped - set(raw.feature_names)
    if unknown:
        parser.error(f"--drop: not shared features: {sorted(unknown)}")
    shared = [n for n in raw.feature_names if n not in dropped]
    networks = {
        "CIC": {split: table.select(shared) for split, table in cic.items()},
        "UNSW": {split: table.select(shared) for split, table in unsw.items()},
    }
    for name, splits in networks.items():
        sizes = ", ".join(f"{s} {len(t.y):,}" for s, t in splits.items())
        # CIC was de-duplicated on all 83 features; on fewer, copies can reappear.
        seen = np.isin(_row_keys(splits["test"].X), _row_keys(splits["train"].X)).mean()
        log(f"{name}: {len(shared)} features; {sizes}; test rows also in train: {seen:.2%}")

    wanted = {name: builders[name] for name in args.models.split(",")}
    results = run_cross(networks, wanted, log=log)
    print(format_results(results))
    if args.json_out:
        payload = {
            "experiment": "E5",
            "features": shared,
            "dropped": sorted(dropped),
            "unsw_split_seed": args.seed,
            "results": [r.to_dict() for r in results],
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        log(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
