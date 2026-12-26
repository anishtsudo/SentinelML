#!/usr/bin/env python3
"""E5: train on one network, test on another (CICIDS2017 vs UNSW-NB15).

    PYTHONPATH=src $PY scripts/run_e5_cross.py data/processed/cicids2017_improved \\
        data/raw/cic_unsw_nb15 --json results/e5.json

``--drop`` removes features by name (comma-separated) for ablations. ``--models mlp
--repeats 5 --jobs 4`` repeats the neural network over training seeds, four at a time.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

from sentinelml.data.table import load_tables, row_keys
from sentinelml.data.unsw import drop_duplicates, load_unsw, stratified_split
from sentinelml.experiments.e5 import CrossResult, format_results, run_cross
from sentinelml.experiments.repeat import run_all
from sentinelml.models.zoo import detection_panel

_START = time.perf_counter()


def log(message: str) -> None:
    print(f"[{time.perf_counter() - _START:6.1f}s] {message}", file=sys.stderr, flush=True)


def run_repeat(args: argparse.Namespace, shared: list[str], seed: int) -> list[CrossResult]:
    """Every model, source and target once. ``seed`` drives the models, not the UNSW split."""
    raw = load_unsw(args.unsw_dir)
    clean = drop_duplicates(raw)
    networks = {
        "CIC": {s: t.select(shared) for s, t in load_tables(args.cic_dir).items()},
        "UNSW": {s: t.select(shared) for s, t in stratified_split(clean, seed=args.seed).items()},
    }
    if seed == 0:
        log(f"UNSW: {len(raw.y):,} rows, {len(clean.y):,} after removing duplicates and conflicts")
        for name, splits in networks.items():
            sizes = ", ".join(f"{s} {len(t.y):,}" for s, t in splits.items())
            # CIC was de-duplicated on all 83 features; on fewer, copies can reappear.
            seen = np.isin(row_keys(splits["test"].X), row_keys(splits["train"].X)).mean()
            log(f"{name}: {len(shared)} features; {sizes}; test rows also in train: {seen:.2%}")
    panel = detection_panel(seed)
    wanted = {name: panel[name] for name in args.models.split(",")}
    return run_cross(networks, wanted, log=lambda message: log(f"repeat {seed}: {message}"))


def format_repeats(runs: list[list[CrossResult]]) -> str:
    """Median and range over training seeds."""

    def summary(values: list[float]) -> str:
        return f"{np.median(values):9.3f} [{min(values):.3f}-{max(values):.3f}]"

    lines = [
        f"median [min-max] over {len(runs)} training seeds",
        f"{'model':<16}{'trained on':<12}{'tested on':<12}"
        + "".join(f"{h:>23}" for h in ("ROC-AUC", "deployed recall", "deployed FPR")),
    ]
    for cell in zip(*runs, strict=True):
        line = f"{cell[0].model:<16}{cell[0].trained_on:<12}{cell[0].tested_on:<12}"
        for metric in ("roc_auc", "deployed_recall", "deployed_fpr"):
            line += summary([getattr(r, metric) for r in cell])
        lines.append(line)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cic_dir", type=Path)
    parser.add_argument("unsw_dir", type=Path)
    parser.add_argument("--models", default="xgboost,random_forest,sklearn_logreg")
    parser.add_argument("--drop", default="", help="feature names to leave out")
    parser.add_argument("--seed", type=int, default=0, help="UNSW split seed")
    parser.add_argument("--repeats", type=int, default=1, help="number of training seeds")
    parser.add_argument("--jobs", type=int, default=1, help="repeats to run at the same time")
    parser.add_argument("--json", dest="json_out", type=Path)
    args = parser.parse_args(argv)

    names = load_unsw(args.unsw_dir).feature_names
    dropped = {name.strip() for name in args.drop.split(",") if name.strip()}
    unknown = dropped - set(names)
    if unknown:
        parser.error(f"--drop: not shared features: {sorted(unknown)}")
    shared = [n for n in names if n not in dropped]

    runs = run_all(partial(run_repeat, args, shared), range(args.repeats), args.jobs)
    print(format_results(runs[0]) if len(runs) == 1 else format_repeats(runs))
    if args.json_out:
        payload = {
            "experiment": "E5",
            "features": shared,
            "dropped": sorted(dropped),
            "unsw_split_seed": args.seed,
            "runs": [[r.to_dict() for r in run] for run in runs],
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        log(f"wrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
