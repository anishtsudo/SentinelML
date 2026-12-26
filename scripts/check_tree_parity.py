#!/usr/bin/env python3
"""Check the C++ tree engine against XGBoost itself on a full split.

Compares the margins (log-odds) ``sentinel_score`` wrote with the native model's, row by
row, then the decisions they lead to at two cut-offs: the usual 50 %, which E1 reports,
and the alert threshold stored in the ``.stm``. Exits non-zero if any decision differs or
any margin is off by more than ``--tolerance``. The detection metrics it prints are
computed from the C++ output.

    ./build/release/cpp/sentinel_score models/cicids2017_e1_xgboost.stm \\
        data/processed/cicids2017_improved/test.f32 8 results/cpp_margins.f32
    PYTHONPATH=src python scripts/check_tree_parity.py \\
        data/processed/cicids2017_improved models/cicids2017_e1_xgboost.stm \\
        results/cpp_margins.f32
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

from sentinelml.data.table import load_tables
from sentinelml.experiments.e1 import BINARY_LABELS
from sentinelml.models.metrics import classification_report
from sentinelml.models.scoring import binary_labels
from sentinelml.models.tree_export import load_tree_model
from sentinelml.models.zoo import _as_matrix


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("model", type=Path, help=".stm file, with XGBoost's .ubj beside it")
    parser.add_argument("cpp_margins", type=Path, help="raw float32 written by sentinel_score")
    parser.add_argument("--split", default="test")
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args(argv)

    table = load_tables(args.out_dir)[args.split]
    native = xgb.Booster(model_file=args.model.with_suffix(".ubj"))
    want = native.predict(xgb.DMatrix(_as_matrix(table.X)), output_margin=True)
    cpp = np.fromfile(args.cpp_margins, dtype="<f4")
    if cpp.shape != want.shape:
        raise SystemExit(f"shape mismatch: C++ {cpp.shape} vs XGBoost {want.shape}")

    err = np.abs(cpp.astype(np.float64) - want)
    print(f"rows: {len(cpp)}   margin error: max {err.max():.3g}   mean {err.mean():.3g}")
    non_finite = ~np.isfinite(table.X).all(axis=1)
    if non_finite.any():
        print(
            f"rows with non-finite features: {int(non_finite.sum())}   "
            f"max error there: {err[non_finite].max():.3g}"
        )

    # Classes are encoded alphabetically (attack=0, benign=1), so margins are log-odds of
    # benign, and an alert is a margin below the threshold.
    truth = binary_labels(table.y)
    ok = bool(err.max() <= args.tolerance)
    stored = load_tree_model(args.model).threshold
    for name, threshold in (("50 % cut-off", 0.0), ("alert threshold", stored)):
        differ = int(((cpp >= threshold) != (want >= threshold)).sum())
        ok = ok and differ == 0
        preds = np.where(cpp >= threshold, "benign", "attack")
        report = classification_report(truth.tolist(), preds.tolist(), labels=list(BINARY_LABELS))
        attack = report.per_class[0]
        alerts, is_benign = preds == "attack", truth == "benign"
        print(
            f"{name} (log-odds of attack above {0.0 - threshold:.6g}): "
            f"{differ} decisions differ from XGBoost\n"
            f"  accuracy {report.accuracy:.4f}   macro-F1 {report.macro_f1:.4f}   "
            f"attack recall {attack.recall:.4f}   attack precision {attack.precision:.4f}\n"
            f"  attacks missed {int((~alerts & ~is_benign).sum())} of {int((~is_benign).sum())}   "
            f"false alarms {int((alerts & is_benign).sum())} of {int(is_benign.sum())} "
            f"({(alerts & is_benign).sum() / is_benign.sum():.4%})"
        )
    print("PARITY OK" if ok else "PARITY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
