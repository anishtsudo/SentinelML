#!/usr/bin/env python3
"""Check the C++ tree engine against XGBoost itself on a full split.

Compares the probabilities ``sentinel_score`` wrote with the native model's, row
by row, and recomputes E1 metrics from the C++ output. Exits non-zero if any label
differs or any probability is off by more than ``--tolerance``.

    ./build/release/cpp/sentinel_score models/cicids2017_e1_xgboost.stm \\
        data/processed/cicids2017_improved/test.f32 8 results/cpp_probs.f32
    PYTHONPATH=src python scripts/check_tree_parity.py \\
        data/processed/cicids2017_improved models/cicids2017_e1_xgboost.ubj results/cpp_probs.f32
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

from sentinelml.experiments.e1 import BINARY_LABELS
from sentinelml.models.dataset import load_manifest, to_binary
from sentinelml.models.metrics import classification_report
from sentinelml.models.zoo import _as_matrix


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("native_model", type=Path, help="XGBoost .ubj saved beside the .stm")
    parser.add_argument("cpp_probs", type=Path, help="raw float32 written by sentinel_score")
    parser.add_argument("--split", default="test")
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args(argv)

    k = int(load_manifest(args.out_dir)["n_features"])
    raw = np.fromfile(args.out_dir / f"{args.split}.f32", dtype="<f4").reshape(-1, k)
    cpp = np.fromfile(args.cpp_probs, dtype="<f4")
    want = xgb.Booster(model_file=args.native_model).predict(xgb.DMatrix(_as_matrix(raw)))
    if cpp.shape != want.shape:
        raise SystemExit(f"shape mismatch: C++ {cpp.shape} vs XGBoost {want.shape}")

    err = np.abs(cpp.astype(np.float64) - want)
    flips = int(((cpp >= 0.5) != (want >= 0.5)).sum())
    non_finite = ~np.isfinite(raw).all(axis=1)
    print(f"rows: {len(cpp)}   label disagreements: {flips}")
    print(f"probability error: max {err.max():.3g}   mean {err.mean():.3g}")
    if non_finite.any():
        print(
            f"rows with non-finite features: {int(non_finite.sum())}   "
            f"max error there: {err[non_finite].max():.3g}"
        )

    truth = to_binary(
        (args.out_dir / f"{args.split}.labels").read_text(encoding="utf-8").splitlines()
    )
    # Classes are encoded alphabetically (attack=0, benign=1), so this is P(benign).
    preds = np.where(cpp >= 0.5, "benign", "attack").tolist()
    report = classification_report(truth, preds, labels=list(BINARY_LABELS))
    attack = report.per_class[0]
    print(
        f"E1 from C++ output: accuracy {report.accuracy:.4f}   macro-F1 {report.macro_f1:.4f}   "
        f"attack recall {attack.recall:.4f}   attack precision {attack.precision:.4f}"
    )
    ok = flips == 0 and err.max() <= args.tolerance
    print("PARITY OK" if ok else "PARITY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
