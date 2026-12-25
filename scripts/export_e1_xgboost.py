#!/usr/bin/env python3
"""Train the E1 XGBoost detector on the full train split and export it to .stm.

Same hyperparameters as the E1 zoo run (decisions D18). Writes two files to the
git-ignored ``models/`` directory: the ``.stm`` the C++ engine serves, and
XGBoost's own ``.ubj`` model, which ``check_tree_parity.py`` and
``bench_xgboost.py`` load as the ground truth.

    PYTHONPATH=src python scripts/export_e1_xgboost.py \\
        data/processed/cicids2017_improved models/cicids2017_e1_xgboost.stm
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from sentinelml.models.dataset import load_manifest, to_binary
from sentinelml.models.tree_export import export_xgboost_binary
from sentinelml.models.zoo import XGBoost, _as_matrix


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, help="materialised split directory")
    parser.add_argument("model_path", type=Path, help="destination .stm path")
    args = parser.parse_args(argv)

    k = int(load_manifest(args.out_dir)["n_features"])
    # Read straight into numpy: load_split's list-of-lists costs ~3 GB here.
    X = np.fromfile(args.out_dir / "train.f32", dtype="<f4").reshape(-1, k)
    y = to_binary((args.out_dir / "train.labels").read_text(encoding="utf-8").splitlines())
    if len(y) != X.shape[0]:
        raise SystemExit(f"{X.shape[0]} rows but {len(y)} labels")

    model = XGBoost(n_estimators=200, max_depth=6).fit(X, y)
    booster = model.booster()

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    reference = _as_matrix(X[:: max(1, X.shape[0] // 500)])
    export_xgboost_binary(booster, k, model.classes_, args.model_path, reference_rows=reference)
    native = args.model_path.with_suffix(".ubj")
    booster.save_model(native)
    print(
        f"trained on {X.shape[0]} rows, {k} features; classes {model.classes_}; "
        f"{booster.num_boosted_rounds()} trees"
    )
    print(f"wrote {args.model_path} ({args.model_path.stat().st_size} bytes) and {native}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
