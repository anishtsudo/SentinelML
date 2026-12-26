#!/usr/bin/env python3
"""Generate the C++ engine's tree-model (.stm) cross-language test fixture.

Trains a small, deterministic binary XGBoost and writes two committed files the
C++ parity test reads:

* ``cpp/tests/data/tree_tiny.stm`` — the ensemble in the .stm format
* ``cpp/tests/data/tree_tiny_vectors.csv`` — probe rows (one with a NaN feature,
  to exercise the missing-value default direction) with the probability and label
  the reference scorer produces. The model carries a threshold away from the 50 %
  cut-off, and at least one probe gets a different label because of it.

At generation time this also asserts the reloaded reference reproduces XGBoost's
own ``predict_proba`` (float32 tolerance), so the committed numbers are XGBoost's,
not just self-consistent. Requires the scientific stack. Run from the repo root:

    PYTHONPATH=src python scripts/make_cpp_tree_fixture.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import xgboost as xgb

from sentinelml.models.tree_export import export_xgboost_binary, load_tree_model

DATA_DIR = Path("cpp/tests/data")
CLASSES = ("benign", "attack")  # encoded 0 = benign, 1 = attack
THRESHOLD = 1.5  # log-odds of attack; test_tree_model.cpp checks for this value


def _training_data() -> tuple[np.ndarray, np.ndarray]:
    """Four features on different scales; two clusters (label 0 / 1) and a mixed band.

    The band between the clusters gives the model scores that are neither high nor low.
    """
    X: list[list[float]] = []
    y: list[int] = []
    for i in range(40):
        X.append([float(i % 6), 1000.0 + 2 * i, -5.0 + i * 0.5, 0.0])
        y.append(0)
    for i in range(40):
        X.append([12.0 + float(i % 6), 6000.0 + 3 * i, 50.0 + i * 0.5, 1.0])
        y.append(1)
    for i in range(24):
        X.append([6.0 + float(i % 6), 3000.0 + 50 * i, 20.0 + i * 0.5, float(i % 2)])
        y.append(int(i % 3 != 0))  # two thirds attacks, whatever the features say
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int32)


def _probe_rows() -> list[list[float]]:
    nan = float("nan")
    return [
        [1.0, 1004.0, -3.0, 0.0],
        [3.0, 1030.0, 2.0, 0.0],
        [13.0, 6009.0, 55.0, 1.0],
        [17.0, 6050.0, 60.0, 1.0],
        [6.0, 3500.0, 25.0, 0.0],  # in the mixed band
        [8.0, 3400.0, 24.0, 0.0],
        [10.0, 4000.0, 30.0, 0.0],
        [nan, 6009.0, 55.0, 1.0],  # missing feature -> default direction
    ]


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    X, y = _training_data()
    clf = xgb.XGBClassifier(
        n_estimators=12,
        max_depth=3,
        learning_rate=0.3,
        tree_method="hist",
        n_jobs=1,
        random_state=0,
        verbosity=0,
    )
    clf.fit(X, y)

    stm_path = DATA_DIR / "tree_tiny.stm"
    export_xgboost_binary(
        clf.get_booster(),
        n_features=4,
        classes=CLASSES,
        path=stm_path,
        reference_rows=X,
        threshold=THRESHOLD,
    )

    ref = load_tree_model(stm_path)
    probes = _probe_rows()
    ref_probs = ref.predict_proba(probes)
    ref_labels = ref.predict(probes)

    # Parity gate: the reference must reproduce XGBoost's own probabilities.
    xgb_probs = clf.predict_proba(np.asarray(probes, dtype=np.float32))[:, 1]
    max_err = max(abs(a - b) for a, b in zip(ref_probs, xgb_probs, strict=True))
    if max_err > 1e-5:
        raise SystemExit(f"reference scorer disagrees with XGBoost (max err {max_err:.3g})")
    at_half = [CLASSES[p >= 0.5] for p in ref_probs]
    if ref_labels == at_half or len(set(ref_labels)) != 2:
        raise SystemExit("the probes do not exercise the threshold")

    csv_path = DATA_DIR / "tree_tiny_vectors.csv"
    with csv_path.open("w", encoding="utf-8") as fh:
        fh.write("f0,f1,f2,f3,prob,label\n")
        for row, p, lbl in zip(probes, ref_probs, ref_labels, strict=True):
            cells = ",".join(f"{v:.6g}" for v in row)
            fh.write(f"{cells},{p:.9g},{lbl}\n")

    print(f"wrote {stm_path} ({stm_path.stat().st_size} bytes, {len(ref.trees)} trees)")
    print(f"wrote {csv_path} ({len(probes)} vectors); classes {ref.classes}")
    print(f"XGBoost parity OK (max err {max_err:.2e}); base_margin {ref.base_margin:.6g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
