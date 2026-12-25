#!/usr/bin/env python3
"""Generate the C++ engine's cross-language test fixture.

Fits a small, deterministic logistic regression and writes two committed files
the C++ parity test reads:

* ``cpp/tests/data/linear_tiny.slm`` — the model in the .slm format
* ``cpp/tests/data/linear_tiny_vectors.csv`` — input rows with the probability
  and label the Python reference scorer produces, so the C++ port is checked
  against the trainer's own numbers (float32 tolerance).

Deterministic (zero-init training, fixed data), so re-running reproduces the
fixture byte-for-byte. Run from the repo root:

    PYTHONPATH=src python scripts/make_cpp_fixture.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from sentinelml.models.export import export_linear_model, load_linear_model
from sentinelml.models.linear import LogisticRegression

DATA_DIR = Path("cpp/tests/data")


def _training_data() -> tuple[list[list[float]], list[str]]:
    """Four features on deliberately different scales; two separated clusters."""
    X: list[list[float]] = []
    y: list[str] = []
    for i in range(24):
        X.append([float(i % 6), 1000.0 + 2 * i, -5.0 + i * 0.5, 0.0])
        y.append("benign")
    for i in range(24):
        X.append([12.0 + float(i % 6), 6000.0 + 3 * i, 50.0 + i * 0.5, 1.0])
        y.append("attack")
    return X, y


def _probe_rows() -> list[list[float]]:
    return [
        [1.0, 1004.0, -3.0, 0.0],
        [3.0, 1030.0, 2.0, 0.0],
        [13.0, 6009.0, 55.0, 1.0],
        [17.0, 6050.0, 60.0, 1.0],
        [6.0, 3500.0, 25.0, 0.0],  # ambiguous, mid-way
    ]


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    X, y = _training_data()
    model = LogisticRegression(learning_rate=0.5, n_iterations=400).fit(X, y)

    slm_path = DATA_DIR / "linear_tiny.slm"
    export_linear_model(model, slm_path)

    # Score the probes with the loaded reference (float32-rounded, the exact
    # values the C++ engine must reproduce).
    ref = load_linear_model(slm_path)
    rows = _probe_rows()
    probs = ref.predict_proba(rows)
    labels = ref.predict(rows)

    csv_path = DATA_DIR / "linear_tiny_vectors.csv"
    with csv_path.open("w", encoding="utf-8") as fh:
        fh.write("f0,f1,f2,f3,prob,label\n")
        for row, p, lbl in zip(rows, probs, labels, strict=True):
            cells = ",".join(f"{v:.6g}" for v in row)
            fh.write(f"{cells},{p:.9g},{lbl}\n")

    print(f"wrote {slm_path} ({slm_path.stat().st_size} bytes)")
    print(f"wrote {csv_path} ({len(rows)} vectors); classes {ref.classes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
