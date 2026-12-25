"""Tests for the .stm tree-model exporter and reference scorer."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("xgboost")

import numpy as np  # noqa: E402
import xgboost as xgb  # noqa: E402

from sentinelml.models.tree_export import (  # noqa: E402
    export_xgboost_binary,
    load_tree_model,
)


def _trained(n_estimators: int = 10):
    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(size=(n, 5)).astype(np.float32)
    # Non-linear target so the trees actually branch.
    y = ((X[:, 0] * X[:, 1] + X[:, 2]) > 0).astype(np.int32)
    clf = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=3,
        learning_rate=0.3,
        tree_method="hist",
        n_jobs=1,
        random_state=0,
        verbosity=0,
    )
    clf.fit(X, y)
    return clf, X


def test_roundtrip_matches_xgboost(tmp_path: Path) -> None:
    clf, X = _trained()
    path = export_xgboost_binary(
        clf.get_booster(), 5, ("benign", "attack"), tmp_path / "m.stm", reference_rows=X[:16]
    )
    model = load_tree_model(path)

    probe = X[:40]
    ref = model.predict_proba(probe.tolist())
    want = clf.predict_proba(probe)[:, 1]
    assert max(abs(a - b) for a, b in zip(ref, want, strict=True)) < 1e-5


def test_missing_value_matches_xgboost(tmp_path: Path) -> None:
    clf, X = _trained()
    path = export_xgboost_binary(
        clf.get_booster(), 5, ("benign", "attack"), tmp_path / "m.stm", reference_rows=X[:16]
    )
    model = load_tree_model(path)

    row = X[0].copy()
    row[2] = np.nan  # force the default-direction path
    ref = model.predict_proba([row.tolist()])[0]
    want = float(clf.predict_proba(row.reshape(1, -1))[:, 1][0])
    assert abs(ref - want) < 1e-5


def test_labels_and_classify(tmp_path: Path) -> None:
    clf, X = _trained()
    path = export_xgboost_binary(
        clf.get_booster(), 5, ("benign", "attack"), tmp_path / "m.stm", reference_rows=X[:16]
    )
    model = load_tree_model(path)
    assert model.classes == ("benign", "attack")
    preds = model.predict(X[:20].tolist())
    assert set(preds) <= {"benign", "attack"}


def test_committed_fixture_is_consistent() -> None:
    """The committed .stm reproduces the probabilities in its companion CSV."""
    data = Path("cpp/tests/data")
    stm = data / "tree_tiny.stm"
    csv = data / "tree_tiny_vectors.csv"
    if not stm.exists() or not csv.exists():
        pytest.skip("tree fixture not generated")

    model = load_tree_model(stm)
    lines = csv.read_text(encoding="utf-8").strip().splitlines()[1:]
    for line in lines:
        *feats, prob, label = line.split(",")
        row = [float(v) for v in feats]  # float("nan") parses "nan"
        assert abs(model.predict_proba([row])[0] - float(prob)) < 1e-6
        assert model.predict([row])[0] == label


def test_bad_magic_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.stm"
    bad.write_bytes(b"XXXX" + b"\x00" * 64)
    with pytest.raises(ValueError, match="bad magic"):
        load_tree_model(bad)
