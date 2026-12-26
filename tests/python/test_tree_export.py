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


def test_values_exactly_on_thresholds_match_xgboost(tmp_path: Path) -> None:
    """Few distinct, non-dyadic values: most rows sit exactly on a split threshold.

    Regression: comparing float32 features with float64 thresholds misrouted these.
    """
    rng = np.random.default_rng(1)
    X = (rng.integers(0, 12, size=(600, 5)) / 10.0).astype(np.float32)
    y = ((X[:, 0] * X[:, 1] + X[:, 2]) > 0.9).astype(np.int32)
    clf = xgb.XGBClassifier(n_estimators=20, max_depth=4, tree_method="hist", n_jobs=1).fit(X, y)
    path = export_xgboost_binary(
        clf.get_booster(), 5, ("benign", "attack"), tmp_path / "m.stm", reference_rows=X
    )
    model = load_tree_model(path)
    thresholds = {(n.feature, n.threshold) for t in model.trees for n in t if not n.is_leaf}
    assert any(thr in X[:, f] for f, thr in thresholds)  # the case is really exercised

    ref = model.predict_proba(X.tolist())
    want = clf.predict_proba(X)[:, 1]
    assert max(abs(a - b) for a, b in zip(ref, want, strict=True)) < 1e-5


def test_infinity_is_scored_as_missing(tmp_path: Path) -> None:
    clf, X = _trained()
    path = export_xgboost_binary(
        clf.get_booster(), 5, ("benign", "attack"), tmp_path / "m.stm", reference_rows=X[:16]
    )
    model = load_tree_model(path)
    for row in X[:20]:
        for j in range(5):
            missing, pos_inf, neg_inf = row.copy(), row.copy(), row.copy()
            missing[j], pos_inf[j], neg_inf[j] = np.nan, np.inf, -np.inf
            want = model.margin(missing.tolist())
            assert model.margin(pos_inf.tolist()) == want
            assert model.margin(neg_inf.tolist()) == want


def test_labels_and_classify(tmp_path: Path) -> None:
    clf, X = _trained()
    path = export_xgboost_binary(
        clf.get_booster(), 5, ("benign", "attack"), tmp_path / "m.stm", reference_rows=X[:16]
    )
    model = load_tree_model(path)
    assert model.classes == ("benign", "attack")
    preds = model.predict(X[:20].tolist())
    assert set(preds) <= {"benign", "attack"}


def test_threshold_is_stored_and_moves_labels(tmp_path: Path) -> None:
    clf, X = _trained()
    export = {"reference_rows": X[:16], "path": tmp_path / "m.stm"}
    rows = X[:60].tolist()
    path = export_xgboost_binary(clf.get_booster(), 5, ("benign", "attack"), **export)
    default = load_tree_model(path)
    assert default.threshold == 0.0

    margins = [default.margin(row) for row in rows]
    cut = sorted(margins)[45]  # an actual margin, so a row sits exactly on it
    path = export_xgboost_binary(
        clf.get_booster(), 5, ("benign", "attack"), threshold=cut, **export
    )
    model = load_tree_model(path)
    assert model.threshold == pytest.approx(cut)
    want = ["attack" if m >= model.threshold else "benign" for m in margins]
    assert model.predict(rows) == want
    assert want != default.predict(rows)
    with pytest.raises(ValueError, match="finite"):
        export_xgboost_binary(
            clf.get_booster(), 5, ("benign", "attack"), threshold=float("nan"), **export
        )


def test_version_1_files_keep_the_half_cutoff(tmp_path: Path) -> None:
    """Version 1 is version 2 without the trailing threshold."""
    clf, X = _trained()
    path = export_xgboost_binary(
        clf.get_booster(),
        5,
        ("benign", "attack"),
        tmp_path / "m.stm",
        reference_rows=X[:16],
        threshold=2.5,
    )
    raw = bytearray(path.read_bytes()[:-4])
    raw[4:8] = (1).to_bytes(4, "little")
    path.write_bytes(raw)
    model = load_tree_model(path)
    assert model.threshold == 0.0
    rows = X[:60].tolist()
    assert model.predict(rows) == [("benign", "attack")[c] for c in clf.predict(X[:60])]

    raw[4:8] = (3).to_bytes(4, "little")
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="version 3"):
        load_tree_model(path)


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
