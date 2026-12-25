"""Tests for .slm model export / load (stdlib, synthetic)."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from sentinelml.models.export import (
    MAGIC,
    SerializedLinearModel,
    export_linear_model,
    load_linear_model,
)
from sentinelml.models.linear import LogisticRegression


def _fit() -> LogisticRegression:
    X: list[list[float]] = []
    y: list[str] = []
    for i in range(20):
        X.append([float(i % 5), 1000.0 + i, -3.0 + i])
        y.append("benign")
    for i in range(20):
        X.append([10.0 + float(i % 5), 5000.0 + i, 40.0 + i])
        y.append("attack")
    return LogisticRegression(learning_rate=0.5, n_iterations=300).fit(X, y)


def test_round_trip_preserves_parameters(tmp_path: Path) -> None:
    model = _fit()
    p = export_linear_model(model, tmp_path / "m.slm")
    loaded = load_linear_model(p)
    assert isinstance(loaded, SerializedLinearModel)
    assert loaded.classes == ("attack", "benign")
    assert loaded.n_features == 3
    # float32 round-trip: exporter stored float32, so compare at float32 precision.
    assert loaded.weights == pytest.approx(model.weights_, abs=1e-6)
    assert loaded.mean == pytest.approx(model._mean, abs=1e-3)
    assert loaded.scale == pytest.approx(model._scale, abs=1e-3)
    assert loaded.bias == pytest.approx(model.bias_, abs=1e-6)


def test_predictions_match_trainer(tmp_path: Path) -> None:
    model = _fit()
    loaded = load_linear_model(export_linear_model(model, tmp_path / "m.slm"))
    X = [[1.0, 1002.0, -1.0], [12.0, 5003.0, 44.0], [5.0, 3000.0, 20.0]]
    assert loaded.predict(X) == model.predict(X)
    # Probabilities agree to float32 tolerance (storage rounds to float32).
    assert loaded.predict_proba(X) == pytest.approx(model.predict_proba(X), abs=1e-4)


def test_effective_weights_reproduce_z(tmp_path: Path) -> None:
    model = _fit()
    loaded = load_linear_model(export_linear_model(model, tmp_path / "m.slm"))
    bp, wp = loaded.effective_weights()
    for row in [[1.0, 1002.0, -1.0], [12.0, 5003.0, 44.0]]:
        z_std = loaded._z(row)
        z_dot = bp + sum(wp[j] * row[j] for j in range(loaded.n_features))
        assert z_dot == pytest.approx(z_std, abs=1e-4)


def test_magic_and_header_bytes(tmp_path: Path) -> None:
    model = _fit()
    p = export_linear_model(model, tmp_path / "m.slm")
    raw = p.read_bytes()
    assert raw[:4] == MAGIC
    magic, version, kind, k = struct.unpack_from("<4sIII", raw, 0)
    assert (magic, version, kind, k) == (MAGIC, 1, 1, 3)


def test_export_unfitted_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unfitted"):
        export_linear_model(LogisticRegression(), tmp_path / "m.slm")


def test_load_bad_magic_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.slm"
    bad.write_bytes(b"XXXX" + bytes(32))
    with pytest.raises(ValueError, match="magic"):
        load_linear_model(bad)


def test_load_truncated_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="too small"):
        (tmp_path / "t.slm").write_bytes(b"SLM")
        load_linear_model(tmp_path / "t.slm")


def test_load_bad_version_raises(tmp_path: Path) -> None:
    raw = bytearray(struct.pack("<4sIII", MAGIC, 99, 1, 0))
    (tmp_path / "v.slm").write_bytes(raw)
    with pytest.raises(ValueError, match="version"):
        load_linear_model(tmp_path / "v.slm")
