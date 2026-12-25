"""Tests for the materialised-output loader (sentinelml.models.dataset)."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from sentinelml.data.ingest import IngestConfig
from sentinelml.data.materialize import materialize
from sentinelml.data.split import SplitConfig
from sentinelml.models.baseline import MostFrequentClassifier
from sentinelml.models.dataset import Dataset, load_manifest, load_split, to_binary
from sentinelml.models.metrics import classification_report

HEADER = "f1,f2,Timestamp,Label"


def _materialize_synthetic(tmp_path: Path, rows: list[str]) -> Path:
    csv = tmp_path / "d.csv"
    csv.write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="latin-1")
    cfg = IngestConfig(
        label_column="Label",
        timestamp_column="Timestamp",
        split=SplitConfig(train_frac=0.6, val_frac=0.2, embargo=0.0),
    )
    out = tmp_path / "mat"
    materialize(csv, out, cfg)
    return out


def test_load_split_round_trips_values(tmp_path: Path) -> None:
    rows = [f"{i},{i * 2},{i * 1000},BENIGN" for i in range(10)]
    out = _materialize_synthetic(tmp_path, rows)
    train = load_split(out, "train")
    assert isinstance(train, Dataset)
    assert train.feature_names == ["f1", "f2"]
    assert train.n_features == 2
    assert train.n_rows == 6
    # first train row is (0, 0), second (1, 2), ... stored as float32.
    assert train.X[0] == [0.0, 0.0]
    assert train.X[2] == [2.0, 4.0]
    assert train.y == ["Benign"] * 6


def test_load_split_rows_align_with_labels(tmp_path: Path) -> None:
    rows = [f"{i},{i},{i * 1000},BENIGN" for i in range(10)]
    out = _materialize_synthetic(tmp_path, rows)
    for split in ("train", "val", "test"):
        ds = load_split(out, split)
        assert len(ds.X) == len(ds.y)


def test_load_manifest(tmp_path: Path) -> None:
    rows = [f"{i},{i},{i * 1000},BENIGN" for i in range(10)]
    out = _materialize_synthetic(tmp_path, rows)
    manifest = load_manifest(out)
    assert manifest["n_features"] == 2
    assert manifest["dtype"] == "float32"


def test_load_split_detects_misaligned_matrix(tmp_path: Path) -> None:
    rows = [f"{i},{i},{i * 1000},BENIGN" for i in range(10)]
    out = _materialize_synthetic(tmp_path, rows)
    # Corrupt train.f32 by appending a stray float (not a whole row).
    with (out / "train.f32").open("ab") as fh:
        fh.write(struct.pack("<f", 1.0))
    with pytest.raises(ValueError, match="not a multiple of"):
        load_split(out, "train")


def test_to_binary_maps_benign_vs_attack() -> None:
    labels = ["Benign", "DoS-Hulk", "Benign", "PortScan"]
    assert to_binary(labels) == ["benign", "attack", "benign", "attack"]


def test_end_to_end_materialize_load_fit_evaluate(tmp_path: Path) -> None:
    # Mixed classes -> materialise -> load -> baseline -> metrics, all stdlib.
    rows = [f"{i},{i},{i * 1000},BENIGN" for i in range(8)]
    rows += [f"{100 + i},{i},{(20 + i) * 1000},DoS Hulk" for i in range(4)]
    out = _materialize_synthetic(tmp_path, rows)

    train = load_split(out, "train")
    test = load_split(out, "test")
    model = MostFrequentClassifier().fit(train.X, to_binary(train.y))
    preds = model.predict(test.X)
    report = classification_report(to_binary(test.y), preds)
    assert report.n == test.n_rows
    assert 0.0 <= report.accuracy <= 1.0
