"""Tests for stage-3 materialisation (src/sentinelml/data/materialize.py).

All on tiny synthetic CSV fixtures; no dataset required.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

from sentinelml.data.ingest import IngestConfig
from sentinelml.data.materialize import f32_value, materialize
from sentinelml.data.split import SplitConfig

HEADER = "f1,f2,Timestamp,Label"


def _write(path: Path, rows: list[str]) -> None:
    path.write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="latin-1")


def _config(**kw: object) -> IngestConfig:
    base: dict[str, object] = {
        "label_column": "Label",
        "timestamp_column": "Timestamp",
        "split": SplitConfig(train_frac=0.6, val_frac=0.2, embargo=0.0),
    }
    base.update(kw)
    return IngestConfig(**base)  # type: ignore[arg-type]


def _read_f32(path: Path) -> list[float]:
    data = path.read_bytes()
    return list(struct.unpack(f"<{len(data) // 4}f", data))  # decode as little-endian


# --- f32_value --------------------------------------------------------------


def test_f32_value_edge_cases() -> None:
    assert math.isnan(f32_value(""))
    assert math.isnan(f32_value("   "))
    assert math.isnan(f32_value("not-a-number"))
    assert f32_value("1.5") == 1.5
    assert f32_value("1e40") == math.inf
    assert f32_value("-1e40") == -math.inf


# --- materialise ------------------------------------------------------------


def test_materialize_writes_matrix_labels_manifest(tmp_path: Path) -> None:
    rows = [f"{i},{i * 2},{i * 1000},BENIGN" for i in range(10)]
    csv = tmp_path / "d.csv"
    _write(csv, rows)
    res = materialize(csv, tmp_path / "out", _config())

    assert res.feature_names == ["f1", "f2"]
    assert res.n_features == 2
    assert res.counts == {"train": 6, "val": 2, "test": 2}

    # train rows are the first 6 (temporal order == file order here).
    train = _read_f32(res.paths["train"]["features"])
    assert train == [0, 0, 1, 2, 2, 4, 3, 6, 4, 8, 5, 10]
    assert len(train) == 6 * res.n_features

    labels = res.paths["train"]["labels"].read_text().split()
    assert labels == ["Benign"] * 6

    manifest = json.loads(res.manifest_path.read_text())
    assert manifest["dtype"] == "float32"
    assert manifest["byte_order"] == "little"
    assert manifest["n_features"] == 2
    assert manifest["feature_names"] == ["f1", "f2"]
    assert manifest["splits"]["train"]["n_rows"] == 6
    assert manifest["classes"] == ["Benign"]


def test_materialize_matrix_row_count_matches_labels(tmp_path: Path) -> None:
    rows = [f"{i},{i},{i * 1000},BENIGN" for i in range(10)]
    csv = tmp_path / "d.csv"
    _write(csv, rows)
    res = materialize(csv, tmp_path / "out", _config())
    for split, info in res.paths.items():
        feats = _read_f32(info["features"])
        n_label = len(info["labels"].read_text().split())
        assert len(feats) == n_label * res.n_features
        assert n_label == res.counts[split]


def test_materialize_excludes_dedup_dropped_rows(tmp_path: Path) -> None:
    # Two identical Benign rows -> one is an exact duplicate, must not be written.
    rows = ["1,1,0,BENIGN", "1,1,1000,BENIGN", "2,2,2000,BENIGN", "3,3,3000,BENIGN"]
    csv = tmp_path / "d.csv"
    _write(csv, rows)
    res = materialize(csv, tmp_path / "out", _config())
    total = sum(res.counts.values())
    assert total == 3  # 4 input - 1 exact duplicate


def test_materialize_excludes_embargo_dropped_rows(tmp_path: Path) -> None:
    # With a wide embargo, boundary flows are dropped and must not be written.
    rows = [f"{i},{i},{i * 1000},BENIGN" for i in range(10)]
    csv = tmp_path / "d.csv"
    _write(csv, rows)
    cfg = _config(split=SplitConfig(train_frac=0.6, val_frac=0.2, embargo=120.0))
    res = materialize(csv, tmp_path / "out", cfg)
    # embargo drops some rows, so fewer than 10 are written.
    assert sum(res.counts.values()) < 10


def test_materialize_counts_match_ingest_summary(tmp_path: Path) -> None:
    from sentinelml.data.ingest import run_ingest

    rows = [f"{i},{i * 2},{i * 1000},BENIGN" for i in range(10)]
    csv = tmp_path / "d.csv"
    _write(csv, rows)
    cfg = _config()
    result = run_ingest(csv, cfg)
    res = materialize(csv, tmp_path / "out", cfg, result=result)
    split = result.summary()["split"]
    assert res.counts["train"] == split["train"]
    assert res.counts["val"] == split["val"]
    assert res.counts["test"] == split["test"]


def test_materialize_values_are_float32_rounded(tmp_path: Path) -> None:
    # A value with more precision than float32 is stored rounded.
    rows = ["0.1,100000000,0,BENIGN", "2,3,1000,BENIGN", "4,5,2000,BENIGN"]
    csv = tmp_path / "d.csv"
    _write(csv, rows)
    res = materialize(csv, tmp_path / "out", _config())
    # row 0 is the earliest -> train. 0.1 is not exactly representable in f32.
    train = _read_f32(res.paths["train"]["features"])
    assert train[0] == struct.unpack("<f", struct.pack("<f", 0.1))[0]
    assert train[0] != 0.1  # genuinely rounded


def test_materialize_header_only_source(tmp_path: Path) -> None:
    # A header but no data rows: schema is known from the header, zero rows out.
    csv = tmp_path / "empty.csv"
    csv.write_text(HEADER + "\n", encoding="latin-1")
    res = materialize(csv, tmp_path / "out", _config())
    assert res.counts == {"train": 0, "val": 0, "test": 0}
    assert res.feature_names == ["f1", "f2"]
    assert res.n_features == 2
    assert res.paths["train"]["features"].read_bytes() == b""
    assert res.manifest_path.exists()
