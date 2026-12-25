"""Tests for the stage-2 ingest scaffolding (src/sentinelml/data/ingest.py).

Everything runs on tiny synthetic CSV / zip fixtures built in a tmp dir; no
dataset is downloaded or required.
"""

from __future__ import annotations

import json
import struct
import zipfile
from pathlib import Path

import pytest

from sentinelml.data.ingest import (
    IngestConfig,
    default_episode_key,
    feature_key,
    iter_members,
    run_ingest,
    stream_records,
    write_report,
)
from sentinelml.data.labels import LabelError
from sentinelml.data.split import SplitConfig

HEADER = "f1,f2,Timestamp,Label"


def _write_csv(path: Path, rows: list[str], header: str = HEADER) -> None:
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="latin-1")


def _config(**kw: object) -> IngestConfig:
    base: dict[str, object] = {
        "label_column": "Label",
        "timestamp_column": "Timestamp",
    }
    base.update(kw)
    return IngestConfig(**base)  # type: ignore[arg-type]


# --- feature_key -----------------------------------------------------------


def test_feature_key_is_deterministic_and_order_sensitive() -> None:
    assert feature_key(["1.0", "2.0"]) == feature_key(["1.0", "2.0"])
    assert feature_key(["1.0", "2.0"]) != feature_key(["2.0", "1.0"])


def test_feature_key_collapses_on_float32_rounding() -> None:
    # 1.0 and 1.0 + 1e-10: the perturbation is far below float32 epsilon, so
    # both round to the same float32 bytes and therefore the same key.
    assert struct.pack("<f", 1.0) == struct.pack("<f", 1.0000000001)
    assert feature_key(["1.0"]) == feature_key(["1.0000000001"])


def test_feature_key_distinguishes_values_above_float32_epsilon() -> None:
    assert feature_key(["1.0"]) != feature_key(["1.01"])


def test_feature_key_empty_is_nan_and_stable() -> None:
    assert feature_key([""]) == feature_key(["   "])
    # NaN feature cells are a stable key, not an error.
    assert isinstance(feature_key(["", "nan"]), int)


def test_feature_key_handles_out_of_range_floats() -> None:
    # 1e40 overflows float32 -> +inf; still a key, not a crash.
    assert isinstance(feature_key(["1e40"]), int)
    assert feature_key(["1e40"]) == feature_key(["1e41"])  # both saturate to +inf


# --- episode key -----------------------------------------------------------


def test_default_episode_key_buckets_by_day() -> None:
    assert default_episode_key("DoS-Hulk", 10.0) == (0, "DoS-Hulk")
    assert default_episode_key("DoS-Hulk", 86_400.0) == (1, "DoS-Hulk")
    assert default_episode_key("Benign", 10.0) == (0, "Benign")


# --- iter_members / streaming ---------------------------------------------


def test_iter_members_single_file(tmp_path: Path) -> None:
    csv_path = tmp_path / "day1.csv"
    _write_csv(csv_path, ["1,2,0,BENIGN", "3,4,1,DoS Hulk"])
    # Rows must be consumed while the member is current (streaming contract).
    collected = []
    count = 0
    for name, header, rows in iter_members(csv_path):
        count += 1
        assert name == "day1.csv"
        assert header == ["f1", "f2", "Timestamp", "Label"]
        collected = list(rows)
    assert count == 1
    assert collected == [["1", "2", "0", "BENIGN"], ["3", "4", "1", "DoS Hulk"]]


def test_iter_members_directory_sorted(tmp_path: Path) -> None:
    _write_csv(tmp_path / "b.csv", ["1,2,0,BENIGN"])
    _write_csv(tmp_path / "a.csv", ["3,4,0,DoS Hulk"])
    names = [name for name, _h, _r in iter_members(tmp_path)]
    assert names == ["a.csv", "b.csv"]


def test_iter_members_streams_from_zip(tmp_path: Path) -> None:
    zip_path = tmp_path / "data.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("day1.csv", HEADER + "\n1,2,0,BENIGN\n")
        zf.writestr("day2.csv", HEADER + "\n3,4,0,DoS Hulk\n")
        zf.writestr("readme.txt", "not a csv")
    members = list(iter_members(zip_path))
    assert [name for name, _h, _r in members] == ["day1.csv", "day2.csv"]


def test_stream_records_maps_labels_and_timestamps(tmp_path: Path) -> None:
    csv_path = tmp_path / "d.csv"
    _write_csv(csv_path, ["1,2,5,BENIGN", "3,4,7,DoS Hulk"])
    recs = list(stream_records(csv_path, _config()))
    assert [r.canonical for r in recs] == ["Benign", "DoS-Hulk"]
    assert [r.family for r in recs] == ["Benign", "DoS"]
    assert [r.timestamp for r in recs] == [5.0, 7.0]


def test_stream_records_skips_malformed_and_reports(tmp_path: Path) -> None:
    csv_path = tmp_path / "d.csv"
    _write_csv(csv_path, ["1,2,0,BENIGN", "oops,too,few", "3,4,0,DoS Hulk"])
    seen: list[tuple[str, int]] = []
    recs = list(stream_records(csv_path, _config(), on_malformed=lambda m, i: seen.append((m, i))))
    assert [r.canonical for r in recs] == ["Benign", "DoS-Hulk"]
    assert seen == [("d.csv", 1)]


def test_stream_records_mis_encoded_0x96_label(tmp_path: Path) -> None:
    # The real CSVs write "Web Attack <0x96> Brute Force" with a Windows-1252
    # byte; labels.py folds it. Written as raw bytes so the quirk is genuine.
    csv_path = tmp_path / "web.csv"
    line = b"1,2,0,Web Attack \x96 Brute Force\n"
    csv_path.write_bytes(HEADER.encode("latin-1") + b"\n" + line)
    recs = list(stream_records(csv_path, _config()))
    assert recs[0].canonical == "WebAttack-BruteForce"
    assert recs[0].family == "WebAttack"


def test_stream_records_unmapped_label_raises(tmp_path: Path) -> None:
    csv_path = tmp_path / "bad.csv"
    _write_csv(csv_path, ["1,2,0,TotallyNewAttack"])
    with pytest.raises(LabelError):
        list(stream_records(csv_path, _config()))


# --- run_ingest: dedup then split composition ------------------------------


def test_run_ingest_counts_rows_and_malformed(tmp_path: Path) -> None:
    csv_path = tmp_path / "d.csv"
    _write_csv(csv_path, ["1,2,0,BENIGN", "bad,row", "3,4,0,DoS Hulk"])
    result = run_ingest(csv_path, _config())
    assert result.n_rows == 2
    assert result.n_malformed == 1


def test_run_ingest_drops_exact_duplicate_before_split(tmp_path: Path) -> None:
    # Two identical Benign flows -> one is an exact duplicate and never reaches
    # the split; the survivor's key is unique among kept rows.
    csv_path = tmp_path / "d.csv"
    _write_csv(csv_path, ["1,2,0,BENIGN", "1,2,0,BENIGN", "9,9,0,BENIGN"])
    result = run_ingest(csv_path, _config())
    assert result.dedup.dropped_exact == 1
    assert result.assignments.count("drop") >= 1


def test_run_ingest_drops_conflicting_group(tmp_path: Path) -> None:
    # Same features, different labels -> both dropped as conflicting.
    csv_path = tmp_path / "d.csv"
    _write_csv(csv_path, ["5,5,0,BENIGN", "5,5,0,DoS Hulk"])
    result = run_ingest(csv_path, _config())
    assert result.dedup.dropped_conflicting == 2
    assert result.assignments == ["drop", "drop"]


def test_run_ingest_temporal_split_per_episode(tmp_path: Path) -> None:
    # 10 distinct Benign flows in one episode (day 0), spaced so no embargo
    # applies -> 6 train / 2 val / 2 test by the default fractions.
    rows = [f"{i},{i * 2},{i * 1000},BENIGN" for i in range(10)]
    csv_path = tmp_path / "d.csv"
    _write_csv(csv_path, rows)
    cfg = _config(split=SplitConfig(train_frac=0.6, val_frac=0.2, embargo=0.0))
    result = run_ingest(csv_path, cfg)
    summary = result.summary()
    assert summary["split"] == {"train": 6, "val": 2, "test": 2, "embargo_drop": 0}
    assert summary["per_class"]["Benign"] == {
        "input": 10,
        "dropped_exact": 0,
        "dropped_conflicting": 0,
        "train": 6,
        "val": 2,
        "test": 2,
        "embargo_drop": 0,
    }


def test_run_ingest_assignments_aligned_to_input_order(tmp_path: Path) -> None:
    rows = [f"{i},{i},{i * 1000},BENIGN" for i in range(5)]
    csv_path = tmp_path / "d.csv"
    _write_csv(csv_path, rows)
    cfg = _config(split=SplitConfig(train_frac=0.6, val_frac=0.2, embargo=0.0))
    result = run_ingest(csv_path, cfg)
    assert len(result.assignments) == result.n_rows == 5


def test_run_ingest_across_zip_members(tmp_path: Path) -> None:
    zip_path = tmp_path / "data.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("day1.csv", HEADER + "\n1,1,0,BENIGN\n2,2,100,DoS Hulk\n")
        zf.writestr("day2.csv", HEADER + "\n3,3,0,BENIGN\n")
    result = run_ingest(zip_path, _config())
    assert result.n_rows == 3
    assert set(result.canonical) == {"Benign", "DoS-Hulk"}
    assert result.members == ["day1.csv", "day2.csv"]


# --- feature column selection ---------------------------------------------


def test_feature_columns_default_excludes_label_and_timestamp(tmp_path: Path) -> None:
    # Two rows with identical f1,f2 but different Timestamp must still collide,
    # because Timestamp is not a feature by default.
    csv_path = tmp_path / "d.csv"
    _write_csv(csv_path, ["1,2,10,BENIGN", "1,2,20,BENIGN"])
    result = run_ingest(csv_path, _config())
    assert result.dedup.dropped_exact == 1


def test_explicit_feature_columns_and_exclude(tmp_path: Path) -> None:
    csv_path = tmp_path / "d.csv"
    _write_csv(csv_path, ["1,2,0,BENIGN", "1,99,0,BENIGN"])
    # Only f1 is a feature -> the two rows collide despite differing f2.
    cfg = _config(feature_columns=["f1"])
    assert run_ingest(csv_path, cfg).dedup.dropped_exact == 1
    # f2 included -> they differ, no duplicate.
    cfg2 = _config(feature_columns=["f1", "f2"])
    assert run_ingest(csv_path, cfg2).dedup.dropped_exact == 0


# --- report writing --------------------------------------------------------


def test_write_report_emits_summary_and_manifest(tmp_path: Path) -> None:
    csv_path = tmp_path / "d.csv"
    _write_csv(csv_path, ["5,5,0,BENIGN", "5,5,0,DoS Hulk", "7,7,0,BENIGN"])
    result = run_ingest(csv_path, _config())
    out = write_report(result, tmp_path / "results", version="test", write_manifest=True)
    summary = json.loads(out["summary"].read_text())
    assert summary["version"] == "test"
    assert summary["dedup"]["dropped_conflicting"] == 2
    manifest = json.loads(out["manifest"].read_text())
    reasons = {entry["reason"] for entry in manifest}
    assert "conflicting" in reasons
    assert all("member" in e and "row_index" in e for e in manifest)


# --- hybrid split: temporal for Benign, grouped for attacks (D12) -----------

GHEADER = "Flow ID,f1,Timestamp,Label"


def _gwrite(path: Path, rows: list[str]) -> None:
    path.write_text(GHEADER + "\n" + "\n".join(rows) + "\n", encoding="latin-1")


def _gconfig(**kw: object) -> IngestConfig:
    base: dict[str, object] = {
        "label_column": "Label",
        "timestamp_column": "Timestamp",
        "exclude_columns": ["Flow ID"],  # identifier: not a feature, but the group key
        "split": SplitConfig(train_frac=0.6, val_frac=0.2, embargo=120.0),
    }
    base.update(kw)
    return IngestConfig(**base)  # type: ignore[arg-type]


def test_dense_attack_burst_gets_nonempty_val_via_grouping(tmp_path: Path) -> None:
    # 10 distinct DoS-Hulk flows in a <10s burst, 10 distinct connections.
    # Under a temporal split the 120s embargo would wipe val to 0; the grouped
    # split keeps connections whole and yields a real 6/2/2.
    rows = [f"c{i},{i},{i},DoS Hulk" for i in range(10)]
    csv_path = tmp_path / "attack.csv"
    _gwrite(csv_path, rows)
    s = run_ingest(csv_path, _gconfig()).summary()
    hulk = s["per_class"]["DoS-Hulk"]
    assert hulk["embargo_drop"] == 0  # grouped split never embargoes
    assert (hulk["train"], hulk["val"], hulk["test"]) == (6, 2, 2)


def test_benign_still_uses_temporal_split_with_embargo(tmp_path: Path) -> None:
    # A dense Benign burst still goes through the temporal split, so the embargo
    # still drops boundary flows (temporal path is unchanged for Benign).
    rows = [f"c{i},{i},{i},BENIGN" for i in range(10)]
    csv_path = tmp_path / "benign.csv"
    _gwrite(csv_path, rows)
    s = run_ingest(csv_path, _gconfig()).summary()
    assert s["per_class"]["Benign"]["embargo_drop"] > 0


def test_grouped_split_keeps_connections_together(tmp_path: Path) -> None:
    # Flows sharing a Flow ID must land in the same split.
    rows = []
    for conn in range(8):
        for _ in range(3):  # 3 flows per connection, distinct features
            rows.append(f"conn{conn},{conn}{len(rows)},{len(rows)},PortScan")
    csv_path = tmp_path / "scan.csv"
    _gwrite(csv_path, rows)
    result = run_ingest(csv_path, _gconfig())
    # Rebuild connection -> splits from input order (all rows are PortScan, kept).
    conns = [f"conn{c}" for c in range(8) for _ in range(3)]
    by_conn: dict[str, set[str]] = {}
    for conn, assign in zip(conns, result.assignments, strict=True):
        by_conn.setdefault(conn, set()).add(assign)
    assert all(len(splits) == 1 for splits in by_conn.values())


def test_temporal_families_is_configurable(tmp_path: Path) -> None:
    # Make DoS a temporal family too -> it should now embargo like Benign.
    rows = [f"c{i},{i},{i},DoS Hulk" for i in range(10)]
    csv_path = tmp_path / "attack.csv"
    _gwrite(csv_path, rows)
    cfg = _gconfig(temporal_families=frozenset({"Benign", "DoS"}))
    s = run_ingest(csv_path, cfg).summary()
    assert s["per_class"]["DoS-Hulk"]["embargo_drop"] > 0


def test_write_report_omits_manifest_by_default(tmp_path: Path) -> None:
    # The per-row manifest is opt-in (it is hundreds of MB on real data).
    csv_path = tmp_path / "d.csv"
    _write_csv(csv_path, ["5,5,0,BENIGN", "5,5,0,DoS Hulk"])
    result = run_ingest(csv_path, _config())
    out = write_report(result, tmp_path / "results", version="test")
    assert "manifest" not in out
    assert out["summary"].exists()
