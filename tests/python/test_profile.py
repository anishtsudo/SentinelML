"""Tests for the stage-1 profiler (``sentinelml.data.profile``).

Fixtures are tiny synthetic CSVs that reproduce the known CICIDS2017 quirks
(research/methodology.md §3.9). They never need the real dataset, and the
profiler uses only the standard library, so these run on any CPython ≥ 3.11
with nothing installed but pytest.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sentinelml.data.profile import (
    classify_value,
    profile_file,
    profile_paths,
)


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="latin-1")
    return path


# --- classify_value ---------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "category"),
    [
        ("", "empty"),
        ("   ", "empty"),
        ("NaN", "nan"),
        ("nan", "nan"),
        ("Infinity", "pos_inf"),
        ("inf", "pos_inf"),
        ("-Infinity", "neg_inf"),
        ("42", "number"),
        ("-3.5", "number"),
        ("1e6", "number"),
        ("BENIGN", "string"),
    ],
)
def test_classify_value_categories(raw: str, category: str) -> None:
    assert classify_value(raw)[0] == category


def test_classify_value_parses_number() -> None:
    category, value = classify_value("-3.5")
    assert category == "number"
    assert value == -3.5


# --- per-column profiling ---------------------------------------------------


def test_leading_space_headers_are_normalized(tmp_path: Path) -> None:
    csv = _write(
        tmp_path / "a.csv",
        " Flow Duration, Total Fwd Packets, Label\n10,2,BENIGN\n20,3,BENIGN\n",
    )
    prof = profile_file(csv)
    names = [c["normalized_name"] for c in prof["columns"]]
    assert names == ["flow_duration", "total_fwd_packets", "label"]


def test_duplicate_column_preserved_by_index(tmp_path: Path) -> None:
    # CICIDS2017 ships two columns literally named "Fwd Header Length".
    csv = _write(
        tmp_path / "dup.csv",
        "Fwd Header Length,Fwd Header Length,Label\n32,32,BENIGN\n40,40,BENIGN\n",
    )
    prof = profile_file(csv)
    assert prof["n_columns"] == 3
    assert prof["columns"][0]["name"] == prof["columns"][1]["name"]
    assert [c["index"] for c in prof["columns"]] == [0, 1, 2]


def test_inf_and_nan_counts(tmp_path: Path) -> None:
    csv = _write(
        tmp_path / "inf.csv",
        "rate,Label\nInfinity,BENIGN\n-Infinity,BENIGN\nNaN,ATTACK\n1.5,ATTACK\n",
    )
    rate = profile_file(csv)["columns"][0]
    assert rate["pos_inf"] == 1
    assert rate["neg_inf"] == 1
    assert rate["nan"] == 1
    assert rate["number"] == 1
    assert rate["has_inf"] is True
    assert rate["has_nan"] is True
    assert rate["inferred_type"] == "float"


def test_negative_sentinel_counts_and_min(tmp_path: Path) -> None:
    csv = _write(
        tmp_path / "neg.csv",
        "init_win,Label\n-1,BENIGN\n-1,BENIGN\n8192,ATTACK\n",
    )
    col = profile_file(csv)["columns"][0]
    assert col["negative"] == 2
    assert col["min"] == -1
    assert col["max"] == 8192
    assert col["inferred_type"] == "int"


def test_numeric_type_inference(tmp_path: Path) -> None:
    csv = _write(
        tmp_path / "types.csv",
        "i,f,s,Label\n1,1.5,x,BENIGN\n2,2,y,BENIGN\n3,4,z,ATTACK\n",
    )
    cols = {c["normalized_name"]: c for c in profile_file(csv)["columns"]}
    assert cols["i"]["inferred_type"] == "int"
    assert cols["f"]["inferred_type"] == "float"
    assert cols["s"]["inferred_type"] == "string"
    assert cols["s"]["distinct"] == 3


def test_zero_count(tmp_path: Path) -> None:
    csv = _write(tmp_path / "z.csv", "v,Label\n0,BENIGN\n0,BENIGN\n5,ATTACK\n")
    col = profile_file(csv)["columns"][0]
    assert col["zero"] == 2


def test_malformed_rows_counted(tmp_path: Path) -> None:
    csv = _write(
        tmp_path / "ragged.csv",
        "a,b,Label\n1,2,BENIGN\n1,BENIGN\n3,4,ATTACK\n",
    )
    prof = profile_file(csv)
    assert prof["rows"] == 3
    assert prof["malformed_rows"] == 1
    # the malformed row contributes no column values
    assert prof["columns"][0]["count"] == 2


# --- labels -----------------------------------------------------------------


def test_label_counts(tmp_path: Path) -> None:
    csv = _write(
        tmp_path / "labels.csv",
        "v,Label\n1,BENIGN\n2,BENIGN\n3,ATTACK\n",
    )
    labels = profile_file(csv)["labels"]
    assert labels["BENIGN"]["count"] == 2
    assert labels["ATTACK"]["count"] == 1
    assert labels["BENIGN"]["ascii"] is True


def test_misencoded_label_bytes_preserved(tmp_path: Path) -> None:
    # The real dataset has "Web Attack \x96 Brute Force" with a Windows-1252
    # en-dash byte (0x96). Write raw bytes to reproduce it exactly.
    path = tmp_path / "enc.csv"
    path.write_bytes(b"v,Label\n1,BENIGN\n2,Web Attack \x96 Brute Force\n")
    labels = profile_file(path)["labels"]
    bad = [rec for name, rec in labels.items() if not rec["ascii"]]
    assert len(bad) == 1
    assert "96" in bad[0]["bytes_hex"]


# --- duplicates -------------------------------------------------------------


def test_exact_and_conflicting_duplicates(tmp_path: Path) -> None:
    csv = _write(
        tmp_path / "dups.csv",
        "a,b,Label\n"
        "1,2,BENIGN\n"
        "1,2,BENIGN\n"  # exact duplicate of row 1
        "1,2,ATTACK\n"  # same features, different label -> conflict
        "3,4,BENIGN\n",
    )
    dedup = profile_file(csv)["dedup"]
    assert dedup["distinct_feature_vectors"] == 2
    assert dedup["exact_duplicate_rows"] == 1
    assert dedup["label_conflicting_rows"] == 1


def test_dedup_can_be_disabled(tmp_path: Path) -> None:
    csv = _write(tmp_path / "nd.csv", "a,Label\n1,BENIGN\n1,BENIGN\n")
    assert "dedup" not in profile_file(csv, dedup=False)


# --- label-column resolution ------------------------------------------------


def test_label_column_defaults_to_last(tmp_path: Path) -> None:
    csv = _write(tmp_path / "x.csv", "a,b,c\n1,2,BENIGN\n")
    assert profile_file(csv)["label_column"] == "c"


def test_label_column_explicit_match(tmp_path: Path) -> None:
    csv = _write(tmp_path / "x.csv", "a,Label,c\n1,BENIGN,9\n")
    prof = profile_file(csv, label_column="label")
    assert prof["label_column"] == "Label"
    assert prof["label_column_index"] == 1


def test_label_column_missing_raises(tmp_path: Path) -> None:
    csv = _write(tmp_path / "x.csv", "a,b\n1,2\n")
    with pytest.raises(ValueError, match="label column"):
        profile_file(csv, label_column="nope")


def test_empty_file_raises(tmp_path: Path) -> None:
    csv = _write(tmp_path / "empty.csv", "")
    with pytest.raises(ValueError, match="empty"):
        profile_file(csv)


# --- directory profiling + JSON output --------------------------------------


def test_profile_paths_combines_files_and_writes_json(tmp_path: Path) -> None:
    data = tmp_path / "raw"
    data.mkdir()
    _write(data / "mon.csv", "v,Label\n1,BENIGN\n2,BENIGN\n")
    _write(data / "tue.csv", "v,Label\n3,BENIGN\n4,ATTACK\n")

    report = profile_paths([data], version="test")
    assert report["n_files"] == 2
    assert report["total_rows"] == 4
    assert report["total_labels"]["BENIGN"] == 3
    assert report["total_labels"]["ATTACK"] == 1
    assert report["peak_rss_bytes"] > 0

    out = tmp_path / "profile.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    round_trip = json.loads(out.read_text(encoding="utf-8"))
    assert round_trip["version"] == "test"
