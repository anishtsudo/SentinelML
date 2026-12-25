"""Tests for label normalisation (``sentinelml.data.labels``)."""

from __future__ import annotations

import pytest

from sentinelml.data.labels import (
    FAMILIES,
    LABEL_MAP,
    LabelError,
    canonical_label,
    family_of,
    is_attempted,
    map_label,
    map_label_counts,
    normalize_label,
)


def test_every_mapped_family_is_known() -> None:
    assert {fam for _, fam in LABEL_MAP.values()} <= FAMILIES


@pytest.mark.parametrize(
    ("raw", "canonical", "family"),
    [
        ("BENIGN", "Benign", "Benign"),
        ("FTP-Patator", "FTP-Patator", "BruteForce"),
        ("SSH-Patator", "SSH-Patator", "BruteForce"),
        ("DoS Hulk", "DoS-Hulk", "DoS"),
        ("DoS slowloris", "DoS-Slowloris", "DoS"),
        ("Heartbleed", "Heartbleed", "Heartbleed"),
        ("Infiltration", "Infiltration", "Infiltration"),
        ("Bot", "Bot", "Bot"),
        ("PortScan", "PortScan", "PortScan"),
        ("DDoS", "DDoS", "DDoS"),
    ],
)
def test_known_labels_map(raw: str, canonical: str, family: str) -> None:
    assert map_label(raw) == (canonical, family)
    assert canonical_label(raw) == canonical
    assert family_of(raw) == family


@pytest.mark.parametrize(
    "raw",
    [
        "Web Attack \x96 Brute Force",  # 0x96 Windows-1252 dash, read as U+0096
        "Web Attack \u2013 Brute Force",  # en-dash
        "Web Attack \u2014 Brute Force",  # em-dash
        "Web Attack - Brute Force",  # ASCII hyphen
    ],
)
def test_dash_variants_fold(raw: str) -> None:
    assert map_label(raw) == ("WebAttack-BruteForce", "WebAttack")


def test_whitespace_and_case_insensitive() -> None:
    assert map_label("  dos   hulk ") == ("DoS-Hulk", "DoS")
    assert map_label(" BENIGN ") == ("Benign", "Benign")
    assert map_label("ddos") == ("DDoS", "DDoS")


def test_normalize_label_collapses_and_folds() -> None:
    assert normalize_label("  Web Attack \x96  Brute  Force ") == ("Web Attack - Brute Force")


def test_unmapped_label_raises_with_detail() -> None:
    with pytest.raises(LabelError) as excinfo:
        map_label("Mirai")
    msg = str(excinfo.value)
    assert "Mirai" in msg
    assert "bytes" in msg


@pytest.mark.parametrize(
    ("raw", "canonical", "family"),
    [
        # Improved CNS2022 release label strings (verified against real data).
        ("Portscan", "PortScan", "PortScan"),  # lowercase 's'
        ("Web Attack - SQL Injection", "WebAttack-SQLi", "WebAttack"),  # 'SQL' caps
        ("Botnet", "Bot", "Bot"),  # renamed from "Bot"
        ("Infiltration - Portscan", "Infiltration-PortScan", "Infiltration"),
    ],
)
def test_improved_release_labels_map(raw: str, canonical: str, family: str) -> None:
    assert map_label(raw) == (canonical, family)


@pytest.mark.parametrize(
    ("raw", "canonical", "family"),
    [
        ("DoS Hulk - Attempted", "DoS-Hulk", "DoS"),
        ("Botnet - Attempted", "Bot", "Bot"),
        ("Web Attack - Brute Force - Attempted", "WebAttack-BruteForce", "WebAttack"),
        ("Web Attack - SQL Injection - Attempted", "WebAttack-SQLi", "WebAttack"),
        ("Infiltration - Attempted", "Infiltration", "Infiltration"),
        ("SSH-Patator - Attempted", "SSH-Patator", "BruteForce"),
    ],
)
def test_attempted_folds_into_base_class(raw: str, canonical: str, family: str) -> None:
    # D10: attempted attacks map exactly like their base class.
    assert map_label(raw) == (canonical, family)
    assert is_attempted(raw) is True


def test_non_attempted_labels_are_not_flagged() -> None:
    assert is_attempted("DoS Hulk") is False
    assert is_attempted("Infiltration - Portscan") is False  # 'Portscan', not 'Attempted'
    assert is_attempted("BENIGN") is False


def test_attempted_variant_of_unknown_base_still_raises() -> None:
    with pytest.raises(LabelError) as excinfo:
        map_label("Mirai - Attempted")
    msg = str(excinfo.value)
    assert "Mirai" in msg
    assert "base" in msg


def test_map_label_counts_aggregates() -> None:
    counts = [
        ("BENIGN", 100),
        ("DoS Hulk", 10),
        ("DoS GoldenEye", 5),
        ("DDoS", 7),
    ]
    out = map_label_counts(counts)
    assert out["canonical"] == {
        "Benign": 100,
        "DoS-Hulk": 10,
        "DoS-GoldenEye": 5,
        "DDoS": 7,
    }
    assert out["family"] == {"Benign": 100, "DoS": 15, "DDoS": 7}


def test_map_label_counts_propagates_unmapped() -> None:
    with pytest.raises(LabelError):
        map_label_counts([("BENIGN", 1), ("Unknown", 2)])
