"""Label normalisation (methodology §3.8), standard library only.

Maps every raw CICIDS2017 label string to a canonical class name and a coarse
attack family. An unmapped label raises :class:`LabelError` so the pipeline
fails loudly rather than silently dropping or misclassifying traffic.

Robustness to the dataset's real quirks:

* **Dash bytes.** The original CSVs write the Web-attack labels with a
  Windows-1252 en-dash byte ``0x96`` ("Web Attack 0x96 Brute Force"), read as
  U+0096 under latin-1. Several Unicode dashes and the ASCII hyphen are all
  folded to ``-`` before lookup.
* **Whitespace.** Leading/trailing/×N internal whitespace is collapsed.
* **Case.** Lookup is case-insensitive (the canonical label set has no two
  entries differing only in case), which absorbs "slowloris"/"Slowloris" etc.

``Attempted`` traffic (decision D-B): the improved CNS2022 release marks attacks
that were tried but did not land with an ``" - Attempted"`` label suffix (and a
non-negative ``Attempted Category`` column). Per D-B we **fold** these into their
base attack class — ``"DoS Hulk - Attempted"`` maps exactly like ``"DoS Hulk"``
— so an attempted attack is never its own class. :func:`is_attempted` reports the
flag for anyone who wants to count or filter them separately.
"""

from __future__ import annotations

from collections.abc import Iterable

#: Coarse attack families (methodology §3.8).
FAMILIES: frozenset[str] = frozenset(
    {
        "Benign",
        "DoS",
        "DDoS",
        "PortScan",
        "BruteForce",
        "WebAttack",
        "Bot",
        "Infiltration",
        "Heartbleed",
    }
)

# Code points folded to a plain hyphen before lookup.
_DASHES = "\u002d\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u0096"
_DASH_TABLE = {ord(ch): "-" for ch in _DASHES}

#: Normalised raw label -> (canonical class name, coarse family).
#: Keys are the known CICIDS2017 label strings after dash/whitespace
#: normalisation; lookup is case-insensitive.
LABEL_MAP: dict[str, tuple[str, str]] = {
    "BENIGN": ("Benign", "Benign"),
    "FTP-Patator": ("FTP-Patator", "BruteForce"),
    "SSH-Patator": ("SSH-Patator", "BruteForce"),
    "DoS Hulk": ("DoS-Hulk", "DoS"),
    "DoS GoldenEye": ("DoS-GoldenEye", "DoS"),
    "DoS Slowhttptest": ("DoS-Slowhttptest", "DoS"),
    "DoS slowloris": ("DoS-Slowloris", "DoS"),
    "Heartbleed": ("Heartbleed", "Heartbleed"),
    "Web Attack - Brute Force": ("WebAttack-BruteForce", "WebAttack"),
    "Web Attack - XSS": ("WebAttack-XSS", "WebAttack"),
    "Web Attack - Sql Injection": ("WebAttack-SQLi", "WebAttack"),
    "Infiltration": ("Infiltration", "Infiltration"),
    "Bot": ("Bot", "Bot"),
    "PortScan": ("PortScan", "PortScan"),
    "DDoS": ("DDoS", "DDoS"),
    # Improved CNS2022 release additions / renames (verified against real data).
    "Botnet": ("Bot", "Bot"),  # renamed from "Bot" in the improved release
    "Infiltration - Portscan": ("Infiltration-PortScan", "Infiltration"),
}

# Case-insensitive index, built once.
_CI_MAP: dict[str, tuple[str, str]] = {k.lower(): v for k, v in LABEL_MAP.items()}


class LabelError(ValueError):
    """Raised when a raw label is not in :data:`LABEL_MAP`."""


# Marker the improved release appends to attempted attacks, after dash folding.
_ATTEMPTED_MARKER = "- attempted"


def normalize_label(raw: str) -> str:
    """Fold dash variants to ``-`` and collapse whitespace (case preserved)."""
    folded = raw.translate(_DASH_TABLE)
    return " ".join(folded.split())


def _strip_attempted(normalized: str) -> tuple[str, bool]:
    """Split a normalised label into ``(base, was_attempted)`` (D-B fold)."""
    if normalized.lower().endswith(_ATTEMPTED_MARKER):
        base = normalized[: -len(_ATTEMPTED_MARKER)].rstrip(" -")
        return base, True
    return normalized, False


def is_attempted(raw: str) -> bool:
    """True if ``raw`` is an ``" - Attempted"`` variant (improved release)."""
    return _strip_attempted(normalize_label(raw))[1]


def map_label(raw: str) -> tuple[str, str]:
    """Return ``(canonical_class, family)`` for a raw label.

    ``" - Attempted"`` variants are folded to their base class (decision D-B).
    Raises :class:`LabelError` for anything not in the known label set, with the
    raw string, its normalised and base forms and its byte sequence, so an
    unexpected label (e.g. a new one in the improved release) surfaces loudly.
    """
    normalized = normalize_label(raw)
    base, _attempted = _strip_attempted(normalized)
    try:
        return _CI_MAP[base.lower()]
    except KeyError:
        hex_bytes = raw.encode("latin-1", errors="replace").hex()
        raise LabelError(
            f"unmapped label {raw!r} (normalized {normalized!r}, base {base!r}, bytes {hex_bytes})"
        ) from None


def canonical_label(raw: str) -> str:
    """Canonical class name for a raw label."""
    return map_label(raw)[0]


def family_of(raw: str) -> str:
    """Coarse attack family for a raw label."""
    return map_label(raw)[1]


def map_label_counts(
    counts: Iterable[tuple[str, int]],
) -> dict[str, dict[str, int]]:
    """Aggregate ``(raw_label, count)`` pairs into canonical and family totals.

    Returns ``{"canonical": {...}, "family": {...}}``. Useful for turning a
    profiler's raw label counts into class/family priors. Propagates
    :class:`LabelError` on any unmapped label.
    """
    canonical: dict[str, int] = {}
    family: dict[str, int] = {}
    for raw, count in counts:
        cls, fam = map_label(raw)
        canonical[cls] = canonical.get(cls, 0) + count
        family[fam] = family.get(fam, 0) + count
    return {"canonical": canonical, "family": family}
