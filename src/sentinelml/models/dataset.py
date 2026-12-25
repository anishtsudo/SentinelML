"""Load the Phase 2 materialised output into model-ready arrays (stdlib only).

Reads what :mod:`sentinelml.data.materialize` writes — per-split little-endian
``float32`` matrices, aligned ``.labels`` files and a ``manifest.json`` — back
into a :class:`Dataset` of feature rows and labels, dependency-free (the Phase 3
scikit-learn / XGBoost models will prefer ``numpy.fromfile`` at full scale, but
the harness and baselines use this).

``to_binary`` collapses the canonical multiclass labels to ``benign`` / ``attack``
for the binary detection task (methodology E1/E2), which also sidesteps the
empty-validation-slice problem that the temporal split leaves on tiny attack
classes (see ``docs/decisions.md`` D13).
"""

from __future__ import annotations

import array
import json
import sys
from dataclasses import dataclass
from pathlib import Path

BENIGN = "Benign"
ATTACK = "attack"
BENIGN_BINARY = "benign"

# Coarse attack-family taxonomy for E2 (multiclass). The CNS2022 "improved"
# CICIDS2017 labels are collapsed by attack *mechanism* — the signal a flow-level
# classifier can actually see — into families. Rationale for the non-obvious ones:
#   * all DoS-* variants -> "DoS"; the distributed DDoS is kept separate.
#   * "Infiltration-PortScan" is the internal scan run after a host is
#     compromised; its flows look like scanning, so it joins "PortScan". The
#     plain "Infiltration" (data movement) stays its own family. See decisions D19.
#   * the two Patators -> "BruteForce"; the three WebAttack-* -> "WebAttack".
FAMILY_MAP: dict[str, str] = {
    "Benign": "Benign",
    "DoS-Hulk": "DoS",
    "DoS-GoldenEye": "DoS",
    "DoS-Slowloris": "DoS",
    "DoS-Slowhttptest": "DoS",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "Infiltration-PortScan": "PortScan",
    "Infiltration": "Infiltration",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "WebAttack-BruteForce": "WebAttack",
    "WebAttack-XSS": "WebAttack",
    "WebAttack-SQLi": "WebAttack",
    "Bot": "Bot",
    "Heartbleed": "Heartbleed",
}


@dataclass(frozen=True)
class Dataset:
    """Feature matrix and labels for one split."""

    feature_names: list[str]
    X: list[list[float]]
    y: list[str]

    @property
    def n_rows(self) -> int:
        return len(self.X)

    @property
    def n_features(self) -> int:
        return len(self.feature_names)


def load_manifest(out_dir: str | Path) -> dict:
    """Read ``manifest.json`` from a materialisation output directory."""
    return json.loads((Path(out_dir) / "manifest.json").read_text(encoding="utf-8"))


def load_split(out_dir: str | Path, split: str) -> Dataset:
    """Load one split (``"train"``/``"val"``/``"test"``) into a :class:`Dataset`.

    The ``.f32`` matrix is stored little-endian; it is byte-swapped on a
    big-endian host so values are read correctly anywhere. Raises if the matrix
    length is not a whole number of ``n_features``-wide rows, or if the row count
    disagrees with the ``.labels`` file.
    """
    out = Path(out_dir)
    manifest = load_manifest(out)
    feature_names = list(manifest["feature_names"])
    n_features = int(manifest["n_features"])

    raw = (out / f"{split}.f32").read_bytes()
    values = array.array("f")
    values.frombytes(raw)
    if sys.byteorder == "big":
        values.byteswap()

    if n_features == 0:
        rows: list[list[float]] = []
    else:
        if len(values) % n_features != 0:
            raise ValueError(
                f"{split}.f32 has {len(values)} floats, not a multiple of n_features={n_features}"
            )
        rows = [list(values[i : i + n_features]) for i in range(0, len(values), n_features)]

    labels_text = (out / f"{split}.labels").read_text(encoding="utf-8")
    y = labels_text.split("\n")
    if y and y[-1] == "":  # trailing newline
        y.pop()
    if len(y) != len(rows):
        raise ValueError(
            f"{split}: {len(rows)} feature rows but {len(y)} labels (misaligned output)"
        )
    return Dataset(feature_names=feature_names, X=rows, y=y)


def to_binary(labels: list[str], benign: str = BENIGN) -> list[str]:
    """Map canonical labels to ``"benign"`` / ``"attack"`` for binary detection."""
    return [BENIGN_BINARY if label == benign else ATTACK for label in labels]


def to_family(labels: list[str], mapping: dict[str, str] = FAMILY_MAP) -> list[str]:
    """Map canonical labels to coarse attack families (E2 multiclass).

    Raises ``KeyError`` on an unmapped label rather than silently passing it
    through, so a new label in future data is caught instead of forming a
    stray class.
    """
    out: list[str] = []
    for label in labels:
        try:
            out.append(mapping[label])
        except KeyError as exc:
            raise KeyError(f"no family mapping for canonical label {label!r}") from exc
    return out
