"""Load CIC-UNSW-NB15 (UNSW-NB15 traffic re-extracted with CICFlowMeter).

Unlike the rest of :mod:`sentinelml.data`, this module **requires numpy and
pandas** (see ``environment.yml``). It is used only by the cross-dataset
experiment (:mod:`sentinelml.experiments.e5`).

The release ships ``Data.csv`` (76 numeric features, no identifiers or
timestamps) and ``Lable.csv`` (sic; numeric classes, same row order). Cleaning
follows the policy used for CICIDS2017 (decision D-F): on the float32 values a
model actually sees, keep the first copy of each exact duplicate and drop every
row whose vector appears under more than one label.

There are no timestamps, so a temporal split is impossible. Splits are random and
stratified by class, which makes *within-UNSW* scores optimistic. Cross-dataset
scores are unaffected, because no UNSW row is then used for training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Class ids as listed in the release's Readme.txt.
UNSW_CLASSES: tuple[str, ...] = (
    "Benign",
    "Analysis",
    "Backdoor",
    "DoS",
    "Exploits",
    "Fuzzers",
    "Generic",
    "Reconnaissance",
    "Shellcode",
    "Worms",
)


@dataclass(frozen=True)
class FlowTable:
    """A float32 feature matrix with aligned string labels."""

    feature_names: list[str]
    X: np.ndarray
    y: np.ndarray

    def select(self, names: list[str]) -> FlowTable:
        """The same rows with only ``names``, in that order. Unknown names raise."""
        index = {name: i for i, name in enumerate(self.feature_names)}
        missing = [name for name in names if name not in index]
        if missing:
            raise KeyError(f"features not in table: {missing}")
        return FlowTable(list(names), self.X[:, [index[n] for n in names]], self.y)


def _row_keys(X: np.ndarray) -> np.ndarray:
    """One opaque, comparable key per row: the raw bytes of its float32 values."""
    # Adding 0.0 turns -0.0 into 0.0, so equal values always have equal bytes.
    contiguous = np.ascontiguousarray(X, dtype=np.float32) + np.float32(0.0)
    return contiguous.view(np.dtype((np.void, contiguous.shape[1] * 4))).ravel()


def drop_duplicates(table: FlowTable) -> FlowTable:
    """Keep the first copy of each vector; drop vectors with conflicting labels."""
    _, first, group = np.unique(_row_keys(table.X), return_index=True, return_inverse=True)
    group = group.ravel()
    conflicting = np.zeros(len(first), dtype=bool)
    conflicting[group[table.y != table.y[first][group]]] = True
    keep = np.sort(first[~conflicting])
    return FlowTable(table.feature_names, table.X[keep], table.y[keep])


def stratified_split(
    table: FlowTable, *, fractions: tuple[float, float] = (0.6, 0.2), seed: int = 0
) -> dict[str, FlowTable]:
    """Random train/val/test split, applied to each class separately."""
    rng = np.random.default_rng(seed)
    parts: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    for label in np.unique(table.y):
        rows = rng.permutation(np.flatnonzero(table.y == label))
        a = round(len(rows) * fractions[0])
        b = a + round(len(rows) * fractions[1])
        for name, chunk in zip(parts, (rows[:a], rows[a:b], rows[b:]), strict=True):
            parts[name].append(chunk)
    out = {}
    for name, chunks in parts.items():
        idx = np.sort(np.concatenate(chunks))
        out[name] = FlowTable(table.feature_names, table.X[idx], table.y[idx])
    return out


def load_unsw(raw_dir: str | Path) -> FlowTable:
    """Read the release as published (no cleaning)."""
    import pandas as pd

    raw = Path(raw_dir)
    frame = pd.read_csv(raw / "Data.csv")
    ids = pd.read_csv(raw / "Lable.csv").iloc[:, 0].to_numpy()
    if len(frame) != len(ids):
        raise ValueError(f"{len(frame)} feature rows but {len(ids)} labels")
    if ids.min() < 0 or ids.max() >= len(UNSW_CLASSES):
        raise ValueError(f"unknown class id in Lable.csv: {ids.min()}..{ids.max()}")
    return FlowTable(
        [str(c).strip() for c in frame.columns],
        frame.to_numpy(dtype=np.float32),
        np.asarray(UNSW_CLASSES)[ids],
    )
