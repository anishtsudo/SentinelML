"""Labelled flows as numpy arrays, for experiments that run at full scale.

Requires numpy. The stdlib loader (:mod:`sentinelml.models.dataset`) returns Python
lists, which suits tests and the install-free path but costs several GB on the full
CICIDS2017 split. This module memory-maps the same files instead.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLITS: tuple[str, ...] = ("train", "val", "test")


@dataclass(frozen=True)
class FlowTable:
    """A float32 feature matrix with aligned string labels."""

    feature_names: list[str]
    X: np.ndarray
    y: np.ndarray

    def select(self, names: list[str]) -> FlowTable:
        """The same rows with only ``names``, in that order. Unknown names raise."""
        if list(names) == self.feature_names:
            return self  # avoid copying a memory-mapped matrix for nothing
        index = {name: i for i, name in enumerate(self.feature_names)}
        missing = [name for name in names if name not in index]
        if missing:
            raise KeyError(f"features not in table: {missing}")
        return FlowTable(list(names), self.X[:, [index[n] for n in names]], self.y)

    def rows(self, which: np.ndarray) -> FlowTable:
        """The same features for a subset of rows (boolean mask or indices)."""
        return FlowTable(self.feature_names, self.X[which], self.y[which])


def load_tables(out_dir: str | Path) -> dict[str, FlowTable]:
    """The materialised train/val/test splits, memory-mapped read-only."""
    out = Path(out_dir)
    names = list(json.loads((out / "manifest.json").read_text(encoding="utf-8"))["feature_names"])
    tables = {}
    for split in SPLITS:
        X = np.memmap(out / f"{split}.f32", dtype="<f4", mode="r").reshape(-1, len(names))
        y = np.array((out / f"{split}.labels").read_text(encoding="utf-8").splitlines())
        if len(X) != len(y):
            raise ValueError(f"{split}: {len(X)} feature rows but {len(y)} labels")
        tables[split] = FlowTable(names, X, y)
    return tables


def row_keys(X: np.ndarray) -> np.ndarray:
    """One opaque, comparable key per row: the raw bytes of its float32 values."""
    # Adding 0.0 turns -0.0 into 0.0, so equal values always have equal bytes.
    contiguous = np.ascontiguousarray(X, dtype=np.float32) + np.float32(0.0)
    return contiguous.view(np.dtype((np.void, contiguous.shape[1] * 4))).ravel()
