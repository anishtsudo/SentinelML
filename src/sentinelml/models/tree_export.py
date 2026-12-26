"""Serialise a trained XGBoost binary model to the ``.stm`` format.

``.stm`` ("Sentinel Tree Model") is the tree-ensemble analogue of ``.slm``: a tiny,
self-describing, little-endian binary format the C++ engine loads with no JSON
parser and no dependencies, so the Python trainer and the C++ server share one
scoring contract for gradient-boosted trees (the model E1/E2 showed is the one
worth deploying).

Only ``binary:logistic`` XGBoost is supported (``kind = 1``): the engine's scoring
interface is binary P(positive), matching the existing linear path.

Layout (unsigned ints little-endian; reals IEEE-754 ``float32`` LE)::

    char[4]   magic = "STM1"
    uint32    format_version (= 2)
    uint32    model_kind     (= 1: binary:logistic GBDT)
    uint32    n_features
    uint32    n_trees
    float32   base_margin         (constant raw-score intercept; see below)
    per tree:
        uint32    node_count
        node_count x node, each:
            int32    feature        (-1 marks a leaf)
            float32  threshold      (leaf: 0)
            uint32   left           (child index for x < threshold; leaf: 0)
            uint32   right          (child index for x >= threshold; leaf: 0)
            uint32   default_left   (1 if a missing/NaN feature goes left; leaf: 0)
            float32  leaf_value     (internal: 0)
    uint32 + utf8   negative class label
    uint32 + utf8   positive class label
    float32   threshold           (on the margin; absent in version 1, which means 0)

Scoring contract::

    margin = base_margin + sum_over_trees( leaf_value reached by traversing the tree )
    traversal at an internal node on feature f, threshold t:
        x[f] not finite  -> default_left ? left : right   (NaN and +/-inf)
        x[f] <  t        -> left
        x[f] >= t        -> right
    P(+) = sigmoid(margin);  label = positive if margin >= threshold else negative

The threshold applies to the margin (log-odds) and never to the probability: near 1,
different margins round to the same float32 probability.

Infinities count as missing because that is how the model is trained:
``zoo._as_matrix`` maps them to NaN (decisions D16), and XGBoost itself refuses
``inf`` input. The scorers read raw ``.f32`` rows, so the rule lives in the contract.

``base_margin`` is derived empirically as ``xgboost_margin(row) - sum_leaf(row)`` and
asserted constant across rows at export time. This reproduces XGBoost's raw margin
*by construction*, sidestepping differences in how ``base_score`` is stored across
XGBoost versions, and doubles as a check that the tree parser is faithful (a wrong
parse would make the residual vary row to row).
"""

from __future__ import annotations

import json
import math
import struct
import sys
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"STM1"
FORMAT_VERSION = 2
_READABLE_VERSIONS = (1, 2)
KIND_GBDT_BINARY = 1

_HEADER = struct.Struct("<4sIIIif")  # magic, version, kind, n_features, n_trees, base_margin
_U32 = struct.Struct("<I")
_F32 = struct.Struct("<f")
_NODE = struct.Struct("<ifIIIf")  # feature, threshold, left, right, default_left, leaf_value

_LEAF_FEATURE = -1


@dataclass(frozen=True)
class TreeNode:
    """One node. Leaves set ``feature = -1`` and carry ``leaf_value``."""

    feature: int
    threshold: float
    left: int
    right: int
    default_left: bool
    leaf_value: float

    @property
    def is_leaf(self) -> bool:
        return self.feature == _LEAF_FEATURE


def _parse_saved_tree(tree: dict) -> list[TreeNode]:
    """Parse one tree from XGBoost's *saved-model* JSON (arrays, exact float32).

    The nodes are already contiguous with the root at index 0. A leaf has
    ``left_children[i] == -1`` and carries its output in ``split_conditions[i]``;
    an internal node splits on ``x[split_indices[i]] < split_conditions[i]``, going
    to ``left_children[i]`` (else ``right_children[i]``), with missing values going
    left when ``default_left[i]`` is set.

    Thresholds and leaves are rounded to float32 here, and that is essential: the
    JSON carries the shortest decimal for each float32, which parsed as a Python
    float64 is a slightly different number. ``hist`` puts thresholds exactly on data
    values, so an unrounded ``x < threshold`` sends those rows the wrong way.
    """
    left = tree["left_children"]
    right = tree["right_children"]
    feats = tree["split_indices"]
    conds = tree["split_conditions"]
    defaults = tree["default_left"]
    nodes: list[TreeNode] = []
    for i in range(len(left)):
        if left[i] == -1:  # leaf
            nodes.append(TreeNode(_LEAF_FEATURE, 0.0, 0, 0, False, _le_f32(conds[i])))
        else:
            nodes.append(
                TreeNode(
                    int(feats[i]),
                    _le_f32(conds[i]),
                    int(left[i]),
                    int(right[i]),
                    bool(defaults[i]),
                    0.0,
                )
            )
    return nodes


def _le_f32(value: float) -> float:
    """Round a Python float to float32 (what both the file and the scorer use)."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _score_margin(
    trees: Sequence[Sequence[TreeNode]], base_margin: float, row: Sequence[float]
) -> float:
    margin = base_margin
    for nodes in trees:
        i = 0
        while not nodes[i].is_leaf:
            node = nodes[i]
            x = row[node.feature]
            if not math.isfinite(x):
                i = node.left if node.default_left else node.right
            elif x < node.threshold:
                i = node.left
            else:
                i = node.right
        margin += nodes[i].leaf_value
    return margin


def _sum_leaves(trees: Sequence[Sequence[TreeNode]], row: Sequence[float]) -> float:
    return _score_margin(trees, 0.0, row)


def export_xgboost_binary(
    booster,
    n_features: int,
    classes: tuple[str, str],
    path: str | Path,
    *,
    reference_rows: Sequence[Sequence[float]],
    threshold: float = 0.0,
    margin_tolerance: float = 1e-4,
) -> Path:
    """Write a fitted binary XGBoost ``booster`` to ``path`` in ``.stm`` format.

    ``threshold`` is the log-odds of ``classes[1]`` at or above which a row gets that
    label. The default is the usual 50 % cut-off.

    ``reference_rows`` are scored by the booster to derive ``base_margin``; they
    must span normal inputs (a handful of training rows is fine). Raises if the
    derived intercept is not constant to ``margin_tolerance`` — that signals a
    parse mismatch rather than a safe export.
    """
    import numpy as np
    import xgboost as xgb

    if not math.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold}")

    saved = json.loads(bytes(booster.save_raw(raw_format="json")))
    gbtree = saved["learner"]["gradient_booster"]["model"]
    trees = [_parse_saved_tree(t) for t in gbtree["trees"]]

    ref = np.asarray(reference_rows, dtype=np.float32)
    xgb_margin = booster.predict(xgb.DMatrix(ref), output_margin=True)
    residuals = [
        float(xgb_margin[i]) - _sum_leaves(trees, ref[i].tolist()) for i in range(ref.shape[0])
    ]
    base_margin = sum(residuals) / len(residuals)
    spread = max(residuals) - min(residuals)
    if spread > margin_tolerance:
        raise ValueError(
            f"base_margin not constant across reference rows (spread {spread:.3g} > "
            f"{margin_tolerance:.3g}); the tree parse likely disagrees with XGBoost"
        )

    neg = str(classes[0]).encode("utf-8")
    pos = str(classes[1]).encode("utf-8")

    out = Path(path)
    with out.open("wb") as fh:
        fh.write(
            _HEADER.pack(
                MAGIC,
                FORMAT_VERSION,
                KIND_GBDT_BINARY,
                n_features,
                len(trees),
                _le_f32(base_margin),
            )
        )
        for nodes in trees:
            fh.write(_U32.pack(len(nodes)))
            for nd in nodes:
                fh.write(
                    _NODE.pack(
                        nd.feature,
                        _le_f32(nd.threshold),
                        nd.left,
                        nd.right,
                        1 if nd.default_left else 0,
                        _le_f32(nd.leaf_value),
                    )
                )
        fh.write(_U32.pack(len(neg)))
        fh.write(neg)
        fh.write(_U32.pack(len(pos)))
        fh.write(pos)
        fh.write(_F32.pack(threshold))
    return out


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


@dataclass(frozen=True)
class SerializedTreeModel:
    """A tree ensemble loaded from ``.stm`` — the cross-language scoring reference."""

    classes: tuple[str, str]
    n_features: int
    base_margin: float
    trees: list[list[TreeNode]]
    threshold: float = 0.0

    def margin(self, row: Sequence[float]) -> float:
        if len(row) != self.n_features:
            raise ValueError(f"expected {self.n_features} features, got {len(row)}")
        # float32 like the C++ engine: a float64 feature compares differently.
        return _score_margin(self.trees, self.base_margin, array("f", row))

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [_sigmoid(self.margin(row)) for row in X]

    def predict(self, X: Sequence[Sequence[float]]) -> list[str]:
        neg, pos = self.classes
        return [pos if self.margin(row) >= self.threshold else neg for row in X]


def load_tree_model(path: str | Path) -> SerializedTreeModel:
    """Read a ``.stm`` file back into a :class:`SerializedTreeModel`."""
    raw = Path(path).read_bytes()
    if len(raw) < _HEADER.size:
        raise ValueError("file too small to be a .stm")
    magic, version, kind, n_features, n_trees, base_margin = _HEADER.unpack_from(raw, 0)
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic!r} (not a .stm file)")
    if version not in _READABLE_VERSIONS:
        raise ValueError(f"unsupported .stm version {version}")
    if kind != KIND_GBDT_BINARY:
        raise ValueError(f"unsupported model kind {kind}")
    if sys.byteorder == "big":  # pragma: no cover - CI is little-endian
        raise NotImplementedError("big-endian host .stm load not implemented")

    off = _HEADER.size
    trees: list[list[TreeNode]] = []
    for _ in range(n_trees):
        (count,) = _U32.unpack_from(raw, off)
        off += _U32.size
        nodes: list[TreeNode] = []
        for _ in range(count):
            feature, threshold, left, right, default_left, leaf_value = _NODE.unpack_from(raw, off)
            off += _NODE.size
            nodes.append(TreeNode(feature, threshold, left, right, bool(default_left), leaf_value))
        trees.append(nodes)

    def read_str(pos: int) -> tuple[str, int]:
        (length,) = _U32.unpack_from(raw, pos)
        pos += _U32.size
        return raw[pos : pos + length].decode("utf-8"), pos + length

    neg, off = read_str(off)
    pos, off = read_str(off)
    threshold = _F32.unpack_from(raw, off)[0] if version >= 2 else 0.0
    return SerializedTreeModel(
        classes=(neg, pos),
        n_features=n_features,
        base_margin=base_margin,
        trees=trees,
        threshold=threshold,
    )
