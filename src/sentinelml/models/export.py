"""Serialise a trained linear model to the ``.slm`` format (standard library only).

``.slm`` ("Sentinel Linear Model") is a tiny, self-describing, little-endian binary
format that the C++ inference engine (Phase 4) loads with no JSON parser and no
dependencies. It carries everything needed to score a raw feature row and emit a
class label, so the Python trainer and the C++ server share one contract.

Layout (all integers unsigned little-endian, all reals IEEE-754 ``float32`` LE)::

    offset  type          field
    0       char[4]       magic = "SLM1"
    4       uint32        format_version  (= 1)
    8       uint32        model_kind      (= 1: standardised binary logistic reg.)
    12      uint32        n_features (K)
    16      float32       bias
    20      float32[K]    weights
    ...     float32[K]    mean    (standardisation centre, from train stats)
    ...     float32[K]    scale   (standardisation scale, > 0)
    ...     uint32 + utf8 negative class label (length-prefixed)
    ...     uint32 + utf8 positive class label (length-prefixed)

Scoring contract (identical to :class:`sentinelml.models.linear.LogisticRegression`)::

    z = bias + sum_j weights[j] * (x[j] - mean[j]) / scale[j]
    p = sigmoid(z);  label = positive if p >= 0.5 else negative

The standardisation folds into a plain dot product, which is how the C++ engine
scores it with one SIMD pass over raw features::

    w'[j] = weights[j] / scale[j]
    b'    = bias - sum_j w'[j] * mean[j]
    z     = b' + dot(w', x)

:func:`load_linear_model` reads the format back into a scorer that reproduces the
trainer's predictions bit-for-bit, so it is the reference the C++ port is tested
against.
"""

from __future__ import annotations

import struct
import sys
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .linear import LogisticRegression, _sigmoid

MAGIC = b"SLM1"
FORMAT_VERSION = 1
KIND_LOGREG_STD = 1  # standardised binary logistic regression

_HEADER = struct.Struct("<4sIII")  # magic, version, kind, n_features
_U32 = struct.Struct("<I")


def _le_float_bytes(values: Sequence[float]) -> bytes:
    """Pack floats as little-endian float32 regardless of host byte order."""
    arr = array("f", values)
    if sys.byteorder == "big":
        arr.byteswap()
    return arr.tobytes()


def _unpack_le_floats(raw: bytes) -> list[float]:
    arr = array("f")
    arr.frombytes(raw)
    if sys.byteorder == "big":
        arr.byteswap()
    return list(arr)


def export_linear_model(model: LogisticRegression, path: str | Path) -> Path:
    """Write a fitted :class:`LogisticRegression` to ``path`` in ``.slm`` format.

    Class labels are stored as their ``str()`` (the detection engine emits text
    labels). Raises if the model is not fitted.
    """
    if model.weights_ is None or model.classes_ is None:
        raise ValueError("cannot export an unfitted model")
    weights = model.weights_
    k = model.n_features_
    if not (len(weights) == len(model._mean) == len(model._scale) == k):
        raise ValueError("model arrays are inconsistent with n_features")
    neg = str(model.classes_[0]).encode("utf-8")
    pos = str(model.classes_[1]).encode("utf-8")

    out = Path(path)
    with out.open("wb") as fh:
        fh.write(_HEADER.pack(MAGIC, FORMAT_VERSION, KIND_LOGREG_STD, k))
        fh.write(struct.pack("<f", model.bias_))
        fh.write(_le_float_bytes(weights))
        fh.write(_le_float_bytes(model._mean))
        fh.write(_le_float_bytes(model._scale))
        fh.write(_U32.pack(len(neg)))
        fh.write(neg)
        fh.write(_U32.pack(len(pos)))
        fh.write(pos)
    return out


@dataclass(frozen=True)
class SerializedLinearModel:
    """A linear model loaded from ``.slm`` — the cross-language scoring reference."""

    classes: tuple[str, str]
    bias: float
    weights: list[float]
    mean: list[float]
    scale: list[float]

    @property
    def n_features(self) -> int:
        return len(self.weights)

    def _z(self, row: Sequence[float]) -> float:
        if len(row) != self.n_features:
            raise ValueError(f"expected {self.n_features} features, got {len(row)}")
        z = self.bias
        for j in range(self.n_features):
            z += self.weights[j] * (row[j] - self.mean[j]) / self.scale[j]
        return z

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [_sigmoid(self._z(row)) for row in X]

    def predict(self, X: Sequence[Sequence[float]]) -> list[str]:
        neg, pos = self.classes
        return [pos if p >= 0.5 else neg for p in self.predict_proba(X)]

    def effective_weights(self) -> tuple[float, list[float]]:
        """Fold standardisation into ``(bias', weights')`` for dot-product scoring.

        ``z == bias' + sum_j weights'[j] * x[j]`` — the form the C++ engine uses.
        """
        wp = [self.weights[j] / self.scale[j] for j in range(self.n_features)]
        bp = self.bias - sum(wp[j] * self.mean[j] for j in range(self.n_features))
        return bp, wp


def load_linear_model(path: str | Path) -> SerializedLinearModel:
    """Read a ``.slm`` file back into a :class:`SerializedLinearModel`."""
    raw = Path(path).read_bytes()
    if len(raw) < _HEADER.size:
        raise ValueError("file too small to be a .slm")
    magic, version, kind, k = _HEADER.unpack_from(raw, 0)
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic!r} (not a .slm file)")
    if version != FORMAT_VERSION:
        raise ValueError(f"unsupported .slm version {version}")
    if kind != KIND_LOGREG_STD:
        raise ValueError(f"unsupported model kind {kind}")

    off = _HEADER.size
    (bias,) = struct.unpack_from("<f", raw, off)
    off += 4
    nbytes = k * 4
    weights = _unpack_le_floats(raw[off : off + nbytes])
    off += nbytes
    mean = _unpack_le_floats(raw[off : off + nbytes])
    off += nbytes
    scale = _unpack_le_floats(raw[off : off + nbytes])
    off += nbytes

    def read_str(pos: int) -> tuple[str, int]:
        (length,) = _U32.unpack_from(raw, pos)
        pos += _U32.size
        text = raw[pos : pos + length].decode("utf-8")
        return text, pos + length

    neg, off = read_str(off)
    pos, off = read_str(off)
    if len(weights) != k or len(mean) != k or len(scale) != k:
        raise ValueError("truncated .slm: feature arrays shorter than n_features")
    return SerializedLinearModel(
        classes=(neg, pos), bias=bias, weights=weights, mean=mean, scale=scale
    )
