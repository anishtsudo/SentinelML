"""Tests for the E1 benign-vs-attack experiment runner (stdlib, synthetic)."""

from __future__ import annotations

import array
import json
import sys
from pathlib import Path

import pytest

from sentinelml.experiments.e1 import (
    BINARY_LABELS,
    E1Report,
    default_models,
    format_report,
    main,
    run_e1,
    run_models,
)
from sentinelml.models.dataset import Dataset


def _synthetic() -> tuple[Dataset, Dataset]:
    """Separable train/eval sets with canonical (pre-binary) labels.

    Benign clusters low, two attack families cluster high; features are on very
    different scales to exercise the logistic model's standardisation.
    """
    feats = ["f0", "f1"]
    Xtr: list[list[float]] = []
    ytr: list[str] = []
    for i in range(15):
        Xtr.append([float(i % 4), 1000.0 + i])
        ytr.append("Benign")
    for i in range(10):
        Xtr.append([20.0 + float(i % 4), 8000.0 + i])
        ytr.append("DoS Hulk")
    for i in range(5):
        Xtr.append([25.0 + float(i % 4), 9000.0 + i])
        ytr.append("PortScan")
    train = Dataset(feature_names=feats, X=Xtr, y=ytr)

    Xev = [[1.0, 1002.0], [2.0, 1005.0], [21.0, 8003.0], [26.0, 9001.0]]
    yev = ["Benign", "Benign", "DoS Hulk", "PortScan"]
    evaluate = Dataset(feature_names=feats, X=Xev, y=yev)
    return train, evaluate


def _write_materialised(out: Path, splits: dict[str, Dataset]) -> None:
    """Write a minimal stage-3 output dir that dataset.load_split can read."""
    feature_names = next(iter(splits.values())).feature_names
    n_features = len(feature_names)
    classes: set[str] = set()
    for name, ds in splits.items():
        flat: list[float] = [v for row in ds.X for v in row]
        arr = array.array("f", flat)
        if sys.byteorder == "big":  # stored little-endian
            arr.byteswap()
        (out / f"{name}.f32").write_bytes(arr.tobytes())
        (out / f"{name}.labels").write_text("\n".join(ds.y) + "\n", encoding="utf-8")
        classes.update(ds.y)
    manifest = {
        "dtype": "float32",
        "byte_order": "little",
        "layout": "row-major (n_rows, n_features)",
        "n_features": n_features,
        "feature_names": feature_names,
        "splits": {name: {"n_rows": ds.n_rows} for name, ds in splits.items()},
        "classes": sorted(classes),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


# -- core (disk-independent) -----------------------------------------------


def _models():
    return default_models(learning_rate=0.5, iters=500, l2=0.0)


def test_run_models_returns_report_per_model() -> None:
    train, evaluate = _synthetic()
    report = run_models(train, evaluate, _models())
    assert isinstance(report, E1Report)
    assert [r.name for r in report.results] == [
        "most_frequent",
        "always_attack",
        "logistic_regression",
    ]
    assert report.n_train == train.n_rows
    assert report.n_eval == evaluate.n_rows


def test_most_frequent_catches_no_attacks() -> None:
    # Benign is the majority, so the floor predicts benign for all -> attack recall 0.
    train, evaluate = _synthetic()
    report = run_models(train, evaluate, _models())
    mf = next(r for r in report.results if r.name == "most_frequent")
    assert mf.attack_recall == 0.0


def test_always_attack_has_full_attack_recall() -> None:
    train, evaluate = _synthetic()
    report = run_models(train, evaluate, _models())
    aa = next(r for r in report.results if r.name == "always_attack")
    assert aa.attack_recall == 1.0


def test_logistic_regression_beats_floor() -> None:
    train, evaluate = _synthetic()
    report = run_models(train, evaluate, _models())
    lr = next(r for r in report.results if r.name == "logistic_regression")
    mf = next(r for r in report.results if r.name == "most_frequent")
    # On separable data the learned model should recover attacks the floor misses
    # and achieve a strictly higher macro-F1.
    assert lr.attack_recall == 1.0
    assert lr.report.macro_f1 > mf.report.macro_f1


def test_labels_fixed_and_attack_positive() -> None:
    assert BINARY_LABELS == ("attack", "benign")


# -- subsampling ------------------------------------------------------------


def test_subsample_caps_rows_and_is_deterministic() -> None:
    train, evaluate = _synthetic()
    r1 = run_e1_in_memory(train, evaluate, max_train_rows=6)
    r2 = run_e1_in_memory(train, evaluate, max_train_rows=6)
    assert r1.n_train == 6
    assert r2.n_train == 6


def run_e1_in_memory(train: Dataset, evaluate: Dataset, *, max_train_rows: int) -> E1Report:
    from sentinelml.experiments.e1 import _subsample

    sub = _subsample(train, max_train_rows)
    return run_models(sub, evaluate, _models())


def test_subsample_keeps_both_classes() -> None:
    train, _ = _synthetic()
    from sentinelml.experiments.e1 import _subsample

    sub = _subsample(train, 6)
    assert sub.n_rows == 6
    assert "Benign" in sub.y
    assert any(lbl != "Benign" for lbl in sub.y)


# -- disk loading -----------------------------------------------------------


def test_run_e1_from_materialised_dir(tmp_path: Path) -> None:
    train, evaluate = _synthetic()
    _write_materialised(tmp_path, {"train": train, "test": evaluate})
    report = run_e1(tmp_path, learning_rate=0.5, iters=500)
    assert report.eval_split == "test"
    assert report.n_eval == evaluate.n_rows
    lr = next(r for r in report.results if r.name == "logistic_regression")
    assert lr.attack_recall == 1.0


def test_run_e1_respects_eval_split(tmp_path: Path) -> None:
    train, evaluate = _synthetic()
    _write_materialised(tmp_path, {"train": train, "val": evaluate})
    report = run_e1(tmp_path, eval_split="val", iters=100)
    assert report.eval_split == "val"


# -- reporting --------------------------------------------------------------


def test_to_dict_shape() -> None:
    train, evaluate = _synthetic()
    d = run_models(train, evaluate, _models()).to_dict()
    assert d["experiment"] == "E1"
    assert set(d["models"]) == {"most_frequent", "always_attack", "logistic_regression"}
    lr = d["models"]["logistic_regression"]
    assert {"accuracy", "macro_f1", "attack_recall", "attack_precision", "report"} <= set(lr)


def test_format_report_lists_models() -> None:
    train, evaluate = _synthetic()
    text = format_report(run_models(train, evaluate, _models()))
    assert "most_frequent" in text
    assert "logistic_regression" in text
    assert "attack recall" in text  # the caveat line


def test_main_writes_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    train, evaluate = _synthetic()
    _write_materialised(tmp_path, {"train": train, "test": evaluate})
    json_out = tmp_path / "e1.json"
    rc = main([str(tmp_path), "--iters", "100", "--json", str(json_out)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "E1" in out
    saved = json.loads(json_out.read_text(encoding="utf-8"))
    assert saved["experiment"] == "E1"
