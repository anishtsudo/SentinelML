# Guide

How the project is laid out, and how to set it up and run each part. For what came out of it, see
[results.md](results.md).

## Setup (macOS, Apple Silicon)

```bash
xcode-select --install                 # if Command Line Tools are missing
brew install cmake ninja               # C++ toolchain (libomp comes with the conda stack)

# Scientific stack (Phase 3 models + benchmark harness), in its own Python 3.12
# conda env — the base conda here is 3.14, which the project does not support:
conda env create -f environment.yml    # creates env "sentinel"
conda activate sentinel

# Run the Python tests / tools with that interpreter:
PYTHONPATH=src python -m pytest tests/python/
```

The stdlib-only parts (the data pipeline, the `sentinelml.models` baselines /
logistic regression, the experiment runners) need **none** of the above — any
CPython ≥ 3.12 runs them. The conda env is only for the scikit-learn / XGBoost
models and `matplotlib`/`pyarrow`.

> **BLAS note:** the conda-forge NumPy links a generic/OpenBLAS backend, not Apple
> Accelerate. This is a recorded trade-off ([decisions.md](decisions.md) D15)
> made to get XGBoost's `libomp` cleanly; it affects only Python-side linear-algebra
> timing, not the C++ engine (own NEON kernels) or correctness.

## C++ builds

```bash
cmake --preset release && cmake --build --preset release && ctest --preset release
cmake --preset asan    && cmake --build --preset asan    && ctest --preset asan
```

Only the `release` preset is ever used for performance numbers.

## From raw data to alerts

The dataset is not in the repository. It is the corrected CICIDS2017 release (328 MB, source S4 in
[dataset_analysis.md](../research/dataset_analysis.md)). With the zip in `data/raw/cicids2017_improved/`:

```bash
D=data/processed/cicids2017_improved; M=models/cicids2017_e1_xgboost.stm

# clean, split and write float32 matrices (standard library only)
PYTHONPATH=src python scripts/materialize_cicids2017.py \
    data/raw/cicids2017_improved/CICIDS2017_improved.zip $D

# train XGBoost and export it with its alert threshold
PYTHONPATH=src python scripts/export_e1_xgboost.py $D $M

# score a whole file on 4 threads, or replay it in ticks of 1,024 flows
./build/release/cpp/sentinel_score $M $D/test.f32 4
./build/release/cpp/sentinel_stream $M $D/test.f32 1024 4
```

## Data pipeline (stages 1–3, stdlib-only)

The whole pipeline is **standard-library only** — no third-party packages, no
dataset — so it runs on any CPython ≥ 3.12 with nothing installed:

- `profile.py` — streaming read-only CSV profiler (§3.2)
- `labels.py` — raw-label → canonical class + family mapping, with `- Attempted`
  folded into the base class (§3.8)
- `dedup.py` — duplicate policy: keep earliest exact duplicate, drop conflicting
  groups (§3.7)
- `split.py` — hybrid split: temporal block + embargo for Benign, group-aware
  stratified (whole connections held out) for one-shot attacks (§3.1, D13)
- `ingest.py` — composes the above into one **streaming** pass that reads rows
  straight out of a `.zip` (never extracted), a directory, or a single CSV, and
  writes compact JSON artifacts (summary + optional dropped-row manifest)
- `materialize.py` — second streaming pass that writes the kept, split-assigned
  flows as per-split little-endian `float32` matrices + labels + a JSON manifest,
  ready for Phase 3 (`numpy.fromfile(..., dtype="<f4")`), no pandas needed

```bash
# tests use tiny synthetic CSV/zip fixtures; no real data needed
PYTHONPATH=src python -m pytest tests/python/ --ignore=tests/python/test_environment.py

# profile CSVs once a dataset is present (writes results/profile_<version>.json)
PYTHONPATH=src python -m sentinelml.data.profile data/raw/<version> --version <version>
```

The pipeline is designed to run on the corrected CICIDS2017 CSV zip in place: it
streams members out of the archive, so peak disk is the zip itself and peak RAM
is bounded (per-row columns live in `array` buffers; the full 2.1M-row run peaked
~1.15 GB). Feature/label/timestamp/group columns, the episode key and the split
strategy are all injectable via `IngestConfig`. See the measured
[real-data findings](../research/dataset_analysis.md) and decisions D9–D13 in
[docs/decisions.md](decisions.md).

## Phase 3 models & experiments

The model layer mirrors the pipeline: the baselines and logistic regression are
standard-library only (tested on synthetic fixtures), every model sits behind one
scikit-learn-shaped `fit` / `predict` interface, and the scikit-learn / XGBoost
models drop into the exact same harness.

- `sentinelml.models.metrics` — confusion matrix + per-class precision/recall/F1
  with macro & weighted averages (the fixed evaluation protocol)
- `sentinelml.models.baseline` — `MostFrequentClassifier` (accuracy floor) and
  `ConstantClassifier` (recall-1 reference)
- `sentinelml.models.linear` — from-scratch binary logistic regression:
  standardises from train stats, full-batch gradient descent, deterministic
- `sentinelml.models.dataset` — loads the stage-3 `.f32` / `.labels` / manifest
  back into arrays, with `to_binary` for the benign-vs-attack task
- `sentinelml.experiments.e1` — **E1** runner (binary): fits the panel and scores
  it on an eval split, reporting macro-F1 and attack recall (not just accuracy)
- `sentinelml.experiments.e1_scores` — **E1** on attack scores: PR-AUC, detection at
  fixed false-alarm rates, repeated training seeds, training and scoring time
- `sentinelml.experiments.e2` — **E2** runner (multiclass): coarse attack-family
  classification, reporting macro-F1, weighted-F1 and per-family recall
- `sentinelml.experiments.e3` / `.e5` — **E3** (attack families left out of training)
  and **E5** (train on one network, test on another)
- `sentinelml.experiments.e6` — **E6** runner: the detector without features that identify
  the testbed, and on them alone
- `sentinelml.experiments.random_split` — our split against the usual random one, on the same
  test flows
- `sentinelml.models.zoo` — scikit-learn (logistic regression, random forest, neural
  network, isolation forest) and XGBoost behind the same interface; requires the conda env
- `sentinelml.models.export` / `.tree_export` — serialise a trained model to the
  C++ engine's formats: `.slm` (linear) and `.stm` (XGBoost tree ensemble), each
  with a Python reference scorer the C++ port is tested against

```bash
# stdlib-only E1 (--max-train-rows keeps pure-Python gradient descent tractable)
PYTHONPATH=src python -m sentinelml.experiments.e1 <out_dir> \
    --max-train-rows 50000 --iters 300 --json results/e1.json

# full model zoo (needs the sentinel conda env): E1 binary, E2 multiclass
PYTHONPATH=src python scripts/run_e1_zoo.py <out_dir> --max-train-rows 0 \
    --exclude stdlib_logreg --json results/e1_zoo.json
PYTHONPATH=src python scripts/run_e2_zoo.py <out_dir> --max-train-rows 0 \
    --json results/e2_zoo.json

# neural network: choose settings on validation data, then five training seeds, four at a time
PYTHONPATH=src python scripts/tune_mlp.py <out_dir>
PYTHONPATH=src python scripts/run_e1_scores.py <out_dir> --models mlp --seeds 5 --jobs 4
PYTHONPATH=src python scripts/run_e3_unseen.py <out_dir> --models mlp --repeats 5 --jobs 4

# feature ablations (about two minutes)
PYTHONPATH=src python scripts/run_e6_ablations.py <out_dir> --json results/e6_xgboost.json

# our split against five random ones (about three minutes)
PYTHONPATH=src python scripts/run_random_split.py <out_dir> --jobs 6 --json results/random_split.json
```

## Layout

```
src/sentinelml/      Python package: data pipeline, models, experiments
src/sentinelml/data/ Data pipeline (stdlib-only): profile.py, labels.py, split.py, dedup.py, ingest.py;
                     table.py and unsw.py load full-scale data and need numpy
tests/python/        pytest suites
cpp/include/sentinel Public C++ headers for the inference engine
cpp/src/             C++ implementation
cpp/tests/           GoogleTest suites
cpp/tools/           C++ executables: sentinel_score, sentinel_bench, sentinel_stream, sentinel_info
configs/             Experiment configurations
data/raw/            Downloaded datasets (git-ignored)
data/processed/      Model-ready float32 matrices and labels (git-ignored)
results/             Benchmark output (git-ignored; curated summaries go in docs/)
docs/                Guide, results, decisions, benchmarks and the demo
research/            Dataset analysis and experimental methodology (with sources)
scripts/             Setup, experiment, export and benchmark scripts
```

## What was built

| Phase | Component | State |
|---|---|---|
| 1 | Project setup (Python env, C++/CMake toolchain, tests) | done — 289 Python tests, 76 C++ tests (release and sanitizer builds) |
| 2 | Data processing engine (CICIDS2017, UNSW-NB15) | done — standard-library pipeline (profile, labels, dedup, split, ingest, materialize) run on the full corrected CICIDS2017 (2.1 M flows, about 49 s, 1.15 GB of memory). Benign traffic is split by time, attacks by whole connections. UNSW-NB15 is loaded for the cross-network test. Findings in [research/dataset_analysis.md](../research/dataset_analysis.md) |
| 3 | Detection engine (LR, RF, XGBoost, MLP, Isolation Forest) | done — XGBoost is the detector: macro-F1 0.9998 benign vs attack (E1) and 0.8736 by attack family (E2), ahead of the neural network, slightly on known attacks and clearly on unseen ones — see [research/dataset_analysis.md](../research/dataset_analysis.md). It does **not** transfer to another network (E5, ROC-AUC 1.00 → 0.70) and reliably catches only lookalikes of attacks it knows (E3). Four testbed features alone nearly match the full model, so the high score says little about understanding attacks (E6). The usual random split would look better still. The planned autoencoder (E4) was skipped ([D30](decisions.md)) |
| 4 | C++ inference engine (batching, threads, layout, NEON) | done — linear (`.slm`, NEON) and XGBoost (`.stm`) models served through one batched, multi-threaded engine; XGBoost output matches the original on all 359,977 test rows (0 label differences); trees scored 16 rows in lockstep, branch-free; alert threshold stored in the model file and set from normal traffic |
| 5 | Benchmarking framework | done — `sentinel_bench` thread scaling plus Python and XGBoost baselines. 8 threads: linear ~294 M rows/s, XGBoost ~10.8 M rows/s, ~2.3× faster than XGBoost's own predictor. Memory: 2 to 3 MB on top of the flows, against about 95 MB for Python and its libraries — see [docs/benchmarks.md](benchmarks.md) |
| 6 | Streaming replay prototype | done — `sentinel_stream` replays micro-batch ticks with per-tick latency and optional pacing. Median for a 1,024-flow tick: linear ~5 µs (1 thread), XGBoost ~140 µs (4 threads) — see [docs/benchmarks.md](benchmarks.md) |

## Reference machine

All results in this repository come from one machine unless stated otherwise:
Apple M4 (4 performance + 6 efficiency cores), 16 GB unified memory, macOS 26.6,
Apple clang 21, Python 3.12. Run `python -m sentinelml.env` for the full report.
