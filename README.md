# SentinelML

![41-second demo. SentinelML replays 359,977 recorded network flows: it catches 81,330 of 81,331 attacks and raises 2,346 false alarms on 278,646 normal flows. It then shows the engine's speed and memory use, and where the detector falls short.](docs/demo.gif)

**SentinelML learns what network attacks look like and flags them in real time, on one ordinary Mac with
no GPU.** It covers the whole path: cleaning 2.1 million recorded network flows, comparing five
detection models, serving the best one from a C++ engine written for this project, and measuring honestly
where it fails. The goal is the best detection for the least time, memory and compute.

The demo is made from real output of the engine ([how](scripts/make_demo.py)). There is also a sharper
video to [download](https://github.com/anishtsudo/SentinelML/raw/main/docs/demo.mp4) (MP4, 2.3 MB).

## Reference machine

All results in this repository come from one machine unless stated otherwise:
Apple M4 (4 performance + 6 efficiency cores), 16 GB unified memory, macOS 26.6,
Apple clang 21, Python 3.12. Run `python -m sentinelml.env` for the full report.

## Status

| Phase | Component | State |
|---|---|---|
| 1 | Project setup (Python env, C++/CMake toolchain, tests) | done — 289 Python tests, 76 C++ tests (release and sanitizer builds) |
| 2 | Data processing engine (CICIDS2017, UNSW-NB15) | done — standard-library pipeline (profile, labels, dedup, split, ingest, materialize) run on the full corrected CICIDS2017 (2.1 M flows, about 49 s, 1.15 GB of memory). Benign traffic is split by time, attacks by whole connections. UNSW-NB15 is loaded for the cross-network test. Findings in [research/dataset_analysis.md](research/dataset_analysis.md) |
| 3 | Detection engine (LR, RF, XGBoost, MLP, Isolation Forest) | done — XGBoost is the detector: macro-F1 0.9998 benign vs attack (E1) and 0.8736 by attack family (E2), ahead of the neural network, slightly on known attacks and clearly on unseen ones — see [research/dataset_analysis.md](research/dataset_analysis.md). It does **not** transfer to another network (E5, ROC-AUC 1.00 → 0.70) and reliably catches only lookalikes of attacks it knows (E3). Four testbed features alone nearly match the full model, so the high score says little about understanding attacks (E6). The usual random split would look better still. The planned autoencoder (E4) was skipped ([D30](docs/decisions.md)) |
| 4 | C++ inference engine (batching, threads, layout, NEON) | done — linear (`.slm`, NEON) and XGBoost (`.stm`) models served through one batched, multi-threaded engine; XGBoost output matches the original on all 359,977 test rows (0 label differences); trees scored 16 rows in lockstep, branch-free; alert threshold stored in the model file and set from normal traffic |
| 5 | Benchmarking framework | done — `sentinel_bench` thread scaling plus Python and XGBoost baselines. 8 threads: linear ~294 M rows/s, XGBoost ~10.8 M rows/s, ~2.3× faster than XGBoost's own predictor. Memory: 2 to 3 MB on top of the flows, against about 95 MB for Python and its libraries — see [docs/benchmarks.md](docs/benchmarks.md) |
| 6 | Streaming replay prototype | done — `sentinel_stream` replays micro-batch ticks with per-tick latency and optional pacing. Median for a 1,024-flow tick: linear ~5 µs (1 thread), XGBoost ~140 µs (4 threads) — see [docs/benchmarks.md](docs/benchmarks.md) |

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
docs/                Engineering decisions, benchmarks and the demo
research/            Dataset analysis and experimental methodology (with sources)
scripts/             Setup, experiment, export and benchmark scripts
```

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
> Accelerate. This is a recorded trade-off ([decisions.md](docs/decisions.md) D15)
> made to get XGBoost's `libomp` cleanly; it affects only Python-side linear-algebra
> timing, not the C++ engine (own NEON kernels) or correctness.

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
[real-data findings](research/dataset_analysis.md) and decisions D9–D13 in
[docs/decisions.md](docs/decisions.md).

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

**E1 (binary), full 1.09M-row train / 360k-row test:** XGBoost and random forest are
nearly equal and near-perfect (macro-F1 0.9998 / 0.9997); scikit-learn logistic regression
plateaus at 0.9831 (validating the from-scratch stdlib model at 0.9795); the
isolation forest trails at 0.59 attack recall. A small neural network (MLP) comes close at 0.9996,
but makes about twice as many mistakes as XGBoost and takes 18 times as long to train.

**E2 (coarse family):** accuracy stays 0.9998 but macro-F1 drops to **0.8736** for
both trees (MLP 0.8693) — naming the family is genuinely harder. The linear model collapses
on minority families (Bot 0.02, WebAttack 0.05 recall) where the trees reach 0.98–1.0 and
the MLP 0.97–1.0, which is the argument for a non-linear model. (Nine in ten WebAttack flows are failed
attempts that sent no data. We count those as attacks; the dataset's authors do not.)
Macro-F1 is capped at 8/9 ≈ 0.889 because Heartbleed has zero test support under the
D13 split.

Those near-perfect in-dataset scores reflect how separable CICIDS2017 is, not
real-world accuracy, and E5 and E6 show it.

**E5 (cross-dataset):** trained on CICIDS2017 and tested on UNSW-NB15, XGBoost falls from
ROC-AUC 1.0000 to **0.697**, and to **0.388** in the other direction (0.5 is guessing). At its
deployed threshold it would flag 38 % of UNSW's normal traffic. Of the 39 features that carry
signal on both networks, 26 point in opposite directions. Part of the gap comes from the two
datasets using different versions of the flow extractor, which this test cannot separate out.
**E3 (unseen attacks):** with one attack family left out of training, XGBoost at its default
cut-off still catches 99.9 % of DDoS but only 9 to 53 % of the other larger families. Allowing 1 %
false alarms raises that to 88 to 100 %, but only part of it is dependable: port-scan recall falls
from 96 % to 4 % once other attacks' failed attempts are removed from training, and brute force
swings between 39 % and 100 % from one refit to the next. The exported model uses the 1 % setting,
which costs 2,346 false alarms on the test split instead of 24; `--false-alarms` changes it when
exporting, `--alert-above` when scoring ([decisions D25](docs/decisions.md)). The MLP, nearly as good
on known attacks, catches 0.5 to 62 % of those same families at 1 % false alarms. Log-scaled inputs
close most of that gap for brute force and web attacks but not for DoS, port scans and Bot, so
XGBoost stays the detector ([D26](docs/decisions.md)).

**E6 (feature ablations):** the detector does not need the destination port, the features that
fingerprint a machine or the reset flags: without any one group it still catches over 99.9 % of
attacks. But the port, two TCP window sizes and the smallest header *alone* catch 99.8 % at 0.3 % false
alarms (macro-F1 0.9958). They describe the lab's machines and tools, not what an attack does, so
a near-perfect score on this dataset does not show that a model understands attacks ([D28](docs/decisions.md)).

**Random split:** most published work shuffles all flows before splitting. Doing that here raises XGBoost's
macro-F1 only from 0.9998 to 0.9999, but it changes what a strict false-alarm budget seems to deliver:
at 0.1 % false alarms, logistic regression catches 89 % of attacks on a random split and 6 % on ours,
where bursts of unusual benign traffic are not spread evenly over training and test
([D29](docs/decisions.md)).

Full tables and caveats in [research/dataset_analysis.md](research/dataset_analysis.md).

## C++ builds

```bash
cmake --preset release && cmake --build --preset release && ctest --preset release
cmake --preset asan    && cmake --build --preset asan    && ctest --preset asan
```

Only the `release` preset is ever used for performance numbers.

See [docs/decisions.md](docs/decisions.md) for the reasoning behind these choices and
[CONTRIBUTING.md](CONTRIBUTING.md) for commit conventions.
