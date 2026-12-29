# SentinelML

![41-second demo. SentinelML replays 359,977 recorded network flows: it catches 81,330 of 81,331 attacks and raises 2,346 false alarms on 278,646 normal flows. It then shows the engine's speed and memory use, and where the detector falls short.](docs/demo.gif)

**SentinelML learns what network attacks look like and flags them in real time, on one ordinary Mac with
no GPU.** It covers the whole path: cleaning 2.1 million recorded network flows (a flow sums up one
connection), comparing five detection models, serving the best one from a C++ engine written for this
project, and measuring honestly where it fails. The goal is the best detection for the least time, memory
and compute.

The demo is made from real output of the engine ([how](scripts/make_demo.py)). There is also a sharper
video to [download](https://github.com/anishtsudo/SentinelML/raw/main/docs/demo.mp4) (MP4, 2.3 MB).

## Results

| | |
|---|---|
| **Known attacks** | catches 81,330 of 81,331, with 2,346 false alarms on 278,646 normal flows (0.84 %) |
| **Speed** | 10.8 million flows per second on 8 threads, 2.3 times XGBoost's own predictor |
| **Memory** | 2 to 3 MB on top of the flows themselves |
| **New kinds of attack** | not dependable: unseen brute force was caught 39 to 100 % of the time, depending on the training run |
| **Another network** | fails: detection quality (ROC-AUC) drops from 1.00 to 0.70, where 0.50 is guessing |

The first row says as much about the dataset as about the detector. Four of the 83 measurements, which
only describe the test lab's machines and tools, already catch 99.8 % of attacks.
[All results in brief](docs/results.md)

## How it works

1. **Clean** the recorded flows (CICIDS2017), remove copies and split them so that no test flow leaks.
2. **Compare** logistic regression, random forest, XGBoost, a neural network and an isolation forest.
3. **Serve** the winner, XGBoost, from a multi-threaded C++ engine that gives the same answers.
4. **Replay** traffic through the engine and raise alerts, in about 0.14 ms per 1,024 flows.

## Quick start

On a Mac with Apple Silicon. The tests need no dataset.

```bash
brew install cmake ninja
conda env create -f environment.yml && conda activate sentinel
PYTHONPATH=src python -m pytest tests/python
cmake --preset release && cmake --build --preset release && ctest --preset release
```

The [guide](docs/guide.md) covers the data, training, exporting and every experiment.

## Read more

| | |
|---|---|
| [Guide](docs/guide.md) | setup, commands, project layout |
| [Results in brief](docs/results.md) | what each experiment asked and found |
| [Benchmarks](docs/benchmarks.md) | speed and memory of the C++ engine |
| [Full analysis](research/dataset_analysis.md) | every table, check and caveat |
| [Method](research/methodology.md) | the experiment plan and what changed |
| [Decisions](docs/decisions.md) | why things were built this way |
| [Contributing](CONTRIBUTING.md) | commit rules and workflow |
