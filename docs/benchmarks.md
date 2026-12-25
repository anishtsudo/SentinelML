# Benchmarks

Measured performance of the SentinelML inference engine. Numbers are honest,
reproducible measurements — not targets — and are preliminary until the Phase 5
harness grows (persistent thread pool, more workloads, cross-dataset models).

## Environment

- **Machine:** base Apple M4 — 4 performance + 6 efficiency cores (10 logical), 16 GB.
- **Build:** CMake `Release` (`-O3 -DNDEBUG`) with `-mcpu=native` (NEON), clang.
- **Method:** `sentinel_bench` — warmup iterations (untimed) then timed iterations;
  per-batch wall time via `std::chrono::steady_clock`; latency percentiles by the
  nearest-rank method; throughput = rows / median latency. Single process, warm caches.
- **Model:** E1 binary benign-vs-attack logistic regression, 83 float32 features
  (`models/cicids2017_e1_logreg.slm`), trained per `docs/decisions.md` D14.
- **Workload:** the full materialised test split, 359,977 rows × 83 features
  (`data/processed/cicids2017_improved/test.f32`). Features already in memory;
  these numbers are compute only, not file I/O.

Reproduce:

```bash
cmake -S . -B build && cmake --build build -j
./build/cpp/sentinel_bench models/cicids2017_e1_logreg.slm \
    data/processed/cicids2017_improved/test.f32 1,2,4,8 100 10
PYTHONPATH=src python scripts/bench_python.py \
    data/processed/cicids2017_improved models/cicids2017_e1_logreg.slm --rows 20000
```

## C++ engine — thread scaling (359,977 rows, 100 iters, 10 warmup)

Two dispatch paths are compared: a fresh `std::thread` per call vs a persistent
`ThreadPool` created once and reused across all timed iterations.

**Persistent pool:**

| threads | median | p90 | p99 | throughput | speedup |
|--:|--:|--:|--:|--:|--:|
| 1 | 2.81 ms | 2.87 ms | 3.56 ms | 128 M rows/s | 1.00× |
| 2 | 1.71 ms | 1.83 ms | 2.12 ms | 211 M rows/s | 1.65× |
| 4 | 1.66 ms | 1.73 ms | 1.82 ms | 218 M rows/s | 1.70× |
| 8 | 1.22 ms | 1.32 ms | 1.47 ms | 295 M rows/s | 2.31× |

**Spawn per call** (same workload): 127 / 205 / 217 / 270 M rows/s at 1 / 2 / 4 / 8
threads. The pool is within noise up to 4 threads and **~9 % faster at 8** threads
(270 → 295 M rows/s), where per-call spawn/join churn is worst.

The pool is a **smaller win than expected — and that is the finding.** This
workload is **memory-bound, not spawn-bound.** Each pass streams the whole
359,977 × 83 × 4 B ≈ 120 MB feature matrix; the 8-thread median of 1.22 ms is
~98 GB/s, close to the M4's memory bandwidth. So a single core already reaches
~43 GB/s, and adding cores approaches the bandwidth ceiling rather than a
thread-overhead ceiling — which is why removing spawn/join barely moves the number.
Scaling past 4 threads is further capped by the 4 P + 6 E core split. (The earlier
Phase 5 note guessed spawn overhead was the main limiter; the measurement here
corrects that.) The pool still earns its place for Phase 6 streaming, where many
small batches would otherwise each pay spawn/join. Latency is tight (p99 within
~20 % of median).

## C++ vs the pure-Python reference scorer

The Python baseline is `SerializedLinearModel.predict_proba` — the stdlib
reference the C++ engine is tested against (a plain per-element Python loop). It is
timed on a 20,000-row subset (pure-Python scoring of the full split is impractical);
throughput (a rate) is the comparable quantity.

| scorer | throughput | relative |
|---|--:|--:|
| Python reference (pure stdlib loop) | 0.32 M rows/s | 1× |
| C++ engine, 1 thread | 128 M rows/s | ~400× |
| C++ engine, 8 threads | 294 M rows/s | ~920× |

This compares the project's **install-free** Python path (no NumPy) against the
vectorised NEON C++ engine, so the gap is the combined win of C++, `-O3`, SIMD and
threading over an interpreted scalar loop — it is not a comparison against an
optimised NumPy/scikit-learn scorer, which would be far closer to the C++ number.

## XGBoost tree ensemble (2026-12-25)

The E1 detector: 200 trees, max depth 6, trained on all 1,093,627 train rows, served
from `.stm`. Same test split (359,977 rows). C++ medians of 15 timed iterations after
2 warmups, XGBoost 12 after 2; the machine was in normal use rather than idle, so
treat differences under ~5 % as noise.

| threads | C++ engine (pool) | XGBoost `inplace_predict` | C++ vs XGBoost |
|--:|--:|--:|--:|
| 1 | 171 ms, 2.11 M rows/s | 380 ms, 0.95 M rows/s | 2.2× faster |
| 2 | 87 ms, 4.14 M rows/s | 195 ms, 1.85 M rows/s | 2.2× faster |
| 4 | 44 ms, 8.21 M rows/s | 100 ms, 3.61 M rows/s | 2.3× faster |
| 8 | 33 ms, 10.8 M rows/s | 77 ms, 4.70 M rows/s | 2.3× faster |

- XGBoost's predictor is optimised C++ too, so it is the bar that matters. This is one
  model on one machine: shallow trees (depth 6, 7,672 nodes in total) that fit in L1.
  Deep or lopsided trees would gain less, because all 16 rows step to the full depth.
- Against the pure-Python reference (0.0147 M rows/s, 2,000-row subset): ~140× on one
  thread, ~740× on eight.
- The better detector costs ~60× the linear model's single-thread time (2.1 vs 125 M
  rows/s).
- It scales with cores where the linear model did not (5.1× vs 2.3× at 8 threads),
  which suggests this workload is limited by compute, not memory bandwidth.
- Streaming, 1,024-flow ticks, single pass, median / p99 tick latency: 484 / 498 µs on
  1 thread, 261 / 271 on 2, 138 / 148 on 4, 130 / 161 on 8. Four threads is the sweet
  spot: eight barely lower the median and worsen the tail.

### What made it faster

The first version (row by row, 24-byte nodes, one allocation per tree) took 809 ms on
one thread, 2.1× slower than XGBoost. Changes were tried one at a time in a scratch
benchmark (1 thread, median of 7), each verified bit-identical to the original:

| variant | median | vs original |
|---|--:|--:|
| original | 773 ms | 1.0× |
| 16-byte nodes, siblings adjacent, one array | 587 ms | 1.3× |
| + rows in blocks of 64 | 847 ms | 0.9× |
| + 8 rows in lockstep, no branches | 281 ms | 2.8× |
| + missing-value check once per block | 220 ms | 3.5× |
| **+ 16 rows in lockstep (adopted)** | **179 ms** | **4.3×** |
| 32 rows in lockstep | 210 ms | 3.7× |
| 16 rows, 8-byte nodes | 187 ms | 4.1× |
| 16 rows, blocks of 256 / 16 | 176 / 184 ms | 4.4× / 4.2× |

Blocking alone made things *worse*, and packing nodes tighter did not help, so cache
misses were not the problem. The gain came from walking many rows at once without
branches, which points to branch mispredictions and serial dependent loads as the
bottleneck (inferred from these timings, not measured with hardware counters).

Reproduce:

```bash
D=data/processed/cicids2017_improved; M=models/cicids2017_e1_xgboost
PYTHONPATH=src python scripts/export_e1_xgboost.py $D $M.stm
./build/release/cpp/sentinel_score $M.stm $D/test.f32 8 results/cpp_probs.f32
PYTHONPATH=src python scripts/check_tree_parity.py $D $M.ubj results/cpp_probs.f32
./build/release/cpp/sentinel_bench $M.stm $D/test.f32 1,2,4,8 15 2
PYTHONPATH=src python scripts/bench_xgboost.py $D $M.ubj --iters 12
./build/release/cpp/sentinel_stream $M.stm $D/test.f32 1024 4
```

## Streaming replay (Phase 6)

The numbers in this section are for the linear model; XGBoost's are above.


`sentinel_stream` replays the test set as a stream of micro-batches ("ticks")
through a reused thread pool, simulating a live feed. These are **single-pass**
measurements (no warmup), so they carry more run-to-run variance than
`sentinel_bench` — a cold first tick can briefly halve throughput. Representative
warm numbers, 1 thread:

| tick size | throughput | tick latency (median / p99) |
|--:|--:|--:|
| 256 rows | ~130 M rows/s | 1.7 µs / 3.3 µs |
| 1024 rows | ~129 M rows/s | 6.6 µs / 22 µs |
| 16,384 rows | ~131 M rows/s | 107 µs / 200 µs |

Two honest conclusions:

- **Throughput is flat (~128–131 M rows/s) across tick size and thread count.**
  Per-tick multithreading does *not* help here — consistent with the memory-bound
  result above, a single core already nears the bandwidth ceiling, and splitting a
  small tick across workers only adds pool-dispatch overhead. Multithreading paid
  off (marginally) only for the one-shot 360k-row batch, not for streaming ticks.
- **Tick size is the latency knob.** Latency scales with tick size at constant
  throughput, so for a real-time detector the sweet spot is **small,
  single-threaded ticks**: a 1024-flow tick is classified in ~7 µs (p99 ~22 µs),
  trivially real-time. Pacing to a target rate works (50 M rows/s requested →
  50.0 M measured), with per-tick latency unchanged under the controlled load.

The alert rate the stream reports (~22.75 % predicted `attack` on the test split)
matches the dataset's real attack fraction, a basic correctness check.
