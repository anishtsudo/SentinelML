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

| threads | median | p90 | p99 | throughput | speedup |
|--:|--:|--:|--:|--:|--:|
| 1 | 2.82 ms | 2.94 ms | 3.04 ms | 128 M rows/s | 1.00× |
| 2 | 1.75 ms | 1.81 ms | 1.87 ms | 205 M rows/s | 1.61× |
| 4 | 1.62 ms | 1.65 ms | 1.67 ms | 222 M rows/s | 1.74× |
| 8 | 1.22 ms | 1.27 ms | 1.36 ms | 294 M rows/s | 2.30× |

Scaling is **sublinear**, for two honest reasons: (1) the whole job is ~1–3 ms, so
per-call `std::thread` spawn/join overhead is a real fraction of it, and (2) beyond
4 threads the work spills onto the slower efficiency cores. Both motivate a
**persistent thread pool** and larger per-batch workloads — a Phase 5 follow-up.
Latency is tight (p99 within ~8 % of median), so the medians are stable.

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
