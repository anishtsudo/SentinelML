#pragma once

#include <cstddef>
#include <span>

#include "sentinel/bench.hpp"
#include "sentinel/linear_model.hpp"
#include "sentinel/scorer.hpp"
#include "sentinel/tree_model.hpp"

namespace sentinel::stream {

// How to replay a feature matrix as a stream of micro-batches.
struct ReplayOptions {
    // Flows per tick (micro-batch). Smaller = lower per-event latency but more
    // per-tick overhead; larger = higher throughput.
    std::size_t batch_rows = 1024;
    // Worker threads scoring each tick (0 => hardware default). A single
    // persistent pool is created once and reused for the whole replay.
    unsigned n_threads = 1;
    // If > 0, pace the replay to this arrival rate (rows/s) to simulate a live
    // feed; 0 replays as fast as possible (the throughput ceiling).
    double target_rows_per_sec = 0.0;
};

// Outcome of a replay: volume, timing and the per-tick latency distribution.
struct ReplayResult {
    std::size_t rows = 0;
    std::size_t batches = 0;
    std::size_t positives = 0;          // rows at or above the model's threshold
    double seconds = 0.0;               // total wall-clock time of the replay
    bench::Stats tick_latency;          // per-tick scoring latency (seconds)

    [[nodiscard]] double throughput_rows_per_sec() const {
        return seconds > 0.0 ? static_cast<double>(rows) / seconds : 0.0;
    }
};

// Replay `features` (row-major, n_rows x model.n_features()) through `model` as a
// sequence of micro-batches, scoring each tick with a reused thread pool and
// recording per-tick latency. Throws std::invalid_argument on a shape mismatch
// or a zero batch size. Instantiated in stream.cpp for LinearModel and TreeModel.
template <BatchScorer Model>
[[nodiscard]] ReplayResult replay(const Model& model, std::span<const float> features,
                                  ReplayOptions opts = {});

extern template ReplayResult replay(const LinearModel&, std::span<const float>, ReplayOptions);
extern template ReplayResult replay(const TreeModel&, std::span<const float>, ReplayOptions);

}  // namespace sentinel::stream
