#include "sentinel/stream.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <thread>
#include <vector>

#include "sentinel/inference.hpp"
#include "sentinel/thread_pool.hpp"

namespace sentinel::stream {

template <BatchScorer Model>
ReplayResult replay(const Model& model, std::span<const float> features, ReplayOptions opts) {
    const std::size_t k = model.n_features();
    if (k == 0) {
        throw std::invalid_argument("stream::replay: model has no features");
    }
    if (features.size() % k != 0) {
        throw std::invalid_argument("stream::replay: features are not a whole number of rows");
    }
    if (opts.batch_rows == 0) {
        throw std::invalid_argument("stream::replay: batch_rows must be > 0");
    }
    const std::size_t n_rows = features.size() / k;

    ReplayResult result;
    if (n_rows == 0) {
        return result;  // empty stream: zeroed result, no latency samples
    }

    ThreadPool pool(opts.n_threads);
    std::vector<float> margins(opts.batch_rows);
    std::vector<double> latencies;
    latencies.reserve(n_rows / opts.batch_rows + 1);

    using clock = std::chrono::steady_clock;
    const auto wall_start = clock::now();

    for (std::size_t start = 0; start < n_rows; start += opts.batch_rows) {
        const std::size_t rows = std::min(opts.batch_rows, n_rows - start);
        const std::span<const float> batch = features.subspan(start * k, rows * k);
        const std::span<float> scores(margins.data(), rows);

        const auto t0 = clock::now();
        inference::score(model, batch, scores, pool, Output::kMargin);
        const auto t1 = clock::now();
        latencies.push_back(std::chrono::duration<double>(t1 - t0).count());

        for (std::size_t i = 0; i < rows; ++i) {
            if (scores[i] >= model.threshold()) {
                ++result.positives;
            }
        }
        result.rows += rows;
        ++result.batches;

        // Optional pacing: hold until this many cumulative rows "should" have
        // arrived at the target rate, simulating a live feed.
        if (opts.target_rows_per_sec > 0.0) {
            const double due = static_cast<double>(result.rows) / opts.target_rows_per_sec;
            const auto target = wall_start + std::chrono::duration_cast<clock::duration>(
                                                 std::chrono::duration<double>(due));
            std::this_thread::sleep_until(target);
        }
    }

    result.seconds = std::chrono::duration<double>(clock::now() - wall_start).count();
    if (!latencies.empty()) {
        result.tick_latency = bench::summarize(latencies);
    }
    return result;
}

template ReplayResult replay(const LinearModel&, std::span<const float>, ReplayOptions);
template ReplayResult replay(const TreeModel&, std::span<const float>, ReplayOptions);

}  // namespace sentinel::stream
