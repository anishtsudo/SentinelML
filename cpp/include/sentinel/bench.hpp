#pragma once

#include <chrono>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace sentinel::bench {

// Summary of a set of timed runs, all in seconds. Percentiles use the
// nearest-rank method (value = sorted[ceil(p/100 * n) - 1]), which is exact and
// needs no interpolation, so the numbers are reproducible and easy to verify.
struct Stats {
    std::size_t samples = 0;
    double min = 0.0;
    double max = 0.0;
    double mean = 0.0;
    double median = 0.0;  // 50th percentile
    double p90 = 0.0;
    double p99 = 0.0;
};

// Summarise per-run durations (seconds). Throws std::invalid_argument if empty.
[[nodiscard]] Stats summarize(std::span<const double> durations_seconds);

struct Options {
    int warmup = 5;      // untimed runs to prime caches / branch predictors
    int iterations = 50;  // timed runs that feed the statistics
};

// Run `fn` (warmup + iterations) times and summarise the timed runs. `fn` is
// invoked for its side effects; its return value, if any, is ignored.
template <class Fn>
[[nodiscard]] Stats run(Fn&& fn, Options opts = {}) {
    using clock = std::chrono::steady_clock;
    for (int i = 0; i < opts.warmup; ++i) {
        fn();
    }
    std::vector<double> durations;
    durations.reserve(static_cast<std::size_t>(opts.iterations > 0 ? opts.iterations : 0));
    for (int i = 0; i < opts.iterations; ++i) {
        const auto t0 = clock::now();
        fn();
        const auto t1 = clock::now();
        durations.push_back(std::chrono::duration<double>(t1 - t0).count());
    }
    return summarize(durations);
}

}  // namespace sentinel::bench
