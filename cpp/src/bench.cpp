#include "sentinel/bench.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace sentinel::bench {

namespace {

// Nearest-rank percentile over an already-sorted, non-empty sample.
[[nodiscard]] double percentile(const std::vector<double>& sorted, double p) {
    const double n = static_cast<double>(sorted.size());
    std::size_t rank = static_cast<std::size_t>(std::ceil(p / 100.0 * n));
    if (rank == 0) {
        rank = 1;
    }
    if (rank > sorted.size()) {
        rank = sorted.size();
    }
    return sorted[rank - 1];
}

}  // namespace

Stats summarize(std::span<const double> durations_seconds) {
    if (durations_seconds.empty()) {
        throw std::invalid_argument("bench::summarize: no samples");
    }
    std::vector<double> sorted(durations_seconds.begin(), durations_seconds.end());
    std::sort(sorted.begin(), sorted.end());

    double sum = 0.0;
    for (const double d : sorted) {
        sum += d;
    }

    Stats s;
    s.samples = sorted.size();
    s.min = sorted.front();
    s.max = sorted.back();
    s.mean = sum / static_cast<double>(sorted.size());
    s.median = percentile(sorted, 50.0);
    s.p90 = percentile(sorted, 90.0);
    s.p99 = percentile(sorted, 99.0);
    return s;
}

}  // namespace sentinel::bench
