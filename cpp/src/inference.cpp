#include "sentinel/inference.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <thread>
#include <vector>

namespace sentinel::inference {

template <BatchScorer Model>
void score(const Model& model, std::span<const float> batch, std::span<float> out,
           Options opts) {
    const std::size_t k = model.n_features();
    if (k == 0) {
        throw std::invalid_argument("inference::score: model has no features");
    }
    if (batch.size() % k != 0) {
        throw std::invalid_argument("inference::score: batch is not a whole number of rows");
    }
    const std::size_t n = batch.size() / k;
    if (out.size() != n) {
        throw std::invalid_argument("inference::score: out.size() != n_rows");
    }
    if (n == 0) {
        return;
    }

    unsigned requested = opts.n_threads;
    if (requested == 0) {
        requested = std::thread::hardware_concurrency();
        if (requested == 0) {
            requested = 1;
        }
    }
    const std::size_t threads = std::min(static_cast<std::size_t>(requested), n);

    if (threads <= 1) {
        model.score_into(batch, out, opts.output);
        return;
    }

    // Ceil-divide so the last worker gets the remainder, not an extra worker.
    const std::size_t chunk = (n + threads - 1) / threads;
    const auto work = [&](std::size_t start, std::size_t stop) {
        const std::size_t rows = stop - start;
        model.score_into(batch.subspan(start * k, rows * k), out.subspan(start, rows), opts.output);
    };

    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    for (std::size_t t = 1; t < threads; ++t) {
        const std::size_t start = std::min(t * chunk, n);
        const std::size_t stop = std::min(start + chunk, n);
        if (start < stop) {
            pool.emplace_back(work, start, stop);
        }
    }
    // Worker 0 runs on the calling thread while the others proceed.
    work(0, std::min(chunk, n));
    for (std::thread& th : pool) {
        th.join();
    }
}

template <BatchScorer Model>
void score(const Model& model, std::span<const float> batch, std::span<float> out,
           ThreadPool& pool, Output output) {
    const std::size_t k = model.n_features();
    if (k == 0) {
        throw std::invalid_argument("inference::score: model has no features");
    }
    if (batch.size() % k != 0) {
        throw std::invalid_argument("inference::score: batch is not a whole number of rows");
    }
    const std::size_t n = batch.size() / k;
    if (out.size() != n) {
        throw std::invalid_argument("inference::score: out.size() != n_rows");
    }
    pool.parallel_for(n, [&](std::size_t start, std::size_t stop) {
        const std::size_t rows = stop - start;
        model.score_into(batch.subspan(start * k, rows * k), out.subspan(start, rows), output);
    });
}

template void score(const LinearModel&, std::span<const float>, std::span<float>, Options);
template void score(const TreeModel&, std::span<const float>, std::span<float>, Options);
template void score(const LinearModel&, std::span<const float>, std::span<float>, ThreadPool&,
                    Output);
template void score(const TreeModel&, std::span<const float>, std::span<float>, ThreadPool&,
                    Output);

}  // namespace sentinel::inference
