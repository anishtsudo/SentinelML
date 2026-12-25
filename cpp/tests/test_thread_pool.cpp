#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <filesystem>
#include <vector>

#include "sentinel/inference.hpp"
#include "sentinel/linear_model.hpp"
#include "sentinel/thread_pool.hpp"

namespace {

namespace fs = std::filesystem;

sentinel::LinearModel tiny_model() {
    return sentinel::LinearModel::load(fs::path{SENTINEL_TEST_DATA_DIR} / "linear_tiny.slm");
}

std::vector<float> make_batch(std::size_t n_rows, std::size_t k) {
    std::vector<float> b(n_rows * k);
    for (std::size_t i = 0; i < b.size(); ++i) {
        b[i] = static_cast<float>(i * 37 % 100) * 0.5f - 10.0f + static_cast<float>(i % 7);
    }
    return b;
}

}  // namespace

TEST(ThreadPool, SizeAtLeastOne) {
    EXPECT_EQ(sentinel::ThreadPool(0).size(), 1u);
    EXPECT_EQ(sentinel::ThreadPool(1).size(), 1u);
    EXPECT_EQ(sentinel::ThreadPool(4).size(), 4u);
}

TEST(ThreadPool, ParallelForCoversEachIndexExactlyOnce) {
    sentinel::ThreadPool pool(4);
    const std::size_t n = 1000;
    std::vector<int> hits(n, 0);
    pool.parallel_for(n, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            hits[i] += 1;  // disjoint indices across workers, no shared element
        }
    });
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_EQ(hits[i], 1) << "index " << i;
    }
}

TEST(ThreadPool, ParallelForEmptyDoesNothing) {
    sentinel::ThreadPool pool(4);
    std::atomic<int> calls{0};
    pool.parallel_for(0, [&](std::size_t, std::size_t) { calls.fetch_add(1); });
    EXPECT_EQ(calls.load(), 0);
}

TEST(ThreadPool, ParallelForFewerItemsThanWorkers) {
    sentinel::ThreadPool pool(8);
    std::vector<int> hits(3, 0);
    pool.parallel_for(3, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            hits[i] += 1;
        }
    });
    EXPECT_EQ(hits, (std::vector<int>{1, 1, 1}));
}

TEST(ThreadPool, PoolScoreMatchesSerialAndIsReusable) {
    const auto model = tiny_model();
    const auto batch = make_batch(777, model.n_features());
    const auto serial = model.probabilities(batch);
    for (const unsigned t : {1u, 2u, 4u, 8u}) {
        sentinel::ThreadPool pool(t);
        std::vector<float> out(serial.size());
        // Reuse the same pool across several calls to exercise steady state.
        for (int rep = 0; rep < 3; ++rep) {
            sentinel::inference::score(model, batch, out, pool);
            EXPECT_EQ(out, serial) << "pool size " << t << " rep " << rep;
        }
    }
}
