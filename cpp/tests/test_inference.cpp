#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "sentinel/inference.hpp"
#include "sentinel/linear_model.hpp"
#include "sentinel/thread_pool.hpp"
#include "sentinel/tree_model.hpp"

namespace {

namespace fs = std::filesystem;

fs::path data_dir() { return fs::path{SENTINEL_TEST_DATA_DIR}; }

sentinel::LinearModel tiny_model() {
    return sentinel::LinearModel::load(data_dir() / "linear_tiny.slm");
}

// Deterministic batch spanning both clusters, so predictions mix both classes.
std::vector<float> make_batch(std::size_t n_rows, std::size_t k) {
    std::vector<float> b(n_rows * k);
    for (std::size_t i = 0; i < b.size(); ++i) {
        b[i] = static_cast<float>(i * 37 % 100) * 0.5f - 10.0f + static_cast<float>(i % 7);
    }
    return b;
}

}  // namespace

TEST(Inference, BatchMatchesPerRow) {
    const auto model = tiny_model();
    const std::size_t k = model.n_features();
    const auto batch = make_batch(50, k);
    const auto batched = model.probabilities(batch);
    ASSERT_EQ(batched.size(), 50u);
    for (std::size_t i = 0; i < batched.size(); ++i) {
        const std::span<const float> row(batch.data() + i * k, k);
        EXPECT_FLOAT_EQ(batched[i], model.probability(row));
    }
}

TEST(Inference, ParallelMatchesSerialExactly) {
    const auto model = tiny_model();
    const auto batch = make_batch(1000, model.n_features());
    const auto serial = model.probabilities(batch);
    for (const unsigned threads : {1u, 2u, 3u, 4u, 8u, 16u}) {
        std::vector<float> out(serial.size());
        sentinel::inference::score(model, batch, out, {.n_threads = threads});
        EXPECT_EQ(out, serial) << "mismatch at thread count " << threads;
    }
}

TEST(Inference, BothDriversCanReturnMargins) {
    const auto model = tiny_model();
    const std::size_t k = model.n_features();
    const auto batch = make_batch(100, k);
    std::vector<float> want;
    for (std::size_t start = 0; start < batch.size(); start += k) {
        want.push_back(model.margin(std::span<const float>(batch).subspan(start, k)));
    }
    for (const unsigned threads : {1u, 4u}) {
        std::vector<float> spawned(want.size());
        sentinel::inference::score(model, batch, spawned,
                                   {.n_threads = threads, .output = sentinel::Output::kMargin});
        EXPECT_EQ(spawned, want) << "spawn path, threads " << threads;

        sentinel::ThreadPool pool(threads);
        std::vector<float> pooled(want.size());
        sentinel::inference::score(model, batch, pooled, pool, sentinel::Output::kMargin);
        EXPECT_EQ(pooled, want) << "pool path, threads " << threads;
    }
}

TEST(Inference, HandlesEmptyBatch) {
    const auto model = tiny_model();
    std::vector<float> out;
    EXPECT_NO_THROW(sentinel::inference::score(model, {}, out, {.n_threads = 4}));
    EXPECT_TRUE(out.empty());
}

TEST(Inference, MoreThreadsThanRows) {
    const auto model = tiny_model();
    const auto batch = make_batch(3, model.n_features());
    const auto serial = model.probabilities(batch);
    std::vector<float> out(3);
    sentinel::inference::score(model, batch, out, {.n_threads = 32});
    EXPECT_EQ(out, serial);
}

TEST(Inference, RejectsShapeMismatch) {
    const auto model = tiny_model();
    const auto batch = make_batch(4, model.n_features());
    std::vector<float> wrong(3);  // out should have 4 entries
    EXPECT_THROW(sentinel::inference::score(model, batch, wrong), std::invalid_argument);
}

TEST(Inference, TreeModelParallelMatchesSerialExactly) {
    const auto model = sentinel::TreeModel::load(data_dir() / "tree_tiny.stm");
    // Rows spanning both clusters, with some missing values mixed in.
    const std::size_t k = model.n_features();
    std::vector<float> batch;
    for (std::size_t i = 0; i < 1000; ++i) {
        const bool attack = i % 3 == 0;
        const float f0 = i % 11 == 0 ? std::numeric_limits<float>::quiet_NaN()
                                     : static_cast<float>(i % 18);
        batch.insert(batch.end(), {f0, attack ? 6000.0f : 1000.0f, attack ? 55.0f : -3.0f,
                                   attack ? 1.0f : 0.0f});
    }
    ASSERT_EQ(batch.size(), 1000 * k);
    const auto serial = model.probabilities(batch);
    // Guard against a vacuous comparison: both classes must be present.
    EXPECT_LT(*std::min_element(serial.begin(), serial.end()), 0.5f);
    EXPECT_GT(*std::max_element(serial.begin(), serial.end()), 0.5f);
    for (const unsigned threads : {1u, 2u, 3u, 8u}) {
        std::vector<float> spawned(serial.size());
        sentinel::inference::score(model, batch, spawned, {.n_threads = threads});
        EXPECT_EQ(spawned, serial) << "spawn path, threads " << threads;

        sentinel::ThreadPool pool(threads);
        std::vector<float> pooled(serial.size());
        sentinel::inference::score(model, batch, pooled, pool);
        EXPECT_EQ(pooled, serial) << "pool path, threads " << threads;
    }
}
