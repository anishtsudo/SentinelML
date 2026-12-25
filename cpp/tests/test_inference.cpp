#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <vector>

#include "sentinel/inference.hpp"
#include "sentinel/linear_model.hpp"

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
