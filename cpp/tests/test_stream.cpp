#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <vector>

#include "sentinel/linear_model.hpp"
#include "sentinel/stream.hpp"
#include "sentinel/tree_model.hpp"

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

// Reference positive count: rows the single-row path gives the positive label.
template <class Model>
std::size_t expected_positives(const Model& model, std::span<const float> batch) {
    const std::size_t k = model.n_features();
    std::size_t positives = 0;
    for (std::size_t start = 0; start < batch.size(); start += k) {
        if (model.classify(batch.subspan(start, k)) == model.positive_label()) {
            ++positives;
        }
    }
    return positives;
}

}  // namespace

TEST(Stream, CountsRowsBatchesAndPositives) {
    const auto model = tiny_model();
    const std::size_t k = model.n_features();
    const auto features = make_batch(1000, k);
    const auto r = sentinel::stream::replay(model, features, {.batch_rows = 256, .n_threads = 2});
    EXPECT_EQ(r.rows, 1000u);
    EXPECT_EQ(r.batches, 4u);  // 256, 256, 256, 232
    EXPECT_EQ(r.positives, expected_positives(model, features));
    EXPECT_GT(r.throughput_rows_per_sec(), 0.0);
    EXPECT_EQ(r.tick_latency.samples, 4u);
}

TEST(Stream, ResultIndependentOfBatchSize) {
    const auto model = tiny_model();
    const auto features = make_batch(997, model.n_features());  // prime-ish, uneven last tick
    const auto ref = expected_positives(model, features);
    for (const std::size_t bs : {1u, 7u, 128u, 997u, 5000u}) {
        const auto r = sentinel::stream::replay(model, features, {.batch_rows = bs});
        EXPECT_EQ(r.rows, 997u) << "batch_rows " << bs;
        EXPECT_EQ(r.positives, ref) << "batch_rows " << bs;
    }
}

TEST(Stream, CountsAtTheModelsThreshold) {
    auto model = tiny_model();
    const auto features = make_batch(500, model.n_features());
    std::vector<float> margins(500);
    model.score_into(features, margins, sentinel::Output::kMargin);
    std::nth_element(margins.begin(), margins.begin() + 400, margins.end());
    model.set_threshold(margins[400]);  // the 100 highest margins are at or above it
    const auto r = sentinel::stream::replay(model, features, {.batch_rows = 64});
    EXPECT_EQ(r.positives, expected_positives(model, features));
    EXPECT_GE(r.positives, 100u);
    EXPECT_LT(r.positives, 500u);
}

TEST(Stream, UnevenLastTick) {
    const auto model = tiny_model();
    const auto features = make_batch(10, model.n_features());
    const auto r = sentinel::stream::replay(model, features, {.batch_rows = 3});
    EXPECT_EQ(r.batches, 4u);  // 3 + 3 + 3 + 1
    EXPECT_EQ(r.rows, 10u);
}

TEST(Stream, EmptyStream) {
    const auto model = tiny_model();
    const std::vector<float> none;
    const auto r = sentinel::stream::replay(model, none, {.batch_rows = 64});
    EXPECT_EQ(r.rows, 0u);
    EXPECT_EQ(r.batches, 0u);
    EXPECT_EQ(r.tick_latency.samples, 0u);
}

TEST(Stream, RejectsZeroBatch) {
    const auto model = tiny_model();
    const auto features = make_batch(4, model.n_features());
    EXPECT_THROW((void)sentinel::stream::replay(model, features, {.batch_rows = 0}),
                 std::invalid_argument);
}

TEST(Stream, RejectsRaggedFeatures) {
    const auto model = tiny_model();
    const std::vector<float> ragged(model.n_features() + 1, 0.0f);  // not a whole row count
    EXPECT_THROW((void)sentinel::stream::replay(model, ragged, {}), std::invalid_argument);
}

TEST(Stream, ReplaysTreeModel) {
    const auto model =
        sentinel::TreeModel::load(fs::path{SENTINEL_TEST_DATA_DIR} / "tree_tiny.stm");
    std::vector<float> features;
    for (std::size_t i = 0; i < 300; ++i) {
        const bool attack = i % 4 == 0;
        features.insert(features.end(), {static_cast<float>(i % 18), attack ? 6000.0f : 1000.0f,
                                         attack ? 55.0f : -3.0f, attack ? 1.0f : 0.0f});
    }
    const auto r = sentinel::stream::replay(model, features, {.batch_rows = 64, .n_threads = 2});
    EXPECT_EQ(r.rows, 300u);
    EXPECT_EQ(r.positives, expected_positives(model, features));
    EXPECT_GT(r.positives, 0u);
    EXPECT_LT(r.positives, r.rows);
}
