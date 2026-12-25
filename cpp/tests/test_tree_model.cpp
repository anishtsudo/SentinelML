#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sentinel/tree_model.hpp"

namespace {

namespace fs = std::filesystem;

fs::path data_dir() { return fs::path{SENTINEL_TEST_DATA_DIR}; }

struct Probe {
    std::vector<float> features;  // std::stof parses "nan" to a NaN feature
    float prob = 0.0f;
    std::string label;
};

// Parse the fixture CSV: columns f0..f3, prob, label — the probabilities the
// Python reference (which matches XGBoost) produced for these rows.
std::vector<Probe> load_probes(const fs::path& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open fixture: " + path.string());
    }
    std::string line;
    std::getline(in, line);  // discard header
    std::vector<Probe> probes;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        std::vector<std::string> cols;
        std::stringstream ss(line);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            cols.push_back(tok);
        }
        if (cols.size() < 3) {
            throw std::runtime_error("malformed fixture row: " + line);
        }
        Probe p;
        for (std::size_t i = 0; i + 2 < cols.size(); ++i) {
            p.features.push_back(std::stof(cols[i]));
        }
        p.prob = std::stof(cols[cols.size() - 2]);
        p.label = cols.back();
        probes.push_back(std::move(p));
    }
    return probes;
}

}  // namespace

TEST(TreeModel, LoadsFixtureMetadata) {
    const auto model = sentinel::TreeModel::load(data_dir() / "tree_tiny.stm");
    EXPECT_EQ(model.n_features(), 4u);
    EXPECT_GT(model.n_trees(), 0u);
    EXPECT_EQ(model.negative_label(), "benign");
    EXPECT_EQ(model.positive_label(), "attack");
}

TEST(TreeModel, MatchesPythonReference) {
    const auto model = sentinel::TreeModel::load(data_dir() / "tree_tiny.stm");
    const auto probes = load_probes(data_dir() / "tree_tiny_vectors.csv");
    ASSERT_FALSE(probes.empty());
    for (const auto& p : probes) {
        ASSERT_EQ(p.features.size(), model.n_features());
        EXPECT_NEAR(model.probability(p.features), p.prob, 1e-5f);
        EXPECT_EQ(model.classify(p.features), p.label);
    }
}

TEST(TreeModel, ScoreIntoMatchesPerRow) {
    const auto model = sentinel::TreeModel::load(data_dir() / "tree_tiny.stm");
    const auto probes = load_probes(data_dir() / "tree_tiny_vectors.csv");
    ASSERT_FALSE(probes.empty());

    const std::size_t k = model.n_features();
    std::vector<float> batch;
    for (const auto& p : probes) {
        batch.insert(batch.end(), p.features.begin(), p.features.end());
    }
    const std::vector<float> out = model.probabilities(batch);
    ASSERT_EQ(out.size(), probes.size());
    for (std::size_t i = 0; i < probes.size(); ++i) {
        EXPECT_NEAR(out[i], probes[i].prob, 1e-5f);
    }
    EXPECT_EQ(batch.size(), probes.size() * k);
}

TEST(TreeModel, RejectsBadMagic) {
    const std::array<std::byte, 24> junk{};
    EXPECT_THROW((void)sentinel::TreeModel::parse(junk), std::runtime_error);
}

TEST(TreeModel, RejectsTruncatedData) {
    const std::array<std::byte, 3> tiny{};
    EXPECT_THROW((void)sentinel::TreeModel::parse(tiny), std::runtime_error);
}

TEST(TreeModel, RejectsFeatureCountMismatch) {
    const auto model = sentinel::TreeModel::load(data_dir() / "tree_tiny.stm");
    const std::vector<float> wrong(model.n_features() + 1, 0.0f);
    EXPECT_THROW((void)model.probability(wrong), std::invalid_argument);
}

// Hand-written .stm image: one stump on feature 0 at threshold 1, whose missing
// values go LEFT. +inf compares >= threshold, so a scorer that only checked for
// NaN would send it right; training treats inf as missing, so it must go left.
TEST(TreeModel, InfinityTakesTheMissingDirection) {
    std::vector<std::byte> bytes;
    const auto put = [&bytes](const auto& v) {
        const auto raw = std::as_bytes(std::span(&v, 1));
        bytes.insert(bytes.end(), raw.begin(), raw.end());
    };
    const auto node = [&put](std::int32_t f, float t, std::uint32_t l, std::uint32_t r,
                             std::uint32_t missing_left, float leaf) {
        put(f), put(t), put(l), put(r), put(missing_left), put(leaf);
    };
    for (const char c : {'S', 'T', 'M', '1'}) {
        put(c);
    }
    put(std::uint32_t{1});  // version
    put(std::uint32_t{1});  // kind
    put(std::uint32_t{1});  // n_features
    put(std::uint32_t{1});  // n_trees
    put(0.0f);              // base_margin
    put(std::uint32_t{3});  // nodes
    node(0, 1.0f, 1, 2, 1, 0.0f);
    node(-1, 0.0f, 0, 0, 0, -2.0f);
    node(-1, 0.0f, 0, 0, 0, 3.0f);
    for (const char label : {'n', 'p'}) {
        put(std::uint32_t{1});
        put(label);
    }
    const auto model = sentinel::TreeModel::parse(bytes);
    const auto margin = [&model](float x) { return model.margin(std::span(&x, 1)); };
    constexpr float inf = std::numeric_limits<float>::infinity();
    EXPECT_FLOAT_EQ(margin(0.5f), -2.0f);
    EXPECT_FLOAT_EQ(margin(1.0f), 3.0f);  // equal to the threshold goes right
    EXPECT_FLOAT_EQ(margin(std::numeric_limits<float>::quiet_NaN()), -2.0f);
    EXPECT_FLOAT_EQ(margin(inf), -2.0f);
    EXPECT_FLOAT_EQ(margin(-inf), -2.0f);
}
