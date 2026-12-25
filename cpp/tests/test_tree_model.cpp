#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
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
