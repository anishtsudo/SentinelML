#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sentinel/linear_model.hpp"

namespace {

namespace fs = std::filesystem;

fs::path data_dir() { return fs::path{SENTINEL_TEST_DATA_DIR}; }

struct Probe {
    std::vector<float> features;
    float prob = 0.0f;
    std::string label;
};

// Parse the fixture CSV: columns f0..f3, prob, label (the values the Python
// reference scorer produced for these rows).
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

TEST(LinearModel, LoadsFixtureMetadata) {
    const auto model = sentinel::LinearModel::load(data_dir() / "linear_tiny.slm");
    EXPECT_EQ(model.n_features(), 4u);
    EXPECT_EQ(model.negative_label(), "attack");
    EXPECT_EQ(model.positive_label(), "benign");
}

TEST(LinearModel, MatchesPythonReference) {
    const auto model = sentinel::LinearModel::load(data_dir() / "linear_tiny.slm");
    const auto probes = load_probes(data_dir() / "linear_tiny_vectors.csv");
    ASSERT_FALSE(probes.empty());
    for (const auto& p : probes) {
        ASSERT_EQ(p.features.size(), model.n_features());
        EXPECT_NEAR(model.probability(p.features), p.prob, 1e-3f);
        EXPECT_EQ(model.classify(p.features), p.label);
    }
}

TEST(LinearModel, RejectsBadMagic) {
    const std::array<std::byte, 16> junk{};
    EXPECT_THROW((void)sentinel::LinearModel::parse(junk), std::runtime_error);
}

TEST(LinearModel, RejectsTruncatedData) {
    const std::array<std::byte, 2> tiny{};
    EXPECT_THROW((void)sentinel::LinearModel::parse(tiny), std::runtime_error);
}

TEST(LinearModel, RejectsFeatureCountMismatch) {
    const auto model = sentinel::LinearModel::load(data_dir() / "linear_tiny.slm");
    const std::vector<float> wrong(model.n_features() + 1, 0.0f);
    EXPECT_THROW((void)model.probability(wrong), std::invalid_argument);
}

TEST(LinearModel, ThresholdMovesTheLabel) {
    auto model = sentinel::LinearModel::load(data_dir() / "linear_tiny.slm");
    EXPECT_EQ(model.threshold(), 0.0f);  // .slm files do not store one
    const auto row = load_probes(data_dir() / "linear_tiny_vectors.csv").front().features;
    const float margin = model.margin(row);

    model.set_threshold(margin);  // exactly at the threshold is positive
    EXPECT_EQ(model.classify(row), model.positive_label());
    model.set_threshold(std::nextafter(margin, std::numeric_limits<float>::infinity()));
    EXPECT_EQ(model.classify(row), model.negative_label());
    EXPECT_THROW(model.set_threshold(std::numeric_limits<float>::quiet_NaN()),
                 std::invalid_argument);
}
