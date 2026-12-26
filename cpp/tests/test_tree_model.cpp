#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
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

struct RawNode {
    std::int32_t feature;  // -1 for a leaf
    float threshold;
    std::uint32_t left;
    std::uint32_t right;
    std::uint32_t default_left;
    float leaf_value;
};
using RawTree = std::vector<RawNode>;

template <class T>
void put(std::vector<std::byte>& bytes, const T& value) {
    const auto raw = std::as_bytes(std::span(&value, 1));
    bytes.insert(bytes.end(), raw.begin(), raw.end());
}

// Build a .stm image by hand, so tests can use shapes XGBoost would not write.
// Without a threshold it is a version 1 file, which had no such field.
std::vector<std::byte> stm_image(std::uint32_t n_features, float base_margin,
                                 const std::vector<RawTree>& trees,
                                 std::optional<float> threshold = std::nullopt) {
    std::vector<std::byte> bytes;
    for (const char c : {'S', 'T', 'M', '1'}) {
        put(bytes, c);
    }
    put(bytes, std::uint32_t{threshold ? 2u : 1u});  // version
    put(bytes, std::uint32_t{1});  // kind
    put(bytes, n_features);
    put(bytes, static_cast<std::uint32_t>(trees.size()));
    put(bytes, base_margin);
    for (const RawTree& tree : trees) {
        put(bytes, static_cast<std::uint32_t>(tree.size()));
        for (const RawNode& nd : tree) {
            put(bytes, nd);  // six packed 4-byte fields, same as the file layout
        }
    }
    for (const char label : {'n', 'p'}) {
        put(bytes, std::uint32_t{1});
        put(bytes, label);
    }
    if (threshold) {
        put(bytes, *threshold);
    }
    return bytes;
}

constexpr RawNode leaf(float value) { return {-1, 0.0f, 0, 0, 0, value}; }

// Random tree, children appended depth-first; leaves end up at mixed depths.
std::uint32_t grow(RawTree& tree, std::mt19937& rng, std::uint32_t k, int max_depth) {
    const auto self = static_cast<std::uint32_t>(tree.size());
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    tree.push_back(leaf(value(rng)));
    if (max_depth > 0 && rng() % 5 != 0) {
        const auto feature = static_cast<std::int32_t>(rng() % k);
        const float threshold = value(rng);
        const std::uint32_t default_left = rng() % 2;
        const std::uint32_t left = grow(tree, rng, k, max_depth - 1);
        const std::uint32_t right = grow(tree, rng, k, max_depth - 1);
        tree[self] = {feature, threshold, left, right, default_left, 0.0f};
    }
    return self;
}

// The scoring contract, written out plainly and independently of the library.
float contract_margin(const std::vector<RawTree>& trees, float margin, std::span<const float> row) {
    for (const RawTree& tree : trees) {
        const RawNode* nd = &tree[0];
        while (nd->feature >= 0) {
            const float x = row[static_cast<std::size_t>(nd->feature)];
            const bool left = std::isfinite(x) ? x < nd->threshold : nd->default_left != 0;
            nd = &tree[left ? nd->left : nd->right];
        }
        margin += nd->leaf_value;
    }
    return margin;
}

}  // namespace

TEST(TreeModel, LoadsFixtureMetadata) {
    const auto model = sentinel::TreeModel::load(data_dir() / "tree_tiny.stm");
    EXPECT_EQ(model.n_features(), 4u);
    EXPECT_GT(model.n_trees(), 0u);
    EXPECT_EQ(model.negative_label(), "benign");
    EXPECT_EQ(model.positive_label(), "attack");
    EXPECT_EQ(model.threshold(), 1.5f);  // THRESHOLD in make_cpp_tree_fixture.py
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

// +inf compares >= threshold, so a scorer that only checked for NaN would send it
// right; training treats inf as missing, so here it must go left.
TEST(TreeModel, InfinityTakesTheMissingDirection) {
    const RawTree stump{{0, 1.0f, 1, 2, 1, 0.0f}, leaf(-2.0f), leaf(3.0f)};
    const auto model = sentinel::TreeModel::parse(stm_image(1, 0.0f, {stump}));
    const auto margin = [&model](float x) { return model.margin(std::span(&x, 1)); };
    constexpr float inf = std::numeric_limits<float>::infinity();
    EXPECT_FLOAT_EQ(margin(0.5f), -2.0f);
    EXPECT_FLOAT_EQ(margin(1.0f), 3.0f);  // equal to the threshold goes right
    EXPECT_FLOAT_EQ(margin(std::numeric_limits<float>::quiet_NaN()), -2.0f);
    EXPECT_FLOAT_EQ(margin(inf), -2.0f);
    EXPECT_FLOAT_EQ(margin(-inf), -2.0f);
}

// The lockstep batch path, the single-row path and the written contract must agree
// exactly, for batch sizes around the lane (16) and block (64) boundaries, with
// and without missing values.
TEST(TreeModel, BatchMatchesContractExactlyOnRandomForests) {
    constexpr std::uint32_t k = 7;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> value(-1.2f, 1.2f);
    const std::array<float, 3> missing{std::numeric_limits<float>::quiet_NaN(),
                                       std::numeric_limits<float>::infinity(),
                                       -std::numeric_limits<float>::infinity()};
    for (const int max_depth : {0, 1, 4, 9}) {
        std::vector<RawTree> trees(20);
        for (RawTree& tree : trees) {
            grow(tree, rng, k, max_depth);
        }
        const auto model = sentinel::TreeModel::parse(stm_image(k, 0.25f, trees));
        ASSERT_EQ(model.n_trees(), trees.size());
        for (const bool with_missing : {false, true}) {
            for (const std::size_t n : {1u, 15u, 16u, 17u, 63u, 64u, 65u, 200u}) {
                std::vector<float> batch(n * k);
                for (float& x : batch) {
                    x = with_missing && rng() % 10 == 0 ? missing[rng() % 3] : value(rng);
                }
                const std::vector<float> out = model.probabilities(batch);
                std::vector<float> margins(n);
                model.score_into(batch, margins, sentinel::Output::kMargin);
                for (std::size_t r = 0; r < n; ++r) {
                    const auto row = std::span<const float>(batch).subspan(r * k, k);
                    ASSERT_EQ(model.margin(row), contract_margin(trees, 0.25f, row))
                        << "depth " << max_depth << " n " << n << " row " << r;
                    ASSERT_EQ(margins[r], model.margin(row))
                        << "depth " << max_depth << " n " << n << " row " << r;
                    ASSERT_EQ(out[r], model.probability(row))
                        << "depth " << max_depth << " n " << n << " row " << r;
                }
            }
        }
    }
}

TEST(TreeModel, RejectsNodeGraphsThatAreNotTrees) {
    const auto parse = [](const RawTree& tree) {
        (void)sentinel::TreeModel::parse(stm_image(2, 0.0f, {tree}));
    };
    EXPECT_NO_THROW(parse({{0, 0.0f, 1, 2, 0, 0.0f}, leaf(1), leaf(2)}));
    // Child points back at the root; both links share a child; self-loop.
    EXPECT_THROW(parse({{0, 0.0f, 1, 2, 0, 0.0f}, {1, 0.0f, 0, 2, 0, 0.0f}, leaf(2)}),
                 std::runtime_error);
    EXPECT_THROW(parse({{0, 0.0f, 1, 1, 0, 0.0f}, leaf(1)}), std::runtime_error);
    EXPECT_THROW(parse({{0, 0.0f, 0, 1, 0, 0.0f}, leaf(1)}), std::runtime_error);
    // Child index and feature index out of range.
    EXPECT_THROW(parse({{0, 0.0f, 1, 9, 0, 0.0f}, leaf(1)}), std::runtime_error);
    EXPECT_THROW(parse({{2, 0.0f, 1, 2, 0, 0.0f}, leaf(1), leaf(2)}), std::runtime_error);
}

TEST(TreeModel, RejectsAbsurdNodeCountWithoutAllocating) {
    auto bytes = stm_image(1, 0.0f, {{leaf(1.0f)}});
    const std::uint32_t huge = 0xFFFFFFFFu;
    std::memcpy(bytes.data() + 24, &huge, 4);  // the first tree's node_count
    EXPECT_THROW((void)sentinel::TreeModel::parse(bytes), std::runtime_error);
}

TEST(TreeModel, FileThresholdDecidesTheLabel) {
    const RawTree stump{{0, 0.0f, 1, 2, 0, 0.0f}, leaf(1.0f), leaf(3.0f)};
    const auto label = [&stump](std::optional<float> threshold, float x) {
        const auto model = sentinel::TreeModel::parse(stm_image(1, 0.0f, {stump}, threshold));
        return std::string(model.classify(std::span(&x, 1)));
    };
    constexpr float reaches_1 = -1.0f;
    constexpr float reaches_3 = 1.0f;
    EXPECT_EQ(label(2.0f, reaches_1), "n");
    EXPECT_EQ(label(2.0f, reaches_3), "p");
    EXPECT_EQ(label(3.0f, reaches_3), "p");  // exactly at the threshold is positive
    EXPECT_EQ(label(std::nextafter(3.0f, 4.0f), reaches_3), "n");
    // Version 1 files keep the 50 % cut-off they were written for.
    EXPECT_EQ(sentinel::TreeModel::parse(stm_image(1, 0.0f, {stump})).threshold(), 0.0f);
    EXPECT_EQ(label(std::nullopt, reaches_1), "p");
}

// 20 and 21 are both P = 1.0f, so only comparing margins can tell them apart.
TEST(TreeModel, SeparatesMarginsThatShareAProbability) {
    const RawTree stump{{0, 0.0f, 1, 2, 0, 0.0f}, leaf(20.0f), leaf(21.0f)};
    const auto model = sentinel::TreeModel::parse(stm_image(1, 0.0f, {stump}, 20.5f));
    const std::array<float, 2> rows{-1.0f, 1.0f};
    EXPECT_EQ(model.probabilities(rows), (std::vector<float>{1.0f, 1.0f}));
    EXPECT_EQ(model.classify(std::span(rows).first(1)), "n");
    EXPECT_EQ(model.classify(std::span(rows).last(1)), "p");
}

TEST(TreeModel, RejectsBadThresholds) {
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float inf = std::numeric_limits<float>::infinity();
    const auto image = [](float threshold) {
        return stm_image(1, 0.0f, {{leaf(1.0f)}}, threshold);
    };
    EXPECT_THROW((void)sentinel::TreeModel::parse(image(nan)), std::runtime_error);
    EXPECT_THROW((void)sentinel::TreeModel::parse(image(-inf)), std::runtime_error);

    auto truncated = image(0.5f);
    truncated.resize(truncated.size() - sizeof(float));
    EXPECT_THROW((void)sentinel::TreeModel::parse(truncated), std::runtime_error);

    auto from_the_future = image(0.5f);
    const std::uint32_t version = 3;
    std::memcpy(from_the_future.data() + 4, &version, 4);
    EXPECT_THROW((void)sentinel::TreeModel::parse(from_the_future), std::runtime_error);

    auto model = sentinel::TreeModel::parse(image(0.5f));
    EXPECT_THROW(model.set_threshold(nan), std::invalid_argument);
    EXPECT_THROW(model.set_threshold(inf), std::invalid_argument);
    EXPECT_EQ(model.threshold(), 0.5f);  // a rejected value changes nothing
}
