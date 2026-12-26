#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "sentinel/scorer.hpp"

namespace sentinel {

// A gradient-boosted tree ensemble (binary:logistic XGBoost), loaded from the
// `.stm` format written by `sentinelml.models.tree_export`. See that module's
// docstring for the byte layout and scoring contract. The interface mirrors
// LinearModel so the two are interchangeable to the batched inference driver.
//
//   margin = base_margin + sum over trees( leaf reached by traversal )
//   P(+)   = 1 / (1 + exp(-margin))
//   label  = positive_label if margin >= threshold else negative_label
//
// Traversal at an internal node on feature f, threshold t:
//   x[f] not finite -> default_left ? left : right
//   x[f] <  t       -> left
//   x[f] >= t       -> right
// NaN and +/-inf are both "missing": training maps inf to NaN (decisions D16), so
// raw rows containing inf must take the default direction here too.
class TreeModel {
public:
    // Both throw std::runtime_error on malformed input, including node graphs that
    // are not trees, so scoring never needs to guard against bad indices or cycles.
    [[nodiscard]] static TreeModel load(const std::filesystem::path& path);
    [[nodiscard]] static TreeModel parse(std::span<const std::byte> bytes);

    [[nodiscard]] std::size_t n_features() const noexcept { return n_features_; }
    [[nodiscard]] std::size_t n_trees() const noexcept { return trees_.size(); }
    [[nodiscard]] float base_margin() const noexcept { return base_margin_; }
    [[nodiscard]] const std::string& negative_label() const noexcept { return negative_; }
    [[nodiscard]] const std::string& positive_label() const noexcept { return positive_; }

    // Margin at or above which a row gets the positive label. Read from the file; 0,
    // which is P(+) >= 0.5, for version 1 files, which do not store one. Setting it
    // throws std::invalid_argument unless it is finite.
    [[nodiscard]] float threshold() const noexcept { return threshold_; }
    void set_threshold(float margin);

    // Raw additive margin (log-odds of the positive class) for one feature row.
    // Throws std::invalid_argument if row.size() != n_features().
    [[nodiscard]] float margin(std::span<const float> row) const;

    // P(positive class) for one feature row.
    [[nodiscard]] float probability(std::span<const float> row) const;

    // Predicted label for one feature row, using threshold().
    [[nodiscard]] const std::string& classify(std::span<const float> row) const;

    // Score a row-major batch of shape (n_rows, n_features()) into `out`, one value
    // per row as `output` says. Allocation-free (same contract as
    // LinearModel::score_into) so a parallel driver can split it across workers.
    // Bit-identical to calling probability() or margin() per row, but walks 16 rows
    // through each tree in lockstep, which is ~4x faster (docs/benchmarks.md).
    void score_into(std::span<const float> batch, std::span<float> out,
                    Output output = Output::kProbability) const;

    // Convenience wrapper over score_into that allocates the result vector.
    [[nodiscard]] std::vector<float> probabilities(std::span<const float> batch) const;

private:
    // In-memory node, 16 bytes. Trees are re-laid breadth-first with siblings
    // adjacent, so one index names both children: next = left + (goes right).
    // A leaf points at itself with threshold +inf and missing-goes-left, so taking
    // a step from a leaf stays put. That lets rows that reach a leaf early keep
    // stepping harmlessly while others descend, with no branch to mispredict.
    struct Node {
        float threshold;
        std::uint32_t left;             // index into nodes_ (leaf: its own index)
        std::uint32_t feature_default;  // feature | (missing goes left) << 31
        float leaf_value;               // internal nodes: 0
    };
    struct Tree {
        std::uint32_t root;   // index into nodes_
        std::uint32_t depth;  // edges on the longest root-to-leaf path
    };

    template <bool kHasMissing>
    [[nodiscard]] std::uint32_t step(std::uint32_t node, const float* row) const noexcept;
    [[nodiscard]] float walk(const Tree& tree, const float* row) const noexcept;
    template <bool kHasMissing>
    void add_block_margins(const float* rows, std::span<float> margins) const noexcept;

    std::size_t n_features_ = 0;
    float base_margin_ = 0.0f;
    float threshold_ = 0.0f;
    std::vector<Node> nodes_;  // every tree, back to back
    std::vector<Tree> trees_;
    std::string negative_;
    std::string positive_;
};

}  // namespace sentinel
