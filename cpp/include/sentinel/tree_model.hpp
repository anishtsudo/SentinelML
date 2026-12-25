#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace sentinel {

// A gradient-boosted tree ensemble (binary:logistic XGBoost), loaded from the
// `.stm` format written by `sentinelml.models.tree_export`. See that module's
// docstring for the byte layout and scoring contract. The interface mirrors
// LinearModel so the two are interchangeable to the batched inference driver.
//
//   margin = base_margin + sum over trees( leaf reached by traversal )
//   P(+)   = 1 / (1 + exp(-margin))
//   label  = positive_label if P(+) >= 0.5 else negative_label
//
// Traversal at an internal node on feature f, threshold t:
//   x[f] not finite -> default_left ? left : right
//   x[f] <  t       -> left
//   x[f] >= t       -> right
// NaN and +/-inf are both "missing": training maps inf to NaN (decisions D16), so
// raw rows containing inf must take the default direction here too.
class TreeModel {
public:
    struct Node {
        std::int32_t feature;      // feature index, or -1 for a leaf
        float threshold;           // split threshold (leaf: unused)
        std::uint32_t left;        // child for x < threshold (leaf: unused)
        std::uint32_t right;       // child for x >= threshold (leaf: unused)
        bool default_left;         // missing goes left when set (leaf: unused)
        float leaf_value;          // leaf output (internal: unused)

        [[nodiscard]] bool is_leaf() const noexcept { return feature < 0; }
    };

    [[nodiscard]] static TreeModel load(const std::filesystem::path& path);
    [[nodiscard]] static TreeModel parse(std::span<const std::byte> bytes);

    [[nodiscard]] std::size_t n_features() const noexcept { return n_features_; }
    [[nodiscard]] std::size_t n_trees() const noexcept { return trees_.size(); }
    [[nodiscard]] float base_margin() const noexcept { return base_margin_; }
    [[nodiscard]] const std::string& negative_label() const noexcept { return negative_; }
    [[nodiscard]] const std::string& positive_label() const noexcept { return positive_; }

    // Raw additive margin (pre-sigmoid) for one feature row.
    // Throws std::invalid_argument if row.size() != n_features().
    [[nodiscard]] float margin(std::span<const float> row) const;

    // P(positive class) for one feature row.
    [[nodiscard]] float probability(std::span<const float> row) const;

    // Predicted label for one feature row (threshold 0.5).
    [[nodiscard]] const std::string& classify(std::span<const float> row) const;

    // Score a row-major batch of shape (n_rows, n_features()) into `out`,
    // writing P(positive) per row. Allocation-free (same contract as
    // LinearModel::score_into) so a parallel driver can split it across workers.
    void score_into(std::span<const float> batch, std::span<float> out) const;

    // Convenience wrapper over score_into that allocates the result vector.
    [[nodiscard]] std::vector<float> probabilities(std::span<const float> batch) const;

private:
    std::size_t n_features_ = 0;
    float base_margin_ = 0.0f;
    std::vector<std::vector<Node>> trees_;
    std::string negative_;
    std::string positive_;
};

}  // namespace sentinel
