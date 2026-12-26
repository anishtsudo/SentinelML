#pragma once

#include <cstddef>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "sentinel/scorer.hpp"

namespace sentinel {

// A standardised binary logistic-regression model, loaded from the `.slm` format
// written by `sentinelml.models.export`. See that module's docstring for the
// byte layout. Standardisation (per-feature mean / scale) is folded into effective
// weights and an intercept at load time, so scoring a raw feature row is a single
// dot product (sentinel::simd::dot) plus a sigmoid — no per-call divisions.
//
//   z    = intercept + dot(effective_weights, raw_row)
//   P(+) = 1 / (1 + exp(-z))
//   label = positive_label if z >= threshold else negative_label
class LinearModel {
public:
    // Load from a `.slm` file. Throws std::runtime_error on a missing or
    // malformed file.
    [[nodiscard]] static LinearModel load(const std::filesystem::path& path);

    // Parse from an in-memory `.slm` image. Throws std::runtime_error if the
    // bytes are not a valid, supported model.
    [[nodiscard]] static LinearModel parse(std::span<const std::byte> bytes);

    [[nodiscard]] std::size_t n_features() const noexcept { return weights_.size(); }
    [[nodiscard]] const std::string& negative_label() const noexcept { return negative_; }
    [[nodiscard]] const std::string& positive_label() const noexcept { return positive_; }

    // Effective (standardisation-folded) weights and intercept, exposed for
    // batched scorers that want the dot product without the sigmoid.
    [[nodiscard]] std::span<const float> weights() const noexcept { return weights_; }
    [[nodiscard]] float intercept() const noexcept { return intercept_; }

    // Margin (log-odds of the positive class) at or above which a row gets the
    // positive label. The .slm format does not store one, so it starts at 0, which is
    // P(+) >= 0.5. Setting it throws std::invalid_argument unless it is finite.
    [[nodiscard]] float threshold() const noexcept { return threshold_; }
    void set_threshold(float margin);

    // Log-odds of the positive class for one raw feature row (z above).
    // Throws std::invalid_argument if row.size() != n_features().
    [[nodiscard]] float margin(std::span<const float> row) const;

    // P(positive class) for one raw feature row.
    // Throws std::invalid_argument if row.size() != n_features().
    [[nodiscard]] float probability(std::span<const float> row) const;

    // Predicted label for one raw feature row, using threshold().
    // Throws std::invalid_argument if row.size() != n_features().
    [[nodiscard]] const std::string& classify(std::span<const float> row) const;

    // Score a row-major batch of shape (n_rows, n_features()) into `out`, one
    // value per row as `output` says. Allocation-free, so a parallel driver
    // can hand each worker a disjoint sub-batch and sub-output (see
    // sentinel::inference::score). Throws std::invalid_argument if `batch` is
    // not a whole number of feature-wide rows, or out.size() != n_rows.
    void score_into(std::span<const float> batch, std::span<float> out,
                    Output output = Output::kProbability) const;

    // Convenience wrapper over score_into that allocates and returns the
    // per-row P(positive) vector.
    [[nodiscard]] std::vector<float> probabilities(std::span<const float> batch) const;

private:
    std::vector<float> weights_;   // effective weights: trained_weight / scale
    float intercept_ = 0.0f;       // effective bias: bias - sum(eff_weight * mean)
    float threshold_ = 0.0f;
    std::string negative_;         // label emitted below the threshold
    std::string positive_;         // label emitted at or above it
};

}  // namespace sentinel
