#pragma once

#include <cmath>
#include <concepts>
#include <cstddef>
#include <span>

namespace sentinel {

// What score_into writes for each row.
enum class Output {
    kProbability,  // P(positive)
    kMargin,       // log-odds of the positive class
};

// P(positive) for a margin. Two forms, so exp never overflows for large |margin|.
//
// Compare margins, not probabilities, to make decisions: near 1 a float has so little
// resolution that different margins round to the same probability.
[[nodiscard]] inline float sigmoid(float margin) noexcept {
    if (margin >= 0.0f) {
        return 1.0f / (1.0f + std::exp(-margin));
    }
    const float e = std::exp(margin);
    return e / (1.0f + e);
}

// What the batched engine and the streaming replay need from a model: its row width,
// the margin at or above which a row gets the positive label, and an allocation-free
// const scorer. `score_into` must be safe to call concurrently on disjoint
// sub-batches. Satisfied by LinearModel and TreeModel.
template <typename M>
concept BatchScorer = requires(const M& model, std::span<const float> batch, std::span<float> out,
                               Output output) {
    { model.n_features() } -> std::convertible_to<std::size_t>;
    { model.threshold() } -> std::same_as<float>;
    { model.score_into(batch, out, output) } -> std::same_as<void>;
};

}  // namespace sentinel
