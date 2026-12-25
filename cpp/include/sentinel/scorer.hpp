#pragma once

#include <concepts>
#include <cstddef>
#include <span>

namespace sentinel {

// What the batched engine and the streaming replay need from a model: its row
// width, and an allocation-free const scorer that writes P(positive) per row.
// `score_into` must be safe to call concurrently on disjoint sub-batches.
// Satisfied by LinearModel and TreeModel.
template <typename M>
concept BatchScorer = requires(const M& model, std::span<const float> batch, std::span<float> out) {
    { model.n_features() } -> std::convertible_to<std::size_t>;
    { model.score_into(batch, out) } -> std::same_as<void>;
};

}  // namespace sentinel
