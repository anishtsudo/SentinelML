#pragma once

#include <span>

#include "sentinel/linear_model.hpp"
#include "sentinel/scorer.hpp"
#include "sentinel/thread_pool.hpp"
#include "sentinel/tree_model.hpp"

namespace sentinel::inference {

struct Options {
    // Worker threads to use. 0 means std::thread::hardware_concurrency()
    // (falling back to 1). Capped to the row count so tiny batches stay serial.
    unsigned n_threads = 0;
    Output output = Output::kProbability;
};

// Score a row-major batch of shape (n_rows, model.n_features()) into `out`, one
// value per row as `opts.output` says, parallelised across `opts.n_threads` workers.
//
// The result is independent of the thread count: rows are partitioned into
// disjoint contiguous chunks, each worker scores its own chunk into its own
// slice of `out`, so there are no shared writes and no locks. Throws
// std::invalid_argument if `batch` is not a whole number of feature-wide rows
// or out.size() != n_rows.
//
// Defined in inference.cpp and instantiated there for LinearModel and TreeModel.
template <BatchScorer Model>
void score(const Model& model, std::span<const float> batch, std::span<float> out,
           Options opts = {});

// As above, but using a caller-owned persistent ThreadPool instead of spawning
// threads per call — the steady-state path for repeated scoring (streaming,
// benchmarking). Parallelism is the pool's size. Same shape requirements and
// same thread-count-independent result.
template <BatchScorer Model>
void score(const Model& model, std::span<const float> batch, std::span<float> out,
           ThreadPool& pool, Output output = Output::kProbability);

extern template void score(const LinearModel&, std::span<const float>, std::span<float>, Options);
extern template void score(const TreeModel&, std::span<const float>, std::span<float>, Options);
extern template void score(const LinearModel&, std::span<const float>, std::span<float>,
                           ThreadPool&, Output);
extern template void score(const TreeModel&, std::span<const float>, std::span<float>,
                           ThreadPool&, Output);

}  // namespace sentinel::inference
