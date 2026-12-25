// sentinel_score: load a model (.slm or .stm) and score a row-major float32 feature file
// (the .f32 written by sentinelml.data.materialize), reporting throughput.
//
//   sentinel_score <model.slm|model.stm> <features.f32> [n_threads] [probs_out.f32]
//
// Prints the row count, wall-clock scoring time, throughput (rows/s) and the
// fraction predicted as the positive class. This is the first end-to-end
// measurement of the C++ inference engine on real data. With probs_out.f32 the
// per-row P(positive) is also written as raw float32, for parity checks.

#include <chrono>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "sentinel/inference.hpp"
#include "tool_io.hpp"

int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 5) {
            std::cerr << "usage: " << argv[0]
                      << " <model.slm|model.stm> <features.f32> [n_threads] [probs_out.f32]\n";
            return 2;
        }
        const std::vector<float> features = sentinel::tools::read_f32(argv[2]);
        unsigned n_threads = 0;
        if (argc >= 4) {
            n_threads = static_cast<unsigned>(std::stoul(argv[3]));
        }

        return sentinel::tools::with_model(argv[1], [&](const auto& model) -> int {
            const std::size_t k = model.n_features();
            if (k == 0 || features.size() % k != 0) {
                std::cerr << "features (" << features.size() << " floats) are not a whole number of "
                          << k << "-feature rows\n";
                return 1;
            }
            const std::size_t n_rows = features.size() / k;

            std::vector<float> probs(n_rows);
            const auto t0 = std::chrono::steady_clock::now();
            sentinel::inference::score(model, features, probs, {.n_threads = n_threads});
            const auto t1 = std::chrono::steady_clock::now();

            const double seconds = std::chrono::duration<double>(t1 - t0).count();
            std::size_t positives = 0;
            for (const float p : probs) {
                if (p >= 0.5f) {
                    ++positives;
                }
            }
            const double rate = seconds > 0.0 ? static_cast<double>(n_rows) / seconds : 0.0;
            const double positive_fraction =
                n_rows > 0 ? static_cast<double>(positives) / static_cast<double>(n_rows) : 0.0;

            std::cout << "model:      " << argv[1] << " (" << k << " features, "
                      << model.negative_label() << " / " << model.positive_label() << ")\n";
            std::cout << "rows:       " << n_rows << "\n";
            std::cout << "threads:    " << (n_threads == 0 ? "auto" : std::to_string(n_threads)) << "\n";
            std::cout << "time:       " << seconds * 1e3 << " ms\n";
            std::cout << "throughput: " << rate << " rows/s\n";
            std::cout << "positive (" << model.positive_label() << "): " << positive_fraction * 100.0
                      << "%\n";
            if (argc == 5) {
                std::ofstream probs_out(argv[4], std::ios::binary);
                probs_out.write(reinterpret_cast<const char*>(probs.data()),
                                static_cast<std::streamsize>(probs.size() * sizeof(float)));
                if (!probs_out) {
                    throw std::runtime_error(std::string("cannot write ") + argv[4]);
                }
            }
            return 0;
        });
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
