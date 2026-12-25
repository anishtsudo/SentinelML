// sentinel_score: load a .slm model and score a row-major float32 feature file
// (the .f32 written by sentinelml.data.materialize), reporting throughput.
//
//   sentinel_score <model.slm> <features.f32> [n_threads]
//
// Prints the row count, wall-clock scoring time, throughput (rows/s) and the
// fraction predicted as the positive class. This is the first end-to-end
// measurement of the C++ inference engine on real data.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <span>
#include <string>
#include <vector>

#include "sentinel/inference.hpp"
#include "sentinel/linear_model.hpp"

namespace {

std::vector<float> read_f32(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open features file: " + path);
    }
    const std::vector<char> raw(
        (std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (raw.size() % sizeof(float) != 0) {
        throw std::runtime_error("features file size is not a multiple of 4 bytes");
    }
    // The .f32 format is little-endian; this tool targets little-endian hosts
    // (Apple Silicon), so the bytes map directly onto float.
    std::vector<float> values(raw.size() / sizeof(float));
    std::memcpy(values.data(), raw.data(), raw.size());
    return values;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 4) {
            std::cerr << "usage: " << argv[0] << " <model.slm> <features.f32> [n_threads]\n";
            return 2;
        }
        const auto model = sentinel::LinearModel::load(argv[1]);
        const std::vector<float> features = read_f32(argv[2]);
        unsigned n_threads = 0;
        if (argc == 4) {
            n_threads = static_cast<unsigned>(std::stoul(argv[3]));
        }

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
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
