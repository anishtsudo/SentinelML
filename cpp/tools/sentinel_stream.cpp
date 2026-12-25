// sentinel_stream: replay a row-major float32 feature file through a model as a
// stream of micro-batches, reporting sustained throughput and per-tick latency.
//
//   sentinel_stream <model.slm> <features.f32> [batch_rows] [n_threads] [target_rows_per_sec]
//
// Simulates a live IDS feed: flows arrive in ticks and are scored by a reused
// thread pool. Per-tick tail latency (p99) is the number that matters for a
// real-time detector, not just average throughput.

#include <cstddef>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "sentinel/linear_model.hpp"
#include "sentinel/stream.hpp"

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
    std::vector<float> values(raw.size() / sizeof(float));
    std::memcpy(values.data(), raw.data(), raw.size());
    return values;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 6) {
            std::cerr << "usage: " << argv[0]
                      << " <model.slm> <features.f32> [batch_rows] [n_threads] "
                         "[target_rows_per_sec]\n";
            return 2;
        }
        const auto model = sentinel::LinearModel::load(argv[1]);
        const std::vector<float> features = read_f32(argv[2]);

        sentinel::stream::ReplayOptions opts;
        if (argc >= 4) {
            opts.batch_rows = static_cast<std::size_t>(std::stoull(argv[3]));
        }
        if (argc >= 5) {
            opts.n_threads = static_cast<unsigned>(std::stoul(argv[4]));
        }
        if (argc >= 6) {
            opts.target_rows_per_sec = std::stod(argv[5]);
        }

        const std::size_t k = model.n_features();
        if (k == 0 || features.size() % k != 0) {
            std::cerr << "features are not a whole number of " << k << "-feature rows\n";
            return 1;
        }

        const auto r = sentinel::stream::replay(model, features, opts);
        const double attack_fraction =
            r.rows > 0 ? 1.0 - static_cast<double>(r.positives) / static_cast<double>(r.rows) : 0.0;

        std::cout << std::fixed;
        std::cout << "model:       " << argv[1] << " (" << k << " features, positive="
                  << model.positive_label() << ")\n";
        std::cout << "stream:      " << r.rows << " rows in " << r.batches << " ticks of "
                  << opts.batch_rows << "   threads: " << opts.n_threads << "\n";
        if (opts.target_rows_per_sec > 0.0) {
            std::cout << "target rate: " << std::setprecision(0) << opts.target_rows_per_sec
                      << " rows/s\n";
        }
        std::cout << std::setprecision(3);
        std::cout << "wall time:   " << r.seconds * 1e3 << " ms\n";
        std::cout << "throughput:  " << r.throughput_rows_per_sec() / 1e6 << " Mrows/s\n";
        std::cout << "tick latency (us): median " << r.tick_latency.median * 1e6 << "  p90 "
                  << r.tick_latency.p90 * 1e6 << "  p99 " << r.tick_latency.p99 * 1e6 << "  max "
                  << r.tick_latency.max * 1e6 << "\n";
        std::cout << std::setprecision(2);
        std::cout << "alerts (" << model.negative_label() << "): " << attack_fraction * 100.0
                  << "%\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
