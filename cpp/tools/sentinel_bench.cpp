// sentinel_bench: benchmark the batched inference engine on a real .f32 feature
// file across a set of thread counts, with warmup and latency percentiles.
//
//   sentinel_bench <model.slm> <features.f32> [threads_csv] [iters] [warmup]
//
//   threads_csv  comma-separated worker counts (default "1,2,4,8")
//   iters        timed iterations per thread count (default 50)
//   warmup       untimed warmup iterations (default 5)
//
// Prints, per thread count, median / p90 / p99 per-batch latency, throughput
// (rows/s from the median) and speedup over the 1-thread run.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "sentinel/bench.hpp"
#include "sentinel/inference.hpp"
#include "sentinel/linear_model.hpp"
#include "sentinel/thread_pool.hpp"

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

std::vector<unsigned> parse_threads(const std::string& csv) {
    std::vector<unsigned> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) {
            out.push_back(static_cast<unsigned>(std::stoul(tok)));
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 6) {
            std::cerr << "usage: " << argv[0]
                      << " <model.slm> <features.f32> [threads_csv] [iters] [warmup]\n";
            return 2;
        }
        const auto model = sentinel::LinearModel::load(argv[1]);
        const std::vector<float> features = read_f32(argv[2]);
        const std::vector<unsigned> thread_counts =
            parse_threads(argc >= 4 ? argv[3] : "1,2,4,8");
        sentinel::bench::Options opts;
        if (argc >= 5) {
            opts.iterations = std::stoi(argv[4]);
        }
        if (argc >= 6) {
            opts.warmup = std::stoi(argv[5]);
        }

        const std::size_t k = model.n_features();
        if (k == 0 || features.size() % k != 0) {
            std::cerr << "features are not a whole number of " << k << "-feature rows\n";
            return 1;
        }
        const std::size_t n_rows = features.size() / k;
        std::vector<float> out(n_rows);

        std::cout << "model:   " << argv[1] << " (" << k << " features)\n";
        std::cout << "rows:    " << n_rows << "   iters: " << opts.iterations
                  << "   warmup: " << opts.warmup << "\n";

        const auto print_row = [&](const std::string& label, const sentinel::bench::Stats& stats,
                                   double base) {
            const double throughput =
                stats.median > 0.0 ? static_cast<double>(n_rows) / stats.median : 0.0;
            std::cout << std::left << std::setw(9) << label << std::right << std::setprecision(4)
                      << std::setw(12) << stats.median * 1e3 << std::setw(11) << stats.p90 * 1e3
                      << std::setw(11) << stats.p99 * 1e3 << std::setprecision(1) << std::setw(16)
                      << throughput / 1e6 << std::setw(9) << std::setprecision(2)
                      << (base > 0.0 ? throughput / base : 0.0) << "x\n";
        };
        const auto header = [] {
            std::cout << std::left << std::setw(9) << "threads" << std::right << std::setw(12)
                      << "median_ms" << std::setw(11) << "p90_ms" << std::setw(11) << "p99_ms"
                      << std::setw(16) << "Mrows/s" << std::setw(10) << "speedup" << "\n"
                      << std::string(69, '-') << "\n";
        };
        std::cout << std::fixed;

        // Pass 1: a fresh std::thread per call (the per-call spawn/join path).
        std::cout << "\n[spawn per call]\n";
        header();
        double base = 0.0;
        for (const unsigned t : thread_counts) {
            const auto stats = sentinel::bench::run(
                [&] { sentinel::inference::score(model, features, out, {.n_threads = t}); }, opts);
            if (base == 0.0) {
                base = stats.median > 0.0 ? static_cast<double>(n_rows) / stats.median : 0.0;
            }
            print_row(std::to_string(t), stats, base);
        }

        // Pass 2: a persistent pool created once per thread count, reused across
        // all timed iterations (the steady-state path).
        std::cout << "\n[persistent pool]\n";
        header();
        double pool_base = 0.0;
        for (const unsigned t : thread_counts) {
            sentinel::ThreadPool pool(t);
            const auto stats = sentinel::bench::run(
                [&] { sentinel::inference::score(model, features, out, pool); }, opts);
            if (pool_base == 0.0) {
                pool_base = stats.median > 0.0 ? static_cast<double>(n_rows) / stats.median : 0.0;
            }
            print_row(std::to_string(t), stats, pool_base);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
