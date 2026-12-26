// sentinel_score: load a model (.slm or .stm) and score a row-major float32 feature file
// (the .f32 written by sentinelml.data.materialize), reporting throughput and alerts.
//
//   sentinel_score <model.slm|model.stm> <features.f32> [n_threads] [margins_out.f32]
//                  [--alert-above <log-odds>]
//
// Rows are scored as margins (log-odds of the positive class) and compared with the
// model's threshold, or with --alert-above. With margins_out.f32 the margins are also
// written as raw float32, for parity checks against the original model.

#include <chrono>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "sentinel/inference.hpp"
#include "tool_io.hpp"

int main(int argc, char** argv) {
    try {
        const sentinel::tools::Args args = sentinel::tools::parse_args(argc, argv);
        const std::vector<std::string>& pos = args.positional;
        if (pos.size() < 2 || pos.size() > 4) {
            std::cerr << "usage: " << argv[0]
                      << " <model.slm|model.stm> <features.f32> [n_threads] [margins_out.f32]"
                         " [--alert-above <log-odds>]\n";
            return 2;
        }
        const std::vector<float> features = sentinel::tools::read_f32(pos[1]);
        const unsigned n_threads =
            pos.size() >= 3 ? static_cast<unsigned>(std::stoul(pos[2])) : 0;

        return sentinel::tools::with_model(pos[0], [&](auto&& model) -> int {
            if (args.alert_above) {
                sentinel::tools::set_alert_threshold(model, *args.alert_above);
            }
            const std::size_t k = model.n_features();
            if (k == 0 || features.size() % k != 0) {
                std::cerr << "features (" << features.size() << " floats) are not a whole number of "
                          << k << "-feature rows\n";
                return 1;
            }
            const std::size_t n_rows = features.size() / k;

            std::vector<float> margins(n_rows);
            const auto t0 = std::chrono::steady_clock::now();
            sentinel::inference::score(
                model, features, margins,
                {.n_threads = n_threads, .output = sentinel::Output::kMargin});
            const auto t1 = std::chrono::steady_clock::now();

            const double seconds = std::chrono::duration<double>(t1 - t0).count();
            std::size_t positives = 0;
            for (const float margin : margins) {
                if (margin >= model.threshold()) {
                    ++positives;
                }
            }
            const double rate = seconds > 0.0 ? static_cast<double>(n_rows) / seconds : 0.0;

            std::cout << "model:      " << pos[0] << " (" << k << " features, "
                      << model.negative_label() << " / " << model.positive_label() << ")\n";
            std::cout << "rows:       " << n_rows << "\n";
            std::cout << "threads:    " << (n_threads == 0 ? "auto" : std::to_string(n_threads)) << "\n";
            std::cout << "time:       " << seconds * 1e3 << " ms\n";
            std::cout << "throughput: " << rate << " rows/s\n";
            sentinel::tools::print_alerts(std::cout, model, positives, n_rows);
            if (pos.size() == 4) {
                std::ofstream margins_out(pos[3], std::ios::binary);
                margins_out.write(reinterpret_cast<const char*>(margins.data()),
                                  static_cast<std::streamsize>(margins.size() * sizeof(float)));
                if (!margins_out) {
                    throw std::runtime_error("cannot write " + pos[3]);
                }
            }
            return 0;
        });
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
