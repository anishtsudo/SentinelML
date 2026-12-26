// sentinel_stream: replay a row-major float32 feature file through a model as a
// stream of micro-batches, reporting sustained throughput and per-tick latency.
//
//   sentinel_stream <model.slm|model.stm> <features.f32> [batch_rows] [n_threads]
//                   [target_rows_per_sec] [--alert-above <log-odds>]
//
// Simulates a live IDS feed: flows arrive in ticks, are scored by a reused thread
// pool, and raise an alert past the model's threshold (or --alert-above). Per-tick
// tail latency (p99) is the number that matters for a real-time detector, not just
// average throughput.

#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "sentinel/stream.hpp"
#include "tool_io.hpp"

int main(int argc, char** argv) {
    try {
        const sentinel::tools::Args args = sentinel::tools::parse_args(argc, argv);
        const std::vector<std::string>& pos = args.positional;
        if (pos.size() < 2 || pos.size() > 5) {
            std::cerr << "usage: " << argv[0]
                      << " <model.slm|model.stm> <features.f32> [batch_rows] [n_threads]"
                         " [target_rows_per_sec] [--alert-above <log-odds>]\n";
            return 2;
        }
        const std::vector<float> features = sentinel::tools::read_f32(pos[1]);

        sentinel::stream::ReplayOptions opts;
        if (pos.size() >= 3) {
            opts.batch_rows = static_cast<std::size_t>(std::stoull(pos[2]));
        }
        if (pos.size() >= 4) {
            opts.n_threads = static_cast<unsigned>(std::stoul(pos[3]));
        }
        if (pos.size() >= 5) {
            opts.target_rows_per_sec = std::stod(pos[4]);
        }

        return sentinel::tools::with_model(pos[0], [&](auto&& model) -> int {
            if (args.alert_above) {
                sentinel::tools::set_alert_threshold(model, *args.alert_above);
            }
            const std::size_t k = model.n_features();
            if (k == 0 || features.size() % k != 0) {
                std::cerr << "features are not a whole number of " << k << "-feature rows\n";
                return 1;
            }

            const auto r = sentinel::stream::replay(model, features, opts);

            std::cout << std::fixed;
            std::cout << "model:       " << pos[0] << " (" << k << " features, positive="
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
            sentinel::tools::print_alerts(std::cout, model, r.positives, r.rows);
            return 0;
        });
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
