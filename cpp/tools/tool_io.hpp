#pragma once

// Helpers shared by the command-line tools: arguments, reading .f32 matrices,
// loading whichever model format a file contains, and reporting alerts.

#include <array>
#include <cstddef>
#include <fstream>
#include <ios>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "sentinel/linear_model.hpp"
#include "sentinel/tree_model.hpp"

namespace sentinel::tools {

struct Args {
    std::vector<std::string> positional;
    // --alert-above X: raise an alert when the log-odds of attack exceed X, instead of
    // the threshold stored in the model. 0 is the usual 50 % cut-off; lower catches more
    // attacks and raises more false alarms.
    std::optional<float> alert_above;
};

[[nodiscard]] inline Args parse_args(int argc, const char* const* argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (!arg.starts_with("--")) {
            args.positional.push_back(arg);
        } else if (arg == "--alert-above" && i + 1 < argc) {
            const std::string value = argv[++i];
            std::size_t used = 0;
            try {
                args.alert_above = std::stof(value, &used);
            } catch (const std::exception&) {
                used = 0;
            }
            if (used == 0 || used != value.size()) {
                throw std::invalid_argument("--alert-above needs a number, got: " + value);
            }
        } else {
            throw std::invalid_argument("unknown option, or one missing its value: " + arg);
        }
    }
    return args;
}

// Read a raw float32 matrix. The .f32 format is little-endian and these tools
// target little-endian hosts (Apple Silicon), so the bytes map directly. They are read
// straight into the result: the features are by far the largest thing in memory, and a
// second copy would double the footprint.
[[nodiscard]] inline std::vector<float> read_f32(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("cannot open features file: " + path);
    }
    const std::streamoff bytes = in.tellg();
    if (bytes < 0) {
        throw std::runtime_error("features must be a regular file: " + path);
    }
    if (bytes % static_cast<std::streamoff>(sizeof(float)) != 0) {
        throw std::runtime_error("features file size is not a multiple of 4 bytes");
    }
    std::vector<float> values(static_cast<std::size_t>(bytes) / sizeof(float));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(values.data()), bytes)) {
        throw std::runtime_error("cannot read features file: " + path);
    }
    return values;
}

// Load the model at `path`, choosing the type from its magic bytes (not its file
// name), and return fn(model). Everything downstream is resolved at compile time,
// so the timed loops pay no virtual dispatch.
template <class Fn>
int with_model(const std::string& path, Fn&& fn) {
    std::array<char, 4> magic{};
    std::ifstream in(path, std::ios::binary);
    if (!in || !in.read(magic.data(), static_cast<std::streamsize>(magic.size()))) {
        throw std::runtime_error("cannot read model file: " + path);
    }
    const std::string_view tag(magic.data(), magic.size());
    if (tag == "SLM1") {
        return fn(LinearModel::load(path));
    }
    if (tag == "STM1") {
        return fn(TreeModel::load(path));
    }
    throw std::runtime_error("unrecognised model format: " + path);
}

// An alert is any row not labelled "benign". Label order depends on how the model was
// trained, so benign may be its positive or its negative class. These express the
// threshold the way a user thinks of it: as the log-odds of attack.
template <class Model>
[[nodiscard]] bool alerts_are_positive(const Model& model) {
    return model.positive_label() != "benign";
}

template <class Model>
[[nodiscard]] float alert_threshold(const Model& model) {
    // Subtract rather than negate, so a zero threshold does not print as "-0".
    return alerts_are_positive(model) ? model.threshold() : 0.0f - model.threshold();
}

template <class Model>
void set_alert_threshold(Model& model, float log_odds) {
    model.set_threshold(alerts_are_positive(model) ? log_odds : 0.0f - log_odds);
}

// Print how many of `rows` raise an alert, given how many got the positive label.
template <class Model>
void print_alerts(std::ostream& out, const Model& model, std::size_t positives, std::size_t rows) {
    const bool positive = alerts_are_positive(model);
    const std::size_t alerts = positive ? positives : rows - positives;
    const double percent =
        rows > 0 ? 100.0 * static_cast<double>(alerts) / static_cast<double>(rows) : 0.0;
    out << "alerts (" << (positive ? model.positive_label() : model.negative_label())
        << "): " << alerts << " of " << rows << " rows, " << percent
        << "%  (threshold: log-odds " << alert_threshold(model) << ")\n";
}

}  // namespace sentinel::tools
