#pragma once

// Helpers shared by the command-line tools: reading .f32 matrices and loading
// whichever model format a file contains.

#include <array>
#include <cstring>
#include <fstream>
#include <ios>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "sentinel/linear_model.hpp"
#include "sentinel/tree_model.hpp"

namespace sentinel::tools {

// Read a raw float32 matrix. The .f32 format is little-endian and these tools
// target little-endian hosts (Apple Silicon), so the bytes map directly.
[[nodiscard]] inline std::vector<float> read_f32(const std::string& path) {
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

}  // namespace sentinel::tools
