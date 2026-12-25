#include "sentinel/tree_model.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <ios>
#include <stdexcept>

namespace sentinel {

namespace {

// `.stm` is little-endian on disk; swap on a big-endian host so values read the
// same anywhere (Apple Silicon is little-endian, so this is a no-op there).
[[nodiscard]] constexpr std::uint32_t to_host(std::uint32_t v) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        return v;
    } else {
        return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
               ((v & 0x00FF0000u) >> 8) | ((v & 0xFF000000u) >> 24);
    }
}

class Cursor {
public:
    explicit Cursor(std::span<const std::byte> data) noexcept : data_(data) {}

    void expect_magic() {
        require(4);
        if (std::memcmp(data_.data() + pos_, "STM1", 4) != 0) {
            throw std::runtime_error(".stm: bad magic (not a SentinelML tree model)");
        }
        pos_ += 4;
    }

    [[nodiscard]] std::uint32_t u32() {
        require(4);
        std::uint32_t v = 0;
        std::memcpy(&v, data_.data() + pos_, 4);
        pos_ += 4;
        return to_host(v);
    }

    [[nodiscard]] std::int32_t i32() {
        const std::uint32_t bits = u32();
        std::int32_t out = 0;
        std::memcpy(&out, &bits, 4);
        return out;
    }

    [[nodiscard]] float f32() {
        const std::uint32_t bits = u32();
        float out = 0.0f;
        std::memcpy(&out, &bits, 4);
        return out;
    }

    [[nodiscard]] std::string str() {
        const std::size_t len = u32();
        require(len);
        const auto* begin = reinterpret_cast<const char*>(data_.data() + pos_);
        std::string out(begin, len);
        pos_ += len;
        return out;
    }

private:
    void require(std::size_t n) const {
        if (pos_ + n > data_.size()) {
            throw std::runtime_error(".stm: unexpected end of data (truncated file)");
        }
    }

    std::span<const std::byte> data_;
    std::size_t pos_ = 0;
};

[[nodiscard]] float sigmoid(float z) noexcept {
    if (z >= 0.0f) {
        return 1.0f / (1.0f + std::exp(-z));
    }
    const float ez = std::exp(z);
    return ez / (1.0f + ez);
}

constexpr std::uint32_t kFormatVersion = 1;
constexpr std::uint32_t kKindGbdtBinary = 1;

}  // namespace

TreeModel TreeModel::parse(std::span<const std::byte> bytes) {
    Cursor cur(bytes);
    cur.expect_magic();

    const std::uint32_t version = cur.u32();
    if (version != kFormatVersion) {
        throw std::runtime_error(".stm: unsupported format version");
    }
    const std::uint32_t kind = cur.u32();
    if (kind != kKindGbdtBinary) {
        throw std::runtime_error(".stm: unsupported model kind");
    }

    TreeModel model;
    model.n_features_ = cur.u32();
    const std::uint32_t n_trees = cur.u32();
    model.base_margin_ = cur.f32();

    model.trees_.reserve(n_trees);
    for (std::uint32_t t = 0; t < n_trees; ++t) {
        const std::uint32_t count = cur.u32();
        if (count == 0) {
            throw std::runtime_error(".stm: tree with zero nodes");
        }
        std::vector<Node> nodes;
        nodes.reserve(count);
        for (std::uint32_t i = 0; i < count; ++i) {
            Node nd{};
            nd.feature = cur.i32();
            nd.threshold = cur.f32();
            nd.left = cur.u32();
            nd.right = cur.u32();
            nd.default_left = cur.u32() != 0;
            nd.leaf_value = cur.f32();
            nodes.push_back(nd);
        }
        // Validate: internal nodes reference in-range features and children, so
        // traversal cannot read out of bounds on a malformed file.
        for (const Node& nd : nodes) {
            if (nd.is_leaf()) {
                continue;
            }
            if (static_cast<std::size_t>(nd.feature) >= model.n_features_) {
                throw std::runtime_error(".stm: node feature index out of range");
            }
            if (nd.left >= count || nd.right >= count) {
                throw std::runtime_error(".stm: node child index out of range");
            }
        }
        model.trees_.push_back(std::move(nodes));
    }

    model.negative_ = cur.str();
    model.positive_ = cur.str();
    return model;
}

TreeModel TreeModel::load(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error(".stm: cannot open file: " + path.string());
    }
    const std::vector<char> raw(
        (std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return parse(std::as_bytes(std::span<const char>(raw.data(), raw.size())));
}

float TreeModel::margin(std::span<const float> row) const {
    if (row.size() != n_features_) {
        throw std::invalid_argument("TreeModel::margin: feature count mismatch");
    }
    float margin = base_margin_;
    for (const std::vector<Node>& tree : trees_) {
        std::uint32_t i = 0;
        // Bounded by the node count: children were validated in-range at parse,
        // and each step moves to a distinct node, so this cannot loop forever.
        for (std::size_t steps = 0; steps <= tree.size(); ++steps) {
            const Node& nd = tree[i];
            if (nd.is_leaf()) {
                margin += nd.leaf_value;
                break;
            }
            const float x = row[static_cast<std::size_t>(nd.feature)];
            if (!std::isfinite(x)) {
                i = nd.default_left ? nd.left : nd.right;
            } else if (x < nd.threshold) {
                i = nd.left;
            } else {
                i = nd.right;
            }
            if (steps == tree.size()) {
                throw std::runtime_error(".stm: tree traversal did not reach a leaf");
            }
        }
    }
    return margin;
}

float TreeModel::probability(std::span<const float> row) const {
    return sigmoid(margin(row));
}

const std::string& TreeModel::classify(std::span<const float> row) const {
    return probability(row) >= 0.5f ? positive_ : negative_;
}

void TreeModel::score_into(std::span<const float> batch, std::span<float> out) const {
    if (n_features_ == 0) {
        throw std::invalid_argument("TreeModel::score_into: model has no features");
    }
    if (batch.size() % n_features_ != 0) {
        throw std::invalid_argument("TreeModel::score_into: batch is not a whole number of rows");
    }
    const std::size_t n = batch.size() / n_features_;
    if (out.size() != n) {
        throw std::invalid_argument("TreeModel::score_into: out.size() != n_rows");
    }
    for (std::size_t r = 0; r < n; ++r) {
        out[r] = probability(batch.subspan(r * n_features_, n_features_));
    }
}

std::vector<float> TreeModel::probabilities(std::span<const float> batch) const {
    if (n_features_ == 0) {
        throw std::invalid_argument("TreeModel::probabilities: model has no features");
    }
    if (batch.size() % n_features_ != 0) {
        throw std::invalid_argument("TreeModel::probabilities: batch is not a whole number of rows");
    }
    std::vector<float> out(batch.size() / n_features_);
    score_into(batch, out);
    return out;
}

}  // namespace sentinel
