#include "sentinel/tree_model.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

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

    [[nodiscard]] std::size_t remaining() const noexcept { return data_.size() - pos_; }

private:
    void require(std::size_t n) const {
        if (n > remaining()) {
            throw std::runtime_error(".stm: unexpected end of data (truncated file)");
        }
    }

    std::span<const std::byte> data_;
    std::size_t pos_ = 0;
};

constexpr std::uint32_t kFormatVersion = 2;  // version 1 had no threshold
constexpr std::uint32_t kKindGbdtBinary = 1;

// One node as stored in the file.
struct FileNode {
    std::int32_t feature;  // -1 for a leaf
    float threshold;
    std::uint32_t left;
    std::uint32_t right;
    bool default_left;
    float leaf_value;
};
constexpr std::size_t kFileNodeBytes = 24;

constexpr std::uint32_t kDefaultLeftBit = 0x80000000u;

// Rows walked in lockstep, and rows per block. Both measured on the E1 model:
// 8 and 32 lanes are slower than 16, and block size barely matters.
constexpr std::size_t kLanes = 16;
constexpr std::size_t kBlockRows = 64;

// True if every value is finite. Tests exponent bits with a plain OR reduction, so
// it vectorises; deciding once per block keeps the check out of the tree walk.
[[nodiscard]] bool all_finite(std::span<const float> values) noexcept {
    std::uint32_t bad = 0;
    for (const float v : values) {
        const auto bits = std::bit_cast<std::uint32_t>(v);
        bad |= static_cast<std::uint32_t>((bits & 0x7F800000u) == 0x7F800000u);
    }
    return bad == 0;
}

}  // namespace

TreeModel TreeModel::parse(std::span<const std::byte> bytes) {
    Cursor cur(bytes);
    cur.expect_magic();

    const std::uint32_t version = cur.u32();
    if (version < 1 || version > kFormatVersion) {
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

    std::vector<FileNode> file_nodes;
    std::vector<std::uint32_t> order;  // file index of each node, breadth-first
    std::vector<std::uint32_t> depth;  // depth of each entry in `order`
    std::vector<char> seen;
    for (std::uint32_t t = 0; t < n_trees; ++t) {
        const std::uint32_t count = cur.u32();
        if (count == 0) {
            throw std::runtime_error(".stm: tree with zero nodes");
        }
        // Check before allocating, so a corrupt count cannot ask for gigabytes.
        if (count > cur.remaining() / kFileNodeBytes) {
            throw std::runtime_error(".stm: unexpected end of data (truncated file)");
        }
        file_nodes.clear();
        for (std::uint32_t i = 0; i < count; ++i) {
            FileNode nd{};
            nd.feature = cur.i32();
            nd.threshold = cur.f32();
            nd.left = cur.u32();
            nd.right = cur.u32();
            nd.default_left = cur.u32() != 0;
            nd.leaf_value = cur.f32();
            file_nodes.push_back(nd);
        }

        const std::size_t root = model.nodes_.size();
        if (root + count > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error(".stm: too many nodes");
        }

        // Lay the tree out breadth-first, appending both children of a node
        // together so siblings are adjacent. Visiting any node twice means the
        // links form a cycle or share a subtree; nodes never reached are dropped.
        order.assign(1, 0);
        depth.assign(1, 0);
        seen.assign(count, 0);
        seen[0] = 1;
        for (std::size_t i = 0; i < order.size(); ++i) {
            const FileNode& nd = file_nodes[order[i]];
            const auto self = static_cast<std::uint32_t>(root + i);
            if (nd.feature < 0) {
                model.nodes_.push_back(
                    {std::numeric_limits<float>::infinity(), self, kDefaultLeftBit, nd.leaf_value});
                continue;
            }
            const auto feature = static_cast<std::uint32_t>(nd.feature);
            if (feature >= model.n_features_) {
                throw std::runtime_error(".stm: node feature index out of range");
            }
            model.nodes_.push_back({nd.threshold, static_cast<std::uint32_t>(root + order.size()),
                                    feature | (nd.default_left ? kDefaultLeftBit : 0u), 0.0f});
            const std::uint32_t child_depth = depth[i] + 1;
            for (const std::uint32_t child : {nd.left, nd.right}) {
                if (child >= count) {
                    throw std::runtime_error(".stm: node child index out of range");
                }
                if (seen[child] != 0) {
                    throw std::runtime_error(".stm: node links do not form a tree");
                }
                seen[child] = 1;
                order.push_back(child);
                depth.push_back(child_depth);
            }
        }
        // Breadth-first order puts a deepest node last.
        model.trees_.push_back({static_cast<std::uint32_t>(root), depth.back()});
    }

    model.negative_ = cur.str();
    model.positive_ = cur.str();
    if (version >= 2) {
        model.threshold_ = cur.f32();
        if (!std::isfinite(model.threshold_)) {
            throw std::runtime_error(".stm: threshold is not finite");
        }
    }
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

// One step down from `node`; a no-op at a leaf. Written without branches: which way
// a split goes is close to unpredictable, and mispredictions dominated the old walk.
template <bool kHasMissing>
std::uint32_t TreeModel::step(std::uint32_t node, const float* row) const noexcept {
    const Node& nd = nodes_[node];
    const float x = row[nd.feature_default & ~kDefaultLeftBit];
    bool right = !(x < nd.threshold);
    if constexpr (kHasMissing) {
        right = std::isfinite(x) ? right : (nd.feature_default & kDefaultLeftBit) == 0;
    }
    return nd.left + static_cast<std::uint32_t>(right);
}

// Single-row walk, stopping as soon as it reaches a leaf.
float TreeModel::walk(const Tree& tree, const float* row) const noexcept {
    std::uint32_t node = tree.root;
    while (nodes_[node].left != node) {
        node = step<true>(node, row);
    }
    return nodes_[node].leaf_value;
}

// Add every tree's leaf value to each row's margin. Trees are visited in file order
// for every row, so the float sums match the single-row path exactly.
template <bool kHasMissing>
void TreeModel::add_block_margins(const float* rows, std::span<float> margins) const noexcept {
    const std::size_t k = n_features_;
    const std::size_t n = margins.size();
    for (const Tree& tree : trees_) {
        std::size_t r = 0;
        for (; r + kLanes <= n; r += kLanes) {
            const float* lane_rows = rows + r * k;
            std::array<std::uint32_t, kLanes> node;
            node.fill(tree.root);
            for (std::uint32_t d = 0; d < tree.depth; ++d) {
                for (std::size_t lane = 0; lane < kLanes; ++lane) {
                    node[lane] = step<kHasMissing>(node[lane], lane_rows + lane * k);
                }
            }
            for (std::size_t lane = 0; lane < kLanes; ++lane) {
                margins[r + lane] += nodes_[node[lane]].leaf_value;
            }
        }
        for (; r < n; ++r) {
            margins[r] += walk(tree, rows + r * k);
        }
    }
}

void TreeModel::set_threshold(float margin) {
    if (!std::isfinite(margin)) {
        throw std::invalid_argument("TreeModel::set_threshold: threshold must be finite");
    }
    threshold_ = margin;
}

float TreeModel::margin(std::span<const float> row) const {
    if (row.size() != n_features_) {
        throw std::invalid_argument("TreeModel::margin: feature count mismatch");
    }
    float margin = base_margin_;
    for (const Tree& tree : trees_) {
        margin += walk(tree, row.data());
    }
    return margin;
}

float TreeModel::probability(std::span<const float> row) const {
    return sigmoid(margin(row));
}

const std::string& TreeModel::classify(std::span<const float> row) const {
    return margin(row) >= threshold_ ? positive_ : negative_;
}

void TreeModel::score_into(std::span<const float> batch, std::span<float> out,
                           Output output) const {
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
    for (std::size_t start = 0; start < n; start += kBlockRows) {
        const std::size_t rows = std::min(kBlockRows, n - start);
        const std::span<const float> block = batch.subspan(start * n_features_, rows * n_features_);
        const std::span<float> margins = out.subspan(start, rows);
        std::fill(margins.begin(), margins.end(), base_margin_);
        if (all_finite(block)) {
            add_block_margins<false>(block.data(), margins);
        } else {
            add_block_margins<true>(block.data(), margins);
        }
        if (output == Output::kProbability) {
            for (float& value : margins) {
                value = sigmoid(value);
            }
        }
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
