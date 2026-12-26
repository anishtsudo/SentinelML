#include "sentinel/linear_model.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <ios>
#include <stdexcept>

#include "sentinel/simd.hpp"

namespace sentinel {

namespace {

// The .slm format is little-endian on disk. Swap on a big-endian host so the
// engine reads the same values anywhere (Apple Silicon is little-endian, so
// this is a no-op there).
[[nodiscard]] constexpr std::uint32_t to_host(std::uint32_t v) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        return v;
    } else {
        return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
               ((v & 0x00FF0000u) >> 8) | ((v & 0xFF000000u) >> 24);
    }
}

// A bounds-checked forward reader over the model image.
class Cursor {
public:
    explicit Cursor(std::span<const std::byte> data) noexcept : data_(data) {}

    void expect_magic() {
        require(4);
        if (std::memcmp(data_.data() + pos_, "SLM1", 4) != 0) {
            throw std::runtime_error(".slm: bad magic (not a SentinelML linear model)");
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
            throw std::runtime_error(".slm: unexpected end of data (truncated file)");
        }
    }

    std::span<const std::byte> data_;
    std::size_t pos_ = 0;
};

constexpr std::uint32_t kFormatVersion = 1;
constexpr std::uint32_t kKindLogRegStandardised = 1;

}  // namespace

LinearModel LinearModel::parse(std::span<const std::byte> bytes) {
    Cursor cur(bytes);
    cur.expect_magic();

    const std::uint32_t version = cur.u32();
    if (version != kFormatVersion) {
        throw std::runtime_error(".slm: unsupported format version");
    }
    const std::uint32_t kind = cur.u32();
    if (kind != kKindLogRegStandardised) {
        throw std::runtime_error(".slm: unsupported model kind");
    }
    const std::size_t k = cur.u32();

    const float bias = cur.f32();

    std::vector<float> weights(k);
    for (std::size_t j = 0; j < k; ++j) {
        weights[j] = cur.f32();
    }
    std::vector<float> mean(k);
    for (std::size_t j = 0; j < k; ++j) {
        mean[j] = cur.f32();
    }
    std::vector<float> scale(k);
    for (std::size_t j = 0; j < k; ++j) {
        scale[j] = cur.f32();
    }

    std::string negative = cur.str();
    std::string positive = cur.str();

    // Fold standardisation into effective weights and intercept:
    //   z = bias + sum_j w_j (x_j - mean_j) / scale_j
    //     = (bias - sum_j (w_j/scale_j) mean_j) + sum_j (w_j/scale_j) x_j
    // The intercept correction is accumulated in double for a little more
    // precision; the per-feature weights are float (what scoring uses).
    LinearModel model;
    model.weights_.resize(k);
    double intercept = static_cast<double>(bias);
    for (std::size_t j = 0; j < k; ++j) {
        const float eff = weights[j] / scale[j];
        model.weights_[j] = eff;
        intercept -= static_cast<double>(eff) * static_cast<double>(mean[j]);
    }
    model.intercept_ = static_cast<float>(intercept);
    model.negative_ = std::move(negative);
    model.positive_ = std::move(positive);
    return model;
}

LinearModel LinearModel::load(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error(".slm: cannot open file: " + path.string());
    }
    const std::vector<char> raw(
        (std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return parse(std::as_bytes(std::span<const char>(raw.data(), raw.size())));
}

void LinearModel::set_threshold(float margin) {
    if (!std::isfinite(margin)) {
        throw std::invalid_argument("LinearModel::set_threshold: threshold must be finite");
    }
    threshold_ = margin;
}

float LinearModel::margin(std::span<const float> row) const {
    if (row.size() != weights_.size()) {
        throw std::invalid_argument("LinearModel::margin: feature count mismatch");
    }
    return intercept_ + simd::dot(weights_, row);
}

float LinearModel::probability(std::span<const float> row) const { return sigmoid(margin(row)); }

const std::string& LinearModel::classify(std::span<const float> row) const {
    return margin(row) >= threshold_ ? positive_ : negative_;
}

void LinearModel::score_into(std::span<const float> batch, std::span<float> out,
                             Output output) const {
    const std::size_t k = weights_.size();
    if (k == 0) {
        throw std::invalid_argument("LinearModel::score_into: model has no features");
    }
    if (batch.size() % k != 0) {
        throw std::invalid_argument("LinearModel::score_into: batch is not a whole number of rows");
    }
    const std::size_t n = batch.size() / k;
    if (out.size() != n) {
        throw std::invalid_argument("LinearModel::score_into: out.size() != n_rows");
    }
    for (std::size_t i = 0; i < n; ++i) {
        const std::span<const float> row = batch.subspan(i * k, k);
        const float z = intercept_ + simd::dot(weights_, row);
        out[i] = output == Output::kMargin ? z : sigmoid(z);
    }
}

std::vector<float> LinearModel::probabilities(std::span<const float> batch) const {
    const std::size_t k = weights_.size();
    if (k == 0) {
        throw std::invalid_argument("LinearModel::probabilities: model has no features");
    }
    if (batch.size() % k != 0) {
        throw std::invalid_argument("LinearModel::probabilities: batch is not a whole number of rows");
    }
    std::vector<float> out(batch.size() / k);
    score_into(batch, out);
    return out;
}

}  // namespace sentinel
