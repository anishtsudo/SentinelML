#include <gtest/gtest.h>

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "sentinel/linear_model.hpp"
#include "sentinel/tree_model.hpp"
#include "tool_io.hpp"

namespace {

namespace fs = std::filesystem;
namespace tools = sentinel::tools;

fs::path data_dir() { return fs::path{SENTINEL_TEST_DATA_DIR}; }

tools::Args parse(std::vector<const char*> argv) {
    argv.insert(argv.begin(), "tool");
    return tools::parse_args(static_cast<int>(argv.size()), argv.data());
}

// At an alert threshold of `log_odds`, exactly the rows whose log-odds of attack are
// higher must be labelled attack.
template <class Model>
void expect_alerts_above(Model model, float log_odds) {
    tools::set_alert_threshold(model, log_odds);
    EXPECT_EQ(tools::alert_threshold(model), log_odds);
    std::size_t alerts = 0;
    for (int i = 0; i < 60; ++i) {
        const auto x = static_cast<float>(i);
        const std::vector<float> row{static_cast<float>(i % 18), 1000.0f + 90.0f * x, x - 5.0f,
                                     static_cast<float>(i % 2)};
        const float margin = model.margin(row);
        const float attack_log_odds = model.positive_label() == "attack" ? margin : -margin;
        EXPECT_EQ(model.classify(row) == "attack", attack_log_odds > log_odds) << "row " << i;
        alerts += attack_log_odds > log_odds ? 1 : 0;
    }
    EXPECT_GT(alerts, 0u);
    EXPECT_LT(alerts, 60u);
}

}  // namespace

TEST(ToolIo, ReadsFeatureFilesExactly) {
    const fs::path path = fs::path{::testing::TempDir()} / "sentinel_read_f32.f32";
    const auto write = [&](std::span<const float> values, std::string_view extra = {}) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size_bytes()));
        out.write(extra.data(), static_cast<std::streamsize>(extra.size()));
    };
    const std::vector<float> values{0.0f, -1.5f, 3.25e8f, std::numeric_limits<float>::infinity()};
    write(values);
    EXPECT_EQ(tools::read_f32(path.string()), values);
    write({});
    EXPECT_TRUE(tools::read_f32(path.string()).empty());
    write(values, "ab");  // cut off in the middle of a number
    EXPECT_THROW((void)tools::read_f32(path.string()), std::runtime_error);
    fs::remove(path);
    EXPECT_THROW((void)tools::read_f32(path.string()), std::runtime_error);
}

TEST(ToolIo, FindsTheAlertOptionAnywhere) {
    const auto args = parse({"model.stm", "--alert-above", "-9.25", "test.f32", "8"});
    EXPECT_EQ(args.positional, (std::vector<std::string>{"model.stm", "test.f32", "8"}));
    EXPECT_EQ(args.alert_above, std::optional<float>(-9.25f));
    EXPECT_EQ(parse({"model.stm"}).alert_above, std::nullopt);
}

TEST(ToolIo, RejectsBadOptions) {
    EXPECT_THROW((void)parse({"m", "--alert-above"}), std::invalid_argument);
    EXPECT_THROW((void)parse({"m", "--alert-above", "abc"}), std::invalid_argument);
    EXPECT_THROW((void)parse({"m", "--alert-above", "1.5x"}), std::invalid_argument);
    EXPECT_THROW((void)parse({"m", "--treshold", "1"}), std::invalid_argument);
}

// linear_tiny's positive class is benign and tree_tiny's is attack, so the stored
// threshold has the opposite sign. The user-facing one must mean the same for both.
TEST(ToolIo, AlertThresholdMeansTheSameForEitherLabelOrder) {
    const auto linear = sentinel::LinearModel::load(data_dir() / "linear_tiny.slm");
    const auto tree = sentinel::TreeModel::load(data_dir() / "tree_tiny.stm");
    ASSERT_EQ(linear.positive_label(), "benign");
    ASSERT_EQ(tree.positive_label(), "attack");
    for (const float log_odds : {-1.0f, 0.0f, 1.5f}) {
        expect_alerts_above(linear, log_odds);
        expect_alerts_above(tree, log_odds);
    }
}

TEST(ToolIo, ReportsAlertsForEitherLabelOrder) {
    const auto report = [](const auto& model) {
        std::ostringstream out;
        tools::print_alerts(out, model, 3, 10);  // 3 of 10 rows got the positive label
        return out.str();
    };
    EXPECT_EQ(report(sentinel::LinearModel::load(data_dir() / "linear_tiny.slm")),
              "alerts (attack): 7 of 10 rows, 70%  (threshold: log-odds 0)\n");
    EXPECT_EQ(report(sentinel::TreeModel::load(data_dir() / "tree_tiny.stm")),
              "alerts (attack): 3 of 10 rows, 30%  (threshold: log-odds 1.5)\n");
}
