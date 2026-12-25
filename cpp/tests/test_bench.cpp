#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "sentinel/bench.hpp"

TEST(Bench, SummarizeKnownSample) {
    // Unsorted on purpose; summarize sorts internally. sorted = {1,2,3,4,5}.
    const std::array<double, 5> d{5.0, 3.0, 1.0, 4.0, 2.0};
    const auto s = sentinel::bench::summarize(d);
    EXPECT_EQ(s.samples, 5u);
    EXPECT_DOUBLE_EQ(s.min, 1.0);
    EXPECT_DOUBLE_EQ(s.max, 5.0);
    EXPECT_DOUBLE_EQ(s.mean, 3.0);
    // nearest-rank: p50 -> ceil(2.5)=3 -> sorted[2]=3; p90 -> ceil(4.5)=5 -> sorted[4]=5.
    EXPECT_DOUBLE_EQ(s.median, 3.0);
    EXPECT_DOUBLE_EQ(s.p90, 5.0);
    EXPECT_DOUBLE_EQ(s.p99, 5.0);
}

TEST(Bench, SingleSample) {
    const std::array<double, 1> d{7.0};
    const auto s = sentinel::bench::summarize(d);
    EXPECT_EQ(s.samples, 1u);
    EXPECT_DOUBLE_EQ(s.min, 7.0);
    EXPECT_DOUBLE_EQ(s.max, 7.0);
    EXPECT_DOUBLE_EQ(s.median, 7.0);
    EXPECT_DOUBLE_EQ(s.p99, 7.0);
}

TEST(Bench, EmptyThrows) {
    const std::vector<double> empty;
    EXPECT_THROW((void)sentinel::bench::summarize(empty), std::invalid_argument);
}

TEST(Bench, RunCountsTimedIterationsOnly) {
    int calls = 0;
    const auto s = sentinel::bench::run([&] { ++calls; }, {.warmup = 3, .iterations = 10});
    EXPECT_EQ(calls, 13);        // warmup + iterations ran
    EXPECT_EQ(s.samples, 10u);   // only timed iterations are summarised
}
