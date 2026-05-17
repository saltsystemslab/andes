#include <gtest/gtest.h>
#include "static_test_lib/deterministic_aggregate_wrapper.h"

TEST(DeterministicAggregateTest, ForEachDoubled)         { EXPECT_EQ(test_det_agg_for_each_doubled(),         TEST_SUCCESS); }
TEST(DeterministicAggregateTest, FloatBitwiseStable)     { EXPECT_EQ(test_det_agg_float_bitwise_stable(),     TEST_SUCCESS); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
