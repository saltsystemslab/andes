#include <gtest/gtest.h>
#include "static_test_lib/deterministic_aggregate_wrapper.h"

// Performance benchmarks for deterministic_aggregate. Standalone gtest
// binary — see deterministic_reduce_perf_tests.cpp for the multi-TU
// rationale. Each test prints a PERF: line to stderr.

TEST(DeterministicAggregatePerfTest, ForEach1M)  { EXPECT_EQ(test_det_agg_perf_for_each_1m(),  TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, TreeD8)     { EXPECT_EQ(test_det_agg_perf_tree_d8(),      TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, LargeRoot)  { EXPECT_EQ(test_det_agg_perf_large_root(),   TEST_SUCCESS); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
