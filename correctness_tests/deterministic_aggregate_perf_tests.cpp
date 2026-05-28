#include <gtest/gtest.h>
#include "static_test_lib/deterministic_aggregate_wrapper.h"
#include "leak_guard.h"

// Performance benchmarks for deterministic_aggregate. Standalone gtest
// binary — see deterministic_reduce_perf_tests.cpp for the multi-TU
// rationale. Each test prints a PERF: line to stderr.

TEST(DeterministicAggregatePerfTest, ForEach1M)             { EXPECT_EQ(test_det_agg_perf_for_each_1m(),  TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, ForEach24M)            { EXPECT_EQ(test_det_agg_perf_for_each_24m(), TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, ForEach24MNonDet)      { EXPECT_EQ(test_det_agg_perf_for_each_24m_nondet(), TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, ForEach24MNested)      { EXPECT_EQ(test_det_agg_perf_for_each_24m_nested(), TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, ForEach24MDetNested)   { EXPECT_EQ(test_det_agg_perf_for_each_24m_det_nested(), TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, ForEach24MVec)         { EXPECT_EQ(test_det_agg_perf_for_each_24m_vec(),       TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, Billion)               { EXPECT_EQ(test_det_agg_perf_billion(),                TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, FlatBillion)           { EXPECT_EQ(test_det_agg_perf_flat_billion(),           TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, TreeD8)                { EXPECT_EQ(test_det_agg_perf_tree_d8(),      TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, LargeRoot)             { EXPECT_EQ(test_det_agg_perf_large_root(),   TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, BisectSmallNDeepD)     { EXPECT_EQ(test_det_agg_perf_bisect_smallN_deepD(),    TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, BisectLargeNShallowD)  { EXPECT_EQ(test_det_agg_perf_bisect_largeN_shallowD(), TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, BisectLargeNMidD)      { EXPECT_EQ(test_det_agg_perf_bisect_largeN_midD(),     TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, BisectLargeND2)        { EXPECT_EQ(test_det_agg_perf_bisect_largeN_d2(),       TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, BisectLargeND10)       { EXPECT_EQ(test_det_agg_perf_bisect_largeN_d10(),      TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, BisectLargeND11)       { EXPECT_EQ(test_det_agg_perf_bisect_largeN_d11(),      TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, BisectN512D12)         { EXPECT_EQ(test_det_agg_perf_bisect_n512_d12(),        TEST_SUCCESS); }
TEST(DeterministicAggregatePerfTest, BisectRepeatLargeRoot) { EXPECT_EQ(test_det_agg_perf_bisect_repeat_largeroot(),TEST_SUCCESS); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    andes::install_leak_guard_listener();
    return RUN_ALL_TESTS();
}
