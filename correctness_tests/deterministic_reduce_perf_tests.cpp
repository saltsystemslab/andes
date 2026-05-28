#include <gtest/gtest.h>
#include "static_test_lib/deterministic_reduce_wrapper.h"

// Performance benchmarks for deterministic_reduce vs plain reduce.
// Standalone gtest binary — see deterministic_reduce_stability_tests.cpp
// for the multi-TU rationale. Each test prints a PERF: line to stderr.

TEST(DeterministicReducePerfTest, ForEach1M) { EXPECT_EQ(test_det_reduce_perf_for_each_1m(), TEST_SUCCESS); }
TEST(DeterministicReducePerfTest, TreeD18)   { EXPECT_EQ(test_det_reduce_perf_tree_d18(),   TEST_SUCCESS); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
