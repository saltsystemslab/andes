#include <gtest/gtest.h>
#include "static_test_lib/deterministic_reduce_wrapper.h"

// Bitwise-stability checks for deterministic_reduce. Each test runs the
// same flow N=16 times and asserts the result is bitwise-identical across
// all runs. Lives in its own gtest binary (separate from the main
// deterministic_reduce_tests) because Andes's typed kernels currently
// resolve via per-TU anonymous-namespace symbols; linking two test TUs
// against the same `Executor<...>` instantiation produces incorrect
// runtime dispatch for integer reducer tests. One TU per binary side-steps
// that. Investigated 2026-05-16.

TEST(DeterministicReduceStabilityTest, FloatNestedForEach) { EXPECT_EQ(test_det_reduce_stability_float_nested_for_each(), TEST_SUCCESS); }
TEST(DeterministicReduceStabilityTest, FloatSubflow)       { EXPECT_EQ(test_det_reduce_stability_float_subflow(),        TEST_SUCCESS); }
TEST(DeterministicReduceStabilityTest, FloatFilter)        { EXPECT_EQ(test_det_reduce_stability_float_filter(),         TEST_SUCCESS); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
