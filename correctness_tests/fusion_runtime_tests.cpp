// SPDX-License-Identifier: BSD-3-Clause
#include <gtest/gtest.h>
#include "static_test_lib/fusion_runtime_wrapper.h"

// Automatic fusion must be answer-preserving. A long adjacent
// transform/filter/transform/transform chain (which fuses into one kernel) and
// the same chain split by a non-fusable barrier must produce the identical,
// closed-form result.

TEST(FusionRuntimeTest, FusedChainClosedForm) {
    EXPECT_EQ(test_fusion_fused_chain(), TEST_SUCCESS);
}

TEST(FusionRuntimeTest, FusionBrokenEquivalence) {
    EXPECT_EQ(test_fusion_broken_equivalence(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
