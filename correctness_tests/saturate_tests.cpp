#include <gtest/gtest.h>
#include "static_test_lib/saturate_wrapper.h"

// The recurse->reduce coarsening lever (.saturate<W>()) must be answer-preserving:
// coarsening changes HOW the tree is traversed (fold inline past width W vs.
// spawn), never WHAT it sums to. Baseline and every width must agree on 2^D.

TEST(SaturateTest, Baseline) {
    EXPECT_EQ(test_saturate_baseline(), TEST_SUCCESS);
}

TEST(SaturateTest, Width8) {
    EXPECT_EQ(test_saturate_w8(), TEST_SUCCESS);
}

TEST(SaturateTest, Width64) {
    EXPECT_EQ(test_saturate_w64(), TEST_SUCCESS);
}

TEST(SaturateTest, Width512) {
    EXPECT_EQ(test_saturate_w512(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
