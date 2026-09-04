#include <gtest/gtest.h>
#include "static_test_lib/top_k_wrapper.h"

// Whole-array top-K / bottom-K over device_buffer<T>.
TEST(TopKTest, TopK)    { EXPECT_EQ(test_top_k(), 1); }
TEST(TopKTest, BottomK) { EXPECT_EQ(test_bottom_k(), 1); }
TEST(TopKTest, Pairs)   { EXPECT_EQ(test_top_k_pairs(), 1); }
TEST(TopKTest, Clamp)   { EXPECT_EQ(test_top_k_clamp(), 1); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
