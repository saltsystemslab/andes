#include <gtest/gtest.h>
#include "static_test_lib/segmented_reduce_wrapper.h"

// CUB-backed per-segment reduction primitives over device_buffer<T>.
TEST(SegmentedReduceTest, Sum)           { EXPECT_EQ(test_segmented_sum(), 1); }
TEST(SegmentedReduceTest, Min)           { EXPECT_EQ(test_segmented_min(), 1); }
TEST(SegmentedReduceTest, Max)           { EXPECT_EQ(test_segmented_max(), 1); }
TEST(SegmentedReduceTest, CustomProduct) { EXPECT_EQ(test_segmented_custom_product(), 1); }
TEST(SegmentedReduceTest, EmptySegment)  { EXPECT_EQ(test_segmented_empty_segment(), 1); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
