#include <gtest/gtest.h>
#include "static_test_lib/sort_histogram_wrapper.h"

// CUB-backed sort primitives over device_buffer<T>.
TEST(SortTest, Ascending)  { EXPECT_EQ(test_sort_ascending(), 1); }
TEST(SortTest, Descending) { EXPECT_EQ(test_sort_descending(), 1); }
TEST(SortTest, InPlace)    { EXPECT_EQ(test_sort_inplace(), 1); }
TEST(SortTest, Pairs)      { EXPECT_EQ(test_sort_pairs(), 1); }
TEST(SortTest, Large)      { EXPECT_EQ(test_sort_large(), 1); }

// CUB-backed histogram primitives.
TEST(HistogramTest, EvenFloat) { EXPECT_EQ(test_histogram_even_float(), 1); }
TEST(HistogramTest, RangeInt)  { EXPECT_EQ(test_histogram_range_int(), 1); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
