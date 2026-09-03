#include <gtest/gtest.h>
#include "static_test_lib/scan_wrapper.h"

// CUB-backed prefix-scan primitives over device_buffer<T>.
TEST(ScanTest, InclusiveBasic) { EXPECT_EQ(test_scan_inclusive_basic(), 1); }
TEST(ScanTest, ExclusiveBasic) { EXPECT_EQ(test_scan_exclusive_basic(), 1); }
TEST(ScanTest, InPlace)        { EXPECT_EQ(test_scan_inplace(), 1); }
TEST(ScanTest, CustomMax)      { EXPECT_EQ(test_scan_custom_max(), 1); }
TEST(ScanTest, Large)          { EXPECT_EQ(test_scan_large(), 1); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
