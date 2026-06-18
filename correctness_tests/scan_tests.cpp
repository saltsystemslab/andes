#include <gtest/gtest.h>
#include "static_test_lib/scan_wrapper.h"

class ScanTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { andes_init(); }
    static void TearDownTestSuite() { andes_close(); }
    void SetUp() override { init_scan_allocator(); }
    void TearDown() override { cleanup_scan_allocator(); }
};

// Inclusive scan of N ones → prefixes {1,2,…,N}: size N, sum N*(N+1)/2.
TEST_F(ScanTest, InclusiveOnesTen) {
    long long size = -1, sum = -1;
    ASSERT_TRUE(test_scan_inclusive_ones(10, &size, &sum));
    EXPECT_EQ(size, 10);
    EXPECT_EQ(sum, 55);   // 10*11/2
}

TEST_F(ScanTest, InclusiveOnesSeven) {
    long long size = -1, sum = -1;
    ASSERT_TRUE(test_scan_inclusive_ones(7, &size, &sum));
    EXPECT_EQ(size, 7);
    EXPECT_EQ(sum, 28);   // 7*8/2
}

// Exclusive scan of N ones → prefixes {0,1,…,N-1}: size N, sum N*(N-1)/2.
TEST_F(ScanTest, ExclusiveOnesTen) {
    long long size = -1, sum = -1;
    ASSERT_TRUE(test_scan_exclusive_ones(10, &size, &sum));
    EXPECT_EQ(size, 10);
    EXPECT_EQ(sum, 45);   // 10*9/2
}

TEST_F(ScanTest, ExclusiveOnesSeven) {
    long long size = -1, sum = -1;
    ASSERT_TRUE(test_scan_exclusive_ones(7, &size, &sum));
    EXPECT_EQ(size, 7);
    EXPECT_EQ(sum, 21);   // 7*6/2
}

// Single element — boundary for both scan flavors.
TEST_F(ScanTest, InclusiveSingle) {
    long long size = -1, sum = -1;
    ASSERT_TRUE(test_scan_inclusive_ones(1, &size, &sum));
    EXPECT_EQ(size, 1);
    EXPECT_EQ(sum, 1);    // {1}
}

TEST_F(ScanTest, ExclusiveSingle) {
    long long size = -1, sum = -1;
    ASSERT_TRUE(test_scan_exclusive_ones(1, &size, &sum));
    EXPECT_EQ(size, 1);
    EXPECT_EQ(sum, 0);    // {0}: first exclusive prefix is the identity
}

// Large N: spans many blocks / executor rounds and stresses the collection
// barrier + serial prefix pass at scale.
TEST_F(ScanTest, InclusiveLarge) {
    long long size = -1, sum = -1;
    ASSERT_TRUE(test_scan_inclusive_ones(2000, &size, &sum));
    EXPECT_EQ(size, 2000);
    EXPECT_EQ(sum, 2001000);   // 2000*2001/2
}

TEST_F(ScanTest, ExclusiveLarge) {
    long long size = -1, sum = -1;
    ASSERT_TRUE(test_scan_exclusive_ones(2000, &size, &sum));
    EXPECT_EQ(size, 2000);
    EXPECT_EQ(sum, 1999000);   // 2000*1999/2
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
