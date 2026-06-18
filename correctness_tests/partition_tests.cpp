#include <gtest/gtest.h>
#include "static_test_lib/partition_wrapper.h"

class PartitionTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { andes_init(); }
    static void TearDownTestSuite() { andes_close(); }
    void SetUp() override { init_partition_allocator(); }
    void TearDown() override { cleanup_partition_allocator(); }
};

// for_each(10) → indices 0..9 → partition(even):
//   kept     = {0,2,4,6,8}  → size 5, sum 20
//   rejected = {1,3,5,7,9}  → size 5, sum 25
TEST_F(PartitionTest, EvenTen) {
    long long out[4] = {-1, -1, -1, -1};
    ASSERT_TRUE(test_partition_even(10, out));
    EXPECT_EQ(out[0], 5);    // kept size
    EXPECT_EQ(out[1], 5);    // rejected size
    EXPECT_EQ(out[2], 20);   // kept sum (0+2+4+6+8)
    EXPECT_EQ(out[3], 25);   // rejected sum (1+3+5+7+9)
}

// for_each(7) → indices 0..6 → partition(even):
//   kept     = {0,2,4,6}    → size 4, sum 12
//   rejected = {1,3,5}      → size 3, sum 9
TEST_F(PartitionTest, EvenSeven) {
    long long out[4] = {-1, -1, -1, -1};
    ASSERT_TRUE(test_partition_even(7, out));
    EXPECT_EQ(out[0], 4);
    EXPECT_EQ(out[1], 3);
    EXPECT_EQ(out[2], 12);   // 0+2+4+6
    EXPECT_EQ(out[3], 9);    // 1+3+5
}

// partition(even, doubler) over 0..9: values doubled before landing.
//   kept     = {0,4,8,12,16}  → size 5, sum 40
//   rejected = {2,6,10,14,18} → size 5, sum 50
TEST_F(PartitionTest, EvenDoubledTen) {
    long long out[4] = {-1, -1, -1, -1};
    ASSERT_TRUE(test_partition_even_doubled(10, out));
    EXPECT_EQ(out[0], 5);
    EXPECT_EQ(out[1], 5);
    EXPECT_EQ(out[2], 40);   // 2*(0+2+4+6+8)
    EXPECT_EQ(out[3], 50);   // 2*(1+3+5+7+9)
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
