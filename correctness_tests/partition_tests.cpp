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

// Single element → index 0 is even, so the rejected side is EMPTY. Exercises
// the partition finalize path with one empty output vector.
TEST_F(PartitionTest, SingleEmptyRejected) {
    long long out[4] = {-1, -1, -1, -1};
    ASSERT_TRUE(test_partition_even(1, out));
    EXPECT_EQ(out[0], 1);    // kept = {0}
    EXPECT_EQ(out[1], 0);    // rejected = {} (empty)
    EXPECT_EQ(out[2], 0);    // kept sum
    EXPECT_EQ(out[3], 0);    // rejected sum
}

// Large N: many blocks / rounds; both sides large. evens 0..1998 (1000 vals,
// sum 999000), odds 1..1999 (1000 vals, sum 1000^2 = 1000000).
TEST_F(PartitionTest, EvenLarge) {
    long long out[4] = {-1, -1, -1, -1};
    ASSERT_TRUE(test_partition_even(2000, out));
    EXPECT_EQ(out[0], 1000);
    EXPECT_EQ(out[1], 1000);
    EXPECT_EQ(out[2], 999000);
    EXPECT_EQ(out[3], 1000000);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
