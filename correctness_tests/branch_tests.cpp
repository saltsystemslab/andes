#include <gtest/gtest.h>
#include "static_test_lib/branch_wrapper.h"

class BranchTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { andes_init(); }
    static void TearDownTestSuite() { andes_close(); }
    void SetUp() override { init_branch_allocator(); }
    void TearDown() override { cleanup_branch_allocator(); }
};

// Even input takes arm 0 (×10).
TEST_F(BranchTest, TwoArmsEvenTakesArm0) {
    EXPECT_EQ(test_branch_two_arms_even(6), 60);
}

// Odd input takes arm 1 (+100).
TEST_F(BranchTest, TwoArmsOddTakesArm1) {
    EXPECT_EQ(test_branch_two_arms_odd(7), 107);
}

// Negative → arm 0 (negate).
TEST_F(BranchTest, ThreeArmsNegative) {
    EXPECT_EQ(test_branch_three_arms(-9), 9);
}

// Zero → arm 1 (const 42).
TEST_F(BranchTest, ThreeArmsZero) {
    EXPECT_EQ(test_branch_three_arms(0), 42);
}

// Positive → arm 2 (×2).
TEST_F(BranchTest, ThreeArmsPositive) {
    EXPECT_EQ(test_branch_three_arms(8), 16);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
