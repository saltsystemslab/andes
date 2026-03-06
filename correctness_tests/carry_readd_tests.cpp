#include <gtest/gtest.h>
#include "carry_readd_wrapper.h"

TEST(CarryReaddTest, BasicCarryReadd) {
    EXPECT_EQ(test_carry_readd_basic(), 1);
}

TEST(CarryReaddTest, CarryReaddWithForEach) {
    EXPECT_EQ(test_carry_readd_with_for_each(), 1);
}

TEST(CarryReaddTest, CarryReaddWithReduce) {
    EXPECT_EQ(test_carry_readd_with_reduce(), 1);
}

TEST(CarryReaddTest, MultipleCarryReadd) {
    EXPECT_EQ(test_multiple_carry_readd(), 1);
}

TEST(CarryReaddTest, ComplexCarryForEachReduceReaddCarryForEachCloseReadd) {
    EXPECT_EQ(test_carry_for_each_reduce_readd_carry_for_each_close_readd(), 1);
}
