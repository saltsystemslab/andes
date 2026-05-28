#include <gtest/gtest.h>
#include "static_test_lib/with_timer_wrapper.h"

class WithTimerTest : public ::testing::Test {};

TEST_F(WithTimerTest, Basic) {
    EXPECT_EQ(test_with_timer_basic(), TEST_SUCCESS);
}

TEST_F(WithTimerTest, NamedPrints) {
    EXPECT_EQ(test_with_timer_named_prints(), TEST_SUCCESS);
}
