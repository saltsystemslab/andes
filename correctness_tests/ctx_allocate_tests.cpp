#include <gtest/gtest.h>
#include "static_test_lib/ctx_allocate_wrapper.h"

class CtxAllocateTest : public ::testing::Test {};

TEST_F(CtxAllocateTest, Basic) {
    EXPECT_EQ(test_ctx_allocate_basic(), TEST_SUCCESS);
}

TEST_F(CtxAllocateTest, Multiple) {
    EXPECT_EQ(test_ctx_allocate_multiple(), TEST_SUCCESS);
}
