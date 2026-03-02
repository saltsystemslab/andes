#include <gtest/gtest.h>
#include "static_test_lib/while_loop_wrapper.h"

class WhileLoopTest : public ::testing::Test {
protected:
    void SetUp() override {
        ensure_allocator_while_loop();
    }
};

TEST_F(WhileLoopTest, BasicCountdown) {
    EXPECT_EQ(test_while_loop_basic(), 1);
}

TEST_F(WhileLoopTest, MultiArgLoop) {
    EXPECT_EQ(test_while_loop_multi_arg(), 1);
}

TEST_F(WhileLoopTest, NeverExecutes) {
    EXPECT_EQ(test_while_loop_never_executes(), 1);
}

TEST_F(WhileLoopTest, SingleIteration) {
    EXPECT_EQ(test_while_loop_single_iteration(), 1);
}

TEST_F(WhileLoopTest, NestedLoop) {
    EXPECT_EQ(test_while_loop_nested(), 1);
}

TEST_F(WhileLoopTest, WithSubflow) {
    EXPECT_EQ(test_while_loop_with_subflow(), 1);
}

TEST_F(WhileLoopTest, TransformBefore) {
    EXPECT_EQ(test_while_loop_transform_before(), 1);
}
