#include <gtest/gtest.h>
#include "static_test_lib/close_wrapper.h"

class CloseTests : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(CloseTests, MultipleLoops) {
    int result = 0;
    test_close_multiple_loops(&result);
    EXPECT_EQ(result, 1) << "Close with multiple for_each loops failed";
}

TEST_F(CloseTests, WithSubflow) {
    int result = 0;
    test_close_with_subflow(&result);
    EXPECT_EQ(result, 1) << "Close with subflow failed";
}

TEST_F(CloseTests, WithWhileLoop) {
    int result = 0;
    test_close_with_while_loop(&result);
    EXPECT_EQ(result, 1) << "Close with while loop failed";
}

TEST_F(CloseTests, BillionTasks) {
    int result = 0;
    test_close_billion_tasks(&result);
    EXPECT_EQ(result, 1) << "Close with billion tasks failed";
}

TEST_F(CloseTests, WithFilter50Percent) {
    int result = 0;
    test_close_with_filter_50_percent(&result);
    EXPECT_EQ(result, 1) << "Close with 50% filter failed";
}

TEST_F(CloseTests, WithSingleThreadFilter) {
    int result = 0;
    test_close_with_single_thread_filter(&result);
    EXPECT_EQ(result, 1) << "Close with single thread filter failed";
}

TEST_F(CloseTests, WithBlockSize32) {
    int result = 0;
    test_close_with_block_size_32(&result);
    EXPECT_EQ(result, 1) << "Close with BlockSize=32 failed";
}

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
