#include <gtest/gtest.h>
#include "static_test_lib/close_wrapper.h"
#include "static_test_lib/close_join_wrapper.h"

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

TEST_F(CloseTests, JoinForEach) { EXPECT_EQ(test_close_join_for_each(), CJ_SUCCESS); }
TEST_F(CloseTests, JoinFrontier) { EXPECT_EQ(test_close_join_frontier(), CJ_SUCCESS); }
TEST_F(CloseTests, JoinRecurse) { EXPECT_EQ(test_close_join_recurse(), CJ_SUCCESS); }
TEST_F(CloseTests, JoinWave) { EXPECT_EQ(test_close_join_wave(), CJ_SUCCESS); }
TEST_F(CloseTests, JoinChain) { EXPECT_EQ(test_close_join_chain(), CJ_SUCCESS); }
TEST_F(CloseTests, JoinMixed) { EXPECT_EQ(test_close_join_mixed(), CJ_SUCCESS); }

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
