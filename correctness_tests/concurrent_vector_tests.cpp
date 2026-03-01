#include <gtest/gtest.h>
#include "static_test_lib/concurrent_vector_wrapper.h"

class ConcurrentVectorTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(ConcurrentVectorTest, SingleThread) {
    EXPECT_EQ(test_concurrent_vector_single_thread(), TEST_SUCCESS);
}

TEST_F(ConcurrentVectorTest, MultiThread) {
    EXPECT_EQ(test_concurrent_vector_multi_thread(), TEST_SUCCESS);
}

TEST_F(ConcurrentVectorTest, Growth) {
    EXPECT_EQ(test_concurrent_vector_growth(), TEST_SUCCESS);
}

TEST_F(ConcurrentVectorTest, LargeScale) {
    EXPECT_EQ(test_concurrent_vector_large_scale(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
