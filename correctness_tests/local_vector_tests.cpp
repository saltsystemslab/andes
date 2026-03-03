#include <gtest/gtest.h>
#include "static_test_lib/local_vector_wrapper.h"

class LocalVectorTests : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(LocalVectorTests, BasicIntElements) {
    int result = 0;
    size_t result_size = 0;
    test_local_vector_basic(&result, &result_size);
    EXPECT_EQ(result, 1) << "LocalVector with int elements failed";
    EXPECT_EQ(result_size, 45) << "Expected 45 elements, got " << result_size;
}

TEST_F(LocalVectorTests, TupleElements) {
    int result = 0;
    size_t result_size = 0;
    test_local_vector_tuple_elements(&result, &result_size);
    EXPECT_EQ(result, 1) << "LocalVector with CudaTuple<int,int> elements failed";
    EXPECT_EQ(result_size, 45) << "Expected 45 pairs, got " << result_size;
}

TEST_F(LocalVectorTests, MultiBlockElements) {
    int result = 0;
    size_t result_size = 0;
    test_local_vector_block_size(&result, &result_size);
    EXPECT_EQ(result, 1) << "LocalVector with CudaTuple<int,int> elements failed";
    EXPECT_EQ(result_size, 45) << "Expected 45 pairs, got " << result_size;
}

TEST_F(LocalVectorTests, TestLocalVector) {
    int result = 0;
    size_t result_size = 0;
    test_local_vector_one_thread(&result, &result_size);
    EXPECT_EQ(result, 1) << "LocalVector with CudaTuple<int,int> elements failed";
    EXPECT_EQ(result_size, 45) << "Expected 45 pairs, got " << result_size;
}

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
