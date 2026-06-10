#include <gtest/gtest.h>
#include "static_test_lib/load_wrapper.h"

class LoadTests : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(LoadTests, NativeBuffer) {
    int result = 0;
    test_load_native_buffer(&result);
    EXPECT_EQ(result, 1) << "Native .load() buffer copy/consume failed";
}

TEST_F(LoadTests, NativeInChain) {
    int result = 0;
    test_load_native_in_chain(&result);
    EXPECT_EQ(result, 1) << "Native .load() as a non-first op failed";
}

TEST_F(LoadTests, ObjectScalar) {
    int result = 0;
    test_load_object_scalar(&result);
    EXPECT_EQ(result, 1) << "load_object scalar + cross-flow future failed";
}

TEST_F(LoadTests, BufferCopiesCorrectly) {
    int result = 0;
    test_load_buffer_copies_correctly(&result);
    EXPECT_EQ(result, 1) << "load_buffer device buffer did not match source";
}

TEST_F(LoadTests, BufferFeedsDependent) {
    int result = 0;
    test_load_buffer_feeds_dependent(&result);
    EXPECT_EQ(result, 1) << "load_buffer future feeding a dependent reduce failed";
}

TEST_F(LoadTests, BlockInlineFirstGroup) {
    int result = 0;
    test_load_block_inline_first_group(&result);
    EXPECT_EQ(result, 1) << "block>1 inline first-group execution failed";
}

TEST_F(LoadTests, StructNative) {
    int result = 0;
    test_load_struct_native(&result);
    EXPECT_EQ(result, 1) << "Native .load() of a POD struct array failed";
}

TEST_F(LoadTests, ObjectStruct) {
    int result = 0;
    test_load_object_struct(&result);
    EXPECT_EQ(result, 1) << "load_object of a struct + cross-flow future failed";
}

TEST_F(LoadTests, BufferStruct) {
    int result = 0;
    test_load_buffer_struct(&result);
    EXPECT_EQ(result, 1) << "load_buffer of a struct array did not match source";
}

TEST_F(LoadTests, BufferDouble) {
    int result = 0;
    test_load_buffer_double(&result);
    EXPECT_EQ(result, 1) << "load_buffer of double did not match source";
}

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
