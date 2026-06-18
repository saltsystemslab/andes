#include <gtest/gtest.h>
#include "static_test_lib/flatten_wrapper.h"

class FlattenTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { andes_init(); }
    static void TearDownTestSuite() { andes_close(); }
    void SetUp() override { init_flatten_allocator(); }
    void TearDown() override { cleanup_flatten_allocator(); }
};

// element i contributes (i%4) ones. Over i=0..9: {0,1,2,3,0,1,2,3,0,1} → 13.
TEST_F(FlattenTest, VarTen) {
    long long size = -1, sum = -1;
    ASSERT_TRUE(test_flatten_ones(10, &size, &sum));
    EXPECT_EQ(size, 13);
    EXPECT_EQ(sum, 13);
}

// Over i=0..6: {0,1,2,3,0,1,2} → 9.
TEST_F(FlattenTest, VarSeven) {
    long long size = -1, sum = -1;
    ASSERT_TRUE(test_flatten_ones(7, &size, &sum));
    EXPECT_EQ(size, 9);
    EXPECT_EQ(sum, 9);
}

// N=1 → only element 0, which contributes an EMPTY LocalVector → flattened is
// empty. Exercises the all-empty-contribution path (must not crash/hang).
TEST_F(FlattenTest, SingleEmpty) {
    long long size = -1, sum = -1;
    ASSERT_TRUE(test_flatten_ones(1, &size, &sum));
    EXPECT_EQ(size, 0);
    EXPECT_EQ(sum, 0);
}

// Large N (multiple of 4): many blocks / rounds; 500 full {0,1,2,3} cycles ×6
// = 3000 concatenated elements.
TEST_F(FlattenTest, VarLarge) {
    long long size = -1, sum = -1;
    ASSERT_TRUE(test_flatten_ones(2000, &size, &sum));
    EXPECT_EQ(size, 3000);
    EXPECT_EQ(sum, 3000);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
