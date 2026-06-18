#include <gtest/gtest.h>
#include "static_test_lib/pack_wrapper.h"

class PackTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() { andes_init(); }
    static void TearDownTestSuite() { andes_close(); }
    void SetUp() override { init_pack_allocator(); }
    void TearDown() override { cleanup_pack_allocator(); }
};

// for_each(10) → indices 0..9 → pack(even) → 5 survivors (0,2,4,6,8).
TEST_F(PackTest, EvenCountTen) {
    EXPECT_EQ(test_pack_even(10), 5);
}

// for_each(7) → indices 0..6 → pack(even) → 4 survivors (0,2,4,6).
TEST_F(PackTest, EvenCountSeven) {
    EXPECT_EQ(test_pack_even(7), 4);
}

// pack(even, doubler) over 0..9 → kept {0,2,4,6,8}, doubled → {0,4,8,12,16},
// sum = 40.
TEST_F(PackTest, ProjSumTen) {
    EXPECT_EQ(test_pack_proj_sum(10), 40);
}

// Single element → index 0 is even → 1 survivor.
TEST_F(PackTest, EvenCountSingle) {
    EXPECT_EQ(test_pack_even(1), 1);
}

// Large N: many blocks / rounds. Evens in 0..1999 = 1000 survivors.
TEST_F(PackTest, EvenCountLarge) {
    EXPECT_EQ(test_pack_even(2000), 1000);
}

// pack(even, doubler) over 0..1999: kept evens 0..1998 (sum 999000), doubled
// → sum 1998000.
TEST_F(PackTest, ProjSumLarge) {
    EXPECT_EQ(test_pack_proj_sum(2000), 1998000);
}

// Empty-collection edge: always-false predicate → no survivors. Must not
// crash/hang and must report 0.
TEST_F(PackTest, NoneSurvive) {
    EXPECT_EQ(test_pack_none(2000), 0);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
