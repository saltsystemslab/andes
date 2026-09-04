#include <gtest/gtest.h>
#include "static_test_lib/csr_neighbor_wrapper.h"

// Edge-parallel CSR neighbor iteration (for_each_csr_neighbor).
TEST(CsrNeighborTest, Basic)       { EXPECT_EQ(test_csr_neighbor_basic(), 1); }
TEST(CsrNeighborTest, EmptyVertex) { EXPECT_EQ(test_csr_neighbor_empty_vertex(), 1); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
