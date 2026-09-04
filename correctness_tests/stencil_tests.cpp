#include <gtest/gtest.h>
#include "static_test_lib/stencil_wrapper.h"

// Anti-diagonal wavefront traversal (for_each_antidiagonal).
TEST(StencilTest, PascalSquare) { EXPECT_EQ(test_stencil_pascal_square(), 1); }
TEST(StencilTest, PascalRect)   { EXPECT_EQ(test_stencil_pascal_rect(), 1); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
