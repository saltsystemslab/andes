#include <gtest/gtest.h>
#include "static_test_lib/frontier_overflow_wrapper.h"

// Built with ANDES_FRONTIER_GROW_WARN=0: no "frontier outgrew its capacity" warning.
TEST(FrontierWarnOff, NoWarning) { EXPECT_EQ(test_frontier_grow_warning_off(), FO_SUCCESS); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
