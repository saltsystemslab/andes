#include <gtest/gtest.h>
#include "static_test_lib/managed_scaleout_wrapper.h"

// Host-scale-out via managed (UVM) memory. See managed_scaleout_wrapper.h.
TEST(ManagedScaleOutTest, Smoke) {
    EXPECT_EQ(test_managed_smoke(), TEST_SUCCESS);
}

TEST(ManagedScaleOutTest, Oversubscribe) {
    int r = test_managed_oversubscribe();
    if (r == TEST_SKIP) {
        GTEST_SKIP() << "device free memory too small to force VRAM oversubscription";
    }
    EXPECT_EQ(r, TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
