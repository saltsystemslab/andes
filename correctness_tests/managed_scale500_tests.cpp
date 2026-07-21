#include <gtest/gtest.h>
#include "static_test_lib/managed_scale500_wrapper.h"

// Manual host-scale-out stress test (recursive fork to ~500 GB of live tasks,
// spilling to host RAM via UVM). Deliberately NOT part of all_tests / the
// run_tests.sh suite — it needs a large-RAM host and minutes to run. Build and
// invoke directly:  cmake --build . --target managed_scale500_tests
TEST(ManagedScale500Test, RecurseTo500GB) {
    int r = test_recurse_scale();
    if (r == TEST_SKIP) {
        GTEST_SKIP() << "host RAM too small for the scale-out demonstration";
    }
    EXPECT_EQ(r, TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
