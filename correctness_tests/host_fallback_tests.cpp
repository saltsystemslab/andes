#include <gtest/gtest.h>
#include "static_test_lib/host_fallback_wrapper.h"

class HostFallbackTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// Depth-25 binary division: 67,108,863 total tasks flow through the executor.
// The 1 GB device Gallatin pool exhausts early; remaining task allocations
// fall back to the 20 GB host (pinned) pool. Verifies the result equals
// 2^26 - 1 = 67,108,863.
TEST_F(HostFallbackTest, BinaryDivide) {
    EXPECT_EQ(test_host_fallback_binary_divide(), TEST_SUCCESS);
}
