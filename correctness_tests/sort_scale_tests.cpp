#include <gtest/gtest.h>
#include <cstdint>
#include <cstdlib>
#include "static_test_lib/sort_scale_wrapper.h"

// Scale test of .sort(): billions of 32-bit keys, checked on the fly (sorted
// position p must hold key p >> 1) plus a coverage bitmap. Skips when the GPU
// lacks the memory. One for_each currently holds at most 2^31 logical tasks
// (executor task size), so 2^31 is the largest single sort today; the BIG
// (64-bit-count) kernels are forced at smaller n to test them ahead of that.
//
// ANDES_SORT_SCALE_N overrides the largest size (e.g. 1073741824 for a quicker run).

static uint64_t scale_n() {
    const char* s = std::getenv("ANDES_SORT_SCALE_N");
    return s ? std::strtoull(s, nullptr, 10) : (1ull << 31);
}
// default kernels cache 1.25x their scratch (~8.5 B/key); BIG ones take a private ~8.5 B/key
static uint64_t pool_bytes() { return (uint64_t)(scale_n() * 8.6 * 2.3) + (2ull << 30); }

static void expect_pass(int r, const char* what, uint64_t n) {
    if (r == -2) GTEST_SKIP() << "not enough GPU memory for n=" << n;
    EXPECT_EQ(r, 0) << what << " n=" << n;
}

TEST(SortScale, BigKernels1M)      { expect_pass(test_sort_scale_big((1ull << 20) + 7, pool_bytes()), "BIG kernels", (1ull << 20) + 7); }
TEST(SortScale, BigKernels64M)     { expect_pass(test_sort_scale_big((1ull << 26) + 3, pool_bytes()), "BIG kernels", (1ull << 26) + 3); }
TEST(SortScale, DefaultKernelsMax) { expect_pass(test_sort_scale_default(scale_n(), pool_bytes()), "default kernels", scale_n()); }
TEST(SortScale, BigKernelsMax)     { expect_pass(test_sort_scale_big(scale_n(), pool_bytes()), "BIG kernels", scale_n()); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
