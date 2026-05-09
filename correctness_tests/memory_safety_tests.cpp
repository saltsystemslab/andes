#include <gtest/gtest.h>
#include "static_test_lib/memory_safety_wrapper.h"

#include <cstdint>
#include <cstdio>

class MemorySafetyTest : public ::testing::Test {
protected:
    static void SetUpTestSuite() {
        ASSERT_EQ(memsafe_init(), TEST_SUCCESS);
        std::fprintf(stderr,
                     "[memsafe] poison=%d track=%d\n",
                     memsafe_poison_enabled(),
                     memsafe_track_enabled());
    }

    static void TearDownTestSuite() {
        memsafe_close();
    }
};

TEST_F(MemorySafetyTest, PoisonHappyPath) {
    EXPECT_EQ(memsafe_test_poison_happy_path(), TEST_SUCCESS);
}

TEST_F(MemorySafetyTest, UseAfterFreePattern) {
    if (!memsafe_poison_enabled()) {
        GTEST_SKIP() << "ANDES_POISON not defined";
    }
    EXPECT_EQ(memsafe_test_use_after_free_pattern(), TEST_SUCCESS);
}

TEST_F(MemorySafetyTest, LeakTrackerCountsLeaks) {
    if (!memsafe_track_enabled()) {
        GTEST_SKIP() << "ANDES_TRACK_ALLOCS not defined";
    }
    constexpr uint64_t N = 16;
    constexpr uint64_t KEEP = 10;  // free 10, leak 6
    uint64_t leaks = 0;
    EXPECT_EQ(memsafe_test_leak_count(N, KEEP, &leaks), TEST_SUCCESS);
    EXPECT_EQ(leaks, N - KEEP);
}

TEST_F(MemorySafetyTest, LeakTrackerSeesNoFalsePositives) {
    if (!memsafe_track_enabled()) {
        GTEST_SKIP() << "ANDES_TRACK_ALLOCS not defined";
    }
    constexpr uint64_t N = 32;
    uint64_t leaks = 0;
    EXPECT_EQ(memsafe_test_leak_count(N, /*keep_first=*/N, &leaks), TEST_SUCCESS);
    EXPECT_EQ(leaks, 0u);
}

TEST_F(MemorySafetyTest, SnapshotDiffCountsOnlyNewAllocations) {
    if (!memsafe_track_enabled()) {
        GTEST_SKIP() << "ANDES_TRACK_ALLOCS not defined";
    }
    // 4 background allocations are made BEFORE the snapshot — the diff
    // must NOT count them. Then 8 are made after, with 3 freed → expect 5.
    constexpr uint64_t N = 8;
    constexpr uint64_t KEEP = 3;
    uint64_t diff_count = 0;
    EXPECT_EQ(memsafe_test_snapshot_diff(N, KEEP, &diff_count), TEST_SUCCESS);
    EXPECT_EQ(diff_count, N - KEEP);
}

TEST_F(MemorySafetyTest, SnapshotDiffSeesZeroIfFullyClean) {
    if (!memsafe_track_enabled()) {
        GTEST_SKIP() << "ANDES_TRACK_ALLOCS not defined";
    }
    constexpr uint64_t N = 16;
    uint64_t diff_count = 0;
    EXPECT_EQ(memsafe_test_snapshot_diff(N, /*keep=*/N, &diff_count), TEST_SUCCESS);
    EXPECT_EQ(diff_count, 0u);
}
