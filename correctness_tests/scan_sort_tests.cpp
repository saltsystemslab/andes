#include <gtest/gtest.h>
#include <cstdint>
#include "static_test_lib/scan_sort_wrapper.h"

// Correctness of the .scan(reducer) and .sort() operators against a host
// reference (serial exclusive scan / std::sort). Each wrapper returns the
// number of mismatching output elements (0 = PASS, -1 = CUDA/setup error).

// ============================================================================
// .scan()
// ============================================================================

class ScanTests : public ::testing::TestWithParam<uint64_t> {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_P(ScanTests, SumU32) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_scan_sum_u32(n), 0) << "exclusive sum<u32> scan mismatch at n=" << n;
}

TEST_P(ScanTests, FilteredSumU32) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_scan_filtered_sum_u32(n), 0)
        << "filter(odd) -> sum<u32> scan: kept elements must get the sum of kept "
           "predecessors and filtered elements must stay untouched (n=" << n << ")";
}

TEST_P(ScanTests, MaxU32) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_scan_max_u32(n), 0) << "exclusive max<u32> scan mismatch at n=" << n;
}

TEST_P(ScanTests, SumU64) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_scan_sum_u64(n), 0) << "exclusive sum<u64> scan mismatch at n=" << n;
}

TEST_P(ScanTests, AfterGroupU32) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_scan_after_group_u32(n), 0)
        << "scan in a group that follows another group of the same flow (n=" << n << ")";
}

// Tile-boundary sizes (256 / 4096) plus a large multi-tile look-back case.
INSTANTIATE_TEST_SUITE_P(Sizes, ScanTests,
    ::testing::Values(1ull, 7ull, 255ull, 256ull, 4095ull, 4096ull, 4097ull,
                                100000ull, (1ull << 20) + 3ull));

// ============================================================================
// .sort()
// ============================================================================

class SortTests : public ::testing::TestWithParam<uint64_t> {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_P(SortTests, U32) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_sort_u32(n), 0) << "unsigned sort mismatch vs std::sort at n=" << n;
}

TEST_P(SortTests, AfterGroupU32) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_sort_after_group_u32(n), 0)
        << "sort in a group that follows another group of the same flow (n=" << n << ")";
}

TEST_P(SortTests, U32LowEntropy) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_sort_u32_low_entropy(n), 0) << "unsigned (key & 7) sort mismatch at n=" << n;
}

TEST_P(SortTests, I32) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_sort_i32(n), 0) << "int sort (negatives) mismatch vs std::sort at n=" << n;
}

TEST_P(SortTests, F32) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_sort_f32(n), 0) << "float sort mismatch (bitwise) vs std::sort at n=" << n;
}

TEST_P(SortTests, FilteredU32) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_sort_filtered_u32(n), 0)
        << "filter(odd) -> sort: out[0, n_odd) must be the sorted odd keys and the "
           "rest untouched (n=" << n << ")";
}

TEST_P(SortTests, U64) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_sort_u64(n), 0) << "uint64 sort mismatch vs std::sort at n=" << n;
}

TEST_P(SortTests, I64) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_sort_i64(n), 0) << "int64 sort (negatives) mismatch vs std::sort at n=" << n;
}

TEST_P(SortTests, F64) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_sort_f64(n), 0) << "double sort mismatch (bitwise) vs std::sort at n=" << n;
}

TEST_P(SortTests, FilteredU64) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_sort_filtered_u64(n), 0) << "filter(odd) -> uint64 sort mismatch at n=" << n;
}

TEST_P(SortTests, KeyValueU64Stable) {
    const uint64_t n = GetParam();
    EXPECT_EQ(test_sort_kv_u64(n), 0)
        << "(uint64 key, uint32 index) sort must match std::stable_sort (keys and values) at n=" << n;
}

// 5120 is the single-kernel / multi-pass boundary.
INSTANTIATE_TEST_SUITE_P(Sizes, SortTests,
    ::testing::Values(1ull, 2ull, 255ull, 5120ull, 5121ull, 20000ull,
                                (1ull << 20) + 7ull));

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}

// ============================================================================
// .reduce_by_key()
// ============================================================================

class ReduceByKeyTests : public ::testing::TestWithParam<uint64_t> {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_P(ReduceByKeyTests, SumFewKeys) {
    EXPECT_EQ(test_rbk_sum_few_keys(GetParam()), 0) << "n=" << GetParam();
}
TEST_P(ReduceByKeyTests, SumManyKeys) {
    EXPECT_EQ(test_rbk_sum_many_keys(GetParam()), 0) << "n=" << GetParam();
}
TEST_P(ReduceByKeyTests, SumSentinelKey) {
    EXPECT_EQ(test_rbk_sum_sentinel_key(GetParam()), 0) << "key 0xFFFFFFFF, n=" << GetParam();
}
TEST_P(ReduceByKeyTests, FilteredSum) {
    EXPECT_EQ(test_rbk_filtered_sum(GetParam()), 0) << "filter -> reduce_by_key, n=" << GetParam();
}

INSTANTIATE_TEST_SUITE_P(Sizes, ReduceByKeyTests,
    ::testing::Values(1ull, 255ull, 2048ull, 2049ull, 100000ull, (1ull << 20) + 3ull, 8ull << 20));
