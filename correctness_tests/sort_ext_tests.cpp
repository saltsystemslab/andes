#include <gtest/gtest.h>
#include <cstdint>
#include "static_test_lib/sort_ext_wrapper.h"

// .sort(key_fn) with andes::desc / andes::by, .top_k(k), .sort_comparator(less),
// and chained whole-group primitives, against host references. Each wrapper
// returns the number of mismatches (0 = PASS, -1 = CUDA/setup error).

class SortExtTests : public ::testing::TestWithParam<uint64_t> {};

TEST_P(SortExtTests, KeyFnDesc)      { EXPECT_EQ(test_sort_keyfn_desc(GetParam()), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, KeyFnBy)        { EXPECT_EQ(test_sort_keyfn_by(GetParam()), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, KeyFnFiltered)  { EXPECT_EQ(test_sort_keyfn_filtered(GetParam()), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, AutoClose)      { EXPECT_EQ(test_sort_auto_close(GetParam()), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, TopK3)          { EXPECT_EQ(test_top_k(GetParam(), 3), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, TopK1000)       { EXPECT_EQ(test_top_k(GetParam(), 1000), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, TopKKey3)       { EXPECT_EQ(test_top_k_key(GetParam(), 3), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, TopKKey1000)    { EXPECT_EQ(test_top_k_key(GetParam(), 1000), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, ComparatorU32)  { EXPECT_EQ(test_sort_cmp_u32(GetParam()), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, ComparatorFiltered) { EXPECT_EQ(test_sort_cmp_filtered(GetParam()), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, ComparatorTuple) { EXPECT_EQ(test_sort_cmp_tuple(GetParam()), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, ChainRbkTopK)   { EXPECT_EQ(test_chain_rbk_top_k(GetParam(), 3), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, ChainRbkSort)   { EXPECT_EQ(test_chain_rbk_sort(GetParam()), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, ChainSortScan)  { EXPECT_EQ(test_chain_sort_scan(GetParam()), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, ChainRbkReduce) { EXPECT_EQ(test_chain_rbk_reduce(GetParam()), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, ChainLongLambda) { EXPECT_EQ(test_chain_long_lambda(GetParam()), 0) << "n=" << GetParam(); }
TEST_P(SortExtTests, ChainTopKProduct) { EXPECT_EQ(test_chain_top_k_product(GetParam()), 0) << "n=" << GetParam(); }

// 1024 / 1025: one comparator-sort tile and just past it; 5120 / 5121: the radix
// single-kernel boundary; the large sizes take several merge passes.
INSTANTIATE_TEST_SUITE_P(Sizes, SortExtTests,
    ::testing::Values(1ull, 2ull, 255ull, 1024ull, 1025ull, 5121ull, 100000ull, (1ull << 20) + 7ull));

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
