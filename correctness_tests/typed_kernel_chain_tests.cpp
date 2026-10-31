#include <gtest/gtest.h>
#include "static_test_lib/typed_kernel_chain_wrapper.h"

// Exercises the typed_reduce_kernel / typed_run_kernel fast paths across
// the chain shapes LastHolderIsFastReduce and has_close_ending admit:
// TRANSFORM + FILTER in any order before a terminal REDUCE or CLOSE.

class TypedKernelChainTests : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(TypedKernelChainTests, TransformReduce) {
    int result = 0;
    test_typed_kernel_transform_reduce(&result);
    EXPECT_EQ(result, 1) << "[T, REDUCE] chain produced wrong sum";
}

TEST_F(TypedKernelChainTests, TwoTransformsReduce) {
    int result = 0;
    test_typed_kernel_two_transforms_reduce(&result);
    EXPECT_EQ(result, 1) << "[T, T, REDUCE] chain produced wrong sum — generic transform-chain fast path";
}

TEST_F(TypedKernelChainTests, TransformFilterReduce) {
    int result = 0;
    test_typed_kernel_transform_filter_reduce(&result);
    EXPECT_EQ(result, 1) << "[T, F, REDUCE] chain produced wrong sum — filter at end of middle";
}

TEST_F(TypedKernelChainTests, InterspersedFilterReduce) {
    int result = 0;
    test_typed_kernel_interspersed_filter_reduce(&result);
    EXPECT_EQ(result, 1) << "[T, F, T, T, REDUCE] chain produced wrong sum — filter interspersed";
}

TEST_F(TypedKernelChainTests, TransformClose) {
    int result = 0;
    test_typed_kernel_transform_close(&result);
    EXPECT_EQ(result, 1) << "[T, T, CLOSE, T] — close-forward should land any val in [1, N]";
}

TEST_F(TypedKernelChainTests, FilterClose) {
    int result = 0;
    test_typed_kernel_filter_close(&result);
    EXPECT_EQ(result, 1)
        << "[T, F, T, CLOSE, T] — close-forward via CloseMetadata::try_finalize "
           "should yield a positive even val (filtered tasks can't claim the slot)";
}

TEST_F(TypedKernelChainTests, BlockScanClose) {
    int result = 0;
    test_typed_kernel_block_scan_close(&result);
    EXPECT_EQ(result, 1)
        << "[FOR_EACH, TRANSFORM(block<256>), CLOSE<256>] — cooperative-block "
           "prefix-sum compaction into a sink should sum to (n/8)*16";
}

// Same cooperative-block compaction, but scratch comes from ctx.smem_scratch()
// (one region, compile-time offset) — coverage for the shared-provable scratch
// API. Must produce the identical (n/8)*16 sum as BlockScanClose.
TEST_F(TypedKernelChainTests, SmemScratchClose) {
    int result = 0;
    test_typed_kernel_smem_scratch_close(&result);
    EXPECT_EQ(result, 1)
        << "smem_scratch() scratch should give the same sink sum as static __shared__";
}

// Same, but scratch comes from three separate ctx.smem_alloc_block() calls —
// coverage for the block-cooperative multi-request bump API.
TEST_F(TypedKernelChainTests, SmemAllocBlockClose) {
    int result = 0;
    test_typed_kernel_smem_alloc_block_close(&result);
    EXPECT_EQ(result, 1)
        << "smem_alloc_block() (3 requests) should give the same sink sum as static __shared__";
}

// .smem<0>() on a smem-free [T, T, CLOSE, T]: the zero-dynamic-smem launch (the
// full-CDP2-occupancy path) must still produce the correct close-forward value.
TEST_F(TypedKernelChainTests, TransformCloseSmemZero) {
    int result = 0;
    test_typed_kernel_transform_close_smem0(&result);
    EXPECT_EQ(result, 1)
        << ".smem<0>() smem-free close chain — zero-smem typed launch should still "
           "land any val in [1, N]";
}

// .smem<8192>() on a cooperative scratch scan whose executor default smem (4096)
// is too small for the 4112B scratch: the override must drive the allocator
// capacity above the default so the scratch fits and the sum is exact.
TEST_F(TypedKernelChainTests, SmemScratchCloseDeclared) {
    int result = 0;
    test_typed_kernel_smem_scratch_close_declared(&result);
    EXPECT_EQ(result, 1)
        << ".smem<8192>() must override a too-small executor default (4096): the "
           "scratch fits and the sink sums to (n/8)*16";
}

// 24 chained typed stages (tail-launched continuations, chain slots, metadata-free
// closes): each stage adds 1, so the result proves every stage ran once, in order.
TEST_F(TypedKernelChainTests, LongStageChain) {
    int result = 0;
    test_typed_kernel_long_stage_chain(&result);
    EXPECT_EQ(result, 1) << "16-stage typed chain must yield start + 16";
}

// 256 concurrent 8-stage chains: chain links take per-round inline-launch budget
// slots (the rest fall back to queued rounds); every chain must still finish right.
TEST_F(TypedKernelChainTests, ManyConcurrentChains) {
    int result = 0;
    test_typed_kernel_many_concurrent_chains(&result);
    EXPECT_EQ(result, 1) << "every one of 256 concurrent chains must yield start + 8";
}

// 256 concurrent single-stage flows: past the inline budget the close runs from the
// queue with elided metadata and must still deliver to each flow's result future.
TEST_F(TypedKernelChainTests, ManyConcurrentSingleStage) {
    int result = 0;
    test_typed_kernel_many_concurrent_single_stage(&result);
    EXPECT_EQ(result, 1) << "every one of 256 concurrent single-stage flows must yield start + 1";
}

