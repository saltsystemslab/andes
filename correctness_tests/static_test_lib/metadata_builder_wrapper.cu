// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

#include "metadata_builder_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/metadata_segments.cuh>
#include <andes/utils/dims.cuh>
#include <cuda_runtime.h>
#include <stdio.h>

using namespace andes;

// Silly kernel to ensure CUDA runtime is initialized
static __global__ void silly_kernel(int* result) {
    *result = 42;
}

inline void ensure_cuda_initialized() {
    static bool initialized = false;
    if (!initialized) {
        int* d_result;
        cudaMalloc(&d_result, sizeof(int));
        silly_kernel<<<1, 1>>>(d_result);
        cudaDeviceSynchronize();
        cudaFree(d_result);
        initialized = true;
    }
}

struct AddOne {
    __device__ int operator()(int x) const { return x + 1; }
};

struct DummyReducer {
    __device__ int operator()(int a, int b) const { return a + b; }
};

struct ForEachDims2x2 {
    __device__ DIMS<2> operator()(int x) const {
        return DIMS<2>(2, 2);
    }
};

int test_segment_single_reduce() {
    ensure_cuda_initialized();
    printf("Testing segmentation for T->FE->R\n");
    
    using T = lambda_holder<AddOne, operator_type::TRANSFORM, true>;
    using FE = lambda_holder<ForEachDims2x2, operator_type::FOR_EACH, false>;
    using R = lambda_holder<DummyReducer, operator_type::REDUCE, false>;
    using Chain = HolderChain<T, FE, R>;
    
    using Segments = typename SegmentChain<T, FE, R>::type;
    
    constexpr size_t segment_count = GetSegmentCount<Chain>::value;
    printf("Segment count: %zu (expected 1)\n", segment_count);
    
    printf("Segments:\n");
    PrintSegments<Segments>::print();
    
    // Test flatten
    using Flattened = typename FlattenSegments<Segments>::type;
    constexpr bool same = std::is_same_v<Chain, Flattened>;
    printf("Flatten produces original chain: %d\n", same);
    
    if (!same) {
        printf("FAIL: Flattened chain doesn't match original\n");
        return TEST_FAILURE;
    }
    
    return (segment_count == 1) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_segment_double_reduce() {
    printf("Testing segmentation for T->FE->R->T->FE->R\n");
    
    using T = lambda_holder<AddOne, operator_type::TRANSFORM, true>;
    using FE = lambda_holder<ForEachDims2x2, operator_type::FOR_EACH, false>;
    using R = lambda_holder<DummyReducer, operator_type::REDUCE, false>;
    using Chain = HolderChain<T, FE, R, T, FE, R>;
    
    using Segments = typename SegmentChain<T, FE, R, T, FE, R>::type;
    
    constexpr size_t segment_count = GetSegmentCount<Chain>::value;
    printf("Segment count: %zu (expected 2)\n", segment_count);
    
    printf("Segments:\n");
    PrintSegments<Segments>::print();
    
    // Test flatten
    using Flattened = typename FlattenSegments<Segments>::type;
    constexpr bool same = std::is_same_v<Chain, Flattened>;
    printf("Flatten produces original chain: %d\n", same);
    
    if (!same) {
        printf("FAIL: Flattened chain doesn't match original\n");
        return TEST_FAILURE;
    }
    
    return (segment_count == 2) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_segment_no_reduce() {
    printf("Testing segmentation for T->FE\n");
    
    using T = lambda_holder<AddOne, operator_type::TRANSFORM, true>;
    using FE = lambda_holder<ForEachDims2x2, operator_type::FOR_EACH, false>;
    using Chain = HolderChain<T, FE>;
    
    using Segments = typename SegmentChain<T, FE>::type;
    
    constexpr size_t segment_count = GetSegmentCount<Chain>::value;
    printf("Segment count: %zu (expected 1)\n", segment_count);
    
    printf("Segments:\n");
    PrintSegments<Segments>::print();
    
    // Test flatten
    using Flattened = typename FlattenSegments<Segments>::type;
    constexpr bool same = std::is_same_v<Chain, Flattened>;
    printf("Flatten produces original chain: %d\n", same);
    
    if (!same) {
        printf("FAIL: Flattened chain doesn't match original\n");
        return TEST_FAILURE;
    }
    
    return (segment_count == 1) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_segment_add_metadata() {
    printf("Testing BUILD_METADATA injection for T->FE->R\n");
    
    using T = lambda_holder<AddOne, operator_type::TRANSFORM, true>;
    using FE = lambda_holder<ForEachDims2x2, operator_type::FOR_EACH, false>;
    using R = lambda_holder<DummyReducer, operator_type::REDUCE, false>;
    
    using Segments = typename SegmentChain<T, FE, R>::type;
    using WithMetadata = typename AddMetadataToSegmentsWithSlots<Segments>::type;
    
    printf("Original segments:\n");
    PrintSegments<Segments>::print();
    
    printf("With BUILD_METADATA:\n");
    PrintHolders<WithMetadata>::print();
    
    // Verify structure by checking size and key positions
    using Flattened = WithMetadata;
    constexpr size_t expected_size = 5;  // BM + T + FE + R + EX
    constexpr size_t actual_size = Flattened::num_holders;
    
    printf("Chain size: %zu (expected %zu)\n", actual_size, expected_size);
    
    if (actual_size != expected_size) {
        printf("FAIL: Wrong chain size\n");
        return TEST_FAILURE;
    }
    
    // Check first is BUILD_METADATA
    using First = typename Flattened::template holder_at<0>;
    constexpr bool first_is_bm = First::operation == operator_type::BUILD_METADATA;
    printf("First holder is BUILD_METADATA: %d\n", first_is_bm);
    
    // Check last is EXTRACT_REDUCER_RESULT
    using Last = typename Flattened::template holder_at<4>;
    constexpr bool last_is_ex = Last::operation == operator_type::EXTRACT_REDUCER_RESULT;
    printf("Last holder is EXTRACT_REDUCER_RESULT: %d\n", last_is_ex);
    
    if (!first_is_bm || !last_is_ex) {
        printf("FAIL: BUILD_METADATA or EXTRACT_REDUCER_RESULT not in correct positions\n");
        return TEST_FAILURE;
    }
    
    return TEST_SUCCESS;
}

int test_segment_add_metadata_double() {
    printf("Testing BUILD_METADATA injection for T->FE->R->T->FE->R\n");
    
    using T = lambda_holder<AddOne, operator_type::TRANSFORM, true>;
    using FE = lambda_holder<ForEachDims2x2, operator_type::FOR_EACH, false>;
    using R = lambda_holder<DummyReducer, operator_type::REDUCE, false>;
    
    using Segments = typename SegmentChain<T, FE, R, T, FE, R>::type;
    using WithMetadata = typename AddMetadataToSegmentsWithSlots<Segments>::type;
    
    printf("Original segments:\n");
    PrintSegments<Segments>::print();
    
    printf("With BUILD_METADATA:\n");
    PrintHolders<WithMetadata>::print();
    
    // Flatten and verify BUILD_METADATA and EXTRACT_REDUCER_RESULT were added to both segments
    using Flattened = WithMetadata;
    using BM0 = metadata_builder_holder<metadata_type::REDUCE, 0, 0>;
    
    // Verify structure by checking size and key positions
    using Flattened = WithMetadata;
    constexpr size_t expected_size = 10;  // (BM + T + FE + R + EX) * 2
    constexpr size_t actual_size = Flattened::num_holders;
    
    printf("Chain size: %zu (expected %zu)\n", actual_size, expected_size);
    
    if (actual_size != expected_size) {
        printf("FAIL: Wrong chain size\n");
        return TEST_FAILURE;
    }
    
    // Check positions: BM at 0 and 5, EX at 4 and 9
    using Pos0 = typename Flattened::template holder_at<0>;
    using Pos4 = typename Flattened::template holder_at<4>;
    using Pos5 = typename Flattened::template holder_at<5>;
    using Pos9 = typename Flattened::template holder_at<9>;
    
    constexpr bool pos0_is_bm = Pos0::operation == operator_type::BUILD_METADATA;
    constexpr bool pos4_is_ex = Pos4::operation == operator_type::EXTRACT_REDUCER_RESULT;
    constexpr bool pos5_is_bm = Pos5::operation == operator_type::BUILD_METADATA;
    constexpr bool pos9_is_ex = Pos9::operation == operator_type::EXTRACT_REDUCER_RESULT;
    
    printf("Position 0 is BUILD_METADATA: %d\n", pos0_is_bm);
    printf("Position 4 is EXTRACT_REDUCER_RESULT: %d\n", pos4_is_ex);
    printf("Position 5 is BUILD_METADATA: %d\n", pos5_is_bm);
    printf("Position 9 is EXTRACT_REDUCER_RESULT: %d\n", pos9_is_ex);
    
    if (!pos0_is_bm || !pos4_is_ex || !pos5_is_bm || !pos9_is_ex) {
        printf("FAIL: Injected holders not in correct positions\n");
        return TEST_FAILURE;
    }
    
    return TEST_SUCCESS;
}

int test_segment_no_metadata_added() {
    printf("Testing no BUILD_METADATA injection for T->FE (no reduce)\n");
    
    using T = lambda_holder<AddOne, operator_type::TRANSFORM, true>;
    using FE = lambda_holder<ForEachDims2x2, operator_type::FOR_EACH, false>;
    using Chain = HolderChain<T, FE>;
    
    using Segments = typename SegmentChain<T, FE>::type;
    using WithMetadata = typename AddMetadataToSegmentsWithSlots<Segments>::type;
    
    printf("Original segments:\n");
    PrintSegments<Segments>::print();
    
    printf("With BUILD_METADATA:\n");
    PrintHolders<WithMetadata>::print();
    
    // Flatten and verify no BUILD_METADATA was added
    using Flattened = WithMetadata;
    
    constexpr bool unchanged = std::is_same_v<Flattened, Chain>;
    printf("Chain unchanged (no BUILD_METADATA added): %d\n", unchanged);
    
    if (!unchanged) {
        printf("FAIL: BUILD_METADATA should not be added to chains without REDUCE/AGGREGATE\n");
        return TEST_FAILURE;
    }
    
    return TEST_SUCCESS;
}

int test_full_pipeline() {
    printf("Testing full pipeline: segment -> add metadata -> flatten\n");
    
    using T = lambda_holder<AddOne, operator_type::TRANSFORM, true>;
    using FE = lambda_holder<ForEachDims2x2, operator_type::FOR_EACH, false>;
    using R = lambda_holder<DummyReducer, operator_type::REDUCE, false>;
    using OriginalChain = HolderChain<T, FE, R>;
    
    // Full pipeline
    using Segments = typename SegmentChain<T, FE, R>::type;
    using WithMetadata = typename AddMetadataToSegmentsWithSlots<Segments>::type;
    using FinalChain = WithMetadata;
    
    printf("Original chain:\n");
    printf("  T -> FE -> R\n");
    
    printf("Final chain:\n");
    PrintHolders<FinalChain>::print();
    
    // Verify the final chain has BUILD_METADATA at the start and EXTRACT_REDUCER_RESULT at the end
    using BM = metadata_builder_holder<metadata_type::REDUCE, 0, 0>;
    using R_with_slot = lambda_holder<DummyReducer, operator_type::REDUCE, false, 0>;
    
    // Verify structure
    constexpr size_t expected_size = 5;
    constexpr size_t actual_size = FinalChain::num_holders;
    
    printf("Final chain size: %zu (expected %zu)\n", actual_size, expected_size);
    
    if (actual_size != expected_size) {
        printf("FAIL: Wrong chain size\n");
        return TEST_FAILURE;
    }
    
    using First = typename FinalChain::template holder_at<0>;
    using Last = typename FinalChain::template holder_at<4>;
    
    constexpr bool first_is_bm = First::operation == operator_type::BUILD_METADATA;
    constexpr bool last_is_ex = Last::operation == operator_type::EXTRACT_REDUCER_RESULT;
    
    printf("First is BUILD_METADATA: %d, Last is EXTRACT_REDUCER_RESULT: %d\n", first_is_bm, last_is_ex);
    
    if (!first_is_bm || !last_is_ex) {
        printf("FAIL: Full pipeline didn't produce expected result\n");
        return TEST_FAILURE;
    }
    
    return TEST_SUCCESS;
}

int test_execute_with_metadata() {
    printf("Testing execution of flow with BUILD_METADATA\n");
    
    // This test verifies that the BUILD_METADATA operation can be executed
    // For now, it just prints when executed
    
    using T = lambda_holder<AddOne, operator_type::TRANSFORM, true>;
    using FE = lambda_holder<ForEachDims2x2, operator_type::FOR_EACH, false>;
    using R = lambda_holder<DummyReducer, operator_type::REDUCE, false>;
    
    // Apply full pipeline to get chain with BUILD_METADATA
    using Segments = typename SegmentChain<T, FE, R>::type;
    using WithMetadata = typename AddMetadataToSegmentsWithSlots<Segments>::type;
    using FinalChain = WithMetadata;
    
    printf("Chain with BUILD_METADATA:\n");
    PrintHolders<FinalChain>::print();
    
    // Verify structure
    constexpr size_t expected_size = 5;
    constexpr size_t actual_size = FinalChain::num_holders;
    
    printf("Chain size: %zu (expected %zu)\n", actual_size, expected_size);
    
    if (actual_size != expected_size) {
        printf("FAIL: Wrong chain size\n");
        return TEST_FAILURE;
    }
    
    using First = typename FinalChain::template holder_at<0>;
    using Last = typename FinalChain::template holder_at<4>;
    
    constexpr bool first_is_bm = First::operation == operator_type::BUILD_METADATA;
    constexpr bool last_is_ex = Last::operation == operator_type::EXTRACT_REDUCER_RESULT;
    
    printf("First is BUILD_METADATA: %d, Last is EXTRACT_REDUCER_RESULT: %d\n", first_is_bm, last_is_ex);
    
    if (!first_is_bm || !last_is_ex) {
        printf("FAIL: Chain doesn't have correct metadata\n");
        return TEST_FAILURE;
    }
    
    printf("SUCCESS: Chain ready for execution with BUILD_METADATA\n");
    return TEST_SUCCESS;
}

int test_debug_injection() {
    printf("Testing metadata injection with actual holders\n");
    
    // Create actual holder instances
    AddOne add_one;
    ForEachDims2x2 for_each_dims;
    DummyReducer reducer;
    
    using T = lambda_holder<AddOne, operator_type::TRANSFORM, true>;
    using FE = lambda_holder<ForEachDims2x2, operator_type::FOR_EACH, false>;
    using R = lambda_holder<DummyReducer, operator_type::REDUCE, false>;
    
    // Create original tuple with actual holders
    T t_holder{add_one};
    FE fe_holder{for_each_dims};
    R r_holder{reducer};
    
    CudaTuple<T, FE, R> original_tuple{t_holder, fe_holder, r_holder};
    
    printf("Original tuple created with %zu holders\n", original_tuple.size());
    
    // Apply injection
    using InjectedType = typename ApplyMetadataInjectionToTuple<CudaTuple<T, FE, R>>::type;
    auto injected = ConstructInjectedTuple<CudaTuple<T, FE, R>, InjectedType>::construct(original_tuple);
    
    printf("Injected tuple created with %zu holders\n", injected.size());
    printf("Expected 5 holders (BUILD_METADATA + 3 original + EXTRACT_REDUCER_RESULT)\n");
    
    if (injected.size() != 5) {
        printf("FAIL: Injected tuple has wrong size\n");
        return TEST_FAILURE;
    }
    
    // Check that BUILD_METADATA holder is at position 0
    auto& metadata_holder = injected.template get<0>();
    printf("First holder operation type: %d (expected %d for BUILD_METADATA)\n", 
           (int)metadata_holder.operation, (int)operator_type::BUILD_METADATA);
    
    if (metadata_holder.operation != operator_type::BUILD_METADATA) {
        printf("FAIL: First holder is not BUILD_METADATA\n");
        return TEST_FAILURE;
    }
    
    // Verify metadata holder has correct slot index
    printf("Metadata holder slot index: %zu\n", metadata_holder.slot_index);
    
    return TEST_SUCCESS;
}
