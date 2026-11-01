#ifndef ANDES_TYPED_KERNEL_CHAIN_WRAPPER_H
#define ANDES_TYPED_KERNEL_CHAIN_WRAPPER_H

// Exercises the typed_reduce_kernel / typed_run_kernel fast paths across
// the chain shapes LastHolderIsFastReduce and has_close_ending now admit:
//
//   1. [T, REDUCE]                  — single transform + reduce
//   2. [T, T, REDUCE]               — multi-transform chain
//   3. [T, F, REDUCE]               — filter at end of middle
//   4. [T, F, T, T, REDUCE]         — filter interspersed with transforms
//   5. [T, T, CLOSE]                — close-terminated, host reads via continuation
//   6. [T, F, T, CLOSE]             — filter before close (first surviving task wins)
//
// Each function builds the flow, runs it, compares the result against a
// host-side oracle, and writes 1 (PASS) or 0 (FAIL) to *result.

extern "C" {

void test_typed_kernel_transform_reduce(int* result);
void test_typed_kernel_two_transforms_reduce(int* result);
void test_typed_kernel_transform_filter_reduce(int* result);
void test_typed_kernel_interspersed_filter_reduce(int* result);
void test_typed_kernel_transform_close(int* result);
void test_typed_kernel_filter_close(int* result);
void test_typed_kernel_block_scan_close(int* result);
// Shared-scratch variants of the cooperative-block close chain — coverage for
// the ctx smem APIs (smem_scratch / smem_alloc_block).
void test_typed_kernel_smem_scratch_close(int* result);
void test_typed_kernel_smem_alloc_block_close(int* result);
// .smem<N>() coverage: smem-free flow declaring .smem<0>() (zero-smem launch)
// and a smem-using scratch scan declaring .smem<8192>() over a too-small
// executor default (override drives launch reservation + allocator capacity).
void test_typed_kernel_transform_close_smem0(int* result);
void test_typed_kernel_smem_scratch_close_declared(int* result);
// ANDES_STAGE_CHAIN stress: a 24-stage typed chain, and 256 concurrent 8-stage chains.
void test_typed_kernel_long_stage_chain(int* result);
void test_typed_kernel_many_concurrent_chains(int* result);
void test_typed_kernel_many_concurrent_single_stage(int* result);

}

#endif  // ANDES_TYPED_KERNEL_CHAIN_WRAPPER_H
