#ifndef ANDES_TYPED_KERNEL_CHAIN_WRAPPER_H
#define ANDES_TYPED_KERNEL_CHAIN_WRAPPER_H

// Exercises the typed_reduce_kernel / typed_run_kernel fast paths across
// the chain shapes LastHolderIsFastReduce and has_close_ending now admit:
//
//   1. [T, REDUCE]                  — single transform + reduce
//   2. [T, T, REDUCE]               — multi-transform chain
//   3. [T, F, REDUCE]               — filter at end of middle
//   4. [T, F, T, T, REDUCE]         — filter interspersed with transforms
//   5. [T, T, CLOSE, T, REDUCE]     — close-terminated, with continuation
//
// Each function builds the flow, runs it, compares the result against a
// host-side oracle, and writes 1 (PASS) or 0 (FAIL) to *result.
//
// FILTER+CLOSE chains intentionally route through the slow path
// (has_close_ending excludes FILTER), so their coverage stays in
// close_tests rather than here.

extern "C" {

void test_typed_kernel_transform_reduce(int* result);
void test_typed_kernel_two_transforms_reduce(int* result);
void test_typed_kernel_transform_filter_reduce(int* result);
void test_typed_kernel_interspersed_filter_reduce(int* result);
void test_typed_kernel_transform_close_reduce(int* result);

}

#endif  // ANDES_TYPED_KERNEL_CHAIN_WRAPPER_H
