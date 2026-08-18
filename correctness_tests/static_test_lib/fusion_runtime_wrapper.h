// SPDX-License-Identifier: BSD-3-Clause
#ifndef FUSION_RUNTIME_WRAPPER_H
#define FUSION_RUNTIME_WRAPPER_H

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

// Runtime equivalence for automatic fusion. The existing tests cover the
// fusion *adjacency logic* (host-side) and a 2-op same-block fused runtime
// case, but not a long adjacent transform/filter chain at scale, nor that
// breaking fusion leaves the result unchanged. Both functions run the identical
// computation (for_each -> transform -> filter -> transform -> transform ->
// reduce over 1,000,000 elements) and must return the same closed-form value:
//   - fused: the adjacent transform/filter ops fuse into one kernel.
//   - broken: a non-fusable for_each identity barrier splits the chain into
//     multiple kernels; the answer must be identical.
int test_fusion_fused_chain();
int test_fusion_broken_equivalence();

#endif // FUSION_RUNTIME_WRAPPER_H
