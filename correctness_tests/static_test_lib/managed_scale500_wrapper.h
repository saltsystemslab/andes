#ifndef MANAGED_SCALE500_WRAPPER_H
#define MANAGED_SCALE500_WRAPPER_H

// Full host-scale-out stress: a binary recursion whose widest (leaf) level is
// live all at once, forcing the managed task heap to oversubscribe VRAM and
// spill to host RAM at ~500 GB scale. Adaptive to the node's available host
// RAM (never exceeds it). Correctness is checked by an exact node-count sum
// (a full binary tree of depth D has 2^(D+1)-1 nodes). Runs on a GPU host with
// large host RAM; see managed_scale500_wrapper.cu.

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;
constexpr int TEST_SKIP    = 2;

int test_recurse_scale();

#endif // MANAGED_SCALE500_WRAPPER_H
