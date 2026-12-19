#ifndef SATURATE_WRAPPER_H
#define SATURATE_WRAPPER_H

#include <cstdint>

// Test result codes
constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

// Coverage for the recurse->reduce coarsening lever (.saturate<W>(), "Lever B").
// A binary recurse tree of depth D has 2^D leaves; the coarsening width W must
// NOT change the reduced result — once the live recurse frontier reaches W,
// subtrees fold inline instead of spawning, but the sum is identical. These run
// the same tree with saturation disabled (baseline) and at several widths and
// assert they all agree. This was the headline auto-coarsening feature with no
// prior test coverage.
int test_saturate_baseline();   // no .saturate() -> 2^D
int test_saturate_w8();         // .saturate<8>()   -> 2^D
int test_saturate_w64();        // .saturate<64>()  -> 2^D
int test_saturate_w512();       // .saturate<512>() -> 2^D


// recurse -> close coarsening (no reducer): side effects (node / leaf counters)
// and close behavior must match the unsaturated run.
int test_saturate_close_baseline();       // no .saturate
int test_saturate_close_w1();
int test_saturate_close_w8();
int test_saturate_close_w64();
int test_saturate_close_w1024();
int test_saturate_close_auto();           // .saturate() runtime knee
int test_saturate_close_live_then_stage();  // close fires once, next stage runs once
int test_saturate_close_sparse_arrival(); // kill-heavy: forwards a valid arrival
int test_saturate_close_no_arrival();     // all killed: close never fires
int test_saturate_close_deep_chain();     // 100k-deep chain, iterative fold
int test_saturate_close_mixed_types();    // heterogeneous child functors
int test_saturate_close_for_each_roots(); // for_each -> transform -> recurse -> close
int test_saturate_close_yield();          // ctx.yield inside a folded subtree
int test_saturate_close_stop();           // stop token mid-run
int test_saturate_reduce_fold();          // recurse -> reduce(sum_reducer) fold
int test_saturate_deep_reduce();          // 100k chain / skewed tree, reduce fold (depth cap)
int test_saturate_deep_close();           // 1M chain / skewed tree, close fold (iterative)

// frontier .saturate fold
int test_saturate_frontier_tree();        // 4-ary tree, W none/1/64/1024/auto
int test_saturate_frontier_deep_chain();  // 100k chain folded in the seed round
int test_saturate_frontier_reduce();      // frontier -> reduce under the fold
int test_saturate_frontier_stop();        // stop scope under the fold

#endif // SATURATE_WRAPPER_H
