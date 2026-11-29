#ifndef FRONTIER_OVERFLOW_WRAPPER_H
#define FRONTIER_OVERFLOW_WRAPPER_H
constexpr int FO_SUCCESS = 0;
constexpr int FO_FAILURE = 1;
// Frontier overflow (spill + append to the next round, no in-round growth
// room): exact counts, zero drops.
int test_frontier_overflow_wide();          // 4-ary tree, caps 1 / 64 / 4096
int test_frontier_overflow_team();          // block<32> frontier
int test_frontier_overflow_dims_write();    // spawn(DIMS<M>) and reserve()+write()
int test_frontier_overflow_unbalanced();    // unbalanced binomial tree vs host DFS
int test_frontier_overflow_continuation();  // -> reduce (exact sum), -> close -> transform (once)
int test_frontier_overflow_yield();         // yield through the overflow path
int test_frontier_overflow_stop();          // stop scope with overflow tasks
// Tiny frontiers (capacity hint 10) with the default growth settings
// (frontier_tiny_wrapper.cu): repeated growth, pause / resume, exact counts.
int test_frontier_tiny_grow_every_round();  // binary d16: grows 14 rounds in a row
int test_frontier_tiny_wide();              // 4-ary d11: 1M-entry rounds pause and resume
int test_frontier_tiny_burst();             // fan-out 64 per round
int test_frontier_tiny_accordion();         // grow, shrink to a chain, grow again
int test_frontier_tiny_reduce();            // continuation sees every leaf once
int test_frontier_tiny_grow_warning();      // one host warning when a frontier outgrows its capacity, none otherwise
int test_frontier_grow_warning_off();       // ANDES_FRONTIER_GROW_WARN=0: no warning (frontier_warn_off_tests)
#endif
