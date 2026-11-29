#ifndef CLOSE_JOIN_WRAPPER_H
#define CLOSE_JOIN_WRAPPER_H
// close is a single-winner join: the stages after it run exactly once on every
// route into it (close_join_wrapper.cu).
constexpr int CJ_SUCCESS = 0;
constexpr int CJ_FAILURE = 1;
int test_close_join_for_each();   // for_each -> [filter ->] close -> transform
int test_close_join_frontier();   // frontier (tiny and big buffer) -> close -> transform
int test_close_join_recurse();    // recurse -> close -> transform, with and without the fold
int test_close_join_wave();       // wave -> close -> transform
int test_close_join_chain();      // close -> transform -> close -> transform
int test_close_join_mixed();      // arrivals from different paths
#endif
