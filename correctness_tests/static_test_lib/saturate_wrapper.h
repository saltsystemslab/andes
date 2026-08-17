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

#endif // SATURATE_WRAPPER_H
