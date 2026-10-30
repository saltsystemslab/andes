#ifndef ANDES_SCAN_SORT_WRAPPER_H
#define ANDES_SCAN_SORT_WRAPPER_H

// Correctness coverage for the .scan(reducer) and .sort() operators.
//
//   .scan(r): exclusive prefix scan over the logical tasks of the enclosing
//             for_each; downstream ops receive (exclusive_prefix, value).
//   .sort():  stable ascending sort by a 32-bit key; downstream ops receive
//             (sorted_position, key); filtered-out tasks are dropped.
//
// Every function runs one flow at logical size `n`, compares the device
// output against a host reference, and returns the number of mismatching
// elements (0 = PASS). A CUDA error / setup failure returns -1.

#include <cstdint>

extern "C" {

// ---- scan --------------------------------------------------------------
// for_each(n) -> load -> scan(sum<u32>) -> write exclusive prefix
int test_scan_sum_u32(uint64_t n);
// for_each(n) -> load -> filter(odd) -> scan(sum<u32>) -> write exclusive prefix
// (kept elements get the sum of kept predecessors; others stay untouched)
int test_scan_filtered_sum_u32(uint64_t n);
// for_each(n) -> load -> scan(max<u32>) -> write exclusive prefix
int test_scan_max_u32(uint64_t n);
// for_each(n) -> load -> scan(sum<u64>) -> write exclusive prefix
int test_scan_sum_u64(uint64_t n);

// ---- sort --------------------------------------------------------------
// unsigned keys, full 32 random bits (duplicates possible)
int test_sort_u32(uint64_t n);
// unsigned keys masked to 3 bits (heavy duplicates / low entropy)
int test_sort_u32_low_entropy(uint64_t n);
// int keys (negatives included)
int test_sort_i32(uint64_t n);
// float keys (negatives, zero, repeats); compared bitwise vs std::sort
int test_sort_f32(uint64_t n);
// for_each(n) -> load -> filter(odd) -> sort -> write: out[0, n_odd) = sorted
// odd keys, out[n_odd, n) untouched
int test_sort_filtered_u32(uint64_t n);

}

#endif  // ANDES_SCAN_SORT_WRAPPER_H
