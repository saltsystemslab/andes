#ifndef ANDES_SCAN_WRAPPER_H
#define ANDES_SCAN_WRAPPER_H

bool andes_init();
void andes_close();
void init_scan_allocator();
void cleanup_scan_allocator();

// for_each(N) → each child emits the value 1 → scan(sum) (inclusive) →
// read back the prefixes vector. With every value == 1, the inclusive
// prefixes are {1, 2, …, N} regardless of arrival order, so:
//   size  == N
//   sum   == N*(N+1)/2
// Packs both into out[0]=size, out[1]=sum. Returns true on success.
bool test_scan_inclusive_ones(int n, long long* out_size, long long* out_sum);

// Same but exclusive scan: prefixes are {0, 1, …, N-1}, so:
//   size  == N
//   sum   == N*(N-1)/2
bool test_scan_exclusive_ones(int n, long long* out_size, long long* out_sum);

#endif // ANDES_SCAN_WRAPPER_H
