#ifndef ANDES_FLATTEN_WRAPPER_H
#define ANDES_FLATTEN_WRAPPER_H

bool andes_init();
void andes_close();
void init_flatten_allocator();
void cleanup_flatten_allocator();

// for_each(N) → each child emits its index i in [0, N) → flatten(expand) where
// element i contributes a LocalVector of (i % 4) ones — a small, bounded,
// variable-length contribution (some empty when i%4==0). The flattened dense
// vector has Σ_{i<N}(i%4) elements, all == 1, so size == sum == that total:
//   total = 6*floor(N/4) + r*(r-1)/2,  r = N%4   (==3000 for N=2000)
// Fills out[0]=size, out[1]=sum. Returns true.
bool test_flatten_ones(int n, long long* out_size, long long* out_sum);

#endif // ANDES_FLATTEN_WRAPPER_H
