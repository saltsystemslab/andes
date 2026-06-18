#ifndef ANDES_PACK_WRAPPER_H
#define ANDES_PACK_WRAPPER_H

bool andes_init();
void andes_close();
void init_pack_allocator();
void cleanup_pack_allocator();

// for_each(N) → each child emits its index i in [0, N) → pack(IsEven) →
// read back vec->size(). Returns the dense survivor count, or -1 on failure.
// For N elements, count of even indices = ceil(N/2).
int test_pack_even(int n);

// Same but pack(pred, proj) where proj doubles the kept value; reads back the
// sum of the packed (doubled) values. Returns the sum, or -1 on failure.
long long test_pack_proj_sum(int n);

// Empty-collection edge case: always-false predicate, so nothing survives.
// Exercises the aggregate barrier with zero elements. Returns 0 (no crash).
int test_pack_none(int n);

#endif // ANDES_PACK_WRAPPER_H
