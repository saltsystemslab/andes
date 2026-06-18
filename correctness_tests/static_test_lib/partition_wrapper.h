#ifndef ANDES_PARTITION_WRAPPER_H
#define ANDES_PARTITION_WRAPPER_H

bool andes_init();
void andes_close();
void init_partition_allocator();
void cleanup_partition_allocator();

// for_each(N) → indices 0..N-1 → partition(IsEven) → reads back the kept and
// rejected vector sizes + sums. Fills:
//   out[0]=kept_size, out[1]=rejected_size,
//   out[2]=kept_sum,  out[3]=rejected_sum
// kept = even indices, rejected = odd indices (order-independent aggregates).
// Returns true on success.
bool test_partition_even(int n, long long* out);

// Same predicate but with a projection that doubles the value before it lands
// in the kept/rejected vectors. Fills the same 4-slot layout. Returns true.
bool test_partition_even_doubled(int n, long long* out);

#endif // ANDES_PARTITION_WRAPPER_H
