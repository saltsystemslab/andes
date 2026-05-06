#ifndef HOST_FALLBACK_WRAPPER_H
#define HOST_FALLBACK_WRAPPER_H

#include <cstdint>

#define TEST_SUCCESS 1
#define TEST_FAILURE 0

// Boots a 1 GB device pool and a 20 GB host pool, then runs a depth-25 binary
// tree recursion (67,108,863 total tasks). The device pool exhausts early,
// forcing task allocations to fall back to the host Gallatin pool.
int test_host_fallback_binary_divide();

#endif
