#ifndef CSR_NEIGHBOR_WRAPPER_H
#define CSR_NEIGHBOR_WRAPPER_H

// Edge-parallel CSR neighbor iteration (for_each_csr_neighbor).
// 1 = pass, 0 = fail.
extern "C" {
    int test_csr_neighbor_basic();
    int test_csr_neighbor_empty_vertex();
}

#endif // CSR_NEIGHBOR_WRAPPER_H
