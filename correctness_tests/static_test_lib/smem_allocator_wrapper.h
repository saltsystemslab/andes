#ifndef SMEM_ALLOCATOR_WRAPPER_H
#define SMEM_ALLOCATOR_WRAPPER_H

#define TEST_SUCCESS 0
#define TEST_FAILURE 1

extern "C" {
    bool andes_init();
    void andes_close();
    
    int test_smem_init();
    int test_smem_single_allocation();
    int test_smem_multiple_allocations();
    int test_smem_allocation_alignment();
    int test_smem_task_write();
    int test_smem_multiple_task_writes();
    int test_smem_task_overflow();
    int test_smem_concurrent_allocations();
}

#endif // SMEM_ALLOCATOR_WRAPPER_H
