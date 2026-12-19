// Sort scale test on the default radix kernels (32-bit counts below 2^32 keys).
#define SCALE_NS sort_scale_default
#include "sort_scale_impl.cuh"
#include "sort_scale_wrapper.h"

extern "C" int test_sort_scale_default(uint64_t n, uint64_t pool_bytes) {
    return sort_scale_default::run(n, pool_bytes, "default kernels");
}

SortScaleExecutor* sort_scale_executor(uint64_t pool_bytes, uint64_t extra_bytes) {
    static SortScaleExecutor* e = nullptr;
    if (!e) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        if (free_b < pool_bytes + extra_bytes) return nullptr;
        andes_test_init_global_allocator(pool_bytes, 42);
        cudaDeviceSynchronize();
        e = SortScaleExecutor::builder()
                .max_threads_per_task(1u << 31)
                .tasks_per_queue(1u << 16)
                .pool_blocks(1u << 12)
                .slots_per_block(1024)
                .build();
        cudaDeviceSynchronize();
    }
    return e;
}
