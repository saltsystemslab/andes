#include "smem_allocator_wrapper.h"
#include <andes/utils/smem_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <cuda_runtime.h>
#include <gpu_error/loads.cuh>
#include "gallatin_allocator_inst.h"

static bool allocator_initialized = false;

bool andes_init() {
    if (!allocator_initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        cudaDeviceSynchronize();
        allocator_initialized = true;
    }
    return true;
}

void andes_close() {
}

struct SimpleTask {
    int value;
    __host__ __device__ SimpleTask(int v = 0) : value(v) {}
};

__global__ void test_init_kernel(int* result, uint32_t smem_size) {
    extern __shared__ uint32_t smem[];
    
    andes::smem_allocator allocator(smem, smem_size);

    // Header invariant: the bump offset (smem[0]) starts at 16 (past the 16B
    // header). Capacity is now a register field (usable bytes after the header),
    // not stored in smem[1] as it used to be — see smem_allocator.cuh.
    andes_assert(smem[0] == 16, "Rounded up init");
    andes_assert(allocator.capacity == smem_size - 16u, "Bad capacity");

    if (threadIdx.x == 0) {
        *result = (smem[0] == 16 && allocator.capacity == smem_size - 16u)
                      ? TEST_SUCCESS : TEST_FAILURE;
    }
}

__global__ void test_single_alloc_kernel(int* result) {
    extern __shared__ uint32_t smem[];
    
    andes::smem_allocator allocator(smem, 1024);
    
    if (threadIdx.x == 0) {
        void* ptr = allocator.allocate(64);

        andes_assert(ptr != nullptr, "Allocator gave out nullptr\n");

        *result = (ptr != nullptr) ? TEST_SUCCESS : TEST_FAILURE;
    }
}

__global__ void test_multiple_alloc_kernel(int* result) {
    extern __shared__ uint32_t smem[];
    
    andes::smem_allocator allocator(smem, 2048);
    
    if (threadIdx.x == 0) {
        void* ptr1 = allocator.allocate(64);
        void* ptr2 = allocator.allocate(128);
        void* ptr3 = allocator.allocate(32);
        *result = (ptr1 && ptr2 && ptr3 && ptr1 != ptr2 && ptr2 != ptr3) ? TEST_SUCCESS : TEST_FAILURE;
    }
}

__global__ void test_alignment_kernel(int* result) {
    extern __shared__ uint32_t smem[];
    
    andes::smem_allocator allocator(smem, 2048);
    
    if (threadIdx.x == 0) {
        void* ptr1 = allocator.allocate(17);
        void* ptr2 = allocator.allocate(33);
        uintptr_t addr1 = reinterpret_cast<uintptr_t>(ptr1);
        uintptr_t addr2 = reinterpret_cast<uintptr_t>(ptr2);
        *result = (addr1 % 16 == 0 && addr2 % 16 == 0) ? TEST_SUCCESS : TEST_FAILURE;
    }
}




__global__ void test_concurrent_alloc_kernel(int* result) {
    extern __shared__ uint32_t smem[];
    
    andes::smem_allocator allocator(smem, 4096);
    
    void* ptr = allocator.allocate(16);
    
    __syncthreads();

    andes_assert(ptr != nullptr, "Bad ptr\n");

    uint32_t * loads = (uint32_t *) ptr;

    for (uint i = 0; i < 4; i++){
        loads[i] = 376+threadIdx.x;

        andes_assert(loads[i] == 376+threadIdx.x, "Bad smem write\n");
    }


    //bigger test

    uint4 * to_load = (uint4 *) ptr;

    uint4 to_store = {1,2,3,4};

    to_load[0] = to_store;

    andes_assert(to_load[0].x == 1, "Bad x\n");
    andes_assert(to_load[0].y == 2, "Bad y\n");
    andes_assert(to_load[0].z == 3, "Bad z\n");
    andes_assert(to_load[0].w == 4, "Bad w\n");

    
    if (threadIdx.x == 0) {
        *result = (ptr != nullptr) ? TEST_SUCCESS : TEST_FAILURE;
    }
}

// Indirect-allocation correctness test. The executor reaches run() — and thus
// allocate() — through a function pointer (GpuTaskBase::run_direct), an
// optimization barrier across which the shared base can't be traced. This
// mirrors that: allocate is reached ONLY via a __device__ function pointer.
// Verifies concurrent allocations are 16-aligned and non-overlapping (each
// thread's write through its handed-out shared pointer survives), i.e. the
// offset-rederive allocator is correct across the indirect barrier. The
// shared-vs-generic atom INSTRUCTION selection is a codegen property proven
// separately in debug/smem_atomic_ptx_probe.cu.
using SmemAllocFn = uint8_t* (*)(andes::smem_allocator*, uint32_t);
__device__ __noinline__ uint8_t* smem_do_alloc(andes::smem_allocator* a, uint32_t sz) {
    return a->allocate(sz);
}
__device__ SmemAllocFn g_smem_alloc_fn = smem_do_alloc;

__global__ void test_indirect_alloc_kernel(int* result, uint32_t smem_size) {
    extern __shared__ uint32_t smem[];
    andes::smem_allocator allocator(smem, smem_size);

    SmemAllocFn f = g_smem_alloc_fn;                              // opaque -> real indirect call
    uint32_t* p = reinterpret_cast<uint32_t*>(f(&allocator, 16)); // 16B per thread, distinct

    bool aligned = (reinterpret_cast<uintptr_t>(p) & 15u) == 0;

    uint32_t sentinel = 0xC0DE0000u + threadIdx.x;
    p[0] = sentinel;                 // write through the handed-out shared pointer
    __syncthreads();
    bool survived = (p[0] == sentinel);  // overlapping slots would clobber this

    if (!(aligned && survived)) atomicAnd(result, 0);
}

extern "C" {

int test_smem_indirect_allocation() {
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    int one = 1;  // starts true; any failing thread clears it
    cudaMemcpy(d_result, &one, sizeof(int), cudaMemcpyHostToDevice);

    // 255 threads * 16B = 4080 + 16B header = 4096.
    test_indirect_alloc_kernel<<<1, 255, 4096>>>(d_result, 4096);
    cudaDeviceSynchronize();

    int result;
    cudaMemcpy(&result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    return result ? TEST_SUCCESS : TEST_FAILURE;
}

int test_smem_init() {
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    
    test_init_kernel<<<1, 32, 1024>>>(d_result, 1024);
    cudaDeviceSynchronize();
    
    int result;
    cudaMemcpy(&result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    
    return result;
}

int test_smem_single_allocation() {
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    
    test_single_alloc_kernel<<<1, 1, 1024>>>(d_result);
    cudaDeviceSynchronize();
    
    int result;
    cudaMemcpy(&result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    
    return result;
}

int test_smem_multiple_allocations() {
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    
    test_multiple_alloc_kernel<<<1, 1, 2048>>>(d_result);
    cudaDeviceSynchronize();
    
    int result;
    cudaMemcpy(&result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    
    return result;
}

int test_smem_allocation_alignment() {
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    
    test_alignment_kernel<<<1, 1, 2048>>>(d_result);
    cudaDeviceSynchronize();
    
    int result;
    cudaMemcpy(&result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    
    return result;
}


int test_smem_concurrent_allocations() {
    int* d_result;
    cudaMalloc(&d_result, sizeof(int));
    
    test_concurrent_alloc_kernel<<<1, 255, 4096>>>(d_result);
    cudaDeviceSynchronize();
    
    int result;
    cudaMemcpy(&result, d_result, sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_result);
    
    return result;
}

}
