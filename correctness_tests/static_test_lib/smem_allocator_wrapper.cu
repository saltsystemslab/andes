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
    
    andes_assert(smem[0] == 16, "Rounded up init");
    andes_assert(smem[1] == smem_size, "Bad init size read");

    if (threadIdx.x == 0) {
        *result = (smem[1] == smem_size && smem[0] == 16) ? TEST_SUCCESS : TEST_FAILURE;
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

extern "C" {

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
