// Sort scale test, included by sort_scale_wrapper.cu (default kernels) and
// sort_scale_big_wrapper.cu (-DANDES_SORT_BIG_MIN lowered: the 64-bit-count BIG
// kernels at any n). SCALE_NS names the functor namespace so the two TUs never
// instantiate the same flow.
//
// Keys: pi is a bijection on [0, n) (an xorshift-multiply bijection on [0, 2^k),
// cycle-walked into [0, n)); task i's key is pi(i) >> 1. So the key multiset is
// {floor(j / 2) : j < n} and sorted position p must hold p >> 1. The downstream
// stage checks that and sets bit p of a coverage bitmap; afterwards every bit
// [0, n) must be set (no dropped or duplicated positions). No n-sized output array.

#include <andes/andes.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>

using SortScaleExecutor = andes::Executor<andes::GpuTaskBase*, 256>;
/// One allocator + executor for the whole binary (defined in sort_scale_wrapper.cu);
/// nullptr if the GPU lacks the memory (then nothing was booted).
SortScaleExecutor* sort_scale_executor(uint64_t pool_bytes, uint64_t extra_bytes);

namespace SCALE_NS {

using TestExecutor = SortScaleExecutor;

struct Perm {
    uint64_t n, mask;
    uint32_t k;
    __device__ uint64_t mix(uint64_t x) const {
        x ^= x >> (k / 2 + 1); x = (x * 0x9E3779B97F4A7C15ull) & mask;
        x ^= x >> (k / 3 + 1); x = (x * 0xBF58476D1CE4E5B9ull) & mask;
        x ^= x >> (k / 2 + 1);
        return x;
    }
    __device__ uint64_t operator()(uint64_t i) const {
        uint64_t x = i;
        do { x = mix(x); } while (x >= n);      // cycle walking: a bijection on [0, n)
        return x;
    }
};
inline Perm make_perm(uint64_t n) {
    uint32_t k = 1;
    while ((1ull << k) < n) ++k;
    return Perm{n, (k >= 64 ? ~0ull : ((1ull << k) - 1ull)), k};
}

struct Spawn {
    uint64_t n;
    template <class C> __device__ andes::DIMS<1> operator()(C&) const { return andes::DIMS<1>(n); }
};
struct MakeKey {
    Perm pi;
    template <class C> __device__ andes::CudaTuple<uint32_t> operator()(C& c) const {
        return andes::wrap((uint32_t)(pi(c.get_task_id()) >> 1));
    }
};
struct Check {
    unsigned int* bits; unsigned long long* bad;
    template <class C> __device__ andes::CudaTuple<> operator()(C&, uint64_t pos, uint32_t key) const {
        if (key != (uint32_t)(pos >> 1)) atomicAdd(bad, 1ull);
        const uint64_t w = pos >> 5;
        const unsigned active = __activemask();
        const unsigned peers = __match_any_sync(active, w);
        const unsigned m = __reduce_or_sync(peers, 1u << (uint32_t)(pos & 31u));
        if ((uint32_t)(__ffs(peers) - 1) == (threadIdx.x & 31u)) atomicOr(&bits[w], m);
        return andes::wrap();
    }
};

__global__ void count_unset(const unsigned int* bits, uint64_t n, unsigned long long* missing) {
    const uint64_t words = (n + 31) / 32;
    unsigned long long local = 0;
    for (uint64_t w = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; w < words; w += (uint64_t)gridDim.x * blockDim.x) {
        const uint32_t valid = (w + 1) * 32 <= n ? 0xffffffffu : ((1u << (uint32_t)(n - w * 32)) - 1u);
        local += __popc(valid & ~bits[w]) + __popc(bits[w] & ~valid);
    }
    if (local) atomicAdd(missing, local);
}

/// 0 = PASS, >0 = mismatches + missing positions, -1 = error, -2 = skipped (not enough GPU memory).
inline int run(uint64_t n, uint64_t pool_bytes, const char* label) {
    TestExecutor* e = sort_scale_executor(pool_bytes, n / 8 + (4ull << 30));
    if (!e) { fprintf(stderr, "%s: not enough GPU memory for a %.1f GB pool: skipped\n", label, pool_bytes / 1e9); return -2; }
    unsigned int* bits = nullptr; unsigned long long* cnt = nullptr;
    if (cudaMalloc(&bits, (n + 31) / 32 * 4) != cudaSuccess || cudaMalloc(&cnt, 16) != cudaSuccess) return -1;
    cudaMemset(bits, 0, (n + 31) / 32 * 4);
    cudaMemset(cnt, 0, 16);
    auto f = andes::flow(e).for_each(Spawn{n}).transform(MakeKey{make_perm(n)}).sort()
                 .transform(Check{bits, cnt}).finalize();
    f.submit();
    cudaDeviceSynchronize();
    const auto t0 = std::chrono::steady_clock::now();
    e->launch_tasks();
    cudaError_t err = cudaDeviceSynchronize();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (err != cudaSuccess) { fprintf(stderr, "%s: CUDA error %s\n", label, cudaGetErrorString(err)); return -1; }
    count_unset<<<1024, 256>>>(bits, n, cnt + 1);
    cudaDeviceSynchronize();
    unsigned long long h[2] = {0, 0};
    cudaMemcpy(h, cnt, 16, cudaMemcpyDeviceToHost);
    printf("%s: n=%llu  %.1f ms  (%.2f Gkeys/s, incl. key generation + check)  wrong keys=%llu  bad positions=%llu\n",
           label, (unsigned long long)n, ms, n / ms / 1e6, h[0], h[1]);
    cudaFree(bits); cudaFree(cnt);
    return (int)((h[0] + h[1]) > 0x7fffffff ? 0x7fffffff : (h[0] + h[1]));
}

}  // namespace SCALE_NS
