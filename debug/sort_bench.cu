// Sort microbenchmark: for_each(n) -> load -> .sort() -> write -> close.
// KEY64=0: uint32 keys (compare old vs new task.cuh); KEY64=1: uint64 keys.
#include <andes/andes.cuh>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <chrono>
#ifndef KEY64
#define KEY64 0
#endif
using K = std::conditional_t<KEY64, uint64_t, uint32_t>;
using namespace andes;

struct Spawn { template <class C> __device__ DIMS<1> operator()(C&, const K*, K*, uint64_t n) const { return DIMS<1>(n); } };
struct Load  { template <class C> __device__ CudaTuple<K> operator()(C& c, const K* in, K*, uint64_t) const { return wrap(in[c.get_task_id()]); } };
struct Write { K* out; template <class C> __device__ CudaTuple<> operator()(C&, uint64_t pos, K k) const { out[pos] = k; return wrap(); } };

int main() {
    andes::runtime rt;
    for (uint64_t n : {1ull << 20, 1ull << 24, 1ull << 27}) {
        std::vector<K> h(n);
        uint64_t z = 88172645463325252ull;
        for (auto& v : h) { z ^= z << 13; z ^= z >> 7; z ^= z << 17; v = (K)z; }
        K *din, *dout; cudaMalloc(&din, n * sizeof(K)); cudaMalloc(&dout, n * sizeof(K));
        cudaMemcpy(din, h.data(), n * sizeof(K), cudaMemcpyHostToDevice);
        std::vector<double> ms;
        for (int rep = 0; rep < 12; ++rep) {
            auto f = flow(rt).for_each(Spawn{}).transform(Load{}).sort().transform(Write{dout}).close().finalize();
            f.submit((const K*)din, dout, n);
            cudaDeviceSynchronize();
            auto t0 = std::chrono::steady_clock::now();
            rt.launch_tasks();
            auto t1 = std::chrono::steady_clock::now();
            if (rep >= 2) ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::vector<K> o(n); cudaMemcpy(o.data(), dout, n * sizeof(K), cudaMemcpyDeviceToHost);
        std::sort(h.begin(), h.end());
        const bool ok = (o == h);
        std::sort(ms.begin(), ms.end());
        std::printf("SORTBENCH key=%d n=%llu median_ms=%.3f min_ms=%.3f %s\n", (int)(8 * sizeof(K)),
                    (unsigned long long)n, ms[ms.size() / 2], ms[0], ok ? "OK" : "WRONG");
        cudaFree(din); cudaFree(dout);
    }
}
