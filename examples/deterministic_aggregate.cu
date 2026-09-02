// deterministic_aggregate() — collect one element per task into a run-to-run
// STABLE (ordered) vector, unlike aggregate() whose order is nondeterministic.
// A downstream transform reads the result vector via vec->size() / (*vec)[i].
//
// Based on the deterministic_aggregate correctness suite.
#include <andes/andes.cuh>
#include <cstdio>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

// Reads the aggregated vector on-device and reports its size via a side buffer.
struct ReportVector {
    uint64_t* out_size;
    template<typename Ctx, typename V>
    __device__ CudaTuple<int> operator()(Ctx& ctx, V* vec) const {
        *out_size = vec->size();
        return wrap(0);
    }
};

int main() {
    scoped_runtime rt(8ULL << 30);
    auto* exec = Exec::generate_on_device(20, 1 << 15, 2048, 256);

    uint64_t* d_size = nullptr;
    cudaMalloc(&d_size, sizeof(uint64_t));

    const int N = 1000;
    auto handle = flow(exec)
        .for_each([] __device__ (auto& ctx, int) { return DIMS<1>(N); })
        .deterministic_aggregate([] __device__ (auto& ctx, int) -> int {
            return static_cast<int>(ctx.get_task_id()) * 2;   // element per task
        })
        .transform(ReportVector{d_size})
        .finalize_with_result()
        .submit(0);
    exec->launch_tasks();
    cudaDeviceSynchronize();
    (void)handle.get();

    uint64_t n = 0;
    cudaMemcpy(&n, d_size, sizeof(n), cudaMemcpyDeviceToHost);
    std::printf("deterministic_aggregate: collected %llu elements (expected %d)\n",
                (unsigned long long)n, N);

    cudaFree(d_size);
    // scoped_runtime owns the executor; no manual free (would double-free).
    return (n == static_cast<uint64_t>(N)) ? 0 : 1;
}
