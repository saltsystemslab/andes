// Multi-arg .submit_autotune() demo.
//
// Same shape as submit_autotune_demo.cu but the flow takes two scalar args
// instead of one — exercises the std::tuple<Args...> round-trip between
// the AOT side and each JIT-compiled variant.

#include <andes/andes.cuh>
#include <andes/utils/global_allocator.cuh>
#include <cstdio>

struct GenRange2 {
    template<typename Context>
    __device__ andes::DIMS<1> operator()(Context&, int n, int m) const {
        // Spawn 10 subtasks; n & m are forwarded.
        return andes::DIMS<1>(10);
    }
};
struct AddTwo {
    template<typename Context>
    __device__ andes::CudaTuple<int> operator()(Context&, int x, int y) const {
        return andes::wrap(x + y);
    }
};
struct SumReducer {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

using ExecutorT = andes::Executor<andes::GpuTaskBase*>;

#ifndef ANDES_AUTOTUNE_VARIANT
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    andes::init_global_allocator(8ULL << 30, /*seed=*/42, /*print_info=*/false);
    ExecutorT* exec = ExecutorT::generate_on_device(10, 1000, 100, 64);

    const int n_in = 5;
    const int m_in = 3;
    const int expected = 10 * (n_in + m_in);   // = 80

    auto f = andes::flow(exec)
        .for_each(GenRange2{})
        .transform(AddTwo{}).block_range<1, 16>()
        .reduce(andes::ReducerWrapper<SumReducer>{})
        .finalize_with_result();

    std::printf("== submit_autotune (2 args) ==\n");
    int winner = f.submit_autotune(n_in, m_in);

    std::printf("\n== verdict ==\n");
    std::printf("  winner result = %d  (expected %d)  -> %s\n",
                winner, expected,
                winner == expected ? "PASS" : "FAIL");

    ExecutorT::free_on_device(exec);
    return winner == expected ? 0 : 1;
}
#endif
