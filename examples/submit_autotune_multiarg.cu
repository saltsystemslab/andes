// Multi-arg .submit_autotune() demo.
//
// Same shape as submit_autotune_demo.cu but the flow takes two scalar args
// instead of one — exercises the std::tuple<Args...> round-trip between
// the AOT side and each JIT-compiled variant.

#include <andes/andes.cuh>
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

#ifndef ANDES_AUTOTUNE_VARIANT
int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    andes::runtime rt(andes::runtime_config{}
        .max_threads_per_task(1u << 9)
        .tasks_per_queue(1000)
        .pool_blocks(100)
        .slots_per_block(64));

    const int n_in = 5;
    const int m_in = 3;
    const int expected = 10 * (n_in + m_in);   // = 80

    auto f = andes::flow(rt)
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

    return winner == expected ? 0 : 1;
}
#endif
