// N-Queens using andes flow API with bitboard representation
// Combines CudaSTF optimizations (pre-filtered for_each, 3-level early leaf)
// with bitboard O(1) validity checking.

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>
#include <cuda_runtime.h>
#include <stdio.h>

using namespace andes;

template<int N>
struct state {
    int cur, left, right, multiplier;

    __host__ __device__ state() : cur(0), left(0), right(0), multiplier(1) {}
    __host__ __device__ state(int c, int l, int r, int m) : cur(c), left(l), right(r), multiplier(m) {}

    __device__ int valid_positions() const {
        const int mask = (1 << N) - 1;
        int result;
        asm("lop3.b32 %0, %1, %2, %3, 0x1;" : "=r"(result) : "r"(cur), "r"(left), "r"(right));
        return result & mask;
    }

    __device__ state place(int pos, int mult) const {
        int m = (cur == 0) ? mult : multiplier;
        return state(cur | pos, (left | pos) << 1, (right | pos) >> 1, m);
    }
};

template<int N>
struct for_each_valid {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, state<N> s, int round) const {
        int valid = s.valid_positions();
        if (round == 0 && N > 1) {
            int limit = (N % 2 == 0) ? (N / 2) : (N / 2 + 1);
            valid &= (1 << limit) - 1;
        }
        return DIMS<1>(__popc(valid));
    }
};

template<int N>
struct place_queen {
    template<typename Context>
    __device__ CudaTuple<state<N>, int> operator()(Context& ctx, state<N> s, int round) const {
        int tid = ctx.get_task_id();
        int valid = s.valid_positions();

        if (round == 0 && N > 1) {
            int limit = (N % 2 == 0) ? (N / 2) : (N / 2 + 1);
            valid &= (1 << limit) - 1;
        }

        // Extract tid-th set bit
        int pos = 0;
        for (int i = 0; i < tid; i++) {
            pos = valid & (-valid);
            valid -= pos;
        }
        pos = valid & (-valid);

        int mult = 1;
        if (round == 0 && N > 1) {
            int col = __ffs(pos) - 1;
            mult = (col < N / 2) ? 2 : 1;
        }

        return wrap(s.place(pos, mult), round + 1);
    }
};

template<int N>
struct count_leaf {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, state<N> s, int round) const {
        // 3-level early leaf
        if (round == N - 3) {
            int total = 0;
            int v2 = s.valid_positions();
            while (v2) {
                int p2 = v2 & (-v2); v2 -= p2;
                state<N> s2 = s.place(p2, s.multiplier);
                int v1 = s2.valid_positions();
                while (v1) {
                    int p1 = v1 & (-v1); v1 -= p1;
                    state<N> s1 = s2.place(p1, s2.multiplier);
                    total += __popc(s1.valid_positions());
                }
            }
            return wrap(total * s.multiplier);
        }
        if (round == N - 2) {
            int total = 0;
            int v = s.valid_positions();
            while (v) {
                int p = v & (-v); v -= p;
                state<N> s1 = s.place(p, s.multiplier);
                total += __popc(s1.valid_positions());
            }
            return wrap(total * s.multiplier);
        }
        return wrap(__popc(s.valid_positions()) * s.multiplier);
    }
};

struct count_solutions {
    int count = 0;
    unsigned int flag = 0;
    static __device__ int default_value() { return 0; }
    template<typename Context>
    __device__ int operator()(Context& ctx, int value) { return atomicAdd(&count, value); }
    __device__ bool try_finalize() { return atomicCAS(&flag, 0u, 1u) == 0; }
    __device__ int get_result() const { return count; }
};

template<int N, int Round>
struct build_flow {
    template<typename FlowType>
    static auto apply(FlowType f) {
        auto next = f
            .for_each(for_each_builder(for_each_valid<N>{}).may_be_empty())
            .transform(place_queen<N>{});

        if constexpr (Round + 1 < N - 3) {
            return build_flow<N, Round + 1>::apply(next);
        } else {
            return next.transform(count_leaf<N>{}).reduce(count_solutions{});
        }
    }
};

template<int N>
void run(FILE* csv = nullptr) {
    printf("\nSolving %d-queens...\n", N);
    init_global_allocator(55ULL * 1024 * 1024 * 1024, 42);

    using Exec = Executor<GpuTaskBase*, TestContext>;
    auto* executor = Exec::generate_on_device(20, 4'000'000'000ULL, 2'000'000ULL, 1024);
    if (!executor) { printf("Failed\n"); return; }

    auto finalized = build_flow<N, 0>::apply(flow(executor)).finalize_with_result();

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    cudaEventRecord(start);
    auto handle = finalized.submit(state<N>(), 0);
    executor->launch_tasks();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    int solutions = 0;
    auto r = handle.try_get();
    if (r.has_value()) solutions = r->template get<0>();

    printf("Found %d solutions for %d-queens in %.3f ms\n", solutions, N, ms);
    if (csv) fprintf(csv, "%d,%d,%.3f\n", N, solutions, ms);

    cudaEventDestroy(start); cudaEventDestroy(stop);
    Exec::free_on_device(executor);
    andes::free_global_allocator();
}

int main() {
    FILE* csv = fopen("n_queens_board_results.csv", "w");
    if (csv) fprintf(csv, "N,Solutions,Time_ms\n");

    run<8>(csv);
    run<10>(csv);
    run<12>(csv);
    run<14>(csv);
    run<15>(csv);

    if (csv) { fclose(csv); printf("\nResults written\n"); }
    return 0;
}
