#include <andes/andes.cuh>
#include <cuda_runtime.h>
#include <stdio.h>

using namespace andes;

template<int N>
struct bitboard_state {
    int cur, left, right, multiplier;

    __host__ __device__ bitboard_state() : cur(0), left(0), right(0), multiplier(1) {}
    __host__ __device__ bitboard_state(int c, int l, int r, int m) : cur(c), left(l), right(r), multiplier(m) {}

    __device__ int valid_positions() const {
        const int last = (1 << N) - 1;
        int result;
        asm("lop3.b32 %0, %1, %2, %3, 0x1;" : "=r"(result) : "r"(cur), "r"(left), "r"(right));
        return result & last;
    }

    __device__ bitboard_state place_queen(int pos, int mult) const {
        int new_mult = (cur == 0) ? mult : multiplier;
        return bitboard_state(cur | pos, (left | pos) << 1, (right | pos) >> 1, new_mult);
    }
};

__device__ int d_solution_count;

template<int N>
struct NQueensFrontier {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, bitboard_state<N> state, int round) {
        // Leaf: count last 3 rows inline
        if (round >= N - 3) {
            int total = 0;
            if (round == N - 3) {
                int v3 = state.valid_positions();
                while (v3) {
                    int p3 = v3 & (-v3); v3 -= p3;
                    bitboard_state<N> s2 = state.place_queen(p3, state.multiplier);
                    int v2 = s2.valid_positions();
                    while (v2) {
                        int p2 = v2 & (-v2); v2 -= p2;
                        bitboard_state<N> s1 = s2.place_queen(p2, s2.multiplier);
                        total += __popc(s1.valid_positions());
                    }
                }
            } else if (round == N - 2) {
                int v2 = state.valid_positions();
                while (v2) {
                    int p = v2 & (-v2); v2 -= p;
                    bitboard_state<N> next = state.place_queen(p, state.multiplier);
                    total += __popc(next.valid_positions());
                }
            } else {
                total = __popc(state.valid_positions());
            }
            atomicAdd(&d_solution_count, total * state.multiplier);
            ctx.kill_task();
            return wrap();
        }

        int valid = state.valid_positions();

        // First row: symmetry — only explore up to middle column
        if (round == 0 && N > 1) {
            int half = N / 2;
            int limit = (N % 2 == 0) ? half : (half + 1);
            valid &= (1 << limit) - 1;
        }

        int n_children = __popc(valid);
        if (n_children > 0) {
            uint32_t base = ctx.reserve(n_children);
            int idx = 0;
            while (valid) {
                int p = valid & (-valid);
                valid -= p;

                int mult = 1;
                if (round == 0 && N > 1) {
                    int col = __ffs(p) - 1;
                    mult = (col < N / 2) ? 2 : 1;
                }

                bitboard_state<N> child = state.place_queen(p, mult);
                ctx.write(base + idx, child, round + 1);
                idx++;
            }
        }

        ctx.kill_task();
        return wrap();
    }
};

template<int N>
struct NQueensCapacity {
    __device__ uint32_t operator()(bitboard_state<N> state, int round) {
        // Upper bound: at most N^(N/2) entries, but practically much less.
        // Use a generous fixed size.
        return 32 * 1024 * 1024;
    }
};

template<int N>
void run_n_queens_frontier() {
    printf("\nSolving %d-queens (frontier)...\n", N);

    init_global_allocator(30ULL * 1024 * 1024 * 1024, 42);

    using ExecutorType = Executor<GpuTaskBase*, TestContext>;
    auto* executor = ExecutorType::generate_on_device(32, 100'000'000, 500'000ULL, 1024, 128);
    cudaDeviceSynchronize();

    int zero = 0;
    cudaMemcpyToSymbol(d_solution_count, &zero, sizeof(int));

    auto f = flow(executor)
        .frontier(NQueensFrontier<N>{}, NQueensCapacity<N>{})
        .finalize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    f.submit(bitboard_state<N>(), 0);

    cudaDeviceSynchronize();
    cudaEventRecord(start);
    executor->launch_tasks();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    int count = 0;
    cudaMemcpyFromSymbol(&count, d_solution_count, sizeof(int));

    printf("Found %d solutions for %d-queens in %.3f ms\n", count, N, ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    ExecutorType::free_on_device(executor);
    andes::free_global_allocator();
}

int main() {
    run_n_queens_frontier<1>();
    run_n_queens_frontier<4>();
    run_n_queens_frontier<8>();
    run_n_queens_frontier<10>();
    run_n_queens_frontier<12>();
    run_n_queens_frontier<14>();
    run_n_queens_frontier<15>();
    return 0;
}
