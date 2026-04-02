// N-Queens wavefront using andes flow API
// Each round: for_each over current frontier size, each task expands one board
// state into all valid columns via atomicAdd into output buffer. close() between rounds.

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>
#include <cuda_runtime.h>
#include <stdio.h>

using namespace andes;

template<int N>
struct bitboard {
    int cur, left, right;

    __host__ __device__ bitboard() : cur(0), left(0), right(0) {}
    __host__ __device__ bitboard(int c, int l, int r) : cur(c), left(l), right(r) {}

    __device__ int valid_positions() const {
        const int mask = (1 << N) - 1;
        int result;
        asm("lop3.b32 %0, %1, %2, %3, 0x1;" : "=r"(result) : "r"(cur), "r"(left), "r"(right));
        return result & mask;
    }

    __device__ bitboard place(int pos) const {
        return bitboard(cur | pos, (left | pos) << 1, (right | pos) >> 1);
    }
};

// Shared device buffers for ping-pong frontiers
template<int N>
struct buffers {
    bitboard<N>* a;
    bitboard<N>* b;
    int* size_a;
    int* size_b;
    int* solution_count;
    int buf_cap;
};

template<int N>
__device__ buffers<N> d_bufs;

constexpr int GRAIN = 128;
constexpr int ROWS_PER_STEP = 3;  // expand 3 rows per wavefront step

// for_each: return number of chunks
template<int N>
struct frontier_size {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, int round) const {
        int* sz = (round % 2 == 0) ? d_bufs<N>.size_a : d_bufs<N>.size_b;
        return DIMS<1>((*sz + GRAIN - 1) / GRAIN);
    }
};

// Recursively expand one state through multiple rows, writing leaves to output
template<int N>
__device__ void expand_multi_row(bitboard<N> s, int row, int rows_left,
                                  bitboard<N>* out, int* out_size) {
    int valid = s.valid_positions();
    if (rows_left <= 1 || row >= N - 3) {
        // Write current state to output
        while (valid) {
            int pos = valid & (-valid); valid -= pos;
            int idx = atomicAdd(out_size, 1);
            out[idx] = s.place(pos);
        }
        return;
    }
    // Recurse: place queen and expand next row
    while (valid) {
        int pos = valid & (-valid); valid -= pos;
        expand_multi_row<N>(s.place(pos), row + 1, rows_left - 1, out, out_size);
    }
}

// transform: each task expands GRAIN board states through ROWS_PER_STEP rows
template<int N>
struct expand_one {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int round) const {
        int tid = ctx.get_task_id();

        bitboard<N>* in  = (round % 2 == 0) ? d_bufs<N>.a : d_bufs<N>.b;
        bitboard<N>* out = (round % 2 == 0) ? d_bufs<N>.b : d_bufs<N>.a;
        int* out_size     = (round % 2 == 0) ? d_bufs<N>.size_b : d_bufs<N>.size_a;
        int  in_size      = *((round % 2 == 0) ? d_bufs<N>.size_a : d_bufs<N>.size_b);

        int start = tid * GRAIN;
        int end = start + GRAIN;
        if (end > in_size) end = in_size;

        for (int i = start; i < end; i++) {
            expand_multi_row<N>(in[i], round, ROWS_PER_STEP, out, out_size);
        }

        return wrap(round + ROWS_PER_STEP);
    }
};

// Reset output buffer size before each round
template<int N>
struct reset_output {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int round) const {
        int* out_size = (round % 2 == 0) ? d_bufs<N>.size_b : d_bufs<N>.size_a;
        *out_size = 0;
        return wrap(round);
    }
};

// Final count: for_each over last frontier, each task counts solutions from its state
template<int N>
struct frontier_size_final {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, int round) const {
        int* sz = (round % 2 == 0) ? d_bufs<N>.size_a : d_bufs<N>.size_b;
        return DIMS<1>((*sz + GRAIN - 1) / GRAIN);
    }
};

template<int N>
struct count_from_state {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int round) const {
        int tid = ctx.get_task_id();
        bitboard<N>* buf = (round % 2 == 0) ? d_bufs<N>.a : d_bufs<N>.b;
        int buf_size = *((round % 2 == 0) ? d_bufs<N>.size_a : d_bufs<N>.size_b);

        int start = tid * GRAIN;
        int end = start + GRAIN;
        if (end > buf_size) end = buf_size;

        int total = 0;
        for (int i = start; i < end; i++) {
            bitboard<N> s = buf[i];

            if (round == N - 3) {
                int v2 = s.valid_positions();
                while (v2) {
                    int p2 = v2 & (-v2); v2 -= p2;
                    bitboard<N> s2 = s.place(p2);
                    int v1 = s2.valid_positions();
                    while (v1) {
                        int p1 = v1 & (-v1); v1 -= p1;
                        bitboard<N> s1 = s2.place(p1);
                        total += __popc(s1.valid_positions());
                    }
                }
            } else if (round == N - 2) {
                int v = s.valid_positions();
                while (v) {
                    int p = v & (-v); v -= p;
                    bitboard<N> s1 = s.place(p);
                    total += __popc(s1.valid_positions());
                }
            } else {
                total += __popc(s.valid_positions());
            }
        }

        return wrap(total);
    }
};

struct sum_solutions {
    int count = 0;
    unsigned int flag = 0;
    static __device__ int default_value() { return 0; }
    template<typename Context>
    __device__ int operator()(Context& ctx, int value) { return atomicAdd(&count, value); }
    __device__ bool try_finalize() { return atomicCAS(&flag, 0u, 1u) == 0; }
    __device__ int get_result() const { return count; }
};

// Build: reset → for_each(frontier_size) → expand → close, repeated every ROWS_PER_STEP rows
template<int N, int Round>
struct build_wavefront {
    template<typename FlowType>
    static auto apply(FlowType f) {
        auto next = f
            .transform(reset_output<N>{})
            .for_each(for_each_builder(frontier_size<N>{}).may_be_empty())
            .transform(expand_one<N>{});

        if constexpr (Round + ROWS_PER_STEP < N - 3) {
            return build_wavefront<N, Round + ROWS_PER_STEP>::apply(next.close());
        } else {
            return next.close()
                .for_each(for_each_builder(frontier_size_final<N>{}).may_be_empty())
                .transform(count_from_state<N>{})
                .reduce(sum_solutions{});
        }
    }
};

template<int N>
void run(FILE* csv = nullptr) {
    printf("\nSolving %d-queens (wavefront)...\n", N);
    init_global_allocator(55ULL * 1024 * 1024 * 1024, 42);

    using Exec = Executor<GpuTaskBase*, TestContext>;
    auto* executor = Exec::generate_on_device(32, 4'000'000'000ULL, 2'000'000ULL, 1024);
    if (!executor) { printf("Failed\n"); return; }

    // Allocate ping-pong buffers
    constexpr int buf_cap = (N <= 10) ? 1000000 : 50000000;
    buffers<N> bufs;
    bufs.buf_cap = buf_cap;
    cudaMalloc(&bufs.a, buf_cap * sizeof(bitboard<N>));
    cudaMalloc(&bufs.b, buf_cap * sizeof(bitboard<N>));
    cudaMalloc(&bufs.size_a, sizeof(int));
    cudaMalloc(&bufs.size_b, sizeof(int));
    cudaMalloc(&bufs.solution_count, sizeof(int));

    // Seed: one empty board in buffer a, size_a = 1
    bitboard<N> empty;
    cudaMemcpy(bufs.a, &empty, sizeof(bitboard<N>), cudaMemcpyHostToDevice);
    int one = 1;
    cudaMemcpy(bufs.size_a, &one, sizeof(int), cudaMemcpyHostToDevice);
    int zero = 0;
    cudaMemcpy(bufs.size_b, &zero, sizeof(int), cudaMemcpyHostToDevice);

    cudaMemcpyToSymbol(d_bufs<N>, &bufs, sizeof(buffers<N>));
    cudaDeviceSynchronize();

    auto finalized = build_wavefront<N, 0>::apply(flow(executor)).finalize_with_result();

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    cudaEventRecord(start);
    auto handle = finalized.submit(0); // round = 0
    executor->launch_tasks();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    int solutions = 0;
    auto r = handle.try_get();
    if (r.has_value()) solutions = r->template get<0>();

    // No symmetry — full count
    printf("Found %d solutions for %d-queens in %.3f ms\n", solutions, N, ms);
    if (csv) fprintf(csv, "%d,%d,%.3f\n", N, solutions, ms);

    cudaFree(bufs.a); cudaFree(bufs.b);
    cudaFree(bufs.size_a); cudaFree(bufs.size_b);
    cudaFree(bufs.solution_count);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    Exec::free_on_device(executor);
    andes::free_global_allocator();
}

int main() {
    FILE* csv = fopen("n_queens_wavefront_results.csv", "w");
    if (csv) fprintf(csv, "N,Solutions,Time_ms\n");

    // run<8>(csv);
    // run<10>(csv);
    // run<12>(csv);
    // run<14>(csv);
    run<15>(csv);

    if (csv) { fclose(csv); printf("\nResults written\n"); }
    return 0;
}
