#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>
#include <cuda_runtime.h>
#include <stdio.h>

using namespace andes;

template<int N>
struct bitboard_state {
    int cur;        // columns occupied
    int left;       // left diagonals occupied
    int right;      // right diagonals occupied
    int multiplier; // symmetry multiplier (1 or 2)
    
    __host__ __device__ bitboard_state() : cur(0), left(0), right(0), multiplier(1) {}
    __host__ __device__ bitboard_state(int c, int l, int r, int m) : cur(c), left(l), right(r), multiplier(m) {}
    
    __device__ int valid_positions() const {
        const int last = (1 << N) - 1;
        int result;
        // lop3.b32 with truth table 0x1 computes: ~cur & ~left & ~right
        asm("lop3.b32 %0, %1, %2, %3, 0x1;" : "=r"(result) : "r"(cur), "r"(left), "r"(right));
        return result & last;
    }
    
    __device__ bitboard_state place_queen(int pos, int mult) const {
        // Set multiplier on first queen placement
        int new_mult = (cur == 0) ? mult : multiplier;
        return bitboard_state(cur | pos, (left | pos) << 1, (right | pos) >> 1, new_mult);
    }
    
    __device__ bool is_complete() const {
        const int last = (1 << N) - 1;
        return cur == last;
    }
};

template<int N>
struct spawn_initial_states {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, int dummy) const {
        // For even N: 1 initial state (empty board)
        // For odd N: 2 initial states (empty board + middle column)
        if constexpr (N % 2 == 0 || N == 1) {
            return DIMS<1>(1);
        } else {
            return DIMS<1>(2);
        }
    }
};

template<int N>
struct extract_initial_state {
    template<typename Context>
    __device__ CudaTuple<bitboard_state<N>, int> operator()(Context& ctx, int dummy) const {
        int tid = ctx.get_task_id();
        
        if (tid == 0) {
            return wrap(bitboard_state<N>(), 0);
        } else {
            // Second state (odd N only): middle column, round 1
            int middle_bit = 1 << (N / 2);
            bitboard_state<N> middle_start = bitboard_state<N>().place_queen(middle_bit);
            return wrap(middle_start, 1);
        }
    }
};

template<int N>
struct for_each_valid_position {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, bitboard_state<N> state, int round) const {
        int valid = state.valid_positions();
        
        // On first row: only explore up to and including middle column
        if (round == 0 && N > 1) {
            int half = N / 2;
            // For even N: explore 0 to half-1
            // For odd N: explore 0 to half (including middle)
            int limit = (N % 2 == 0) ? half : (half + 1);
            int mask = (1 << limit) - 1;
            valid &= mask;
        }
        
        return DIMS<1>(__popc(valid));
    }
};

template<int N>
struct place_queen_at_position {
    template<typename Context>
    __device__ CudaTuple<bitboard_state<N>, int> operator()(Context& ctx, bitboard_state<N> state, int pos) const {
        int valid = state.valid_positions();
        int tid = ctx.get_task_id();
        int round = pos;
        
        // Apply same mask as for_each
        if (round == 0 && N > 1) {
            int half = N / 2;
            int limit = (N % 2 == 0) ? half : (half + 1);
            int mask = (1 << limit) - 1;
            valid &= mask;
        }
        
        // Extract the tid-th valid position
        int count = 0;
        int selected_pos = 0;
        while (valid) {
            int p = valid & (-valid);
            valid -= p;
            if (count == tid) {
                selected_pos = p;
                break;
            }
            count++;
        }
        
        // Determine multiplier for first queen placement
        int multiplier = 1;
        if (round == 0 && N > 1) {
            int col = __ffs(selected_pos) - 1;
            int half = N / 2;
            // Columns 0 to half-1: multiplier = 2
            // Column half (middle for odd N): multiplier = 1
            multiplier = (col < half) ? 2 : 1;
        }
        
        return wrap(state.place_queen(selected_pos, multiplier), round);
    }
};

template<int N>
struct increment_round {
    template<typename Context>
    __device__ CudaTuple<bitboard_state<N>, int> operator()(Context& ctx, bitboard_state<N> state, int round) const {
        return wrap(state, round + 1);
    }
};

template<int N>
struct state_to_count {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, bitboard_state<N> state, int round) const {
        // Three-level early leaf: at N-3, count last 3 rows serially.
        // This avoids spawning tasks for the densest levels of the tree.
        if (round == N - 3) {
            int total = 0;
            int valid_n3 = state.valid_positions();
            while (valid_n3) {
                int p3 = valid_n3 & (-valid_n3);
                valid_n3 -= p3;
                bitboard_state<N> s2 = state.place_queen(p3, state.multiplier);

                int valid_n2 = s2.valid_positions();
                while (valid_n2) {
                    int p2 = valid_n2 & (-valid_n2);
                    valid_n2 -= p2;
                    bitboard_state<N> s1 = s2.place_queen(p2, s2.multiplier);

                    total += __popc(s1.valid_positions());
                }
            }
            return wrap(total * state.multiplier);
        }

        // Two-level early leaf: at N-2, count last 2 rows
        if (round == N - 2) {
            int total = 0;
            int valid_n2 = state.valid_positions();
            while (valid_n2) {
                int p = valid_n2 & (-valid_n2);
                valid_n2 -= p;
                bitboard_state<N> next = state.place_queen(p, state.multiplier);
                total += __popc(next.valid_positions());
            }
            return wrap(total * state.multiplier);
        }
        
        // Single-level early leaf: at N-1, count last row
        int valid = state.valid_positions();
        int count = __popc(valid);
        return wrap(count * state.multiplier);
    }
};

struct count_solutions {
    int count = 0;
    unsigned int flag = 0;
    
    static __device__ int default_value() { return 0; }
    
    template<typename Context>
    __device__ int operator()(Context& ctx, int value) {
        return atomicAdd(&count, value);
    }
    
    __device__ bool try_finalize() {
        return atomicCAS(&flag, 0u, 1u) == 0;
    }
    
    __device__ int get_result() const {
        return count;
    }
};

// Compile-time flow builder
template<int N, int Round>
struct build_bitboard_flow {
    template<typename FlowType>
    static auto apply(FlowType flow) {
        auto next = flow
            .for_each(for_each_builder(for_each_valid_position<N>{}).may_be_empty())
            .transform(place_queen_at_position<N>{})
            .transform(increment_round<N>{});
        
        if constexpr (Round + 1 < N - 3) {
            return build_bitboard_flow<N, Round + 1>::apply(next);
        } else {
            return next.transform(state_to_count<N>{}).reduce(count_solutions{});
        }
    }
};


template<int N,typename ExecutorType>
auto create_bitboard_flow(ExecutorType * executor) {
    // Simple flow without initial state spawning
    return build_bitboard_flow<N, 0>::apply(flow(executor));
}

template<int N>
void run_bitboard_n_queens(FILE* csv_file = nullptr) {
    printf("\nSolving %d-queens problem (bitboard)...\n", N);
    
    init_global_allocator(55ULL * 1024 * 1024 * 1024, 42);
    
    using ExecutorType = Executor<GpuTaskBase*, TestContext>;
    const uint32_t n_queues = 20;
    const uint32_t tasks_per_queue = 4'000'000'000ULL;
    const uint64_t blocks_in_pool = 2'000'000ULL;
    const uint64_t slots_per_block = 1024;
    
    auto executor = ExecutorType::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);

    if (executor == nullptr) {
        printf("Failed to create executor\n");
        return;
    }

    auto finalized = create_bitboard_flow<N>(executor).finalize_with_result();
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    auto handle = finalized.submit(bitboard_state<N>(), 0);
    executor->launch_tasks();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    auto result_opt = handle.try_get();
    int solution_count = 0;
    if (result_opt.has_value()) {
        solution_count = result_opt->template get<0>();
    }
    
    // No need to multiply - multiplier already applied per solution
    
    printf("Found %d solutions for %d-queens in %.3f ms\n", solution_count, N, milliseconds);
    
    if (csv_file) {
        fprintf(csv_file, "%d,%d,%.3f\n", N, solution_count, milliseconds);
    }
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    
    ExecutorType::free_on_device(executor);
    andes::free_global_allocator();
}

int main() {
    FILE* csv_file = fopen("n_queens_bitboard_results.csv", "w");
    if (csv_file) {
        fprintf(csv_file, "N,Solutions,Time_ms\n");
    }
    
    run_bitboard_n_queens<1>(csv_file);
    run_bitboard_n_queens<4>(csv_file);
    run_bitboard_n_queens<8>(csv_file);
    run_bitboard_n_queens<10>(csv_file);
    run_bitboard_n_queens<12>(csv_file);
    run_bitboard_n_queens<14>(csv_file);
    run_bitboard_n_queens<15>(csv_file);
    
    if (csv_file) {
        fclose(csv_file);
        printf("\nResults written to n_queens_bitboard_results.csv\n");
    }
    
    return 0;
}
