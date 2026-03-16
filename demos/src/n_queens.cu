#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>
#include <cuda_runtime.h>
#include <stdio.h>
#include <cstdint>

using namespace andes;

template<int N>
struct n_queens_solution {
    int8_t queens[N];
    
    using my_type = n_queens_solution<N>;
    
    __host__ __device__ n_queens_solution() {
        for (int i = 0; i < N; i++) {
            queens[i] = -1;
        }
    }
    
    __device__ n_queens_solution(const my_type& filled_out, int position) {
        for (int i = 0; i < position; i++) {
            queens[i] = filled_out.queens[i];
        }
        for (int i = position; i < N; i++) {
            queens[i] = -1;
        }
    }
    
    static __device__ my_type fresh_solution() {
        return n_queens_solution();
    }
    
    __device__ bool verify(int position) const {
        int8_t compare = queens[position];
        for (int i = 0; i < position; i++) {
            int8_t old_queen = queens[i];
            int8_t diagonal_up = old_queen + (position - i);
            int8_t diagonal_down = old_queen - (position - i);
            if (old_queen == compare || diagonal_up == compare || diagonal_down == compare) {
                return false;
            }
        }
        return true;
    }
    
    static __device__ my_type extend(const my_type& filled_out, int position, int queen) {
        my_type next(filled_out, position);
        next.queens[position] = queen;
        return next;
    }
};

template<int N>
struct for_each_n_queens {
    template<typename Context, typename... Args>
    __device__ auto operator()(Context& ctx, Args... args) const {
        return DIMS<1>(N);
    }
};

template<int N>
struct play_n_queens_one_round {
    using solution = n_queens_solution<N>;
    
    template<typename Context>
    __device__ CudaTuple<solution, int> operator()(Context& ctx, solution previous_solution, int position) const {
        int my_queen_column = ctx.get_task_id();
        return wrap(solution::extend(previous_solution, position, my_queen_column), position);
    }
};

template<int N>
struct filter_valid_queens {
    using solution = n_queens_solution<N>;
    
    template<typename Context>
    __device__ bool operator()(Context& ctx, solution current_solution, int position) const {
        return current_solution.verify(position);
    }
};

template<int N>
struct increment_n_queens_round {
    using solution = n_queens_solution<N>;
    
    template<typename Context>
    __device__ CudaTuple<solution, int> operator()(Context& ctx, solution previous_solution, int position) const {
        return wrap(previous_solution, position + 1);
    }
};

template<int N>
struct solution_to_one {
    using solution = n_queens_solution<N>;
    
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, solution final_solution, int position) const {
        return wrap(1);
    }
};

struct count_solutions {
    int count = 0;
    int flag = 0;
    
    static __device__ int default_value() {
        return 0;
    }
    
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

// Compile-time for loop to build flow
template<int N, int Round>
struct build_n_queens_flow {
    template<typename FlowType>
    static auto apply(FlowType flow) {
        auto next_flow = flow
            .for_each(for_each_builder(for_each_n_queens<N>{}).may_be_empty())
            .transform(play_n_queens_one_round<N>{})
            .filter(filter_valid_queens<N>{})
            .transform(increment_n_queens_round<N>{});
        
        if constexpr (Round + 1 < N) {
            return build_n_queens_flow<N, Round + 1>::apply(next_flow);
        } else {
            return next_flow
                .transform(solution_to_one<N>{})
                .reduce(count_solutions{});
        }
    }
};

template<int N, typename ExecutorType>
auto create_n_queens_flow(ExecutorType * executor) {
    auto initial_flow = flow(executor);
    return build_n_queens_flow<N, 0>::apply(initial_flow);
}

template<int N>
void run_n_queens(FILE* csv_file = nullptr) {
    printf("\nSolving %d-queens problem...\n", N);
    
    // Initialize allocator
    andes::init_global_allocator(50ULL * 1024 * 1024 * 1024, 42);
    
    // Create CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // Create executor with memory pool
    using ExecutorType = Executor<GpuTaskBase*, TestContext>;
    const uint32_t n_queues = 20;
    const uint32_t tasks_per_queue = 4'000'000'000ULL;
    const uint64_t blocks_in_pool = 2'000'000ULL;
    const uint64_t slots_per_block = 1024;
    
    ExecutorType* executor = ExecutorType::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) {
        printf("Failed to create executor\n");
        return;
    }
    
    // Create and finalize flow
    auto queens_flow = create_n_queens_flow<N>(executor);
    auto finalized_queens = queens_flow.finalize_with_result();
    
    // Submit initial solution
    n_queens_solution<N> initial_solution;

    cudaDeviceSynchronize();
    
    // Start timing
    cudaEventRecord(start);
    
    auto handle = finalized_queens.submit(initial_solution, 0);
    
    // Launch executor
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    // Stop timing
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    auto result_opt = handle.try_get();
    int solution_count = 0;
    if (result_opt.has_value()) {
        solution_count = result_opt->template get<0>();
    }
    
    printf("Found %d solutions for %d-queens in %.3f ms\n", solution_count, N, milliseconds);
    
    // Write to CSV if file provided
    if (csv_file != nullptr) {
        fprintf(csv_file, "%d,%d,%.3f\n", N, solution_count, milliseconds);
        fflush(csv_file);
    }
    
    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    ExecutorType::free_on_device(executor);
    andes::free_global_allocator();
}

int main() {
    printf("N-Queens solver using andes flow system\n");
    
    // Open CSV file
    FILE* csv_file = fopen("n_queens_results.csv", "w");
    if (csv_file != nullptr) {
        fprintf(csv_file, "N,Solutions,Time_ms\n");
    }
    
    run_n_queens<1>(csv_file);
    run_n_queens<2>(csv_file);
    run_n_queens<3>(csv_file);
    run_n_queens<4>(csv_file);
    run_n_queens<5>(csv_file);
    run_n_queens<6>(csv_file);
    run_n_queens<7>(csv_file);
    run_n_queens<8>(csv_file);
    run_n_queens<9>(csv_file);
    run_n_queens<10>(csv_file);
    run_n_queens<11>(csv_file);
    run_n_queens<12>(csv_file);
    run_n_queens<13>(csv_file);
    run_n_queens<14>(csv_file);
    run_n_queens<15>(csv_file);
    
    // Close CSV file
    if (csv_file != nullptr) {
        fclose(csv_file);
        printf("\nResults written to n_queens_results.csv\n");
    }
    
    return 0;
}
