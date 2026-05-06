#ifndef TASK_EXECUTOR_WRAPPER_H
#define TASK_EXECUTOR_WRAPPER_H

#include <cstdint>

#define TEST_SUCCESS 1
#define TEST_FAILURE 0

// Forward declaration
namespace andes {
    struct GpuTaskBase;
    
    template <typename Task, template<typename, typename, typename> class Context, uint32_t BLOCK_SIZE>
    class Executor;
    
    template <typename Executor, typename TaskType, typename smem_allocator>
    class TestContext;
}

using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext, 256>;

void launch_executor(TestExecutor* executor, uint32_t round);

int test_task_executor_creation();
int test_task_executor_free();
int test_task_execution();
int test_task_execution_direct();
int test_recursive_tasks();

float benchmark_task_throughput(int n_tasks, int n_iterations);
float benchmark_queue_scaling(int base_tasks, int queue_multiplier);
int test_recursive_stress(int n_tasks);
int test_large_task_launch(uint32_t threads_per_task);
int test_taskpath_execution();
int test_taskpath_with_transform();
int test_finalized_flow_submit();
int test_finalized_flow_multiple_submissions();
int test_finalized_flow_simple_transform();
int test_finalized_flow_complex_chain();
int test_finalized_flow_with_result_single();
int test_finalized_flow_with_result_multiple();
int test_finalized_flow_with_result_reuse();
int test_executor_defer_mechanism();
int test_future_chaining();
int test_future_multiple_dependencies();
int test_future_multi_value_dependencies();
int test_future_triple_value();
int test_future_mixed_values();
int test_future_type_chain();
int test_future_expansion();
int test_deferred_handle();
int test_looped_handle();
int test_defer_free();
int test_defer_free_vector();
int test_double_fanout_large_dispatch();

#endif
