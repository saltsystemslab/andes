// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file fusion.cuh
 * @brief Task fusion for combining operations into single GPU kernels
 * 
 * Implements automatic fusion of adjacent fusable operations to reduce
 * kernel launch overhead and improve performance.
 */

#ifndef andes_FUSION_CUH
#define andes_FUSION_CUH

#include <andes/core/task.cuh>
#include <andes/utils/tuple.cuh>

namespace andes {

/**
 * @brief Wrapper for fusable tasks
 * 
 * @tparam TaskType Type of task to wrap
 */
template <typename TaskType>
struct FusableTask {
  TaskType task;  ///< The wrapped task
  static constexpr bool is_fusable = TaskType::is_fusable;
  
  __host__ __device__ FusableTask(TaskType t) : task(t) {}
};

/**
 * @brief Executor for fused task chains
 * 
 * Executes multiple fused tasks in sequence within a single kernel launch.
 * 
 * @tparam NextTask Next task to execute after fusion
 * @tparam FusedTasks Tasks to fuse together
 */
template <typename NextTask, typename... FusedTasks>
struct FusedTaskExecutor {
  CudaTuple<FusedTasks...> fused_tasks;  ///< Fused task chain
  NextTask next_task;                     ///< Next task after fusion
  
  __host__ __device__ FusedTaskExecutor(CudaTuple<FusedTasks...> fused, NextTask next) 
    : fused_tasks(fused), next_task(next) {}
  
  /**
   * @brief Execute fused task chain
   * 
   * @tparam Ctx Context type
   * @tparam Input Input type
   * @param ctx Execution context
   * @param input Input value
   */
  template <typename Ctx, typename Input>
  __device__ void operator()(Ctx& ctx, Input input) {
    auto result = execute_fused_chain(input, std::index_sequence_for<FusedTasks...>{});
    submit_next_subtask(ctx, result);
  }
  
private:
  template <typename Input, size_t... Is>
  __device__ auto execute_fused_chain(Input input, std::index_sequence<Is...>) {
    auto result = input;
    ((result = fused_tasks.template get<Is>().task(result)), ...);
    printf("FusedTaskExecutor: Completed fused chain of %d tasks\n", (int)sizeof...(FusedTasks));
    return result;
  }
  
  template <typename Ctx, typename Result>
  __device__ void submit_next_subtask(Ctx& ctx, Result result) {
    printf("FusedTaskExecutor: Submitting next task as subtask\n");
    ctx.template subtask<0>([=](auto& sub_ctx) {
      return next_task(sub_ctx, result);
    });
  }
};

template <typename... FusedTasks>
struct TerminalFusedTask {
  CudaTuple<FusedTasks...> fused_tasks;
  
  __host__ __device__ TerminalFusedTask(CudaTuple<FusedTasks...> fused) 
    : fused_tasks(fused) {}
  
  template <typename Ctx, typename Input>
  __device__ auto operator()(Ctx& ctx, Input input) {
    return execute_fused_chain(input, std::index_sequence_for<FusedTasks...>{});
  }
  
private:
  template <typename Input, size_t... Is>
  __device__ auto execute_fused_chain(Input input, std::index_sequence<Is...>) {
    auto result = input;
    ((result = fused_tasks.template get<Is>().task(result)), ...);
    printf("TerminalFusedTask: Completed final fused chain of %d tasks\n", (int)sizeof...(FusedTasks));
    return result;
  }
};

template <bool IsFusable, typename TaskType>
struct FusableTaskImpl {
  TaskType task;
  static constexpr bool is_fusable = IsFusable;
  
  __host__ __device__ FusableTaskImpl(TaskType t) : task(t) {}
  
  template <typename Input>
  __device__ auto operator()(Input input) {
    return task(input);
  }
};

template <bool IsFusable, typename TaskType>
__host__ __device__ auto make_fusable_task(TaskType task) {
  return FusableTask<FusableTaskImpl<IsFusable, TaskType>>{FusableTaskImpl<IsFusable, TaskType>{task}};
}

// Helper to find fusion boundary recursively
template <size_t CurrentIndex, typename... TaskTypes>
__host__ __device__ constexpr size_t find_fusion_boundary() {
  if constexpr (CurrentIndex >= sizeof...(TaskTypes)) {
    return CurrentIndex;
  } else {
    using current_task_type = typename std::tuple_element<CurrentIndex, std::tuple<TaskTypes...>>::type;
    
    if constexpr (!current_task_type::is_fusable) {
      // Current task not fusable - boundary is next index
      return CurrentIndex + 1;
    } else {
      // Current is fusable - check next task
      if constexpr (CurrentIndex + 1 >= sizeof...(TaskTypes)) {
        // This is the last task and it's fusable
        return CurrentIndex + 1;
      } else {
        using next_task_type = typename std::tuple_element<CurrentIndex + 1, std::tuple<TaskTypes...>>::type;
        if constexpr (next_task_type::is_fusable) {
          // Next is also fusable - continue recursively
          return find_fusion_boundary<CurrentIndex + 1, TaskTypes...>();
        } else {
          // Next is not fusable - boundary is after current
          return CurrentIndex + 1;
        }
      }
    }
  }
}

// Helper implementations
template <size_t StartIndex, typename... TaskTypes, size_t... Is>
__host__ __device__ auto extract_group_impl(CudaTuple<FusableTask<TaskTypes>...> tasks, std::index_sequence<Is...>) {
  return CudaTuple{tasks.template get<StartIndex + Is>()...};
}

// Extract task group
template <size_t StartIndex, size_t EndIndex, typename... TaskTypes>
__host__ __device__ auto extract_task_group(CudaTuple<FusableTask<TaskTypes>...> tasks) {
  return extract_group_impl<StartIndex>(tasks, std::make_index_sequence<EndIndex - StartIndex>{});
}

// Recursive fusion chain builder
template <size_t Index, typename... TaskTypes>
__host__ __device__ auto build_fusion_chain(CudaTuple<FusableTask<TaskTypes>...> tasks) {
  if constexpr (Index >= sizeof...(TaskTypes)) {
    static_assert(Index < sizeof...(TaskTypes), "Invalid index");
  } else if constexpr (Index == sizeof...(TaskTypes) - 1) {
    // Last task - make terminal
    auto last_task = tasks.template get<Index>();
    return TerminalFusedTask{CudaTuple{last_task}};
  } else {
    // Find fusion boundary
    constexpr size_t group_end = find_fusion_boundary<Index, TaskTypes...>();
    auto fused_group = extract_task_group<Index, group_end>(tasks);
    
    if constexpr (group_end >= sizeof...(TaskTypes)) {
      // No more tasks - terminal
      return TerminalFusedTask{fused_group};
    } else {
      // More tasks - create executor with next chain
      auto next_chain = build_fusion_chain<group_end>(tasks);
      return FusedTaskExecutor{fused_group, next_chain};
    }
  }
}

template <typename... TaskTypes>
__host__ __device__ auto optimize_fusion(FusableTask<TaskTypes>... tasks) {
  return build_fusion_chain<0>(CudaTuple{tasks...});
}

// Print structure helpers
template <typename NextTask, typename... FusedTasks>
__device__ void print_structure(const FusedTaskExecutor<NextTask, FusedTasks...>& executor, int depth = 0) {
  for (int i = 0; i < depth; i++) printf("  ");
  printf("FusedTaskExecutor [%d fused tasks] ->\n", (int)sizeof...(FusedTasks));
  print_structure(executor.next_task, depth + 1);
}

template <typename... FusedTasks>
__device__ void print_structure(const TerminalFusedTask<FusedTasks...>& terminal, int depth = 0) {
  for (int i = 0; i < depth; i++) printf("  ");
  printf("TerminalFusedTask [%d fused tasks]\n", (int)sizeof...(FusedTasks));
}

template <typename T>
__device__ void print_structure(const T& task, int depth = 0) {
  for (int i = 0; i < depth; i++) printf("  ");
  printf("Task: [unknown type]\n");
}

} // namespace andes

#endif // andes_FUSION_CUH
