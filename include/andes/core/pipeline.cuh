// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file pipeline.cuh
 * @brief Device-resident multi-stage iteration: pipeline(exec).stage(..).until(..)
 *
 * Iterative algorithms (suffix-array construction, PageRank, Boruvka MST) run a
 * host loop that submits several flows per iteration and blocks on each -- dozens
 * of host<->device syncs. `pipeline` moves that whole loop onto the GPU: the
 * stages run in sequence, a device predicate decides whether to iterate again,
 * and the entire thing drains under a SINGLE host launch_tasks() -- no
 * per-iteration host round trip.
 *
 *   auto stage1 = flow(exec).transform(BuildKeys{});   // State -> State
 *   auto stage2 = flow(exec).transform(Rerank{});      // State -> State
 *   int converged = andes::pipeline(exec)
 *       .stage(stage1)
 *       .stage(stage2)
 *       .until([] __device__ (auto& ctx, State s) { return s.done(); })
 *       .run(initial_state);
 *
 * It is sugar over the validated while_loop + subflow primitives:
 *   pipeline(exec).stage(f1).stage(f2).until(pred)
 *     == flow(exec).while_loop(!pred, flow(exec).subflow(f1).subflow(f2))
 *                  .transform(identity).finalize_with_result();
 * so it inherits their semantics and needs no new executor machinery.
 *
 * CONTRACT (mirrors while_loop's loop-carried invariance):
 *   - Each stage is a pre-built flow<ExecutorType, ...> that is net
 *     type-preserving: it takes the carried value and returns the same type.
 *     Stages typically thread a shared-device-state handle (a pointer/POD) that
 *     they mutate in place; the type carried is that handle.
 *   - `until(pred)` is a device predicate (ctx, carried...) -> bool that returns
 *     true when the pipeline should STOP. It receives the carried value and may
 *     also read shared device state through it.
 *   - `.run(seed)` seeds the first iteration and returns the final carried value.
 */

#ifndef ANDES_PIPELINE_CUH
#define ANDES_PIPELINE_CUH

#include <tuple>
#include <utility>
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/utils/tuple.cuh>

namespace andes {

/// Adapts an until-predicate to while_loop's continue-while-true condition:
/// "iterate until pred" == "continue while !pred". Device-only (a while
/// condition runs on the GPU); works with any device-callable user predicate.
template<typename Pred>
struct pipeline_until_not {
    Pred pred;
    template<typename Ctx, typename... Args>
    __device__ bool operator()(Ctx& ctx, Args... args) const {
        return !pred(ctx, args...);
    }
};

/// Trailing no-op so the flow ends in a value-producing op (matches the proven
/// while_loop(...).transform(...) shape and lets .run() return the carried value).
struct pipeline_identity {
    template<typename Ctx, typename... Args>
    __device__ CudaTuple<Args...> operator()(Ctx& ctx, Args... args) const {
        return wrap(args...);
    }
};

namespace pipeline_detail {
// Fold: append each stage flow onto `f` as a subflow, in declaration order.
template<std::size_t I, typename Flow, typename StagesTuple>
__host__ auto append_subflows(Flow f, const StagesTuple& stages) {
    if constexpr (I < std::tuple_size<StagesTuple>::value) {
        return append_subflows<I + 1>(f.subflow(std::get<I>(stages)), stages);
    } else {
        return f;
    }
}
}  // namespace pipeline_detail

/**
 * @brief Builder for a device-resident staged iteration. Construct via
 *        andes::pipeline(executor); accumulate stages with .stage(flow); close
 *        with .until(device_predicate).
 */
template<typename ExecutorType, typename StagesTuple>
class Pipeline {
    ExecutorType* executor_;
    StagesTuple stages_;

public:
    Pipeline(ExecutorType* exec, StagesTuple stages)
        : executor_(exec), stages_(std::move(stages)) {}

    /// Append one stage -- a pre-built flow that maps the carried value to the
    /// same type (State -> State). Returns a new Pipeline (functional builder).
    template<typename StageFlow>
    auto stage(StageFlow stage_flow) const {
        auto new_stages = std::tuple_cat(stages_, std::make_tuple(stage_flow));
        return Pipeline<ExecutorType, decltype(new_stages)>(executor_, std::move(new_stages));
    }

    /// Close the pipeline: iterate every stage in order, re-running the whole
    /// sequence while `pred(ctx, carried...)` is false, entirely on-device.
    /// Returns a FinalizedFlowWithResult -- call .run(seed) to drive it (one
    /// host launch) and get the final carried value, or .submit(seed) +
    /// executor->launch_tasks() for the split form.
    template<typename Pred>
    auto until(Pred pred) const {
        static_assert(std::tuple_size<StagesTuple>::value >= 1,
                      "pipeline needs at least one .stage(...) before .until(...)");
        auto body = pipeline_detail::append_subflows<0>(flow(executor_), stages_);
        return flow(executor_)
            .while_loop(pipeline_until_not<Pred>{pred}, body)
            .transform(pipeline_identity{})
            .finalize_with_result();
    }
};

/// Entry point: begin a device-resident staged pipeline on `exec`.
template<typename ExecutorType>
inline auto pipeline(ExecutorType* exec) {
    return Pipeline<ExecutorType, std::tuple<>>(exec, std::tuple<>{});
}

}  // namespace andes

#endif  // ANDES_PIPELINE_CUH
