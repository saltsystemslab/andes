/**
 * @file dispatcher_walker.cuh
 * @brief Compile-time chain walker that registers Frontier/Wave dispatchers.
 *
 * Replaces the lightweight per-operator walkers previously embedded in
 * frontier_graph.cuh and wave_graph.cuh. Threads full TraceFlowTypes-style
 * context propagation through the chain:
 *
 *   - The current CudaTuple<Args...> entering each holder is re-traced step
 *     by step (TRANSFORM may change types, CARRY drops the first, READD
 *     prepends the carried tuple, REDUCE empties, etc.).
 *   - The current Context::carried_type is tracked so READD's concat uses
 *     the right type.
 *   - At FRONTIER / WAVE positions the dispatcher is registered with the
 *     exact ArgPack<...> at that position, not ArgPack<InitialArgs...>.
 *   - At SUBFLOW / WHILE_BODY positions we recurse into the subflow with
 *     the current context and args inherited from the parent — so a
 *     frontier or wave nested inside a subflow gets registered too.
 *
 * Used from FinalizedFlow{,WithResult}::submit before TaskPath::copy_to_device
 * snapshots the chain.
 */
#ifndef ANDES_DISPATCHER_WALKER_CUH
#define ANDES_DISPATCHER_WALKER_CUH

#ifdef ANDES_BACKEND_GRAPH

#include <andes/core/frontier_graph.cuh>
#include <andes/core/wave_graph.cuh>
#include <andes/core/flow_types.cuh>
#include <andes/core/task_path.cuh>
#include <andes/utils/dummy_context.cuh>
#include <type_traits>

namespace andes {

// ComputeIntermediateResult lives in finalized_flow.cuh (downstream of this
// header); forward declare so the walker's templates compile when this
// header is parsed standalone. Resolution happens at template instantiation
// after finalized_flow.cuh has been included alongside.
template<typename Context, typename Holder, typename... Args>
struct ComputeIntermediateResult;

namespace dispatcher_walker_detail {

// CudaTuple<Ts...> -> ArgPack<Ts...>.
template<typename Tuple>
struct CudaTupleToArgPack;
template<typename... Ts>
struct CudaTupleToArgPack<CudaTuple<Ts...>> {
    using type = ArgPack<Ts...>;
};

// CudaTuple<Ts...> -> flow<E, Holders...> when needed (unused here, but
// kept for symmetry with the existing flow chain helpers).

// Given a Holder, Context, and CurrentArgsTuple = CudaTuple<Args...>,
// compute the NextArgsTuple (CudaTuple<NextArgs...>) and the NextContext
// (with updated carried_type). Mirrors TraceFlowTypes' per-step logic.
template<typename Holder, typename Context, typename CurrentArgsTuple>
struct AdvanceChain;

template<typename Holder, typename Context, typename... Args>
struct AdvanceChain<Holder, Context, CudaTuple<Args...>> {
    static constexpr bool is_carry = Holder::operation == operator_type::CARRY;
    static constexpr bool is_readd = Holder::operation == operator_type::READD;

    template<typename C, typename = void>
    struct GetContextCarried { using type = CudaTuple<>; };
    template<typename C>
    struct GetContextCarried<C, std::void_t<typename C::carried_type>> {
        using type = typename C::carried_type;
    };
    using ctx_carried = typename GetContextCarried<std::remove_reference_t<Context>>::type;

    template<typename H, typename = void>
    struct CarryExtract { using type = ctx_carried; };
    template<typename H>
    struct CarryExtract<H, std::enable_if_t<H::operation == operator_type::CARRY>> {
        using nested = typename H::template result_type_with_args<
            std::remove_reference_t<Context>, Args...>;
        using type = std::decay_t<decltype(std::declval<nested>().template get<0>())>;
    };
    using next_carried = std::conditional_t<
        is_carry, typename CarryExtract<Holder>::type,
        std::conditional_t<is_readd, CudaTuple<>, ctx_carried>>;

    struct NextContext : DummyContext {
        using carried_type = next_carried;
    };

    using NormalResult = typename ComputeIntermediateResult<
        std::remove_reference_t<Context>, Holder, Args...>::type;
    using ReaddResult = typename ConcatTuples<CudaTuple<Args...>, ctx_carried>::type;
    using NextArgsTuple = std::conditional_t<is_readd, ReaddResult, NormalResult>;
};

// Unwrap a flow<E, Holders...> into its holder CudaTuple.
template<typename F>
struct ExtractFlowHoldersChain;
template<typename E, typename... H>
struct ExtractFlowHoldersChain<flow<E, H...>> {
    using type = CudaTuple<H...>;
};

// Host params fetched once per submit and threaded through the recursion so
// dispatchers get the actual executor's smem/max_blocks (not a hardcoded
// default) and the device-side pointer to the executor's
// pending_dispatcher_items counter.
struct ExecParams {
    uint32_t smem_bytes;
    uint32_t max_blocks;
    uint32_t* counter_ptr;
};

// Forward declaration of the walker; specialized below.
template<typename Chain, typename Context, typename TaskPathType,
         typename ExecutorType, typename InitialArgsTuple,
         typename CurrentArgsTuple, size_t Index>
struct WalkerImpl;

// Empty chain — terminator.
template<typename Context, typename TaskPathType, typename ExecutorType,
         typename InitialArgsTuple, typename CurrentArgsTuple, size_t Index>
struct WalkerImpl<CudaTuple<>, Context, TaskPathType, ExecutorType,
                  InitialArgsTuple, CurrentArgsTuple, Index> {
    template<typename FlowType>
    static void run(FlowType&, ExecutorType*, const ExecParams&) {}
};

// Recursive case.
template<typename FirstH, typename... RestH, typename Context, typename TaskPathType,
         typename ExecutorType, typename InitialArgsTuple,
         typename CurrentArgsTuple, size_t Index>
struct WalkerImpl<CudaTuple<FirstH, RestH...>, Context, TaskPathType,
                  ExecutorType, InitialArgsTuple, CurrentArgsTuple, Index> {
    template<typename FlowType>
    static void run(FlowType& flow_inst, ExecutorType* exec,
                    const ExecParams& params) {
        if constexpr (FirstH::operation == operator_type::FRONTIER) {
            using AP = typename CudaTupleToArgPack<CurrentArgsTuple>::type;
            auto& holder = flow_inst.template get_mutable_holder<Index>();
            using Lambda = typename FirstH::lambda_type;
            constexpr uint32_t BS  = FirstH::block_size;
            constexpr uint32_t EBS = ExecutorType::ExecutorBlockSize;
            constexpr size_t   CI  = Index + 1;
            auto* d = register_frontier_dispatcher<Lambda, BS, AP, EBS,
                                                   TaskPathType, ExecutorType,
                                                   CI, InitialArgsTuple>(
                holder.lambda, params.smem_bytes, params.max_blocks,
                params.counter_ptr);
            holder.graph_dispatcher = static_cast<void*>(d);
        } else if constexpr (FirstH::operation == operator_type::WAVE) {
            using AP = typename CudaTupleToArgPack<CurrentArgsTuple>::type;
            auto& holder = flow_inst.template get_mutable_holder<Index>();
            using Lambda = typename FirstH::lambda_type;
            using Selector = std::decay_t<decltype(holder.selector)>;
            constexpr uint32_t BS  = FirstH::block_size;
            constexpr uint32_t EBS = ExecutorType::ExecutorBlockSize;
            constexpr size_t   CI  = Index + 1;
            auto* d = register_wave_dispatcher<Lambda, Selector, BS, AP, EBS,
                                               TaskPathType, ExecutorType,
                                               CI, InitialArgsTuple>(
                holder.lambda, holder.selector,
                params.smem_bytes, params.max_blocks, params.counter_ptr);
            holder.graph_dispatcher = static_cast<void*>(d);
        } else if constexpr (FirstH::operation == operator_type::SUBFLOW ||
                             FirstH::operation == operator_type::WHILE_BODY) {
            auto& holder = flow_inst.template get_mutable_holder<Index>();
            using SubFlowType = typename FirstH::SubFlowType_t;
            using SubTaskPathType = TaskPath<SubFlowType, ExecutorType>;
            using SubChain = typename ExtractFlowHoldersChain<SubFlowType>::type;
            WalkerImpl<SubChain, Context, SubTaskPathType, ExecutorType,
                       InitialArgsTuple, CurrentArgsTuple, 0>::run(
                holder.subflow, exec, params);
        }

        using AdvanceInfo = AdvanceChain<FirstH, Context, CurrentArgsTuple>;
        WalkerImpl<CudaTuple<RestH...>,
                   typename AdvanceInfo::NextContext,
                   TaskPathType, ExecutorType, InitialArgsTuple,
                   typename AdvanceInfo::NextArgsTuple, Index + 1>::run(
            flow_inst, exec, params);
    }
};

} // namespace dispatcher_walker_detail

namespace dispatcher_walker_detail {

// Compile-time check: does this chain contain any FRONTIER / WAVE /
// SUBFLOW / WHILE_BODY holder at the top level? If not, the walker
// has nothing to do and we skip ComputeIntermediateResult evaluation
// entirely — important because that evaluation triggers strict
// `is_callable_with_context` static_asserts which the existing
// FinalizedFlow plain-submit path never reached.
template<typename Chain>
struct ChainHasDispatcher;

template<>
struct ChainHasDispatcher<CudaTuple<>> {
    static constexpr bool value = false;
};

template<typename... Holders>
struct ChainHasDispatcher<CudaTuple<Holders...>> {
    static constexpr bool value =
        ((Holders::operation == operator_type::FRONTIER ||
          Holders::operation == operator_type::WAVE ||
          Holders::operation == operator_type::SUBFLOW ||
          Holders::operation == operator_type::WHILE_BODY) || ...);
};

// Kernel + helper: fetch the executor's smem_bytes / max_blocks() and the
// device address of its graph_state.pending_dispatcher_items counter. The
// host cannot dereference the executor pointer directly (it's a device
// allocation), so a 1-thread kernel reads the fields and writes them to a
// managed-memory buffer.
template<typename ExecutorType>
__global__ void fetch_exec_params_kernel(ExecutorType* exec,
                                         uint32_t* smem_out,
                                         uint32_t* max_blocks_out,
                                         uint32_t** counter_out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *smem_out      = exec->smem_bytes;
        *max_blocks_out = exec->max_blocks();
        *counter_out   = &exec->graph_state.pending_dispatcher_items;
    }
}

template<typename ExecutorType>
__host__ ExecParams fetch_exec_params(ExecutorType* exec) {
    uint32_t*  smem_buf;
    uint32_t*  max_buf;
    uint32_t** counter_buf;
    cudaMallocManaged(&smem_buf,    sizeof(uint32_t));
    cudaMallocManaged(&max_buf,     sizeof(uint32_t));
    cudaMallocManaged(&counter_buf, sizeof(uint32_t*));
    fetch_exec_params_kernel<ExecutorType><<<1, 1>>>(
        exec, smem_buf, max_buf, counter_buf);
    cudaDeviceSynchronize();
    ExecParams p{*smem_buf, *max_buf, *counter_buf};
    cudaFree(smem_buf);
    cudaFree(max_buf);
    cudaFree(counter_buf);
    return p;
}

} // namespace dispatcher_walker_detail

// Public entry point — call from FinalizedFlow{,WithResult}::submit before
// copy_to_device. Registers any FRONTIER and WAVE dispatchers reachable
// from the chain (including those nested inside SUBFLOW / WHILE_BODY).
template<typename FlowType, typename TaskPathType, typename ExecutorType,
         typename InitialArgsTuple>
struct DispatcherWalker;

template<typename ExecutorType_, typename... Holders,
         typename TaskPathType, typename ExecutorType,
         typename InitialArgsTuple>
struct DispatcherWalker<flow<ExecutorType_, Holders...>,
                        TaskPathType, ExecutorType, InitialArgsTuple> {
    using Chain = CudaTuple<Holders...>;
    static void run(flow<ExecutorType_, Holders...>& f, ExecutorType* exec) {
        if constexpr (dispatcher_walker_detail::ChainHasDispatcher<Chain>::value) {
            auto params = dispatcher_walker_detail::fetch_exec_params(exec);
            dispatcher_walker_detail::WalkerImpl<
                Chain, DummyContext, TaskPathType, ExecutorType,
                InitialArgsTuple, InitialArgsTuple, 0>::run(f, exec, params);
        }
    }
};

} // namespace andes

#endif // ANDES_BACKEND_GRAPH

#endif // ANDES_DISPATCHER_WALKER_CUH
