// ws_classify_test.cu
// G1 verification for the WS-fused-pipeline: compile-only static_asserts that
// the new fusion annotation (flow.cuh: ws_classify / is_ws_stageable_op /
// WsPipelineEligible) + TaskPath::is_ws_pipeline classify chains correctly.
// If this TU compiles, G1 (compile-time detection) is correct.
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/core/task_path.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/tuple.cuh>
#include <cstdio>

using namespace andes;
using Exec = Executor<GpuTaskBase*, 256>;

// TU-scope functors (not in an anon namespace — keeps the cudafe1 stub happy).
struct FE  { template<class C> __device__ DIMS<1> operator()(C&, uint64_t f) const { return DIMS<1>(f); } };
struct Tr  { template<class C> __device__ CudaTuple<uint64_t> operator()(C&, uint64_t) const { return wrap((uint64_t)1); } };
struct Agg { template<class C> __device__ CudaTuple<uint64_t> operator()(C&, uint64_t x) const { return wrap(x); } };
struct SumU64 {
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a + b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) { atomicAdd((unsigned long long*)acc, (unsigned long long)v); }
};

template<class FlowT> using TP = TaskPath<FlowT, Exec>;

// eligible: for_each+ -> (transform|filter)* -> fast reduce
using FlowElig  = decltype(flow(std::declval<Exec*>()).for_each(FE{}).for_each(FE{}).transform(Tr{}).reduce(ReducerWrapper<SumU64>{}));
using FlowFERed = decltype(flow(std::declval<Exec*>()).for_each(FE{}).for_each(FE{}).reduce(ReducerWrapper<SumU64>{}));
// NOT eligible
using FlowNoFE  = decltype(flow(std::declval<Exec*>()).transform(Tr{}).reduce(ReducerWrapper<SumU64>{}));      // no for_each
using FlowNoRed = decltype(flow(std::declval<Exec*>()).for_each(FE{}).transform(Tr{}));                        // no reduce
using FlowAgg   = decltype(flow(std::declval<Exec*>()).for_each(FE{}).transform(Tr{}).aggregate(Agg{}));       // aggregate boundary

static_assert(TP<FlowElig>::is_ws_pipeline,   "fe.fe.transform.reduce must be WS-eligible");
static_assert(TP<FlowFERed>::is_ws_pipeline,  "fe.fe.reduce must be WS-eligible");
static_assert(!TP<FlowNoFE>::is_ws_pipeline,  "no for_each => not WS-eligible");
static_assert(!TP<FlowNoRed>::is_ws_pipeline, "no reduce => not WS-eligible");
static_assert(!TP<FlowAgg>::is_ws_pipeline,   "aggregate boundary => not WS-eligible");

// per-op annotation spot-checks
static_assert(ws_classify(operator_type::FOR_EACH)  == ws_stage_kind::EXPAND, "");
static_assert(ws_classify(operator_type::TRANSFORM) == ws_stage_kind::MAP, "");
static_assert(ws_classify(operator_type::REDUCE)    == ws_stage_kind::REDUCE_, "");
static_assert(!is_ws_stageable_op(operator_type::AGGREGATE), "");
static_assert(!is_ws_stageable_op(operator_type::SUBFLOW), "");
static_assert(!is_ws_stageable_op(operator_type::RECURSE), "");

int main() { printf("WS classify test: all static_asserts passed\n"); return 0; }
