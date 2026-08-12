#pragma once
// ws_pipeline.cuh — generic monomorphised persistent work-stealing kernel that
// fuses a  for_each* -> (transform|filter)* -> reduce  chain into ONE launch.
//
// MUST be included AFTER task.cuh: it reuses LightCtx, run_holder_chain_filtered,
// is_cuda_tuple, ArgPack, and smem_allocator defined there.
//
// Codegen (all compile-time from the flat holder chain HC):
//   * DEPTH   = number of leading FOR_EACH holders (chain[0..DEPTH)).
//   * [Mid0,Mid1) = the transform/filter middle run (after the injected
//     BUILD_METADATA, before REDUCE).
//   * Reducer = the fast ReducerWrapper type (last real holder).
//   * CUTOFF  = template param in [1, DEPTH-1]: ring-expand levels [0,CUTOFF);
//     each level-CUTOFF record is a leaf-subtree run SERIALLY over [CUTOFF,DEPTH).
//
// Record = 8 bytes {level, coord}. andes for_each exposes only a node's IMMEDIATE
// coordinate (get_coords unpacks my_tid vs one DIMS<N>), so carrying the node's
// own coord is sufficient for coord-dependent fan-out AND coord-using transforms.
//
// The reduce result is committed (once per block) into a caller-supplied
// accumulator (Reducer::value_type*) via Reducer::commit — the same field a
// ReducerMetadata<Reducer> exposes, so the integrated path points it at
// meta->reducer.accumulator and the EXTRACT_REDUCER_RESULT continuation resolves
// the future exactly as for typed_reduce_kernel.

#include <andes/utils/ws_ring.cuh>
#include <andes/utils/smem_allocator.cuh>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <cstdlib>

namespace andes {

namespace ws_detail { namespace cg = cooperative_groups; }

// 8-byte POD stage record.
struct WsRec { uint32_t level; uint32_t coord; };

// Runtime opt-out: set ANDES_NO_WS=1 to route WS-eligible flows through the
// stock bulk-sync executor instead (for A/B comparison, or to disable the fused
// path). Default: WS on. Cached after first query.
inline bool ws_pipeline_enabled() {
    static int e = -1;
    if (e < 0) { const char* v = getenv("ANDES_NO_WS"); e = (v && v[0] && v[0] != '0') ? 0 : 1; }
    return e != 0;
}

// Extract the scalar a reducer folds from a run_holder_chain_filtered result,
// which may be a CudaTuple, an ArgPack (empty middle), or a raw scalar.
template<typename T, typename = void>
struct ws_has_get0 : std::false_type {};
template<typename T>
struct ws_has_get0<T, std::void_t<decltype(std::declval<T&>().template get<0>())>> : std::true_type {};

template<typename R>
__device__ __forceinline__ auto ws_extract_value(R&& result) {
    using RD = std::decay_t<R>;
    if constexpr (ws_has_get0<RD>::value) return result.template get<0>();
    else return result;
}

// Runtime dispatch on a ring-expansion level in [0, CUTOFF): apply fe_level to
// its (passed-through) args and return the fan-out count. if-chain over the
// small compile-time set of expansion levels.
template<size_t L, size_t CUTOFF, typename HC, typename Ctx, typename ArgPackT>
__device__ __forceinline__ uint64_t ws_fanout(HC& holders, Ctx& ctx, ArgPackT& args, uint32_t level) {
    if constexpr (L < CUTOFF) {
        if (level == L) {
            auto dims = args.apply_with_context(holders.holders.template get<L>(), ctx);
            return dims.get_size();
        }
        return ws_fanout<L + 1, CUTOFF>(holders, ctx, args, level);
    } else {
        return 0;  // unreachable: level is always < CUTOFF here
    }
}

// Serial leaf-subtree: expand for_each levels [L, DEPTH) with nested loops
// (heterogeneous fe functors), then run the transform/filter middle [Mid0,Mid1)
// and fold into `acc`. `coord` is this node's own immediate coordinate.
template<size_t L, size_t DEPTH, size_t Mid0, size_t Mid1,
         typename Reducer, typename HC, typename ExecT, typename ArgPackT>
__device__ void ws_serial_subtree(HC& holders, ExecT* exec, smem_allocator& alloc,
                                  ArgPackT seed, uint32_t coord,
                                  typename Reducer::value_type& acc) {
    if constexpr (L < DEPTH) {
        LightCtx<1, ExecT> ctx{alloc, exec, (uint64_t)coord, 0};
        auto dims = seed.apply_with_context(holders.holders.template get<L>(), ctx);
        uint64_t n = dims.get_size();
        for (uint64_t i = 0; i < n; i++) {
            ws_serial_subtree<L + 1, DEPTH, Mid0, Mid1, Reducer>(
                holders, exec, alloc, seed, (uint32_t)i, acc);
        }
    } else {
        // leaf: transform/filter middle, then fold
        LightCtx<1, ExecT> ctx{alloc, exec, (uint64_t)coord, 0};
        bool alive = true;
        auto result = run_holder_chain_filtered<Mid0, Mid1>(holders, ctx, seed, alive);
        if (alive) acc = Reducer::combine(acc, ws_extract_value(result));
    }
}

// The persistent WS pipeline kernel.
template<typename HC, typename ExecT, typename ArgPackT, typename Reducer,
         size_t DEPTH, size_t Mid0, size_t Mid1, size_t CUTOFF, uint32_t BS>
__global__ void ws_pipeline_kernel(HC holders, ExecT* exec, ArgPackT seed,
                                   WSRing<WsRec>* rings, int R,
                                   unsigned long long* g_outstanding,
                                   typename Reducer::value_type* accum,
                                   uint32_t smem_bytes) {
    namespace cg = cooperative_groups;
    using value_type = typename Reducer::value_type;

    const int wid = blockIdx.x;
    WSRing<WsRec>* myring = &rings[wid];

    extern __shared__ uint32_t s_raw[];
    value_type* s_red = reinterpret_cast<value_type*>(s_raw);
    uint32_t red_bytes = ((uint32_t)(((BS + 31) / 32) * sizeof(value_type)) + 15u) / 16u * 16u;
    smem_allocator alloc((uint32_t*)((char*)s_raw + red_bytes), smem_bytes);

    __shared__ uint32_t s_n;
    __shared__ int      s_src;
    __shared__ unsigned long long s_base;
    __shared__ unsigned long long s_children;
    __shared__ bool     s_done;

    value_type acc = Reducer::default_value();

    for (;;) {
        if (threadIdx.x == 0) {
            uint32_t n = 0;
            unsigned long long base = myring->bulk_claim(BS, &n);
            int src = wid;
            if (n == 0) {
                unsigned int start = (unsigned int)clock64() % (unsigned)R;
                for (int k = 0; k < R; k++) {
                    int v = (int)((start + (unsigned)k) % (unsigned)R);
                    if (v == wid) continue;
                    uint32_t sn = 0;
                    unsigned long long sb = rings[v].bulk_claim((BS + 1) / 2, &sn);
                    if (sn > 0) { base = sb; n = sn; src = v; break; }
                }
            }
            s_n = n; s_base = base; s_src = src; s_children = 0;
            s_done = (n == 0 && atomicAdd(g_outstanding, 0ull) == 0ull);
        }
        __syncthreads();

        if (s_done) break;
        const uint32_t n = s_n;
        if (n == 0) { __nanosleep(64); continue; }

        WsRec r; r.level = 0xffffffffu; r.coord = 0;
        uint64_t my_children = 0;
        bool is_leaf = false;
        if (threadIdx.x < n) {
            r = rings[s_src].read_claimed(s_base + threadIdx.x);
            if (r.level < CUTOFF) {
                LightCtx<1, ExecT> ctx{alloc, exec, (uint64_t)r.coord, 0};
                my_children = ws_fanout<0, CUTOFF>(holders, ctx, seed, r.level);
            } else {
                is_leaf = true;
            }
        }

        // reserve children in outstanding BEFORE publishing them (block-batched)
        if (my_children > 0) atomicAdd(&s_children, (unsigned long long)my_children);
        __syncthreads();
        if (threadIdx.x == 0 && s_children > 0)
            atomicAdd(g_outstanding, (unsigned long long)s_children);
        __syncthreads();

        if (threadIdx.x < n) {
            if (is_leaf) {
                ws_serial_subtree<CUTOFF, DEPTH, Mid0, Mid1, Reducer>(
                    holders, exec, alloc, seed, r.coord, acc);
            } else {
                for (uint64_t i = 0; i < my_children; i++) {
                    WsRec child; child.level = r.level + 1; child.coord = (uint32_t)i;
                    while (!myring->push(child)) { /* cap sized to peak: never full */ }
                }
            }
        }
        __threadfence();
        __syncthreads();

        if (threadIdx.x == 0) ws_atomic_sub_u64(g_outstanding, (unsigned long long)n);
        __syncthreads();
    }

    // block tree-reduce acc -> one commit (typed_reduce_kernel style)
    auto warp = cg::tiled_partition<32>(cg::this_thread_block());
    auto comb = [] __device__ (value_type a, value_type b) { return Reducer::combine(a, b); };
    value_type v = cg::reduce(warp, acc, comb);
    if (warp.thread_rank() == 0) s_red[threadIdx.x / 32] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        constexpr uint32_t NW = (BS + 31) / 32;
        value_type w = (threadIdx.x < NW) ? s_red[threadIdx.x] : Reducer::default_value();
        w = cg::reduce(warp, w, comb);
        if (threadIdx.x == 0) Reducer::commit(accum, w);
    }
}

// Seed ring 0 with the root record {level 0, coord 0}; reset all cursors.
__global__ inline void ws_seed_kernel(WSRing<WsRec>* rings, int R,
                                      unsigned long long* g_out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R) { rings[i].head = 0; rings[i].tail = 0; }
    if (i == 0) { WsRec root{0u, 0u}; rings[0].push(root); *g_out = 1ull; }
}

// Host/device helper: adaptive cutoff for known per-level fan-outs (grain floor).
// Largest L in [1, DEPTH] with product(fanout[L..DEPTH)) >= MIN_LPR (expand as
// fine as possible while keeping >= MIN_LPR real leaves per coarse record).
__host__ __device__ inline uint32_t ws_adaptive_cutoff(const uint64_t* fanout, uint32_t depth,
                                                       uint64_t min_lpr) {
    uint32_t best = 1;
    for (uint32_t L = 2; L <= depth; L++) {
        uint64_t lpr = 1;
        for (uint32_t d = L; d < depth; d++) lpr *= fanout[d];
        if (lpr >= min_lpr) best = L;
    }
    return best;
}

// ---- host-side orchestration --------------------------------------------------

// Init the reduce accumulator to the reducer's identity (general; not just 0).
template<typename Reducer>
__global__ void ws_init_accum(typename Reducer::value_type* accum) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *accum = Reducer::default_value();
}

// Per-level fan-out probe (single thread): fan-out at coord 0 for each fe level.
// A uniform estimate used only to size rings + pick the cutoff (both perf, not
// correctness). Coordinate-dependent fan-out is estimated at coord 0.
template<size_t L, size_t DEPTH, typename HC, typename ExecT, typename AP>
__device__ inline void ws_probe_impl(HC& holders, ExecT* exec, smem_allocator& alloc, AP& seed, uint64_t* out) {
    if constexpr (L < DEPTH) {
        LightCtx<1, ExecT> ctx{alloc, exec, (uint64_t)0, 0};
        auto dims = seed.apply_with_context(holders.holders.template get<L>(), ctx);
        out[L] = dims.get_size();
        ws_probe_impl<L + 1, DEPTH>(holders, exec, alloc, seed, out);
    }
}
template<size_t DEPTH, typename HC, typename ExecT, typename AP>
__global__ void ws_probe_fanout(HC holders, ExecT* exec, AP seed, uint64_t* out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        smem_allocator alloc(smem_allocator_null);
        ws_probe_impl<0, DEPTH>(holders, exec, alloc, seed, out);
    }
}

// Process-wide reusable WS scratch: ring backing (two big arrays, not 2R small
// ones), the ring-struct array, the outstanding counter, the fan-out probe
// buffer, and a cached device prop. Grown on demand and REUSED across submits —
// per-submit cudaMalloc of R rings was ~13 ms; this makes repeated submits cheap.
struct WsScratch {
    WSRing<WsRec>*      d_rings = nullptr;
    WsRec*             d_buf   = nullptr;
    int*               d_ready = nullptr;
    unsigned long long* d_out  = nullptr;
    uint64_t*          d_fan   = nullptr;
    int  cur_R = 0; unsigned long long cur_cap = 0; int fan_depth = 0;
    cudaDeviceProp prop; bool have_prop = false;

    const cudaDeviceProp& get_prop() {
        if (!have_prop) { cudaGetDeviceProperties(&prop, 0); have_prop = true; }
        return prop;
    }
    void ensure_fan(int depth) {
        if (d_fan && depth <= fan_depth) return;
        if (d_fan) cudaFree(d_fan);
        cudaMalloc(&d_fan, sizeof(uint64_t) * depth);
        fan_depth = depth;
    }
    // Ensure R rings each of >= cap capacity, laid out over two big arrays.
    void ensure_rings(int R, unsigned long long cap) {
        if (d_rings && R <= cur_R && cap <= cur_cap) return;
        int newR = R > cur_R ? R : cur_R;
        unsigned long long newcap = cap > cur_cap ? cap : cur_cap;
        if (d_buf)   cudaFree(d_buf);
        if (d_ready) cudaFree(d_ready);
        if (d_rings) cudaFree(d_rings);
        size_t slots = (size_t)newR * (size_t)newcap;
        cudaMalloc(&d_buf,   sizeof(WsRec) * slots);
        cudaMalloc(&d_ready, sizeof(int)   * slots);
        cudaMemset(d_ready, 0, sizeof(int) * slots);
        cudaMalloc(&d_rings, sizeof(WSRing<WsRec>) * newR);
        WSRing<WsRec>* h = (WSRing<WsRec>*)malloc(sizeof(WSRing<WsRec>) * newR);
        for (int i = 0; i < newR; i++) {
            h[i] = WSRing<WsRec>{};
            h[i].capacity = newcap;
            h[i].buf   = d_buf   + (size_t)i * (size_t)newcap;
            h[i].ready = d_ready + (size_t)i * (size_t)newcap;
        }
        cudaMemcpy(d_rings, h, sizeof(WSRing<WsRec>) * newR, cudaMemcpyHostToDevice);
        free(h);
        cur_R = newR; cur_cap = newcap;
        if (!d_out) cudaMalloc(&d_out, sizeof(unsigned long long));
    }
};
inline WsScratch& ws_scratch() { static WsScratch s; return s; }

// Launch the pipeline for a specific compile-time CUTOFF using the pooled
// scratch (size the grid to occupancy, seed, run, commit to d_result).
template<uint32_t CUT, typename Reducer, size_t DEPTH, size_t Mid0, size_t Mid1,
         uint32_t BS, typename HC, typename ExecT, typename AP>
inline void ws_launch_for_cut(HC hc, ExecT* exec, AP seed,
                              typename Reducer::value_type* d_result,
                              unsigned long long cap, const cudaDeviceProp& prop) {
    int maxb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxb, ws_pipeline_kernel<HC, ExecT, AP, Reducer, DEPTH, Mid0, Mid1, CUT, BS>, BS, 0);
    if (maxb < 1) maxb = 1;
    int R = maxb * prop.multiProcessorCount;

    WsScratch& s = ws_scratch();
    s.ensure_rings(R, cap);

    uint32_t launch_smem = ((((BS + 31) / 32) * (uint32_t)sizeof(typename Reducer::value_type)) + 15u) / 16u * 16u;

    ws_init_accum<Reducer><<<1, 1>>>(d_result);
    ws_seed_kernel<<<(R + 255) / 256, 256>>>(s.d_rings, R, s.d_out);
    ws_pipeline_kernel<HC, ExecT, AP, Reducer, DEPTH, Mid0, Mid1, CUT, BS>
        <<<R, BS, launch_smem>>>(hc, exec, seed, s.d_rings, R, s.d_out, d_result, 0u);
    cudaDeviceSynchronize();
}

// Runtime cutoff dispatcher: compile-time-bounded chain over [1, DEPTH].
template<uint32_t C, typename Reducer, size_t DEPTH, size_t Mid0, size_t Mid1,
         uint32_t BS, typename HC, typename ExecT, typename AP>
inline void ws_dispatch_cut(uint32_t cut, HC hc, ExecT* exec, AP seed,
                            typename Reducer::value_type* d_result,
                            unsigned long long cap, const cudaDeviceProp& prop) {
    if constexpr (C >= 1 && C <= DEPTH) {
        if (cut == C) { ws_launch_for_cut<C, Reducer, DEPTH, Mid0, Mid1, BS>(hc, exec, seed, d_result, cap, prop); return; }
        ws_dispatch_cut<C + 1, Reducer, DEPTH, Mid0, Mid1, BS>(cut, hc, exec, seed, d_result, cap, prop);
    }
}

// Host orchestrator: probe fan-outs, pick cutoff + ring cap, dispatch, and leave
// the reduced result in *d_result (a caller-owned device scalar).
template<typename Reducer, size_t DEPTH, size_t Mid0, size_t Mid1, uint32_t BS = 256,
         typename HC, typename ExecT, typename AP>
inline void ws_run_pipeline(HC hc, ExecT* exec, AP seed, typename Reducer::value_type* d_result) {
    WsScratch& s = ws_scratch();
    const cudaDeviceProp& prop = s.get_prop();
    s.ensure_fan((int)DEPTH);
    ws_probe_fanout<DEPTH><<<1, 1>>>(hc, exec, seed, s.d_fan);
    cudaDeviceSynchronize();
    uint64_t h_fan[DEPTH]; cudaMemcpy(h_fan, s.d_fan, sizeof(uint64_t) * DEPTH, cudaMemcpyDeviceToHost);

    uint32_t cut = ws_adaptive_cutoff(h_fan, (uint32_t)DEPTH, 1024);
    unsigned long long peak = 1; for (uint32_t d = 0; d < cut; d++) peak *= h_fan[d];
    unsigned long long cap = 1; while (cap < peak * 4ull) cap <<= 1; if (cap < 1024) cap = 1024;

    ws_dispatch_cut<1, Reducer, DEPTH, Mid0, Mid1, BS>(cut, hc, exec, seed, d_result, cap, prop);
}

// resolve a submission DeviceFuture from the reduced accumulator.
template<typename Future, typename VT>
__global__ void ws_finalize_kernel(Future* fut, VT* accum) {
    if (blockIdx.x == 0 && threadIdx.x == 0) fut->set(wrap(*accum));
}

// build the kernel's HolderChain from the flow chain's first K holders (drops the
// trailing reduce holder — its reducer is passed to the kernel separately).
template<typename Tuple, size_t... Is>
__host__ __device__ inline auto ws_tuple_prefix(const Tuple& t, std::index_sequence<Is...>) {
    return make_tuple(t.template get<Is>()...);
}

// SFINAE: a holder's lambda_type, or void if it has none (e.g. for_each/aggregate
// endings). WsFlowChainInfo is instantiated for EVERY finalize_with_result flow,
// so this must never hard-error on a non-reduce terminal holder.
template<typename H, typename = void> struct ws_reducer_of { using type = void; };
template<typename H> struct ws_reducer_of<H, std::void_t<typename H::lambda_type>> {
    using type = typename H::lambda_type;
};

// compile-time facts over the ORIGINAL flow chain (from to_chain()): the number
// of for_each stages (DEPTH), the fast reducer type, the transform/filter middle
// range [mid0, mid1), and whether the terminal holder is a REDUCE.
template<typename HCFull>
struct WsFlowChainInfo {
    static constexpr size_t N = HCFull::num_holders;
    static constexpr size_t last = (N > 0) ? (N - 1) : 0;
    template<typename Seq> struct impl;
    template<size_t... Is>
    struct impl<std::index_sequence<Is...>> {
        static constexpr size_t depth =
            (size_t)(0 + ... + (HCFull::template holder_at<Is>::operation == operator_type::FOR_EACH ? 1 : 0));
        static constexpr bool all_bs1 =
            ((HCFull::template holder_at<Is>::block_size == 1) && ... && true);
    };
    static constexpr size_t depth  = impl<std::make_index_sequence<N>>::depth;
    static constexpr bool   all_bs1 = impl<std::make_index_sequence<N>>::all_bs1;
    static constexpr bool last_is_reduce =
        (N > 0) && (HCFull::template holder_at<last>::operation == operator_type::REDUCE);
    static constexpr bool reduce_fast =
        ws_has_fast_reduce<typename HCFull::template holder_at<last>>::value;
    using Reducer = typename ws_reducer_of<typename HCFull::template holder_at<last>>::type;
    static constexpr size_t mid0 = depth;
    static constexpr size_t mid1 = last;   // holders [depth, N-1) are the transforms/filters

    // CANONICAL-SHAPE check (the exact shape the kernel handles): holders [0,depth)
    // are ALL for_each, holders [depth, N-1) are ALL transform/filter, holder N-1 is
    // a fast REDUCE. Rejects leading/interleaved transforms (e.g. transform->for_each
    // ->reduce) that would otherwise mis-dispatch for_each expansion onto a transform.
    template<typename Seq> struct shape;
    template<size_t... Is>
    struct shape<std::index_sequence<Is...>> {
        static constexpr bool prefix_fe =
            ((((Is < depth) ? (HCFull::template holder_at<Is>::operation == operator_type::FOR_EACH)
                            : true)) && ... && true);
        static constexpr bool mid_map =
            ((((Is >= depth && Is < last)
                  ? (HCFull::template holder_at<Is>::operation == operator_type::TRANSFORM ||
                     HCFull::template holder_at<Is>::operation == operator_type::FILTER)
                  : true)) && ... && true);
    };
    static constexpr bool prefix_fe = shape<std::make_index_sequence<N>>::prefix_fe;
    static constexpr bool mid_map   = shape<std::make_index_sequence<N>>::mid_map;

    static constexpr bool ws_ok =
        (N >= 2) && (depth >= 1) && last_is_reduce && reduce_fast &&
        all_bs1 && prefix_fe && mid_map;
};

} // namespace andes
