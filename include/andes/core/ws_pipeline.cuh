#pragma once
// ws_pipeline.cuh — generic monomorphised persistent work-stealing kernel that
// fuses  for_each+ -> (transform|filter)* -> reduce  into ONE launch.
//
// MUST be included AFTER task.cuh: reuses LightCtx, run_holder_chain_filtered,
// is_cuda_tuple, ArgPack, smem_allocator.
//
// Design (RANGE-COARSENED, unified for single- and multi-level fan-out):
//   * The FIRST for_each fans the seed into n0 level-0 coordinates. We chunk
//     [0,n0) into ~K*R coarse RANGE records {base,count} seeded upfront across
//     per-worker rings (no dynamic push; block-0 never expands the whole fan-out
//     -> bounded rings, no flood).
//   * A persistent grid of R = maxActiveBlocks*SMs blocks drains the range
//     records (own ring + steal). For each record, the block's BS threads split
//     its `count` level-0 coords; each coord runs the serial subtree over
//     for_each levels [1,DEPTH) (heterogeneous fe functors) then the
//     transform/filter tail [Mid0,Mid1) via run_holder_chain_filtered, folding
//     into a per-thread accumulator. One block cg-reduce + one commit at exit.
//   * DEPTH=1: count coords/record, block-parallel map-reduce. DEPTH>=2: G=1
//     (count=1), one thread runs each big subtree (~n0 busy threads).
//
// Reduce commits into a caller-supplied Reducer::value_type* (== the field a
// ReducerMetadata exposes), so the future resolves as for typed_reduce_kernel.

#include <andes/utils/ws_ring.cuh>
#include <andes/utils/smem_allocator.cuh>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdint>

namespace andes {

// Range of level-0 coordinates [base, base+count).
struct WsRec { uint32_t base; uint32_t count; };

// Runtime opt-out: ANDES_NO_WS=1 routes WS-eligible flows through the bulk-sync
// executor instead (A/B comparison / disable). Default: WS on.
inline bool ws_pipeline_enabled() {
    static int e = -1;
    if (e < 0) { const char* v = getenv("ANDES_NO_WS"); e = (v && v[0] && v[0] != '0') ? 0 : 1; }
    return e != 0;
}

// Extract the scalar a reducer folds from a run_holder_chain_filtered result
// (a CudaTuple, an ArgPack for an empty middle, or a raw scalar).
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

// Serial subtree for one level-L coordinate: expand for_each levels [L,DEPTH)
// with nested loops (heterogeneous fe functors), then run the transform/filter
// middle [Mid0,Mid1) and fold into `acc`. `coord` is this node's IMMEDIATE coord.
template<size_t L, size_t DEPTH, size_t Mid0, size_t Mid1,
         typename Reducer, typename HC, typename ExecT, typename ArgPackT>
__device__ void ws_serial_subtree(HC& holders, ExecT* exec, smem_allocator& alloc,
                                  ArgPackT seed, uint32_t coord,
                                  typename Reducer::value_type& acc) {
    if constexpr (L < DEPTH) {
        LightCtx<1, ExecT> ctx{alloc, exec, (uint64_t)coord, 0};
        auto dims = seed.apply_with_context(holders.holders.template get<L>(), ctx);
        uint64_t n = dims.get_size();
        for (uint64_t i = 0; i < n; i++)
            ws_serial_subtree<L + 1, DEPTH, Mid0, Mid1, Reducer>(holders, exec, alloc, seed, (uint32_t)i, acc);
    } else {
        LightCtx<1, ExecT> ctx{alloc, exec, (uint64_t)coord, 0};
        bool alive = true;
        auto result = run_holder_chain_filtered<Mid0, Mid1>(holders, ctx, seed, alive);
        if (alive) acc = Reducer::combine(acc, ws_extract_value(result));
    }
}

// The persistent range-draining kernel.
template<typename HC, typename ExecT, typename ArgPackT, typename Reducer,
         size_t DEPTH, size_t Mid0, size_t Mid1, uint32_t BS>
__global__ void ws_pipeline_kernel(HC holders, ExecT* exec, ArgPackT seed,
                                   WSRing<WsRec>* rings, int R,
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

    __shared__ uint32_t s_base, s_count;
    __shared__ int      s_state;   // 0 = work broadcast, 1 = done

    value_type acc = Reducer::default_value();

    for (;;) {
        if (threadIdx.x == 0) {
            uint32_t n = 0;
            unsigned long long idx = myring->bulk_claim(1, &n);
            WsRec r{0, 0}; bool have = false;
            if (n > 0) { r = myring->read_claimed(idx); have = true; }
            else {
                unsigned int start = (unsigned int)clock64() % (unsigned)R;
                for (int k = 0; k < R; k++) {
                    int v = (int)((start + (unsigned)k) % (unsigned)R);
                    if (v == wid) continue;
                    uint32_t sn = 0;
                    unsigned long long sidx = rings[v].bulk_claim(1, &sn);
                    if (sn > 0) { r = rings[v].read_claimed(sidx); have = true; break; }
                }
            }
            s_base = r.base; s_count = r.count; s_state = have ? 0 : 1;
        }
        __syncthreads();
        if (s_state == 1) break;   // records are pre-seeded (never re-added) -> all empty means done

        uint32_t base = s_base, cnt = s_count;
        for (uint32_t off = threadIdx.x; off < cnt; off += BS)
            ws_serial_subtree<1, DEPTH, Mid0, Mid1, Reducer>(holders, exec, alloc, seed, base + off, acc);
        __syncthreads();
    }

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

template<typename Reducer>
__global__ void ws_init_accum(typename Reducer::value_type* accum) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *accum = Reducer::default_value();
}

// Per-level fan-out probe (single thread): fan-out at coord 0 for each fe level.
// out[0]=n0 (level-0 fan-out) sizes the chunking; out[1..DEPTH) size the subtree.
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

__global__ inline void ws_reset_rings(WSRing<WsRec>* rings, int R) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R) { rings[i].head = 0; rings[i].tail = 0; }
}
// Seed `total` range records {i*G, min(G, n0-i*G)} round-robin across rings.
__global__ inline void ws_seed_ranges(WSRing<WsRec>* rings, int R, uint32_t n0, uint32_t G, uint32_t total) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        uint32_t base = i * G;
        uint32_t cnt  = (base + G <= n0) ? G : (n0 - base);
        WsRec r{base, cnt};
        rings[i % (uint32_t)R].push(r);
    }
}

// Process-wide reusable scratch (rings + probe buffer + cached prop), grown on
// demand and reused across submits (per-submit ring alloc was ~13 ms).
struct WsScratch {
    WSRing<WsRec>* d_rings = nullptr;
    WsRec*         d_buf   = nullptr;
    int*           d_ready = nullptr;
    uint64_t*      d_fan   = nullptr;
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
    }
};
inline WsScratch& ws_scratch() { static WsScratch s; return s; }

// Host orchestrator: probe -> chunk level-0 into ~4*R range records -> seed ->
// launch -> commit to d_result.
template<typename Reducer, size_t DEPTH, size_t Mid0, size_t Mid1, uint32_t BS = 256,
         typename HC, typename ExecT, typename AP>
inline void ws_run_pipeline(HC hc, ExecT* exec, AP seed, typename Reducer::value_type* d_result) {
    WsScratch& s = ws_scratch();
    const cudaDeviceProp& prop = s.get_prop();

    int maxb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxb, ws_pipeline_kernel<HC, ExecT, AP, Reducer, DEPTH, Mid0, Mid1, BS>, BS, 0);
    if (maxb < 1) maxb = 1;
    int R = maxb * prop.multiProcessorCount;

    s.ensure_fan((int)DEPTH);
    ws_probe_fanout<DEPTH><<<1, 1>>>(hc, exec, seed, s.d_fan);
    cudaDeviceSynchronize();
    uint64_t h_fan[DEPTH]; cudaMemcpy(h_fan, s.d_fan, sizeof(uint64_t) * DEPTH, cudaMemcpyDeviceToHost);

    uint64_t n0 = h_fan[0]; if (n0 == 0) n0 = 1;
    // work per level-0 coord = product of the remaining fan-outs.
    uint64_t work_per_coord = 1;
    for (uint32_t d = 1; d < DEPTH; d++) work_per_coord *= (h_fan[d] ? h_fan[d] : 1);

    // Chunk size G: aim for ~4*R records for load balance across blocks; but keep
    // G=1 when each coord is already a big subtree (work_per_coord large), so
    // multi-level fan-out gets ~n0 busy workers.
    uint64_t target_records = (uint64_t)4 * (uint64_t)R;
    uint64_t G = (n0 + target_records - 1) / target_records;
    if (G < 1) G = 1;
    if (work_per_coord >= 1024) G = 1;   // subtree already >= grain floor per coord
    uint64_t total = (n0 + G - 1) / G;

    uint64_t per_ring = (total + (uint64_t)R - 1) / (uint64_t)R;
    unsigned long long cap = 1; while (cap < per_ring + 64) cap <<= 1; if (cap < 64) cap = 64;
    s.ensure_rings(R, cap);

    uint32_t launch_smem = ((((BS + 31) / 32) * (uint32_t)sizeof(typename Reducer::value_type)) + 15u) / 16u * 16u;

    ws_reset_rings<<<(R + 255) / 256, 256>>>(s.d_rings, R);
    ws_seed_ranges<<<(uint32_t)((total + 255) / 256), 256>>>(s.d_rings, R, (uint32_t)n0, (uint32_t)G, (uint32_t)total);
    ws_init_accum<Reducer><<<1, 1>>>(d_result);
    ws_pipeline_kernel<HC, ExecT, AP, Reducer, DEPTH, Mid0, Mid1, BS>
        <<<R, BS, launch_smem>>>(hc, exec, seed, s.d_rings, R, d_result, 0u);
    cudaDeviceSynchronize();
}

// resolve a submission DeviceFuture from the reduced accumulator.
template<typename Future, typename VT>
__global__ void ws_finalize_kernel(Future* fut, VT* accum) {
    if (blockIdx.x == 0 && threadIdx.x == 0) fut->set(wrap(*accum));
}

// build the kernel HolderChain from the flow chain's first K holders (drops the
// trailing reduce holder).
template<typename Tuple, size_t... Is>
__host__ __device__ inline auto ws_tuple_prefix(const Tuple& t, std::index_sequence<Is...>) {
    return make_tuple(t.template get<Is>()...);
}

// SFINAE: a holder's lambda_type, or void if it has none.
template<typename H, typename = void> struct ws_reducer_of { using type = void; };
template<typename H> struct ws_reducer_of<H, std::void_t<typename H::lambda_type>> {
    using type = typename H::lambda_type;
};

// Compile-time facts over the ORIGINAL flow chain + the canonical-shape gate.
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
    static constexpr size_t depth   = impl<std::make_index_sequence<N>>::depth;
    static constexpr bool   all_bs1 = impl<std::make_index_sequence<N>>::all_bs1;
    static constexpr bool last_is_reduce =
        (N > 0) && (HCFull::template holder_at<last>::operation == operator_type::REDUCE);
    static constexpr bool reduce_fast =
        ws_has_fast_reduce<typename HCFull::template holder_at<last>>::value;
    using Reducer = typename ws_reducer_of<typename HCFull::template holder_at<last>>::type;
    static constexpr size_t mid0 = depth;
    static constexpr size_t mid1 = last;

    // canonical shape: [0,depth) all FOR_EACH, [depth,N-1) all TRANSFORM/FILTER, [N-1] REDUCE.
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
