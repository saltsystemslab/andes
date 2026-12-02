// SPDX-License-Identifier: BSD-3-Clause
//
// SORT_CMP: stable comparison sort of a [T|F]* SORT_CMP [T|F]* CLOSE group.
// Included from task.cuh after the radix sort (uses its helpers); not a standalone header.
//
// Each logical task produces one element E with the holders before SORT_CMP; the
// holders after it run once per surviving element with (sorted_position, E...).
// Records are (E, logical index); the index breaks ties, so every comparison is a
// strict total order and the sort is stable whatever the user comparator does on
// equal elements. Filtered-out tasks become "dead" records that order after every
// live one, so runs keep a fixed size and the live prefix [0, n_alive) is the output.
//
//   produce : one block per tile of sortcmp_tile records: run the upstream holders,
//             block merge sort in shared memory (registers -> merge path rounds),
//             write the sorted run. The last block tail-launches the merge passes
//             and the final kernel (tail launches from one grid run in order).
//   merge   : run width w -> 2w; each block emits one tile of output: merge-path
//             co-ranks for its first / last output, the two input slices staged
//             in shared memory, then a merge-path split per thread.
//   final   : the downstream holders on (position, E...) for positions < n_alive;
//             close forward as in the radix sort; the last block frees the scratch.
// Merge sort costs O(n log n) comparisons: use .sort(key_fn) when a key exists.

#ifndef ANDES_SORTCMP_BT
#define ANDES_SORTCMP_BT 256
#endif

constexpr uint32_t sortcmp_bt = ANDES_SORTCMP_BT;

/// Locate the (single) SORT_CMP holder of a group; num_holders if absent.
template<typename HCT>
constexpr size_t sortcmp_holder_index() {
    return []<size_t... Is>(std::index_sequence<Is...>) constexpr {
        size_t idx = HCT::num_holders;
        ((HCT::template holder_at<Is>::operation == operator_type::SORT_CMP && idx == HCT::num_holders ? (idx = Is) : 0), ...);
        return idx;
    }(std::make_index_sequence<HCT::num_holders>{});
}
/// Eligibility: last holder CLOSE, exactly one SORT_CMP, every other middle holder TRANSFORM/FILTER.
template<typename HCT>
constexpr bool chain_is_sortcmp_close() {
    if constexpr (HCT::num_holders < 2) {
        return false;
    } else if constexpr (HCT::template holder_at<HCT::num_holders - 1>::operation != operator_type::CLOSE) {
        return false;
    } else {
        return []<size_t... Is>(std::index_sequence<Is...>) constexpr {
            constexpr size_t n_cmp = ((HCT::template holder_at<Is>::operation == operator_type::SORT_CMP ? 1 : 0) + ... + 0);
            return n_cmp == 1 &&
                   ((HCT::template holder_at<Is>::operation == operator_type::SORT_CMP ||
                     is_typed_kernel_middle_op(HCT::template holder_at<Is>::operation)) && ...);
        }(std::make_index_sequence<HCT::num_holders - 1>{});
    }
}

template<typename R> struct sortcmp_elem_of { using type = CudaTuple<std::decay_t<R>>; };
template<typename... Xs> struct sortcmp_elem_of<ArgPack<Xs...>> { using type = CudaTuple<std::decay_t<Xs>...>; };
template<typename... Xs> struct sortcmp_elem_of<CudaTuple<Xs...>> { using type = CudaTuple<std::decay_t<Xs>...>; };

template<typename E>
struct SortCmpRec {
    E e;
    uint32_t idx;      // logical task index; 0xffffffff = dead (filtered out)
};

/// Element / record types and the comparator of a SORT_CMP group.
template<typename KArgs, typename ExecutorType>
struct SortCmpTypes {
    using HCT = typename KArgs::holder_chain_type_alias;
    static constexpr size_t S = sortcmp_holder_index<HCT>();
    using LCtx = LightCtx<1, ExecutorType, KArgs::n_dims>;
    using R = typename UpstreamResult<S, HCT, LCtx, std::decay_t<decltype(std::declval<KArgs&>().args)>>::type;
    using E = typename sortcmp_elem_of<R>::type;
    using Rec = SortCmpRec<E>;
    using Cmp = decltype(std::declval<typename HCT::template holder_at<S>::lambda_type&>().cmp);
    static_assert(std::is_trivially_copyable_v<E>, ".sort_comparator(): elements must be trivially copyable");
    static_assert(sizeof(Rec) <= 64, ".sort_comparator(): elements of at most 56 bytes");
    static constexpr uint32_t ipt = sizeof(Rec) <= 24 ? 4u : (sizeof(Rec) <= 40 ? 2u : 1u);
    static constexpr uint32_t tile = sortcmp_bt * ipt;
};

template<typename E> struct sortcmp_arity;
template<typename... Xs> struct sortcmp_arity<CudaTuple<Xs...>> { static constexpr size_t value = sizeof...(Xs); };

/// Strict total order on records: dead last, then the user's less, then the logical index.
template<typename Cmp, typename E>
struct SortCmpLess {
    Cmp cmp;
    __device__ __forceinline__ bool user(const E& a, const E& b) const {
        if constexpr (sortcmp_arity<E>::value == 1) return (bool)cmp(a.template get<0>(), b.template get<0>());
        else return (bool)cmp(a, b);
    }
    __device__ __forceinline__ bool operator()(const SortCmpRec<E>& a, const SortCmpRec<E>& b) const {
        if (a.idx == 0xffffffffu) return false;
        if (b.idx == 0xffffffffu) return true;
        if (user(a.e, b.e)) return true;
        if (user(b.e, a.e)) return false;
        return a.idx < b.idx;
    }
};

struct SortCmpScratch {
    uint32_t n;             // logical tasks
    uint32_t n_tiles;       // runs after the block sort
    uint32_t len;           // n_tiles * tile (dead-padded)
    uint32_t n_alive;
    uint32_t passes;        // merge passes; the output is in buf[passes & 1]
    unsigned int exit_ctr[2];
    uint32_t pad;
    void* buf[2];
};

/// Merge-path co-rank: number of elements taken from a[0, na) among the first d
/// outputs of merge(a, b) (a first on ties; ties do not occur: total order).
template<typename Rec, typename Less>
__device__ __forceinline__ uint32_t sortcmp_corank(const Rec* a, uint32_t na, const Rec* b, uint32_t nb, uint32_t d, const Less& less) {
    uint32_t lo = d > nb ? d - nb : 0u, hi = d < na ? d : na;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (less(b[d - 1 - mid], a[mid])) hi = mid; else lo = mid + 1;
    }
    return lo;
}

/// Serially merge `cnt` outputs from a[ai, ae) and b[bi, be) into out.
template<uint32_t IPT, typename Rec, typename Less>
__device__ __forceinline__ void sortcmp_merge_serial(const Rec* a, uint32_t ai, uint32_t ae, const Rec* b, uint32_t bi, uint32_t be,
                                                     Rec (&out)[IPT], const Less& less) {
#pragma unroll
    for (uint32_t k = 0; k < IPT; ++k) {
        const bool take_a = ai < ae && (bi >= be || !less(b[bi], a[ai]));
        if (take_a) out[k] = a[ai++];
        else if (bi < be) out[k] = b[bi++];
    }
}

/// Block merge sort of `tile` records in s (sortcmp_bt threads, IPT each).
template<uint32_t IPT, typename Rec, typename Less>
__device__ __forceinline__ void sortcmp_block_sort(Rec* s, Rec (&r)[IPT], const Less& less) {
    const uint32_t t = threadIdx.x;
    // 1. thread-local sort of IPT registers (odd-even transposition)
#pragma unroll
    for (uint32_t i = 0; i < IPT; ++i) {
#pragma unroll
        for (uint32_t j = (i & 1u); j + 1 < IPT; j += 2) {
            if (less(r[j + 1], r[j])) { Rec x = r[j]; r[j] = r[j + 1]; r[j + 1] = x; }
        }
    }
    // 2. merge runs of w*IPT, w = 1, 2, ..., sortcmp_bt / 2
    for (uint32_t w = 1; w < sortcmp_bt; w <<= 1) {
#pragma unroll
        for (uint32_t k = 0; k < IPT; ++k) s[t * IPT + k] = r[k];
        __syncthreads();
        const uint32_t g = t & ~(2u * w - 1u);                // first thread of this merge pair
        const uint32_t run = w * IPT;
        const Rec* a = s + g * IPT;
        const Rec* b = a + run;
        const uint32_t d = (t - g) * IPT;
        const uint32_t ai = sortcmp_corank(a, run, b, run, d, less);
        sortcmp_merge_serial<IPT>(a, ai, run, b, d - ai, run, r, less);
        __syncthreads();
    }
#pragma unroll
    for (uint32_t k = 0; k < IPT; ++k) s[t * IPT + k] = r[k];
    __syncthreads();
}

template<typename KArgs, typename ExecutorType>
__global__ void sortcmp_merge_kernel(KArgs kargs, SortCmpScratch* scr, uint32_t pass) {
    using T = SortCmpTypes<KArgs, ExecutorType>;
    using Rec = typename T::Rec;
    constexpr uint32_t IPT = T::ipt, TILE = T::tile;
    __shared__ __align__(16) unsigned char s_raw[TILE * sizeof(Rec)];
    __shared__ uint32_t s_rank[2];
    Rec* s = reinterpret_cast<Rec*>(s_raw);
    const SortCmpLess<typename T::Cmp, typename T::E> less{kargs.holder_chain.holders.template get<T::S>().lambda.cmp};
    const Rec* src = static_cast<const Rec*>(scr->buf[pass & 1u]);
    Rec* dst = static_cast<Rec*>(scr->buf[(pass + 1u) & 1u]);
    const uint32_t len = scr->len;
    const uint32_t w = TILE << pass;                           // input run width
    const uint32_t o = blockIdx.x * TILE;                      // this block's first output
    const uint32_t base = o / (2u * w) * (2u * w);
    const uint32_t na = min(w, len - base);
    const uint32_t nb = base + w < len ? min(w, len - base - w) : 0u;
    const Rec* a = src + base;
    const Rec* b = src + base + na;
    const uint32_t d0 = o - base, d1 = min(d0 + TILE, na + nb);
    if (threadIdx.x < 2) s_rank[threadIdx.x] = sortcmp_corank(a, na, b, nb, threadIdx.x ? d1 : d0, less);
    __syncthreads();
    const uint32_t a0 = s_rank[0], a1 = s_rank[1];
    const uint32_t b0 = d0 - a0, b1 = d1 - a1;
    const uint32_t ca = a1 - a0, cb = b1 - b0;
    for (uint32_t i = threadIdx.x; i < ca + cb; i += sortcmp_bt) s[i] = i < ca ? a[a0 + i] : b[b0 + (i - ca)];
    __syncthreads();
    const uint32_t d = threadIdx.x * IPT;
    if (d < ca + cb) {
        const uint32_t ai = sortcmp_corank(s, ca, s + ca, cb, d, less);
        Rec r[IPT];
        sortcmp_merge_serial<IPT>(s, ai, ca, s + ca, d - ai, cb, r, less);
#pragma unroll
        for (uint32_t k = 0; k < IPT; ++k) if (d + k < ca + cb) dst[o + d + k] = r[k];
    }
}

template<typename KArgs, typename ExecutorType>
__global__ void typed_sortcmp_final_kernel(KArgs kargs, ExecutorType* executor, SortCmpScratch* scr, void* close_dest, uint32_t user_smem) {
    ANDES_FPROF_SPAN(C_TYPED);
    using T = SortCmpTypes<KArgs, ExecutorType>;
    using HCT = typename T::HCT;
    using LCtx = typename T::LCtx;
    using Rec = typename T::Rec;
    constexpr size_t S = T::S;
    constexpr size_t run_count = HCT::num_holders - 1;
    constexpr uint32_t IPT = T::ipt, TILE = T::tile;
    using args_t = std::decay_t<decltype(kargs.args)>;
    using close_output = typename CloseOutputType<0, run_count, HCT, args_t>::type;
    __shared__ unsigned int s_win;
    extern __shared__ uint32_t smem[];
    auto allocator = smem_allocator((uint32_t*)smem, user_smem);
    if (threadIdx.x == 0) s_win = 0xffffffffu;
    __syncthreads();
    const Rec* sorted = static_cast<const Rec*>(scr->buf[scr->passes & 1u]);
    const uint32_t n_alive = scr->n_alive;
    bool have_first = false; uint32_t first_idx = 0xffffffffu; close_output first_result{};
#pragma unroll
    for (uint32_t k = 0; k < IPT; ++k) {
        const uint32_t pos = blockIdx.x * TILE + k * sortcmp_bt + threadIdx.x;
        if (pos < n_alive) {
            LCtx ctx{allocator, executor, pos, 0};
            set_fanout_sizes(ctx, kargs);
            const auto e = sorted[pos].e;
            bool alive = true;
            auto post = [&]<size_t... Is>(std::index_sequence<Is...>) {
                return make_arg_pack((uint64_t)pos, e.template get<Is>()...);
            }(std::make_index_sequence<sortcmp_arity<typename T::E>::value>{});
            auto result = run_holder_chain_filtered<S + 1, run_count>(kargs.holder_chain, ctx, post, alive);
            if (alive && !have_first) {
                have_first = true; first_idx = pos;
                using Rr = std::decay_t<decltype(result)>;
                if constexpr (is_arg_pack_v<Rr>) first_result = result;
                else first_result = tuple_to_argpack(result);
            }
        }
    }
    sort_close_forward(kargs, close_dest, have_first, first_idx, first_result, &s_win);
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(&scr->exit_ctr[1], 1u) == gridDim.x - 1) andes::global_free(scr);
    }
}

template<typename KArgs, typename ExecutorType>
__global__ void typed_sortcmp_produce_kernel(KArgs kargs, ExecutorType* executor, uint64_t n, SortCmpScratch* scr,
                                             void* close_dest, uint32_t user_smem) {
    ANDES_FPROF_SPAN(C_TYPED);
    using T = SortCmpTypes<KArgs, ExecutorType>;
    using HCT = typename T::HCT;
    using LCtx = typename T::LCtx;
    using Rec = typename T::Rec;
    using E = typename T::E;
    constexpr size_t S = T::S;
    constexpr uint32_t IPT = T::ipt, TILE = T::tile;
    __shared__ __align__(16) unsigned char s_raw[TILE * sizeof(Rec)];
    __shared__ unsigned int s_alive, s_last;
    extern __shared__ uint32_t smem[];
    Rec* s = reinterpret_cast<Rec*>(s_raw);
    auto allocator = smem_allocator((uint32_t*)smem, user_smem);
    auto local_args = kargs.args;
    const SortCmpLess<typename T::Cmp, E> less{kargs.holder_chain.holders.template get<S>().lambda.cmp};
    if (threadIdx.x == 0) s_alive = 0;
    __syncthreads();
    Rec r[IPT];
    uint32_t alive_cnt = 0;
#pragma unroll
    for (uint32_t k = 0; k < IPT; ++k) {
        const uint64_t lt = (uint64_t)blockIdx.x * TILE + k * sortcmp_bt + threadIdx.x;   // coalesced upstream reads
        r[k].idx = 0xffffffffu;
        if (lt < n) {
            LCtx ctx{allocator, executor, lt, 0};
            set_fanout_sizes(ctx, kargs);
            bool alive = true;
            if constexpr (S == 0) {
                r[k].e = argpack_to_tuple(local_args);
            } else {
                auto res = run_holder_chain_filtered<0, S>(kargs.holder_chain, ctx, local_args, alive);
                if (alive) {
                    using Rr = std::decay_t<decltype(res)>;
                    if constexpr (is_arg_pack_v<Rr>) r[k].e = argpack_to_tuple(res);
                    else if constexpr (is_cuda_tuple<Rr>::value) r[k].e = res;
                    else r[k].e = E(res);
                }
            }
            if (alive) { r[k].idx = (uint32_t)lt; ++alive_cnt; }
        }
    }
    sortcmp_block_sort<IPT>(s, r, less);
    Rec* out = static_cast<Rec*>(scr->buf[0]) + (uint64_t)blockIdx.x * TILE;
    for (uint32_t i = threadIdx.x; i < TILE; i += sortcmp_bt) out[i] = s[i];
    // per-warp then per-block alive count
    for (uint32_t o = 16; o > 0; o >>= 1) alive_cnt += __shfl_down_sync(0xffffffffu, alive_cnt, o);
    if ((threadIdx.x & 31u) == 0 && alive_cnt) atomicAdd(&s_alive, alive_cnt);
    __syncthreads();
    if (threadIdx.x == 0) {
        if (s_alive) atomicAdd(&scr->n_alive, s_alive);
        __threadfence();
        s_last = (atomicAdd(&scr->exit_ctr[0], 1u) == gridDim.x - 1) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_last || threadIdx.x != 0) return;
    __threadfence();
    const uint32_t total = atomicAdd(&scr->n_alive, 0u);
    if (total == 0) { andes::global_free(scr); return; }           // everything filtered: no downstream, no forward
    uint32_t passes = 0;
    while (((uint64_t)TILE << passes) < scr->len) ++passes;
    scr->passes = passes;
    __threadfence();
    for (uint32_t p = 0; p < passes; ++p)
        sortcmp_merge_kernel<KArgs, ExecutorType><<<scr->n_tiles, sortcmp_bt, 0, cudaStreamTailLaunch>>>(kargs, scr, p);
    const uint32_t fblocks = (total + TILE - 1) / TILE;
    typed_sortcmp_final_kernel<KArgs, ExecutorType><<<fblocks, sortcmp_bt, user_smem, cudaStreamTailLaunch>>>(
        kargs, executor, scr, close_dest, user_smem);
}

/// One thread: scratch for n logical tasks (header + two dead-padded record buffers).
template<typename KArgs, typename ExecutorType>
__device__ inline SortCmpScratch* sortcmp_scratch_acquire(uint64_t n) {
    using T = SortCmpTypes<KArgs, ExecutorType>;
    using Rec = typename T::Rec;
    const uint64_t n_tiles = (n + T::tile - 1) / T::tile;
    const uint64_t len = n_tiles * T::tile;
    const uint64_t hdr = scan_align16(sizeof(SortCmpScratch));
    const uint64_t bytes = hdr + 2 * scan_align16(len * sizeof(Rec));
    auto* scr = static_cast<SortCmpScratch*>(andes::global_malloc(bytes));
    andes_assert(scr != nullptr, ".sort_comparator(): scratch allocation failed (", bytes, " bytes)\n");
    scr->n = (uint32_t)n; scr->n_tiles = (uint32_t)n_tiles; scr->len = (uint32_t)len; scr->n_alive = 0; scr->passes = 0;
    scr->exit_ctr[0] = scr->exit_ctr[1] = 0; scr->pad = 0;
    scr->buf[0] = reinterpret_cast<char*>(scr) + hdr;
    scr->buf[1] = reinterpret_cast<char*>(scr) + hdr + scan_align16(len * sizeof(Rec));
    __threadfence();
    return scr;
}
