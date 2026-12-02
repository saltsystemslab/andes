// Correctness tests for the sort extensions and group chaining:
//   .sort(key_fn) with andes::desc / andes::by keys
//   .top_k(k[, key_fn])                         (k chosen at run time)
//   .sort_comparator(less)                      (merge sort, any trivially copyable element)
//   chaining: a primitive after a primitive (reduce_by_key -> top_k / sort,
//   sort -> scan), a reduce after a primitive, and the auto-close at finalize.
// Every test checks against a host reference; returns mismatches (0 = PASS, -1 = error).

#include "sort_ext_wrapper.h"

#include <andes/andes.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <numeric>
#include <vector>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*, 256>;

#define SX_CK(x)                                                                         \
    do {                                                                                 \
        cudaError_t e_ = (x);                                                            \
        if (e_ != cudaSuccess) {                                                         \
            printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            return -1;                                                                   \
        }                                                                                \
    } while (0)

static TestExecutor* sx_executor() {
    static TestExecutor* executor = nullptr;
    if (executor == nullptr) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
#ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
#endif
        cudaDeviceSynchronize();
        executor = TestExecutor::builder()
                       .max_threads_per_task(1u << 31)
                       .tasks_per_queue(1u << 20)
                       .pool_blocks(1u << 14)
                       .slots_per_block(1024)
                       .build();
        cudaDeviceSynchronize();
    }
    return executor;
}

static inline uint32_t hash32(uint64_t i, uint32_t seed) {
    uint32_t x = (uint32_t)i * 2654435761u + seed;
    x ^= x >> 13;
    x *= 0x5bd1e995u;
    x ^= x >> 15;
    return x;
}

/// Device copy of a host vector (freed by the caller).
template <class T>
static T* to_dev(const std::vector<T>& h) {
    T* d = nullptr;
    const size_t bytes = (h.empty() ? 1 : h.size()) * sizeof(T);
    if (cudaMalloc(&d, bytes) != cudaSuccess) return nullptr;
    if (!h.empty()) cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T>
static T* dev_zeros(size_t n) {
    T* d = nullptr;
    if (cudaMalloc(&d, (n ? n : 1) * sizeof(T)) != cudaSuccess) return nullptr;
    cudaMemset(d, 0xff, (n ? n : 1) * sizeof(T));
    return d;
}
template <class T>
static std::vector<T> to_host(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n) cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
template <class T>
static int mismatches(const char* name, const std::vector<T>& got, const std::vector<T>& want) {
    int bad = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        if (!(got[i] == want[i])) {
            if (bad < 5) fprintf(stderr, "%s: [%zu] got %llu want %llu\n", name, i, (unsigned long long)got[i], (unsigned long long)want[i]);
            ++bad;
        }
    }
    if (bad) fprintf(stderr, "%s: %d of %zu wrong\n", name, bad, want.size());
    return bad;
}

// ============================================================================
// Functors (TU scope: see feedback on cudafe1 + anonymous namespaces)
// ============================================================================

struct SxSpawn {
    uint64_t n;
    template <class C> __device__ DIMS<1> operator()(C&) const { return DIMS<1>((uint32_t)n); }
};
struct SxLoad {
    const uint32_t* a;
    template <class C> __device__ CudaTuple<uint32_t, uint32_t> operator()(C& c) const {
        const uint64_t i = c.get_task_id();
        return wrap(a[i], (uint32_t)i);
    }
};
struct SxKeepOdd {
    template <class C> __device__ bool operator()(C&, uint32_t x, uint32_t) const { return (x & 1u) != 0u; }
};
// key_fn: descending by x, index rides along
struct SxDescKey {
    template <class C> __device__ CudaTuple<desc_key<uint32_t>, uint32_t> operator()(C&, uint32_t x, uint32_t i) const {
        return wrap(desc(x), i);
    }
};
// key_fn: (x & 0xff) descending, then x >> 8 ascending
struct SxByKey {
    template <class C> __device__ CudaTuple<by_key<desc_key<uint32_t>, uint32_t>, uint32_t> operator()(C&, uint32_t x, uint32_t i) const {
        return wrap(by(desc(x & 0xffu), x >> 8), i);
    }
};
// top_k comparator over (x, i) items: larger x first
struct SxXDesc {
    template <class T> __device__ bool operator()(const T& a, const T& b) const { return a.template get<0>() > b.template get<0>(); }
};
struct SxRankIdx {   // top_k: items unchanged, rank = ctx.get_task_id()
    uint32_t* out;
    template <class C, class X> __device__ CudaTuple<> operator()(C& c, X, uint32_t i) const { out[c.get_task_id()] = i; return wrap(); }
};
struct SxWritePosVal {
    uint32_t* out;
    template <class C, class K> __device__ CudaTuple<> operator()(C&, uint64_t pos, K, uint32_t v) const {
        out[pos] = v;
        return wrap();
    }
};

// ---- comparator sort ----
struct SxLoadOne {
    const uint32_t* a;
    template <class C> __device__ CudaTuple<uint32_t> operator()(C& c) const { return wrap(a[c.get_task_id()] & 0xfffu); }
};
struct SxFirst {
    template <class C> __device__ CudaTuple<uint32_t> operator()(C&, uint32_t x, uint32_t) const { return wrap(x); }
};
struct SxLess {
    __device__ bool operator()(uint32_t a, uint32_t b) const { return a < b; }
};
struct SxWriteSorted1 {
    uint32_t* out;
    template <class C> __device__ CudaTuple<> operator()(C&, uint64_t pos, uint32_t v) const { out[pos] = v; return wrap(); }
};
struct SxLoadPair {
    const uint32_t* a;
    template <class C> __device__ CudaTuple<uint32_t, float, uint32_t> operator()(C& c) const {
        const uint64_t i = c.get_task_id();
        return wrap(a[i] & 0x3fu, (float)((a[i] >> 6) & 0xffu) * 0.5f, (uint32_t)i);
    }
};
// (a desc, b asc); the index (third) is not compared: stability decides
struct SxPairLess {
    template <class T> __device__ bool operator()(const T& x, const T& y) const {
        if (x.template get<0>() != y.template get<0>()) return x.template get<0>() > y.template get<0>();
        return x.template get<1>() < y.template get<1>();
    }
};
struct SxWriteIdx3 {
    uint32_t* out;
    template <class C> __device__ CudaTuple<> operator()(C&, uint64_t pos, uint32_t, float, uint32_t i) const { out[pos] = i; return wrap(); }
};

// ---- chaining ----
struct SxIdOne {
    const uint32_t* a; uint32_t mod;
    template <class C> __device__ CudaTuple<uint32_t, uint32_t> operator()(C& c) const { return wrap(a[c.get_task_id()] % mod, 1u); }
};
struct SxByCount {   // (id, count) items, most common first; structured bindings
    template <class T> __device__ bool operator()(const T& a, const T& b) const {
        auto [ida, ca] = a;
        auto [idb, cb] = b;
        (void)ida; (void)idb;
        return ca > cb;
    }
};
struct SxRankOut {
    uint32_t* ids; uint32_t* cnts;
    template <class C> __device__ CudaTuple<> operator()(C& c, uint32_t id, uint32_t cnt) const {
        ids[c.get_task_id()] = id; cnts[c.get_task_id()] = cnt;
        return wrap();
    }
};
struct SxKeyByKey {   // (id, count) -> key id, value count
    template <class C> __device__ CudaTuple<uint32_t, uint32_t> operator()(C&, uint32_t id, uint32_t cnt) const { return wrap(id, cnt); }
};
struct SxSortedOut {
    uint32_t* ids; uint32_t* cnts;
    template <class C> __device__ CudaTuple<> operator()(C&, uint64_t pos, uint32_t id, uint32_t cnt) const {
        ids[pos] = id; cnts[pos] = cnt;
        return wrap();
    }
};
struct SxSortedVal {   // after sort: (pos, key, value) -> the key, for a scan
    template <class C> __device__ CudaTuple<uint32_t> operator()(C&, uint64_t, uint32_t k, uint32_t) const { return wrap(k); }
};
struct SxScanOut {
    uint32_t* out;
    template <class C> __device__ CudaTuple<> operator()(C& c, uint32_t excl, uint32_t) const { out[c.get_task_id()] = excl; return wrap(); }
};
struct SxCountOnly {
    template <class C> __device__ CudaTuple<uint32_t> operator()(C&, uint32_t, uint32_t cnt) const { return wrap(cnt); }
};

// ============================================================================
// Tests
// ============================================================================

static std::vector<uint32_t> sx_input(uint64_t n, uint32_t seed) {
    std::vector<uint32_t> h(n);
    for (uint64_t i = 0; i < n; ++i) h[i] = hash32(i, seed);
    return h;
}

/// mode 0: .sort(desc key_fn)   1: .sort(by key_fn)   2: filter + .sort(desc key_fn)   3: no close (auto)
static int run_sort_keyfn(const char* name, uint64_t n, int mode) {
    TestExecutor* e = sx_executor();
    if (!e) return -1;
    auto h = sx_input(n, 7);
    if (mode == 0 || mode == 3) for (auto& x : h) x &= 0x3ffu;          // duplicates: stability matters
    uint32_t* d_a = to_dev(h);
    uint32_t* d_out = dev_zeros<uint32_t>(n);
    if (mode == 0) {
        auto f = flow(e).for_each(SxSpawn{n}).transform(SxLoad{d_a}).sort(SxDescKey{}).transform(SxWritePosVal{d_out}).close().finalize();
        f.submit(); e->launch_tasks();
    } else if (mode == 1) {
        auto f = flow(e).for_each(SxSpawn{n}).transform(SxLoad{d_a}).sort(SxByKey{}).transform(SxWritePosVal{d_out}).close().finalize();
        f.submit(); e->launch_tasks();
    } else if (mode == 2) {
        auto f = flow(e).for_each(SxSpawn{n}).transform(SxLoad{d_a}).filter(SxKeepOdd{}).sort(SxDescKey{})
                     .transform(SxWritePosVal{d_out}).close().finalize();
        f.submit(); e->launch_tasks();
    } else {
        auto f = flow(e).for_each(SxSpawn{n}).transform(SxLoad{d_a}).sort(SxDescKey{}).transform(SxWritePosVal{d_out}).finalize();
        f.submit(); e->launch_tasks();
    }
    SX_CK(cudaDeviceSynchronize());
    std::vector<uint32_t> idx;
    for (uint32_t i = 0; i < n; ++i) if (mode != 2 || (h[i] & 1u)) idx.push_back(i);
    if (mode == 1) {
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
            const uint32_t la = h[a] & 0xffu, lb = h[b] & 0xffu;
            if (la != lb) return la > lb;
            return (h[a] >> 8) < (h[b] >> 8);
        });
    } else {
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return h[a] > h[b]; });
    }
    const int bad = mismatches(name, to_host(d_out, idx.size()), idx);
    cudaFree(d_a); cudaFree(d_out);
    return bad;
}

extern "C" int test_sort_keyfn_desc(uint64_t n)      { return run_sort_keyfn("sort_keyfn_desc", n, 0); }
extern "C" int test_sort_keyfn_by(uint64_t n)        { return run_sort_keyfn("sort_keyfn_by", n, 1); }
extern "C" int test_sort_keyfn_filtered(uint64_t n)  { return run_sort_keyfn("sort_keyfn_filtered", n, 2); }
extern "C" int test_sort_auto_close(uint64_t n)      { return run_sort_keyfn("sort_auto_close", n, 3); }

/// mode 0: .top_k(k, comparator)   1: .top_k(k) on a desc() radix key
static int run_top_k(uint64_t n, uint64_t k, int mode) {
    TestExecutor* e = sx_executor();
    if (!e) return -1;
    auto h = sx_input(n, 11);
    for (auto& x : h) x &= 0xffffu;
    uint32_t* d_a = to_dev(h);
    const uint64_t m = std::min<uint64_t>(k, n);
    uint32_t* d_out = dev_zeros<uint32_t>(n + 1);
    if (mode == 0) {
        auto f = flow(e).for_each(SxSpawn{n}).transform(SxLoad{d_a}).top_k(k, SxXDesc{}).transform(SxRankIdx{d_out}).finalize();
        f.submit(); e->launch_tasks();
    } else {
        auto f = flow(e).for_each(SxSpawn{n}).transform(SxLoad{d_a}).transform(SxDescKey{}).top_k(k).transform(SxRankIdx{d_out}).finalize();
        f.submit(); e->launch_tasks();
    }
    SX_CK(cudaDeviceSynchronize());
    std::vector<uint32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0u);
    std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return h[a] > h[b]; });
    idx.resize(m);
    auto got = to_host(d_out, m + 1);
    int bad = mismatches("top_k", std::vector<uint32_t>(got.begin(), got.begin() + m), idx);
    if (got[m] != 0xffffffffu && m < n) { fprintf(stderr, "top_k: wrote past rank k-1\n"); ++bad; }
    cudaFree(d_a); cudaFree(d_out);
    return bad;
}
extern "C" int test_top_k(uint64_t n, uint64_t k)     { return run_top_k(n, k, 0); }
extern "C" int test_top_k_key(uint64_t n, uint64_t k) { return run_top_k(n, k, 1); }

/// mode 0: u32 elements   1: filtered u32   2: (u32, float, idx) tuple elements
static int run_sort_cmp(const char* name, uint64_t n, int mode) {
    TestExecutor* e = sx_executor();
    if (!e) return -1;
    auto h = sx_input(n, 19);
    uint32_t* d_a = to_dev(h);
    uint32_t* d_out = dev_zeros<uint32_t>(n);
    std::vector<uint32_t> want;
    if (mode == 0) {
        auto f = flow(e).for_each(SxSpawn{n}).transform(SxLoadOne{d_a}).sort_comparator(SxLess{}).transform(SxWriteSorted1{d_out}).finalize();
        f.submit(); e->launch_tasks();
        for (auto x : h) want.push_back(x & 0xfffu);
        std::stable_sort(want.begin(), want.end());
    } else if (mode == 1) {
        auto f = flow(e).for_each(SxSpawn{n}).transform(SxLoad{d_a}).filter(SxKeepOdd{}).transform(SxFirst{})
                     .sort_comparator(SxLess{}).transform(SxWriteSorted1{d_out}).finalize();
        f.submit(); e->launch_tasks();
        for (auto x : h) if (x & 1u) want.push_back(x);
        std::stable_sort(want.begin(), want.end());
    } else {
        auto f = flow(e).for_each(SxSpawn{n}).transform(SxLoadPair{d_a}).sort_comparator(SxPairLess{}).transform(SxWriteIdx3{d_out}).finalize();
        f.submit(); e->launch_tasks();
        want.resize(n);
        std::iota(want.begin(), want.end(), 0u);
        std::stable_sort(want.begin(), want.end(), [&](uint32_t a, uint32_t b) {
            const uint32_t xa = h[a] & 0x3fu, xb = h[b] & 0x3fu;
            if (xa != xb) return xa > xb;
            return ((h[a] >> 6) & 0xffu) < ((h[b] >> 6) & 0xffu);
        });
    }
    SX_CK(cudaDeviceSynchronize());
    const int bad = mismatches(name, to_host(d_out, want.size()), want);
    cudaFree(d_a); cudaFree(d_out);
    return bad;
}

extern "C" int test_sort_cmp_u32(uint64_t n)      { return run_sort_cmp("sort_cmp_u32", n, 0); }
extern "C" int test_sort_cmp_filtered(uint64_t n) { return run_sort_cmp("sort_cmp_filtered", n, 1); }
extern "C" int test_sort_cmp_tuple(uint64_t n)    { return run_sort_cmp("sort_cmp_tuple", n, 2); }

static std::map<uint32_t, uint32_t> sx_counts(const std::vector<uint32_t>& h, uint32_t mod) {
    std::map<uint32_t, uint32_t> c;
    for (auto x : h) ++c[x % mod];
    return c;
}

/// reduce_by_key -> top_k (the AoC 2026 day 1 shape): the k most common ids.
extern "C" int test_chain_rbk_top_k(uint64_t n, uint64_t k) {
    TestExecutor* e = sx_executor();
    if (!e) return -1;
    const uint32_t mod = 997;
    auto h = sx_input(n, 23);
    uint32_t* d_a = to_dev(h);
    uint32_t* d_ids = dev_zeros<uint32_t>(k + 1);
    uint32_t* d_cnt = dev_zeros<uint32_t>(k + 1);
    auto f = flow(e).for_each(SxSpawn{n}).transform(SxIdOne{d_a, mod})
                 .reduce_by_key(andes::sum_reducer<uint32_t>())
                 .top_k(k, SxByCount{})
                 .transform(SxRankOut{d_ids, d_cnt})
                 .finalize();
    f.submit(); e->launch_tasks();
    SX_CK(cudaDeviceSynchronize());
    // want: counts descending; ties by the order the ids came out of reduce_by_key
    // (unspecified), so compare the count sequence and that each id has its count.
    auto c = sx_counts(h, mod);
    std::vector<uint32_t> counts;
    for (auto& [id, cnt] : c) counts.push_back(cnt);
    std::sort(counts.begin(), counts.end(), std::greater<>());
    const uint64_t m = std::min<uint64_t>(k, counts.size());
    counts.resize(m);
    auto gi = to_host(d_ids, m), gc = to_host(d_cnt, m);
    int bad = mismatches("chain_rbk_top_k counts", gc, counts);
    for (uint64_t r = 0; r < m; ++r) if (c[gi[r]] != gc[r]) { if (bad < 5) fprintf(stderr, "rank %llu: id %u has %u, got %u\n", (unsigned long long)r, gi[r], c[gi[r]], gc[r]); ++bad; }
    cudaFree(d_a); cudaFree(d_ids); cudaFree(d_cnt);
    return bad;
}

/// reduce_by_key -> sort by key: the distinct ids ascending with their counts.
extern "C" int test_chain_rbk_sort(uint64_t n) {
    TestExecutor* e = sx_executor();
    if (!e) return -1;
    const uint32_t mod = n < 5000 ? 61u : 40009u;
    auto h = sx_input(n, 29);
    uint32_t* d_a = to_dev(h);
    uint32_t* d_ids = dev_zeros<uint32_t>(n);
    uint32_t* d_cnt = dev_zeros<uint32_t>(n);
    auto f = flow(e).for_each(SxSpawn{n}).transform(SxIdOne{d_a, mod})
                 .reduce_by_key(andes::sum_reducer<uint32_t>())
                 .sort(SxKeyByKey{})
                 .transform(SxSortedOut{d_ids, d_cnt})
                 .finalize();
    f.submit(); e->launch_tasks();
    SX_CK(cudaDeviceSynchronize());
    auto c = sx_counts(h, mod);
    std::vector<uint32_t> wi, wc;
    for (auto& [id, cnt] : c) { wi.push_back(id); wc.push_back(cnt); }
    int bad = mismatches("chain_rbk_sort ids", to_host(d_ids, wi.size()), wi);
    bad += mismatches("chain_rbk_sort counts", to_host(d_cnt, wc.size()), wc);
    cudaFree(d_a); cudaFree(d_ids); cudaFree(d_cnt);
    return bad;
}

/// sort -> scan: exclusive prefix sums of the values in sorted order.
extern "C" int test_chain_sort_scan(uint64_t n) {
    TestExecutor* e = sx_executor();
    if (!e) return -1;
    auto h = sx_input(n, 31);
    for (auto& x : h) x &= 0xffffu;
    uint32_t* d_a = to_dev(h);
    uint32_t* d_out = dev_zeros<uint32_t>(n);
    auto f = flow(e).for_each(SxSpawn{n}).transform(SxLoad{d_a})
                 .sort()
                 .transform(SxSortedVal{})
                 .scan(andes::sum_reducer<uint32_t>())
                 .transform(SxScanOut{d_out})
                 .finalize();
    f.submit(); e->launch_tasks();
    SX_CK(cudaDeviceSynchronize());
    std::vector<uint32_t> s = h;
    std::sort(s.begin(), s.end());
    std::vector<uint32_t> want(n);
    uint32_t acc = 0;
    for (uint64_t i = 0; i < n; ++i) { want[i] = acc; acc += s[i]; }
    const int bad = mismatches("chain_sort_scan", to_host(d_out, n), want);
    cudaFree(d_a); cudaFree(d_out);
    return bad;
}

/// reduce_by_key -> reduce: the counts over all distinct ids add up to n.
extern "C" int test_chain_rbk_reduce(uint64_t n) {
    TestExecutor* e = sx_executor();
    if (!e) return -1;
    auto h = sx_input(n, 37);
    uint32_t* d_a = to_dev(h);
    auto f = flow(e).for_each(SxSpawn{n}).transform(SxIdOne{d_a, 1009u})
                 .reduce_by_key(andes::sum_reducer<uint32_t>())
                 .transform(SxCountOnly{})
                 .reduce(andes::sum_reducer<uint32_t>())
                 .finalize_with_result();
    auto r = f.submit(); e->launch_tasks();
    SX_CK(cudaDeviceSynchronize());
    const uint64_t got = r.was_skipped() ? 0 : (uint64_t)r.get();
    cudaFree(d_a);
    if (got != n) { fprintf(stderr, "chain_rbk_reduce: got %llu want %llu\n", (unsigned long long)got, (unsigned long long)n); return 1; }
    return 0;
}

struct SxIdOnly {   // top_k items (id, count) -> id, for a product
    template <class C> __device__ CudaTuple<int64_t> operator()(C&, uint32_t id, uint32_t) const { return wrap((int64_t)id); }
};
struct SxLoadId {
    const uint32_t* a;
    template <class C> __device__ CudaTuple<uint32_t, uint32_t> operator()(C& c) const { return wrap(a[c.get_task_id()], 1u); }
};

/// reduce_by_key -> top_k(3, comparator) -> transform -> reduce(product): the day 1
/// answer in one flow. Id j appears j times (j = 1..m), so the top 3 are m, m-1, m-2.
extern "C" int test_chain_top_k_product(uint64_t n) {
    TestExecutor* e = sx_executor();
    if (!e) return -1;
    uint32_t m = 0;
    while ((uint64_t)(m + 1) * (m + 2) / 2 <= n) ++m;
    if (m < 3) return 0;
    std::vector<uint32_t> h;
    for (uint32_t j = 1; j <= m; ++j) for (uint32_t r = 0; r < j; ++r) h.push_back(j);
    for (size_t i = h.size(); i > 1; --i) std::swap(h[i - 1], h[hash32(i, 3) % i]);   // shuffle
    const uint64_t len = h.size();
    uint32_t* d_a = to_dev(h);
    auto f = flow(e).for_each(SxSpawn{len}).transform(SxLoadId{d_a})
                 .reduce_by_key(andes::sum_reducer<uint32_t>())
                 .top_k(3, SxByCount{})
                 .transform(SxIdOnly{})
                 .reduce(andes::product_reducer<int64_t>())
                 .finalize_with_result();
    auto r = f.submit(); e->launch_tasks();
    SX_CK(cudaDeviceSynchronize());
    const int64_t got = r.was_skipped() ? 0 : (int64_t)r.get();
    const int64_t want = (int64_t)m * (m - 1) * (m - 2);
    cudaFree(d_a);
    if (got != want) { fprintf(stderr, "chain_top_k_product: m=%u got %lld want %lld\n", m, (long long)got, (long long)want); return 1; }
    return 0;
}

struct SxSortedCnt {   // after sort by id: (pos, id, count) -> count
    template <class C> __device__ CudaTuple<uint32_t> operator()(C&, uint64_t, uint32_t, uint32_t cnt) const { return wrap(cnt); }
};
struct SxInclusive {   // after scan: (exclusive, value) -> inclusive prefix
    template <class C> __device__ CudaTuple<uint64_t> operator()(C&, uint32_t excl, uint32_t v) const { return wrap((uint64_t)excl + v); }
};

/// A [] __device__ lambda in a flow long enough (> ANDES_FLOW_SEGMENT fused groups)
/// to use the segment table: reduce_by_key -> sort -> scan -> reduce. The table used
/// to be a __device__ variable template whose host registration could not name the
/// lambda's closure type (nvcc's stub wrote `::`), so this failed to compile.
/// The inclusive prefix of the counts in id order ends at n: max == n.
extern "C" int test_chain_long_lambda(uint64_t n) {
    TestExecutor* e = sx_executor();
    if (!e) return -1;
    auto h = sx_input(n, 43);
    uint32_t* d_a = to_dev(h);
    auto f = flow(e).for_each([n] __device__ (auto&) -> DIMS<1> { return DIMS<1>((uint32_t)n); })
                 .transform(SxIdOne{d_a, 211u})
                 .reduce_by_key(andes::sum_reducer<uint32_t>())
                 .sort(SxKeyByKey{})
                 .transform(SxSortedCnt{})
                 .scan(andes::sum_reducer<uint32_t>())
                 .transform(SxInclusive{})
                 .reduce(andes::max_reducer<uint64_t>())
                 .finalize_with_result();
    auto r = f.submit(); e->launch_tasks();
    SX_CK(cudaDeviceSynchronize());
    const uint64_t got = r.was_skipped() ? 0 : (uint64_t)r.get();
    cudaFree(d_a);
    if (got != n) { fprintf(stderr, "chain_long_lambda: got %llu want %llu\n", (unsigned long long)got, (unsigned long long)n); return 1; }
    return 0;
}
