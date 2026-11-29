// Correctness tests for the .scan(reducer) and .sort() operators.
//
// Shapes exercised (all block size 1, all close()-terminated, as v1 requires):
//   for_each(n) -> transform(load) [-> filter] -> scan(r)  -> transform(write) -> close
//   for_each(n) -> transform(load) [-> filter] -> sort()   -> transform(write) -> close
//
// Inputs are generated on the host with a deterministic hash and copied in;
// outputs are copied back and compared against a host reference (serial
// exclusive scan / std::sort).

#include "scan_sort_wrapper.h"

#include <andes/andes.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*, 256>;

#define SS_CK(x)                                                                     \
    do {                                                                             \
        cudaError_t e_ = (x);                                                        \
        if (e_ != cudaSuccess) {                                                     \
            printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            return -1;                                                               \
        }                                                                            \
    } while (0)

inline void ensure_allocator_scan_sort() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        #ifndef NDEBUG
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        #endif
        cudaDeviceSynchronize();
        initialized = true;
    }
}

// One executor shared by every test in this binary. The large
// max_threads_per_task gives enough task-size buckets for for_each spawns of
// ~2^20 logical tasks (a bare builder only has 11 buckets).
inline TestExecutor* scan_sort_executor() {
    static TestExecutor* executor = nullptr;
    if (executor == nullptr) {
        ensure_allocator_scan_sort();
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

// ============================================================================
// Functors
// ============================================================================

template <class T>
struct SpawnN {
    template <class C>
    __device__ DIMS<1> operator()(C&, const T*, int n) const { return DIMS<1>(n); }
};

template <class T>
struct LoadIn {
    template <class C>
    __device__ CudaTuple<T> operator()(C& c, const T* in, int) const { return wrap(in[c.get_task_id()]); }
};

// Keep keys whose low bit is set (bit-pattern based, so it also works for float).
template <class T>
struct KeepOdd {
    template <class C>
    __device__ bool operator()(C&, T v) const {
        uint32_t u;
        memcpy(&u, &v, 4);
        return (u & 1u) != 0;
    }
};

// Scan downstream: (exclusive_prefix, value). get_task_id() is the logical id.
template <class T>
struct WriteExcl {
    T* out;
    template <class C>
    __device__ CudaTuple<> operator()(C& c, T excl, T) const {
        out[c.get_task_id()] = excl;
        return wrap();
    }
};

// Sort downstream: (sorted_position, key).
template <class T>
struct WriteSorted {
    T* out;
    template <class C>
    __device__ CudaTuple<> operator()(C&, uint64_t pos, T k) const {
        out[pos] = k;
        return wrap();
    }
};

// ============================================================================
// Host-side deterministic input generation
// ============================================================================

static inline uint32_t hash32(uint64_t i, uint32_t seed) {
    uint32_t x = (uint32_t)i * 2654435761u + seed;
    x ^= x >> 13;
    x *= 0x5bd1e995u;
    x ^= x >> 15;
    return x;
}

static inline uint64_t hash64(uint64_t i, uint64_t seed) {
    uint64_t z = i + seed + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

template <class T>
static int copy_in(T** d_in, T** d_out, const std::vector<T>& h_in, uint64_t n, int fill_byte) {
    SS_CK(cudaMalloc(d_in, n * sizeof(T)));
    SS_CK(cudaMalloc(d_out, n * sizeof(T)));
    SS_CK(cudaMemcpy(*d_in, h_in.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    SS_CK(cudaMemset(*d_out, fill_byte, n * sizeof(T)));
    SS_CK(cudaDeviceSynchronize());
    return 0;
}

template <class T>
static int run_and_copy_out(TestExecutor* executor, T* d_in, T* d_out, std::vector<T>& h_out, uint64_t n) {
    executor->launch_tasks();
    SS_CK(cudaDeviceSynchronize());
    SS_CK(cudaGetLastError());
    h_out.resize(n);
    SS_CK(cudaMemcpy(h_out.data(), d_out, n * sizeof(T), cudaMemcpyDeviceToHost));
    SS_CK(cudaFree(d_in));
    SS_CK(cudaFree(d_out));
    return 0;
}

template <class T>
static int count_mismatches(const char* name, const std::vector<T>& got, const std::vector<T>& want, uint64_t n) {
    int bad = 0;
    for (uint64_t i = 0; i < n; ++i) {
        if (memcmp(&got[i], &want[i], sizeof(T)) != 0) {
            if (bad < 5) {
                printf("  %s n=%llu mismatch at %llu: got 0x%llx want 0x%llx\n", name,
                       (unsigned long long)n, (unsigned long long)i,
                       (unsigned long long)got[i], (unsigned long long)want[i]);
            }
            if (bad < (1 << 30)) ++bad;
        }
    }
    if (bad) printf("  %s n=%llu: %d mismatches\n", name, (unsigned long long)n, bad);
    return bad;
}

// float can't be passed to %llx directly; compare through the bit pattern.
static int count_mismatches_f32(const char* name, const std::vector<float>& got, const std::vector<float>& want, uint64_t n) {
    std::vector<uint32_t> g(n), w(n);
    if (n) {
        memcpy(g.data(), got.data(), n * 4);
        memcpy(w.data(), want.data(), n * 4);
    }
    return count_mismatches(name, g, w, n);
}

// ============================================================================
// Scan
// ============================================================================

// Scan / sort after a preceding group in the same flow (regression: the flow's
// type trace had no SCAN / SORT case, so these failed to compile).
struct SpawnFixed {
    uint64_t n;
    template <class C> __device__ DIMS<1> operator()(C&) const { return DIMS<1>((uint32_t)n); }
};
struct PrepPlusOne {
    const uint32_t* in; uint32_t* tmp;
    template <class C> __device__ CudaTuple<> operator()(C& c) const { tmp[c.get_task_id()] = in[c.get_task_id()] + 1u; return wrap(); }
};
struct LoadTmp {
    const uint32_t* tmp;
    template <class C> __device__ CudaTuple<uint32_t> operator()(C& c) const { return wrap(tmp[c.get_task_id()]); }
};

extern "C" int test_scan_after_group_u32(uint64_t n) {
    TestExecutor* e = scan_sort_executor();
    if (!e) return -1;
    std::vector<uint32_t> h_in(n), h_out;
    for (uint64_t i = 0; i < n; ++i) h_in[i] = hash32(i, 29) & 0xffu;
    uint32_t *d_in = nullptr, *d_out = nullptr, *d_tmp = nullptr;
    if (copy_in(&d_in, &d_out, h_in, n, 0xff)) return -1;
    SS_CK(cudaMalloc(&d_tmp, n * sizeof(uint32_t)));

    auto f = flow(e)
                 .for_each(SpawnFixed{n})
                 .transform(PrepPlusOne{d_in, d_tmp})
                 .close()
                 .for_each(SpawnFixed{n})
                 .transform(LoadTmp{d_tmp})
                 .scan(andes::sum_reducer<uint32_t>())
                 .transform(WriteExcl<uint32_t>{d_out})
                 .close()
                 .finalize();
    f.submit();
    if (run_and_copy_out(e, d_in, d_out, h_out, n)) return -1;
    SS_CK(cudaFree(d_tmp));

    std::vector<uint32_t> want(n);
    uint32_t acc = 0;
    for (uint64_t i = 0; i < n; ++i) { want[i] = acc; acc += h_in[i] + 1u; }
    return count_mismatches("scan_after_group_u32", h_out, want, n);
}

extern "C" int test_sort_after_group_u32(uint64_t n) {
    TestExecutor* e = scan_sort_executor();
    if (!e) return -1;
    std::vector<uint32_t> h_in(n), h_out;
    for (uint64_t i = 0; i < n; ++i) h_in[i] = hash32(i, 31);
    uint32_t *d_in = nullptr, *d_out = nullptr, *d_tmp = nullptr;
    if (copy_in(&d_in, &d_out, h_in, n, 0xff)) return -1;
    SS_CK(cudaMalloc(&d_tmp, n * sizeof(uint32_t)));

    auto f = flow(e)
                 .for_each(SpawnFixed{n})
                 .transform(PrepPlusOne{d_in, d_tmp})
                 .close()
                 .for_each(SpawnFixed{n})
                 .transform(LoadTmp{d_tmp})
                 .sort()
                 .transform(WriteSorted<uint32_t>{d_out})
                 .close()
                 .finalize();
    f.submit();
    if (run_and_copy_out(e, d_in, d_out, h_out, n)) return -1;
    SS_CK(cudaFree(d_tmp));

    std::vector<uint32_t> want(n);
    for (uint64_t i = 0; i < n; ++i) want[i] = h_in[i] + 1u;
    std::sort(want.begin(), want.end());
    return count_mismatches("sort_after_group_u32", h_out, want, n);
}

extern "C" int test_scan_sum_u32(uint64_t n) {
    TestExecutor* e = scan_sort_executor();
    if (!e) return -1;
    std::vector<uint32_t> h_in(n), h_out;
    for (uint64_t i = 0; i < n; ++i) h_in[i] = hash32(i, 17) & 0xffu;
    uint32_t *d_in = nullptr, *d_out = nullptr;
    if (copy_in(&d_in, &d_out, h_in, n, 0xff)) return -1;

    auto f = flow(e)
                 .for_each(SpawnN<uint32_t>{})
                 .transform(LoadIn<uint32_t>{})
                 .scan(andes::sum_reducer<uint32_t>())
                 .transform(WriteExcl<uint32_t>{d_out})
                 .close()
                 .finalize();
    f.submit((const uint32_t*)d_in, (int)n);
    if (run_and_copy_out(e, d_in, d_out, h_out, n)) return -1;

    std::vector<uint32_t> want(n);
    uint32_t acc = 0;
    for (uint64_t i = 0; i < n; ++i) { want[i] = acc; acc += h_in[i]; }
    return count_mismatches("scan_sum_u32", h_out, want, n);
}

extern "C" int test_scan_filtered_sum_u32(uint64_t n) {
    TestExecutor* e = scan_sort_executor();
    if (!e) return -1;
    std::vector<uint32_t> h_in(n), h_out;
    for (uint64_t i = 0; i < n; ++i) h_in[i] = hash32(i, 23) & 0xffu;
    uint32_t *d_in = nullptr, *d_out = nullptr;
    if (copy_in(&d_in, &d_out, h_in, n, 0xff)) return -1;   // untouched = 0xffffffff

    auto f = flow(e)
                 .for_each(SpawnN<uint32_t>{})
                 .transform(LoadIn<uint32_t>{})
                 .filter(KeepOdd<uint32_t>{})
                 .scan(andes::sum_reducer<uint32_t>())
                 .transform(WriteExcl<uint32_t>{d_out})
                 .close()
                 .finalize();
    f.submit((const uint32_t*)d_in, (int)n);
    if (run_and_copy_out(e, d_in, d_out, h_out, n)) return -1;

    std::vector<uint32_t> want(n);
    uint32_t acc = 0;
    for (uint64_t i = 0; i < n; ++i) {
        const bool keep = (h_in[i] & 1u) != 0;
        want[i] = keep ? acc : 0xffffffffu;
        if (keep) acc += h_in[i];
    }
    return count_mismatches("scan_filtered_sum_u32", h_out, want, n);
}

extern "C" int test_scan_max_u32(uint64_t n) {
    TestExecutor* e = scan_sort_executor();
    if (!e) return -1;
    std::vector<uint32_t> h_in(n), h_out;
    // Full-range random values plus a slow upward drift so the running max
    // keeps changing across tiles rather than saturating immediately.
    for (uint64_t i = 0; i < n; ++i) h_in[i] = (hash32(i, 31) >> 12) + (uint32_t)(i * 3u);
    uint32_t *d_in = nullptr, *d_out = nullptr;
    if (copy_in(&d_in, &d_out, h_in, n, 0xff)) return -1;

    auto f = flow(e)
                 .for_each(SpawnN<uint32_t>{})
                 .transform(LoadIn<uint32_t>{})
                 .scan(andes::max_reducer<uint32_t>())
                 .transform(WriteExcl<uint32_t>{d_out})
                 .close()
                 .finalize();
    f.submit((const uint32_t*)d_in, (int)n);
    if (run_and_copy_out(e, d_in, d_out, h_out, n)) return -1;

    std::vector<uint32_t> want(n);
    uint32_t acc = 0;   // max_reducer<uint32_t> identity = numeric_limits::lowest() = 0
    for (uint64_t i = 0; i < n; ++i) { want[i] = acc; acc = std::max(acc, h_in[i]); }
    return count_mismatches("scan_max_u32", h_out, want, n);
}

extern "C" int test_scan_sum_u64(uint64_t n) {
    TestExecutor* e = scan_sort_executor();
    if (!e) return -1;
    std::vector<uint64_t> h_in(n), h_out;
    // Values up to 2^40 so the prefix overflows 32 bits almost immediately.
    for (uint64_t i = 0; i < n; ++i) h_in[i] = hash64(i, 7) >> 24;
    uint64_t *d_in = nullptr, *d_out = nullptr;
    if (copy_in(&d_in, &d_out, h_in, n, 0xff)) return -1;

    auto f = flow(e)
                 .for_each(SpawnN<uint64_t>{})
                 .transform(LoadIn<uint64_t>{})
                 .scan(andes::sum_reducer<uint64_t>())
                 .transform(WriteExcl<uint64_t>{d_out})
                 .close()
                 .finalize();
    f.submit((const uint64_t*)d_in, (int)n);
    if (run_and_copy_out(e, d_in, d_out, h_out, n)) return -1;

    std::vector<uint64_t> want(n);
    uint64_t acc = 0;
    for (uint64_t i = 0; i < n; ++i) { want[i] = acc; acc += h_in[i]; }
    return count_mismatches("scan_sum_u64", h_out, want, n);
}

// ============================================================================
// Sort
// ============================================================================

// Sorts h_in on the device with for_each -> load -> sort -> write -> close.
template <class K>
static int device_sort(const std::vector<K>& h_in, std::vector<K>& h_out, uint64_t n) {
    TestExecutor* e = scan_sort_executor();
    if (!e) return -1;
    K *d_in = nullptr, *d_out = nullptr;
    if (copy_in(&d_in, &d_out, h_in, n, 0)) return -1;

    auto f = flow(e)
                 .for_each(SpawnN<K>{})
                 .transform(LoadIn<K>{})
                 .sort()
                 .transform(WriteSorted<K>{d_out})
                 .close()
                 .finalize();
    f.submit((const K*)d_in, (int)n);
    return run_and_copy_out(e, d_in, d_out, h_out, n);
}

extern "C" int test_sort_u32(uint64_t n) {
    std::vector<unsigned> h_in(n), h_out;
    for (uint64_t i = 0; i < n; ++i) h_in[i] = hash32(i, 17);
    if (n > 4) { h_in[n / 2] = h_in[1]; h_in[n - 1] = h_in[0]; }   // force duplicates
    if (device_sort(h_in, h_out, n)) return -1;
    std::vector<unsigned> want(h_in);
    std::sort(want.begin(), want.end());
    return count_mismatches("sort_u32", h_out, want, n);
}

extern "C" int test_sort_u32_low_entropy(uint64_t n) {
    std::vector<unsigned> h_in(n), h_out;
    for (uint64_t i = 0; i < n; ++i) h_in[i] = hash32(i, 41) & 7u;
    if (device_sort(h_in, h_out, n)) return -1;
    std::vector<unsigned> want(h_in);
    std::sort(want.begin(), want.end());
    return count_mismatches("sort_u32_low_entropy", h_out, want, n);
}

extern "C" int test_sort_i32(uint64_t n) {
    std::vector<int> h_in(n), h_out;
    for (uint64_t i = 0; i < n; ++i) {
        const uint32_t x = hash32(i, 53);
        int v;
        memcpy(&v, &x, 4);   // full signed range: ~half negative
        h_in[i] = v;
    }
    if (n > 3) { h_in[0] = INT32_MIN; h_in[1] = INT32_MAX; h_in[2] = 0; h_in[3] = -1; }
    if (device_sort(h_in, h_out, n)) return -1;
    std::vector<int> want(h_in);
    std::sort(want.begin(), want.end());
    return count_mismatches("sort_i32", h_out, want, n);
}

extern "C" int test_sort_f32(uint64_t n) {
    std::vector<float> h_in(n), h_out;
    // Small modulus -> many repeats; includes exact 0.0f (never -0.0f, whose
    // order vs +0.0f is unspecified for std::sort but fixed for a radix sort).
    for (uint64_t i = 0; i < n; ++i) {
        const uint32_t x = hash32(i, 99);
        h_in[i] = ((int)(x % 20001u) - 10000) * 0.37f;
    }
    if (n > 2) { h_in[0] = 0.0f; h_in[1] = -1.0e30f; h_in[2] = 1.0e30f; }
    if (device_sort(h_in, h_out, n)) return -1;
    std::vector<float> want(h_in);
    std::sort(want.begin(), want.end());
    return count_mismatches_f32("sort_f32", h_out, want, n);
}

extern "C" int test_sort_filtered_u32(uint64_t n) {
    TestExecutor* e = scan_sort_executor();
    if (!e) return -1;
    std::vector<unsigned> h_in(n), h_out;
    for (uint64_t i = 0; i < n; ++i) h_in[i] = hash32(i, 61);
    unsigned *d_in = nullptr, *d_out = nullptr;
    if (copy_in(&d_in, &d_out, h_in, n, 0xab)) return -1;   // untouched = 0xabababab

    auto f = flow(e)
                 .for_each(SpawnN<unsigned>{})
                 .transform(LoadIn<unsigned>{})
                 .filter(KeepOdd<unsigned>{})
                 .sort()
                 .transform(WriteSorted<unsigned>{d_out})
                 .close()
                 .finalize();
    f.submit((const unsigned*)d_in, (int)n);
    if (run_and_copy_out(e, d_in, d_out, h_out, n)) return -1;

    std::vector<unsigned> kept;
    for (uint64_t i = 0; i < n; ++i) if (h_in[i] & 1u) kept.push_back(h_in[i]);
    std::sort(kept.begin(), kept.end());
    std::vector<unsigned> want(n, 0xababababu);
    std::copy(kept.begin(), kept.end(), want.begin());
    return count_mismatches("sort_filtered_u32", h_out, want, n);
}

// ---- reduce_by_key -----------------------------------------------------
// keys[i] = (mode 2 && i % 5 == 0) ? 0xFFFFFFFF (the table's empty sentinel bits)
//           : hash & ((1 << kbits) - 1);  value = (hash >> 24) & 7.
struct RbkLoad {
    const uint32_t* keys; const uint32_t* vals;
    template <class C> __device__ CudaTuple<uint32_t, uint32_t> operator()(C& c) const {
        const uint64_t i = c.get_task_id();
        return wrap(keys[i], vals[i]);
    }
};
struct RbkKeepEven {
    template <class C> __device__ bool operator()(C&, uint32_t k, uint32_t) const { return (k & 1u) == 0u; }
};
struct RbkWrite {
    uint32_t* ok; uint32_t* ov;
    template <class C> __device__ CudaTuple<> operator()(C& c, uint32_t k, uint32_t v) const {
        ok[c.get_task_id()] = k; ov[c.get_task_id()] = v;
        return wrap();
    }
};

static int rbk_check(const char* name, const std::vector<uint32_t>& hk, const std::vector<uint32_t>& hv, bool keep_even,
                     uint32_t* d_ok, uint32_t* d_ov, uint64_t cap) {
    std::vector<std::pair<uint32_t, uint32_t>> want;
    {
        std::vector<std::pair<uint32_t, uint32_t>> kv;
        kv.reserve(hk.size());
        for (size_t i = 0; i < hk.size(); ++i) if (!keep_even || (hk[i] & 1u) == 0u) kv.push_back({hk[i], hv[i]});
        std::sort(kv.begin(), kv.end(), [](auto& a, auto& b) { return a.first < b.first; });
        for (auto& p : kv) { if (!want.empty() && want.back().first == p.first) want.back().second += p.second; else want.push_back(p); }
    }
    if (want.size() > cap) return -1;
    std::vector<uint32_t> ok(want.size()), ov(want.size());
    if (!want.empty()) {
        SS_CK(cudaMemcpy(ok.data(), d_ok, want.size() * 4, cudaMemcpyDeviceToHost));
        SS_CK(cudaMemcpy(ov.data(), d_ov, want.size() * 4, cudaMemcpyDeviceToHost));
    }
    std::vector<std::pair<uint32_t, uint32_t>> got(want.size());
    for (size_t i = 0; i < want.size(); ++i) got[i] = {ok[i], ov[i]};
    std::sort(got.begin(), got.end());
    int bad = 0;
    for (size_t i = 0; i < want.size(); ++i) bad += got[i] != want[i];
    if (bad) fprintf(stderr, "%s: %d of %zu distinct keys wrong\n", name, bad, want.size());
    return bad;
}

static int run_rbk(const char* name, uint64_t n, uint32_t kbits, int mode, bool keep_even) {
    TestExecutor* e = scan_sort_executor();
    if (!e) return -1;
    const uint32_t mask = kbits >= 32 ? 0xFFFFFFFFu : ((1u << kbits) - 1u);
    std::vector<uint32_t> hk(n), hv(n);
    for (uint64_t i = 0; i < n; ++i) {
        const uint32_t h = hash32(i, 41);
        hk[i] = (mode == 2 && i % 5 == 0) ? 0xFFFFFFFFu : (h & mask);
        hv[i] = (h >> 24) & 7u;
    }
    const uint64_t cap = n ? n : 1;
    uint32_t *d_k = nullptr, *d_v = nullptr, *d_ok = nullptr, *d_ov = nullptr;
    SS_CK(cudaMalloc(&d_k, cap * 4)); SS_CK(cudaMalloc(&d_v, cap * 4));
    SS_CK(cudaMalloc(&d_ok, cap * 4)); SS_CK(cudaMalloc(&d_ov, cap * 4));
    if (n) { SS_CK(cudaMemcpy(d_k, hk.data(), n * 4, cudaMemcpyHostToDevice)); SS_CK(cudaMemcpy(d_v, hv.data(), n * 4, cudaMemcpyHostToDevice)); }
    if (keep_even) {
        auto f = flow(e).for_each(SpawnFixed{n}).transform(RbkLoad{d_k, d_v}).filter(RbkKeepEven{})
                     .reduce_by_key(andes::sum_reducer<uint32_t>()).transform(RbkWrite{d_ok, d_ov}).close().finalize();
        f.submit(); e->launch_tasks();
    } else {
        auto f = flow(e).for_each(SpawnFixed{n}).transform(RbkLoad{d_k, d_v})
                     .reduce_by_key(andes::sum_reducer<uint32_t>()).transform(RbkWrite{d_ok, d_ov}).close().finalize();
        f.submit(); e->launch_tasks();
    }
    SS_CK(cudaDeviceSynchronize());
    const int bad = rbk_check(name, hk, hv, keep_even, d_ok, d_ov, cap);
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_ok); cudaFree(d_ov);
    return bad;
}

extern "C" int test_rbk_sum_few_keys(uint64_t n)     { return run_rbk("rbk_sum_few_keys", n, 6, 0, false); }
extern "C" int test_rbk_sum_many_keys(uint64_t n)    { return run_rbk("rbk_sum_many_keys", n, 22, 0, false); }
extern "C" int test_rbk_sum_sentinel_key(uint64_t n) { return run_rbk("rbk_sum_sentinel_key", n, 12, 2, false); }
extern "C" int test_rbk_filtered_sum(uint64_t n)     { return run_rbk("rbk_filtered_sum", n, 12, 0, true); }

// ============================================================================
// Sort: 64-bit keys (8 radix passes over lo/hi words)
// ============================================================================

template <class T>
static int count_mismatches_bits64(const char* name, const std::vector<T>& got, const std::vector<T>& want, uint64_t n) {
    static_assert(sizeof(T) == 8, "64-bit keys");
    std::vector<uint64_t> g(n), w(n);
    if (n) { memcpy(g.data(), got.data(), n * 8); memcpy(w.data(), want.data(), n * 8); }
    return count_mismatches(name, g, w, n);
}

extern "C" int test_sort_u64(uint64_t n) {
    std::vector<uint64_t> h_in(n), h_out;
    for (uint64_t i = 0; i < n; ++i) h_in[i] = hash64(i, 17);
    if (n > 6) {
        h_in[n / 2] = h_in[1]; h_in[n - 1] = h_in[0];             // duplicates
        h_in[2] = 0x00000001ffffffffull; h_in[3] = 0x0000000200000000ull;   // differ across the word boundary
        h_in[4] = 0; h_in[5] = ~0ull;
    }
    if (device_sort(h_in, h_out, n)) return -1;
    std::vector<uint64_t> want(h_in);
    std::sort(want.begin(), want.end());
    return count_mismatches("sort_u64", h_out, want, n);
}

extern "C" int test_sort_i64(uint64_t n) {
    std::vector<int64_t> h_in(n), h_out;
    for (uint64_t i = 0; i < n; ++i) { const uint64_t x = hash64(i, 53); memcpy(&h_in[i], &x, 8); }
    if (n > 4) { h_in[0] = INT64_MIN; h_in[1] = INT64_MAX; h_in[2] = 0; h_in[3] = -1; h_in[4] = (int64_t)1 << 32; }
    if (device_sort(h_in, h_out, n)) return -1;
    std::vector<int64_t> want(h_in);
    std::sort(want.begin(), want.end());
    return count_mismatches_bits64("sort_i64", h_out, want, n);
}

extern "C" int test_sort_f64(uint64_t n) {
    std::vector<double> h_in(n), h_out;
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t x = hash64(i, 99);
        h_in[i] = ((int64_t)(x % 2000001ull) - 1000000) * 0.37e-3 + (double)(x >> 40) * 1e-12;
    }
    if (n > 2) { h_in[0] = 0.0; h_in[1] = -1.0e300; h_in[2] = 1.0e300; }
    if (device_sort(h_in, h_out, n)) return -1;
    std::vector<double> want(h_in);
    std::sort(want.begin(), want.end());
    return count_mismatches_bits64("sort_f64", h_out, want, n);
}

extern "C" int test_sort_filtered_u64(uint64_t n) {
    TestExecutor* e = scan_sort_executor();
    if (!e) return -1;
    std::vector<uint64_t> h_in(n), h_out;
    for (uint64_t i = 0; i < n; ++i) h_in[i] = hash64(i, 61);
    uint64_t *d_in = nullptr, *d_out = nullptr;
    if (copy_in(&d_in, &d_out, h_in, n, 0xab)) return -1;

    auto f = flow(e)
                 .for_each(SpawnN<uint64_t>{})
                 .transform(LoadIn<uint64_t>{})
                 .filter(KeepOdd<uint64_t>{})
                 .sort()
                 .transform(WriteSorted<uint64_t>{d_out})
                 .close()
                 .finalize();
    f.submit((const uint64_t*)d_in, (int)n);
    if (run_and_copy_out(e, d_in, d_out, h_out, n)) return -1;

    std::vector<uint64_t> kept;
    for (uint64_t i = 0; i < n; ++i) if (h_in[i] & 1u) kept.push_back(h_in[i]);
    std::sort(kept.begin(), kept.end());
    std::vector<uint64_t> want(n, 0xababababababababull);
    std::copy(kept.begin(), kept.end(), want.begin());
    return count_mismatches("sort_filtered_u64", h_out, want, n);
}

// (key, value) with 64-bit keys: value = logical index, heavy duplicates in both
// words, so a stable sort fixes the exact output order.
struct LoadKV64 {
    template <class C>
    __device__ CudaTuple<uint64_t, uint32_t> operator()(C& c, const uint64_t* in, int) const {
        return wrap(in[c.get_task_id()], (uint32_t)c.get_task_id());
    }
};
struct WriteKV64 {
    uint64_t* out_k;
    uint32_t* out_v;
    template <class C>
    __device__ CudaTuple<> operator()(C&, uint64_t pos, uint64_t k, uint32_t v) const {
        out_k[pos] = k;
        out_v[pos] = v;
        return wrap();
    }
};

extern "C" int test_sort_kv_u64(uint64_t n) {
    TestExecutor* e = scan_sort_executor();
    if (!e) return -1;
    std::vector<uint64_t> h_in(n), h_k;
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t x = hash64(i, 77);
        h_in[i] = ((x & 7ull) << 40) | ((x >> 8) & 3ull);          // 32 distinct keys spread over both words
    }
    uint64_t *d_in = nullptr, *d_k = nullptr;
    uint32_t* d_v = nullptr;
    if (copy_in(&d_in, &d_k, h_in, n, 0)) return -1;
    SS_CK(cudaMalloc(&d_v, n * sizeof(uint32_t)));
    SS_CK(cudaMemset(d_v, 0xff, n * sizeof(uint32_t)));

    auto f = flow(e)
                 .for_each(SpawnN<uint64_t>{})
                 .transform(LoadKV64{})
                 .sort()
                 .transform(WriteKV64{d_k, d_v})
                 .close()
                 .finalize();
    f.submit((const uint64_t*)d_in, (int)n);
    std::vector<uint32_t> h_v(n);
    if (run_and_copy_out(e, d_in, d_k, h_k, n)) return -1;
    SS_CK(cudaMemcpy(h_v.data(), d_v, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    SS_CK(cudaFree(d_v));

    std::vector<uint32_t> idx(n);
    for (uint64_t i = 0; i < n; ++i) idx[i] = (uint32_t)i;
    std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return h_in[a] < h_in[b]; });
    std::vector<uint64_t> want_k(n);
    for (uint64_t i = 0; i < n; ++i) want_k[i] = h_in[idx[i]];
    int bad = count_mismatches("sort_kv_u64 keys", h_k, want_k, n);
    bad += count_mismatches("sort_kv_u64 values (stability)", h_v, idx, n);
    return bad;
}
