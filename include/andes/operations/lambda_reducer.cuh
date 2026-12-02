// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file lambda_reducer.cuh
 * @brief Build a reducer from captureless device lambdas — no struct boilerplate.
 *
 * Preferred form — three lambdas, native atomic commit. Fastest path: use a
 * canned helper (`andes::sum_reducer<T>()`, `max_reducer<T>()`, …) or write
 * the commit yourself with the right atomic intrinsic:
 * @code
 * auto r = andes::make_reducer(
 *     [] __host__ __device__ ()              { return 0; },
 *     [] __host__ __device__ (int a, int b)  { return a + b; },
 *     [] __device__          (int* p, int v) { atomicAdd(p, v); });
 * flow.reduce(r);
 * @endcode
 *
 * Convenience form — two lambdas, commit synthesized via an atomicCAS loop:
 * @code
 * auto product = andes::make_reducer(
 *     [] __host__ __device__ ()                  { return 1.0f; },
 *     [] __host__ __device__ (float a, float b)  { return a * b; });
 * flow.reduce(product);
 * @endcode
 *
 * \warning The two-lambda form is materially slower than the three-lambda
 * form for any commit pattern the hardware has a native atomic for (add,
 * min, max, and/or). CAS-loop contention scales poorly with the number of
 * threads committing to the same accumulator — for hot paths, provide the
 * native atomic commit explicitly via the three-lambda form. Sum/min/max/
 * bitwise OR/AND are already covered by the canned helpers below.
 *
 * Pre-baked helpers for the common cases:
 * @code
 * flow.reduce(andes::sum_reducer<int>());
 * flow.reduce(andes::max_reducer<uint32_t>());
 * @endcode
 */

#ifndef ANDES_LAMBDA_REDUCER_CUH
#define ANDES_LAMBDA_REDUCER_CUH

#include <cstring>
#include <cuda_runtime.h>
#include <type_traits>
#include <limits>

namespace andes {

/**
 * @brief Reducer synthesized from three captureless lambdas (identity, combine, commit).
 *
 * Mirrors the static-method interface that the reduce kernel expects
 * (default_value / combine / commit / value_type / supports_fast_reduce).
 * Captureless lambdas (and captureless functor structs) are default-constructible,
 * so the static methods can invoke them by constructing a temporary.
 */
template<typename T, typename IdentityFn, typename CombineFn, typename CommitFn>
struct LambdaReducer {
    static_assert(std::is_default_constructible_v<IdentityFn>,
        "identity must be a captureless (default-constructible) callable");
    static_assert(std::is_default_constructible_v<CombineFn>,
        "combine must be a captureless (default-constructible) callable");
    static_assert(std::is_default_constructible_v<CommitFn>,
        "commit must be a captureless (default-constructible) callable");

    using value_type = T;

    // Marker so flow::reduce()'s auto-wrap logic skips this — LambdaReducer
    // is already in wrapper shape (has the runtime accumulator + finalized
    // gate). Without this tag, reducer_has_fast_path_v<LambdaReducer<...>>
    // would be true and the auto-wrap would double-wrap.
    using andes_reducer_wrapper_tag = void;

    T accumulator;
    uint32_t finalized = 0;

    __host__ __device__ LambdaReducer() {
#ifdef __CUDA_ARCH__
        accumulator = IdentityFn{}();
#endif
    }

    __device__ static T default_value()      { return IdentityFn{}(); }
    __device__ static T identity()           { return IdentityFn{}(); }
    __device__ static T combine(T a, T b)    { return CombineFn{}(a, b); }
    __device__ static void commit(T* p, T v) { CommitFn{}(p, v); }

    template<typename Context>
    __device__ T operator()(Context& ctx, T value) {
        T old = accumulator;
        CommitFn{}(&accumulator, value);
        return old;
    }

    __device__ T get_result() const { return accumulator; }

    __device__ bool try_finalize() {
        return atomicCAS((unsigned int*)&finalized, 0u, 1u) == 0u;
    }

    static constexpr bool supports_fast_reduce = true;
    static constexpr uint32_t value_size = sizeof(T);

    __device__ static void combine_erased(void* dst, const void* src) {
        auto* a = static_cast<T*>(dst);
        *a = CombineFn{}(*a, *static_cast<const T*>(src));
    }
    __device__ static void commit_erased(void* addr, const void* value) {
        CommitFn{}(static_cast<T*>(addr), *static_cast<const T*>(value));
    }
    __device__ static void identity_erased(void* dst) {
        *static_cast<T*>(dst) = IdentityFn{}();
    }
};

/**
 * @brief Build a reducer from (identity, combine, commit) lambdas.
 *
 * Element type T is deduced from the identity callable's return type. All three
 * lambdas must be captureless. For the canned helpers (sum_reducer etc.), see
 * the named functor structs below — those compose with auto-returning factory
 * functions, which extended lambdas don't.
 */
template<typename IdentityFn, typename CombineFn, typename CommitFn>
__host__ __device__ auto make_reducer(IdentityFn, CombineFn, CommitFn) {
    using T = std::decay_t<decltype(IdentityFn{}())>;
    return LambdaReducer<T, IdentityFn, CombineFn, CommitFn>{};
}

// -------------------------------------------------------------------------
// CAS-loop commit synthesis for the two-lambda make_reducer overload.
//
// SLOW PATH. Every committing thread issues an atomicCAS loop:
//   1. Read the current accumulator bit pattern.
//   2. Run combine(current, value).
//   3. CAS the result back; retry on collision.
//
// Contention on a single accumulator scales as O(threads) here, vs O(1)
// for a native atomicAdd/atomicMax. Use the three-lambda make_reducer
// (or the canned helpers below — sum / max / min / bitwise) for hot paths.
// -------------------------------------------------------------------------
namespace lambda_reducer_detail {

template<typename T, typename CombineFn>
struct CasLoopCommit {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8,
        "CAS-loop commit requires sizeof(T) == 4 or 8 (atomicCAS has 32-bit "
        "and 64-bit variants only). Provide a native atomic commit lambda "
        "via the three-arg make_reducer for other sizes.");
    static_assert(std::is_trivially_copyable_v<T>,
        "CAS-loop commit requires a trivially-copyable T (so we can memcpy "
        "into / out of the atomicCAS bit pattern).");

    __device__ void operator()(T* addr, T value) const {
        if constexpr (sizeof(T) == 4) {
            unsigned int* up = reinterpret_cast<unsigned int*>(addr);
            unsigned int old = *up;
            unsigned int assumed;
            do {
                assumed = old;
                T cur;
                std::memcpy(&cur, &assumed, sizeof(T));
                T combined = CombineFn{}(cur, value);
                unsigned int new_bits;
                std::memcpy(&new_bits, &combined, sizeof(T));
                old = atomicCAS(up, assumed, new_bits);
            } while (assumed != old);
        } else {
            unsigned long long* up = reinterpret_cast<unsigned long long*>(addr);
            unsigned long long old = *up;
            unsigned long long assumed;
            do {
                assumed = old;
                T cur;
                std::memcpy(&cur, &assumed, sizeof(T));
                T combined = CombineFn{}(cur, value);
                unsigned long long new_bits;
                std::memcpy(&new_bits, &combined, sizeof(T));
                old = atomicCAS(up, assumed, new_bits);
            } while (assumed != old);
        }
    }
};

} // namespace lambda_reducer_detail

/**
 * @brief Build a reducer from (identity, combine) lambdas; commit is
 *        synthesized as an atomicCAS loop driven by `combine`.
 *
 * Use this when:
 *   - your combine isn't one of the canned helpers (sum / max / min / OR / AND), and
 *   - you don't have an obvious native atomic for the combine you want.
 *
 * Do NOT use this for hot paths or high-contention reductions. The
 * atomicCAS retry loop serializes committing threads against each other —
 * empirically 2-10x slower than the three-arg `make_reducer` with a native
 * atomicAdd/atomicMax/etc. The cost grows with the number of threads
 * targeting the same accumulator. Prefer either:
 *   - a canned helper (`andes::sum_reducer<T>()` etc.), or
 *   - the three-arg make_reducer with the correct atomic intrinsic.
 *
 * `T` must be trivially-copyable and 4 or 8 bytes in size (atomicCAS comes
 * in 32-bit and 64-bit variants on CUDA).
 */
template<typename IdentityFn, typename CombineFn>
__host__ __device__ auto make_reducer(IdentityFn, CombineFn) {
    using T = std::decay_t<decltype(IdentityFn{}())>;
    using CommitFn = lambda_reducer_detail::CasLoopCommit<T, CombineFn>;
    return LambdaReducer<T, IdentityFn, CombineFn, CommitFn>{};
}

// -------------------------------------------------------------------------
// Named functor structs used by the convenience helpers below.
//
// We can't put `[] __host__ __device__ () { ... }` lambdas directly inside
// `sum_reducer<T>()` (etc.) because nvcc rejects extended lambdas inside
// auto-returning functions ("The enclosing parent function for an extended
// __host__ __device__ lambda must not have deduced return type"). Named
// functor structs side-step that restriction and stay default-constructible.
// -------------------------------------------------------------------------
namespace lambda_reducer_detail {

template<typename T>
struct ZeroIdentity {
    __host__ __device__ T operator()() const { return T{0}; }
};

template<typename T>
struct OneIdentity {
    __host__ __device__ T operator()() const { return T{1}; }
};

template<typename T>
struct AllOnesIdentity {
    __host__ __device__ T operator()() const { return static_cast<T>(~T{0}); }
};

template<typename T>
struct LowestIdentity {
    __host__ __device__ T operator()() const { return std::numeric_limits<T>::lowest(); }
};

template<typename T>
struct HighestIdentity {
    __host__ __device__ T operator()() const { return std::numeric_limits<T>::max(); }
};

template<typename T>
struct PlusCombine {
    __host__ __device__ T operator()(T a, T b) const { return a + b; }
};

template<typename T>
struct MaxCombine {
    __host__ __device__ T operator()(T a, T b) const { return a > b ? a : b; }
};

template<typename T>
struct MinCombine {
    __host__ __device__ T operator()(T a, T b) const { return a < b ? a : b; }
};

template<typename T>
struct OrCombine {
    __host__ __device__ T operator()(T a, T b) const { return a | b; }
};

template<typename T>
struct AndCombine {
    __host__ __device__ T operator()(T a, T b) const { return a & b; }
};

// Commit functors. atomicAdd needs an explicit cast for uint64_t/int64_t.
template<typename T>
struct AddCommit {
    __device__ void operator()(T* p, T v) const { atomicAdd(p, v); }
};
template<>
struct AddCommit<uint64_t> {
    __device__ void operator()(uint64_t* p, uint64_t v) const {
        atomicAdd((unsigned long long*)p, (unsigned long long)v);
    }
};
template<>
struct AddCommit<int64_t> {
    __device__ void operator()(int64_t* p, int64_t v) const {
        // No native signed-64 atomicAdd; reinterpret bit pattern via CAS.
        unsigned long long* ull_p = reinterpret_cast<unsigned long long*>(p);
        unsigned long long old = *ull_p, assumed;
        do {
            assumed = old;
            int64_t new_val = static_cast<int64_t>(assumed) + v;
            old = atomicCAS(ull_p, assumed, static_cast<unsigned long long>(new_val));
        } while (assumed != old);
    }
};

template<typename T>
struct MaxCommit {
    __device__ void operator()(T* p, T v) const { atomicMax(p, v); }
};
template<>
struct MaxCommit<uint64_t> {
    __device__ void operator()(uint64_t* p, uint64_t v) const {
        atomicMax((unsigned long long*)p, (unsigned long long)v);
    }
};

template<typename T>
struct MinCommit {
    __device__ void operator()(T* p, T v) const { atomicMin(p, v); }
};
template<>
struct MinCommit<uint64_t> {
    __device__ void operator()(uint64_t* p, uint64_t v) const {
        atomicMin((unsigned long long*)p, (unsigned long long)v);
    }
};

template<typename T>
struct OrCommit {
    __device__ void operator()(T* p, T v) const { atomicOr(p, v); }
};

template<typename T>
struct AndCommit {
    __device__ void operator()(T* p, T v) const { atomicAnd(p, v); }
};

template<typename T>
struct TimesCombine {
    __host__ __device__ T operator()(T a, T b) const { return a * b; }
};
// No native atomic multiply: CAS loop on the value's bits (4- or 8-byte T).
template<typename T>
struct MulCommit {
    __device__ void operator()(T* p, T v) const {
        static_assert(sizeof(T) == 4 || sizeof(T) == 8, "product_reducer: 4- or 8-byte T");
        using U = std::conditional_t<sizeof(T) == 4, unsigned int, unsigned long long>;
        U* up = reinterpret_cast<U*>(p);
        U old = *up, assumed;
        do {
            assumed = old;
            T cur; memcpy(&cur, &assumed, sizeof(T));
            const T next = cur * v;
            U nb; memcpy(&nb, &next, sizeof(T));
            old = atomicCAS(up, assumed, nb);
        } while (assumed != old);
    }
};

} // namespace lambda_reducer_detail

/// Sum reduction over T. Identity = T{0}. Commit via atomicAdd.
/// Supported T: int32, uint32, uint64, int64, float, double.
template<typename T>
__host__ __device__
LambdaReducer<T, lambda_reducer_detail::ZeroIdentity<T>,
              lambda_reducer_detail::PlusCombine<T>,
              lambda_reducer_detail::AddCommit<T>>
sum_reducer() {
    return {};
}

/// Max reduction over T. Identity = numeric_limits<T>::lowest(). Commit via atomicMax.
/// Supported T: integer types (int32, uint32, int64, uint64).
template<typename T>
__host__ __device__
LambdaReducer<T, lambda_reducer_detail::LowestIdentity<T>,
              lambda_reducer_detail::MaxCombine<T>,
              lambda_reducer_detail::MaxCommit<T>>
max_reducer() {
    return {};
}

/// Min reduction over T. Identity = numeric_limits<T>::max(). Commit via atomicMin.
template<typename T>
__host__ __device__
LambdaReducer<T, lambda_reducer_detail::HighestIdentity<T>,
              lambda_reducer_detail::MinCombine<T>,
              lambda_reducer_detail::MinCommit<T>>
min_reducer() {
    return {};
}

/// Product reduction over T. Identity = T{1}. Commit via an atomicCAS loop (no
/// native atomic multiply), so keep it to small reductions (e.g. after a top_k).
/// Supported T: int32, uint32, int64, uint64, float, double.
template<typename T>
__host__ __device__
LambdaReducer<T, lambda_reducer_detail::OneIdentity<T>,
              lambda_reducer_detail::TimesCombine<T>,
              lambda_reducer_detail::MulCommit<T>>
product_reducer() {
    return {};
}

/// Bitwise-OR reduction. Identity = 0.
template<typename T>
__host__ __device__
LambdaReducer<T, lambda_reducer_detail::ZeroIdentity<T>,
              lambda_reducer_detail::OrCombine<T>,
              lambda_reducer_detail::OrCommit<T>>
bitwise_or_reducer() {
    static_assert(std::is_integral_v<T>, "bitwise_or_reducer requires an integral type");
    return {};
}

/// Bitwise-AND reduction. Identity = all-ones.
template<typename T>
__host__ __device__
LambdaReducer<T, lambda_reducer_detail::AllOnesIdentity<T>,
              lambda_reducer_detail::AndCombine<T>,
              lambda_reducer_detail::AndCommit<T>>
bitwise_and_reducer() {
    static_assert(std::is_integral_v<T>, "bitwise_and_reducer requires an integral type");
    return {};
}

} // namespace andes

#endif // ANDES_LAMBDA_REDUCER_CUH
