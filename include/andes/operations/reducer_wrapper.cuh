// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file reducer_wrapper.cuh
 * @brief Reducer wrapper — user provides identity + combine + commit.
 *
 * User reducer contract (all three are required):
 *   - identity()                        — __host__ __device__, identity element
 *   - combine(value_type, value_type)   — __device__, non-atomic binary combine
 *   - commit(value_type*, value_type)   — __device__, atomic write to global memory
 *
 * The runtime tree-reduces inside each block via combine() and then commits one
 * value per block via commit(). For the canned cases (sum/min/max/bitwise),
 * see operations/lambda_reducer.cuh — those plug into flow.reduce() directly
 * and you don't need to type ReducerWrapper at the call site at all.
 *
 * flow.reduce() auto-wraps a bare user struct (one with the three static
 * methods) in ReducerWrapper<> — you can pass `MyReducer{}` directly.
 */

#ifndef ANDES_REDUCER_WRAPPER_CUH
#define ANDES_REDUCER_WRAPPER_CUH

namespace andes {

// Trait checks for the modern reducer interface. A user reducer must provide
// static `identity()`, `combine(value_type, value_type)`, and `commit(value_type*,
// value_type)`. reducer_has_fast_path_v is true iff all three are present —
// flow.reduce() uses it to auto-wrap a bare user struct, and the reduce kernel
// uses it to enable the in-block tree reduction + per-block commit fast path.

template<typename T, typename = void>
struct has_identity : std::false_type {};

template<typename T>
struct has_identity<T, std::void_t<decltype(T::identity())>> : std::true_type {};

template<typename T, typename = void>
struct has_combine : std::false_type {};

template<typename T>
struct has_combine<T, std::enable_if_t<has_identity<T>::value,
    std::void_t<decltype(T::combine(std::declval<decltype(T::identity())>(), std::declval<decltype(T::identity())>()))>>> : std::true_type {};

template<typename T, typename = void>
struct has_commit : std::false_type {};

template<typename T>
struct has_commit<T, std::enable_if_t<has_identity<T>::value,
    std::void_t<decltype(T::commit(std::declval<decltype(T::identity())*>(), std::declval<decltype(T::identity())>()))>>> : std::true_type {};

template<typename T>
static constexpr bool reducer_has_fast_path_v = has_identity<T>::value && has_combine<T>::value && has_commit<T>::value;

// True if T is already wrapped (ReducerWrapper / LambdaReducer / etc.).
// Both ReducerWrapper and LambdaReducer tag themselves with
// `using andes_reducer_wrapper_tag = void` so flow.reduce()'s auto-wrap
// logic doesn't double-wrap them. Tag-based detection (rather than a
// hardcoded list of specializations) keeps the wrapper trait extensible
// without touching this file.
template<typename T, typename = void>
struct is_reducer_wrapper : std::false_type {};

template<typename T>
struct is_reducer_wrapper<T, std::void_t<typename T::andes_reducer_wrapper_tag>> : std::true_type {};

template<typename T>
static constexpr bool is_reducer_wrapper_v = is_reducer_wrapper<T>::value;

// Reducer detection for the .reduce() call-site diagnostic. The framework's
// actual hard requirement (see flow_types.cuh ComputeFlowResult for REDUCE)
// is that the reducer has a `get_result()` instance method — the fast-path
// statics (identity/combine/commit) and the legacy statics (accumulate/
// get_default) are optimization hints, not validity gates. Atomic-per-thread
// reducer structs with `operator()(ctx, value)` + `get_result()` are valid
// even without any of those statics.
template<typename T, typename = void>
struct reducer_has_get_result : std::false_type {};
template<typename T>
struct reducer_has_get_result<T, std::void_t<decltype(std::declval<T>().get_result())>> : std::true_type {};

/// A type is considered a valid Andes reducer if it has `get_result()` —
/// that's what the executor actually calls to extract the reduction's value —
/// OR it's already a wrapped reducer (ReducerWrapper / LambdaReducer / etc.
/// detected via the `andes_reducer_wrapper_tag` member).
template<typename T>
static constexpr bool is_andes_reducer_v =
    reducer_has_get_result<std::remove_cv_t<std::remove_reference_t<T>>>::value ||
    is_reducer_wrapper_v<std::remove_cv_t<std::remove_reference_t<T>>>;


// SFINAE-detect whether UserReducer exposes a static get_default(). Used
// alongside `has_identity` to support both the new identity()-based
// reducer shape and the legacy get_default() one.
template<typename T, typename = void>
struct has_get_default : std::false_type {};
template<typename T>
struct has_get_default<T, std::void_t<decltype(T::get_default())>> : std::true_type {};

// Pick value_type from whichever of identity() / get_default() the
// UserReducer provides. Both shapes are static methods returning the
// reducer's working type.
template<typename T, typename = void>
struct reducer_value_type_of { using type = decltype(T::get_default()); };
template<typename T>
struct reducer_value_type_of<T, std::enable_if_t<has_identity<T>::value>> {
    using type = decltype(T::identity());
};

template<typename UserReducer>
struct ReducerWrapper {
    static_assert(has_identity<UserReducer>::value || has_get_default<UserReducer>::value,
        "ReducerWrapper requires UserReducer to expose either a static "
        "identity() (preferred) or a static get_default() (legacy). The "
        "operator() body dispatches between the fast-path "
        "combine()+commit() interface and the legacy accumulate() interface "
        "based on whether commit() is present.");

    // Marker so flow.reduce()'s auto-wrap logic doesn't double-wrap us.
    using andes_reducer_wrapper_tag = void;

    using value_type = typename reducer_value_type_of<UserReducer>::type;

    value_type accumulator;
    uint32_t finalized = 0;

    // Body-init (rather than member-init) is load-bearing: NVCC 12.8
    // miscompiles a member-init that names anything other than a
    // constant — silent runtime crash on the first launch, even when
    // value_type is a trivial scalar. value_type must therefore be
    // default-constructible; CudaTuple<Ts...> provides a default ctor
    // (Ts{}...) for non-empty Ts, so multi-field reducers can still use
    // it as their accumulator type.
    //
    // Both __host__ and __device__ qualifications so flow.reduce()'s
    // host-side auto-wrap (`ReducerWrapper<F>{}`) compiles. The
    // identity()/get_default() statics are themselves __host__ __device__,
    // so calling them from either side is safe.
    __host__ __device__ ReducerWrapper() {
        if constexpr (has_identity<UserReducer>::value) {
            accumulator = UserReducer::identity();
        } else {
            accumulator = UserReducer::get_default();
        }
    }

    // Detect whether UserReducer::accumulate accepts (value_type*, Vs...)
    // verbatim. Plain SFINAE via void_t — avoids the C++20 `requires` form
    // inside `if constexpr` (NVCC 12.8 silently miscompiles that into a
    // crash on the first launch).
    template<typename U, typename = void, typename... Vs>
    struct accumulate_takes_pack : std::false_type {};

    template<typename U, typename... Vs>
    struct accumulate_takes_pack<U, std::void_t<
        decltype(std::declval<U&>().accumulate(std::declval<value_type*>(), std::declval<Vs>()...))
    >, Vs...> : std::true_type {};

    /// Called by the flow system's REDUCE operation for each thread.
    ///
    /// Variadic to support two ways of writing the same multi-field
    /// reducer:
    ///   - PACKED: accumulate takes a single value_type arg
    ///     (e.g. `(CudaTuple<int,int>* acc, CudaTuple<int,int> value)`).
    ///     The wrapper packs the N upstream scalars into value_type
    ///     via the SFINAE fallback below.
    ///   - DUAL VALUE / N-ARG: accumulate takes N scalar args directly
    ///     (e.g. `(CudaTuple<int,int>* acc, int a, int b)`). The
    ///     wrapper forwards the scalars verbatim.
    ///
    /// The flow system recursively flattens CudaTuples at every stage
    /// boundary (see arg_pack.cuh:apply_flattened_impl), so both reducer
    /// shapes see the SAME upstream arg pack — the difference lives in
    /// the reducer's accumulate signature, which we dispatch on via
    /// `accumulate_takes_pack`. Single-scalar reducers (SumReducerInt,
    /// MinReducerInt, …) trivially fit the `Vs... = {scalar}` verbatim
    /// case.
    template<typename Context, typename... Vs>
    __device__ auto operator()(Context& ctx, Vs... vs) {
        if constexpr (has_commit<UserReducer>::value) {
            static_assert(sizeof...(Vs) == 1,
                "fast-path reducers (commit + combine) require a single "
                "value_type input — multi-arg upstream shapes need the "
                "legacy accumulate() API");
            value_type old = accumulator;
            UserReducer::commit(&accumulator, vs...);
            return old;
        } else {
            UserReducer user;
            if constexpr (accumulate_takes_pack<UserReducer, void, Vs...>::value) {
                return user.accumulate(&accumulator, vs...);
            } else {
                value_type packed{vs...};
                return user.accumulate(&accumulator, packed);
            }
        }
    }

    __device__ value_type get_result() const { return accumulator; }

    __device__ static value_type default_value() {
        if constexpr (has_identity<UserReducer>::value) {
            return UserReducer::identity();
        } else {
            return UserReducer::get_default();
        }
    }

    __device__ bool try_finalize() {
        unsigned int old = atomicCAS((unsigned int*)&finalized, 0, 1);
        return (old == 0);
    }

    // --- Fast-path tree reduction support ---

    // Only advertise the fast path when the wrapped reducer actually provides
    // the tree-reduce interface (identity + combine + commit). Legacy
    // accumulate()-only reducers (e.g. multi-field packed reducers) have no
    // combine/commit, so instantiating typed_reduce_kernel against them is a
    // hard compile error — gate them onto the slow accumulate() path instead.
    static constexpr bool supports_fast_reduce = reducer_has_fast_path_v<UserReducer>;
    static constexpr uint32_t value_size = sizeof(value_type);

    /// Non-atomic combine for in-block tree reduction.
    __device__ static value_type combine(value_type a, value_type b) {
        return UserReducer::combine(a, b);
    }

    /// Atomic commit to a global address (one call per block).
    __device__ static void commit(value_type* addr, value_type value) {
        UserReducer::commit(addr, value);
    }

    /// Type-erased combine on void* buffers (for single-task kernel).
    __device__ static void combine_erased(void* dst, const void* src) {
        auto* a = static_cast<value_type*>(dst);
        *a = UserReducer::combine(*a, *static_cast<const value_type*>(src));
    }

    /// Type-erased commit on void* buffers.
    __device__ static void commit_erased(void* addr, const void* value) {
        UserReducer::commit(static_cast<value_type*>(addr), *static_cast<const value_type*>(value));
    }

    /// Type-erased identity write.
    __device__ static void identity_erased(void* dst) {
        *static_cast<value_type*>(dst) = UserReducer::identity();
    }
};

} // namespace andes

#endif // ANDES_REDUCER_WRAPPER_CUH
