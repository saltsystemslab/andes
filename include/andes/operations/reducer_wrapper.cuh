/**
 * @file reducer_wrapper.cuh
 * @brief Reducer wrapper — user provides identity + combine + commit
 *
 * New API (enables fast-path tree reduction):
 *   - identity()                        — __host__ __device__, identity element
 *   - combine(value_type, value_type)   — __device__, non-atomic binary combine
 *   - commit(value_type*, value_type)   — __device__, atomic write to global memory
 *
 * Legacy API (still works, but no fast path):
 *   - accumulate(value_type*, value_type) — __device__, atomic accumulate
 *   - get_default()                       — __host__ __device__, identity element
 *
 * The system uses combine() for shared-memory tree reduction in the fast path,
 * and commit() for the final per-block write. If combine/commit are absent,
 * falls back to the legacy atomic-per-thread path.
 */

#ifndef ANDES_REDUCER_WRAPPER_CUH
#define ANDES_REDUCER_WRAPPER_CUH

namespace andes {

/// Detect whether UserReducer has the new fast-path API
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

/// True if the reducer supports the fast-path tree reduction
template<typename T>
static constexpr bool reducer_has_fast_path_v = has_identity<T>::value && has_combine<T>::value && has_commit<T>::value;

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

// Forward-declare so the catch-all trait below can recognise the wrapper.
template<typename UserReducer> struct ReducerWrapper;

template<typename> struct is_reducer_wrapper : std::false_type {};
template<typename R> struct is_reducer_wrapper<ReducerWrapper<R>> : std::true_type {};

/// A type is considered a valid Andes reducer if it has `get_result()` —
/// that's what the executor actually calls to extract the reduction's value.
/// ReducerWrapper<R> is also explicitly accepted (it dispatches internally
/// to R, which may have any of the supported shapes).
template<typename T>
static constexpr bool is_andes_reducer_v =
    reducer_has_get_result<std::remove_cv_t<std::remove_reference_t<T>>>::value ||
    is_reducer_wrapper<std::remove_cv_t<std::remove_reference_t<T>>>::value;


template<typename UserReducer>
struct ReducerWrapper {
    // Deduce value_type: prefer identity() if available, else get_default()
    template<typename U, typename = void>
    struct deduce_value_type { using type = decltype(U::get_default()); };
    
    template<typename U>
    struct deduce_value_type<U, std::enable_if_t<has_identity<U>::value>> { using type = decltype(U::identity()); };
    
    using value_type = typename deduce_value_type<UserReducer>::type;

    value_type accumulator;
    uint32_t finalized = 0;

    // Body-init (rather than member-init) is load-bearing: NVCC 12.8
    // miscompiles a member-init that names anything other than a
    // constant — silent runtime crash on the first launch, even when
    // value_type is a trivial scalar. value_type must therefore be
    // default-constructible; CudaTuple<Ts...> provides a default ctor
    // (Ts{}...) for non-empty Ts, so multi-field reducers can still use
    // it as their accumulator type.
    __device__ ReducerWrapper() {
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

    __device__ value_type get_result() const {
        return accumulator;
    }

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

    // --- Fast-path support (only available when UserReducer provides combine + commit) ---

    static constexpr bool supports_fast_reduce = reducer_has_fast_path_v<UserReducer>;
    static constexpr uint32_t value_size = sizeof(value_type);

    /// Non-atomic combine for tree reduction (only valid when supports_fast_reduce)
    __device__ static value_type combine(value_type a, value_type b) {
        static_assert(has_combine<UserReducer>::value, "combine() requires UserReducer::combine");
        return UserReducer::combine(a, b);
    }

    /// Atomic commit to a global address
    __device__ static void commit(value_type* addr, value_type value) {
        static_assert(has_commit<UserReducer>::value, "commit() requires UserReducer::commit");
        UserReducer::commit(addr, value);
    }

    /// Type-erased combine on void* buffers (for single-task kernel)
    // Kept for potential future use but no longer needed by reduce_loop_trampoline
    __device__ static void combine_erased(void* dst, const void* src) {
        auto* a = static_cast<value_type*>(dst);
        *a = UserReducer::combine(*a, *static_cast<const value_type*>(src));
    }

    /// Type-erased commit on void* buffers
    __device__ static void commit_erased(void* addr, const void* value) {
        UserReducer::commit(static_cast<value_type*>(addr), *static_cast<const value_type*>(value));
    }

    /// Type-erased identity write
    __device__ static void identity_erased(void* dst) {
        if constexpr (has_identity<UserReducer>::value) {
            *static_cast<value_type*>(dst) = UserReducer::identity();
        } else {
            *static_cast<value_type*>(dst) = UserReducer::get_default();
        }
    }
};

} // namespace andes

#endif // ANDES_REDUCER_WRAPPER_CUH
