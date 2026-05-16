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

// True if T is already wrapped (ReducerWrapper / LambdaReducer). Both tag
// themselves with `using andes_reducer_wrapper_tag = void` so flow.reduce()
// doesn't double-wrap them.
template<typename T, typename = void>
struct is_reducer_wrapper : std::false_type {};

template<typename T>
struct is_reducer_wrapper<T, std::void_t<typename T::andes_reducer_wrapper_tag>> : std::true_type {};

template<typename T>
static constexpr bool is_reducer_wrapper_v = is_reducer_wrapper<T>::value;


template<typename UserReducer>
struct ReducerWrapper {
    static_assert(reducer_has_fast_path_v<UserReducer>,
        "ReducerWrapper requires the user struct to provide static identity(), "
        "combine(value_type, value_type), and commit(value_type*, value_type) "
        "methods. The legacy accumulate() / get_default() interface has been "
        "removed — migrate by splitting accumulate into combine + commit and "
        "renaming get_default to identity.");

    // Marker so flow.reduce()'s auto-wrap logic doesn't double-wrap us.
    using andes_reducer_wrapper_tag = void;

    using value_type = decltype(UserReducer::identity());

    value_type accumulator;
    uint32_t finalized = 0;

    // Default ctor is __host__ __device__ so flow.reduce()'s host-side
    // auto-wrap (`ReducerWrapper<F>{}`) compiles. UserReducer::identity()
    // is itself __host__ __device__ static, so it's safe to call from
    // either side.
    __host__ __device__ ReducerWrapper() : accumulator(UserReducer::identity()) {}

    /// Called by the flow system's REDUCE operation for each thread.
    template<typename Context>
    __device__ value_type operator()(Context& ctx, value_type value) {
        value_type old = accumulator;
        UserReducer::commit(&accumulator, value);
        return old;
    }

    __device__ value_type get_result() const { return accumulator; }

    __device__ static value_type default_value() { return UserReducer::identity(); }

    __device__ bool try_finalize() {
        unsigned int old = atomicCAS((unsigned int*)&finalized, 0, 1);
        return (old == 0);
    }

    // --- Fast-path tree reduction support ---

    static constexpr bool supports_fast_reduce = true;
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
