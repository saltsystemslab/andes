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

    __device__ ReducerWrapper() {
        if constexpr (has_identity<UserReducer>::value) {
            accumulator = UserReducer::identity();
        } else {
            accumulator = UserReducer::get_default();
        }
    }

    /// Called by the flow system's REDUCE operation for each thread
    template<typename Context>
    __device__ value_type operator()(Context& ctx, value_type value) {
        if constexpr (has_commit<UserReducer>::value) {
            value_type old = accumulator;
            UserReducer::commit(&accumulator, value);
            return old;
        } else {
            // Legacy path: user provides accumulate as a member function
            UserReducer user;
            return user.accumulate(&accumulator, value);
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
