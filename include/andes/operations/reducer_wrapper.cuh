/**
 * @file reducer_wrapper.cuh
 * @brief Automatic reducer wrapper for simplified reducer API
 */

#ifndef ANDES_REDUCER_WRAPPER_CUH
#define ANDES_REDUCER_WRAPPER_CUH

namespace andes {

/**
 * @brief Wrapper that converts simple accumulate/get_default API to full reducer
 * 
 * User provides:
 * - T accumulate(T*, T) - accumulate value into accumulator
 * - static T get_default() - return default/identity value (must be __host__ __device__)
 * 
 * Wrapper automatically provides:
 * - T get_result() const
 * - bool try_finalize()
 * - static T default_value()
 * 
 * @tparam UserReducer User's simple reducer type
 */
template<typename UserReducer>
struct ReducerWrapper {
    using value_type = decltype(UserReducer::get_default());
    
    // Verify get_default() is callable at compile time (requires __host__ __device__)
    static_assert(requires { { UserReducer::get_default() } -> std::same_as<value_type>; },
        "\n\n"
        "\033[1;31m"
        "================================================================================\n"
        "ERROR: Reducer get_default() must be a static __host__ __device__ function.\n"
        "================================================================================\033[0m\n"
        "\n"
        "Your reducer's get_default() method must be callable at compile time.\n"
        "\n"
        "\033[1;32mEXAMPLE:\033[0m\n"
        "  struct MySumReducer {\n"
        "    __device__ int accumulate(int* acc, int value) {\n"
        "      return atomicAdd(acc, value);\n"
        "    }\n"
        "    \n"
        "    \033[1;33m__host__ __device__\033[0m static int get_default() {\n"
        "      return 0;\n"
        "    }\n"
        "  };\n"
        "\n"
        "================================================================================\n"
    );
    
    value_type accumulator;
    uint32_t finalized=0;
    UserReducer user_reducer;
    
    __device__ ReducerWrapper() {
        accumulator = UserReducer::get_default();
    }
    
    template<typename Context>
    __device__ value_type operator()(Context& ctx, value_type value) {
        return user_reducer.accumulate(&accumulator, value);
    }
    
    __device__ value_type get_result() const {
        return accumulator;
    }
    
    __device__ static value_type default_value() {
        return UserReducer::get_default();
    }
    
    __device__ bool try_finalize() {
        unsigned int old = atomicCAS((unsigned int*)&finalized, 0, 1);
        return (old == 0);
    }
};

} // namespace andes

#endif // ANDES_REDUCER_WRAPPER_CUH
