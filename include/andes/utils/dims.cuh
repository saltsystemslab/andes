// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file dims.cuh
 * @brief Multi-dimensional indexing for parallel operations
 * 
 * Provides DIMS template for specifying and working with multi-dimensional
 * iteration spaces in for_each operations.
 */

#ifndef ANDES_DIMS_CUH
#define ANDES_DIMS_CUH

#include <cstdint>
#include <type_traits>

namespace andes {

// Forward declaration
template<uint32_t N_DIMS>
struct DIMS;

/**
 * @brief Compile-time variant of DIMS where the per-axis counts are
 *        encoded as non-type template parameters.
 *
 * Used by static-fanout detection (`AggregateChainIsFusable`) to enable
 * the fused-dispatch path through `AggTreeNode<E, D>`. When every
 * FOR_EACH in a chain returns a `STATIC_DIMS`, the framework knows the
 * total leaf count at chain-build time and can skip the per-level spawn
 * machinery (which costs ~243 ns × prod(fanouts) gallatin allocations
 * for the AggNode tree — see det-agg-billion-profile).
 *
 * Usage in a dims functor:
 * @code
 *   struct MyDims {
 *       template<typename C>
 *       __device__ auto operator()(C&, int) const {
 *           return STATIC_DIMS<1, 1024>{};
 *       }
 *   };
 * @endcode
 *
 * Functors that need runtime-determined counts continue using the
 * existing `DIMS<N>(...)` constructor — those chains stay on the
 * standard per-level-spawn path.
 *
 * @tparam N_DIMS       Number of dimensions (matches DIMS<N>'s N).
 * @tparam StaticCounts Per-axis counts as compile-time constants.
 *                      Must have `sizeof...(StaticCounts) == N_DIMS`.
 */
template<uint32_t N_DIMS, uint64_t... StaticCounts>
struct STATIC_DIMS {
    static_assert(sizeof...(StaticCounts) == N_DIMS,
                  "STATIC_DIMS: number of compile-time counts must match N_DIMS");

    static constexpr uint32_t n_dims     = N_DIMS;
    static constexpr uint64_t total_size = (1ULL * ... * StaticCounts);

    // Compile-time access to each axis count.
    template<uint32_t I>
    static constexpr uint64_t at() {
        constexpr uint64_t counts[N_DIMS] = {StaticCounts...};
        static_assert(I < N_DIMS, "STATIC_DIMS: axis index out of range");
        return counts[I];
    }

    // Runtime compatibility with DIMS<N_DIMS>: same get_size() interface.
    __host__ __device__ uint64_t get_size() const { return total_size; }
};

/**
 * @brief Type trait to detect DIMS types
 *
 * @tparam T Type to check
 */
template<typename T>
struct is_dims : std::false_type {};

template<uint32_t N>
struct is_dims<DIMS<N>> : std::true_type {};

// STATIC_DIMS is also a DIMS-shaped type for the purposes of the constructor's
// SFINAE guards (we don't want to confuse the existing DIMS(Dims...) ctor).
template<uint32_t N, uint64_t... Cs>
struct is_dims<STATIC_DIMS<N, Cs...>> : std::true_type {};

/**
 * @brief Detect whether T is a STATIC_DIMS<...> (carries compile-time counts).
 *
 * Used by the AggregateChainIsFusable metafunction to walk the chain
 * and determine whether every FOR_EACH's dims functor returns a static
 * variant.
 */
template<typename T>
struct is_static_dims : std::false_type {};

template<uint32_t N, uint64_t... Cs>
struct is_static_dims<STATIC_DIMS<N, Cs...>> : std::true_type {};

template<typename T>
inline constexpr bool is_static_dims_v = is_static_dims<T>::value;

/**
 * @brief Compile-time access to a STATIC_DIMS's total size.
 *        Sentinel value 0 for non-static.
 */
template<typename T>
struct static_dims_total : std::integral_constant<uint64_t, 0ULL> {};

template<uint32_t N, uint64_t... Cs>
struct static_dims_total<STATIC_DIMS<N, Cs...>>
    : std::integral_constant<uint64_t, (1ULL * ... * Cs)> {};

/**
 * @brief Opt-in marker for FOR_EACH dims functors that have a
 *        compile-time-constant fanout.
 *
 * Functors that declare a `static_dims_type` typedef pointing at a
 * `STATIC_DIMS<...>` instance are eligible for the fused-dispatch path:
 * when every FOR_EACH in a `deterministic_aggregate` chain carries this
 * typedef and no other ops appear in between, the framework can fuse
 * all D for_each levels into one `prod(fanouts)`-thread dispatch through
 * `AggTreeNode<E, D>`, eliminating the per-level AggNode tree.
 *
 * Existing FOR_EACH functors stay on the standard per-level-spawn path
 * with zero changes; the opt-in is purely additive.
 *
 * @code
 *   struct MyDims {
 *       // Opt in to fused dispatch — must match what operator() returns.
 *       using static_dims_type = STATIC_DIMS<1, 1024>;
 *
 *       template<typename C, typename... A>
 *       __device__ auto operator()(C&, A...) const {
 *           return STATIC_DIMS<1, 1024>{};
 *       }
 *   };
 * @endcode
 */
template<typename T, typename = void>
struct extract_static_dims { using type = void; };

template<typename T>
struct extract_static_dims<T, std::void_t<typename T::static_dims_type>> {
    using type = typename T::static_dims_type;
};

/**
 * @brief True iff T (a FOR_EACH dims functor type) carries a
 *        `static_dims_type` typedef pointing at a STATIC_DIMS<...>.
 */
template<typename T>
struct has_static_dims_marker
    : std::bool_constant<
          !std::is_same_v<typename extract_static_dims<T>::type, void>> {};

template<typename T>
inline constexpr bool has_static_dims_marker_v = has_static_dims_marker<T>::value;

/**
 * @brief Compile-time total leaf count for a functor that opted into
 *        the fused-dispatch path. Sentinel 0 when the functor is not
 *        marked.
 */
template<typename T>
struct functor_static_total
    : std::integral_constant<
          uint64_t,
          static_dims_total<typename extract_static_dims<T>::type>::value> {};

// ── Compile-time self-tests for STATIC_DIMS + traits ───────────────
namespace detail {
    // Depth-1 / depth-2 / depth-3 instantiations.
    using SD1 = STATIC_DIMS<1, 1024>;
    using SD2 = STATIC_DIMS<2, 8, 16>;
    using SD3 = STATIC_DIMS<3, 2, 3, 4>;

    static_assert(SD1::total_size == 1024ULL,    "SD1 total_size");
    static_assert(SD2::total_size == 128ULL,     "SD2 total_size = 8*16");
    static_assert(SD3::total_size == 24ULL,      "SD3 total_size = 2*3*4");

    static_assert(SD2::at<0>() == 8ULL,          "SD2::at<0>");
    static_assert(SD2::at<1>() == 16ULL,         "SD2::at<1>");
    static_assert(SD3::at<2>() == 4ULL,          "SD3::at<2>");

    static_assert(is_static_dims_v<SD1>,         "SD1 is static");
    static_assert(is_static_dims_v<SD2>,         "SD2 is static");
    static_assert(!is_static_dims_v<DIMS<1>>,    "DIMS<1> is not static");
    static_assert(!is_static_dims_v<int>,        "int is not static dims");

    static_assert(static_dims_total<SD3>::value == 24ULL, "static_dims_total SD3");
    static_assert(static_dims_total<DIMS<1>>::value == 0ULL,
                  "static_dims_total<DIMS<1>> sentinel = 0");
    static_assert(static_dims_total<int>::value == 0ULL,
                  "static_dims_total<int> sentinel = 0");

    // Opt-in marker via static_dims_type typedef.
    struct OptedInFunctor {
        using static_dims_type = STATIC_DIMS<2, 8, 16>;
    };
    struct UnmarkedFunctor {
        int dummy;
    };

    static_assert(has_static_dims_marker_v<OptedInFunctor>,
                  "OptedInFunctor declares static_dims_type — must be detected");
    static_assert(!has_static_dims_marker_v<UnmarkedFunctor>,
                  "UnmarkedFunctor has no opt-in marker");
    static_assert(!has_static_dims_marker_v<int>,
                  "int has no opt-in marker");

    static_assert(functor_static_total<OptedInFunctor>::value == 128ULL,
                  "OptedInFunctor total = 8*16");
    static_assert(functor_static_total<UnmarkedFunctor>::value == 0ULL,
                  "UnmarkedFunctor sentinel = 0");
}  // namespace detail

/**
 * @brief Multi-dimensional index space for parallel operations
 * 
 * Represents an N-dimensional iteration space. Used with for_each to spawn
 * parallel tasks across multiple dimensions.
 * 
 * @tparam N_DIMS Number of dimensions
 * 
 * @code
 * // 2D grid: 10 rows × 20 columns
 * auto dims = DIMS<2>(10, 20);
 * 
 * // 3D volume: 100 × 100 × 100
 * auto dims3d = DIMS<3>(100, 100, 100);
 * 
 * // Get total size
 * uint64_t total = dims.get_size();  // 200
 * 
 * // Convert linear index to coordinates
 * auto coords = dims.get_dims_from_tid(15);  // Returns DIMS<2> with [0]=0, [1]=15
 * @endcode
 */
template<uint32_t N_DIMS>
struct DIMS {
    uint64_t dimensions[N_DIMS];  ///< Dimension sizes
    
    /**
     * @brief Construct DIMS from dimension sizes
     * 
     * @tparam Dims Dimension size types
     * @param dims Dimension sizes (must match N_DIMS count)
     */
    template<typename... Dims, typename = std::enable_if_t<
        (sizeof...(Dims) == N_DIMS) && 
        !(sizeof...(Dims) == 1 && (is_dims<std::decay_t<Dims>>::value || ...))
    >>
    __host__ __device__ DIMS(Dims... dims) : dimensions{static_cast<uint64_t>(dims)...} {}
    
    /**
     * @brief Copy constructor
     */
    __host__ __device__ DIMS(const DIMS& other) {
        for (uint32_t i = 0; i < N_DIMS; ++i) {
            dimensions[i] = other.dimensions[i];
        }
    }
    
    __host__ __device__ DIMS& operator=(const DIMS& other) {
        for (uint32_t i = 0; i < N_DIMS; ++i) {
            dimensions[i] = other.dimensions[i];
        }
        return *this;
    }
    
    /**
     * @brief Get total number of elements across all dimensions
     * 
     * @return Product of all dimension sizes
     */
    __host__ __device__ uint64_t get_size() const {
        uint64_t size = 1;
        for (uint32_t i = 0; i < N_DIMS; ++i) {
            size *= dimensions[i];
        }
        return size;
    }
    
    /**
     * @brief Convert linear thread ID to multi-dimensional coordinates
     * 
     * @param tid Linear thread ID
     * @return DIMS object containing coordinates for each dimension
     */
    __host__ __device__ DIMS<N_DIMS> get_dims_from_tid(uint64_t tid) const {
        // Calculate strides (product of all dimensions after each dimension)
        uint64_t strides[N_DIMS];
        for (uint32_t i = 0; i < N_DIMS; ++i) {
            strides[i] = 1;
            for (uint32_t j = i + 1; j < N_DIMS; ++j) {
                strides[i] *= dimensions[j];
            }
        }
        
        // Map tid to each dimension
        uint64_t coords[N_DIMS];
        for (uint32_t i = 0; i < N_DIMS; ++i) {
            coords[i] = (tid / strides[i]) % dimensions[i];
        }
        
        // Build result using helper
        return build_from_array(coords, std::make_index_sequence<N_DIMS>{});
    }
    
private:
    template<size_t... Is>
    __host__ __device__ static DIMS<N_DIMS> build_from_array(uint64_t* arr, std::index_sequence<Is...>) {
        return DIMS<N_DIMS>(arr[Is]...);
    }
    
public:
    
    // Access individual dimension
    __host__ __device__ uint64_t operator[](uint32_t i) const {
        return dimensions[i];
    }
};

} // namespace andes

#endif // ANDES_DIMS_CUH
