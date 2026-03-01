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
 * @brief Type trait to detect DIMS types
 * 
 * @tparam T Type to check
 */
template<typename T>
struct is_dims : std::false_type {};

template<uint32_t N>
struct is_dims<DIMS<N>> : std::true_type {};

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
