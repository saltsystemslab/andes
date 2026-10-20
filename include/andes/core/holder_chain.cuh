// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file holder_chain.cuh
 * @brief Type-level list of operation holders for flow chains
 * 
 * Provides compile-time introspection and storage for operation holders
 * in flow chains. Enables zero-overhead operation chaining with full
 * type information preserved at compile time.
 */

#ifndef ANDES_HOLDER_CHAIN_CUH
#define ANDES_HOLDER_CHAIN_CUH

#include <andes/utils/tuple.cuh>
#include <andes/utils/pack_element.cuh>
#include <tuple>

namespace andes {

/// Sentinel for a per-flow declared shared-memory size set via `.smem<N>()`.
/// "Unset" (the default) means the typed-kernel launch keeps using the
/// executor's runtime `smem_bytes` — the conservative status quo. Any explicit
/// value (INCLUDING 0) overrides BOTH the typed-kernel dynamic-smem launch
/// reservation and the in-kernel `smem_allocator` capacity. `.smem<0>()` on a
/// flow that never calls `ctx.allocate()` launches its close/transform/filter
/// typed kernel with zero dynamic smem — which is the only way to reach full
/// CDP2 occupancy (8/8 on sm_90): reserving ANY dynamic smem, even unused,
/// drops a device-launched grid to <=7 blocks/SM. See
/// andes_database/TYPED_RUN_KERNEL_OPT.md. Carried as TaskPath's DeclaredSmem
/// non-type param; read at the launch site and in the typed kernel bodies.
static constexpr uint32_t flow_smem_unset = 0xFFFFFFFFu;

/**
 * @brief Type-level list storing operation holders with compile-time introspection
 * 
 * HolderChain stores a tuple of operation holders and provides compile-time
 * access to holder types and count. This enables the flow system to analyze
 * and optimize operation chains at compile time.
 * 
 * @tparam Holders Operation holder types in the chain
 * 
 * @code
 * using MyChain = HolderChain<TransformHolder, FilterHolder, ReduceHolder>;
 * static_assert(MyChain::num_holders == 3);
 * using FirstHolder = MyChain::holder_at<0>;
 * @endcode
 */
template<typename... Holders>
struct HolderChain {
    CudaTuple<Holders...> holders;  ///< Tuple storing all operation holders
    static constexpr size_t num_holders = sizeof...(Holders);  ///< Number of holders in chain
    
    /**
     * @brief Get holder type at specific index
     * 
     * @tparam Index Position in the chain (0-based)
     */
    template<size_t Index>
    using holder_at = andes::pack_element_t<Index, Holders...>;
    
    /**
     * @brief Construct a HolderChain from a tuple of holders
     * 
     * @param h Tuple containing operation holders
     */
    __host__ __device__ HolderChain(CudaTuple<Holders...> h) : holders(h) {}
    
    /**
     * @brief Debug print addresses of chain and all holders
     * 
     * @note Only for debugging purposes
     */
    __host__ __device__ void debug_print_addresses() const {
        #ifdef __CUDA_ARCH__
        printf("Device HolderChain: this=%p, holders=%p, sizeof(holders)=%zu\n", 
               (void*)this, (void*)&holders, sizeof(holders));
        #else
        printf("Host HolderChain: this=%p, holders=%p, sizeof(holders)=%zu\n", 
               (void*)this, (void*)&holders, sizeof(holders));
        #endif
        debug_print_holders(std::index_sequence_for<Holders...>{});
    }
    
private:
    template<size_t... Is>
    __host__ __device__ void debug_print_holders(std::index_sequence<Is...>) const {
        ((holders.template get<Is>().debug_print_addresses()), ...);
    }
};

/**
 * @brief Helper to convert CudaTuple to HolderChain
 * 
 * @tparam TupleType CudaTuple type to convert
 */
template<typename TupleType>
struct ConvertTupleToHolderChain;

template<typename... Holders>
struct ConvertTupleToHolderChain<CudaTuple<Holders...>> {
    using type = HolderChain<Holders...>;  ///< Resulting HolderChain type
};

} // namespace andes

#endif // ANDES_HOLDER_CHAIN_CUH
