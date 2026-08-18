// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file flow_types_cache.cuh
 * @brief Explicit instantiation cache for common flow type computations
 * 
 * Provides explicit instantiation declarations for common type computations
 * to reduce compilation time by reusing instantiations across translation units.
 */

#ifndef ANDES_FLOW_TYPES_CACHE_CUH
#define ANDES_FLOW_TYPES_CACHE_CUH

#include <andes/core/flow_types.cuh>

namespace andes {

/**
 * @brief Explicit instantiation declarations for common type computations
 * 
 * These help the compiler reuse instantiations across translation units,
 * significantly reducing compilation time for common flow patterns.
 */

/// Common single-argument flows
extern template struct DetermineOriginalArguments<
    HolderChain<>, DummyContext, 0, CudaTuple<int>>;

extern template struct DetermineOriginalArguments<
    HolderChain<>, DummyContext, 0, CudaTuple<float>>;

extern template struct DetermineOriginalArguments<
    HolderChain<>, DummyContext, 0, CudaTuple<double>>;

/// Common two-argument flows
extern template struct DetermineOriginalArguments<
    HolderChain<>, DummyContext, 0, CudaTuple<int, int>>;

extern template struct DetermineOriginalArguments<
    HolderChain<>, DummyContext, 0, CudaTuple<float, float>>;

} // namespace andes

#endif // ANDES_FLOW_TYPES_CACHE_CUH
