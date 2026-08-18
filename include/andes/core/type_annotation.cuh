// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file type_annotation.cuh
 * @brief Type deduction helpers for flow operations
 * 
 * Provides compile-time type deduction for operation results based on
 * input types and execution context.
 */

#ifndef ANDES_TYPE_ANNOTATION_CUH
#define ANDES_TYPE_ANNOTATION_CUH

#include <andes/utils/tuple.cuh>
#include <andes/core/flow.cuh>

namespace andes {

// Forward declare HolderChain
template<typename... Holders>
struct HolderChain;

/**
 * @brief Apply argument types to holder's result type computation
 * 
 * Extracts argument types from CudaTuple and applies them to the holder's
 * result_type_with_args template to deduce the output type.
 * 
 * @tparam Holder Operation holder type
 * @tparam Context Execution context type
 * @tparam ArgsTuple Tuple of argument types
 */
template<typename Holder, typename Context, typename ArgsTuple>
struct ApplyArgsToHolderWithContext;

template<typename Holder, typename Context, typename... ArgTypes>
struct ApplyArgsToHolderWithContext<Holder, Context, CudaTuple<ArgTypes...>> {
    using type = typename Holder::template result_type_with_args<Context, ArgTypes...>;
};

} // namespace andes

#endif // ANDES_TYPE_ANNOTATION_CUH
