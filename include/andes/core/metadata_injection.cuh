/**
 * @file metadata_injection.cuh
 * @brief Automatic metadata injection for operations that need it
 * 
 * Injects BUILD_METADATA holders before REDUCE and AGGREGATE operations
 * to ensure metadata is allocated before execution.
 */

#ifndef ANDES_METADATA_INJECTION_CUH
#define ANDES_METADATA_INJECTION_CUH

#include <andes/core/flow.cuh>

namespace andes {

/**
 * @brief Check if operation needs metadata
 * 
 * @tparam Holder Operation holder type
 * @return true if REDUCE, AGGREGATE, or CLOSE
 */
template<typename Holder>
constexpr bool needs_metadata() {
    return Holder::operation == operator_type::REDUCE ||
           Holder::operation == operator_type::DETERMINISTIC_REDUCE ||
           Holder::operation == operator_type::AGGREGATE ||
           Holder::operation == operator_type::DETERMINISTIC_AGGREGATE ||
           Holder::operation == operator_type::SCAN ||
           Holder::operation == operator_type::PARTITION ||
           Holder::operation == operator_type::CLOSE;
}

/**
 * @brief Get metadata type for a holder
 * 
 * @tparam Holder Operation holder type
 * @return Metadata type (REDUCE, AGGREGATE, or CLOSE)
 */
template<typename Holder>
constexpr metadata_type get_metadata_type() {
    if constexpr (Holder::operation == operator_type::REDUCE) {
        return metadata_type::REDUCE;
    } else if constexpr (Holder::operation == operator_type::DETERMINISTIC_REDUCE) {
        return metadata_type::DETERMINISTIC_REDUCE;
    } else if constexpr (Holder::operation == operator_type::AGGREGATE) {
        return metadata_type::AGGREGATE;
    } else if constexpr (Holder::operation == operator_type::DETERMINISTIC_AGGREGATE) {
        return metadata_type::DETERMINISTIC_AGGREGATE;
    } else if constexpr (Holder::operation == operator_type::SCAN) {
        return metadata_type::SCAN;
    } else if constexpr (Holder::operation == operator_type::PARTITION) {
        return metadata_type::PARTITION;
    } else {
        return metadata_type::CLOSE;
    }
}

/**
 * @brief Check if any holder in list needs metadata
 * 
 * @tparam Holders Holder types to check
 * @return true if any needs metadata
 */
template<typename... Holders>
constexpr bool any_needs_metadata() {
    return (needs_metadata<Holders>() || ...);
}

/**
 * @brief Get first metadata type in holder list
 * 
 * @tparam H First holder
 * @tparam Rest Remaining holders
 * @return First metadata type found
 */
template<typename H, typename... Rest>
constexpr metadata_type first_metadata_type() {
    if constexpr (needs_metadata<H>()) {
        return get_metadata_type<H>();
    } else if constexpr (sizeof...(Rest) > 0) {
        return first_metadata_type<Rest...>();
    } else {
        return metadata_type::REDUCE;  // Default
    }
}

// Legacy type-based wrappers for compatibility
template<typename Holder>
struct NeedsMetadata {
    static constexpr bool value = needs_metadata<Holder>();
};

template<typename Holder>
struct GetMetadataType {
    static constexpr metadata_type value = get_metadata_type<Holder>();
};

template<typename... Holders>
struct AnyNeedsMetadata {
    static constexpr bool value = any_needs_metadata<Holders...>();
};

template<typename... Holders>
struct FirstMetadataTypeHelper {
    static constexpr metadata_type value = first_metadata_type<Holders...>();
};

// Strategy: Inject BUILD_METADATA at segment boundaries
// A segment ends with REDUCE/AGGREGATE. Inject BUILD_METADATA at the start of the next segment.
// Also inject at the very start if the chain contains any REDUCE/AGGREGATE.

template<typename... Holders>
struct InjectMetadataBuilders;

template<>
struct InjectMetadataBuilders<> {
    using type = HolderChain<>;
};

template<typename H>
struct InjectMetadataBuilders<H> {
    using type = std::conditional_t<
        NeedsMetadata<H>::value,
        HolderChain<metadata_builder_holder<GetMetadataType<H>::value>, H>,
        HolderChain<H>
    >;
};

template<typename H1, typename H2, typename... Rest>
struct InjectMetadataBuilders<H1, H2, Rest...> {
private:
    using rest_processed = typename InjectMetadataBuilders<H2, Rest...>::type;
    
    template<typename Processed>
    struct PrependH1;
    
    template<typename... ProcessedHolders>
    struct PrependH1<HolderChain<ProcessedHolders...>> {
        // Two cases to inject:
        // 1. H1 is REDUCE/AGGREGATE and H2 is not, and there's more REDUCE/AGGREGATE ahead
        // 2. H1 is not REDUCE/AGGREGATE, we're at the start, and there's REDUCE/AGGREGATE ahead
        static constexpr bool at_segment_boundary = 
            NeedsMetadata<H1>::value && !NeedsMetadata<H2>::value && AnyNeedsMetadata<H2, Rest...>::value;
        
        using type = std::conditional_t<
            at_segment_boundary,
            HolderChain<H1, metadata_builder_holder<FirstMetadataTypeHelper<H2, Rest...>::value>, ProcessedHolders...>,
            HolderChain<H1, ProcessedHolders...>
        >;
    };
    
public:
    using type = typename PrependH1<rest_processed>::type;
};

// Helper to inject at start if needed
template<typename Chain, typename... OriginalHolders>
struct MaybeInjectAtStart;

template<typename First, typename... Rest, typename... OriginalHolders>
struct MaybeInjectAtStart<HolderChain<First, Rest...>, OriginalHolders...> {
    using type = std::conditional_t<
        First::operation != operator_type::BUILD_METADATA && AnyNeedsMetadata<OriginalHolders...>::value,
        HolderChain<metadata_builder_holder<FirstMetadataTypeHelper<OriginalHolders...>::value>, First, Rest...>,
        HolderChain<First, Rest...>
    >;
};

template<typename... OriginalHolders>
struct MaybeInjectAtStart<HolderChain<>, OriginalHolders...> {
    using type = HolderChain<>;
};

// Apply to a HolderChain (with caching)
template<typename HC>
struct ApplyMetadataInjection;

// Uncached implementation
template<typename... Holders>
struct ApplyMetadataInjectionUncached {
    using type = typename MaybeInjectAtStart<
        typename InjectMetadataBuilders<Holders...>::type,
        Holders...
    >::type;
};

// Cached entry point
template<typename... Holders>
struct ApplyMetadataInjection<HolderChain<Holders...>> {
    using type = typename ApplyMetadataInjectionUncached<Holders...>::type;
};

// Apply to a CudaTuple (flow uses CudaTuple for holders) - with caching
template<typename... Holders>
struct ApplyMetadataInjection<CudaTuple<Holders...>> {
    using type = typename InjectMetadataBuilders<Holders...>::type;
};

} // namespace andes

#endif // ANDES_METADATA_INJECTION_CUH
