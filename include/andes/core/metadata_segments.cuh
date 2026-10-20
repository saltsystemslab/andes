// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file metadata_segments.cuh
 * @brief Segmentation of holder chains for metadata management
 * 
 * Splits holder chains into segments at REDUCE and AGGREGATE boundaries.
 * Each segment can have its own metadata management strategy.
 */

#ifndef ANDES_METADATA_SEGMENTS_CUH
#define ANDES_METADATA_SEGMENTS_CUH

#include <andes/core/flow.cuh>
#include <andes/utils/pack_element.cuh>
#include <andes/utils/longchain_meta.cuh>
#include <array>
#include <andes/core/task.cuh>
#include <andes/utils/tuple.cuh>

namespace andes {

/**
 * @brief Split a holder chain into segments at metadata boundaries
 * 
 * Segments are created at REDUCE and AGGREGATE operations. This enables
 * efficient metadata management by grouping operations that share metadata.
 * 
 * Examples:
 * - T->FE->R->T->FE->R becomes [[T,FE,R], [T,FE,R]]
 * - T->FE->R->R becomes [[T,FE,R,R]]
 * - T->FE becomes [[T,FE]]
 * 
 * @tparam Holders Operation holder types to segment
 */
template<typename... Holders>
struct SegmentChain;

/// Segments close after every holder that needs metadata (REDUCE,
/// DETERMINISTIC_REDUCE, AGGREGATE, DETERMINISTIC_AGGREGATE, AGGREGATE_BY_KEY,
/// CLOSE, SET_TABLE_SIZE); a trailing open segment is kept. Segment bounds are
/// computed by a constexpr loop and the segments built by index expansion, so
/// instantiation depth is O(1) in the chain length (the previous head/tail
/// recursion is kept as SegmentChainLegacy for the equivalence check).
template<typename... Hs>
struct SegmentChain {
private:
    static constexpr std::size_t N = sizeof...(Hs);
    template<typename H>
    static constexpr bool ends_segment() {
        return H::operation == operator_type::REDUCE ||
               H::operation == operator_type::DETERMINISTIC_REDUCE ||
               H::operation == operator_type::AGGREGATE ||
               H::operation == operator_type::DETERMINISTIC_AGGREGATE ||
               H::operation == operator_type::AGGREGATE_BY_KEY ||
               H::operation == operator_type::CLOSE ||
               H::operation == operator_type::SET_TABLE_SIZE;
    }
    struct plan_t { std::array<std::size_t, N + 1> start{}; std::size_t count = 0; };
    static constexpr plan_t plan = [] {
        plan_t p{};
        constexpr bool e[] = {ends_segment<Hs>()..., false};
        for (std::size_t i = 0; i < N; ++i)
            if (e[i] || i + 1 == N) { p.start[p.count + 1] = i + 1; ++p.count; }
        return p;
    }();
    template<std::size_t S, std::size_t... J>
    static HolderChain<andes::pack_element_t<plan.start[S] + J, Hs...>...> seg(std::index_sequence<J...>);
    template<std::size_t S>
    using seg_t = decltype(seg<S>(std::make_index_sequence<plan.start[S + 1] - plan.start[S]>{}));
    template<std::size_t... S>
    static HolderChain<seg_t<S>...> all(std::index_sequence<S...>);
public:
    using type = decltype(all(std::make_index_sequence<plan.count>{}));
    static constexpr std::size_t count = plan.count;
};

template<typename... Holders>
struct SegmentChainLegacy;

/**
 * @brief Base case: empty chain has no segments
 */
template<>
struct SegmentChainLegacy<> {
    using type = HolderChain<>;  ///< No segments
    static constexpr size_t count = 0;  ///< Zero segments
};

/**
 * @brief Single holder forms one segment
 * 
 * @tparam H Holder type
 */
template<typename H>
struct SegmentChainLegacy<H> {
    using type = HolderChain<HolderChain<H>>;  ///< One segment with one holder
    static constexpr size_t count = 1;  ///< One segment
};

/**
 * @brief Multiple holders - accumulate until REDUCE/AGGREGATE boundary
 * 
 * @tparam H1 First holder
 * @tparam H2 Second holder
 * @tparam Rest Remaining holders
 */
template<typename H1, typename H2, typename... Rest>
struct SegmentChainLegacy<H1, H2, Rest...> {
private:
    /// Check if H1 ends a segment (REDUCE, DETERMINISTIC_REDUCE, AGGREGATE,
    /// DETERMINISTIC_AGGREGATE, AGGREGATE_BY_KEY, CLOSE, or SET_TABLE_SIZE)
    static constexpr bool h1_needs_meta =
        H1::operation == operator_type::REDUCE ||
        H1::operation == operator_type::DETERMINISTIC_REDUCE ||
        H1::operation == operator_type::AGGREGATE ||
        H1::operation == operator_type::DETERMINISTIC_AGGREGATE ||
        H1::operation == operator_type::AGGREGATE_BY_KEY ||
        H1::operation == operator_type::CLOSE ||
        H1::operation == operator_type::SET_TABLE_SIZE;
    
    using rest_segments = typename SegmentChainLegacy<H2, Rest...>::type;
    
    /// Prepend H1 as its own segment if it ends a segment
    template<typename RestSegs>
    struct PrependH1Segment;
    
    template<typename... Segments>
    struct PrependH1Segment<HolderChain<Segments...>> {
        using type = HolderChain<HolderChain<H1>, Segments...>;
    };
    
    /// Add H1 to first segment if it doesn't end a segment
    template<typename RestSegs>
    struct PrependH1ToFirst;
    
    template<typename FirstSeg, typename... RestSegs>
    struct PrependH1ToFirst<HolderChain<FirstSeg, RestSegs...>> {
        template<typename Seg>
        struct PrependToSeg;
        
        template<typename... SegHolders>
        struct PrependToSeg<HolderChain<SegHolders...>> {
            using type = HolderChain<HolderChain<H1, SegHolders...>, RestSegs...>;
        };
        
        using type = typename PrependToSeg<FirstSeg>::type;
    };
    
public:
    using type = std::conditional_t<
        h1_needs_meta,
        typename PrependH1Segment<rest_segments>::type,
        typename PrependH1ToFirst<rest_segments>::type
    >;
    
    static constexpr size_t count = h1_needs_meta ? 
        1 + SegmentChainLegacy<H2, Rest...>::count : 
        SegmentChainLegacy<H2, Rest...>::count;
};

// Helper to get segment count
template<typename HC>
struct GetSegmentCount;

template<typename... Holders>
struct GetSegmentCount<HolderChain<Holders...>> {
    static constexpr size_t value = SegmentChain<Holders...>::count;
};

// Flatten segments back into a single holder chain: O(1)-depth concatenation
// (FlattenSegmentsLegacy below is the previous linear recursion).
template<typename Segments>
struct FlattenSegments;

template<typename... Segs>
struct FlattenSegments<HolderChain<Segs...>> {
    using type = typename ConcatHolderChains<Segs...>::type;
};

// Helper to flatten segments back into a single holder chain (optimized)
template<typename Segments>
struct FlattenSegmentsLegacy;

template<>
struct FlattenSegmentsLegacy<HolderChain<>> {
    using type = HolderChain<>;
};

// Single segment
template<typename... Holders>
struct FlattenSegmentsLegacy<HolderChain<HolderChain<Holders...>>> {
    using type = HolderChain<Holders...>;
};

// Multiple segments - use binary recursion for O(log n) depth
template<typename Seg1, typename Seg2, typename... RestSegs>
struct FlattenSegmentsLegacy<HolderChain<Seg1, Seg2, RestSegs...>> {
private:
    // Flatten first two segments
    template<typename S1, typename S2>
    struct MergeTwo;
    
    template<typename... H1, typename... H2>
    struct MergeTwo<HolderChain<H1...>, HolderChain<H2...>> {
        using type = HolderChain<H1..., H2...>;
    };
    
    using merged = typename MergeTwo<Seg1, Seg2>::type;
    
public:
    // Recurse with merged segment
    using type = typename FlattenSegmentsLegacy<HolderChain<merged, RestSegs...>>::type;
};

// Forward declaration
template<typename Seg>
struct PrintHolders;

// Helper to print segments
template<typename Segments>
struct PrintSegments;

template<>
struct PrintSegments<HolderChain<>> {
    static void print() {
        printf("  (no segments)\n");
    }
};

template<typename... Segments>
struct PrintSegments<HolderChain<Segments...>> {
    static void print() {
        size_t seg_idx = 0;
        ((print_segment<Segments>(seg_idx++), ...));
    }
    
private:
    template<typename Segment>
    static void print_segment(size_t idx) {
        printf("  Segment %lu:\n", idx);
        PrintHolders<Segment>::print();
    }
};

template<typename Seg>
struct PrintHolders;

template<typename... Holders>
struct PrintHolders<HolderChain<Holders...>> {
    static void print() {
        size_t holder_idx = 0;
        ((printf("    [%lu]: %s\n", holder_idx++, operator_type_to_string(Holders::operation)), ...));
    }
};

// Helper to check if a segment ends with REDUCE or AGGREGATE
template<typename Segment>
struct SegmentNeedsMetadata;

template<typename... Holders>
struct SegmentNeedsMetadata<HolderChain<Holders...>> {
private:
    // Get the last holder in the segment
    template<typename... Hs>
    struct GetLast;
    
    template<typename H>
    struct GetLast<H> {
        using type = H;
    };
    
    template<typename H, typename... Rest>
    struct GetLast<H, Rest...> {
        using type = typename GetLast<Rest...>::type;
    };
    
    using LastHolder = typename GetLast<Holders...>::type;
    
    // Helper to extract lambda type only if holder has one
    template<typename H, bool HasMeta, bool IsClose = (H::operation == operator_type::CLOSE)>
    struct ExtractLambdaType {
        using type = void;
    };
    
    // Specialization for holders with metadata that have lambda (REDUCE, AGGREGATE)
    template<typename H>
    struct ExtractLambdaType<H, true, false> {
        using type = std::decay_t<decltype(H::lambda)>;
    };
    
    // Specialization for CLOSE (has metadata but no lambda)
    template<typename H>
    struct ExtractLambdaType<H, true, true> {
        using type = void;
    };
    
public:
    // If last holder is EXTRACT_REDUCER_RESULT or EXTRACT_AGGREGATE_RESULT, no
    // metadata is needed (it's already been added in a prior injection pass).
    static constexpr bool value =
        LastHolder::operation != operator_type::EXTRACT_REDUCER_RESULT &&
        LastHolder::operation != operator_type::EXTRACT_AGGREGATE_RESULT &&
        (LastHolder::operation == operator_type::REDUCE ||
         LastHolder::operation == operator_type::DETERMINISTIC_REDUCE ||
         LastHolder::operation == operator_type::AGGREGATE ||
         LastHolder::operation == operator_type::DETERMINISTIC_AGGREGATE ||
         LastHolder::operation == operator_type::AGGREGATE_BY_KEY ||
         LastHolder::operation == operator_type::CLOSE);

    static constexpr metadata_type meta_type =
        LastHolder::operation == operator_type::REDUCE ? metadata_type::REDUCE :
        LastHolder::operation == operator_type::DETERMINISTIC_REDUCE ? metadata_type::DETERMINISTIC_REDUCE :
        LastHolder::operation == operator_type::AGGREGATE ? metadata_type::AGGREGATE :
        LastHolder::operation == operator_type::DETERMINISTIC_AGGREGATE ? metadata_type::DETERMINISTIC_AGGREGATE :
        LastHolder::operation == operator_type::AGGREGATE_BY_KEY ? metadata_type::AGGREGATE_BY_KEY :
        metadata_type::CLOSE;

    // Extract the reducer/aggregator type from the last holder (only if it has lambda)
    using reducer_type = typename ExtractLambdaType<LastHolder, value>::type;
};

// Helper to prepend a holder to a chain
template<typename Holder, typename Chain>
struct PrependToChain;

template<typename Holder, typename... Holders>
struct PrependToChain<Holder, HolderChain<Holders...>> {
    using type = HolderChain<Holder, Holders...>;
};

// Check if a segment has any thread-killing operations (excluding the last holder which is the finalizing op)
// Thread-killing ops: FILTER, RECURSE, SUBFLOW, WHILE_CONDITION, WHILE_BODY, FOR_EACH with may_be_empty
template<typename H, typename = void>
struct HolderMayBeEmpty : std::false_type {};

template<typename H>
struct HolderMayBeEmpty<H, std::void_t<decltype(H::may_be_empty)>> : std::bool_constant<H::may_be_empty> {};

template<typename Segment>
struct SegmentHasThreadKillingOps;

template<typename H>
struct SegmentHasThreadKillingOps<HolderChain<H>> {
    static constexpr bool value = false;  // Single holder = just the finalizing op
};

template<typename H, typename... Rest>
struct SegmentHasThreadKillingOps<HolderChain<H, Rest...>> {
    static constexpr bool this_kills =
        H::operation == operator_type::FILTER ||
        H::operation == operator_type::RECURSE ||
        H::operation == operator_type::WAVE ||
        H::operation == operator_type::FRONTIER ||
        H::operation == operator_type::SUBFLOW ||
        H::operation == operator_type::WHILE_CONDITION ||
        H::operation == operator_type::WHILE_BODY ||
        (H::operation == operator_type::FOR_EACH && HolderMayBeEmpty<H>::value);
    static constexpr bool value = this_kills || SegmentHasThreadKillingOps<HolderChain<Rest...>>::value;
};

// Helper to append a holder to a chain
template<typename Chain, typename Holder>
struct AppendToChain;

template<typename... Holders, typename Holder>
struct AppendToChain<HolderChain<Holders...>, Holder> {
    using type = HolderChain<Holders..., Holder>;
};

// Helper to insert init holders after set_table_size
template<typename Chain, typename MetadataHolder>
struct InsertAfterSetTableSize {
    using type = Chain; // Default: no change
};

template<typename MetadataHolder>
struct InsertAfterSetTableSize<HolderChain<>, MetadataHolder> {
    using type = HolderChain<>;
};

template<typename H, typename... Rest, typename MetadataHolder>
struct InsertAfterSetTableSize<HolderChain<H, Rest...>, MetadataHolder> {
    using type = std::conditional_t<
        H::operation == operator_type::SET_TABLE_SIZE,
        // Found set_table_size - insert BUILD_METADATA and init holders after it
        HolderChain<H, MetadataHolder, spawn_table_init_holder<0>, init_aggregate_table_holder<0>, Rest...>,
        // Not set_table_size - keep H and recurse on rest
        typename PrependToChain<H, typename InsertAfterSetTableSize<HolderChain<Rest...>, MetadataHolder>::type>::type
    >;
};

// Helper to inject AGGREGATE_BY_KEY init flow
template<typename Chain, size_t SlotIndex, size_t SourceIndex, bool GuaranteedFirst = false>
struct InjectAggregateByKeyInit;

template<typename... Holders, size_t SlotIndex, size_t SourceIndex, bool GuaranteedFirst>
struct InjectAggregateByKeyInit<HolderChain<Holders...>, SlotIndex, SourceIndex, GuaranteedFirst> {
public:
    using type = typename PrependToChain<
        metadata_builder_holder<metadata_type::AGGREGATE_BY_KEY, SlotIndex, SourceIndex, void, 1, GuaranteedFirst>,
        typename PrependToChain<
            spawn_table_init_holder<SourceIndex>,
            typename PrependToChain<
                init_aggregate_table_holder<SourceIndex>,
                HolderChain<Holders...>
            >::type
        >::type
    >::type;
};

// Helper to update a holder's metadata_slot
template<typename Holder, size_t SlotIndex>
struct UpdateHolderMetadataSlot {
    using type = Holder;  // Default: no change
};

// Specialization for for_each_holder
template<typename LambdaType, size_t OldSlot, uint32_t BlockSize, bool MayBeEmpty, bool MaySmemAlloc, size_t NewSlot>
struct UpdateHolderMetadataSlot<for_each_holder<LambdaType, OldSlot, BlockSize, MayBeEmpty, MaySmemAlloc>, NewSlot> {
    using type = for_each_holder<LambdaType, NewSlot, BlockSize, MayBeEmpty, MaySmemAlloc>;
};

// Specialization for lambda_holder (REDUCE, AGGREGATE)
template<typename LambdaType, operator_type op, bool can_fuse, size_t OldSlot, size_t NewSlot>
struct UpdateHolderMetadataSlot<lambda_holder<LambdaType, op, can_fuse, OldSlot>, NewSlot> {
    using type = lambda_holder<LambdaType, op, can_fuse, NewSlot>;
};

// Add BUILD_METADATA to segments that need it, with slot indices and source index
template<typename Segment, size_t SlotIndex, size_t SourceIndex>
struct AddMetadataToSegmentWithSlot;

template<typename... Holders, size_t SlotIndex, size_t SourceIndex>
struct AddMetadataToSegmentWithSlot<HolderChain<Holders...>, SlotIndex, SourceIndex> {
private:
    using SegmentInfo = SegmentNeedsMetadata<HolderChain<Holders...>>;
    static constexpr bool guaranteed_first = SegmentInfo::value && !SegmentHasThreadKillingOps<HolderChain<Holders...>>::value;

    // The injected BUILD_METADATA is prepended, becoming the segment's first
    // holder — and createNextTask derives the fused group's block_size from
    // holder 0. So the metadata builder must inherit the (former) first
    // holder's block_size; otherwise a block>1 setup op (e.g.
    // .transform().block<256>().for_each().reduce()) would be split from / run
    // at a different width than its own metadata. Defaults to 1 for an empty
    // segment (can't occur when SegmentInfo::value is true).
    static constexpr uint32_t segment_block_size =
        (sizeof...(Holders) > 0)
            ? std::decay_t<andes::pack_element_t<0, Holders...>>::block_size
            : 1u;

    // Helper to update holders - returns type not instance
    template<typename Seq>
    struct UpdateHoldersHelper;
    
    template<size_t... Is>
    struct UpdateHoldersHelper<std::index_sequence<Is...>> {
        using type = HolderChain<
            std::conditional_t<
                Is == sizeof...(Holders) - 1,  // Is this the last holder?
                typename UpdateHolderMetadataSlot<
                    andes::pack_element_t<Is, Holders...>,
                    SlotIndex
                >::type,
                andes::pack_element_t<Is, Holders...>  // Keep unchanged
            >...
        >;
    };
    
    using UpdatedHolders = typename UpdateHoldersHelper<std::make_index_sequence<sizeof...(Holders)>>::type;
    
public:
    using type = std::conditional_t<
        SegmentInfo::value,
        // For REDUCE / DETERMINISTIC_REDUCE: prepend BUILD_METADATA and append EXTRACT_REDUCER_RESULT
        std::conditional_t<
            SegmentInfo::meta_type == metadata_type::REDUCE ||
                SegmentInfo::meta_type == metadata_type::DETERMINISTIC_REDUCE,
            typename AppendToChain<
                typename PrependToChain<
                    metadata_builder_holder<SegmentInfo::meta_type, SlotIndex, SourceIndex, typename SegmentInfo::reducer_type, segment_block_size, guaranteed_first>,
                    UpdatedHolders
                >::type,
                extract_reducer_result_holder<typename SegmentInfo::reducer_type>
            >::type,
            // For AGGREGATE: prepend BUILD_METADATA and append passthrough
            std::conditional_t<
                SegmentInfo::meta_type == metadata_type::AGGREGATE,
                typename AppendToChain<
                    typename PrependToChain<
                        metadata_builder_holder<SegmentInfo::meta_type, SlotIndex, SourceIndex, void, segment_block_size, guaranteed_first>,
                        UpdatedHolders
                    >::type,
                    aggregate_passthrough_holder<>
                >::type,
            // For DETERMINISTIC_AGGREGATE: prepend BUILD_METADATA, append the
            // typed extract holder. T (element type) is recovered from the
            // chain at handler runtime, so the holder itself is untyped here.
            std::conditional_t<
                SegmentInfo::meta_type == metadata_type::DETERMINISTIC_AGGREGATE,
                typename AppendToChain<
                    typename PrependToChain<
                        metadata_builder_holder<SegmentInfo::meta_type, SlotIndex, SourceIndex, void, segment_block_size, guaranteed_first>,
                        UpdatedHolders
                    >::type,
                    extract_aggregate_result_holder<>
                >::type,
                // For AGGREGATE_BY_KEY: prepend BUILD_METADATA and init flow before the segment
                std::conditional_t<
                    SegmentInfo::meta_type == metadata_type::AGGREGATE_BY_KEY,
                    typename InjectAggregateByKeyInit<UpdatedHolders, SlotIndex, SourceIndex, guaranteed_first>::type,
                    // For CLOSE: prepend BUILD_METADATA and append close_passthrough
                    typename AppendToChain<
                        typename PrependToChain<
                            metadata_builder_holder<SegmentInfo::meta_type, SlotIndex, SourceIndex, void, segment_block_size, guaranteed_first>,
                            UpdatedHolders
                        >::type,
                        close_passthrough_holder<>
                    >::type
                >
            >
            >
        >,
        HolderChain<Holders...>
    >;
    static constexpr size_t next_slot = SlotIndex + (SegmentInfo::value ? 1 : 0);
};

// Transform all segments to add BUILD_METADATA where needed, with slot tracking
// and source indices. Slots and source indices are prefix sums computed by a
// constexpr loop; the transformed segments are concatenated in O(1) depth
// (AddMetadataToSegmentsWithSlotsLegacy below is the previous recursion).
template<typename Segments, size_t CurrentSlot = 0, size_t CurrentSourceIndex = 0>
struct AddMetadataToSegmentsWithSlots;

template<typename... Segs, size_t CurrentSlot, size_t CurrentSourceIndex>
struct AddMetadataToSegmentsWithSlots<HolderChain<Segs...>, CurrentSlot, CurrentSourceIndex> {
private:
    static constexpr std::size_t n = sizeof...(Segs);
    static constexpr std::array<std::size_t, n + 1> slot = [] {
        std::array<std::size_t, n + 1> a{};
        constexpr bool need[] = {SegmentNeedsMetadata<Segs>::value..., false};
        a[0] = CurrentSlot;
        for (std::size_t k = 0; k < n; ++k) a[k + 1] = a[k] + (need[k] ? 1 : 0);
        return a;
    }();
    static constexpr std::array<std::size_t, n + 1> base = [] {
        std::array<std::size_t, n + 1> a{};
        constexpr std::size_t sz[] = {Segs::num_holders..., 0};
        a[0] = CurrentSourceIndex;
        for (std::size_t k = 0; k < n; ++k) a[k + 1] = a[k] + sz[k];
        return a;
    }();
    template<std::size_t K>
    using seg_with = AddMetadataToSegmentWithSlot<andes::pack_element_t<K, Segs...>, slot[K],
                                                  base[K] + andes::pack_element_t<K, Segs...>::num_holders - 1>;
    template<std::size_t... K>
    static typename ConcatHolderChains<typename seg_with<K>::type...>::type build(std::index_sequence<K...>);
public:
    using type = decltype(build(std::make_index_sequence<n>{}));
    static constexpr size_t total_slots = slot[n];
};

// Transform all segments to add BUILD_METADATA where needed with slot tracking and source indices
template<typename Segments, size_t CurrentSlot = 0, size_t CurrentSourceIndex = 0>
struct AddMetadataToSegmentsWithSlotsLegacy;

template<size_t CurrentSlot, size_t CurrentSourceIndex>
struct AddMetadataToSegmentsWithSlotsLegacy<HolderChain<>, CurrentSlot, CurrentSourceIndex> {
    using type = HolderChain<>;
    static constexpr size_t total_slots = CurrentSlot;
};

template<typename FirstSeg, typename... RestSegs, size_t CurrentSlot, size_t CurrentSourceIndex>
struct AddMetadataToSegmentsWithSlotsLegacy<HolderChain<FirstSeg, RestSegs...>, CurrentSlot, CurrentSourceIndex> {
private:
    // The source index for this segment is the index of its last holder (REDUCE/AGGREGATE) in the original flow
    static constexpr size_t segment_size = FirstSeg::num_holders;
    static constexpr size_t source_index_for_segment = CurrentSourceIndex + segment_size - 1;
    
    using first_with_slot = AddMetadataToSegmentWithSlot<FirstSeg, CurrentSlot, source_index_for_segment>;
    using rest_with_slots = AddMetadataToSegmentsWithSlotsLegacy<HolderChain<RestSegs...>, first_with_slot::next_slot, CurrentSourceIndex + segment_size>;
    
    // Helper to concatenate two HolderChains
    template<typename HC1, typename HC2>
    struct ConcatChains;
    
    template<typename... H1, typename... H2>
    struct ConcatChains<HolderChain<H1...>, HolderChain<H2...>> {
        using type = HolderChain<H1..., H2...>;
    };
    
public:
    using type = typename ConcatChains<typename first_with_slot::type, typename rest_with_slots::type>::type;
    static constexpr size_t total_slots = rest_with_slots::total_slots;
};


// Apply metadata injection to CudaTuple (used by flows)
template<typename Tuple>
struct ApplyMetadataInjectionToTuple;

template<typename... Holders>
struct ApplyMetadataInjectionToTuple<CudaTuple<Holders...>> {
private:
    using Segments = typename SegmentChain<Holders...>::type;
    using InjectedChain = typename AddMetadataToSegmentsWithSlots<Segments>::type;
#ifdef ANDES_LONGCHAIN_EQUIV_CHECK
    static_assert(std::is_same_v<Segments, typename SegmentChainLegacy<Holders...>::type>, "SegmentChain mismatch");
    static_assert(SegmentChain<Holders...>::count == SegmentChainLegacy<Holders...>::count, "SegmentChain count mismatch");
    static_assert(std::is_same_v<InjectedChain, typename AddMetadataToSegmentsWithSlotsLegacy<Segments>::type>, "AddMetadataToSegmentsWithSlots mismatch");
    static_assert(AddMetadataToSegmentsWithSlots<Segments>::total_slots == AddMetadataToSegmentsWithSlotsLegacy<Segments>::total_slots, "total_slots mismatch");
    static_assert(std::is_same_v<typename FlattenSegments<Segments>::type, typename FlattenSegmentsLegacy<Segments>::type>, "FlattenSegments mismatch");
#endif
    
    // Count FOR_EACH operations (they need metadata slots too)
    static constexpr size_t count_for_each = ((Holders::operation == operator_type::FOR_EACH ? 1 : 0) + ...);
    
    // Transform subflow_holder<flow> -> subflow_holder_with_taskpath<TaskPath*>
    template<typename Holder>
    struct TransformSubflowHolder {
        using type = Holder;  // Default: no change
    };
    
    template<typename SubFlowType>
    struct TransformSubflowHolder<subflow_holder<SubFlowType>> {
        // Finalize the subflow and get its TaskPath type
        using SubFlowExecutor = typename SubFlowType::executor_type;
        using FinalizedSubflow = FinalizedFlowWithResult<SubFlowType, SubFlowExecutor>;
        using SubflowTaskPath = typename FinalizedSubflow::task_path_type;
        using type = subflow_holder_with_taskpath<SubflowTaskPath>;
    };
    
    template<typename SubFlowType>
    struct TransformSubflowHolder<while_body_holder<SubFlowType>> {
        // Finalize the subflow and get its TaskPath type (same as subflow)
        using SubFlowExecutor = typename SubFlowType::executor_type;
        using FinalizedSubflow = FinalizedFlowWithResult<SubFlowType, SubFlowExecutor>;
        using SubflowTaskPath = typename FinalizedSubflow::task_path_type;
        using type = while_body_holder_with_taskpath<SubflowTaskPath>;
    };
    
    // Apply transformation to HolderChain
    template<typename HC>
    struct TransformAndExtract;
    
    template<typename... InjectedHolders>
    struct TransformAndExtract<HolderChain<InjectedHolders...>> {
        using type = CudaTuple<typename TransformSubflowHolder<InjectedHolders>::type...>;
    };
    
public:
    using type = typename TransformAndExtract<InjectedChain>::type;
    // Total slots = BUILD_METADATA slots + FOR_EACH slots + 1 for user metadata (futures)
    static constexpr size_t num_metadata_slots = AddMetadataToSegmentsWithSlots<Segments>::total_slots + count_for_each + 1;
};

// Helper to get type at index
template<size_t Idx, typename... Ts>
struct TypeAt { using type = andes::pack_element_t<Idx, Ts...>; };   // O(1) depth (was linear recursion)

// Helper to check if holder has DimsFunctor_t
template<typename H, typename = void>
struct has_dims_functor : std::false_type {};

template<typename H>
struct has_dims_functor<H, std::void_t<typename H::DimsFunctor_t>> : std::true_type {};

// Helper to construct injected tuple from original holders
template<typename OrigTuple, typename InjectedTuple>
struct ConstructInjectedTuple;

template<typename... OrigHolders, typename... InjectedHolders>
struct ConstructInjectedTuple<CudaTuple<OrigHolders...>, CudaTuple<InjectedHolders...>> {
    __host__ static CudaTuple<InjectedHolders...> construct(const CudaTuple<OrigHolders...>& orig) {
        return host_construct_impl(orig, std::make_index_sequence<sizeof...(InjectedHolders)>{});
    }
    
    __device__ static CudaTuple<InjectedHolders...> construct_device(const CudaTuple<OrigHolders...>& orig) {
        return device_construct_impl(orig, std::make_index_sequence<sizeof...(InjectedHolders)>{});
    }
    
private:
    template<size_t... Is>
    __host__ static CudaTuple<InjectedHolders...> host_construct_impl(
        const CudaTuple<OrigHolders...>& orig,
        std::index_sequence<Is...>)
    {
        return CudaTuple<InjectedHolders...>{get_holder_host<Is>(orig)...};
    }
    
    template<size_t... Is>
    __device__ static CudaTuple<InjectedHolders...> device_construct_impl(
        const CudaTuple<OrigHolders...>& orig,
        std::index_sequence<Is...>)
    {
        return CudaTuple<InjectedHolders...>{get_holder_device<Is>(orig)...};
    }
    
    // Device-side helper: allocate and construct a TaskPath for a subflow via global_malloc
    template<typename SubFlowType, typename SubFlowExecutor, typename InjHolder>
    __device__ static auto construct_subflow_taskpath_on_device(const SubFlowType& subflow) {
        using SubTaskPathType = typename InjHolder::TaskPathType_t;
        using sub_chain_type = decltype(subflow.to_chain());
        using sub_injected_type = typename ApplyMetadataInjectionToTuple<sub_chain_type>::type;
        
        auto sub_injected = ConstructInjectedTuple<sub_chain_type, sub_injected_type>::construct_device(subflow.to_chain());
        void* mem = andes::global_malloc(sizeof(SubTaskPathType));
        andes_assert(mem != nullptr, "device subflow: failed to allocate TaskPath\n");
        auto* tp = new(mem) SubTaskPathType(sub_injected);
        andes::register_framework_alloc(mem);
        return InjHolder{tp};
    }
    
    // Host-side get_holder: SUBFLOW/WHILE_BODY use FinalizedFlow (cudaMalloc)
    template<size_t InjIdx>
    __host__ static auto get_holder_host(const CudaTuple<OrigHolders...>& orig) {
        using InjHolder = typename TypeAt<InjIdx, InjectedHolders...>::type;
        
        if constexpr (InjHolder::operation == operator_type::SUBFLOW) {
            constexpr size_t orig_idx = count_non_injected_before<InjIdx>();
            auto& holder_data = orig.template get<orig_idx>();
            using HolderType = std::remove_cvref_t<decltype(holder_data)>;
            using SubFlowType = typename HolderType::SubFlowType_t;
            using SubFlowExecutor = typename SubFlowType::executor_type;
            auto finalized = FinalizedFlow<SubFlowType, SubFlowExecutor>(holder_data.subflow, holder_data.subflow.get_executor());
            auto* device_taskpath = finalized.get_device_ptr();
            return InjHolder{device_taskpath};
        } else if constexpr (InjHolder::operation == operator_type::WHILE_BODY) {
            constexpr size_t orig_idx = count_non_injected_before<InjIdx>();
            auto& holder_data = orig.template get<orig_idx>();
            using HolderType = std::remove_cvref_t<decltype(holder_data)>;
            using SubFlowType = typename HolderType::SubFlowType_t;
            using SubFlowExecutor = typename SubFlowType::executor_type;
            auto finalized = FinalizedFlow<SubFlowType, SubFlowExecutor>(holder_data.subflow, holder_data.subflow.get_executor());
            auto* device_taskpath = finalized.get_device_ptr();
            return InjHolder{device_taskpath};
        } else {
            return get_holder_common<InjIdx>(orig);
        }
    }
    
    // Device-side get_holder: SUBFLOW/WHILE_BODY use global_malloc
    template<size_t InjIdx>
    __device__ static auto get_holder_device(const CudaTuple<OrigHolders...>& orig) {
        using InjHolder = typename TypeAt<InjIdx, InjectedHolders...>::type;
        
        if constexpr (InjHolder::operation == operator_type::SUBFLOW) {
            constexpr size_t orig_idx = count_non_injected_before<InjIdx>();
            auto& holder_data = orig.template get<orig_idx>();
            using HolderType = std::remove_cvref_t<decltype(holder_data)>;
            using SubFlowType = typename HolderType::SubFlowType_t;
            using SubFlowExecutor = typename SubFlowType::executor_type;
            return construct_subflow_taskpath_on_device<SubFlowType, SubFlowExecutor, InjHolder>(holder_data.subflow);
        } else if constexpr (InjHolder::operation == operator_type::WHILE_BODY) {
            constexpr size_t orig_idx = count_non_injected_before<InjIdx>();
            auto& holder_data = orig.template get<orig_idx>();
            using HolderType = std::remove_cvref_t<decltype(holder_data)>;
            using SubFlowType = typename HolderType::SubFlowType_t;
            using SubFlowExecutor = typename SubFlowType::executor_type;
            return construct_subflow_taskpath_on_device<SubFlowType, SubFlowExecutor, InjHolder>(holder_data.subflow);
        } else {
            return get_holder_common<InjIdx>(orig);
        }
    }
    
    // Common get_holder logic shared by host and device
    template<size_t InjIdx>
    __host__ __device__ static auto get_holder_common(const CudaTuple<OrigHolders...>& orig) {
        using InjHolder = typename TypeAt<InjIdx, InjectedHolders...>::type;
        
        if constexpr (InjHolder::operation == operator_type::BUILD_METADATA) {
            if constexpr (has_dims_functor<InjHolder>::value) {
                constexpr size_t orig_idx = count_non_injected_before<InjIdx>();
                auto& orig_holder = orig.template get<orig_idx>();
                return InjHolder{orig_holder.lambda};
            } else {
                return InjHolder{};
            }
        } else if constexpr (InjHolder::operation == operator_type::EXTRACT_REDUCER_RESULT) {
            return InjHolder{};
        } else if constexpr (InjHolder::operation == operator_type::EXTRACT_AGGREGATE_RESULT) {
            return InjHolder{};
        } else if constexpr (InjHolder::operation == operator_type::WHILE_CONDITION) {
            constexpr size_t orig_idx = count_non_injected_before<InjIdx>();
            auto& holder_data = orig.template get<orig_idx>();
            return InjHolder{holder_data.condition};
        } else if constexpr (InjHolder::operation == operator_type::AGGREGATE_PASSTHROUGH) {
            return InjHolder{};
        } else if constexpr (InjHolder::operation == operator_type::CLOSE_PASSTHROUGH) {
            return InjHolder{};
        } else if constexpr (InjHolder::operation == operator_type::CLOSE) {
            return InjHolder{};
        } else if constexpr (InjHolder::operation == operator_type::SPAWN_TABLE_INIT) {
            return InjHolder{};
        } else if constexpr (InjHolder::operation == operator_type::INIT_AGGREGATE_TABLE) {
            return InjHolder{};
        } else if constexpr (InjHolder::operation == operator_type::CARRY) {
            constexpr size_t orig_idx = count_non_injected_before<InjIdx>();
            auto& orig_holder = orig.template get<orig_idx>();
            return InjHolder{orig_holder.lambda};
        } else if constexpr (InjHolder::operation == operator_type::READD) {
            return InjHolder{};
        } else if constexpr (InjHolder::operation == operator_type::FRONTIER) {
            constexpr size_t orig_idx = count_non_injected_before<InjIdx>();
            auto& orig_holder = orig.template get<orig_idx>();
            return InjHolder{orig_holder.lambda, orig_holder.capacity_func};
        } else if constexpr (InjHolder::operation == operator_type::WAVE) {
            constexpr size_t orig_idx = count_non_injected_before<InjIdx>();
            auto& orig_holder = orig.template get<orig_idx>();
            return InjHolder{orig_holder.lambda, orig_holder.selector};
        } else if constexpr (InjHolder::operation == operator_type::UNWRAP_PRESENT
                             || InjHolder::operation == operator_type::WRAP_IN) {
            // Lambda-less; default-construct.
            return InjHolder{};
        } else if constexpr (InjHolder::operation == operator_type::UNWRAP_OR) {
            // unwrap_or carries its default value (no lambda). Forward it.
            constexpr size_t orig_idx = count_non_injected_before<InjIdx>();
            auto& orig_holder = orig.template get<orig_idx>();
            return InjHolder{orig_holder.default_value};
        } else {
            constexpr size_t orig_idx = count_non_injected_before<InjIdx>();
            auto& orig_holder = orig.template get<orig_idx>();
            return InjHolder{orig_holder.lambda};
        }
    }
    
    // Count non-injected holders before position InjIdx
    template<size_t InjIdx>
    static constexpr size_t count_non_injected_before() {
        if constexpr (InjIdx == 0) {
            return 0;
        } else {
            return count_impl<InjIdx>(std::make_index_sequence<InjIdx>{});
        }
    }
    
    template<size_t InjIdx, size_t... Is>
    static constexpr size_t count_impl(std::index_sequence<Is...>) {
        return (((TypeAt<Is, InjectedHolders...>::type::operation != operator_type::EXTRACT_REDUCER_RESULT &&
                  TypeAt<Is, InjectedHolders...>::type::operation != operator_type::EXTRACT_AGGREGATE_RESULT &&
                  TypeAt<Is, InjectedHolders...>::type::operation != operator_type::AGGREGATE_PASSTHROUGH &&
                  TypeAt<Is, InjectedHolders...>::type::operation != operator_type::CLOSE_PASSTHROUGH &&
                  !is_metadata_builder<typename TypeAt<Is, InjectedHolders...>::type>() &&
                  !is_aggregate_by_key_init_holder<typename TypeAt<Is, InjectedHolders...>::type>()) ? 1 : 0) + ...);
    }
    
    // Helper to detect metadata_builder_holder
    template<typename H>
    static constexpr bool is_metadata_builder() {
        if constexpr (requires { H::meta_type; H::slot_index; H::source_index; }) {
            return true;
        } else {
            return false;
        }
    }
    
    // Helper to detect aggregate_by_key initialization holders
    template<typename H>
    static constexpr bool is_aggregate_by_key_init_holder() {
        return H::operation == operator_type::SPAWN_TABLE_INIT ||
               H::operation == operator_type::INIT_AGGREGATE_TABLE;
    }
};

} // namespace andes

#endif // ANDES_METADATA_SEGMENTS_CUH
