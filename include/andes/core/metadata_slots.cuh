/**
 * @file metadata_slots.cuh
 * @brief Compile-time metadata slot assignment for operations
 * 
 * Computes metadata slot indices at compile time for operations that need
 * metadata (FOR_EACH, AGGREGATE). Enables efficient metadata management
 * without runtime overhead.
 */

#ifndef ANDES_METADATA_SLOTS_CUH
#define ANDES_METADATA_SLOTS_CUH

#include <andes/core/flow.cuh>

namespace andes {

/**
 * @brief Compile-time metadata slot assignment for holder chains
 * 
 * Recursively assigns slot indices to operations that need metadata.
 * Provides O(1) compile-time lookup of slot indices.
 * 
 * @tparam HolderChain Chain of operation holders
 * @tparam Index Current position in the chain
 */
template<typename HolderChain, size_t Index = 0>
struct MetadataSlotAssigner {
    static constexpr size_t current_slot = 0;   ///< Slot index for current holder
    static constexpr size_t total_slots = 0;    ///< Total slots needed
    
    /**
     * @brief Get slot index for a holder at given position
     * 
     * @param holder_index Position in holder chain
     * @return Slot index, or -1 if holder doesn't need metadata
     */
    static constexpr int get_slot(size_t holder_index) {
        return -1;
    }
};

/**
 * @brief Specialization for non-empty holder chains
 * 
 * @tparam Holder Current holder type
 * @tparam Rest Remaining holder types
 * @tparam Index Current position
 */
template<typename Holder, typename... Rest, size_t Index>
struct MetadataSlotAssigner<HolderChain<Holder, Rest...>, Index> {
private:
    using holder_type = Holder;
    using next_assigner = MetadataSlotAssigner<HolderChain<Rest...>, Index + 1>;
    
    /// Check if this holder needs metadata
    static constexpr bool needs_metadata =
        holder_type::operation == operator_type::FOR_EACH ||
        holder_type::operation == operator_type::AGGREGATE ||
        holder_type::operation == operator_type::SCAN ||
        holder_type::operation == operator_type::PARTITION;
    
public:
    static constexpr size_t current_slot = needs_metadata ? 1 : 0;
    static constexpr size_t total_slots = current_slot + next_assigner::total_slots;
    
    static constexpr int get_slot(size_t holder_index) {
        if (holder_index == Index) {
            return needs_metadata ? 0 : -1;
        } else if (holder_index > Index) {
            int next_slot = next_assigner::get_slot(holder_index);
            return (next_slot >= 0 && needs_metadata) ? (next_slot + 1) : next_slot;
        }
        return -1;
    }
};

/**
 * @brief Get total metadata slots needed for a holder chain
 * 
 * @tparam HolderChain Chain of operation holders
 * @return Number of metadata slots required
 */
template<typename HolderChain>
constexpr size_t get_total_metadata_slots() {
    return MetadataSlotAssigner<HolderChain>::total_slots;
}

/**
 * @brief Get metadata slot index for a specific holder
 * 
 * @tparam HolderChain Chain of operation holders
 * @param holder_index Position of holder in chain
 * @return Slot index, or -1 if holder doesn't need metadata
 */
template<typename HolderChain>
constexpr int get_metadata_slot(size_t holder_index) {
    return MetadataSlotAssigner<HolderChain>::get_slot(holder_index);
}

} // namespace andes

#endif // ANDES_METADATA_SLOTS_CUH
