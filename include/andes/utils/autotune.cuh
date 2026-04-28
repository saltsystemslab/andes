#ifndef ANDES_AUTOTUNE_CUH
#define ANDES_AUTOTUNE_CUH

// Resolve block size for a given step index.
// If ANDES_TUNE_STEP_<N>_BLOCK is defined, use it; otherwise use the default.
// Supports up to 32 tunable steps.

#ifndef ANDES_TUNE_STEP_0_BLOCK
#define ANDES_TUNE_STEP_0_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_1_BLOCK
#define ANDES_TUNE_STEP_1_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_2_BLOCK
#define ANDES_TUNE_STEP_2_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_3_BLOCK
#define ANDES_TUNE_STEP_3_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_4_BLOCK
#define ANDES_TUNE_STEP_4_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_5_BLOCK
#define ANDES_TUNE_STEP_5_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_6_BLOCK
#define ANDES_TUNE_STEP_6_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_7_BLOCK
#define ANDES_TUNE_STEP_7_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_8_BLOCK
#define ANDES_TUNE_STEP_8_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_9_BLOCK
#define ANDES_TUNE_STEP_9_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_10_BLOCK
#define ANDES_TUNE_STEP_10_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_11_BLOCK
#define ANDES_TUNE_STEP_11_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_12_BLOCK
#define ANDES_TUNE_STEP_12_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_13_BLOCK
#define ANDES_TUNE_STEP_13_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_14_BLOCK
#define ANDES_TUNE_STEP_14_BLOCK 0
#endif
#ifndef ANDES_TUNE_STEP_15_BLOCK
#define ANDES_TUNE_STEP_15_BLOCK 0
#endif

namespace andes {

// Lookup table: returns the macro override for step N, or 0 if not set.
constexpr uint32_t autotune_block_for_step(uint32_t step) {
    constexpr uint32_t table[] = {
        ANDES_TUNE_STEP_0_BLOCK,  ANDES_TUNE_STEP_1_BLOCK,
        ANDES_TUNE_STEP_2_BLOCK,  ANDES_TUNE_STEP_3_BLOCK,
        ANDES_TUNE_STEP_4_BLOCK,  ANDES_TUNE_STEP_5_BLOCK,
        ANDES_TUNE_STEP_6_BLOCK,  ANDES_TUNE_STEP_7_BLOCK,
        ANDES_TUNE_STEP_8_BLOCK,  ANDES_TUNE_STEP_9_BLOCK,
        ANDES_TUNE_STEP_10_BLOCK, ANDES_TUNE_STEP_11_BLOCK,
        ANDES_TUNE_STEP_12_BLOCK, ANDES_TUNE_STEP_13_BLOCK,
        ANDES_TUNE_STEP_14_BLOCK, ANDES_TUNE_STEP_15_BLOCK,
    };
    return (step < 16) ? table[step] : 0;
}

// Resolve: if macro override is set (non-zero), use it; otherwise use default.
template<uint32_t StepIndex, uint32_t DefaultBlock, uint32_t MinBlock, uint32_t MaxBlock>
struct ResolveBlockSize {
    static constexpr uint32_t override_val = autotune_block_for_step(StepIndex);
    static constexpr uint32_t value = (override_val != 0) ? override_val : DefaultBlock;
    static_assert(value >= MinBlock && value <= MaxBlock,
        "ANDES_TUNE_STEP_N_BLOCK value is outside the block_range bounds. "
        "Note: max is capped at ExecutorBlockSize.");
};

} // namespace andes

#endif // ANDES_AUTOTUNE_CUH
