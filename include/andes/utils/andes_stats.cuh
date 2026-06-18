#ifndef ANDES_STATS_CUH
#define ANDES_STATS_CUH

#ifndef ANDES_STATS_MAX_ROUNDS
#define ANDES_STATS_MAX_ROUNDS 4096
#endif

// ANDES_WORKSPAN (Cilkscale-style work/span analyzer, see
// docs/design/work-span-analyzer.md) reuses the per-round ring buffer,
// stats_rounds, and stats_round_clock from ANDES_STATS, so it implies
// ANDES_STATS. Turning on the analyzer turns on stats.
#if defined(ANDES_WORKSPAN) && !defined(ANDES_STATS)
#define ANDES_STATS
#endif

#ifdef ANDES_STATS
#define ANDES_STATS_INC(field) atomicAdd(&executor->field, 1ULL)
#define ANDES_STATS_ADD(field, val) atomicAdd(&executor->field, (unsigned long long)(val))
#else
#define ANDES_STATS_INC(field) ((void)0)
#define ANDES_STATS_ADD(field, val) ((void)0)
#endif

// Work/span accumulation. ws_total_work is a device-global executor field;
// the per-round arrays are committed by the controller thread. All no-ops
// unless ANDES_WORKSPAN is defined.
#ifdef ANDES_WORKSPAN
#define ANDES_WORKSPAN_ADD_TOTAL_WORK(val) atomicAdd(&executor->ws_total_work, (unsigned long long)(val))
#else
#define ANDES_WORKSPAN_ADD_TOTAL_WORK(val) ((void)0)
#endif

#endif
