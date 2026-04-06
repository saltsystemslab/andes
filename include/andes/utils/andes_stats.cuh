#ifndef ANDES_STATS_CUH
#define ANDES_STATS_CUH

#ifdef ANDES_STATS
#define ANDES_STATS_INC(field) atomicAdd(&executor->field, 1ULL)
#else
#define ANDES_STATS_INC(field) ((void)0)
#endif

#endif
