#ifndef MULTI_WAVE_WRAPPER_H
#define MULTI_WAVE_WRAPPER_H

void ensure_allocator_multi_wave();

// .wave(A, a_sel, B, b_sel): fixed A -> B cycle over 100 phases (several
// 32-phase batches); non-commuting updates check the order element by element.
int test_multi_wave_cycle_order();

// Three-function cycle A -> C -> B.
int test_multi_wave_three_function_cycle();

// .wave(wave_phases(A, B), schedule): the schedule picks each phase (A, A, B, ...).
int test_multi_wave_schedule_picks();

// wave_sync schedule that decides from a counter the phases increment: must stop
// exactly at the target (only true if each decision sees the previous phase).
int test_multi_wave_sync_reads_phase_output();

// The continuation after a multi-function wave receives the post-termination args.
int test_multi_wave_continuation_gets_final_args();

#endif
