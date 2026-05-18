#ifndef WAVE_IN_WHILE_LOOP_WRAPPER_H
#define WAVE_IN_WHILE_LOOP_WRAPPER_H

void ensure_allocator_wave_in_while_loop();

// Body is `flow.transform(Bump).wave(F, wave_sync(S))` — the minimal
// reproducer from docs/andes-wave-while-loop-patch.md. Before the fix this
// trips the "Holder Queue must drain at least one task" assertion under
// ANDES_DEBUG (and hangs/segfaults otherwise).
int test_transform_then_wave_body();

// Sync wave with a selector that returns N > 0 several times before
// returning 0 — exercises the relaunch path before final termination.
int test_wave_multiple_relaunches_body();

// Light (non-sync) selector terminal in body — different dispatch path
// inside wave_kernel than the sync mode.
int test_light_selector_wave_body();

// Static-wrapped selector (wave_static): exercises the wave_static_kernel
// template instantiation chain, including its recursive self-launch.
int test_static_selector_wave_body();

#endif
