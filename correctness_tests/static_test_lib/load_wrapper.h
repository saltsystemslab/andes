#ifndef ANDES_LOAD_WRAPPER_H
#define ANDES_LOAD_WRAPPER_H

#include <cstdint>

extern "C" {
    // Native mid-flow .load(fn): MakeJob -> for_each(SpawnJob) ->
    // CopyJobSpan.block<256> -> close().block<256>; consumer sums the
    // device_span and global_frees it. Verifies the loaded buffer matches.
    void test_load_native_buffer(int* result);

    // .load() as a non-first op (transform precedes it). Same verification.
    void test_load_native_in_chain(int* result);

    // andes::load_object scalar API + cross-flow future: a dependent flow
    // consumes the SubmissionHandle and returns the loaded value.
    void test_load_object_scalar(int* result);

    // andes::load_buffer API: verify the freshly-allocated device buffer holds
    // the source data by copying it back to the host.
    void test_load_buffer_copies_correctly(int* result);

    // andes::load_buffer future feeding a dependent for_each -> reduce flow.
    void test_load_buffer_feeds_dependent(int* result);

    // block_size > 1 inline first group: .transform().block<256>()
    // .for_each().block<256>() runs inline at submit; verify the result.
    void test_load_block_inline_first_group(int* result);

    // Native .load() of a mixed-layout POD struct (int/float/uint64/array
    // member) array; consumer reduces a derived field sum via
    // finalize_with_result. Verifies T is not constrained to scalars.
    void test_load_struct_native(int* result);

    // load_object of a struct + cross-flow future: a dependent flow extracts a
    // field from the loaded object.
    void test_load_object_struct(int* result);

    // load_buffer of a struct array; verify the device buffer field-by-field
    // against the source (exact, since the copy is bitwise).
    void test_load_buffer_struct(int* result);

    // load_buffer of a wide scalar (double) to confirm element width
    // independence.
    void test_load_buffer_double(int* result);
}

#endif // ANDES_LOAD_WRAPPER_H
