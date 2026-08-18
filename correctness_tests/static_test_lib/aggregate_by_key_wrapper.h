#ifndef AGGREGATE_BY_KEY_WRAPPER_H
#define AGGREGATE_BY_KEY_WRAPPER_H

extern "C" {
    int test_abk_basic_10_keys();
    int test_abk_single_key();
    int test_abk_all_same_key();
    int test_abk_large_table_sparse_keys();
    int test_abk_max_capacity_filled();
    int test_abk_duplicate_keys_multiple_values();
    int test_abk_with_filter_and_reduce();
    int test_abk_with_preceding_filter();
    int test_abk_terminal_with_result();
    int test_abk_terminal_finalize();
    int test_abk_high_collision();
    int test_abk_with_args();
    int test_abk_uint64_keys();
    int test_abk_float_values();
    int test_abk_with_multi_args();
    int test_abk_uint64_key_with_args();
    int test_abk_tuple_value_type();
    int test_abk_large_n_values();
    int test_abk_large_n_keys();
    int test_abk_large_n_rehash_growth();  // forces on-device table resize
}

#endif // AGGREGATE_BY_KEY_WRAPPER_H
