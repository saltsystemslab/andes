#ifndef CARRY_READD_WRAPPER_H
#define CARRY_READD_WRAPPER_H

extern "C" {
    int test_carry_readd_basic();
    int test_carry_readd_with_for_each();
    int test_carry_readd_with_reduce();
    int test_multiple_carry_readd();
    int test_carry_for_each_reduce_readd_carry_for_each_close_readd();
}

#endif // CARRY_READD_WRAPPER_H
