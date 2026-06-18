#ifndef ANDES_BRANCH_WRAPPER_H
#define ANDES_BRANCH_WRAPPER_H

bool andes_init();
void andes_close();
void init_branch_allocator();
void cleanup_branch_allocator();

// Two-arm branch: even inputs take arm 0 (×10), odd inputs take arm 1 (+100).
// Submit `input`; returns the captured downstream result, or -1 on failure.
int test_branch_two_arms_even(int input);   // expects input*10 for even input
int test_branch_two_arms_odd(int input);    // expects input+100 for odd input

// Three-arm branch by sign: <0 → arm0 (negate), ==0 → arm1 (returns 42),
// >0 → arm2 (×2). Returns the captured result.
int test_branch_three_arms(int input);

#endif // ANDES_BRANCH_WRAPPER_H
