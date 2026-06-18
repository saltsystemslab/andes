#ifndef ANDES_FLOW_DUMP_WRAPPER_H
#define ANDES_FLOW_DUMP_WRAPPER_H

#include <cstddef>

// Standard test-fixture lifecycle hooks (no GPU work needed for dump tests,
// but kept for parity with the other test suites' fixtures).
bool andes_init();
void andes_close();
void init_flow_dump_allocator();
void cleanup_flow_dump_allocator();

// Fill `buf` (capacity `cap`) with the GraphViz DOT dump of a representative
// flow and NUL-terminate. Returns the number of bytes written (excluding the
// NUL), or 0 on failure. The GTest file does substring assertions on the
// result. Each function builds a different chain shape.

// flow(exec).transform(AddOne).filter(IsEven).transform(MulTwo).reduce(Sum)
std::size_t dump_transform_filter_reduce(char* buf, std::size_t cap);

// flow(exec).transform(AddOne).transform(MulTwo)  — two adjacent fusables
std::size_t dump_two_fused_transforms(char* buf, std::size_t cap);

// flow(exec).for_each(...)  — a single non-fusable op (no cluster expected)
std::size_t dump_single_for_each(char* buf, std::size_t cap);

// empty flow(exec)
std::size_t dump_empty_flow(char* buf, std::size_t cap);

// dump via finalize_with_result().dump(...) to exercise the FinalizedFlow path
std::size_t dump_finalized_flow(char* buf, std::size_t cap);

#endif // ANDES_FLOW_DUMP_WRAPPER_H
