// Negative-compile test: close() on an empty flow (no preceding operation).
// Expected behavior: the static_assert in flow::close() fires at compile time —
//   "close() needs at least one preceding operation ..."
//
// Gated behind ANDES_BUILD_NEGATIVE_COMPILE so a normal build still succeeds.
// The validation job builds this target and asserts it FAILS to compile.
#include <andes/andes.cuh>
#include <andes/utils/global_allocator.cuh>
#include <cstdio>

using ExecutorT = andes::Executor<andes::GpuTaskBase*>;

int main() {
    andes::init_global_allocator(8ULL << 30, 42, false);
    auto* exec = ExecutorT::generate_on_device(10, 1000, 100, 64);

    // close() with no preceding op — must NOT compile.
    auto f = andes::flow(exec).close();

    (void)f;
    std::printf("BUG: this line should be unreachable — static_assert should have fired\n");
    return 1;
}
