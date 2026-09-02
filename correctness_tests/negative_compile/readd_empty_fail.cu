// Negative-compile test: readd() on an empty flow (no preceding carry()).
// Expected behavior: the static_assert in flow::readd() fires at compile time —
//   "readd() needs a preceding carry() to retrieve stashed args from."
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

    // readd() with no preceding carry() — must NOT compile.
    auto f = andes::flow(exec).readd();

    (void)f;
    std::printf("BUG: this line should be unreachable — static_assert should have fired\n");
    return 1;
}
