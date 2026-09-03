// ANDES_PHASE_PROFILE -- named on-device clock64 phase timers for CDP
// tail-launched work that NSight Compute can't see. Build with
// -DANDES_PHASE_PROFILE=ON to activate; otherwise the scopes compile out and
// the report is a no-op.
//
//   cmake -B build -DANDES_PHASE_PROFILE=ON ... && cmake --build build --target phase_profile_demo
//   ./build/examples/phase_profile_demo
#include <andes/andes.cuh>
#include <andes/utils/device_buffer.cuh>
#include <andes/utils/phase_profile.cuh>
#include <cstdio>
#include <vector>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

struct GenRange {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, int n) const { return DIMS<1>((uint32_t)n); }
};

// Two phases of *data-dependent* work (dependent loads through `data`, so the
// compiler can't constant-fold or hoist them out of the timed scopes). Phase 1
// does 4x the iterations of phase 0, so the report should show it dominating.
struct TwoPhaseWork {
    const int* data;
    int sz;
    template<typename Ctx>
    __device__ CudaTuple<unsigned long long> operator()(Ctx& ctx, int n) const {
        unsigned long long acc = 1;
        {
            ANDES_PHASE_SCOPE(0);                              // phase 0: "gather"
            for (int i = 0; i < 256; ++i)
                acc += (unsigned long long)data[(acc + i) % sz];
        }
        {
            ANDES_PHASE_SCOPE(1);                              // phase 1: "mix" (4x)
            for (int i = 0; i < 1024; ++i)
                acc ^= ((unsigned long long)data[(acc ^ i) % sz] << 1) + (unsigned)i;
        }
        return wrap(acc);
    }
};

int main() {
    scoped_runtime rt(8ULL << 30);
    auto* exec = Exec::builder().build();
    if (!exec) { std::printf("executor build failed\n"); return 1; }

    // Runtime data so the timed loops can't be optimized away.
    const int sz = 4096;
    std::vector<int> host(sz);
    for (int i = 0; i < sz; ++i) host[i] = (i * 2654435761u) & 0xffff;
    auto d = to_device(host);

    andes::phase_profile_reset();

    const int n = 4096;
    unsigned long long total = flow(exec)
        .for_each(GenRange{})
        .transform(TwoPhaseWork{d.data(), sz})
        .reduce(sum_reducer<unsigned long long>())
        .finalize_with_result()
        .run(n);

    std::printf("ran %d tasks, acc sum = %llu\n", n, total);

    const char* names[] = {"gather", "mix"};
    andes::phase_profile_report(names);
    // With -DANDES_PHASE_PROFILE=ON, phase 1 (mix) should dominate; without it,
    // the report is empty (counters compiled out, zero cost).
    return 0;
}
