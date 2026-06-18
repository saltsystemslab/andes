// flow_dump_wrapper.cu — exercises flow::dump() / FinalizedFlow::dump().
//
// dump() is pure host C++ over the compile-time holder chain; it never
// touches the executor or the device. We therefore build flows against a
// null executor pointer (never dereferenced) and render the DOT into a
// caller-provided buffer. No GPU work runs in these tests.

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task.cuh>
#include <andes/core/task_path.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/dims.cuh>

#include "flow_dump_wrapper.h"

#include <cstring>
#include <sstream>
#include <string>

using namespace andes;

using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

// ── Test functors (explicit return types per project rule) ──────────────
struct AddOne {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int x) const { return wrap(x + 1); }
};

struct MulTwo {
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx&, int x) const { return wrap(x * 2); }
};

struct IsEven {
    template<typename Ctx>
    __device__ bool operator()(Ctx&, int x) const { return (x % 2) == 0; }
};

// Minimal valid reducer: has get_result() so is_andes_reducer_v is true, and
// no identity/combine/commit statics so it does NOT take the fast path
// (keeps the chain shape simple — one REDUCE op).
struct SumReducer {
    int acc = 0;
    template<typename Ctx>
    __device__ void operator()(Ctx&, int x) { acc += x; }
    __device__ int get_result() const { return acc; }
};

struct ForEachN {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, int n) const { return DIMS<1>(n); }
};

// ── Fixture lifecycle (no allocator needed for host-only dump) ──────────
bool andes_init() { return true; }
void andes_close() {}
void init_flow_dump_allocator() {}
void cleanup_flow_dump_allocator() {}

// ── Helper: copy a std::string into the caller buffer, NUL-terminated ───
static std::size_t emit(const std::string& s, char* buf, std::size_t cap) {
    if (!buf || cap == 0) return 0;
    std::size_t n = s.size();
    if (n >= cap) n = cap - 1;   // leave room for NUL
    std::memcpy(buf, s.data(), n);
    buf[n] = '\0';
    return n;
}

std::size_t dump_transform_filter_reduce(char* buf, std::size_t cap) {
    TestExecutor* exec = nullptr;   // never dereferenced by dump()
    auto f = flow(exec)
        .transform(AddOne{})
        .filter(IsEven{})
        .transform(MulTwo{})
        .reduce(SumReducer{});
    std::ostringstream os;
    f.dump(os, "tfr");
    return emit(os.str(), buf, cap);
}

std::size_t dump_two_fused_transforms(char* buf, std::size_t cap) {
    TestExecutor* exec = nullptr;
    auto f = flow(exec)
        .transform(AddOne{})
        .transform(MulTwo{});
    std::ostringstream os;
    f.dump(os, "two_fused");
    return emit(os.str(), buf, cap);
}

std::size_t dump_single_for_each(char* buf, std::size_t cap) {
    TestExecutor* exec = nullptr;
    auto f = flow(exec).for_each(ForEachN{});
    std::ostringstream os;
    f.dump(os, "single_fe");
    return emit(os.str(), buf, cap);
}

std::size_t dump_empty_flow(char* buf, std::size_t cap) {
    TestExecutor* exec = nullptr;
    auto f = flow(exec);
    std::ostringstream os;
    f.dump(os, "empty");
    return emit(os.str(), buf, cap);
}

std::size_t dump_finalized_flow(char* buf, std::size_t cap) {
    TestExecutor* exec = nullptr;
    auto f = flow(exec)
        .transform(AddOne{})
        .transform(MulTwo{});
    auto finalized = f.finalize_with_result();
    std::ostringstream os;
    finalized.dump(os, "finalized");
    return emit(os.str(), buf, cap);
}
