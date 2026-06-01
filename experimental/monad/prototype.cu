// Prototype: verify the monad-traits type plumbing flows correctly through a
// chained `lift`. Three things we want to prove out:
//
//   1. is_monadic_v / is_monad_plus_v detection works at the type level.
//   2. lift(f) ∘ lift(g) composes; type-changing (T -> U) propagates.
//   3. A flow-shaped template can auto-route based on argpack — if the
//      element type is monadic, the chain's internal element type is the
//      unwrapped value_type, and the resulting lifted functor is what gets
//      stored.
//
// Build (on the GPU host):
//   nvcc -std=c++20 --extended-lambda -arch=sm_90 \
//        experimental/monad/prototype.cu -o /tmp/monad_prototype
//   /tmp/monad_prototype
//
// Host-only sanity build (g++):
//   g++ -std=c++20 -x c++ experimental/monad/prototype.cu -o /tmp/monad_prototype_host
//   /tmp/monad_prototype_host
// (the host build skips the __global__ kernel section but exercises the same
// type plumbing on CPU.)

#include "monad_traits.cuh"

#include <cassert>
#include <cstdio>
#include <type_traits>

using namespace andes::experimental;

// ---------------------------------------------------------------------------
// (1) Detection traits.
// ---------------------------------------------------------------------------

static_assert(is_monadic_v<Maybe<int>>);
static_assert(is_monadic_v<Maybe<float>>);
static_assert(!is_monadic_v<int>);
static_assert(!is_monadic_v<float>);

static_assert(is_monad_plus_v<Maybe<int>>);
static_assert(!is_monad_plus_v<int>);

// ---------------------------------------------------------------------------
// (2) MiniFlow: simulates what Andes's Flow would do at construction time.
//
// Given an element type T:
//   - If T is monadic, the chain operates on value_type and every functor
//     is wrapped in `lift<T>`.
//   - Otherwise the chain operates on T directly.
//
// The point is: the user just writes `flow(executor, input)`; nothing
// changes at the call site. Monadic input is detected from the argpack.
// ---------------------------------------------------------------------------

// Element type each user-supplied functor sees. Unwrapped value_type for
// monadic T, identity otherwise. Done as a partial specialization so we
// don't speculatively access value_type on a non-monadic branch.
template <typename T, bool = is_monadic_v<T>>
struct flow_element_type             { using type = T; };
template <typename T>
struct flow_element_type<T, true>    { using type = typename monad_traits<T>::value_type; };

template <typename T>
struct MiniFlow {
    static constexpr bool is_monadic = is_monadic_v<T>;
    using element_t = typename flow_element_type<T>::type;

    // Functor type as stored in the holder chain. For monadic flows we
    // store the lifted closure (M<T> -> M<U>); otherwise the raw functor.
    template <typename F>
    static auto wrap(F f) {
        if constexpr (is_monadic) return lift<T>(std::move(f));
        else                      return f;
    }
};

// ---------------------------------------------------------------------------
// (3) Sanity: chained lift, type changes, skip-on-empty.
// ---------------------------------------------------------------------------

template <typename F1, typename F2>
struct Composed {
    F1 f1; F2 f2;
    template <typename X>
    auto operator()(X const& x) const { return f2(f1(x)); }
};
template <typename F1, typename F2>
Composed<F1, F2> compose(F1 f1, F2 f2) { return {std::move(f1), std::move(f2)}; }

static void run_host_checks() {
    // (a) Plain-T flow: wrap() is identity.
    {
        using Flow = MiniFlow<int>;
        static_assert(!Flow::is_monadic);
        static_assert(std::is_same_v<Flow::element_t, int>);
        auto f = Flow::wrap([](int x) { return x + 1; });
        assert(f(5) == 6);
    }

    // (b) Monadic flow: wrap() lifts.
    {
        using M    = Maybe<int>;
        using Flow = MiniFlow<M>;
        static_assert(Flow::is_monadic);
        static_assert(std::is_same_v<Flow::element_t, int>);

        auto inc    = Flow::wrap([](int x) { return x + 1; });
        auto dbl    = Flow::wrap([](int x) { return x * 2; });
        auto chain  = compose(inc, dbl);

        // (5+1)*2 = 12
        auto r1 = chain(M{5});
        assert(r1.has_value() && *r1 == 12);

        // Empty propagates.
        auto r2 = chain(M{});
        assert(!r2.has_value());
    }

    // (c) Type-changing lift: int -> float through Maybe.
    {
        using M    = Maybe<int>;
        using Flow = MiniFlow<M>;
        auto half_f = Flow::wrap([](int x) { return float(x) / 2.0f; });

        auto r = half_f(M{6});
        // The lifted functor returns Maybe<float>, even though the input is Maybe<int>.
        static_assert(std::is_same_v<decltype(r), Maybe<float>>);
        assert(r.has_value() && *r == 3.0f);

        auto r_empty = half_f(M{});
        assert(!r_empty.has_value());
    }

    std::puts("host checks: ok");
}

// ---------------------------------------------------------------------------
// (4) Device kernel: same chain runs unchanged on GPU.
// ---------------------------------------------------------------------------

#ifdef __CUDACC__
struct AddOne   { __host__ __device__ int operator()(int x) const { return x + 1; } };
struct Doubler  { __host__ __device__ int operator()(int x) const { return x * 2; } };

__global__ void exercise_kernel(Maybe<int> const* in, Maybe<int>* out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    using M = Maybe<int>;
    auto inc = lift<M>(AddOne{});
    auto dbl = lift<M>(Doubler{});

    out[tid] = dbl(inc(in[tid]));
}

static void run_device_check() {
    constexpr int N = 4;
    Maybe<int> h_in[N]  = { Maybe<int>{5}, Maybe<int>{}, Maybe<int>{10}, Maybe<int>{} };
    Maybe<int> h_out[N] = {};

    Maybe<int> *d_in = nullptr, *d_out = nullptr;
    cudaMalloc(&d_in,  sizeof(h_in));
    cudaMalloc(&d_out, sizeof(h_out));
    cudaMemcpy(d_in, h_in, sizeof(h_in), cudaMemcpyHostToDevice);

    exercise_kernel<<<1, N>>>(d_in, d_out, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);
    cudaFree(d_in);
    cudaFree(d_out);

    // Expected: (5+1)*2=12, empty, (10+1)*2=22, empty.
    assert( h_out[0].has_value() && *h_out[0] == 12);
    assert(!h_out[1].has_value());
    assert( h_out[2].has_value() && *h_out[2] == 22);
    assert(!h_out[3].has_value());

    std::puts("device checks: ok");
}
#endif

int main() {
    run_host_checks();
#ifdef __CUDACC__
    run_device_check();
#endif
    return 0;
}
