// Bundle-then-wrap (Case A) end-to-end demo: a sensor pipeline where each
// reading also carries its sensor id and timestamp. The whole record is
// wrapped in `Maybe<Sample>` — if the reading is missing, the entire record
// is absent. User lambdas see `Sample const&`, never `Maybe<Sample>`.
//
// Exercises:
//   (1) implicit lift on monadic argpack
//   (2) fmap-style transform (T -> U)
//   (3) bind-style transform (T -> M<U>) — auto-detected, no double-wrap
//   (4) filter on a MonadPlus monad
//   (5) unwrap_present exit operator
//   (6) plain transform/reduce on the post-exit Flow<T>
//   (7) monadic reduce with poison-on-empty semantics
//   (8) wrap_in<M>() re-entry
//
// Build (CUDA host on GPU host):
//   nvcc -std=c++20 --extended-lambda -arch=sm_90 \
//        experimental/monad/bundle_prototype.cu -o /tmp/bundle_prototype
//   /tmp/bundle_prototype
//
// Host-only (faster iteration):
//   g++ -std=c++20 -x c++ experimental/monad/bundle_prototype.cu \
//       -o /tmp/bundle_prototype_host
//   /tmp/bundle_prototype_host

#include "mini_flow.cuh"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <type_traits>

using namespace andes::experimental;

// ---------------------------------------------------------------------------
// The bundled value. Everything per-record lives here — reading + aux data.
// ---------------------------------------------------------------------------
struct Sample {
    int      reading;
    int      sensor_id;
    uint64_t ts;
};

// ---------------------------------------------------------------------------
// Test (1) — fmap-style chain on Maybe<Sample>. User functor stays pure;
// aux fields ride through bind unchanged.
// ---------------------------------------------------------------------------
static void test_fmap_chain() {
    std::vector<Maybe<Sample>> in = {
        Maybe<Sample>{Sample{ 5, 100, 1000}},
        Maybe<Sample>{},                       // missing
        Maybe<Sample>{Sample{-3, 101, 1001}},  // negative, will filter out
        Maybe<Sample>{Sample{10, 102, 1002}},
        Maybe<Sample>{Sample{ 7, 103, 1003}},
    };

    auto out = flow(in)
        // (1) lift detected from Maybe<Sample> input.
        // (2) fmap-style: returns Sample, gets wrapped to Maybe<Sample>.
        .transform([](Sample const& s) {
            return Sample{s.reading * 2, s.sensor_id, s.ts};
        })
        // (4) filter on MonadPlus; sees Sample.
        .filter([](Sample const& s) { return s.reading > 0; })
        // (5) exit: Maybe<Sample> -> Sample, drops empties.
        .unwrap_present();

    // Expected: doubled then >0:  5→10, -3→-6 dropped, 10→20, 7→14
    assert(out.data.size() == 3);
    assert(out.data[0].reading == 10 && out.data[0].sensor_id == 100);
    assert(out.data[1].reading == 20 && out.data[1].sensor_id == 102);
    assert(out.data[2].reading == 14 && out.data[2].sensor_id == 103);

    // (6) post-exit, plain transform + reduce.
    auto sum = flow(in)
        .transform([](Sample const& s) {
            return Sample{s.reading * 2, s.sensor_id, s.ts};
        })
        .filter([](Sample const& s) { return s.reading > 0; })
        .unwrap_present()
        .transform([](Sample const& s) { return s.reading + 1; })
        .reduce(std::plus<int>{}, 0);

    // 10+1, 20+1, 14+1 = 11+21+15 = 47
    assert(sum == 47);

    std::puts("fmap chain: ok");
}

// ---------------------------------------------------------------------------
// Test (3) — bind-style transform. User functor returns Maybe<Sample>
// directly; the operator must NOT pure-wrap it (would yield Maybe<Maybe<...>>).
// ---------------------------------------------------------------------------
static void test_bind_dispatch() {
    std::vector<Maybe<Sample>> in = {
        Maybe<Sample>{Sample{ 5, 100, 1000}},
        Maybe<Sample>{Sample{ 0, 101, 1001}},   // zero → user fn returns empty
        Maybe<Sample>{Sample{10, 102, 1002}},
        Maybe<Sample>{},                        // already empty
    };

    // The user functor returns Maybe<Sample> — fmap-detect should route to
    // true bind here. The result type stays Flow<Maybe<Sample>>, NOT
    // Flow<Maybe<Maybe<Sample>>>.
    auto out = flow(in).transform([](Sample const& s) -> Maybe<Sample> {
        if (s.reading == 0) return Maybe<Sample>{};      // explicit reject
        return Maybe<Sample>{Sample{s.reading * s.reading, s.sensor_id, s.ts}};
    });

    // Compile-time proof: bind path was taken; element type didn't double-wrap.
    static_assert(std::is_same_v<
        std::remove_cv_t<std::remove_reference_t<decltype(out.data[0])>>,
        Maybe<Sample>>);

    assert(out.data.size() == 4);
    assert( out.data[0].has_value() && (*out.data[0]).reading == 25);
    assert(!out.data[1].has_value());   // explicit empty from user fn
    assert( out.data[2].has_value() && (*out.data[2]).reading == 100);
    assert(!out.data[3].has_value());   // empty propagated through bind

    std::puts("bind dispatch: ok");
}

// ---------------------------------------------------------------------------
// Test (7) — monadic reduce with poison-on-empty.
// ---------------------------------------------------------------------------
static void test_monadic_reduce_poison() {
    // No empties: monadic reduce gives Maybe<int>{sum}.
    {
        std::vector<Maybe<int>> in = {
            Maybe<int>{1}, Maybe<int>{2}, Maybe<int>{3}, Maybe<int>{4}};
        auto result = flow(in).reduce(std::plus<int>{}, Maybe<int>{0});
        static_assert(std::is_same_v<decltype(result), Maybe<int>>);
        assert(result.has_value() && *result == 10);
    }

    // With one empty: poison → Maybe<int>{}.
    {
        std::vector<Maybe<int>> in = {
            Maybe<int>{1}, Maybe<int>{}, Maybe<int>{3}};
        auto poisoned = flow(in).reduce(std::plus<int>{}, Maybe<int>{0});
        assert(!poisoned.has_value());
    }

    // Skip-empty: explicit pre-exit.
    {
        std::vector<Maybe<int>> in = {
            Maybe<int>{1}, Maybe<int>{}, Maybe<int>{3}};
        auto skipped = flow(in).unwrap_present().reduce(std::plus<int>{}, 0);
        static_assert(std::is_same_v<decltype(skipped), int>);
        assert(skipped == 4);
    }

    std::puts("monadic reduce: ok");
}

// ---------------------------------------------------------------------------
// Test (8) — wrap_in<M>() re-entry on a plain flow.
// ---------------------------------------------------------------------------
static void test_wrap_in() {
    std::vector<int> xs = {1, 2, 3};
    auto wrapped = flow(xs).wrap_in<Maybe>();
    // Now Flow<Maybe<int>>. Subsequent transform lifts.
    auto out = wrapped.transform([](int x) { return x * 10; }).unwrap_present();
    assert(out.data.size() == 3);
    assert(out.data[0] == 10 && out.data[1] == 20 && out.data[2] == 30);
    std::puts("wrap_in: ok");
}

// ---------------------------------------------------------------------------
// Test (4) — filter SFINAE: a non-MonadPlus monad. Expected<T,E> has no
// canonical zero. Specialize monad_traits but NOT monad_plus_traits, then
// verify that the trait splits work and filter would fail to compile.
//
// Specializations must live in the same namespace as the trait — re-open it.
// ---------------------------------------------------------------------------
template <typename T, typename E>
struct Expected {
    T value{}; E error{}; bool ok{false};
};

// Specializations must live in the trait's namespace.
namespace andes::experimental {
template <typename T, typename E>
struct monad_traits<::Expected<T, E>> {
    using value_type = T;
    template <typename U> using rebind = Expected<U, E>;

    static Expected<T, E> pure(T v) { return {v, {}, true}; }
    template <typename F>
    static auto bind(Expected<T, E> const& m, F&& f) {
        using R = decltype(std::forward<F>(f)(std::declval<T const&>()));
        if (m.ok) return std::forward<F>(f)(m.value);
        return R{};   // propagate by zero-construct — prototype simplification.
    }
};
}  // namespace andes::experimental

static void test_expected_no_filter() {
    using ExpT = Expected<int, const char*>;
    static_assert( is_monadic_v<ExpT>);
    static_assert(!is_monad_plus_v<ExpT>);
    // The static_assert in MiniFlow::filter would fire if we called it on a
    // Flow<Expected<...>>. Documenting via the trait check; uncommenting the
    // line below should produce the SFINAE/static_assert error message:
    // flow(std::vector<Expected<int, const char*>>{}).filter([](int){ return true; });
    std::puts("expected no-filter: ok (compile-time check)");
}

int main() {
    test_fmap_chain();
    test_bind_dispatch();
    test_monadic_reduce_poison();
    test_wrap_in();
    test_expected_no_filter();
    std::puts("all bundle prototype tests passed");
    return 0;
}
