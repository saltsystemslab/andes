// SPDX-License-Identifier: BSD-3-Clause
// Monad traits for the Andes Flow.
//
// Two trait layers:
//
//   monad_traits<M>       — pure monad: `pure`, `bind`, `rebind<U>`, `value_type`.
//                           Required for transform's monadic lift.
//   monad_plus_traits<M>  — adds `mzero`. Required for filter and skip-empty
//                           reduce. Not every monad is MonadPlus (Expected has
//                           no canonical zero).
//
// The flow runtime detects monadic input via `is_monadic_v<First>` on the
// first arg of each chain step and, when true, lifts the user's pure functor
// via `bind(pure ∘ f)`. The user writes lambdas against the unwrapped value
// type (e.g. `int`); the chain sees `Maybe<int>` and threads it through.
//
// See experimental/monad/ for a host-runnable prototype demonstrating the
// design before its integration into core/flow.cuh.

#pragma once

#include <type_traits>
#include <utility>

#include <andes/utils/tuple.cuh>

namespace andes {

// ---- monad_traits ----------------------------------------------------------

template <typename M> struct monad_traits;  // primary — specialize per monad.

namespace detail {
template <typename, typename = void>
struct has_value_type : std::false_type {};
template <typename M>
struct has_value_type<M, std::void_t<typename monad_traits<M>::value_type>>
    : std::true_type {};
}  // namespace detail

// True iff M has a monad_traits specialization (and thus a value_type).
template <typename M>
inline constexpr bool is_monadic_v = detail::has_value_type<M>::value;

// ---- monad_plus_traits -----------------------------------------------------

template <typename M, typename = void> struct monad_plus_traits {};

namespace detail {
template <typename, typename = void>
struct has_mzero : std::false_type {};
template <typename M>
struct has_mzero<M, std::void_t<decltype(monad_plus_traits<M>::mzero())>>
    : std::true_type {};
}  // namespace detail

template <typename M>
inline constexpr bool is_monad_plus_v = detail::has_mzero<M>::value;

// ── Lazy `?:` for static constexpr bool ─────────────────────────────────
//
// Picks `Plain::value` or `Lifted::value` based on `UseLifted`, but only
// instantiates the selected branch. Used by `lambda_holder` and
// `for_each_holder` so the lifted callability check (which dereferences
// `monad_traits<M>::value_type`) is never touched on non-monadic args.
template <bool UseLifted, typename Plain, typename Lifted>
struct lazy_callable_select {
    static constexpr bool value = Plain::value;
};
template <typename Plain, typename Lifted>
struct lazy_callable_select<true, Plain, Lifted> {
    static constexpr bool value = Lifted::value;
};

// ---- built-in Maybe<T> -----------------------------------------------------
//
// Device-friendly std::optional analogue. `andes::Maybe<T>` is the default
// monad for flows that want skip-on-empty semantics without depending on
// std::optional (host-only on most CUDA toolchains).

template <typename T>
struct Maybe {
    T    value{};
    bool has{false};

    constexpr Maybe() = default;
    __host__ __device__ constexpr Maybe(T v) : value(v), has(true) {}

    __host__ __device__ constexpr bool     has_value() const { return has; }
    __host__ __device__ constexpr T const& operator*()  const { return value; }
    __host__ __device__ constexpr T&       operator*()        { return value; }
};

template <typename T>
struct monad_traits<Maybe<T>> {
    using value_type = T;
    template <typename U> using rebind = Maybe<U>;

    __host__ __device__ static Maybe<T> pure(T v) { return Maybe<T>{v}; }

    template <typename F>
    __host__ __device__ static auto bind(Maybe<T> const& m, F&& f)
        -> decltype(f(std::declval<T const&>()))
    {
        using R = decltype(f(std::declval<T const&>()));
        if (m.has_value()) return f(*m);
        return R{};  // empty Maybe<U>
    }
};

template <typename T>
struct monad_plus_traits<Maybe<T>> {
    __host__ __device__ static Maybe<T> mzero() { return Maybe<T>{}; }
};

// ---- lift helpers ----------------------------------------------------------
//
// Helpers consumed by the chain-trace metafunctions and the runtime
// `apply()` inside lambda_holder<TRANSFORM, ...>. These are pure type-level
// utilities; the actual unwrap/call/rewrap happens in lambda_holder.
//
// Given an input monad M = M<T> and a CudaTuple<U1, U2, ...> raw return,
// `lift_tuple_in_monad<M, CudaTuple<U1, ...>>::type` is
// `CudaTuple<rebind<U1>, rebind<U2>, ...>` — each tuple slot lifted into the
// same monad family as the input.

template <typename M, typename Tup>
struct lift_tuple_in_monad;

template <typename M, typename... Us, template <typename...> class TupleT>
struct lift_tuple_in_monad<M, TupleT<Us...>> {
    using type = TupleT<typename monad_traits<M>::template rebind<Us>...>;
};

template <typename M, typename Tup>
using lift_tuple_in_monad_t = typename lift_tuple_in_monad<M, Tup>::type;

// "Does R belong to the same monad family as Elem?" — used to detect when a
// user functor's return type is already monadic (and thus we want true bind,
// not bind(pure ∘ f)). Probes the rebind hook on Elem: if rebinding Elem to
// R's value_type reproduces R exactly, R is in the same family.
//
// Works for monads whose `T` isn't leftmost (State<S,T>, Reader<R,T>) as long
// as their rebind specialization is honest. Falls back to false on any
// SFINAE failure (R not monadic, no value_type, rebind not defined).
template <typename Elem, typename R, typename = void>
struct same_monad_family : std::false_type {};

template <typename Elem, typename R>
struct same_monad_family<Elem, R,
    std::void_t<typename monad_traits<R>::value_type,
                typename monad_traits<Elem>::template rebind<
                    typename monad_traits<R>::value_type>>>
    : std::bool_constant<std::is_same_v<R,
        typename monad_traits<Elem>::template rebind<
            typename monad_traits<R>::value_type>>> {};

template <typename Elem, typename R>
inline constexpr bool same_monad_family_v = same_monad_family<Elem, R>::value;

// True iff `Tup` is a `CudaTuple<First, ...>` whose `First` is monadic. Used
// by the device-side dispatch in task.cuh's apply_holder to decide whether
// to route a lambda_holder<TRANSFORM> call through the monadic lift.
template <typename Tup>
struct cuda_tuple_first_is_monadic : std::false_type {};

template <typename First, typename... Rest>
struct cuda_tuple_first_is_monadic<CudaTuple<First, Rest...>>
    : std::bool_constant<is_monadic_v<std::remove_cv_t<std::remove_reference_t<First>>>> {};

template <typename Tup>
inline constexpr bool cuda_tuple_first_is_monadic_v = cuda_tuple_first_is_monadic<Tup>::value;

namespace detail {

// Runtime: wrap each element of a CudaTuple in M's pure(). Result's static
// type is `lift_tuple_in_monad_t<M, CudaTuple<Us...>>`.
template <typename M, typename Tup>
struct wrap_tuple_in_monad_impl;

template <typename M, typename... Us>
struct wrap_tuple_in_monad_impl<M, CudaTuple<Us...>> {
    using out_t = CudaTuple<typename monad_traits<M>::template rebind<Us>...>;

    template <size_t... Is>
    __host__ __device__
    static out_t apply(CudaTuple<Us...> const& t, std::index_sequence<Is...>) {
        return out_t{
            typename monad_traits<M>::template rebind<Us>{ t.template get<Is>() }...
        };
    }
};

template <typename M, typename... Us>
__host__ __device__
auto wrap_tuple_in_monad(CudaTuple<Us...> const& t) {
    return wrap_tuple_in_monad_impl<M, CudaTuple<Us...>>::apply(
        t, std::index_sequence_for<Us...>{});
}

}  // namespace detail

}  // namespace andes
