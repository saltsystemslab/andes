// Prototype monad-traits for the Andes Flow.
//
// Two trait layers, mirroring the algebraic structure:
//
//   monad_traits<M>       — pure monad: `pure : T -> M<T>`, `bind : M<T> -> (T -> M<U>) -> M<U>`.
//                           Sufficient to lift transform / for_each / subflow / recurse.
//   monad_plus_traits<M>  — adds `mzero : M<T>`. Required by filter and by
//                           skip-empty reduce. Not every monad is MonadPlus
//                           (e.g. Expected has no canonical zero).
//
// A user lifts a non-MonadPlus monad and calls `.filter()` ⇒ clean SFINAE
// failure pointing at the missing zero.

#pragma once

#include <type_traits>
#include <utility>

#ifdef __CUDACC__
#define ANDES_HD __host__ __device__
#else
#define ANDES_HD
#endif

namespace andes::experimental {

// ----- monad_traits ---------------------------------------------------------

template <typename M> struct monad_traits;  // primary — specialize per monad.

namespace detail {
template <typename, typename = void>
struct has_value_type : std::false_type {};
template <typename M>
struct has_value_type<M, std::void_t<typename monad_traits<M>::value_type>>
    : std::true_type {};
}  // namespace detail

// True iff M is a monad (i.e. has a monad_traits specialization).
template <typename M>
inline constexpr bool is_monadic_v = detail::has_value_type<M>::value;

// ----- monad_plus_traits ----------------------------------------------------
//
// Defaults to "no MonadPlus structure." Specialize alongside monad_traits to
// opt in. We deliberately keep this separate from monad_traits so the
// dependency direction is: filter requires MonadPlus; transform does not.

template <typename M, typename = void> struct monad_plus_traits {
    static constexpr bool value = false;
};

namespace detail {
template <typename, typename = void>
struct has_mzero : std::false_type {};
template <typename M>
struct has_mzero<M, std::void_t<decltype(monad_plus_traits<M>::mzero())>>
    : std::true_type {};
}  // namespace detail

template <typename M>
inline constexpr bool is_monad_plus_v = detail::has_mzero<M>::value;

// ----- lift -----------------------------------------------------------------
//
// Wraps a pure functor `f : T -> U` into the monad: `lift(f) : M<T> -> M<U>`.
// The implementation is the canonical `bind(pure ∘ f)`. This is exactly the
// shim that each Andes operator would install in its holder when the flow's
// element type is monadic.
//
// Note: implemented as named functor structs rather than nested extended
// lambdas because NVCC forbids `[f = ...]` init-captures, deduced parent
// return types, and nested `__host__ __device__` lambdas. Named functors
// avoid all three restrictions and inline identically.

namespace detail {

template <typename M, typename F>
struct PureWrap {
    F f;
    using T = typename monad_traits<M>::value_type;

    ANDES_HD auto operator()(T const& x) const {
        using U   = decltype(f(x));
        using M_U = typename monad_traits<M>::template rebind<U>;
        return monad_traits<M_U>::pure(f(x));
    }
};

template <typename M, typename F>
struct LiftedFn {
    F f;
    ANDES_HD auto operator()(M const& m) const {
        return monad_traits<M>::bind(m, PureWrap<M, F>{f});
    }
};

}  // namespace detail

template <typename M, typename F>
ANDES_HD auto lift(F f) -> detail::LiftedFn<M, F> {
    return detail::LiftedFn<M, F>{std::move(f)};
}

// ----- Maybe<T>: a GPU-friendly Optional -----------------------------------
//
// std::optional is host-only on most toolchains; a minimal device-friendly
// stand-in keeps the prototype runnable on both sides.

template <typename T>
struct Maybe {
    T    value{};
    bool has{false};

    constexpr Maybe() = default;       // HD annotations rejected on defaulted ctors.
    ANDES_HD constexpr Maybe(T v) : value{v}, has{true} {}

    ANDES_HD constexpr bool        has_value() const { return has; }
    ANDES_HD constexpr T const&    operator*()  const { return value; }
    ANDES_HD constexpr T&          operator*()        { return value; }
};

template <typename T>
struct monad_traits<Maybe<T>> {
    using value_type = T;
    template <typename U> using rebind = Maybe<U>;

    ANDES_HD static Maybe<T> pure(T v) { return Maybe<T>{v}; }

    // bind : Maybe<T> -> (T -> Maybe<U>) -> Maybe<U>
    template <typename F>
    ANDES_HD static auto bind(Maybe<T> const& m, F&& f)
        -> decltype(std::forward<F>(f)(std::declval<T const&>()))
    {
        using R = decltype(std::forward<F>(f)(std::declval<T const&>()));
        if (m.has_value()) return std::forward<F>(f)(*m);
        return R{};  // empty Maybe<U>; relies on R being default-empty.
    }
};

// Maybe also has MonadPlus structure (nullopt is the zero).
template <typename T>
struct monad_plus_traits<Maybe<T>> {
    ANDES_HD static Maybe<T> mzero() { return Maybe<T>{}; }
};

}  // namespace andes::experimental

#undef ANDES_HD
