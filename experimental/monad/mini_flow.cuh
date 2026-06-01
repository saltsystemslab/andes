// MiniFlow — a host-runnable simulator of the Andes Flow operators with
// monad-aware auto-lifting. Same shape as Flow / MonadicFlow would have
// in the real library; deliberately not wired to executor / fusion /
// HolderChain so we can stress the user-facing semantics in isolation.
//
// One template `MiniFlow<Elem>`; behavior switches on `is_monadic_v<Elem>`.
// Real Andes would split into sibling templates to keep the non-monadic
// path zero-overhead, but the type-level decisions are identical.

#pragma once

#include "monad_traits.cuh"

#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef __CUDACC__
#define ANDES_HD __host__ __device__
#else
#define ANDES_HD
#endif

namespace andes::experimental {

// ----- helpers --------------------------------------------------------------

namespace detail {

// "Does R belong to the same monad family as Elem?" Used to decide whether a
// user's functor return type is already monadic (true bind) or not (fmap).
//
// Implemented purely through the rebind hook so we don't need to know the
// template-template of either type. If R is monadic and
// `monad_traits<Elem>::rebind<value_type<R>>` reproduces R exactly, R is in
// the same family. This handles oddly-shaped monads (State, Reader) as long
// as their rebind is defined honestly.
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

}  // namespace detail

// ----- MiniFlow -------------------------------------------------------------

template <typename Elem>
class MiniFlow {
public:
    static constexpr bool is_monadic = is_monadic_v<Elem>;

    std::vector<Elem> data;

    MiniFlow() = default;
    explicit MiniFlow(std::vector<Elem> d) : data(std::move(d)) {}

    // ── transform: fmap or bind based on functor return type ──────────────
    template <typename F>
    auto transform(F f) const {
        if constexpr (is_monadic) {
            using T = typename monad_traits<Elem>::value_type;
            using R = std::invoke_result_t<F, T const&>;

            if constexpr (detail::same_monad_family_v<Elem, R>) {
                // f : T -> M<U>  → true bind, no pure-wrap.
                using OutElem = R;
                std::vector<OutElem> out; out.reserve(data.size());
                for (auto const& m : data) {
                    out.push_back(monad_traits<Elem>::bind(m, f));
                }
                return MiniFlow<OutElem>{std::move(out)};
            } else {
                // f : T -> U  → fmap via bind(pure ∘ f).
                using OutElem = typename monad_traits<Elem>::template rebind<R>;
                auto step = lift<Elem>(std::move(f));
                std::vector<OutElem> out; out.reserve(data.size());
                for (auto const& m : data) out.push_back(step(m));
                return MiniFlow<OutElem>{std::move(out)};
            }
        } else {
            using R = std::invoke_result_t<F, Elem const&>;
            std::vector<R> out; out.reserve(data.size());
            for (auto const& x : data) out.push_back(f(x));
            return MiniFlow<R>{std::move(out)};
        }
    }

    // ── filter: MonadPlus required when monadic ───────────────────────────
    template <typename Pred>
    auto filter(Pred p) const {
        if constexpr (is_monadic) {
            static_assert(is_monad_plus_v<Elem>,
                "filter() on a monadic flow requires the monad to be MonadPlus "
                "(i.e. have an mzero). Expected and similar have none; pick "
                ".transform([&](T x) -> M<T> { return cond ? pure(x) : ...; }) "
                "and decide what 'reject' means in your monad's terms.");
            using T = typename monad_traits<Elem>::value_type;
            std::vector<Elem> out; out.reserve(data.size());
            for (auto const& m : data) {
                out.push_back(monad_traits<Elem>::bind(m, [&p](T const& x) {
                    return p(x) ? monad_traits<Elem>::pure(x)
                                : monad_plus_traits<Elem>::mzero();
                }));
            }
            return MiniFlow<Elem>{std::move(out)};
        } else {
            std::vector<Elem> out;
            for (auto const& x : data) if (p(x)) out.push_back(x);
            return MiniFlow<Elem>{std::move(out)};
        }
    }

    // ── unwrap_present: monad-exit, drops empties, type Elem -> value_type ─
    auto unwrap_present() const {
        static_assert(is_monadic, "unwrap_present() only meaningful on a monadic flow");
        static_assert(is_monad_plus_v<Elem>,
            "unwrap_present() needs MonadPlus so 'empty' is well-defined.");
        using T = typename monad_traits<Elem>::value_type;
        std::vector<T> out;
        for (auto const& m : data) {
            if (m.has_value()) out.push_back(*m);
        }
        return MiniFlow<T>{std::move(out)};
    }

    // ── unwrap_or: replace empties with default, type Elem -> value_type ──
    template <typename Def>
    auto unwrap_or(Def def) const {
        static_assert(is_monadic, "unwrap_or() only meaningful on a monadic flow");
        using T = typename monad_traits<Elem>::value_type;
        std::vector<T> out; out.reserve(data.size());
        for (auto const& m : data) {
            out.push_back(m.has_value() ? *m : def);
        }
        return MiniFlow<T>{std::move(out)};
    }

    // ── wrap_in<M>: monad-enter, type T -> M<T> ───────────────────────────
    template <template <typename> class M>
    auto wrap_in() const {
        static_assert(!is_monadic, "wrap_in<M>() only meaningful on a non-monadic flow");
        using Out = M<Elem>;
        std::vector<Out> out; out.reserve(data.size());
        for (auto const& x : data) {
            out.push_back(monad_traits<Out>::pure(x));
        }
        return MiniFlow<Out>{std::move(out)};
    }

    // ── reduce: poison-on-empty when monadic, plain otherwise ─────────────
    //
    // Monadic init must be M-typed; combiner is implicitly bind-chained so
    // any empty element produces empty result. Skip-empty reduce is just
    // .unwrap_present().reduce(op, init).
    template <typename Op, typename Init>
    auto reduce(Op op, Init init) const {
        if constexpr (is_monadic) {
            static_assert(std::is_same_v<Init, Elem>,
                "monadic reduce's init must be M<T>-typed. For skip-empty "
                "semantics, call .unwrap_present() first.");
            Init acc = init;
            for (auto const& m : data) {
                acc = monad_traits<Elem>::bind(acc, [&](auto const& a) {
                    return monad_traits<Elem>::bind(m, [&](auto const& b) {
                        return monad_traits<Elem>::pure(op(a, b));
                    });
                });
            }
            return acc;
        } else {
            Init acc = init;
            for (auto const& x : data) acc = op(acc, x);
            return acc;
        }
    }
};

// flow() factory — detection happens here. User never names MiniFlow's
// template parameter; it falls out of the input type.
template <typename Elem>
MiniFlow<Elem> flow(std::vector<Elem> data) {
    return MiniFlow<Elem>{std::move(data)};
}

}  // namespace andes::experimental

#undef ANDES_HD
