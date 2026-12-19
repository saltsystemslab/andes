// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file lambda_diagnostics.cuh
 * @brief Compile-time diagnostics for lambdas/functors passed to Flow ops.
 *
 * Lambdas given to `Flow::transform(...)`, `Flow::filter(...)`, etc. must
 * (a) be device-callable and (b) match the `(Context&, Args...)` shape
 * expected by the operator. NVCC's native errors for either failure are
 * opaque template tracebacks. This header surfaces a single
 * human-readable message via a SFINAE probe wrapped in a `static_assert`.
 *
 * **What this catches:**
 *
 *   - `safe_invoke_result_t<F, Ctx, Args...>` — fires when `F` is not
 *     callable as `(Ctx&, Args...)`. Drop-in replacement for the bare
 *     `decltype(...)` previously used in each holder's
 *     `result_type_with_args` alias. Used by TRANSFORM / AGGREGATE /
 *     CARRY / AGGREGATE_BY_KEY where the lambda's return type drives
 *     downstream type deduction.
 *
 *   - `assert_callable<F, Ctx, Args...>::ok` — same check, but yields a
 *     `void` typedef instead of the return type. Used by FOR_EACH /
 *     FILTER / RECURSE / WAVE / FRONTIER (their ComputeHolderOutput
 *     specializations pass Args... through unchanged, so the return type
 *     isn't threaded). The specializations apply `SimpleUnwrapTuple`
 *     first so the probe sees the same Args the lambda receives at
 *     runtime (e.g. `int`, not `DeviceFuture<int>*`).
 *
 * **What this does NOT catch:**
 *
 *   - A lambda written without `__device__` (a host-only extended
 *     lambda) — `std::is_invocable_v` reports it as callable because
 *     C++'s invocation traits ignore CUDA execution spaces. NVCC 12.8
 *     also lacks an `__nv_is_extended_host_lambda_closure_type` trait
 *     that would let us distinguish such closures from struct functors
 *     without false positives. The friendly error message that fires on
 *     signature mismatch lists the missing-`__device__` case as one of
 *     the common causes, but the actual failure surfaces at kernel
 *     launch time as the usual nvcc "calling a host function from a
 *     __device__ function" error.
 */

#ifndef ANDES_LAMBDA_DIAGNOSTICS_CUH
#define ANDES_LAMBDA_DIAGNOSTICS_CUH

#include <type_traits>

namespace andes {
namespace diagnostics {

// ─── Signature SFINAE probe ──────────────────────────────────────────
// Returns true iff `F` has an `operator()` callable as `(Ctx&, Args...)`.
// We avoid `std::is_invocable_v` because nvcc 12.8 has historically been
// finicky about deducing through __device__ closures via the standard
// trait — the home-grown void_t probe is more predictable.

template<typename, typename, typename = void, typename... Args>
struct is_invocable_with_ctx_impl : std::false_type {};

template<typename F, typename Ctx, typename... Args>
struct is_invocable_with_ctx_impl<
    F, Ctx,
    std::void_t<decltype(std::declval<F&>()(std::declval<Ctx&>(),
                                            std::declval<Args>()...))>,
    Args...>
    : std::true_type {};

template<typename F, typename Ctx, typename... Args>
inline constexpr bool is_invocable_with_ctx_v =
    is_invocable_with_ctx_impl<F, Ctx, void, Args...>::value;

// ─── Safe-invoke result trait ────────────────────────────────────────
// Replaces the bare `decltype(std::declval<F>()(std::declval<Ctx&>(),
// std::declval<Args>()...))` that holders previously used in their
// `result_type_with_args` aliases. The trait fires a friendly
// `static_assert` first when the signature does not match, then
// computes the actual return type only on the successful branch so the
// user does not get a second wave of opaque decltype errors.
//
// Off the success branch the trait yields `void` — every holder
// gracefully degrades, so a single op-shape error does not cascade
// into dozens of unrelated template failures.

template<typename F, typename Ctx, bool Callable, typename... Args>
struct safe_invoke_result_helper { using type = void; };

template<typename F, typename Ctx, typename... Args>
struct safe_invoke_result_helper<F, Ctx, true, Args...> {
    using type = decltype(std::declval<F&>()(std::declval<Ctx&>(),
                                             std::declval<Args>()...));
};

template<typename F, typename Ctx, typename... Args>
struct safe_invoke_result {
    static_assert(is_invocable_with_ctx_v<F, Ctx, Args...>,
        "\n\n"
        "================================================================================\n"
        "ERROR: Functor passed to a Flow operator has the wrong call signature.\n"
        "--------------------------------------------------------------------------------\n"
        "Flow operator functors (transform / filter / for_each / aggregate / carry /\n"
        "recurse / wave / frontier / device_subflow / aggregate_by_key) must accept a\n"
        "Context& as the FIRST parameter, followed by the arguments produced by the\n"
        "previous flow step.\n"
        "\n"
        "Expected (one of):\n"
        "  [] __device__ (auto& ctx, ArgType x) { ... }\n"
        "  struct F { template<typename Ctx>\n"
        "             __device__ auto operator()(Ctx& ctx, ArgType x) const { ... } };\n"
        "\n"
        "Common causes:\n"
        "  - Missing __device__ on the lambda (plain `[](...)` is host-only)\n"
        "  - First parameter is not Context& (you forgot the ctx arg)\n"
        "  - Wrong number / types of arguments for this point in the chain\n"
        "  - operator() is not marked const on a struct functor\n"
        "  - Returning a type that does not match the next operator's expectation\n"
        "\n"
        "Check the call-stack note above: it names the Flow op and the user file/line.\n"
        "================================================================================\n");

    using type = typename safe_invoke_result_helper<
        F, Ctx, is_invocable_with_ctx_v<F, Ctx, Args...>, Args...>::type;
};

template<typename F, typename Ctx, typename... Args>
using safe_invoke_result_t = typename safe_invoke_result<F, Ctx, Args...>::type;

// ─── Bare-signature assertion ────────────────────────────────────────
// For Flow operators whose ComputeHolderOutput specialization does
// NOT thread the lambda's return type through (for_each, filter,
// recurse, wave, frontier — they pass Args... through unchanged), we
// still want to verify the lambda is callable with the right shape.
// Use `assert_callable<F, Ctx, Args...>::ok` from inside a holder
// computation to force instantiation and fire the static_assert.

// ─── ctx.subtask(F{}, args...) check ─────────────────────────────────
// One readable error when a recurse spawns a functor with the wrong arguments
// (e.g. ctx.subtask(Other{}, a, b, c) where Other takes (ctx, a, b)). Keyed on
// F and the argument types only, so the recurse path and the serial-fold path
// report it once. subtask() compiles its body only when this is true, so no
// cascade of template errors follows the message.
template<typename F, bool Callable, typename... Args>
struct subtask_signature_check {
    static_assert(Callable,
        "\n\n"
        "================================================================================\n"
        "ERROR: incorrect arguments for the functor in ctx.subtask(F{}, args...)\n"
        "--------------------------------------------------------------------------------\n"
        "The spawned functor is called as  F{}(ctx, args...)  but its operator() does not\n"
        "accept these arguments.\n"
        "\n"
        "Check that:\n"
        "  - you spawn the functor you meant (e.g. CountPathsFFT{}, not CountPaths{})\n"
        "  - the number and types of args match its operator()(Ctx&, ...) parameters\n"
        "  - each arg has the parameter's exact type (cast literals: (uint32_t)v)\n"
        "\n"
        "Your ctx.subtask call: the 'detected during ... at line N of <your file>' note\n"
        "under this error (F and the argument types are listed there too).\n"
        "================================================================================\n");
    static constexpr bool ok = Callable;
};

template<typename F, typename Ctx, typename... Args>
inline constexpr bool subtask_callable_v =
    subtask_signature_check<F, is_invocable_with_ctx_v<F, Ctx, Args&...>, std::decay_t<Args>...>::ok;

template<typename F, typename Ctx, typename... Args>
struct assert_callable {
    static_assert(is_invocable_with_ctx_v<F, Ctx, Args...>,
        "\n\n"
        "================================================================================\n"
        "ERROR: Functor passed to a Flow operator has the wrong call signature.\n"
        "--------------------------------------------------------------------------------\n"
        "Flow operator functors (transform / filter / for_each / aggregate / carry /\n"
        "recurse / wave / frontier / device_subflow / aggregate_by_key) must accept a\n"
        "Context& as the FIRST parameter, followed by the arguments produced by the\n"
        "previous flow step.\n"
        "\n"
        "Expected (one of):\n"
        "  [] __device__ (auto& ctx, ArgType x) { ... }\n"
        "  struct F { template<typename Ctx>\n"
        "             __device__ auto operator()(Ctx& ctx, ArgType x) const { ... } };\n"
        "\n"
        "Common causes:\n"
        "  - Missing __device__ on the lambda (plain `[](...)` is host-only)\n"
        "  - First parameter is not Context& (you forgot the ctx arg)\n"
        "  - Wrong number / types of arguments for this point in the chain\n"
        "  - operator() is not marked const on a struct functor\n"
        "  - for_each: must return DIMS<N>(count); filter: must return bool\n"
        "\n"
        "Check the call-stack note above: it names the Flow op and the user file/line.\n"
        "================================================================================\n");

    using ok = void;
};

} // namespace diagnostics
} // namespace andes

// ─── No-op call-site macro ───────────────────────────────────────────
// Reserved for future use if a usable "is host-only lambda closure"
// trait becomes available. For now the deferred signature check is the
// only diagnostic — keeping the macro definition lets every Flow op
// already wired with `ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, "...")`
// compile cleanly without ripping the call out of each method.

#define ANDES_DIAGNOSE_FUNCTOR_AT_CALL_SITE(F, op_name) ((void)0)

#endif // ANDES_LAMBDA_DIAGNOSTICS_CUH
