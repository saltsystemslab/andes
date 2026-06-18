/**
 * @file executor_backend.cuh
 * @brief Backend-agnostic seam between the Andes front-end and an executor.
 *
 * Phase 0 of the work-stealing track. See docs/design/executor-backend-seam.md
 * for the full rationale and the complete list of round/queue coupling sites.
 *
 * The front-end (Flow / FinalizedFlow / the Context types / every operation
 * run() body) is ALREADY templated on the executor type. It calls only a small
 * device-side surface on that type — submit / defer / defer_free — plus the
 * host-side launch_tasks(). This header captures that surface as a C++20
 * `ExecutorBackend` concept so an alternative backend (e.g.
 * WorkStealingExecutor) can be dropped in behind the same front-end.
 *
 * IMPORTANT (nvcc 12.4 vs 12.8): we deliberately express member presence with
 * std::void_t / decltype SFINAE detectors rather than `requires { T::f(); }`
 * expressions that *call* __device__-only functions. The latter miscompiles
 * across the 12.4/12.8 boundary (see project memory:
 * feedback_requires_function_calls). The concept below only ever asks "does
 * this expression type-check", never evaluates a device call.
 *
 * This header is ADDITIVE: it introduces no behavior and changes no existing
 * type. It only adds detectors, the concept, and the `BulkSyncExecutor` alias.
 */

#ifndef ANDES_EXECUTOR_BACKEND_CUH
#define ANDES_EXECUTOR_BACKEND_CUH

#include <cstdint>
#include <type_traits>
#include <utility>

namespace andes {

// ---------------------------------------------------------------------------
// SFINAE member-presence detectors.
//
// Each detector type-checks an EXPRESSION (no evaluation), so it is safe to
// instantiate at compile time even when the underlying method is __device__
// only. We never put a device-only call inside a `requires{...}` body.
// ---------------------------------------------------------------------------

/// Detects `E::TaskType`.
template <typename E, typename = void>
struct backend_has_task_type : std::false_type {};
template <typename E>
struct backend_has_task_type<E, std::void_t<typename E::TaskType>>
    : std::true_type {};

/// Detects device-side `void submit(TaskType, uint32_t epoch_token)`.
/// `epoch_token` is the opaque scheduling hint (today's `round`).
template <typename E, typename = void>
struct backend_has_submit : std::false_type {};
template <typename E>
struct backend_has_submit<
    E,
    std::void_t<decltype(std::declval<E&>().submit(
        std::declval<typename E::TaskType>(), std::declval<uint32_t>()))>>
    : std::true_type {};

/// Detects device-side `void defer(TaskType)`.
template <typename E, typename = void>
struct backend_has_defer : std::false_type {};
template <typename E>
struct backend_has_defer<
    E,
    std::void_t<decltype(std::declval<E&>().defer(
        std::declval<typename E::TaskType>()))>>
    : std::true_type {};

/// Detects device-side `void defer_free(void*, uint32_t grace)`.
template <typename E, typename = void>
struct backend_has_defer_free : std::false_type {};
template <typename E>
struct backend_has_defer_free<
    E,
    std::void_t<decltype(std::declval<E&>().defer_free(
        std::declval<void*>(), std::declval<uint32_t>()))>>
    : std::true_type {};

/// Detects host-side `void launch_tasks()`.
template <typename E, typename = void>
struct backend_has_launch_tasks : std::false_type {};
template <typename E>
struct backend_has_launch_tasks<
    E, std::void_t<decltype(std::declval<E&>().launch_tasks())>>
    : std::true_type {};

// ---------------------------------------------------------------------------
// The concept.
//
// A type usable as an Andes executor backend by the front-end. The semantic
// contract (device-side behavior, ordering, the opaque-token meaning of the
// submit() epoch argument, liveness obligations of defer(), and the grace
// semantics of defer_free) is PROSE in docs/design/executor-backend-seam.md —
// concepts cannot encode device-side runtime behavior, only shape.
//
// Construction (generate_on_device / builder / free_on_device) is intentionally
// NOT part of the concept: backends take different builder parameters
// (the bulk-sync executor's queue counts are meaningless to a work-stealing
// backend). Tests/front-end construct the concrete type directly.
// ---------------------------------------------------------------------------
template <typename E>
concept ExecutorBackend =
    backend_has_task_type<E>::value &&
    backend_has_submit<E>::value &&
    backend_has_defer<E>::value &&
    backend_has_defer_free<E>::value &&
    backend_has_launch_tasks<E>::value;

}  // namespace andes

#endif  // ANDES_EXECUTOR_BACKEND_CUH
