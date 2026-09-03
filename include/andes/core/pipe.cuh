// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file pipe.cuh
 * @brief `|` pipelining for flow operators.
 *
 * Sugar over the existing `flow.transform(...).reduce(...)` chain:
 *
 * @code
 *   auto result = flow(exec)
 *               | andes::ops::for_each(FanOut{})
 *               | andes::ops::transform(MakeInput{})
 *               | andes::ops::filter(Predicate{})
 *               | andes::ops::reduce(ReducerWrapper<R>{});
 * @endcode
 *
 * Each free function in this header returns a small builder struct that
 * captures its arguments by value. `operator|(Flow, builder)` then
 * invokes the corresponding `Flow::<op>(args...)` method, so the pipe
 * form and the method form produce identical types and behaviour — pick
 * whichever reads better.
 *
 * The pipe operators are deliberately constrained (via the
 * `flow_pipe_tag` base) so they only participate in overload resolution
 * for andes builders. There is no ADL pollution onto user types.
 */

#ifndef ANDES_PIPE_CUH
#define ANDES_PIPE_CUH

#include <andes/utils/tuple.cuh>
#include <tuple>
#include <type_traits>
#include <utility>

namespace andes {

namespace pipe_detail {

/// Common base for all pipe builders. Used to constrain operator|
/// without resorting to perfect-forwarding-on-anything overloads.
struct flow_pipe_tag {};

/// Generic builder: holds the captured args (by value, std::decay'd) plus
/// a callable that knows which Flow method to invoke. The callable is a
/// stateless functor type carried as a template parameter so each pipe
/// op gets its own distinct builder type (helps error messages and lets
/// users overload on a specific op-tag if they ever want to).
template<typename OpTag, typename ArgsTuple>
struct pipe_op : flow_pipe_tag {
    ArgsTuple args;

    __host__ __device__ explicit pipe_op(ArgsTuple a) : args(std::move(a)) {}

    template<typename Flow>
    __host__ __device__ auto apply_to(Flow&& f) const& {
        return std::apply(
            [&](auto&&... a) {
                return OpTag::apply(std::forward<Flow>(f), std::forward<decltype(a)>(a)...);
            },
            args);
    }

    template<typename Flow>
    __host__ __device__ auto apply_to(Flow&& f) && {
        return std::apply(
            [&](auto&&... a) {
                return OpTag::apply(std::forward<Flow>(f), std::forward<decltype(a)>(a)...);
            },
            std::move(args));
    }
};

/// Helper to build a pipe_op from an op tag + perfect-forwarded args.
template<typename OpTag, typename... Args>
__host__ __device__ auto make_pipe(Args&&... args) {
    using args_t = std::tuple<std::decay_t<Args>...>;
    return pipe_op<OpTag, args_t>{args_t{std::forward<Args>(args)...}};
}

// One tag per Flow op. Each tag has a static `apply(flow, args...)` that
// forwards to the corresponding member. The tags are intentionally tiny
// — no state, no virtuals — so the builder layout is just the args
// tuple.

#define ANDES_DEFINE_PIPE_TAG(method)                                          \
    struct method##_tag {                                                      \
        template<typename Flow, typename... Args>                              \
        __host__ __device__ static auto apply(Flow&& f, Args&&... args) {      \
            return std::forward<Flow>(f).method(std::forward<Args>(args)...);  \
        }                                                                      \
    }

ANDES_DEFINE_PIPE_TAG(for_each);
ANDES_DEFINE_PIPE_TAG(transform);
ANDES_DEFINE_PIPE_TAG(filter);
ANDES_DEFINE_PIPE_TAG(reduce);
ANDES_DEFINE_PIPE_TAG(aggregate);
ANDES_DEFINE_PIPE_TAG(aggregate_by_key);
ANDES_DEFINE_PIPE_TAG(carry);
ANDES_DEFINE_PIPE_TAG(readd);
ANDES_DEFINE_PIPE_TAG(close);
ANDES_DEFINE_PIPE_TAG(subflow);
ANDES_DEFINE_PIPE_TAG(device_subflow);
ANDES_DEFINE_PIPE_TAG(recurse);
ANDES_DEFINE_PIPE_TAG(wave);
ANDES_DEFINE_PIPE_TAG(frontier);
ANDES_DEFINE_PIPE_TAG(while_loop);

#undef ANDES_DEFINE_PIPE_TAG

} // namespace pipe_detail

// ─── Free-function builders ───────────────────────────────────────────
// Each forwards its args into a pipe_op carrying the corresponding tag.
// Argument count / shape matches the underlying Flow method so the
// pipe form is a drop-in for the method form.
//
// These live in a nested `andes::ops` namespace (NOT `andes`) so that a
// `using namespace andes;` does not inject common identifiers like
// `close`/`filter`/`transform` into the user's scope. Use them qualified:
//   flow(exec) | andes::ops::transform(F{}) | andes::ops::filter(G{})
// (The `operator|` below stays in `namespace andes` so ADL on the flow finds it.)
namespace ops {

template<typename... Args>
__host__ __device__ auto for_each(Args&&... args) {
    return pipe_detail::make_pipe<pipe_detail::for_each_tag>(std::forward<Args>(args)...);
}

template<typename... Args>
__host__ __device__ auto transform(Args&&... args) {
    return pipe_detail::make_pipe<pipe_detail::transform_tag>(std::forward<Args>(args)...);
}

template<typename... Args>
__host__ __device__ auto filter(Args&&... args) {
    return pipe_detail::make_pipe<pipe_detail::filter_tag>(std::forward<Args>(args)...);
}

template<typename... Args>
__host__ __device__ auto reduce(Args&&... args) {
    return pipe_detail::make_pipe<pipe_detail::reduce_tag>(std::forward<Args>(args)...);
}

template<typename... Args>
__host__ __device__ auto aggregate(Args&&... args) {
    return pipe_detail::make_pipe<pipe_detail::aggregate_tag>(std::forward<Args>(args)...);
}

template<typename... Args>
__host__ __device__ auto aggregate_by_key(Args&&... args) {
    return pipe_detail::make_pipe<pipe_detail::aggregate_by_key_tag>(std::forward<Args>(args)...);
}

template<typename... Args>
__host__ __device__ auto carry(Args&&... args) {
    return pipe_detail::make_pipe<pipe_detail::carry_tag>(std::forward<Args>(args)...);
}

__host__ __device__ inline auto readd() {
    return pipe_detail::make_pipe<pipe_detail::readd_tag>();
}

__host__ __device__ inline auto close() {
    return pipe_detail::make_pipe<pipe_detail::close_tag>();
}

template<typename... Args>
__host__ __device__ auto subflow(Args&&... args) {
    return pipe_detail::make_pipe<pipe_detail::subflow_tag>(std::forward<Args>(args)...);
}

template<typename... Args>
__host__ __device__ auto device_subflow(Args&&... args) {
    return pipe_detail::make_pipe<pipe_detail::device_subflow_tag>(std::forward<Args>(args)...);
}

template<typename... Args>
__host__ __device__ auto recurse(Args&&... args) {
    return pipe_detail::make_pipe<pipe_detail::recurse_tag>(std::forward<Args>(args)...);
}

template<typename... Args>
__host__ __device__ auto wave(Args&&... args) {
    return pipe_detail::make_pipe<pipe_detail::wave_tag>(std::forward<Args>(args)...);
}

template<typename... Args>
__host__ __device__ auto frontier(Args&&... args) {
    return pipe_detail::make_pipe<pipe_detail::frontier_tag>(std::forward<Args>(args)...);
}

template<typename... Args>
__host__ __device__ auto while_loop(Args&&... args) {
    return pipe_detail::make_pipe<pipe_detail::while_loop_tag>(std::forward<Args>(args)...);
}

} // namespace ops

// ─── operator| ────────────────────────────────────────────────────────
// Constrained so it only kicks in for `Flow | andes::pipe_op<...>`.
// Other types on the right hand side don't match — no surprise overloads.

template<typename Flow, typename OpTag, typename ArgsTuple>
__host__ __device__ auto operator|(Flow&& f, const pipe_detail::pipe_op<OpTag, ArgsTuple>& op) {
    return op.apply_to(std::forward<Flow>(f));
}

template<typename Flow, typename OpTag, typename ArgsTuple>
__host__ __device__ auto operator|(Flow&& f, pipe_detail::pipe_op<OpTag, ArgsTuple>&& op) {
    return std::move(op).apply_to(std::forward<Flow>(f));
}

} // namespace andes

#endif // ANDES_PIPE_CUH
