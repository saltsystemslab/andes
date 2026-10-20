// andes/utils/task.cuh — boilerplate-reducing macro for hand-written task
// functors.
//
// Most tasks are best written as device lambdas passed into the flow API. A
// functor is only *required* when a task must name its own type — i.e. a
// self-recursive task that re-spawns itself via ctx.subtask(SelfType{}, ...),
// which a lambda cannot express (it can't name its own anonymous type). For
// those, ANDES_TASK removes the struct / template / operator() ceremony:
//
//   ANDES_TASK(FibTask, CudaTuple<int>, (Ctx& ctx, int n), {
//       if (n < 2) return wrap(n);
//       ctx.subtask(FibTask{}, n - 1);
//       ctx.subtask(FibTask{}, n - 2);
//       ctx.kill_task();
//       return wrap(0);
//   })
//
// expands verbatim to:
//
//   struct FibTask {
//       template <typename Ctx>
//       __device__ CudaTuple<int> operator()(Ctx& ctx, int n) { ... }
//   };
//
// Conventions / limits:
//   * the parameter list names the context type `Ctx` (the macro declares
//     `template <typename Ctx>`), e.g. (Ctx& ctx, int n);
//   * the body brace `{` must open on the macro-invocation line;
//   * for mutual recursion (forward-declared operator() defined out of line),
//     variadic operator()(Ctx&, Args...), or functors with member state, write
//     the struct out by hand — those don't fit a single-expression macro.
#pragma once

#define ANDES_TASK(Name, Ret, Sig, ...) \
    struct Name {                        \
        template <typename Ctx>          \
        __device__ Ret operator() Sig __VA_ARGS__ \
    };
