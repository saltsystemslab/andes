"""andes_pyjit — run generic Python lambdas on the GPU via Andes (source-JIT).

Prototype. Pipeline: a restricted subset of a Python lambda is transpiled to a
CUDA C++ expression; a full Andes flow is codegen'd around it; compiled with raw
nvcc (include paths scraped from a CMake compile_commands.json) into a .so;
dlopen'd via ctypes and run on the GPU. Preserves Andes's fusion/inlining because
the transpiled body is real C++ baked into the templated kernels — unlike a
device-function-pointer approach.

MVP surface:
    andes_pyjit.array(np_int32).map(lambda x: x*2+1).reduce(lambda a,b: a+b).run()

The differentiator (device-side recursion from Python) is a follow-up; this file
nails the JIT plumbing on the flat map/reduce case first.
"""
import ast
import ctypes
import hashlib
import inspect
import json
import os
import shlex
import subprocess
import textwrap
# numpy is imported lazily inside `array` so the transpiler/codegen are usable
# (and testable) without a numpy install.
import math


# ───────────────────── GPU intrinsic namespace (andes.*) ─────────────────────
# Each intrinsic is BOTH a real Python function (so a kernel body runs on the CPU
# for testing) AND a registered CUDA emitter (so the transpiler lowers the same
# call on the GPU). Write once, validate in Python, then run on GPU — e.g.
# `andes.popc(x)` is int.bit_count() on the host and __popcll on the device.
# This mirrors Triton's `tl.*` / Numba's `cuda.*`: a curated namespace where each
# name has a known lowering, added via a one-line registry entry.
_INTRIN = {}                       # name -> emit(list[str] cpp_args) -> cpp_expr


def _reg(name, emit):
    _INTRIN[name] = emit


# math + builtins (min/max/abs are Python builtins on the CPU side)
_reg("abs",   lambda a: f"abs({a[0]})")
_reg("min",   lambda a: f"min({a[0]}, {a[1]})")
_reg("max",   lambda a: f"max({a[0]}, {a[1]})")
_reg("sqrt",  lambda a: f"sqrtf({a[0]})")
_reg("exp",   lambda a: f"expf({a[0]})")
_reg("log",   lambda a: f"logf({a[0]})")
_reg("floor", lambda a: f"floorf({a[0]})")
_reg("ceil",  lambda a: f"ceilf({a[0]})")
_reg("sin",   lambda a: f"sinf({a[0]})")
_reg("cos",   lambda a: f"cosf({a[0]})")
_reg("tan",   lambda a: f"tanf({a[0]})")
_reg("tanh",  lambda a: f"tanhf({a[0]})")
_reg("pow",   lambda a: f"powf({a[0]}, {a[1]})")
_reg("fma",   lambda a: f"fmaf({a[0]}, {a[1]}, {a[2]})")
_reg("rsqrt", lambda a: f"rsqrtf({a[0]})")
# type casts: int(x) / float(x) (Python builtins -> C++ casts)
_reg("int",   lambda a: f"((long long)({a[0]}))")
_reg("float", lambda a: f"((float)({a[0]}))")
_reg("i32",   lambda a: f"((int)({a[0]}))")     # narrow to 32-bit (register pressure)
# bit intrinsics (64-bit) — the n_queens / bitset class of algorithms
_reg("popc",  lambda a: f"__popcll((unsigned long long)({a[0]}))")
_reg("ffs",   lambda a: f"__ffsll((long long)({a[0]}))")
_reg("clz",   lambda a: f"__clzll((unsigned long long)({a[0]}))")
# atomics: atomic_add(arr, idx, val) -> atomicAdd(&arr[idx], val)
_reg("atomic_min", lambda a: f"atomicMin(&{a[0]}[{a[1]}], {a[2]})")
_reg("atomic_max", lambda a: f"atomicMax(&{a[0]}[{a[1]}], {a[2]})")
_reg("atomic_add", lambda a: f"atomicAdd(&{a[0]}[{a[1]}], {a[2]})")
# atomic_cas(arr, idx, expected, val) -> atomicCAS(&arr[idx], expected, val), returns old.
# The claim primitive for graph BFS/union-find: exactly one thread wins the swap.
_reg("atomic_cas", lambda a: f"atomicCAS(&{a[0]}[{a[1]}], {a[2]}, {a[3]})")
# dynamic recursion: mirror the two native ctx.subtask overloads —
#   andes.spawn(state)         -> ctx.subtask(PyRecurse{}, state)              (1 child)
#   andes.spawn(count, state)  -> ctx.subtask(DIMS<1>(count), PyRecurse{}, state)
# The bundled (count) form reserves all `count` child slots in ONE call (one
# allocation + one enqueue, not `count` atomics); each child reads its index
# 0..count-1 via andes.tid(). Valid only inside a recurse body.
def _emit_spawn(a):
    if len(a) == 1:
        return f"ctx.subtask(PyRecurse{{}}, (long long)({a[0]}))"
    if len(a) == 2:
        return f"ctx.subtask(DIMS<1>((uint32_t)({a[0]})), PyRecurse{{}}, (long long)({a[1]}))"
    raise ValueError("andes.spawn(state) or andes.spawn(count, state)")


_reg("spawn", _emit_spawn)
# child index within a bundled andes.spawn(count, state) (0..count-1)
_reg("tid", lambda a: "((long long)ctx.get_task_id())")
# frontier operator: reserve N slots in the next frontier, write a child element,
# kill the current task. Valid only inside a .frontier() functor.
_reg("reserve", lambda a: f"((long long)ctx.reserve((uint32_t)({a[0]})))")
_reg("write",   lambda a: f"ctx.write((uint32_t)({a[0]}), (long long)({a[1]}))")
_reg("kill",    lambda a: "ctx.kill_task()")

_INTRIN_FLOAT = {"sqrt", "exp", "log", "floor", "ceil", "sin", "cos", "tan",
                 "tanh", "pow", "fma", "rsqrt", "float"}   # for type inference


# ── CPU implementations (same semantics; make the identical body run in Python) ──
sqrt, exp, log, floor, ceil = math.sqrt, math.exp, math.log, math.floor, math.ceil
sin, cos, tan, tanh = math.sin, math.cos, math.tan, math.tanh


def fma(a, b, c):
    return a * b + c


def rsqrt(x):
    return 1.0 / math.sqrt(x)


def popc(x):
    """__popcll: population count (number of set bits) of a 64-bit value."""
    x = int(x) & ((1 << 64) - 1)
    return x.bit_count() if hasattr(int, "bit_count") else bin(x).count("1")


def ffs(x):
    """__ffsll: 1-based index of the lowest set bit (0 if x == 0)."""
    x = int(x)
    return (x & -x).bit_length()


def clz(x):
    """__clzll: number of leading zeros in a 64-bit value."""
    return 64 - (int(x) & ((1 << 64) - 1)).bit_length()


def atomic_add(arr, i, v):        # CUDA atomics return the OLD value
    old = arr[i]; arr[i] = old + v; return old


def atomic_min(arr, i, v):
    old = arr[i]; arr[i] = min(old, v); return old


def atomic_max(arr, i, v):
    old = arr[i]; arr[i] = max(old, v); return old


def atomic_cas(arr, i, expected, val):        # CUDA atomicCAS returns the OLD value
    old = arr[i]
    if old == expected:
        arr[i] = val
    return old


def i32(x):
    """Narrow to a 32-bit int (host: identity for in-range values)."""
    return int(x)


def iarray(k):
    """Declare a 32-bit local scratch array (register-resident when small) —
    `a = andes.iarray(K)`. Use for hot per-thread stacks (e.g. a DFS leaf)."""
    return [0] * int(k)


# Frontier-operator intrinsics (CPU stubs; the frontier runs GPU-only).
def reserve(n):
    return 0


def write(idx, state):
    pass


def kill():
    pass


# Dynamic-recursion spawn: on the GPU this lowers to ctx.subtask; on the CPU it
# drives the reference recursion (recurse_cpu installs the current handler).
_SPAWN_STACK = []
_TID_STACK = []


def spawn(*args):
    """Spawn child recurse task(s). andes.spawn(state) spawns one; andes.spawn(
    count, state) bundles `count` children sharing `state`, each reading its index
    via andes.tid() (0..count-1). Call inside a recurse body; on the CPU it drives
    the reference recursion via recurse_cpu."""
    if not _SPAWN_STACK:
        raise RuntimeError("andes.spawn() must be called inside a recurse body")
    if len(args) not in (1, 2):
        raise TypeError("andes.spawn(state) or andes.spawn(count, state)")
    _SPAWN_STACK[-1](args)


def tid():
    """Index of this task within its bundled andes.spawn(count, state), 0..count-1
    (0 for the root / a single spawn). On the GPU -> ctx.get_task_id()."""
    return _TID_STACK[-1] if _TID_STACK else 0


def _cpp_literal(v):
    """Python scalar -> C++ literal. Integers become 64-bit `LL` literals because
    Python ints are (at least) 64-bit and our locals are `long long`: a bare C++
    `int` literal makes e.g. `1 << 32` undefined behavior and overflows large
    constants. Floats stay as double literals (narrowed in float contexts)."""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, int):
        return f"{v}LL"
    return repr(v)


# ─────────────────────────── AST → C++ transpiler ───────────────────────────
class _Transpiler(ast.NodeVisitor):
    """Restricted Python expression -> CUDA C++ expression (int/float scalars)."""
    _BIN = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%",
            ast.FloorDiv: "/",   # C integer division == Python // for non-negatives
            ast.LShift: "<<", ast.RShift: ">>",
            ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^"}
    _CMP = {ast.Lt: "<", ast.Gt: ">", ast.LtE: "<=", ast.GtE: ">=",
            ast.Eq: "==", ast.NotEq: "!="}
    _BOOL = {ast.And: "&&", ast.Or: "||"}

    def __init__(self, params, rename=None, consts=None):
        self.params = set(params)
        self.rename = rename or {}
        self.consts = consts or {}      # free int/float names inlined as literals

    def visit_BinOp(self, n):
        t = type(n.op)
        if t is ast.Pow:
            return f"powf({self.visit(n.left)}, {self.visit(n.right)})"
        if t not in self._BIN:
            raise ValueError(f"unsupported operator {t.__name__}")
        return f"({self.visit(n.left)} {self._BIN[t]} {self.visit(n.right)})"

    def visit_UnaryOp(self, n):
        if isinstance(n.op, ast.USub):
            return f"(-{self.visit(n.operand)})"
        if isinstance(n.op, ast.UAdd):
            return self.visit(n.operand)
        if isinstance(n.op, ast.Not):
            return f"(!{self.visit(n.operand)})"
        if isinstance(n.op, ast.Invert):        # ~x (bitwise NOT)
            return f"(~{self.visit(n.operand)})"
        raise ValueError("unsupported unary op")

    def visit_Compare(self, n):
        if len(n.ops) != 1:
            raise ValueError("chained comparisons unsupported")
        return f"({self.visit(n.left)} {self._CMP[type(n.ops[0])]} {self.visit(n.comparators[0])})"

    def visit_BoolOp(self, n):
        op = self._BOOL[type(n.op)]
        return "(" + f" {op} ".join(self.visit(v) for v in n.values) + ")"

    def visit_IfExp(self, n):
        return f"({self.visit(n.test)} ? {self.visit(n.body)} : {self.visit(n.orelse)})"

    def visit_Call(self, n):
        # Resolve the callee for both bare `popc(x)` (from `from andes import popc`)
        # and namespaced `andes.popc(x)` / `A.popc(x)` (match on the attribute name).
        f = n.func
        name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
        emit = _INTRIN.get(name)
        if emit is None:
            raise ValueError(f"unsupported call: {name!r} "
                             f"(known intrinsics: {', '.join(sorted(_INTRIN))})")
        return emit([self.visit(a) for a in n.args])

    def visit_Subscript(self, n):
        # arr[expr] -> arr[expr] (arr is a pointer arg in the statement tier)
        return f"{self.visit(n.value)}[{self.visit(n.slice)}]"

    def visit_Name(self, n):
        if n.id in self.params:
            return self.rename.get(n.id, n.id)
        if n.id in self.consts:                 # constexpr capture (Triton-style)
            return _cpp_literal(self.consts[n.id])
        raise ValueError(f"unknown name '{n.id}' (params={self.params}, "
                         f"consts={sorted(self.consts)})")

    def visit_Constant(self, n):
        return _cpp_literal(n.value)

    def generic_visit(self, n):
        raise ValueError(f"unsupported syntax: {type(n).__name__}")


def _code_col(fn):
    """Starting column of a function's body from its code object (py3.11+), used
    to disambiguate multiple lambdas on one source line. Skips the leading RESUME
    instruction (col 0); returns the first real body column. None if unavailable."""
    try:
        line = fn.__code__.co_firstlineno
        for (l0, l1, c0, c1) in fn.__code__.co_positions():
            if c0:  # non-None and > 0 (RESUME reports 0)
                return c0
    except Exception:
        pass
    return None


def _extract_lambda(fn, argc=None):
    """Return (param_names, ast.Lambda body) for a Python lambda. Parses the whole
    containing file, locates the lambda by line number (robust to multi-line calls),
    and — when several lambdas share the line — disambiguates by COLUMN (the code
    object's position falls inside exactly one lambda's span), falling back to arg
    count. Column matching is what lets `.map(lambda x:..).filter(lambda x:..)` on
    one line resolve correctly."""
    def _pick(lams):
        if not lams:
            raise ValueError("expected a lambda expression")
        col = _code_col(fn)
        if col is not None and len(lams) > 1:
            inside = [l for l in lams
                      if l.col_offset <= col <= getattr(l, "end_col_offset", 1 << 30)]
            if inside:
                inside.sort(key=lambda l: (getattr(l, "end_col_offset", 1 << 30) - l.col_offset))
                lam = inside[0]
                return [a.arg for a in lam.args.args], lam.body
        if argc is not None:
            lams = [l for l in lams if len(l.args.args) == argc] or lams
        lam = lams[0]
        return [a.arg for a in lam.args.args], lam.body

    try:
        file = inspect.getsourcefile(fn)
        lineno = fn.__code__.co_firstlineno
        tree = ast.parse(open(file).read())
        at_line = [x for x in ast.walk(tree)
                   if isinstance(x, ast.Lambda) and getattr(x, "lineno", None) == lineno]
        if at_line:
            return _pick(at_line)
    except (OSError, TypeError, SyntaxError):
        pass
    src = textwrap.dedent(inspect.getsource(fn)).strip()
    return _pick([x for x in ast.walk(ast.parse(src)) if isinstance(x, ast.Lambda)])


def transpile(fn, argc=None, param_names=None, rename_to=None):
    """(Python lambda | expression string) -> (param_names, C++ expression).

    A string is transpiled directly with `param_names` (defaults: ['x'] for
    argc==1, ['a','b'] otherwise) — handy where lambda source isn't introspectable
    (REPL/exec) or to sidestep inline-lambda ambiguity.
    """
    if isinstance(fn, str):
        params = param_names or (["x"] if argc == 1 else ["a", "b"])
        body = ast.parse(fn, mode="eval").body
    else:
        params, body = _extract_lambda(fn, argc)
    rename = {params[0]: rename_to} if (rename_to and params) else {}
    return params, _Transpiler(params, rename).visit(body)


def transpile_children(fn, rename_to="s"):
    """A 1-arg lambda returning a list literal (lambda n: [n-1, n-2]) -> list of
    C++ child-state expressions."""
    if isinstance(fn, str):
        body = ast.parse(fn, mode="eval").body
        params = ["s"]
    else:
        params, body = _extract_lambda(fn, argc=1)
    if not isinstance(body, ast.List):
        raise ValueError("children must return a list literal, e.g. lambda n: [n-1, n-2]")
    rename = {params[0]: rename_to} if params else {}
    t = _Transpiler(params, rename)
    return [t.visit(el) for el in body.elts]


# ─────────────────────────── codegen ───────────────────────────
_CTYPE = {"int32": "int", "int64": "long long", "float32": "float",
          "float64": "double", "uint32": "unsigned int", "uint64": "unsigned long long",
          "int8": "signed char", "int16": "short"}
_CT = {"int32": ctypes.c_int, "int64": ctypes.c_longlong, "float32": ctypes.c_float,
       "float64": ctypes.c_double, "uint32": ctypes.c_uint, "uint64": ctypes.c_ulonglong,
       "int8": ctypes.c_int8, "int16": ctypes.c_int16}
_FLOAT_DTYPES = ("float32", "float64")

# Max/min identity + native-vs-CAS commit per accumulator ctype.
#   (max_identity, min_identity, commit_template)  — {k}=max/min in the template.
_MINMAX = {
    "int":                ("-2147483647", "2147483647", "atomic{K}(acc, v)"),
    "short":              ("-32767", "32767", "atomic{K}(acc, v)"),          # atomicMax(short) sm_70+
    "unsigned int":       ("0u", "0xffffffffu", "atomic{K}(acc, v)"),
    "unsigned long long": ("0ull", "0xffffffffffffffffull", "atomic{K}(acc, v)"),
    "long long":          ("(-9223372036854775807LL)", "9223372036854775807LL", "andes_atomic_{k}_ll(acc, v)"),
    "float":              ("(-3.402823466e+38f)", "(3.402823466e+38f)", "andes_atomic_{k}_f(acc, v)"),
    "double":             ("(-1.7976931348623157e+308)", "(1.7976931348623157e+308)", "andes_atomic_{k}_d(acc, v)"),
}


def _reducer_bits(kind, ctype):
    """(identity, atomic-commit) for a reduce kind at a given C accumulator type."""
    if kind == "sum":
        if ctype == "long long":
            # no signed 64-bit atomicAdd; the unsigned overload is bit-identical.
            return "0", "atomicAdd((unsigned long long*)acc, (unsigned long long)v)"
        ident = "0.0f" if ctype == "float" else "0.0" if ctype == "double" else "0"
        return ident, "atomicAdd(acc, v)"     # int/uint/ull/float/double all native
    if kind in ("max", "min"):
        if ctype not in _MINMAX:
            raise NotImplementedError(f"{kind} reduce not supported for {ctype}")
        mx, mn, tmpl = _MINMAX[ctype]
        commit = tmpl.format(K=kind.capitalize(), k=kind)
        return (mx if kind == "max" else mn), commit
    raise ValueError(f"unknown reduce kind '{kind}'")


# CAS-based atomic max/min for float and long long (no native overloads); injected
# into every reduce-capable kernel source. Unused helpers are dropped by -O3.
_REDUCE_PRELUDE = r"""
__device__ __forceinline__ float andes_atomic_max_f(float* a, float v) {
    int* p=(int*)a; int old=*p, as;
    do { as=old; if (__int_as_float(as) >= v) break; old=atomicCAS(p, as, __float_as_int(v)); } while (as!=old);
    return __int_as_float(old);
}
__device__ __forceinline__ float andes_atomic_min_f(float* a, float v) {
    int* p=(int*)a; int old=*p, as;
    do { as=old; if (__int_as_float(as) <= v) break; old=atomicCAS(p, as, __float_as_int(v)); } while (as!=old);
    return __int_as_float(old);
}
__device__ __forceinline__ long long andes_atomic_max_ll(long long* a, long long v) {
    unsigned long long* p=(unsigned long long*)a; unsigned long long old=*p, as;
    do { as=old; if ((long long)as >= v) break; old=atomicCAS(p, as, (unsigned long long)v); } while (as!=old);
    return (long long)old;
}
__device__ __forceinline__ long long andes_atomic_min_ll(long long* a, long long v) {
    unsigned long long* p=(unsigned long long*)a; unsigned long long old=*p, as;
    do { as=old; if ((long long)as <= v) break; old=atomicCAS(p, as, (unsigned long long)v); } while (as!=old);
    return (long long)old;
}
__device__ __forceinline__ double andes_atomic_max_d(double* a, double v) {
    unsigned long long* p=(unsigned long long*)a; unsigned long long old=*p, as;
    do { as=old; if (__longlong_as_double((long long)as) >= v) break; old=atomicCAS(p, as, (unsigned long long)__double_as_longlong(v)); } while (as!=old);
    return __longlong_as_double((long long)old);
}
__device__ __forceinline__ double andes_atomic_min_d(double* a, double v) {
    unsigned long long* p=(unsigned long long*)a; unsigned long long old=*p, as;
    do { as=old; if (__longlong_as_double((long long)as) <= v) break; old=atomicCAS(p, as, (unsigned long long)__double_as_longlong(v)); } while (as!=old);
    return __longlong_as_double((long long)old);
}
"""


# ─────────────────────────── reducers ───────────────────────────
# A reduction is ONE object carrying identity + associative combine + atomic
# commit together (like Andes's ReducerWrapper<R>), so the tree-combine and the
# atomic can't disagree. Pass andes.Sum / andes.Max / andes.Min to .reduce() /
# for_each_reduce() — NOT a bare lambda + a separate `kind` (which could specify a
# sum combine with a max atomic and silently corrupt the result).
class Reducer:
    def __init__(self, kind, py, combine):
        self.kind = kind            # sum/max/min -> identity + atomic (per ctype)
        self.py = py                # Python combine, for the CPU dual-run
        self._combine = combine     # (ra, rb) -> C++ combine expression

    def combine(self, ra, rb):
        return self._combine(ra, rb)


Sum = Reducer("sum", lambda a, b: a + b, lambda ra, rb: f"{ra} + {rb}")
Max = Reducer("max", max, lambda ra, rb: f"({ra} > {rb} ? {ra} : {rb})")
Min = Reducer("min", min, lambda ra, rb: f"({ra} < {rb} ? {ra} : {rb})")


def _reducer_struct(reduce, ctype, name="PyReducer"):
    """PyReducer struct (identity + combine + commit, all consistent) for a reducer
    object; a bare 2-arg lambda is accepted as a SUM combine (atomic add) only."""
    if isinstance(reduce, Reducer):
        identity, commit = _reducer_bits(reduce.kind, ctype)
        ra, rb, rexpr = "a", "b", reduce.combine("a", "b")
    elif callable(reduce):
        rp, rexpr = transpile(reduce, argc=2)   # legacy convenience: lambda == Sum
        if len(rp) != 2:
            raise ValueError("reduce lambda must take two arguments")
        ra, rb = rp
        identity, commit = _reducer_bits("sum", ctype)
    else:
        raise TypeError("reduce must be andes.Sum/Max/Min or a 2-arg combine lambda")
    return (f"struct {name} {{\n"
            f"    __host__ __device__ static {ctype} identity() {{ return {identity}; }}\n"
            f"    __device__ static {ctype} combine({ctype} {ra}, {ctype} {rb}) {{ return {rexpr}; }}\n"
            f"    __device__ static void commit({ctype}* acc, {ctype} v) {{ {commit}; }}\n"
            f"}};")


def _reducer_py(reduce):
    """Python combine for the CPU dual-run (reducer object or bare lambda)."""
    return reduce.py if isinstance(reduce, Reducer) else reduce


def _reducer_key(reduce):
    """Cache key fragment identifying a reducer (kind name, or lambda code)."""
    return reduce.kind if isinstance(reduce, Reducer) else getattr(reduce, "__code__", reduce)


_TEMPLATE = r"""
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <cuda_runtime.h>
#include <vector>
using namespace andes;
using Exec = Executor<GpuTaskBase*>;
{prelude}
struct PySpawn {{
    int n;
    template<class C> __device__ DIMS<1> operator()(C&, int) const {{
        return DIMS<1>((uint32_t)n);
    }}
}};
struct PyMap {{
    const {ctype}* in;
    template<class C> __device__ CudaTuple<{ctype}> operator()(C& ctx, int) const {{
        {ctype} x = in[ctx.get_coords()[0]];
        return wrap( ({ctype})( {map_expr} ) );
    }}
}};
{reducer}

extern "C" int andes_py_run(const {ctype}* h_in, int n, {ctype}* h_out) {{
    scoped_runtime rt(8ULL << 30);
    auto* e = Exec::builder().build();
    if (!e) return 2;
    {ctype}* d = nullptr;
    cudaMalloc(&d, (size_t)n * sizeof({ctype}));
    cudaMemcpy(d, h_in, (size_t)n * sizeof({ctype}), cudaMemcpyHostToDevice);
    auto fin = flow(e).for_each(PySpawn{{n}})
                      .transform(PyMap{{d}})
                      .reduce(ReducerWrapper<PyReducer>{{}})
                      .finalize_with_result();
    auto handle = fin.submit(0);
    e->launch_tasks();
    cudaDeviceSynchronize();
    *h_out = handle.get();
    cudaFree(d);
    // NOTE: do NOT free `e` here — scoped_runtime owns every executor built in
    // its scope and frees them at scope exit; a manual free_on_device double-frees
    // and segfaults in the destructor's cleanup cudaMemcpy.
    return 0;
}}
"""


def _codegen(map_fn, reduce, dtype="int32", filter_fn=None):
    ctype = _CTYPE[dtype]
    _, mexpr = transpile(map_fn, argc=1, rename_to="x")
    reducer = _reducer_struct(reduce, ctype)
    if filter_fn is not None:
        # filtered-out elements contribute the reducer identity (no effect).
        kind = reduce.kind if isinstance(reduce, Reducer) else "sum"
        identity, _ = _reducer_bits(kind, ctype)
        _, pexpr = transpile(filter_fn, argc=1, rename_to="x")
        mexpr = f"(({pexpr}) ? ({mexpr}) : ({identity}))"
    return _TEMPLATE.format(
        ctype=ctype, map_expr=mexpr, reducer=reducer, prelude=_REDUCE_PRELUDE,
    )


# Array output: map without a terminal reduce -> write out[i] = f(in[i]).
_TEMPLATE_MAP = r"""
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <cuda_runtime.h>
using namespace andes;
using Exec = Executor<GpuTaskBase*>;

struct PySpawn {{
    int n;
    template<class C> __device__ DIMS<1> operator()(C&, int) const {{ return DIMS<1>((uint32_t)n); }}
}};
struct PyMapWrite {{
    const {ctype}* in; {ctype}* out;
    template<class C> __device__ CudaTuple<int> operator()(C& ctx, int) const {{
        int i = (int)ctx.get_coords()[0];
        {ctype} x = in[i];
        out[i] = ({ctype})( {map_expr} );
        return wrap(0);
    }}
}};

extern "C" int andes_py_map(const {ctype}* h_in, int n, {ctype}* h_out) {{
    scoped_runtime rt(8ULL << 30);
    auto* e = Exec::builder().build();
    if (!e) return 2;
    {ctype}* d_in = nullptr; {ctype}* d_out = nullptr;
    cudaMalloc(&d_in, (size_t)n * sizeof({ctype}));
    cudaMalloc(&d_out, (size_t)n * sizeof({ctype}));
    cudaMemcpy(d_in, h_in, (size_t)n * sizeof({ctype}), cudaMemcpyHostToDevice);
    flow(e).for_each(PySpawn{{n}}).transform(PyMapWrite{{d_in, d_out}}).finalize().submit(0);
    e->launch_tasks();
    cudaDeviceSynchronize();
    cudaMemcpy(h_out, d_out, (size_t)n * sizeof({ctype}), cudaMemcpyDeviceToHost);
    cudaFree(d_in); cudaFree(d_out);
    return 0;
}}
"""


def _codegen_map(map_fn, dtype="int32"):
    ctype = _CTYPE[dtype]
    _, mexpr = transpile(map_fn, argc=1, rename_to="x")
    return _TEMPLATE_MAP.format(ctype=ctype, map_expr=mexpr)


# ─────────────────────────── compile + run ───────────────────────────
def _find_build_dir():
    # Anchor on the repo (this file is <repo>/python/pyjit/andes_pyjit.py) so it
    # works regardless of CWD; also check CWD and $ANDES_BUILD_DIR.
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cands = []
    if os.environ.get("ANDES_BUILD_DIR"):
        cands.append(os.environ["ANDES_BUILD_DIR"])
    for name in ("build_goalcheck", "build_h200sw", "build"):
        cands += [os.path.join(repo, name), os.path.join(os.getcwd(), name)]
    for d in cands:
        if os.path.isfile(os.path.join(d, "compile_commands.json")):
            return d
    raise RuntimeError("no configured build dir with compile_commands.json "
                       "(configure a build with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON, "
                       "or set ANDES_BUILD_DIR)")


def _includes_from_tokens(toks, base):
    """Extract -I / -isystem flags, expanding @response-file tokens (paths in a
    response file are relative to the build dir / base)."""
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t.startswith("@"):
            rsp = t[1:]
            if not os.path.isabs(rsp):
                rsp = os.path.join(base, rsp)
            if os.path.isfile(rsp):
                out += _includes_from_tokens(shlex.split(open(rsp).read()), base)
        elif t.startswith("-I"):
            out.append(t)
        elif t == "-isystem" and i + 1 < len(toks):
            out += ["-isystem", toks[i + 1]]; i += 1
        elif t.startswith("-isystem"):
            out.append(t)
        i += 1
    return out


def _scrape_from_compile_commands(build_dir):
    import re
    cc = os.path.join(build_dir, "compile_commands.json")
    if not os.path.isfile(cc):
        return []
    entries = json.load(open(cc))
    # Primary: the -DANDES_AUTOTUNE_INCLUDES="p1|p2|..." macro CMake injects for
    # exactly this purpose (JIT-compiling andes). Purpose-built + complete
    # (covers gpu_error/ and gallatin's cache/ roots that aren't under _deps).
    for e in entries:
        cmd = e.get("command") or " ".join(e.get("arguments", []))
        m = re.search(r"ANDES_AUTOTUNE_INCLUDES=(\S+)", cmd)
        if m:
            raw = m.group(1).replace('\\"', "").replace('"', "")
            paths = [p for p in raw.split("|") if p.startswith("/")]
            if paths:
                return ["-I" + p for p in paths]
    # Secondary: expand CMake's include response file (--options-file / @file).
    for e in entries:
        if e.get("file", "").endswith(".cu"):
            toks = shlex.split(e.get("command") or "") or e.get("arguments", [])
            base = e.get("directory", build_dir)
            # normalize --options-file <f> into @<f> for the token expander
            norm, i = [], 0
            while i < len(toks):
                if toks[i] == "--options-file" and i + 1 < len(toks):
                    norm.append("@" + toks[i + 1]); i += 2; continue
                norm.append(toks[i]); i += 1
            inc = _includes_from_tokens(norm, base)
            if inc:
                return inc
    return []


def _glob_deps_includes(build_dir):
    """Fallback: -I the repo's own include + every plausible CPM _deps header
    root. Over-including -I paths is harmless to nvcc."""
    import glob
    out = ["-I" + os.path.abspath("include")]
    deps = os.path.join(build_dir, "_deps")
    for pat in ("*/include", "*-src/include", "*-src"):
        for d in glob.glob(os.path.join(deps, pat)):
            if os.path.isdir(d):
                out.append("-I" + os.path.abspath(d))
    return list(dict.fromkeys(out))


_INCLUDES_CACHE = {}


def _scrape_includes(build_dir):
    if build_dir in _INCLUDES_CACHE:      # parsing compile_commands.json is slow
        return _INCLUDES_CACHE[build_dir]
    inc = _scrape_from_compile_commands(build_dir)
    if not inc:
        inc = _glob_deps_includes(build_dir)
    if not inc:
        raise RuntimeError("could not determine andes/gallatin include paths "
                           f"from {build_dir} (compile_commands.json or _deps)")
    inc = list(dict.fromkeys(inc))
    _INCLUDES_CACHE[build_dir] = inc
    return inc


# Bump to invalidate stale cached .so files when the compile command changes.
_CACHE_VERSION = "v5-typed-int32"


def _compile_cached(source, arch, includes):
    # -lcudadevrt: CDP2 device-linking for a -rdc=true .so (andes tail-launches).
    flags = ["-arch=" + arch, "--std=c++20", "-shared", "-Xcompiler", "-fPIC",
             "-rdc=true", "--extended-lambda", "--expt-relaxed-constexpr", "-O3", "-DNDEBUG"]
    key = _CACHE_VERSION + source + " ".join(flags) + " ".join(includes)
    h = hashlib.sha1(key.encode()).hexdigest()[:16]
    tmp = os.environ.get("TMPDIR", "/tmp")
    so = os.path.join(tmp, f"andes_pyjit_{h}.so")
    if os.path.exists(so):
        return so
    cu = os.path.join(tmp, f"andes_pyjit_{h}.cu")
    with open(cu, "w") as f:
        f.write(source)
    cmd = ["nvcc"] + flags + includes + [cu, "-o", so, "-lcudadevrt", "-lcudart"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("nvcc failed:\n" + r.stderr[-3000:])
    return so


class array:
    """A GPU array with a fluent map/reduce chain (JIT-compiled on .run())."""
    def __init__(self, data, arch=None, dtype="int64"):
        # float32 keeps floats; int types coerce to int.
        conv = float if dtype in _FLOAT_DTYPES else int
        self.data = [conv(x) for x in data]
        self.dtype = dtype                # int64 by default (sums overflow int32)
        self._map_fn = None               # MVP: a single map (compose is v2)
        self._filter_fn = None
        self._reduce = None
        self.arch = arch or os.environ.get("ANDES_PYJIT_ARCH", "sm_90")

    def map(self, fn):
        if self._map_fn is not None:
            raise NotImplementedError("a single .map() for now; chaining is a v2 refinement")
        self._map_fn = fn
        return self

    def filter(self, fn):
        self._filter_fn = fn
        return self

    def reduce(self, reduce=Sum):
        """Terminal reduce with andes.Sum/Max/Min (or a bare 2-arg lambda == Sum)."""
        self._reduce = reduce
        return self

    def _pyconv(self):
        return float if self.dtype in _FLOAT_DTYPES else int

    def run(self):
        map_fn = self._map_fn or (lambda x: x)
        build = _find_build_dir()
        celem = _CT[self.dtype]
        n = len(self.data)
        in_buf = (celem * n)(*self.data)

        if self._reduce is None:
            # array output: map -> return the mapped array (filter needs compaction, TODO)
            if self._filter_fn is not None:
                raise NotImplementedError("filter without reduce (compaction) not yet supported")
            source = _codegen_map(map_fn, self.dtype)
            so = _compile_cached(source, self.arch, _scrape_includes(build))
            lib = _cdll(so)
            lib.andes_py_map.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
            lib.andes_py_map.restype = ctypes.c_int
            out = (celem * n)()
            rc = lib.andes_py_map(in_buf, ctypes.c_int(n), out)
            if rc != 0:
                raise RuntimeError(f"andes_py_map returned {rc}")
            return list(out)

        # scalar reduce (optionally filtered)
        source = _codegen(map_fn, self._reduce, self.dtype, self._filter_fn)
        so = _compile_cached(source, self.arch, _scrape_includes(build))
        lib = _cdll(so)
        lib.andes_py_run.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.andes_py_run.restype = ctypes.c_int
        out = celem(0)
        rc = lib.andes_py_run(in_buf, ctypes.c_int(n), ctypes.byref(out))
        if rc != 0:
            raise RuntimeError(f"andes_py_run returned {rc}")
        return self._pyconv()(out.value)


# ─────────────────────────── recurse (the differentiator) ───────────────────
# Device-side recursion from Python: a task spawns child tasks on the GPU and a
# reduce folds the tree — dynamic parallelism that unfolds on-device, which no
# other Python GPU tool (Numba/CuPy/Triton) offers.
_RECURSE_TEMPLATE = r"""
#include <andes/andes.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <cuda_runtime.h>
using namespace andes;
using Exec = Executor<GpuTaskBase*>;

struct PyRecurse {{
    template<class Ctx> __device__ {ctype} operator()(Ctx& ctx, {ctype} s) const {{
        if ( {is_base} ) return ({ctype})( {leaf} );
{spawns}
        return ({ctype})( {identity} );
    }}
}};

extern "C" int andes_py_run({ctype} seed, {ctype}* h_out, double* __ms) {{
    scoped_runtime rt(8ULL << 30);
    auto* e = Exec::builder().build();   // large defaults: deep recursion spawns many tasks
    if (!e) return 2;
    cudaEvent_t __a,__b; cudaEventCreate(&__a); cudaEventCreate(&__b);
    auto fin = flow(e).recurse(PyRecurse{{}})
                      .saturate<256>()    // bound the live frontier; fold deep subtrees inline
                      .deterministic_reduce(sum_reducer<{ctype}>())
                      .finalize_with_result();
    cudaEventRecord(__a);
    auto handle = fin.submit(seed);
    e->launch_tasks();
    cudaEventRecord(__b); cudaEventSynchronize(__b);
    *h_out = handle.get();
    if (__ms) {{ float __f=0; cudaEventElapsedTime(&__f, __a, __b); *__ms=(double)__f; }}
    return 0;
}}
"""


# Dynamic recursion: the body is a full statement-tier function that spawns a
# VARIABLE number of children via andes.spawn(child_state) — device-side dynamic
# parallelism with data-dependent fanout (n-queens, variable tree search), which
# a fixed child-list literal can't express.
_RECURSE_DYN_TEMPLATE = r"""
#include <andes/andes.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <cuda_runtime.h>
using namespace andes;
using Exec = Executor<GpuTaskBase*>;

struct PyRecurse {{
    template<class Ctx> __device__ {ctype} operator()(Ctx& ctx, {ctype} {s}) const {{
{body}
    }}
}};

extern "C" int andes_py_run({ctype} seed, {ctype}* h_out, double* __ms) {{
    scoped_runtime rt(8ULL << 30);
    auto* e = Exec::builder().build();
    if (!e) return 2;
    cudaEvent_t __a,__b; cudaEventCreate(&__a); cudaEventCreate(&__b);
    auto fin = flow(e).recurse(PyRecurse{{}})
                      .saturate<256>()
                      .deterministic_reduce(sum_reducer<{ctype}>())
                      .finalize_with_result();
    cudaEventRecord(__a);
    auto handle = fin.submit(seed);
    e->launch_tasks();
    cudaEventRecord(__b); cudaEventSynchronize(__b);
    *h_out = handle.get();
    if (__ms) {{ float __f=0; cudaEventElapsedTime(&__f, __a, __b); *__ms=(double)__f; }}
    return 0;
}}
"""


def _codegen_recurse_dyn(body_fn, kind, dtype):
    ctype = _CTYPE[dtype]
    fdef = _extract_def(body_fn)
    params = [a.arg for a in fdef.args.args]
    if len(params) != 1:
        raise ValueError("recurse body takes one state arg: def f(s): ...")
    s = params[0]
    gen = _StmtGen({}, ctype, consts=_captured_consts(body_fn), wrap_return=False)
    gen.vt[s] = ctype                          # the packed state is the recurse arg
    gen.hoist(fdef.body)
    for st in fdef.body:
        gen.visit(st)
    identity, _ = _reducer_bits(kind, ctype)
    # A non-leaf path (e.g. the spawn branch) falls through with no return; emit the
    # identity fallthrough UNLESS the last top-level statement is already a return
    # (a conditional `return` nested in an if still needs the fallthrough, so gate
    # on the final statement, not `has_return`).
    if not (fdef.body and isinstance(fdef.body[-1], ast.Return)):
        gen.emit(f"return ({ctype})( {identity} );")
    return _RECURSE_DYN_TEMPLATE.format(ctype=ctype, s=s, body="\n".join(gen.lines))


def _codegen_recurse(is_base_fn, leaf_fn, children_fn, kind, dtype):
    ctype = _CTYPE[dtype]
    _, is_base = transpile(is_base_fn, argc=1, rename_to="s")
    _, leaf = transpile(leaf_fn, argc=1, rename_to="s")
    child_exprs = transpile_children(children_fn, rename_to="s")
    identity, _ = _reducer_bits(kind, ctype)
    spawns = "\n".join(
        f"        ctx.subtask(PyRecurse{{}}, ({ctype})( {c} ));" for c in child_exprs)
    return _RECURSE_TEMPLATE.format(
        ctype=ctype, is_base=is_base, leaf=leaf, spawns=spawns, identity=identity)


class recurse:
    """Device-side recursion. Two forms:

    Fixed fanout (list-literal children):
        recurse(is_base=lambda n: n < 2, leaf=lambda n: n,
                children=lambda n: [n-1, n-2], combine='sum').run(30)   # fib(30)

    Dynamic fanout (statement-tier body that spawns a variable number of children
    via andes.spawn(child_state); base case returns the leaf value, non-base
    returns 0/identity):
        recurse(body=nqueens, combine='sum').run(0)     # n-queens

    In the dynamic form the body may use captured int constants (N, FULL, ...) and
    the andes.* intrinsics; validate it on the CPU first with recurse_cpu(body,seed).
    """
    def __init__(self, is_base=None, leaf=None, children=None, body=None,
                 combine="sum", dtype="int64", arch=None):
        self.is_base, self.leaf, self.children, self.body = is_base, leaf, children, body
        self.kind, self.dtype = combine, dtype
        self.arch = arch or os.environ.get("ANDES_PYJIT_ARCH", "sm_90")

    def run(self, seed):
        global LAST_GPU_MS
        if self.body is not None:
            source = _codegen_recurse_dyn(self.body, self.kind, self.dtype)
        else:
            source = _codegen_recurse(self.is_base, self.leaf, self.children, self.kind, self.dtype)
        so = _compile_cached(source, self.arch, _scrape_includes(_find_build_dir()))
        lib = _cdll(so)
        celem = ctypes.c_longlong if self.dtype == "int64" else ctypes.c_int
        lib.andes_py_run.argtypes = [celem, ctypes.c_void_p, ctypes.c_void_p]
        lib.andes_py_run.restype = ctypes.c_int
        out = celem(0); ms = ctypes.c_double(0)
        rc = lib.andes_py_run(celem(int(seed)), ctypes.byref(out), ctypes.byref(ms))
        if rc != 0:
            raise RuntimeError(f"andes_py_run returned {rc}")
        LAST_GPU_MS = ms.value
        return int(out.value)


# ─────────────── statement tier: full kernel bodies (Triton-style) ───────────
# A `def f(idx, arr0, arr1, ...)` -> a CUDA device body: if/elif/else, while,
# for-range, local vars (types INFERRED), array indexing arr[i], subscript
# assignment arr[i]=v, and atomic_min/max/add(arr,i,v). Reaches tricount (reduce)
# and sssp (mutating for_each + host iteration). Per-array dtype is auto-detected
# (float32 if the list has any float, else int64).
_CT_BY_CTYPE = {"int": ctypes.c_int, "long long": ctypes.c_longlong, "float": ctypes.c_float,
                "double": ctypes.c_double, "unsigned int": ctypes.c_uint,
                "unsigned long long": ctypes.c_ulonglong,
                "signed char": ctypes.c_int8, "short": ctypes.c_int16}
_FLOAT_CTYPES = ("float", "double")


def _is_float_dtype(dtype):
    return dtype in _FLOAT_DTYPES


def _pyconv(dtype):
    """Host conversion for a dtype's scalar result."""
    return float if dtype in _FLOAT_DTYPES else int


def _extract_def(fn):
    src = textwrap.dedent(inspect.getsource(fn))
    return next(x for x in ast.walk(ast.parse(src)) if isinstance(x, ast.FunctionDef))


def _captured_consts(fn):
    """Int/float/bool free variables (module globals + closure cells) of a body
    function, inlined into generated code as literals — Triton-style constexpr
    capture. Lets a body use `N`, `FULL`, etc. without passing them as args."""
    consts = {}
    for k, v in getattr(fn, "__globals__", {}).items():
        if type(v) in (int, float, bool):
            consts[k] = v
    if getattr(fn, "__closure__", None):
        for name, cell in zip(fn.__code__.co_freevars, fn.__closure__):
            try:
                v = cell.cell_contents
            except ValueError:
                continue
            if type(v) in (int, float, bool):
                consts[name] = v
    return consts


def _arr_ctype(a):
    return "float" if any(isinstance(x, float) for x in a) else "long long"


def _infer(node, vt):
    """Infer 'float' or 'long long' for an expression given var/array types `vt`."""
    if isinstance(node, ast.Constant):
        return "float" if isinstance(node.value, float) else "long long"
    if isinstance(node, ast.Name):
        return vt.get(node.id, "long long")
    if isinstance(node, ast.Subscript):
        base = node.value.id if isinstance(node.value, ast.Name) else None
        return vt.get(base, "long long")
    if isinstance(node, ast.BinOp):
        ts = (_infer(node.left, vt), _infer(node.right, vt))
        return "double" if "double" in ts else "float" if "float" in ts else "long long"
    if isinstance(node, ast.UnaryOp):
        return _infer(node.operand, vt)
    if isinstance(node, ast.IfExp):
        ts = (_infer(node.body, vt), _infer(node.orelse, vt))
        return "double" if "double" in ts else "float" if "float" in ts else "long long"
    if isinstance(node, ast.Call):
        fn = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
        if fn in _INTRIN_FLOAT:
            return "float"
        if fn in ("abs", "min", "max"):
            return "float" if any(_infer(a, vt) == "float" for a in node.args) else "long long"
    return "long long"     # popc/ffs/clz/atomics -> integer


# ─── type-carrying expression emitter (int32 vs int64 tracking) ───
# Statement-tier bodies use this so 32-bit values (int scratch arrays / andes.i32)
# propagate as `int` instead of everything collapsing to `long long` — halving
# register pressure in hot loops (e.g. the n-queens leaf DFS). Fully backward
# compatible: a body with no int sources stays all-`long long` (literals promote
# correctly), and left-shifts widen to 64-bit unless the amount is a small
# constant on an int operand (so `1 << 32` is still defined, `(x|b) << 1` stays int).
def _texpr(node, vt, consts):
    """Return (cpp_str, ctype) for an expression."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return ("1" if node.value else "0"), "int"
        if isinstance(node.value, int):
            if -(1 << 31) <= node.value < (1 << 31):
                return repr(node.value), "int"
            return f"{node.value}LL", "long long"
        return repr(node.value), "float"
    if isinstance(node, ast.Name):
        if node.id in vt:
            return node.id, vt[node.id]
        if node.id in consts:
            return _texpr(ast.Constant(value=consts[node.id]), vt, consts)
        raise ValueError(f"unknown name '{node.id}' (vt={sorted(vt)})")
    if isinstance(node, ast.BinOp):
        op = type(node.op)
        if op is ast.Pow:
            return f"powf({_texpr(node.left, vt, consts)[0]}, {_texpr(node.right, vt, consts)[0]})", "float"
        ls, lt = _texpr(node.left, vt, consts)
        rs, rt = _texpr(node.right, vt, consts)
        if op is ast.LShift:
            small = (isinstance(node.right, ast.Constant) and isinstance(node.right.value, int)
                     and 0 <= node.right.value < 31)
            if lt == "int" and small:
                return f"({ls} << {rs})", "int"
            return f"(((long long)({ls})) << {rs})", "long long"     # Python << is 64-bit
        if op is ast.RShift:
            return f"({ls} >> {rs})", lt
        rtype = ("double" if "double" in (lt, rt) else "float" if "float" in (lt, rt) else
                 "long long" if "long long" in (lt, rt) else "int")
        return f"({ls} {_Transpiler._BIN[op]} {rs})", rtype
    if isinstance(node, ast.UnaryOp):
        s, t = _texpr(node.operand, vt, consts)
        if isinstance(node.op, ast.USub):
            return f"(-{s})", t
        if isinstance(node.op, ast.UAdd):
            return s, t
        if isinstance(node.op, ast.Not):
            return f"(!{s})", "int"
        if isinstance(node.op, ast.Invert):
            return f"(~{s})", t
        raise ValueError("unsupported unary op")
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1:
            raise ValueError("chained comparisons unsupported")
        l = _texpr(node.left, vt, consts)[0]
        r = _texpr(node.comparators[0], vt, consts)[0]
        return f"({l} {_Transpiler._CMP[type(node.ops[0])]} {r})", "int"
    if isinstance(node, ast.BoolOp):
        op = _Transpiler._BOOL[type(node.op)]
        return "(" + f" {op} ".join(_texpr(v, vt, consts)[0] for v in node.values) + ")", "int"
    if isinstance(node, ast.IfExp):
        t = _texpr(node.test, vt, consts)[0]
        b, bt = _texpr(node.body, vt, consts)
        e, et = _texpr(node.orelse, vt, consts)
        rtype = ("double" if "double" in (bt, et) else "float" if "float" in (bt, et) else
                 "long long" if "long long" in (bt, et) else "int")
        return f"({t} ? {b} : {e})", rtype
    if isinstance(node, ast.Subscript):
        base = _texpr(node.value, vt, consts)[0]
        idx = _texpr(node.slice, vt, consts)[0]
        elem = vt.get(node.value.id, "long long") if isinstance(node.value, ast.Name) else "long long"
        return f"{base}[{idx}]", elem
    if isinstance(node, ast.Call):
        f = node.func
        name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
        emit = _INTRIN.get(name)
        if emit is None:
            raise ValueError(f"unsupported call: {name!r}")
        s = emit([_texpr(a, vt, consts)[0] for a in node.args])
        if name in _INTRIN_FLOAT:
            rt = "float"
        elif name in ("i32", "popc", "ffs", "clz"):
            rt = "int"
        elif name in ("min", "max", "abs"):
            rt = ("float" if any(_texpr(a, vt, consts)[1] == "float" for a in node.args)
                  else "long long" if any(_texpr(a, vt, consts)[1] == "long long" for a in node.args)
                  else "int")
        else:
            rt = "long long"
        return s, rt
    raise ValueError(f"unsupported syntax: {type(node).__name__}")


class _StmtGen:
    def __init__(self, arr_types, result_ctype, consts=None, wrap_return=True):
        self.vt = dict(arr_types)         # name -> ctype (element ctype for locals)
        self.result_ctype = result_ctype
        self.consts = consts or {}        # captured int/float free vars (constexpr)
        self.wrap_return = wrap_return     # for_each returns wrap(...); recurse returns a scalar
        self.arrays = {}                   # local scratch arrays: name -> (elem_ctype, size_expr)
        self.lines = []
        self.depth = 2
        self.has_return = False

    def _array_decl(self, value):
        """Detect a local scratch-array initializer: `[e] * K`, `K * [e]`, a list
        literal `[e0, e1, ...]`, or `andes.iarray(K)` (32-bit, register-resident).
        Returns (elem_ctype, size_str) or None."""
        if isinstance(value, ast.Call):
            fn = value.func.attr if isinstance(value.func, ast.Attribute) else getattr(value.func, "id", None)
            if fn == "iarray" and value.args:
                return "int", self._e(value.args[0])
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.Mult):
            for a, b in ((value.left, value.right), (value.right, value.left)):
                if isinstance(a, ast.List) and len(a.elts) == 1:
                    return _infer(a.elts[0], self.vt), self._e(b)
        if isinstance(value, ast.List) and value.elts:
            return _infer(value.elts[0], self.vt), str(len(value.elts))
        return None

    def hoist(self, stmts):
        """Pre-pass: collect every assigned local (recursing into if/while/for)
        and declare them ALL at function-body scope, so a var first-assigned in
        one branch is still in scope in another (Python has function-scoped
        locals; C++ blocks don't). Types are inferred from first assignment.
        `name = [0] * K` declares a local scratch array `elem name[K];`."""
        decls = []
        self._collect(stmts, decls)
        for name in decls:
            if name in self.arrays:
                elem, size = self.arrays[name]
                self.emit(f"{elem} {name}[{size}];")
            else:
                self.emit(f"{self.vt[name]} {name};")

    def _collect(self, stmts, decls):
        for n in stmts:
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                nm = n.targets[0].id
                if nm not in self.vt:
                    arr = self._array_decl(n.value)
                    if arr:
                        self.arrays[nm] = arr
                        self.vt[nm] = arr[0]      # subscripts infer the element type
                    else:
                        self.vt[nm] = _texpr(n.value, self.vt, self.consts)[1]
                    decls.append(nm)
            elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                nm = n.target.id
                if nm not in self.vt:
                    self.vt[nm] = _texpr(n.value, self.vt, self.consts)[1]; decls.append(nm)
            elif isinstance(n, ast.For):
                self._collect(n.body, decls)   # loop var stays inline (block-scoped)
            elif isinstance(n, ast.If):
                self._collect(n.body, decls); self._collect(n.orelse, decls)
            elif isinstance(n, ast.While):
                self._collect(n.body, decls)

    def _e(self, node):
        return _texpr(node, self.vt, self.consts)[0]

    def emit(self, s):
        self.lines.append("    " * self.depth + s)

    def block(self, stmts):
        self.depth += 1
        for s in stmts:
            self.visit(s)
        self.depth -= 1

    def visit(self, n):
        getattr(self, "s_" + type(n).__name__, self._bad)(n)

    def _bad(self, n):
        raise ValueError(f"unsupported statement: {type(n).__name__}")

    def s_Assign(self, n):
        if len(n.targets) != 1:
            raise ValueError("only single-target assignments supported")
        t = n.targets[0]
        # `name = [0]*K` declares a local scratch array (emitted by hoist); the
        # initializer statement itself is a no-op (slots written before read).
        if isinstance(t, ast.Name) and t.id in self.arrays and self._array_decl(n.value):
            return
        rhs = self._e(n.value)
        if isinstance(t, ast.Subscript):        # arr[i] = expr
            self.emit(f"{self._e(t)} = {rhs};")
        elif isinstance(t, ast.Name):
            if t.id in self.vt:
                self.emit(f"{t.id} = {rhs};")
            else:
                ty = _texpr(n.value, self.vt, self.consts)[1]
                self.vt[t.id] = ty
                self.emit(f"{ty} {t.id} = {rhs};")
        else:
            raise ValueError("assignment target must be a name or arr[i]")

    def s_AugAssign(self, n):
        tgt = self._e(n.target) if isinstance(n.target, ast.Subscript) else n.target.id
        self.emit(f"{tgt} {_Transpiler._BIN[type(n.op)]}= {self._e(n.value)};")

    def s_If(self, n):
        self.emit(f"if ({self._e(n.test)}) {{")
        self.block(n.body)
        if n.orelse:
            self.emit("} else {")
            self.block(n.orelse)
        self.emit("}")

    def s_While(self, n):
        self.emit(f"while ({self._e(n.test)}) {{")
        self.block(n.body)
        self.emit("}")

    def s_For(self, n):
        if (not isinstance(n.target, ast.Name) or not isinstance(n.iter, ast.Call)
                or getattr(n.iter.func, "id", None) != "range"):
            raise ValueError("only `for x in range(...)` supported")
        v = n.target.id
        a = [self._e(x) for x in n.iter.args]
        lo, hi, step = (("0", a[0], "1") if len(a) == 1 else
                        (a[0], a[1], "1") if len(a) == 2 else (a[0], a[1], a[2]))
        self.vt[v] = "long long"
        self.emit(f"for (long long {v} = {lo}; {v} < {hi}; {v} += {step}) {{")
        self.block(n.body)
        self.emit("}")

    def s_Return(self, n):
        self.has_return = True
        if self.wrap_return == "void":    # frontier functor returns CudaTuple<>
            self.emit("return wrap();")
            return
        expr = self._e(n.value)
        if self.wrap_return == "bool":    # filter bodies return a raw bool
            self.emit(f"return (bool)( {expr} );")
        elif self.wrap_return == "dims":  # data-dependent for_each: fan-out count
            self.emit(f"return DIMS<1>((uint32_t)( {expr} ));")
        elif self.wrap_return:            # transform bodies return a CudaTuple
            self.emit(f"return wrap( ({self.result_ctype})( {expr} ) );")
        else:                             # recurse bodies return a bare scalar
            self.emit(f"return ({self.result_ctype})( {expr} );")

    def s_Break(self, n):
        self.emit("break;")

    def s_Continue(self, n):
        self.emit("continue;")

    def s_Pass(self, n):
        pass

    def s_Expr(self, n):
        # bare call (atomic_min/max/add) becomes a statement; docstrings ignored.
        if isinstance(n.value, ast.Call):
            self.emit(f"{self._e(n.value)};")


def _kernel_source(body_fn, arr_ctypes, result_ctype, reduce, copyback):
    fdef = _extract_def(body_fn)
    params = [a.arg for a in fdef.args.args]
    idx, arr_params = params[0], params[1:]
    if len(arr_params) != len(arr_ctypes):
        raise ValueError(f"body has {len(arr_params)} array params, {len(arr_ctypes)} arrays given")
    gen = _StmtGen({p: c for p, c in zip(arr_params, arr_ctypes)}, result_ctype,
                   consts=_captured_consts(body_fn))
    gen.vt[idx] = "long long"
    gen.hoist(fdef.body)
    for s in fdef.body:
        gen.visit(s)
    if not gen.has_return:
        gen.emit(f"return wrap( ({result_ctype})0 );")
    body = "\n".join(gen.lines)

    members = " ".join(f"{c}* {a};" for a, c in zip(arr_params, arr_ctypes))
    entry_params = ", ".join(f"{c}* h_{a}, int n_{a}" for a, c in zip(arr_params, arr_ctypes))
    uploads = "\n".join(
        f"    {c}* d_{a}=nullptr; cudaMalloc(&d_{a},(size_t)n_{a}*sizeof({c}));"
        f" cudaMemcpy(d_{a},h_{a},(size_t)n_{a}*sizeof({c}),cudaMemcpyHostToDevice);"
        for a, c in zip(arr_params, arr_ctypes))
    ctor = ", ".join(f"d_{a}" for a in arr_params)
    frees = " ".join(f"cudaFree(d_{a});" for a in arr_params)
    copyback_code = "\n".join(
        f"    cudaMemcpy(h_{arr_params[i]}, d_{arr_params[i]}, (size_t)n_{arr_params[i]}*sizeof({arr_ctypes[i]}), cudaMemcpyDeviceToHost);"
        for i in copyback)

    if reduce is not None:
        reducer = _reducer_struct(reduce, result_ctype)
        flow_block = (f"    auto fin = flow(e).for_each(PySpawn{{n}}).transform(PyBody{{{ctor}}})\n"
                      f"                      .reduce(ReducerWrapper<PyReducer>{{}}).finalize_with_result();\n"
                      f"    cudaEvent_t __a,__b; cudaEventCreate(&__a); cudaEventCreate(&__b);\n"
                      f"    cudaEventRecord(__a); auto handle = fin.submit(0); e->launch_tasks();\n"
                      f"    cudaEventRecord(__b); cudaEventSynchronize(__b); *h_out = handle.get();\n"
                      f"    if (__ms) {{ float __f=0; cudaEventElapsedTime(&__f, __a, __b); *__ms=(double)__f; }}")
        out_param = f", {result_ctype}* h_out, double* __ms"
    else:
        reducer = ""
        flow_block = (f"    cudaEvent_t __a,__b; cudaEventCreate(&__a); cudaEventCreate(&__b);\n"
                      f"    cudaEventRecord(__a); flow(e).for_each(PySpawn{{n}}).transform(PyBody{{{ctor}}}).finalize().submit(0); e->launch_tasks();\n"
                      f"    cudaEventRecord(__b); cudaEventSynchronize(__b);\n"
                      f"    if (__ms) {{ float __f=0; cudaEventElapsedTime(&__f, __a, __b); *__ms=(double)__f; }}")
        out_param = ", double* __ms"

    return f'''
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/scoped_runtime.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <cuda_runtime.h>
using namespace andes;
using Exec = Executor<GpuTaskBase*>;
{_REDUCE_PRELUDE}
struct PySpawn {{ int n; template<class C> __device__ DIMS<1> operator()(C&, int) const {{ return DIMS<1>((uint32_t)n); }} }};
struct PyBody {{
    {members}
    template<class C> __device__ CudaTuple<{result_ctype}> operator()(C& ctx, int) const {{
        long long {idx} = (long long)ctx.get_coords()[0];
{body}
    }}
}};
{reducer}

extern "C" int andes_py_run({entry_params}, int n{out_param}) {{
    scoped_runtime rt(8ULL << 30);
    auto* e = Exec::builder().build();
    if (!e) return 2;
{uploads}
{flow_block}
{copyback_code}
    {frees}
    return 0;
}}
'''


def _pack(a, ctype):
    ct = _CT_BY_CTYPE[ctype]
    conv = float if ctype in _FLOAT_CTYPES else int
    return (ct * len(a))(*[conv(x) for x in a])


_LIB_CACHE = {}


def _cdll(so):
    """dlopen once per .so path and reuse (avoids re-resolving symbols per call)."""
    lib = _LIB_CACHE.get(so)
    if lib is None:
        lib = ctypes.CDLL(so)
        _LIB_CACHE[so] = lib
    return lib


# GPU-compute time (ms) of the most recent kernel call — cudaEvent-measured
# inside the .so (launch_tasks only), comparable to the benchmarks' timing.
LAST_GPU_MS = 0.0


def for_each_reduce(n, body, arrays, reduce=Sum, dtype="int64"):
    """Run body(idx, *arrays) over idx in [0,n), reducing the per-idx return with
    `reduce` (andes.Sum/Max/Min, or a bare 2-arg lambda == Sum). Per-array dtype
    auto-detected; result/accumulator dtype = `dtype`."""
    global LAST_GPU_MS
    result_ctype = _CTYPE[dtype]
    arr_ctypes = [_arr_ctype(a) for a in arrays]
    src = _kernel_source(body, arr_ctypes, result_ctype, reduce, copyback=[])
    so = _compile_cached(src, os.environ.get("ANDES_PYJIT_ARCH", "sm_90"),
                         _scrape_includes(_find_build_dir()))
    lib = _cdll(so)
    lib.andes_py_run.argtypes = ([ctypes.c_void_p, ctypes.c_int] * len(arrays)
                                 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p])
    lib.andes_py_run.restype = ctypes.c_int
    call, keep = [], []
    for a, c in zip(arrays, arr_ctypes):
        buf = _pack(a, c); keep.append(buf)
        call += [buf, ctypes.c_int(len(a))]
    out = _CT[dtype](0); ms = ctypes.c_double(0)
    call += [ctypes.c_int(n), ctypes.byref(out), ctypes.byref(ms)]
    if lib.andes_py_run(*call) != 0:
        raise RuntimeError("andes_py_run failed")
    LAST_GPU_MS = ms.value
    return _pyconv(dtype)(out.value)


def for_each(n, body, arrays, mutable=()):
    """Run body(idx, *arrays) over idx in [0,n) for its side effects (arr[i]=v,
    atomic_min/max/add). Returns the `mutable` arrays (indices into `arrays`)
    copied back from the device. Host-drive a loop over this for iterative
    algorithms (e.g. SSSP to convergence)."""
    global LAST_GPU_MS
    arr_ctypes = [_arr_ctype(a) for a in arrays]
    src = _kernel_source(body, arr_ctypes, "long long", None, copyback=list(mutable))
    so = _compile_cached(src, os.environ.get("ANDES_PYJIT_ARCH", "sm_90"),
                         _scrape_includes(_find_build_dir()))
    lib = _cdll(so)
    lib.andes_py_run.argtypes = [ctypes.c_void_p, ctypes.c_int] * len(arrays) + [ctypes.c_int, ctypes.c_void_p]
    lib.andes_py_run.restype = ctypes.c_int
    call, keep = [], []
    for a, c in zip(arrays, arr_ctypes):
        buf = _pack(a, c); keep.append(buf)
        call += [buf, ctypes.c_int(len(a))]
    ms = ctypes.c_double(0)
    call += [ctypes.c_int(n), ctypes.byref(ms)]
    if lib.andes_py_run(*call) != 0:
        raise RuntimeError("andes_py_run failed")
    LAST_GPU_MS = ms.value
    return [list(keep[i]) for i in mutable]


# ─────────────── CPU reference (dual-run: validate before GPU) ───────────────
# The same kernel body — written with plain Python + andes.* intrinsics — runs
# here on the host so a user can check correctness before compiling for the GPU.
def _host(a):
    """Indexable host view of an array arg (plain list, `array`, or `device_array`)."""
    if isinstance(a, device_array):
        return a.host
    if isinstance(a, array):
        return a.data
    return a


def for_each_reduce_cpu(n, body, arrays, reduce=Sum, dtype="int64"):
    """Pure-Python reference for `for_each_reduce`: run the SAME body on the CPU to
    validate a kernel before compiling it for the GPU. `reduce` is andes.Sum/Max/Min
    or a bare 2-arg lambda. Accepts plain lists, `array`, or `device_array`."""
    combine = _reducer_py(reduce)
    hs = [_host(a) for a in arrays]
    acc = None
    for i in range(n):
        v = body(i, *hs)
        acc = v if acc is None else combine(acc, v)
    if acc is None:
        return 0.0 if dtype in _FLOAT_DTYPES else 0
    return acc


def for_each_cpu(n, body, arrays, mutable=()):
    """Pure-Python reference for `for_each` (mutating): runs body for side effects
    on host-copy arrays; returns the `mutable` arrays (indices) as lists."""
    hs = [list(_host(a)) for a in arrays]
    for i in range(n):
        body(i, *hs)
    return [hs[i] for i in mutable]


def recurse_cpu(body, seed, combine=None, identity=0):
    """Pure-Python reference for dynamic `recurse`: runs the SAME body on the host,
    driving andes.spawn() depth-first (both single and bundled forms, with matching
    andes.tid() coordinates) and folding child returns with `combine` (default sum).
    Validate a recurse body here before running it on the GPU."""
    if combine is None:
        combine = lambda a, b: a + b

    def run(s, coord):
        acc = [identity]

        def do_spawn(args):
            if len(args) == 1:                       # andes.spawn(state)
                acc[0] = combine(acc[0], run(args[0], 0))
            else:                                    # andes.spawn(count, state)
                cnt, cst = args
                for i in range(int(cnt)):
                    acc[0] = combine(acc[0], run(cst, i))

        _SPAWN_STACK.append(do_spawn)
        _TID_STACK.append(coord)
        try:
            ret = body(s)
        finally:
            _SPAWN_STACK.pop()
            _TID_STACK.pop()
        return combine(acc[0], identity if ret is None else ret)

    return run(seed, 0)


def last_gpu_ms():
    """GPU compute time (ms) of the most recent kernel call (live view of the
    module global updated by every for_each* call)."""
    return LAST_GPU_MS


# ─────────────── persistent device arrays + context (autotune-style) ──────────
# A one-time runtime .so creates the allocator + executor and does device
# alloc/upload/download; per-kernel .so's take (exec, pool, device_ptrs) and run
# against them (writing the shared gallatin pool into their own singleton, exactly
# like the autotune JIT). This keeps arrays + executor resident so iterative
# algorithms (SSSP) don't re-upload each round — matching on-device perf.
_RUNTIME_SRC = r"""
#include <andes/andes.cuh>
#include <andes/utils/global_allocator.cuh>
#include <cuda_runtime.h>
using namespace andes;
using Exec = Executor<GpuTaskBase*>;
extern "C" {
void* andes_rt_init(unsigned long long bytes) {
    andes::init_global_allocator(bytes, 42ull, false);
    return (void*)andes::global_gallatin_singleton::read_instance();
}
void* andes_rt_make_exec() { return (void*)Exec::builder().build(); }
void* andes_rt_alloc(unsigned long long bytes) { void* p=nullptr; cudaMalloc(&p,bytes); return p; }
void andes_rt_upload(void* d, void* h, unsigned long long bytes) { cudaMemcpy(d,h,bytes,cudaMemcpyHostToDevice); }
void andes_rt_download(void* h, void* d, unsigned long long bytes) { cudaMemcpy(h,d,bytes,cudaMemcpyDeviceToHost); }
void andes_rt_free(void* p) { cudaFree(p); }
}
"""


class _Ctx:
    _inst = None

    def __init__(self, pool_bytes=(8 << 30)):
        arch = os.environ.get("ANDES_PYJIT_ARCH", "sm_90")
        so = _compile_cached(_RUNTIME_SRC, arch, _scrape_includes(_find_build_dir()))
        self.lib = _cdll(so)
        self.lib.andes_rt_init.restype = ctypes.c_void_p
        self.lib.andes_rt_init.argtypes = [ctypes.c_ulonglong]
        self.lib.andes_rt_make_exec.restype = ctypes.c_void_p
        self.lib.andes_rt_alloc.restype = ctypes.c_void_p
        self.lib.andes_rt_alloc.argtypes = [ctypes.c_ulonglong]
        self.lib.andes_rt_upload.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong]
        self.lib.andes_rt_download.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulonglong]
        self.pool = self.lib.andes_rt_init(pool_bytes)
        self.exec = self.lib.andes_rt_make_exec()

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst


class device_array:
    """A device-resident array: uploaded once, reused across kernel calls."""
    def __init__(self, data, dtype=None):
        ctx = _Ctx.get()
        if dtype is None:
            dtype = "float32" if any(isinstance(x, float) for x in data) else "int64"
        self.dtype = dtype
        self.ctype = _CTYPE[dtype]
        self.celem = _CT[dtype]
        self.n = len(data)
        self._nbytes = self.n * ctypes.sizeof(self.celem)
        self.dptr = ctx.lib.andes_rt_alloc(self._nbytes)
        self.upload(data)

    def upload(self, data):
        ctx = _Ctx.get()
        # Host mirror for the CPU dual-run, at the SAME precision the GPU sees:
        # float32 is round-tripped through 32-bit so truncation matches; float64
        # keeps full doubles; integer dtypes truncate to int.
        if self.dtype == "float32":
            import struct
            self.host = [struct.unpack("f", struct.pack("f", float(x)))[0] for x in data]
        elif self.dtype in _FLOAT_DTYPES:
            self.host = [float(x) for x in data]
        else:
            self.host = [int(x) for x in data]
        buf = _pack(data, self.ctype)
        ctx.lib.andes_rt_upload(ctypes.c_void_p(self.dptr), buf, self._nbytes)

    def to_host(self):
        ctx = _Ctx.get()
        buf = (self.celem * self.n)()
        ctx.lib.andes_rt_download(buf, ctypes.c_void_p(self.dptr), self._nbytes)
        return list(buf)

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.host[i]


def device_zeros(n, dtype="int64"):
    """A device_array of `n` zeros allocated + uploaded WITHOUT building an n-element
    host list (the `(celem*n)()` buffer is C-zero-initialized, so this scales to the
    tens-of-millions of elements the benchmark ports need). The host mirror is left
    unpopulated (None) — read results back with .to_host()."""
    da = device_array.__new__(device_array)
    ctx = _Ctx.get()
    da.dtype = dtype
    da.ctype = _CTYPE[dtype]
    da.celem = _CT[dtype]
    da.n = int(n)
    da._nbytes = da.n * ctypes.sizeof(da.celem)
    da.dptr = ctx.lib.andes_rt_alloc(ctypes.c_ulonglong(da._nbytes))
    ctx.lib.andes_rt_upload(ctypes.c_void_p(da.dptr), (da.celem * da.n)(), da._nbytes)
    da.host = None
    return da


def _kernel_source_persistent(body_fn, arr_ctypes, result_ctype, reduce):
    """Entry takes (exec, pool, device_ptr per array, n[, out], ms). Arrays are
    passed as SUBMIT ARGS and the finalized flow is built ONCE (static) — so the
    host-side flow-build (finalize + TaskPath) is paid once, not per call. No
    upload, no scoped_runtime — reuses the shared allocator + executor."""
    fdef = _extract_def(body_fn)
    params = [a.arg for a in fdef.args.args]
    idx, arr_params = params[0], params[1:]
    if len(arr_params) != len(arr_ctypes):
        raise ValueError(f"body has {len(arr_params)} array params, {len(arr_ctypes)} arrays given")
    gen = _StmtGen({p: c for p, c in zip(arr_params, arr_ctypes)}, result_ctype,
                   consts=_captured_consts(body_fn))
    gen.vt[idx] = "long long"
    gen.hoist(fdef.body)
    for s in fdef.body:
        gen.visit(s)
    if not gen.has_return:
        gen.emit(f"return wrap( ({result_ctype})0 );")
    body = "\n".join(gen.lines)

    # functor params: (ctx, arr0*, arr1*, ..., n) — arrays flow as submit args.
    fn_params = "".join(f"{c}* {a}, " for a, c in zip(arr_params, arr_ctypes)) + "int n"
    casts = "\n".join(f"    {c}* {a} = reinterpret_cast<{c}*>(p_{a});"
                      for a, c in zip(arr_params, arr_ctypes))
    entry_ptrs = "".join(f"void* p_{a}, " for a in arr_params)
    submit_args = "".join(f"{a}, " for a in arr_params) + "n"

    if reduce is not None:
        reducer = _reducer_struct(reduce, result_ctype)
        build = ("    static auto fin = flow(e).for_each(PySpawn{}).transform(PyBody{})\n"
                 "                          .reduce(ReducerWrapper<PyReducer>{}).finalize_with_result();")
        runline = f"    cudaEventRecord(__a); auto handle = fin.submit({submit_args}); e->launch_tasks();"
        getline = "    cudaEventRecord(__b); cudaEventSynchronize(__b); *h_out = handle.get();"
        out_param = f", {result_ctype}* h_out, double* __ms"
    else:
        reducer = ""
        build = "    static auto fin = flow(e).for_each(PySpawn{}).transform(PyBody{}).finalize();"
        runline = f"    cudaEventRecord(__a); fin.submit({submit_args}); e->launch_tasks();"
        getline = "    cudaEventRecord(__b); cudaEventSynchronize(__b);"
        out_param = ", double* __ms"

    return f'''
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <cuda_runtime.h>
using namespace andes;
using Exec = Executor<GpuTaskBase*>;
{_REDUCE_PRELUDE}
struct PySpawn {{
    template<class C> __device__ DIMS<1> operator()(C&, {fn_params}) const {{ return DIMS<1>((uint32_t)n); }}
}};
struct PyBody {{
    template<class C> __device__ CudaTuple<{result_ctype}> operator()(C& ctx, {fn_params}) const {{
        long long {idx} = (long long)ctx.get_coords()[0];
{body}
    }}
}};
{reducer}

extern "C" int andes_py_run(void* exec_v, void* pool_v, {entry_ptrs}int n{out_param}) {{
    andes::global_gallatin_singleton::write_instance((andes::global_allocator_type*)pool_v);
    auto* e = reinterpret_cast<Exec*>(exec_v);
{casts}
{build}
    cudaEvent_t __a,__b; cudaEventCreate(&__a); cudaEventCreate(&__b);
{runline}
{getline}
    if (__ms) {{ float __f=0; cudaEventElapsedTime(&__f, __a, __b); *__ms=(double)__f; }}
    return 0;
}}
'''


def _is_dev(arrays):
    return any(isinstance(a, device_array) for a in arrays)


# Compiled+configured kernel cache: repeat calls skip transpile + include-scrape
# + compile-hash entirely (keyed on the body's code object + signature).
_KERNEL_CACHE = {}


def _kernel_lib(body, arr_ctypes, result_ctype, reduce, argtypes):
    key = (body.__code__, _reducer_key(reduce), tuple(arr_ctypes), result_ctype)
    lib = _KERNEL_CACHE.get(key)
    if lib is None:
        src = _kernel_source_persistent(body, list(arr_ctypes), result_ctype, reduce)
        so = _compile_cached(src, os.environ.get("ANDES_PYJIT_ARCH", "sm_90"),
                             _scrape_includes(_find_build_dir()))
        lib = _cdll(so)
        lib.andes_py_run.argtypes = argtypes
        lib.andes_py_run.restype = ctypes.c_int
        _KERNEL_CACHE[key] = lib
    return lib


def for_each_p(n, body, arrays, mutable=()):
    """Mutating for_each over device_array args (persistent; no re-upload).
    mutable arrays stay resident — read them later via .to_host()."""
    global LAST_GPU_MS
    ctx = _Ctx.get()
    arr_ctypes = [a.ctype for a in arrays]
    argtypes = ([ctypes.c_void_p, ctypes.c_void_p]
                + [ctypes.c_void_p] * len(arrays) + [ctypes.c_int, ctypes.c_void_p])
    lib = _kernel_lib(body, arr_ctypes, "long long", None, argtypes)
    ms = ctypes.c_double(0)
    call = [ctypes.c_void_p(ctx.exec), ctypes.c_void_p(ctx.pool)]
    call += [ctypes.c_void_p(a.dptr) for a in arrays]
    call += [ctypes.c_int(n), ctypes.byref(ms)]
    if lib.andes_py_run(*call) != 0:
        raise RuntimeError("andes_py_run (persistent) failed")
    LAST_GPU_MS = ms.value


def for_each_reduce_p(n, body, arrays, reduce=Sum, dtype="int64"):
    """Reducing for_each over device_array args (persistent; no re-upload). `reduce`
    is andes.Sum/Max/Min (or a bare 2-arg lambda == Sum)."""
    global LAST_GPU_MS
    ctx = _Ctx.get()
    result_ctype = _CTYPE[dtype]
    arr_ctypes = [a.ctype for a in arrays]
    argtypes = ([ctypes.c_void_p, ctypes.c_void_p]
                + [ctypes.c_void_p] * len(arrays)
                + [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p])
    lib = _kernel_lib(body, arr_ctypes, result_ctype, reduce, argtypes)
    out = _CT[dtype](0); ms = ctypes.c_double(0)
    call = [ctypes.c_void_p(ctx.exec), ctypes.c_void_p(ctx.pool)]
    call += [ctypes.c_void_p(a.dptr) for a in arrays]
    call += [ctypes.c_int(n), ctypes.byref(out), ctypes.byref(ms)]
    if lib.andes_py_run(*call) != 0:
        raise RuntimeError("andes_py_run (persistent) failed")
    LAST_GPU_MS = ms.value
    return _pyconv(dtype)(out.value)


# ─────────────────────── flow builder (andes-structured) ────────────────────
# Mirrors an Andes flow: chain ONE operator per method — for_each / transform /
# filter / reduce. Fusion of adjacent transform/filter/reduce is the executor's
# job (exactly as in native flows); the Python side never pre-fuses. This is the
# primary API; for_each_reduce/array are conveniences over the same machinery.
#
#   andes.flow([d0, d1]).for_each(n).transform(body).filter(pred).reduce(andes.Sum).run()
#
# Each stage body is `def f(x, *arrays)` (statement tier) or `lambda x, *arrays: expr`.
# `x` is the THREADED value (the arg-pack from the previous stage; the run() seed
# for the first stage). After a for_each, read the fan-out index with andes.tid().
# `for_each` is a fan-out (each current item -> N children), usable mid-chain (the
# n-queens BFS expands the frontier by N each row). Array params bind positionally
# to the flow's arrays, baked into each functor as data members (the only way to
# reach a downstream stage, since submit args reach just the first op).
_C2DTYPE = {"long long": "int64", "float": "float32", "int": "int32"}


def _stage_ast(fn):
    """(value_param, [array_params], body_stmts_or_expr, is_lambda) for a stage fn."""
    if getattr(fn, "__name__", "") == "<lambda>":
        params, expr = _extract_lambda(fn)
        return params[0], params[1:], expr, True
    fdef = _extract_def(fn)
    params = [a.arg for a in fdef.args.args]
    return params[0], params[1:], fdef, False


def _stage_functor(name, fn, in_ctype, arr_ctypes, mode):
    """Emit one transform/filter functor struct. Returns (struct, out_ctype, k)
    where k = number of leading flow arrays this stage binds. The body's first
    param is the THREADED value (the arg-pack from the previous stage); the
    fan-out index after a for_each is read explicitly via andes.tid()."""
    valp, arr_params, body_node, is_lambda = _stage_ast(fn)
    k = len(arr_params)
    arr_c = arr_ctypes[:k]
    members = " ".join(f"{c}* {p};" for p, c in zip(arr_params, arr_c))
    base_vt = {p: c for p, c in zip(arr_params, arr_c)}
    base_vt[valp] = in_ctype
    consts = _captured_consts(fn)

    if is_lambda:
        expr = _Transpiler(set(base_vt), consts=consts).visit(body_node)
        if mode == "filter":
            out_ctype, body = "bool", f"        return (bool)( {expr} );"
        else:
            out_ctype = _infer(body_node, base_vt)
            body = f"        return wrap( ({out_ctype})( {expr} ) );"
    else:
        if mode == "filter":
            out_ctype = "bool"
            gen = _StmtGen(base_vt, "bool", consts=consts, wrap_return="bool")
        else:
            out_ctype = _return_ctype(body_node, base_vt, consts)
            gen = _StmtGen(base_vt, out_ctype, consts=consts, wrap_return=True)
        gen.hoist(body_node.body)
        for s in body_node.body:
            gen.visit(s)
        if not gen.has_return:
            gen.emit("return true;" if mode == "filter" else f"return wrap( ({out_ctype})0 );")
        body = "\n".join(gen.lines)

    ret = "bool" if mode == "filter" else f"CudaTuple<{out_ctype}>"
    head = f"    template<class C> __device__ {ret} operator()(C& ctx, {in_ctype} {valp}) const {{"
    struct = f"struct {name} {{ {members}\n{head}\n{body}\n    }} }};"
    return struct, out_ctype, k


def _foreach_functor(name, fn, in_ctype, arr_ctypes):
    """Emit a data-dependent for_each functor: computes the fan-out COUNT from the
    threaded value and returns DIMS<1>(count). Lets a flow fan out only the valid
    children (e.g. popc(free) in n-queens) instead of a fixed N. MID-CHAIN only —
    a data-dependent for_each cannot be the flow source (see Flow._gen guard)."""
    valp, arr_params, body_node, is_lambda = _stage_ast(fn)
    k = len(arr_params)
    arr_c = arr_ctypes[:k]
    members = " ".join(f"{c}* {p};" for p, c in zip(arr_params, arr_c))
    base_vt = {p: c for p, c in zip(arr_params, arr_c)}
    base_vt[valp] = in_ctype
    consts = _captured_consts(fn)
    if is_lambda:
        expr = _Transpiler(set(base_vt), consts=consts).visit(body_node)
        body = f"        return DIMS<1>((uint32_t)( {expr} ));"
    else:
        gen = _StmtGen(base_vt, "long long", consts=consts, wrap_return="dims")
        gen.hoist(body_node.body)
        for s in body_node.body:
            gen.visit(s)
        body = "\n".join(gen.lines)
    head = f"    template<class C> __device__ DIMS<1> operator()(C& ctx, {in_ctype} {valp}) const {{"
    struct = f"struct {name} {{ {members}\n{head}\n{body}\n    }} }};"
    return struct, k


def _abk_expr(fn, in_ctype, arr_ctypes, xname="__x"):
    """(expr, ctype) for an aggregate_by_key key/value lambda, with arrays renamed
    to the canonical a0..a{k-1} (positional) and the threaded value to `xname`, so a
    key and a value expression can share one combined functor bound over all the
    flow's arrays. Lambda-only (key/value are simple projections)."""
    valp, arr_params, body, is_lambda = _stage_ast(fn)
    if not is_lambda:
        raise ValueError("aggregate_by_key key/value must be a lambda "
                         "(e.g. lambda x: x % 10)")
    k = len(arr_params)
    orig_vt = {p: c for p, c in zip(arr_params, arr_ctypes[:k])}
    orig_vt[valp] = in_ctype
    rename = {p: f"a{j}" for j, p in enumerate(arr_params)}
    rename[valp] = xname
    expr = _Transpiler(set(orig_vt), rename=rename, consts=_captured_consts(fn)).visit(body)
    return expr, _infer(body, orig_vt)


def _frontier_functor(name, fn, arr_ctypes):
    """Emit a .frontier() functor: processes one frontier element (a packed long
    long) and emits the next wave via andes.reserve/write/kill. Returns
    CudaTuple<> (void). Array params bind positionally (e.g. an atomic counter)."""
    valp, arr_params, body_node, is_lambda = _stage_ast(fn)
    k = len(arr_params)
    arr_c = arr_ctypes[:k]
    members = " ".join(f"{c}* {p};" for p, c in zip(arr_params, arr_c))
    base_vt = {p: c for p, c in zip(arr_params, arr_c)}
    base_vt[valp] = "long long"
    gen = _StmtGen(base_vt, "long long", consts=_captured_consts(fn), wrap_return="void")
    gen.hoist(body_node.body)
    for s in body_node.body:
        gen.visit(s)
    if not gen.has_return:
        gen.emit("return wrap();")
    body = "\n".join(gen.lines)
    head = f"    template<class C> __device__ CudaTuple<> operator()(C& ctx, long long {valp}) const {{"
    struct = f"struct {name} {{ {members}\n{head}\n{body}\n    }} }};"
    return struct, k


def _return_ctype(fdef, base_vt, consts=None):
    """Infer a def body's return C type from its first return, given seed types.
    `consts` is needed so array-size exprs (e.g. `[0]*ssz`) resolve during collect."""
    tmp = _StmtGen(dict(base_vt), "long long", consts=consts)
    tmp._collect(fdef.body, [])           # populate local var types
    for node in ast.walk(fdef):
        if isinstance(node, ast.Return) and node.value is not None:
            rt = _texpr(node.value, tmp.vt, consts or {})[1]
            return "long long" if rt == "int" else rt   # widen reduce/result to 64-bit
    return "long long"


def _agg_out_struct(name, out_ct):
    """Injected continuation after .aggregate(): flatten the collected
    ConcurrentVector into a flat device buffer `out` (bounded by `cap` so a
    too-small capacity truncates instead of writing OOB) and return the full
    element count. The count comes back via finalize_with_result; the host
    downloads out[:min(count,cap)]. The loop is safe if the join task runs
    multi-threaded — every thread writes the same out[i], so writes are idempotent."""
    return (f"struct {name} {{ {out_ct}* out; unsigned long long cap;\n"
            f"    template<class C, class Vector> __host__ __device__ "
            f"CudaTuple<unsigned long long> operator()(C& ctx, Vector* vec) const {{\n"
            f"        unsigned long long n = 0;\n"
            f"        #ifdef __CUDA_ARCH__\n"
            f"        n = (unsigned long long)vec->size();\n"
            f"        unsigned long long m = (n < cap) ? n : cap;\n"
            f"        for (unsigned long long i = 0; i < m; i++) "
            f"{{ out[i] = (*vec)[i].template get<0>(); }}\n"
            f"        #endif\n"
            f"        return wrap(n);\n"
            f"    }} }};")


def _build_chain(stages, arr_ctypes, ctr, cur0="long long"):
    """Emit functor structs + flow-chain lines for a list of Flow stages. `ctr` is
    a shared [int] name counter (unique names across nested subflows). Recurses for
    subflow/while_loop bodies. Returns (structs, chain, cur, has_reduce,
    result_ctype, agg) where agg is None or the aggregate element ctype (terminal)."""
    structs, chain = [], []
    cur, result_ctype, has_reduce, agg = cur0, None, False, None

    def uid():
        ctr[0] += 1
        return ctr[0]

    for kind, payload in stages:
        if kind == "for_each":
            u = uid()
            if callable(payload):
                struct, k = _foreach_functor(f"PySpawn{u}", payload, cur, arr_ctypes)
                structs.append(struct)
                ctor = ", ".join(f"a{j}" for j in range(k))
                chain.append(f"        .for_each(for_each_builder(PySpawn{u}{{{ctor}}}).may_be_empty())")
            else:
                structs.append(f"struct PySpawn{u} {{ template<class C, class... A> "
                               f"__device__ DIMS<1> operator()(C&, A...) const "
                               f"{{ return DIMS<1>((uint32_t){int(payload)}); }} }};")
                chain.append(f"        .for_each(PySpawn{u}{{}})")
        elif kind in ("transform", "filter"):
            u = uid()
            name = f"Py{'T' if kind == 'transform' else 'F'}{u}"
            struct, out, k = _stage_functor(name, payload, cur, arr_ctypes, kind)
            structs.append(struct)
            ctor = ", ".join(f"a{j}" for j in range(k))
            chain.append(f"        .{kind}({name}{{{ctor}}})")
            if kind == "transform":
                cur = out
        elif kind == "close":
            chain.append("        .close()")
        elif kind == "reduce":
            has_reduce = True
            result_ctype = cur
            rname = f"PyReducer{uid()}"
            structs.append(_reducer_struct(payload, cur, rname))
            chain.append(f"        .reduce(ReducerWrapper<{rname}>{{}})")
        elif kind == "aggregate":                        # collect into a vector -> host list
            fn, cap = payload
            u = uid()
            struct, out_ct, k = _stage_functor(f"PyAgg{u}", fn, cur, arr_ctypes, "transform")
            structs.append(struct)
            ctor = ", ".join(f"a{j}" for j in range(k))
            chain.append(f"        .aggregate(PyAgg{u}{{{ctor}}})")
            # injected copy-out continuation: flatten the vector into p_agg_out.
            structs.append(_agg_out_struct(f"PyAggOut{u}", out_ct))
            chain.append(f"        .transform(PyAggOut{u}{{ reinterpret_cast<{out_ct}*>(p_agg_out), "
                         f"(unsigned long long){int(cap)} }})")
            agg = out_ct
            cur = "unsigned long long"
        elif kind == "frontier":
            fn, cap = payload
            u = uid()
            struct, k = _frontier_functor(f"PyFront{u}", fn, arr_ctypes)
            structs.append(struct)
            structs.append(f"struct PyCap{u} {{ __device__ uint32_t operator()(long long) const "
                           f"{{ return (uint32_t){int(cap)}; }} }};")
            ctor = ", ".join(f"a{j}" for j in range(k))
            chain.append(f"        .frontier(PyFront{u}{{{ctor}}}, PyCap{u}{{}})")
        elif kind == "subflow":                          # nested flow, run once per item
            ss, sc, scur, _, _, _ = _build_chain(payload._stages, arr_ctypes, ctr, cur)
            structs += ss
            chain.append("        .subflow(flow(e)\n" + "\n".join(sc) + ")")
            cur = scur
        elif kind == "device_subflow":                   # on-device nested flow + future
            u = uid()
            iss, ic, _, ihas_reduce, irct, _ = _build_chain(payload._stages, arr_ctypes, ctr, cur)
            if not ihas_reduce:
                raise ValueError("device_subflow inner flow must end in .reduce "
                                 "(produce a scalar result)")
            structs += iss
            arrmem = " ".join(f"{c}* a{j};" for j, c in enumerate(arr_ctypes))
            innerchain = "\n".join(ic)
            structs.append(
                f"struct PyDevSub{u} {{ Exec* exec; {arrmem}\n"
                f"    template<typename Ctx> __device__ DeviceFuture<{irct}>* "
                f"operator()(Ctx& ctx, {cur} __x) const {{\n"
                f"        auto f = flow(exec)\n{innerchain};\n"
                f"        auto finalized = f.device_finalize();\n"
                f"        auto* future = DeviceFinalizedFlow<decltype(f), Exec>::"
                f"template make_future<{irct}>();\n"
                f"        finalized.submit_with_future(ctx.round, future, __x);\n"
                f"        return future;\n"
                f"    }} }};")
            dctor = ", ".join(["e"] + [f"a{j}" for j in range(len(arr_ctypes))])
            chain.append(f"        .device_subflow(PyDevSub{u}{{{dctor}}})")
            cur = irct
        elif kind == "while_loop":                       # loop the body while cond(value)
            cond_fn, body = payload
            u = uid()
            cstruct, _, ck = _stage_functor(f"PyCond{u}", cond_fn, cur, arr_ctypes, "filter")
            structs.append(cstruct)
            cctor = ", ".join(f"a{j}" for j in range(ck))
            bs, bc, _, _, _, _ = _build_chain(body._stages, arr_ctypes, ctr, cur)
            structs += bs
            chain.append(f"        .while_loop(PyCond{u}{{{cctor}}}, flow(e)\n" + "\n".join(bc) + ")")
    return structs, chain, cur, has_reduce, result_ctype, agg


class Flow:
    """A device-side flow, built one operator at a time (mirrors an Andes flow)."""
    def __init__(self, arrays=(), arch=None):
        self._arrays = list(arrays)
        self._stages = []
        self.arch = arch or os.environ.get("ANDES_PYJIT_ARCH", "sm_90")

    def for_each(self, n):
        """Fan out each current item into children. `n` is a fixed int, OR a body
        `def f(x, *arrays)` / lambda returning the per-item count (data-dependent
        fan-out, e.g. popc(free) — fan out only valid children)."""
        self._stages.append(("for_each", n if callable(n) else int(n))); return self

    def transform(self, fn):
        self._stages.append(("transform", fn)); return self

    def map(self, fn):
        return self.transform(fn)

    def filter(self, fn):
        self._stages.append(("filter", fn)); return self

    def reduce(self, reducer=Sum):
        self._stages.append(("reduce", reducer)); return self

    def aggregate(self, fn, capacity=None):
        """Collect fn(value, *arrays) from every item into a device vector, returned
        by .run() as a Python list (andes .aggregate). Terminal. Order is
        unspecified (concurrent insertion). `capacity` upper-bounds the element
        count; if omitted it defaults to the product of the preceding fixed
        for_each fan-outs (an exact upper bound when there are no data-dependent
        for_each stages, which then require an explicit capacity)."""
        if capacity is None:
            cap, datadep = 1, False
            for kind, payload in self._stages:
                if kind == "for_each":
                    if callable(payload):
                        datadep = True
                    else:
                        cap *= int(payload)
            if datadep:
                raise ValueError("aggregate() needs an explicit capacity= when the "
                                 "flow has a data-dependent for_each")
            capacity = cap
        self._stages.append(("aggregate", (fn, int(capacity)))); return self

    def aggregate_by_key(self, key, value=None, reduce=Sum, capacity=None):
        """Group items by key and reduce each group's values (andes
        .aggregate_by_key). `key`/`value` are lambdas (value=None -> count per key).
        Terminal; .run() returns a dict {key: reduced_value}. `capacity` is the
        initial hash-table slot count (it auto-grows) AND the distinct-key upper
        bound for the output buffers; it defaults to the product of the preceding
        fixed for_each fan-outs (an exact upper bound), and is required when the
        flow has a data-dependent for_each. NOTE: a key equal to the all-ones
        EmptyKey sentinel (e.g. -1) is reserved — use non-negative keys."""
        prod, datadep = 1, False
        for kind, payload in self._stages:
            if kind == "for_each":
                if callable(payload):
                    datadep = True
                else:
                    prod *= int(payload)
        if datadep and capacity is None:
            raise ValueError("aggregate_by_key needs an explicit capacity= when the "
                             "flow has a data-dependent for_each")
        max_keys = int(capacity) if (datadep or capacity is not None) else prod
        cap = int(capacity) if capacity is not None else prod
        self._stages.append(("aggregate_by_key",
                             (key, value, reduce, cap, max_keys))); return self

    def close(self):
        """Join a fan-out: synchronize and forward one thread's args to a single
        continuation (andes .close()). Use after a for_each whose downstream should
        run once (e.g. between wavefront rounds)."""
        self._stages.append(("close", None)); return self

    def subflow(self, sub_flow):
        """Run a nested Flow (built over the SAME arrays) as one stage — composition
        (andes .subflow). The sub-flow's output value threads on to the next stage."""
        self._stages.append(("subflow", sub_flow)); return self

    def device_subflow(self, inner_flow):
        """Build and launch a nested Flow ON-DEVICE per item (andes
        .device_subflow), threading its reduce result to the next stage.
        `inner_flow` is a Python Flow over the same arrays that MUST end in .reduce
        (produce a scalar). Unlike .subflow (host-composed static nesting), the
        inner flow is finalized and submitted on-device with a DeviceFuture."""
        self._stages.append(("device_subflow", inner_flow)); return self

    def while_loop(self, condition, body):
        """Device-side iteration (andes .while_loop): re-run `body` (a nested Flow
        over the same arrays) while `condition(value)` holds. `condition` is a
        `def c(x, *arrays)`/lambda returning bool; no host round-trip per iteration."""
        self._stages.append(("while_loop", (condition, body))); return self

    def wave(self, body, width, waves):
        """Self-relaunching wavefront (andes .wave): run `waves` generations, each
        a wave of `width` threads that tail-launches the next with NO executor
        round-trip. `body(gen, *arrays)` runs per thread each wave — `gen` is the
        0-based generation, `andes.tid()` the thread index in [0,width); it is
        side-effecting (write results into device_arrays; read them back with
        .to_host()). Waves run strictly in order (a sync selector), so generation
        gen may read what gen-1 wrote. Must be the SOLE stage of the flow (it is
        both source and terminal); .run() returns None. NOTE: the first wave fires
        with gen=-1 (a 1-thread sentinel) and is auto-skipped; real work starts at
        gen=0."""
        w = width if callable(width) else int(width)   # int, or width(gen) lambda
        self._stages.append(("wave", (body, w, int(waves)))); return self

    def frontier(self, fn, capacity):
        """Double-buffered wavefront (andes .frontier): the functor `def f(state,
        *arrays)` processes one frontier element and emits the next wave via
        andes.reserve(n)/andes.write(base+i, child)/andes.kill(); `capacity` is the
        per-wave buffer size. Side-effecting (write results via an atomic counter
        device_array); terminal."""
        self._stages.append(("frontier", (fn, int(capacity)))); return self

    def _gen(self):
        # A data-dependent for_each cannot be the flow SOURCE: andes handles the
        # source for_each specially (submit / inline group-0 path) and does not
        # honor a runtime-computed DIMS there — it silently fans a single task.
        # Fail loudly instead of returning wrong counts. Use a fixed for_each(n)
        # source (the initial fan-out is data-independent — e.g. n-queens row 0 has
        # exactly N columns), or precede the data-dependent for_each with a transform.
        if self._stages and self._stages[0][0] == "for_each" and callable(self._stages[0][1]):
            raise ValueError(
                "A data-dependent for_each(fn) cannot be the flow source. Use a "
                "fixed for_each(n) as the source (the first fan-out is "
                "data-independent), or put a transform before the data-dependent "
                "for_each so it runs mid-chain.")
        # aggregate / aggregate_by_key must be the terminal stage (each injects its
        # own copy-out continuation; anything after would see the count, not data).
        if any(k in ("aggregate", "aggregate_by_key") for k, _ in self._stages[:-1]):
            raise ValueError("aggregate()/aggregate_by_key() must be the last stage")
        arr_ctypes = [a.ctype for a in self._arrays]
        if self._stages and self._stages[-1][0] == "aggregate_by_key":
            return self._gen_abk(arr_ctypes)
        if self._stages and self._stages[-1][0] == "wave":
            return self._gen_wave(arr_ctypes)
        structs, chain, cur, has_reduce, result_ctype, agg = _build_chain(self._stages, arr_ctypes, [0])
        casts = "\n".join(f"    {c}* a{j} = reinterpret_cast<{c}*>(p_a{j});"
                          for j, c in enumerate(arr_ctypes))
        entry_ptrs = "".join(f"void* p_a{j}, " for j in range(len(arr_ctypes)))
        if agg is not None:
            # collect: extra out-buffer pointer; count returned via finalize result.
            entry_ptrs += "void* p_agg_out, "
            term = ".finalize_with_result();"
            getres = ("    cudaEventRecord(__a); auto h = fin.submit(seed); e->launch_tasks();\n"
                      "    cudaEventRecord(__b); cudaEventSynchronize(__b); *h_out = (unsigned long long)h.get();")
            out_param = ", unsigned long long* h_out, double* __ms"
        elif has_reduce:
            term = ".finalize_with_result();"
            getres = ("    cudaEventRecord(__a); auto h = fin.submit(seed); e->launch_tasks();\n"
                      "    cudaEventRecord(__b); cudaEventSynchronize(__b); *h_out = h.get();")
            out_param = f", {result_ctype}* h_out, double* __ms"
        else:
            term = ".finalize();"
            getres = ("    cudaEventRecord(__a); fin.submit(seed); e->launch_tasks();\n"
                      "    cudaEventRecord(__b); cudaEventSynchronize(__b);")
            out_param = ", double* __ms"
        src = f'''
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/core/frontier.cuh>
#include <andes/core/future.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <cuda_runtime.h>
using namespace andes;
using Exec = Executor<GpuTaskBase*>;
{_REDUCE_PRELUDE}
{chr(10).join(structs)}

extern "C" int andes_py_run(void* exec_v, void* pool_v, {entry_ptrs}long long seed{out_param}) {{
    andes::global_gallatin_singleton::write_instance((andes::global_allocator_type*)pool_v);
    auto* e = reinterpret_cast<Exec*>(exec_v);
{casts}
    cudaEvent_t __a,__b; cudaEventCreate(&__a); cudaEventCreate(&__b);
    auto fin = flow(e)
{chr(10).join(chain)}
{term}
{getres}
    if (__ms) {{ float __f=0; cudaEventElapsedTime(&__f, __a, __b); *__ms=(double)__f; }}
    return 0;
}}
'''
        return src, has_reduce, result_ctype, agg, None

    def _gen_abk(self, arr_ctypes):
        """Codegen for a terminal aggregate_by_key: prepend .set_table_size, build
        the preceding stages, emit a combined (key,value) functor, then a fixed
        copy-out tail (iterate slots -> filter filled -> reduce each group's value
        vector -> atomically append (key, reduced) to flat host-visible buffers).
        Returns (src, False, None, None, (kc, vc, max_keys))."""
        key_fn, val_fn, reducer, cap, max_keys = self._stages[-1][1]
        pre = self._stages[:-1]
        structs, chain, cur, _, _, _ = _build_chain(pre, arr_ctypes, [0])
        inc = cur
        key_expr, kc = _abk_expr(key_fn, inc, arr_ctypes)
        if val_fn is None:                       # count per key
            vc, val_expr = "long long", "1"
            reduce_body = "        long long acc = (long long)sz;"
        else:
            val_expr, vc = _abk_expr(val_fn, inc, arr_ctypes)
            ident, _ = _reducer_bits(reducer.kind, vc)
            combine = reducer.combine("acc", "v")
            reduce_body = (f"        {vc} acc = ({vc})( {ident} );\n"
                           f"        for (unsigned long long i = 0; i < sz; i++) "
                           f"{{ {vc} v = ({vc})((*vv)[i]); acc = ( {combine} ); }}")
        members = " ".join(f"{c}* a{j};" for j, c in enumerate(arr_ctypes))
        ctor = ", ".join(f"a{j}" for j in range(len(arr_ctypes)))
        casts = "\n".join(f"    {c}* a{j} = reinterpret_cast<{c}*>(p_a{j});"
                          for j, c in enumerate(arr_ctypes))
        entry_ptrs = "".join(f"void* p_a{j}, " for j in range(len(arr_ctypes)))
        pre_chain = "\n".join(chain)
        src = f'''
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/operations/reducer_wrapper.cuh>
#include <cuda_runtime.h>
using namespace andes;
using Exec = Executor<GpuTaskBase*>;
{_REDUCE_PRELUDE}
struct PyAbkSetSize {{ unsigned long long cap;
    template<class C, class... A> __device__ DIMS<1> operator()(C& ctx, A...) const {{ return DIMS<1>((uint64_t)cap); }} }};
{chr(10).join(structs)}
struct PyAbk {{ {members}
    template<class C> __device__ CudaTuple<{kc}, {vc}> operator()(C& ctx, {inc} __x) const {{
        return wrap( ({kc})( {key_expr} ), ({vc})( {val_expr} ) );
    }} }};
struct PyAbkSpawnCap {{ template<class C, class T> __device__ DIMS<1> operator()(C& ctx, T* table) const {{ return DIMS<1>(table->capacity); }} }};
struct PyAbkPass {{ template<class C, class T> __device__ CudaTuple<T*, uint32_t> operator()(C& ctx, T* table) const {{ return wrap(table, (uint32_t)ctx.get_task_id()); }} }};
struct PyAbkFilled {{ template<class C, class T> __device__ bool operator()(C& ctx, T* table, uint32_t index) const {{ return table->is_index_filled(index); }} }};
struct PyAbkCopy {{ {kc}* keys; {vc}* vals; unsigned long long* ctr; unsigned long long cap;
    template<class C, class T> __device__ CudaTuple<unsigned long long> operator()(C& ctx, T* table, uint32_t index) const {{
        auto kv = table->get_by_index(index);
        {kc} key = ({kc})kv.template get<0>();
        auto* vv = kv.template get<1>();
        unsigned long long sz = (unsigned long long)vv->size();
{reduce_body}
        unsigned long long pos = atomicAdd(ctr, (unsigned long long)1);
        if (pos < cap) {{ keys[pos] = key; vals[pos] = acc; }}
        return wrap((unsigned long long)1);
    }} }};
struct PyAbkCount {{ __host__ __device__ static unsigned long long identity() {{ return 0; }}
    __device__ static unsigned long long combine(unsigned long long a, unsigned long long b) {{ return a + b; }}
    __device__ static void commit(unsigned long long* acc, unsigned long long v) {{ atomicAdd(acc, v); }} }};

extern "C" int andes_py_run(void* exec_v, void* pool_v, {entry_ptrs}void* p_keys, void* p_vals, void* p_ctr, long long seed, unsigned long long* h_out, double* __ms) {{
    andes::global_gallatin_singleton::write_instance((andes::global_allocator_type*)pool_v);
    auto* e = reinterpret_cast<Exec*>(exec_v);
{casts}
    cudaEvent_t __a,__b; cudaEventCreate(&__a); cudaEventCreate(&__b);
    auto fin = flow(e)
        .set_table_size(PyAbkSetSize{{ (unsigned long long){int(cap)} }})
{pre_chain}
        .aggregate_by_key(PyAbk{{ {ctor} }})
        .for_each(PyAbkSpawnCap{{}})
        .transform(PyAbkPass{{}})
        .filter(PyAbkFilled{{}})
        .transform(PyAbkCopy{{ reinterpret_cast<{kc}*>(p_keys), reinterpret_cast<{vc}*>(p_vals), reinterpret_cast<unsigned long long*>(p_ctr), (unsigned long long){int(max_keys)} }})
        .reduce(ReducerWrapper<PyAbkCount>{{}})
        .finalize_with_result();
    cudaEventRecord(__a); auto h = fin.submit(seed); e->launch_tasks();
    cudaEventRecord(__b); cudaEventSynchronize(__b); *h_out = (unsigned long long)h.get();
    if (__ms) {{ float __f=0; cudaEventElapsedTime(&__f, __a, __b); *__ms=(double)__f; }}
    return 0;
}}
'''
        return src, False, None, None, (kc, vc, max_keys)

    def _gen_wave(self, arr_ctypes):
        """Codegen for a terminal wave: the wave is both source and terminal. A
        sync selector advances the generation index and returns the next wave's
        thread count (0 stops); the body runs per-thread each generation. Submits
        the -1 sentinel; returns the void 5-tuple (result lands in device_arrays)."""
        if len(self._stages) != 1:
            raise ValueError("wave() must be the sole stage of the flow: "
                             "flow([...]).wave(body, width, waves)")
        body_fn, width, waves = self._stages[0][1]
        if callable(width):        # data-dependent per-wave width: width(gen)
            wvalp, _, wbody, _ = _stage_ast(width)
            width_expr = _Transpiler({wvalp}, rename={wvalp: "gen"},
                                     consts=_captured_consts(width)).visit(wbody)
            width_expr = f"(uint32_t)( {width_expr} )"
        else:
            width_expr = f"(uint32_t){int(width)}"
        valp, arr_params, body_node, is_lambda = _stage_ast(body_fn)
        k = len(arr_params)
        base_vt = {p: c for p, c in zip(arr_params, arr_ctypes[:k])}
        base_vt[valp] = "long long"
        consts = _captured_consts(body_fn)
        if is_lambda:
            expr = _Transpiler(set(base_vt), consts=consts).visit(body_node)
            body_stmts = f"        {expr};"
        else:
            gen = _StmtGen(base_vt, "long long", consts=consts, wrap_return="void")
            gen.hoist(body_node.body)
            for s in body_node.body:
                gen.visit(s)
            body_stmts = "\n".join(gen.lines)
        members = " ".join(f"{c}* {p};" for p, c in zip(arr_params, arr_ctypes[:k]))
        ctor = ", ".join(f"a{j}" for j in range(k))
        casts = "\n".join(f"    {c}* a{j} = reinterpret_cast<{c}*>(p_a{j});"
                          for j, c in enumerate(arr_ctypes))
        entry_ptrs = "".join(f"void* p_a{j}, " for j in range(len(arr_ctypes)))
        src = f'''
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/core/wave.cuh>
#include <andes/utils/global_allocator.cuh>
#include <cuda_runtime.h>
using namespace andes;
using Exec = Executor<GpuTaskBase*>;
{_REDUCE_PRELUDE}
struct PyWave {{ {members}
    template<class Ctx> __device__ CudaTuple<> operator()(Ctx& ctx, long long {valp}) const {{
        if ({valp} < 0 || {valp} >= (long long){int(waves)}) {{ ctx.kill_task(); return wrap(); }}
{body_stmts}
        ctx.kill_task();
        return wrap();
    }} }};
struct PyWaveSel {{
    __device__ uint32_t operator()(long long& gen) const {{
        ++gen;
        return (gen < (long long){int(waves)}) ? {width_expr} : 0u;
    }} }};

extern "C" int andes_py_run(void* exec_v, void* pool_v, {entry_ptrs}long long seed, double* __ms) {{
    andes::global_gallatin_singleton::write_instance((andes::global_allocator_type*)pool_v);
    auto* e = reinterpret_cast<Exec*>(exec_v);
{casts}
    (void)seed;
    cudaEvent_t __a,__b; cudaEventCreate(&__a); cudaEventCreate(&__b);
    cudaEventRecord(__a);
    flow(e).wave(PyWave{{ {ctor} }}, wave_sync(PyWaveSel{{}})).finalize().submit((long long)(-1));
    e->launch_tasks();
    cudaEventRecord(__b); cudaEventSynchronize(__b);
    if (__ms) {{ float __f=0; cudaEventElapsedTime(&__f, __a, __b); *__ms=(double)__f; }}
    return 0;
}}
'''
        return src, False, None, None, None

    def _agg_capacity(self):
        """Element ctype + capacity of a terminal aggregate stage (or None)."""
        for kind, payload in self._stages:
            if kind == "aggregate":
                return payload[1]
        return None

    def run(self, seed=0):
        """Compile + execute the flow (persistent context). `seed` is the value
        threaded into the first stage (the run() arg-pack). Returns the reduce
        result (if the flow ends in .reduce), the collected list (if it ends in
        .aggregate), else None (mutations persist in the device_arrays in place)."""
        global LAST_GPU_MS
        ctx = _Ctx.get()
        src, has_reduce, result_ctype, agg, abk = self._gen()
        so = _compile_cached(src, self.arch, _scrape_includes(_find_build_dir()))
        lib = _cdll(so)
        base = [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_void_p] * len(self._arrays) + [ctypes.c_longlong]
        ms = ctypes.c_double(0)
        call = [ctypes.c_void_p(ctx.exec), ctypes.c_void_p(ctx.pool)]
        call += [ctypes.c_void_p(a.dptr) for a in self._arrays]
        call += [ctypes.c_longlong(seed)]
        if abk is not None:
            kc, vc, max_keys = abk
            ck, cv = _CT_BY_CTYPE[kc], _CT_BY_CTYPE[vc]
            m = max(1, int(max_keys))
            dk = ctx.lib.andes_rt_alloc(ctypes.c_ulonglong(m * ctypes.sizeof(ck)))
            dv = ctx.lib.andes_rt_alloc(ctypes.c_ulonglong(m * ctypes.sizeof(cv)))
            dctr = ctx.lib.andes_rt_alloc(ctypes.c_ulonglong(8))
            ctx.lib.andes_rt_upload(ctypes.c_void_p(dctr), (ctypes.c_ulonglong * 1)(0), 8)
            cnt = ctypes.c_ulonglong(0)
            call = [ctypes.c_void_p(ctx.exec), ctypes.c_void_p(ctx.pool)]
            call += [ctypes.c_void_p(a.dptr) for a in self._arrays]
            call += [ctypes.c_void_p(dk), ctypes.c_void_p(dv), ctypes.c_void_p(dctr),
                     ctypes.c_longlong(seed), ctypes.byref(cnt), ctypes.byref(ms)]
            lib.andes_py_run.argtypes = (
                [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_void_p] * len(self._arrays)
                + [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong,
                   ctypes.c_void_p, ctypes.c_void_p])
            lib.andes_py_run.restype = ctypes.c_int
            if lib.andes_py_run(*call) != 0:
                for p in (dk, dv, dctr):
                    ctx.lib.andes_rt_free(ctypes.c_void_p(p))
                raise RuntimeError("flow andes_py_run (aggregate_by_key) failed")
            LAST_GPU_MS = ms.value
            n = min(int(cnt.value), int(max_keys))
            khost, vhost = (ck * max(1, n))(), (cv * max(1, n))()
            if n:
                ctx.lib.andes_rt_download(khost, ctypes.c_void_p(dk), n * ctypes.sizeof(ck))
                ctx.lib.andes_rt_download(vhost, ctypes.c_void_p(dv), n * ctypes.sizeof(cv))
            for p in (dk, dv, dctr):
                ctx.lib.andes_rt_free(ctypes.c_void_p(p))
            kconv = float if kc in _FLOAT_CTYPES else int
            vconv = float if vc in _FLOAT_CTYPES else int
            return {kconv(khost[i]): vconv(vhost[i]) for i in range(n)}
        if agg is not None:
            cap = self._agg_capacity()
            celem = _CT_BY_CTYPE[agg]
            nbytes = max(1, cap) * ctypes.sizeof(celem)
            out_dptr = ctx.lib.andes_rt_alloc(ctypes.c_ulonglong(nbytes))
            cnt = ctypes.c_ulonglong(0)
            # NOTE: p_agg_out goes AFTER the array ptrs and BEFORE the seed (matches
            # the entry signature order). Rebuild the call in that order.
            call = [ctypes.c_void_p(ctx.exec), ctypes.c_void_p(ctx.pool)]
            call += [ctypes.c_void_p(a.dptr) for a in self._arrays]
            call += [ctypes.c_void_p(out_dptr), ctypes.c_longlong(seed)]
            lib.andes_py_run.argtypes = (
                [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_void_p] * len(self._arrays)
                + [ctypes.c_void_p, ctypes.c_longlong, ctypes.c_void_p, ctypes.c_void_p])
            lib.andes_py_run.restype = ctypes.c_int
            call += [ctypes.byref(cnt), ctypes.byref(ms)]
            if lib.andes_py_run(*call) != 0:
                ctx.lib.andes_rt_free(ctypes.c_void_p(out_dptr))
                raise RuntimeError("flow andes_py_run (aggregate) failed")
            LAST_GPU_MS = ms.value
            n = min(int(cnt.value), cap)
            hbuf = (celem * max(1, n))()
            if n:
                ctx.lib.andes_rt_download(hbuf, ctypes.c_void_p(out_dptr), n * ctypes.sizeof(celem))
            ctx.lib.andes_rt_free(ctypes.c_void_p(out_dptr))
            conv = float if agg in _FLOAT_CTYPES else int
            return [conv(hbuf[i]) for i in range(n)]
        if has_reduce:
            cout = _CT_BY_CTYPE[result_ctype]
            out = cout(0)
            lib.andes_py_run.argtypes = base + [ctypes.c_void_p, ctypes.c_void_p]
            lib.andes_py_run.restype = ctypes.c_int
            call += [ctypes.byref(out), ctypes.byref(ms)]
            if lib.andes_py_run(*call) != 0:
                raise RuntimeError("flow andes_py_run failed")
            LAST_GPU_MS = ms.value
            return (float if result_ctype in _FLOAT_CTYPES else int)(out.value)
        lib.andes_py_run.argtypes = base + [ctypes.c_void_p]
        lib.andes_py_run.restype = ctypes.c_int
        call += [ctypes.byref(ms)]
        if lib.andes_py_run(*call) != 0:
            raise RuntimeError("flow andes_py_run failed")
        LAST_GPU_MS = ms.value
        return None


def flow(arrays=(), arch=None):
    """Start an Andes flow over `arrays` (device_arrays). Chain .for_each(n),
    .transform(fn), .filter(fn), .reduce(andes.Sum/Max/Min), then .run()."""
    return Flow(arrays, arch)
