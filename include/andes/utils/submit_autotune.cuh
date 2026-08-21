// SPDX-License-Identifier: BSD-3-Clause
// JIT autotune driver for `.submit_autotune()` on finalized flows.
//
// User contract:
//   1. User writes their flow normally, adding `.block_range<MIN, MAX>()`
//      to any operation they want autotuned:
//
//          auto f = andes::flow(exec)
//              .for_each(GenRange{})
//              .transform(andes::op(AddOne{}).block_range<1, 16>())   // tunable
//              .reduce(andes::ReducerWrapper<SumReducer>{})
//              .finalize_with_result();
//
//      The block_range<MIN,MAX>() carries through to the holder's static
//      `min_block`/`max_block`/`is_tunable` members, which we read at
//      compile time.
//
//   2. User calls `auto result = f.submit_autotune(args...)`. Return type
//      is whatever `f.submit(args...).get()` would have returned.
//
//   3. Build system injects three -D macros (Phase 4 will auto-inject):
//          ANDES_AUTOTUNE_USER_SOURCE  — abs path to the user .cu
//          ANDES_AUTOTUNE_INCLUDES     — semicolon-separated -I paths
//          ANDES_AUTOTUNE_ARCH         — e.g. "sm_120"
//
// What the driver does, per variant:
//   - Walks the flow's holder pack at compile time, extracting each
//     holder's op kind, functor typename (via typeid+demangle), and
//     block-tunability info.
//   - For each candidate at the (first) tunable holder, emits a JIT
//     source that REGENERATES the same flow chain via holder regen,
//     baking `.block<N>()` in at the tunable position. No factory.
//   - nvcc -shared → .so, dlopen RTLD_LOCAL, dlsym, run with a fresh
//     executor, time, capture result through a typed out-pointer.
//   - Picks the winner (min run_ms) and returns its result.

#ifndef ANDES_SUBMIT_AUTOTUNE_CUH
#define ANDES_SUBMIT_AUTOTUNE_CUH

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cxxabi.h>
#include <dlfcn.h>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <semaphore>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <atomic>
#include <typeinfo>
#include <unistd.h>   // getpid — PID-namespaced autotune temp files
#include <utility>
#include <vector>

#include <andes/utils/global_allocator.cuh>
#include <andes/utils/flow_stats_registry.cuh>

// Sentinels so this header parses cleanly when re-included by JIT variants.
// AOT compile -D's these to real values.
#ifndef ANDES_AUTOTUNE_USER_SOURCE
#define ANDES_AUTOTUNE_USER_SOURCE ""
#endif
#ifndef ANDES_AUTOTUNE_INCLUDES
#define ANDES_AUTOTUNE_INCLUDES ""
#endif
#ifndef ANDES_AUTOTUNE_ARCH
#define ANDES_AUTOTUNE_ARCH "sm_120"
#endif

namespace andes {

// Forward-declare to avoid pulling in flow.cuh's full body.
template<typename ExecutorType, typename... Holders> class flow;

/// Runtime knobs the user can pass to `.submit_autotune(opts, args...)`.
/// Any field left at its sentinel (-1 for ints) falls back to the matching
/// env var (or a hardcoded default if that's unset too):
///   warmup → ANDES_AUTOTUNE_WARMUP, default 1
///   timed  → ANDES_AUTOTUNE_TIMED,  default 3
struct AutotuneOpts {
    int warmup = -1;
    int timed  = -1;
};

namespace autotune_detail {

// Process-wide mutex guarding every .submit_autotune*() call. Held for the
// duration of a sweep so concurrent autotune invocations from multiple host
// threads serialize cleanly — they share /tmp/ paths, the gallatin singleton,
// and the cache directory, none of which are designed for concurrent writers.
inline std::mutex& autotune_mutex() {
    static std::mutex m;
    return m;
}

// Process-global, monotonically increasing variant id. The JIT .so paths,
// dlopen handles, and exported symbols are all keyed on this id. Restarting it
// per sweep meant a later sweep reused an earlier sweep's ids: dlopen dedups by
// path (and nothing dlcloses the leaked handles), so the second sweep silently
// got the FIRST sweep's stale kernel for those ids — wrong results, then a crash
// on a signature mismatch. A global counter guarantees every variant across
// every sweep in the process gets a unique id.
inline int next_variant_id_global() {
    static std::atomic<int> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

// Resolve an opts field against an env var with a hardcoded fallback.
inline int resolve_opt(int explicit_val, const char* env_var, int fallback) {
    if (explicit_val >= 0) return explicit_val;
    const char* s = std::getenv(env_var);
    if (!s || !*s) return fallback;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    return (end && end != s && v >= 0) ? (int)v : fallback;
}

// ─── String helpers ─────────────────────────────────────────────────────
inline std::string demangle(const char* mangled) {
    int status = 0;
    char* d = abi::__cxa_demangle(mangled, nullptr, nullptr, &status);
    std::string out = (status == 0 && d) ? std::string(d) : std::string(mangled);
    std::free(d);
    return out;
}
template<typename T>
inline std::string type_name() { return demangle(typeid(T).name()); }

// Effective compile concurrency. Honors env-var overrides so we don't
// oversubscribe inside a SLURM allocation (where hardware_concurrency()
// reports the whole node, not the cpuset given to this job).
//   ANDES_AUTOTUNE_JOBS=N   — explicit override (highest priority)
//   SLURM_CPUS_PER_TASK     — set by sbatch/srun
// Falls back to std::thread::hardware_concurrency() and clamps to ≥ 1.
inline unsigned effective_compile_jobs() {
    auto parse = [](const char* s) -> long {
        if (!s || !*s) return 0;
        char* end = nullptr;
        long v = std::strtol(s, &end, 10);
        return (end && end != s && v > 0) ? v : 0;
    };
    if (long v = parse(std::getenv("ANDES_AUTOTUNE_JOBS"))) return (unsigned)v;
    if (long v = parse(std::getenv("SLURM_CPUS_PER_TASK"))) return (unsigned)v;
    unsigned hc = std::thread::hardware_concurrency();
    return hc ? hc : 1u;
}

// Accepts ';' (legacy sbatch path) or '|' (CMake auto-inject path) as
// separators between -I paths.
inline std::string includes_as_flags(const char* list) {
    std::string out;
    const char* p = list;
    while (*p) {
        const char* end = std::strpbrk(p, ";|");
        size_t len = end ? size_t(end - p) : std::strlen(p);
        if (len) { out += " -I"; out.append(p, len); }
        if (!end) break;
        p = end + 1;
    }
    return out;
}

// ─── Holder introspection ──────────────────────────────────────────────
// One node per holder in the user's flow tree. Composite holders (subflow,
// while_body) have their nested flow's holders attached in `sub_holders`.
// `path` is the index sequence from root to this holder, used as the key
// for per-tunable block overrides during emission.
struct HolderInfo {
    int                     position;
    std::vector<int>        path;
    int                     op_kind;
    std::string             functor_typename;
    uint32_t                block_size;
    uint32_t                min_block;
    uint32_t                max_block;
    bool                    is_tunable;
    bool                    is_tied;        // .tune_fusion() marker
    // Lever B recurse saturate axis (parallel to the block axis; recurse holders
    // are saturate-tunable, not block-tunable).
    uint32_t                saturate;
    uint32_t                min_saturate;
    uint32_t                max_saturate;
    bool                    saturate_tunable;
    std::vector<int>        lead_path;       // path of the lead this holder ties to
                                             // (only valid when is_tied)
    std::vector<HolderInfo> sub_holders;     // for SUBFLOW / WHILE_BODY
};

// Forward declarations for the recursive describe pair.
template<typename Flow> struct describe_flow_helper;
template<typename FlowT>
inline std::vector<HolderInfo> describe_flow_t(std::vector<int> path = {});

template<typename H>
inline HolderInfo describe_holder(int pos, const std::vector<int>& parent_path) {
    HolderInfo info;
    info.position = pos;
    info.path     = parent_path;
    info.path.push_back(pos);
    info.op_kind  = static_cast<int>(H::operation);

    // Functor type — lambda_holder exposes `lambda_type`; for_each_holder /
    // while_condition_holder only expose a typed `lambda` / `condition`
    // member; close_holder / subflow_holder have neither. Probe in order.
    if constexpr (requires { typename H::lambda_type; }) {
        info.functor_typename = type_name<typename H::lambda_type>();
    } else if constexpr (requires(H h) { h.lambda; }) {
        using L = std::decay_t<decltype(std::declval<H&>().lambda)>;
        info.functor_typename = type_name<L>();
    } else if constexpr (requires(H h) { h.condition; }) {
        using L = std::decay_t<decltype(std::declval<H&>().condition)>;
        info.functor_typename = type_name<L>();
    } else {
        info.functor_typename = "<no-functor>";
    }

    info.block_size = H::block_size;
    if constexpr (requires { H::min_block;  }) info.min_block  = H::min_block;  else info.min_block  = 0;
    if constexpr (requires { H::max_block;  }) info.max_block  = H::max_block;  else info.max_block  = 0;
    if constexpr (requires { H::is_tunable; }) info.is_tunable = H::is_tunable; else info.is_tunable = false;
    if constexpr (requires { H::is_tied;    }) info.is_tied    = H::is_tied;    else info.is_tied    = false;
    if constexpr (requires { H::saturate;         }) info.saturate         = H::saturate;         else info.saturate         = 0;
    if constexpr (requires { H::min_saturate;     }) info.min_saturate     = H::min_saturate;     else info.min_saturate     = 0;
    if constexpr (requires { H::max_saturate;     }) info.max_saturate     = H::max_saturate;     else info.max_saturate     = 0;
    if constexpr (requires { H::saturate_tunable; }) info.saturate_tunable = H::saturate_tunable; else info.saturate_tunable = false;

    // Recurse into composite holders. subflow_holder<flow<...>> and
    // while_body_holder<flow<...>> both expose `SubFlowType_t`.
    if constexpr (requires { typename H::SubFlowType_t; }) {
        info.sub_holders = describe_flow_t<typename H::SubFlowType_t>(info.path);
    }

    return info;
}

// Type-only helper — FinalizedFlow (no-result) doesn't keep a flow instance,
// so we need to introspect the flow type directly. Recursive: composite
// holders get their nested flow's holders attached in sub_holders.
template<typename ExecutorType, typename... Holders>
struct describe_flow_helper<flow<ExecutorType, Holders...>> {
    static std::vector<HolderInfo> call(const std::vector<int>& parent_path) {
        std::vector<HolderInfo> out;
        int idx = 0;
        (out.push_back(describe_holder<Holders>(idx++, parent_path)), ...);
        return out;
    }
};
template<typename FlowT>
inline std::vector<HolderInfo> describe_flow_t(std::vector<int> path) {
    return describe_flow_helper<FlowT>::call(path);
}

// Instance overload — used by FinalizedFlowWithResult which stores the flow.
template<typename ExecutorType, typename... Holders>
inline std::vector<HolderInfo>
describe_flow(flow<ExecutorType, Holders...> const&) {
    return describe_flow_t<flow<ExecutorType, Holders...>>();
}

// Walk the holder tree, collecting pointers to all *independent* tunable
// holders. Tied holders (`.tune_fusion()`) are excluded from the sweep axes
// — they ride along on their lead's block.
inline void collect_tunable(const std::vector<HolderInfo>& holders,
                            std::vector<const HolderInfo*>& out) {
    for (const auto& h : holders) {
        if ((h.is_tunable || h.saturate_tunable) && !h.is_tied) out.push_back(&h);
        if (!h.sub_holders.empty()) collect_tunable(h.sub_holders, out);
    }
}

// Return the holder list at the parent level of `path`. For a root path
// (size 1) the root list itself is the parent.
inline const std::vector<HolderInfo>&
parent_holders_of(const std::vector<HolderInfo>& root,
                  const std::vector<int>&         path)
{
    const std::vector<HolderInfo>* level = &root;
    for (size_t d = 0; d + 1 < path.size(); ++d) {
        level = &(*level)[path[d]].sub_holders;
    }
    return *level;
}

// Walk forward from `lead`'s position within its siblings, swallowing every
// immediately-following holder whose `.tune_fusion()` ties back to `lead`.
// Returns `lead`'s path with the last index advanced through the swallow.
//
// Used by linear-mode truncation: when we probe a lead, we want the per-step
// kernel to include the lead AND its tied followers (the whole fused group),
// so the timing reflects what actually runs in production. Without this
// extension the tied holders would be dropped from the probe and we'd be
// measuring an unrealistic prefix.
inline std::vector<int>
extend_trunc_through_ties(const std::vector<HolderInfo>& root,
                          const HolderInfo*              lead)
{
    const auto& siblings = parent_holders_of(root, lead->path);
    const int last_idx = lead->path.back();
    int extended = last_idx;
    while ((size_t)(extended + 1) < siblings.size()) {
        const auto& next = siblings[extended + 1];
        if (next.is_tied && next.lead_path == lead->path) {
            ++extended;
        } else {
            break;
        }
    }
    if (extended == last_idx) return lead->path;
    auto p = lead->path;
    p.back() = extended;
    return p;
}

// Walk each flow level and wire up `lead_path` on every tied holder. Lead
// tracking is scoped to a single flow level: a subflow does not inherit the
// outer's lead. Call this once on the root holder list after describe_flow_t.
// Returns false on any error so the caller can refuse the sweep cleanly.
inline bool link_tied_holders(std::vector<HolderInfo>& holders) {
    bool ok = true;
    auto fmt_path = [](const std::vector<int>& p) {
        std::string s = "@";
        for (size_t i = 0; i < p.size(); ++i) {
            if (i) s += "."; s += std::to_string(p[i]);
        }
        return s;
    };
    std::vector<int> current_lead_path;
    for (auto& h : holders) {
        if (h.is_tunable && !h.is_tied) current_lead_path = h.path;
        if (h.is_tied) {
            if (current_lead_path.empty()) {
                std::fprintf(stderr,
                    "[andes_autotune] holder at path %s uses .tune_fusion() "
                    "but no preceding .block_range<>() lead exists in this "
                    "flow level. Refusing to sweep.\n",
                    fmt_path(h.path).c_str());
                ok = false;
            } else {
                h.lead_path = current_lead_path;
            }
        }
        if (!h.sub_holders.empty()) {
            if (!link_tied_holders(h.sub_holders)) ok = false;
        }
    }
    return ok;
}

// Walk + visit every holder (for diagnostic printing / classification).
template<typename Fn>
inline void visit_holders(const std::vector<HolderInfo>& holders, int depth, Fn&& fn) {
    for (const auto& h : holders) {
        fn(h, depth);
        if (!h.sub_holders.empty()) visit_holders(h.sub_holders, depth + 1, fn);
    }
}

// ─── Op kind classification ────────────────────────────────────────────
// Mirrors enum operator_type in flow.cuh. The driver only needs to recognize
// the user-spellable ops; internal injected ops are skipped silently, and
// composite ops are explicitly flagged as not-yet-supported.
enum class OpClass {
    WithFunctor,   // emits `.method(op(F{}).block<N>())` or `.method(F{})`
    NoFunctor,     // emits `.method()` or `.method<BlockSize>()` (e.g. close)
    Composite,     // takes a nested flow / sub-builder — needs nested regen
    Injected,      // internally added by andes; never appears at user level —
                   //   silently skip if encountered
    Unknown        // sweep aborts with a clean error
};

struct OpInfo {
    OpClass     cls;
    const char* method;     // null when cls == Injected or Unknown
};

inline OpInfo classify_op(int op_kind) {
    // Values mirror flow.cuh's `enum class operator_type` declaration order.
    switch (op_kind) {
        case 0:  return {OpClass::WithFunctor, "transform"};
        case 1:  return {OpClass::WithFunctor, "filter"};
        case 2:  return {OpClass::WithFunctor, "reduce"};
        case 3:  return {OpClass::WithFunctor, "deterministic_reduce"};
        case 4:  return {OpClass::WithFunctor, "deterministic_aggregate"};
        case 5:  return {OpClass::Injected,    nullptr};  // EXTRACT_AGGREGATE_RESULT
        case 6:  return {OpClass::WithFunctor, "for_each"};
        case 7:  return {OpClass::WithFunctor, "aggregate"};
        case 8:  return {OpClass::WithFunctor, "aggregate_by_key"};
        case 9:  return {OpClass::WithFunctor, "recurse"};
        case 10: return {OpClass::Injected,    nullptr};  // BUILD_METADATA
        case 11: return {OpClass::Injected,    nullptr};  // EXTRACT_REDUCER_RESULT
        case 12: return {OpClass::Composite,   "subflow"};
        case 13: return {OpClass::Composite,   "while_loop"};   // WHILE_CONDITION
        case 14: return {OpClass::Composite,   "while_loop"};   // WHILE_BODY (paired)
        case 15: return {OpClass::Injected,    nullptr};  // AGGREGATE_PASSTHROUGH
        case 16: return {OpClass::NoFunctor,   "close"};
        case 17: return {OpClass::Injected,    nullptr};  // CLOSE_PASSTHROUGH
        case 18: return {OpClass::WithFunctor, "carry"};
        default: return {OpClass::Unknown,     nullptr};
    }
}

// Backwards-compat shim used by debug printing.
inline const char* method_for_op(int op_kind) {
    return classify_op(op_kind).method;
}

// ─── Flow-structure rendering (ANDES_STATS report) ─────────────────────────
// Render a describe_flow_t<Flow>() holder tree into an indented, human-readable
// block. Internal (Injected) ops are skipped so the user sees only the chain
// they wrote; composite ops (subflow / while_loop) recurse one level indented.
inline void render_flow_holders(const std::vector<HolderInfo>& holders,
                                std::string& out, int depth) {
    for (const auto& h : holders) {
        OpInfo oi = classify_op(h.op_kind);
        if (oi.cls == OpClass::Injected) continue;   // internal op — hide
        const char* method = oi.method ? oi.method : "<op>";
        out += std::string(2 + depth * 2, ' ');
        out += "[" + std::to_string(h.position) + "] ";
        std::string m = method;
        out += m;
        if (m.size() < 12) out += std::string(12 - m.size(), ' ');
        if (h.functor_typename != "<no-functor>" && !h.functor_typename.empty()) {
            std::string fn = h.functor_typename;
            if (fn.size() > 48) fn = fn.substr(0, 45) + "...";  // keep tidy
            out += " " + fn;
        }
        out += "  block=" + std::to_string(h.block_size);
        if (h.saturate_tunable && h.saturate) out += " saturate=" + std::to_string(h.saturate);
        out += "\n";
        if (!h.sub_holders.empty()) render_flow_holders(h.sub_holders, out, depth + 1);
    }
}

inline std::string render_flow_structure(const std::vector<HolderInfo>& holders) {
    std::string out;
    render_flow_holders(holders, out, 0);
    return out;
}

// Describe FlowT and register its rendered structure for the ANDES_STATS report.
// Called from the submit path (guarded by #ifdef ANDES_STATS at the call site).
template<typename FlowT>
inline void register_flow_structure_for_stats() {
    FlowStatsRegistry::instance().register_structure(
        render_flow_structure(describe_flow_t<FlowT>()));
}

// ─── Source emission via holder regen ──────────────────────────────────

// Operator-type sentinels for enum values we need to special-case during
// emission. (We avoid `#include`ing the enum's definition here to keep this
// header light; the values match operator_type's declaration order.)
constexpr int kOpSubflow         = 12;
constexpr int kOpWhileCondition  = 13;
constexpr int kOpWhileBody       = 14;

using OverrideMap = std::map<std::vector<int>, int>;

inline int lookup_override(const OverrideMap& m, const std::vector<int>& path) {
    auto it = m.find(path);
    return it == m.end() ? -1 : it->second;
}

// `trunc_path` empty == no truncation at this level. Otherwise:
//   trunc_path[0]   = stop index at THIS level (inclusive)
//   trunc_path[1:]  = remaining path passed to recursion when we reach the
//                     holder at trunc_path[0]; empty after that means
//                     "do not recurse into a sub-chain past this point"
inline std::string emit_chain(const std::vector<HolderInfo>& holders,
                              const OverrideMap&             overrides,
                              int                            indent,
                              const std::vector<int>&        trunc_path = {});

// Returns the chained-method text for a single non-composite holder.
inline std::string emit_simple_call(const HolderInfo& h, int override_block) {
    auto info = classify_op(h.op_kind);
    switch (info.cls) {
        case OpClass::Injected: return "";

        case OpClass::NoFunctor: {
            std::ostringstream s;
            s << "." << info.method;
            if (h.block_size > 1) s << "<" << h.block_size << ">";
            s << "()";
            return s.str();
        }

        case OpClass::WithFunctor: {
            // Flow-chained .block<N>() — keep block tied to the flow, not
            // to the op_builder. See memory/block_range_on_flow.md.
            //
            // override_block here is already path-resolved by the caller:
            //   - independent tunable: own path's chosen block
            //   - tied (.tune_fusion()):  lead's chosen block (caller looks
            //                              up h.lead_path in the override map)
            //   - non-tunable:            <0 (use compile-time default)
            std::ostringstream s;
            s << "." << info.method << "(" << h.functor_typename << "{})";
            // Lever B saturate axis (recurse->reduce coarsening). For a
            // saturate-tunable holder the resolved override IS the chosen saturate;
            // otherwise fall back to the holder's compile-time saturate. Recurse
            // holders are block_size==1, so the block branch below is a no-op
            // for them and we return here.
            if (h.saturate_tunable || h.saturate > 0) {
                int cut = -1;
                if (h.saturate_tunable && override_block > 0) cut = override_block;
                else if (h.saturate > 0)                       cut = static_cast<int>(h.saturate);
                if (cut > 0) s << ".template saturate<" << cut << ">()";
                return s.str();
            }
            int block_to_use = -1;
            if (override_block > 0)        block_to_use = override_block;
            else if (h.block_size > 1)      block_to_use = h.block_size;
            if (block_to_use > 0) {
                s << ".template block<" << block_to_use << ">()";
            }
            return s.str();
        }

        // Composites are handled by emit_chain directly.
        default: return "";
    }
}

// Emit a `.method(...)` chain for the holders of one flow level. Recurses
// into composite holders' nested flows. When `trunc_path` is non-empty,
// stops at index `trunc_path[0]` (inclusive) and passes the remaining suffix
// to the recursive call for that level's composite holder (if any).
inline std::string emit_chain(const std::vector<HolderInfo>& holders,
                              const OverrideMap&             overrides,
                              int                            indent,
                              const std::vector<int>&        trunc_path)
{
    std::string pad(indent, ' ');
    const int stop_at = trunc_path.empty() ? -1 : trunc_path[0];

    // The path to pass down when recursing into the composite at stop_at.
    // Empty when (a) no truncation, or (b) the path terminates AT this level
    // (trunc_path has only one segment). Empty inner truncation = "no
    // truncation in the sub-chain" — emit the whole inner flow.
    std::vector<int> inner_trunc;
    if (trunc_path.size() > 1) {
        inner_trunc.assign(trunc_path.begin() + 1, trunc_path.end());
    }

    std::ostringstream s;
    for (size_t i = 0; i < holders.size(); ++i) {
        if (stop_at >= 0 && (int)i > stop_at) break;
        const auto& h = holders[i];

        const bool is_trunc_target = (stop_at >= 0 && (int)i == stop_at);
        const std::vector<int>& recurse_trunc =
            is_trunc_target ? inner_trunc : std::vector<int>{};

        if (h.op_kind == kOpSubflow) {
            s << pad << ".subflow(\n"
              << pad << "    andes::flow(exec)\n"
              << emit_chain(h.sub_holders, overrides, indent + 8, recurse_trunc)
              << pad << ")\n";
            continue;
        }
        if (h.op_kind == kOpWhileCondition) {
            // Pair with the next WHILE_BODY holder.
            if (i + 1 >= holders.size() ||
                holders[i + 1].op_kind != kOpWhileBody) {
                std::fprintf(stderr,
                    "[andes_autotune] WHILE_CONDITION without WHILE_BODY at "
                    "path[%zu] — flow malformed?\n", i);
                continue;
            }
            const HolderInfo& body = holders[i + 1];
            // Inner truncation applies when stop_at points at the BODY
            // (the typical case for a nested tunable in while_body). For
            // stop_at at the condition itself, recurse_trunc is empty and
            // the full body is emitted (condition isn't tunable anyway).
            const bool body_is_target = (stop_at >= 0 && (int)(i + 1) == stop_at);
            const std::vector<int>& body_trunc =
                body_is_target ? inner_trunc : std::vector<int>{};
            s << pad << ".while_loop(\n"
              << pad << "    " << h.functor_typename << "{},\n"
              << pad << "    andes::flow(exec)\n"
              << emit_chain(body.sub_holders, overrides, indent + 8, body_trunc)
              << pad << ")\n";
            ++i;  // skip the paired body holder
            continue;
        }
        if (h.op_kind == kOpWhileBody) continue;  // already consumed

        // Tied holders look up their LEAD's path; everyone else uses their own.
        const std::vector<int>& lookup_path =
            (h.is_tied && !h.lead_path.empty()) ? h.lead_path : h.path;
        std::string call = emit_simple_call(
            h, lookup_override(overrides, lookup_path));
        if (!call.empty()) s << pad << call << "\n";
    }
    return s.str();
}

// `trunc_path`:
//   empty   → no truncation, emit the entire holder tree
//   non-empty → the lead's full root → … → leaf path. emit_chain stops at
//              trunc_path[0] at the root level and recurses with the
//              suffix into composite holders. Used by linear-mode sweeps
//              to measure the prefix ending at the current lead — possibly
//              nested inside a subflow / while_body. Always emits the
//              `.finalize()` (no-result) variant because the original
//              terminal is dropped.
inline std::string emit_variant_source(
    const std::vector<HolderInfo>&  holders,
    const OverrideMap&              overrides,
    const std::string&              exec_typename,
    const std::string&              result_typename,   // "void" for fire-and-forget
    const std::vector<std::string>& arg_typenames,
    const std::string&              user_source_path,
    int                             variant_id,
    bool                            has_result,
    const std::vector<int>&         trunc_path = {})
{
    // Truncation forces fire-and-forget regardless of where in the tree it
    // hits — the original terminal is no longer in the emitted chain.
    if (!trunc_path.empty()) {
        has_result = false;
    }

    std::ostringstream s;
    s << "// AUTO-GENERATED JIT variant — do not edit.\n";
    s << "#define ANDES_AUTOTUNE_VARIANT 1\n";
    s << "#include \"" << user_source_path << "\"\n\n";
    s << "#include <tuple>\n\n";
    s << "using ExecAT_ = " << exec_typename     << ";\n";
    if (has_result) s << "using ResAT_  = " << result_typename << ";\n";
    s << "using PoolAT_ = andes::global_allocator_type;\n";

    // Reconstruct the same std::tuple<Args...> the AOT side packed.
    s << "using ArgsAT_ = std::tuple<";
    for (size_t i = 0; i < arg_typenames.size(); ++i) {
        if (i) s << ", ";
        s << arg_typenames[i];
    }
    s << ">;\n\n";

    // The entry runs `warmup + timed` iterations against a single fresh
    // executor; only the timed iterations contribute to *best_ms_out
    // (min over runs). cudaEvent timing brackets each iteration's
    // submit→launch→get critical section to filter host-side jitter.
    s << "extern \"C\" int andes_autotune_variant_" << variant_id
      << "(void* exec_v, void* pool_v, void* args_v, void* out_v,\n"
      << "    int warmup, int timed, double* best_ms_out) {\n";
    s << "    auto* exec = reinterpret_cast<ExecAT_*>(exec_v);\n";
    s << "    auto* pool = reinterpret_cast<PoolAT_*>(pool_v);\n";
    s << "    auto* __args = reinterpret_cast<ArgsAT_*>(args_v);\n";
    s << "    (void)__args;  // tolerate zero-arg submit\n";
    if (!has_result) s << "    (void)out_v;\n";

    s << "    andes::global_gallatin_singleton::write_instance(pool);\n";
    s << "    auto __af = andes::flow(exec)\n";
    s << emit_chain(holders, overrides, /*indent=*/8, trunc_path);
    s << "        ." << (has_result ? "finalize_with_result" : "finalize")
      << "();\n";

    s << "    cudaEvent_t __t0, __t1;\n";
    s << "    cudaEventCreate(&__t0); cudaEventCreate(&__t1);\n";
    if (has_result) s << "    ResAT_ __r{};\n";
    s << "    float __best = 1e30f;\n";
    s << "    for (int __i = 0; __i < warmup + timed; ++__i) {\n";
    s << "        cudaEventRecord(__t0, 0);\n";
    if (has_result) s << "        auto __h = __af.submit(";
    else            s << "        __af.submit(";
    for (size_t i = 0; i < arg_typenames.size(); ++i) {
        if (i) s << ", ";
        s << "std::get<" << i << ">(*__args)";
    }
    s << ");\n";
    s << "        exec->launch_tasks();\n";
    if (has_result) s << "        __r = __h.get();\n";
    s << "        cudaEventRecord(__t1, 0);\n";
    s << "        cudaEventSynchronize(__t1);\n";
    s << "        if (__i >= warmup) {\n";
    s << "            float __ms = 0.0f;\n";
    s << "            cudaEventElapsedTime(&__ms, __t0, __t1);\n";
    s << "            if (__ms < __best) __best = __ms;\n";
    s << "        }\n";
    s << "    }\n";
    s << "    cudaEventDestroy(__t0); cudaEventDestroy(__t1);\n";
    s << "    *best_ms_out = (double)__best;\n";
    if (has_result) s << "    *reinterpret_cast<ResAT_*>(out_v) = __r;\n";
    s << "    return 0;\n";
    s << "}\n";
    return s.str();
}

// ─── Per-variant pipeline, split for parallelism ────────────────────────
// Phase 1 (compile_only): independent across variants, CPU/IO bound, can
//   run in parallel up to hardware_concurrency().
// Phase 2 (load_and_run): touches the GPU and a per-variant fresh
//   executor; must be sequential per the singleton-isolation pattern.

struct CompileArtifacts {
    bool        ok;
    double      compile_ms;
    std::string so_path;
    std::string log_path;
};

inline CompileArtifacts compile_only(
    const std::string& source,
    int                variant_id,
    const std::string& inc_flags,
    const std::string& arch)
{
    // PID- and TMPDIR-namespaced so concurrent autotune runs by different
    // processes/users on a shared machine don't collide in world-writable /tmp
    // (variant_id only disambiguates within one process). The .so persists here
    // until load_and_run() dlopen's it.
    const char* tmpdir_env = std::getenv("TMPDIR");
    const std::string tmpdir = (tmpdir_env && *tmpdir_env) ? std::string(tmpdir_env)
                                                           : std::string("/tmp");
    const std::string base  = tmpdir + "/andes_autotune_" + std::to_string((long long)getpid())
                              + "_v" + std::to_string(variant_id);
    const std::string src_p = base + ".cu";
    const std::string so_p  = base + ".so";
    const std::string log_p = base + ".log";

    { std::ofstream o(src_p); o << source; }

    std::ostringstream cmd;
    cmd << "nvcc -arch=" << arch
        << " --std=c++20 -shared -Xcompiler -fPIC -rdc=true"
        << " --extended-lambda --expt-relaxed-constexpr"
        << inc_flags
        << " " << src_p << " -o " << so_p
        << " > " << log_p << " 2>&1";

    auto t0 = std::chrono::steady_clock::now();
    int rc = std::system(cmd.str().c_str());
    auto t1 = std::chrono::steady_clock::now();
    double compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return {rc == 0, compile_ms, so_p, log_p};
}

inline void dump_log_tail(const std::string& log_path, int max_lines) {
    std::ifstream lf(log_path); std::string ln; int n = 0;
    while (std::getline(lf, ln) && n < max_lines) {
        std::printf("   | %s\n", ln.c_str()); ++n;
    }
}

struct RunOutcome {
    bool   ok;
    double run_ms;
};

template<typename ExecutorT>
inline RunOutcome load_and_run(
    const std::string& so_path,
    int                variant_id,
    ExecutorT*         aot_exec,   // reuse the user's executor (steal current config)
    void*              pool,
    void*              args_buf,
    void*              out_buf,
    int                warmup,
    int                timed,
    bool               verbose)
{
    void* h = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        if (verbose) std::printf("  variant %d dlopen: %s\n", variant_id, dlerror());
        return {false, 0.0};
    }
    std::string sym = "andes_autotune_variant_" + std::to_string(variant_id);
    using JitFn = int(*)(void*, void*, void*, void*, int, int, double*);
    auto fn = reinterpret_cast<JitFn>(dlsym(h, sym.c_str()));
    if (!fn) {
        if (verbose) std::printf("  variant %d dlsym: %s\n", variant_id, dlerror());
        return {false, 0.0};
    }

    // Reuse the caller's (user's) executor — "steal the current config" — so
    // each variant runs with the exact workload sizing the user provisioned. A
    // fresh fixed-size executor mis-provisions: a small pool overflows spawn-
    // heavy flows (e.g. a recurse->reduce being saturate-swept), dropping tasks so
    // the reducer never finalizes (get() throws "future not ready").
    // launch_tasks drains the queues each run, so reuse across variants is safe.
    double best_ms = 0.0;
    fn(reinterpret_cast<void*>(aot_exec), pool, args_buf, out_buf,
       warmup, timed, &best_ms);

    return {true, best_ms};
}

// ─── Candidate enumeration (powers of 2 in [min, max]) ─────────────────
inline std::vector<int> enumerate_pow2(uint32_t lo, uint32_t hi) {
    std::vector<int> v;
    for (uint32_t x = 1; x <= hi; x <<= 1) {
        if (x >= lo) v.push_back(static_cast<int>(x));
    }
    return v;
}

// ─── Saturate candidates: GEOMETRIC (power-of-two) sweep of [lo,hi]. The
// saturation width tracks GPU parallelism and spans orders of magnitude
// (hundreds → tens of thousands), so a geometric sweep covers the space far
// better than a linear one. Includes lo and hi as endpoints.
inline std::vector<int> enumerate_saturate(uint32_t lo, uint32_t hi) {
    std::vector<int> v;
    if (lo == 0 || hi < lo) return v;
    v.push_back(static_cast<int>(lo));
    // start at the first power of two strictly greater than lo
    uint64_t p = 1; while (p <= lo) p <<= 1;
    for (; p < hi; p <<= 1) v.push_back(static_cast<int>(p));
    if (static_cast<uint32_t>(v.back()) != hi) v.push_back(static_cast<int>(hi));
    return v;
}

// ─── Cartesian product of N candidate lists ─────────────────────────────
// Each output combo has size dims.size(), with combo[i] picked from dims[i].
// Order is lexicographic so combo[0] is the fastest-cycling dim (more useful
// for incremental debugging: variant 0 = all-lows, variant K = ascending in
// first dim).
inline std::vector<std::vector<int>>
cartesian_product(const std::vector<std::vector<int>>& dims) {
    std::vector<std::vector<int>> out;
    if (dims.empty()) return out;
    for (const auto& d : dims) {
        if (d.empty()) return out;  // any empty axis → no product
    }
    std::vector<size_t> idx(dims.size(), 0);
    while (true) {
        std::vector<int> combo(dims.size());
        for (size_t i = 0; i < dims.size(); ++i) combo[i] = dims[i][idx[i]];
        out.push_back(std::move(combo));
        // increment LSB-first
        size_t i = 0;
        for (; i < dims.size(); ++i) {
            if (++idx[i] < dims[i].size()) break;
            idx[i] = 0;
        }
        if (i == dims.size()) break;
    }
    return out;
}

// Knobs read from env. Cheap to recompute each call.
inline int env_int(const char* name, int default_) {
    const char* s = std::getenv(name);
    if (!s || !*s) return default_;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    return (end && end != s && v >= 0) ? (int)v : default_;
}

// ─── Persistent winner cache ────────────────────────────────────────────
// Fingerprint captures everything that, if changed, should invalidate the
// cache: arch, executor type, user source path, every holder's op kind +
// functor name + tunability bounds + tie info. Two runs with the same
// fingerprint share the same valid winners.
//
// Cache file format is a small flat text — one path per line + a header.
// Human-readable so users can copy winners into their source as `.block<N>()`
// calls and remove `.submit_autotune()` entirely.

inline std::string compute_fingerprint(
    const std::vector<HolderInfo>& holders,
    const std::string&              exec_typename,
    const std::string&              arch,
    const std::string&              user_source_path)
{
    std::ostringstream key;
    key << "arch=" << arch
        << "\nexec=" << exec_typename
        << "\nsrc="  << user_source_path << "\n";
    auto walk = [&](auto& self, const std::vector<HolderInfo>& hs, int depth) -> void {
        for (const auto& h : hs) {
            key << std::string(depth * 2, ' ')
                << "h op="    << h.op_kind
                << " fn="     << h.functor_typename
                << " bs="     << h.block_size
                << " min="    << h.min_block
                << " max="    << h.max_block
                << " tied="   << (h.is_tied ? 1 : 0);
            if (h.is_tied) {
                key << " lead=";
                for (size_t i = 0; i < h.lead_path.size(); ++i) {
                    if (i) key << ".";
                    key << h.lead_path[i];
                }
            }
            key << "\n";
            if (!h.sub_holders.empty()) self(self, h.sub_holders, depth + 1);
        }
    };
    walk(walk, holders, 0);

    std::hash<std::string> hasher;
    size_t h = hasher(key.str());
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%016zx", h);
    return std::string(buf);
}

inline std::string default_cache_dir() {
    if (const char* env = std::getenv("ANDES_AUTOTUNE_CACHE_DIR")) {
        if (*env) return env;
    }
    if (const char* home = std::getenv("HOME")) {
        return std::string(home) + "/.cache/andes_autotune";
    }
    return "/tmp/andes_autotune_cache";
}

inline std::string cache_path_for(const std::string& fingerprint) {
    return default_cache_dir() + "/" + fingerprint + ".tune";
}

inline bool ensure_cache_dir() {
    const std::string dir = default_cache_dir();
    // mkdir -p — the system call is portable enough; errors are non-fatal.
    std::string cmd = "mkdir -p '" + dir + "' 2>/dev/null";
    return std::system(cmd.c_str()) == 0;
}

// Returns std::nullopt on miss or malformed file. Maps from holder path
// (vector<int>) to chosen block size.
inline std::optional<OverrideMap>
load_winner_cache(const std::string& path) {
    std::ifstream f(path);
    if (!f) return std::nullopt;
    OverrideMap out;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (line[0] != '@') continue;
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string p_str = line.substr(1, colon - 1);      // skip '@'
        std::string v_str = line.substr(colon + 1);
        // Trim whitespace in v_str
        while (!v_str.empty() && std::isspace((unsigned char)v_str.front())) v_str.erase(v_str.begin());
        while (!v_str.empty() && std::isspace((unsigned char)v_str.back()))  v_str.pop_back();

        std::vector<int> p;
        std::stringstream ss(p_str);
        std::string seg;
        bool ok = true;
        while (std::getline(ss, seg, '.')) {
            try { p.push_back(std::stoi(seg)); }
            catch (...) { ok = false; break; }
        }
        int v;
        try { v = std::stoi(v_str); } catch (...) { continue; }
        if (ok && !p.empty()) out[p] = v;
    }
    return out;
}

inline void save_winner_cache(const std::string&             path,
                              const std::string&             fingerprint,
                              const OverrideMap&             winners,
                              double                         winner_ms,
                              const std::string&             arch,
                              const std::vector<HolderInfo>& holders)
{
    std::ofstream f(path);
    if (!f) {
        std::fprintf(stderr, "[andes_autotune] could not write cache to %s\n",
                     path.c_str());
        return;
    }
    f << "# andes_autotune winner cache\n"
      << "# fingerprint=" << fingerprint << "\n"
      << "# arch="         << arch << "\n"
      << "# winner_ms="    << winner_ms << "\n"
      << "# Copy these into your source as .block<N>() to remove autotune entirely.\n";
    // Annotate each lead's functor name so the user can correlate paths to ops.
    auto walk = [&](auto& self, const std::vector<HolderInfo>& hs) -> void {
        for (const auto& h : hs) {
            if (h.is_tunable && !h.is_tied) {
                auto it = winners.find(h.path);
                if (it != winners.end()) {
                    f << "# @";
                    for (size_t i = 0; i < h.path.size(); ++i) {
                        if (i) f << "."; f << h.path[i];
                    }
                    f << " : " << h.functor_typename << "\n";
                }
            }
            if (!h.sub_holders.empty()) self(self, h.sub_holders);
        }
    };
    walk(walk, holders);
    for (const auto& [p, v] : winners) {
        f << "@";
        for (size_t i = 0; i < p.size(); ++i) {
            if (i) f << ".";
            f << p[i];
        }
        f << ": " << v << "\n";
    }
}

// Validate cached winners against current tunable bounds. If anything is
// out of [min_block, max_block], the cache is considered stale.
inline bool winners_valid_for(const OverrideMap&             winners,
                              const std::vector<const HolderInfo*>& leads)
{
    for (const HolderInfo* lead : leads) {
        auto it = winners.find(lead->path);
        if (it == winners.end()) return false;       // missing entry
        int v = it->second;
        if (v < (int)lead->min_block || v > (int)lead->max_block) return false;
    }
    return true;
}

// ─── Main entry: auto-discover tunables, sweep, pick winner ────────────
// `pack` is a std::tuple<Args...> the caller built from the variadic args
// they would have passed to `.submit(...)`. The JIT side reconstructs the
// same tuple type by typeid+demangle on each Args... and casts the pointer.
//
// `baseline_ptr` (optional) is the result of running the AOT flow once
// with the same args; each variant's result is memcmp'd against it and
// flagged FAIL on mismatch, so a buggy variant can't "win" by returning
// fast garbage. Pass nullptr to skip.
template<typename ResultT, typename... ArgTypes, typename FlowInst, typename ExecutorT>
inline ResultT run_sweep_auto(FlowInst const&                 flow_inst,
                              ExecutorT*                      aot_exec,
                              AutotuneOpts                    opts,
                              std::tuple<ArgTypes...> const&  pack,
                              const ResultT*                  baseline_ptr = nullptr)
{
    std::scoped_lock<std::mutex> _lk(autotune_mutex());

    if (std::string(ANDES_AUTOTUNE_USER_SOURCE).empty() ||
        std::string(ANDES_AUTOTUNE_INCLUDES).empty()) {
        std::fprintf(stderr,
            "[andes] submit_autotune: build must -D"
            "ANDES_AUTOTUNE_USER_SOURCE=<abs.cu> and "
            "ANDES_AUTOTUNE_INCLUDES=<i;i;i> on the AOT compile.\n");
        return ResultT{};
    }

    auto holders = describe_flow(flow_inst);
    if (!link_tied_holders(holders)) return ResultT{};

    // Refuse to sweep if any functor / arg type has a name the JIT side
    // cannot spell (anonymous namespace, lambda, or main-local). Without
    // this check nvcc fails on the variant compile with a confusing
    // "<unnamed>::Foo is undefined" error.
    auto unspeakable = [](const std::string& n) -> const char* {
        if (n.find("(anonymous namespace)") != std::string::npos)
            return "(anonymous namespace)";
        if (n.find("<lambda")  != std::string::npos) return "lambda";
        if (n.find("{lambda")  != std::string::npos) return "lambda";
        if (n.find("$_")       != std::string::npos) return "compiler-private name";
        return nullptr;
    };
    {
        bool any_bad = false;
        visit_holders(holders, 0, [&](const HolderInfo& h, int) {
            if (h.functor_typename == "<no-functor>") return;
            if (const char* why = unspeakable(h.functor_typename)) {
                std::fprintf(stderr,
                    "[andes_autotune] holder [%d] functor '%s' is %s — "
                    "the JIT side cannot reference it. Move the type to "
                    "namespace scope.\n",
                    h.position, h.functor_typename.c_str(), why);
                any_bad = true;
            }
        });
        for (const auto& a : std::vector<std::string>{type_name<ArgTypes>()...}) {
            if (const char* why = unspeakable(a)) {
                std::fprintf(stderr,
                    "[andes_autotune] submit() arg type '%s' is %s — "
                    "the JIT side cannot reference it. Move the type to "
                    "namespace scope.\n", a.c_str(), why);
                any_bad = true;
            }
        }
        if (any_bad) return ResultT{};
    }

    // Refuse to sweep if any holder maps to an op kind we don't know how
    // to regen. Composites (subflow / while_loop) ARE supported now;
    // Unknown is still a hard error.
    {
        bool any_unknown = false;
        visit_holders(holders, 0, [&](const HolderInfo& h, int) {
            if (classify_op(h.op_kind).cls == OpClass::Unknown) {
                std::fprintf(stderr,
                    "[andes_autotune] holder at path[",
                    h.position);
                for (size_t i = 0; i < h.path.size(); ++i)
                    std::fprintf(stderr, "%s%d", i ? "," : "", h.path[i]);
                std::fprintf(stderr,
                    "] op_kind=%d is not recognized — extend "
                    "classify_op().\n", h.op_kind);
                any_unknown = true;
            }
        });
        if (any_unknown) return ResultT{};
    }

    // Locate every tunable in the holder tree (recurses into composites).
    std::vector<const HolderInfo*> tunable;
    collect_tunable(holders, tunable);

    if (tunable.empty()) {
        std::fprintf(stderr,
            "[andes_autotune] no tunable holders found in flow — "
            "add .block_range<MIN,MAX>() to an op to enable autotuning.\n");
        return ResultT{};
    }

    const std::string exec_tn = type_name<ExecutorT>();
    const std::string res_tn  = type_name<ResultT>();
    const std::vector<std::string> arg_tns = { type_name<ArgTypes>()... };
    const std::string inc     = includes_as_flags(ANDES_AUTOTUNE_INCLUDES);
    const std::string arch    = ANDES_AUTOTUNE_ARCH;
    void* pool = andes::global_gallatin_singleton::read_instance();

    // ── Persistent winner cache lookup ──────────────────────────────────
    // Skip the sweep if a cache hit exists for this flow. The cache stores
    // only the winning blocks per lead — a fresh JIT compile of the winning
    // variant is still needed to produce the user's result.
    const std::string fingerprint = compute_fingerprint(
        holders, exec_tn, arch, ANDES_AUTOTUNE_USER_SOURCE);
    const std::string cache_path  = cache_path_for(fingerprint);
    const bool cache_disabled = std::getenv("ANDES_AUTOTUNE_NO_CACHE") != nullptr;
    if (!cache_disabled) {
        if (auto cached = load_winner_cache(cache_path)) {
            if (winners_valid_for(*cached, tunable)) {
                std::printf("[andes_autotune] cache hit — %s\n", cache_path.c_str());
                for (const HolderInfo* lead : tunable) {
                    std::printf("  using cached: @");
                    for (size_t i = 0; i < lead->path.size(); ++i) {
                        if (i) std::printf("."); std::printf("%d", lead->path[i]);
                    }
                    std::printf(" -> %d  (%s)\n",
                                (*cached)[lead->path], lead->functor_typename.c_str());
                }
                int variant_id = next_variant_id_global();
                std::string src = emit_variant_source(
                    holders, *cached, exec_tn, res_tn, arg_tns,
                    ANDES_AUTOTUNE_USER_SOURCE, variant_id, /*has_result=*/true);
                auto art = compile_only(src, variant_id, inc, arch);
                if (!art.ok) {
                    std::fprintf(stderr,
                        "[andes_autotune] cached-variant compile failed — falling "
                        "through to full sweep\n");
                    dump_log_tail(art.log_path, 20);
                } else {
                    ResultT res{};
                    void* args_buf = const_cast<void*>(static_cast<const void*>(&pack));
                    const int warmup = resolve_opt(opts.warmup, "ANDES_AUTOTUNE_WARMUP", 1);
                    const int timed  = std::max(1, resolve_opt(opts.timed, "ANDES_AUTOTUNE_TIMED", 3));
                    auto r = load_and_run<ExecutorT>(art.so_path, variant_id, aot_exec, pool,
                                                     args_buf, &res, warmup, timed, true);
                    if (r.ok) {
                        std::printf("[andes_autotune] cached run: %.4f ms\n", r.run_ms);
                        return res;
                    }
                    std::fprintf(stderr,
                        "[andes_autotune] cached variant failed at run time — "
                        "falling through to full sweep\n");
                }
            } else {
                std::printf("[andes_autotune] cache at %s is stale "
                            "(bounds changed); ignoring\n", cache_path.c_str());
            }
        }
    }

    // Cartesian sweep across all tunable holders (anywhere in the tree).
    // Each tunable contributes its own list of power-of-2 candidates in
    // [min_block, max_block]; the sweep visits the full product.
    std::vector<std::vector<int>> per_tunable_cands;
    per_tunable_cands.reserve(tunable.size());
    for (const HolderInfo* th : tunable) {
        per_tunable_cands.push_back(th->saturate_tunable
            ? enumerate_saturate(th->min_saturate, th->max_saturate)
            : enumerate_pow2(th->min_block, th->max_block));
    }
    const auto combos = cartesian_product(per_tunable_cands);

    // count holders for the tree (recursive)
    size_t total_holders = 0;
    visit_holders(holders, 0, [&](const HolderInfo&, int) { ++total_holders; });

    std::printf("[andes_autotune] flow has %zu holders (incl. nested); "
                "%zu tunable; %zu variants total; result=%s\n",
                total_holders, tunable.size(), combos.size(), res_tn.c_str());
    auto fmt_path = [](const std::vector<int>& p) {
        std::string s = "@";
        for (size_t i = 0; i < p.size(); ++i) {
            if (i) s += ".";
            s += std::to_string(p[i]);
        }
        return s;
    };
    visit_holders(holders, 0, [&fmt_path](const HolderInfo& h, int depth) {
        const char* m = method_for_op(h.op_kind);
        if (!m) return;
        std::string pad(depth * 4, ' ');
        if (h.is_tied) {
            std::printf("    %s[%d] .%s(%s)  TIED -> %s\n",
                        pad.c_str(), h.position, m,
                        h.functor_typename.c_str(),
                        h.lead_path.empty() ? "(no lead)" : fmt_path(h.lead_path).c_str());
        } else if (h.is_tunable) {
            std::printf("    %s[%d] .%s(%s) block_range=[%u, %u]  TUNABLE\n",
                        pad.c_str(), h.position, m,
                        h.functor_typename.c_str(),
                        h.min_block, h.max_block);
        } else {
            std::printf("    %s[%d] .%s(%s) block=%u\n",
                        pad.c_str(), h.position, m,
                        h.functor_typename.c_str(), h.block_size);
        }
    });
    if (!arg_tns.empty()) {
        std::printf("    args: ");
        for (size_t i = 0; i < arg_tns.size(); ++i) {
            std::printf("%s%s", i ? ", " : "", arg_tns[i].c_str());
        }
        std::printf("\n");
    }

    // Build a header showing which holder each blocks-column is for. Paths
    // can be multi-segment (e.g. while_body's nested holders), so format
    // each as @a.b.c.
    auto path_str = [](const std::vector<int>& p) {
        std::string s = "@";
        for (size_t i = 0; i < p.size(); ++i) {
            if (i) s += ".";
            s += std::to_string(p[i]);
        }
        return s;
    };
    std::string blocks_hdr = "blocks[";
    for (size_t k = 0; k < tunable.size(); ++k) {
        if (k) blocks_hdr += ",";
        blocks_hdr += path_str(tunable[k]->path);
    }
    blocks_hdr += "]";

    auto combo_str = [](const std::vector<int>& c) {
        std::string s = "[";
        for (size_t i = 0; i < c.size(); ++i) {
            if (i) s += ",";
            s += std::to_string(c[i]);
        }
        s += "]";
        return s;
    };

    struct Outcome {
        int              variant_id;
        std::vector<int> combo;
        double           cms;
        double           rms;
        bool             ok;
        ResultT          res;
    };
    std::vector<Outcome> outcomes(combos.size());

    // ── Phase 1: parallel compile, throttled to fit our cpu allocation ──
    const unsigned max_par = effective_compile_jobs();
    std::counting_semaphore<> sem(max_par);
    std::vector<std::future<CompileArtifacts>> compile_futs;
    compile_futs.reserve(combos.size());

    auto wall_t0 = std::chrono::steady_clock::now();

    std::printf("[andes_autotune] compiling %zu variants in parallel "
                "(max %u concurrent)...\n", combos.size(), max_par);

    for (size_t v = 0; v < combos.size(); ++v) {
        const auto& combo = combos[v];
        OverrideMap overrides;
        for (size_t k = 0; k < tunable.size(); ++k) {
            overrides[tunable[k]->path] = combo[k];
        }
        // Globally-unique id so this variant's .so path / dlopen handle / symbol
        // never collide with another sweep's in the same process.
        const int vid = next_variant_id_global();
        std::string src = emit_variant_source(
            holders, overrides, exec_tn, res_tn, arg_tns,
            ANDES_AUTOTUNE_USER_SOURCE, vid,
            /*has_result=*/true);

        sem.acquire();
        compile_futs.push_back(std::async(std::launch::async,
            [src = std::move(src), vid, &inc, &arch, &sem]() {
                auto a = compile_only(src, vid, inc, arch);
                sem.release();
                return a;
            }));

        outcomes[v].variant_id = vid;
        outcomes[v].combo      = combo;
    }

    // Collect compile artifacts
    std::vector<CompileArtifacts> arts(combos.size());
    for (size_t v = 0; v < combos.size(); ++v) {
        arts[v] = compile_futs[v].get();
        outcomes[v].cms = arts[v].compile_ms;
    }

    auto wall_t1 = std::chrono::steady_clock::now();
    double compile_wall_ms =
        std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    double compile_cpu_ms = 0;
    for (auto& a : arts) compile_cpu_ms += a.compile_ms;
    std::printf("[andes_autotune] compile phase: %.1f ms wall, %.1f ms CPU "
                "(%.1fx speedup)\n",
                compile_wall_ms, compile_cpu_ms,
                compile_cpu_ms / std::max(1.0, compile_wall_ms));

    // ── Phase 2: sequential dlopen + run (GPU-bound, order matters) ──
    const int warmup = resolve_opt(opts.warmup, "ANDES_AUTOTUNE_WARMUP", 1);
    const int timed  = std::max(1, resolve_opt(opts.timed, "ANDES_AUTOTUNE_TIMED", 3));
    std::printf("[andes_autotune] timing: %d warmup + %d timed runs / variant\n",
                warmup, timed);
    std::printf("%-5s %-20s %-12s %-14s %s\n",
                "id", blocks_hdr.c_str(), "compile(ms)",
                "best run(ms)", "result");
    std::printf("----- -------------------- ------------ "
                "-------------- ------\n");

    for (size_t v = 0; v < combos.size(); ++v) {
        const auto& a = arts[v];
        const std::string cstr = combo_str(outcomes[v].combo);
        if (!a.ok) {
            std::printf("%-5zu %-20s %-12.2f COMPILE FAIL\n",
                        v, cstr.c_str(), a.compile_ms);
            dump_log_tail(a.log_path, 20);
            outcomes[v].ok  = false;
            outcomes[v].rms = 0.0;
            continue;
        }

        ResultT res{};
        void* args_buf = const_cast<void*>(static_cast<const void*>(&pack));
        auto r = load_and_run<ExecutorT>(a.so_path, outcomes[v].variant_id, aot_exec,
                                         pool, args_buf, &res, warmup, timed, true);

        bool match = true;
        if (r.ok && baseline_ptr) {
            match = (std::memcmp(&res, baseline_ptr, sizeof(ResultT)) == 0);
        }

        if (r.ok && match) {
            std::printf("%-5zu %-20s %-12.2f %-14.4f ok\n",
                        v, cstr.c_str(), a.compile_ms, r.run_ms);
        } else if (r.ok && !match) {
            std::printf("%-5zu %-20s %-12.2f %-14.4f MISMATCH\n",
                        v, cstr.c_str(), a.compile_ms, r.run_ms);
        } else {
            std::printf("%-5zu %-20s %-12.2f LOAD/RUN FAIL\n",
                        v, cstr.c_str(), a.compile_ms);
        }
        outcomes[v].rms = r.run_ms;
        outcomes[v].ok  = r.ok && match;     // mismatched results can't win
        outcomes[v].res = res;
    }

    Outcome* winner = nullptr;
    for (auto& o : outcomes) {
        if (!o.ok) continue;
        if (!winner || o.rms < winner->rms) winner = &o;
    }
    if (!winner) {
        std::fprintf(stderr, "[andes_autotune] all variants failed\n");
        return ResultT{};
    }
    std::printf("[andes_autotune] winner: variant %d %s at %.4f ms\n",
                winner->variant_id, combo_str(winner->combo).c_str(),
                winner->rms);

    // ── Save winners to cache ───────────────────────────────────────────
    if (!cache_disabled) {
        OverrideMap winning_map;
        for (size_t k = 0; k < tunable.size(); ++k) {
            winning_map[tunable[k]->path] = winner->combo[k];
        }
        ensure_cache_dir();
        save_winner_cache(cache_path, fingerprint, winning_map,
                          winner->rms, arch, holders);
        std::printf("[andes_autotune] winners saved to %s\n",
                    cache_path.c_str());
    }

    return winner->res;
}

// ─── No-result entry point (for FinalizedFlow fire-and-forget) ─────────
// Same sweep mechanics as run_sweep_auto, but the JIT entry calls
// `.finalize()` + fire-and-forget `.submit()` (no `.get()`) and the AOT
// side has nothing to compare against, so no baseline check. Returns
// void.
template<typename FlowT, typename... ArgTypes, typename ExecutorT>
inline void run_sweep_auto_void(ExecutorT*                     aot_exec,
                                AutotuneOpts                   opts,
                                std::tuple<ArgTypes...> const& pack)
{
    std::scoped_lock<std::mutex> _lk(autotune_mutex());

    if (std::string(ANDES_AUTOTUNE_USER_SOURCE).empty() ||
        std::string(ANDES_AUTOTUNE_INCLUDES).empty()) {
        std::fprintf(stderr,
            "[andes] submit_autotune: build must -D"
            "ANDES_AUTOTUNE_USER_SOURCE and ANDES_AUTOTUNE_INCLUDES.\n");
        return;
    }

    auto holders = describe_flow_t<FlowT>();
    if (!link_tied_holders(holders)) return;

    auto unspeakable = [](const std::string& n) -> const char* {
        if (n.find("(anonymous namespace)") != std::string::npos)
            return "(anonymous namespace)";
        if (n.find("<lambda")  != std::string::npos) return "lambda";
        if (n.find("{lambda")  != std::string::npos) return "lambda";
        if (n.find("$_")       != std::string::npos) return "compiler-private name";
        return nullptr;
    };
    {
        bool any_bad = false;
        visit_holders(holders, 0, [&](const HolderInfo& h, int) {
            if (h.functor_typename == "<no-functor>") return;
            if (const char* why = unspeakable(h.functor_typename)) {
                std::fprintf(stderr,
                    "[andes_autotune] holder [%d] functor '%s' is %s — "
                    "move it to namespace scope.\n",
                    h.position, h.functor_typename.c_str(), why);
                any_bad = true;
            }
        });
        if (any_bad) return;
    }
    for (const auto& a : std::vector<std::string>{type_name<ArgTypes>()...}) {
        if (const char* why = unspeakable(a)) {
            std::fprintf(stderr,
                "[andes_autotune] arg type '%s' is %s — "
                "move it to namespace scope.\n", a.c_str(), why);
            return;
        }
    }
    {
        bool any_unknown = false;
        visit_holders(holders, 0, [&](const HolderInfo& h, int) {
            if (classify_op(h.op_kind).cls == OpClass::Unknown) {
                std::fprintf(stderr,
                    "[andes_autotune] holder op_kind=%d unsupported\n",
                    h.op_kind);
                any_unknown = true;
            }
        });
        if (any_unknown) return;
    }

    std::vector<const HolderInfo*> tunable;
    collect_tunable(holders, tunable);
    if (tunable.empty()) {
        std::fprintf(stderr,
            "[andes_autotune] no tunable holders — add .block_range<>().\n");
        return;
    }

    std::vector<std::vector<int>> per_tunable_cands;
    for (const HolderInfo* th : tunable)
        per_tunable_cands.push_back(th->saturate_tunable
            ? enumerate_saturate(th->min_saturate, th->max_saturate)
            : enumerate_pow2(th->min_block, th->max_block));
    const auto combos = cartesian_product(per_tunable_cands);

    const std::string exec_tn = type_name<ExecutorT>();
    const std::vector<std::string> arg_tns = { type_name<ArgTypes>()... };
    const std::string inc     = includes_as_flags(ANDES_AUTOTUNE_INCLUDES);
    const std::string arch    = ANDES_AUTOTUNE_ARCH;
    void* pool = andes::global_gallatin_singleton::read_instance();

    // Cache lookup — same shape as run_sweep_auto's, just no result to return.
    const std::string fingerprint = compute_fingerprint(
        holders, exec_tn, arch, ANDES_AUTOTUNE_USER_SOURCE);
    const std::string cache_path  = cache_path_for(fingerprint);
    const bool cache_disabled = std::getenv("ANDES_AUTOTUNE_NO_CACHE") != nullptr;
    if (!cache_disabled) {
        if (auto cached = load_winner_cache(cache_path)) {
            if (winners_valid_for(*cached, tunable)) {
                std::printf("[andes_autotune] cache hit — %s\n", cache_path.c_str());
                int variant_id = next_variant_id_global();
                std::string src = emit_variant_source(
                    holders, *cached, exec_tn, /*result_typename=*/"void",
                    arg_tns, ANDES_AUTOTUNE_USER_SOURCE, variant_id,
                    /*has_result=*/false);
                auto art = compile_only(src, variant_id, inc, arch);
                if (art.ok) {
                    void* args_buf = const_cast<void*>(static_cast<const void*>(&pack));
                    const int warmup = resolve_opt(opts.warmup, "ANDES_AUTOTUNE_WARMUP", 1);
                    const int timed  = std::max(1, resolve_opt(opts.timed, "ANDES_AUTOTUNE_TIMED", 3));
                    auto r = load_and_run<ExecutorT>(art.so_path, variant_id, aot_exec, pool,
                                                     args_buf, nullptr, warmup, timed, true);
                    if (r.ok) {
                        std::printf("[andes_autotune] cached run: %.4f ms\n", r.run_ms);
                        return;
                    }
                }
                std::fprintf(stderr,
                    "[andes_autotune] cached variant failed — falling through to sweep\n");
            }
        }
    }

    std::printf("[andes_autotune] (fire-and-forget) %zu variants total\n",
                combos.size());

    const unsigned max_par = effective_compile_jobs();
    std::counting_semaphore<> sem(max_par);
    std::vector<std::future<CompileArtifacts>> futs;

    // Globally-unique ids per variant so .so paths / dlopen handles / symbols
    // never collide with another sweep's in the same process (see
    // next_variant_id_global).
    std::vector<int> vids(combos.size());

    auto wall_t0 = std::chrono::steady_clock::now();

    for (size_t v = 0; v < combos.size(); ++v) {
        OverrideMap overrides;
        for (size_t k = 0; k < tunable.size(); ++k)
            overrides[tunable[k]->path] = combos[v][k];
        const int vid = vids[v] = next_variant_id_global();
        std::string src = emit_variant_source(
            holders, overrides, exec_tn, /*result_typename=*/"void",
            arg_tns, ANDES_AUTOTUNE_USER_SOURCE, vid,
            /*has_result=*/false);
        sem.acquire();
        futs.push_back(std::async(std::launch::async,
            [src = std::move(src), vid, &inc, &arch, &sem]() {
                auto a = compile_only(src, vid, inc, arch);
                sem.release();
                return a;
            }));
    }
    std::vector<CompileArtifacts> arts(combos.size());
    for (size_t v = 0; v < combos.size(); ++v) arts[v] = futs[v].get();

    auto wall_t1 = std::chrono::steady_clock::now();
    double compile_wall_ms =
        std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
    std::printf("[andes_autotune] compile phase: %.1f ms wall\n", compile_wall_ms);

    const int warmup = resolve_opt(opts.warmup, "ANDES_AUTOTUNE_WARMUP", 1);
    const int timed  = std::max(1, resolve_opt(opts.timed, "ANDES_AUTOTUNE_TIMED", 3));

    int  winner_id = -1;
    double winner_ms = 1e30;
    std::vector<int> winner_combo;
    for (size_t v = 0; v < combos.size(); ++v) {
        if (!arts[v].ok) {
            std::printf("  v=%zu COMPILE FAIL\n", v);
            dump_log_tail(arts[v].log_path, 20);
            continue;
        }
        void* args_buf = const_cast<void*>(static_cast<const void*>(&pack));
        auto r = load_and_run<ExecutorT>(arts[v].so_path, vids[v], aot_exec, pool,
                                         args_buf, /*out_v=*/nullptr,
                                         warmup, timed, true);
        if (!r.ok) {
            std::printf("  v=%zu LOAD/RUN FAIL\n", v); continue;
        }
        std::printf("  v=%zu best %.4f ms\n", v, r.run_ms);
        if (r.run_ms < winner_ms) {
            winner_ms = r.run_ms; winner_id = (int)v; winner_combo = combos[v];
        }
    }
    if (winner_id >= 0) {
        std::printf("[andes_autotune] winner: variant %d at %.4f ms\n",
                    winner_id, winner_ms);
        if (!cache_disabled) {
            OverrideMap winning_map;
            for (size_t k = 0; k < tunable.size(); ++k) {
                winning_map[tunable[k]->path] = winner_combo[k];
            }
            ensure_cache_dir();
            save_winner_cache(cache_path, fingerprint, winning_map,
                              winner_ms, arch, holders);
            std::printf("[andes_autotune] winners saved to %s\n",
                        cache_path.c_str());
        }
    }
}

// ─── Linear (coordinate-descent) sweep ──────────────────────────────────
// Walks leads in chain order, sweeping each independently with all earlier
// leads locked at their winners and all later leads at default. Per-step
// variants are emitted with the holder chain truncated immediately after
// the lead being measured — `.finalize()` fire-and-forget, no result, no
// downstream work. After all leads are locked, one final FULL run with the
// winning combo produces the user's result and is checked against baseline.
//
// Only root-level leads are supported in linear mode. Subflow / while_body
// nested tunables get the sweep refused with a clear message.
template<typename ResultT, typename... ArgTypes, typename FlowInst, typename ExecutorT>
inline ResultT run_sweep_linear(FlowInst const&                 flow_inst,
                                ExecutorT*                      aot_exec,
                                AutotuneOpts                    opts,
                                std::tuple<ArgTypes...> const&  pack,
                                const ResultT*                  baseline_ptr = nullptr)
{
    std::scoped_lock<std::mutex> _lk(autotune_mutex());
    if (std::string(ANDES_AUTOTUNE_USER_SOURCE).empty() ||
        std::string(ANDES_AUTOTUNE_INCLUDES).empty()) {
        std::fprintf(stderr,
            "[andes] submit_autotune_linear: build must -D"
            "ANDES_AUTOTUNE_USER_SOURCE and ANDES_AUTOTUNE_INCLUDES.\n");
        return ResultT{};
    }

    auto holders = describe_flow(flow_inst);
    if (!link_tied_holders(holders)) return ResultT{};

    // Refuse only unknown ops; nested tunables are fine now that
    // emit_chain truncates recursively along a full lead path.
    {
        bool any_unknown = false;
        visit_holders(holders, 0, [&](const HolderInfo& h, int) {
            if (classify_op(h.op_kind).cls == OpClass::Unknown) any_unknown = true;
        });
        if (any_unknown) {
            std::fprintf(stderr,
                "[andes_autotune_linear] unknown op_kind in flow.\n");
            return ResultT{};
        }
    }

    // Collect every lead (independent tunable, anywhere in the tree) in
    // root → leaf order. Ties ride along, never become leads.
    std::vector<const HolderInfo*> leads;
    collect_tunable(holders, leads);
    if (leads.empty()) {
        std::fprintf(stderr,
            "[andes_autotune_linear] no tunable holders — add .block_range<>().\n");
        return ResultT{};
    }

    const std::string exec_tn = type_name<ExecutorT>();
    const std::string res_tn  = type_name<ResultT>();
    const std::vector<std::string> arg_tns = { type_name<ArgTypes>()... };
    const std::string inc     = includes_as_flags(ANDES_AUTOTUNE_INCLUDES);
    const std::string arch    = ANDES_AUTOTUNE_ARCH;
    void* pool = andes::global_gallatin_singleton::read_instance();
    const int warmup = resolve_opt(opts.warmup, "ANDES_AUTOTUNE_WARMUP", 1);
    const int timed  = std::max(1, resolve_opt(opts.timed, "ANDES_AUTOTUNE_TIMED", 3));
    const unsigned max_par = effective_compile_jobs();

    auto fmt_path = [](const std::vector<int>& p) {
        std::string s = "@";
        for (size_t i = 0; i < p.size(); ++i) {
            if (i) s += "."; s += std::to_string(p[i]);
        }
        return s;
    };

    // Cache hit path — skip all per-lead probing and run the cached winners.
    const std::string fingerprint = compute_fingerprint(
        holders, exec_tn, arch, ANDES_AUTOTUNE_USER_SOURCE);
    const std::string cache_path  = cache_path_for(fingerprint);
    const bool cache_disabled = std::getenv("ANDES_AUTOTUNE_NO_CACHE") != nullptr;
    if (!cache_disabled) {
        if (auto cached = load_winner_cache(cache_path)) {
            if (winners_valid_for(*cached, leads)) {
                std::printf("[andes_autotune_linear] cache hit — %s\n",
                            cache_path.c_str());
                int variant_id = next_variant_id_global();
                std::string src = emit_variant_source(
                    holders, *cached, exec_tn, res_tn, arg_tns,
                    ANDES_AUTOTUNE_USER_SOURCE, variant_id, /*has_result=*/true);
                auto art = compile_only(src, variant_id, inc, arch);
                if (art.ok) {
                    ResultT res{};
                    void* args_buf = const_cast<void*>(static_cast<const void*>(&pack));
                    auto r = load_and_run<ExecutorT>(art.so_path, variant_id, aot_exec, pool,
                                                     args_buf, &res, warmup, timed, true);
                    if (r.ok) {
                        std::printf("[andes_autotune_linear] cached run: %.4f ms\n",
                                    r.run_ms);
                        return res;
                    }
                }
                std::fprintf(stderr,
                    "[andes_autotune_linear] cached variant failed — falling through\n");
            }
        }
    }

    std::printf("[andes_autotune_linear] %zu lead(s) to tune; "
                "%d warmup + %d timed runs per probe\n",
                leads.size(), warmup, timed);

    OverrideMap winners;       // built up as each lead locks in
    // Variant ids are drawn from the process-global counter (next_variant_id_global)
    // so probes never reuse a path/handle across sweeps.

    for (const HolderInfo* lead : leads) {
        auto cands = enumerate_pow2(lead->min_block, lead->max_block);
        // Extend the truncation past any .tune_fusion() siblings that point
        // at this lead — they're part of the same fused kernel and must be
        // included in the probe so the timing reflects the real cost.
        const std::vector<int> trunc =
            extend_trunc_through_ties(holders, lead);
        const bool extended = (trunc != lead->path);

        std::printf("\n[andes_autotune_linear] === lead %s "
                    "(%s, range=[%u,%u], %zu candidates%s) ===\n",
                    fmt_path(lead->path).c_str(), lead->functor_typename.c_str(),
                    lead->min_block, lead->max_block, cands.size(),
                    extended ? "; probe includes tied followers" : "");

        // Phase 1: parallel compile of this lead's probe variants.
        std::counting_semaphore<> sem(max_par);
        std::vector<std::future<CompileArtifacts>> futs;
        std::vector<int> probe_ids(cands.size());

        auto wall_t0 = std::chrono::steady_clock::now();
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            OverrideMap probe = winners;
            probe[lead->path] = cands[ci];
            probe_ids[ci] = next_variant_id_global();
            std::string src = emit_variant_source(
                holders, probe, exec_tn, res_tn, arg_tns,
                ANDES_AUTOTUNE_USER_SOURCE, probe_ids[ci],
                /*has_result=*/true,
                /*trunc_path=*/trunc);
            sem.acquire();
            int vid = probe_ids[ci];
            futs.push_back(std::async(std::launch::async,
                [src = std::move(src), vid, &inc, &arch, &sem]() {
                    auto a = compile_only(src, vid, inc, arch);
                    sem.release();
                    return a;
                }));
        }
        std::vector<CompileArtifacts> arts(cands.size());
        for (size_t ci = 0; ci < cands.size(); ++ci) arts[ci] = futs[ci].get();
        auto wall_t1 = std::chrono::steady_clock::now();
        double compile_ms =
            std::chrono::duration<double, std::milli>(wall_t1 - wall_t0).count();
        std::printf("  compile phase: %.1f ms wall (truncated probes)\n",
                    compile_ms);

        // Phase 2: sequential run + time each candidate.
        int    best_block = -1;
        double best_ms    = 1e30;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            if (!arts[ci].ok) {
                std::printf("    block=%-3d COMPILE FAIL\n", cands[ci]);
                dump_log_tail(arts[ci].log_path, 15);
                continue;
            }
            void* args_buf = const_cast<void*>(static_cast<const void*>(&pack));
            auto r = load_and_run<ExecutorT>(arts[ci].so_path, probe_ids[ci], aot_exec,
                                             pool, args_buf, /*out_v=*/nullptr,
                                             warmup, timed, true);
            if (!r.ok) {
                std::printf("    block=%-3d LOAD/RUN FAIL\n", cands[ci]);
                continue;
            }
            std::printf("    block=%-3d best %.4f ms\n", cands[ci], r.run_ms);
            if (r.run_ms < best_ms) { best_ms = r.run_ms; best_block = cands[ci]; }
        }
        if (best_block < 0) {
            std::fprintf(stderr,
                "[andes_autotune_linear] lead %s: all probes failed\n",
                fmt_path(lead->path).c_str());
            return ResultT{};
        }
        winners[lead->path] = best_block;
        std::printf("  LOCKED: lead %s -> block=%d at %.4f ms\n",
                    fmt_path(lead->path).c_str(), best_block, best_ms);
    }

    // Final full-flow run with all winners — this gives the user's result
    // and gets checked against the AOT baseline.
    std::printf("\n[andes_autotune_linear] all leads locked. Final full-flow "
                "run with winners:\n");
    for (const HolderInfo* lead : leads) {
        std::printf("    %s -> %d\n",
                    fmt_path(lead->path).c_str(), winners[lead->path]);
    }
    int final_id = next_variant_id_global();
    std::string final_src = emit_variant_source(
        holders, winners, exec_tn, res_tn, arg_tns,
        ANDES_AUTOTUNE_USER_SOURCE, final_id, /*has_result=*/true,
        /*trunc_path=*/{});
    auto fc = compile_only(final_src, final_id, inc, arch);
    if (!fc.ok) {
        std::fprintf(stderr, "[andes_autotune_linear] final compile failed\n");
        dump_log_tail(fc.log_path, 20);
        return ResultT{};
    }
    ResultT res{};
    void* args_buf = const_cast<void*>(static_cast<const void*>(&pack));
    auto fr = load_and_run<ExecutorT>(fc.so_path, final_id, aot_exec, pool, args_buf,
                                      &res, warmup, timed, true);
    if (!fr.ok) {
        std::fprintf(stderr, "[andes_autotune_linear] final run failed\n");
        return ResultT{};
    }
    bool match = !baseline_ptr ||
                 std::memcmp(&res, baseline_ptr, sizeof(ResultT)) == 0;
    std::printf("[andes_autotune_linear] final run: %.4f ms  %s\n",
                fr.run_ms, match ? "ok" : "MISMATCH");

    if (match && !cache_disabled) {
        ensure_cache_dir();
        save_winner_cache(cache_path, fingerprint, winners,
                          fr.run_ms, arch, holders);
        std::printf("[andes_autotune_linear] winners saved to %s\n",
                    cache_path.c_str());
    }

    return res;
}

}  // namespace autotune_detail
}  // namespace andes

#endif  // ANDES_SUBMIT_AUTOTUNE_CUH
