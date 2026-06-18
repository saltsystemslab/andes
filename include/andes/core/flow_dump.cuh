/**
 * @file flow_dump.cuh
 * @brief Host-side GraphViz DOT dump of a compile-time flow chain.
 *
 * `flow::dump()` / `FinalizedFlowWithResult::dump()` walk the compile-time
 * `HolderChain` and emit a GraphViz DOT graph: one node per operator (labeled
 * with its op type, functor type name, block size, and fusability), a single
 * linear edge chain through the holders, and `subgraph cluster_*` groupings
 * around runs of adjacent fusable operations so the fusion structure is
 * visible at a glance.
 *
 * This is **pure host C++** over the type list — no device code runs. It is a
 * debugging / documentation aid, intended to be piped to `dot -Tsvg`.
 *
 * @code
 *   auto f = flow(exec).transform(AddOne{}).filter(IsEven{}).reduce(Sum{});
 *   f.dump();                 // → stdout
 *   std::ofstream o("f.dot"); f.dump(o);   // → file, then `dot -Tsvg f.dot`
 * @endcode
 */

#ifndef ANDES_FLOW_DUMP_CUH
#define ANDES_FLOW_DUMP_CUH

#include <andes/utils/tuple.cuh>

#include <ostream>
#include <iostream>
#include <string>
#include <typeinfo>
#include <utility>

#if defined(__GNUG__) && !defined(_MSC_VER)
#include <cxxabi.h>
#include <cstdlib>
#endif

namespace andes {

// Forward declarations — defined in flow.cuh. flow_dump.cuh is included near
// the end of flow.cuh, after these are visible, so the templates below are
// only instantiated when dump() is actually called.
enum class operator_type;
__host__ __device__ const char* operator_type_to_string(operator_type op);
template<typename ExecutorType, typename... Holders> class flow;

namespace dump_detail {

// Host-only demangled type name. Mirrors submit_autotune.cuh::type_name<T>()
// but kept local so flow_dump.cuh has no dependency on the JIT autotune
// header. Falls back to the mangled name when demangling is unavailable.
template<typename T>
inline std::string type_name() {
#if defined(__GNUG__) && !defined(_MSC_VER)
    int status = 0;
    char* d = abi::__cxa_demangle(typeid(T).name(), nullptr, nullptr, &status);
    std::string out = (status == 0 && d) ? std::string(d) : std::string(typeid(T).name());
    std::free(d);
    return out;
#else
    return std::string(typeid(T).name());
#endif
}

// Strip a leading `andes::` and any namespace qualifiers from a demangled
// name so node labels stay short. Keeps the trailing template arglist intact.
inline std::string short_type_name(std::string s) {
    // Drop everything up to and including the last "::" that precedes the
    // first '<' (so we keep template arguments, just shorten the head).
    std::size_t lt = s.find('<');
    std::size_t head_end = (lt == std::string::npos) ? s.size() : lt;
    std::size_t ns = s.rfind("::", head_end);
    if (ns != std::string::npos) s = s.substr(ns + 2);
    return s;
}

// Escape characters that are special inside a DOT double-quoted label.
inline std::string dot_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        if (c == '\n') { out += "\\n"; continue; }
        out.push_back(c);
    }
    return out;
}

// The functor type name for a holder, probed in the same order as
// submit_autotune.cuh::describe_holder: lambda_type, then a `lambda` /
// `condition` member, else "<none>".
template<typename H>
inline std::string holder_functor_name() {
    if constexpr (requires { typename H::lambda_type; }) {
        return short_type_name(type_name<typename H::lambda_type>());
    } else if constexpr (requires(H h) { h.lambda; }) {
        using L = std::decay_t<decltype(std::declval<H&>().lambda)>;
        return short_type_name(type_name<L>());
    } else if constexpr (requires(H h) { h.condition; }) {
        using L = std::decay_t<decltype(std::declval<H&>().condition)>;
        return short_type_name(type_name<L>());
    } else {
        return std::string("<none>");
    }
}

// True if H carries a static `fusable` flag and it is set.
template<typename H>
inline constexpr bool holder_is_fusable() {
    if constexpr (requires { H::fusable; }) return H::fusable;
    else return false;
}

// The statically-known block size, or 0 if the holder doesn't carry one.
template<typename H>
inline constexpr uint32_t holder_block_size() {
    if constexpr (requires { H::block_size; }) return H::block_size;
    else return 0u;
}

// Emit a single DOT node line for holder index `Idx` of type H.
template<size_t Idx, typename H>
inline void emit_node(std::ostream& os) {
    const char* op = operator_type_to_string(H::operation);
    std::string fn = holder_functor_name<H>();
    constexpr uint32_t bs = holder_block_size<H>();
    constexpr bool fus = holder_is_fusable<H>();

    // label: "op #idx\nfunctor\nblock=N (queue qK)"
    std::string label = std::string(op) + "  #" + std::to_string(Idx);
    if (fn != "<none>") label += "\\n" + dot_escape(fn);
    if (bs > 0) {
        label += "\\nblock=" + std::to_string(bs);
        // Power-of-2 queue bucket the op targets, when statically known.
        // The executor buckets by next_pow2_bit(threads); block_size is the
        // closest static proxy we have for a single-task op's width.
        uint32_t q = 0, v = bs; while (v > 1u) { v >>= 1; ++q; }
        label += " (q" + std::to_string(q) + ")";
    }

    os << "  n" << Idx << " [label=\"" << label << "\"";
    if (fus) os << ", style=filled, fillcolor=\"#e6f2ff\"";   // fusable: light blue
    else     os << ", style=filled, fillcolor=\"#ffe9d6\"";   // barrier: light orange
    os << "];\n";
}

// Walk the holder pack, emitting a fusion cluster around each maximal run of
// adjacent fusable holders, plus the linear edge chain. `Holders...` is the
// raw chain type list.
template<typename... Holders>
struct dump_chain {
    static constexpr size_t N = sizeof...(Holders);

    // Per-index static traits, indexable at runtime via the arrays below.
    static void run(std::ostream& os, const char* title) {
        os << "digraph andes_flow {\n";
        os << "  rankdir=LR;\n";
        os << "  node [shape=box, fontname=\"monospace\", fontsize=10];\n";
        os << "  labelloc=\"t\";\n";
        os << "  label=\"" << dot_escape(title) << "\";\n";

        if constexpr (N == 0) {
            os << "  empty [label=\"(empty flow)\", shape=plaintext];\n";
            os << "}\n";
            return;
        }

        // Materialize the fusable flags into a runtime array so cluster
        // grouping is a simple linear scan.
        bool fusable[N] = { holder_is_fusable<Holders>()... };

        // Emit nodes.
        emit_all_nodes(os, std::make_index_sequence<N>{});

        // Emit fusion clusters: each maximal run of >=2 adjacent fusable
        // holders becomes a subgraph cluster. Single fusable nodes and
        // barrier nodes are left ungrouped.
        size_t cluster_id = 0;
        for (size_t i = 0; i < N; ) {
            if (fusable[i]) {
                size_t j = i;
                while (j + 1 < N && fusable[j + 1]) ++j;
                if (j > i) {  // run length >= 2 → a real fusion group
                    os << "  subgraph cluster_" << cluster_id++ << " {\n";
                    os << "    label=\"fused\"; style=dashed; color=\"#3a7bd5\";\n";
                    for (size_t k = i; k <= j; ++k) os << "    n" << k << ";\n";
                    os << "  }\n";
                }
                i = j + 1;
            } else {
                ++i;
            }
        }

        // Linear edge chain n0 -> n1 -> ... -> n{N-1}.
        for (size_t i = 0; i + 1 < N; ++i) {
            os << "  n" << i << " -> n" << (i + 1) << ";\n";
        }

        os << "}\n";
    }

private:
    template<size_t... Is>
    static void emit_all_nodes(std::ostream& os, std::index_sequence<Is...>) {
        (emit_node<Is, Holders>(os), ...);
    }
};

// Adapter: pull the holder pack out of a CudaTuple<Holders...> type.
template<typename Tuple>
struct dump_from_tuple;

template<typename... Holders>
struct dump_from_tuple<CudaTuple<Holders...>> {
    static void run(std::ostream& os, const char* title) {
        dump_chain<Holders...>::run(os, title);
    }
};

} // namespace dump_detail

} // namespace andes

#endif // ANDES_FLOW_DUMP_CUH
