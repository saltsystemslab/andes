// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file longchain_meta.cuh
 * @brief Shallow-depth metaprogramming tools for arbitrarily long Flows chains.
 *
 * Flows type machinery walks the holder list of a chain (hundreds of holders
 * once metadata is injected). Head/tail template recursion nests one level per
 * holder and hits the compiler's instantiation-depth limit. These helpers keep
 * the nesting depth O(1) or O(n / kFoldChunk):
 *
 *  - chunked_fold_t<Step, Init, Ts...>: left fold of a type-level Step over Ts.
 *    Each chunk of kFoldChunk items is folded by a C++17 fold expression over an
 *    overloaded operator (no nested instantiation); only chunk-to-chunk steps
 *    recurse.
 *  - ConcatHolderChains<HolderChain<...>...>: concatenation of any number of
 *    holder chains via prefix offsets + pack_element_t (O(1) depth).
 */
#ifndef ANDES_LONGCHAIN_META_CUH
#define ANDES_LONGCHAIN_META_CUH

#include <cstddef>
#include <array>
#include <utility>
#include <andes/utils/pack_element.cuh>

namespace andes {

template <typename... Holders> struct HolderChain;

namespace lc {

// Chunk size: large on purpose. Within a chunk the fold expression's operator%
// deduces each state as a plain type; across chunk boundaries the state keeps its
// alias spelling, and cudafe++'s code generator walks every emitted typedef with an
// unmemoized type-tree traversal (target_type_has_circularity), whose cost grows
// exponentially with the number of chunk boundaries. With 32, cudafe++ took 421 s at
// 26 for_each/transform/close stages (~125 holders, 4 chunks) and >25 min at 32;
// with 256 it is 7 s / 10 s, and 47 s at 64 stages (~300 holders, 2 chunks).
inline constexpr std::size_t kFoldChunk = 256;

template <typename... Ts> struct list {};

// ---- chunked left fold ------------------------------------------------------
template <template <typename, typename> class Step, typename Acc> struct fold_acc { using type = Acc; };
template <template <typename, typename> class Step, typename T> struct fold_item {};

template <template <typename, typename> class Step, typename Acc, typename T>
__host__ __device__ fold_acc<Step, typename Step<Acc, T>::type> operator%(fold_acc<Step, Acc>, fold_item<Step, T>);

template <template <typename, typename> class Step, typename Acc, typename... Ts>
struct fold_flat {
    using type = typename decltype((fold_acc<Step, Acc>{} % ... % fold_item<Step, Ts>{}))::type;
};
template <template <typename, typename> class Step, typename Acc>
struct fold_flat<Step, Acc> { using type = Acc; };

// slice [Begin, Begin+Len) of a pack into list<...>
template <std::size_t Begin, typename Seq, typename... Ts> struct slice_impl;
template <std::size_t Begin, std::size_t... Is, typename... Ts>
struct slice_impl<Begin, std::index_sequence<Is...>, Ts...> {
    using type = list<pack_element_t<Begin + Is, Ts...>...>;
};
template <std::size_t Begin, std::size_t Len, typename... Ts>
using slice_t = typename slice_impl<Begin, std::make_index_sequence<Len>, Ts...>::type;

template <template <typename, typename> class Step, typename Acc, typename List> struct fold_list;
template <template <typename, typename> class Step, typename Acc, typename... Ts>
struct fold_list<Step, Acc, list<Ts...>> { using type = typename fold_flat<Step, Acc, Ts...>::type; };

template <template <typename, typename> class Step, typename Acc, bool Small, typename... Ts>
struct chunked_fold_impl;
template <template <typename, typename> class Step, typename Acc, typename... Ts>
struct chunked_fold_impl<Step, Acc, true, Ts...> { using type = typename fold_flat<Step, Acc, Ts...>::type; };
template <template <typename, typename> class Step, typename Acc, typename... Ts>
struct chunked_fold_impl<Step, Acc, false, Ts...> {
    static constexpr std::size_t N = sizeof...(Ts);
    using head_acc = typename fold_list<Step, Acc, slice_t<0, kFoldChunk, Ts...>>::type;
    template <typename L> struct rest;
    template <typename... Rs> struct rest<list<Rs...>> {
        using type = typename chunked_fold_impl<Step, head_acc, (sizeof...(Rs) <= kFoldChunk), Rs...>::type;
    };
    using type = typename rest<slice_t<kFoldChunk, N - kFoldChunk, Ts...>>::type;
};

/// Left fold: Step<...Step<Step<Init, T0>, T1>..., Tn-1>::type
template <template <typename, typename> class Step, typename Init, typename... Ts>
using chunked_fold_t = typename chunked_fold_impl<Step, Init, (sizeof...(Ts) <= kFoldChunk), Ts...>::type;

}  // namespace lc

// ---- O(1)-depth concatenation of HolderChains --------------------------------
template <typename... Chains>
struct ConcatHolderChains {
    static constexpr std::size_t n = sizeof...(Chains);
    static constexpr std::array<std::size_t, n + 1> off = [] {
        std::array<std::size_t, n + 1> a{};
        constexpr std::size_t sz[] = {Chains::num_holders..., 0};
        for (std::size_t i = 0; i < n; ++i) a[i + 1] = a[i] + sz[i];
        return a;
    }();
    static constexpr std::size_t total = off[n];
    static constexpr std::size_t seg_of(std::size_t k) {
        std::size_t s = 0;
        while (off[s + 1] <= k) ++s;
        return s;
    }
    template <std::size_t K>
    using elem = typename pack_element_t<seg_of(K), Chains...>::template holder_at<K - off[seg_of(K)]>;
    template <std::size_t... Ks>
    static HolderChain<elem<Ks>...> build(std::index_sequence<Ks...>);
    using type = decltype(build(std::make_index_sequence<total>{}));
};
template <>
struct ConcatHolderChains<> { using type = HolderChain<>; };

}  // namespace andes

#endif  // ANDES_LONGCHAIN_META_CUH
