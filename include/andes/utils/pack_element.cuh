// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file pack_element.cuh
 * @brief Constant-depth type-pack indexing.
 *
 * std::tuple_element<I, std::tuple<Ts...>> (libstdc++) and naive TypeAt<I, ...>
 * recurse I levels deep, so long Flows chains (hundreds of holders after
 * metadata injection) exceed the compiler's template recursion limit.
 * pack_element_t<I, Ts...> looks the element up by overload resolution over a
 * flat set of indexed leaves (the same trick CudaTuple uses for storage), so
 * its instantiation depth is O(1) in the pack length.
 */
#ifndef ANDES_PACK_ELEMENT_CUH
#define ANDES_PACK_ELEMENT_CUH

#include <cstddef>
#include <utility>
#include <type_traits>

namespace andes {
namespace pack_detail {
template <std::size_t I, typename T> struct indexed { using type = T; };
template <typename Seq, typename... Ts> struct indexer;
template <std::size_t... Is, typename... Ts>
struct indexer<std::index_sequence<Is...>, Ts...> : indexed<Is, Ts>... {};
template <std::size_t I, typename T> indexed<I, T> select(const indexed<I, T>&);
}  // namespace pack_detail

/// Type of element I of the pack Ts... (O(1) instantiation depth).
template <std::size_t I, typename... Ts>
using pack_element_t = typename decltype(pack_detail::select<I>(
    std::declval<pack_detail::indexer<std::index_sequence_for<Ts...>, Ts...>>()))::type;

/// Element I of any variadic class template specialization (std::tuple, CudaTuple, ...).
template <std::size_t I, typename Tuple> struct tuple_pack_element;
template <std::size_t I, template <typename...> class T, typename... Ts>
struct tuple_pack_element<I, T<Ts...>> { using type = pack_element_t<I, Ts...>; };

/// True iff the two packs have equal length and every From is convertible to To.
template <typename... Ts> struct type_list {};
template <typename From, typename To, typename = void>
struct all_convertible : std::false_type {};
template <typename... Fs, typename... Ts>
struct all_convertible<type_list<Fs...>, type_list<Ts...>,
                       std::enable_if_t<sizeof...(Fs) == sizeof...(Ts)>>
    : std::bool_constant<(std::is_convertible_v<Fs, Ts> && ...)> {};
}  // namespace andes

#endif  // ANDES_PACK_ELEMENT_CUH
