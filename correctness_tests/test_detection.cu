#include <type_traits>

template<typename... Ts>
struct CudaTuple {};

struct ExpandingFlowType {
    template<typename Context, typename... Args>
    using result_type_with_args = CudaTuple<unsigned long long, Args...>;
};

template<typename L, typename Ctx, typename... Args>
struct HasOwnResultType {
private:
    template<typename T>
    static auto test(int) -> decltype(typename T::template result_type_with_args<Ctx, Args...>(), std::true_type{});
    template<typename>
    static std::false_type test(...);
public:
    static constexpr bool value = decltype(test<L>(0))::value;
};

// Helper to select result type - default uses decltype
template<bool HasOwn, typename L, typename Ctx, typename... Args>
struct SelectResultType {
private:
    template<typename T = L>
    static auto try_decltype(int) -> decltype(std::declval<T>()(std::declval<Ctx&>(), std::declval<Args>()...));
    template<typename T = L>
    static void try_decltype(...);
public:
    using type = decltype(try_decltype<L>(0));
};

// Specialization when LambdaType has its own result_type_with_args
template<typename L, typename Ctx, typename... Args>
struct SelectResultType<true, L, Ctx, Args...> {
    using type = typename L::template result_type_with_args<Ctx, Args...>;
};

template<typename LambdaType>
struct lambda_holder {
    LambdaType lambda;
    
    template<typename Ctx, typename... Args>
    using result_type_with_args = typename SelectResultType<
        HasOwnResultType<LambdaType, Ctx, Args...>::value,
        LambdaType, 
        Ctx, 
        Args...
    >::type;
};

int main() {
    using holder = lambda_holder<ExpandingFlowType>;
    using result = typename holder::template result_type_with_args<void*, unsigned long long>;
    
    constexpr bool is_void = std::is_void_v<result>;
    static_assert(!is_void, "Result should not be void");
    
    return 0;
}
