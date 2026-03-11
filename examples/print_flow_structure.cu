#include <andes/andes.cuh>
#include <cstdio>

using namespace andes;

int main() {
    // Initialize allocator
    andes::init_global_allocator(1ULL * 1024 * 1024 * 1024, 42);
    
    // Create executor
    using TestExecutor = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;
    TestExecutor* executor = TestExecutor::generate_on_device(32, 100'000, 1'000, 1024);
    
    // Create a flow with various operations
    auto test_flow = flow(executor)
        .for_each([](auto& ctx, int n) { return DIMS<1>(n); })
        .transform([](auto& ctx, int id) { return wrap(id * 2); })
        .filter([](auto& ctx, int val) { return val > 10; })
        .transform([](auto& ctx, int val) { return wrap(val + 1); })
        .close().block<32>()
        .transform([](auto& ctx, int val) { return wrap(val * 3); });
    
    // Finalize and print structure
    auto finalized = test_flow.finalize_with_result();

    printf("Flow should have 4 holders groups:\n");
    finalized.print();


    // Create a flow with various operations
    auto test_flow_fused = flow(executor)
        .for_each([](auto& ctx, int n) { return DIMS<1>(n); })
        .transform([](auto& ctx, int id) { return wrap(id * 2); })
        .filter([](auto& ctx, int val) { return val > 10; })
        .transform([](auto& ctx, int val) { return wrap(val + 1); })
        .close()
        .transform([](auto& ctx, int val) { return wrap(val * 3); });

    printf("And a flow with the close fused!\n");
    test_flow_fused.finalize_with_result().print();
    
    // Clean up
    TestExecutor::free_on_device(executor);
    
    return 0;
}
