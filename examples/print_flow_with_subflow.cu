#include <andes/andes.cuh>
#include <cstdio>

using namespace andes;

int main() {
    andes::scoped_runtime rt(8ULL << 30);

    using TestExecutor = andes::Executor<andes::GpuTaskBase*>;
    TestExecutor* executor = TestExecutor::builder()
        .max_threads_per_task(1u << 31)
        .tasks_per_queue(100'000)
        .pool_blocks(1'000)
        .slots_per_block(1024)
        .build();
    
    // Create a subflow
    auto sub = flow(executor)
        .transform([](auto& ctx, int val) { return wrap(val * 2); })
        .filter([](auto& ctx, int val) { return val > 5; })
        .transform([](auto& ctx, int val) { return wrap(val + 10); });
    
    // Create main flow with subflow
    auto test_flow = flow(executor)
        .for_each([](auto& ctx, int n) { return DIMS<1>(n); })
        .transform([](auto& ctx, int id) { return wrap(id * 2); })
        .subflow(sub)
        .close<32>()
        .transform([](auto& ctx, int val) { return wrap(val * 3); });
    
    // Finalize and print structure
    auto finalized = test_flow.finalize_with_result();
    finalized.print();
    
    return 0;
}
