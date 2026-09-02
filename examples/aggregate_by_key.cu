// aggregate_by_key() + set_table_size() — group values into an on-device hash
// table keyed by a device-computed key.
//
// The chain: set_table_size(capacity) -> for_each(items) -> aggregate_by_key(F),
// where F returns (key, value). To read the result, fan over the table's slots,
// keep the filled ones, and sum each slot's value count. Based on the
// aggregate_by_key correctness suite.
#include <andes/andes.cuh>
#include <cstdio>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

// set_table_size: number of key slots in the hash table.
struct TableCapacity {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx) const { return DIMS<1>(128); }
};
// for_each: number of (key, value) items to insert.
struct SpawnItems {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx) const { return DIMS<1>(1000); }
};
// aggregate_by_key: emit (key, value). Group the 1000 items into 16 keys, value 1.
struct KeyValue {
    template<typename Ctx>
    __device__ CudaTuple<int, int> operator()(Ctx& ctx) {
        return make_tuple((int)(ctx.get_task_id() % 16), 1);
    }
};

// ── read-back: fan over table slots, keep filled, sum each slot's #values ──
struct SpawnTableCapacity {
    template<typename Ctx, typename Table>
    __device__ DIMS<1> operator()(Ctx& ctx, Table* table) const { return DIMS<1>(table->capacity); }
};
struct PassTableAndIndex {
    template<typename Ctx, typename Table>
    __device__ CudaTuple<Table*, uint32_t> operator()(Ctx& ctx, Table* table) const {
        return wrap(table, (uint32_t)ctx.get_task_id());
    }
};
struct FilterFilled {
    template<typename Ctx, typename Table>
    __device__ bool operator()(Ctx& ctx, Table* table, uint32_t index) const {
        return table->is_index_filled(index);
    }
};
struct CountSlotValues {
    template<typename Ctx, typename Table>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, Table* table, uint32_t index) const {
        return wrap((uint32_t)table->get_by_index(index).template get<1>()->size());
    }
};
struct SumU32 {
    __host__ __device__ static uint32_t identity() { return 0; }
    __device__ static uint32_t combine(uint32_t a, uint32_t b) { return a + b; }
    __device__ static void commit(uint32_t* acc, uint32_t v) { atomicAdd(acc, v); }
};

int main() {
    scoped_runtime rt(8ULL << 30);
    auto* exec = Exec::generate_on_device(32, 10'000'000, 10'000, 1024);

    auto handle = flow(exec)
        .set_table_size(TableCapacity{})
        .for_each(SpawnItems{})
        .aggregate_by_key(KeyValue{})        // 1000 items -> 16 keys
        .for_each(SpawnTableCapacity{})      // fan over the table's slots
        .transform(PassTableAndIndex{})
        .filter(FilterFilled{})              // keep filled slots
        .transform(CountSlotValues{})        // #values in each slot
        .reduce(ReducerWrapper<SumU32>{})
        .finalize_with_result()
        .submit();
    exec->launch_tasks();
    cudaDeviceSynchronize();

    uint32_t total = handle.get();
    std::printf("aggregate_by_key: %u values across 16 keys (expected 1000)\n", total);

    // scoped_runtime owns the executor; no manual free (would double-free).
    return (total == 1000) ? 0 : 1;
}
