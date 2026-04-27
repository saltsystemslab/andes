#ifndef ANDES_HOST_QUEUE
#define ANDES_HOST_QUEUE

#include <cuda.h>
#include <cuda_runtime_api.h>

namespace andes {

/**
 * HostRingQueue - pinned host memory ring buffer for task pointers that
 * spilled from device allocation. GPU threads enqueue via atomicAdd on reserved.
 * Drained in batches by the executor, advancing head each cycle.
 *
 * Three monotonically increasing counters:
 *   reserved - claimed slot positions (incremented first to grab a slot)
 *   tail     - committed write count (incremented AFTER buffer write + system fence)
 *   head     - drained count (advanced by drain_host_queue after consuming)
 *
 * pending() reads tail-head (only committed writes), never reserved-head.
 * This eliminates the TOCTOU race where drain reads a slot whose tail was
 * already incremented but whose buffer entry had not yet been written.
 */
template <typename Task>
struct HostRingQueue {
    Task* buffer;
    volatile uint64_t head;
    volatile uint64_t tail;
    volatile uint64_t reserved;
    uint64_t capacity;

    __host__ static HostRingQueue* create(uint64_t cap) {
        HostRingQueue* hq;
        cudaMallocHost(&hq, sizeof(HostRingQueue));
        cudaMallocHost(&hq->buffer, sizeof(Task) * cap);
        hq->head = 0;
        hq->tail = 0;
        hq->reserved = 0;
        hq->capacity = cap;
        // Zero-initialize so null-check in read_at_spin works correctly.
        memset(hq->buffer, 0, sizeof(Task) * cap);
        return hq;
    }

    __host__ static void destroy(HostRingQueue* hq) {
        cudaFreeHost(hq->buffer);
        cudaFreeHost(hq);
    }

    __device__ void enqueue(Task task) {
        // Claim a slot position first.
        uint64_t pos = atomicAdd((unsigned long long*)&reserved, 1ULL);
        assert(pos - head < capacity);
        // Write the task into the slot.
        buffer[pos % capacity] = task;
        // System-scope fence: ensures the buffer write reaches host-visible
        // memory before tail is incremented, so drain_host_queue never reads
        // a slot whose write is still in flight.
        __threadfence_system();
        // Signal that this slot is committed and available to drain.
        atomicAdd((unsigned long long*)&tail, 1ULL);
    }

    // Returns the number of committed (fully written) tasks not yet drained.
    __device__ uint64_t pending() {
        uint64_t t = atomicAdd((unsigned long long*)&tail, 0ULL);
        uint64_t h = atomicAdd((unsigned long long*)&head, 0ULL);
        return t - h;
    }

    // Spin-read the task at absolute position (base + idx) until the slot is
    // non-null.  The slot is null when the enqueuing thread won an atomicAdd on
    // `reserved` but hasn't finished writing (or fencing) `buffer[pos]` yet.
    // This handles out-of-order commits: thread B (pos=base+1) may increment
    // `tail` before thread A (pos=base) writes its slot; we spin on A's slot
    // until A's __threadfence_system() + buffer write are visible.
    // The drain kernel's __threadfence_system() at entry, combined with the
    // system fence inside enqueue() after the buffer write, guarantees the spin
    // terminates once the writer's fence completes.
    __device__ Task read_at_spin(uint64_t base, uint64_t idx) {
        uint64_t pos = (base + idx) % capacity;
        // Read via volatile uint64_t* so the compiler re-reads from memory each
        // iteration rather than caching in a register across __threadfence_system()
        // calls.  Task = GpuTaskBase* (8 bytes on 64-bit GPU), so the cast is safe.
        volatile uint64_t* vbuf = reinterpret_cast<volatile uint64_t*>(buffer);
        uint64_t raw;
        do {
            __threadfence_system();
            raw = vbuf[pos];
        } while (raw == 0);
        return reinterpret_cast<Task>(raw);
    }

    // Clear n slots starting at base so they can be safely reused on the next
    // ring cycle.  Must be called BEFORE advance() so no concurrent enqueue()
    // can reclaim and write a fresh non-null value that we would then zero out.
    __device__ void clear_slots(uint64_t base, uint64_t n) {
        for (uint64_t i = 0; i < n; i++) {
            buffer[(base + i) % capacity] = nullptr;
        }
        __threadfence_system();
    }

    // Atomically advance head by n after draining n tasks.
    __device__ void advance(uint64_t n) {
        atomicAdd((unsigned long long*)&head, (unsigned long long)n);
    }
};

} // namespace andes

#endif // ANDES_HOST_QUEUE
