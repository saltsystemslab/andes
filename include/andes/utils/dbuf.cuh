// andes::dbuf / andes::double_buffer — managed device buffers.
//
// Framework-level data-plane abstraction (the Andes analogue of cudastf's
// logical_data): the benchmark declares buffers once as host-side RAII owners,
// stores their raw device pointers into a trivially-copyable POD that device
// lambdas capture by value (no __device__ global, no cudaMemcpyToSymbol), and
// they free on scope exit (no cudaFree).
//
//   andes::dbuf<uint32_t> sieve(n_words);     // owns device memory
//   sieve.copy_from(h_words);                 // H2D, no manual cudaMemcpy
//   sd.sieve = sieve.data();                  // raw ptr into a captured POD
//   ... // RAII: sieve frees at scope exit, no cudaFree
//
// Capture-safety: the owner (dbuf / double_buffer) is non-copyable and lives on
// the host stack; only its raw pointers (or a trivially-copyable view) are
// captured into device lambdas, so a captured copy never runs the freeing
// destructor.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <vector>

namespace andes {

// ---------------------------------------------------------------------------
// dbuf<T> — a single managed device buffer (host-side RAII owner).
//   * construct from a size (alloc) or a host vector (alloc + copy)
//   * host<->device helpers replace manual cudaMemcpy / cudaMemset
//   * data() yields the raw device pointer to store into a captured POD
// ---------------------------------------------------------------------------
template <typename T>
struct dbuf {
    T*     ptr_ = nullptr;
    size_t n_   = 0;

    dbuf() = default;
    explicit dbuf(size_t n) : n_(n) { cudaMalloc(&ptr_, n * sizeof(T)); }
    explicit dbuf(const std::vector<T>& v) : n_(v.size()) {
        cudaMalloc(&ptr_, n_ * sizeof(T));
        cudaMemcpy(ptr_, v.data(), n_ * sizeof(T), cudaMemcpyHostToDevice);
    }
    dbuf(const dbuf&)            = delete;
    dbuf& operator=(const dbuf&) = delete;
    dbuf(dbuf&& o) noexcept : ptr_(o.ptr_), n_(o.n_) { o.ptr_ = nullptr; o.n_ = 0; }
    dbuf& operator=(dbuf&& o) noexcept {
        if (this != &o) { if (ptr_) cudaFree(ptr_); ptr_ = o.ptr_; n_ = o.n_; o.ptr_ = nullptr; o.n_ = 0; }
        return *this;
    }
    ~dbuf() { if (ptr_) cudaFree(ptr_); }

    T*     data() const { return ptr_; }
    size_t size() const { return n_; }

    // host -> device
    void copy_from(const T* h, size_t count) {
        cudaMemcpy(ptr_, h, count * sizeof(T), cudaMemcpyHostToDevice);
    }
    void copy_from(const std::vector<T>& v) { copy_from(v.data(), v.size()); }
    void set(size_t i, const T& v) {
        cudaMemcpy(ptr_ + i, &v, sizeof(T), cudaMemcpyHostToDevice);
    }
    void fill_bytes(int byte) { cudaMemset(ptr_, byte, n_ * sizeof(T)); }
    void fill_bytes(int byte, size_t count) { cudaMemset(ptr_, byte, count * sizeof(T)); }

    // device -> host
    void to_host(T* h, size_t count) const {
        cudaMemcpy(h, ptr_, count * sizeof(T), cudaMemcpyDeviceToHost);
    }
    std::vector<T> to_host(size_t count) const {
        std::vector<T> v(count); to_host(v.data(), count); return v;
    }
    T at(size_t i) const {
        T v; cudaMemcpy(&v, ptr_ + i, sizeof(T), cudaMemcpyDeviceToHost); return v;
    }
};

// ---------------------------------------------------------------------------
// db_view<T> — trivially-copyable device view of a ping-pong frontier, captured
// by value into device lambdas. in/out (and their sizes) pick the buffer for
// `round` by parity, replacing a hand-written (round%2)?a:b in every task.
// ---------------------------------------------------------------------------
template <typename T>
struct db_view {
    T* a; T* b; int* sa; int* sb;
    __device__ T*   in (int round) const { return (round & 1) ? b  : a;  }
    __device__ T*   out(int round) const { return (round & 1) ? a  : b;  }
    __device__ int* in_size (int round) const { return (round & 1) ? sb : sa; }
    __device__ int* out_size(int round) const { return (round & 1) ? sa : sb; }
};

// ---------------------------------------------------------------------------
// double_buffer<T> — host-side RAII owner of a ping-pong pair (two T buffers +
// two int size scalars). `seed` initializes the first frontier; `view()` yields
// a device-capturable db_view handle. Frees all four on scope exit.
// ---------------------------------------------------------------------------
template <typename T>
struct double_buffer {
    T* a_ = nullptr; T* b_ = nullptr; int* sa_ = nullptr; int* sb_ = nullptr;
    explicit double_buffer(size_t cap) {
        cudaMalloc(&a_, cap * sizeof(T)); cudaMalloc(&b_, cap * sizeof(T));
        cudaMalloc(&sa_, sizeof(int));    cudaMalloc(&sb_, sizeof(int));
    }
    double_buffer(const double_buffer&)            = delete;
    double_buffer& operator=(const double_buffer&) = delete;
    ~double_buffer() { cudaFree(a_); cudaFree(b_); cudaFree(sa_); cudaFree(sb_); }
    void seed(const T& v, int count) {                 // a_[0..count)=v, |a|=count, |b|=0
        cudaMemcpy(a_, &v, sizeof(T), cudaMemcpyHostToDevice);
        int zero = 0;
        cudaMemcpy(sa_, &count, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(sb_, &zero,  sizeof(int), cudaMemcpyHostToDevice);
    }
    db_view<T> view() const { return db_view<T>{a_, b_, sa_, sb_}; }
};

} // namespace andes
