// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file device_buffer.cuh
 * @brief RAII owner for a host-managed device allocation.
 *
 * Andes owns the *task graph* beautifully, but until now users still hand-rolled
 * `cudaMalloc` / `cudaMemcpy` / `cudaFree` for the *data* a flow reads and writes
 * (17-21 of 25 canonical benchmarks did exactly this). `device_buffer<T>` is the
 * missing data plane: a move-only, RAII wrapper around a plain `cudaMalloc`
 * allocation with ergonomic host<->device transfer.
 *
 *   std::vector<int> host = ...;
 *   andes::device_buffer<int> d = andes::to_device(host);   // upload
 *   auto sum = flow(exec).for_each(...).reduce(...).run(d.data(), d.size());
 *   std::vector<int> back = d.to_host();                    // download
 *   // d frees itself at scope exit — no cudaFree, no leak.
 *
 * This wraps `cudaMalloc` (host-managed input/output data), which is distinct
 * from Andes's on-device task allocations (those go through Gallatin). Use this
 * for the arrays you upload before a flow and read back after; use
 * `ctx.allocate()` for scratch produced *inside* a task.
 *
 * Errors are reported unconditionally (not gated on ANDES_DEBUG): a failed
 * upload/download is a real runtime fault in user data plumbing, so it throws
 * std::runtime_error with the CUDA error string rather than silently producing
 * garbage.
 */

#ifndef ANDES_DEVICE_BUFFER_CUH
#define ANDES_DEVICE_BUFFER_CUH

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace andes {

namespace device_buffer_detail {
// Always-on (Release too) host-side CUDA error check. Data-plane failures must
// fail loud — a swallowed cudaMalloc/cudaMemcpy error produces plausible-wrong
// results, the worst failure mode for a "de facto" library.
inline void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::string msg = std::string("andes::device_buffer: ") + what + " failed: " +
                          cudaGetErrorString(err);
        std::fprintf(stderr, "%s\n", msg.c_str());
        throw std::runtime_error(msg);
    }
}
}  // namespace device_buffer_detail

/**
 * @brief Move-only RAII owner of a `cudaMalloc`'d array of `T`.
 *
 * @tparam T element type (must be trivially copyable — it rides a raw memcpy).
 */
template<typename T>
class device_buffer {
    static_assert(std::is_trivially_copyable<T>::value,
                  "device_buffer<T> copies T via cudaMemcpy; T must be trivially copyable");

    T* d_ptr_ = nullptr;
    std::size_t size_ = 0;  // element count

public:
    using value_type = T;

    /// Empty buffer (owns nothing).
    device_buffer() = default;

    /// Allocate `n` uninitialized elements on the device.
    explicit device_buffer(std::size_t n) { allocate(n); }

    /// Allocate and upload from a host vector.
    explicit device_buffer(const std::vector<T>& host) { from_host(host); }

    /// Allocate and upload from a host pointer + count.
    device_buffer(const T* host, std::size_t n) { from_host(host, n); }

    // Move-only: an owning cudaMalloc handle must not be silently duplicated.
    device_buffer(const device_buffer&) = delete;
    device_buffer& operator=(const device_buffer&) = delete;

    device_buffer(device_buffer&& o) noexcept
        : d_ptr_(o.d_ptr_), size_(o.size_) {
        o.d_ptr_ = nullptr;
        o.size_ = 0;
    }
    device_buffer& operator=(device_buffer&& o) noexcept {
        if (this != &o) {
            release();
            d_ptr_ = o.d_ptr_;
            size_ = o.size_;
            o.d_ptr_ = nullptr;
            o.size_ = 0;
        }
        return *this;
    }

    ~device_buffer() { release(); }

    /// Free the current allocation (safe to call repeatedly; called by dtor).
    void release() noexcept {
        if (d_ptr_) {
            cudaFree(d_ptr_);  // best-effort in a noexcept path; ignore error
            d_ptr_ = nullptr;
        }
        size_ = 0;
    }

    /// (Re)allocate `n` uninitialized elements. Destroys prior contents.
    void allocate(std::size_t n) {
        if (n == size_ && d_ptr_) return;  // reuse existing allocation
        release();
        if (n == 0) return;
        void* p = nullptr;
        device_buffer_detail::check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        d_ptr_ = static_cast<T*>(p);
        size_ = n;
    }

    /// Alias for allocate() — matches std::vector spelling. Contents are not
    /// preserved (this is a raw device scratch buffer, not a growable vector).
    void resize(std::size_t n) { allocate(n); }

    /// Upload `host.size()` elements, reallocating to fit.
    void from_host(const std::vector<T>& host) { from_host(host.data(), host.size()); }

    /// Upload `n` elements from a host pointer, reallocating to fit.
    void from_host(const T* host, std::size_t n) {
        allocate(n);
        if (n == 0) return;
        device_buffer_detail::check(
            cudaMemcpy(d_ptr_, host, n * sizeof(T), cudaMemcpyHostToDevice),
            "cudaMemcpy H2D");
    }

    /// Download the whole buffer into a freshly-sized host vector.
    std::vector<T> to_host() const {
        std::vector<T> out(size_);
        if (size_) to_host(out.data());
        return out;
    }

    /// Download the whole buffer into caller-provided host storage (must hold
    /// at least size() elements).
    void to_host(T* dst) const {
        if (size_ == 0) return;
        device_buffer_detail::check(
            cudaMemcpy(dst, d_ptr_, size_ * sizeof(T), cudaMemcpyDeviceToHost),
            "cudaMemcpy D2H");
    }

    /// Zero-fill the whole buffer on the device.
    void fill_zero() {
        if (size_)
            device_buffer_detail::check(cudaMemset(d_ptr_, 0, size_ * sizeof(T)),
                                        "cudaMemset");
    }

    /// Raw device pointer to pass into a flow (`flow.run(buf.data(), buf.size())`).
    T* data() const { return d_ptr_; }

    std::size_t size() const { return size_; }          ///< element count
    std::size_t bytes() const { return size_ * sizeof(T); }  ///< byte count
    bool empty() const { return size_ == 0; }
};

/// Upload a host vector to a new device_buffer (deduces T).
template<typename T>
inline device_buffer<T> to_device(const std::vector<T>& host) {
    return device_buffer<T>(host);
}

/// Upload a host pointer + count to a new device_buffer.
template<typename T>
inline device_buffer<T> to_device(const T* host, std::size_t n) {
    return device_buffer<T>(host, n);
}

/// Allocate `n` uninitialized device elements (deduces T from the call site).
template<typename T>
inline device_buffer<T> device_alloc(std::size_t n) {
    return device_buffer<T>(n);
}

}  // namespace andes

#endif  // ANDES_DEVICE_BUFFER_CUH
