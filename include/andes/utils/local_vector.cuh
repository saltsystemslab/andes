// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file local_vector.cuh
 * @brief Thread-local dynamic vector using context smem allocator
 */

#ifndef ANDES_LOCAL_VECTOR_CUH
#define ANDES_LOCAL_VECTOR_CUH

#include <cstddef>

namespace andes {

/**
 * @brief Thread-local dynamic vector for aggregate operations
 * 
 * Uses global malloc for storage by default.
 * Can be configured to use shared memory allocator internally.
 * 
 * @tparam T Element type
 */
template<typename T>
class LocalVector {
public:
    using value_type = T;
    
private:
    T* data_;
    size_t size_;
    size_t capacity_;
    
    __device__ void grow() {
        size_t new_capacity = capacity_ == 0 ? 4 : capacity_ * 2;
        T* new_data = static_cast<T*>(andes::global_malloc(new_capacity * sizeof(T)));
        
        andes_assert(new_data != nullptr, "Bad vector allocation\n");
        
        // Copy existing elements
        for (size_t i = 0; i < size_; i++) {
            new (new_data + i) T(data_[i]);
        }
        
        // Free old storage
        if (data_ != nullptr) {
            andes::global_free(data_);
        }
        
        data_ = new_data;
        capacity_ = new_capacity;
    }
    
public:
    __device__ LocalVector() : data_(nullptr), size_(0), capacity_(0) {}
    
    __device__ LocalVector(size_t default_capacity) : data_(nullptr), size_(0), capacity_(0) {
        capacity_ = default_capacity;

        T * new_data = static_cast<T*>(andes::global_malloc(capacity_ * sizeof(T)));

        andes_assert(new_data != nullptr, "Bad vector allocation\n");
        data_ = new_data;
    }

    __device__ void release(){
        if (data_ != nullptr) {
            andes::global_free(data_);
        }
    }

    template <typename Context>
    __device__ void release_deferred(Context & ctx){

        if (data_ != nullptr){
            ctx.defer_free(data_);
        }
        
    }
    
    __device__ void push_back(const T& value) {
        if (size_ >= capacity_) {
            grow();
        }
        new (data_ + size_) T(value);
        size_++;
    }
    
    __device__ T& operator[](size_t index) {
        return data_[index];
    }
    
    __device__ const T& operator[](size_t index) const {
        return data_[index];
    }
    
    __device__ size_t size() const { return size_; }
    __device__ bool empty() const { return size_ == 0; }
    
    __device__ T* begin() { return data_; }
    __device__ T* end() { return data_ + size_; }
    __device__ const T* begin() const { return data_; }
    __device__ const T* end() const { return data_ + size_; }

    /// Raw pointer to the (global-memory) backing array. Read-only access;
    /// owner still releases via release()/release_deferred() unless detach()
    /// has transferred ownership elsewhere.
    __device__ T* data() { return data_; }
    __device__ const T* data() const { return data_; }

    /// Transfer ownership of the backing buffer to the caller. After detach(),
    /// the vector is empty (size=0, data=nullptr) and release() / the
    /// destructor become no-ops. Callers must arrange their own global_free
    /// for the returned pointer (or hand it to something that will).
    ///
    /// Used by deterministic_aggregate's Phase 2 slot-write path: each
    /// leaf's LocalVector buffer becomes its LeafContrib.data directly,
    /// avoiding a redundant malloc + copy + free per leaf.
    __device__ T* detach() {
        T* p = data_;
        data_     = nullptr;
        size_     = 0;
        capacity_ = 0;
        return p;
    }
};

// Trait to detect LocalVector
template<typename T>
struct is_local_vector : std::false_type {};

template<typename T>
struct is_local_vector<LocalVector<T>> : std::true_type {};

// Trait to detect LocalVector pointer
template<typename T>
struct is_local_vector_ptr : std::false_type {};

template<typename T>
struct is_local_vector_ptr<LocalVector<T>*> : std::true_type {};

// Extract element type from LocalVector pointer
template<typename T>
struct local_vector_ptr_element_type;

template<typename T>
struct local_vector_ptr_element_type<LocalVector<T>*> {
    using type = T;
};

} // namespace andes

#endif // ANDES_LOCAL_VECTOR_CUH
