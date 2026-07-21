#ifndef GPU_ERR_SINGLETON
#define GPU_ERR_SINGLETON

namespace gpu_error {

// Anonymous namespace gives each TU a uniquely-mangled internal-linkage copy
// of these template kernels. Without it, multiple TUs that include this header
// and instantiate the same gpu_singleton<T> end up calling
// __cudaRegisterFunction with the same mangled name, producing
// "Duplicate entry kernels named ..." warnings under compute-sanitizer.
// The singleton storage itself (static T s inside gpu_singleton<T>::instance())
// is in the named namespace and merged across TUs by nvlink under RDC, so all
// TUs' kernels still read/write the same instance.
namespace {

template <typename singleton, typename T>
__global__ void write_singleton_kernel(T *device_version) {
  singleton::instance() = device_version[0];
}

template <typename singleton, typename T>
__global__ void read_singleton_kernel(T *device_version) {
  device_version[0] = singleton::instance();
}

}  // namespace

// `Tag` distinguishes otherwise-identical singletons of the same T so they get
// SEPARATE device-side `static s` storage. Without it, two aliases of
// gpu_singleton<T> (e.g. a device pool and a host pool, both Gallatin*) collapse
// to one instantiation and share one slot — the second write_instance clobbers
// the first, so both ::instance() return the same pointer. Default 0 keeps every
// existing single-pool use unchanged.
template <typename T, int Tag = 0>
struct gpu_singleton {
  using internal_type = T;

  using my_type = gpu_singleton<T, Tag>;

  __device__ static T &instance() {
    static T s;
    return s;
  }  // instance

  static __host__ T read_instance() {
    T *device_version;

    cudaMallocManaged((void **)&device_version, sizeof(T));

    read_singleton_kernel<my_type, T><<<1, 1>>>(device_version);

    cudaDeviceSynchronize();

    T output = device_version[0];

    cudaFree(device_version);

    return output;
  }

  static __host__ void write_instance(T write) {
    T *device_version;

    cudaMallocManaged((void **)&device_version, sizeof(T));

    device_version[0] = write;

    write_singleton_kernel<my_type, T><<<1, 1>>>(device_version);

    cudaDeviceSynchronize();

    cudaFree(device_version);
  }

  gpu_singleton(const gpu_singleton &) = delete;
  gpu_singleton &operator=(const gpu_singleton &) = delete;

 private:
  gpu_singleton() {}
  ~gpu_singleton() {}

};  // struct singleton

}  // namespace gpu_error

#endif  // End of singleton