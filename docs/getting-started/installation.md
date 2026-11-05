# Installation

## Prerequisites

- CUDA Toolkit 12.8 or later
- CMake 3.18 or later
- C++20 compatible host compiler (Andes uses C++20 features)
- Python 3 (used by the build's split-compile wrapper and the `.submit_autotune()` JIT driver)
- NVIDIA GPU with compute capability 7.0+ (Volta or newer)
- Network access on the first configure (Gallatin and argparse are fetched via CPM)

## Building from Source

### 1. Clone the Repository

```bash
git clone https://github.com/SaltSystemsLab/andes.git
cd andes
```

### 2. Build the Project

```bash
mkdir build && cd build
cmake ..
cmake --build . --parallel
```

A first build pulls Gallatin via CPM and compiles the test, example, and demo targets.

### 3. Use a CMake Preset (Recommended)

Andes ships with presets for common configurations:

```bash
cmake --preset dev-debug         # Debug build with ANDES_DEBUG assertions
cmake --preset dev-sanitizer     # Debug + POISON + TRACK_ALLOCS for memory bug hunts
cmake --preset release-profile   # Release + -lineinfo + ptxas verbose
cmake --preset stats             # Release + ANDES_STATS per-round stats and flow profiler
cmake --preset autotune          # Release with ANDES_AUTOTUNE (on by default; .submit_autotune() JIT sweeps)
cmake --build --preset dev-debug
```

The preset puts build output in `build/<preset-name>/` so multiple configs can coexist. All CMake options, compile definitions and environment variables are listed in the [Build & environment reference](../reference/configuration.md).

### 4. Build with Documentation (Optional)

```bash
cmake .. -DBUILD_DOCS=ON
cmake --build . --target docs
```

This generates Doxygen API documentation in `doxygen_output/html/`.

## Environment Setup

Add CUDA to your path (if not already configured):

```bash
export PATH=$PATH:/usr/local/cuda/bin
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

Add these to your `~/.bashrc` or `~/.zshrc` to make them permanent.

## Verify Installation

From the repo root, `run_tests.sh` configures CMake into `build/`, builds the full suite, and runs every test binary:

```bash
./run_tests.sh                  # all tests, no sanitizer
./run_tests.sh --sanitizer      # all tests under compute-sanitizer memcheck
./run_tests.sh build/           # reuse an existing build dir (skips cmake)
```

All tests should pass.

## Debug Build (Manual)

If you prefer not to use a preset, the equivalent of `dev-debug` is:

```bash
cmake .. -DCMAKE_BUILD_TYPE=Debug -DANDES_DEBUG=ON
cmake --build . --parallel
```

`-DCMAKE_BUILD_TYPE=Debug` adds `-G -g` to the CUDA compile lines (so `cuda-gdb` works). `-DANDES_DEBUG=ON` enables device-side `andes_assert(cond, ...)` checks. They are independent — turn on whichever you need.

## Using Andes in Your Project

Andes is a header-only `INTERFACE` library exposing the `andes::andes` target
(which applies C++20, `-rdc=true` / separable compilation, and links
`cudadevrt` for you). There are two ways to consume it.

**As a subdirectory** (or via FetchContent / CPM):

```cmake
add_subdirectory(third_party/andes)

add_executable(my_app main.cu)
target_link_libraries(my_app PRIVATE andes::andes)
```

**As an installed package.** Configure with `-DANDES_INSTALL=ON`, install, then
`find_package` it — this bundles the `andes`, `gpu_error`, and Gallatin headers
and generates `andes-config.cmake`:

```bash
cmake .. -DANDES_INSTALL=ON -DCMAKE_INSTALL_PREFIX=/path/to/prefix
cmake --build . && cmake --install .
```

```cmake
find_package(andes REQUIRED)
target_link_libraries(my_app PRIVATE andes::andes)
```

## Next Steps

Continue to the [Quick Start Guide](quickstart.md) to write your first flow.
