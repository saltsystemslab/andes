# Installation

## Prerequisites

- CUDA Toolkit 11.8 or later
- CMake 3.18 or later
- C++17 compatible compiler
- NVIDIA GPU with compute capability 7.0+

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
make
```

### 4. Build with Documentation (Optional)

```bash
cmake .. -DBUILD_DOCS=ON
make docs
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

Run the test suite:

```bash
cd build
./run_tests.sh
```

Or with compute-sanitizer:

```bash
./run_tests.sh --sanitizer
```

All tests should pass.

## Debug Build

For development with debug symbols and assertions:

```bash
cmake .. -DANDES_DEBUG=ON -DCMAKE_BUILD_TYPE=Debug
make
```

## Next Steps

Continue to the [Quick Start Guide](quickstart.md) to write your first flow.
