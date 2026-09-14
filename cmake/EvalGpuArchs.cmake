
# Copyright (c) 2019, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# taken from jrhemstad
# https://github.com/NVIDIA/cuCollections/blob/dev/cmake/EvalGpuArchs.cmake

function(evaluate_gpu_archs gpu_archs)
  set(eval_file ${PROJECT_BINARY_DIR}/eval_gpu_archs.cu)
  set(eval_exe ${PROJECT_BINARY_DIR}/eval_gpu_archs)
  set(error_file ${PROJECT_BINARY_DIR}/eval_gpu_archs.stderr.log)
  file(WRITE ${eval_file}
    "
#include <cstdio>
#include <set>
#include <string>
using namespace std;
int main(int argc, char** argv) {
  set<string> archs;
  int nDevices;
  if((cudaGetDeviceCount(&nDevices) == cudaSuccess) && (nDevices > 0)) {
    for(int dev=0;dev<nDevices;++dev) {
      char buff[32];
      cudaDeviceProp prop;
      if(cudaGetDeviceProperties(&prop, dev) != cudaSuccess) continue;
      sprintf(buff, \"%d%d\", prop.major, prop.minor);
      archs.insert(buff);
    }
  }
  // No visible GPU: emit a sentinel so the CMake side can warn before it
  // falls back to sm_90 (CUDA 13 dropped sm_70; 90 = Hopper/H200 default).
  if(archs.empty()) {
    printf(\"EMPTY\");
  } else {
    bool first = true;
    for(const auto& arch : archs) {
      printf(first? \"%s\" : \";%s\", arch.c_str());
      first = false;
    }
  }
  printf(\"\\n\");
  return 0;
}
")
  execute_process(
    COMMAND ${CMAKE_CUDA_COMPILER}
      -std=c++11
      -o ${eval_exe}
      --run
      ${eval_file}
    OUTPUT_VARIABLE __gpu_archs
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_FILE ${error_file})
  if(__gpu_archs STREQUAL "EMPTY")
    message(WARNING
      "Andes: no CUDA GPU detected at configure time — defaulting GPU_ARCHS to 90 "
      "(Hopper / H200). If you are building for a different GPU, pass "
      "-DGPU_ARCHS=<arch> (e.g. 120 for RTX 6000 Blackwell, 80 for A100) so you "
      "don't ship wrong-arch binaries.")
    set(__gpu_archs "90")
  endif()
  message("Auto detection of gpu-archs: ${__gpu_archs}")
  set(${gpu_archs} ${__gpu_archs} PARENT_SCOPE)
endfunction(evaluate_gpu_archs)