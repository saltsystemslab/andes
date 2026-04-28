# ConfigureTestExecutable(name source output_dir cu_source1 [cu_source2 ...])
#
# Creates a per-test CUDA static library from the given .cu sources,
# then builds and links the test executable against it.
# If the .cu sources include gallatin_allocator_inst.h, also compile
# gallatin_allocator_inst.cu into the per-test library.
function(ConfigureTestExecutable EXE_NAME EXE_SRC EXE_DEST)
    set(CU_SOURCES ${ARGN})

    # Build a small per-test static library from the provided .cu files
    set(LIB_NAME "${EXE_NAME}_culib")
    add_library(${LIB_NAME} STATIC ${CU_SOURCES})

    target_compile_options(${LIB_NAME} PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
        $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-Xcompiler=-fno-var-tracking-assignments>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-fno-var-tracking-assignments>
    )

    target_include_directories(${LIB_NAME} PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/static_test_lib>"
        $<INSTALL_INTERFACE:include>)

    target_link_libraries(${LIB_NAME} PRIVATE andes)
    target_link_libraries(${LIB_NAME} PRIVATE cudadevrt cudart)

    set_target_properties(${LIB_NAME} PROPERTIES
        CUDA_ARCHITECTURES ${GTEST_GPU_ARCHS}
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS OFF
        UNITY_BUILD OFF
    )

    # Build the test executable
    add_executable(${EXE_NAME} "${EXE_SRC}")
    set_target_properties(${EXE_NAME} PROPERTIES
        CUDA_ARCHITECTURES ${GTEST_GPU_ARCHS}
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        RUNTIME_OUTPUT_DIRECTORY "${EXE_DEST}"
        LINKER_LANGUAGE CUDA
    )
    target_include_directories(${EXE_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(${EXE_NAME} PRIVATE ${LIB_NAME})
    target_link_libraries(${EXE_NAME} PRIVATE gtest_main cudadevrt)

endfunction()
