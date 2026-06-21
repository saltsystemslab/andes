# ConfigureTestExecutable(name source output_dir cu_source1 [cu_source2 ...])
#
# Creates a per-test CUDA static library from the given .cu sources,
# then builds and links the test executable against it.
#
# Auto-splitting (opt-in): any .cu source whose first few lines contain a
# `// ANDES_SPLIT_OK` marker AND has a matching `.h` declaring `int test_*();`
# functions is routed through split_compile_wrapper — each test becomes its
# own translation unit so `cmake --build . -jN` parallelizes per-test
# instead of serializing inside one giant TU.
#
# Sources without the marker are compiled as-is (today's behavior). The
# marker is the developer's signal that the source is safe to compile
# multiple times (helper kernels marked `static __global__`, allocator
# helpers `inline` with function-local statics, no file-scope non-static
# definitions that would collide).
include(${CMAKE_CURRENT_LIST_DIR}/SplitCompileWrapper.cmake)

function(_andes_maybe_split_wrapper SRC OUT_VAR)
    # Probe the first 60 lines for the marker. We avoid file(READ ... LIMIT)
    # because CMake versions differ on whether LIMIT is supported on text reads.
    file(STRINGS "${SRC}" _probe LIMIT_COUNT 60 REGEX "ANDES_SPLIT_OK")
    if(NOT _probe)
        set(${OUT_VAR} "${SRC}" PARENT_SCOPE)
        return()
    endif()

    # Marker present — derive header path by replacing .cu with .h. If the
    # header is missing or has no `int test_*();` declarations, fall back
    # to compiling the source as-is (and warn).
    get_filename_component(_dir "${SRC}" DIRECTORY)
    get_filename_component(_stem "${SRC}" NAME_WE)
    set(_hdr "${_dir}/${_stem}.h")
    if(NOT EXISTS "${_hdr}")
        message(WARNING
            "ConfigureTestExecutable: ${SRC} has ANDES_SPLIT_OK marker but "
            "no matching ${_hdr} — compiling monolithically.")
        set(${OUT_VAR} "${SRC}" PARENT_SCOPE)
        return()
    endif()

    split_compile_wrapper(
        HEADER  "${_hdr}"
        SOURCE  "${SRC}"
        OUT_VAR _split_srcs)
    set(${OUT_VAR} ${_split_srcs} PARENT_SCOPE)
endfunction()

function(ConfigureTestExecutable EXE_NAME EXE_SRC EXE_DEST)
    set(_raw_sources ${ARGN})
    set(CU_SOURCES "")
    foreach(_src IN LISTS _raw_sources)
        if(_src MATCHES "\\.cu$")
            _andes_maybe_split_wrapper("${_src}" _resolved)
            list(APPEND CU_SOURCES ${_resolved})
        else()
            list(APPEND CU_SOURCES "${_src}")
        endif()
    endforeach()

    # Build a small per-test static library from the (possibly split) .cu files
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

    # Work-stealing backend swap: when -DANDES_TEST_WS_BACKEND=ON AND this target
    # is on the allow-list (ANDES_WS_SWAPPABLE_TESTS), compile its wrapper(s) with
    # ANDES_TEST_WS_BACKEND so test_executor.h selects WorkStealingExecutor. The
    # allow-list grows one test at a time so we can compare WS vs bulk-sync per
    # test. Targets not on the list (structure tests, bulk-sync-internals tests)
    # stay bulk-sync even with the option ON.
    if(ANDES_TEST_WS_BACKEND AND ("${EXE_NAME}" IN_LIST ANDES_WS_SWAPPABLE_TESTS))
        target_compile_definitions(${LIB_NAME} PRIVATE ANDES_TEST_WS_BACKEND)
        message(STATUS "  [WS backend] ${EXE_NAME} -> WorkStealingExecutor")
    endif()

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
