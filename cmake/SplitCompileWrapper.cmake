# SplitCompileWrapper.cmake
#
# Header-driven, per-test compile-time fanout for the Andes test wrappers.
#
# Given a wrapper .cu source + its .h header (which declares the test
# functions), this helper generates one translation unit per declared test
# at build time, so `cmake --build . -jN` can parallelize what would
# otherwise be a single ~150s nvcc invocation. Per-flow kernel instantiation
# (~12 s/flow on Andes flow wrappers) stops accumulating in one TU and
# starts living on its own CPU core.
#
# Pipeline:
#   1. configure time: scripts/wrap_test_sections.py --list-sections is
#      invoked on the header+source to enumerate sections. The list defines
#      the stub files this function emits.
#   2. configure time: one stub `.cu` per section is written via
#      file(CONFIGURE) — each just sets `BUILD_<name>=1` then `#include`s a
#      build-dir copy of the WRAPPED source.
#   3. build time: an add_custom_command runs the same Python script to
#      produce the wrapped source (auto-insert `#if defined(BUILD_<X>) ||
#      defined(BUILD_ALL)` guards + `#line` directives), regenerating
#      whenever the header or source changes.
#
# Usage in a test directory CMakeLists.txt:
#     include(${CMAKE_SOURCE_DIR}/cmake/SplitCompileWrapper.cmake)
#     split_compile_wrapper(
#         HEADER  ${WRAPPER_DIR}/for_each_wrapper.h
#         SOURCE  ${WRAPPER_DIR}/for_each_wrapper.cu
#         OUT_VAR FOR_EACH_SPLIT_SRCS)
#     ConfigureTestExecutable(for_each_tests
#         ${CMAKE_CURRENT_SOURCE_DIR}/for_each_tests.cpp
#         ${CMAKE_CURRENT_BINARY_DIR}
#         ${FOR_EACH_SPLIT_SRCS}
#         ${GALLATIN_SRC})
#
# Developer workflow for a new test: declare it in the .h, define it in
# the .cu, call EXPECT_EQ in the .cpp. CMake reconfigures on header change
# (CMAKE_CONFIGURE_DEPENDS), the script picks up the new declaration, and
# the build emits a new per-test stub. No CMake edits required.
#
# Backward compat: the wrapped source defaults to BUILD_ALL when nothing
# is defined, so the static_test_lib glob → allTests path keeps working
# (it compiles the unwrapped source directly, not the build-dir copy).

function(split_compile_wrapper)
    cmake_parse_arguments(SCW "" "HEADER;SOURCE;OUT_VAR" "" ${ARGN})

    foreach(_field HEADER SOURCE OUT_VAR)
        if(NOT SCW_${_field})
            message(FATAL_ERROR "split_compile_wrapper: ${_field} is required")
        endif()
    endforeach()
    foreach(_f "${SCW_HEADER}" "${SCW_SOURCE}")
        if(NOT EXISTS "${_f}")
            message(FATAL_ERROR "split_compile_wrapper: file not found: ${_f}")
        endif()
    endforeach()

    # Anchor to the dir of the file DEFINING this function (andes/cmake/) so the
    # script resolves to andes/scripts/ in BOTH standalone and subproject builds.
    # CMAKE_SOURCE_DIR is the top-level project, which is andes_benchmarks/ when
    # andes is add_subdirectory'd — that pointed at a nonexistent
    # andes_benchmarks/scripts/wrap_test_sections.py and broke reconfigure.
    set(_script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../scripts/wrap_test_sections.py")
    if(NOT EXISTS "${_script}")
        message(FATAL_ERROR "split_compile_wrapper: missing ${_script}")
    endif()

    # Re-run configure if the header or source changes so the section list
    # below stays in sync with the developer's edits.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${SCW_HEADER}" "${SCW_SOURCE}" "${_script}")

    find_package(Python3 REQUIRED COMPONENTS Interpreter)

    # Step 1: enumerate sections from the header.
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${_script}"
            --header "${SCW_HEADER}"
            --source "${SCW_SOURCE}"
            --list-sections
        OUTPUT_VARIABLE _scw_section_list
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE _scw_rc
    )
    if(NOT _scw_rc EQUAL 0)
        message(FATAL_ERROR
            "split_compile_wrapper: wrap_test_sections.py --list-sections "
            "failed (exit ${_scw_rc}) for ${SCW_SOURCE}")
    endif()
    string(REPLACE "\n" ";" _scw_sections "${_scw_section_list}")

    get_filename_component(_scw_src_stem "${SCW_SOURCE}" NAME_WE)
    set(_scw_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/split_${_scw_src_stem}")
    file(MAKE_DIRECTORY "${_scw_gen_dir}")

    # Step 2: build-time generation of the wrapped source. The wrapped file
    # is a single .cu the stubs share — running the script once per build
    # is enough.
    set(_scw_wrapped "${_scw_gen_dir}/${_scw_src_stem}.wrapped.cu")
    add_custom_command(
        OUTPUT "${_scw_wrapped}"
        COMMAND "${Python3_EXECUTABLE}" "${_script}"
                --header "${SCW_HEADER}"
                --source "${SCW_SOURCE}"
                --out "${_scw_wrapped}"
        DEPENDS "${SCW_HEADER}" "${SCW_SOURCE}" "${_script}"
        COMMENT "Wrapping ${_scw_src_stem}.cu into per-test sections"
        VERBATIM)

    # Step 3: one tiny stub per section. Each stub regenerates only when
    # its content actually changes (file(CONFIGURE) is content-stable).
    set(_scw_outputs "")
    foreach(_section IN LISTS _scw_sections)
        if(_section STREQUAL "")
            continue()
        endif()
        set(_stub "${_scw_gen_dir}/${_scw_src_stem}_${_section}.cu")
        file(CONFIGURE
            OUTPUT "${_stub}"
            CONTENT
"// AUTO-GENERATED by cmake/SplitCompileWrapper.cmake — do not edit.
// Section: ${_section}
#define BUILDING_SECTIONS 1
#define BUILD_${_section} 1
#include \"${_scw_wrapped}\"
")
        # The stub depends on the wrapped file existing at build time.
        set_source_files_properties("${_stub}" PROPERTIES
            OBJECT_DEPENDS "${_scw_wrapped}")
        list(APPEND _scw_outputs "${_stub}")
    endforeach()

    set("${SCW_OUT_VAR}" ${_scw_outputs} PARENT_SCOPE)

    list(LENGTH _scw_outputs _scw_count)
    message(STATUS "split_compile_wrapper: ${_scw_src_stem}.cu -> ${_scw_count} per-test TUs")
endfunction()
