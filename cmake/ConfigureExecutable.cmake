function(ConfigureExecutableAndes EXE_NAME EXE_SRC EXE_DEST)

    message("Configuring ${EXE_NAME}")

    add_executable(${EXE_NAME} "${EXE_SRC}")
    set_target_properties(${EXE_NAME} PROPERTIES
                                          CUDA_ARCHITECTURES ${GPU_ARCHS}
                                          RUNTIME_OUTPUT_DIRECTORY "${EXE_DEST}")
    target_include_directories(${EXE_NAME} PRIVATE
                                             "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(${EXE_NAME} PRIVATE andes)
    target_link_libraries(${EXE_NAME} PRIVATE dl)


    message("Adding resolve target property to ${EXE_NAME}")
    set_target_properties(${EXE_NAME} PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)  

    target_compile_options(${EXE_NAME} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

    ConfigureGPUErrStatus(${EXE_NAME})

    # Auto-register for .submit_autotune() — andes_register_autotune is a no-op
    # when ANDES_AUTOTUNE=OFF, so this is free for users who never call the
    # autotune entry point.
    andes_register_autotune(${EXE_NAME})

endfunction(ConfigureExecutableAndes)