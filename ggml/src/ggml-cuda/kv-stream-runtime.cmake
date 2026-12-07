# Generate arithmetic per tile, not per K/V format combination.
function(ggml_cuda_kv_stream_runtime_instances directory output_directory output_sources)
    set(sources "")
    foreach(geometry IN ITEMS 1-8 2-8 4-8 8-8 4-2 8-2)
        string(REPLACE "-" ";" shape "${geometry}")
        list(GET shape 0 KV_STREAM_COLUMNS)
        list(GET shape 1 KV_STREAM_GROUPS)
        set(path "${output_directory}/kv-stream-mma-runtime-${geometry}.cu")
        # configure_file() rewrites its output on every CMake run even when the content is
        # unchanged (new mtime), which would invalidate the six heavy runtime objects on any
        # reconfigure. Write only when the content actually changes:
        configure_file("${directory}/kv-stream-mma-runtime-instance.cu.in" "${path}.new" @ONLY)
        file(READ "${path}.new" new_content)
        file(READ "${path}" old_content ERROR_FILE_NOT_FOUND)
        if(NOT old_content STREQUAL new_content)
            file(RENAME "${path}.new" "${path}")
        else()
            file(REMOVE "${path}.new")
        endif()
        # Heavy-runtime-object compile options (memory/compile-time reducers — the single
        # cicc instance of these TUs peaked at ~40 GB and ptxas at ~54 GB on the 32 GiB
        # build box; BUILD-VERIFY.md §2.1). ptxas defaults to -O3 and runs expensive
        # optimizations for -O >= 2 (CUDA compiler driver doc §4.2.9.1), so -O1 turns
        # them off (the explicit false is belt-and-braces); -Ofast-compile is the
        # device-side fast-compile level (§4.2.3.15 — nvcc's -O is host-only).
        if(GGML_HEAVY_CUDA_OPTS)
            string(REPLACE " " ";" _heavy_cuda_opts "${GGML_HEAVY_CUDA_OPTS}")
            set_source_files_properties("${path}" PROPERTIES COMPILE_OPTIONS "${_heavy_cuda_opts}")
        endif()
        list(APPEND sources "${path}")
    endforeach()
    set(${output_sources} ${sources} PARENT_SCOPE)
endfunction()
