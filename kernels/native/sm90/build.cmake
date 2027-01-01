if(QVAC_GRID_NATIVE_CUDA)
  if(NOT QVAC_GRID_CUDA_ARCH MATCHES "^90a?$" OR NOT QVAC_GRID_FLASHINFER_ROOT OR NOT QVAC_GRID_TVM_FFI_ROOT)
    message(FATAL_ERROR "QVAC_GRID_NATIVE_CUDA requires SM90, FlashInfer sources and TVM-FFI")
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(native_generated "${CMAKE_CURRENT_BINARY_DIR}/native-generated")
  set(QVAC_GRID_NATIVE_PROFILES "" CACHE STRING
      "Native profile filenames to build (semicolon-separated, default from native.json)")
  set(generator "${PROJECT_SOURCE_DIR}/tools/aot/native_specializations.py")
  file(GLOB_RECURSE spec_files CONFIGURE_DEPENDS "${native_specs}/*.json")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${generator}" ${spec_files}
    "${native_dir}/specializations.py"
    "${PROJECT_SOURCE_DIR}/tools/aot/native_codegen.py"
    "${native_dir}/deep_gemm.cpp"
    "${PROJECT_SOURCE_DIR}/src/kernels/deep_gemm_sm90.cpp"
    "${PROJECT_SOURCE_DIR}/include/qvac_grid/kernels/deep_gemm_sm90.h"
    "${PROJECT_SOURCE_DIR}/include/qvac_grid/layers/hyperconnection/mhc_splits.h")
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${generator}" "${native_specs}" "${native_generated}"
                  "${CMAKE_CXX_COMPILER}" ${QVAC_GRID_NATIVE_PROFILES} COMMAND_ERROR_IS_FATAL ANY)
  target_include_directories(qvac_grid_libtorch_runtime PRIVATE "${native_generated}")
  target_sources(qvac_grid_libtorch_runtime PRIVATE "${native_dir}/../common/device_policy.cpp")
  # Compile only the communication entry points Grid calls. No JIT module,
  # Python extension, or generated source is involved in this target.
  set(fi_data "${QVAC_GRID_FLASHINFER_ROOT}/data")
  foreach(op IN ITEMS trtllm_allreduce trtllm_allreduce_fusion)
    set(obj "${CMAKE_CURRENT_BINARY_DIR}/${op}.o")
    add_custom_command(OUTPUT "${obj}"
      COMMAND "${QVAC_GRID_NVCC_EXECUTABLE}" -std=c++17 -O3 -Xcompiler=-fPIC
        --expt-relaxed-constexpr -gencode=arch=compute_90a,code=sm_90a -use_fast_math -DNDEBUG
        -DFLASHINFER_ENABLE_F16 -DFLASHINFER_ENABLE_BF16 -DFLASHINFER_ENABLE_FP8_E4M3
        -DFLASHINFER_ENABLE_FP8_E5M2 -DFLASHINFER_ENABLE_FP4_E2M1 -DFLASHINFER_ENABLE_FP8_E8M0
        "-I${QVAC_GRID_TVM_FFI_INCLUDE_DIR}" "-I${fi_data}/include" "-I${fi_data}/csrc"
        "-I${fi_data}/cutlass/include" "-I${fi_data}/cutlass/tools/util/include"
        "-I${fi_data}/spdlog/include" -MD -MF "${obj}.d"
        -c "${fi_data}/csrc/${op}.cu" -o "${obj}"
      DEPENDS "${fi_data}/csrc/${op}.cu"
      DEPFILE "${obj}.d"
      VERBATIM)
    target_sources(qvac_grid_libtorch_runtime PRIVATE "${obj}")
  endforeach()
  target_link_libraries(qvac_grid_libtorch_runtime PUBLIC "${QVAC_GRID_TVM_FFI_LIBRARY}")
  foreach(kernel IN ITEMS native_gdn native_context)
    set(kernel_object "${CMAKE_CURRENT_BINARY_DIR}/${kernel}.o")
    add_custom_command(OUTPUT "${kernel_object}"
      COMMAND "${QVAC_GRID_NVCC_EXECUTABLE}" -std=c++20 -O3 -Xcompiler=-fPIC
        --expt-relaxed-constexpr -gencode=arch=compute_90a,code=sm_90a -use_fast_math -DNDEBUG -DFLAT_SM90A_ENABLED
        "-I${CMAKE_CURRENT_SOURCE_DIR}/include" "-I${native_generated}"
        "-I${CMAKE_CURRENT_SOURCE_DIR}/third_party/flashinfer-gdn/include"
        "-I${fi_data}/cutlass/include" "-I${fi_data}/cutlass/tools/util/include"
        -MD -MF "${kernel_object}.d"
        -c "${native_dir}/${kernel}.cu" -o "${kernel_object}"
      DEPENDS ${native_dir}/${kernel}.cu include/qvac_grid/kernels/${kernel}.h
      DEPFILE "${kernel_object}.d"
      VERBATIM)
    target_sources(qvac_grid_libtorch_runtime PRIVATE "${kernel_object}")
  endforeach()
  set(native_cuda_object "${CMAKE_CURRENT_BINARY_DIR}/native_cuda.o")
  set(native_includes)
  foreach(dir IN LISTS TORCH_INCLUDE_DIRS)
    list(APPEND native_includes "-I${dir}")
  endforeach()
  add_custom_command(OUTPUT "${native_cuda_object}"
    COMMAND "${QVAC_GRID_NVCC_EXECUTABLE}" -std=c++20 -O3 -Xcompiler=-fPIC
      --expt-relaxed-constexpr "-gencode=arch=compute_${QVAC_GRID_CUDA_ARCH},code=sm_${QVAC_GRID_CUDA_ARCH}"
      "-I${CMAKE_CURRENT_SOURCE_DIR}/include" "-I${native_generated}" ${native_includes}
      -MD -MF "${native_cuda_object}.d"
      -c "${native_dir}/native_cuda.cu" -o "${native_cuda_object}"
    DEPENDS "${native_generated}/native_shapes.h" ${native_dir}/native_cuda.cu include/qvac_grid/kernels/native_cuda.h
    DEPFILE "${native_cuda_object}.d" VERBATIM)
  target_sources(qvac_grid_libtorch_runtime PRIVATE "${native_cuda_object}")
  target_compile_definitions(qvac_grid_libtorch_runtime PRIVATE QVAC_GRID_NATIVE_CUDA=1)
endif()

if(QVAC_GRID_NATIVE_MOE_CUDA)
  if(NOT QVAC_GRID_NATIVE_CUDA OR NOT QVAC_GRID_DEEP_GEMM_ROOT)
    message(FATAL_ERROR "QVAC_GRID_NATIVE_MOE_CUDA requires QVAC_GRID_NATIVE_CUDA and DeepGEMM 0.2.8 headers")
  endif()
  if(NOT QVAC_GRID_CUDA_ARCH STREQUAL "90a")
    message(FATAL_ERROR "Native MoE currently requires SM90a")
  endif()
  set(moe_object "${CMAKE_CURRENT_BINARY_DIR}/native_moe.o")
  add_custom_command(OUTPUT "${moe_object}"
    COMMAND "${QVAC_GRID_NVCC_EXECUTABLE}" -std=c++20 -O3 -Xcompiler=-fPIC
      --expt-relaxed-constexpr -gencode=arch=compute_90a,code=sm_90a
      "-I${CMAKE_CURRENT_SOURCE_DIR}/include" "-I${native_generated}" ${native_includes}
      -MD -MF "${moe_object}.d"
      -c "${native_dir}/native_moe.cu" -o "${moe_object}"
    DEPENDS "${native_generated}/native_shapes.h" "${native_generated}/mix4.inc" "${native_generated}/rms.inc" ${native_dir}/native_moe.cu
            include/qvac_grid/kernels/native_moe.h include/qvac_grid/kernels/native_sampling.h
    DEPFILE "${moe_object}.d" VERBATIM)
  target_sources(qvac_grid_libtorch_runtime PRIVATE "${moe_object}")
  # Use the pinned Marlin math and FP32 scratch layout, but publish each
  # complete stripe independently. The native launcher handles the final
  # reduction. The original module and source tree are unchanged.
  set(marlin_dir "${QVAC_GRID_JIT_KERNEL_ROOT}/csrc/gemm/marlin")
  file(READ "${marlin_dir}/marlin_template.h" marlin_source)
  string(REPLACE "thread_block_reduce();"
    "thread_block_reduce(); if (slice_count > 1) { locks_off = blockIdx.x; global_reduce_fp32(true, false); return; }"
    marlin_partial "${marlin_source}")
  if(marlin_partial STREQUAL marlin_source)
    message(FATAL_ERROR "Unexpected Marlin reduction. Verify the pinned device kernel.")
  endif()
  file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/marlin_partial.cuh" CONTENT "${marlin_partial}" @ONLY)
  set(marlin_object "${CMAKE_CURRENT_BINARY_DIR}/native_marlin.o")
  add_custom_command(OUTPUT "${marlin_object}"
    COMMAND "${QVAC_GRID_NVCC_EXECUTABLE}" ${QVAC_GRID_TVM_FFI_CUDA_FLAGS}
      "-I${CMAKE_CURRENT_SOURCE_DIR}/include" "-I${native_generated}" ${native_includes}
      "-I${QVAC_GRID_TVM_FFI_INCLUDE_DIR}" "-I${QVAC_GRID_JIT_KERNEL_ROOT}/include"
      "-I${QVAC_GRID_JIT_KERNEL_ROOT}/csrc" "-I${marlin_dir}" "-I${CMAKE_CURRENT_BINARY_DIR}"
      -MD -MF "${marlin_object}.d"
      -c "${native_dir}/../common/quantization/marlin.cu" -o "${marlin_object}"
    DEPENDS "${native_dir}/../common/quantization/marlin.cu" include/qvac_grid/kernels/native_moe.h
    DEPFILE "${marlin_object}.d" VERBATIM)
  target_sources(qvac_grid_libtorch_runtime PRIVATE "${marlin_object}")
  include("${native_dir}/QvacGridNativeDeepGemm.cmake")
  include("${native_dir}/QvacGridNativeFlashInfer.cmake")
  set(QVAC_GRID_HUMMING_ROOT "$ENV{QVAC_GRID_HUMMING_ROOT}" CACHE PATH "Humming 0.1.18 source headers")
  if(QVAC_GRID_HUMMING_ROOT)
    if(NOT EXISTS "${QVAC_GRID_HUMMING_ROOT}/include/humming/kernel/humming_ws.cuh")
      message(FATAL_ERROR "QVAC_GRID_HUMMING_ROOT must contain include/humming/kernel")
    endif()
    include("${native_dir}/QvacGridNativeHumming.cmake")
    target_sources(qvac_grid_libtorch_runtime PRIVATE src/layers/moe/native_humming_plan.cpp)
    set_property(SOURCE src/kernels/package_kernels.cpp src/layers/moe/humming_launcher.cpp
                 src/layers/moe/mxfp4_humming.cpp APPEND PROPERTY COMPILE_DEFINITIONS QVAC_GRID_NATIVE_HUMMING=1)
  endif()
  target_compile_definitions(qvac_grid_libtorch_runtime PRIVATE QVAC_GRID_NATIVE_MOE_CUDA=1)
endif()
