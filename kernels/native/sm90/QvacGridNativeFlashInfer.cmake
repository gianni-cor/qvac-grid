# Native FlashInfer 0.7.4. Use the installed CUDA source tree only.
set(fi_data "${QVAC_GRID_FLASHINFER_ROOT}/data")
foreach(unit IN ITEMS sampling renorm flashinfer_sampling_binding
    cascade flashinfer_cascade_binding quantization flashinfer_quantization_binding
    batch_prefill_sm90 batch_prefill_sm90_jit_binding
    batch_prefill_paged_sm90_0 batch_prefill_paged_sm90_1 batch_prefill_paged_sm90_2 batch_prefill_paged_sm90_3
    batch_prefill_ragged_sm90_0 batch_prefill_ragged_sm90_1 batch_prefill_ragged_sm90_2 batch_prefill_ragged_sm90_3
    batch_prefill batch_prefill_jit_binding
    batch_prefill_paged_0 batch_prefill_paged_1 batch_prefill_paged_2 batch_prefill_paged_3
    batch_prefill_ragged_0 batch_prefill_ragged_1 batch_prefill_ragged_2 batch_prefill_ragged_3
    topk cub_topk flashinfer_topk_binding
    flashinfer_fast_topk_clusters_binding batch_mla_sm90_binding
    batch_mla_sm90_plan batch_mla_sm90_run)
  set(obj "${CMAKE_CURRENT_BINARY_DIR}/native_${unit}.o")
  add_custom_command(OUTPUT "${obj}"
    COMMAND "${QVAC_GRID_NVCC_EXECUTABLE}" -std=c++17 -O3 -Xcompiler=-fPIC
      --expt-relaxed-constexpr -gencode=arch=compute_90a,code=sm_90a -use_fast_math -DNDEBUG
      -DFLASHINFER_ENABLE_F16 -DFLASHINFER_ENABLE_BF16 -DFLASHINFER_ENABLE_FP8_E4M3
      -DFLASHINFER_ENABLE_FP8_E5M2 -DFLASHINFER_ENABLE_FP4_E2M1 -DFLASHINFER_ENABLE_FP8_E8M0
      ${kernel_includes} "-I${kernel_flashinfer_sources}" "-I${fi_data}/include" "-I${fi_data}/include/flashinfer" "-I${fi_data}/csrc"
      "-I${fi_data}/cccl/libcudacxx/include" "-I${fi_data}/cccl/cub" "-I${fi_data}/cccl/thrust"
      "-I${fi_data}/cutlass/include" "-I${fi_data}/cutlass/tools/util/include"
      "-I${fi_data}/spdlog/include" "-I${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/flashinfer"
      -MD -MF "${obj}.d" -c "${kernel_flashinfer_sources}/${unit}.cu" -o "${obj}"
    DEPENDS "${kernel_flashinfer_sources}/${unit}.cu" DEPFILE "${obj}.d" VERBATIM)
  target_sources(qvac_grid_libtorch_runtime PRIVATE "${obj}")
endforeach()
