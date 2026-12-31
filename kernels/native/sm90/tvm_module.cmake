# Build deterministic paged and pooled attention entry points. Reuse
# the packaged selector's architecture and checked occupancy constants.
if(QVAC_GRID_NATIVE_MOE_CUDA AND id STREQUAL "dpsk_v4_topk_v2_true")
  set(ordered_flags ${extra_flags})
  list(REMOVE_ITEM ordered_flags -DSGL_TOPK_MODE=1)
  set(ordered_kpool "${CMAKE_CURRENT_BINARY_DIR}/native_kpool.o")
  add_custom_command(OUTPUT "${ordered_kpool}"
    COMMAND "${QVAC_GRID_NVCC_EXECUTABLE}" ${QVAC_GRID_TVM_FFI_CUDA_FLAGS}
      ${ordered_flags} -DSGL_TOPK_MODE=2
      "-I${QVAC_GRID_TVM_FFI_INCLUDE_DIR}" "-I${QVAC_GRID_JIT_KERNEL_ROOT}/include"
      "-I${source_dir}" -c "${native_dir}/native_kpool.cu" -o "${ordered_kpool}"
    DEPENDS ${native_dir}/native_kpool.cu ${QVAC_GRID_JIT_TREE_FILES} VERBATIM)
  target_sources(qvac_grid_libtorch_runtime PRIVATE "${ordered_kpool}")
endif()
