# Humming 0.1.18, H100 SM90a, grouped and indexed FP4 experts.
# The tuning document contains numeric choices only. No JIT or Python
# package is loaded to instantiate or register the kernels.
set(hum_root "${PROJECT_SOURCE_DIR}")
set(hum_dir "${CMAKE_CURRENT_BINARY_DIR}/native-humming")
file(MAKE_DIRECTORY "${hum_dir}")
file(READ "${native_generated}/plans.json" hum_plans)

# Humming 0.1.18 normally lets multiple Stream-K contributions add to a
# BF16 tile in arrival order. Reuse its slice-ordered acquire/release pair
# for NVFP4, including TMA stores. Leave the vendor tree and MXFP4 alone.
set(hum_pipeline "humming/epilogue/pipeline.cuh")
set(hum_source "${QVAC_GRID_HUMMING_ROOT}/include/${hum_pipeline}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${hum_source}")
file(READ "${hum_source}" hum_epilogue)
set(hum_relaxed "Ctx::kUseTmaC || (GmemWriter::kHasNativeAtomicAdd && slice_count > 3)")
string(REPLACE "${hum_relaxed}" "false" hum_ordered "${hum_epilogue}")
string(LENGTH "${hum_epilogue}" hum_old_size)
string(LENGTH "${hum_ordered}" hum_new_size)
string(LENGTH "${hum_relaxed}" hum_guard_size)
math(EXPR hum_expected "${hum_old_size} - 2 * (${hum_guard_size} - 5)")
if(NOT hum_new_size EQUAL hum_expected)
  message(FATAL_ERROR "Unexpected Humming Stream-K acquire/release guards. Check Humming 0.1.18.")
endif()
file(CONFIGURE OUTPUT "${hum_dir}/ordered/${hum_pipeline}" CONTENT "${hum_ordered}" @ONLY)

function(grid_humming_object symbol src)
  set(obj "${hum_dir}/${symbol}.o")
  add_custom_command(OUTPUT "${obj}"
    COMMAND "${QVAC_GRID_NVCC_EXECUTABLE}" -gencode=arch=compute_90a,code=sm_90a -O3
      -std=c++20 --diag-suppress=161,177,186 -Xcompiler=-fPIC --expt-relaxed-constexpr --expt-extended-lambda
      --extra-device-vectorization --ptxas-options=-O3 --ptxas-options=--register-usage-level=10
      ${hum_extra_includes} "-I${native_generated}" "-I${QVAC_GRID_HUMMING_ROOT}/include" "-I${hum_root}/include" -MD -MF "${obj}.d"
      -c "${src}" -o "${obj}"
    DEPENDS "${src}" DEPFILE "${obj}.d" VERBATIM)
  target_sources(qvac_grid_libtorch_runtime PRIVATE "${obj}")
endfunction()

function(hum_parameter key default)
  string(JSON value ERROR_VARIABLE missing GET "${config}" "${key}")
  if(missing)
    set(value "${default}")
  elseif(value STREQUAL "ON")
    set(value 1)
  elseif(value STREQUAL "OFF")
    set(value 0)
  endif()
  set(${key} "${value}" PARENT_SCOPE)
endfunction()

function(grid_humming_gemm symbol)
  foreach(key n k bits experts pad_n pad_k quant_method)
    string(JSON ${key} GET "${plan}" "${key}")
  endforeach()
  foreach(dim 0 1 2)
    string(SUBSTRING "mnk" ${dim} 1 axis)
    string(JSON b${axis} GET "${config}" block_shape ${dim})
    string(JSON w${axis} GET "${config}" warp_shape ${dim})
  endforeach()
  foreach(key num_ctas_per_sm num_stages use_stream_k mma_type)
    hum_parameter(${key} "missing")
  endforeach()
  hum_parameter(use_tma 0)
  hum_parameter(use_tma_a "${use_tma}")
  hum_parameter(use_warp_spec 0)
  string(JSON indexed_layout GET "${plan}" indexed)
  set(indexed 0)
  if(indexed_layout)
    set(indexed 1)
  endif()
  hum_parameter(smem_reuse_mode all_stages)
  hum_parameter(wgmma_split_issue_wait 0)
  hum_parameter(wgmma_use_late_as 0)
  hum_parameter(producer_stage_unroll "${num_stages}")
  hum_parameter(use_tma_c "${use_tma}")
  hum_parameter(raster_group_m 1)
  set(wg 0)
  if(mma_type STREQUAL "wgmma")
    set(wg 1)
  endif()
  set(reuse 2)
  if(smem_reuse_mode STREQUAL "none")
    set(reuse 0)
  endif()
  if(bits EQUAL 8)
    set(ag 128)
    set(bg 32)
    set(opcode "k32.f32.e4m3.e4m3")
    set(transpose "")
  else()
    set(ag 0)
    set(bg 16)
    set(opcode "k16.f32.bf16.bf16")
    set(transpose ", 0")
  endif()
  set(mxfp4_bf16 false)
  if(quant_method STREQUAL "mxfp4" AND bits EQUAL 16)
    set(bg 32)
    set(mxfp4_bf16 true)
  endif()
  # PTX requires an explicit list of wm/2 accumulator registers, followed
  # by four packed weight registers, the descriptor and the predicate.
  set(outputs "")
  set(inputs "")
  set(constraints "")
  math(EXPR last "${wm}/2-1")
  foreach(r RANGE 0 ${last})
    list(APPEND outputs "%${r}")
    list(APPEND constraints "\"+f\"(d[${r}])")
  endforeach()
  foreach(i 1 2 3 4)
    math(EXPR r "${last}+${i}")
    list(APPEND inputs "%${r}")
  endforeach()
  math(EXPR desc "${last}+5")
  math(EXPR pred "${desc}+1")
  foreach(key outputs inputs constraints)
    list(JOIN ${key} ", " ${key})
  endforeach()
  configure_file("${native_dir}/native_humming.cu.in" "${hum_dir}/${symbol}.cu" @ONLY)
  string(JSON ordered ERROR_VARIABLE missing GET "${plan}" ordered_stream_k)
  if(ordered AND use_stream_k)
    set(hum_extra_includes "-I${hum_dir}/ordered")
  endif()
  grid_humming_object("${symbol}" "${hum_dir}/${symbol}.cu")
endfunction()

grid_humming_object(grid_hum_input "${native_dir}/native_humming_input.cu")
set(hum_decls "")
set(hum_lookup "")
string(JSON plan_count LENGTH "${hum_plans}")
set(plan_id 0)
while(plan_id LESS plan_count)
  string(JSON name MEMBER "${hum_plans}" ${plan_id})
  math(EXPR plan_id "${plan_id}+1")
  string(JSON plan GET "${hum_plans}" "${name}")
  string(JSON hum_count GET "${plan}" offset)
  string(JSON count LENGTH "${plan}" configs)
  math(EXPR last "${count}-1")
  foreach(i RANGE 0 ${last})
    string(JSON config GET "${plan}" configs ${i})
    set(symbol "grid_hum_${name}_${i}")
    grid_humming_gemm("${symbol}")
    string(APPEND hum_decls "namespace ${symbol} { qvac_grid::humming::NativeKernel get(); }\n")
    string(APPEND hum_lookup "    case ${hum_count}: return ::${symbol}::get();\n")
    math(EXPR hum_count "${hum_count}+1")
  endforeach()
endwhile()
file(READ "${native_generated}/tuning.json" hum_tuning)
file(CONFIGURE OUTPUT "${hum_dir}/registry.cpp" CONTENT [=[
#include "qvac_grid/layers/moe/native_humming.h"
#include <stdexcept>
@hum_decls@
namespace qvac_grid::humming {
NativeKernel native_kernel(int index) {
  switch (index) {
@hum_lookup@
    default: throw std::out_of_range("Native Humming kernel index");
  }
}
const char* native_tuning() { return R"plans(@hum_tuning@)plans"; }
}
]=] @ONLY)
target_sources(qvac_grid_libtorch_runtime PRIVATE "${hum_dir}/registry.cpp")
