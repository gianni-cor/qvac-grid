# Instantiate the pinned DeepGEMM 0.2.8 C++ headers with NVCC. Each
# specialization keeps Grid's existing request key, launch and shared memory.
set(dg_spec "${native_generated}/deep_gemm.json")
file(READ "${dg_spec}" dg_rows)
set(dg_decls "")
set(dg_lookup "")
set(dg_dir "${CMAKE_CURRENT_BINARY_DIR}/native-dg")
file(MAKE_DIRECTORY "${dg_dir}")
function(grid_deep_gemm_family name header cpp_name cpp_header)
  string(JSON count ERROR_VARIABLE missing LENGTH "${dg_rows}" "${name}")
  if(missing OR count EQUAL 0)
    return()
  endif()
  if(name STREQUAL "transpose_fp32")
    # The pinned layout header also declares a packing kernel whose extern
    # shared array has the same name but a different type. NVCC rejects the
    # collision. Include just the unmodified transpose in this translation unit.
    set(layout "${QVAC_GRID_DEEP_GEMM_ROOT}/include/deep_gemm/${header}.cuh")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${layout}")
    file(READ "${layout}" layout_source)
    string(FIND "${layout_source}" "// NOTES: the two kernels below" end)
    if(end LESS 0)
      message(FATAL_ERROR "Unexpected DeepGEMM 0.2.8 layout header")
    endif()
    string(SUBSTRING "${layout_source}" 0 ${end} transpose_source)
    file(CONFIGURE OUTPUT "${dg_dir}/transpose.cuh"
      CONTENT "${transpose_source}\n} // namespace deep_gemm\n" @ONLY)
    set(dg_include "\"transpose.cuh\"")
  else()
    set(dg_include "<deep_gemm/${cpp_header}.cuh>")
  endif()
  math(EXPR last "${count}-1")
  string(REPLACE "::" "_" id "${name}")
  foreach(i RANGE 0 ${last})
    string(JSON args GET "${dg_rows}" "${name}" ${i})
    string(REGEX REPLACE "[ \n\t\r]" "" args "${args}")
    if(NOT args MATCHES "^\\[\"[a-zA-Z0-9_:]+\"(,\"[a-zA-Z0-9_:]+\")*\\]$")
      message(FATAL_ERROR "Invalid DeepGEMM template parameters for ${name}")
    endif()
    set(key "{\"header\":\"deep_gemm/${header}.cuh\",\"function\":\"${name}\",\"template_arguments\":${args}}")
    # Release 0.2.8 removed the identity epilogue argument.
    string(REPLACE ",\"epilogue::transform::EpilogueIdentity\"" "" cpp "${args}")
    string(REPLACE "[" "" cpp "${cpp}")
    string(REPLACE "]" "" cpp "${cpp}")
    string(REPLACE "\"" "" cpp "${cpp}")
    set(symbol "dg_${id}_${i}")
    string(APPEND dg_decls "const void* ${symbol}();\n")
    string(APPEND dg_lookup "  if (key == R\"key(${key})key\") return ${symbol}();\n")
    math(EXPR group "${i} / 6")
    string(APPEND functions_${group}
      "const void* ${symbol}() { return reinterpret_cast<const void*>(&${cpp_name}<${cpp}>); }\n")
  endforeach()
  foreach(index RANGE 0 ${group})
    set(src "${dg_dir}/${id}_${index}.cu")
    file(CONFIGURE OUTPUT "${src}" CONTENT
      "#include ${dg_include}\nusing namespace deep_gemm;\nnamespace qvac_grid::native_cuda {\n${functions_${index}}}\n" @ONLY)
    add_custom_command(OUTPUT "${src}.o"
      COMMAND "${QVAC_GRID_NVCC_EXECUTABLE}" -gencode=arch=compute_90a,code=sm_90a -O3
        --compiler-options=-O3 --ptxas-options=--register-usage-level=10 -std=c++20
        --compiler-options=-fPIC --compiler-options=-fconcepts
        --expt-relaxed-constexpr --expt-extended-lambda
        --diag-suppress=39,161,174,177,186,940
        --compiler-options=-Wno-deprecated-declarations,-Wno-abi
        "-I${QVAC_GRID_DEEP_GEMM_ROOT}/include"
        -MD -MF "${src}.d" -c "${src}" -o "${src}.o"
      DEPENDS "${src}" DEPFILE "${src}.d" VERBATIM)
    target_sources(qvac_grid_libtorch_runtime PRIVATE "${src}.o")
  endforeach()
  set(dg_decls "${dg_decls}" PARENT_SCOPE)
  set(dg_lookup "${dg_lookup}" PARENT_SCOPE)
endfunction()

grid_deep_gemm_family(transpose_fp32 impls/smxx_layout transpose_fp32 impls/smxx_layout)
grid_deep_gemm_family(sm90_fp8_gemm_1d2d_impl impls/sm90_fp8_gemm_1d2d
  sm90_fp8_gemm_1d2d_impl impls/sm90_fp8_gemm_1d2d)
grid_deep_gemm_family(sm90_tf32_hc_prenorm_gemm_impl impls/sm90_tf32_hc_prenorm_gemm
  sm90_tf32_hc_prenorm_gemm_impl impls/sm90_tf32_hc_prenorm_gemm)
grid_deep_gemm_family(sched::sm90_paged_mqa_logits_metadata scheduler/sm90_paged_mqa_logits
  sched::sm90_paged_mqa_logits_metadata scheduler/sm90_paged_mqa_logits)
foreach(kind IN ITEMS sm90_fp8_mqa_logits sm90_fp8_paged_mqa_logits)
  grid_deep_gemm_family(${kind} impls/${kind} legacy::${kind} legacy/impls/${kind})
endforeach()
file(CONFIGURE OUTPUT "${dg_dir}/registry.cpp" CONTENT
"#include <string_view>
namespace qvac_grid::native_cuda {
${dg_decls}
const void* deep_gemm_symbol(std::string_view key) {
${dg_lookup}
  return nullptr;
}
}
" @ONLY)
target_sources(qvac_grid_libtorch_runtime PRIVATE "${dg_dir}/registry.cpp")
