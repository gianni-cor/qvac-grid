# Native C++ kernel modules.
# Build one CUDA wrapper per module and record its ABI, entry points and
# verified inputs alongside the shared library in QVAC_GRID_AOT_OUTPUT_DIR.

include("${CMAKE_CURRENT_LIST_DIR}/QvacGridKernelFlags.cmake")
set(QVAC_GRID_MODULE_SPEC "${QVAC_GRID_KERNEL_SPECS_DIR}/kernel_modules.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${QVAC_GRID_MODULE_SPEC}")
file(READ "${QVAC_GRID_MODULE_SPEC}" QVAC_GRID_MODULE_SPEC_TEXT)

set(source_base "${native_bindings}")
set(export_macro QVAC_GRID_EXPORT)
set(entry_prefix qvac_grid_call_)
set(wrapper_header "#include <qvac_grid/kernels/native/cuda.h>")
foreach(header IN LISTS native_binding_headers)
  file(SHA256 "${header}" digest)
  string(APPEND module_include_digest "${digest}")
endforeach()
set(source_label "native-sources")

# Digest of the kernel tree the modules compile from; recorded in provenance.
file(GLOB_RECURSE QVAC_GRID_JIT_TREE_FILES
  "${QVAC_GRID_JIT_KERNEL_ROOT}/include/*" "${QVAC_GRID_JIT_KERNEL_ROOT}/csrc/*")
list(SORT QVAC_GRID_JIT_TREE_FILES)
set(QVAC_GRID_JIT_TREE_LISTING "")
foreach(file IN LISTS QVAC_GRID_JIT_TREE_FILES)
  file(SHA256 "${file}" digest)
  file(RELATIVE_PATH rel "${source_base}" "${file}")
  string(APPEND QVAC_GRID_JIT_TREE_LISTING "${rel}:${digest}\n")
endforeach()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${QVAC_GRID_JIT_TREE_FILES})

# SGL_CUDA_ARCH is the architecture macro used by the pinned headers.
set(QVAC_GRID_MODULE_CUDA_FLAGS
  -gencode=arch=compute_${QVAC_GRID_JIT_CUDA_ARCH},code=sm_${QVAC_GRID_JIT_CUDA_ARCH}
  -DSGL_CUDA_ARCH=${QVAC_GRID_CUDA_ARCH_NUMBER}
  -std=c++20 -O3 --expt-relaxed-constexpr
  -Xcompiler=-fPIC
  "-Xcompiler=-ffile-prefix-map=${source_base}=${source_label}"
  "-Xcompiler=-ffile-prefix-map=${CMAKE_CURRENT_BINARY_DIR}=build")
qvac_grid_check_nvcc_random_seed("${QVAC_GRID_NVCC_EXECUTABLE}")
execute_process(COMMAND "${QVAC_GRID_NVCC_EXECUTABLE}" --version
  OUTPUT_VARIABLE QVAC_GRID_NVCC_VERSION_TEXT OUTPUT_STRIP_TRAILING_WHITESPACE)
string(REGEX MATCH "release [0-9.]+, V[0-9.]+" QVAC_GRID_NVCC_VERSION "${QVAC_GRID_NVCC_VERSION_TEXT}")

set(QVAC_GRID_KERNEL_MODULE_TARGETS)
string(JSON QVAC_GRID_MODULE_COUNT LENGTH "${QVAC_GRID_MODULE_SPEC_TEXT}" modules)
math(EXPR QVAC_GRID_MODULE_LAST "${QVAC_GRID_MODULE_COUNT} - 1")
foreach(index RANGE ${QVAC_GRID_MODULE_LAST})
  string(JSON module GET "${QVAC_GRID_MODULE_SPEC_TEXT}" modules ${index})
  string(JSON id GET "${module}" id)
  string(JSON output GET "${module}" output)

  # Only modules shipped for this architecture's packages.
  string(JSON targets GET "${module}" targets)
  string(FIND "${targets}" "\"${QVAC_GRID_ARTIFACT_TARGET}\"" wanted)
  if(wanted EQUAL -1)
    continue()
  endif()

  set(includes "")
  set(depends "")
  # "source_root" (default "jit/csrc") is the directory under
  # the verified source root holding cuda_files, for example "kda_kernels/csrc"
  # for the Kernel Design Agents kernels. "qvac_grid:<dir>" names a directory
  # of this repository instead, for the few first-party kernels
  # (kernels/csrc/qvac_grid); they still build against the JIT headers and may
  # include the jit/csrc sources.
  string(JSON source_root ERROR_VARIABLE no_root GET "${module}" source_root)
  if(no_root)
    set(source_root "jit/csrc")
  endif()
  set(pinned_source_include)
  if(source_root MATCHES "^qvac_grid:(.+)$")
    set(source_dir "${native_bindings}/${CMAKE_MATCH_1}")
    set(listing_prefix "${CMAKE_MATCH_1}")
    # A first-party kernel may include the pinned kernel it derives from, to
    # reuse its device helpers; the tree digest below covers those sources.
    set(pinned_source_include "-I${QVAC_GRID_JIT_KERNEL_ROOT}/csrc")
  else()
    set(source_dir "${source_base}/${source_root}")
    set(listing_prefix "${source_root}")
  endif()
  set(source_listing "")
  string(JSON nfiles LENGTH "${module}" cuda_files)
  math(EXPR last "${nfiles} - 1")
  foreach(i RANGE ${last})
    string(JSON file GET "${module}" cuda_files ${i})
    set(path "${source_dir}/${file}")
    if(NOT EXISTS "${path}")
      message(FATAL_ERROR "${id}: no ${listing_prefix}/${file}")
    endif()
    # Relative to -I <source_root>, so the wrapper text (and the
    # recorded digest) does not depend on the checkout location.
    string(APPEND includes "#include \"${file}\"\n")
    list(APPEND depends "${path}")
    if(NOT source_root STREQUAL "jit/csrc")
      file(SHA256 "${path}" digest)
      string(APPEND source_listing "${listing_prefix}/${file}:${digest}\n")
    endif()
  endforeach()
  # "include_dependencies" are appended in sorted order: "cutlass" is
  # FlashInfer's CUTLASS copy and DeepGEMM's headers, in that order;
  # "flashinfer" is the installed FlashInfer's include, csrc, CUTLASS and
  # spdlog header trees.
  set(dependency_includes)
  string(JSON ndeps ERROR_VARIABLE no_deps LENGTH "${module}" include_dependencies)
  if(NOT no_deps AND ndeps GREATER 0)
    math(EXPR last "${ndeps} - 1")
    set(dependencies)
    foreach(i RANGE ${last})
      string(JSON dependency GET "${module}" include_dependencies ${i})
      list(APPEND dependencies "${dependency}")
    endforeach()
    list(REMOVE_DUPLICATES dependencies)
    list(SORT dependencies)
    foreach(dependency IN LISTS dependencies)
      if(NOT dependency STREQUAL "cutlass" AND NOT dependency STREQUAL "flashinfer")
        message(FATAL_ERROR "${id}: unknown include dependency ${dependency}")
      endif()
      if(NOT QVAC_GRID_FLASHINFER_ROOT)
        message(FATAL_ERROR "${id} needs FlashInfer's headers (${dependency}): set QVAC_GRID_FLASHINFER_ROOT")
      endif()
      if(dependency STREQUAL "cutlass")
        list(APPEND dependency_includes
          "-I${QVAC_GRID_FLASHINFER_ROOT}/data/cutlass/include"
          "-I${QVAC_GRID_FLASHINFER_ROOT}/data/cutlass/tools/util/include")
        if(QVAC_GRID_DEEP_GEMM_ROOT)
          list(APPEND dependency_includes "-I${QVAC_GRID_DEEP_GEMM_ROOT}/include")
        endif()
      else()
        foreach(dir include csrc cutlass/include cutlass/tools/util/include spdlog/include)
          if(NOT IS_DIRECTORY "${QVAC_GRID_FLASHINFER_ROOT}/data/${dir}")
            message(FATAL_ERROR "${id}: FlashInfer header path ${QVAC_GRID_FLASHINFER_ROOT}/data/${dir} not found")
          endif()
          list(APPEND dependency_includes "-I${QVAC_GRID_FLASHINFER_ROOT}/data/${dir}")
        endforeach()
      endif()
    endforeach()
  endif()

  set(module_includes)
  set(module_include_listing "")
  string(JSON ndirs ERROR_VARIABLE no_dirs LENGTH "${module}" include_dirs)
  if(NOT no_dirs AND ndirs GREATER 0)
    math(EXPR last "${ndirs} - 1")
    foreach(i RANGE ${last})
      string(JSON dir GET "${module}" include_dirs ${i})
      if(NOT IS_DIRECTORY "${source_dir}/${dir}")
        message(FATAL_ERROR "${id}: no include directory ${listing_prefix}/${dir}")
      endif()
      list(APPEND module_includes "-I${source_dir}/${dir}")
      string(APPEND module_include_listing "include:${listing_prefix}/${dir}\n")
    endforeach()
  endif()

  set(exports "")
  set(symbols "")
  string(JSON nwrap LENGTH "${module}" wrappers)
  if(nwrap GREATER 0)
    math(EXPR last "${nwrap} - 1")
    foreach(i RANGE ${last})
      string(JSON export_name GET "${module}" wrappers ${i} 0)
      string(JSON kernel_name GET "${module}" wrappers ${i} 1)
      string(APPEND exports "${export_macro}(${export_name}, (${kernel_name}));\n")
      list(APPEND symbols "\"${entry_prefix}${export_name}\"")
    endforeach()
  endif()
  # "source_exports": sources that export their own functions, as
  # load_jit(header_only=False) compiles them (no generated wrapper).
  string(JSON nself ERROR_VARIABLE no_self LENGTH "${module}" source_exports)
  if(NOT no_self AND nself GREATER 0)
    math(EXPR last "${nself} - 1")
    foreach(i RANGE ${last})
      string(JSON export_name GET "${module}" source_exports ${i})
      list(APPEND symbols "\"${entry_prefix}${export_name}\"")
    endforeach()
  endif()
  if(NOT symbols)
    message(FATAL_ERROR "${id}: no wrappers or source_exports")
  endif()

  qvac_grid_kernel_flags("${module}" "${QVAC_GRID_ARTIFACT_TARGET}" extra_flags)
  include("${native_dir}/kernel_module.cmake" OPTIONAL)
  string(JSON legacy GET "${module}" legacy_files)

  set(wrapper "${CMAKE_CURRENT_BINARY_DIR}/aot-build/modules/${id}/cuda.cu")
  file(CONFIGURE OUTPUT "${wrapper}" CONTENT
"${wrapper_header}
${includes}namespace sglang {
${exports}}  // namespace sglang
" @ONLY)

  set(file_name "${output}_${QVAC_GRID_ARCH_TAG}.so")
  set(library "${QVAC_GRID_AOT_OUTPUT_DIR}/${file_name}")
  set(seed_flag)
  if(QVAC_GRID_NVCC_RANDOM_SEED)
    set(seed_flag "--frandom-seed=${file_name}")
  endif()
  add_custom_command(
    OUTPUT "${library}"
    COMMAND "${QVAC_GRID_NVCC_EXECUTABLE}" -shared
      ${QVAC_GRID_MODULE_CUDA_FLAGS} ${extra_flags} ${seed_flag}
      ${kernel_includes}
      -I"${QVAC_GRID_JIT_KERNEL_ROOT}/include"
      -I"${source_dir}"
      ${pinned_source_include}
      ${module_includes}
      ${dependency_includes}
      "${wrapper}"
      "${QVAC_GRID_CUDART_LIBRARY}"
      -Xlinker --strip-all
      -o "${library}"
    DEPENDS "${wrapper}" ${native_binding_headers} ${depends} ${QVAC_GRID_JIT_TREE_FILES} "${QVAC_GRID_MODULE_SPEC}"
    COMMENT "kernel module ${file_name}"
    VERBATIM)
  add_custom_target(qvac_grid_aot_${id} DEPENDS "${library}")
  list(APPEND QVAC_GRID_KERNEL_MODULE_TARGETS qvac_grid_aot_${id})
  set(QVAC_GRID_KERNEL_MODULE_${id} "${library}")

  file(READ "${wrapper}" wrapper_text)
  string(SHA256 sources_sha256 "${QVAC_GRID_JIT_TREE_LISTING}${source_listing}${module_include_listing}${module_include_digest}${wrapper_text}")
  list(JOIN symbols ", " symbols_json)
  set(flags_all ${QVAC_GRID_MODULE_CUDA_FLAGS} ${extra_flags})
  list(FILTER flags_all EXCLUDE REGEX "file-prefix-map")
  list(APPEND flags_all ${seed_flag})
  list(JOIN flags_all " " flags_text)
  file(WRITE "${library}.provenance.json" "{
  \"producer\": \"cmake/QvacGridKernelModules.cmake\",
  \"component\": \"kernel module ${id} (${QVAC_GRID_ARCH_TAG})\",
  \"cuda_compiler\": \"NVIDIA ${QVAC_GRID_NVCC_VERSION}\",
  \"cxx_compiler\": \"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\",
  \"dependencies\": {\"${QVAC_GRID_KERNEL_ID_KEY}\": \"${QVAC_GRID_KERNEL_ID}\"},
  \"cuda_flags\": \"${flags_text}\",
  \"symbols\": [${symbols_json}],
  \"legacy_files\": ${legacy},
  \"sources_sha256\": \"${sources_sha256}\"
}
")
endforeach()

add_custom_target(qvac_grid_kernel_modules DEPENDS ${QVAC_GRID_KERNEL_MODULE_TARGETS})
