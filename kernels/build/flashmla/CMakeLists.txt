# Builds the SM90 FlashMLA library DeepSeek V4 is served with: sgl-flash-mla's
# `_C_legacy` extension, i.e. every source of csrc_legacy/ registering the
# `flash_mla_legacy` operators through PyTorch's stable ABI, against the
# CUTLASS commit that release pins. Both are downloaded by
# cmake/QvacGridDependencies.cmake. One architecture per package, as the
# release's LEGACY_CUDA_ARCHS lists them: sm_90a, where the SM100 kernels the
# API dispatches to compile to empty device code as they do in the release's
# sm_90a fatbin, or sm_103a for B300, where the DeepSeek V4/V4.1 path calls the
# same legacy operators (unless the KV layout is token-interleaved V4.1). The
# release requires nvcc 13.1+ for its SM100 kernels.
cmake_minimum_required(VERSION 3.22 FATAL_ERROR)

project(qvac_grid_flashmla_aot LANGUAGES CXX CUDA)

set(QVAC_GRID_CUDA_ARCH "90a" CACHE STRING "Target SM architecture suffix")
set(QVAC_GRID_AOT_OUTPUT_DIR "${CMAKE_BINARY_DIR}/out" CACHE PATH "Directory receiving the built library")
if(NOT QVAC_GRID_CUDA_ARCH MATCHES "^(90a|103a)$")
  message(FATAL_ERROR "the FlashMLA library is packaged for SM90a and SM103a, not ${QVAC_GRID_CUDA_ARCH}")
endif()
if(QVAC_GRID_CUDA_ARCH STREQUAL "103a" AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.1)
  message(FATAL_ERROR "FlashMLA's SM100 kernels need nvcc 13.1 or newer (cvt .scaled::n2::ue8m0); found ${CMAKE_CUDA_COMPILER_VERSION}")
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/../../../cmake/QvacGridDependencies.cmake")
qvac_grid_fetch_flashmla(F FLASHMLA_CUTLASS_ROOT)
set(L "${F}/csrc_legacy")

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Older CMake lacks CUDA 13's CUDA20 dialect row; the target passes
# -std=c++20 to nvcc through the CUDA17 option below.
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CUDA_ARCHITECTURES OFF)
string(REGEX REPLACE "^([0-9]+)([0-9])a$" "\\1.\\2a" TORCH_CUDA_ARCH_LIST "${QVAC_GRID_CUDA_ARCH}")

find_package(Torch REQUIRED)
find_package(CUDAToolkit REQUIRED)
string(REGEX REPLACE "-gencode[= ]arch=[^ ]+ *" "" CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}")
unset(CMAKE_CUDA_STANDARD)
unset(CMAKE_CUDA_STANDARD_REQUIRED)
set(CMAKE_CUDA17_STANDARD_COMPILE_OPTION "-std=c++20")
set(CMAKE_CUDA17_EXTENSION_COMPILE_OPTION "-std=c++20")

# The release's legacy API sources, then every .cu under csrc_legacy/ except
# the ones it does not build (the SM100 dense prefill).
set(FLASHMLA_SOURCES
  "${L}/ops.cpp"
  "${L}/sched_meta.cpp"
  "${L}/api/sparse_prefill.cpp"
  "${L}/api/sparse_decode.cpp"
  "${L}/api/dense_decode.cpp"
  "${L}/api/fused_norm_rope_attn_rope_cast_fwd.cpp"
  "${L}/extension/sm90/dense_fp8/dense_fp8_python_api.cpp")
file(GLOB_RECURSE FLASHMLA_KERNEL_SOURCES LIST_DIRECTORIES false "${L}/*.cu")
list(FILTER FLASHMLA_KERNEL_SOURCES EXCLUDE REGEX "/csrc_legacy/kernels/sm100/prefill/dense/")
list(SORT FLASHMLA_KERNEL_SOURCES)
list(APPEND FLASHMLA_SOURCES ${FLASHMLA_KERNEL_SOURCES})
foreach(source IN LISTS FLASHMLA_SOURCES)
  if(NOT EXISTS "${source}")
    message(FATAL_ERROR "FlashMLA source missing from the pinned archives: ${source}")
  endif()
endforeach()

# A group of independent windows needs one grid partition per window,
# while the maximum number of splits for a single query is unchanged.
# Adapt only the host launcher. Keep the fetched sources and CUDA kernels
# intact, and expose the extra capability through a separate operator.
if(QVAC_GRID_CUDA_ARCH STREQUAL "90a")
  set(original "${L}/api/sparse_decode.cpp")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${original}")
  file(SHA256 "${original}" api_sha)
  if(NOT api_sha STREQUAL "601bc3b41e11198d973c7973b771c5286bcc145ea268614c3bc57a48e01b82de")
    message(FATAL_ERROR "FlashMLA sparse decode API changed, check the window schedule layout")
  endif()
  file(READ "${original}" api)
  string(REPLACE "KU_CHECK_SHAPE(tile_scheduler_metadata, impl_meta.num_sm_parts, sizeof(DecodingSchedMeta)/4);" [=[
        int groups = 1;
        if (tile_scheduler_metadata->dim() == 3) {
            groups = tile_scheduler_metadata->size(0);
            STD_TORCH_CHECK(groups > 0 && b % groups == 0 && groups <= 65535 / impl_meta.num_sm_parts,
                            "Invalid FlashMLA schedule group count");
            KU_CHECK_SHAPE(tile_scheduler_metadata, groups, impl_meta.num_sm_parts, sizeof(DecodingSchedMeta)/4);
        } else {
            KU_CHECK_SHAPE(tile_scheduler_metadata, impl_meta.num_sm_parts, sizeof(DecodingSchedMeta)/4);
        }]=] api "${api}")
  string(REPLACE "params.num_sm_parts = impl_meta.num_sm_parts;"
    "params.num_sm_parts = impl_meta.num_sm_parts * groups;" api "${api}")
  string(REPLACE "            params.num_sm_parts,"
    "            impl_meta.num_sm_parts," api "${api}")
  string(APPEND api [=[
STABLE_TORCH_LIBRARY(qvac_grid_flashmla, m) {
    m.def("window_decode(Tensor q, Tensor kv, Tensor indices, Tensor? topk_length, "
          "Tensor? attn_sink, Tensor(a!)? tile_scheduler_metadata, Tensor(b!)? num_splits, "
          "Tensor? extra_kv, Tensor? extra_indices, Tensor? extra_topk_length, int d_v, "
          "float sm_scale, str? kv_format=None, int heads_per_group=0) "
          "-> (Tensor, Tensor, Tensor(a)?, Tensor(b)?)");
}
STABLE_TORCH_LIBRARY_IMPL(qvac_grid_flashmla, CUDA, m) {
    m.impl("window_decode", TORCH_BOX(&sparse_attn_decode_interface));
}
]=])
  set(adapter "${CMAKE_CURRENT_BINARY_DIR}/window_decode.cpp")
  file(CONFIGURE OUTPUT "${adapter}" CONTENT "// Modified by QVAC Grid for grouped window schedules.\n${api}" @ONLY)
  file(SHA256 "${adapter}" adapter_sha)
  set_source_files_properties("${adapter}" PROPERTIES INCLUDE_DIRECTORIES "${L}/api"
    COMPILE_OPTIONS "-ffile-prefix-map=${CMAKE_CURRENT_BINARY_DIR}=flashmla/grid")
  list(REMOVE_ITEM FLASHMLA_SOURCES "${original}")
  list(APPEND FLASHMLA_SOURCES "${adapter}")
endif()

set(QVAC_GRID_PREFIX_MAP
  "-ffile-prefix-map=${F}=flashmla"
  "-ffile-prefix-map=${FLASHMLA_CUTLASS_ROOT}=cutlass")
# The release's `_C_legacy` flags (stable ABI flags, then the nvcc list).
set(FLASHMLA_STABLE_ABI_FLAGS -DTORCH_TARGET_VERSION=0x020a000000000000 -DUSE_CUDA)
set(FLASHMLA_CUDA_FLAGS
  ${FLASHMLA_STABLE_ABI_FLAGS}
  -O3 -Wno-deprecated-declarations
  -U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__
  -U__CUDA_NO_HALF2_OPERATORS__ -U__CUDA_NO_BFLOAT16_CONVERSIONS__
  --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math
  --compress-mode=size --diag-suppress=445 -DNDEBUG -DFLASH_MLA_IS_BUILD_ON_CUDA
  -Xcompiler=-fvisibility=hidden
  -gencode=arch=compute_${QVAC_GRID_CUDA_ARCH},code=sm_${QVAC_GRID_CUDA_ARCH})
set(FLASHMLA_CXX_FLAGS
  ${FLASHMLA_STABLE_ABI_FLAGS}
  -O3 -DNDEBUG -Wno-deprecated-declarations
  -DFLASH_MLA_IS_BUILD_ON_CUDA -DKERUTILS_IS_BUILD_ON_CUDA
  -fvisibility=hidden -fvisibility-inlines-hidden)

add_library(qvac_grid_flashmla_aot SHARED ${FLASHMLA_SOURCES})
qvac_grid_check_nvcc_random_seed("${CMAKE_CUDA_COMPILER}")
qvac_grid_seed_sources(SOURCES ${FLASHMLA_SOURCES}
  PREFIXES "${F}=flashmla" "${CMAKE_CURRENT_BINARY_DIR}=flashmla/grid")
set_target_properties(qvac_grid_flashmla_aot PROPERTIES
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON)
set(QVAC_GRID_CUDA_PREFIX_MAP)
foreach(map IN LISTS QVAC_GRID_PREFIX_MAP)
  list(APPEND QVAC_GRID_CUDA_PREFIX_MAP "-Xcompiler=${map}")
endforeach()
target_compile_options(qvac_grid_flashmla_aot PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${FLASHMLA_CXX_FLAGS} ${QVAC_GRID_PREFIX_MAP}>
  $<$<COMPILE_LANGUAGE:CUDA>:${FLASHMLA_CUDA_FLAGS} ${QVAC_GRID_CUDA_PREFIX_MAP}>)
target_include_directories(qvac_grid_flashmla_aot PRIVATE
  ${TORCH_INCLUDE_DIRS}
  "${L}"
  "${F}/csrc/3rdparty/kerutils/include"
  "${FLASHMLA_CUTLASS_ROOT}/include"
  "${FLASHMLA_CUTLASS_ROOT}/tools/util/include"
  "${CUDAToolkit_INCLUDE_DIRS}"
  "${CUDAToolkit_INCLUDE_DIRS}/cccl")
separate_arguments(TORCH_CXX_FLAGS_LIST NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(qvac_grid_flashmla_aot PRIVATE ${TORCH_CXX_FLAGS_LIST})

# Link only the LibTorch runtime and CUDA libraries these kernels use; in
# particular, do not inherit TorchConfig's NVRTC dependency set.
get_filename_component(QVAC_GRID_TORCH_LIB_DIR "${TORCH_LIBRARY}" DIRECTORY)
foreach(QVAC_GRID_TORCH_LIBRARY torch c10 torch_cpu torch_cuda c10_cuda)
  find_library(QVAC_GRID_${QVAC_GRID_TORCH_LIBRARY}_LIBRARY
    NAMES ${QVAC_GRID_TORCH_LIBRARY}
    HINTS "${QVAC_GRID_TORCH_LIB_DIR}" NO_DEFAULT_PATH REQUIRED)
endforeach()
# Drop the local symbol table (process-id based nvcc file names); exports stay
# in the dynamic symbol table.
target_link_options(qvac_grid_flashmla_aot PRIVATE "LINKER:--strip-all")
target_link_libraries(qvac_grid_flashmla_aot PRIVATE
  "${QVAC_GRID_torch_LIBRARY}"
  "${QVAC_GRID_c10_LIBRARY}"
  "${QVAC_GRID_torch_cpu_LIBRARY}"
  "${QVAC_GRID_torch_cuda_LIBRARY}"
  "${QVAC_GRID_c10_cuda_LIBRARY}"
  CUDA::cuda_driver
  CUDA::cudart)
string(REGEX REPLACE "a$" "" QVAC_GRID_FLASHMLA_SM "${QVAC_GRID_CUDA_ARCH}")
set_target_properties(qvac_grid_flashmla_aot PROPERTIES
  OUTPUT_NAME "qvac_grid_flashmla_sm${QVAC_GRID_FLASHMLA_SM}_aot"
  LIBRARY_OUTPUT_DIRECTORY "${QVAC_GRID_AOT_OUTPUT_DIR}"
  SKIP_BUILD_RPATH ON)

# Provenance sidecar consumed by tools/aot/refresh_package.py.
qvac_grid_tree_digest(sources_sha256 "${F}" "${L}" "${F}/csrc/3rdparty/kerutils")
if(adapter_sha)
  string(SHA256 sources_sha256 "${sources_sha256}:${adapter_sha}")
endif()
list(JOIN FLASHMLA_CUDA_FLAGS " " flags_text)
if(QVAC_GRID_NVCC_RANDOM_SEED)
  string(APPEND flags_text " --frandom-seed=<source path>")
endif()
file(GENERATE
  OUTPUT "${QVAC_GRID_AOT_OUTPUT_DIR}/$<TARGET_FILE_NAME:qvac_grid_flashmla_aot>.provenance.json"
  CONTENT "{
  \"producer\": \"kernels/build/flashmla/CMakeLists.txt\",
  \"component\": \"sgl-flash-mla ${QVAC_GRID_DEP_FLASHMLA_VERSION} _C_legacy (sm${QVAC_GRID_CUDA_ARCH})\",
  \"cuda_compiler\": \"${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION}\",
  \"cxx_compiler\": \"${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}\",
  \"dependencies\": {
    \"libtorch\": \"${Torch_VERSION}\",
    \"cuda_toolkit\": \"${CUDAToolkit_VERSION}\",
    \"flashmla\": \"${QVAC_GRID_DEP_FLASHMLA_COMMIT}\",
    \"cutlass\": \"${QVAC_GRID_DEP_FLASHMLA_CUTLASS_COMMIT}\"
  },
  \"cuda_flags\": \"-std=c++20 ${flags_text}\",
  \"legacy_files\": [\"libqvac_grid_flashmla_sm${QVAC_GRID_FLASHMLA_SM}_aot.so\"],
  \"sources_sha256\": \"${sources_sha256}\"
}
")
