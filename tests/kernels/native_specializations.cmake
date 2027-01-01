set(probe_specs "${PROJECT_SOURCE_DIR}/kernels/specs/sm90")
set(probe_output "${CMAKE_CURRENT_BINARY_DIR}/native-plan-probe")
file(GLOB_RECURSE probe_inputs CONFIGURE_DEPENDS "${probe_specs}/*.json")
add_custom_command(OUTPUT "${probe_output}/native_shapes.h"
  COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tools/aot/native_specializations.py"
          "${probe_specs}" "${probe_output}" "${CMAKE_CXX_COMPILER}"
  COMMAND "${CMAKE_COMMAND}" -E touch_nocreate "${probe_output}/native_shapes.h"
  DEPENDS "${PROJECT_SOURCE_DIR}/tools/aot/native_specializations.py" ${probe_inputs}
          "${PROJECT_SOURCE_DIR}/kernels/native/sm90/specializations.py"
          "${PROJECT_SOURCE_DIR}/tools/aot/native_codegen.py"
          "${PROJECT_SOURCE_DIR}/kernels/native/sm90/deep_gemm.cpp"
          "${PROJECT_SOURCE_DIR}/src/kernels/deep_gemm_sm90.cpp"
          "${PROJECT_SOURCE_DIR}/include/qvac_grid/kernels/deep_gemm_sm90.h"
          "${PROJECT_SOURCE_DIR}/include/qvac_grid/layers/hyperconnection/mhc_splits.h"
  VERBATIM)
add_executable(qvac_grid_native_plan_probe "${probe_output}/native_shapes.h"
  "${PROJECT_SOURCE_DIR}/tests/kernels/native_plan_probe.cpp"
  "${PROJECT_SOURCE_DIR}/src/layers/moe/native_humming_plan.cpp")
target_include_directories(qvac_grid_native_plan_probe PRIVATE "${probe_output}" "${PROJECT_SOURCE_DIR}/include")
add_test(NAME qvac_grid_native_specializations
  COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tests/kernels/native_specializations_test.py"
          $<TARGET_FILE:qvac_grid_native_plan_probe> "${CMAKE_CXX_COMPILER}")
set_tests_properties(qvac_grid_native_specializations PROPERTIES LABELS "cpu;kernels;ci_cpu" TIMEOUT 60)

add_executable(qvac_grid_native_package_probe "${PROJECT_SOURCE_DIR}/tests/kernels/native_package_probe.cpp")
if(QVAC_GRID_CPU_TESTS_ONLY)
  target_sources(qvac_grid_native_package_probe PRIVATE
    "${PROJECT_SOURCE_DIR}/src/model_loader/kernel_manifest.cpp"
    "${PROJECT_SOURCE_DIR}/src/model_loader/model_registry.cpp")
  target_link_libraries(qvac_grid_native_package_probe PRIVATE qvac_grid_hash)
  target_compile_definitions(qvac_grid_native_package_probe PRIVATE QVAC_GRID_KERNEL_UPSTREAM_COMMIT="legacy")
else()
  target_link_libraries(qvac_grid_native_package_probe PRIVATE qvac_grid_checkpoint)
endif()
add_test(NAME qvac_grid_native_package
  COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tests/kernels/native_package_test.py"
          $<TARGET_FILE:qvac_grid_native_package_probe>)
set_tests_properties(qvac_grid_native_package PROPERTIES LABELS "cpu;kernels;ci_cpu" TIMEOUT 60)

add_test(NAME qvac_grid_kernel_inventory
  COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tests/kernels/kernel_inventory_test.py")
set_tests_properties(qvac_grid_kernel_inventory PROPERTIES LABELS "cpu;kernels;ci_cpu" TIMEOUT 30)

if(NOT QVAC_GRID_CPU_TESTS_ONLY)
  add_executable(qvac_grid_native_entry "${PROJECT_SOURCE_DIR}/tests/kernels/native_entry.cpp")
  target_include_directories(qvac_grid_native_entry PRIVATE "${PROJECT_SOURCE_DIR}/include"
    ${TORCH_INCLUDE_DIRS} ${CUDAToolkit_INCLUDE_DIRS})
  add_test(NAME qvac_grid_native_entry COMMAND qvac_grid_native_entry)
  set_tests_properties(qvac_grid_native_entry PROPERTIES LABELS "cpu;kernels" TIMEOUT 30)
endif()

if(TARGET qvac_grid_server AND TARGET qvac_grid_rank_worker)
  add_test(NAME qvac_grid_native_linkage
    COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tests/kernels/native_linkage_test.py"
            "${QVAC_GRID_PACKAGE_OUTPUT_DIR}"
            "$<TARGET_FILE:qvac_grid_server>" "$<TARGET_FILE:qvac_grid_rank_worker>")
  set_tests_properties(qvac_grid_native_linkage PROPERTIES LABELS "cpu;kernels" TIMEOUT 90 SKIP_RETURN_CODE 77)
endif()

add_test(NAME qvac_grid_native_build_contract
  COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tests/kernels/native_build_contract.py"
          "${CMAKE_COMMAND}")
set_tests_properties(qvac_grid_native_build_contract PROPERTIES LABELS "cpu;ci_fast;build" TIMEOUT 60)
