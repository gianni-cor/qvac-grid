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
