add_executable(qvac_grid_native_plan_probe
  "${PROJECT_SOURCE_DIR}/tests/kernels/native_plan_probe.cpp"
  "${PROJECT_SOURCE_DIR}/src/layers/moe/native_humming_plan.cpp")
target_include_directories(qvac_grid_native_plan_probe PRIVATE "${PROJECT_SOURCE_DIR}/include")
add_test(NAME qvac_grid_native_specializations
  COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tests/kernels/native_specializations_test.py"
          $<TARGET_FILE:qvac_grid_native_plan_probe>)
set_tests_properties(qvac_grid_native_specializations PROPERTIES LABELS "cpu;kernels;ci_cpu" TIMEOUT 60)
