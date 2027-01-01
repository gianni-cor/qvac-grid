# Assemble the native kernel packages of the selected target.
file(GLOB QVAC_GRID_PACKAGE_TEMPLATES CONFIGURE_DEPENDS
  "${QVAC_GRID_PACKAGE_TEMPLATE_DIR}/*/manifest.json")
if(NOT QVAC_GRID_PACKAGE_TEMPLATES)
  message(FATAL_ERROR "No native package templates in ${QVAC_GRID_PACKAGE_TEMPLATE_DIR}")
endif()
add_custom_target(qvac_grid_packages ALL
  COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tools/aot/build_package.py"
    --template "${QVAC_GRID_PACKAGE_TEMPLATE_DIR}"
    --built "${QVAC_GRID_AOT_OUTPUT_DIR}"
    --output "${QVAC_GRID_PACKAGE_OUTPUT_DIR}"
    --native-specs "${native_specs}"
  COMMENT "Building native kernel packages into ${QVAC_GRID_PACKAGE_OUTPUT_DIR}"
  VERBATIM)
add_dependencies(qvac_grid_packages artifacts)
