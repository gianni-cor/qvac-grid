#pragma once

// Names are string literals so schema lookup and comparisons require no
// allocation. Each build uses one registration ABI throughout the process.
#ifdef QVAC_GRID_NATIVE_PACKAGES
#define QVAC_GRID_COMMON_NAMESPACE "qvac_grid"
#define QVAC_GRID_FA3_NAMESPACE "qvac_grid_fa3"
#else
#define QVAC_GRID_COMMON_NAMESPACE "sgl_kernel"
#define QVAC_GRID_FA3_NAMESPACE "sgl_fa3"
#endif
#define QVAC_GRID_COMMON_OP(name) QVAC_GRID_COMMON_NAMESPACE "::" name
#define QVAC_GRID_FA3_OP(name) QVAC_GRID_FA3_NAMESPACE "::" name
