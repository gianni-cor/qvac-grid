#pragma once
#ifdef QVAC_GRID_NATIVE_PACKAGES
#define QVAC_GRID_ENTRY(name) qvac_grid_call_##name
#define QVAC_GRID_SYMBOL "qvac_grid_call_"
#define QVAC_GRID_CALL_ABI "native_cpp"
#else
#define QVAC_GRID_ENTRY(name) __tvm_ffi_##name
#define QVAC_GRID_SYMBOL "__tvm_ffi_"
#define QVAC_GRID_CALL_ABI "tvm_ffi_safe_call"
#endif
