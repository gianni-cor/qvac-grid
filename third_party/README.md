# Native kernel sources

[The native directory](native/) contains selected C++ and CUDA files derived
from [SGLang](https://github.com/sgl-project/sglang), its [Apache-2.0
license](native/LICENSE) and [third-party notices](native/aot/THIRDPARTYNOTICES.txt).
It includes modifications to operator registration, kernel selection and
bindings. [common_ops.txt](native/common_ops.txt) lists the translation
units. The build reads these files directly, without downloading or installing
SGLang. No SGLang Python modules are shipped.

CMake verifies the [inventory](native/sources.json) against
[the pinned hash](../kernels/native/sources.sha256) and checks each file.
The [binding generator](../tools/aot/native_bindings.py) adapts the source
annotations to the native Grid entry points in the build directory.

## Refreshing the source subset

Only maintainers refreshing the vendored code need a local checkout of the
revision recorded in `cmake/QvacGridDependencies.cmake`. From the Grid root,
choose an unused output path and run

```bash
python3 tools/aot/vendor_sglang.py /path/to/pinned-checkout --output build-review/native
diff -ru third_party/native build-review/native
sha256sum build-review/native/sources.json
```

Review the changes, licenses and notices before replacing the native tree
and updating the pinned inventory digest. Check collective dispatch records
against the new source and run the [native package tests](../docs/BUILD.md).
