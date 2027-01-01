# Kernel specifications

The build reads [kernel_modules.json](kernel_modules.json) for CUDA module
specializations, [c10_libraries.json](c10_libraries.json) for library schemas,
and [ngram_corpus_sources.json](ngram_corpus_sources.json) for CPU source hashes.
The [package templates](../packages/sm90/) select which operators each model
uses. The importer translates recorded upstream names and signatures into
Grid's native ABI. Python DSL specs and non-SM90 target profiles are reference
data for comparison and porting. They do not enable extra serving targets.

### Kernel modules

CMake generates C++ entry points for the modules and compiles them with
nvcc. Sources come from [the licensed native tree](../../third_party/native/)
or [Grid kernels](../csrc/qvac_grid/). An entry names its translation units,
includes, flags, instantiations and exported functions. A target-specific
flag map must cover the selected target. A build receipt records the input
hashes, compiler, dependencies and symbols. Use the
[package guide](../BUILD.md) to check a build.

<a id="experimental-native-cuda"></a>

## Native CUDA

The package target selects a directory such as [sm90](sm90/native.json).
Its `native.json` lists the target backend, model profile filenames, device
entries, normalization thread boundaries, default vectorized mHC post
threshold and narrow Marlin limits.

| Profile | Native operators and tuning |
|---|---|
| [DeepSeek](sm90/models/deepseek.json) | Striped RMSNorm, tensor-core projections, mHC, Engram gate, indexer, paged KV and Humming routing |
| [GLM](sm90/models/glm.json) | Column projections, ordered BF16 projections, four-way residual mixing, mHC, pooled attention, KDA and Humming routing |
| [Qwen](sm90/models/qwen.json) | GDN prefill and shifted RMSNorm width ranges |

To add a model using existing operators, create `models/<model>.json` and
list its filename in `profiles`. Set `architectures` to a nonempty array
of architecture names from the model registry. Each name belongs to one
profile. The rank worker selects that profile before starting the scheduler.
Profiles may use the same shapes with different settings, even when compiled
into the same binary. A worker rejects architectures omitted from the build.

### Device tuning

Add an entry to `devices` in `native.json` with the CUDA `device_prefix`,
the SM count in `sms` and an optional `overrides` list. Each path has the
form `devices/<device>/<model>.json` and matches a model by filename.
The H100 entries for [GLM](sm90/devices/h100/glm.json) and
[DeepSeek](sm90/devices/h100/deepseek.json) reference their own Humming plans.
A new device needs its own qualified plans to use Humming.

To tune a selector, copy its identifying fields from the model profile
and add just the settings that differ. For example, an override of the KDA
graph capacity for a model whose profile omits the optional head count
would have this form (illustrative value only).

```json
{"kda": {"head_dim": 128, "graph_max_seqs": 96}}
```

The generator validates each merged row and compiles any additional KDA
chunk sizes. At runtime, the most specific shape matches first. A matching
device policy overrides that shape's model defaults. Other devices keep
those defaults. Builds without shape overrides generate no extra device
lookups. If no shape matches, the operator can use its existing general
implementation only within its supported domain. Unsupported layouts
are rejected. Each override must reference a selector in its own model
profile. Define each override once per device, model and shape. Overlapping
prefixes at equal SM counts are rejected for shape tuning and for otherwise
identical Humming selectors within one model.

The selector families below accept device settings, as does `ordered_mla`
(keyed by `heads`, `latent_dim`, `width`). `kv_page` defines a template layout
and has no device settings. Keep layout declarations and DeepGEMM recipes
in `models/`. Both the model file and device override may contain a
`thresholds` object with any subset of `norm_thread_boundaries`,
`mhc_vector_min_rows`, `marlin_min_k`, `marlin_max_n_exclusive` and
`marlin_min_slices`. The remaining values come from the model or target
defaults. Changes to reduction order require numerical validation.

### Selecting variants

The following families accept an object or an array of objects. Entries
can also live in separate profiles. Exact matches take precedence over an
entry that omits an optional key. Duplicate selectors within a profile,
unknown fields and invalid template settings fail configuration.

| Family | Required selector | Optional selector | SM90 implementation |
|---|---|---|---|
| `kda` | `head_dim` | `heads` per rank | Recurrence and replay for widths 64, 128 and 256. Packed and chunked paths require both key and value width 128. |
| `gdn` | `head_dim` | `key_heads` per rank | Width 128, grouped value heads, with `min_value_heads` and `max_prefill_chunk` for prefill. |
| `indexer` | `heads`, `head_dim` | | Width 128 and 16 to 128 heads in steps of 16. The 32-head wide score kernels start at `tensor_min_columns`. |
| `kv_page` | `head_dim`, `rotary_dim`, `scale_group` | | The FP8 prefix must contain whole scale groups and end on a BF16 boundary. |
| `pool` | | `pool_size` | Width 128, 64 tokens per page. The ordered selector supports 512 pools and at most 2²⁰ score columns. |
| `ordered_bf16` | `input_width`, `output_width` | | Under the no-split-K cuBLASLt policy, pad BF16 matrices with `min_input_rows <= rows < min_rows` up to `min_rows`. Router and index projections exclude single vectors. The qualified MLA output projection includes them. |
| `vector_reduce` | `top_k` | | Boolean `packed` and `indexed` select the aligned vector kernel for each layout. |
| `rms_striped` | `width` | | `threads` is 32 or 64. Each thread handles whole eight-element vectors. |
| `mix4_striped` | `width` | | `splits`, `prefetch_splits`, `prefetch_rows` and `steps` select the residual mixing kernels. Staged data and split tiles must fit shared memory. |
| `shifted_rms` | `min_exclusive` | | `max_width` sets the inclusive upper bound. |
| `hc_columns`, `hc_tensor` | `width` | | Split lists and launch thresholds can be tuned per device. |
| `routing` | `top_k` | `local_experts` | Bounds count route slots, equal to token rows times top-k. Narrow and wide permutation kernels have separate capacities. |
| `mhc_prenorm` | `width` | | Optional fixed `splits` count for the unfused pre-norm projection across eager and graph batches. |
| `mhc` | `width` | | `ffn_rows` limits GLM FFN fusion. `fused_rows` limits shared fusion. `switch_rows` selects the split count. |

For instance, a profile can override just one rank layout while retaining
the default tuning for other head counts. Both entries specify a complete
policy.

```json
{
  "architectures": ["ExampleForCausalLM"],
  "kda": [
    {"head_dim": 128, "chunk_tokens": 64, "min_packed_tokens": 8, "max_tokens": 4096, "graph_max_seqs": 128},
    {"head_dim": 128, "heads": 12, "chunk_tokens": 32, "min_packed_tokens": 8, "max_tokens": 4096, "graph_max_seqs": 96}
  ]
}
```

KDA counts tokens across the current invocation. Above `max_tokens` it
uses the ordinary recurrence. `graph_max_seqs` controls the static prefill
sequence tables. The solver handles logical chunks of 16, 32 or 64 tokens
by padding the same 64-row tile. Checkpoint indices retain their 64-token
units. The shipped profile uses 64-token chunks. Changing the update
interval can affect rounding and requires numerical validation.

`shifted_rms` accepts a union of width intervals, each open at
`min_exclusive` and closed at `max_width`. Widths must be divisible by
eight and fit the 6144-element tile.

### Other operators and build checks

- `hc_tensor` and `hc_columns` use the hidden width before concatenating four
  residual streams. The tensor path uses 1024-element stripes and the column
  path requires an integral number of 256-element blocks per split. Each width
  has one projection policy per model.
- Each profile builds independently. Select one or more files listed in
  `profiles` with the CMake cache variable `QVAC_GRID_NATIVE_PROFILES`.
  Unselected model files are never read by the generator. Shared templates
  are instantiated once for each distinct argument tuple.
- `hc_columns` generates every adaptive mHC prenorm split reachable for
  its width and the target SM counts. Fixed `mhc_prenorm` splits are
  compiled separately and must be listed in the matching `hc_columns`
  entry for the same model and device. `hc_tensor` uses its `tf32_splits`.
- `deep_gemm` references a shape recipe such as
  [DeepSeek](sm90/models/deep_gemm_deepseek.json) or [GLM](sm90/models/deep_gemm_glm.json).
  For each dense `fp8_block32` pair of `n` and `k`, the generator enumerates
  all legal tiles for any positive row count, both B scale layouts and
  the A scale transpose. `mqa.heads` selects 32 or 64 heads, or both.
  The paged scheduler uses 32-row increments through `exact_schedule_rows`
  and doubles capacity after that up to the SM90 shared-memory limit of
  58,112 rows. The kernel receives the actual row count and masks padding.
- In a device override, the optional `humming` object specifies a plan file
  relative to that override and a positive integer SiLU input limit. A device
  can restrict its plan files with `plans`. An empty list excludes that device from Humming generation.
- A Humming plan describes one projection. Set `sublayer`, `indexed`, `bits`,
  `quant_method`, `top_k`, `experts`, and the compiled `n` and `k`. Optional
  `pad_n` and `pad_k` are subtracted for matching. `ordered_stream_k` selects
  slice-ordered reduction. Keep the tile configurations, bounds and input
  quantization intervals together. Each plan keeps its launch indices and
  scheduling bounds. CMake compiles each distinct GEMM specialization once
  across all plans, including plans for different devices.
- For a new architecture, supply `kernels/native/<target>/build.cmake` and
  matching specs. Set `target` in `native.json` to that directory name.
  The generator loads `kernels/native/<target>/specializations.py` for
  tile validation and DeepGEMM generation. See [the SM90 backend](../native/sm90/specializations.py).
  Include reusable operators from `kernels/native/common/` in the target's
  CUDA translation units. Keep instruction-specific code in the target.
  The optional `kernel_module.cmake` hook adds target-specific
  wrappers during native module construction. Model adapters own model-specific calls.
  Adding a profile alone cannot enable an unsupported instruction set.
- Run `ctest -R qvac_grid_native_specializations` in the CPU build to check
  plan selection and generation. Validate the GPU kernels and serving behavior
  on the target hardware before enabling new configurations.
