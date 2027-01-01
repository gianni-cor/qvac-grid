"""Generate C++ entry points for the verified kernel sources without modifying them."""
import argparse
from pathlib import Path
import re
from native_codegen import write


def adapt(text, name):
    text = re.sub(r'^\s*#include [<"](?:tvm/ffi/[^>"]+|dlpack/dlpack.h)[>"]', '', text, flags=re.M)
    text = re.sub(r'(?:tvm::)?ffi::Tensor::FromEnvAlloc\((?:::)?TVMFFIEnvTensorAlloc, ', 'grid_kernel::allocate_tensor(', text)
    text = text.replace('Tensor::FromEnvAlloc(::TVMFFIEnvTensorAlloc, ', 'grid_kernel::allocate_tensor(')
    text = re.sub(r'(?:::)?TVMFFIEnvGetStream\([^()]*\)', 'grid_kernel::current.stream', text)
    text = text.replace('TVM_FFI_THROW(', 'GRID_THROW(')
    text = text.replace('tvm::ffi', 'grid_kernel').replace('TVM_FFI_DLL_EXPORT_TYPED_FUNC', 'QVAC_GRID_EXPORT')
    text = text.replace('TVM_FFI_ICHECK', 'GRID_CHECK').replace('TVM_FFI_LOG_AND_THROW', 'GRID_THROW')
    text = text.replace("TVM_FFI_CHECK(", "GRID_TYPED_CHECK(").replace("Array(plan_info.ToVector())", "Array<int64_t>(plan_info.ToVector())")
    if name == 'batch_prefill_sm90_jit_binding.cu':
        text = text.replace('QVAC_GRID_EXPORT(', 'QVAC_GRID_EXPORT(fa3_')
    if name == 'flashinfer_quantization_binding.cu':
        # Only the two packed-mask operations are declared in the manifest.
        text = text.split('QVAC_GRID_EXPORT(per_token_group_quant_8bit,')[0]
    if name == 'batch_prefill.cu':
        text = text.replace('Array(workspace_sizes)', 'Array<int64_t>(workspace_sizes)')
    if name == 'batch_prefill_jit_binding.cu':
        # The MLA module also exports a plan entry point.
        text = text.replace('QVAC_GRID_EXPORT(plan,', 'QVAC_GRID_EXPORT(prefill_plan,')
    if name == 'ffi.h':
        # The upstream from_blob helper hands a stack descriptor to TVM.
        # Native owning tensors require a descriptor that outlives the call.
        # No packaged operator uses this helper or TVM object registration.
        text = text[:text.index('struct _dummy_deleter')] + text[text.index('inline Tensor alloc_workspace_tensor'):]
        text = text.split('// Declare `REF`')[0] + '}  // namespace sglang\n'
    if name == 'communicator.cuh':
        text = re.sub(r' : public grid_kernel::Object,?',' :',text).replace('Obj : {', 'Obj {')
        text = re.sub(r' *TVM_FFI_DECLARE_OBJECT_INFO_FINAL[^;]+;', '', text)
        text = re.sub(r'SGLANG_REGISTER_FFI_REFERENCE_CLASS\((\w+), (\w+)\);',
                      r'using \1 = std::shared_ptr<\2>;', text)
    if name == 'registry.cuh':
        text = text[:text.index('inline void register_communicator()')] + '''
namespace host::distributed {
inline grid_kernel::ObjectRef make_push(uint32_t rank, uint32_t world, grid_kernel::Views views,
                                      TensorView counter, intptr_t address, uint32_t blocks) {
  return std::make_shared<PushPlaneObj>(rank, world, views, counter, address, blocks);
}
inline grid_kernel::ObjectRef make_pull(uint32_t rank, uint32_t world, grid_kernel::Views views,
                                      grid_kernel::Views sem, intptr_t address, intptr_t sem_address,
                                      uint32_t blocks) {
  return std::make_shared<PullPlaneObj>(rank, world, views, sem, address, sem_address, blocks);
}
inline grid_kernel::ObjectRef make_comm(grid_kernel::ObjectRef push, grid_kernel::ObjectRef pull) {
  return std::make_shared<CommunicatorObj>(std::static_pointer_cast<PushPlaneObj>(push),
                                           std::static_pointer_cast<PullPlaneObj>(pull));
}
inline void set_multicast(grid_kernel::ObjectRef comm, uint32_t n) {
  std::static_pointer_cast<CommunicatorObj>(comm)->set_pull_multicast_blocks(n);
}
}
inline grid_kernel::Planes register_communicator() {
  using namespace host::distributed;
  return {make_push, make_pull, make_comm, set_multicast};
}
} // namespace sglang
'''
    if name == 'tvm_ffi_utils.h':
        text = '#define GRID_TYPED_CHECK(expr, type) GRID_CHECK(expr)\n' + text
    return '// Modified by QVAC Grid for native C++ launch.\n#include <qvac_grid/kernels/native/cuda.h>\n' + text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('sources', 'flashinfer', 'out', 'target'):
        parser.add_argument('--' + arg, required=True, type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]

    def emit(source, relative):
        dst = args.out / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        write(dst, adapt(source.read_text(), source.name))

    for base in ('jit', 'kda_kernels'):
        for src in (args.sources / base).rglob('*'):
            if src.suffix in ('.h', '.cuh', '.cu', '.hpp', '.cpp', '.cc'):
                emit(src, src.relative_to(args.sources))
    for src in (root / 'kernels/csrc/qvac_grid').rglob('*.cuh'):
        emit(src, src.relative_to(root))
    emit(args.target / 'native_kpool.cu', 'native_kpool.cu')
    emit(args.flashinfer / 'data/csrc/topk_transform_checks.h', 'flashinfer/topk_transform_checks.h')
    fast = 'flashinfer/fast_topk_clusters_exact.cuh'
    emit(args.flashinfer / 'data/include' / fast, 'flashinfer/' + fast)
    from native_prefill import render_prefill
    from native_codegen import read_spec, positive
    spec = read_spec(root / 'kernels/specs' / args.target.name, 'flashinfer.json')
    bindings = []
    for operation, entries in spec.items():
        for entry, symbol in entries.items():
            if not all(re.fullmatch(r'[A-Za-z_]\w*', key) for key in (operation, entry, symbol)):
                raise ValueError(f"invalid native FlashInfer binding: {operation}/{entry}")
            bindings.append(f"GRID_FLASHINFER_BINDING({operation}, {entry}, {symbol})\n")
    write(args.out / 'flashinfer/native_entries.inc', ''.join(bindings))
    # FA2 and FA3 use different parameter layouts for the same head size.
    primary, = [name for name in spec if re.fullmatch(r'batch_prefill_bf16_bf16_hd[0-9]+', name)]
    if primary + '_fa3' not in spec:
        raise ValueError(f'missing FA3 counterpart for {primary}')
    render_prefill(args.flashinfer / 'data/csrc', args.out / 'flashinfer',
                   positive(int(primary.rsplit('hd', 1)[1])))
    emit(args.flashinfer / 'data/csrc/batch_prefill_paged.cuh', 'flashinfer/batch_prefill_paged.cuh')
    for unit in ('batch_prefill_sm90', 'batch_prefill_sm90_jit_binding',
                 'cascade', 'flashinfer_cascade_binding', 'quantization', 'flashinfer_quantization_binding',
                 'batch_prefill', 'batch_prefill_jit_binding', 'topk', 'cub_topk', 'flashinfer_topk_binding', 'flashinfer_fast_topk_clusters_binding',
                 'batch_mla_sm90_binding', 'batch_mla_sm90_plan', 'batch_mla_sm90_run',
                 'sampling', 'renorm', 'flashinfer_sampling_binding', 'sampling_utils',
                 'trtllm_allreduce', 'trtllm_allreduce_fusion', 'tvm_ffi_utils'):
        name = unit + ('.h' if unit.endswith('_utils') else '.cu')
        emit(args.flashinfer / 'data/csrc' / name, 'flashinfer/' + name)


if __name__ == '__main__':
    main()
