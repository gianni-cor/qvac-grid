#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/kernel_abi.h"
#include "qvac_grid/layers/attention/flashinfer_paged_attention.h"
#include "qvac_grid/kernels/kernel_call.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <iostream>

namespace {
void check_prefill(const qvac_grid::PackageKernels& kernels) {
  const at::Device device(at::kCUDA, 0);
  constexpr int dim = 256;
  auto module = qvac_grid::flashinfer_batch_prefill_module(at::kBFloat16, dim, false);
  qvac_grid::FlashInferPagedAttention attention(kernels, module, device, 2, 1, dim, 1, false);
  const auto indptr = at::tensor({0, 2, 5}, at::kInt);
  const auto last = at::ones({2}, at::kInt);
  attention.plan(indptr, indptr, last, 5);
  auto options = at::TensorOptions().device(device).dtype(at::kBFloat16);
  auto q = at::zeros({5, 2, dim}, options);
  auto k = at::zeros({5, 1, 1, dim}, options);
  auto v = at::arange(1, 6, options).view({5, 1, 1, 1}).expand_as(k).contiguous();
  auto indices = at::arange(5, options.dtype(at::kInt));
  auto out = at::empty_like(q);
  // Zero scores give exact causal prefix means, separately for both sequences.
  attention.run(q, k, v, indptr.to(device), indptr.to(device), indices, last.to(device),
                out, true, 1.0 / 16);
  auto expected = at::tensor({1.f, 1.5f, 3.f, 3.5f, 4.f}).view({5, 1, 1});
  if (!at::equal(out.cpu().to(at::kFloat), expected.expand_as(out)))
    throw std::runtime_error("incorrect causal BF16 paged prefill");
  qvac_grid::FlashInferRaggedAttention ragged(kernels, device, 2, 1, dim, at::kBFloat16);
  ragged.plan(indptr);
  out.zero_();
  ragged.run(q, k.squeeze(1), v.squeeze(1), indptr.to(device), out, 1.0 / 16);
  if (!at::equal(out.cpu().to(at::kFloat), expected.expand_as(out)))
    throw std::runtime_error("incorrect causal BF16 ragged prefill");
}

void check_sampling(const qvac_grid::PackageKernels& kernels) {
  const at::Device device(at::kCUDA, 0);
  constexpr int rows = 8192;
  // Both filters retain only the first two tokens with conditional mass 3:1.
  auto probs = at::tensor({0.6f, 0.2f, 0.1f, 0.1f}).repeat({rows, 1}).to(device);
  auto samples = at::empty({rows}, probs.options().dtype(at::kInt));
  auto valid = at::empty({rows}, probs.options().dtype(at::kBool));
  const grid_kernel::Optional<grid_kernel::Tensor> none;
  for (bool minimum : {true, false}) {
    if (minimum)
      qvac_grid::kernel_call(kernels.kernel_function("sampling", "min_p_sampling_from_probs"),
          device, probs, samples, valid, none, none, 0.25, true, none, 1234, none, 0);
    else
      qvac_grid::kernel_call(kernels.kernel_function("sampling", "top_k_top_p_sampling_from_probs"),
          device, probs, samples, valid, none, none, 2.0, none, 0.9, true, none, 1234, none, 0);
    if (!valid.all().item<bool>() || samples.min().item<int>() != 0 ||
        samples.max().item<int>() != 1 || std::abs(samples.to(at::kFloat).mean().item<float>() - 0.25) > 0.025)
      throw std::runtime_error("filtered sampling distribution differs from expected");
  }
}
}  // namespace

int main(int argc,char** argv) {
  try {
    if(argc!=2)throw std::runtime_error("expected manifest");
    const std::filesystem::path path(argv[1]);
    auto package=std::make_shared<qvac_grid::AotKernelPackage>(qvac_grid::KernelManifest::from_file(path),path.parent_path());
    if(!package->manifest().find_flashinfer_module("sampling")) {
      std::cout<<"QVAC_GRID_TEST_SKIPPED: package lacks sampling recipe\n";return 0;
    }
    const c10::cuda::CUDAGuard guard(0);
    const auto stream=c10::cuda::getStreamFromPool(false,0);
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    qvac_grid::PackageKernels kernels(package,0);
    check_prefill(kernels);
    check_sampling(kernels);
    if (kernels.flashinfer_module("trtllm_comm").path != "builtin:trtllm_comm")
      throw std::runtime_error("expected linked communication kernels");
    auto check=[](cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));};
    for (const auto& symbol : package->manifest().flashinfer_module("sampling").entrypoints) {
      auto name = symbol.substr(std::string_view(QVAC_GRID_SYMBOL).size());
      if (!kernels.kernel_function("sampling", name))
        throw std::runtime_error("missing native sampling entry " + name);
    }
    const auto options=at::TensorOptions().device(at::kCUDA).dtype(at::kFloat);
    auto probs=at::arange(1,9,at::kFloat).view({1,8}).to(at::kCUDA);
    auto output=at::empty_like(probs);
    auto topk=at::full({1},2,options.dtype(at::kInt));
    auto states=at::zeros({1024*1024},options.dtype(at::kByte));
    auto forward=[&]{
      qvac_grid::kernel_call(kernels.kernel_function("sampling","top_k_renorm_probs"),
          at::Device(at::kCUDA,0),probs,output,qvac_grid::OwnedTensor{topk},std::int64_t{0},
          /*is_deterministic=*/false,states);
    };
    forward();check(cudaStreamSynchronize(stream.stream()));
    cudaGraph_t graph=nullptr;cudaGraphExec_t executable=nullptr;
    check(cudaStreamBeginCapture(stream.stream(),cudaStreamCaptureModeThreadLocal));
    forward();check(cudaStreamEndCapture(stream.stream(),&graph));
    check(cudaGraphInstantiate(&executable,graph,0));
    for(int shift=0;shift<5;++shift) {
      probs.copy_((at::arange(1,9,at::kFloat)+shift).view({1,8}).to(at::kCUDA));
      states.zero_();check(cudaGraphLaunch(executable,stream.stream()));
      check(cudaStreamSynchronize(stream.stream()));
      auto reference=at::zeros({1,8},at::kFloat);
      reference[0][6]=(7.0f+shift)/(15.0f+2*shift);
      reference[0][7]=(8.0f+shift)/(15.0f+2*shift);
      if(!at::allclose(output.cpu(),reference,1e-6,1e-6))throw std::runtime_error("sampling replay differs from reference");
    }
    check(cudaGraphExecDestroy(executable));check(cudaGraphDestroy(graph));
    std::cout<<"PASS native sampling graph_replays=5\n";
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
