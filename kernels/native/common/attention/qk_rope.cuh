#pragma once

#include "../native_cuda_utils.cuh"

namespace qvac_grid::native_cuda {
namespace {
__global__ void rotary(const BF* q, const BF* k, BF* qo, BF* ko, BF* gate,
                       const BF* qw, const BF* kw, const float* cache,
                       const I* positions, const I* axes, I qstride, I kstride,
                       I cstride, I pstride, int heads, int kv, int dim, int rot, float eps) {
  int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
  bool query = h < heads;
  const BF* in = query ? q + t * qstride + 2 * h * dim : k + t * kstride + (h - heads) * dim;
  const BF* weight = query ? qw : kw;
  BF* out = query ? qo + (t * heads + h) * dim : ko + (t * kv + h - heads) * dim;
  float ss = 0;
  for (int j = 2 * i; j < 2 * i + 2 && j < dim; ++j) {
    float x = float(in[j]);
    ss += __fmul_rn(x, x);
    if (query) gate[(t * heads + h) * dim + j] = in[dim + j];
  }
  float scale = rsqrtf(sum<128>(ss) / dim + eps);
  for (int j = 2 * i; j < 2 * i + 2 && j < dim; ++j) {
    float x = float(BF(float(in[j]) * scale * (1.f + float(weight[j]))));
    if (j < rot) {
      int half = rot / 2, a = j % half, other = j < half ? j + half : j - half;
      float y = float(BF(float(in[other]) * scale * (1.f + float(weight[other]))));
      I pos = positions[(pstride ? axes[a] * pstride : 0) + t];
      const float* c = cache + pos * cstride + a;
      x = j < half ? fmaf(x, c[0], -__fmul_rn(y, c[half]))
                   : fmaf(y, c[half], __fmul_rn(x, c[0]));
    }
    out[j] = BF(x);
  }
}
}  // namespace

void qk_rope(const Tensor& q, const Tensor& k, const Tensor& qo, const Tensor& ko,
             const Tensor& gate, const Tensor& qw, const Tensor& kw, const Tensor& cache,
             const Tensor& positions, const Tensor& axes, int rotary_dim, float eps) {
  if (!q.size(0)) return;
  int heads = gate.size(1), dim = gate.size(2), kv = k.size(1) / dim;
  rotary<<<dim3(q.size(0), heads + kv), 128, 0, stream(q)>>>(bf(q), bf(k), bf(qo), bf(ko),
      bf(gate), bf(qw), bf(kw), cache.data_ptr<float>(), positions.data_ptr<I>(),
      positions.dim() == 2 ? axes.data_ptr<I>() : nullptr, q.stride(0), k.stride(0),
      cache.stride(0), positions.dim() == 2 ? positions.stride(0) : 0, heads, kv,
      dim, rotary_dim, eps);
  check();
}
}  // namespace qvac_grid::native_cuda
