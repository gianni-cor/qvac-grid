// Copyright (c) QVAC Grid contributors. See LICENSE.
#pragma once

namespace at { class Tensor; }
namespace qvac_grid::native_cuda {
using Tensor = at::Tensor;

// All launches use the calling rank's current CUDA stream. The kernels take
// the same (possibly strided) tensors as the corresponding layer operations.
void embedding(const Tensor& ids, const Tensor& weight, const Tensor& out,
               long first, long end, long pad, long added_first, long added_end);
void cast_logits(const Tensor& input, const Tensor& out);
void sigmoid_mul(const Tensor& x, const Tensor& gate);
void kv_indices(const Tensor& table, const Tensor& requests, const Tensor& lengths,
                const Tensor& indptr, const Tensor& output, const Tensor& starts, int blocks);
void decode_metadata(const Tensor& table, const Tensor& requests, const Tensor& lengths,
                     const Tensor& cache_lengths, const Tensor& cu, const Tensor& pages, int page);
void gather(const Tensor& x, void* multicast, void* signals, int rank, int world,
            long width, int blocks, bool skip_entry);
void gather_packed(const Tensor& x, const Tensor& counts, void* multicast, void* signals,
                   int rank, int world, long rows, int blocks);
void qk_rope(const Tensor& q, const Tensor& k, const Tensor& qo, const Tensor& ko,
             const Tensor& gate, const Tensor& qw, const Tensor& kw, const Tensor& cache,
             const Tensor& positions, const Tensor& axes, int rotary, float eps);
void gated_norm(const Tensor& x, const Tensor& out, const Tensor& weight,
                const Tensor& z, const Tensor& rstd, float eps, int rows);
void gates(const Tensor& a, const Tensor& b, const Tensor& log, const Tensor& bias,
           const Tensor& g, const Tensor& beta);
void conv_decode(const Tensor& qkvz, const Tensor& ba, const Tensor& state,
                 const Tensor& w, const Tensor& indices, const Tensor& mixed,
                 const Tensor& z, const Tensor& b, const Tensor& a);
void conv_extend(const Tensor& x, const Tensor& w, const Tensor& state, const Tensor& indices,
                 const Tensor& initial, const Tensor& starts, const Tensor& out, int longest);
void prepare_qkv(const Tensor& q, const Tensor& k, const Tensor& v,
                 const Tensor& qo, const Tensor& ko, const Tensor& vo);
void recurrent(const Tensor& mixed, const Tensor& a, const Tensor& b, const Tensor& log,
               const Tensor& bias, const Tensor& state, const Tensor& ids,
               const Tensor& out, int heads);
void shifted_rms_norm(const Tensor& x, const Tensor& weight, const Tensor& out, float eps,
           const Tensor* residual);
}  // namespace qvac_grid::native_cuda
