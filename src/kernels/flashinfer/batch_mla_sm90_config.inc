// FlashInfer's FA3 MLA plan/run specialization for the GLM-5.3 sparse cache.
// CUDA source interface from FlashInfer 0.7.4, Apache-2.0.
#pragma once
#include <flashinfer/page.cuh>
#include <flashinfer/attention/mla_params.cuh>
#include <flashinfer/fastdiv.cuh>
#include <flashinfer/layout.cuh>
#include <flashinfer/math.cuh>
#include <flashinfer/pos_enc.cuh>
#include <flashinfer/utils.cuh>
#include <flashinfer/attention/variant_helper.cuh>

using namespace flashinfer;
using DTypeQ = __nv_bfloat16;
using DTypeKV = __nv_fp8_e4m3;
using DTypeO = __nv_bfloat16;
using IdType = int32_t;
constexpr int HEAD_DIM_CKV = 512;
constexpr int HEAD_DIM_KPE = 0;
#define ADDITIONAL_FUNC_PARAMS
#define ADDITIONAL_PARAMS_SETTER
#define DISPATCH_context(Q, KV, O, IDX, MASK, CKV, KPE, PARAM, ...) \
  DISPATCH_MASK_MODE(mask_mode, MASK, {                              \
    using PARAM = MLAParams<Q, KV, O, IDX>;                           \
    __VA_ARGS__();                                                    \
  })
