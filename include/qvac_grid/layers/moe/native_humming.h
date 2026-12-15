#pragma once

#include <cstdint>
#include <string>

namespace qvac_grid::json { class Value; }

namespace qvac_grid::humming {

enum class MmaType : std::uint32_t { MMA = 0, WGMMA = 1, UMMA = 2, MXMMA = 3 };

// The compile-time configuration a humming cubin exports as global symbols
// (csrc/launcher/utils.h KernelData).
struct KernelData {
  std::uint32_t smem_size = 0;
  std::uint32_t num_threads = 0;
  std::uint32_t a_dtype_id = 0;
  std::uint32_t b_dtype_id = 0;
  std::uint32_t c_dtype_id = 0;
  std::uint32_t bs_dtype_id = 0;
  std::uint32_t problem_shape_n = 0;
  std::uint32_t problem_shape_k = 0;
  std::uint32_t block_shape_m = 0;
  std::uint32_t block_shape_n = 0;
  std::uint32_t block_shape_k = 0;
  std::uint32_t warp_shape_n = 0;
  std::uint32_t pad_shape_n = 0;
  std::uint32_t pad_shape_k = 0;
  std::uint32_t num_experts = 0;
  std::uint32_t input_scale_group_size = 0;
  std::uint32_t weight_scale_group_size = 0;
  std::uint32_t weight_scale_group_size_n = 0;
  std::uint32_t num_ctas_per_sm = 0;
  std::uint32_t umma_cta_group_size = 0;
  std::uint32_t output_chunk_rows = 0;
  std::uint32_t output_tile_rows = 0;
  std::uint32_t output_tile_columns = 0;
  std::uint32_t num_stream_k_locks_per_tile = 0;
  std::uint32_t multi_cast_size_a = 0;
  std::uint32_t multi_cast_size_b = 0;
  std::uint32_t gemm_type_id = 0;
  MmaType mma_type = MmaType::MMA;

  bool use_stream_k = false;
  bool is_fp_zero_point = false;
  bool is_channel_weight_scale = false;
  bool is_group_weight_scale = false;
  bool is_block_weight_scale = false;
  bool is_tensor_weight_scale = false;
  bool is_channel_weight_scale_2 = false;
  bool is_tensor_weight_scale_2 = false;
  bool has_zero_point = false;
  bool has_bias = false;
  bool has_input_scale_2 = false;
  bool is_tensor_input_scale = false;
  bool is_tensor_input_scale_2 = false;
  bool use_m_major_input_scale = false;
  bool use_tma_a = false;
  bool use_tma_as = false;
  bool use_tma_as2 = false;
  bool use_tma_b = false;
  bool use_tma_c = false;
  bool use_tma_bs = false;
  bool use_tma_bs2 = false;
  bool use_tma_bzp = false;
  bool use_tma_bias = false;
  bool use_pdl = false;
  bool use_packed_k_layout = false;
  bool use_umma_ss = false;
  bool use_raw_weight = false;
  bool use_flat_weight = false;
  bool use_ldmatrix_dequant = false;
  bool use_block_scaled_mma = false;
};

// Host stub and launch ABI from the same C++ template instantiation.
struct NativeKernel {
  const void* symbol;
  KernelData data;
};

NativeKernel native_kernel(int index);
const void* native_repack(int bits);
const void* native_process_mxfp4();
const void* native_quant(bool scatter, int width, int columns, int threads, bool separate);
const char* native_tuning();
json::Value native_plan(const std::string& entry_json, int sms);

}  // namespace qvac_grid::humming
