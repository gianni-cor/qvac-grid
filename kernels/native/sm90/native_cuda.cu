#include "native_shapes.h"
// CUDA C++ ports of the corresponding SGLang operators. See NOTICE.
#include "qvac_grid/kernels/native_cuda.h"
#include <ATen/core/Tensor.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace qvac_grid::native_cuda {
static_assert(native_shapes::gdn_head_dim == 128, "GDN requires a 16-lane BF16 vector tile");
static_assert(native_shapes::shifted_rms_max_width <= 64 * 8 * 12);

namespace {
using BF = __nv_bfloat16;
using I = std::int64_t;
static_assert(sizeof(BF) == sizeof(at::BFloat16));

BF* bf(const Tensor& x) {
  return reinterpret_cast<BF*>(x.data_ptr<at::BFloat16>());
}
cudaStream_t stream(const Tensor& x) {
  return c10::cuda::getCurrentCUDAStream(x.get_device()).stream();
}
void check() {
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
int tiles(I n, int width) { return static_cast<int>((n + width - 1) / width); }
// Match the approximate sqrt and full-range division used by the
// reference kernels. One ULP here can change BF16 rounding downstream.
__device__ float root(float x) {
  float y;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ float sigmoid(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }

// A physical request row may be addressed by either int32 or int64.
struct Index {
  const void* ptr;
  bool wide;
  explicit Index(const Tensor& t) : ptr(t.data_ptr()), wide(t.scalar_type() == at::kLong) {
    if (!wide && t.scalar_type() != at::kInt) throw std::invalid_argument("expected int32 or int64 indices");
  }
  __device__ I operator[](I i) const {
    return wide ? static_cast<const I*>(ptr)[i] : static_cast<const int*>(ptr)[i];
  }
};

__global__ void embed(Index ids, const BF* w, BF* out, I width, I stride,
                      I first, I end, I pad, I added_first, I added_end) {
  I id = ids[blockIdx.x];
  I local = id >= first && id < end ? id - first :
      id >= added_first && id < added_end ? id - added_first + end - first + pad : -1;
  I col = blockIdx.y * 1024 + threadIdx.x;
  #pragma unroll
  for (int j = 0; j < 4; ++j, col += 256)
    if (col < width) out[blockIdx.x * width + col] = local >= 0 ? w[local * stride + col] : BF(0.f);
}

__global__ void cast_rows(const BF* in, float* out, I width, I stride) {
  I col = blockIdx.x * 1024 + threadIdx.x;
  #pragma unroll
  for (int j = 0; j < 4; ++j, col += 256)
    if (col < width) out[blockIdx.y * width + col] = float(in[blockIdx.y * stride + col]);
}

__global__ void multiply(BF* x, const BF* gate, I count) {
  I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) x[i] = BF(float(x[i]) * sigmoid(float(gate[i])));
}

template<class T>
__global__ void copy_kv(const int* table, I stride, Index requests, Index lengths,
                        const int* cu, T* out, Index starts, bool has_starts) {
  int b = blockIdx.x;
  I start = requests[b] * stride + (has_starts ? starts[b] : 0);
  I length = lengths[b], base = cu[b];
  for (I j = blockIdx.y * blockDim.x + threadIdx.x; j < length; j += gridDim.y * blockDim.x)
    out[base + j] = table[start + j];
}

__global__ void pages_kernel(const int* table, I row_stride, I col_stride, Index requests,
                             I request_stride, Index lengths, I length_stride,
                             int* cache, I cache_stride, int* cu, I cu_stride,
                             int* pages, I row, I col, int width, int page) {
  int b = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
  if (!b && !c) {
    int acc = 0;
    for (int i = 0; i < gridDim.x; ++i) {
      int n = lengths[i * length_stride];
      cache[i * cache_stride] = n;
      cu[i * cu_stride] = acc;
      acc += n;
    }
    cu[gridDim.x * cu_stride] = acc;
  }
  if (c < width && I(c) * page < lengths[b * length_stride])
    pages[b * row + c * col] = table[requests[b * request_stride] * row_stride + c * page * col_stride] / page;
}

// Each CTA has a distinct slot on every peer. Release publishes the multicast
// stores before any rank starts consuming the gathered logits.
__device__ void barrier(unsigned** pads, int rank, int world) {
  int peer = threadIdx.x;
  if (peer < world) {
    int base = blockIdx.x * world;
    unsigned* send = pads[peer] + base + rank;
    unsigned* wait = pads[rank] + base + peer;
    unsigned old;
    do {
      asm volatile("atom.global.sys.release.cas.b32 %0, [%1], 0, 1;" : "=r"(old) : "l"(send) : "memory");
    } while (old != 0);
    do {
      asm volatile("atom.global.sys.acquire.cas.b32 %0, [%1], 1, 0;" : "=r"(old) : "l"(wait) : "memory");
    } while (old != 1);
  }
  __syncthreads();
}
// Compact attention DP has a single owner per row. Write that row directly
// to every expert rank instead of reducing a zero-filled tensor. Recompute
// offsets from device counts so a replay can change all participating ranks.
__global__ void gather_packed_kernel(const uint4* x, const I* counts, uint4* dest, unsigned** pads,
                                     int rank, int world, I width, I slot, I rows) {
#if __CUDA_ARCH__ >= 900
  I start = 0;
  for (int p = 0; p < rank; ++p) start += counts[p];
  const I count = counts[rank];
  barrier(pads, rank, world);
  if (start >= 0 && start < rows) {
    const I live = min(min(count, slot), rows - start) * width;
    // The final rank owns any unused tail of the packed output.
    const I end = rank == world - 1 ? (rows - start) * width : live;
    for (I j = blockIdx.x * blockDim.x + threadIdx.x; j < end; j += gridDim.x * blockDim.x) {
      const uint4 v = j < live ? x[j] : uint4{};
      asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" ::
                   "l"(dest + start * width + j), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
  }
  __syncthreads();
  barrier(pads, rank, world);
#else
  asm volatile("trap;");
#endif
}
__global__ void gather_kernel(const uint4* x, uint4* dest, unsigned** pads,
                              int rank, int world, I width, I stride, I count, bool skip) {
#if __CUDA_ARCH__ >= 900
  if (!skip) barrier(pads, rank, world);
  for (I i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    uint4 v = x[i];
    uint4* dst = dest + (i / width) * stride + rank * width + i % width;
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};" ::
                 "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
  }
  __syncthreads();
  barrier(pads, rank, world);
#else
  asm volatile("trap;");
#endif
}

__device__ float warp_sum(float x) {
  #pragma unroll
  for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
  return x;
}
template<int Threads>
__device__ float sum(float x) {
  __shared__ float partial[Threads / 32];
  float r = warp_sum(x);
  if (!(threadIdx.x & 31)) partial[threadIdx.x / 32] = r;
  __syncthreads();
  int lane = threadIdx.x & 31;
  return warp_sum(lane < Threads / 32 ? partial[lane] : 0.f);
}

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

template<int Width>
struct alignas(Width * sizeof(BF)) Pack {
  BF x[Width];
};

// Keep each lane's sequence of 128-bit groups and the increasing-distance
// butterfly identical to the Gemma reference. Accumulate x + residual in
// FP32 before rounding the value written back to the residual stream.
template<int Groups>
__global__ void rms(const BF* x, BF* y, BF* residual, const BF* weight, int cols, float eps) {
  constexpr int threads = 64;
  I row = I(blockIdx.x) * cols;
  float ss = 0.f;
  using Vec = Pack<8>;
  float sums[Groups][8];
  #pragma unroll
  for (int tile = 0; tile < Groups; ++tile) {
    int col = 8 * (threadIdx.x + tile * threads);
    if (col >= cols) break;
    Vec a = *reinterpret_cast<const Vec*>(x + row + col);
    Vec r;
    if (residual) r = *reinterpret_cast<const Vec*>(residual + row + col);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = float(a.x[j]);
      if (residual) {
        v += float(r.x[j]);
        r.x[j] = BF(v);
      }
      sums[tile][j] = v;
      ss = fmaf(v, v, ss);
    }
    if (residual) *reinterpret_cast<Vec*>(residual + row + col) = r;
  }
  #pragma unroll
  for (int d = 1; d < 32; d *= 2) ss += __shfl_xor_sync(0xffffffff, ss, d);
  __shared__ float partial[2];
  if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = ss;
  __syncthreads();
  float inv = rsqrtf(__fdiv_rn(partial[0] + partial[1], float(cols)) + eps);
  #pragma unroll
  for (int tile = 0; tile < Groups; ++tile) {
    int col = 8 * (threadIdx.x + tile * threads);
    if (col >= cols) break;
    Vec w = *reinterpret_cast<const Vec*>(weight + col);
    Vec result;
    #pragma unroll
    for (int j = 0; j < 8; ++j)
      result.x[j] = BF(sums[tile][j] * inv * (float(w.x[j]) + 1.f));
    *reinterpret_cast<Vec*>(y + row + col) = result;
  }
}

template<int Width>
__device__ float row_energy(const float (&x)[Width]) {
  float sq[Width];
  #pragma unroll
  for (int j = 0; j < Width; ++j) sq[j] = __fmul_rn(x[j], x[j]);
  float ss = (sq[0] + sq[1]) + (sq[2] + sq[3]);
  if constexpr (Width == 8) ss += (sq[4] + sq[5]) + (sq[6] + sq[7]);
  #pragma unroll
  for (int d = 64 / Width; d; d >>= 1) ss += __shfl_xor_sync(__activemask(), ss, d);
  return ss;
}

template<int Width>
__global__ void gated_rms(const BF* x, BF* y, const BF* weight, const BF* z,
                          float* rstd, int heads, I sx, I sy, I st, I sh, float eps, int n) {
  constexpr int lanes = 128 / Width;
  int row = blockIdx.x * (128 / lanes) + threadIdx.x / lanes;
  if (row >= n) return;
  int i = (threadIdx.x % lanes) * Width;
  using Vec = Pack<Width>;
  Vec input = *reinterpret_cast<const Vec*>(x + row * sx + i);
  Vec gate = *reinterpret_cast<const Vec*>(z + (row / heads) * st + (row % heads) * sh + i);
  Vec weights = *reinterpret_cast<const Vec*>(weight + i);
  float v[Width];
  #pragma unroll
  for (int j = 0; j < Width; ++j) v[j] = float(input.x[j]);
  float inv = rsqrtf(row_energy(v) * (1.f / 128) + eps);
  if (!i) rstd[row] = inv;
  Vec result;
  #pragma unroll
  for (int j = 0; j < Width; ++j) {
    float g = float(gate.x[j]);
    result.x[j] = BF(v[j] * inv * float(weights.x[j]) * (g * sigmoid(g)));
  }
  *reinterpret_cast<Vec*>(y + row * sy + i) = result;
}

__device__ float decay(float x, float log) {
  return -__expf(log) * (x <= 20.f ? logf(1.f + __expf(x)) : x);
}
__global__ void gate_values(const BF* a, const BF* b, const float* log, const BF* bias,
                            float* g, float* beta, int heads, I sa, I sb, I n) {
  I i = I(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  int row = i / heads, h = i % heads;
  g[i] = decay(float(a[row * sa + h]) + float(bias[h]), log[h]);
  beta[i] = float(BF(sigmoid(float(b[row * sb + h]))));
}

// Each lane carries a feature's history through eight successive tokens.
// Only the first tile reads the old state and writes the next three entries.
struct Conv {
  BF* state;
  const BF* weight;
  const int* ids;
  I slots, batch_stride, channel_stride, step, ws, wt;
  __device__ float apply(int c, BF a, BF b, BF d, BF x) const {
    const BF* w = weight + c * ws;
    float r = float(a * w[0]);
    r += float(b * w[wt]);
    r += float(d * w[2 * wt]);
    r += float(x * w[3 * wt]);
    return __fdividef(r, 1.f + __expf(-r));
  }
};
__global__ void conv_step(Conv op, const BF* qkvz, const BF* ba, BF* mixed, BF* z,
                          BF* b, BF* a, int dim, int vdim, int heads, I qs, I bs) {
  int row = blockIdx.x, c = blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= dim) return;
  BF x = qkvz[row * qs + c];
  I id = op.ids[row];
  if (id >= 0 && id < op.slots) {
    BF* s = op.state + id * op.batch_stride + c * op.channel_stride;
    BF first = s[0], second = s[op.step], third = s[2 * op.step];
    mixed[row * dim + c] = BF(op.apply(c, first, second, third, x));
    s[0] = second;
    s[op.step] = third;
    s[2 * op.step] = x;
  } else {
    mixed[row * dim + c] = x;
  }
  if (c < vdim) z[row * vdim + c] = qkvz[row * qs + dim + c];
  if (c < heads) {
    b[row * heads + c] = ba[row * bs + c];
    a[row * heads + c] = ba[row * bs + heads + c];
  }
}
__global__ void conv_prompt(Conv op, const BF* x, const bool* initial, const int* starts,
                            BF* out, int dim, I xc, I xt, I oc, I ot) {
  int row = blockIdx.x, c = blockIdx.z * blockDim.x + threadIdx.x;
  int base = starts[row], n = starts[row + 1] - base, off = blockIdx.y * 8;
  I id = op.ids[row];
  if (c >= dim || off >= n || id < 0 || id >= op.slots) return;
  const BF* src = x + c * xc + base * xt;
  BF* dst = out + c * oc + base * ot;
  BF* s = op.state + id * op.batch_stride + c * op.channel_stride;
  BF h[3];
  #pragma unroll
  for (int i = 0; i < 3; ++i)
    h[i] = off ? src[(off - 3 + i) * xt] : initial[row] ? s[i * op.step] : BF(0.f);
  if (!off) {
    #pragma unroll
    for (int i = 0; i < 3; ++i)
      s[i * op.step] = n + i < 3 ? h[n + i] : src[(n - 3 + i) * xt];
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (off + i < n) {
      BF next = src[(off + i) * xt];
      dst[(off + i) * ot] = BF(op.apply(c, h[0], h[1], h[2], next));
      h[0] = h[1]; h[1] = h[2]; h[2] = next;
    }
  }
}

__global__ void pack_qkv(const BF* q, const BF* k, const BF* v, BF* qo, BF* ko, BF* vo,
                         I qs, I ks, I vs, int heads, int values, int n) {
  int r = blockIdx.x * 8 + threadIdx.x / 16, lane = threadIdx.x % 16;
  if (r >= n) return;
  using Vec = Pack<8>;
  int h = blockIdx.y;
  if (h >= 2 * heads) {
    h -= 2 * heads;
    *reinterpret_cast<Vec*>(vo + (r * values + h) * 128 + lane * 8) =
        *reinterpret_cast<const Vec*>(v + r * vs + h * 128 + lane * 8);
    return;
  }
  int start = (h % heads) * 128 + lane * 8;
  auto input = *reinterpret_cast<const Vec*>((h < heads ? q + r * qs : k + r * ks) + start);
  float x[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) x[j] = float(input.x[j]);
  float norm = root(row_energy(x) + 1.e-6f);
  Vec result;
  #pragma unroll
  for (int j = 0; j < 8; ++j) result.x[j] = BF(__fdividef(x[j], norm));
  *reinterpret_cast<Vec*>((h < heads ? qo : ko) + r * heads * 128 + start) = result;
}

__device__ float dot4(const float* x, const float* y) {
  float a = fmaf(x[0], y[0], __fmul_rn(x[1], y[1]));
  float b = fmaf(x[2], y[2], __fmul_rn(x[3], y[3]));
  return warp_sum(a + b);
}

// Packed GDN decode. Each warp owns eight independent rows of the FP32
// recurrent state. No inter-CTA ordering is needed for an update.
__global__ void recurrence(const BF* mixed, const BF* a, const BF* b,
                           const float* log, const BF* bias, float* states, const int* ids,
                           BF* out, int heads, int values, I sm, I sa, I sb, I ss, float scale) {
  int row = blockIdx.y / values, h = blockIdx.y % values;
  int i = threadIdx.x * 4, v = blockIdx.x * 8;
  BF* output = out + blockIdx.y * 128 + v;
  int slot = ids[row];
  if (slot < 0) {
    if (threadIdx.x < 8) output[threadIdx.x] = BF(0.f);
    return;
  }
  float* state = states + slot * ss + (h * 128 + v) * 128 + i;
  const BF* x = mixed + row * sm;
  int off = (h / (values / heads)) * 128 + i;
  float q[4], k[4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    q[j] = float(x[off + j]);
    k[j] = float(x[off + heads * 128 + j]);
  }
  float qn = root(dot4(q, q) + 1.e-6f), kn = root(dot4(k, k) + 1.e-6f);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    q[j] = __fdividef(q[j], qn) * scale;
    k[j] = __fdividef(k[j], kn);
  }
  float g = __expf(decay(float(a[row * sa + h]) + float(bias[h]), log[h]));
  float beta = float(BF(sigmoid(float(b[row * sb + h]))));
  #pragma unroll
  for (int r = 0; r < 8; ++r) {
    auto* entry = reinterpret_cast<float4*>(state + r * 128);
    float4 vec = *entry;
    float z[4] = {vec.x * g, vec.y * g, vec.z * g, vec.w * g};
    float val = float(x[(2 * heads + h) * 128 + v + r]);
    float delta = (val - dot4(z, k)) * beta;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      z[j] = fmaf(delta, k[j], z[j]);
    }
    *entry = make_float4(z[0], z[1], z[2], z[3]);
    float o = dot4(z, q);
    if (!threadIdx.x) output[r] = BF(o);
  }
}

Conv conv_args(const Tensor& state, const Tensor& w, const Tensor& ids) {
  TORCH_CHECK(w.size(1) == 4 && state.size(2) >= 3 && ids.is_contiguous());
  return {bf(state), bf(w), ids.data_ptr<int>(), state.size(0), state.stride(0),
          state.stride(1), state.stride(2), w.stride(0), w.stride(1)};
}
}  // namespace

void embedding(const Tensor& ids, const Tensor& weight, const Tensor& out,
               long first, long end, long pad, long added_first, long added_end) {
  if (!ids.numel()) return;
  embed<<<dim3(ids.numel(), tiles(out.size(1), 1024)), 256, 0, stream(ids)>>>(
      Index(ids), bf(weight), bf(out), out.size(1), weight.stride(0), first, end, pad,
      added_first, added_end);
  check();
}
void cast_logits(const Tensor& input, const Tensor& out) {
  if (!input.numel()) return;
  I cols = input.is_contiguous() ? input.numel() : input.size(1);
  cast_rows<<<dim3(tiles(cols, 1024), input.numel() / cols), 256, 0, stream(input)>>>(
      bf(input), out.data_ptr<float>(), cols, input.is_contiguous() ? cols : input.stride(0));
  check();
}
void sigmoid_mul(const Tensor& x, const Tensor& gate) {
  if (!x.numel()) return;
  multiply<<<tiles(x.numel(), 256), 256, 0, stream(x)>>>(bf(x), bf(gate), x.numel());
  check();
}
void kv_indices(const Tensor& table, const Tensor& requests, const Tensor& lengths,
                const Tensor& indptr, const Tensor& output, const Tensor& starts, int blocks) {
  dim3 grid(requests.numel(), blocks);
  auto launch = [&](auto* out) {
    copy_kv<<<grid, 256, 0, stream(table)>>>(table.data_ptr<int>(), table.stride(0),
        Index(requests), Index(lengths), indptr.data_ptr<int>(), out,
        Index(starts.defined() ? starts : lengths), starts.defined());
  };
  if (output.scalar_type() == at::kInt) launch(output.data_ptr<int>());
  else launch(output.data_ptr<I>());
  check();
}
void decode_metadata(const Tensor& table, const Tensor& requests, const Tensor& lengths,
                     const Tensor& cache_lengths, const Tensor& cu, const Tensor& pages, int page) {
  if (!requests.numel()) return;
  pages_kernel<<<dim3(requests.numel(), std::max(1, tiles(pages.size(1), 256))), 256, 0, stream(table)>>>(
      table.data_ptr<int>(), table.stride(0), table.stride(1), Index(requests), requests.stride(0),
      Index(lengths), lengths.stride(0), cache_lengths.data_ptr<int>(), cache_lengths.stride(0),
      cu.data_ptr<int>(), cu.stride(0), pages.data_ptr<int>(), pages.stride(0), pages.stride(1),
      pages.size(1), page);
  check();
}
void gather(const Tensor& x, void* multicast, void* signals, int rank, int world,
            long width, int blocks, bool skip_entry) {
  gather_kernel<<<blocks, 1024, 0, stream(x)>>>(static_cast<const uint4*>(x.data_ptr()),
      static_cast<uint4*>(multicast), static_cast<unsigned**>(signals), rank, world,
      x.size(1) / 8, width / 8, x.numel() / 8, skip_entry);
  check();
}
void gather_packed(const Tensor& x, const Tensor& counts, void* multicast, void* signals,
                   int rank, int world, long rows, int blocks) {
  gather_packed_kernel<<<blocks, 256, 0, stream(x)>>>(static_cast<const uint4*>(x.data_ptr()),
      counts.data_ptr<I>(), static_cast<uint4*>(multicast), static_cast<unsigned**>(signals),
      rank, world, x.size(1) / 8, x.size(0), rows);
  check();
}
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
void gated_norm(const Tensor& x, const Tensor& out, const Tensor& weight,
                const Tensor& z, const Tensor& rstd, float eps, int rows) {
  auto launch = [&]<int Width>() {
    gated_rms<Width><<<tiles(x.size(0), Width), 128, 0, stream(x)>>>(
      bf(x), bf(out), bf(weight), bf(z), rstd.data_ptr<float>(),
      z.dim() == 3 ? z.size(1) : 1, x.stride(0), out.stride(0), z.stride(0),
      z.dim() == 3 ? z.stride(1) : 0, eps, x.size(0));
  };
  if (rows == 4) launch.template operator()<8>();
  else launch.template operator()<4>();
  check();
}
void gates(const Tensor& a, const Tensor& b, const Tensor& log, const Tensor& bias,
           const Tensor& g, const Tensor& beta) {
  if (!g.numel()) return;
  gate_values<<<tiles(g.numel(), 128), 128, 0, stream(a)>>>(bf(a), bf(b), log.data_ptr<float>(),
      bf(bias), g.data_ptr<float>(), beta.data_ptr<float>(), log.numel(), a.stride(0),
      b.stride(0), g.numel());
  check();
}
void conv_decode(const Tensor& qkvz, const Tensor& ba, const Tensor& state,
                 const Tensor& w, const Tensor& indices, const Tensor& mixed,
                 const Tensor& z, const Tensor& b, const Tensor& a) {
  if (!mixed.numel()) return;
  TORCH_CHECK(qkvz.stride(1) == 1 && ba.stride(1) == 1);
  conv_step<<<dim3(mixed.size(0), tiles(mixed.size(1), 256)), 256, 0, stream(mixed)>>>(
      conv_args(state, w, indices), bf(qkvz), bf(ba), bf(mixed), bf(z), bf(b), bf(a),
      mixed.size(1), z.size(1) * z.size(2), a.size(1), qkvz.stride(0), ba.stride(0));
  check();
}
void conv_extend(const Tensor& x, const Tensor& w, const Tensor& state, const Tensor& indices,
                 const Tensor& initial, const Tensor& starts, const Tensor& out, int longest) {
  if (!x.numel()) return;
  conv_prompt<<<dim3(starts.numel() - 1, tiles(longest, 8), tiles(x.size(0), 256)), 256, 0, stream(x)>>>(
      conv_args(state, w, indices), bf(x), initial.data_ptr<bool>(), starts.data_ptr<int>(), bf(out),
      x.size(0), x.stride(0), x.stride(1), out.stride(0), out.stride(1));
  check();
}
void prepare_qkv(const Tensor& q, const Tensor& k, const Tensor& v,
                 const Tensor& qo, const Tensor& ko, const Tensor& vo) {
  if (!q.numel()) return;
  pack_qkv<<<dim3(tiles(q.size(0), 8), 2 * q.size(1) + v.size(1)), 128, 0, stream(q)>>>(
      bf(q), bf(k), bf(v), bf(qo), bf(ko), bf(vo), q.stride(0), k.stride(0), v.stride(0),
      q.size(1), v.size(1), q.size(0));
  check();
}
void recurrent(const Tensor& mixed, const Tensor& a, const Tensor& b, const Tensor& log,
               const Tensor& bias, const Tensor& state, const Tensor& ids,
               const Tensor& out, int heads) {
  if (!mixed.numel()) return;
  TORCH_CHECK(ids.is_contiguous() && state.is_contiguous() && log.numel() % heads == 0);
  recurrence<<<dim3(16, mixed.size(0) * log.numel()), 32, 0, stream(mixed)>>>(
      bf(mixed), bf(a), bf(b), log.data_ptr<float>(), bf(bias), state.data_ptr<float>(),
      ids.data_ptr<int>(), bf(out), heads, log.numel(), mixed.stride(0), a.stride(0), b.stride(0),
      state.stride(0), 1.f / std::sqrt(128.f));
  check();
}
void shifted_rms_norm(const Tensor& x, const Tensor& weight, const Tensor& out, float eps,
           const Tensor* residual) {
  if (!x.numel()) return;
  TORCH_CHECK(x.size(1) > native_shapes::shifted_rms_min_exclusive &&
              x.size(1) <= native_shapes::shifted_rms_max_width && x.size(1) % 8 == 0 &&
              x.size(1) == weight.numel() && x.is_contiguous() && weight.is_contiguous() &&
              (reinterpret_cast<std::uintptr_t>(x.data_ptr()) |
               reinterpret_cast<std::uintptr_t>(weight.data_ptr()) |
               reinterpret_cast<std::uintptr_t>(out.data_ptr()) |
               (residual ? reinterpret_cast<std::uintptr_t>(residual->data_ptr()) : 0)) % 16 == 0);
  rms<12><<<x.size(0), 64, 0, stream(x)>>>(bf(x), bf(out), residual ? bf(*residual) : nullptr,
                                        bf(weight), x.size(1), eps);
  check();
}
}  // namespace qvac_grid::native_cuda
