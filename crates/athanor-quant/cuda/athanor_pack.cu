#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" {

struct PackInfo {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t struct_size;
    uint32_t kernel_count;
    uint32_t arch_mask;
    uint32_t flags;
};

struct CudaDeviceInfo {
    int32_t device_count;
    int32_t major;
    int32_t minor;
    int32_t sm_count;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
    int32_t mem_bus_width_bits;
    int32_t mem_clock_khz;
    char name[64];
};

struct CudaGraphBenchResult {
    double eager_us_per_step;
    double graph_us_per_step;
    double nvfp4_gemv_gb_s;
    double q4k_gemv_gb_s;
    double fused_attn_us;
    uint32_t final_token;
    int32_t final_position;
    int32_t parity_ok;
    int32_t reserved;
};

struct GpuModelConfig {
    uint32_t num_layers;
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    uint32_t max_slots;
    uint32_t rope_neox;
    float rms_norm_eps;
    float rope_theta;
};

struct GpuTensorDesc {
    const void* data;
    uint64_t byte_len;
    uint32_t rows;
    uint32_t cols;
    uint32_t format; // 0=F32, 1=F16, 2=BF16, 3=Q8_0, 4=Q4K, 5=Q6K, 6=NVFP4
    uint32_t reserved;
};

static_assert(sizeof(PackInfo) == 24, "PackInfo ABI size mismatch");
static_assert(sizeof(CudaDeviceInfo) == 104, "CudaDeviceInfo ABI size mismatch");
static_assert(sizeof(CudaGraphBenchResult) == 56, "CudaGraphBenchResult ABI size mismatch");
static_assert(sizeof(GpuModelConfig) == 48, "GpuModelConfig ABI size mismatch");
static_assert(sizeof(GpuTensorDesc) == 32, "GpuTensorDesc ABI size mismatch");

static constexpr uint32_t ATHANOR_PACK_MAGIC = 0x41544850u;
static constexpr uint32_t ATHANOR_PACK_ABI_VERSION = 1u;

static constexpr uint32_t FMT_F32 = 0u;
static constexpr uint32_t FMT_F16 = 1u;
static constexpr uint32_t FMT_BF16 = 2u;
static constexpr uint32_t FMT_Q8_0 = 3u;
static constexpr uint32_t FMT_Q4K = 4u;
static constexpr uint32_t FMT_Q6K = 5u;
static constexpr uint32_t FMT_NVFP4 = 6u;

} // extern "C"

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float half_bits_to_f32(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(__half(raw));
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

// Zero-I2F FP32 magic-bias helpers for quantized element and scale decoding.
__device__ __forceinline__ float u4_to_f32_fast(uint32_t v) {
    return __uint_as_float(0x4B000000u | (v & 0x0Fu)) - 8388608.0f;
}

__device__ __forceinline__ float u8_to_f32_fast(uint32_t v) {
    return __uint_as_float(0x4B000000u | (v & 0xFFu)) - 8388608.0f;
}

__device__ __forceinline__ float q6_to_f32_fast(uint32_t v) {
    return __uint_as_float(0x4B000000u | (v & 0x3Fu)) - 8388640.0f;
}

__device__ __forceinline__ float i8_to_f32_fast(int8_t v) {
    uint32_t biased = static_cast<uint32_t>(static_cast<uint8_t>(v)) ^ 0x80u;
    return __uint_as_float(0x4B000000u | biased) - 8388736.0f;
}

// Branchless UE4M3 scale decoding matching Rust UE4M3_LUT over 0x00..=0x7F (0x7F -> 0.0f).
__device__ __forceinline__ float ue4m3_to_f32(uint8_t code) {
    if (code >= 0x7Fu) {
        return (code == 0x7Fu) ? 0.0f : nanf("");
    }
    uint32_t c = static_cast<uint32_t>(code);
    uint32_t exp = (c >> 3) & 0x0Fu;
    uint32_t mant = c & 0x07u;
    float subnorm = __uint_as_float(0x46800000u | c) - 16384.0f;
    float norm = __uint_as_float(((exp + 120u) << 23) | (mant << 20));
    return (exp == 0u) ? subnorm : norm;
}

// Zero-LUT register ALU decode of doubled MXFP4 magnitudes: {0,1,2,3,4,6,8,12}.
__device__ __forceinline__ float decode_mxfp4(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float f = __uint_as_float(0x4B000000u | mag) - 8388608.0f;
    return (nib & 8u) ? -f : f;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__global__ void athanor_rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    uint32_t dim,
    float eps
) {
    __shared__ float warp_sums[8];
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    const float* row_x = x + static_cast<size_t>(row) * dim;
    float* row_out = out + static_cast<size_t>(row) * dim;

    bool vec4_ok = ((dim & 3u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(row_x) |
           reinterpret_cast<uintptr_t>(weight) |
           reinterpret_cast<uintptr_t>(row_out)) & 15u) == 0u);

    float sum_sq = 0.0f;
    if (vec4_ok) {
        const float4* row_x4 = reinterpret_cast<const float4*>(row_x);
        uint32_t dim4 = dim >> 2;
        for (uint32_t i = tid; i < dim4; i += blockDim.x) {
            float4 v = __ldg(&row_x4[i]);
            sum_sq = fmaf(v.x, v.x, sum_sq);
            sum_sq = fmaf(v.y, v.y, sum_sq);
            sum_sq = fmaf(v.z, v.z, sum_sq);
            sum_sq = fmaf(v.w, v.w, sum_sq);
        }
    } else {
        for (uint32_t i = tid; i < dim; i += blockDim.x) {
            float v = __ldg(&row_x[i]);
            sum_sq = fmaf(v, v, sum_sq);
        }
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0u) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float total_sq = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0u) {
            warp_sums[0] = rsqrtf(total_sq / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    if (vec4_ok) {
        const float4* row_x4 = reinterpret_cast<const float4*>(row_x);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* out4 = reinterpret_cast<float4*>(row_out);
        uint32_t dim4 = dim >> 2;
        for (uint32_t i = tid; i < dim4; i += blockDim.x) {
            float4 v = __ldg(&row_x4[i]);
            float4 w = __ldg(&w4[i]);
            float4 r;
            r.x = v.x * inv_rms * w.x;
            r.y = v.y * inv_rms * w.y;
            r.z = v.z * inv_rms * w.z;
            r.w = v.w * inv_rms * w.w;
            out4[i] = r;
        }
    } else {
        for (uint32_t i = tid; i < dim; i += blockDim.x) {
            row_out[i] = __ldg(&row_x[i]) * inv_rms * __ldg(&weight[i]);
        }
    }
}

__global__ void athanor_residual_rmsnorm_f32_kernel(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ weight,
    float* __restrict__ normed,
    uint32_t dim,
    float eps
) {
    __shared__ float warp_sums[8];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;

    bool vec4_ok = ((dim & 3u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(x) |
           reinterpret_cast<uintptr_t>(delta) |
           reinterpret_cast<uintptr_t>(weight) |
           reinterpret_cast<uintptr_t>(normed)) & 15u) == 0u);

    float sum_sq = 0.0f;
    if (vec4_ok) {
        float4* x4 = reinterpret_cast<float4*>(x);
        const float4* d4 = reinterpret_cast<const float4*>(delta);
        uint32_t dim4 = dim >> 2;
        for (uint32_t i = tid; i < dim4; i += blockDim.x) {
            float4 xv = x4[i];
            float4 dv = __ldg(&d4[i]);
            float4 s;
            s.x = xv.x + dv.x;
            s.y = xv.y + dv.y;
            s.z = xv.z + dv.z;
            s.w = xv.w + dv.w;
            x4[i] = s;
            sum_sq = fmaf(s.x, s.x, sum_sq);
            sum_sq = fmaf(s.y, s.y, sum_sq);
            sum_sq = fmaf(s.z, s.z, sum_sq);
            sum_sq = fmaf(s.w, s.w, sum_sq);
        }
    } else {
        for (uint32_t i = tid; i < dim; i += blockDim.x) {
            float v = x[i] + __ldg(&delta[i]);
            x[i] = v;
            sum_sq = fmaf(v, v, sum_sq);
        }
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0u) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float total_sq = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0u) {
            warp_sums[0] = rsqrtf(total_sq / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    if (vec4_ok) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* n4 = reinterpret_cast<float4*>(normed);
        uint32_t dim4 = dim >> 2;
        for (uint32_t i = tid; i < dim4; i += blockDim.x) {
            float4 s = x4[i];
            float4 w = __ldg(&w4[i]);
            float4 r;
            r.x = s.x * inv_rms * w.x;
            r.y = s.y * inv_rms * w.y;
            r.z = s.z * inv_rms * w.z;
            r.w = s.w * inv_rms * w.w;
            n4[i] = r;
        }
    } else {
        for (uint32_t i = tid; i < dim; i += blockDim.x) {
            normed[i] = x[i] * inv_rms * __ldg(&weight[i]);
        }
    }
}

__global__ void athanor_argmax_tiled_atomic_f32_kernel(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_idx,
    uint64_t* __restrict__ scratch_u64,
    uint32_t vocab_size
) {
    extern __shared__ uint64_t s_best[];
    uint32_t row = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t tile_start = blockIdx.x * blockDim.x * 4u;
    const float* row_logits = logits + static_cast<size_t>(row) * vocab_size;

    uint64_t local_best = 0ULL;
    for (uint32_t step = 0; step < 4u; ++step) {
        uint32_t idx = tile_start + tid + step * blockDim.x;
        if (idx < vocab_size) {
            float v = row_logits[idx];
            if (!isnan(v)) {
                uint64_t key = (static_cast<uint64_t>(float_to_ordered_u32(v)) << 32) |
                               static_cast<uint64_t>(~idx);
                if (key > local_best) {
                    local_best = key;
                }
            }
        }
    }
    s_best[tid] = local_best;
    __syncthreads();

    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && s_best[tid + stride] > s_best[tid]) {
            s_best[tid] = s_best[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        uint64_t prev = atomicMax(reinterpret_cast<unsigned long long*>(&scratch_u64[row]),
                                  static_cast<unsigned long long>(s_best[0]));
        uint64_t cur = (s_best[0] > prev) ? s_best[0] : prev;
        out_idx[row] = ~static_cast<uint32_t>(cur & 0xFFFFFFFFULL);
    }
}

__global__ void athanor_argmax_and_advance_f32_kernel(
    const float* __restrict__ logits,
    uint32_t* __restrict__ out_idx,
    int32_t* __restrict__ input_ids,
    int32_t* __restrict__ positions,
    uint32_t vocab_size
) {
    __shared__ uint64_t s_best[256];
    uint32_t row = blockIdx.x;
    uint32_t tid = threadIdx.x;
    const float* row_logits = logits + static_cast<size_t>(row) * vocab_size;

    uint64_t local_best = 0ULL;
    for (uint32_t idx = tid; idx < vocab_size; idx += blockDim.x) {
        float v = row_logits[idx];
        if (!isnan(v)) {
            uint64_t key = (static_cast<uint64_t>(float_to_ordered_u32(v)) << 32) |
                           static_cast<uint64_t>(~idx);
            if (key > local_best) {
                local_best = key;
            }
        }
    }
    s_best[tid] = local_best;
    __syncthreads();

    for (uint32_t stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride && s_best[tid + stride] > s_best[tid]) {
            s_best[tid] = s_best[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0u) {
        uint32_t winner = ~static_cast<uint32_t>(s_best[0] & 0xFFFFFFFFULL);
        out_idx[row] = winner;
        if (input_ids != nullptr) {
            input_ids[row] = static_cast<int32_t>(winner);
        }
        if (positions != nullptr) {
            positions[row] += 1;
        }
    }
}

__global__ void athanor_nvfp4_dequant_check_kernel(
    const uint8_t* __restrict__ blocks,
    float* __restrict__ out,
    uint32_t num_blocks
) {
    uint32_t blk = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (blk >= num_blocks || tid >= 32u) {
        return;
    }

    const uint8_t* b = blocks + static_cast<size_t>(blk) * 36u;
    uint32_t sb = tid >> 3;
    uint32_t j = tid & 7u;
    float d = ue4m3_to_f32(b[sb]) * 0.5f;
    uint8_t q = b[4u + sb * 8u + j];
    float* dst = out + static_cast<size_t>(blk) * 64u + sb * 16u;
    dst[j] = d * decode_mxfp4(q & 0x0Fu);
    dst[j + 8u] = d * decode_mxfp4(q >> 4);
}

// Cooperative GEMV template: WARPS_PER_ROW=1 runs 2 rows/warp without barriers; 2 or 4 splits K across warps.
template <uint32_t WARPS_PER_ROW>
__global__ void athanor_nvfp4_gemv_f32_kernel(
    const uint8_t* __restrict__ blocks,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t blocks_per_row
) {
    if constexpr (WARPS_PER_ROW == 1u) {
        uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        uint32_t lane = threadIdx.x & 31u;
        uint32_t row0 = warp_id * 2u;
        if (row0 >= rows) {
            return;
        }
        uint32_t row1 = row0 + 1u;
        bool has_row1 = (row1 < rows);

        const uint8_t* rb0 = blocks + static_cast<size_t>(row0) * blocks_per_row * 36u;
        const uint8_t* rb1 = has_row1 ? (rb0 + static_cast<size_t>(blocks_per_row) * 36u) : rb0;
        const float4* x4 = reinterpret_cast<const float4*>(x);

        uint32_t blk_lane = lane >> 3;
        uint32_t u = lane & 7u;
        uint32_t sb = u >> 1;
        uint32_t j_pair = u & 1u;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (uint32_t blk = blk_lane; blk < blocks_per_row; blk += 4u) {
            uint32_t x4_base = blk * 16u + sb * 4u + j_pair;
            float4 xv_lo = __ldg(x4 + x4_base);
            float4 xv_hi = __ldg(x4 + x4_base + 2u);

            const uint8_t* b0 = rb0 + static_cast<size_t>(blk) * 36u;
            uint32_t d_word0 = __ldg(reinterpret_cast<const uint32_t*>(b0));
            float d0 = ue4m3_to_f32(static_cast<uint8_t>((d_word0 >> (sb << 3)) & 0xFFu)) * 0.5f;
            uint32_t q4_0 = __ldg(reinterpret_cast<const uint32_t*>(b0 + 4u + u * 4u));
            float p0 = 0.0f;
            p0 = fmaf(decode_mxfp4(q4_0 & 0x0Fu), xv_lo.x, p0);
            p0 = fmaf(decode_mxfp4((q4_0 >> 4) & 0x0Fu), xv_hi.x, p0);
            p0 = fmaf(decode_mxfp4((q4_0 >> 8) & 0x0Fu), xv_lo.y, p0);
            p0 = fmaf(decode_mxfp4((q4_0 >> 12) & 0x0Fu), xv_hi.y, p0);
            p0 = fmaf(decode_mxfp4((q4_0 >> 16) & 0x0Fu), xv_lo.z, p0);
            p0 = fmaf(decode_mxfp4((q4_0 >> 20) & 0x0Fu), xv_hi.z, p0);
            p0 = fmaf(decode_mxfp4((q4_0 >> 24) & 0x0Fu), xv_lo.w, p0);
            p0 = fmaf(decode_mxfp4((q4_0 >> 28) & 0x0Fu), xv_hi.w, p0);
            acc0 = fmaf(d0, p0, acc0);

            if (has_row1) {
                const uint8_t* b1 = rb1 + static_cast<size_t>(blk) * 36u;
                uint32_t d_word1 = __ldg(reinterpret_cast<const uint32_t*>(b1));
                float d1 = ue4m3_to_f32(static_cast<uint8_t>((d_word1 >> (sb << 3)) & 0xFFu)) * 0.5f;
                uint32_t q4_1 = __ldg(reinterpret_cast<const uint32_t*>(b1 + 4u + u * 4u));
                float p1 = 0.0f;
                p1 = fmaf(decode_mxfp4(q4_1 & 0x0Fu), xv_lo.x, p1);
                p1 = fmaf(decode_mxfp4((q4_1 >> 4) & 0x0Fu), xv_hi.x, p1);
                p1 = fmaf(decode_mxfp4((q4_1 >> 8) & 0x0Fu), xv_lo.y, p1);
                p1 = fmaf(decode_mxfp4((q4_1 >> 12) & 0x0Fu), xv_hi.y, p1);
                p1 = fmaf(decode_mxfp4((q4_1 >> 16) & 0x0Fu), xv_lo.z, p1);
                p1 = fmaf(decode_mxfp4((q4_1 >> 20) & 0x0Fu), xv_hi.z, p1);
                p1 = fmaf(decode_mxfp4((q4_1 >> 24) & 0x0Fu), xv_lo.w, p1);
                p1 = fmaf(decode_mxfp4((q4_1 >> 28) & 0x0Fu), xv_hi.w, p1);
                acc1 = fmaf(d1, p1, acc1);
            }
        }

        acc0 = warp_reduce_sum(acc0);
        if (has_row1) {
            acc1 = warp_reduce_sum(acc1);
        }
        if (lane == 0u) {
            y[row0] = acc0;
            if (has_row1) {
                y[row1] = acc1;
            }
        }
    } else {
        constexpr uint32_t ROWS_PER_BLOCK = 4u / WARPS_PER_ROW;
        __shared__ float warp_acc[4];
        uint32_t tid = threadIdx.x;
        uint32_t warp_id = tid >> 5;
        uint32_t lane = tid & 31u;
        uint32_t local_row = warp_id / WARPS_PER_ROW;
        uint32_t local_warp = warp_id % WARPS_PER_ROW;
        uint32_t row = blockIdx.x * ROWS_PER_BLOCK + local_row;

        float acc = 0.0f;
        if (row < rows) {
            const uint8_t* rb = blocks + static_cast<size_t>(row) * blocks_per_row * 36u;
            const float4* x4 = reinterpret_cast<const float4*>(x);
            uint32_t blk_lane = lane >> 3;
            uint32_t u = lane & 7u;
            uint32_t sb = u >> 1;
            uint32_t j_pair = u & 1u;

            for (uint32_t blk = local_warp * 4u + blk_lane; blk < blocks_per_row; blk += WARPS_PER_ROW * 4u) {
                uint32_t x4_base = blk * 16u + sb * 4u + j_pair;
                float4 xv_lo = __ldg(x4 + x4_base);
                float4 xv_hi = __ldg(x4 + x4_base + 2u);

                const uint8_t* b = rb + static_cast<size_t>(blk) * 36u;
                uint32_t d_word = __ldg(reinterpret_cast<const uint32_t*>(b));
                float d = ue4m3_to_f32(static_cast<uint8_t>((d_word >> (sb << 3)) & 0xFFu)) * 0.5f;
                uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(b + 4u + u * 4u));
                float p = 0.0f;
                p = fmaf(decode_mxfp4(q4 & 0x0Fu), xv_lo.x, p);
                p = fmaf(decode_mxfp4((q4 >> 4) & 0x0Fu), xv_hi.x, p);
                p = fmaf(decode_mxfp4((q4 >> 8) & 0x0Fu), xv_lo.y, p);
                p = fmaf(decode_mxfp4((q4 >> 12) & 0x0Fu), xv_hi.y, p);
                p = fmaf(decode_mxfp4((q4 >> 16) & 0x0Fu), xv_lo.z, p);
                p = fmaf(decode_mxfp4((q4 >> 20) & 0x0Fu), xv_hi.z, p);
                p = fmaf(decode_mxfp4((q4 >> 24) & 0x0Fu), xv_lo.w, p);
                p = fmaf(decode_mxfp4((q4 >> 28) & 0x0Fu), xv_hi.w, p);
                acc = fmaf(d, p, acc);
            }
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            warp_acc[warp_id] = acc;
        }
        __syncthreads();

        if (row < rows && local_warp == 0u && lane == 0u) {
            float total = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < WARPS_PER_ROW; ++w) {
                total += warp_acc[warp_id + w];
            }
            y[row] = total;
        }
    }
}

__device__ __forceinline__ void q4k_unpack_pair_scales(
    const uint4& hdr,
    uint32_t il,
    float& sc0,
    float& m0,
    float& sc1,
    float& m1
) {
    uint32_t u_sc0, u_m0, u_sc1, u_m1;
    if (il < 2u) {
        uint32_t sh0 = il * 16u;
        uint32_t sh1 = sh0 + 8u;
        u_sc0 = (hdr.y >> sh0) & 63u;
        u_sc1 = (hdr.y >> sh1) & 63u;
        u_m0 = (hdr.z >> sh0) & 63u;
        u_m1 = (hdr.z >> sh1) & 63u;
    } else {
        uint32_t t0 = (il - 2u) * 2u;
        uint32_t sh0 = t0 * 8u;
        uint32_t sh1 = sh0 + 8u;
        uint32_t b_w0 = (hdr.w >> sh0) & 0xFFu;
        uint32_t b_w1 = (hdr.w >> sh1) & 0xFFu;
        uint32_t b_y0 = (hdr.y >> sh0) & 0xFFu;
        uint32_t b_y1 = (hdr.y >> sh1) & 0xFFu;
        uint32_t b_z0 = (hdr.z >> sh0) & 0xFFu;
        uint32_t b_z1 = (hdr.z >> sh1) & 0xFFu;
        u_sc0 = (b_w0 & 0x0Fu) | ((b_y0 >> 6) << 4);
        u_m0 = (b_w0 >> 4) | ((b_z0 >> 6) << 4);
        u_sc1 = (b_w1 & 0x0Fu) | ((b_y1 >> 6) << 4);
        u_m1 = (b_w1 >> 4) | ((b_z1 >> 6) << 4);
    }
    sc0 = u8_to_f32_fast(u_sc0);
    m0 = u8_to_f32_fast(u_m0);
    sc1 = u8_to_f32_fast(u_sc1);
    m1 = u8_to_f32_fast(u_m1);
}

// Q4_K GEMV: 16-byte block headers (144 B is 16 B aligned), __ldg coalesced uint32_t qs, zero-I2F nibbles.
template <uint32_t WARPS_PER_ROW>
__global__ void athanor_q4k_gemv_f32_kernel(
    const uint8_t* __restrict__ blocks,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t blocks_per_row
) {
    if constexpr (WARPS_PER_ROW == 1u) {
        uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        uint32_t lane = threadIdx.x & 31u;
        uint32_t row0 = warp_id * 2u;
        if (row0 >= rows) {
            return;
        }
        uint32_t row1 = row0 + 1u;
        bool has_row1 = (row1 < rows);

        const uint8_t* rb0 = blocks + static_cast<size_t>(row0) * blocks_per_row * 144u;
        const uint8_t* rb1 = has_row1 ? (rb0 + static_cast<size_t>(blocks_per_row) * 144u) : rb0;
        const float4* x4 = reinterpret_cast<const float4*>(x);

        uint32_t il = lane >> 3;
        uint32_t g = lane & 7u;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (uint32_t blk = 0u; blk < blocks_per_row; ++blk) {
            uint32_t x4_base = blk * 64u + il * 16u + g;
            float4 xv0 = __ldg(x4 + x4_base);
            float4 xv1 = __ldg(x4 + x4_base + 8u);
            float sum_x0 = (xv0.x + xv0.y) + (xv0.z + xv0.w);
            float sum_x1 = (xv1.x + xv1.y) + (xv1.z + xv1.w);

            const uint8_t* b0 = rb0 + static_cast<size_t>(blk) * 144u;
            uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(b0));
            float d0 = half_bits_to_f32(static_cast<uint16_t>(hdr0.x & 0xFFFFu));
            float dmin0 = half_bits_to_f32(static_cast<uint16_t>(hdr0.x >> 16));
            float sc0_a, m0_a, sc0_b, m0_b;
            q4k_unpack_pair_scales(hdr0, il, sc0_a, m0_a, sc0_b, m0_b);
            uint32_t q4_0 = __ldg(reinterpret_cast<const uint32_t*>(b0 + 16u + lane * 4u));

            float qx0_a = fmaf(u4_to_f32_fast(q4_0), xv0.x,
                          fmaf(u4_to_f32_fast(q4_0 >> 8), xv0.y,
                          fmaf(u4_to_f32_fast(q4_0 >> 16), xv0.z,
                               u4_to_f32_fast(q4_0 >> 24) * xv0.w)));
            float qx0_b = fmaf(u4_to_f32_fast(q4_0 >> 4), xv1.x,
                          fmaf(u4_to_f32_fast(q4_0 >> 12), xv1.y,
                          fmaf(u4_to_f32_fast(q4_0 >> 20), xv1.z,
                               u4_to_f32_fast(q4_0 >> 28) * xv1.w)));
            acc0 = fmaf(d0 * sc0_a, qx0_a, fmaf(-dmin0 * m0_a, sum_x0,
                   fmaf(d0 * sc0_b, qx0_b, fmaf(-dmin0 * m0_b, sum_x1, acc0))));

            if (has_row1) {
                const uint8_t* b1 = rb1 + static_cast<size_t>(blk) * 144u;
                uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(b1));
                float d1 = half_bits_to_f32(static_cast<uint16_t>(hdr1.x & 0xFFFFu));
                float dmin1 = half_bits_to_f32(static_cast<uint16_t>(hdr1.x >> 16));
                float sc1_a, m1_a, sc1_b, m1_b;
                q4k_unpack_pair_scales(hdr1, il, sc1_a, m1_a, sc1_b, m1_b);
                uint32_t q4_1 = __ldg(reinterpret_cast<const uint32_t*>(b1 + 16u + lane * 4u));

                float qx1_a = fmaf(u4_to_f32_fast(q4_1), xv0.x,
                              fmaf(u4_to_f32_fast(q4_1 >> 8), xv0.y,
                              fmaf(u4_to_f32_fast(q4_1 >> 16), xv0.z,
                                   u4_to_f32_fast(q4_1 >> 24) * xv0.w)));
                float qx1_b = fmaf(u4_to_f32_fast(q4_1 >> 4), xv1.x,
                              fmaf(u4_to_f32_fast(q4_1 >> 12), xv1.y,
                              fmaf(u4_to_f32_fast(q4_1 >> 20), xv1.z,
                                   u4_to_f32_fast(q4_1 >> 28) * xv1.w)));
                acc1 = fmaf(d1 * sc1_a, qx1_a, fmaf(-dmin1 * m1_a, sum_x0,
                       fmaf(d1 * sc1_b, qx1_b, fmaf(-dmin1 * m1_b, sum_x1, acc1))));
            }
        }

        acc0 = warp_reduce_sum(acc0);
        if (has_row1) {
            acc1 = warp_reduce_sum(acc1);
        }
        if (lane == 0u) {
            y[row0] = acc0;
            if (has_row1) {
                y[row1] = acc1;
            }
        }
    } else {
        constexpr uint32_t ROWS_PER_BLOCK = 4u / WARPS_PER_ROW;
        __shared__ float warp_acc[4];
        uint32_t tid = threadIdx.x;
        uint32_t warp_id = tid >> 5;
        uint32_t lane = tid & 31u;
        uint32_t local_row = warp_id / WARPS_PER_ROW;
        uint32_t local_warp = warp_id % WARPS_PER_ROW;
        uint32_t row = blockIdx.x * ROWS_PER_BLOCK + local_row;

        float acc = 0.0f;
        if (row < rows) {
            const uint8_t* rb = blocks + static_cast<size_t>(row) * blocks_per_row * 144u;
            const float4* x4 = reinterpret_cast<const float4*>(x);
            uint32_t il = lane >> 3;
            uint32_t g = lane & 7u;

            for (uint32_t blk = local_warp; blk < blocks_per_row; blk += WARPS_PER_ROW) {
                uint32_t x4_base = blk * 64u + il * 16u + g;
                float4 xv0 = __ldg(x4 + x4_base);
                float4 xv1 = __ldg(x4 + x4_base + 8u);
                float sum_x0 = (xv0.x + xv0.y) + (xv0.z + xv0.w);
                float sum_x1 = (xv1.x + xv1.y) + (xv1.z + xv1.w);

                const uint8_t* b = rb + static_cast<size_t>(blk) * 144u;
                uint4 hdr = __ldg(reinterpret_cast<const uint4*>(b));
                float d = half_bits_to_f32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
                float dmin = half_bits_to_f32(static_cast<uint16_t>(hdr.x >> 16));
                float sc_a, m_a, sc_b, m_b;
                q4k_unpack_pair_scales(hdr, il, sc_a, m_a, sc_b, m_b);
                uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(b + 16u + lane * 4u));

                float qx_a = fmaf(u4_to_f32_fast(q4), xv0.x,
                             fmaf(u4_to_f32_fast(q4 >> 8), xv0.y,
                             fmaf(u4_to_f32_fast(q4 >> 16), xv0.z,
                                  u4_to_f32_fast(q4 >> 24) * xv0.w)));
                float qx_b = fmaf(u4_to_f32_fast(q4 >> 4), xv1.x,
                             fmaf(u4_to_f32_fast(q4 >> 12), xv1.y,
                             fmaf(u4_to_f32_fast(q4 >> 20), xv1.z,
                                  u4_to_f32_fast(q4 >> 28) * xv1.w)));
                acc = fmaf(d * sc_a, qx_a, fmaf(-dmin * m_a, sum_x0,
                      fmaf(d * sc_b, qx_b, fmaf(-dmin * m_b, sum_x1, acc))));
            }
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            warp_acc[warp_id] = acc;
        }
        __syncthreads();

        if (row < rows && local_warp == 0u && lane == 0u) {
            float total = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < WARPS_PER_ROW; ++w) {
                total += warp_acc[warp_id + w];
            }
            y[row] = total;
        }
    }
}

template <uint32_t WARPS_PER_ROW>
__global__ void athanor_q8_0_gemv_f32_kernel(
    const uint8_t* __restrict__ blocks,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t blocks_per_row
) {
    if constexpr (WARPS_PER_ROW == 1u) {
        uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        uint32_t lane = threadIdx.x & 31u;
        uint32_t row0 = warp_id * 2u;
        if (row0 >= rows) {
            return;
        }
        uint32_t row1 = row0 + 1u;
        bool has_row1 = (row1 < rows);

        const uint8_t* rb0 = blocks + static_cast<size_t>(row0) * blocks_per_row * 34u;
        const uint8_t* rb1 = has_row1 ? (rb0 + static_cast<size_t>(blocks_per_row) * 34u) : rb0;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t blk = 0u; blk < blocks_per_row; ++blk) {
            float xv = __ldg(x + blk * 32u + lane);
            const uint8_t* b0 = rb0 + static_cast<size_t>(blk) * 34u;
            uint16_t d0_bits = static_cast<uint16_t>(__ldg(&b0[0])) |
                               (static_cast<uint16_t>(__ldg(&b0[1])) << 8);
            float d0 = half_bits_to_f32(d0_bits);
            float q0 = i8_to_f32_fast(static_cast<int8_t>(__ldg(&b0[2u + lane])));
            acc0 = fmaf(d0 * q0, xv, acc0);

            if (has_row1) {
                const uint8_t* b1 = rb1 + static_cast<size_t>(blk) * 34u;
                uint16_t d1_bits = static_cast<uint16_t>(__ldg(&b1[0])) |
                                   (static_cast<uint16_t>(__ldg(&b1[1])) << 8);
                float d1 = half_bits_to_f32(d1_bits);
                float q1 = i8_to_f32_fast(static_cast<int8_t>(__ldg(&b1[2u + lane])));
                acc1 = fmaf(d1 * q1, xv, acc1);
            }
        }

        acc0 = warp_reduce_sum(acc0);
        if (has_row1) {
            acc1 = warp_reduce_sum(acc1);
        }
        if (lane == 0u) {
            y[row0] = acc0;
            if (has_row1) {
                y[row1] = acc1;
            }
        }
    } else {
        constexpr uint32_t ROWS_PER_BLOCK = 4u / WARPS_PER_ROW;
        __shared__ float warp_acc[4];
        uint32_t tid = threadIdx.x;
        uint32_t warp_id = tid >> 5;
        uint32_t lane = tid & 31u;
        uint32_t local_row = warp_id / WARPS_PER_ROW;
        uint32_t local_warp = warp_id % WARPS_PER_ROW;
        uint32_t row = blockIdx.x * ROWS_PER_BLOCK + local_row;

        float acc = 0.0f;
        if (row < rows) {
            const uint8_t* rb = blocks + static_cast<size_t>(row) * blocks_per_row * 34u;
            for (uint32_t blk = local_warp; blk < blocks_per_row; blk += WARPS_PER_ROW) {
                float xv = __ldg(x + blk * 32u + lane);
                const uint8_t* b = rb + static_cast<size_t>(blk) * 34u;
                uint16_t d_bits = static_cast<uint16_t>(__ldg(&b[0])) |
                                  (static_cast<uint16_t>(__ldg(&b[1])) << 8);
                float d = half_bits_to_f32(d_bits);
                float q = i8_to_f32_fast(static_cast<int8_t>(__ldg(&b[2u + lane])));
                acc = fmaf(d * q, xv, acc);
            }
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            warp_acc[warp_id] = acc;
        }
        __syncthreads();

        if (row < rows && local_warp == 0u && lane == 0u) {
            float total = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < WARPS_PER_ROW; ++w) {
                total += warp_acc[warp_id + w];
            }
            y[row] = total;
        }
    }
}

// Safe byte-aligned Q6_K GEMV (210-byte stride is 2-byte aligned) with zero-I2F decoding.
template <uint32_t WARPS_PER_ROW>
__global__ void athanor_q6k_gemv_f32_kernel(
    const uint8_t* __restrict__ blocks,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t blocks_per_row
) {
    if constexpr (WARPS_PER_ROW == 1u) {
        uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        uint32_t lane = threadIdx.x & 31u;
        uint32_t row0 = warp_id * 2u;
        if (row0 >= rows) {
            return;
        }
        uint32_t row1 = row0 + 1u;
        bool has_row1 = (row1 < rows);

        const uint8_t* rb0 = blocks + static_cast<size_t>(row0) * blocks_per_row * 210u;
        const uint8_t* rb1 = has_row1 ? (rb0 + static_cast<size_t>(blocks_per_row) * 210u) : rb0;
        uint32_t is = lane >> 4;

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (uint32_t blk = 0u; blk < blocks_per_row; ++blk) {
            const uint8_t* b0 = rb0 + static_cast<size_t>(blk) * 210u;
            float d0 = half_bits_to_f32(
                static_cast<uint16_t>(__ldg(&b0[208])) | (static_cast<uint16_t>(__ldg(&b0[209])) << 8));
            const uint8_t* b1 = has_row1 ? (rb1 + static_cast<size_t>(blk) * 210u) : b0;
            float d1 = has_row1
                ? half_bits_to_f32(
                    static_cast<uint16_t>(__ldg(&b1[208])) | (static_cast<uint16_t>(__ldg(&b1[209])) << 8))
                : 0.0f;

            for (uint32_t n = 0u; n < 2u; ++n) {
                uint32_t col_base = blk * 256u + n * 128u + lane;
                float xv0 = __ldg(x + col_base);
                float xv1 = __ldg(x + col_base + 32u);
                float xv2 = __ldg(x + col_base + 64u);
                float xv3 = __ldg(x + col_base + 96u);

                const uint8_t* ql0 = b0 + n * 64u;
                const uint8_t* qh0 = b0 + 128u + n * 32u;
                const int8_t* sc0 = reinterpret_cast<const int8_t*>(b0 + 192u + n * 8u);
                uint32_t l0 = __ldg(&ql0[lane]);
                uint32_t l1 = __ldg(&ql0[lane + 32u]);
                uint32_t h0 = __ldg(&qh0[lane]);
                float q1_0 = q6_to_f32_fast((l0 & 0x0Fu) | ((h0 & 0x03u) << 4));
                float q2_0 = q6_to_f32_fast((l1 & 0x0Fu) | (((h0 >> 2) & 0x03u) << 4));
                float q3_0 = q6_to_f32_fast((l0 >> 4) | (((h0 >> 4) & 0x03u) << 4));
                float q4_0 = q6_to_f32_fast((l1 >> 4) | (((h0 >> 6) & 0x03u) << 4));
                float s0 = fmaf(i8_to_f32_fast(__ldg(&sc0[is])) * q1_0, xv0,
                           fmaf(i8_to_f32_fast(__ldg(&sc0[is + 2u])) * q2_0, xv1,
                           fmaf(i8_to_f32_fast(__ldg(&sc0[is + 4u])) * q3_0, xv2,
                                i8_to_f32_fast(__ldg(&sc0[is + 6u])) * q4_0 * xv3)));
                acc0 = fmaf(d0, s0, acc0);

                if (has_row1) {
                    const uint8_t* ql1 = b1 + n * 64u;
                    const uint8_t* qh1 = b1 + 128u + n * 32u;
                    const int8_t* sc1 = reinterpret_cast<const int8_t*>(b1 + 192u + n * 8u);
                    uint32_t r_l0 = __ldg(&ql1[lane]);
                    uint32_t r_l1 = __ldg(&ql1[lane + 32u]);
                    uint32_t r_h0 = __ldg(&qh1[lane]);
                    float q1_1 = q6_to_f32_fast((r_l0 & 0x0Fu) | ((r_h0 & 0x03u) << 4));
                    float q2_1 = q6_to_f32_fast((r_l1 & 0x0Fu) | (((r_h0 >> 2) & 0x03u) << 4));
                    float q3_1 = q6_to_f32_fast((r_l0 >> 4) | (((r_h0 >> 4) & 0x03u) << 4));
                    float q4_1 = q6_to_f32_fast((r_l1 >> 4) | (((r_h0 >> 6) & 0x03u) << 4));
                    float s1 = fmaf(i8_to_f32_fast(__ldg(&sc1[is])) * q1_1, xv0,
                               fmaf(i8_to_f32_fast(__ldg(&sc1[is + 2u])) * q2_1, xv1,
                               fmaf(i8_to_f32_fast(__ldg(&sc1[is + 4u])) * q3_1, xv2,
                                    i8_to_f32_fast(__ldg(&sc1[is + 6u])) * q4_1 * xv3)));
                    acc1 = fmaf(d1, s1, acc1);
                }
            }
        }

        acc0 = warp_reduce_sum(acc0);
        if (has_row1) {
            acc1 = warp_reduce_sum(acc1);
        }
        if (lane == 0u) {
            y[row0] = acc0;
            if (has_row1) {
                y[row1] = acc1;
            }
        }
    } else {
        constexpr uint32_t ROWS_PER_BLOCK = 4u / WARPS_PER_ROW;
        __shared__ float warp_acc[4];
        uint32_t tid = threadIdx.x;
        uint32_t warp_id = tid >> 5;
        uint32_t lane = tid & 31u;
        uint32_t local_row = warp_id / WARPS_PER_ROW;
        uint32_t local_warp = warp_id % WARPS_PER_ROW;
        uint32_t row = blockIdx.x * ROWS_PER_BLOCK + local_row;

        float acc = 0.0f;
        if (row < rows) {
            const uint8_t* rb = blocks + static_cast<size_t>(row) * blocks_per_row * 210u;
            uint32_t is = lane >> 4;
            for (uint32_t blk = local_warp; blk < blocks_per_row; blk += WARPS_PER_ROW) {
                const uint8_t* b = rb + static_cast<size_t>(blk) * 210u;
                float d = half_bits_to_f32(
                    static_cast<uint16_t>(__ldg(&b[208])) | (static_cast<uint16_t>(__ldg(&b[209])) << 8));
                for (uint32_t n = 0u; n < 2u; ++n) {
                    uint32_t col_base = blk * 256u + n * 128u + lane;
                    float xv0 = __ldg(x + col_base);
                    float xv1 = __ldg(x + col_base + 32u);
                    float xv2 = __ldg(x + col_base + 64u);
                    float xv3 = __ldg(x + col_base + 96u);

                    const uint8_t* ql = b + n * 64u;
                    const uint8_t* qh = b + 128u + n * 32u;
                    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192u + n * 8u);
                    uint32_t l0 = __ldg(&ql[lane]);
                    uint32_t l1 = __ldg(&ql[lane + 32u]);
                    uint32_t h0 = __ldg(&qh[lane]);
                    float q1 = q6_to_f32_fast((l0 & 0x0Fu) | ((h0 & 0x03u) << 4));
                    float q2 = q6_to_f32_fast((l1 & 0x0Fu) | (((h0 >> 2) & 0x03u) << 4));
                    float q3 = q6_to_f32_fast((l0 >> 4) | (((h0 >> 4) & 0x03u) << 4));
                    float q4 = q6_to_f32_fast((l1 >> 4) | (((h0 >> 6) & 0x03u) << 4));
                    float s = fmaf(i8_to_f32_fast(__ldg(&sc[is])) * q1, xv0,
                              fmaf(i8_to_f32_fast(__ldg(&sc[is + 2u])) * q2, xv1,
                              fmaf(i8_to_f32_fast(__ldg(&sc[is + 4u])) * q3, xv2,
                                   i8_to_f32_fast(__ldg(&sc[is + 6u])) * q4 * xv3)));
                    acc = fmaf(d, s, acc);
                }
            }
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            warp_acc[warp_id] = acc;
        }
        __syncthreads();

        if (row < rows && local_warp == 0u && lane == 0u) {
            float total = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < WARPS_PER_ROW; ++w) {
                total += warp_acc[warp_id + w];
            }
            y[row] = total;
        }
    }
}

template <uint32_t WARPS_PER_ROW>
__global__ void athanor_f32_gemv_f32_kernel(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols
) {
    bool vec4_ok = ((cols & 3u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u);

    if constexpr (WARPS_PER_ROW == 1u) {
        uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        uint32_t lane = threadIdx.x & 31u;
        uint32_t row0 = warp_id * 2u;
        if (row0 >= rows) {
            return;
        }
        uint32_t row1 = row0 + 1u;
        bool has_row1 = (row1 < rows);
        const float* r0 = w + static_cast<size_t>(row0) * cols;
        const float* r1 = has_row1 ? (r0 + cols) : r0;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (vec4_ok) {
            uint32_t n4 = cols >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(x);
            const float4* w0_4 = reinterpret_cast<const float4*>(r0);
            const float4* w1_4 = reinterpret_cast<const float4*>(r1);
            for (uint32_t c = lane; c < n4; c += 32u) {
                float4 xv = __ldg(x4 + c);
                float4 v0 = __ldg(w0_4 + c);
                acc0 = fmaf(v0.x, xv.x, fmaf(v0.y, xv.y, fmaf(v0.z, xv.z, fmaf(v0.w, xv.w, acc0))));
                if (has_row1) {
                    float4 v1 = __ldg(w1_4 + c);
                    acc1 = fmaf(v1.x, xv.x, fmaf(v1.y, xv.y, fmaf(v1.z, xv.z, fmaf(v1.w, xv.w, acc1))));
                }
            }
        } else {
            for (uint32_t c = lane; c < cols; c += 32u) {
                float xv = __ldg(x + c);
                acc0 = fmaf(__ldg(r0 + c), xv, acc0);
                if (has_row1) {
                    acc1 = fmaf(__ldg(r1 + c), xv, acc1);
                }
            }
        }

        acc0 = warp_reduce_sum(acc0);
        if (has_row1) {
            acc1 = warp_reduce_sum(acc1);
        }
        if (lane == 0u) {
            y[row0] = acc0;
            if (has_row1) {
                y[row1] = acc1;
            }
        }
    } else {
        constexpr uint32_t ROWS_PER_BLOCK = 4u / WARPS_PER_ROW;
        __shared__ float warp_acc[4];
        uint32_t tid = threadIdx.x;
        uint32_t warp_id = tid >> 5;
        uint32_t lane = tid & 31u;
        uint32_t local_row = warp_id / WARPS_PER_ROW;
        uint32_t local_warp = warp_id % WARPS_PER_ROW;
        uint32_t row = blockIdx.x * ROWS_PER_BLOCK + local_row;

        float acc = 0.0f;
        if (row < rows) {
            const float* r = w + static_cast<size_t>(row) * cols;
            if (vec4_ok) {
                uint32_t n4 = cols >> 2;
                const float4* x4 = reinterpret_cast<const float4*>(x);
                const float4* w4 = reinterpret_cast<const float4*>(r);
                for (uint32_t c = local_warp * 32u + lane; c < n4; c += WARPS_PER_ROW * 32u) {
                    float4 xv = __ldg(x4 + c);
                    float4 v = __ldg(w4 + c);
                    acc = fmaf(v.x, xv.x, fmaf(v.y, xv.y, fmaf(v.z, xv.z, fmaf(v.w, xv.w, acc))));
                }
            } else {
                for (uint32_t c = local_warp * 32u + lane; c < cols; c += WARPS_PER_ROW * 32u) {
                    acc = fmaf(__ldg(r + c), __ldg(x + c), acc);
                }
            }
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            warp_acc[warp_id] = acc;
        }
        __syncthreads();

        if (row < rows && local_warp == 0u && lane == 0u) {
            float total = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < WARPS_PER_ROW; ++k) {
                total += warp_acc[warp_id + k];
            }
            y[row] = total;
        }
    }
}

template <uint32_t WARPS_PER_ROW>
__global__ void athanor_f16_gemv_f32_kernel(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols
) {
    bool vec8_ok = ((cols & 7u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u);
    bool vec4_ok = ((cols & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);

    if constexpr (WARPS_PER_ROW == 1u) {
        uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        uint32_t lane = threadIdx.x & 31u;
        uint32_t row0 = warp_id * 2u;
        if (row0 >= rows) {
            return;
        }
        uint32_t row1 = row0 + 1u;
        bool has_row1 = (row1 < rows);
        const uint16_t* r0 = w + static_cast<size_t>(row0) * cols;
        const uint16_t* r1 = has_row1 ? (r0 + cols) : r0;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (vec8_ok) {
            uint32_t n8 = cols >> 3;
            const float4* x4 = reinterpret_cast<const float4*>(x);
            const uint4* w0_8 = reinterpret_cast<const uint4*>(r0);
            const uint4* w1_8 = reinterpret_cast<const uint4*>(r1);
            for (uint32_t c = lane; c < n8; c += 32u) {
                float4 xv0 = __ldg(x4 + c * 2u);
                float4 xv1 = __ldg(x4 + c * 2u + 1u);
                uint4 p0 = __ldg(w0_8 + c);
                acc0 = fmaf(half_bits_to_f32(p0.x & 0xFFFFu), xv0.x, acc0);
                acc0 = fmaf(half_bits_to_f32(p0.x >> 16), xv0.y, acc0);
                acc0 = fmaf(half_bits_to_f32(p0.y & 0xFFFFu), xv0.z, acc0);
                acc0 = fmaf(half_bits_to_f32(p0.y >> 16), xv0.w, acc0);
                acc0 = fmaf(half_bits_to_f32(p0.z & 0xFFFFu), xv1.x, acc0);
                acc0 = fmaf(half_bits_to_f32(p0.z >> 16), xv1.y, acc0);
                acc0 = fmaf(half_bits_to_f32(p0.w & 0xFFFFu), xv1.z, acc0);
                acc0 = fmaf(half_bits_to_f32(p0.w >> 16), xv1.w, acc0);
                if (has_row1) {
                    uint4 p1 = __ldg(w1_8 + c);
                    acc1 = fmaf(half_bits_to_f32(p1.x & 0xFFFFu), xv0.x, acc1);
                    acc1 = fmaf(half_bits_to_f32(p1.x >> 16), xv0.y, acc1);
                    acc1 = fmaf(half_bits_to_f32(p1.y & 0xFFFFu), xv0.z, acc1);
                    acc1 = fmaf(half_bits_to_f32(p1.y >> 16), xv0.w, acc1);
                    acc1 = fmaf(half_bits_to_f32(p1.z & 0xFFFFu), xv1.x, acc1);
                    acc1 = fmaf(half_bits_to_f32(p1.z >> 16), xv1.y, acc1);
                    acc1 = fmaf(half_bits_to_f32(p1.w & 0xFFFFu), xv1.z, acc1);
                    acc1 = fmaf(half_bits_to_f32(p1.w >> 16), xv1.w, acc1);
                }
            }
        } else if (vec4_ok) {
            uint32_t n4 = cols >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(x);
            const uint2* w0_2 = reinterpret_cast<const uint2*>(r0);
            const uint2* w1_2 = reinterpret_cast<const uint2*>(r1);
            for (uint32_t c = lane; c < n4; c += 32u) {
                float4 xv = __ldg(x4 + c);
                uint2 p0 = __ldg(w0_2 + c);
                acc0 = fmaf(half_bits_to_f32(p0.x & 0xFFFFu), xv.x, acc0);
                acc0 = fmaf(half_bits_to_f32(p0.x >> 16), xv.y, acc0);
                acc0 = fmaf(half_bits_to_f32(p0.y & 0xFFFFu), xv.z, acc0);
                acc0 = fmaf(half_bits_to_f32(p0.y >> 16), xv.w, acc0);
                if (has_row1) {
                    uint2 p1 = __ldg(w1_2 + c);
                    acc1 = fmaf(half_bits_to_f32(p1.x & 0xFFFFu), xv.x, acc1);
                    acc1 = fmaf(half_bits_to_f32(p1.x >> 16), xv.y, acc1);
                    acc1 = fmaf(half_bits_to_f32(p1.y & 0xFFFFu), xv.z, acc1);
                    acc1 = fmaf(half_bits_to_f32(p1.y >> 16), xv.w, acc1);
                }
            }
        } else {
            for (uint32_t c = lane; c < cols; c += 32u) {
                float xv = __ldg(x + c);
                acc0 = fmaf(half_bits_to_f32(__ldg(r0 + c)), xv, acc0);
                if (has_row1) {
                    acc1 = fmaf(half_bits_to_f32(__ldg(r1 + c)), xv, acc1);
                }
            }
        }

        acc0 = warp_reduce_sum(acc0);
        if (has_row1) {
            acc1 = warp_reduce_sum(acc1);
        }
        if (lane == 0u) {
            y[row0] = acc0;
            if (has_row1) {
                y[row1] = acc1;
            }
        }
    } else {
        constexpr uint32_t ROWS_PER_BLOCK = 4u / WARPS_PER_ROW;
        __shared__ float warp_acc[4];
        uint32_t tid = threadIdx.x;
        uint32_t warp_id = tid >> 5;
        uint32_t lane = tid & 31u;
        uint32_t local_row = warp_id / WARPS_PER_ROW;
        uint32_t local_warp = warp_id % WARPS_PER_ROW;
        uint32_t row = blockIdx.x * ROWS_PER_BLOCK + local_row;

        float acc = 0.0f;
        if (row < rows) {
            const uint16_t* r = w + static_cast<size_t>(row) * cols;
            if (vec8_ok) {
                uint32_t n8 = cols >> 3;
                const float4* x4 = reinterpret_cast<const float4*>(x);
                const uint4* w8 = reinterpret_cast<const uint4*>(r);
                for (uint32_t c = local_warp * 32u + lane; c < n8; c += WARPS_PER_ROW * 32u) {
                    float4 xv0 = __ldg(x4 + c * 2u);
                    float4 xv1 = __ldg(x4 + c * 2u + 1u);
                    uint4 p = __ldg(w8 + c);
                    acc = fmaf(half_bits_to_f32(p.x & 0xFFFFu), xv0.x, acc);
                    acc = fmaf(half_bits_to_f32(p.x >> 16), xv0.y, acc);
                    acc = fmaf(half_bits_to_f32(p.y & 0xFFFFu), xv0.z, acc);
                    acc = fmaf(half_bits_to_f32(p.y >> 16), xv0.w, acc);
                    acc = fmaf(half_bits_to_f32(p.z & 0xFFFFu), xv1.x, acc);
                    acc = fmaf(half_bits_to_f32(p.z >> 16), xv1.y, acc);
                    acc = fmaf(half_bits_to_f32(p.w & 0xFFFFu), xv1.z, acc);
                    acc = fmaf(half_bits_to_f32(p.w >> 16), xv1.w, acc);
                }
            } else if (vec4_ok) {
                uint32_t n4 = cols >> 2;
                const float4* x4 = reinterpret_cast<const float4*>(x);
                const uint2* w2 = reinterpret_cast<const uint2*>(r);
                for (uint32_t c = local_warp * 32u + lane; c < n4; c += WARPS_PER_ROW * 32u) {
                    float4 xv = __ldg(x4 + c);
                    uint2 p = __ldg(w2 + c);
                    acc = fmaf(half_bits_to_f32(p.x & 0xFFFFu), xv.x, acc);
                    acc = fmaf(half_bits_to_f32(p.x >> 16), xv.y, acc);
                    acc = fmaf(half_bits_to_f32(p.y & 0xFFFFu), xv.z, acc);
                    acc = fmaf(half_bits_to_f32(p.y >> 16), xv.w, acc);
                }
            } else {
                for (uint32_t c = local_warp * 32u + lane; c < cols; c += WARPS_PER_ROW * 32u) {
                    acc = fmaf(half_bits_to_f32(__ldg(r + c)), __ldg(x + c), acc);
                }
            }
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            warp_acc[warp_id] = acc;
        }
        __syncthreads();

        if (row < rows && local_warp == 0u && lane == 0u) {
            float total = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < WARPS_PER_ROW; ++k) {
                total += warp_acc[warp_id + k];
            }
            y[row] = total;
        }
    }
}

template <uint32_t WARPS_PER_ROW>
__global__ void athanor_bf16_gemv_f32_kernel(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t cols
) {
    bool vec8_ok = ((cols & 7u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) & 15u) == 0u);
    bool vec4_ok = ((cols & 3u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u);

    if constexpr (WARPS_PER_ROW == 1u) {
        uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        uint32_t lane = threadIdx.x & 31u;
        uint32_t row0 = warp_id * 2u;
        if (row0 >= rows) {
            return;
        }
        uint32_t row1 = row0 + 1u;
        bool has_row1 = (row1 < rows);
        const uint16_t* r0 = w + static_cast<size_t>(row0) * cols;
        const uint16_t* r1 = has_row1 ? (r0 + cols) : r0;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (vec8_ok) {
            uint32_t n8 = cols >> 3;
            const float4* x4 = reinterpret_cast<const float4*>(x);
            const uint4* w0_8 = reinterpret_cast<const uint4*>(r0);
            const uint4* w1_8 = reinterpret_cast<const uint4*>(r1);
            for (uint32_t c = lane; c < n8; c += 32u) {
                float4 xv0 = __ldg(x4 + c * 2u);
                float4 xv1 = __ldg(x4 + c * 2u + 1u);
                uint4 p0 = __ldg(w0_8 + c);
                acc0 = fmaf(__uint_as_float((p0.x & 0xFFFFu) << 16), xv0.x, acc0);
                acc0 = fmaf(__uint_as_float(p0.x & 0xFFFF0000u), xv0.y, acc0);
                acc0 = fmaf(__uint_as_float((p0.y & 0xFFFFu) << 16), xv0.z, acc0);
                acc0 = fmaf(__uint_as_float(p0.y & 0xFFFF0000u), xv0.w, acc0);
                acc0 = fmaf(__uint_as_float((p0.z & 0xFFFFu) << 16), xv1.x, acc0);
                acc0 = fmaf(__uint_as_float(p0.z & 0xFFFF0000u), xv1.y, acc0);
                acc0 = fmaf(__uint_as_float((p0.w & 0xFFFFu) << 16), xv1.z, acc0);
                acc0 = fmaf(__uint_as_float(p0.w & 0xFFFF0000u), xv1.w, acc0);
                if (has_row1) {
                    uint4 p1 = __ldg(w1_8 + c);
                    acc1 = fmaf(__uint_as_float((p1.x & 0xFFFFu) << 16), xv0.x, acc1);
                    acc1 = fmaf(__uint_as_float(p1.x & 0xFFFF0000u), xv0.y, acc1);
                    acc1 = fmaf(__uint_as_float((p1.y & 0xFFFFu) << 16), xv0.z, acc1);
                    acc1 = fmaf(__uint_as_float(p1.y & 0xFFFF0000u), xv0.w, acc1);
                    acc1 = fmaf(__uint_as_float((p1.z & 0xFFFFu) << 16), xv1.x, acc1);
                    acc1 = fmaf(__uint_as_float(p1.z & 0xFFFF0000u), xv1.y, acc1);
                    acc1 = fmaf(__uint_as_float((p1.w & 0xFFFFu) << 16), xv1.z, acc1);
                    acc1 = fmaf(__uint_as_float(p1.w & 0xFFFF0000u), xv1.w, acc1);
                }
            }
        } else if (vec4_ok) {
            uint32_t n4 = cols >> 2;
            const float4* x4 = reinterpret_cast<const float4*>(x);
            const uint2* w0_2 = reinterpret_cast<const uint2*>(r0);
            const uint2* w1_2 = reinterpret_cast<const uint2*>(r1);
            for (uint32_t c = lane; c < n4; c += 32u) {
                float4 xv = __ldg(x4 + c);
                uint2 p0 = __ldg(w0_2 + c);
                acc0 = fmaf(__uint_as_float((p0.x & 0xFFFFu) << 16), xv.x, acc0);
                acc0 = fmaf(__uint_as_float(p0.x & 0xFFFF0000u), xv.y, acc0);
                acc0 = fmaf(__uint_as_float((p0.y & 0xFFFFu) << 16), xv.z, acc0);
                acc0 = fmaf(__uint_as_float(p0.y & 0xFFFF0000u), xv.w, acc0);
                if (has_row1) {
                    uint2 p1 = __ldg(w1_2 + c);
                    acc1 = fmaf(__uint_as_float((p1.x & 0xFFFFu) << 16), xv.x, acc1);
                    acc1 = fmaf(__uint_as_float(p1.x & 0xFFFF0000u), xv.y, acc1);
                    acc1 = fmaf(__uint_as_float((p1.y & 0xFFFFu) << 16), xv.z, acc1);
                    acc1 = fmaf(__uint_as_float(p1.y & 0xFFFF0000u), xv.w, acc1);
                }
            }
        } else {
            for (uint32_t c = lane; c < cols; c += 32u) {
                float xv = __ldg(x + c);
                acc0 = fmaf(bf16_bits_to_f32(__ldg(r0 + c)), xv, acc0);
                if (has_row1) {
                    acc1 = fmaf(bf16_bits_to_f32(__ldg(r1 + c)), xv, acc1);
                }
            }
        }

        acc0 = warp_reduce_sum(acc0);
        if (has_row1) {
            acc1 = warp_reduce_sum(acc1);
        }
        if (lane == 0u) {
            y[row0] = acc0;
            if (has_row1) {
                y[row1] = acc1;
            }
        }
    } else {
        constexpr uint32_t ROWS_PER_BLOCK = 4u / WARPS_PER_ROW;
        __shared__ float warp_acc[4];
        uint32_t tid = threadIdx.x;
        uint32_t warp_id = tid >> 5;
        uint32_t lane = tid & 31u;
        uint32_t local_row = warp_id / WARPS_PER_ROW;
        uint32_t local_warp = warp_id % WARPS_PER_ROW;
        uint32_t row = blockIdx.x * ROWS_PER_BLOCK + local_row;

        float acc = 0.0f;
        if (row < rows) {
            const uint16_t* r = w + static_cast<size_t>(row) * cols;
            if (vec8_ok) {
                uint32_t n8 = cols >> 3;
                const float4* x4 = reinterpret_cast<const float4*>(x);
                const uint4* w8 = reinterpret_cast<const uint4*>(r);
                for (uint32_t c = local_warp * 32u + lane; c < n8; c += WARPS_PER_ROW * 32u) {
                    float4 xv0 = __ldg(x4 + c * 2u);
                    float4 xv1 = __ldg(x4 + c * 2u + 1u);
                    uint4 p = __ldg(w8 + c);
                    acc = fmaf(__uint_as_float((p.x & 0xFFFFu) << 16), xv0.x, acc);
                    acc = fmaf(__uint_as_float(p.x & 0xFFFF0000u), xv0.y, acc);
                    acc = fmaf(__uint_as_float((p.y & 0xFFFFu) << 16), xv0.z, acc);
                    acc = fmaf(__uint_as_float(p.y & 0xFFFF0000u), xv0.w, acc);
                    acc = fmaf(__uint_as_float((p.z & 0xFFFFu) << 16), xv1.x, acc);
                    acc = fmaf(__uint_as_float(p.z & 0xFFFF0000u), xv1.y, acc);
                    acc = fmaf(__uint_as_float((p.w & 0xFFFFu) << 16), xv1.z, acc);
                    acc = fmaf(__uint_as_float(p.w & 0xFFFF0000u), xv1.w, acc);
                }
            } else if (vec4_ok) {
                uint32_t n4 = cols >> 2;
                const float4* x4 = reinterpret_cast<const float4*>(x);
                const uint2* w2 = reinterpret_cast<const uint2*>(r);
                for (uint32_t c = local_warp * 32u + lane; c < n4; c += WARPS_PER_ROW * 32u) {
                    float4 xv = __ldg(x4 + c);
                    uint2 p = __ldg(w2 + c);
                    acc = fmaf(__uint_as_float((p.x & 0xFFFFu) << 16), xv.x, acc);
                    acc = fmaf(__uint_as_float(p.x & 0xFFFF0000u), xv.y, acc);
                    acc = fmaf(__uint_as_float((p.y & 0xFFFFu) << 16), xv.z, acc);
                    acc = fmaf(__uint_as_float(p.y & 0xFFFF0000u), xv.w, acc);
                }
            } else {
                for (uint32_t c = local_warp * 32u + lane; c < cols; c += WARPS_PER_ROW * 32u) {
                    acc = fmaf(bf16_bits_to_f32(__ldg(r + c)), __ldg(x + c), acc);
                }
            }
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0u) {
            warp_acc[warp_id] = acc;
        }
        __syncthreads();

        if (row < rows && local_warp == 0u && lane == 0u) {
            float total = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < WARPS_PER_ROW; ++k) {
                total += warp_acc[warp_id + k];
            }
            y[row] = total;
        }
    }
}

// Single-stage warp-parallel fused decode attention: 8 warps/CTA, zero __syncthreads() in key loop.
__global__ void athanor_fused_decode_attn_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_new,
    const float* __restrict__ v_new,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int32_t* __restrict__ seq_len_ptr,
    float* __restrict__ out,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    uint32_t window,
    uint32_t ring
) {
    __shared__ float smem_o[8 * 256];
    __shared__ float smem_m[8];
    __shared__ float smem_l[8];

    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (h >= num_heads) {
        return;
    }

    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    int32_t seq_i32 = *seq_len_ptr;
    uint32_t seq_len = (seq_i32 > 0) ? static_cast<uint32_t>(seq_i32) : 0u;
    if (seq_len >= max_seq) {
        seq_len = max_seq - 1u;
    }

    uint32_t kv_stride = num_kv_heads * head_dim;
    if (h < num_kv_heads) {
        uint32_t write_pos = (ring > 0u) ? (seq_len % ring) : seq_len;
        size_t dst_off = static_cast<size_t>(write_pos) * kv_stride +
                         static_cast<size_t>(h) * head_dim;
        size_t src_off = static_cast<size_t>(h) * head_dim;
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            k_cache[dst_off + d] = k_new[src_off + d];
            v_cache[dst_off + d] = v_new[src_off + d];
        }
    }

    uint32_t gqa_group = num_heads / num_kv_heads;
    uint32_t kv_h = h / gqa_group;
    uint32_t end_excl = seq_len + 1u;
    uint32_t start = 0u;
    if (window > 0u && end_excl > window) {
        start = end_excl - window;
    } else if (ring > 0u && end_excl > ring) {
        start = end_excl - ring;
    }

    size_t q_head_off = static_cast<size_t>(h) * head_dim;
    size_t kv_head_off = static_cast<size_t>(kv_h) * head_dim;
    float q_reg[8];
    float o_reg[8];
    for (uint32_t u = 0u, d = lane; d < head_dim; ++u, d += 32u) {
        q_reg[u] = q[q_head_off + d];
        o_reg[u] = 0.0f;
    }

    float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    float m_warp = -INFINITY;
    float l_warp = 0.0f;

    for (uint32_t pos = start + warp_id; pos < end_excl; pos += 8u) {
        const float* k_ptr;
        const float* v_ptr;
        if (pos == seq_len) {
            k_ptr = k_new + kv_head_off;
            v_ptr = v_new + kv_head_off;
        } else {
            uint32_t read_pos = (ring > 0u) ? (pos % ring) : pos;
            size_t kv_off = static_cast<size_t>(read_pos) * kv_stride + kv_head_off;
            k_ptr = k_cache + kv_off;
            v_ptr = v_cache + kv_off;
        }

        float dot = 0.0f;
        for (uint32_t u = 0u, d = lane; d < head_dim; ++u, d += 32u) {
            dot = fmaf(q_reg[u], k_ptr[d], dot);
        }
        dot = warp_reduce_sum(dot);

        float score = dot * inv_sqrt_d;
        float m_new = fmaxf(m_warp, score);
        float alpha = (m_warp == -INFINITY) ? 0.0f : expf(m_warp - m_new);
        float p = expf(score - m_new);
        l_warp = l_warp * alpha + p;
        m_warp = m_new;
        for (uint32_t u = 0u, d = lane; d < head_dim; ++u, d += 32u) {
            o_reg[u] = fmaf(p, v_ptr[d], o_reg[u] * alpha);
        }
    }

    for (uint32_t u = 0u, d = lane; d < head_dim; ++u, d += 32u) {
        smem_o[warp_id * 256u + d] = o_reg[u];
    }
    if (lane == 0u) {
        smem_m[warp_id] = m_warp;
        smem_l[warp_id] = l_warp;
    }
    __syncthreads();

    if (tid < head_dim) {
        float m_max = -INFINITY;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (smem_l[w] > 0.0f) {
                m_max = fmaxf(m_max, smem_m[w]);
            }
        }
        float o_tot = 0.0f;
        float l_tot = 0.0f;
        if (m_max != -INFINITY) {
            for (uint32_t w = 0u; w < 8u; ++w) {
                float lw = smem_l[w];
                if (lw > 0.0f) {
                    float scale = expf(smem_m[w] - m_max);
                    l_tot += scale * lw;
                    o_tot = fmaf(scale, smem_o[w * 256u + tid], o_tot);
                }
            }
        }
        out[q_head_off + tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    }
    if (h == 0u && tid == 0u) {
        *seq_len_ptr = static_cast<int32_t>(seq_len + 1u);
    }
}

// Stage 1 Split-KV FlashDecoding: grid(num_heads, num_splits), 4 warps/CTA.
__global__ void athanor_splitkv_attn_stage1_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_new,
    const float* __restrict__ v_new,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const int32_t* __restrict__ seq_len_ptr,
    float* __restrict__ split_scratch,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    uint32_t window,
    uint32_t ring,
    uint32_t num_splits
) {
    __shared__ float smem_o[4 * 256];
    __shared__ float smem_m[4];
    __shared__ float smem_l[4];

    uint32_t h = blockIdx.x;
    uint32_t s = blockIdx.y;
    uint32_t tid = threadIdx.x;
    if (h >= num_heads || s >= num_splits) {
        return;
    }

    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    int32_t seq_i32 = *seq_len_ptr;
    uint32_t seq_len = (seq_i32 > 0) ? static_cast<uint32_t>(seq_i32) : 0u;
    if (seq_len >= max_seq) {
        seq_len = max_seq - 1u;
    }

    uint32_t kv_stride = num_kv_heads * head_dim;
    if (s == 0u && h < num_kv_heads) {
        uint32_t write_pos = (ring > 0u) ? (seq_len % ring) : seq_len;
        size_t dst_off = static_cast<size_t>(write_pos) * kv_stride +
                         static_cast<size_t>(h) * head_dim;
        size_t src_off = static_cast<size_t>(h) * head_dim;
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            k_cache[dst_off + d] = k_new[src_off + d];
            v_cache[dst_off + d] = v_new[src_off + d];
        }
    }

    uint32_t end_excl = seq_len + 1u;
    uint32_t start = 0u;
    if (window > 0u && end_excl > window) {
        start = end_excl - window;
    } else if (ring > 0u && end_excl > ring) {
        start = end_excl - ring;
    }
    uint32_t total_keys = end_excl - start;
    uint32_t chunk = (total_keys + num_splits - 1u) / num_splits;
    uint32_t s_begin = start + s * chunk;
    uint32_t s_end = (s_begin + chunk < end_excl) ? (s_begin + chunk) : end_excl;

    size_t entry_stride = static_cast<size_t>(head_dim) + 2u;
    float* dst_entry = split_scratch + (static_cast<size_t>(h) * num_splits + s) * entry_stride;

    if (s_begin >= s_end) {
        if (tid == 0u) {
            dst_entry[head_dim] = -INFINITY;
            dst_entry[head_dim + 1u] = 0.0f;
        }
        return;
    }

    uint32_t gqa_group = num_heads / num_kv_heads;
    uint32_t kv_h = h / gqa_group;
    size_t q_head_off = static_cast<size_t>(h) * head_dim;
    size_t kv_head_off = static_cast<size_t>(kv_h) * head_dim;

    float q_reg[8];
    float o_reg[8];
    for (uint32_t u = 0u, d = lane; d < head_dim; ++u, d += 32u) {
        q_reg[u] = q[q_head_off + d];
        o_reg[u] = 0.0f;
    }

    float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    float m_warp = -INFINITY;
    float l_warp = 0.0f;

    for (uint32_t pos = s_begin + warp_id; pos < s_end; pos += 4u) {
        const float* k_ptr;
        const float* v_ptr;
        if (pos == seq_len) {
            k_ptr = k_new + kv_head_off;
            v_ptr = v_new + kv_head_off;
        } else {
            uint32_t read_pos = (ring > 0u) ? (pos % ring) : pos;
            size_t kv_off = static_cast<size_t>(read_pos) * kv_stride + kv_head_off;
            k_ptr = k_cache + kv_off;
            v_ptr = v_cache + kv_off;
        }

        float dot = 0.0f;
        for (uint32_t u = 0u, d = lane; d < head_dim; ++u, d += 32u) {
            dot = fmaf(q_reg[u], k_ptr[d], dot);
        }
        dot = warp_reduce_sum(dot);

        float score = dot * inv_sqrt_d;
        float m_new = fmaxf(m_warp, score);
        float alpha = (m_warp == -INFINITY) ? 0.0f : expf(m_warp - m_new);
        float p = expf(score - m_new);
        l_warp = l_warp * alpha + p;
        m_warp = m_new;
        for (uint32_t u = 0u, d = lane; d < head_dim; ++u, d += 32u) {
            o_reg[u] = fmaf(p, v_ptr[d], o_reg[u] * alpha);
        }
    }

    for (uint32_t u = 0u, d = lane; d < head_dim; ++u, d += 32u) {
        smem_o[warp_id * 256u + d] = o_reg[u];
    }
    if (lane == 0u) {
        smem_m[warp_id] = m_warp;
        smem_l[warp_id] = l_warp;
    }
    __syncthreads();

    float m_max = -INFINITY;
    for (uint32_t w = 0u; w < 4u; ++w) {
        if (smem_l[w] > 0.0f) {
            m_max = fmaxf(m_max, smem_m[w]);
        }
    }

    float l_tot = 0.0f;
    float w_scale[4];
    for (uint32_t w = 0u; w < 4u; ++w) {
        float lw = smem_l[w];
        if (lw > 0.0f && m_max != -INFINITY) {
            float sc = expf(smem_m[w] - m_max);
            w_scale[w] = sc;
            l_tot += sc * lw;
        } else {
            w_scale[w] = 0.0f;
        }
    }

    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t w = 0u; w < 4u; ++w) {
            acc = fmaf(w_scale[w], smem_o[w * 256u + d], acc);
        }
        dst_entry[d] = acc;
    }
    if (tid == 0u) {
        dst_entry[head_dim] = m_max;
        dst_entry[head_dim + 1u] = l_tot;
    }
}

// Stage 2 Split-KV FlashDecoding reduction across num_splits -> normalized out + optional seq_len advance.
__global__ void athanor_splitkv_attn_stage2_kernel(
    const float* __restrict__ split_scratch,
    float* __restrict__ out,
    int32_t* __restrict__ seq_len_ptr,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    uint32_t num_splits,
    int32_t advance_seq
) {
    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (h >= num_heads) {
        return;
    }

    size_t entry_stride = static_cast<size_t>(head_dim) + 2u;
    const float* head_entries = split_scratch + static_cast<size_t>(h) * num_splits * entry_stride;

    float m_max = -INFINITY;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        const float* e = head_entries + static_cast<size_t>(s) * entry_stride;
        float ls = e[head_dim + 1u];
        if (ls > 0.0f) {
            m_max = fmaxf(m_max, e[head_dim]);
        }
    }

    float l_global = 0.0f;
    if (m_max != -INFINITY) {
        for (uint32_t s = 0u; s < num_splits; ++s) {
            const float* e = head_entries + static_cast<size_t>(s) * entry_stride;
            float ls = e[head_dim + 1u];
            if (ls > 0.0f) {
                l_global += expf(e[head_dim] - m_max) * ls;
            }
        }
    }

    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    size_t out_head_off = static_cast<size_t>(h) * head_dim;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        if (m_max != -INFINITY) {
            for (uint32_t s = 0u; s < num_splits; ++s) {
                const float* e = head_entries + static_cast<size_t>(s) * entry_stride;
                float ls = e[head_dim + 1u];
                if (ls > 0.0f) {
                    acc = fmaf(expf(e[head_dim] - m_max), e[d], acc);
                }
            }
        }
        out[out_head_off + d] = acc * inv_l;
    }

    if (advance_seq != 0 && h == 0u && tid == 0u) {
        int32_t cur = *seq_len_ptr;
        uint32_t seq_len = (cur > 0) ? static_cast<uint32_t>(cur) : 0u;
        if (seq_len >= max_seq) {
            seq_len = max_seq - 1u;
        }
        *seq_len_ptr = static_cast<int32_t>(seq_len + 1u);
    }
}

__global__ void athanor_embed_lookup_f32_kernel(
    const uint8_t* __restrict__ table,
    uint32_t format,
    const int32_t* __restrict__ tok_ptr,
    float* __restrict__ out,
    uint32_t vocab_size,
    uint32_t hidden_size
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hidden_size) {
        return;
    }
    int32_t tok_i32 = *tok_ptr;
    uint32_t row = (tok_i32 >= 0 && static_cast<uint32_t>(tok_i32) < vocab_size)
        ? static_cast<uint32_t>(tok_i32)
        : 0u;

    float val = 0.0f;
    if (format == FMT_F32) {
        val = reinterpret_cast<const float*>(table)[static_cast<size_t>(row) * hidden_size + c];
    } else if (format == FMT_F16) {
        uint16_t bits = reinterpret_cast<const uint16_t*>(table)[static_cast<size_t>(row) * hidden_size + c];
        val = half_bits_to_f32(bits);
    } else if (format == FMT_BF16) {
        uint16_t bits = reinterpret_cast<const uint16_t*>(table)[static_cast<size_t>(row) * hidden_size + c];
        val = bf16_bits_to_f32(bits);
    } else if (format == FMT_Q8_0) {
        uint32_t bpr = hidden_size >> 5;
        uint32_t blk = c >> 5;
        uint32_t j = c & 31u;
        const uint8_t* b = table + (static_cast<size_t>(row) * bpr + blk) * 34u;
        float d = half_bits_to_f32(static_cast<uint16_t>(b[0]) | (static_cast<uint16_t>(b[1]) << 8));
        val = d * static_cast<float>(static_cast<int8_t>(b[2u + j]));
    } else if (format == FMT_Q4K) {
        uint32_t bpr = hidden_size >> 8;
        uint32_t blk = c >> 8;
        uint32_t off = c & 255u;
        uint32_t il = off >> 6;
        uint32_t rem = off & 63u;
        uint32_t l = rem & 31u;
        uint32_t hi = rem >> 5;
        uint32_t is = il * 2u + hi;
        const uint8_t* b = table + (static_cast<size_t>(row) * bpr + blk) * 144u;
        float d = half_bits_to_f32(static_cast<uint16_t>(b[0]) | (static_cast<uint16_t>(b[1]) << 8));
        float dmin = half_bits_to_f32(static_cast<uint16_t>(b[2]) | (static_cast<uint16_t>(b[3]) << 8));
        const uint8_t* scales = b + 4u;
        uint32_t sc_u, m_u;
        if (is < 4u) {
            sc_u = scales[is] & 63u;
            m_u = scales[is + 4u] & 63u;
        } else {
            sc_u = (scales[is + 4u] & 0x0Fu) | ((scales[is - 4u] >> 6) << 4);
            m_u = (scales[is + 4u] >> 4) | ((scales[is] >> 6) << 4);
        }
        uint8_t q = b[16u + il * 32u + l];
        uint32_t nib = hi ? (q >> 4) : (q & 0x0Fu);
        val = d * static_cast<float>(sc_u) * static_cast<float>(nib) - dmin * static_cast<float>(m_u);
    } else if (format == FMT_Q6K) {
        uint32_t bpr = hidden_size >> 8;
        uint32_t blk = c >> 8;
        uint32_t off = c & 255u;
        uint32_t n = off >> 7;
        uint32_t r128 = off & 127u;
        uint32_t q_grp = r128 >> 5;
        uint32_t l = r128 & 31u;
        uint32_t is = (l >> 4) + q_grp * 2u;
        uint32_t ql_idx = l + ((q_grp & 1u) * 32u);
        const uint8_t* b = table + (static_cast<size_t>(row) * bpr + blk) * 210u;
        float d = half_bits_to_f32(static_cast<uint16_t>(b[208]) | (static_cast<uint16_t>(b[209]) << 8));
        uint8_t ql_byte = b[n * 64u + ql_idx];
        uint32_t nib = (q_grp >= 2u) ? (ql_byte >> 4) : (ql_byte & 0x0Fu);
        uint8_t qh_byte = b[128u + n * 32u + l];
        uint32_t hbits = (qh_byte >> (q_grp * 2u)) & 0x03u;
        int32_t q = static_cast<int32_t>(nib | (hbits << 4)) - 32;
        int8_t sc = reinterpret_cast<const int8_t*>(b + 192u + n * 8u)[is];
        val = d * static_cast<float>(sc) * static_cast<float>(q);
    } else if (format == FMT_NVFP4) {
        uint32_t bpr = hidden_size >> 6;
        uint32_t blk = c >> 6;
        uint32_t off = c & 63u;
        uint32_t sb = off >> 4;
        uint32_t rem = off & 15u;
        uint32_t j = rem & 7u;
        uint32_t hi = rem >> 3;
        const uint8_t* b = table + (static_cast<size_t>(row) * bpr + blk) * 36u;
        float d = ue4m3_to_f32(b[sb]) * 0.5f;
        uint8_t q = b[4u + sb * 8u + j];
        val = d * decode_mxfp4(hi ? (q >> 4) : (q & 0x0Fu));
    }
    out[c] = val;
}

__global__ void athanor_add_bias_f32_kernel(
    float* __restrict__ dst,
    const float* __restrict__ bias,
    uint32_t dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        dst[i] += bias[i];
    }
}

__global__ void athanor_head_rmsnorm_f32_kernel(
    float* __restrict__ vecs,
    const float* __restrict__ weight,
    uint32_t num_heads,
    uint32_t head_dim,
    float eps
) {
    __shared__ float warp_sums[4];
    uint32_t h = blockIdx.x;
    uint32_t tid = threadIdx.x;
    if (h >= num_heads) {
        return;
    }
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    float* hv = vecs + static_cast<size_t>(h) * head_dim;

    float sum_sq = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        float v = hv[d];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0u) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0u) {
        float total_sq = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0u) {
            warp_sums[0] = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
        }
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        hv[d] = hv[d] * inv_rms * weight[d];
    }
}

__global__ void athanor_rope_inplace_f32_kernel(
    float* __restrict__ vecs,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int32_t* __restrict__ pos_ptr,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t table_len,
    float rope_theta,
    int32_t rope_neox
) {
    uint32_t h = blockIdx.x;
    uint32_t i = threadIdx.x;
    uint32_t half_d = head_dim >> 1;
    if (h >= num_heads || i >= half_d) {
        return;
    }
    int32_t pos_i32 = *pos_ptr;
    uint32_t pos = (pos_i32 > 0) ? static_cast<uint32_t>(pos_i32) : 0u;
    float c, s;
    if (pos < table_len) {
        uint32_t idx = pos * half_d + i;
        c = rope_cos[idx];
        s = rope_sin[idx];
    } else {
        float freq = powf(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
        sincosf(static_cast<float>(pos) * freq, &s, &c);
    }

    float* hv = vecs + static_cast<size_t>(h) * head_dim;
    uint32_t idx0 = rope_neox ? i : (2u * i);
    uint32_t idx1 = rope_neox ? (i + half_d) : (2u * i + 1u);
    float x0 = hv[idx0];
    float x1 = hv[idx1];
    hv[idx0] = fmaf(x0, c, -x1 * s);
    hv[idx1] = fmaf(x0, s, x1 * c);
}

__global__ void athanor_swiglu_mul_f32_kernel(
    float* __restrict__ gate,
    const float* __restrict__ up,
    uint32_t dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        gate[i] = silu * up[i];
    }
}

// Fuses optional Q/K/V bias, optional Q/K head RMSNorm, and RoPE in one launch (128 threads/CTA).
__global__ void athanor_qkv_post_f32_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    const float* __restrict__ q_bias,
    const float* __restrict__ k_bias,
    const float* __restrict__ v_bias,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const int32_t* __restrict__ pos_ptr,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t table_len,
    float rope_theta,
    float eps,
    int32_t rope_neox
) {
    __shared__ float smem_v[256];
    __shared__ float warp_sums[4];

    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    uint32_t half_d = head_dim >> 1;

    float* target = nullptr;
    const float* bias = nullptr;
    const float* norm_w = nullptr;
    size_t head_off = 0u;
    bool is_kv = (b >= num_heads);

    if (!is_kv) {
        head_off = static_cast<size_t>(b) * head_dim;
        target = q;
        bias = q_bias;
        norm_w = q_norm;
    } else {
        uint32_t kv_h = b - num_heads;
        if (kv_h >= num_kv_heads) {
            return;
        }
        head_off = static_cast<size_t>(kv_h) * head_dim;
        target = k;
        bias = k_bias;
        norm_w = k_norm;
    }

    float sum_sq = 0.0f;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        float val = target[head_off + d];
        if (bias != nullptr) {
            val += __ldg(&bias[head_off + d]);
        }
        smem_v[d] = val;
        if (norm_w != nullptr) {
            sum_sq = fmaf(val, val, sum_sq);
        }
    }

    if (norm_w != nullptr) {
        sum_sq = warp_reduce_sum(sum_sq);
        if (lane == 0u) {
            warp_sums[warp_id] = sum_sq;
        }
        __syncthreads();
        if (warp_id == 0u) {
            float total_sq = (lane < 4u) ? warp_sums[lane] : 0.0f;
            total_sq = warp_reduce_sum(total_sq);
            if (lane == 0u) {
                warp_sums[0] = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
            }
        }
        __syncthreads();
        float inv_rms = warp_sums[0];
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            smem_v[d] *= inv_rms * __ldg(&norm_w[d]);
        }
    }
    __syncthreads();

    if (tid < half_d) {
        int32_t pos_i32 = *pos_ptr;
        uint32_t pos = (pos_i32 > 0) ? static_cast<uint32_t>(pos_i32) : 0u;
        float c, s;
        if (pos < table_len) {
            uint32_t idx = pos * half_d + tid;
            c = __ldg(&rope_cos[idx]);
            s = __ldg(&rope_sin[idx]);
        } else {
            float freq = powf(rope_theta, -2.0f * static_cast<float>(tid) / static_cast<float>(head_dim));
            sincosf(static_cast<float>(pos) * freq, &s, &c);
        }
        uint32_t idx0 = rope_neox ? tid : (2u * tid);
        uint32_t idx1 = rope_neox ? (tid + half_d) : (2u * tid + 1u);
        float x0 = smem_v[idx0];
        float x1 = smem_v[idx1];
        target[head_off + idx0] = fmaf(x0, c, -x1 * s);
        target[head_off + idx1] = fmaf(x0, s, x1 * c);
    }

    if (is_kv && v_bias != nullptr) {
        for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
            v[head_off + d] += __ldg(&v_bias[head_off + d]);
        }
    }
}

__global__ void athanor_argmax_stage1_f32_kernel(
    const float* __restrict__ logits,
    uint64_t* __restrict__ partial_best,
    uint32_t vocab_size
) {
    __shared__ uint64_t warp_best[8];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    uint32_t stride = gridDim.x * blockDim.x;

    uint64_t best = 0ULL;
    for (uint32_t idx = blockIdx.x * blockDim.x + tid; idx < vocab_size; idx += stride) {
        float v = __ldg(&logits[idx]);
        if (!isnan(v)) {
            uint64_t key = (static_cast<uint64_t>(float_to_ordered_u32(v)) << 32) |
                           static_cast<uint64_t>(~idx);
            if (key > best) {
                best = key;
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(best >> 32), offset);
        uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(best & 0xFFFFFFFFULL), offset);
        uint64_t other = (static_cast<uint64_t>(hi) << 32) | lo;
        if (other > best) {
            best = other;
        }
    }
    if (lane == 0u) {
        warp_best[warp_id] = best;
    }
    __syncthreads();

    if (warp_id == 0u) {
        uint32_t num_warps = blockDim.x >> 5;
        uint64_t wb = (lane < num_warps) ? warp_best[lane] : 0ULL;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(wb >> 32), offset);
            uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(wb & 0xFFFFFFFFULL), offset);
            uint64_t other = (static_cast<uint64_t>(hi) << 32) | lo;
            if (other > wb) {
                wb = other;
            }
        }
        if (lane == 0u) {
            partial_best[blockIdx.x] = wb;
        }
    }
}

__global__ void athanor_argmax_stage2_advance_f32_kernel(
    const uint64_t* __restrict__ partial_best,
    uint32_t* __restrict__ out_idx,
    int32_t* __restrict__ input_ids,
    int32_t* __restrict__ positions,
    uint32_t num_partials
) {
    __shared__ uint64_t warp_best[2];
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t warp_id = tid >> 5;
    uint64_t best = (tid < num_partials) ? partial_best[tid] : 0ULL;

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(best >> 32), offset);
        uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, static_cast<uint32_t>(best & 0xFFFFFFFFULL), offset);
        uint64_t other = (static_cast<uint64_t>(hi) << 32) | lo;
        if (other > best) {
            best = other;
        }
    }
    if (lane == 0u) {
        warp_best[warp_id] = best;
    }
    __syncthreads();

    if (tid == 0u) {
        uint64_t final_best = (warp_best[1] > warp_best[0]) ? warp_best[1] : warp_best[0];
        uint32_t winner = ~static_cast<uint32_t>(final_best & 0xFFFFFFFFULL);
        out_idx[0] = winner;
        if (input_ids != nullptr) {
            input_ids[0] = static_cast<int32_t>(winner);
        }
        if (positions != nullptr) {
            positions[0] += 1;
        }
    }
}

__host__ __forceinline__ uint32_t select_warps_per_row(uint32_t rows, uint32_t k_units) {
    if (rows <= 2048u && k_units >= 4u) {
        return 4u;
    }
    if (rows <= 4096u && k_units >= 8u) {
        return 4u;
    }
    if (rows <= 4096u && k_units >= 2u) {
        return 2u;
    }
    return 1u;
}

static int32_t dispatch_gemv(
    const void* weight_ptr,
    uint32_t fmt,
    const float* x,
    float* y,
    uint32_t rows,
    uint32_t cols,
    cudaStream_t cu_stream
) {
    if (rows == 0u || cols == 0u) {
        return 0;
    }
    constexpr uint32_t block_x = 128u;
    auto launch = [&](uint32_t wpr, auto launch_fn) {
        uint32_t grid_x = (wpr == 4u)
            ? rows
            : ((wpr == 2u) ? ((rows + 1u) >> 1) : ((rows + 7u) >> 3));
        launch_fn(wpr, grid_x);
    };

    switch (fmt) {
        case FMT_F32: {
            uint32_t wpr = select_warps_per_row(rows, (cols + 127u) >> 7);
            launch(wpr, [&](uint32_t w, uint32_t grid_x) {
                const auto* wp = static_cast<const float*>(weight_ptr);
                if (w == 4u) athanor_f32_gemv_f32_kernel<4u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, cols);
                else if (w == 2u) athanor_f32_gemv_f32_kernel<2u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, cols);
                else athanor_f32_gemv_f32_kernel<1u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, cols);
            });
            break;
        }
        case FMT_F16: {
            uint32_t wpr = select_warps_per_row(rows, (cols + 255u) >> 8);
            launch(wpr, [&](uint32_t w, uint32_t grid_x) {
                const auto* wp = static_cast<const uint16_t*>(weight_ptr);
                if (w == 4u) athanor_f16_gemv_f32_kernel<4u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, cols);
                else if (w == 2u) athanor_f16_gemv_f32_kernel<2u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, cols);
                else athanor_f16_gemv_f32_kernel<1u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, cols);
            });
            break;
        }
        case FMT_BF16: {
            uint32_t wpr = select_warps_per_row(rows, (cols + 255u) >> 8);
            launch(wpr, [&](uint32_t w, uint32_t grid_x) {
                const auto* wp = static_cast<const uint16_t*>(weight_ptr);
                if (w == 4u) athanor_bf16_gemv_f32_kernel<4u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, cols);
                else if (w == 2u) athanor_bf16_gemv_f32_kernel<2u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, cols);
                else athanor_bf16_gemv_f32_kernel<1u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, cols);
            });
            break;
        }
        case FMT_Q8_0: {
            if ((cols & 31u) != 0u) return static_cast<int32_t>(cudaErrorInvalidValue);
            uint32_t bpr = cols >> 5;
            uint32_t wpr = select_warps_per_row(rows, bpr);
            launch(wpr, [&](uint32_t w, uint32_t grid_x) {
                const auto* wp = static_cast<const uint8_t*>(weight_ptr);
                if (w == 4u) athanor_q8_0_gemv_f32_kernel<4u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, bpr);
                else if (w == 2u) athanor_q8_0_gemv_f32_kernel<2u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, bpr);
                else athanor_q8_0_gemv_f32_kernel<1u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, bpr);
            });
            break;
        }
        case FMT_Q4K: {
            if ((cols & 255u) != 0u) return static_cast<int32_t>(cudaErrorInvalidValue);
            uint32_t bpr = cols >> 8;
            uint32_t wpr = select_warps_per_row(rows, bpr);
            launch(wpr, [&](uint32_t w, uint32_t grid_x) {
                const auto* wp = static_cast<const uint8_t*>(weight_ptr);
                if (w == 4u) athanor_q4k_gemv_f32_kernel<4u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, bpr);
                else if (w == 2u) athanor_q4k_gemv_f32_kernel<2u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, bpr);
                else athanor_q4k_gemv_f32_kernel<1u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, bpr);
            });
            break;
        }
        case FMT_Q6K: {
            if ((cols & 255u) != 0u) return static_cast<int32_t>(cudaErrorInvalidValue);
            uint32_t bpr = cols >> 8;
            uint32_t wpr = select_warps_per_row(rows, bpr);
            launch(wpr, [&](uint32_t w, uint32_t grid_x) {
                const auto* wp = static_cast<const uint8_t*>(weight_ptr);
                if (w == 4u) athanor_q6k_gemv_f32_kernel<4u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, bpr);
                else if (w == 2u) athanor_q6k_gemv_f32_kernel<2u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, bpr);
                else athanor_q6k_gemv_f32_kernel<1u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, bpr);
            });
            break;
        }
        case FMT_NVFP4: {
            if ((cols & 63u) != 0u) return static_cast<int32_t>(cudaErrorInvalidValue);
            uint32_t bpr = cols >> 6;
            uint32_t wpr = select_warps_per_row(rows, bpr >> 2);
            launch(wpr, [&](uint32_t w, uint32_t grid_x) {
                const auto* wp = static_cast<const uint8_t*>(weight_ptr);
                if (w == 4u) athanor_nvfp4_gemv_f32_kernel<4u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, bpr);
                else if (w == 2u) athanor_nvfp4_gemv_f32_kernel<2u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, bpr);
                else athanor_nvfp4_gemv_f32_kernel<1u><<<grid_x, block_x, 0, cu_stream>>>(wp, x, y, rows, bpr);
            });
            break;
        }
        default:
            return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    return static_cast<int32_t>(cudaGetLastError());
}

extern "C" {

PackInfo athanor_pack_info() {
    PackInfo info;
    info.magic = ATHANOR_PACK_MAGIC;
    info.abi_version = ATHANOR_PACK_ABI_VERSION;
    info.struct_size = static_cast<uint32_t>(sizeof(PackInfo));
    info.kernel_count = 16u;
    info.arch_mask = 0x7Fu;
    info.flags = 1u;
    return info;
}

int32_t athanor_cuda_device_info(int32_t device_idx, CudaDeviceInfo* out) {
    if (out == nullptr) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    std::memset(out, 0, sizeof(CudaDeviceInfo));
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        out->device_count = 0;
        return static_cast<int32_t>(err);
    }
    out->device_count = count;
    if (count <= 0 || device_idx < 0 || device_idx >= count) {
        return static_cast<int32_t>(cudaErrorInvalidDevice);
    }
    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, device_idx);
    if (err != cudaSuccess) {
        return static_cast<int32_t>(err);
    }
    out->major = prop.major;
    out->minor = prop.minor;
    out->sm_count = prop.multiProcessorCount;
    out->total_vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
    std::strncpy(out->name, prop.name, sizeof(out->name) - 1);

    int bus_w = 0;
    int mem_clk = 0;
    if (cudaDeviceGetAttribute(&bus_w, cudaDevAttrGlobalMemoryBusWidth, device_idx) == cudaSuccess) {
        out->mem_bus_width_bits = bus_w;
    }
    if (cudaDeviceGetAttribute(&mem_clk, cudaDevAttrMemoryClockRate, device_idx) == cudaSuccess) {
        out->mem_clock_khz = mem_clk;
    }

    if (cudaSetDevice(device_idx) == cudaSuccess) {
        size_t free_b = 0;
        size_t total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            out->free_vram_bytes = static_cast<uint64_t>(free_b);
            out->total_vram_bytes = static_cast<uint64_t>(total_b);
        }
    }
    return 0;
}

int32_t athanor_cuda_malloc(void** ptr, size_t bytes) {
    return static_cast<int32_t>(cudaMalloc(ptr, bytes));
}

int32_t athanor_cuda_free(void* ptr) {
    return static_cast<int32_t>(cudaFree(ptr));
}

int32_t athanor_cuda_h2d(void* dst, const void* src, size_t bytes) {
    return static_cast<int32_t>(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

int32_t athanor_cuda_d2h(void* dst, const void* src, size_t bytes) {
    return static_cast<int32_t>(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

int32_t athanor_cuda_sync() {
    return static_cast<int32_t>(cudaDeviceSynchronize());
}

int32_t athanor_rmsnorm_f32(
    const float* x,
    const float* weight,
    float* out,
    uint32_t rows,
    uint32_t dim,
    float eps,
    void* stream
) {
    if (rows == 0u || dim == 0u) {
        return 0;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    athanor_rmsnorm_f32_kernel<<<rows, 256u, 0, cu_stream>>>(x, weight, out, dim, eps);
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t athanor_argmax_tiled_atomic_f32(
    const float* logits,
    uint32_t* out_idx,
    uint64_t* scratch_u64,
    uint32_t rows,
    uint32_t vocab_size,
    void* stream
) {
    if (rows == 0u || vocab_size == 0u) {
        return 0;
    }
    constexpr uint32_t threads = 256u;
    uint32_t tiles = (vocab_size + threads * 4u - 1u) / (threads * 4u);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    cudaError_t clr = cudaMemsetAsync(scratch_u64, 0, static_cast<size_t>(rows) * sizeof(uint64_t), cu_stream);
    if (clr != cudaSuccess) {
        return static_cast<int32_t>(clr);
    }
    dim3 grid(tiles, rows, 1u);
    athanor_argmax_tiled_atomic_f32_kernel<<<grid, threads, threads * sizeof(uint64_t), cu_stream>>>(
        logits, out_idx, scratch_u64, vocab_size
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t athanor_argmax_and_advance_f32(
    const float* logits,
    uint32_t* out_idx,
    int32_t* input_ids,
    int32_t* positions,
    uint32_t rows,
    uint32_t vocab_size,
    void* stream
) {
    if (rows == 0u || vocab_size == 0u) {
        return 0;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    athanor_argmax_and_advance_f32_kernel<<<rows, 256u, 0, cu_stream>>>(
        logits, out_idx, input_ids, positions, vocab_size
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t athanor_nvfp4_dequant_check(
    const uint8_t* blocks,
    float* out,
    uint32_t num_blocks,
    void* stream
) {
    if (num_blocks == 0u) {
        return 0;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    athanor_nvfp4_dequant_check_kernel<<<num_blocks, 32u, 0, cu_stream>>>(
        blocks, out, num_blocks
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t athanor_nvfp4_gemv_f32(
    const uint8_t* blocks,
    const float* x,
    float* y,
    uint32_t rows,
    uint32_t cols,
    void* stream
) {
    return dispatch_gemv(blocks, FMT_NVFP4, x, y, rows, cols, static_cast<cudaStream_t>(stream));
}

int32_t athanor_q4k_gemv_f32(
    const uint8_t* blocks,
    const float* x,
    float* y,
    uint32_t rows,
    uint32_t cols,
    void* stream
) {
    return dispatch_gemv(blocks, FMT_Q4K, x, y, rows, cols, static_cast<cudaStream_t>(stream));
}

int32_t athanor_q8_0_gemv_f32(
    const uint8_t* blocks,
    const float* x,
    float* y,
    uint32_t rows,
    uint32_t cols,
    void* stream
) {
    return dispatch_gemv(blocks, FMT_Q8_0, x, y, rows, cols, static_cast<cudaStream_t>(stream));
}

int32_t athanor_q6k_gemv_f32(
    const uint8_t* blocks,
    const float* x,
    float* y,
    uint32_t rows,
    uint32_t cols,
    void* stream
) {
    return dispatch_gemv(blocks, FMT_Q6K, x, y, rows, cols, static_cast<cudaStream_t>(stream));
}

int32_t athanor_bf16_gemv_f32(
    const uint16_t* weights,
    const float* x,
    float* y,
    uint32_t rows,
    uint32_t cols,
    void* stream
) {
    return dispatch_gemv(weights, FMT_BF16, x, y, rows, cols, static_cast<cudaStream_t>(stream));
}

int32_t athanor_f16_gemv_f32(
    const uint16_t* weights,
    const float* x,
    float* y,
    uint32_t rows,
    uint32_t cols,
    void* stream
) {
    return dispatch_gemv(weights, FMT_F16, x, y, rows, cols, static_cast<cudaStream_t>(stream));
}

int32_t athanor_fused_decode_attn_f32(
    const float* q,
    const float* k_new,
    const float* v_new,
    float* k_cache,
    float* v_cache,
    int32_t* seq_len_ptr,
    float* out,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    uint32_t window,
    uint32_t ring,
    void* stream
) {
    if (num_heads == 0u || num_kv_heads == 0u || head_dim == 0u || head_dim > 256u ||
        (num_heads % num_kv_heads) != 0u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    athanor_fused_decode_attn_f32_kernel<<<num_heads, 256u, 0, cu_stream>>>(
        q, k_new, v_new, k_cache, v_cache, seq_len_ptr, out,
        num_heads, num_kv_heads, head_dim, max_seq, window, ring
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t athanor_fused_decode_attn_splitkv_f32(
    const float* q,
    const float* k_new,
    const float* v_new,
    float* k_cache,
    float* v_cache,
    int32_t* seq_len_ptr,
    float* out,
    float* split_scratch,
    uint32_t num_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t max_seq,
    uint32_t window,
    uint32_t ring,
    uint32_t num_splits,
    int32_t advance_seq,
    void* stream
) {
    if (num_heads == 0u || num_kv_heads == 0u || head_dim == 0u || head_dim > 256u ||
        num_splits == 0u || (num_heads % num_kv_heads) != 0u || split_scratch == nullptr) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    dim3 grid1(num_heads, num_splits, 1u);
    athanor_splitkv_attn_stage1_kernel<<<grid1, 128u, 0, cu_stream>>>(
        q, k_new, v_new, k_cache, v_cache, seq_len_ptr, split_scratch,
        num_heads, num_kv_heads, head_dim, max_seq, window, ring, num_splits
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return static_cast<int32_t>(err);
    }
    athanor_splitkv_attn_stage2_kernel<<<num_heads, 128u, 0, cu_stream>>>(
        split_scratch, out, seq_len_ptr, num_heads, head_dim, max_seq, num_splits, advance_seq
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t athanor_cuda_graph_bench(
    uint32_t rows,
    uint32_t cols,
    uint32_t steps,
    CudaGraphBenchResult* out
) {
    if (out == nullptr || rows == 0u || cols == 0u || steps == 0u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    std::memset(out, 0, sizeof(CudaGraphBenchResult));
    if ((cols & 255u) != 0u) {
        cols = ((cols + 255u) / 256u) * 256u;
    }

    int dev_count = 0;
    cudaError_t err = cudaGetDeviceCount(&dev_count);
    if (err != cudaSuccess || dev_count <= 0) {
        return (err != cudaSuccess) ? static_cast<int32_t>(err) : static_cast<int32_t>(cudaErrorNoDevice);
    }
    err = cudaSetDevice(0);
    if (err != cudaSuccess) {
        return static_cast<int32_t>(err);
    }

    cudaStream_t stream = nullptr;
    if ((err = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)) != cudaSuccess) {
        return static_cast<int32_t>(err);
    }

    uint32_t bpr_nv = cols / 64u;
    uint32_t bpr_q4 = cols / 256u;
    size_t nv_bytes = static_cast<size_t>(rows) * bpr_nv * 36u;
    size_t q4_bytes = static_cast<size_t>(rows) * bpr_q4 * 144u;
    size_t x_bytes = static_cast<size_t>(cols) * sizeof(float);
    size_t y_bytes = static_cast<size_t>(rows) * sizeof(float);

    std::vector<uint8_t> h_nv(nv_bytes, 0u);
    std::vector<uint8_t> h_q4(q4_bytes, 0u);
    std::vector<float> h_x(cols, 0.0f);
    std::vector<float> h_w(cols, 1.0f);

    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < bpr_nv; ++b) {
            uint8_t* blk = &h_nv[(static_cast<size_t>(r) * bpr_nv + b) * 36u];
            blk[0] = 0x38; blk[1] = 0x38; blk[2] = 0x38; blk[3] = 0x38;
            for (uint32_t k = 4; k < 36u; ++k) {
                blk[k] = static_cast<uint8_t>(((r + b + k) & 7u) | (((r + k) & 7u) << 4));
            }
        }
        for (uint32_t b = 0; b < bpr_q4; ++b) {
            uint8_t* blk = &h_q4[(static_cast<size_t>(r) * bpr_q4 + b) * 144u];
            blk[0] = 0x00; blk[1] = 0x3C;
            for (uint32_t s = 4; s < 16u; ++s) {
                blk[s] = 0x01;
            }
            for (uint32_t k = 16; k < 144u; ++k) {
                blk[k] = static_cast<uint8_t>(((r + b + k) & 0x0Fu) | 0x20u);
            }
        }
    }
    for (uint32_t c = 0; c < cols; ++c) {
        h_x[c] = (static_cast<float>(c % 17u) - 8.0f) * 0.05f;
    }

    uint8_t* d_nv = nullptr;
    uint8_t* d_q4 = nullptr;
    float* d_x = nullptr;
    float* d_w = nullptr;
    float* d_norm = nullptr;
    float* d_y = nullptr;
    uint32_t* d_out_idx = nullptr;
    int32_t* d_input_id = nullptr;
    int32_t* d_pos = nullptr;

    constexpr uint32_t attn_heads = 32u;
    constexpr uint32_t attn_kv_heads = 8u;
    constexpr uint32_t attn_dim = 128u;
    constexpr uint32_t attn_max_seq = 4096u;
    constexpr uint32_t attn_splits = 16u;
    size_t q_attn_bytes = static_cast<size_t>(attn_heads) * attn_dim * sizeof(float);
    size_t kv_new_bytes = static_cast<size_t>(attn_kv_heads) * attn_dim * sizeof(float);
    size_t kv_cache_bytes = static_cast<size_t>(attn_max_seq) * kv_new_bytes;
    size_t split_scratch_bytes = static_cast<size_t>(attn_heads) * attn_splits * (attn_dim + 2u) * sizeof(float);

    float* d_q_attn = nullptr;
    float* d_k_new = nullptr;
    float* d_v_new = nullptr;
    float* d_k_cache = nullptr;
    float* d_v_cache = nullptr;
    float* d_attn_out = nullptr;
    float* d_split_scratch = nullptr;
    int32_t* d_attn_seq = nullptr;

    auto cleanup = [&]() {
        if (d_nv) cudaFree(d_nv);
        if (d_q4) cudaFree(d_q4);
        if (d_x) cudaFree(d_x);
        if (d_w) cudaFree(d_w);
        if (d_norm) cudaFree(d_norm);
        if (d_y) cudaFree(d_y);
        if (d_out_idx) cudaFree(d_out_idx);
        if (d_input_id) cudaFree(d_input_id);
        if (d_pos) cudaFree(d_pos);
        if (d_q_attn) cudaFree(d_q_attn);
        if (d_k_new) cudaFree(d_k_new);
        if (d_v_new) cudaFree(d_v_new);
        if (d_k_cache) cudaFree(d_k_cache);
        if (d_v_cache) cudaFree(d_v_cache);
        if (d_attn_out) cudaFree(d_attn_out);
        if (d_split_scratch) cudaFree(d_split_scratch);
        if (d_attn_seq) cudaFree(d_attn_seq);
        if (stream) cudaStreamDestroy(stream);
    };

    if (cudaMalloc(&d_nv, nv_bytes) != cudaSuccess ||
        cudaMalloc(&d_q4, q4_bytes) != cudaSuccess ||
        cudaMalloc(&d_x, x_bytes) != cudaSuccess ||
        cudaMalloc(&d_w, x_bytes) != cudaSuccess ||
        cudaMalloc(&d_norm, x_bytes) != cudaSuccess ||
        cudaMalloc(&d_y, y_bytes) != cudaSuccess ||
        cudaMalloc(&d_out_idx, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_input_id, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_pos, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_q_attn, q_attn_bytes) != cudaSuccess ||
        cudaMalloc(&d_k_new, kv_new_bytes) != cudaSuccess ||
        cudaMalloc(&d_v_new, kv_new_bytes) != cudaSuccess ||
        cudaMalloc(&d_k_cache, kv_cache_bytes) != cudaSuccess ||
        cudaMalloc(&d_v_cache, kv_cache_bytes) != cudaSuccess ||
        cudaMalloc(&d_attn_out, q_attn_bytes) != cudaSuccess ||
        cudaMalloc(&d_split_scratch, split_scratch_bytes) != cudaSuccess ||
        cudaMalloc(&d_attn_seq, sizeof(int32_t)) != cudaSuccess) {
        cleanup();
        return static_cast<int32_t>(cudaErrorMemoryAllocation);
    }

    cudaMemcpyAsync(d_nv, h_nv.data(), nv_bytes, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_q4, h_q4.data(), q4_bytes, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_w, h_w.data(), x_bytes, cudaMemcpyHostToDevice, stream);
    cudaMemsetAsync(d_q_attn, 0, q_attn_bytes, stream);
    cudaMemsetAsync(d_k_new, 0, kv_new_bytes, stream);
    cudaMemsetAsync(d_v_new, 0, kv_new_bytes, stream);
    cudaMemsetAsync(d_k_cache, 0, kv_cache_bytes, stream);
    cudaMemsetAsync(d_v_cache, 0, kv_cache_bytes, stream);

    int32_t zero_i32 = 0;
    cudaMemcpyAsync(d_input_id, &zero_i32, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_pos, &zero_i32, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);

    auto launch_4layer_pipeline = [&]() {
        for (int layer = 0; layer < 4; ++layer) {
            athanor_rmsnorm_f32(d_x, d_w, d_norm, 1u, cols, 1e-6f, stream);
            athanor_nvfp4_gemv_f32(d_nv, d_norm, d_y, rows, cols, stream);
        }
        athanor_argmax_and_advance_f32(d_y, d_out_idx, d_input_id, d_pos, 1u, rows, stream);
    };

    for (int w = 0; w < 5; ++w) {
        launch_4layer_pipeline();
    }
    cudaStreamSynchronize(stream);
    cudaMemcpyAsync(d_pos, &zero_i32, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    cudaEventRecord(ev0, stream);
    for (uint32_t s = 0; s < steps; ++s) {
        launch_4layer_pipeline();
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float eager_ms = 0.0f;
    cudaEventElapsedTime(&eager_ms, ev0, ev1);
    out->eager_us_per_step = (static_cast<double>(eager_ms) * 1000.0) / static_cast<double>(steps);

    uint32_t eager_tok = 0;
    int32_t eager_pos = 0;
    cudaMemcpy(&eager_tok, d_out_idx, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&eager_pos, d_pos, sizeof(int32_t), cudaMemcpyDeviceToHost);

    // Capture 4-layer decode pipeline cleanly without internal event nodes.
    cudaMemcpyAsync(d_pos, &zero_i32, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    if ((err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal)) != cudaSuccess) {
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cleanup();
        return static_cast<int32_t>(err);
    }
    launch_4layer_pipeline();
    if ((err = cudaStreamEndCapture(stream, &graph)) != cudaSuccess) {
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cleanup();
        return static_cast<int32_t>(err);
    }
    if ((err = cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0)) != cudaSuccess) {
        cudaGraphDestroy(graph);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        cleanup();
        return static_cast<int32_t>(err);
    }

    for (int w = 0; w < 5; ++w) {
        cudaGraphLaunch(graph_exec, stream);
    }
    cudaStreamSynchronize(stream);
    cudaMemcpyAsync(d_pos, &zero_i32, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);

    cudaEventRecord(ev0, stream);
    for (uint32_t s = 0; s < steps; ++s) {
        cudaGraphLaunch(graph_exec, stream);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);

    float graph_ms = 0.0f;
    cudaEventElapsedTime(&graph_ms, ev0, ev1);
    out->graph_us_per_step = (static_cast<double>(graph_ms) * 1000.0) / static_cast<double>(steps);

    uint32_t graph_tok = 0;
    int32_t graph_pos = 0;
    cudaMemcpy(&graph_tok, d_out_idx, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&graph_pos, d_pos, sizeof(int32_t), cudaMemcpyDeviceToHost);
    out->final_token = graph_tok;
    out->final_position = graph_pos;

    uint32_t bw_iters = 50u;
    athanor_nvfp4_gemv_f32(d_nv, d_x, d_y, rows, cols, stream);
    cudaStreamSynchronize(stream);
    cudaEventRecord(ev0, stream);
    for (uint32_t i = 0; i < bw_iters; ++i) {
        athanor_nvfp4_gemv_f32(d_nv, d_x, d_y, rows, cols, stream);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float nv_ms = 0.0f;
    cudaEventElapsedTime(&nv_ms, ev0, ev1);
    if (nv_ms > 0.0f) {
        double total_bytes = static_cast<double>(nv_bytes + x_bytes + y_bytes) * bw_iters;
        out->nvfp4_gemv_gb_s = (total_bytes / (static_cast<double>(nv_ms) * 1e-3)) / 1e9;
    }

    athanor_q4k_gemv_f32(d_q4, d_x, d_y, rows, cols, stream);
    cudaStreamSynchronize(stream);
    cudaEventRecord(ev0, stream);
    for (uint32_t i = 0; i < bw_iters; ++i) {
        athanor_q4k_gemv_f32(d_q4, d_x, d_y, rows, cols, stream);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float q4_ms = 0.0f;
    cudaEventElapsedTime(&q4_ms, ev0, ev1);
    if (q4_ms > 0.0f) {
        double total_bytes = static_cast<double>(q4_bytes + x_bytes + y_bytes) * bw_iters;
        out->q4k_gemv_gb_s = (total_bytes / (static_cast<double>(q4_ms) * 1e-3)) / 1e9;
    }

    // Benchmark 2-stage Split-KV FlashDecoding at 4095 cached keys -> 4096 (single final H2D advance).
    int32_t seq_init = 4095;
    cudaMemcpyAsync(d_attn_seq, &seq_init, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    athanor_fused_decode_attn_splitkv_f32(
        d_q_attn, d_k_new, d_v_new, d_k_cache, d_v_cache, d_attn_seq, d_attn_out, d_split_scratch,
        attn_heads, attn_kv_heads, attn_dim, attn_max_seq, 0u, 0u, attn_splits, 0, stream
    );
    cudaStreamSynchronize(stream);

    constexpr uint32_t attn_iters = 50u;
    cudaEventRecord(ev0, stream);
    for (uint32_t i = 0; i < attn_iters; ++i) {
        int32_t adv = (i + 1u == attn_iters) ? 1 : 0;
        athanor_fused_decode_attn_splitkv_f32(
            d_q_attn, d_k_new, d_v_new, d_k_cache, d_v_cache, d_attn_seq, d_attn_out, d_split_scratch,
            attn_heads, attn_kv_heads, attn_dim, attn_max_seq, 0u, 0u, attn_splits, adv, stream
        );
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float attn_ms = 0.0f;
    cudaEventElapsedTime(&attn_ms, ev0, ev1);
    out->fused_attn_us = (static_cast<double>(attn_ms) * 1000.0) / static_cast<double>(attn_iters);

    int32_t seq_after = 0;
    cudaMemcpy(&seq_after, d_attn_seq, sizeof(int32_t), cudaMemcpyDeviceToHost);

    out->parity_ok = (eager_pos == static_cast<int32_t>(steps) &&
                      graph_pos == static_cast<int32_t>(steps) &&
                      eager_tok == graph_tok &&
                      seq_after == 4096)
                         ? 1
                         : 0;

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cleanup();
    return 0;
}

struct GpuTensorDevice {
    void* ptr = nullptr;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t fmt = 0;
};

struct GpuLayerDevice {
    uint32_t window = 0;
    float* attn_norm = nullptr;
    float* ffn_norm = nullptr;
    GpuTensorDevice q_proj;
    GpuTensorDevice k_proj;
    GpuTensorDevice v_proj;
    GpuTensorDevice o_proj;
    float* q_bias = nullptr;
    float* k_bias = nullptr;
    float* v_bias = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    GpuTensorDevice gate_proj;
    GpuTensorDevice up_proj;
    GpuTensorDevice down_proj;
};

struct AthanorGpuModel {
    GpuModelConfig cfg{};
    uint32_t total_slots = 0;
    uint32_t kv_max_seq = 0;
    uint32_t rope_table_len = 0;
    uint32_t num_splits = 8;
    uint32_t max_inter = 0;
    int32_t tied_lm_head = 0;

    cudaStream_t stream = nullptr;
    GpuTensorDevice embed{};
    float* output_norm = nullptr;
    GpuTensorDevice lm_head{};
    std::vector<GpuLayerDevice> layers;

    float* d_rope_cos = nullptr;
    float* d_rope_sin = nullptr;
    float* d_x = nullptr;
    float* d_normed = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;
    float* d_attn_out = nullptr;
    float* d_attn_proj = nullptr;
    float* d_mlp_gate = nullptr;
    float* d_mlp_up = nullptr;
    float* d_mlp_out = nullptr;
    float* d_logits = nullptr;
    float* d_split_scratch = nullptr;
    uint32_t* d_out_idx = nullptr;
    uint64_t* d_argmax_partial = nullptr;
    int32_t* d_cur_tok = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_seq_lens = nullptr;
    float* d_k_cache = nullptr;
    float* d_v_cache = nullptr;

    std::vector<cudaGraph_t> slot_graphs;
    std::vector<cudaGraphExec_t> slot_graph_execs;

    uint32_t* h_tok_pinned = nullptr;
    size_t h_tok_cap = 0;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
};

static int32_t upload_desc(const GpuTensorDesc* desc, GpuTensorDevice& out, cudaStream_t stream) {
    if (desc == nullptr || desc->data == nullptr || desc->byte_len == 0u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    void* dev = nullptr;
    cudaError_t err = cudaMalloc(&dev, static_cast<size_t>(desc->byte_len));
    if (err != cudaSuccess) {
        return static_cast<int32_t>(err);
    }
    err = cudaMemcpyAsync(dev, desc->data, static_cast<size_t>(desc->byte_len), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        cudaFree(dev);
        return static_cast<int32_t>(err);
    }
    out.ptr = dev;
    out.rows = desc->rows;
    out.cols = desc->cols;
    out.fmt = desc->format;
    return 0;
}

static int32_t upload_f32_vec(const float* src, size_t len, float** dst_ptr, cudaStream_t stream) {
    if (src == nullptr || len == 0u) {
        *dst_ptr = nullptr;
        return 0;
    }
    float* dev = nullptr;
    cudaError_t err = cudaMalloc(&dev, len * sizeof(float));
    if (err != cudaSuccess) {
        return static_cast<int32_t>(err);
    }
    err = cudaMemcpyAsync(dev, src, len * sizeof(float), cudaMemcpyHostToDevice, stream);
    if (err != cudaSuccess) {
        cudaFree(dev);
        return static_cast<int32_t>(err);
    }
    *dst_ptr = dev;
    return 0;
}

static void free_gpu_model(AthanorGpuModel* m) {
    if (m == nullptr) {
        return;
    }
    for (auto& g_exec : m->slot_graph_execs) {
        if (g_exec) cudaGraphExecDestroy(g_exec);
    }
    for (auto& g : m->slot_graphs) {
        if (g) cudaGraphDestroy(g);
    }
    if (m->ev0) cudaEventDestroy(m->ev0);
    if (m->ev1) cudaEventDestroy(m->ev1);
    if (m->h_tok_pinned) cudaFreeHost(m->h_tok_pinned);

    if (m->embed.ptr) cudaFree(m->embed.ptr);
    if (m->output_norm) cudaFree(m->output_norm);
    if (m->lm_head.ptr && m->tied_lm_head == 0) cudaFree(m->lm_head.ptr);

    for (auto& l : m->layers) {
        if (l.attn_norm) cudaFree(l.attn_norm);
        if (l.ffn_norm) cudaFree(l.ffn_norm);
        if (l.q_proj.ptr) cudaFree(l.q_proj.ptr);
        if (l.k_proj.ptr) cudaFree(l.k_proj.ptr);
        if (l.v_proj.ptr) cudaFree(l.v_proj.ptr);
        if (l.o_proj.ptr) cudaFree(l.o_proj.ptr);
        if (l.q_bias) cudaFree(l.q_bias);
        if (l.k_bias) cudaFree(l.k_bias);
        if (l.v_bias) cudaFree(l.v_bias);
        if (l.q_norm) cudaFree(l.q_norm);
        if (l.k_norm) cudaFree(l.k_norm);
        if (l.gate_proj.ptr) cudaFree(l.gate_proj.ptr);
        if (l.up_proj.ptr) cudaFree(l.up_proj.ptr);
        if (l.down_proj.ptr) cudaFree(l.down_proj.ptr);
    }

    if (m->d_rope_cos) cudaFree(m->d_rope_cos);
    if (m->d_rope_sin) cudaFree(m->d_rope_sin);
    if (m->d_x) cudaFree(m->d_x);
    if (m->d_normed) cudaFree(m->d_normed);
    if (m->d_q) cudaFree(m->d_q);
    if (m->d_k) cudaFree(m->d_k);
    if (m->d_v) cudaFree(m->d_v);
    if (m->d_attn_out) cudaFree(m->d_attn_out);
    if (m->d_attn_proj) cudaFree(m->d_attn_proj);
    if (m->d_mlp_gate) cudaFree(m->d_mlp_gate);
    if (m->d_mlp_up) cudaFree(m->d_mlp_up);
    if (m->d_mlp_out) cudaFree(m->d_mlp_out);
    if (m->d_logits) cudaFree(m->d_logits);
    if (m->d_split_scratch) cudaFree(m->d_split_scratch);
    if (m->d_out_idx) cudaFree(m->d_out_idx);
    if (m->d_argmax_partial) cudaFree(m->d_argmax_partial);
    if (m->d_cur_tok) cudaFree(m->d_cur_tok);
    if (m->d_pos) cudaFree(m->d_pos);
    if (m->d_seq_lens) cudaFree(m->d_seq_lens);
    if (m->d_k_cache) cudaFree(m->d_k_cache);
    if (m->d_v_cache) cudaFree(m->d_v_cache);
    if (m->stream) cudaStreamDestroy(m->stream);

    delete m;
}

static int32_t enqueue_model_forward(AthanorGpuModel* m, uint32_t slot, cudaStream_t stream) {
    const GpuModelConfig& cfg = m->cfg;
    uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
    size_t kv_slot_elems = static_cast<size_t>(cfg.num_layers) * m->kv_max_seq * kv_dim;
    size_t kv_layer_elems = static_cast<size_t>(m->kv_max_seq) * kv_dim;
    int32_t* slot_seq_ptr = m->d_seq_lens + slot;

    uint32_t emb_blocks = (cfg.hidden_size + 255u) / 256u;
    athanor_embed_lookup_f32_kernel<<<emb_blocks, 256u, 0, stream>>>(
        static_cast<const uint8_t*>(m->embed.ptr),
        m->embed.fmt,
        m->d_cur_tok,
        m->d_x,
        cfg.vocab_size,
        cfg.hidden_size
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    if (cfg.num_layers > 0u) {
        athanor_rmsnorm_f32_kernel<<<1u, 256u, 0, stream>>>(
            m->d_x, m->layers[0].attn_norm, m->d_normed, cfg.hidden_size, cfg.rms_norm_eps);
    } else {
        athanor_rmsnorm_f32_kernel<<<1u, 256u, 0, stream>>>(
            m->d_x, m->output_norm, m->d_normed, cfg.hidden_size, cfg.rms_norm_eps);
    }
    if ((err = cudaGetLastError()) != cudaSuccess) return static_cast<int32_t>(err);

    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
        const GpuLayerDevice& lw = m->layers[l];
        int32_t rc = 0;

        rc = dispatch_gemv(lw.q_proj.ptr, lw.q_proj.fmt, m->d_normed, m->d_q, lw.q_proj.rows, lw.q_proj.cols, stream);
        if (rc != 0) return rc;
        rc = dispatch_gemv(lw.k_proj.ptr, lw.k_proj.fmt, m->d_normed, m->d_k, lw.k_proj.rows, lw.k_proj.cols, stream);
        if (rc != 0) return rc;
        rc = dispatch_gemv(lw.v_proj.ptr, lw.v_proj.fmt, m->d_normed, m->d_v, lw.v_proj.rows, lw.v_proj.cols, stream);
        if (rc != 0) return rc;

        athanor_qkv_post_f32_kernel<<<cfg.num_heads + cfg.num_kv_heads, 128u, 0, stream>>>(
            m->d_q, m->d_k, m->d_v,
            lw.q_bias, lw.k_bias, lw.v_bias,
            lw.q_norm, lw.k_norm,
            m->d_rope_cos, m->d_rope_sin, m->d_pos,
            cfg.num_heads, cfg.num_kv_heads, cfg.head_dim,
            m->rope_table_len, cfg.rope_theta, cfg.rms_norm_eps,
            static_cast<int32_t>(cfg.rope_neox)
        );
        if ((err = cudaGetLastError()) != cudaSuccess) return static_cast<int32_t>(err);

        float* kc_layer = m->d_k_cache + static_cast<size_t>(slot) * kv_slot_elems + static_cast<size_t>(l) * kv_layer_elems;
        float* vc_layer = m->d_v_cache + static_cast<size_t>(slot) * kv_slot_elems + static_cast<size_t>(l) * kv_layer_elems;
        int32_t adv_seq = (l + 1u == cfg.num_layers) ? 1 : 0;
        rc = athanor_fused_decode_attn_splitkv_f32(
            m->d_q, m->d_k, m->d_v, kc_layer, vc_layer, slot_seq_ptr,
            m->d_attn_out, m->d_split_scratch,
            cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, m->kv_max_seq, lw.window, 0u,
            m->num_splits, adv_seq, stream
        );
        if (rc != 0) return rc;

        rc = dispatch_gemv(lw.o_proj.ptr, lw.o_proj.fmt, m->d_attn_out, m->d_attn_proj, lw.o_proj.rows, lw.o_proj.cols, stream);
        if (rc != 0) return rc;

        athanor_residual_rmsnorm_f32_kernel<<<1u, 256u, 0, stream>>>(
            m->d_x, m->d_attn_proj, lw.ffn_norm, m->d_normed, cfg.hidden_size, cfg.rms_norm_eps);

        rc = dispatch_gemv(lw.gate_proj.ptr, lw.gate_proj.fmt, m->d_normed, m->d_mlp_gate, lw.gate_proj.rows, lw.gate_proj.cols, stream);
        if (rc != 0) return rc;
        rc = dispatch_gemv(lw.up_proj.ptr, lw.up_proj.fmt, m->d_normed, m->d_mlp_up, lw.up_proj.rows, lw.up_proj.cols, stream);
        if (rc != 0) return rc;

        uint32_t inter = lw.gate_proj.rows;
        uint32_t mlp_blocks = (inter + 255u) / 256u;
        athanor_swiglu_mul_f32_kernel<<<mlp_blocks, 256u, 0, stream>>>(m->d_mlp_gate, m->d_mlp_up, inter);

        rc = dispatch_gemv(lw.down_proj.ptr, lw.down_proj.fmt, m->d_mlp_gate, m->d_mlp_out, lw.down_proj.rows, lw.down_proj.cols, stream);
        if (rc != 0) return rc;

        const float* next_norm = (l + 1u < cfg.num_layers) ? m->layers[l + 1u].attn_norm : m->output_norm;
        athanor_residual_rmsnorm_f32_kernel<<<1u, 256u, 0, stream>>>(
            m->d_x, m->d_mlp_out, next_norm, m->d_normed, cfg.hidden_size, cfg.rms_norm_eps);
        if ((err = cudaGetLastError()) != cudaSuccess) return static_cast<int32_t>(err);
    }

    int32_t lm_rc = dispatch_gemv(
        m->lm_head.ptr, m->lm_head.fmt, m->d_normed, m->d_logits, m->lm_head.rows, m->lm_head.cols, stream);
    if (lm_rc != 0) return lm_rc;

    cudaError_t argmax_err = cudaSuccess;
    athanor_argmax_stage1_f32_kernel<<<64u, 256u, 0, stream>>>(
        m->d_logits, m->d_argmax_partial, cfg.vocab_size);
    if ((argmax_err = cudaGetLastError()) != cudaSuccess) return static_cast<int32_t>(argmax_err);
    athanor_argmax_stage2_advance_f32_kernel<<<1u, 64u, 0, stream>>>(
        m->d_argmax_partial, m->d_out_idx, m->d_cur_tok, m->d_pos, 64u);
    return static_cast<int32_t>(cudaGetLastError());
}

static int32_t ensure_slot_graph(AthanorGpuModel* m, uint32_t slot) {
    if (m->slot_graph_execs[slot] != nullptr) {
        return 0;
    }
    cudaError_t err = cudaStreamBeginCapture(m->stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) {
        return static_cast<int32_t>(err);
    }
    int32_t rc = enqueue_model_forward(m, slot, m->stream);
    cudaGraph_t graph = nullptr;
    cudaError_t end_err = cudaStreamEndCapture(m->stream, &graph);
    if (rc != 0) {
        if (graph) cudaGraphDestroy(graph);
        return rc;
    }
    if (end_err != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        return static_cast<int32_t>(end_err);
    }
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    if (err != cudaSuccess) {
        cudaGraphDestroy(graph);
        return static_cast<int32_t>(err);
    }
    m->slot_graphs[slot] = graph;
    m->slot_graph_execs[slot] = exec;
    return 0;
}

int32_t athanor_gpu_model_create(
    const GpuModelConfig* cfg,
    const GpuTensorDesc* embed,
    const float* output_norm,
    const GpuTensorDesc* lm_head,
    int32_t tied_lm_head,
    void** out_handle
) {
    if (cfg == nullptr || embed == nullptr || output_norm == nullptr || out_handle == nullptr) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (tied_lm_head == 0 && lm_head == nullptr) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (cfg->head_dim == 0u || cfg->head_dim > 256u || (cfg->head_dim & 1u) != 0u ||
        cfg->num_kv_heads == 0u || (cfg->num_heads % cfg->num_kv_heads) != 0u ||
        cfg->max_slots == 0u || cfg->hidden_size == 0u || cfg->vocab_size == 0u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) {
        return static_cast<int32_t>(err);
    }

    auto* m = new AthanorGpuModel();
    m->cfg = *cfg;
    m->total_slots = cfg->max_slots + 1u; // Extra slot reserved for throwaway hidden_states.
    m->kv_max_seq = (cfg->max_seq_len == 0u)
        ? 1u
        : ((cfg->max_seq_len > 4096u) ? 4096u : cfg->max_seq_len);
    m->rope_table_len = m->kv_max_seq;
    m->num_splits = 8u;
    m->max_inter = (cfg->intermediate_size > 0u) ? cfg->intermediate_size : cfg->hidden_size * 4u;
    m->tied_lm_head = tied_lm_head;
    m->layers.resize(cfg->num_layers);
    m->slot_graphs.assign(m->total_slots, nullptr);
    m->slot_graph_execs.assign(m->total_slots, nullptr);

    if ((err = cudaStreamCreateWithFlags(&m->stream, cudaStreamNonBlocking)) != cudaSuccess ||
        (err = cudaEventCreate(&m->ev0)) != cudaSuccess ||
        (err = cudaEventCreate(&m->ev1)) != cudaSuccess) {
        free_gpu_model(m);
        return static_cast<int32_t>(err);
    }

    int32_t rc = upload_desc(embed, m->embed, m->stream);
    if (rc != 0) {
        free_gpu_model(m);
        return rc;
    }
    rc = upload_f32_vec(output_norm, cfg->hidden_size, &m->output_norm, m->stream);
    if (rc != 0) {
        free_gpu_model(m);
        return rc;
    }
    if (tied_lm_head != 0) {
        m->lm_head = m->embed;
    } else {
        rc = upload_desc(lm_head, m->lm_head, m->stream);
        if (rc != 0) {
            free_gpu_model(m);
            return rc;
        }
    }

    uint32_t half_d = cfg->head_dim >> 1;
    std::vector<float> h_cos(static_cast<size_t>(m->rope_table_len) * half_d);
    std::vector<float> h_sin(static_cast<size_t>(m->rope_table_len) * half_d);
    for (uint32_t pos = 0u; pos < m->rope_table_len; ++pos) {
        for (uint32_t i = 0u; i < half_d; ++i) {
            double freq = std::pow(static_cast<double>(cfg->rope_theta),
                                   -2.0 * static_cast<double>(i) / static_cast<double>(cfg->head_dim));
            double angle = static_cast<double>(pos) * freq;
            h_cos[static_cast<size_t>(pos) * half_d + i] = static_cast<float>(std::cos(angle));
            h_sin[static_cast<size_t>(pos) * half_d + i] = static_cast<float>(std::sin(angle));
        }
    }
    rc = upload_f32_vec(h_cos.data(), h_cos.size(), &m->d_rope_cos, m->stream);
    if (rc == 0) rc = upload_f32_vec(h_sin.data(), h_sin.size(), &m->d_rope_sin, m->stream);
    if (rc != 0) {
        free_gpu_model(m);
        return rc;
    }

    uint32_t q_dim = cfg->num_heads * cfg->head_dim;
    uint32_t kv_dim = cfg->num_kv_heads * cfg->head_dim;
    size_t kv_total_floats = static_cast<size_t>(m->total_slots) * cfg->num_layers * m->kv_max_seq * kv_dim;
    size_t split_floats = static_cast<size_t>(cfg->num_heads) * m->num_splits * (cfg->head_dim + 2u);

    if (cudaMalloc(&m->d_x, static_cast<size_t>(cfg->hidden_size) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_normed, static_cast<size_t>(cfg->hidden_size) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_q, static_cast<size_t>(q_dim) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_k, static_cast<size_t>(kv_dim) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_v, static_cast<size_t>(kv_dim) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_attn_out, static_cast<size_t>(q_dim) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_attn_proj, static_cast<size_t>(cfg->hidden_size) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_mlp_gate, static_cast<size_t>(m->max_inter) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_mlp_up, static_cast<size_t>(m->max_inter) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_mlp_out, static_cast<size_t>(cfg->hidden_size) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_logits, static_cast<size_t>(cfg->vocab_size) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_split_scratch, split_floats * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_out_idx, sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&m->d_argmax_partial, 64u * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&m->d_cur_tok, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&m->d_pos, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&m->d_seq_lens, static_cast<size_t>(m->total_slots) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&m->d_k_cache, (kv_total_floats > 0u ? kv_total_floats : 1u) * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&m->d_v_cache, (kv_total_floats > 0u ? kv_total_floats : 1u) * sizeof(float)) != cudaSuccess) {
        free_gpu_model(m);
        return static_cast<int32_t>(cudaErrorMemoryAllocation);
    }

    cudaMemsetAsync(m->d_seq_lens, 0, static_cast<size_t>(m->total_slots) * sizeof(int32_t), m->stream);
    err = cudaStreamSynchronize(m->stream);
    if (err != cudaSuccess) {
        free_gpu_model(m);
        return static_cast<int32_t>(err);
    }
    *out_handle = static_cast<void*>(m);
    return 0;
}

int32_t athanor_gpu_model_upload_layer(
    void* handle,
    uint32_t layer_idx,
    uint32_t window,
    const float* attn_norm,
    const float* ffn_norm,
    const GpuTensorDesc* q_proj,
    const GpuTensorDesc* k_proj,
    const GpuTensorDesc* v_proj,
    const GpuTensorDesc* o_proj,
    const float* q_bias,
    const float* k_bias,
    const float* v_bias,
    const float* q_norm,
    const float* k_norm,
    const GpuTensorDesc* gate_proj,
    const GpuTensorDesc* up_proj,
    const GpuTensorDesc* down_proj
) {
    auto* m = static_cast<AthanorGpuModel*>(handle);
    if (m == nullptr || layer_idx >= m->cfg.num_layers || attn_norm == nullptr || ffn_norm == nullptr ||
        q_proj == nullptr || k_proj == nullptr || v_proj == nullptr || o_proj == nullptr ||
        gate_proj == nullptr || up_proj == nullptr || down_proj == nullptr) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    GpuLayerDevice& lw = m->layers[layer_idx];
    lw.window = window;

    uint32_t q_dim = m->cfg.num_heads * m->cfg.head_dim;
    uint32_t kv_dim = m->cfg.num_kv_heads * m->cfg.head_dim;
    int32_t rc = 0;
    if ((rc = upload_f32_vec(attn_norm, m->cfg.hidden_size, &lw.attn_norm, m->stream)) != 0 ||
        (rc = upload_f32_vec(ffn_norm, m->cfg.hidden_size, &lw.ffn_norm, m->stream)) != 0 ||
        (rc = upload_desc(q_proj, lw.q_proj, m->stream)) != 0 ||
        (rc = upload_desc(k_proj, lw.k_proj, m->stream)) != 0 ||
        (rc = upload_desc(v_proj, lw.v_proj, m->stream)) != 0 ||
        (rc = upload_desc(o_proj, lw.o_proj, m->stream)) != 0 ||
        (rc = upload_f32_vec(q_bias, q_dim, &lw.q_bias, m->stream)) != 0 ||
        (rc = upload_f32_vec(k_bias, kv_dim, &lw.k_bias, m->stream)) != 0 ||
        (rc = upload_f32_vec(v_bias, kv_dim, &lw.v_bias, m->stream)) != 0 ||
        (rc = upload_f32_vec(q_norm, m->cfg.head_dim, &lw.q_norm, m->stream)) != 0 ||
        (rc = upload_f32_vec(k_norm, m->cfg.head_dim, &lw.k_norm, m->stream)) != 0 ||
        (rc = upload_desc(gate_proj, lw.gate_proj, m->stream)) != 0 ||
        (rc = upload_desc(up_proj, lw.up_proj, m->stream)) != 0 ||
        (rc = upload_desc(down_proj, lw.down_proj, m->stream)) != 0) {
        return rc;
    }

    if (gate_proj->rows > m->max_inter) {
        cudaFree(m->d_mlp_gate);
        cudaFree(m->d_mlp_up);
        m->d_mlp_gate = nullptr;
        m->d_mlp_up = nullptr;
        m->max_inter = gate_proj->rows;
        if (cudaMalloc(&m->d_mlp_gate, static_cast<size_t>(m->max_inter) * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&m->d_mlp_up, static_cast<size_t>(m->max_inter) * sizeof(float)) != cudaSuccess) {
            return static_cast<int32_t>(cudaErrorMemoryAllocation);
        }
    }

    return static_cast<int32_t>(cudaStreamSynchronize(m->stream));
}

int32_t athanor_gpu_model_reset_slot(void* handle, uint32_t slot) {
    auto* m = static_cast<AthanorGpuModel*>(handle);
    if (m == nullptr || slot >= m->total_slots) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    int32_t zero = 0;
    cudaError_t err = cudaMemcpyAsync(m->d_seq_lens + slot, &zero, sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);
    if (err != cudaSuccess) {
        return static_cast<int32_t>(err);
    }
    return static_cast<int32_t>(cudaStreamSynchronize(m->stream));
}

int32_t athanor_gpu_model_step(
    void* handle,
    uint32_t slot,
    int32_t token,
    int32_t pos,
    int32_t use_graph,
    float* host_logits_out,
    float* host_hidden_out,
    uint32_t* host_next_tok_out,
    uint64_t* gpu_ns_out
) {
    auto* m = static_cast<AthanorGpuModel*>(handle);
    if (m == nullptr || slot >= m->total_slots || token < 0 ||
        static_cast<uint32_t>(token) >= m->cfg.vocab_size ||
        pos < 0 || static_cast<uint32_t>(pos) >= m->kv_max_seq) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    if (use_graph != 0) {
        int32_t g_rc = ensure_slot_graph(m, slot);
        if (g_rc != 0) return g_rc;
    }

    cudaMemcpyAsync(m->d_cur_tok, &token, sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);
    cudaMemcpyAsync(m->d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);
    cudaMemcpyAsync(m->d_seq_lens + slot, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);

    cudaEventRecord(m->ev0, m->stream);
    if (use_graph != 0) {
        err = cudaGraphLaunch(m->slot_graph_execs[slot], m->stream);
        if (err != cudaSuccess) return static_cast<int32_t>(err);
    } else {
        int32_t rc = enqueue_model_forward(m, slot, m->stream);
        if (rc != 0) return rc;
    }
    cudaEventRecord(m->ev1, m->stream);

    if (host_next_tok_out != nullptr) {
        cudaMemcpyAsync(host_next_tok_out, m->d_out_idx, sizeof(uint32_t), cudaMemcpyDeviceToHost, m->stream);
    }
    if (host_logits_out != nullptr) {
        cudaMemcpyAsync(host_logits_out, m->d_logits, static_cast<size_t>(m->cfg.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, m->stream);
    }
    if (host_hidden_out != nullptr) {
        cudaMemcpyAsync(host_hidden_out, m->d_normed, static_cast<size_t>(m->cfg.hidden_size) * sizeof(float), cudaMemcpyDeviceToHost, m->stream);
    }

    err = cudaStreamSynchronize(m->stream);
    if (err != cudaSuccess) {
        return static_cast<int32_t>(err);
    }
    if (gpu_ns_out != nullptr) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, m->ev0, m->ev1);
        *gpu_ns_out = static_cast<uint64_t>(ms * 1e6);
    }
    return 0;
}

int32_t athanor_gpu_model_decode_greedy_loop(
    void* handle,
    uint32_t slot,
    int32_t first_token,
    int32_t start_pos,
    uint32_t steps,
    int32_t use_graph,
    uint32_t* host_tokens_out,
    double* total_ms_out
) {
    auto* m = static_cast<AthanorGpuModel*>(handle);
    if (m == nullptr || slot >= m->total_slots || first_token < 0 ||
        static_cast<uint32_t>(first_token) >= m->cfg.vocab_size ||
        start_pos < 0 || static_cast<uint32_t>(start_pos) + steps > m->kv_max_seq ||
        (steps > 0u && host_tokens_out == nullptr)) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    if (steps == 0u) {
        if (total_ms_out != nullptr) *total_ms_out = 0.0;
        return 0;
    }

    cudaError_t err = cudaSetDevice(0);
    if (err != cudaSuccess) return static_cast<int32_t>(err);

    if (static_cast<size_t>(steps) > m->h_tok_cap) {
        if (m->h_tok_pinned) {
            cudaFreeHost(m->h_tok_pinned);
            m->h_tok_pinned = nullptr;
            m->h_tok_cap = 0;
        }
        err = cudaMallocHost(&m->h_tok_pinned, static_cast<size_t>(steps) * sizeof(uint32_t));
        if (err != cudaSuccess) {
            return static_cast<int32_t>(err);
        }
        m->h_tok_cap = steps;
    }

    if (use_graph != 0) {
        int32_t g_rc = ensure_slot_graph(m, slot);
        if (g_rc != 0) return g_rc;
    }

    cudaMemcpyAsync(m->d_cur_tok, &first_token, sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);
    cudaMemcpyAsync(m->d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);
    cudaMemcpyAsync(m->d_seq_lens + slot, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, m->stream);
    cudaStreamSynchronize(m->stream);

    cudaEventRecord(m->ev0, m->stream);
    for (uint32_t s = 0u; s < steps; ++s) {
        if (use_graph != 0) {
            err = cudaGraphLaunch(m->slot_graph_execs[slot], m->stream);
            if (err != cudaSuccess) return static_cast<int32_t>(err);
        } else {
            int32_t rc = enqueue_model_forward(m, slot, m->stream);
            if (rc != 0) return rc;
        }
        cudaMemcpyAsync(m->h_tok_pinned + s, m->d_out_idx, sizeof(uint32_t), cudaMemcpyDeviceToHost, m->stream);
    }
    cudaEventRecord(m->ev1, m->stream);

    err = cudaStreamSynchronize(m->stream);
    if (err != cudaSuccess) {
        return static_cast<int32_t>(err);
    }
    std::memcpy(host_tokens_out, m->h_tok_pinned, static_cast<size_t>(steps) * sizeof(uint32_t));
    if (total_ms_out != nullptr) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, m->ev0, m->ev1);
        *total_ms_out = static_cast<double>(ms);
    }
    return 0;
}

void athanor_gpu_model_destroy(void* handle) {
    free_gpu_model(static_cast<AthanorGpuModel*>(handle));
}

} // extern "C"
