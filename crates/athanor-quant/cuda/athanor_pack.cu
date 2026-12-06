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

static constexpr uint32_t ATHANOR_PACK_MAGIC = 0x41544850u;
static constexpr uint32_t ATHANOR_PACK_ABI_VERSION = 1u;

__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float half_bits_to_f32(uint16_t bits) {
    __half_raw raw;
    raw.x = bits;
    return __half2float(__half(raw));
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t code) {
    if (code >= 0x7Fu) {
        return (code == 0x7Fu) ? 0.0f : nanf("");
    }
    uint32_t exp = (code >> 3) & 0x0Fu;
    uint32_t mant = code & 0x07u;
    if (exp == 0u) {
        return static_cast<float>(mant) * (1.0f / 512.0f);
    }
    return ldexpf(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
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

    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = row_x[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0u) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    float total_sq = 0.0f;
    if (warp_id == 0u) {
        total_sq = (lane < (blockDim.x >> 5)) ? warp_sums[lane] : 0.0f;
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0u) {
            warp_sums[0] = rsqrtf(total_sq / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();

    float inv_rms = warp_sums[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        row_out[i] = row_x[i] * inv_rms * weight[i];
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

// Single-CTA-per-row in-graph argmax + loopback advance: avoids memset nodes inside CUDA graphs.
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
    static constexpr int8_t KVALUES_MXFP4[16] = {
        0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
    };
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
    dst[j] = d * static_cast<float>(KVALUES_MXFP4[q & 0x0Fu]);
    dst[j + 8u] = d * static_cast<float>(KVALUES_MXFP4[q >> 4]);
}

__global__ void athanor_nvfp4_gemv_f32_kernel(
    const uint8_t* __restrict__ blocks,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t blocks_per_row
) {
    static constexpr float KVALUES_MXFP4_F[16] = {
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
        0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
    };
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (warp_id >= rows) {
        return;
    }

    const uint8_t* row_blocks = blocks + static_cast<size_t>(warp_id) * blocks_per_row * 36u;
    uint32_t sb = lane >> 3;
    uint32_t j = lane & 7u;
    float acc = 0.0f;
    for (uint32_t blk = 0; blk < blocks_per_row; ++blk) {
        const uint8_t* b = row_blocks + static_cast<size_t>(blk) * 36u;
        float d = ue4m3_to_f32(b[sb]) * 0.5f;
        uint8_t q = b[4u + sb * 8u + j];
        uint32_t col_base = blk * 64u + sb * 16u + j;
        float x0 = x[col_base];
        float x1 = x[col_base + 8u];
        float w0 = d * KVALUES_MXFP4_F[q & 0x0Fu];
        float w1 = d * KVALUES_MXFP4_F[q >> 4];
        acc = fmaf(w0, x0, acc);
        acc = fmaf(w1, x1, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        y[warp_id] = acc;
    }
}

__global__ void athanor_q4k_gemv_f32_kernel(
    const uint8_t* __restrict__ blocks,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t rows,
    uint32_t blocks_per_row
) {
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (warp_id >= rows) {
        return;
    }

    const uint8_t* row_blocks = blocks + static_cast<size_t>(warp_id) * blocks_per_row * 144u;
    float acc = 0.0f;

    for (uint32_t blk = 0; blk < blocks_per_row; ++blk) {
        const uint8_t* b = row_blocks + static_cast<size_t>(blk) * 144u;
        uint16_t d_bits = static_cast<uint16_t>(b[0]) | (static_cast<uint16_t>(b[1]) << 8);
        uint16_t dmin_bits = static_cast<uint16_t>(b[2]) | (static_cast<uint16_t>(b[3]) << 8);
        float d = half_bits_to_f32(d_bits);
        float dmin = half_bits_to_f32(dmin_bits);
        const uint8_t* scales = b + 4u;
        const uint8_t* qs = b + 16u;

        uint8_t sc[8];
        uint8_t m[8];
        for (uint32_t j = 0; j < 4u; ++j) {
            sc[j] = scales[j] & 63u;
            m[j] = scales[j + 4u] & 63u;
        }
        for (uint32_t j = 4u; j < 8u; ++j) {
            sc[j] = (scales[j + 4u] & 0x0Fu) | ((scales[j - 4u] >> 6) << 4);
            m[j] = (scales[j + 4u] >> 4) | ((scales[j] >> 6) << 4);
        }

        for (uint32_t il = 0; il < 4u; ++il) {
            uint32_t is = il * 2u;
            float d1 = d * static_cast<float>(sc[is]);
            float m1 = dmin * static_cast<float>(m[is]);
            float d2 = d * static_cast<float>(sc[is + 1u]);
            float m2 = dmin * static_cast<float>(m[is + 1u]);
            uint8_t q = qs[il * 32u + lane];
            uint32_t col_base = blk * 256u + il * 64u + lane;
            float x0 = x[col_base];
            float x1 = x[col_base + 32u];
            float w0 = d1 * static_cast<float>(q & 0x0Fu) - m1;
            float w1 = d2 * static_cast<float>(q >> 4) - m2;
            acc = fmaf(w0, x0, acc);
            acc = fmaf(w1, x1, acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0u) {
        y[warp_id] = acc;
    }
}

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
    __shared__ float warp_dots[8];
    __shared__ float s_m_prev;
    __shared__ float s_l;
    __shared__ float s_scale_prev;
    __shared__ float s_p_cur;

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
    if (h < num_kv_heads && tid < head_dim) {
        uint32_t write_pos = (ring > 0u) ? (seq_len % ring) : seq_len;
        size_t dst_off = static_cast<size_t>(write_pos) * kv_stride +
                         static_cast<size_t>(h) * head_dim + tid;
        size_t src_off = static_cast<size_t>(h) * head_dim + tid;
        k_cache[dst_off] = k_new[src_off];
        v_cache[dst_off] = v_new[src_off];
    }

    if (tid == 0u) {
        s_m_prev = -INFINITY;
        s_l = 0.0f;
    }
    __syncthreads();

    uint32_t gqa_group = num_heads / num_kv_heads;
    uint32_t kv_h = h / gqa_group;
    uint32_t start = 0u;
    if (window > 0u && (seq_len + 1u) > window) {
        start = (seq_len + 1u) - window;
    } else if (ring > 0u && (seq_len + 1u) > ring) {
        start = (seq_len + 1u) - ring;
    }

    float qd = (tid < head_dim) ? q[static_cast<size_t>(h) * head_dim + tid] : 0.0f;
    float od = 0.0f;
    float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    for (uint32_t pos = start; pos <= seq_len; ++pos) {
        float kd = 0.0f;
        float vd = 0.0f;
        if (tid < head_dim) {
            if (pos == seq_len) {
                size_t new_off = static_cast<size_t>(kv_h) * head_dim + tid;
                kd = k_new[new_off];
                vd = v_new[new_off];
            } else {
                uint32_t read_pos = (ring > 0u) ? (pos % ring) : pos;
                size_t kv_off = static_cast<size_t>(read_pos) * kv_stride +
                                static_cast<size_t>(kv_h) * head_dim + tid;
                kd = k_cache[kv_off];
                vd = v_cache[kv_off];
            }
        }

        float partial = warp_reduce_sum(qd * kd);
        if (lane == 0u) {
            warp_dots[warp_id] = partial;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float dot = (lane < (blockDim.x >> 5)) ? warp_dots[lane] : 0.0f;
            dot = warp_reduce_sum(dot);
            if (lane == 0u) {
                float score = dot * inv_sqrt_d;
                float m_new = fmaxf(s_m_prev, score);
                float alpha = (s_m_prev == -INFINITY) ? 0.0f : expf(s_m_prev - m_new);
                float p = expf(score - m_new);
                s_l = s_l * alpha + p;
                s_m_prev = m_new;
                s_scale_prev = alpha;
                s_p_cur = p;
            }
        }
        __syncthreads();

        if (tid < head_dim) {
            od = od * s_scale_prev + s_p_cur * vd;
        }
    }

    if (tid < head_dim) {
        float inv_l = (s_l > 0.0f) ? (1.0f / s_l) : 0.0f;
        out[static_cast<size_t>(h) * head_dim + tid] = od * inv_l;
    }
    if (h == 0u && tid == 0u) {
        *seq_len_ptr = static_cast<int32_t>(seq_len + 1u);
    }
}

PackInfo athanor_pack_info() {
    PackInfo info;
    info.magic = ATHANOR_PACK_MAGIC;
    info.abi_version = ATHANOR_PACK_ABI_VERSION;
    info.struct_size = static_cast<uint32_t>(sizeof(PackInfo));
    info.kernel_count = 7u;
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
    constexpr uint32_t threads = 256u;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    athanor_rmsnorm_f32_kernel<<<rows, threads, 0, cu_stream>>>(x, weight, out, dim, eps);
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
    if (rows == 0u || cols == 0u) {
        return 0;
    }
    if ((cols & 63u) != 0u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    uint32_t blocks_per_row = cols / 64u;
    constexpr uint32_t warps_per_block = 8u;
    uint32_t grid_x = (rows + warps_per_block - 1u) / warps_per_block;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    athanor_nvfp4_gemv_f32_kernel<<<grid_x, warps_per_block * 32u, 0, cu_stream>>>(
        blocks, x, y, rows, blocks_per_row
    );
    return static_cast<int32_t>(cudaGetLastError());
}

int32_t athanor_q4k_gemv_f32(
    const uint8_t* blocks,
    const float* x,
    float* y,
    uint32_t rows,
    uint32_t cols,
    void* stream
) {
    if (rows == 0u || cols == 0u) {
        return 0;
    }
    if ((cols & 255u) != 0u) {
        return static_cast<int32_t>(cudaErrorInvalidValue);
    }
    uint32_t blocks_per_row = cols / 256u;
    constexpr uint32_t warps_per_block = 8u;
    uint32_t grid_x = (rows + warps_per_block - 1u) / warps_per_block;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    athanor_q4k_gemv_f32_kernel<<<grid_x, warps_per_block * 32u, 0, cu_stream>>>(
        blocks, x, y, rows, blocks_per_row
    );
    return static_cast<int32_t>(cudaGetLastError());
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
    size_t q_attn_bytes = static_cast<size_t>(attn_heads) * attn_dim * sizeof(float);
    size_t kv_new_bytes = static_cast<size_t>(attn_kv_heads) * attn_dim * sizeof(float);
    size_t kv_cache_bytes = static_cast<size_t>(attn_max_seq) * kv_new_bytes;

    float* d_q_attn = nullptr;
    float* d_k_new = nullptr;
    float* d_v_new = nullptr;
    float* d_k_cache = nullptr;
    float* d_v_cache = nullptr;
    float* d_attn_out = nullptr;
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

    // Warmup decode pipeline before capture and timing.
    for (int w = 0; w < 5; ++w) {
        athanor_rmsnorm_f32(d_x, d_w, d_norm, 1u, cols, 1e-6f, stream);
        athanor_nvfp4_gemv_f32(d_nv, d_norm, d_y, rows, cols, stream);
        athanor_argmax_and_advance_f32(d_y, d_out_idx, d_input_id, d_pos, 1u, rows, stream);
    }
    cudaStreamSynchronize(stream);
    cudaMemcpyAsync(d_pos, &zero_i32, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);

    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;
    cudaEvent_t ev_g0 = nullptr;
    cudaEvent_t ev_g1 = nullptr;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventCreate(&ev_g0);
    cudaEventCreate(&ev_g1);

    cudaEventRecord(ev0, stream);
    for (uint32_t s = 0; s < steps; ++s) {
        athanor_rmsnorm_f32(d_x, d_w, d_norm, 1u, cols, 1e-6f, stream);
        athanor_nvfp4_gemv_f32(d_nv, d_norm, d_y, rows, cols, stream);
        athanor_argmax_and_advance_f32(d_y, d_out_idx, d_input_id, d_pos, 1u, rows, stream);
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float eager_ms = 0.0f;
    cudaEventElapsedTime(&eager_ms, ev0, ev1);
    out->eager_us_per_step = (static_cast<double>(eager_ms) * 1000.0) / static_cast<double>(steps);

    int32_t eager_pos = 0;
    cudaMemcpy(&eager_pos, d_pos, sizeof(int32_t), cudaMemcpyDeviceToHost);

    // Capture CUDA Graph with external timing events.
    cudaMemcpyAsync(d_pos, &zero_i32, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    if ((err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal)) != cudaSuccess) {
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaEventDestroy(ev_g0); cudaEventDestroy(ev_g1);
        cleanup();
        return static_cast<int32_t>(err);
    }
    cudaEventRecordWithFlags(ev_g0, stream, cudaEventRecordExternal);
    athanor_rmsnorm_f32(d_x, d_w, d_norm, 1u, cols, 1e-6f, stream);
    athanor_nvfp4_gemv_f32(d_nv, d_norm, d_y, rows, cols, stream);
    athanor_argmax_and_advance_f32(d_y, d_out_idx, d_input_id, d_pos, 1u, rows, stream);
    cudaEventRecordWithFlags(ev_g1, stream, cudaEventRecordExternal);
    if ((err = cudaStreamEndCapture(stream, &graph)) != cudaSuccess) {
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaEventDestroy(ev_g0); cudaEventDestroy(ev_g1);
        cleanup();
        return static_cast<int32_t>(err);
    }
    if ((err = cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0)) != cudaSuccess) {
        cudaGraphDestroy(graph);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        cudaEventDestroy(ev_g0); cudaEventDestroy(ev_g1);
        cleanup();
        return static_cast<int32_t>(err);
    }

    // Graph warmup.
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

    // Benchmark standalone NVFP4 and Q4_K GEMV memory bandwidth.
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

    // Benchmark fused decode attention at 4095 cached keys -> 4096.
    int32_t seq_init = 4095;
    cudaMemcpyAsync(d_attn_seq, &seq_init, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);
    cudaEventRecord(ev0, stream);
    for (uint32_t i = 0; i < 10u; ++i) {
        cudaMemcpyAsync(d_attn_seq, &seq_init, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        athanor_fused_decode_attn_f32(
            d_q_attn, d_k_new, d_v_new, d_k_cache, d_v_cache, d_attn_seq, d_attn_out,
            attn_heads, attn_kv_heads, attn_dim, attn_max_seq, 0u, 0u, stream
        );
    }
    cudaEventRecord(ev1, stream);
    cudaEventSynchronize(ev1);
    float attn_ms = 0.0f;
    cudaEventElapsedTime(&attn_ms, ev0, ev1);
    out->fused_attn_us = (static_cast<double>(attn_ms) * 1000.0) / 10.0;

    int32_t seq_after = 0;
    cudaMemcpy(&seq_after, d_attn_seq, sizeof(int32_t), cudaMemcpyDeviceToHost);

    out->parity_ok = (eager_pos == static_cast<int32_t>(steps) &&
                      graph_pos == static_cast<int32_t>(steps) &&
                      seq_after == 4096)
                         ? 1
                         : 0;

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaEventDestroy(ev_g0);
    cudaEventDestroy(ev_g1);
    cleanup();
    return 0;
}

} // extern "C"
