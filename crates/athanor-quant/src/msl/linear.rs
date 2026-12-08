use super::MSL_COMMON_HEADER;

pub fn build_msl_linear_module() -> String {
    let mut s = String::with_capacity(16384);
    s.push_str(MSL_COMMON_HEADER);
    s.push_str(
        r#"
inline void write_linear_epilogue(
    uint epilogue,
    uint out_idx,
    float acc,
    float acc_up,
    device ushort* out_bf16,
    device float* out_f32
) {
    if (epilogue == 0u) {
        out_bf16[out_idx] = f32_to_bf16(acc);
    } else if (epilogue == 1u) {
        out_f32[out_idx] = acc;
    } else if (epilogue == 2u) {
        out_bf16[out_idx] = f32_to_bf16(silu_f32(acc) * acc_up);
    } else {
        out_bf16[out_idx] = f32_to_bf16(gelu_tanh_f32(acc) * acc_up);
    }
}

// BF16 GEMV (t_count == 1): 8 simdgroups x 1 row/simdgroup, barrier-free vectorized loads.
// Grid: (ceil(rows / 8), 1, 1), Threadgroup: (256, 1, 1).
kernel void gemv_bf16(
    device const ushort* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_x * 8u + simd_id;
    if (row >= p.rows) {
        return;
    }
    bool gated = p.epilogue >= 2u;
    ulong w_base = ulong(row) * ulong(p.cols);
    ulong w_up_base = gated ? (ulong(row + p.rows) * ulong(p.cols)) : ulong(0);

    float acc = 0.0f;
    float acc_up = 0.0f;

    if ((p.cols & 3u) == 0u) {
        device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x);
        device const ushort4* w4 = reinterpret_cast<device const ushort4*>(w + w_base);
        device const ushort4* wu4 = reinterpret_cast<device const ushort4*>(w + w_up_base);
        uint n4 = p.cols >> 2;
        float4 v_acc = float4(0.0f);
        float4 v_up = float4(0.0f);
        uint k = lane;
        for (; k + 32u < n4; k += 64u) {
            float4 fx0 = bf16x4_to_f32x4(x4[k]);
            float4 fx1 = bf16x4_to_f32x4(x4[k + 32u]);
            v_acc = fma(fx0, bf16x4_to_f32x4(w4[k]), v_acc);
            v_acc = fma(fx1, bf16x4_to_f32x4(w4[k + 32u]), v_acc);
            if (gated) {
                v_up = fma(fx0, bf16x4_to_f32x4(wu4[k]), v_up);
                v_up = fma(fx1, bf16x4_to_f32x4(wu4[k + 32u]), v_up);
            }
        }
        if (k < n4) {
            float4 fx = bf16x4_to_f32x4(x4[k]);
            v_acc = fma(fx, bf16x4_to_f32x4(w4[k]), v_acc);
            if (gated) {
                v_up = fma(fx, bf16x4_to_f32x4(wu4[k]), v_up);
            }
        }
        acc = (v_acc.x + v_acc.y) + (v_acc.z + v_acc.w);
        acc_up = (v_up.x + v_up.y) + (v_up.z + v_up.w);
    } else {
        for (uint k = lane; k < p.cols; k += 32u) {
            float xv = bf16_to_f32(x[k]);
            acc = fma(bf16_to_f32(w[w_base + k]), xv, acc);
            if (gated) {
                acc_up = fma(bf16_to_f32(w[w_up_base + k]), xv, acc_up);
            }
        }
    }

    float sum0 = simd_sum(acc);
    float sum1 = gated ? simd_sum(acc_up) : 0.0f;
    if (lane == 0u) {
        write_linear_epilogue(p.epilogue, row, sum0, sum1, out_bf16, out_f32);
    }
}

// BF16 batched linear (arbitrary t_count >= 1): T_TILE=8, K_TILE=256 (8 KB threadgroup tile).
// Grid: (ceil(rows / 8), ceil(t_count / 8), 1), Threadgroup: (256, 1, 1).
kernel void linear_bf16(
    device const ushort* x [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device ushort* out_bf16 [[buffer(2)]],
    device float* out_f32 [[buffer(3)]],
    constant MslLinearParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[8 * 256];
    uint row = tg_id.x * 8u + simd_id;
    uint t0 = tg_id.y * 8u;
    uint t_n = (t0 < p.t_count) ? min(8u, p.t_count - t0) : 0u;
    if (t_n == 0u) {
        return;
    }

    bool active = row < p.rows;
    bool gated = p.epilogue >= 2u;
    uint row_up = row + p.rows;
    ulong w_base = active ? (ulong(row) * ulong(p.cols)) : ulong(0);
    ulong w_up_base = (active && gated) ? (ulong(row_up) * ulong(p.cols)) : ulong(0);

    float acc[8];
    float acc_up[8];
    for (uint ti = 0u; ti < 8u; ++ti) {
        acc[ti] = 0.0f;
        acc_up[ti] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.cols; k0 += 256u) {
        uint tile = min(256u, p.cols - k0);
        for (uint idx = tid; idx < t_n * tile; idx += 256u) {
            uint ti = idx / tile;
            uint ki = idx - ti * tile;
            sx[ti * 256u + ki] = bf16_to_f32(x[ulong(t0 + ti) * ulong(p.cols) + k0 + ki]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint k = lane; k < tile; k += 32u) {
                float w0 = bf16_to_f32(w[w_base + k0 + k]);
                float wu = gated ? bf16_to_f32(w[w_up_base + k0 + k]) : 0.0f;
                for (uint ti = 0u; ti < t_n; ++ti) {
                    float xv = sx[ti * 256u + k];
                    acc[ti] += w0 * xv;
                    if (gated) {
                        acc_up[ti] += wu * xv;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        for (uint ti = 0u; ti < t_n; ++ti) {
            float sum0 = simd_sum(acc[ti]);
            float sum1 = gated ? simd_sum(acc_up[ti]) : 0.0f;
            if (lane == 0u) {
                uint out_idx = (t0 + ti) * p.rows + row;
                write_linear_epilogue(p.epilogue, out_idx, sum0, sum1, out_bf16, out_f32);
            }
        }
    }
}

// FP8 E4M3FN GEMV (t_count == 1): barrier-free vectorized loads with per-row float scale.
// Grid: (ceil(rows / 8), 1, 1), Threadgroup: (256, 1, 1).
kernel void gemv_fp8(
    device const ushort* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant MslLinearParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_x * 8u + simd_id;
    if (row >= p.rows) {
        return;
    }
    bool gated = p.epilogue >= 2u;
    uint row_up = row + p.rows;
    ulong w_base = ulong(row) * ulong(p.cols);
    ulong w_up_base = gated ? (ulong(row_up) * ulong(p.cols)) : ulong(0);

    float acc = 0.0f;
    float acc_up = 0.0f;

    if ((p.cols & 7u) == 0u) {
        device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x);
        device const uint2* w8 = reinterpret_cast<device const uint2*>(w + w_base);
        device const uint2* wu8 = reinterpret_cast<device const uint2*>(w + w_up_base);
        uint n8 = p.cols >> 3;
        float4 v_acc = float4(0.0f);
        float4 v_up = float4(0.0f);
        for (uint k = lane; k < n8; k += 32u) {
            uint2 pw = w8[k];
            uint xk = k << 1;
            float4 fx0 = bf16x4_to_f32x4(x4[xk]);
            float4 fx1 = bf16x4_to_f32x4(x4[xk + 1u]);
            v_acc = fma(fx0, e4m3x4_to_f32x4(pw.x), v_acc);
            v_acc = fma(fx1, e4m3x4_to_f32x4(pw.y), v_acc);
            if (gated) {
                uint2 pu = wu8[k];
                v_up = fma(fx0, e4m3x4_to_f32x4(pu.x), v_up);
                v_up = fma(fx1, e4m3x4_to_f32x4(pu.y), v_up);
            }
        }
        acc = (v_acc.x + v_acc.y) + (v_acc.z + v_acc.w);
        acc_up = (v_up.x + v_up.y) + (v_up.z + v_up.w);
    } else if ((p.cols & 3u) == 0u) {
        device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x);
        device const uchar4* w4 = reinterpret_cast<device const uchar4*>(w + w_base);
        device const uchar4* wu4 = reinterpret_cast<device const uchar4*>(w + w_up_base);
        uint n4 = p.cols >> 2;
        float4 v_acc = float4(0.0f);
        float4 v_up = float4(0.0f);
        for (uint k = lane; k < n4; k += 32u) {
            float4 fx = bf16x4_to_f32x4(x4[k]);
            uchar4 bw = w4[k];
            v_acc = fma(fx, float4(e4m3_to_f32(bw.x), e4m3_to_f32(bw.y), e4m3_to_f32(bw.z), e4m3_to_f32(bw.w)), v_acc);
            if (gated) {
                uchar4 bu = wu4[k];
                v_up = fma(fx, float4(e4m3_to_f32(bu.x), e4m3_to_f32(bu.y), e4m3_to_f32(bu.z), e4m3_to_f32(bu.w)), v_up);
            }
        }
        acc = (v_acc.x + v_acc.y) + (v_acc.z + v_acc.w);
        acc_up = (v_up.x + v_up.y) + (v_up.z + v_up.w);
    } else {
        for (uint k = lane; k < p.cols; k += 32u) {
            float xv = bf16_to_f32(x[k]);
            acc = fma(e4m3_to_f32(w[w_base + k]), xv, acc);
            if (gated) {
                acc_up = fma(e4m3_to_f32(w[w_up_base + k]), xv, acc_up);
            }
        }
    }

    float sum0 = simd_sum(acc) * scales[row];
    float sum1 = gated ? (simd_sum(acc_up) * scales[row_up]) : 0.0f;
    if (lane == 0u) {
        write_linear_epilogue(p.epilogue, row, sum0, sum1, out_bf16, out_f32);
    }
}

// FP8 E4M3FN batched linear (arbitrary t_count >= 1).
// Grid: (ceil(rows / 8), ceil(t_count / 8), 1), Threadgroup: (256, 1, 1).
kernel void linear_fp8(
    device const ushort* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant MslLinearParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[8 * 256];
    uint row = tg_id.x * 8u + simd_id;
    uint t0 = tg_id.y * 8u;
    uint t_n = (t0 < p.t_count) ? min(8u, p.t_count - t0) : 0u;
    if (t_n == 0u) {
        return;
    }

    bool active = row < p.rows;
    bool gated = p.epilogue >= 2u;
    uint row_up = row + p.rows;
    ulong w_base = active ? (ulong(row) * ulong(p.cols)) : ulong(0);
    ulong w_up_base = (active && gated) ? (ulong(row_up) * ulong(p.cols)) : ulong(0);

    float acc[8];
    float acc_up[8];
    for (uint ti = 0u; ti < 8u; ++ti) {
        acc[ti] = 0.0f;
        acc_up[ti] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.cols; k0 += 256u) {
        uint tile = min(256u, p.cols - k0);
        for (uint idx = tid; idx < t_n * tile; idx += 256u) {
            uint ti = idx / tile;
            uint ki = idx - ti * tile;
            sx[ti * 256u + ki] = bf16_to_f32(x[ulong(t0 + ti) * ulong(p.cols) + k0 + ki]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint k = lane; k < tile; k += 32u) {
                float w0 = e4m3_to_f32(w[w_base + k0 + k]);
                float wu = gated ? e4m3_to_f32(w[w_up_base + k0 + k]) : 0.0f;
                for (uint ti = 0u; ti < t_n; ++ti) {
                    float xv = sx[ti * 256u + k];
                    acc[ti] += w0 * xv;
                    if (gated) {
                        acc_up[ti] += wu * xv;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        float sc0 = scales[row];
        float sc1 = gated ? scales[row_up] : 1.0f;
        for (uint ti = 0u; ti < t_n; ++ti) {
            float sum0 = simd_sum(acc[ti]) * sc0;
            float sum1 = gated ? (simd_sum(acc_up[ti]) * sc1) : 0.0f;
            if (lane == 0u) {
                uint out_idx = (t0 + ti) * p.rows + row;
                write_linear_epilogue(p.epilogue, out_idx, sum0, sum1, out_bf16, out_f32);
            }
        }
    }
}

// NVFP4 GEMV (t_count == 1): cols must be divisible by 16.
// Non-Hadamard runs barrier-free with 8-byte uint2 loads; Hadamard uses 4096-elem (16 KB) tiles.
// Grid: (ceil(rows / 8), 1, 1), Threadgroup: (256, 1, 1).
kernel void gemv_nvfp4(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* w_scales [[buffer(2)]],
    device const float* scale2 [[buffer(3)]],
    device ushort* out_bf16 [[buffer(4)]],
    device float* out_f32 [[buffer(5)]],
    constant MslLinearParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[4096];
    uint row = tg_x * 8u + simd_id;
    bool active = row < p.rows;
    bool gated = p.epilogue >= 2u;
    uint row_up = row + p.rows;
    uint half_cols = p.cols >> 1;
    uint blk_cols = p.cols >> 4;
    ulong w_base = active ? (ulong(row) * ulong(half_cols)) : ulong(0);
    ulong s_base = active ? (ulong(row) * ulong(blk_cols)) : ulong(0);
    ulong w_up_base = (active && gated) ? (ulong(row_up) * ulong(half_cols)) : ulong(0);
    ulong s_up_base = (active && gated) ? (ulong(row_up) * ulong(blk_cols)) : ulong(0);

    float acc = 0.0f;
    float acc_up = 0.0f;

    if (p.use_hadamard == 0u) {
        if (active) {
            device const uint2* wp = reinterpret_cast<device const uint2*>(w_packed + w_base);
            device const uint2* wpu = reinterpret_cast<device const uint2*>(w_packed + w_up_base);
            device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x);
            for (uint gb = lane; gb < blk_cols; gb += 32u) {
                uint2 pw = wp[gb];
                uchar sc = w_scales[s_base + gb];
                acc += dot_nvfp4_blk_global(pw, sc, x4 + (gb << 2));
                if (gated) {
                    uint2 pwu = wpu[gb];
                    uchar scu = w_scales[s_up_base + gb];
                    acc_up += dot_nvfp4_blk_global(pwu, scu, x4 + (gb << 2));
                }
            }
        }
    } else {
        device const uint2* wp = reinterpret_cast<device const uint2*>(w_packed + w_base);
        device const uint2* wpu = reinterpret_cast<device const uint2*>(w_packed + w_up_base);
        device const ushort4* x4_base = reinterpret_cast<device const ushort4*>(x);
        threadgroup float4* sx4_base = reinterpret_cast<threadgroup float4*>(sx);

        for (uint k0 = 0u; k0 < p.cols; k0 += 4096u) {
            uint tile = min(4096u, p.cols - k0);
            uint n_blks = tile >> 4;
            uint blk0 = k0 >> 4;
            if (tid < n_blks) {
                float xv[16];
                device const ushort4* xt = x4_base + ((blk0 + tid) << 2);
                float4 a0 = bf16x4_to_f32x4(xt[0]);
                float4 a1 = bf16x4_to_f32x4(xt[1]);
                float4 a2 = bf16x4_to_f32x4(xt[2]);
                float4 a3 = bf16x4_to_f32x4(xt[3]);
                xv[0] = a0.x; xv[1] = a0.y; xv[2] = a0.z; xv[3] = a0.w;
                xv[4] = a1.x; xv[5] = a1.y; xv[6] = a1.z; xv[7] = a1.w;
                xv[8] = a2.x; xv[9] = a2.y; xv[10] = a2.z; xv[11] = a2.w;
                xv[12] = a3.x; xv[13] = a3.y; xv[14] = a3.z; xv[15] = a3.w;
                hadamard16_inplace(xv);
                threadgroup float4* st = sx4_base + (tid << 2);
                st[0] = float4(xv[0], xv[1], xv[2], xv[3]);
                st[1] = float4(xv[4], xv[5], xv[6], xv[7]);
                st[2] = float4(xv[8], xv[9], xv[10], xv[11]);
                st[3] = float4(xv[12], xv[13], xv[14], xv[15]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {
                for (uint b = lane; b < n_blks; b += 32u) {
                    uint gb = blk0 + b;
                    threadgroup const float4* st = sx4_base + (b << 2);
                    acc += dot_nvfp4_blk_tg(wp[gb], w_scales[s_base + gb], st);
                    if (gated) {
                        acc_up += dot_nvfp4_blk_tg(wpu[gb], w_scales[s_up_base + gb], st);
                    }
                }
            }
            if (k0 + 4096u < p.cols) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (active) {
        float sc2_0 = scale2[0];
        float sum0 = simd_sum(acc) * sc2_0;
        float sum1 = gated ? (simd_sum(acc_up) * scale2[1]) : 0.0f;
        if (lane == 0u) {
            write_linear_epilogue(p.epilogue, row, sum0, sum1, out_bf16, out_f32);
        }
    }
}

// NVFP4 batched linear (arbitrary t_count >= 1, T_TILE=8, K_TILE=256).
// Grid: (ceil(rows / 8), ceil(t_count / 8), 1), Threadgroup: (256, 1, 1).
kernel void linear_nvfp4(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* w_scales [[buffer(2)]],
    device const float* scale2 [[buffer(3)]],
    device ushort* out_bf16 [[buffer(4)]],
    device float* out_f32 [[buffer(5)]],
    constant MslLinearParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[8 * 256];
    uint row = tg_id.x * 8u + simd_id;
    uint t0 = tg_id.y * 8u;
    uint t_n = (t0 < p.t_count) ? min(8u, p.t_count - t0) : 0u;
    if (t_n == 0u) {
        return;
    }

    bool active = row < p.rows;
    bool gated = p.epilogue >= 2u;
    uint row_up = row + p.rows;
    uint half_cols = p.cols >> 1;
    uint blk_cols = p.cols >> 4;
    ulong w_base = active ? (ulong(row) * ulong(half_cols)) : ulong(0);
    ulong s_base = active ? (ulong(row) * ulong(blk_cols)) : ulong(0);
    ulong w_up_base = (active && gated) ? (ulong(row_up) * ulong(half_cols)) : ulong(0);
    ulong s_up_base = (active && gated) ? (ulong(row_up) * ulong(blk_cols)) : ulong(0);

    float acc[8];
    float acc_up[8];
    for (uint ti = 0u; ti < 8u; ++ti) {
        acc[ti] = 0.0f;
        acc_up[ti] = 0.0f;
    }

    for (uint k0 = 0u; k0 < p.cols; k0 += 256u) {
        uint tile = min(256u, p.cols - k0);
        uint n_blks = tile >> 4;
        uint total_blks = t_n * n_blks;
        if (tid < total_blks) {
            uint ti = tid / n_blks;
            uint bi = tid - ti * n_blks;
            float xv[16];
            ulong x_off = ulong(t0 + ti) * ulong(p.cols) + k0 + (bi << 4);
            for (uint j = 0u; j < 16u; ++j) {
                xv[j] = bf16_to_f32(x[x_off + j]);
            }
            if (p.use_hadamard != 0u) {
                hadamard16_inplace(xv);
            }
            uint s_off = ti * 256u + (bi << 4);
            for (uint j = 0u; j < 16u; ++j) {
                sx[s_off + j] = xv[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            uint blk0 = k0 >> 4;
            for (uint b = lane; b < n_blks; b += 32u) {
                uint gb = blk0 + b;
                ulong pb = gb * ulong(8);
                float bs0 = ue4m3_to_f32(w_scales[s_base + gb]);
                float wv0[16];
                for (uint i = 0u; i < 8u; ++i) {
                    uchar byte = w_packed[w_base + pb + i];
                    wv0[i * 2u] = E2M1_LUT[byte & 0xFu] * bs0;
                    wv0[i * 2u + 1u] = E2M1_LUT[byte >> 4] * bs0;
                }
                float wvu[16];
                if (gated) {
                    float bs1 = ue4m3_to_f32(w_scales[s_up_base + gb]);
                    for (uint i = 0u; i < 8u; ++i) {
                        uchar byte = w_packed[w_up_base + pb + i];
                        wvu[i * 2u] = E2M1_LUT[byte & 0xFu] * bs1;
                        wvu[i * 2u + 1u] = E2M1_LUT[byte >> 4] * bs1;
                    }
                }
                for (uint ti = 0u; ti < t_n; ++ti) {
                    uint s_off = ti * 256u + (b << 4);
                    float dot0 = 0.0f;
                    for (uint j = 0u; j < 16u; ++j) {
                        dot0 += wv0[j] * sx[s_off + j];
                    }
                    acc[ti] += dot0;
                    if (gated) {
                        float dot1 = 0.0f;
                        for (uint j = 0u; j < 16u; ++j) {
                            dot1 += wvu[j] * sx[s_off + j];
                        }
                        acc_up[ti] += dot1;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        float sc2_0 = scale2[0];
        float sc2_1 = gated ? scale2[1] : 1.0f;
        for (uint ti = 0u; ti < t_n; ++ti) {
            float sum0 = simd_sum(acc[ti]) * sc2_0;
            float sum1 = gated ? (simd_sum(acc_up[ti]) * sc2_1) : 0.0f;
            if (lane == 0u) {
                uint out_idx = (t0 + ti) * p.rows + row;
                write_linear_epilogue(p.epilogue, out_idx, sum0, sum1, out_bf16, out_f32);
            }
        }
    }
}
"#,
    );
    s
}
