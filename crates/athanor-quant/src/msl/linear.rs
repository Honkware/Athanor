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

// BF16 GEMV (t_count == 1): 8 simdgroups x 1 row/simdgroup, K_TILE=1024 in threadgroup memory (4 KB).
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
    threadgroup float sx[1024];
    uint row = tg_x * 8u + simd_id;
    bool active = row < p.rows;
    bool gated = p.epilogue >= 2u;
    uint row_up = row + p.rows;
    ulong w_base = active ? (ulong(row) * ulong(p.cols)) : ulong(0);
    ulong w_up_base = (active && gated) ? (ulong(row_up) * ulong(p.cols)) : ulong(0);

    float acc = 0.0f;
    float acc_up = 0.0f;

    for (uint k0 = 0u; k0 < p.cols; k0 += 1024u) {
        uint tile = min(1024u, p.cols - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(x[k0 + k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint k = lane; k < tile; k += 32u) {
                float xv = sx[k];
                acc += bf16_to_f32(w[w_base + k0 + k]) * xv;
                if (gated) {
                    acc_up += bf16_to_f32(w[w_up_base + k0 + k]) * xv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        float sum0 = simd_sum(acc);
        float sum1 = gated ? simd_sum(acc_up) : 0.0f;
        if (lane == 0u) {
            write_linear_epilogue(p.epilogue, row, sum0, sum1, out_bf16, out_f32);
        }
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

// FP8 E4M3FN GEMV (t_count == 1): per-row float scale.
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
    threadgroup float sx[1024];
    uint row = tg_x * 8u + simd_id;
    bool active = row < p.rows;
    bool gated = p.epilogue >= 2u;
    uint row_up = row + p.rows;
    ulong w_base = active ? (ulong(row) * ulong(p.cols)) : ulong(0);
    ulong w_up_base = (active && gated) ? (ulong(row_up) * ulong(p.cols)) : ulong(0);

    float acc = 0.0f;
    float acc_up = 0.0f;

    for (uint k0 = 0u; k0 < p.cols; k0 += 1024u) {
        uint tile = min(1024u, p.cols - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(x[k0 + k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint k = lane; k < tile; k += 32u) {
                float xv = sx[k];
                acc += e4m3_to_f32(w[w_base + k0 + k]) * xv;
                if (gated) {
                    acc_up += e4m3_to_f32(w[w_up_base + k0 + k]) * xv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        float sc0 = scales[row];
        float sum0 = simd_sum(acc) * sc0;
        float sum1 = gated ? (simd_sum(acc_up) * scales[row_up]) : 0.0f;
        if (lane == 0u) {
            write_linear_epilogue(p.epilogue, row, sum0, sum1, out_bf16, out_f32);
        }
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
// Applies optional block-16 Hadamard transform (H_16 * 0.25) when p.use_hadamard != 0.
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
    threadgroup float sx[1024];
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

    for (uint k0 = 0u; k0 < p.cols; k0 += 1024u) {
        uint tile = min(1024u, p.cols - k0);
        uint n_blks = tile >> 4;
        if (tid < n_blks) {
            float xv[16];
            uint x_off = k0 + (tid << 4);
            for (uint j = 0u; j < 16u; ++j) {
                xv[j] = bf16_to_f32(x[x_off + j]);
            }
            if (p.use_hadamard != 0u) {
                hadamard16_inplace(xv);
            }
            uint s_off = tid << 4;
            for (uint j = 0u; j < 16u; ++j) {
                sx[s_off + j] = xv[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            uint blk0 = k0 >> 4;
            for (uint b = lane; b < n_blks; b += 32u) {
                uint gb = blk0 + b;
                uint s_off = b << 4;
                ulong pb = gb * ulong(8);

                float dot0 = 0.0f;
                for (uint i = 0u; i < 8u; ++i) {
                    uchar byte = w_packed[w_base + pb + i];
                    dot0 += E2M1_LUT[byte & 0xFu] * sx[s_off + i * 2u]
                        + E2M1_LUT[byte >> 4] * sx[s_off + i * 2u + 1u];
                }
                acc += dot0 * ue4m3_to_f32(w_scales[s_base + gb]);

                if (gated) {
                    float dot1 = 0.0f;
                    for (uint i = 0u; i < 8u; ++i) {
                        uchar byte = w_packed[w_up_base + pb + i];
                        dot1 += E2M1_LUT[byte & 0xFu] * sx[s_off + i * 2u]
                            + E2M1_LUT[byte >> 4] * sx[s_off + i * 2u + 1u];
                    }
                    acc_up += dot1 * ue4m3_to_f32(w_scales[s_up_base + gb]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
