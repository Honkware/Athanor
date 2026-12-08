use super::MSL_COMMON_HEADER;

pub fn build_msl_qwen4_module() -> String {
    let mut s = String::with_capacity(48 * 1024);
    s.push_str(MSL_COMMON_HEADER);
    s.push_str(
        r#"
struct MslQwen4EmbedParams {
    uint t_count;
    uint h_dim;
    uint s_streams;
    uint vocab_size;
};

struct MslQwen4GrNormParams {
    uint t_count;
    uint h_dim;
    uint s_streams;
    uint w_stride;
    float eps;
    float add_one;
};

struct MslQwen4GrDownParams {
    uint t_count;
    uint sh_dim;
    uint lowrank;
    uint s_streams;
    uint with_inject;
    uint _pad0;
};

struct MslQwen4GrUpParams {
    uint t_count;
    uint h_dim;
    uint lowrank;
    uint s_streams;
};

struct MslQwen4GrInjectParams {
    uint t_count;
    uint h_dim;
    uint s_streams;
    uint top_k;
};

struct MslQwen4PleDequantParams {
    uint total_elems;
    float weight_scale;
};

struct MslQwen4PleGateParams {
    uint t_count;
    uint h_dim;
    uint s_streams;
    float eps;
};

struct MslQwen4PleConvParams {
    uint t_count;
    uint sh_dim;
    uint write_state;
    uint _pad0;
};

struct MslQwen4GdnConvParams {
    uint t_count;
    uint d_tot;
    uint write_in_place;
    uint _pad0;
};

struct MslQwen4GdnRecParams {
    uint t_count;
    uint qk_heads;
    uint v_heads;
    uint head_dim;
    uint write_in_place;
    uint tiled_heads;
};

struct MslQwen4GdnOutNormParams {
    uint t_count;
    uint v_heads;
    uint head_dim;
    float eps;
};

struct MslQwen4QsaPrepParams {
    uint t_count;
    uint start_pos;
    uint n_q;
    uint n_kv;
    uint n_idx;
    uint head_dim;
    uint idx_head_dim;
    uint rotary_dim;
    uint kv_is_int8;
    float eps;
};

struct MslQwen4QsaIdxParams {
    uint t_count;
    uint start_pos;
    uint n_idx;
    uint idx_head_dim;
    uint rotary_dim;
    uint max_blocks;
    uint budget_blocks;
    float eps;
};

struct MslQwen4QsaTopkParams {
    uint t_count;
    uint start_pos;
    uint max_blocks;
    uint budget_blocks;
};

struct MslQwen4QsaAttnParams {
    uint t_count;
    uint start_pos;
    uint n_q;
    uint n_kv;
    uint head_dim;
    uint num_splits;
    uint kv_is_int8;
    uint budget_blocks;
    float attn_scale;
    uint _pad0;
};

struct MslQwen4QsaMergeParams {
    uint t_count;
    uint n_q;
    uint head_dim;
    uint num_splits;
};

// Replicates token embedding across s_streams residual streams: R[t, s, d] = embed[tok_t, d].
// Grid: (ceil(h_dim / 256), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_embed_gather_4stream(
    device const uint* tok_ids [[buffer(0)]],
    device const ushort* embed [[buffer(1)]],
    device ushort* out_r [[buffer(2)]],
    constant MslQwen4EmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t_idx = gid.y;
    if (d >= p.h_dim || t_idx >= p.t_count) {
        return;
    }
    uint tok = min(tok_ids[t_idx], p.vocab_size - 1u);
    ushort val = embed[ulong(tok) * ulong(p.h_dim) + ulong(d)];
    ulong base_t = ulong(t_idx) * ulong(p.s_streams) * ulong(p.h_dim);
    for (uint s = 0u; s < p.s_streams; ++s) {
        out_r[base_t + ulong(s) * ulong(p.h_dim) + ulong(d)] = val;
    }
}

// Grouped RMSNorm over R[t, s, 0..h_dim] -> xn[t, s, 0..h_dim].
// Grid: (t_count * s_streams, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_norm_grouped(
    device const ushort* r [[buffer(0)]],
    device const float* hc_norm [[buffer(1)]],
    device ushort* out_xn [[buffer(2)]],
    constant MslQwen4GrNormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint ts_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    if (ts_idx >= p.t_count * p.s_streams) {
        return;
    }
    uint s_idx = ts_idx % p.s_streams;
    ulong r_base = ulong(ts_idx) * ulong(p.h_dim);
    ulong w_base = ulong(s_idx) * ulong(p.w_stride);

    float sq = 0.0f;
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float v = bf16_to_f32(r[r_base + ulong(d)]);
        sq += v * v;
    }
    float total_sq = block256_sum(sq, tid, simd_id, lane, sm);
    float inv = rsqrt(total_sq / float(p.h_dim) + p.eps);

    for (uint d = tid; d < p.h_dim; d += 256u) {
        float v = bf16_to_f32(r[r_base + ulong(d)]);
        float w = hc_norm[w_base + ulong(d)] + p.add_one;
        out_xn[r_base + ulong(d)] = f32_to_bf16(v * inv * w);
    }
}

// HyperConn down-projection + SiLU + optional stream-inject sigmoid gate (BF16).
// Grid: (lowrank + (with_inject != 0 ? s_streams : 0), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_down_silu_inject_bf16(
    device const ushort* xn [[buffer(0)]],
    device const ushort* down_w [[buffer(1)]],
    device const ushort* inj_w [[buffer(2)]],
    device ushort* out_r [[buffer(3)]],
    device float* out_inj [[buffer(4)]],
    constant MslQwen4GrDownParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    uint row = tg_id.x;
    uint t_idx = tg_id.y;
    uint tot_rows = p.lowrank + ((p.with_inject != 0u) ? p.s_streams : 0u);
    if (t_idx >= p.t_count || row >= tot_rows) {
        return;
    }

    bool is_inj = row >= p.lowrank;
    uint sub_row = is_inj ? (row - p.lowrank) : row;
    ulong x_base = ulong(t_idx) * ulong(p.sh_dim);
    ulong w_base = ulong(sub_row) * ulong(p.sh_dim);

    float acc = 0.0f;
    for (uint d = tid; d < p.sh_dim; d += 256u) {
        float xv = bf16_to_f32(xn[x_base + ulong(d)]);
        float wv = is_inj
            ? bf16_to_f32(inj_w[w_base + ulong(d)])
            : bf16_to_f32(down_w[w_base + ulong(d)]);
        acc += xv * wv;
    }
    float total = block256_sum(acc, tid, simd_id, lane, sm);
    if (tid == 0u) {
        float scaled = total / float(p.s_streams);
        if (is_inj) {
            out_inj[ulong(t_idx) * ulong(p.s_streams) + ulong(sub_row)] =
                2.0f * sigmoid_clamped_f32(scaled);
        } else {
            out_r[ulong(t_idx) * ulong(p.lowrank) + ulong(row)] =
                f32_to_bf16(silu_f32(scaled));
        }
    }
}

// HyperConn down-projection + SiLU (FP8 down_w) + optional BF16 stream-inject sigmoid gate.
// Grid: (lowrank + (with_inject != 0 ? s_streams : 0), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_down_silu_inject_fp8(
    device const ushort* xn [[buffer(0)]],
    device const uchar* down_w [[buffer(1)]],
    device const float* down_scales [[buffer(2)]],
    device const ushort* inj_w [[buffer(3)]],
    device ushort* out_r [[buffer(4)]],
    device float* out_inj [[buffer(5)]],
    constant MslQwen4GrDownParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    uint row = tg_id.x;
    uint t_idx = tg_id.y;
    uint tot_rows = p.lowrank + ((p.with_inject != 0u) ? p.s_streams : 0u);
    if (t_idx >= p.t_count || row >= tot_rows) {
        return;
    }

    bool is_inj = row >= p.lowrank;
    uint sub_row = is_inj ? (row - p.lowrank) : row;
    ulong x_base = ulong(t_idx) * ulong(p.sh_dim);
    ulong w_base = ulong(sub_row) * ulong(p.sh_dim);

    float acc = 0.0f;
    for (uint d = tid; d < p.sh_dim; d += 256u) {
        float xv = bf16_to_f32(xn[x_base + ulong(d)]);
        float wv = is_inj
            ? bf16_to_f32(inj_w[w_base + ulong(d)])
            : e4m3_to_f32(down_w[w_base + ulong(d)]);
        acc += xv * wv;
    }
    float total = block256_sum(acc, tid, simd_id, lane, sm);
    if (tid == 0u) {
        if (is_inj) {
            float scaled = total / float(p.s_streams);
            out_inj[ulong(t_idx) * ulong(p.s_streams) + ulong(sub_row)] =
                2.0f * sigmoid_clamped_f32(scaled);
        } else {
            float scaled = (total * down_scales[row]) / float(p.s_streams);
            out_r[ulong(t_idx) * ulong(p.lowrank) + ulong(row)] =
                f32_to_bf16(silu_f32(scaled));
        }
    }
}

// HyperConn up-projection + 4-stream gated collapse (BF16).
// up_perm layout: [h_dim * s_streams, lowrank] indexed as (d * s_streams + s) * lowrank + lr.
// Grid: (ceil(h_dim / 8), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_up_mix_reduce_bf16(
    device const ushort* xn [[buffer(0)]],
    device const ushort* r_lat [[buffer(1)]],
    device const ushort* up_perm [[buffer(2)]],
    device ushort* out_x [[buffer(3)]],
    constant MslQwen4GrUpParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_r[256];
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count) {
        return;
    }
    uint lr_cap = min(p.lowrank, 256u);
    ulong r_base = ulong(t_idx) * ulong(p.lowrank);
    for (uint lr = tid; lr < lr_cap; lr += 256u) {
        s_r[lr] = bf16_to_f32(r_lat[r_base + ulong(lr)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tg_id.x * 8u + simd_id;
    if (d < p.h_dim) {
        float sum = 0.0f;
        ulong t_x_base = ulong(t_idx) * ulong(p.s_streams) * ulong(p.h_dim);
        for (uint s = 0u; s < p.s_streams; ++s) {
            ulong row_idx = ulong(d) * ulong(p.s_streams) + ulong(s);
            ulong w_base = row_idx * ulong(p.lowrank);
            float dot = 0.0f;
            for (uint lr = lane; lr < lr_cap; lr += 32u) {
                dot += s_r[lr] * bf16_to_f32(up_perm[w_base + ulong(lr)]);
            }
            float wdot = simd_sum(dot);
            float gate = sigmoid_clamped_f32(wdot);
            float xv = bf16_to_f32(xn[t_x_base + ulong(s) * ulong(p.h_dim) + ulong(d)]);
            sum += gate * xv;
        }
        if (lane == 0u) {
            out_x[ulong(t_idx) * ulong(p.h_dim) + ulong(d)] =
                f32_to_bf16(sum / float(p.s_streams));
        }
    }
}

// HyperConn up-projection + 4-stream gated collapse (FP8 up_perm).
// Grid: (ceil(h_dim / 8), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_up_mix_reduce_fp8(
    device const ushort* xn [[buffer(0)]],
    device const ushort* r_lat [[buffer(1)]],
    device const uchar* up_perm [[buffer(2)]],
    device const float* up_scales [[buffer(3)]],
    device ushort* out_x [[buffer(4)]],
    constant MslQwen4GrUpParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_r[256];
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count) {
        return;
    }
    uint lr_cap = min(p.lowrank, 256u);
    ulong r_base = ulong(t_idx) * ulong(p.lowrank);
    for (uint lr = tid; lr < lr_cap; lr += 256u) {
        s_r[lr] = bf16_to_f32(r_lat[r_base + ulong(lr)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tg_id.x * 8u + simd_id;
    if (d < p.h_dim) {
        float sum = 0.0f;
        ulong t_x_base = ulong(t_idx) * ulong(p.s_streams) * ulong(p.h_dim);
        for (uint s = 0u; s < p.s_streams; ++s) {
            ulong row_idx = ulong(d) * ulong(p.s_streams) + ulong(s);
            ulong w_base = row_idx * ulong(p.lowrank);
            float dot = 0.0f;
            for (uint lr = lane; lr < lr_cap; lr += 32u) {
                dot += s_r[lr] * e4m3_to_f32(up_perm[w_base + ulong(lr)]);
            }
            float wdot = simd_sum(dot) * up_scales[row_idx];
            float gate = sigmoid_clamped_f32(wdot);
            float xv = bf16_to_f32(xn[t_x_base + ulong(s) * ulong(p.h_dim) + ulong(d)]);
            sum += gate * xv;
        }
        if (lane == 0u) {
            out_x[ulong(t_idx) * ulong(p.h_dim) + ulong(d)] =
                f32_to_bf16(sum / float(p.s_streams));
        }
    }
}

// Injects branch_y[t, d] into R[t, s, d] weighted by gr_inj[t, s].
// Grid: (ceil(h_dim / 256), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gr_residual_inject(
    device ushort* r [[buffer(0)]],
    device const ushort* branch_y [[buffer(1)]],
    device const float* gr_inj [[buffer(2)]],
    constant MslQwen4GrInjectParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t_idx = gid.y;
    if (d >= p.h_dim || t_idx >= p.t_count) {
        return;
    }
    float yv = bf16_to_f32(branch_y[ulong(t_idx) * ulong(p.h_dim) + ulong(d)]);
    ulong r_t_base = ulong(t_idx) * ulong(p.s_streams) * ulong(p.h_dim);
    ulong g_base = ulong(t_idx) * ulong(p.s_streams);
    for (uint s = 0u; s < p.s_streams; ++s) {
        ulong r_idx = r_t_base + ulong(s) * ulong(p.h_dim) + ulong(d);
        float r_old = bf16_to_f32(r[r_idx]);
        r[r_idx] = f32_to_bf16(r_old + gr_inj[g_base + ulong(s)] * yv);
    }
}

// Reduces routed MoE y_accum[t, 0..top_k, d] + shared_scale[t] * shared_y[t, d] and injects into R.
// Grid: (ceil(h_dim / 256), t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_moe_shared_gr_finalize(
    device ushort* r [[buffer(0)]],
    device const float* y_accum [[buffer(1)]],
    device const ushort* shared_y [[buffer(2)]],
    device const float* shared_scale [[buffer(3)]],
    device const float* gr_inj [[buffer(4)]],
    constant MslQwen4GrInjectParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t_idx = gid.y;
    if (d >= p.h_dim || t_idx >= p.t_count) {
        return;
    }
    float acc = 0.0f;
    ulong base_slot = ulong(t_idx) * ulong(p.top_k);
    for (uint k = 0u; k < p.top_k; ++k) {
        acc += y_accum[(base_slot + ulong(k)) * ulong(p.h_dim) + ulong(d)];
    }
    ulong t_off = ulong(t_idx) * ulong(p.h_dim) + ulong(d);
    acc += shared_scale[t_idx] * bf16_to_f32(shared_y[t_off]);

    ulong r_t_base = ulong(t_idx) * ulong(p.s_streams) * ulong(p.h_dim);
    ulong g_base = ulong(t_idx) * ulong(p.s_streams);
    for (uint s = 0u; s < p.s_streams; ++s) {
        ulong r_idx = r_t_base + ulong(s) * ulong(p.h_dim) + ulong(d);
        float r_old = bf16_to_f32(r[r_idx]);
        r[r_idx] = f32_to_bf16(r_old + gr_inj[g_base + ulong(s)] * acc);
    }
}

// Dequantizes gathered PLE FP8 bytes to BF16 using global weight_scale.
// Grid: (ceil(total_elems / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_ple_dequant_fp8(
    device const uchar* in_fp8 [[buffer(0)]],
    device ushort* out_bf16 [[buffer(1)]],
    constant MslQwen4PleDequantParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total_elems) {
        return;
    }
    out_bf16[gid] = f32_to_bf16(e4m3_to_f32(in_fp8[gid]) * p.weight_scale);
}

// Per-stream PLE gated value u[t, s, d] and normalized conv input c[t, s, d].
// Grid: (t_count * s_streams, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_ple_gate_gv_conv_norm(
    device const ushort* r [[buffer(0)]],
    device const ushort* k_proj [[buffer(1)]],
    device const ushort* v_proj [[buffer(2)]],
    device const float* norm_k_p1 [[buffer(3)]],
    device const float* norm_q_p1 [[buffer(4)]],
    device const float* norm_c_p1 [[buffer(5)]],
    device ushort* out_u [[buffer(6)]],
    device ushort* out_c [[buffer(7)]],
    constant MslQwen4PleGateParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint ts_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    if (ts_idx >= p.t_count * p.s_streams) {
        return;
    }
    uint t_idx = ts_idx / p.s_streams;
    uint s_idx = ts_idx - t_idx * p.s_streams;
    ulong ts_base = ulong(ts_idx) * ulong(p.h_dim);
    ulong s_base = ulong(s_idx) * ulong(p.h_dim);
    ulong v_base = ulong(t_idx) * ulong(p.h_dim);

    float ksq = 0.0f;
    float qsq = 0.0f;
    float kq = 0.0f;
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float kv = bf16_to_f32(k_proj[ts_base + ulong(d)]);
        float qv = bf16_to_f32(r[ts_base + ulong(d)]);
        ksq += kv * kv;
        qsq += qv * qv;
        kq += kv * norm_k_p1[s_base + ulong(d)] * qv * norm_q_p1[s_base + ulong(d)];
    }
    float tot_ksq = block256_sum(ksq, tid, simd_id, lane, sm);
    float tot_qsq = block256_sum(qsq, tid, simd_id, lane, sm);
    float tot_kq = block256_sum(kq, tid, simd_id, lane, sm);

    float inv_k = rsqrt(tot_ksq / float(p.h_dim) + p.eps);
    float inv_q = rsqrt(tot_qsq / float(p.h_dim) + p.eps);
    float dot = tot_kq * inv_k * inv_q * rsqrt(float(p.h_dim));
    float g_abs = sqrt(max(fabs(dot), 1e-6f));
    float g_s = (dot >= 0.0f) ? g_abs : -g_abs;
    float sig = sigmoid_clamped_f32(g_s);

    float usq = 0.0f;
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float u_v = sig * bf16_to_f32(v_proj[v_base + ulong(d)]);
        usq += u_v * u_v;
        out_u[ts_base + ulong(d)] = f32_to_bf16(u_v);
    }
    float tot_usq = block256_sum(usq, tid, simd_id, lane, sm);
    float inv_u = rsqrt(tot_usq / float(p.h_dim) + p.eps);

    for (uint d = tid; d < p.h_dim; d += 256u) {
        float u_v = sig * bf16_to_f32(v_proj[v_base + ulong(d)]);
        float c_v = u_v * inv_u * norm_c_p1[s_base + ulong(d)];
        out_c[ts_base + ulong(d)] = f32_to_bf16(c_v);
    }
}

// PLE dilated causal depthwise conv (dilation 3, kernel 4 over 9-frame ring) + residual inject into R.
// Grid: (ceil(sh_dim / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_ple_dilated_conv_inject(
    device ushort* r [[buffer(0)]],
    device const ushort* u_in [[buffer(1)]],
    device const ushort* c_in [[buffer(2)]],
    device const float* conv_w [[buffer(3)]],
    device ushort* conv_state [[buffer(4)]],
    constant MslQwen4PleConvParams& p [[buffer(5)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.sh_dim) {
        return;
    }
    ulong w_off = ulong(d) * 4ul;
    float w0 = conv_w[w_off];
    float w1 = conv_w[w_off + 1ul];
    float w2 = conv_w[w_off + 2ul];
    float w3 = conv_w[w_off + 3ul];

    float h[9];
    for (uint f = 0u; f < 9u; ++f) {
        h[f] = bf16_to_f32(conv_state[ulong(f) * ulong(p.sh_dim) + ulong(d)]);
    }

    for (uint t = 0u; t < p.t_count; ++t) {
        ulong idx = ulong(t) * ulong(p.sh_dim) + ulong(d);
        float c_cur = bf16_to_f32(c_in[idx]);
        float conv = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * c_cur;
        float r_new = bf16_to_f32(r[idx]) + bf16_to_f32(u_in[idx]) + silu_f32(conv);
        r[idx] = f32_to_bf16(r_new);
        for (uint f = 0u; f < 8u; ++f) {
            h[f] = h[f + 1u];
        }
        h[8] = c_cur;
    }

    if (p.write_state != 0u) {
        for (uint f = 0u; f < 9u; ++f) {
            conv_state[ulong(f) * ulong(p.sh_dim) + ulong(d)] = f32_to_bf16(h[f]);
        }
    }
}

// GDN depthwise causal conv1d (kernel 4) + SiLU in-place over qkv[t, d].
// Grid: (ceil(d_tot / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gdn_conv4_silu(
    device ushort* qkv [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device ushort* conv_state [[buffer(2)]],
    constant MslQwen4GdnConvParams& p [[buffer(3)]],
    uint d [[thread_position_in_grid]]
) {
    if (d >= p.d_tot) {
        return;
    }
    ulong w_off = ulong(d) * 4ul;
    float w0 = conv_w[w_off];
    float w1 = conv_w[w_off + 1ul];
    float w2 = conv_w[w_off + 2ul];
    float w3 = conv_w[w_off + 3ul];

    float h0 = bf16_to_f32(conv_state[d]);
    float h1 = bf16_to_f32(conv_state[ulong(p.d_tot) + ulong(d)]);
    float h2 = bf16_to_f32(conv_state[2ul * ulong(p.d_tot) + ulong(d)]);

    for (uint t = 0u; t < p.t_count; ++t) {
        ulong td = ulong(t) * ulong(p.d_tot) + ulong(d);
        float cur = bf16_to_f32(qkv[td]);
        float conv = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
        qkv[td] = f32_to_bf16(silu_f32(conv));
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }

    if (p.write_in_place != 0u) {
        conv_state[d] = f32_to_bf16(h0);
        conv_state[ulong(p.d_tot) + ulong(d)] = f32_to_bf16(h1);
        conv_state[2ul * ulong(p.d_tot) + ulong(d)] = f32_to_bf16(h2);
    }
}

// GDN fused gating + FP32 delta-rule recurrence with coalesced [v_heads, dv, dk] state layout.
// Zero threadgroup memory: 1 simdgroup of 32 lanes per (vh, dv) holds S[vh, dv, 0..head_dim] in registers.
// Grid: (v_heads, head_dim, 1), Threadgroup: (32, 1, 1).
kernel void qwen4_gdn_recurrent_fp32(
    device const ushort* qkv [[buffer(0)]],
    device const ushort* a_in [[buffer(1)]],
    device const ushort* b_in [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device const float* a_log [[buffer(4)]],
    device float* state [[buffer(5)]],
    device ushort* out_y [[buffer(6)]],
    constant MslQwen4GdnRecParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint vh = tg_id.x;
    uint dv = tg_id.y;
    if (vh >= p.v_heads || dv >= p.head_dim) {
        return;
    }

    uint ratio = max(p.v_heads / max(p.qk_heads, 1u), 1u);
    uint qkh = (p.tiled_heads != 0u) ? (vh % max(p.qk_heads, 1u)) : (vh / ratio);
    uint d_tot = (2u * p.qk_heads + p.v_heads) * p.head_dim;
    uint q_off = qkh * p.head_dim;
    uint k_off = p.qk_heads * p.head_dim + qkh * p.head_dim;
    uint v_off = 2u * p.qk_heads * p.head_dim + vh * p.head_dim + dv;

    ulong st_row = (ulong(vh) * ulong(p.head_dim) + ulong(dv)) * ulong(p.head_dim);
    float s_reg[4];
    for (uint c = 0u; c < 4u; ++c) {
        uint dk = lane + c * 32u;
        s_reg[c] = (dk < p.head_dim) ? state[st_row + ulong(dk)] : 0.0f;
    }

    float q_scale = rsqrt(float(p.head_dim));
    float dt_b = dt_bias[vh];
    float neg_exp_a = -exp(clamp(a_log[vh], -40.0f, 40.0f));

    for (uint t = 0u; t < p.t_count; ++t) {
        float a_v = bf16_to_f32(a_in[ulong(t) * ulong(p.v_heads) + ulong(vh)]) + dt_b;
        float sp = (a_v > 20.0f) ? a_v : log(1.0f + exp(max(a_v, -80.0f)));
        float decay = exp(max(neg_exp_a * sp, -80.0f));
        float b_v = bf16_to_f32(b_in[ulong(t) * ulong(p.v_heads) + ulong(vh)]);
        float beta = sigmoid_clamped_f32(b_v);

        ulong t_base = ulong(t) * ulong(d_tot);
        float q_loc[4];
        float k_loc[4];
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            uint dk = lane + c * 32u;
            if (dk < p.head_dim) {
                float qv = bf16_to_f32(qkv[t_base + ulong(q_off + dk)]);
                float kv = bf16_to_f32(qkv[t_base + ulong(k_off + dk)]);
                q_loc[c] = qv;
                k_loc[c] = kv;
                q_sq += qv * qv;
                k_sq += kv * kv;
            } else {
                q_loc[c] = 0.0f;
                k_loc[c] = 0.0f;
            }
        }
        float tot_qsq = simd_sum(q_sq);
        float tot_ksq = simd_sum(k_sq);
        float inv_q = rsqrt(tot_qsq + 1e-6f) * q_scale;
        float inv_k = rsqrt(tot_ksq + 1e-6f);

        float sk_loc = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            q_loc[c] *= inv_q;
            k_loc[c] *= inv_k;
            s_reg[c] *= decay;
            sk_loc += s_reg[c] * k_loc[c];
        }
        float sk = simd_sum(sk_loc);
        float v_val = bf16_to_f32(qkv[t_base + ulong(v_off)]);
        float delta = (v_val - sk) * beta;

        float o_loc = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            s_reg[c] += k_loc[c] * delta;
            o_loc += s_reg[c] * q_loc[c];
        }
        float o = simd_sum(o_loc);
        if (lane == 0u) {
            out_y[(ulong(t) * ulong(p.v_heads) + ulong(vh)) * ulong(p.head_dim) + ulong(dv)] =
                f32_to_bf16(o);
        }
    }

    if (p.write_in_place != 0u) {
        for (uint c = 0u; c < 4u; ++c) {
            uint dk = lane + c * 32u;
            if (dk < p.head_dim) {
                state[st_row + ulong(dk)] = s_reg[c];
            }
        }
    }
}

// GDN per-head RMSNorm (no +1.0 offset) gated by silu(z).
// Grid: (t_count * v_heads, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_gdn_out_norm_sigmoid(
    device const ushort* y_in [[buffer(0)]],
    device const ushort* z_in [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device ushort* out_y [[buffer(3)]],
    constant MslQwen4GdnOutNormParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tv_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    if (tv_idx >= p.t_count * p.v_heads) {
        return;
    }
    ulong base = ulong(tv_idx) * ulong(p.head_dim);
    float sq = 0.0f;
    for (uint d = tid; d < p.head_dim; d += 256u) {
        float yv = bf16_to_f32(y_in[base + ulong(d)]);
        sq += yv * yv;
    }
    float total_sq = block256_sum(sq, tid, simd_id, lane, sm);
    float inv = rsqrt(total_sq / float(p.head_dim) + p.eps);

    for (uint d = tid; d < p.head_dim; d += 256u) {
        float yv = bf16_to_f32(y_in[base + ulong(d)]);
        float zv = bf16_to_f32(z_in[base + ulong(d)]);
        float res = yv * inv * norm_w[d] * silu_f32(zv);
        out_y[base + ulong(d)] = f32_to_bf16(res);
    }
}

inline void qsa_cta_norm_and_neox_rope(
    float val,
    float nw,
    float eps,
    uint tid,
    uint simd_id,
    uint lane,
    uint pos,
    uint dim,
    uint rotary_dim,
    device const float* rope_inv_freq,
    threadgroup float* sv,
    threadgroup float* sm
) {
    float sq = (tid < dim) ? (val * val) : 0.0f;
    float total_sq = block256_sum(sq, tid, simd_id, lane, sm);
    float inv = rsqrt(total_sq / float(dim) + eps);
    if (tid < dim) {
        sv[tid] = val * inv * nw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rot = rotary_dim >> 1;
    if (tid < half_rot) {
        float x0 = sv[tid];
        float x1 = sv[tid + half_rot];
        float ang = float(pos) * rope_inv_freq[tid];
        float cs = cos(ang);
        float sn = sin(ang);
        sv[tid] = x0 * cs - x1 * sn;
        sv[tid + half_rot] = x1 * cs + x0 * sn;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float block256_max_f32(
    float val,
    uint tid,
    uint simd_id,
    uint lane,
    threadgroup float* sm
) {
    float vmax = simd_max(val);
    if (lane == 0u) {
        sm[simd_id] = vmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float bm = sm[0];
        for (uint i = 1u; i < 8u; ++i) {
            bm = max(bm, sm[i]);
        }
        sm[0] = bm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm[0];
}

inline void qsa_store_kv_head(
    float val,
    uint pos,
    uint head,
    uint n_kv,
    uint head_dim,
    uint kv_is_int8,
    uint tid,
    uint simd_id,
    uint lane,
    threadgroup float* sm,
    device uchar* kv_buf,
    device float* kv_scale
) {
    ulong head_idx = ulong(pos) * ulong(n_kv) + ulong(head);
    ulong el = head_idx * ulong(head_dim) + ulong(tid);
    if (kv_is_int8 == 0u) {
        if (tid < head_dim) {
            device ushort* kv_bf16 = reinterpret_cast<device ushort*>(kv_buf);
            kv_bf16[el] = f32_to_bf16(val);
        }
        return;
    }
    float av = (tid < head_dim) ? fabs(val) : 0.0f;
    float mmax = block256_max_f32(av, tid, simd_id, lane, sm);
    float scale = max(mmax / 127.0f, 1e-7f);
    if (tid == 0u) {
        kv_scale[head_idx] = scale;
    }
    if (tid < head_dim) {
        device char* kv_i8 = reinterpret_cast<device char*>(kv_buf);
        float qf = clamp(rint(val / scale), -127.0f, 127.0f);
        kv_i8[el] = char(int(qf));
    }
}

// QSA QK norm, partial NeoX RoPE, KV cache append (BF16 or INT8), indexer Q prep, and raw IK copy.
// Grid: (n_q + 2 * n_kv + n_idx + 1, t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_qsa_qk_norm_rope_kv_append(
    device const ushort* q_gate [[buffer(0)]],
    device const ushort* k_in [[buffer(1)]],
    device const ushort* v_in [[buffer(2)]],
    device const ushort* iqk_in [[buffer(3)]],
    device const float* q_norm [[buffer(4)]],
    device const float* k_norm [[buffer(5)]],
    device const float* iq_norm [[buffer(6)]],
    device const float* rope_inv_freq [[buffer(7)]],
    device ushort* out_q [[buffer(8)]],
    device ushort* out_gate [[buffer(9)]],
    device uchar* kv_cache_k [[buffer(10)]],
    device uchar* kv_cache_v [[buffer(11)]],
    device float* kv_scale_k [[buffer(12)]],
    device float* kv_scale_v [[buffer(13)]],
    device ushort* out_iq [[buffer(14)]],
    device ushort* raw_ik_cache [[buffer(15)]],
    constant MslQwen4QsaPrepParams& p [[buffer(16)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sv[256];
    threadgroup float sm[8];

    uint blk = tg_id.x;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count) {
        return;
    }
    uint pos = p.start_pos + t_idx;
    uint cut_q = p.n_q;
    uint cut_k = cut_q + p.n_kv;
    uint cut_v = cut_k + p.n_kv;
    uint cut_iq = cut_v + p.n_idx;

    if (blk < cut_q) {
        float qf = 0.0f;
        float qn = 0.0f;
        ulong o_idx = (ulong(t_idx) * ulong(p.n_q) + ulong(blk)) * ulong(p.head_dim) + ulong(tid);
        if (tid < p.head_dim) {
            ulong base_in = (ulong(t_idx) * ulong(p.n_q) + ulong(blk)) * ulong(p.head_dim * 2u);
            ushort qr = q_gate[base_in + ulong(tid)];
            ushort gr = q_gate[base_in + ulong(p.head_dim + tid)];
            out_gate[o_idx] = gr;
            qf = bf16_to_f32(qr);
            qn = q_norm[tid];
        }
        qsa_cta_norm_and_neox_rope(
            qf, qn, p.eps,
            tid, simd_id, lane, pos, p.head_dim, p.rotary_dim, rope_inv_freq, sv, sm
        );
        if (tid < p.head_dim) {
            out_q[o_idx] = f32_to_bf16(sv[tid]);
        }
        return;
    }

    if (blk < cut_k) {
        uint kh = blk - cut_q;
        float kf = 0.0f;
        float kn = 0.0f;
        if (tid < p.head_dim) {
            ulong in_idx = (ulong(t_idx) * ulong(p.n_kv) + ulong(kh)) * ulong(p.head_dim) + ulong(tid);
            kf = bf16_to_f32(k_in[in_idx]);
            kn = k_norm[tid];
        }
        qsa_cta_norm_and_neox_rope(
            kf, kn, p.eps,
            tid, simd_id, lane, pos, p.head_dim, p.rotary_dim, rope_inv_freq, sv, sm
        );
        float kval = (tid < p.head_dim) ? sv[tid] : 0.0f;
        qsa_store_kv_head(
            kval, pos, kh, p.n_kv, p.head_dim, p.kv_is_int8,
            tid, simd_id, lane, sm, kv_cache_k, kv_scale_k
        );
        return;
    }

    if (blk < cut_v) {
        uint vh = blk - cut_k;
        float vf = 0.0f;
        if (tid < p.head_dim) {
            ulong in_idx = (ulong(t_idx) * ulong(p.n_kv) + ulong(vh)) * ulong(p.head_dim) + ulong(tid);
            vf = bf16_to_f32(v_in[in_idx]);
        }
        qsa_store_kv_head(
            vf, pos, vh, p.n_kv, p.head_dim, p.kv_is_int8,
            tid, simd_id, lane, sm, kv_cache_v, kv_scale_v
        );
        return;
    }

    if (blk < cut_iq) {
        uint ih = blk - cut_v;
        uint stride_iqk = (p.n_idx + 1u) * p.idx_head_dim;
        float iv = 0.0f;
        float nw = 0.0f;
        if (tid < p.idx_head_dim) {
            ulong row_in = ulong(t_idx) * ulong(stride_iqk) + ulong(ih) * ulong(p.idx_head_dim) + ulong(tid);
            iv = bf16_to_f32(iqk_in[row_in]);
            nw = iq_norm[tid];
        }
        qsa_cta_norm_and_neox_rope(
            iv, nw, p.eps,
            tid, simd_id, lane, pos, p.idx_head_dim, p.rotary_dim, rope_inv_freq, sv, sm
        );
        if (tid < p.idx_head_dim) {
            ulong o_idx = (ulong(t_idx) * ulong(p.n_idx) + ulong(ih)) * ulong(p.idx_head_dim) + ulong(tid);
            out_iq[o_idx] = f32_to_bf16(sv[tid]);
        }
        return;
    }

    if (blk == cut_iq && tid < p.idx_head_dim) {
        uint stride_iqk = (p.n_idx + 1u) * p.idx_head_dim;
        ulong src_i = ulong(t_idx) * ulong(stride_iqk) + ulong(p.n_idx) * ulong(p.idx_head_dim) + ulong(tid);
        ulong dst_i = ulong(pos) * ulong(p.idx_head_dim) + ulong(tid);
        raw_ik_cache[dst_i] = iqk_in[src_i];
    }
}

// Updates pooled_k[b] for newly closed 4-token blocks and scores all blocks when num_blocks > budget_blocks.
// Grid: (ceil(max(num_blocks_end, 1) / 4), t_count, 1), Threadgroup: (128, 1, 1).
kernel void qwen4_qsa_indexer_update_and_score(
    device const ushort* raw_ik [[buffer(0)]],
    device const float* k_ln_p1 [[buffer(1)]],
    device const float* rope_inv_freq [[buffer(2)]],
    device ushort* pooled_k [[buffer(3)]],
    device const ushort* iq [[buffer(4)]],
    device float* out_scores [[buffer(5)]],
    constant MslQwen4QsaIdxParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sp[4 * 128];
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count) {
        return;
    }
    uint end_len = p.start_pos + t_idx + 1u;
    uint num_blocks = end_len >> 2;
    uint b = tg_id.x * 4u + simd_id;
    if (b >= num_blocks) {
        return;
    }

    uint prev_blocks = p.start_pos >> 2;
    uint b_pos = b << 2;
    uint w_off = simd_id * 128u;
    uint half_rot = p.rotary_dim >> 1;

    if (b >= prev_blocks) {
        float mean4[4];
        float sq = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            uint d = lane + c * 32u;
            float acc = 0.0f;
            if (d < p.idx_head_dim) {
                for (uint sub = 0u; sub < 4u; ++sub) {
                    acc += bf16_to_f32(raw_ik[ulong(b_pos + sub) * ulong(p.idx_head_dim) + ulong(d)]);
                }
                acc *= 0.25f;
            }
            mean4[c] = acc;
            sq += acc * acc;
        }
        float tot_sq = simd_sum(sq);
        float inv = rsqrt(tot_sq / float(p.idx_head_dim) + p.eps);
        for (uint c = 0u; c < 4u; ++c) {
            uint d = lane + c * 32u;
            if (d < p.idx_head_dim) {
                sp[w_off + d] = mean4[c] * inv * k_ln_p1[d];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < half_rot) {
            float x0 = sp[w_off + lane];
            float x1 = sp[w_off + lane + half_rot];
            float ang = float(b_pos) * rope_inv_freq[lane];
            float cs = cos(ang);
            float sn = sin(ang);
            sp[w_off + lane] = x0 * cs - x1 * sn;
            sp[w_off + lane + half_rot] = x1 * cs + x0 * sn;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0u; c < 4u; ++c) {
            uint d = lane + c * 32u;
            if (d < p.idx_head_dim) {
                pooled_k[ulong(b) * ulong(p.idx_head_dim) + ulong(d)] = f32_to_bf16(sp[w_off + d]);
            }
        }
    }

    if (num_blocks <= p.budget_blocks) {
        return;
    }

    float k_chunk[4];
    for (uint c = 0u; c < 4u; ++c) {
        uint d = lane + c * 32u;
        k_chunk[c] = (d < p.idx_head_dim)
            ? bf16_to_f32(pooled_k[ulong(b) * ulong(p.idx_head_dim) + ulong(d)])
            : 0.0f;
    }

    float score = 0.0f;
    for (uint h = 0u; h < p.n_idx; ++h) {
        ulong q_base = (ulong(t_idx) * ulong(p.n_idx) + ulong(h)) * ulong(p.idx_head_dim);
        float dot = 0.0f;
        for (uint c = 0u; c < 4u; ++c) {
            uint d = lane + c * 32u;
            if (d < p.idx_head_dim) {
                dot += bf16_to_f32(iq[q_base + ulong(d)]) * k_chunk[c];
            }
        }
        float wdot = simd_sum(dot);
        score += max(wdot, 0.0f);
    }
    score *= 0.088388348f;
    if (lane == 0u) {
        out_scores[ulong(t_idx) * ulong(p.max_blocks) + ulong(b)] = (score <= 0.0f) ? 0.0f : score;
    }
}

// Deterministic O(N) radix top-budget_blocks selection (smaller block index breaks ties).
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_qsa_indexer_top512(
    device const float* scores [[buffer(0)]],
    device uint* out_sel [[buffer(1)]],
    device uint* out_count [[buffer(2)]],
    constant MslQwen4QsaTopkParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]]
) {
    threadgroup atomic_uint bins[16];
    threadgroup uint prefix_rem[2];
    threadgroup atomic_uint write_cnt;

    if (t_idx >= p.t_count) {
        return;
    }
    uint end_len = p.start_pos + t_idx + 1u;
    uint num_blocks = end_len >> 2;
    ulong sel_base = ulong(t_idx) * ulong(p.budget_blocks);

    if (num_blocks <= p.budget_blocks) {
        if (tid == 0u) {
            out_count[t_idx] = num_blocks;
        }
        for (uint b = tid; b < num_blocks; b += 256u) {
            out_sel[sel_base + ulong(b)] = b;
        }
        return;
    }

    ulong sc_base = ulong(t_idx) * ulong(p.max_blocks);
    uint prefix_val = 0u;
    uint rem_k = p.budget_blocks;

    for (int shift = 28; shift >= 0; shift -= 4) {
        if (tid < 16u) {
            atomic_store_explicit(&bins[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint u_shift = uint(shift);
        uint upper_shift = u_shift + 4u;
        for (uint b = tid; b < num_blocks; b += 256u) {
            uint key = as_type<uint>(scores[sc_base + ulong(b)]);
            bool match = (shift == 28) ? true : ((key >> upper_shift) == prefix_val);
            if (match) {
                uint nib = (key >> u_shift) & 15u;
                atomic_fetch_add_explicit(&bins[nib], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint cur_rem = rem_k;
            uint win_nb = 0u;
            for (int nb = 15; nb >= 0; --nb) {
                uint bcnt = atomic_load_explicit(&bins[uint(nb)], memory_order_relaxed);
                if (cur_rem > bcnt && nb > 0) {
                    cur_rem -= bcnt;
                } else {
                    win_nb = uint(nb);
                    break;
                }
            }
            prefix_rem[0] = (prefix_val << 4) | win_nb;
            prefix_rem[1] = cur_rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_val = prefix_rem[0];
        rem_k = prefix_rem[1];
    }

    uint thresh = prefix_val;
    if (tid == 0u) {
        atomic_store_explicit(&write_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < num_blocks; b += 256u) {
        uint key = as_type<uint>(scores[sc_base + ulong(b)]);
        if (key > thresh) {
            uint slot = atomic_fetch_add_explicit(&write_cnt, 1u, memory_order_relaxed);
            if (slot < p.budget_blocks) {
                out_sel[sel_base + ulong(slot)] = b;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cur_cnt = atomic_load_explicit(&write_cnt, memory_order_relaxed);
        for (uint b = 0u; b < num_blocks && cur_cnt < p.budget_blocks; ++b) {
            uint key = as_type<uint>(scores[sc_base + ulong(b)]);
            if (key == thresh) {
                out_sel[sel_base + ulong(cur_cnt)] = b;
                cur_cnt += 1u;
            }
        }
        out_count[t_idx] = p.budget_blocks;
    }
}

// Split-K QSA sparse GQA attention: 256 threads per head_dim across (split, q_head, t_idx).
// Grid: (num_splits, n_q, t_count), Threadgroup: (256, 1, 1).
kernel void qwen4_qsa_attention_splitk(
    device const ushort* q [[buffer(0)]],
    device const uchar* kv_k [[buffer(1)]],
    device const uchar* kv_v [[buffer(2)]],
    device const float* kv_scale_k [[buffer(3)]],
    device const float* kv_scale_v [[buffer(4)]],
    device const uint* sel_blocks [[buffer(5)]],
    device const uint* sel_counts [[buffer(6)]],
    device float* out_o [[buffer(7)]],
    device float* out_m [[buffer(8)]],
    device float* out_l [[buffer(9)]],
    constant MslQwen4QsaAttnParams& p [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[8];
    threadgroup float s_dot;

    uint split = tg_id.x;
    uint qh = tg_id.y;
    uint t_idx = tg_id.z;
    if (t_idx >= p.t_count || qh >= p.n_q || split >= p.num_splits) {
        return;
    }

    uint seq_len = p.start_pos + t_idx + 1u;
    uint total_blocks = seq_len >> 2;
    uint tail_start = total_blocks << 2;
    uint tail_len = seq_len - tail_start;
    uint q_per_kv = max(p.n_q / max(p.n_kv, 1u), 1u);
    uint kvh = qh / q_per_kv;

    bool d_active = tid < p.head_dim;
    ulong q_off = (ulong(t_idx) * ulong(p.n_q) + ulong(qh)) * ulong(p.head_dim) + ulong(tid);
    float q_f = d_active ? bf16_to_f32(q[q_off]) : 0.0f;

    bool is_sparse = total_blocks > p.budget_blocks;
    uint sel_cnt = is_sparse ? sel_counts[t_idx] : total_blocks;
    uint block_tokens = sel_cnt << 2;
    uint n_vis = block_tokens + tail_len;
    ulong sel_row = ulong(t_idx) * ulong(p.budget_blocks);

    float m_cur = NEG_INF_SENTINEL;
    float l_cur = 0.0f;
    float o_acc = 0.0f;

    for (uint vis = split; vis < n_vis; vis += p.num_splits) {
        uint kv_pos;
        if (vis >= block_tokens) {
            kv_pos = tail_start + (vis - block_tokens);
        } else {
            uint blk_i = vis >> 2;
            uint sub_i = vis & 3u;
            uint phys_blk = is_sparse ? sel_blocks[sel_row + ulong(blk_i)] : blk_i;
            kv_pos = (phys_blk << 2) + sub_i;
        }

        ulong kv_head_idx = ulong(kv_pos) * ulong(p.n_kv) + ulong(kvh);
        ulong kv_el = kv_head_idx * ulong(p.head_dim) + ulong(tid);
        float k_f = 0.0f;
        float v_f = 0.0f;
        if (d_active) {
            if (p.kv_is_int8 != 0u) {
                device const char* k_i8 = reinterpret_cast<device const char*>(kv_k);
                device const char* v_i8 = reinterpret_cast<device const char*>(kv_v);
                k_f = float(int(k_i8[kv_el])) * kv_scale_k[kv_head_idx];
                v_f = float(int(v_i8[kv_el])) * kv_scale_v[kv_head_idx];
            } else {
                device const ushort* k_bf = reinterpret_cast<device const ushort*>(kv_k);
                device const ushort* v_bf = reinterpret_cast<device const ushort*>(kv_v);
                k_f = bf16_to_f32(k_bf[kv_el]);
                v_f = bf16_to_f32(v_bf[kv_el]);
            }
        }

        float tot_dot = block256_sum(q_f * k_f, tid, simd_id, lane, sm);
        if (tid == 0u) {
            s_dot = tot_dot * p.attn_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s = s_dot;
        float m_next = max(m_cur, s);
        float alpha = (l_cur > 0.0f) ? exp(max(m_cur - m_next, -80.0f)) : 0.0f;
        float beta = exp(max(s - m_next, -80.0f));
        l_cur = l_cur * alpha + beta;
        o_acc = o_acc * alpha + beta * v_f;
        m_cur = m_next;
    }

    ulong split_slot = (ulong(t_idx) * ulong(p.n_q) + ulong(qh)) * ulong(p.num_splits) + ulong(split);
    if (d_active) {
        out_o[split_slot * ulong(p.head_dim) + ulong(tid)] = o_acc;
    }
    if (tid == 0u) {
        out_m[split_slot] = m_cur;
        out_l[split_slot] = l_cur;
    }
}

// Merges Split-K QSA partials across num_splits and applies sigmoid output gate.
// Grid: (n_q, t_count, 1), Threadgroup: (256, 1, 1).
kernel void qwen4_qsa_attention_merge_sigmoid(
    device const float* part_o [[buffer(0)]],
    device const float* part_m [[buffer(1)]],
    device const float* part_l [[buffer(2)]],
    device const ushort* gate [[buffer(3)]],
    device ushort* out_y [[buffer(4)]],
    constant MslQwen4QsaMergeParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]]
) {
    uint qh = tg_id.x;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count || qh >= p.n_q || tid >= p.head_dim) {
        return;
    }
    ulong base_slot = (ulong(t_idx) * ulong(p.n_q) + ulong(qh)) * ulong(p.num_splits);

    float g_m = NEG_INF_SENTINEL;
    for (uint s = 0u; s < p.num_splits; ++s) {
        ulong ss = base_slot + ulong(s);
        if (part_l[ss] > 0.0f) {
            g_m = max(g_m, part_m[ss]);
        }
    }

    float sum_l = 0.0f;
    float sum_o = 0.0f;
    for (uint s = 0u; s < p.num_splits; ++s) {
        ulong ss = base_slot + ulong(s);
        float lv = part_l[ss];
        if (lv > 0.0f) {
            float w = exp(max(part_m[ss] - g_m, -80.0f));
            sum_l += lv * w;
            sum_o += part_o[ss * ulong(p.head_dim) + ulong(tid)] * w;
        }
    }

    float y = sum_o / max(sum_l, 1e-12f);
    ulong yg_idx = (ulong(t_idx) * ulong(p.n_q) + ulong(qh)) * ulong(p.head_dim) + ulong(tid);
    float g_val = bf16_to_f32(gate[yg_idx]);
    out_y[yg_idx] = f32_to_bf16(y * sigmoid_clamped_f32(g_val));
}
"#,
    );
    s
}
