use super::MSL_COMMON_HEADER;

pub fn build_msl_transformer_module() -> String {
    let mut s = String::with_capacity(24576);
    s.push_str(MSL_COMMON_HEADER);
    s.push_str(
        r#"
// Gathers `embed_w[tokens[t]] * scale` into BF16 `out[t, 0..h_dim]`.
// Grid: (ceil(h_dim / 256), t_count, 1), Threadgroup: (256, 1, 1).
kernel void embed_gather_scaled_bf16(
    device const uint* tokens [[buffer(0)]],
    device const ushort* embed_w [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant MslEmbedParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t_idx = gid.y;
    if (d >= p.h_dim || t_idx >= p.t_count) {
        return;
    }
    uint tok = tokens[t_idx];
    float val = (tok < p.vocab_size)
        ? (bf16_to_f32(embed_w[ulong(tok) * ulong(p.h_dim) + ulong(d)]) * p.scale)
        : 0.0f;
    out[ulong(t_idx) * ulong(p.h_dim) + ulong(d)] = f32_to_bf16(val);
}

// Per-token RMSNorm BF16 -> BF16 with optional weight (+ add_one).
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1).
kernel void rmsnorm_bf16(
    device const ushort* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant MslNormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_red[8];
    if (t_idx >= p.t_count) {
        return;
    }
    ulong row_off = ulong(t_idx) * ulong(p.h_dim);
    float sq = 0.0f;
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float xf = bf16_to_f32(x[row_off + ulong(d)]);
        sq += xf * xf;
    }
    float tot = block256_sum(sq, tid, simd_id, lane, sm_red);
    float inv = rsqrt(tot / float(p.h_dim) + p.eps);

    for (uint d = tid; d < p.h_dim; d += 256u) {
        float xf = bf16_to_f32(x[row_off + ulong(d)]);
        float w = (p.has_weight != 0u) ? (weight[d] + p.add_one) : 1.0f;
        out[row_off + ulong(d)] = f32_to_bf16(xf * inv * w);
    }
}

// Fused `residual += delta` (+ optional `layer_scalar`) and optional pre-norm into `out_norm`.
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1).
kernel void residual_add_rmsnorm_bf16(
    device ushort* residual [[buffer(0)]],
    device const ushort* delta [[buffer(1)]],
    device const float* next_weight [[buffer(2)]],
    device ushort* out_norm [[buffer(3)]],
    constant MslNormParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_red[8];
    if (t_idx >= p.t_count) {
        return;
    }
    ulong row_off = ulong(t_idx) * ulong(p.h_dim);
    float sq = 0.0f;
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float added = (bf16_to_f32(residual[row_off + ulong(d)]) + bf16_to_f32(delta[row_off + ulong(d)]))
            * p.layer_scalar;
        residual[row_off + ulong(d)] = f32_to_bf16(added);
        sq += added * added;
    }
    if (p.has_next != 0u) {
        float tot = block256_sum(sq, tid, simd_id, lane, sm_red);
        float inv = rsqrt(tot / float(p.h_dim) + p.eps);
        for (uint d = tid; d < p.h_dim; d += 256u) {
            float r = bf16_to_f32(residual[row_off + ulong(d)]);
            float w = (p.has_next_weight != 0u) ? (next_weight[d] + p.add_one) : 1.0f;
            out_norm[row_off + ulong(d)] = f32_to_bf16(r * inv * w);
        }
    }
}

// Gemma2/3/4 post-norm residual + optional next pre-norm:
// `delta_norm = rmsnorm(delta, post_weight)`, `residual = (residual + delta_norm) * layer_scalar`,
// and when `has_next != 0`, `next_out = rmsnorm(residual, next_weight)`.
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1).
kernel void post_norm_residual_pre_norm_bf16(
    device ushort* residual [[buffer(0)]],
    device const ushort* delta [[buffer(1)]],
    device const float* post_weight [[buffer(2)]],
    device const float* next_weight [[buffer(3)]],
    device ushort* next_out [[buffer(4)]],
    constant MslNormParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_red[8];
    if (t_idx >= p.t_count) {
        return;
    }
    ulong row_off = ulong(t_idx) * ulong(p.h_dim);

    float sq_d = 0.0f;
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float df = bf16_to_f32(delta[row_off + ulong(d)]);
        sq_d += df * df;
    }
    float tot_d = block256_sum(sq_d, tid, simd_id, lane, sm_red);
    float post_inv = rsqrt(tot_d / float(p.h_dim) + p.eps);

    float sq_r = 0.0f;
    for (uint d = tid; d < p.h_dim; d += 256u) {
        float rf = bf16_to_f32(residual[row_off + ulong(d)]);
        float df = bf16_to_f32(delta[row_off + ulong(d)]);
        float pw = (p.has_weight != 0u) ? (post_weight[d] + p.add_one) : 1.0f;
        float r_new = (rf + df * post_inv * pw) * p.layer_scalar;
        residual[row_off + ulong(d)] = f32_to_bf16(r_new);
        sq_r += r_new * r_new;
    }

    if (p.has_next != 0u) {
        float tot_r = block256_sum(sq_r, tid, simd_id, lane, sm_red);
        float next_inv = rsqrt(tot_r / float(p.h_dim) + p.eps);
        for (uint d = tid; d < p.h_dim; d += 256u) {
            float rf = bf16_to_f32(residual[row_off + ulong(d)]);
            float nw = (p.has_next_weight != 0u) ? (next_weight[d] + p.add_one) : 1.0f;
            next_out[row_off + ulong(d)] = f32_to_bf16(rf * next_inv * nw);
        }
    }
}

// Fuses QKV bias + per-head Q/K RMSNorm + weightless V RMSNorm + k_eq_v + NeoX/interleaved/proportional RoPE + paged KV append.
// flags: bit0 = neox_rope, bit1 = v_norm, bit2 = k_eq_v, bit3 = proportional_rope.
// Paged KV layout: [phys_page, num_kv_heads, 64, head_dim] BF16.
// Grid: (num_heads + 2 * num_kv_heads, t_count, 1), Threadgroup: (256, 1, 1).
kernel void qk_norm_rope_paged_kv_append(
    device ushort* q_buf [[buffer(0)]],
    device const ushort* k_in [[buffer(1)]],
    device const ushort* v_in [[buffer(2)]],
    device const float* q_bias [[buffer(3)]],
    device const float* k_bias [[buffer(4)]],
    device const float* v_bias [[buffer(5)]],
    device const float* q_norm_w [[buffer(6)]],
    device const float* k_norm_w [[buffer(7)]],
    device const float* inv_freq [[buffer(8)]],
    device const uint* page_table [[buffer(9)]],
    device ushort* k_pool [[buffer(10)]],
    device ushort* v_pool [[buffer(11)]],
    constant MslQkNormRopeParams& p [[buffer(12)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_vec[512];
    threadgroup float sm_red[8];

    uint head_slot = tg_id.x;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count || head_slot >= (p.num_heads + 2u * p.num_kv_heads)) {
        return;
    }

    bool is_q = head_slot < p.num_heads;
    bool is_k = (!is_q) && (head_slot < p.num_heads + p.num_kv_heads);
    bool is_v = head_slot >= (p.num_heads + p.num_kv_heads);
    uint local_h = is_q ? head_slot : (is_k ? (head_slot - p.num_heads) : (head_slot - p.num_heads - p.num_kv_heads));

    ulong q_off = ulong(t_idx) * ulong(p.num_heads) + ulong(local_h);
    ulong kv_off = ulong(t_idx) * ulong(p.num_kv_heads) + ulong(local_h);
    bool k_eq_v = (p.flags & 4u) != 0u;

    float sq = 0.0f;
    for (uint d = tid; d < p.head_dim; d += 256u) {
        float val = 0.0f;
        if (is_q) {
            val = bf16_to_f32(q_buf[q_off * ulong(p.head_dim) + ulong(d)]);
            if (p.has_q_bias != 0u) {
                val += q_bias[ulong(local_h) * ulong(p.head_dim) + ulong(d)];
            }
        } else if (is_k || (is_v && k_eq_v)) {
            val = bf16_to_f32(k_in[kv_off * ulong(p.head_dim) + ulong(d)]);
            if (p.has_k_bias != 0u) {
                val += k_bias[ulong(local_h) * ulong(p.head_dim) + ulong(d)];
            }
        } else {
            val = bf16_to_f32(v_in[kv_off * ulong(p.head_dim) + ulong(d)]);
            if (p.has_v_bias != 0u) {
                val += v_bias[ulong(local_h) * ulong(p.head_dim) + ulong(d)];
            }
        }
        sm_vec[d] = val;
        sq += val * val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool apply_norm = (is_q && (p.has_q_norm != 0u))
        || (is_k && (p.has_k_norm != 0u))
        || (is_v && ((p.flags & 2u) != 0u));
    if (apply_norm) {
        float tot = block256_sum(sq, tid, simd_id, lane, sm_red);
        float inv = rsqrt(tot / float(p.head_dim) + p.eps);
        for (uint d = tid; d < p.head_dim; d += 256u) {
            float w = 1.0f;
            if (is_q && (p.has_q_norm != 0u)) {
                w = q_norm_w[d] + p.add_one;
            } else if (is_k && (p.has_k_norm != 0u)) {
                w = k_norm_w[d] + p.add_one;
            }
            sm_vec[d] = sm_vec[d] * inv * w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint pos = p.pos_start + t_idx;
    if (!is_v) {
        uint half_d = p.head_dim >> 1;
        uint pairs = min(p.rotary_dim >> 1, half_d);
        uint stride_neox = ((p.flags & 8u) != 0u) ? half_d : pairs;
        bool neox = (p.flags & 1u) != 0u;
        for (uint i = tid; i < pairs; i += 256u) {
            float angle = float(pos) * inv_freq[i];
            float sn = sin(angle);
            float cs = cos(angle);
            uint idx0 = neox ? i : (2u * i);
            uint idx1 = neox ? (i + stride_neox) : (2u * i + 1u);
            float x0 = sm_vec[idx0];
            float x1 = sm_vec[idx1];
            sm_vec[idx0] = x0 * cs - x1 * sn;
            sm_vec[idx1] = x0 * sn + x1 * cs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (is_q) {
        ulong dst_base = q_off * ulong(p.head_dim);
        for (uint d = tid; d < p.head_dim; d += 256u) {
            q_buf[dst_base + ulong(d)] = f32_to_bf16(sm_vec[d]);
        }
    } else {
        uint page_idx = pos >> 6;
        uint slot_in_page = pos & 63u;
        uint phys_page = page_table[page_idx];
        ulong pool_base = ((ulong(phys_page) * ulong(p.num_kv_heads) + ulong(local_h)) * ulong(64)
            + ulong(slot_in_page)) * ulong(p.head_dim);
        if (is_k) {
            for (uint d = tid; d < p.head_dim; d += 256u) {
                k_pool[pool_base + ulong(d)] = f32_to_bf16(sm_vec[d]);
            }
        } else {
            for (uint d = tid; d < p.head_dim; d += 256u) {
                v_pool[pool_base + ulong(d)] = f32_to_bf16(sm_vec[d]);
            }
        }
    }
}

inline void paged_gqa_attn_impl(
    device const ushort* q_buf,
    device const ushort* k_pool,
    device const ushort* v_pool,
    device const uint* page_table,
    device ushort* out_buf,
    constant MslAttnParams& p,
    threadgroup float* sm_q,
    threadgroup float* sm_m,
    threadgroup float* sm_l,
    threadgroup float* sm_o,
    uint tid,
    uint2 tg_id,
    uint simd_id,
    uint lane
) {
    uint qh = tg_id.x;
    uint t_idx = tg_id.y;
    if (qh >= p.num_heads || t_idx >= p.t_count) {
        return;
    }

    uint gqa_group = p.num_heads / max(p.num_kv_heads, 1u);
    uint kvh = qh / max(gqa_group, 1u);
    ulong q_base = (ulong(t_idx) * ulong(p.num_heads) + ulong(qh)) * ulong(p.head_dim);

    for (uint d = tid; d < p.head_dim; d += 256u) {
        sm_q[d] = bf16_to_f32(q_buf[q_base + ulong(d)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint q_pos = p.pos_start + t_idx;
    uint k_end = q_pos + 1u;
    uint k_start = (p.sliding_window > 0u && k_end > p.sliding_window)
        ? (k_end - p.sliding_window)
        : 0u;
    uint n_chunks = (p.head_dim + 31u) >> 5;

    float m_loc = NEG_INF_SENTINEL;
    float l_loc = 0.0f;
    float o_loc[16];
    for (uint c = 0u; c < 16u; ++c) {
        o_loc[c] = 0.0f;
    }

    for (uint k_pos = k_start + simd_id; k_pos < k_end; k_pos += 8u) {
        uint page_idx = k_pos >> 6;
        uint slot = k_pos & 63u;
        uint phys = page_table[page_idx];
        ulong kv_base = ((ulong(phys) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(64)
            + ulong(slot)) * ulong(p.head_dim);

        float dot = 0.0f;
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) {
                dot += sm_q[d] * bf16_to_f32(k_pool[kv_base + ulong(d)]);
            }
        }
        float score = simd_sum(dot) * p.scale;
        if (p.softcap > 0.0f) {
            score = p.softcap * tanh_clamped_f32(score / p.softcap);
        }

        float new_m = max(m_loc, score);
        float alpha = (l_loc > 0.0f) ? exp(m_loc - new_m) : 0.0f;
        float w = exp(score - new_m);
        m_loc = new_m;
        l_loc = l_loc * alpha + w;
        for (uint c = 0u; c < n_chunks; ++c) {
            uint d = c * 32u + lane;
            float vv = (d < p.head_dim) ? bf16_to_f32(v_pool[kv_base + ulong(d)]) : 0.0f;
            o_loc[c] = o_loc[c] * alpha + w * vv;
        }
    }

    if (lane == 0u) {
        sm_m[simd_id] = m_loc;
        sm_l[simd_id] = l_loc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_glob = NEG_INF_SENTINEL;
    for (uint st = 0u; st < 8u; ++st) {
        if (sm_l[st] > 0.0f) {
            m_glob = max(m_glob, sm_m[st]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale_s = (l_loc > 0.0f) ? exp(m_loc - m_glob) : 0.0f;
    if (lane == 0u) {
        sm_l[simd_id] = l_loc * scale_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float l_glob = 0.0f;
    for (uint st = 0u; st < 8u; ++st) {
        l_glob += sm_l[st];
    }
    float inv_l = (l_glob > 0.0f) ? (1.0f / l_glob) : 0.0f;

    for (uint c = 0u; c < n_chunks; ++c) {
        sm_o[simd_id * 32u + lane] = o_loc[c] * scale_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            uint d = c * 32u + lane;
            if (d < p.head_dim) {
                float tot_o = 0.0f;
                for (uint st = 0u; st < 8u; ++st) {
                    tot_o += sm_o[st * 32u + lane];
                }
                out_buf[q_base + ulong(d)] = f32_to_bf16(tot_o * inv_l);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Single-token decode paged GQA with online softmax, sliding window, and optional softcap.
// Grid: (num_heads, 1, 1), Threadgroup: (256, 1, 1).
kernel void paged_gqa_flash_decode(
    device const ushort* q_buf [[buffer(0)]],
    device const ushort* k_pool [[buffer(1)]],
    device const ushort* v_pool [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device ushort* out_buf [[buffer(4)]],
    constant MslAttnParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_q[512];
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[256];
    paged_gqa_attn_impl(
        q_buf, k_pool, v_pool, page_table, out_buf, p,
        sm_q, sm_m, sm_l, sm_o,
        tid, tg_id, simd_id, lane
    );
}

// Causal batched prefill paged GQA with online softmax, sliding window, and optional softcap.
// Grid: (num_heads, t_count, 1), Threadgroup: (256, 1, 1).
kernel void paged_gqa_prefill_causal(
    device const ushort* q_buf [[buffer(0)]],
    device const ushort* k_pool [[buffer(1)]],
    device const ushort* v_pool [[buffer(2)]],
    device const uint* page_table [[buffer(3)]],
    device ushort* out_buf [[buffer(4)]],
    constant MslAttnParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_q[512];
    threadgroup float sm_m[8];
    threadgroup float sm_l[8];
    threadgroup float sm_o[256];
    paged_gqa_attn_impl(
        q_buf, k_pool, v_pool, page_table, out_buf, p,
        sm_q, sm_m, sm_l, sm_o,
        tid, tg_id, simd_id, lane
    );
}

// Applies in-place softcap `logits[i] = softcap * tanh(logits[i] / softcap)` when softcap > 0.
// Grid: (ceil(n / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void logit_softcap_f32(
    device float* logits [[buffer(0)]],
    constant MslSoftcapParams& p [[buffer(1)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.n || p.softcap <= 0.0f) {
        return;
    }
    logits[idx] = p.softcap * tanh_clamped_f32(logits[idx] / p.softcap);
}

// Elementwise output gating in-place: y[i] = f32_to_bf16(bf16_to_f32(y[i]) * sigmoid(bf16_to_f32(gate[i]))).
// Grid: (ceil(n / 256), 1, 1), Threadgroup: (256, 1, 1).
kernel void mul_sigmoid_inplace_bf16(
    device ushort* y [[buffer(0)]],
    device const ushort* gate [[buffer(1)]],
    constant MslSoftcapParams& p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.n) {
        return;
    }
    float v = bf16_to_f32(y[idx]);
    float g = sigmoid_clamped_f32(bf16_to_f32(gate[idx]));
    y[idx] = f32_to_bf16(v * g);
}
"#,
    );
    s
}

pub fn build_msl_moe_lmhead_module() -> String {
    let mut s = String::with_capacity(32768);
    s.push_str(MSL_COMMON_HEADER);
    s.push_str(
        r#"
inline float block256_max_f32(
    float val,
    uint tid,
    uint simd_id,
    uint lane,
    threadgroup float sm[8]
) {
    float wmax = simd_max(val);
    if (lane == 0u) {
        sm[simd_id] = wmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (tid < 8u) ? sm[tid] : NEG_INF_SENTINEL;
    if (simd_id == 0u) {
        total = simd_max(total);
        if (tid == 0u) {
            sm[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = sm[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

inline uint block256_min_u32(
    uint val,
    uint tid,
    uint simd_id,
    uint lane,
    threadgroup uint sm[8]
) {
    uint wmin = simd_min(val);
    if (lane == 0u) {
        sm[simd_id] = wmin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total = (tid < 8u) ? sm[tid] : 0xFFFFFFFFu;
    if (simd_id == 0u) {
        total = simd_min(total);
        if (tid == 0u) {
            sm[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint out = sm[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// Softmax router + top-K selection (tie-break on smaller ID) + optional shared expert gate.
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1). Supports num_experts <= 512.
kernel void moe_route_and_shared_gate(
    device const float* logits [[buffer(0)]],
    device const ushort* x [[buffer(1)]],
    device const ushort* shared_gate_w [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],
    device float* out_weights [[buffer(4)]],
    device float* out_shared_scale [[buffer(5)]],
    constant MslMoeRouteParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_probs[512];
    threadgroup uint sm_used[512];
    threadgroup float sm_f[8];
    threadgroup uint sm_u[8];

    if (t_idx >= p.t_count) {
        return;
    }

    uint ne = min(p.num_experts, 512u);
    ulong l_base = ulong(t_idx) * ulong(p.num_experts);

    float loc_max = NEG_INF_SENTINEL;
    for (uint e = tid; e < ne; e += 256u) {
        float lv = logits[l_base + ulong(e)];
        sm_probs[e] = lv;
        sm_used[e] = 0u;
        loc_max = max(loc_max, lv);
    }
    float gmax = block256_max_f32(loc_max, tid, simd_id, lane, sm_f);

    float loc_sum = 0.0f;
    for (uint e = tid; e < ne; e += 256u) {
        float ex = exp(sm_probs[e] - gmax);
        sm_probs[e] = ex;
        loc_sum += ex;
    }
    float gsum = block256_sum(loc_sum, tid, simd_id, lane, sm_f);
    float inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    for (uint e = tid; e < ne; e += 256u) {
        sm_probs[e] *= inv_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.has_shared_gate != 0u) {
        ulong x_base = ulong(t_idx) * ulong(p.h_dim);
        float d_dot = 0.0f;
        for (uint d = tid; d < p.h_dim; d += 256u) {
            d_dot += bf16_to_f32(x[x_base + ulong(d)]) * bf16_to_f32(shared_gate_w[d]);
        }
        float tot_sg = block256_sum(d_dot, tid, simd_id, lane, sm_f);
        if (tid == 0u) {
            out_shared_scale[t_idx] = sigmoid_clamped_f32(tot_sg);
        }
    } else if (tid == 0u) {
        out_shared_scale[t_idx] = 1.0f;
    }

    float sel_sum = 0.0f;
    ulong out_base = ulong(t_idx) * ulong(p.top_k);
    for (uint k_i = 0u; k_i < p.top_k; ++k_i) {
        float best_p = NEG_INF_SENTINEL;
        uint best_e = 0xFFFFFFFFu;
        for (uint e = tid; e < ne; e += 256u) {
            if (sm_used[e] == 0u) {
                float pv = sm_probs[e];
                if (best_e == 0xFFFFFFFFu || pv > best_p) {
                    best_p = pv;
                    best_e = e;
                }
            }
        }
        float win_p = block256_max_f32(best_p, tid, simd_id, lane, sm_f);
        uint cand_id = (best_e != 0xFFFFFFFFu && best_p == win_p) ? best_e : 0xFFFFFFFFu;
        uint win_e = block256_min_u32(cand_id, tid, simd_id, lane, sm_u);
        if (tid == 0u && win_e < ne) {
            sm_used[win_e] = 1u;
            out_ids[out_base + ulong(k_i)] = win_e;
            out_weights[out_base + ulong(k_i)] = win_p;
            sel_sum += win_p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u && p.norm_topk_prob != 0u) {
        float denom = max(sel_sum, 1e-12f);
        for (uint k_i = 0u; k_i < p.top_k; ++k_i) {
            out_weights[out_base + ulong(k_i)] /= denom;
        }
    }
}

// MoE gate+up activation kernel (BF16), handles arbitrary t_count >= 1 and top_k.
// Grid: (ceil(inter_dim / 8), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_up_act_bf16(
    device const ushort* x [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const ushort* gate_up_w [[buffer(2)]],
    device ushort* out_h [[buffer(3)]],
    constant MslMoeFfnParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint t_idx = tk_slot / p.top_k;
    uint eid = topk_ids[tk_slot];
    uint row = tg_id.x * 8u + simd_id;
    bool active = row < p.inter_dim;

    ulong x_base = ulong(t_idx) * ulong(p.h_dim);
    ulong exp_base = ulong(eid) * ulong(2u * p.inter_dim) * ulong(p.h_dim);
    ulong gw_base = exp_base + ulong(row) * ulong(p.h_dim);
    ulong uw_base = exp_base + ulong(row + p.inter_dim) * ulong(p.h_dim);

    float cg = 0.0f;
    float cu = 0.0f;
    for (uint k0 = 0u; k0 < p.h_dim; k0 += 1024u) {
        uint tile = min(1024u, p.h_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(x[x_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint k = lane; k < tile; k += 32u) {
                float xv = sx[k];
                cg += bf16_to_f32(gate_up_w[gw_base + ulong(k0 + k)]) * xv;
                cu += bf16_to_f32(gate_up_w[uw_base + ulong(k0 + k)]) * xv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        float sg = simd_sum(cg);
        float su = simd_sum(cu);
        if (lane == 0u) {
            out_h[ulong(tk_slot) * ulong(p.inter_dim) + ulong(row)] =
                f32_to_bf16(moe_act_select(sg, p.act_kind) * su);
        }
    }
}

// MoE gate+up activation kernel (FP8 with per-row float scales).
// Grid: (ceil(inter_dim / 8), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_up_act_fp8(
    device const ushort* x [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const uchar* gate_up_w [[buffer(2)]],
    device const float* gate_up_scales [[buffer(3)]],
    device ushort* out_h [[buffer(4)]],
    constant MslMoeFfnParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint t_idx = tk_slot / p.top_k;
    uint eid = topk_ids[tk_slot];
    uint row = tg_id.x * 8u + simd_id;
    bool active = row < p.inter_dim;

    ulong x_base = ulong(t_idx) * ulong(p.h_dim);
    ulong gr = ulong(eid) * ulong(2u * p.inter_dim) + ulong(row);
    ulong ur = gr + ulong(p.inter_dim);
    ulong gw_base = gr * ulong(p.h_dim);
    ulong uw_base = ur * ulong(p.h_dim);

    float cg = 0.0f;
    float cu = 0.0f;
    for (uint k0 = 0u; k0 < p.h_dim; k0 += 1024u) {
        uint tile = min(1024u, p.h_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(x[x_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint k = lane; k < tile; k += 32u) {
                float xv = sx[k];
                cg += e4m3_to_f32(gate_up_w[gw_base + ulong(k0 + k)]) * xv;
                cu += e4m3_to_f32(gate_up_w[uw_base + ulong(k0 + k)]) * xv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        float sg = simd_sum(cg) * gate_up_scales[gr];
        float su = simd_sum(cu) * gate_up_scales[ur];
        if (lane == 0u) {
            out_h[ulong(tk_slot) * ulong(p.inter_dim) + ulong(row)] =
                f32_to_bf16(moe_act_select(sg, p.act_kind) * su);
        }
    }
}

// MoE gate+up activation kernel (NVFP4 without Hadamard, matching PTX MoE experts).
// Grid: (ceil(inter_dim / 8), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_up_act_nvfp4(
    device const ushort* x [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const uchar* gate_up_packed [[buffer(2)]],
    device const uchar* gate_up_scales [[buffer(3)]],
    device const float* gate_scale2 [[buffer(4)]],
    device const float* up_scale2 [[buffer(5)]],
    device ushort* out_h [[buffer(6)]],
    constant MslMoeFfnParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint t_idx = tk_slot / p.top_k;
    uint eid = topk_ids[tk_slot];
    uint row = tg_id.x * 8u + simd_id;
    bool active = row < p.inter_dim;

    uint half_cols = p.h_dim >> 1;
    uint blk_cols = p.h_dim >> 4;
    ulong x_base = ulong(t_idx) * ulong(p.h_dim);
    ulong gr = ulong(eid) * ulong(2u * p.inter_dim) + ulong(row);
    ulong ur = gr + ulong(p.inter_dim);
    ulong gw_base = gr * ulong(half_cols);
    ulong uw_base = ur * ulong(half_cols);
    ulong gs_base = gr * ulong(blk_cols);
    ulong us_base = ur * ulong(blk_cols);

    float cg = 0.0f;
    float cu = 0.0f;
    for (uint k0 = 0u; k0 < p.h_dim; k0 += 1024u) {
        uint tile = min(1024u, p.h_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(x[x_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            uint n_blks = tile >> 4;
            uint blk0 = k0 >> 4;
            for (uint b = lane; b < n_blks; b += 32u) {
                uint gb = blk0 + b;
                uint s_off = b << 4;
                ulong pb = ulong(gb) * ulong(8);
                float dg = 0.0f;
                float du = 0.0f;
                for (uint i = 0u; i < 8u; ++i) {
                    uchar gb8 = gate_up_packed[gw_base + pb + ulong(i)];
                    uchar ub8 = gate_up_packed[uw_base + pb + ulong(i)];
                    float x0 = sx[s_off + i * 2u];
                    float x1 = sx[s_off + i * 2u + 1u];
                    dg += E2M1_LUT[gb8 & 0xFu] * x0 + E2M1_LUT[gb8 >> 4] * x1;
                    du += E2M1_LUT[ub8 & 0xFu] * x0 + E2M1_LUT[ub8 >> 4] * x1;
                }
                cg += dg * ue4m3_to_f32(gate_up_scales[gs_base + ulong(gb)]);
                cu += du * ue4m3_to_f32(gate_up_scales[us_base + ulong(gb)]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        float sg = simd_sum(cg) * gate_scale2[eid];
        float su = simd_sum(cu) * up_scale2[eid];
        if (lane == 0u) {
            out_h[ulong(tk_slot) * ulong(p.inter_dim) + ulong(row)] =
                f32_to_bf16(moe_act_select(sg, p.act_kind) * su);
        }
    }
}

// MoE down combine (BF16) -> y_accum[t * top_k + k_slot, h_dim] (f32).
// Grid: (ceil(h_dim / 8), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_down_combine_bf16(
    device const ushort* moe_h [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const ushort* down_w [[buffer(3)]],
    device float* y_accum [[buffer(4)]],
    constant MslMoeFfnParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint eid = topk_ids[tk_slot];
    float rw = topk_weights[tk_slot];
    uint row = tg_id.x * 8u + simd_id;
    bool active = row < p.h_dim;

    ulong h_base = ulong(tk_slot) * ulong(p.inter_dim);
    ulong dr = ulong(eid) * ulong(p.h_dim) + ulong(row);
    ulong dw_base = dr * ulong(p.inter_dim);

    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.inter_dim; k0 += 1024u) {
        uint tile = min(1024u, p.inter_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(moe_h[h_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint k = lane; k < tile; k += 32u) {
                acc += bf16_to_f32(down_w[dw_base + ulong(k0 + k)]) * sx[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        float tot = simd_sum(acc) * rw;
        if (lane == 0u) {
            y_accum[ulong(tk_slot) * ulong(p.h_dim) + ulong(row)] = tot;
        }
    }
}

// MoE down combine (FP8 with per-row float scales).
// Grid: (ceil(h_dim / 8), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_down_combine_fp8(
    device const ushort* moe_h [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const uchar* down_w [[buffer(3)]],
    device const float* down_scales [[buffer(4)]],
    device float* y_accum [[buffer(5)]],
    constant MslMoeFfnParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint eid = topk_ids[tk_slot];
    float rw = topk_weights[tk_slot];
    uint row = tg_id.x * 8u + simd_id;
    bool active = row < p.h_dim;

    ulong h_base = ulong(tk_slot) * ulong(p.inter_dim);
    ulong dr = ulong(eid) * ulong(p.h_dim) + ulong(row);
    ulong dw_base = dr * ulong(p.inter_dim);

    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.inter_dim; k0 += 1024u) {
        uint tile = min(1024u, p.inter_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(moe_h[h_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint k = lane; k < tile; k += 32u) {
                acc += e4m3_to_f32(down_w[dw_base + ulong(k0 + k)]) * sx[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        float tot = simd_sum(acc) * (down_scales[dr] * rw);
        if (lane == 0u) {
            y_accum[ulong(tk_slot) * ulong(p.h_dim) + ulong(row)] = tot;
        }
    }
}

// MoE down combine (NVFP4 without Hadamard, matching PTX MoE experts).
// Grid: (ceil(h_dim / 8), t_count * top_k, 1), Threadgroup: (256, 1, 1).
kernel void moe_down_combine_nvfp4(
    device const ushort* moe_h [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_weights [[buffer(2)]],
    device const uchar* down_packed [[buffer(3)]],
    device const uchar* down_scales [[buffer(4)]],
    device const float* down_scale2 [[buffer(5)]],
    device float* y_accum [[buffer(6)]],
    constant MslMoeFfnParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[1024];
    uint tk_slot = tg_id.y;
    if (tk_slot >= p.t_count * p.top_k) {
        return;
    }
    uint eid = topk_ids[tk_slot];
    float rw = topk_weights[tk_slot];
    uint row = tg_id.x * 8u + simd_id;
    bool active = row < p.h_dim;

    uint half_cols = p.inter_dim >> 1;
    uint blk_cols = p.inter_dim >> 4;
    ulong h_base = ulong(tk_slot) * ulong(p.inter_dim);
    ulong dr = ulong(eid) * ulong(p.h_dim) + ulong(row);
    ulong dw_base = dr * ulong(half_cols);
    ulong ds_base = dr * ulong(blk_cols);

    float acc = 0.0f;
    for (uint k0 = 0u; k0 < p.inter_dim; k0 += 1024u) {
        uint tile = min(1024u, p.inter_dim - k0);
        for (uint k = tid; k < tile; k += 256u) {
            sx[k] = bf16_to_f32(moe_h[h_base + ulong(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            uint n_blks = tile >> 4;
            uint blk0 = k0 >> 4;
            for (uint b = lane; b < n_blks; b += 32u) {
                uint gb = blk0 + b;
                uint s_off = b << 4;
                ulong pb = ulong(gb) * ulong(8);
                float d0 = 0.0f;
                for (uint i = 0u; i < 8u; ++i) {
                    uchar db = down_packed[dw_base + pb + ulong(i)];
                    d0 += E2M1_LUT[db & 0xFu] * sx[s_off + i * 2u]
                        + E2M1_LUT[db >> 4] * sx[s_off + i * 2u + 1u];
                }
                acc += d0 * ue4m3_to_f32(down_scales[ds_base + ulong(gb)]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        float tot = simd_sum(acc) * (down_scale2[eid] * rw);
        if (lane == 0u) {
            y_accum[ulong(tk_slot) * ulong(p.h_dim) + ulong(row)] = tot;
        }
    }
}

// Deterministic reduction of routed MoE outputs + optional shared expert output into BF16.
// Grid: (ceil(h_dim / 256), t_count, 1), Threadgroup: (256, 1, 1).
kernel void moe_reduce_bf16(
    device const float* y_accum [[buffer(0)]],
    device const ushort* shared_y [[buffer(1)]],
    device const float* shared_scale [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    constant MslMoeReduceParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t_idx = gid.y;
    if (d >= p.h_dim || t_idx >= p.t_count) {
        return;
    }
    float acc = 0.0f;
    ulong base_slot = ulong(t_idx) * ulong(p.top_k);
    for (uint kk = 0u; kk < p.top_k; ++kk) {
        acc += y_accum[(base_slot + ulong(kk)) * ulong(p.h_dim) + ulong(d)];
    }
    ulong t_off = ulong(t_idx) * ulong(p.h_dim) + ulong(d);
    if (p.has_shared_y != 0u) {
        float sg = (p.has_shared_scale != 0u) ? shared_scale[t_idx] : 1.0f;
        acc += sg * bf16_to_f32(shared_y[t_off]);
    }
    out_bf16[t_off] = f32_to_bf16(acc);
}

// LM head full logits (BF16). Applies optional softcap when p.softcap > 0.
// Grid: (ceil(vocab / 8), t_count, 1), Threadgroup: (256, 1, 1).
kernel void lm_head_logits_bf16(
    device const ushort* h [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device float* out_logits [[buffer(2)]],
    constant MslLmHeadParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 8u + simd_id;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count || row >= p.vocab) {
        return;
    }
    ulong h_base = ulong(t_idx) * ulong(p.h_dim);
    ulong w_base = ulong(row) * ulong(p.h_dim);

    float acc = dot_bf16_row_vec(h + h_base, w + w_base, p.h_dim, lane);
    float score = simd_sum(acc);
    if (p.softcap > 0.0f) {
        score = p.softcap * tanh_clamped_f32(score / p.softcap);
    }
    if (lane == 0u) {
        out_logits[ulong(t_idx) * ulong(p.vocab) + ulong(row)] = score;
    }
}

// LM head full logits (FP8 with per-row scales).
// Grid: (ceil(vocab / 8), t_count, 1), Threadgroup: (256, 1, 1).
kernel void lm_head_logits_fp8(
    device const ushort* h [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* out_logits [[buffer(3)]],
    constant MslLmHeadParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 8u + simd_id;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count || row >= p.vocab) {
        return;
    }
    ulong h_base = ulong(t_idx) * ulong(p.h_dim);
    ulong w_base = ulong(row) * ulong(p.h_dim);

    float acc = dot_fp8_row_vec(h + h_base, w + w_base, p.h_dim, lane);
    float score = simd_sum(acc) * w_scales[row];
    if (p.softcap > 0.0f) {
        score = p.softcap * tanh_clamped_f32(score / p.softcap);
    }
    if (lane == 0u) {
        out_logits[ulong(t_idx) * ulong(p.vocab) + ulong(row)] = score;
    }
}

// LM head full logits (NVFP4 with optional Hadamard + scalar tensor_scale).
// Grid: (ceil(vocab / 8), t_count, 1), Threadgroup: (256, 1, 1).
kernel void lm_head_logits_nvfp4(
    device const ushort* h [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* w_scales [[buffer(2)]],
    device float* out_logits [[buffer(3)]],
    constant MslLmHeadParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[4096];
    uint row = tg_id.x * 8u + simd_id;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count) {
        return;
    }
    bool active = row < p.vocab;
    uint half_cols = p.h_dim >> 1;
    uint blk_cols = p.h_dim >> 4;
    ulong h_base = ulong(t_idx) * ulong(p.h_dim);
    ulong w_base = active ? (ulong(row) * ulong(half_cols)) : ulong(0);
    ulong s_base = active ? (ulong(row) * ulong(blk_cols)) : ulong(0);

    float acc = 0.0f;
    if (p.use_hadamard == 0u) {
        if (active) {
            device const uint2* wp = reinterpret_cast<device const uint2*>(w_packed + w_base);
            device const ushort4* x4 = reinterpret_cast<device const ushort4*>(h + h_base);
            for (uint gb = lane; gb < blk_cols; gb += 32u) {
                acc += dot_nvfp4_blk_global(wp[gb], w_scales[s_base + gb], x4 + (gb << 2));
            }
        }
    } else {
        device const uint2* wp = reinterpret_cast<device const uint2*>(w_packed + w_base);
        device const ushort4* x4_base = reinterpret_cast<device const ushort4*>(h + h_base);
        threadgroup float4* sx4_base = reinterpret_cast<threadgroup float4*>(sx);
        for (uint k0 = 0u; k0 < p.h_dim; k0 += 4096u) {
            uint tile = min(4096u, p.h_dim - k0);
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
                    acc += dot_nvfp4_blk_tg(wp[blk0 + b], w_scales[s_base + blk0 + b], sx4_base + (b << 2));
                }
            }
            if (k0 + 4096u < p.h_dim) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    if (active) {
        float score = simd_sum(acc) * p.tensor_scale;
        if (p.softcap > 0.0f) {
            score = p.softcap * tanh_clamped_f32(score / p.softcap);
        }
        if (lane == 0u) {
            out_logits[ulong(t_idx) * ulong(p.vocab) + ulong(row)] = score;
        }
    }
}

inline void topk16_insert(
    thread float best_s[16],
    thread uint best_i[16],
    float score,
    uint row_id
) {
    uint worst_idx = 0u;
    float worst_s = best_s[0];
    uint worst_id = best_i[0];
    for (uint m = 1u; m < 16u; ++m) {
        bool worse = (best_i[m] == 0xFFFFFFFFu && worst_id != 0xFFFFFFFFu)
            || (best_s[m] < worst_s)
            || (best_s[m] == worst_s && best_i[m] > worst_id);
        if (worse) {
            worst_idx = m;
            worst_s = best_s[m];
            worst_id = best_i[m];
        }
    }
    bool better = (worst_id == 0xFFFFFFFFu)
        || (score > worst_s)
        || (score == worst_s && row_id < worst_id);
    if (better) {
        best_s[worst_idx] = score;
        best_i[worst_idx] = row_id;
    }
}

inline void emit_partition_top16(
    thread float best_s[16],
    thread uint best_i[16],
    device float* part_scores,
    device uint* part_ids,
    constant MslLmHeadParams& p,
    threadgroup float* sm_scores,
    threadgroup uint* sm_ids,
    threadgroup float* sm_f,
    threadgroup uint* sm_u,
    uint tid,
    uint part_id,
    uint t_idx,
    uint simd_id,
    uint lane
) {
    if (lane == 0u) {
        for (uint m = 0u; m < 16u; ++m) {
            sm_scores[simd_id * 16u + m] = best_s[m];
            sm_ids[simd_id * 16u + m] = best_i[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong out_base = (ulong(t_idx) * ulong(p.n_parts) + ulong(part_id)) * ulong(16);
    for (uint m = 0u; m < 16u; ++m) {
        float loc_s = (tid < 128u && sm_ids[tid] != 0xFFFFFFFFu) ? sm_scores[tid] : NEG_INF_SENTINEL;
        float gmax = block256_max_f32(loc_s, tid, simd_id, lane, sm_f);
        uint cand_id = (tid < 128u && sm_ids[tid] != 0xFFFFFFFFu && loc_s == gmax)
            ? sm_ids[tid]
            : 0xFFFFFFFFu;
        uint win_id = block256_min_u32(cand_id, tid, simd_id, lane, sm_u);
        if (tid < 128u && sm_ids[tid] == win_id && win_id != 0xFFFFFFFFu) {
            sm_ids[tid] = 0xFFFFFFFFu;
            sm_scores[tid] = NEG_INF_SENTINEL;
        }
        if (tid == 0u) {
            part_scores[out_base + ulong(m)] = (win_id != 0xFFFFFFFFu) ? gmax : NEG_INF_SENTINEL;
            part_ids[out_base + ulong(m)] = win_id;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// LM head stage 1 top-16 per partition (BF16). Grid: (n_parts, t_count, 1), TG: (256, 1, 1).
kernel void lm_head_topk_stage1_bf16(
    device const ushort* h [[buffer(0)]],
    device const ushort* w [[buffer(1)]],
    device float* part_scores [[buffer(2)]],
    device uint* part_ids [[buffer(3)]],
    constant MslLmHeadParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_scores[128];
    threadgroup uint sm_ids[128];
    threadgroup float sm_f[8];
    threadgroup uint sm_u[8];

    uint part_id = tg_id.x;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count || part_id >= p.n_parts) {
        return;
    }

    float best_s[16];
    uint best_i[16];
    for (uint m = 0u; m < 16u; ++m) {
        best_s[m] = NEG_INF_SENTINEL;
        best_i[m] = 0xFFFFFFFFu;
    }

    uint row_stride = p.n_parts * 8u;
    ulong h_base = ulong(t_idx) * ulong(p.h_dim);
    uint max_rounds = (p.vocab + row_stride - 1u) / max(row_stride, 1u);

    for (uint round = 0u; round < max_rounds; ++round) {
        uint row = (round * p.n_parts + part_id) * 8u + simd_id;
        if (row < p.vocab) {
            float acc = dot_bf16_row_vec(h + h_base, w + ulong(row) * ulong(p.h_dim), p.h_dim, lane);
            float sc = simd_sum(acc);
            if (lane == 0u) {
                topk16_insert(best_s, best_i, sc, row);
            }
        }
    }

    emit_partition_top16(
        best_s, best_i, part_scores, part_ids, p,
        sm_scores, sm_ids, sm_f, sm_u,
        tid, part_id, t_idx, simd_id, lane
    );
}

// LM head stage 1 top-16 per partition (FP8). Grid: (n_parts, t_count, 1), TG: (256, 1, 1).
kernel void lm_head_topk_stage1_fp8(
    device const ushort* h [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* w_scales [[buffer(2)]],
    device float* part_scores [[buffer(3)]],
    device uint* part_ids [[buffer(4)]],
    constant MslLmHeadParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_scores[128];
    threadgroup uint sm_ids[128];
    threadgroup float sm_f[8];
    threadgroup uint sm_u[8];

    uint part_id = tg_id.x;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count || part_id >= p.n_parts) {
        return;
    }

    float best_s[16];
    uint best_i[16];
    for (uint m = 0u; m < 16u; ++m) {
        best_s[m] = NEG_INF_SENTINEL;
        best_i[m] = 0xFFFFFFFFu;
    }

    uint row_stride = p.n_parts * 8u;
    ulong h_base = ulong(t_idx) * ulong(p.h_dim);
    uint max_rounds = (p.vocab + row_stride - 1u) / max(row_stride, 1u);

    for (uint round = 0u; round < max_rounds; ++round) {
        uint row = (round * p.n_parts + part_id) * 8u + simd_id;
        if (row < p.vocab) {
            float acc = dot_fp8_row_vec(h + h_base, w + ulong(row) * ulong(p.h_dim), p.h_dim, lane);
            float sc = simd_sum(acc) * w_scales[row];
            if (lane == 0u) {
                topk16_insert(best_s, best_i, sc, row);
            }
        }
    }

    emit_partition_top16(
        best_s, best_i, part_scores, part_ids, p,
        sm_scores, sm_ids, sm_f, sm_u,
        tid, part_id, t_idx, simd_id, lane
    );
}

// LM head stage 1 top-16 per partition (NVFP4). Grid: (n_parts, t_count, 1), TG: (256, 1, 1).
kernel void lm_head_topk_stage1_nvfp4(
    device const ushort* h [[buffer(0)]],
    device const uchar* w_packed [[buffer(1)]],
    device const uchar* w_scales [[buffer(2)]],
    device float* part_scores [[buffer(3)]],
    device uint* part_ids [[buffer(4)]],
    constant MslLmHeadParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sx[4096];
    threadgroup float sm_scores[128];
    threadgroup uint sm_ids[128];
    threadgroup float sm_f[8];
    threadgroup uint sm_u[8];

    uint part_id = tg_id.x;
    uint t_idx = tg_id.y;
    if (t_idx >= p.t_count || part_id >= p.n_parts) {
        return;
    }

    float best_s[16];
    uint best_i[16];
    for (uint m = 0u; m < 16u; ++m) {
        best_s[m] = NEG_INF_SENTINEL;
        best_i[m] = 0xFFFFFFFFu;
    }

    uint half_cols = p.h_dim >> 1;
    uint blk_cols = p.h_dim >> 4;
    uint row_stride = p.n_parts * 8u;
    ulong h_base = ulong(t_idx) * ulong(p.h_dim);
    uint max_rounds = (p.vocab + row_stride - 1u) / max(row_stride, 1u);
    device const ushort4* x4_base = reinterpret_cast<device const ushort4*>(h + h_base);
    threadgroup float4* sx4_base = reinterpret_cast<threadgroup float4*>(sx);

    if (p.use_hadamard != 0u && p.h_dim <= 4096u) {
        if (tid < blk_cols) {
            float xv[16];
            device const ushort4* xt = x4_base + (tid << 2);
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
    }

    for (uint round = 0u; round < max_rounds; ++round) {
        uint row = (round * p.n_parts + part_id) * 8u + simd_id;
        bool active = row < p.vocab;
        ulong w_base = active ? (ulong(row) * ulong(half_cols)) : ulong(0);
        ulong s_base = active ? (ulong(row) * ulong(blk_cols)) : ulong(0);
        device const uint2* wp = reinterpret_cast<device const uint2*>(w_packed + w_base);
        float acc = 0.0f;
        if (p.use_hadamard == 0u) {
            if (active) {
                for (uint gb = lane; gb < blk_cols; gb += 32u) {
                    acc += dot_nvfp4_blk_global(wp[gb], w_scales[s_base + gb], x4_base + (gb << 2));
                }
            }
        } else if (p.h_dim <= 4096u) {
            if (active) {
                for (uint gb = lane; gb < blk_cols; gb += 32u) {
                    acc += dot_nvfp4_blk_tg(wp[gb], w_scales[s_base + gb], sx4_base + (gb << 2));
                }
            }
        } else {
            for (uint k0 = 0u; k0 < p.h_dim; k0 += 4096u) {
                uint tile = min(4096u, p.h_dim - k0);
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
                        acc += dot_nvfp4_blk_tg(wp[blk0 + b], w_scales[s_base + blk0 + b], sx4_base + (b << 2));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (active) {
            float sc = simd_sum(acc) * p.tensor_scale;
            if (lane == 0u) {
                topk16_insert(best_s, best_i, sc, row);
            }
        }
    }

    emit_partition_top16(
        best_s, best_i, part_scores, part_ids, p,
        sm_scores, sm_ids, sm_f, sm_u,
        tid, part_id, t_idx, simd_id, lane
    );
}

// LM head stage 2 reduction over n_parts * 16 candidates -> top k_top descending (tie-break smaller ID).
// Grid: (t_count, 1, 1), Threadgroup: (256, 1, 1). Supports n_parts <= 256 cleanly within 64 B TG mem.
kernel void lm_head_topk_reduce(
    device const float* part_scores [[buffer(0)]],
    device const uint* part_ids [[buffer(1)]],
    device float* out_scores [[buffer(2)]],
    device uint* out_ids [[buffer(3)]],
    constant MslLmHeadParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint t_idx [[threadgroup_position_in_grid]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_f[8];
    threadgroup uint sm_u[8];
    if (t_idx >= p.t_count) {
        return;
    }

    uint total = min(p.n_parts * 16u, 4096u);
    ulong in_base = ulong(t_idx) * ulong(p.n_parts) * ulong(16);

    float ls[16];
    uint li[16];
    for (uint s = 0u; s < 16u; ++s) {
        uint slot = tid + s * 256u;
        if (slot < total) {
            uint tok = part_ids[in_base + ulong(slot)];
            ls[s] = (tok != 0xFFFFFFFFu) ? part_scores[in_base + ulong(slot)] : NEG_INF_SENTINEL;
            li[s] = tok;
        } else {
            ls[s] = NEG_INF_SENTINEL;
            li[s] = 0xFFFFFFFFu;
        }
    }

    ulong out_base = ulong(t_idx) * ulong(p.k_top);
    for (uint m = 0u; m < p.k_top; ++m) {
        float loc_s = NEG_INF_SENTINEL;
        uint loc_id = 0xFFFFFFFFu;
        for (uint s = 0u; s < 16u; ++s) {
            if (li[s] != 0xFFFFFFFFu) {
                if (loc_id == 0xFFFFFFFFu || ls[s] > loc_s || (ls[s] == loc_s && li[s] < loc_id)) {
                    loc_s = ls[s];
                    loc_id = li[s];
                }
            }
        }
        float gmax = block256_max_f32(loc_s, tid, simd_id, lane, sm_f);
        uint cand_id = (loc_id != 0xFFFFFFFFu && loc_s == gmax) ? loc_id : 0xFFFFFFFFu;
        uint win_id = block256_min_u32(cand_id, tid, simd_id, lane, sm_u);
        if (win_id != 0xFFFFFFFFu) {
            for (uint s = 0u; s < 16u; ++s) {
                if (li[s] == win_id) {
                    li[s] = 0xFFFFFFFFu;
                    ls[s] = NEG_INF_SENTINEL;
                }
            }
        }
        if (tid == 0u) {
            float fin_s = gmax;
            if (win_id != 0xFFFFFFFFu && p.softcap > 0.0f) {
                fin_s = p.softcap * tanh_clamped_f32(fin_s / p.softcap);
            }
            out_scores[out_base + ulong(m)] = (win_id != 0xFFFFFFFFu) ? fin_s : NEG_INF_SENTINEL;
            out_ids[out_base + ulong(m)] = win_id;
        }
    }
}
"#,
    );
    s
}
