pub mod linear;
pub mod qwen4;
pub mod transformer;

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Zeroable, Pod)]
pub struct MslLinearParams {
    pub t_count: u32,
    pub rows: u32,
    pub cols: u32,
    pub epilogue: u32,
    pub use_hadamard: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Zeroable, Pod)]
pub struct MslEmbedParams {
    pub t_count: u32,
    pub h_dim: u32,
    pub vocab_size: u32,
    pub _pad0: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Zeroable, Pod)]
pub struct MslNormParams {
    pub t_count: u32,
    pub h_dim: u32,
    pub has_weight: u32,
    pub has_next: u32,
    pub has_next_weight: u32,
    pub eps: f32,
    pub add_one: f32,
    pub layer_scalar: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Zeroable, Pod)]
pub struct MslQkNormRopeParams {
    pub t_count: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rotary_dim: u32,
    pub pos_start: u32,
    pub flags: u32,
    pub has_q_bias: u32,
    pub has_k_bias: u32,
    pub has_v_bias: u32,
    pub has_q_norm: u32,
    pub has_k_norm: u32,
    pub eps: f32,
    pub add_one: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Zeroable, Pod)]
pub struct MslAttnParams {
    pub t_count: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub pos_start: u32,
    pub sliding_window: u32,
    pub scale: f32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Zeroable, Pod)]
pub struct MslSoftcapParams {
    pub n: u32,
    pub softcap: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Zeroable, Pod)]
pub struct MslMoeRouteParams {
    pub t_count: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub h_dim: u32,
    pub norm_topk_prob: u32,
    pub has_shared_gate: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Zeroable, Pod)]
pub struct MslMoeFfnParams {
    pub t_count: u32,
    pub top_k: u32,
    pub h_dim: u32,
    pub inter_dim: u32,
    pub act_kind: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Zeroable, Pod)]
pub struct MslMoeReduceParams {
    pub t_count: u32,
    pub h_dim: u32,
    pub top_k: u32,
    pub has_shared_y: u32,
    pub has_shared_scale: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Zeroable, Pod)]
pub struct MslLmHeadParams {
    pub t_count: u32,
    pub vocab: u32,
    pub h_dim: u32,
    pub n_parts: u32,
    pub k_top: u32,
    pub use_hadamard: u32,
    pub softcap: f32,
    pub tensor_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Zeroable, Pod)]
pub struct MslQwen4EmbedParams {
    pub t_count: u32,
    pub h_dim: u32,
    pub s_streams: u32,
    pub vocab_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Zeroable, Pod)]
pub struct MslQwen4GrNormParams {
    pub t_count: u32,
    pub h_dim: u32,
    pub s_streams: u32,
    pub w_stride: u32,
    pub eps: f32,
    pub add_one: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Zeroable, Pod)]
pub struct MslQwen4GrDownParams {
    pub t_count: u32,
    pub sh_dim: u32,
    pub lowrank: u32,
    pub s_streams: u32,
    pub with_inject: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Zeroable, Pod)]
pub struct MslQwen4GrUpParams {
    pub t_count: u32,
    pub h_dim: u32,
    pub lowrank: u32,
    pub s_streams: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Zeroable, Pod)]
pub struct MslQwen4GrInjectParams {
    pub t_count: u32,
    pub h_dim: u32,
    pub s_streams: u32,
    pub top_k: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Zeroable, Pod)]
pub struct MslQwen4PleDequantParams {
    pub total_elems: u32,
    pub weight_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Zeroable, Pod)]
pub struct MslQwen4PleGateParams {
    pub t_count: u32,
    pub h_dim: u32,
    pub s_streams: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Zeroable, Pod)]
pub struct MslQwen4PleConvParams {
    pub t_count: u32,
    pub sh_dim: u32,
    pub write_state: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Zeroable, Pod)]
pub struct MslQwen4GdnConvParams {
    pub t_count: u32,
    pub d_tot: u32,
    pub write_in_place: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Zeroable, Pod)]
pub struct MslQwen4GdnRecParams {
    pub t_count: u32,
    pub qk_heads: u32,
    pub v_heads: u32,
    pub head_dim: u32,
    pub write_in_place: u32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Zeroable, Pod)]
pub struct MslQwen4GdnOutNormParams {
    pub t_count: u32,
    pub v_heads: u32,
    pub head_dim: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Zeroable, Pod)]
pub struct MslQwen4QsaPrepParams {
    pub t_count: u32,
    pub start_pos: u32,
    pub n_q: u32,
    pub n_kv: u32,
    pub n_idx: u32,
    pub head_dim: u32,
    pub idx_head_dim: u32,
    pub rotary_dim: u32,
    pub kv_is_int8: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Zeroable, Pod)]
pub struct MslQwen4QsaIdxParams {
    pub t_count: u32,
    pub start_pos: u32,
    pub n_idx: u32,
    pub idx_head_dim: u32,
    pub rotary_dim: u32,
    pub max_blocks: u32,
    pub budget_blocks: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Zeroable, Pod)]
pub struct MslQwen4QsaTopkParams {
    pub t_count: u32,
    pub start_pos: u32,
    pub max_blocks: u32,
    pub budget_blocks: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Zeroable, Pod)]
pub struct MslQwen4QsaAttnParams {
    pub t_count: u32,
    pub start_pos: u32,
    pub n_q: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub num_splits: u32,
    pub kv_is_int8: u32,
    pub budget_blocks: u32,
    pub attn_scale: f32,
    pub _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Zeroable, Pod)]
pub struct MslQwen4QsaMergeParams {
    pub t_count: u32,
    pub n_q: u32,
    pub head_dim: u32,
    pub num_splits: u32,
}

pub const MSL_COMMON_HEADER: &str = r#"#include <metal_stdlib>
using namespace metal;

constant float NEG_INF_SENTINEL = -3.4028234e38f;

constant float E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16);
}

inline ushort f32_to_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort(0x7FC0u);
    }
    uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return ushort((bits + rounding) >> 16);
}

inline float ue4m3_to_f32(uchar b) {
    uint code = uint(b) & 0x7Fu;
    if (code == 0x7Fu) {
        return 0.0f;
    }
    uint exp = (code >> 3) & 0xFu;
    uint mant = code & 7u;
    if (exp == 0u) {
        return float(mant) * (1.0f / 512.0f);
    }
    return as_type<float>(((exp + 120u) << 23) | (mant << 20));
}

inline float e4m3_to_f32(uchar b) {
    uint mag = uint(b) & 0x7Fu;
    if (mag == 0x7Fu) {
        return 0.0f;
    }
    uint exp = (mag >> 3) & 0xFu;
    uint mant = mag & 7u;
    float abs_v = (exp == 0u)
        ? (float(mant) * (1.0f / 512.0f))
        : as_type<float>(((exp + 120u) << 23) | (mant << 20));
    uint sign_bit = (uint(b) & 0x80u) << 24;
    return as_type<float>(as_type<uint>(abs_v) | sign_bit);
}

inline void hadamard16_inplace(thread float v[16]) {
    for (uint stride = 1u; stride <= 8u; stride <<= 1u) {
        for (uint i = 0u; i < 16u; i += (stride << 1u)) {
            for (uint j = 0u; j < stride; ++j) {
                float a = v[i + j];
                float b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
    for (uint i = 0u; i < 16u; ++i) {
        v[i] *= 0.25f;
    }
}

inline float sigmoid_clamped_f32(float x) {
    return 1.0f / (1.0f + exp(-clamp(x, -80.0f, 80.0f)));
}

inline float silu_f32(float x) {
    return x * sigmoid_clamped_f32(x);
}

inline float tanh_clamped_f32(float x) {
    float c = clamp(x * 2.0f, -20.0f, 20.0f);
    return 2.0f / (1.0f + exp(-c)) - 1.0f;
}

inline float gelu_tanh_f32(float x) {
    float inner = 0.79788456f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh_clamped_f32(inner));
}

inline float gelu_exact_f32(float x) {
    float z = x * 0.70710678f;
    float az = fabs(z);
    float t = 1.0f / (1.0f + 0.3275911f * az);
    float p = ((((1.0614054f * t - 1.4531520f) * t + 1.4214137f) * t
        - 0.28449674f) * t + 0.2548296f) * t;
    float erf_abs = 1.0f - p * exp(-min(az * az, 80.0f));
    float erf_val = (z < 0.0f) ? -erf_abs : erf_abs;
    return 0.5f * x * (1.0f + erf_val);
}

inline float moe_act_select(float x, uint act_kind) {
    if (act_kind == 0u) {
        return silu_f32(x);
    }
    if (act_kind == 1u) {
        return gelu_tanh_f32(x);
    }
    return gelu_exact_f32(x);
}

inline float block256_sum(
    float val,
    uint tid,
    uint simd_id,
    uint lane,
    threadgroup float sm[8]
) {
    float wsum = simd_sum(val);
    if (lane == 0u) {
        sm[simd_id] = wsum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (tid < 8u) ? sm[tid] : 0.0f;
    if (simd_id == 0u) {
        total = simd_sum(total);
        if (tid == 0u) {
            sm[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = sm[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

struct MslLinearParams {
    uint t_count;
    uint rows;
    uint cols;
    uint epilogue;
    uint use_hadamard;
    uint _pad0;
};

struct MslEmbedParams {
    uint t_count;
    uint h_dim;
    uint vocab_size;
    uint _pad0;
    float scale;
};

struct MslNormParams {
    uint t_count;
    uint h_dim;
    uint has_weight;
    uint has_next;
    uint has_next_weight;
    float eps;
    float add_one;
    float layer_scalar;
};

struct MslQkNormRopeParams {
    uint t_count;
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint rotary_dim;
    uint pos_start;
    uint flags;
    uint has_q_bias;
    uint has_k_bias;
    uint has_v_bias;
    uint has_q_norm;
    uint has_k_norm;
    float eps;
    float add_one;
};

struct MslAttnParams {
    uint t_count;
    uint num_heads;
    uint num_kv_heads;
    uint head_dim;
    uint pos_start;
    uint sliding_window;
    float scale;
    float softcap;
};

struct MslSoftcapParams {
    uint n;
    float softcap;
};

struct MslMoeRouteParams {
    uint t_count;
    uint num_experts;
    uint top_k;
    uint h_dim;
    uint norm_topk_prob;
    uint has_shared_gate;
};

struct MslMoeFfnParams {
    uint t_count;
    uint top_k;
    uint h_dim;
    uint inter_dim;
    uint act_kind;
    uint _pad0;
};

struct MslMoeReduceParams {
    uint t_count;
    uint h_dim;
    uint top_k;
    uint has_shared_y;
    uint has_shared_scale;
    uint _pad0;
};

struct MslLmHeadParams {
    uint t_count;
    uint vocab;
    uint h_dim;
    uint n_parts;
    uint k_top;
    uint use_hadamard;
    float softcap;
    float tensor_scale;
};
"#;

pub use linear::build_msl_linear_module;
pub use qwen4::build_msl_qwen4_module;
pub use transformer::{build_msl_moe_lmhead_module, build_msl_transformer_module};

pub fn build_all_unified_msl_modules() -> Vec<(&'static str, String)> {
    vec![
        ("msl_linear", build_msl_linear_module()),
        ("msl_transformer", build_msl_transformer_module()),
        ("msl_moe_lmhead", build_msl_moe_lmhead_module()),
    ]
}

pub fn build_all_qwen4_msl_modules() -> Vec<(&'static str, String)> {
    vec![
        ("msl_linear", build_msl_linear_module()),
        ("msl_transformer", build_msl_transformer_module()),
        ("msl_moe_lmhead", build_msl_moe_lmhead_module()),
        ("msl_qwen4", build_msl_qwen4_module()),
    ]
}
