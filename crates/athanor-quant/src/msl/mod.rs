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
    pub tiled_heads: u32,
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

constant float UE4M3_LUT[128] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f
};

// Pre-scaled by 2^14 so E2M1 nibbles bit-packed into half (2^-14 scaled) decode in 4 ops/word.
constant float UE4M3_LUT_2P14[128] = {
    0.0f, 32.0f, 64.0f, 96.0f, 128.0f, 160.0f, 192.0f, 224.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 480.0f,
    512.0f, 576.0f, 640.0f, 704.0f, 768.0f, 832.0f, 896.0f, 960.0f,
    1024.0f, 1152.0f, 1280.0f, 1408.0f, 1536.0f, 1664.0f, 1792.0f, 1920.0f,
    2048.0f, 2304.0f, 2560.0f, 2816.0f, 3072.0f, 3328.0f, 3584.0f, 3840.0f,
    4096.0f, 4608.0f, 5120.0f, 5632.0f, 6144.0f, 6656.0f, 7168.0f, 7680.0f,
    8192.0f, 9216.0f, 10240.0f, 11264.0f, 12288.0f, 13312.0f, 14336.0f, 15360.0f,
    16384.0f, 18432.0f, 20480.0f, 22528.0f, 24576.0f, 26624.0f, 28672.0f, 30720.0f,
    32768.0f, 36864.0f, 40960.0f, 45056.0f, 49152.0f, 53248.0f, 57344.0f, 61440.0f,
    65536.0f, 73728.0f, 81920.0f, 90112.0f, 98304.0f, 106496.0f, 114688.0f, 122880.0f,
    131072.0f, 147456.0f, 163840.0f, 180224.0f, 196608.0f, 212992.0f, 229376.0f, 245760.0f,
    262144.0f, 294912.0f, 327680.0f, 360448.0f, 393216.0f, 425984.0f, 458752.0f, 491520.0f,
    524288.0f, 589824.0f, 655360.0f, 720896.0f, 786432.0f, 851968.0f, 917504.0f, 983040.0f,
    1048576.0f, 1179648.0f, 1310720.0f, 1441792.0f, 1572864.0f, 1703936.0f, 1835008.0f, 1966080.0f,
    2097152.0f, 2359296.0f, 2621440.0f, 2883584.0f, 3145728.0f, 3407872.0f, 3670016.0f, 3932160.0f,
    4194304.0f, 4718592.0f, 5242880.0f, 5767168.0f, 6291456.0f, 6815744.0f, 7340032.0f, 0.0f
};

inline float bf16_to_f32(ushort h) {
    return as_type<float>(uint(h) << 16);
}

inline float4 bf16x4_to_f32x4(ushort4 h) {
    return as_type<float4>(uint4(h) << 16);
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
    return UE4M3_LUT[b & 0x7Fu];
}

inline float e4m3_to_f32(uchar b) {
    return as_type<float>(as_type<uint>(UE4M3_LUT[b & 0x7Fu]) | ((uint(b) & 0x80u) << 24));
}

inline float4 e4m3x4_to_f32x4(uint word) {
    return float4(
        e4m3_to_f32(uchar(word & 0xFFu)),
        e4m3_to_f32(uchar((word >> 8) & 0xFFu)),
        e4m3_to_f32(uchar((word >> 16) & 0xFFu)),
        e4m3_to_f32(uchar(word >> 24))
    );
}

inline float dot_bf16_row_vec(
    device const ushort* x,
    device const ushort* w,
    uint cols,
    uint lane
) {
    if ((cols & 3u) == 0u) {
        device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x);
        device const ushort4* w4 = reinterpret_cast<device const ushort4*>(w);
        uint n4 = cols >> 2;
        float4 acc = float4(0.0f);
        uint k = lane;
        for (; k + 32u < n4; k += 64u) {
            float4 fx0 = bf16x4_to_f32x4(x4[k]);
            float4 fw0 = bf16x4_to_f32x4(w4[k]);
            float4 fx1 = bf16x4_to_f32x4(x4[k + 32u]);
            float4 fw1 = bf16x4_to_f32x4(w4[k + 32u]);
            acc = fma(fx0, fw0, acc);
            acc = fma(fx1, fw1, acc);
        }
        if (k < n4) {
            acc = fma(bf16x4_to_f32x4(x4[k]), bf16x4_to_f32x4(w4[k]), acc);
        }
        return (acc.x + acc.y) + (acc.z + acc.w);
    }
    float acc = 0.0f;
    for (uint k = lane; k < cols; k += 32u) {
        acc = fma(bf16_to_f32(x[k]), bf16_to_f32(w[k]), acc);
    }
    return acc;
}

inline float dot_fp8_row_vec(
    device const ushort* x,
    device const uchar* w,
    uint cols,
    uint lane
) {
    if ((cols & 7u) == 0u) {
        device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x);
        device const uint2* w8 = reinterpret_cast<device const uint2*>(w);
        uint n8 = cols >> 3;
        float4 acc = float4(0.0f);
        for (uint k = lane; k < n8; k += 32u) {
            uint2 pw = w8[k];
            uint xk = k << 1;
            float4 fx0 = bf16x4_to_f32x4(x4[xk]);
            float4 fx1 = bf16x4_to_f32x4(x4[xk + 1u]);
            acc = fma(fx0, e4m3x4_to_f32x4(pw.x), acc);
            acc = fma(fx1, e4m3x4_to_f32x4(pw.y), acc);
        }
        return (acc.x + acc.y) + (acc.z + acc.w);
    }
    if ((cols & 3u) == 0u) {
        device const ushort4* x4 = reinterpret_cast<device const ushort4*>(x);
        device const uchar4* w4 = reinterpret_cast<device const uchar4*>(w);
        uint n4 = cols >> 2;
        float4 acc = float4(0.0f);
        for (uint k = lane; k < n4; k += 32u) {
            uchar4 bw = w4[k];
            float4 fw = float4(
                e4m3_to_f32(bw.x),
                e4m3_to_f32(bw.y),
                e4m3_to_f32(bw.z),
                e4m3_to_f32(bw.w)
            );
            acc = fma(bf16x4_to_f32x4(x4[k]), fw, acc);
        }
        return (acc.x + acc.y) + (acc.z + acc.w);
    }
    float acc = 0.0f;
    for (uint k = lane; k < cols; k += 32u) {
        acc = fma(bf16_to_f32(x[k]), e4m3_to_f32(w[k]), acc);
    }
    return acc;
}

inline float dot_nvfp4_w04_word_f2(
    uint word,
    float2 x04,
    float2 x15,
    float2 x26,
    float2 x37
) {
    half2 w04 = as_type<half2>(((word & 0x00080008u) << 12u) | ((word & 0x00070007u) << 9u));
    half2 w15 = as_type<half2>(((word & 0x00800080u) << 8u)  | ((word & 0x00700070u) << 5u));
    half2 w26 = as_type<half2>(((word & 0x08000800u) << 4u)  | ((word & 0x07000700u) << 1u));
    half2 w37 = as_type<half2>((word & 0x80008000u)          | ((word & 0x70007000u) >> 3u));
    return dot(float2(w04), x04)
         + dot(float2(w15), x15)
         + dot(float2(w26), x26)
         + dot(float2(w37), x37);
}

inline float dot_nvfp4_w04_blk(
    uint2 wp,
    uchar sc,
    float2 x04_l, float2 x15_l, float2 x26_l, float2 x37_l,
    float2 x04_h, float2 x15_h, float2 x26_h, float2 x37_h
) {
    float d = dot_nvfp4_w04_word_f2(wp.x, x04_l, x15_l, x26_l, x37_l)
            + dot_nvfp4_w04_word_f2(wp.y, x04_h, x15_h, x26_h, x37_h);
    return d * UE4M3_LUT_2P14[sc & 0x7Fu];
}

inline float dot_nvfp4_blk_f32x4(
    uint2 wp,
    uchar sc,
    float4 fx0,
    float4 fx1,
    float4 fx2,
    float4 fx3
) {
    return dot_nvfp4_w04_blk(
        wp,
        sc,
        float2(fx0.x, fx1.x), float2(fx0.y, fx1.y), float2(fx0.z, fx1.z), float2(fx0.w, fx1.w),
        float2(fx2.x, fx3.x), float2(fx2.y, fx3.y), float2(fx2.z, fx3.z), float2(fx2.w, fx3.w)
    );
}

inline float dot_nvfp4_blk_global(
    uint2 wp,
    uchar sc,
    device const ushort4* x4
) {
    return dot_nvfp4_blk_f32x4(
        wp,
        sc,
        bf16x4_to_f32x4(x4[0]),
        bf16x4_to_f32x4(x4[1]),
        bf16x4_to_f32x4(x4[2]),
        bf16x4_to_f32x4(x4[3])
    );
}

inline float dot_nvfp4_blk_tg(
    uint2 wp,
    uchar sc,
    threadgroup const float4* sx4
) {
    return dot_nvfp4_blk_f32x4(wp, sc, sx4[0], sx4[1], sx4[2], sx4[3]);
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
