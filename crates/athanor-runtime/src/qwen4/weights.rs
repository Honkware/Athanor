use crate::engine::RuntimeError;
use crate::qwen4::dflash::{DFlash2LayerWeights, DFlash2Module};
use crate::qwen4::{DenseQuantMode, Qwen4Dims, Qwen4Options};
use athanor_ir::model::DType;
use athanor_quant::blocks::decode_ue4m3;
use athanor_quant::ptx::build_all_qwen4_modules;
use athanor_quant::{
    CudaBuffer, CudaDriverContext, CudaFunction, CudaModule, CudaStream, HostPleStore,
    HyperConeIndex, PtxTarget, QuantError, SafetensorsArchive, TensorSource, build_hot_vocab_ids,
    pack_bf16_mma_16x32,
};
use half::{bf16, f16};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

pub struct Qwen4Kernels {
    _modules: Vec<CudaModule>,
    pub reduce_absmax_bf16: CudaFunction,
    pub quantize_bf16_to_fp8: CudaFunction,
    pub quantize_bf16_to_nvfp4: CudaFunction,
    pub gemv_bf16_t1_bf16: CudaFunction,
    pub gemv_fp8_t1_bf16: CudaFunction,
    pub gemv_fp8_t1_f32: CudaFunction,
    pub gemv_fp8_t1_gr_scatter: CudaFunction,
    pub gemv_fp8_t1_shared_add: CudaFunction,
    pub gemv_fp8_t1_swiglu: CudaFunction,
    pub linear_fp8_bf16: CudaFunction,
    pub linear_fp8_f32: CudaFunction,
    pub linear_fp8_gr_scatter: CudaFunction,
    pub linear_fp8_shared_add: CudaFunction,
    pub linear_fp8_swiglu: CudaFunction,
    pub linear_fp8_2way_bf16: CudaFunction,
    pub linear_fp8_splitk_f32: CudaFunction,
    pub gemv_nvfp4_t1_bf16: CudaFunction,
    pub gemv_nvfp4_t1_f32: CudaFunction,
    pub gemv_nvfp4_t1_gr_scatter: CudaFunction,
    pub gemv_nvfp4_t1_shared_add: CudaFunction,
    pub gemv_nvfp4_t1_swiglu: CudaFunction,
    pub linear_nvfp4_bf16: CudaFunction,
    pub linear_nvfp4_f32: CudaFunction,
    pub linear_nvfp4_gr_scatter: CudaFunction,
    pub linear_nvfp4_shared_add: CudaFunction,
    pub linear_nvfp4_swiglu: CudaFunction,
    pub linear_nvfp4_4way_t1: CudaFunction,
    pub linear_nvfp4_4way_t8: CudaFunction,
    pub linear_nvfp4_4way_32r_t8: CudaFunction,
    pub linear_nvfp4_splitk_f32: CudaFunction,
    pub linear_splitk_reduce_bf16: CudaFunction,
    pub linear_splitk_reduce_gr_scatter: CudaFunction,
    pub linear_splitk_reduce_gr_scatter_norm: CudaFunction,
    pub embed_gather_4stream: CudaFunction,
    pub gr_norm_grouped: CudaFunction,
    pub gr_down_silu_inject: CudaFunction,
    pub gr_down_silu_inject_t1: CudaFunction,
    pub gr_down_silu_inject_batch: CudaFunction,
    pub gr_down_mma_splitk: CudaFunction,
    pub gr_down_mma_packed_splitk: CudaFunction,
    pub gr_down_splitk_reduce: CudaFunction,
    pub gr_down_silu_inject_fp8_t1: CudaFunction,
    pub gr_down_silu_inject_fp8_batch: CudaFunction,
    pub gr_up_mix_reduce: CudaFunction,
    pub gr_up_mix_reduce_t1: CudaFunction,
    pub gr_up_mix_reduce_batch: CudaFunction,
    pub gr_up_mix_reduce_packed_t1: CudaFunction,
    pub gr_up_mix_reduce_packed_batch: CudaFunction,
    pub gr_up_mix_reduce_fp8_t1: CudaFunction,
    pub gr_up_mix_reduce_fp8_batch: CudaFunction,
    pub gr_residual_inject: CudaFunction,
    pub gr_collapse_streams: CudaFunction,
    pub ple_dequant_fp8: CudaFunction,
    pub ple_gate_gv_conv_norm: CudaFunction,
    pub ple_dilated_conv_inject: CudaFunction,
    pub ple_conv_commit: CudaFunction,
    pub gdn_conv4_silu: CudaFunction,
    pub gdn_gating: CudaFunction,
    pub gdn_recurrent_chronostate16: CudaFunction,
    pub gdn_recurrent_fp32: CudaFunction,
    pub gdn_recurrent_chronostate16_fused: CudaFunction,
    pub gdn_recurrent_fp32_fused: CudaFunction,
    pub gdn_commit_all_layers: CudaFunction,
    pub gdn_out_norm_sigmoid: CudaFunction,
    pub qsa_qk_norm_rope_kv_append: CudaFunction,
    pub qsa_indexer_update_and_score: CudaFunction,
    pub qsa_indexer_top512: CudaFunction,
    pub qsa_attention_splitk: CudaFunction,
    pub qsa_attention_merge_sigmoid: CudaFunction,
    pub moe_route_and_shared_gate: CudaFunction,
    pub moe_compact_unique: CudaFunction,
    pub moe_reduce_route_compact_t8: CudaFunction,
    pub moe_up_swiglu_nvfp4_t1: CudaFunction,
    pub moe_up_swiglu_nvfp4_dedup: CudaFunction,
    pub moe_down_combine_nvfp4_t1: CudaFunction,
    pub moe_down_combine_nvfp4_dedup: CudaFunction,
    pub moe_shared_and_gr_finalize: CudaFunction,
    pub moe_shared_gr_finalize_norm: CudaFunction,
    pub hypercone_sketch_and_norm: CudaFunction,
    pub hypercone_init_best: CudaFunction,
    pub hypercone_hot_bf16: CudaFunction,
    pub hypercone_hot_nvfp4: CudaFunction,
    pub hypercone_screen_cones: CudaFunction,
    pub hypercone_eval_surviving_bf16: CudaFunction,
    pub hypercone_eval_surviving_nvfp4: CudaFunction,
    pub lm_head_full_argmax_bf16: CudaFunction,
    pub lm_head_full_argmax_nvfp4: CudaFunction,
    pub lm_head_logits_bf16: CudaFunction,
    pub lm_head_logits_nvfp4: CudaFunction,
    pub lm_head_topk_bf16: CudaFunction,
    pub lm_head_topk_nvfp4: CudaFunction,
    pub lm_head_topk_reduce: CudaFunction,
    pub lm_head_residual_l2_nvfp4: CudaFunction,
    pub lm_head_norm_and_hot_bf16: CudaFunction,
    pub lm_head_screen_nvfp4_exact: CudaFunction,
    pub lm_head_screen_nvfp4_exact_t1: CudaFunction,
    pub lm_head_verify_surviving_bf16: CudaFunction,
    pub lm_head_unpack_argmax: CudaFunction,
    pub verify_greedy_and_roll: CudaFunction,
    pub dflash_capture_tap: CudaFunction,
    pub dflash_rmsnorm: CudaFunction,
    pub dflash_grouped_dyn_conv: CudaFunction,
    pub dflash_kv_norm_rope_append: CudaFunction,
    pub dflash_rope_swa_attn: CudaFunction,
    pub dflash_add_bf16: CudaFunction,
    pub dflash_top16_stage1_bf16: CudaFunction,
    pub dflash_top16_stage1_nvfp4: CudaFunction,
    pub dflash_top16_reduce: CudaFunction,
    pub dflash_candidate_selector: CudaFunction,
}

impl Qwen4Kernels {
    pub fn compile_and_load(ctx: &CudaDriverContext, target: PtxTarget) -> Result<Self, QuantError> {
        let srcs = build_all_qwen4_modules(target);
        let mut by_name: HashMap<&'static str, CudaModule> = HashMap::with_capacity(srcs.len());
        for (name, ptx) in srcs {
            by_name.insert(name, ctx.load_ptx(&ptx)?);
        }

        let m_lin = by_name.remove("linear").ok_or_else(|| QuantError::CodecError("missing linear module".into()))?;
        let m_gr = by_name.remove("gr_ple").ok_or_else(|| QuantError::CodecError("missing gr_ple module".into()))?;
        let m_gdn = by_name.remove("gdn").ok_or_else(|| QuantError::CodecError("missing gdn module".into()))?;
        let m_qsa = by_name.remove("qsa").ok_or_else(|| QuantError::CodecError("missing qsa module".into()))?;
        let m_moe = by_name.remove("moe").ok_or_else(|| QuantError::CodecError("missing moe module".into()))?;
        let m_df = by_name.remove("lm_head_dflash").ok_or_else(|| QuantError::CodecError("missing lm_head_dflash module".into()))?;

        let gdn_recurrent_chronostate16 = m_gdn.function("gdn_recurrent_chronostate16")?;
        gdn_recurrent_chronostate16.set_max_dynamic_smem_bytes(36864)?;
        let gdn_recurrent_fp32 = m_gdn.function("gdn_recurrent_fp32")?;
        gdn_recurrent_fp32.set_max_dynamic_smem_bytes(36864)?;
        let gdn_recurrent_chronostate16_fused =
            m_gdn.function("gdn_recurrent_chronostate16_fused")?;
        gdn_recurrent_chronostate16_fused.set_max_dynamic_smem_bytes(36864)?;
        let gdn_recurrent_fp32_fused = m_gdn.function("gdn_recurrent_fp32_fused")?;
        gdn_recurrent_fp32_fused.set_max_dynamic_smem_bytes(36864)?;

        let dflash_top16_stage1_bf16 = m_df.function("dflash_top16_stage1_bf16")?;
        dflash_top16_stage1_bf16.set_max_dynamic_smem_bytes(49152)?;
        let dflash_top16_stage1_nvfp4 = m_df.function("dflash_top16_stage1_nvfp4")?;
        dflash_top16_stage1_nvfp4.set_max_dynamic_smem_bytes(49152)?;

        let gemv_nvfp4_t1_bf16 = m_lin.function("gemv_nvfp4_t1_bf16")?;
        gemv_nvfp4_t1_bf16.set_max_dynamic_smem_bytes(65536)?;
        let gemv_nvfp4_t1_f32 = m_lin.function("gemv_nvfp4_t1_f32")?;
        gemv_nvfp4_t1_f32.set_max_dynamic_smem_bytes(65536)?;
        let gemv_nvfp4_t1_gr_scatter = m_lin.function("gemv_nvfp4_t1_gr_scatter")?;
        gemv_nvfp4_t1_gr_scatter.set_max_dynamic_smem_bytes(65536)?;
        let gemv_nvfp4_t1_shared_add = m_lin.function("gemv_nvfp4_t1_shared_add")?;
        gemv_nvfp4_t1_shared_add.set_max_dynamic_smem_bytes(65536)?;
        let gemv_nvfp4_t1_swiglu = m_lin.function("gemv_nvfp4_t1_swiglu")?;
        gemv_nvfp4_t1_swiglu.set_max_dynamic_smem_bytes(65536)?;
        let linear_nvfp4_4way_t1 = m_lin.function("linear_nvfp4_4way_t1")?;
        linear_nvfp4_4way_t1.set_max_dynamic_smem_bytes(65536)?;

        let lm_head_full_argmax_bf16 = m_df.function("lm_head_full_argmax_bf16")?;
        lm_head_full_argmax_bf16.set_max_dynamic_smem_bytes(49152)?;
        let lm_head_full_argmax_nvfp4 = m_df.function("lm_head_full_argmax_nvfp4")?;
        lm_head_full_argmax_nvfp4.set_max_dynamic_smem_bytes(49152)?;
        let lm_head_norm_and_hot_bf16 = m_df.function("lm_head_norm_and_hot_bf16")?;
        lm_head_norm_and_hot_bf16.set_max_dynamic_smem_bytes(49152)?;
        let lm_head_screen_nvfp4_exact = m_df.function("lm_head_screen_nvfp4_exact")?;
        lm_head_screen_nvfp4_exact.set_max_dynamic_smem_bytes(49152)?;
        let lm_head_screen_nvfp4_exact_t1 = m_df.function("lm_head_screen_nvfp4_exact_t1")?;
        lm_head_screen_nvfp4_exact_t1.set_max_dynamic_smem_bytes(49152)?;

        let out = Self {
            reduce_absmax_bf16: m_lin.function("reduce_absmax_bf16")?,
            quantize_bf16_to_fp8: m_lin.function("quantize_bf16_to_fp8")?,
            quantize_bf16_to_nvfp4: m_lin.function("quantize_bf16_to_nvfp4")?,
            gemv_bf16_t1_bf16: m_lin.function("gemv_bf16_t1_bf16")?,
            gemv_fp8_t1_bf16: m_lin.function("gemv_fp8_t1_bf16")?,
            gemv_fp8_t1_f32: m_lin.function("gemv_fp8_t1_f32")?,
            gemv_fp8_t1_gr_scatter: m_lin.function("gemv_fp8_t1_gr_scatter")?,
            gemv_fp8_t1_shared_add: m_lin.function("gemv_fp8_t1_shared_add")?,
            gemv_fp8_t1_swiglu: m_lin.function("gemv_fp8_t1_swiglu")?,
            linear_fp8_bf16: m_lin.function("linear_fp8_bf16")?,
            linear_fp8_f32: m_lin.function("linear_fp8_f32")?,
            linear_fp8_gr_scatter: m_lin.function("linear_fp8_gr_scatter")?,
            linear_fp8_shared_add: m_lin.function("linear_fp8_shared_add")?,
            linear_fp8_swiglu: m_lin.function("linear_fp8_swiglu")?,
            linear_fp8_2way_bf16: m_lin.function("linear_fp8_2way_bf16")?,
            linear_fp8_splitk_f32: m_lin.function("linear_fp8_splitk_f32")?,
            gemv_nvfp4_t1_bf16,
            gemv_nvfp4_t1_f32,
            gemv_nvfp4_t1_gr_scatter,
            gemv_nvfp4_t1_shared_add,
            gemv_nvfp4_t1_swiglu,
            linear_nvfp4_bf16: m_lin.function("linear_nvfp4_bf16")?,
            linear_nvfp4_f32: m_lin.function("linear_nvfp4_f32")?,
            linear_nvfp4_gr_scatter: m_lin.function("linear_nvfp4_gr_scatter")?,
            linear_nvfp4_shared_add: m_lin.function("linear_nvfp4_shared_add")?,
            linear_nvfp4_swiglu: m_lin.function("linear_nvfp4_swiglu")?,
            linear_nvfp4_4way_t1,
            linear_nvfp4_4way_t8: m_lin.function("linear_nvfp4_4way_t8")?,
            linear_nvfp4_4way_32r_t8: m_lin.function("linear_nvfp4_4way_32r_t8")?,
            linear_nvfp4_splitk_f32: m_lin.function("linear_nvfp4_splitk_f32")?,
            linear_splitk_reduce_bf16: m_lin.function("linear_splitk_reduce_bf16")?,
            linear_splitk_reduce_gr_scatter: m_lin.function("linear_splitk_reduce_gr_scatter")?,
            linear_splitk_reduce_gr_scatter_norm: m_lin
                .function("linear_splitk_reduce_gr_scatter_norm")?,
            embed_gather_4stream: m_gr.function("embed_gather_4stream")?,
            gr_norm_grouped: m_gr.function("gr_norm_grouped")?,
            gr_down_silu_inject: m_gr.function("gr_down_silu_inject")?,
            gr_down_silu_inject_t1: m_gr.function("gr_down_silu_inject_t1")?,
            gr_down_silu_inject_batch: m_gr.function("gr_down_silu_inject_batch")?,
            gr_down_mma_splitk: m_gr.function("gr_down_mma_splitk")?,
            gr_down_mma_packed_splitk: m_gr.function("gr_down_mma_packed_splitk")?,
            gr_down_splitk_reduce: m_gr.function("gr_down_splitk_reduce")?,
            gr_down_silu_inject_fp8_t1: m_gr.function("gr_down_silu_inject_fp8_t1")?,
            gr_down_silu_inject_fp8_batch: m_gr.function("gr_down_silu_inject_fp8_batch")?,
            gr_up_mix_reduce: m_gr.function("gr_up_mix_reduce")?,
            gr_up_mix_reduce_t1: m_gr.function("gr_up_mix_reduce_t1")?,
            gr_up_mix_reduce_batch: m_gr.function("gr_up_mix_reduce_batch")?,
            gr_up_mix_reduce_packed_t1: m_gr.function("gr_up_mix_reduce_packed_t1")?,
            gr_up_mix_reduce_packed_batch: m_gr.function("gr_up_mix_reduce_packed_batch")?,
            gr_up_mix_reduce_fp8_t1: m_gr.function("gr_up_mix_reduce_fp8_t1")?,
            gr_up_mix_reduce_fp8_batch: m_gr.function("gr_up_mix_reduce_fp8_batch")?,
            gr_residual_inject: m_gr.function("gr_residual_inject")?,
            gr_collapse_streams: m_gr.function("gr_collapse_streams")?,
            ple_dequant_fp8: m_gr.function("ple_dequant_fp8")?,
            ple_gate_gv_conv_norm: m_gr.function("ple_gate_gv_conv_norm")?,
            ple_dilated_conv_inject: m_gr.function("ple_dilated_conv_inject")?,
            ple_conv_commit: m_gr.function("ple_conv_commit")?,
            gdn_conv4_silu: m_gdn.function("gdn_conv4_silu")?,
            gdn_gating: m_gdn.function("gdn_gating")?,
            gdn_recurrent_chronostate16,
            gdn_recurrent_fp32,
            gdn_recurrent_chronostate16_fused,
            gdn_recurrent_fp32_fused,
            gdn_commit_all_layers: m_gdn.function("gdn_commit_all_layers")?,
            gdn_out_norm_sigmoid: m_gdn.function("gdn_out_norm_sigmoid")?,
            qsa_qk_norm_rope_kv_append: m_qsa.function("qsa_qk_norm_rope_kv_append")?,
            qsa_indexer_update_and_score: m_qsa.function("qsa_indexer_update_and_score")?,
            qsa_indexer_top512: m_qsa.function("qsa_indexer_top512")?,
            qsa_attention_splitk: m_qsa.function("qsa_attention_splitk")?,
            qsa_attention_merge_sigmoid: m_qsa.function("qsa_attention_merge_sigmoid")?,
            moe_route_and_shared_gate: m_moe.function("moe_route_and_shared_gate")?,
            moe_compact_unique: m_moe.function("moe_compact_unique")?,
            moe_reduce_route_compact_t8: m_moe.function("moe_reduce_route_compact_t8")?,
            moe_up_swiglu_nvfp4_t1: m_moe.function("moe_up_swiglu_nvfp4_t1")?,
            moe_up_swiglu_nvfp4_dedup: m_moe.function("moe_up_swiglu_nvfp4_dedup")?,
            moe_down_combine_nvfp4_t1: m_moe.function("moe_down_combine_nvfp4_t1")?,
            moe_down_combine_nvfp4_dedup: m_moe.function("moe_down_combine_nvfp4_dedup")?,
            moe_shared_and_gr_finalize: m_moe.function("moe_shared_and_gr_finalize")?,
            moe_shared_gr_finalize_norm: m_moe.function("moe_shared_gr_finalize_norm")?,
            hypercone_sketch_and_norm: m_df.function("hypercone_sketch_and_norm")?,
            hypercone_init_best: m_df.function("hypercone_init_best")?,
            hypercone_hot_bf16: m_df.function("hypercone_hot_bf16")?,
            hypercone_hot_nvfp4: m_df.function("hypercone_hot_nvfp4")?,
            hypercone_screen_cones: m_df.function("hypercone_screen_cones")?,
            hypercone_eval_surviving_bf16: m_df.function("hypercone_eval_surviving_bf16")?,
            hypercone_eval_surviving_nvfp4: m_df.function("hypercone_eval_surviving_nvfp4")?,
            lm_head_full_argmax_bf16,
            lm_head_full_argmax_nvfp4,
            lm_head_logits_bf16: m_df.function("lm_head_logits_bf16")?,
            lm_head_logits_nvfp4: m_df.function("lm_head_logits_nvfp4")?,
            lm_head_topk_bf16: m_df.function("lm_head_topk_bf16")?,
            lm_head_topk_nvfp4: m_df.function("lm_head_topk_nvfp4")?,
            lm_head_topk_reduce: m_df.function("lm_head_topk_reduce")?,
            lm_head_residual_l2_nvfp4: m_df.function("lm_head_residual_l2_nvfp4")?,
            lm_head_norm_and_hot_bf16,
            lm_head_screen_nvfp4_exact,
            lm_head_screen_nvfp4_exact_t1,
            lm_head_verify_surviving_bf16: m_df.function("lm_head_verify_surviving_bf16")?,
            lm_head_unpack_argmax: m_df.function("lm_head_unpack_argmax")?,
            verify_greedy_and_roll: m_df.function("verify_greedy_and_roll")?,
            dflash_capture_tap: m_df.function("dflash_capture_tap")?,
            dflash_rmsnorm: m_df.function("dflash_rmsnorm")?,
            dflash_grouped_dyn_conv: m_df.function("dflash_grouped_dyn_conv")?,
            dflash_kv_norm_rope_append: m_df.function("dflash_kv_norm_rope_append")?,
            dflash_rope_swa_attn: m_df.function("dflash_rope_swa_attn")?,
            dflash_add_bf16: m_df.function("dflash_add_bf16")?,
            dflash_top16_stage1_bf16,
            dflash_top16_stage1_nvfp4,
            dflash_top16_reduce: m_df.function("dflash_top16_reduce")?,
            dflash_candidate_selector: m_df.function("dflash_candidate_selector")?,
            _modules: vec![m_lin, m_gr, m_gdn, m_qsa, m_moe, m_df],
        };
        Ok(out)
    }
}

pub enum QuantLinear {
    Bf16 {
        w: CudaBuffer,
        rows: u32,
        cols: u32,
    },
    Fp8 {
        w: CudaBuffer,
        scales: CudaBuffer,
        rows: u32,
        cols: u32,
    },
    Nvfp4 {
        packed: CudaBuffer,
        scales: CudaBuffer,
        scale2: CudaBuffer,
        rows: u32,
        cols: u32,
        use_hadamard: u32,
    },
}

impl QuantLinear {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16 { w, .. } => w.bytes,
            Self::Fp8 { w, scales, .. } => w.bytes + scales.bytes,
            Self::Nvfp4 {
                packed,
                scales,
                scale2,
                ..
            } => packed.bytes + scales.bytes + scale2.bytes,
        }
    }

    pub fn rows(&self) -> u32 {
        match self {
            Self::Bf16 { rows, .. } | Self::Fp8 { rows, .. } | Self::Nvfp4 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> u32 {
        match self {
            Self::Bf16 { cols, .. } | Self::Fp8 { cols, .. } | Self::Nvfp4 { cols, .. } => *cols,
        }
    }
}

pub enum QuantSwiGlu {
    Fp8 {
        w: CudaBuffer,
        scales: CudaBuffer,
        inter: u32,
        cols: u32,
    },
    Nvfp4 {
        packed: CudaBuffer,
        scales: CudaBuffer,
        scale2: CudaBuffer,
        inter: u32,
        cols: u32,
        use_hadamard: u32,
    },
}

impl QuantSwiGlu {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Fp8 { w, scales, .. } => w.bytes + scales.bytes,
            Self::Nvfp4 {
                packed,
                scales,
                scale2,
                ..
            } => packed.bytes + scales.bytes + scale2.bytes,
        }
    }
}

pub enum GrMatrix {
    Bf16(CudaBuffer),
    Bf16Packed {
        buf: CudaBuffer,
        k_blocks: u32,
    },
    Fp8 {
        w: CudaBuffer,
        scales: CudaBuffer,
    },
}

impl GrMatrix {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16(b) => b.bytes,
            Self::Bf16Packed { buf, .. } => buf.bytes,
            Self::Fp8 { w, scales } => w.bytes + scales.bytes,
        }
    }
}

pub struct GrMixerWeights {
    pub hc_norm: CudaBuffer,
    pub down_w: GrMatrix,
    pub up_perm: GrMatrix,
    pub inj_w: Option<CudaBuffer>,
}

pub struct PleWeights {
    pub key_proj: QuantLinear,
    pub value_proj: QuantLinear,
    pub conv_w: CudaBuffer,
    pub norm_key_p1: CudaBuffer,
    pub norm_query_p1: CudaBuffer,
    pub norm_conv_p1: CudaBuffer,
}

pub struct GdnLayerWeights {
    pub in_proj_qkv: QuantLinear,
    pub in_proj_z: QuantLinear,
    pub in_proj_a: QuantLinear,
    pub in_proj_b: QuantLinear,
    pub conv_w: CudaBuffer,
    pub dt_bias: CudaBuffer,
    pub a_log: CudaBuffer,
    pub norm_w: CudaBuffer,
    pub out_proj: QuantLinear,
}

pub struct QsaLayerWeights {
    pub q_proj: QuantLinear,
    pub k_proj: QuantLinear,
    pub v_proj: QuantLinear,
    pub o_proj: QuantLinear,
    pub q_norm_p1: CudaBuffer,
    pub k_norm_p1: CudaBuffer,
    pub index_qk_proj: QuantLinear,
    pub idx_q_norm_p1: CudaBuffer,
    pub idx_k_norm_p1: CudaBuffer,
}

pub enum AttnBranchWeights {
    Gdn(GdnLayerWeights),
    Qsa(QsaLayerWeights),
}

pub struct MoeLayerWeights {
    pub router_gate: QuantLinear,
    pub shared_gate_w: CudaBuffer,
    pub shared_gate_up: QuantSwiGlu,
    pub shared_down: QuantLinear,
    pub gate_up_packed: CudaBuffer,
    pub gate_up_scales: CudaBuffer,
    pub gate_scale2: CudaBuffer,
    pub up_scale2: CudaBuffer,
    pub down_packed: CudaBuffer,
    pub down_scales: CudaBuffer,
    pub down_scale2: CudaBuffer,
}

pub struct Qwen4LayerWeights {
    pub attn_hc: GrMixerWeights,
    pub attn: AttnBranchWeights,
    pub mlp_hc: GrMixerWeights,
    pub moe: MoeLayerWeights,
    pub ple: Option<PleWeights>,
}

pub struct HyperConeGpu {
    pub rademacher_signs: CudaBuffer,
    pub hot_ids: CudaBuffer,
    pub n_hot: u32,
    pub n_clusters: u32,
    pub cluster_size: u32,
    pub centroids_bf16: CudaBuffer,
    pub rad: CudaBuffer,
    pub inv_mu_norm: CudaBuffer,
    pub c_min: CudaBuffer,
    pub c_max: CudaBuffer,
    pub r_perp_max: CudaBuffer,
    pub cluster_starts: CudaBuffer,
    pub cluster_lens: CudaBuffer,
    pub sorted_ids: CudaBuffer,
}

pub struct Qwen4Weights {
    pub embed_tokens: CudaBuffer,
    pub lm_head: QuantLinear,
    pub lm_head_nvfp4_shadow: Option<QuantLinear>,
    pub lm_head_residual_l2: Option<CudaBuffer>,
    pub final_mixer: GrMixerWeights,
    pub layers: Vec<Qwen4LayerWeights>,
    pub qsa_rope_inv_freq: CudaBuffer,
    pub hypercone: HyperConeGpu,
    pub total_vram_bytes: usize,
}

impl Qwen4Weights {
    pub fn active_bytes_per_token(&self, dims: &Qwen4Dims, opts: &Qwen4Options) -> u64 {
        let mut bytes: u64 = 0;
        // Token embedding read (BF16 row) + LM head evaluated rows (hot + screened or full).
        bytes += (dims.hidden_size * 2) as u64;
        let eval_rows = match opts.lm_head_mode {
            super::LmHeadMode::Full => dims.vocab_size,
            // Empirical HyperCone candidate fraction bounded conservatively at 5% cold + hot.
            super::LmHeadMode::HyperCone => {
                (self.hypercone.n_hot as usize) + (dims.vocab_size / 20)
            }
        };
        bytes += match &self.lm_head {
            QuantLinear::Bf16 { cols, .. } => (eval_rows * (*cols as usize) * 2) as u64,
            QuantLinear::Fp8 { cols, .. } => (eval_rows * ((*cols as usize) + 4)) as u64,
            QuantLinear::Nvfp4 { cols, .. } => {
                (eval_rows * ((*cols as usize) / 2 + (*cols as usize) / 16)) as u64
            }
        };
        for l in &self.layers {
            bytes += (l.attn_hc.down_w.byte_len() + l.attn_hc.up_perm.byte_len()) as u64;
            bytes += (l.mlp_hc.down_w.byte_len() + l.mlp_hc.up_perm.byte_len()) as u64;
            match &l.attn {
                AttnBranchWeights::Gdn(g) => {
                    bytes += (g.in_proj_qkv.byte_len()
                        + g.in_proj_z.byte_len()
                        + g.in_proj_a.byte_len()
                        + g.in_proj_b.byte_len()
                        + g.out_proj.byte_len()) as u64;
                    let s_bytes = dims.gdn_v_heads
                        * dims.gdn_head_dim
                        * dims.gdn_head_dim
                        * if opts.gdn_state.is_fp16() { 2 } else { 4 };
                    bytes += (s_bytes * 2) as u64;
                }
                AttnBranchWeights::Qsa(q) => {
                    bytes += (q.q_proj.byte_len()
                        + q.k_proj.byte_len()
                        + q.v_proj.byte_len()
                        + q.o_proj.byte_len()
                        + q.index_qk_proj.byte_len()) as u64;
                }
            }
            bytes += (l.moe.router_gate.byte_len()
                + l.moe.shared_gate_up.byte_len()
                + l.moe.shared_down.byte_len()) as u64;
            // top_k active experts read once per step.
            let expert_gu_bytes = dims.top_k
                * (2 * dims.moe_inter * (dims.hidden_size / 2 + dims.hidden_size / 16));
            let expert_dn_bytes =
                dims.top_k * (dims.hidden_size * (dims.moe_inter / 2 + dims.moe_inter / 16));
            bytes += (expert_gu_bytes + expert_dn_bytes) as u64;
        }
        bytes += (self.final_mixer.down_w.byte_len() + self.final_mixer.up_perm.byte_len()) as u64;
        bytes
    }
}

pub struct GpuQuantScratch {
    bf16_stage: CudaBuffer,
    amax_dev: CudaBuffer,
    max_elems: usize,
}

impl GpuQuantScratch {
    pub fn new(ctx: &CudaDriverContext, max_elems: usize) -> Result<Self, QuantError> {
        Ok(Self {
            bf16_stage: ctx.alloc(max_elems * 2)?,
            amax_dev: ctx.alloc(4)?,
            max_elems,
        })
    }

    pub fn ensure_capacity(
        &mut self,
        ctx: &CudaDriverContext,
        elems: usize,
    ) -> Result<(), QuantError> {
        if elems > self.max_elems {
            self.bf16_stage = ctx.alloc(elems * 2)?;
            self.max_elems = elems;
        }
        Ok(())
    }

    pub fn shrink(&mut self, ctx: &CudaDriverContext, max_elems: usize) -> Result<(), QuantError> {
        if max_elems < self.max_elems {
            let next = max_elems.max(1);
            self.bf16_stage = ctx.alloc(next * 2)?;
            self.max_elems = next;
        }
        Ok(())
    }
}

pub(crate) fn tensor_u16_bf16(source: &dyn TensorSource, name: &str) -> Result<Vec<u16>, RuntimeError> {
    let meta = source
        .tensor_meta(name)
        .ok_or_else(|| QuantError::MissingTensor(name.to_string()))?;
    let bytes = source.tensor_bytes(name)?;
    let n = meta.num_elements()? as usize;
    let out = match meta.dtype {
        Some(DType::Bf16) => {
            if bytes.len() != n * 2 {
                return Err(QuantError::InvalidShape(name.to_string()).into());
            }
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect()
        }
        Some(DType::F32) => {
            if bytes.len() != n * 4 {
                return Err(QuantError::InvalidShape(name.to_string()).into());
            }
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| bf16::from_f32(f32::from_le_bytes(*c)).to_bits())
                .collect()
        }
        Some(DType::F16) => {
            if bytes.len() != n * 2 {
                return Err(QuantError::InvalidShape(name.to_string()).into());
            }
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16::from_f32(f16::from_le_bytes(*c).to_f32()).to_bits())
                .collect()
        }
        other => {
            return Err(QuantError::InvalidDType(format!("{name}: {other:?}")).into());
        }
    };
    Ok(out)
}

pub(crate) fn tensor_f32(
    source: &dyn TensorSource,
    name: &str,
    add_one: f32,
) -> Result<Vec<f32>, RuntimeError> {
    let meta = source
        .tensor_meta(name)
        .ok_or_else(|| QuantError::MissingTensor(name.to_string()))?;
    let bytes = source.tensor_bytes(name)?;
    let n = meta.num_elements()? as usize;
    let out: Vec<f32> = match meta.dtype {
        Some(DType::F32) => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c) + add_one)
            .collect(),
        Some(DType::Bf16) => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_bits(u16::from_le_bytes(*c)).to_f32() + add_one)
            .collect(),
        Some(DType::F16) => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32() + add_one)
            .collect(),
        other => {
            return Err(QuantError::InvalidDType(format!("{name}: {other:?}")).into());
        }
    };
    if out.len() != n {
        return Err(QuantError::InvalidShape(name.to_string()).into());
    }
    Ok(out)
}

pub fn upload_slice<T>(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    data: &[T],
) -> Result<CudaBuffer, QuantError> {
    let bytes = std::mem::size_of_val(data).max(4);
    let buf = ctx.alloc(bytes)?;
    if !data.is_empty() {
        buf.htod_async(data, stream)?;
        stream.sync()?;
    }
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn quantize_bf16_matrix_fns(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    reduce_absmax_fn: &athanor_quant::CudaFunction,
    quantize_fp8_fn: &athanor_quant::CudaFunction,
    quantize_nvfp4_fn: &athanor_quant::CudaFunction,
    scratch: &mut GpuQuantScratch,
    src_bf16: &[u16],
    rows: usize,
    cols: usize,
    mode: DenseQuantMode,
) -> Result<QuantLinear, RuntimeError> {
    let n = rows * cols;
    if src_bf16.len() != n {
        return Err(QuantError::InvalidShape(format!(
            "bf16 len {} != {}*{}",
            src_bf16.len(),
            rows,
            cols
        ))
        .into());
    }
    match mode {
        DenseQuantMode::Bf16 => {
            let w = upload_slice(ctx, stream, src_bf16)?;
            Ok(QuantLinear::Bf16 {
                w,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        DenseQuantMode::Fp8 => {
            scratch.ensure_capacity(ctx, n)?;
            scratch.bf16_stage.htod_async(src_bf16, stream)?;
            let w = ctx.alloc(n)?;
            let scales = ctx.alloc(rows * 4)?;
            let mut src_p = scratch.bf16_stage.dev_ptr();
            let mut dst_p = w.dev_ptr();
            let mut sc_p = scales.dev_ptr();
            let mut r_u = rows as u32;
            let mut c_u = cols as u32;
            let mut perm_u = 0u32;
            let gx = (rows as u32).div_ceil(4);
            let mut params = [
                std::ptr::addr_of_mut!(src_p).cast(),
                std::ptr::addr_of_mut!(dst_p).cast(),
                std::ptr::addr_of_mut!(sc_p).cast(),
                std::ptr::addr_of_mut!(r_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
                std::ptr::addr_of_mut!(perm_u).cast(),
            ];
            // SAFETY: PTX signature and staged device buffers match verbatim.
            unsafe {
                quantize_fp8_fn.launch((gx, 1, 1), (128, 1, 1), 0, stream, false, &mut params)?;
            }
            stream.sync()?;
            Ok(QuantLinear::Fp8 {
                w,
                scales,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            let use_hadamard = mode.use_hadamard();
            scratch.ensure_capacity(ctx, n)?;
            scratch.bf16_stage.htod_async(src_bf16, stream)?;
            scratch.amax_dev.memset_zero_async(4, stream)?;

            let mut src_p = scratch.bf16_stage.dev_ptr();
            let mut out_p = scratch.amax_dev.dev_ptr();
            let mut n_u = n as u32;
            let red_gx = (n_u.div_ceil(256)).clamp(1, 1024);
            let mut red_params = [
                std::ptr::addr_of_mut!(src_p).cast(),
                std::ptr::addr_of_mut!(out_p).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
            ];
            // SAFETY: reduce_absmax_bf16 reads src_bf16[n] and atomically updates amax_dev.
            unsafe {
                reduce_absmax_fn.launch(
                    (red_gx, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    false,
                    &mut red_params,
                )?;
            }
            let mut amax = [0.0f32; 1];
            scratch.amax_dev.dtoh_async(&mut amax, stream)?;
            stream.sync()?;

            let scale_mult = if use_hadamard != 0 { 4.0f32 } else { 1.0f32 };
            let sc2 = (scale_mult * amax[0] / (6.0f32 * 448.0f32)).max(1e-8f32);
            let scale2 = ctx.alloc(4)?;
            scale2.htod_async(&[sc2], stream)?;

            let packed = ctx.alloc(n / 2)?;
            let scales = ctx.alloc(n / 16)?;
            let mut dst_p = packed.dev_ptr();
            let mut dst_s = scales.dev_ptr();
            let mut s2_p = scale2.dev_ptr();
            let mut r_u = rows as u32;
            let mut c_u = cols as u32;
            let mut had_u = use_hadamard;
            let mut perm_u = 0u32;
            let q_gx = (n as u32).div_ceil(16 * 128);
            let mut q_params = [
                std::ptr::addr_of_mut!(src_p).cast(),
                std::ptr::addr_of_mut!(dst_p).cast(),
                std::ptr::addr_of_mut!(dst_s).cast(),
                std::ptr::addr_of_mut!(s2_p).cast(),
                std::ptr::addr_of_mut!(r_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
                std::ptr::addr_of_mut!(had_u).cast(),
                std::ptr::addr_of_mut!(perm_u).cast(),
            ];
            // SAFETY: quantize_bf16_to_nvfp4 matches buffer sizes rows*cols/2 and rows*cols/16.
            unsafe {
                quantize_nvfp4_fn.launch((q_gx, 1, 1), (128, 1, 1), 0, stream, false, &mut q_params)?;
            }
            stream.sync()?;
            Ok(QuantLinear::Nvfp4 {
                packed,
                scales,
                scale2,
                rows: rows as u32,
                cols: cols as u32,
                use_hadamard,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn quantize_bf16_matrix_gpu(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &Qwen4Kernels,
    scratch: &mut GpuQuantScratch,
    src_bf16: &[u16],
    rows: usize,
    cols: usize,
    mode: DenseQuantMode,
) -> Result<QuantLinear, RuntimeError> {
    quantize_bf16_matrix_fns(
        ctx,
        stream,
        &kernels.reduce_absmax_bf16,
        &kernels.quantize_bf16_to_fp8,
        &kernels.quantize_bf16_to_nvfp4,
        scratch,
        src_bf16,
        rows,
        cols,
        mode,
    )
}

pub(crate) fn quantize_swiglu_pair_gpu(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &Qwen4Kernels,
    scratch: &mut GpuQuantScratch,
    gate_bf16: &[u16],
    up_bf16: &[u16],
    inter: usize,
    cols: usize,
    mode: DenseQuantMode,
) -> Result<QuantSwiGlu, RuntimeError> {
    let mut combined = Vec::with_capacity(gate_bf16.len() + up_bf16.len());
    combined.extend_from_slice(gate_bf16);
    combined.extend_from_slice(up_bf16);

    match mode {
        DenseQuantMode::Fp8 | DenseQuantMode::Bf16 => {
            let ql = quantize_bf16_matrix_gpu(
                ctx,
                stream,
                kernels,
                scratch,
                &combined,
                inter * 2,
                cols,
                DenseQuantMode::Fp8,
            )?;
            match ql {
                QuantLinear::Fp8 { w, scales, .. } => Ok(QuantSwiGlu::Fp8 {
                    w,
                    scales,
                    inter: inter as u32,
                    cols: cols as u32,
                }),
                _ => unreachable!(),
            }
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            let gq = quantize_bf16_matrix_gpu(
                ctx, stream, kernels, scratch, gate_bf16, inter, cols, mode,
            )?;
            let uq = quantize_bf16_matrix_gpu(
                ctx, stream, kernels, scratch, up_bf16, inter, cols, mode,
            )?;
            match (gq, uq) {
                (
                    QuantLinear::Nvfp4 {
                        packed: gp,
                        scales: gs,
                        scale2: gs2,
                        use_hadamard,
                        ..
                    },
                    QuantLinear::Nvfp4 {
                        packed: up,
                        scales: us,
                        scale2: us2,
                        ..
                    },
                ) => {
                    let mut g_s2 = [0.0f32; 1];
                    let mut u_s2 = [0.0f32; 1];
                    gs2.dtoh_async(&mut g_s2, stream)?;
                    us2.dtoh_async(&mut u_s2, stream)?;
                    let half = inter * cols / 2;
                    let half_s = inter * cols / 16;
                    let packed = ctx.alloc(half * 2)?;
                    let scales = ctx.alloc(half_s * 2)?;
                    let scale2 = ctx.alloc(8)?;
                    scale2.htod_async(&[g_s2[0], u_s2[0]], stream)?;
                    stream.sync()?;
                    let mut host_p = vec![0u8; half * 2];
                    let mut host_s = vec![0u8; half_s * 2];
                    gp.dtoh_async(&mut host_p[..half], stream)?;
                    up.dtoh_async(&mut host_p[half..], stream)?;
                    gs.dtoh_async(&mut host_s[..half_s], stream)?;
                    us.dtoh_async(&mut host_s[half_s..], stream)?;
                    packed.htod_async(&host_p, stream)?;
                    scales.htod_async(&host_s, stream)?;
                    stream.sync()?;
                    Ok(QuantSwiGlu::Nvfp4 {
                        packed,
                        scales,
                        scale2,
                        inter: inter as u32,
                        cols: cols as u32,
                        use_hadamard,
                    })
                }
                _ => Err(RuntimeError::InvalidArgument("expected nvfp4 swiglu".into())),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn load_gr_mixer(
    source: &dyn TensorSource,
    prefix: &str,
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &Qwen4Kernels,
    scratch: &mut GpuQuantScratch,
    dims: &Qwen4Dims,
    has_inject: bool,
    gr_quant: DenseQuantMode,
) -> Result<GrMixerWeights, RuntimeError> {
    let hc_norm_vec = tensor_f32(source, &format!("{prefix}.hc_norm.weight"), 0.0)?;
    let down_vec = tensor_u16_bf16(source, &format!("{prefix}.input_mix_weight_down.weight"))?;
    let up_raw = tensor_u16_bf16(source, &format!("{prefix}.input_mix_weight_up.weight"))?;
    // HF up_w is [S * H, lowrank]; gr_up_mix_reduce indexes up_perm[d * S + s, lowrank].
    let mut up_perm_vec = vec![0u16; up_raw.len()];
    let h = dims.hidden_size;
    let s_cnt = dims.hc_count;
    let lr = dims.hc_lowrank;
    for d in 0..h {
        for s in 0..s_cnt {
            let src_row = s * h + d;
            let dst_row = d * s_cnt + s;
            up_perm_vec[dst_row * lr..(dst_row + 1) * lr]
                .copy_from_slice(&up_raw[src_row * lr..(src_row + 1) * lr]);
        }
    }
    let iw_vec = if has_inject {
        Some(tensor_u16_bf16(source, &format!("{prefix}.block_inject_weight.weight"))?)
    } else {
        None
    };

    let (down_w, up_perm, inj_w) = match gr_quant {
        DenseQuantMode::Bf16 => {
            let down_rows = if has_inject { lr + s_cnt } else { lr };
            let sh = s_cnt * h;
            let down_packed = if let Some(ref iw) = iw_vec {
                let mut down_comb = Vec::with_capacity(down_vec.len() + iw.len());
                down_comb.extend_from_slice(&down_vec);
                down_comb.extend_from_slice(iw);
                pack_bf16_mma_16x32(&down_comb, down_rows, sh)
            } else {
                pack_bf16_mma_16x32(&down_vec, down_rows, sh)
            };
            let dw = GrMatrix::Bf16Packed {
                buf: upload_slice(ctx, stream, &down_packed)?,
                k_blocks: sh.div_ceil(32) as u32,
            };
            let up = if s_cnt == 4 {
                let up_packed = pack_bf16_mma_16x32(&up_perm_vec, h * s_cnt, lr);
                GrMatrix::Bf16Packed {
                    buf: upload_slice(ctx, stream, &up_packed)?,
                    k_blocks: lr.div_ceil(32) as u32,
                }
            } else {
                GrMatrix::Bf16(upload_slice(ctx, stream, &up_perm_vec)?)
            };
            (dw, up, None)
        }
        DenseQuantMode::Fp8 => {
            let dw = match quantize_bf16_matrix_gpu(
                ctx,
                stream,
                kernels,
                scratch,
                &down_vec,
                lr,
                s_cnt * h,
                DenseQuantMode::Fp8,
            )? {
                QuantLinear::Fp8 { w, scales, .. } => GrMatrix::Fp8 { w, scales },
                _ => unreachable!(),
            };
            let up = match quantize_bf16_matrix_gpu(
                ctx,
                stream,
                kernels,
                scratch,
                &up_perm_vec,
                h * s_cnt,
                lr,
                DenseQuantMode::Fp8,
            )? {
                QuantLinear::Fp8 { w, scales, .. } => GrMatrix::Fp8 { w, scales },
                _ => unreachable!(),
            };
            let inj = match iw_vec {
                Some(ref iw) => Some(upload_slice(ctx, stream, iw)?),
                None => None,
            };
            (dw, up, inj)
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            return Err(RuntimeError::InvalidArgument(
                "gr_quant supports only bf16 or fp8".into(),
            ));
        }
    };

    Ok(GrMixerWeights {
        hc_norm: upload_slice(ctx, stream, &hc_norm_vec)?,
        down_w,
        up_perm,
        inj_w,
    })
}

fn load_linear(
    source: &dyn TensorSource,
    name: &str,
    rows: usize,
    cols: usize,
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &Qwen4Kernels,
    scratch: &mut GpuQuantScratch,
    mode: DenseQuantMode,
) -> Result<QuantLinear, RuntimeError> {
    let raw = tensor_u16_bf16(source, name)?;
    quantize_bf16_matrix_gpu(ctx, stream, kernels, scratch, &raw, rows, cols, mode)
}

pub fn build_rademacher_signs(hidden: usize) -> Vec<i8> {
    let mut signs = vec![1i8; 16 * hidden];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for s in 0..16 {
        let off = s * hidden;
        for d in 0..hidden {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let sign = if ((state ^ ((s as u64).wrapping_mul(0x517cc1b727220a95))) & 1) == 0 {
                1i8
            } else {
                -1i8
            };
            signs[off + d] = sign;
        }
    }
    signs
}

pub fn dequant_nvfp4_row_f32(
    packed: &[u8],
    scales: &[u8],
    scale2: f32,
    cols: usize,
    out: &mut [f32],
) {
    const E2M1: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let blks = cols / 16;
    for b in 0..blks {
        let sc = decode_ue4m3(scales[b] & 0x7F).unwrap_or(0.0) * scale2;
        for j in 0..8 {
            let byte = packed[b * 8 + j];
            out[b * 16 + j * 2] = E2M1[(byte & 0x0F) as usize] * sc;
            out[b * 16 + j * 2 + 1] = E2M1[(byte >> 4) as usize] * sc;
        }
    }
}

pub(crate) fn read_f32_scalar(source: &dyn TensorSource, name: &str) -> Result<f32, RuntimeError> {
    let meta = source
        .tensor_meta(name)
        .ok_or_else(|| QuantError::MissingTensor(name.to_string()))?;
    let b = source.tensor_bytes(name)?;
    match meta.dtype {
        Some(DType::F32) if b.len() == 4 => Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        Some(DType::Bf16) if b.len() == 2 => {
            Ok(bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
        }
        other => Err(QuantError::InvalidDType(format!("{name}: {other:?}")).into()),
    }
}

pub fn load_qwen4_and_dflash(
    dir: &Path,
    ctx: &Arc<CudaDriverContext>,
    stream: &CudaStream,
    kernels: &Qwen4Kernels,
    dims: &Qwen4Dims,
    opts: &Qwen4Options,
) -> Result<(Qwen4Weights, Option<HostPleStore>, Option<DFlash2Module>), RuntimeError> {
    if matches!(opts.lm_head_quant, DenseQuantMode::Fp8) {
        return Err(RuntimeError::InvalidArgument(
            "Qwen4 lm_head_quant must be bf16 or nvfp4 (fp8 is unsupported on Qwen4 LM head)"
                .into(),
        ));
    }
    let archive = SafetensorsArchive::open(dir)?;
    let mut scratch = GpuQuantScratch::new(ctx, dims.vocab_size * dims.hidden_size)?;

    let embed_bf16 = tensor_u16_bf16(&archive, "model.language_model.embed_tokens.weight")?;
    let embed_tokens = upload_slice(ctx, stream, &embed_bf16)?;
    drop(embed_bf16);

    let lm_bf16 = tensor_u16_bf16(&archive, "lm_head.weight")?;
    let lm_mode = match opts.lm_head_quant {
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => DenseQuantMode::Nvfp4NoHad,
        other => other,
    };
    let lm_head = quantize_bf16_matrix_gpu(
        ctx,
        stream,
        kernels,
        &mut scratch,
        &lm_bf16,
        dims.vocab_size,
        dims.hidden_size,
        lm_mode,
    )?;
    let lm_head_nvfp4_shadow = if matches!(lm_head, QuantLinear::Bf16 { .. }) {
        Some(quantize_bf16_matrix_gpu(
            ctx,
            stream,
            kernels,
            &mut scratch,
            &lm_bf16,
            dims.vocab_size,
            dims.hidden_size,
            DenseQuantMode::Nvfp4NoHad,
        )?)
    } else {
        None
    };
    let lm_head_residual_l2 = match (&lm_head, &lm_head_nvfp4_shadow) {
        (
            QuantLinear::Bf16 { w, .. },
            Some(QuantLinear::Nvfp4 {
                packed,
                scales,
                scale2,
                ..
            }),
        ) => {
            let r_buf = ctx.alloc(dims.vocab_size * 4)?;
            let mut lmw_p = w.dev_ptr();
            let mut lmp_p = packed.dev_ptr();
            let mut lms_p = scales.dev_ptr();
            let mut lm2_p = scale2.dev_ptr();
            let mut out_r_p = r_buf.dev_ptr();
            let mut v_u = dims.vocab_size as u32;
            let mut h_u = dims.hidden_size as u32;
            let mut params = [
                std::ptr::addr_of_mut!(lmw_p).cast(),
                std::ptr::addr_of_mut!(lmp_p).cast(),
                std::ptr::addr_of_mut!(lms_p).cast(),
                std::ptr::addr_of_mut!(lm2_p).cast(),
                std::ptr::addr_of_mut!(out_r_p).cast(),
                std::ptr::addr_of_mut!(v_u).cast(),
                std::ptr::addr_of_mut!(h_u).cast(),
            ];
            // SAFETY: r_buf holds vocab_size f32 residual norms and lm_head matrices match dims.
            unsafe {
                kernels.lm_head_residual_l2_nvfp4.launch(
                    (v_u.div_ceil(4), 1, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    false,
                    &mut params,
                )?;
            }
            Some(r_buf)
        }
        _ => None,
    };

    // Build HyperCone pruning bounds matched lazily row-by-row to quantized or BF16 LM head weights.
    let mandatory_ids: Vec<u32> = (248044..=248077).collect();
    let hot_ids = build_hot_vocab_ids(dims.vocab_size, opts.hot_vocab_size, &mandatory_ids);
    let hc_idx = HyperConeIndex::build_from_bf16_rows(
        dims.vocab_size,
        dims.hidden_size,
        &lm_bf16,
        hot_ids,
        opts.hypercone_count,
    )?;
    let hc_bounds = match &lm_head {
        QuantLinear::Nvfp4 {
            packed,
            scales,
            scale2,
            ..
        } => {
            let mut h_p = vec![0u8; packed.bytes];
            let mut h_s = vec![0u8; scales.bytes];
            let mut h_s2 = [0.0f32; 1];
            packed.dtoh_async(&mut h_p, stream)?;
            scales.dtoh_async(&mut h_s, stream)?;
            scale2.dtoh_async(&mut h_s2, stream)?;
            stream.sync()?;
            let rb = dims.hidden_size / 2;
            let rs = dims.hidden_size / 16;
            hc_idx.compute_bounds_from_f32_rows(|row, dst| {
                let r = row as usize;
                dequant_nvfp4_row_f32(
                    &h_p[r * rb..(r + 1) * rb],
                    &h_s[r * rs..(r + 1) * rs],
                    h_s2[0],
                    dims.hidden_size,
                    dst,
                );
            })?
        }
        _ => hc_idx.compute_bounds_cpu_bf16(&lm_bf16)?,
    };
    drop(lm_bf16);
    stream.sync()?;
    let body_scratch_elems = (dims.num_heads * dims.head_dim * 2 * dims.hidden_size)
        .max(dims.hc_count * dims.hidden_size * dims.hidden_size)
        .max(dims.moe_inter * dims.hidden_size)
        .max(dims.shared_inter * 2 * dims.hidden_size)
        .max(dims.gdn_d_tot * dims.hidden_size)
        .max(65536);
    scratch.shrink(ctx, body_scratch_elems)?;

    let centroids_bf16_vec: Vec<u16> = hc_bounds
        .cone_centroids
        .iter()
        .map(|&v| bf16::from_f32(v).to_bits())
        .collect();
    let cluster_size = hc_idx.cone_counts.iter().copied().max().unwrap_or(1).max(1);
    let hypercone = HyperConeGpu {
        rademacher_signs: upload_slice(ctx, stream, &build_rademacher_signs(dims.hidden_size))?,
        hot_ids: upload_slice(ctx, stream, &hc_idx.hot_ids)?,
        n_hot: hc_idx.hot_ids.len() as u32,
        n_clusters: hc_idx.num_cones as u32,
        cluster_size,
        centroids_bf16: upload_slice(ctx, stream, &centroids_bf16_vec)?,
        rad: upload_slice(ctx, stream, &hc_bounds.r_ball)?,
        inv_mu_norm: upload_slice(ctx, stream, &hc_bounds.inv_mu_norm)?,
        c_min: upload_slice(ctx, stream, &hc_bounds.c_min)?,
        c_max: upload_slice(ctx, stream, &hc_bounds.c_max)?,
        r_perp_max: upload_slice(ctx, stream, &hc_bounds.r_perp_max)?,
        cluster_starts: upload_slice(ctx, stream, &hc_idx.cone_starts)?,
        cluster_lens: upload_slice(ctx, stream, &hc_idx.cone_counts)?,
        sorted_ids: upload_slice(ctx, stream, &hc_idx.cone_cold_ids)?,
    };

    let final_mixer = load_gr_mixer(
        &archive,
        "model.language_model.hyper_connection_mixer",
        ctx,
        stream,
        kernels,
        &mut scratch,
        dims,
        false,
        opts.gr_quant,
    )?;

    // Single reusable host staging buffers for batched per-layer MoE expert uploads.
    let gu_w_expert = dims.moe_inter * 2 * (dims.hidden_size / 2);
    let gu_s_expert = dims.moe_inter * 2 * (dims.hidden_size / 16);
    let dn_w_expert = dims.hidden_size * (dims.moe_inter / 2);
    let dn_s_expert = dims.hidden_size * (dims.moe_inter / 16);
    let mut stg_gu_w = vec![0u8; dims.num_experts * gu_w_expert];
    let mut stg_gu_s = vec![0u8; dims.num_experts * gu_s_expert];
    let mut stg_dn_w = vec![0u8; dims.num_experts * dn_w_expert];
    let mut stg_dn_s = vec![0u8; dims.num_experts * dn_s_expert];
    let mut stg_gs2 = vec![0.0f32; dims.num_experts];
    let mut stg_us2 = vec![0.0f32; dims.num_experts];
    let mut stg_ds2 = vec![0.0f32; dims.num_experts];

    let mut layers = Vec::with_capacity(dims.num_layers);
    let mut has_ple = false;
    for l in 0..dims.num_layers {
        let lp = format!("model.language_model.layers.{l}");
        let attn_hc = load_gr_mixer(
            &archive,
            &format!("{lp}.attn_hyper_connection"),
            ctx,
            stream,
            kernels,
            &mut scratch,
            dims,
            true,
            opts.gr_quant,
        )?;
        let mlp_hc = load_gr_mixer(
            &archive,
            &format!("{lp}.mlp_hyper_connection"),
            ctx,
            stream,
            kernels,
            &mut scratch,
            dims,
            true,
            opts.gr_quant,
        )?;

        let attn = if dims.is_qsa[l] {
            let sa = format!("{lp}.self_attn");
            AttnBranchWeights::Qsa(QsaLayerWeights {
                q_proj: load_linear(
                    &archive,
                    &format!("{sa}.q_proj.weight"),
                    dims.num_heads * dims.head_dim * 2,
                    dims.hidden_size,
                    ctx,
                    stream,
                    kernels,
                    &mut scratch,
                    opts.dense_quant,
                )?,
                k_proj: load_linear(
                    &archive,
                    &format!("{sa}.k_proj.weight"),
                    dims.num_kv_heads * dims.head_dim,
                    dims.hidden_size,
                    ctx,
                    stream,
                    kernels,
                    &mut scratch,
                    opts.dense_quant,
                )?,
                v_proj: load_linear(
                    &archive,
                    &format!("{sa}.v_proj.weight"),
                    dims.num_kv_heads * dims.head_dim,
                    dims.hidden_size,
                    ctx,
                    stream,
                    kernels,
                    &mut scratch,
                    opts.dense_quant,
                )?,
                o_proj: load_linear(
                    &archive,
                    &format!("{sa}.o_proj.weight"),
                    dims.hidden_size,
                    dims.num_heads * dims.head_dim,
                    ctx,
                    stream,
                    kernels,
                    &mut scratch,
                    opts.dense_quant,
                )?,
                q_norm_p1: upload_slice(ctx, stream, &tensor_f32(&archive, &format!("{sa}.q_norm.weight"), 1.0)?)?,
                k_norm_p1: upload_slice(ctx, stream, &tensor_f32(&archive, &format!("{sa}.k_norm.weight"), 1.0)?)?,
                index_qk_proj: load_linear(
                    &archive,
                    &format!("{sa}.indexer.index_qk_proj.weight"),
                    (dims.idx_q_heads + dims.idx_kv_heads) * dims.idx_head_dim,
                    dims.hidden_size,
                    ctx,
                    stream,
                    kernels,
                    &mut scratch,
                    opts.dense_quant,
                )?,
                idx_q_norm_p1: upload_slice(
                    ctx,
                    stream,
                    &tensor_f32(&archive, &format!("{sa}.indexer.q_layernorm.weight"), 1.0)?,
                )?,
                idx_k_norm_p1: upload_slice(
                    ctx,
                    stream,
                    &tensor_f32(&archive, &format!("{sa}.indexer.k_layernorm.weight"), 1.0)?,
                )?,
            })
        } else {
            let la = format!("{lp}.linear_attn");
            let gate_quant = DenseQuantMode::Fp8;
            let qkv_proj = load_linear(
                &archive,
                &format!("{la}.in_proj_qkv.weight"),
                dims.gdn_d_tot,
                dims.hidden_size,
                ctx,
                stream,
                kernels,
                &mut scratch,
                opts.dense_quant,
            )?;
            let z_proj = load_linear(
                &archive,
                &format!("{la}.in_proj_z.weight"),
                dims.gdn_v_heads * dims.gdn_head_dim,
                dims.hidden_size,
                ctx,
                stream,
                kernels,
                &mut scratch,
                opts.dense_quant,
            )?;
            let a_proj = load_linear(
                &archive,
                &format!("{la}.in_proj_a.weight"),
                dims.gdn_v_heads,
                dims.hidden_size,
                ctx,
                stream,
                kernels,
                &mut scratch,
                gate_quant,
            )?;
            let b_proj = load_linear(
                &archive,
                &format!("{la}.in_proj_b.weight"),
                dims.gdn_v_heads,
                dims.hidden_size,
                ctx,
                stream,
                kernels,
                &mut scratch,
                gate_quant,
            )?;
            let out_proj = load_linear(
                &archive,
                &format!("{la}.out_proj.weight"),
                dims.hidden_size,
                dims.gdn_v_heads * dims.gdn_head_dim,
                ctx,
                stream,
                kernels,
                &mut scratch,
                opts.dense_quant,
            )?;
            let conv_w = upload_slice(ctx, stream, &tensor_f32(&archive, &format!("{la}.conv1d.weight"), 0.0)?)?;
            let dt_bias = upload_slice(ctx, stream, &tensor_f32(&archive, &format!("{la}.dt_bias"), 0.0)?)?;
            let a_log = upload_slice(ctx, stream, &tensor_f32(&archive, &format!("{la}.A_log"), 0.0)?)?;
            let norm_w = upload_slice(ctx, stream, &tensor_f32(&archive, &format!("{la}.norm.weight"), 0.0)?)?;
            AttnBranchWeights::Gdn(GdnLayerWeights {
                in_proj_qkv: qkv_proj,
                in_proj_z: z_proj,
                in_proj_a: a_proj,
                in_proj_b: b_proj,
                conv_w,
                dt_bias,
                a_log,
                norm_w,
                out_proj,
            })
        };

        // MoE router + shared expert + 256 checkpoint-NVFP4 routed experts.
        let router_gate = load_linear(
            &archive,
            &format!("{lp}.mlp.gate.weight"),
            dims.num_experts,
            dims.hidden_size,
            ctx,
            stream,
            kernels,
            &mut scratch,
            DenseQuantMode::Fp8,
        )?;
        let shared_gate_w = upload_slice(
            ctx,
            stream,
            &tensor_u16_bf16(&archive, &format!("{lp}.mlp.shared_expert_gate.weight"))?,
        )?;
        let se_gate = tensor_u16_bf16(&archive, &format!("{lp}.mlp.shared_expert.gate_proj.weight"))?;
        let se_up = tensor_u16_bf16(&archive, &format!("{lp}.mlp.shared_expert.up_proj.weight"))?;
        let shared_gate_up = quantize_swiglu_pair_gpu(
            ctx,
            stream,
            kernels,
            &mut scratch,
            &se_gate,
            &se_up,
            dims.shared_inter,
            dims.hidden_size,
            opts.dense_quant,
        )?;
        let shared_down = load_linear(
            &archive,
            &format!("{lp}.mlp.shared_expert.down_proj.weight"),
            dims.hidden_size,
            dims.shared_inter,
            ctx,
            stream,
            kernels,
            &mut scratch,
            opts.dense_quant,
        )?;

        let half_gu_w = gu_w_expert / 2;
        let half_gu_s = gu_s_expert / 2;
        for e in 0..dims.num_experts {
            let ep = format!("{lp}.mlp.experts.{e}");
            let gw = archive.tensor_bytes(&format!("{ep}.gate_proj.weight"))?;
            let gs = archive.tensor_bytes(&format!("{ep}.gate_proj.weight_scale"))?;
            let uw = archive.tensor_bytes(&format!("{ep}.up_proj.weight"))?;
            let us = archive.tensor_bytes(&format!("{ep}.up_proj.weight_scale"))?;
            let dw = archive.tensor_bytes(&format!("{ep}.down_proj.weight"))?;
            let ds = archive.tensor_bytes(&format!("{ep}.down_proj.weight_scale"))?;
            if gw.len() != half_gu_w || uw.len() != half_gu_w || dw.len() != dn_w_expert {
                return Err(QuantError::InvalidShape(format!("{ep} packed size mismatch")).into());
            }
            if gs.len() != half_gu_s || us.len() != half_gu_s || ds.len() != dn_s_expert {
                return Err(QuantError::InvalidShape(format!("{ep} scale size mismatch")).into());
            }
            let gw_off = e * gu_w_expert;
            stg_gu_w[gw_off..gw_off + half_gu_w].copy_from_slice(gw);
            stg_gu_w[gw_off + half_gu_w..gw_off + gu_w_expert].copy_from_slice(uw);

            let gs_off = e * gu_s_expert;
            stg_gu_s[gs_off..gs_off + half_gu_s].copy_from_slice(gs);
            stg_gu_s[gs_off + half_gu_s..gs_off + gu_s_expert].copy_from_slice(us);

            let dw_off = e * dn_w_expert;
            stg_dn_w[dw_off..dw_off + dn_w_expert].copy_from_slice(dw);
            let ds_off = e * dn_s_expert;
            stg_dn_s[ds_off..ds_off + dn_s_expert].copy_from_slice(ds);

            stg_gs2[e] = read_f32_scalar(&archive, &format!("{ep}.gate_proj.weight_scale_2"))?;
            stg_us2[e] = read_f32_scalar(&archive, &format!("{ep}.up_proj.weight_scale_2"))?;
            stg_ds2[e] = read_f32_scalar(&archive, &format!("{ep}.down_proj.weight_scale_2"))?;
        }
        let moe = MoeLayerWeights {
            router_gate,
            shared_gate_w,
            shared_gate_up,
            shared_down,
            gate_up_packed: upload_slice(ctx, stream, &stg_gu_w)?,
            gate_up_scales: upload_slice(ctx, stream, &stg_gu_s)?,
            gate_scale2: upload_slice(ctx, stream, &stg_gs2)?,
            up_scale2: upload_slice(ctx, stream, &stg_us2)?,
            down_packed: upload_slice(ctx, stream, &stg_dn_w)?,
            down_scales: upload_slice(ctx, stream, &stg_dn_s)?,
            down_scale2: upload_slice(ctx, stream, &stg_ds2)?,
        };
        stream.sync()?;

        let ple_prefix = format!("{lp}.ple");
        let ple = if archive.tensor_meta(&format!("{ple_prefix}.conv1d.weight")).is_some() {
            has_ple = true;
            Some(PleWeights {
                key_proj: load_linear(
                    &archive,
                    &format!("{ple_prefix}.key_proj.weight"),
                    dims.hc_count * dims.hidden_size,
                    dims.hidden_size,
                    ctx,
                    stream,
                    kernels,
                    &mut scratch,
                    opts.dense_quant,
                )?,
                value_proj: load_linear(
                    &archive,
                    &format!("{ple_prefix}.value_proj.weight"),
                    dims.hidden_size,
                    dims.hidden_size,
                    ctx,
                    stream,
                    kernels,
                    &mut scratch,
                    opts.dense_quant,
                )?,
                conv_w: upload_slice(ctx, stream, &tensor_f32(&archive, &format!("{ple_prefix}.conv1d.weight"), 0.0)?)?,
                norm_key_p1: upload_slice(ctx, stream, &tensor_f32(&archive, &format!("{ple_prefix}.norm_key.weight"), 1.0)?)?,
                norm_query_p1: upload_slice(ctx, stream, &tensor_f32(&archive, &format!("{ple_prefix}.norm_query.weight"), 1.0)?)?,
                norm_conv_p1: upload_slice(ctx, stream, &tensor_f32(&archive, &format!("{ple_prefix}.norm_conv.weight"), 1.0)?)?,
            })
        } else {
            None
        };

        layers.push(Qwen4LayerWeights {
            attn_hc,
            attn,
            mlp_hc,
            moe,
            ple,
        });
    }

    let ple_store = if has_ple && opts.ple_host {
        Some(HostPleStore::open(dir, &archive, dims.eos_token_id as i32)?)
    } else if has_ple {
        Some(HostPleStore::open(dir, &archive, dims.eos_token_id as i32)?)
    } else {
        None
    };

    // Partial rotary inv_freq for QSA (first 64 dims -> 32 pairs).
    let half_rot = dims.rotary_dim / 2;
    let inv_freq: Vec<f32> = (0..half_rot)
        .map(|i| 1.0f32 / dims.rope_theta.powf((2 * i) as f32 / (dims.rotary_dim as f32)))
        .collect();
    let qsa_rope_inv_freq = upload_slice(ctx, stream, &inv_freq)?;

    let dflash = load_dflash_if_present(
        dir,
        ctx,
        stream,
        kernels,
        &mut scratch,
        dims,
        opts,
    )?;

    stream.sync()?;
    let (_free, total) = ctx.mem_free_total()?;

    Ok((
        Qwen4Weights {
            embed_tokens,
            lm_head,
            lm_head_nvfp4_shadow,
            lm_head_residual_l2,
            final_mixer,
            layers,
            qsa_rope_inv_freq,
            hypercone,
            total_vram_bytes: total,
        },
        ple_store,
        dflash,
    ))
}

pub(crate) fn resolve_dflash_dir_paths(
    model_dir: &Path,
    explicit_dir: Option<&Path>,
) -> Result<Option<(std::path::PathBuf, std::path::PathBuf)>, RuntimeError> {
    if let Some(dir) = explicit_dir {
        let cfg_path = dir.join("config.json");
        let weights_path = dir.join("model.safetensors");
        if !dir.is_dir() || !cfg_path.is_file() || !weights_path.is_file() {
            return Err(RuntimeError::InvalidArgument(format!(
                "explicit dflash_dir {} must contain config.json and model.safetensors",
                dir.display()
            )));
        }
        return Ok(Some((cfg_path, weights_path)));
    }
    let df_dir = model_dir.join("dflash2");
    let df_cfg_path = df_dir.join("config.json");
    let df_weights_path = df_dir.join("model.safetensors");
    if !df_cfg_path.is_file() || !df_weights_path.is_file() {
        return Ok(None);
    }
    Ok(Some((df_cfg_path, df_weights_path)))
}

fn load_dflash_if_present(
    model_dir: &Path,
    ctx: &Arc<CudaDriverContext>,
    stream: &CudaStream,
    kernels: &Qwen4Kernels,
    scratch: &mut GpuQuantScratch,
    dims: &Qwen4Dims,
    opts: &Qwen4Options,
) -> Result<Option<DFlash2Module>, RuntimeError> {
    let Some((df_cfg_path, df_weights_path)) =
        resolve_dflash_dir_paths(model_dir, opts.dflash_dir.as_deref())?
    else {
        return Ok(None);
    };

    let cfg_v: Value = serde_json::from_str(&std::fs::read_to_string(&df_cfg_path)?)?;
    let df_cfg = cfg_v.get("dflash_config").unwrap_or(&cfg_v);
    let num_layers = cfg_v["num_hidden_layers"].as_u64().unwrap_or(5) as usize;
    let hidden_size = cfg_v["hidden_size"].as_u64().unwrap_or(2048) as usize;
    let inter_size = cfg_v["intermediate_size"].as_u64().unwrap_or(6144) as usize;
    let n_q = cfg_v["num_attention_heads"].as_u64().unwrap_or(16) as usize;
    let n_kv = cfg_v["num_key_value_heads"].as_u64().unwrap_or(2) as usize;
    let head_dim = cfg_v["head_dim"].as_u64().unwrap_or(128) as usize;
    let window = cfg_v["sliding_window"].as_u64().unwrap_or(2048) as usize;
    let is_causal = cfg_v["is_causal"]
        .as_bool()
        .or_else(|| df_cfg["is_causal"].as_bool())
        .unwrap_or(true);
    let rms_eps = cfg_v["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
    let rope_theta = cfg_v["rope_theta"].as_f64().unwrap_or(1e7) as f32;
    let block_size = opts
        .dflash_block_size
        .min(df_cfg["block_size"].as_u64().unwrap_or(8) as usize)
        .max(2);
    let mask_token_id = df_cfg["mask_token_id"].as_u64().unwrap_or(248077) as u32;
    let group_size = df_cfg["conv_group_size"].as_u64().unwrap_or(16) as usize;
    let selector_rank = df_cfg["selector_rank"].as_u64().unwrap_or(256) as usize;
    let selector_top_k = df_cfg["selector_top_k"].as_u64().unwrap_or(16) as usize;
    let target_layer_ids: Vec<usize> = df_cfg["target_layer_ids"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_u64().map(|x| x as usize))
                .collect()
        })
        .unwrap_or_else(|| vec![19, 23, 27, 31, 35]);

    let ar = SafetensorsArchive::open(&df_weights_path)?;
    let n_taps = target_layer_ids.len();
    let fc = load_linear(
        &ar,
        "fc.weight",
        hidden_size,
        hidden_size * n_taps,
        ctx,
        stream,
        kernels,
        scratch,
        opts.draft_quant,
    )?;
    let hidden_norm = upload_slice(ctx, stream, &tensor_f32(&ar, "hidden_norm.weight", 0.0)?)?;
    let final_norm = upload_slice(ctx, stream, &tensor_f32(&ar, "norm.weight", 0.0)?)?;
    let hidden_projection = load_linear(
        &ar,
        "candidate_selector.hidden_projection.weight",
        selector_rank,
        hidden_size,
        ctx,
        stream,
        kernels,
        scratch,
        opts.draft_quant,
    )?;
    let pred_codebook = upload_slice(
        ctx,
        stream,
        &tensor_u16_bf16(&ar, "candidate_selector.predecessor_codebook")?,
    )?;
    let succ_codebook = upload_slice(
        ctx,
        stream,
        &tensor_u16_bf16(&ar, "candidate_selector.successor_codebook")?,
    )?;

    let conv_out_rows = 2 * 2 * (hidden_size / group_size);
    let mut df_layers = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let lp = format!("layers.{l}");
        let mg = tensor_u16_bf16(&ar, &format!("{lp}.mlp.gate_proj.weight"))?;
        let mu = tensor_u16_bf16(&ar, &format!("{lp}.mlp.up_proj.weight"))?;
        df_layers.push(DFlash2LayerWeights {
            input_layernorm: upload_slice(
                ctx,
                stream,
                &tensor_f32(&ar, &format!("{lp}.input_layernorm.weight"), 0.0)?,
            )?,
            post_attention_layernorm: upload_slice(
                ctx,
                stream,
                &tensor_f32(&ar, &format!("{lp}.post_attention_layernorm.weight"), 0.0)?,
            )?,
            attn_conv_base: upload_slice(
                ctx,
                stream,
                &tensor_u16_bf16(&ar, &format!("{lp}.attention_conv.base_kernel"))?,
            )?,
            attn_conv_proj: load_linear(
                &ar,
                &format!("{lp}.attention_conv.kernel_projection.weight"),
                conv_out_rows,
                hidden_size,
                ctx,
                stream,
                kernels,
                scratch,
                opts.draft_quant,
            )?,
            mlp_conv_base: upload_slice(
                ctx,
                stream,
                &tensor_u16_bf16(&ar, &format!("{lp}.mlp_conv.base_kernel"))?,
            )?,
            mlp_conv_proj: load_linear(
                &ar,
                &format!("{lp}.mlp_conv.kernel_projection.weight"),
                conv_out_rows,
                hidden_size,
                ctx,
                stream,
                kernels,
                scratch,
                opts.draft_quant,
            )?,
            q_proj: load_linear(
                &ar,
                &format!("{lp}.self_attn.q_proj.weight"),
                n_q * head_dim,
                hidden_size,
                ctx,
                stream,
                kernels,
                scratch,
                opts.draft_quant,
            )?,
            k_proj: load_linear(
                &ar,
                &format!("{lp}.self_attn.k_proj.weight"),
                n_kv * head_dim,
                hidden_size,
                ctx,
                stream,
                kernels,
                scratch,
                opts.draft_quant,
            )?,
            v_proj: load_linear(
                &ar,
                &format!("{lp}.self_attn.v_proj.weight"),
                n_kv * head_dim,
                hidden_size,
                ctx,
                stream,
                kernels,
                &mut *scratch,
                opts.draft_quant,
            )?,
            o_proj: load_linear(
                &ar,
                &format!("{lp}.self_attn.o_proj.weight"),
                hidden_size,
                n_q * head_dim,
                ctx,
                stream,
                kernels,
                scratch,
                opts.draft_quant,
            )?,
            q_norm: upload_slice(
                ctx,
                stream,
                &tensor_f32(&ar, &format!("{lp}.self_attn.q_norm.weight"), 0.0)?,
            )?,
            k_norm: upload_slice(
                ctx,
                stream,
                &tensor_f32(&ar, &format!("{lp}.self_attn.k_norm.weight"), 0.0)?,
            )?,
            mlp_gate_up: quantize_swiglu_pair_gpu(
                ctx,
                stream,
                kernels,
                scratch,
                &mg,
                &mu,
                inter_size,
                hidden_size,
                opts.draft_quant,
            )?,
            mlp_down: load_linear(
                &ar,
                &format!("{lp}.mlp.down_proj.weight"),
                hidden_size,
                inter_size,
                ctx,
                stream,
                kernels,
                scratch,
                opts.draft_quant,
            )?,
        });
    }

    let half_hd = head_dim / 2;
    let df_rope: Vec<f32> = (0..half_hd)
        .map(|i| 1.0f32 / rope_theta.powf((2 * i) as f32 / (head_dim as f32)))
        .collect();

    Ok(Some(DFlash2Module::allocate(
        ctx,
        stream,
        target_layer_ids,
        block_size,
        mask_token_id,
        dims.vocab_size,
        hidden_size,
        inter_size,
        n_q,
        n_kv,
        head_dim,
        window,
        is_causal,
        group_size,
        selector_rank,
        selector_top_k,
        rms_eps,
        upload_slice(ctx, stream, &df_rope)?,
        fc,
        hidden_norm,
        final_norm,
        hidden_projection,
        pred_codebook,
        succ_codebook,
        df_layers,
    )?))
}

#[cfg(test)]
mod tests {
    use super::resolve_dflash_dir_paths;
    use crate::engine::RuntimeError;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "athanor_qwen4_weights_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resolve_dflash_dir_prefers_explicit_and_errors_when_incomplete() {
        let root = make_temp_dir("dflash_paths");
        let model_dir = root.join("target");
        let fallback_dir = model_dir.join("dflash2");
        let ext_dir = root.join("ext_dflash");
        fs::create_dir_all(&fallback_dir).unwrap();
        fs::create_dir_all(&ext_dir).unwrap();

        // Missing fallback returns None cleanly.
        assert!(resolve_dflash_dir_paths(&model_dir, None).unwrap().is_none());

        // Populated fallback is picked when dflash_dir is None.
        fs::write(fallback_dir.join("config.json"), "{}").unwrap();
        fs::write(fallback_dir.join("model.safetensors"), "stub").unwrap();
        let (fb_cfg, fb_st) = resolve_dflash_dir_paths(&model_dir, None).unwrap().unwrap();
        assert_eq!(fb_cfg, fallback_dir.join("config.json"));
        assert_eq!(fb_st, fallback_dir.join("model.safetensors"));

        // Explicit dir missing model.safetensors must error even when fallback exists.
        fs::write(ext_dir.join("config.json"), "{}").unwrap();
        let err = resolve_dflash_dir_paths(&model_dir, Some(&ext_dir)).unwrap_err();
        assert!(matches!(err, RuntimeError::InvalidArgument(_)));

        // Populated explicit dir takes precedence over model_dir/dflash2.
        fs::write(ext_dir.join("model.safetensors"), "ext").unwrap();
        let (ex_cfg, ex_st) = resolve_dflash_dir_paths(&model_dir, Some(&ext_dir))
            .unwrap()
            .unwrap();
        assert_eq!(ex_cfg, ext_dir.join("config.json"));
        assert_eq!(ex_st, ext_dir.join("model.safetensors"));

        let _ = fs::remove_dir_all(&root); // ignore: best-effort cleanup of temp test directory.
    }
}
