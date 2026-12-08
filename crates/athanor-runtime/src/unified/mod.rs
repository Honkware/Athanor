pub mod forward;
pub mod kv_cache;
pub mod weights;

use crate::qwen4::DenseQuantMode;
use athanor_ir::model::ModelConfig;
use athanor_quant::ptx::build_all_unified_modules;
use athanor_quant::{CudaDriverContext, CudaFunction, CudaModule, PtxTarget, QuantError};
use std::collections::HashMap;

pub use forward::UnifiedEngine;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UnifiedQuantPref {
    #[default]
    Auto,
    Bf16,
    Fp8,
    Nvfp4,
}

impl UnifiedQuantPref {
    pub fn parse_str(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            other => Err(format!(
                "invalid quant mode '{other}': expected auto, bf16, fp8, or nvfp4"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
        }
    }
}

#[derive(Clone, Debug)]
pub struct UnifiedOptions {
    pub device_ordinal: i32,
    pub max_seq_len: usize,
    pub max_slots: usize,
    pub quant: UnifiedQuantPref,
    pub use_graphs: bool,
    pub use_pdl: bool,
}

impl Default for UnifiedOptions {
    fn default() -> Self {
        Self {
            device_ordinal: 0,
            max_seq_len: 8192,
            max_slots: 4,
            quant: UnifiedQuantPref::Auto,
            use_graphs: true,
            use_pdl: true,
        }
    }
}

pub(crate) fn estimate_model_param_count(cfg: &ModelConfig) -> u64 {
    let vocab = cfg.vocab_size as u64;
    let hidden = cfg.hidden_size as u64;
    let mut params = vocab * hidden;
    if !cfg.tie_word_embeddings {
        params += vocab * hidden;
    }

    for l in 0..cfg.num_layers as usize {
        let spec = cfg.layer_attn_spec(l);
        let q_dim = (spec.num_heads * spec.head_dim) as u64;
        let kv_dim = (spec.num_kv_heads * spec.head_dim) as u64;
        params += q_dim * hidden + kv_dim * hidden + q_dim * hidden;
        if !spec.k_eq_v {
            params += kv_dim * hidden;
        }
        if let Some(moe) = &cfg.moe {
            let ne = moe.num_experts as u64;
            let e_inter = moe.moe_intermediate_size as u64;
            params += ne * hidden + ne * 3 * e_inter * hidden;
            if let Some(si) = moe.shared_expert_intermediate_size {
                params += 3 * (si as u64) * hidden;
            }
        } else {
            let inter = cfg.intermediate_size as u64;
            params += 3 * inter * hidden;
        }
    }
    params
}

pub(crate) fn estimate_kv_cache_bytes(cfg: &ModelConfig, seq_tokens: usize) -> u64 {
    let mut per_tok_bytes = 0u64;
    for l in 0..cfg.num_layers as usize {
        let spec = cfg.layer_attn_spec(l);
        per_tok_bytes += (spec.num_kv_heads * spec.head_dim) as u64 * 2 * 2;
    }
    per_tok_bytes * (seq_tokens as u64)
}

/// Resolves runtime weight quantization format from explicit preference, target SM, and free VRAM.
pub fn resolve_auto_quant(
    cfg: &ModelConfig,
    target: PtxTarget,
    free_vram_bytes: usize,
    pref: UnifiedQuantPref,
) -> DenseQuantMode {
    match pref {
        UnifiedQuantPref::Bf16 => DenseQuantMode::Bf16,
        UnifiedQuantPref::Fp8 => DenseQuantMode::Fp8,
        UnifiedQuantPref::Nvfp4 => DenseQuantMode::Nvfp4,
        UnifiedQuantPref::Auto => {
            let params = estimate_model_param_count(cfg);
            let kv_seq = (cfg.max_seq_len as usize).min(4096);
            let kv_bytes = estimate_kv_cache_bytes(cfg, kv_seq);
            let scratch_bytes = (512u64 << 20).min((free_vram_bytes as u64) / 8);

            let bf16_req = (params * 2 + kv_bytes + scratch_bytes)
                .saturating_mul(12)
                / 10;
            if bf16_req <= free_vram_bytes as u64 {
                return DenseQuantMode::Bf16;
            }

            let fp8_req = (params + kv_bytes + scratch_bytes)
                .saturating_mul(12)
                / 10;
            if fp8_req <= free_vram_bytes as u64 && !target.supports_fp4_cvt() {
                return DenseQuantMode::Fp8;
            }
            if fp8_req <= free_vram_bytes as u64 && target.supports_fp4_cvt() {
                return DenseQuantMode::Fp8;
            }
            DenseQuantMode::Nvfp4
        }
    }
}

pub struct UnifiedKernels {
    _modules: Vec<CudaModule>,
    pub reduce_absmax_bf16: CudaFunction,
    pub quantize_bf16_to_fp8: CudaFunction,
    pub quantize_bf16_to_nvfp4: CudaFunction,
    pub gemv_bf16_t1_bf16: CudaFunction,
    pub gemv_bf16_t1_f32: CudaFunction,
    pub gemv_bf16_t1_swiglu: CudaFunction,
    pub gemv_bf16_t1_geglu: CudaFunction,
    pub linear_bf16_bf16: CudaFunction,
    pub linear_bf16_f32: CudaFunction,
    pub linear_bf16_swiglu: CudaFunction,
    pub linear_bf16_geglu: CudaFunction,
    pub gemv_fp8_t1_bf16: CudaFunction,
    pub gemv_fp8_t1_f32: CudaFunction,
    pub gemv_fp8_t1_swiglu: CudaFunction,
    pub gemv_fp8_t1_geglu: CudaFunction,
    pub linear_fp8_bf16: CudaFunction,
    pub linear_fp8_f32: CudaFunction,
    pub linear_fp8_swiglu: CudaFunction,
    pub linear_fp8_geglu: CudaFunction,
    pub gemv_nvfp4_t1_bf16: CudaFunction,
    pub gemv_nvfp4_t1_f32: CudaFunction,
    pub gemv_nvfp4_t1_swiglu: CudaFunction,
    pub gemv_nvfp4_t1_geglu: CudaFunction,
    pub linear_nvfp4_bf16: CudaFunction,
    pub linear_nvfp4_f32: CudaFunction,
    pub linear_nvfp4_swiglu: CudaFunction,
    pub linear_nvfp4_geglu: CudaFunction,
    pub embed_gather_scaled_bf16: CudaFunction,
    pub rmsnorm_bf16: CudaFunction,
    pub residual_add_rmsnorm_bf16: CudaFunction,
    pub post_norm_residual_pre_norm_bf16: CudaFunction,
    pub qk_norm_rope_paged_kv_append: CudaFunction,
    pub paged_gqa_flash_decode_direct: CudaFunction,
    pub paged_gqa_flash_decode_splitk: CudaFunction,
    pub paged_gqa_flash_decode_merge: CudaFunction,
    pub paged_gqa_prefill_causal: CudaFunction,
    pub logit_softcap_f32: CudaFunction,
    pub moe_route_and_shared_gate: CudaFunction,
    pub moe_compact_unique: CudaFunction,
    pub moe_up_act_bf16_t1: CudaFunction,
    pub moe_up_act_bf16_dedup: CudaFunction,
    pub moe_up_act_fp8_t1: CudaFunction,
    pub moe_up_act_fp8_dedup: CudaFunction,
    pub moe_up_act_nvfp4_t1: CudaFunction,
    pub moe_up_act_nvfp4_dedup: CudaFunction,
    pub moe_down_combine_bf16_t1: CudaFunction,
    pub moe_down_combine_bf16_dedup: CudaFunction,
    pub moe_down_combine_fp8_t1: CudaFunction,
    pub moe_down_combine_fp8_dedup: CudaFunction,
    pub moe_down_combine_nvfp4_t1: CudaFunction,
    pub moe_down_combine_nvfp4_dedup: CudaFunction,
    pub moe_reduce_bf16: CudaFunction,
    pub lm_head_full_argmax_bf16: CudaFunction,
    pub lm_head_full_argmax_fp8: CudaFunction,
    pub lm_head_full_argmax_nvfp4: CudaFunction,
    pub lm_head_unpack_argmax: CudaFunction,
    pub lm_head_logits_bf16: CudaFunction,
    pub lm_head_logits_fp8: CudaFunction,
    pub lm_head_logits_nvfp4: CudaFunction,
    pub lm_head_topk_bf16: CudaFunction,
    pub lm_head_topk_fp8: CudaFunction,
    pub lm_head_topk_nvfp4: CudaFunction,
    pub lm_head_topk_reduce: CudaFunction,
}

impl UnifiedKernels {
    pub fn compile_and_load(ctx: &CudaDriverContext, target: PtxTarget) -> Result<Self, QuantError> {
        let srcs = build_all_unified_modules(target);
        let mut by_name: HashMap<&'static str, CudaModule> = HashMap::with_capacity(srcs.len());
        for (name, ptx) in srcs {
            by_name.insert(name, ctx.load_ptx(&ptx)?);
        }

        let m_lin = by_name
            .remove("linear")
            .ok_or_else(|| QuantError::CodecError("missing linear module".into()))?;
        let m_moe = by_name
            .remove("moe")
            .ok_or_else(|| QuantError::CodecError("missing moe module".into()))?;
        let m_df = by_name
            .remove("lm_head_dflash")
            .ok_or_else(|| QuantError::CodecError("missing lm_head_dflash module".into()))?;
        let m_tr = by_name
            .remove("transformer")
            .ok_or_else(|| QuantError::CodecError("missing transformer module".into()))?;

        let gemv_bf16_t1_bf16 = m_lin.function("gemv_bf16_t1_bf16")?;
        gemv_bf16_t1_bf16.set_max_dynamic_smem_bytes(49152)?;
        let gemv_bf16_t1_f32 = m_lin.function("gemv_bf16_t1_f32")?;
        gemv_bf16_t1_f32.set_max_dynamic_smem_bytes(49152)?;
        let gemv_bf16_t1_swiglu = m_lin.function("gemv_bf16_t1_swiglu")?;
        gemv_bf16_t1_swiglu.set_max_dynamic_smem_bytes(49152)?;
        let gemv_bf16_t1_geglu = m_lin.function("gemv_bf16_t1_geglu")?;
        gemv_bf16_t1_geglu.set_max_dynamic_smem_bytes(49152)?;

        let gemv_fp8_t1_bf16 = m_lin.function("gemv_fp8_t1_bf16")?;
        gemv_fp8_t1_bf16.set_max_dynamic_smem_bytes(49152)?;
        let gemv_fp8_t1_f32 = m_lin.function("gemv_fp8_t1_f32")?;
        gemv_fp8_t1_f32.set_max_dynamic_smem_bytes(49152)?;
        let gemv_fp8_t1_swiglu = m_lin.function("gemv_fp8_t1_swiglu")?;
        gemv_fp8_t1_swiglu.set_max_dynamic_smem_bytes(49152)?;
        let gemv_fp8_t1_geglu = m_lin.function("gemv_fp8_t1_geglu")?;
        gemv_fp8_t1_geglu.set_max_dynamic_smem_bytes(49152)?;

        let gemv_nvfp4_t1_bf16 = m_lin.function("gemv_nvfp4_t1_bf16")?;
        gemv_nvfp4_t1_bf16.set_max_dynamic_smem_bytes(65536)?;
        let gemv_nvfp4_t1_f32 = m_lin.function("gemv_nvfp4_t1_f32")?;
        gemv_nvfp4_t1_f32.set_max_dynamic_smem_bytes(65536)?;
        let gemv_nvfp4_t1_swiglu = m_lin.function("gemv_nvfp4_t1_swiglu")?;
        gemv_nvfp4_t1_swiglu.set_max_dynamic_smem_bytes(65536)?;
        let gemv_nvfp4_t1_geglu = m_lin.function("gemv_nvfp4_t1_geglu")?;
        gemv_nvfp4_t1_geglu.set_max_dynamic_smem_bytes(65536)?;

        let lm_head_full_argmax_bf16 = m_df.function("lm_head_full_argmax_bf16")?;
        lm_head_full_argmax_bf16.set_max_dynamic_smem_bytes(49152)?;
        let lm_head_full_argmax_fp8 = m_df.function("lm_head_full_argmax_fp8")?;
        lm_head_full_argmax_fp8.set_max_dynamic_smem_bytes(49152)?;
        let lm_head_full_argmax_nvfp4 = m_df.function("lm_head_full_argmax_nvfp4")?;
        lm_head_full_argmax_nvfp4.set_max_dynamic_smem_bytes(49152)?;

        Ok(Self {
            reduce_absmax_bf16: m_lin.function("reduce_absmax_bf16")?,
            quantize_bf16_to_fp8: m_lin.function("quantize_bf16_to_fp8")?,
            quantize_bf16_to_nvfp4: m_lin.function("quantize_bf16_to_nvfp4")?,
            gemv_bf16_t1_bf16,
            gemv_bf16_t1_f32,
            gemv_bf16_t1_swiglu,
            gemv_bf16_t1_geglu,
            linear_bf16_bf16: m_lin.function("linear_bf16_bf16")?,
            linear_bf16_f32: m_lin.function("linear_bf16_f32")?,
            linear_bf16_swiglu: m_lin.function("linear_bf16_swiglu")?,
            linear_bf16_geglu: m_lin.function("linear_bf16_geglu")?,
            gemv_fp8_t1_bf16,
            gemv_fp8_t1_f32,
            gemv_fp8_t1_swiglu,
            gemv_fp8_t1_geglu,
            linear_fp8_bf16: m_lin.function("linear_fp8_bf16")?,
            linear_fp8_f32: m_lin.function("linear_fp8_f32")?,
            linear_fp8_swiglu: m_lin.function("linear_fp8_swiglu")?,
            linear_fp8_geglu: m_lin.function("linear_fp8_geglu")?,
            gemv_nvfp4_t1_bf16,
            gemv_nvfp4_t1_f32,
            gemv_nvfp4_t1_swiglu,
            gemv_nvfp4_t1_geglu,
            linear_nvfp4_bf16: m_lin.function("linear_nvfp4_bf16")?,
            linear_nvfp4_f32: m_lin.function("linear_nvfp4_f32")?,
            linear_nvfp4_swiglu: m_lin.function("linear_nvfp4_swiglu")?,
            linear_nvfp4_geglu: m_lin.function("linear_nvfp4_geglu")?,
            embed_gather_scaled_bf16: m_tr.function("embed_gather_scaled_bf16")?,
            rmsnorm_bf16: m_tr.function("rmsnorm_bf16")?,
            residual_add_rmsnorm_bf16: m_tr.function("residual_add_rmsnorm_bf16")?,
            post_norm_residual_pre_norm_bf16: m_tr.function("post_norm_residual_pre_norm_bf16")?,
            qk_norm_rope_paged_kv_append: m_tr.function("qk_norm_rope_paged_kv_append")?,
            paged_gqa_flash_decode_direct: m_tr.function("paged_gqa_flash_decode_direct")?,
            paged_gqa_flash_decode_splitk: m_tr.function("paged_gqa_flash_decode_splitk")?,
            paged_gqa_flash_decode_merge: m_tr.function("paged_gqa_flash_decode_merge")?,
            paged_gqa_prefill_causal: m_tr.function("paged_gqa_prefill_causal")?,
            logit_softcap_f32: m_tr.function("logit_softcap_f32")?,
            moe_route_and_shared_gate: m_moe.function("moe_route_and_shared_gate")?,
            moe_compact_unique: m_moe.function("moe_compact_unique")?,
            moe_up_act_bf16_t1: m_moe.function("moe_up_act_bf16_t1")?,
            moe_up_act_bf16_dedup: m_moe.function("moe_up_act_bf16_dedup")?,
            moe_up_act_fp8_t1: m_moe.function("moe_up_act_fp8_t1")?,
            moe_up_act_fp8_dedup: m_moe.function("moe_up_act_fp8_dedup")?,
            moe_up_act_nvfp4_t1: m_moe.function("moe_up_act_nvfp4_t1")?,
            moe_up_act_nvfp4_dedup: m_moe.function("moe_up_act_nvfp4_dedup")?,
            moe_down_combine_bf16_t1: m_moe.function("moe_down_combine_bf16_t1")?,
            moe_down_combine_bf16_dedup: m_moe.function("moe_down_combine_bf16_dedup")?,
            moe_down_combine_fp8_t1: m_moe.function("moe_down_combine_fp8_t1")?,
            moe_down_combine_fp8_dedup: m_moe.function("moe_down_combine_fp8_dedup")?,
            moe_down_combine_nvfp4_t1: m_moe.function("moe_down_combine_nvfp4_t1")?,
            moe_down_combine_nvfp4_dedup: m_moe.function("moe_down_combine_nvfp4_dedup")?,
            moe_reduce_bf16: m_moe.function("moe_reduce_bf16")?,
            lm_head_full_argmax_bf16,
            lm_head_full_argmax_fp8,
            lm_head_full_argmax_nvfp4,
            lm_head_unpack_argmax: m_df.function("lm_head_unpack_argmax")?,
            lm_head_logits_bf16: m_df.function("lm_head_logits_bf16")?,
            lm_head_logits_fp8: m_df.function("lm_head_logits_fp8")?,
            lm_head_logits_nvfp4: m_df.function("lm_head_logits_nvfp4")?,
            lm_head_topk_bf16: m_df.function("lm_head_topk_bf16")?,
            lm_head_topk_fp8: m_df.function("lm_head_topk_fp8")?,
            lm_head_topk_nvfp4: m_df.function("lm_head_topk_nvfp4")?,
            lm_head_topk_reduce: m_df.function("lm_head_topk_reduce")?,
            _modules: vec![m_lin, m_moe, m_df, m_tr],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_auto_quant_respects_vram_budgets_and_overrides() {
        let cfg = ModelConfig::tiny_qwen3();
        let huge_vram = 64usize << 30;
        assert_eq!(
            resolve_auto_quant(&cfg, PtxTarget::Sm89, huge_vram, UnifiedQuantPref::Auto),
            DenseQuantMode::Bf16
        );
        assert_eq!(
            resolve_auto_quant(&cfg, PtxTarget::Sm120a, huge_vram, UnifiedQuantPref::Nvfp4),
            DenseQuantMode::Nvfp4
        );
        assert_eq!(
            resolve_auto_quant(&cfg, PtxTarget::Sm90a, huge_vram, UnifiedQuantPref::Fp8),
            DenseQuantMode::Fp8
        );

        let mut big = ModelConfig::tiny_qwen3();
        big.vocab_size = 128_000;
        big.hidden_size = 4096;
        big.intermediate_size = 14336;
        big.num_layers = 32;
        big.tie_word_embeddings = false;
        let p = estimate_model_param_count(&big);
        let fp8_sweet_spot = ((p * 3) / 2) as usize;
        assert_eq!(
            resolve_auto_quant(&big, PtxTarget::Sm89, fp8_sweet_spot, UnifiedQuantPref::Auto),
            DenseQuantMode::Fp8
        );
        let tight = (p * 3 / 4) as usize;
        for target in [PtxTarget::Sm80, PtxTarget::Sm89, PtxTarget::Sm90a, PtxTarget::Sm120a] {
            assert_eq!(
                resolve_auto_quant(&big, target, tight, UnifiedQuantPref::Auto),
                DenseQuantMode::Nvfp4
            );
        }
    }
}
