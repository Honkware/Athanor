pub mod forward;
pub mod qwen4;
pub mod weights;

use crate::qwen4::DenseQuantMode;
use crate::unified::{UnifiedOptions, UnifiedQuantPref, estimate_kv_cache_bytes, estimate_model_param_count};
use athanor_ir::model::ModelConfig;
use athanor_quant::msl::build_all_unified_msl_modules;
use athanor_quant::{MetalContext, MetalLibrary, MetalPipeline, QuantError};
use std::collections::HashMap;
use std::sync::Arc;

pub use forward::{MetalScratch, UnifiedMetalEngine};
pub use qwen4::{Qwen4MetalEngine, Qwen4MetalKernels};
pub use weights::{
    MetalExperts, MetalFfnWeights, MetalGatedPair, MetalGdnWeights, MetalLayerWeights, MetalLinear,
    MetalMoeWeights, MetalTokenMixerWeights, MetalUnifiedWeights, load_metal_unified_weights,
    quantize_bf16_to_fp8_host, quantize_bf16_to_nvfp4_host,
};

pub fn resolve_auto_quant_metal(
    cfg: &ModelConfig,
    opts: &UnifiedOptions,
    working_set_bytes: u64,
) -> DenseQuantMode {
    match opts.quant {
        UnifiedQuantPref::Bf16 => DenseQuantMode::Bf16,
        UnifiedQuantPref::Fp8 => DenseQuantMode::Fp8,
        UnifiedQuantPref::Nvfp4 => DenseQuantMode::Nvfp4,
        UnifiedQuantPref::Auto => {
            let params = estimate_model_param_count(cfg);
            let kv_bytes = estimate_kv_cache_bytes(cfg, opts.max_seq_len);
            let scratch_bytes = 256u64 << 20;
            let headroom = (working_set_bytes / 7).max(512 << 20);
            let avail = working_set_bytes.saturating_sub(kv_bytes + scratch_bytes + headroom);

            let bf16_bytes = params * 2;
            if bf16_bytes <= avail {
                return DenseQuantMode::Bf16;
            }
            let fp8_bytes = params.saturating_mul(11) / 10;
            if fp8_bytes <= avail {
                return DenseQuantMode::Fp8;
            }
            DenseQuantMode::Nvfp4
        }
    }
}

pub struct MetalKernels {
    _libs: Vec<Arc<MetalLibrary>>,
    pub gemv_bf16: MetalPipeline,
    pub linear_bf16: MetalPipeline,
    pub gemv_fp8: MetalPipeline,
    pub linear_fp8: MetalPipeline,
    pub gemv_nvfp4: MetalPipeline,
    pub gemv_nvfp4_had: MetalPipeline,
    pub linear_nvfp4: MetalPipeline,
    pub embed_gather_scaled_bf16: MetalPipeline,
    pub rmsnorm_bf16: MetalPipeline,
    pub residual_add_rmsnorm_bf16: MetalPipeline,
    pub post_norm_residual_pre_norm_bf16: MetalPipeline,
    pub qk_norm_rope_paged_kv_append: MetalPipeline,
    pub paged_gqa_flash_decode: MetalPipeline,
    pub paged_gqa_prefill_causal: MetalPipeline,
    pub logit_softcap_f32: MetalPipeline,
    pub mul_sigmoid_inplace_bf16: MetalPipeline,
    pub hadamard16_bf16: MetalPipeline,
    pub moe_route_and_shared_gate: MetalPipeline,
    pub moe_up_act_bf16: MetalPipeline,
    pub moe_up_act_fp8: MetalPipeline,
    pub moe_up_act_nvfp4: MetalPipeline,
    pub moe_down_combine_bf16: MetalPipeline,
    pub moe_down_combine_fp8: MetalPipeline,
    pub moe_down_combine_nvfp4: MetalPipeline,
    pub moe_reduce_bf16: MetalPipeline,
    pub lm_head_logits_bf16: MetalPipeline,
    pub lm_head_logits_fp8: MetalPipeline,
    pub lm_head_logits_nvfp4: MetalPipeline,
    pub lm_head_topk_stage1_bf16: MetalPipeline,
    pub lm_head_topk_stage1_fp8: MetalPipeline,
    pub lm_head_topk_stage1_nvfp4: MetalPipeline,
    pub lm_head_topk_reduce: MetalPipeline,
}

impl MetalKernels {
    pub fn compile_and_load(ctx: &Arc<MetalContext>) -> Result<Self, QuantError> {
        let mut by_name: HashMap<&'static str, Arc<MetalLibrary>> = HashMap::new();
        let mut libs = Vec::with_capacity(3);
        for (name, src) in build_all_unified_msl_modules() {
            let lib = ctx.compile_library(&src)?;
            by_name.insert(name, Arc::clone(&lib));
            libs.push(lib);
        }

        let m_lin = by_name
            .get("msl_linear")
            .ok_or_else(|| QuantError::CodecError("missing compiled library msl_linear".into()))?;
        let m_tr = by_name
            .get("msl_transformer")
            .ok_or_else(|| QuantError::CodecError("missing compiled library msl_transformer".into()))?;
        let m_moe = by_name
            .get("msl_moe_lmhead")
            .ok_or_else(|| QuantError::CodecError("missing compiled library msl_moe_lmhead".into()))?;

        Ok(Self {
            _libs: libs,
            gemv_bf16: m_lin.pipeline("gemv_bf16")?,
            linear_bf16: m_lin.pipeline("linear_bf16")?,
            gemv_fp8: m_lin.pipeline("gemv_fp8")?,
            linear_fp8: m_lin.pipeline("linear_fp8")?,
            gemv_nvfp4: m_lin.pipeline("gemv_nvfp4")?,
            gemv_nvfp4_had: m_lin.pipeline("gemv_nvfp4_had")?,
            linear_nvfp4: m_lin.pipeline("linear_nvfp4")?,
            embed_gather_scaled_bf16: m_tr.pipeline("embed_gather_scaled_bf16")?,
            rmsnorm_bf16: m_tr.pipeline("rmsnorm_bf16")?,
            residual_add_rmsnorm_bf16: m_tr.pipeline("residual_add_rmsnorm_bf16")?,
            post_norm_residual_pre_norm_bf16: m_tr.pipeline("post_norm_residual_pre_norm_bf16")?,
            qk_norm_rope_paged_kv_append: m_tr.pipeline("qk_norm_rope_paged_kv_append")?,
            paged_gqa_flash_decode: m_tr.pipeline("paged_gqa_flash_decode")?,
            paged_gqa_prefill_causal: m_tr.pipeline("paged_gqa_prefill_causal")?,
            logit_softcap_f32: m_tr.pipeline("logit_softcap_f32")?,
            mul_sigmoid_inplace_bf16: m_tr.pipeline("mul_sigmoid_inplace_bf16")?,
            hadamard16_bf16: m_tr.pipeline("hadamard16_bf16")?,
            moe_route_and_shared_gate: m_moe.pipeline("moe_route_and_shared_gate")?,
            moe_up_act_bf16: m_moe.pipeline("moe_up_act_bf16")?,
            moe_up_act_fp8: m_moe.pipeline("moe_up_act_fp8")?,
            moe_up_act_nvfp4: m_moe.pipeline("moe_up_act_nvfp4")?,
            moe_down_combine_bf16: m_moe.pipeline("moe_down_combine_bf16")?,
            moe_down_combine_fp8: m_moe.pipeline("moe_down_combine_fp8")?,
            moe_down_combine_nvfp4: m_moe.pipeline("moe_down_combine_nvfp4")?,
            moe_reduce_bf16: m_moe.pipeline("moe_reduce_bf16")?,
            lm_head_logits_bf16: m_moe.pipeline("lm_head_logits_bf16")?,
            lm_head_logits_fp8: m_moe.pipeline("lm_head_logits_fp8")?,
            lm_head_logits_nvfp4: m_moe.pipeline("lm_head_logits_nvfp4")?,
            lm_head_topk_stage1_bf16: m_moe.pipeline("lm_head_topk_stage1_bf16")?,
            lm_head_topk_stage1_fp8: m_moe.pipeline("lm_head_topk_stage1_fp8")?,
            lm_head_topk_stage1_nvfp4: m_moe.pipeline("lm_head_topk_stage1_nvfp4")?,
            lm_head_topk_reduce: m_moe.pipeline("lm_head_topk_reduce")?,
        })
    }
}
