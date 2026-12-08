use crate::loop_guard::{GuardAction, LoopGuard};
use crate::metal::forward::{
    METAL_TOPK_CANDIDATES, METAL_TOPK_PARTS_CAP, encode_gated_pair, encode_linear,
    encode_lm_head_logits, encode_lm_head_topk, tg_1d,
};
use crate::metal::weights::{upload_bf16_gated_pair, upload_bf16_linear, upload_metal_experts};
use crate::metal::{MetalExperts, MetalGatedPair, MetalKernels, MetalLinear, quantize_bf16_to_fp8_host};
use crate::qwen4::weights::{read_f32_scalar, tensor_f32, tensor_u16_bf16};
use crate::qwen4::{
    DenseQuantMode, KvCacheMode, Qwen4Dims, Qwen4Options, Qwen4Profile, Qwen4RunStats,
};
use crate::sampling::{
    SamplingParams, TopKAdjustedOutcome, sample_logits_with_bias, sample_topk_candidates,
    sample_topk_candidates_with_adjustments,
};
use crate::unified::forward::decode_guard_piece;
use crate::unified::weights::load_expert_triples;
use crate::engine::RuntimeError;
use athanor_ir::model::ModelConfig;
use athanor_quant::msl::{
    MslMoeFfnParams, MslMoeRouteParams, MslQwen4EmbedParams, MslQwen4GdnConvParams,
    MslQwen4GdnOutNormParams, MslQwen4GdnRecParams, MslQwen4GrDownParams, MslQwen4GrInjectParams,
    MslQwen4GrNormParams, MslQwen4GrUpParams, MslQwen4PleConvParams, MslQwen4PleDequantParams,
    MslQwen4PleGateParams, MslQwen4QsaAttnParams, MslQwen4QsaIdxParams, MslQwen4QsaMergeParams,
    MslQwen4QsaPrepParams, MslQwen4QsaTopkParams, build_msl_qwen4_module,
};
use athanor_quant::{
    HostPleStore, MetalBuffer, MetalComputeEncoder, MetalContext, MetalLibrary, MetalPipeline,
    MtlSize, NgramHistory, PLE_NGRAM_HEADS, PLE_TOKEN_BYTES, QuantError, SafetensorsArchive,
    TensorSource, Tokenizer,
};
use athanor_sched::spec::SplitMix64;
use athanor_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const QWEN4_METAL_T_CHUNK: usize = 16;
pub const QWEN4_METAL_QSA_SPLITS: usize = 16;

pub struct Qwen4MetalKernels {
    pub unified: MetalKernels,
    _qwen4_lib: Arc<MetalLibrary>,
    pub embed_gather_4stream: MetalPipeline,
    pub gr_norm_grouped: MetalPipeline,
    pub gr_down_silu_inject_bf16: MetalPipeline,
    pub gr_down_silu_inject_fp8: MetalPipeline,
    pub gr_up_mix_reduce_bf16: MetalPipeline,
    pub gr_up_mix_reduce_fp8: MetalPipeline,
    pub gr_residual_inject: MetalPipeline,
    pub moe_shared_gr_finalize: MetalPipeline,
    pub ple_dequant_fp8: MetalPipeline,
    pub ple_gate_gv_conv_norm: MetalPipeline,
    pub ple_dilated_conv_inject: MetalPipeline,
    pub gdn_conv4_silu: MetalPipeline,
    pub gdn_recurrent_fp32: MetalPipeline,
    pub gdn_out_norm_sigmoid: MetalPipeline,
    pub qsa_qk_norm_rope_kv_append: MetalPipeline,
    pub qsa_indexer_update_and_score: MetalPipeline,
    pub qsa_indexer_top512: MetalPipeline,
    pub qsa_attention_splitk: MetalPipeline,
    pub qsa_attention_merge_sigmoid: MetalPipeline,
}

impl Qwen4MetalKernels {
    pub fn compile_and_load(ctx: &Arc<MetalContext>) -> Result<Self, QuantError> {
        let unified = MetalKernels::compile_and_load(ctx)?;
        let qwen4_lib = ctx.compile_library(&build_msl_qwen4_module())?;
        Ok(Self {
            unified,
            embed_gather_4stream: qwen4_lib.pipeline("qwen4_embed_gather_4stream")?,
            gr_norm_grouped: qwen4_lib.pipeline("qwen4_gr_norm_grouped")?,
            gr_down_silu_inject_bf16: qwen4_lib.pipeline("qwen4_gr_down_silu_inject_bf16")?,
            gr_down_silu_inject_fp8: qwen4_lib.pipeline("qwen4_gr_down_silu_inject_fp8")?,
            gr_up_mix_reduce_bf16: qwen4_lib.pipeline("qwen4_gr_up_mix_reduce_bf16")?,
            gr_up_mix_reduce_fp8: qwen4_lib.pipeline("qwen4_gr_up_mix_reduce_fp8")?,
            gr_residual_inject: qwen4_lib.pipeline("qwen4_gr_residual_inject")?,
            moe_shared_gr_finalize: qwen4_lib.pipeline("qwen4_moe_shared_gr_finalize")?,
            ple_dequant_fp8: qwen4_lib.pipeline("qwen4_ple_dequant_fp8")?,
            ple_gate_gv_conv_norm: qwen4_lib.pipeline("qwen4_ple_gate_gv_conv_norm")?,
            ple_dilated_conv_inject: qwen4_lib.pipeline("qwen4_ple_dilated_conv_inject")?,
            gdn_conv4_silu: qwen4_lib.pipeline("qwen4_gdn_conv4_silu")?,
            gdn_recurrent_fp32: qwen4_lib.pipeline("qwen4_gdn_recurrent_fp32")?,
            gdn_out_norm_sigmoid: qwen4_lib.pipeline("qwen4_gdn_out_norm_sigmoid")?,
            qsa_qk_norm_rope_kv_append: qwen4_lib.pipeline("qwen4_qsa_qk_norm_rope_kv_append")?,
            qsa_indexer_update_and_score: qwen4_lib.pipeline("qwen4_qsa_indexer_update_and_score")?,
            qsa_indexer_top512: qwen4_lib.pipeline("qwen4_qsa_indexer_top512")?,
            qsa_attention_splitk: qwen4_lib.pipeline("qwen4_qsa_attention_splitk")?,
            qsa_attention_merge_sigmoid: qwen4_lib.pipeline("qwen4_qsa_attention_merge_sigmoid")?,
            _qwen4_lib: qwen4_lib,
        })
    }
}

pub enum MetalGrMatrix {
    Bf16(MetalBuffer),
    Fp8 { w: MetalBuffer, scales: MetalBuffer },
}

impl MetalGrMatrix {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16(b) => b.bytes,
            Self::Fp8 { w, scales } => w.bytes + scales.bytes,
        }
    }
}

pub struct MetalGrMixerWeights {
    pub hc_norm: MetalBuffer,
    pub down_w: MetalGrMatrix,
    pub up_perm: MetalGrMatrix,
    pub inj_w: Option<MetalBuffer>,
}

impl MetalGrMixerWeights {
    pub fn byte_len(&self) -> usize {
        self.hc_norm.bytes
            + self.down_w.byte_len()
            + self.up_perm.byte_len()
            + self.inj_w.as_ref().map_or(0, |b| b.bytes)
    }
}

pub struct MetalPleWeights {
    pub key_proj: MetalLinear,
    pub value_proj: MetalLinear,
    pub conv_w: MetalBuffer,
    pub norm_key_p1: MetalBuffer,
    pub norm_query_p1: MetalBuffer,
    pub norm_conv_p1: MetalBuffer,
}

impl MetalPleWeights {
    pub fn byte_len(&self) -> usize {
        self.key_proj.byte_len()
            + self.value_proj.byte_len()
            + self.conv_w.bytes
            + self.norm_key_p1.bytes
            + self.norm_query_p1.bytes
            + self.norm_conv_p1.bytes
    }
}

pub struct MetalGdnLayerWeights {
    pub in_proj_qkv: MetalLinear,
    pub in_proj_z: MetalLinear,
    pub in_proj_a: MetalLinear,
    pub in_proj_b: MetalLinear,
    pub conv_w: MetalBuffer,
    pub dt_bias: MetalBuffer,
    pub a_log: MetalBuffer,
    pub norm_w: MetalBuffer,
    pub out_proj: MetalLinear,
}

impl MetalGdnLayerWeights {
    pub fn byte_len(&self) -> usize {
        self.in_proj_qkv.byte_len()
            + self.in_proj_z.byte_len()
            + self.in_proj_a.byte_len()
            + self.in_proj_b.byte_len()
            + self.conv_w.bytes
            + self.dt_bias.bytes
            + self.a_log.bytes
            + self.norm_w.bytes
            + self.out_proj.byte_len()
    }
}

pub struct MetalQsaLayerWeights {
    pub q_proj: MetalLinear,
    pub k_proj: MetalLinear,
    pub v_proj: MetalLinear,
    pub o_proj: MetalLinear,
    pub q_norm_p1: MetalBuffer,
    pub k_norm_p1: MetalBuffer,
    pub index_qk_proj: MetalLinear,
    pub idx_q_norm_p1: MetalBuffer,
    pub idx_k_norm_p1: MetalBuffer,
}

impl MetalQsaLayerWeights {
    pub fn byte_len(&self) -> usize {
        self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.byte_len()
            + self.o_proj.byte_len()
            + self.q_norm_p1.bytes
            + self.k_norm_p1.bytes
            + self.index_qk_proj.byte_len()
            + self.idx_q_norm_p1.bytes
            + self.idx_k_norm_p1.bytes
    }
}

pub enum MetalAttnBranchWeights {
    Gdn(MetalGdnLayerWeights),
    Qsa(MetalQsaLayerWeights),
}

impl MetalAttnBranchWeights {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Gdn(g) => g.byte_len(),
            Self::Qsa(q) => q.byte_len(),
        }
    }
}

pub struct MetalQwen4MoeWeights {
    pub router_gate: MetalLinear,
    pub shared_gate_w: MetalBuffer,
    pub shared_gate_up: MetalGatedPair,
    pub shared_down: MetalLinear,
    pub experts: MetalExperts,
}

impl MetalQwen4MoeWeights {
    pub fn byte_len(&self) -> usize {
        self.router_gate.byte_len()
            + self.shared_gate_w.bytes
            + self.shared_gate_up.byte_len()
            + self.shared_down.byte_len()
            + self.experts.byte_len()
    }
}

pub struct Qwen4MetalLayerWeights {
    pub attn_hc: MetalGrMixerWeights,
    pub attn: MetalAttnBranchWeights,
    pub mlp_hc: MetalGrMixerWeights,
    pub moe: MetalQwen4MoeWeights,
    pub ple: Option<MetalPleWeights>,
}

impl Qwen4MetalLayerWeights {
    pub fn byte_len(&self) -> usize {
        self.attn_hc.byte_len()
            + self.attn.byte_len()
            + self.mlp_hc.byte_len()
            + self.moe.byte_len()
            + self.ple.as_ref().map_or(0, MetalPleWeights::byte_len)
    }
}

pub struct Qwen4MetalWeights {
    pub embed_tokens: MetalBuffer,
    pub lm_head: MetalLinear,
    pub final_mixer: MetalGrMixerWeights,
    pub layers: Vec<Qwen4MetalLayerWeights>,
    pub qsa_rope_inv_freq: MetalBuffer,
    pub total_bytes: usize,
}

impl Qwen4MetalWeights {
    pub fn active_bytes_per_token(&self, dims: &Qwen4Dims, opts: &Qwen4Options) -> u64 {
        let mut bytes: u64 = (dims.hidden_size * 2) as u64 + self.lm_head.byte_len() as u64;
        for l in &self.layers {
            bytes += (l.attn_hc.down_w.byte_len() + l.attn_hc.up_perm.byte_len()) as u64;
            bytes += (l.mlp_hc.down_w.byte_len() + l.mlp_hc.up_perm.byte_len()) as u64;
            match &l.attn {
                MetalAttnBranchWeights::Gdn(g) => {
                    bytes += (g.in_proj_qkv.byte_len()
                        + g.in_proj_z.byte_len()
                        + g.in_proj_a.byte_len()
                        + g.in_proj_b.byte_len()
                        + g.out_proj.byte_len()) as u64;
                    let s_bytes = dims.gdn_v_heads * dims.gdn_head_dim * dims.gdn_head_dim * 4;
                    bytes += (s_bytes * 2) as u64;
                }
                MetalAttnBranchWeights::Qsa(q) => {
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
            let expert_gu_bytes = match &l.moe.experts {
                MetalExperts::Bf16 { .. } => dims.top_k * 2 * dims.moe_inter * dims.hidden_size * 2,
                MetalExperts::Fp8 { .. } => dims.top_k * 2 * dims.moe_inter * (dims.hidden_size + 4),
                MetalExperts::Nvfp4 { .. } => {
                    dims.top_k * 2 * dims.moe_inter * (dims.hidden_size / 2 + dims.hidden_size / 16)
                }
            };
            let expert_dn_bytes = match &l.moe.experts {
                MetalExperts::Bf16 { .. } => dims.top_k * dims.hidden_size * dims.moe_inter * 2,
                MetalExperts::Fp8 { .. } => dims.top_k * dims.hidden_size * (dims.moe_inter + 4),
                MetalExperts::Nvfp4 { .. } => {
                    dims.top_k * dims.hidden_size * (dims.moe_inter / 2 + dims.moe_inter / 16)
                }
            };
            bytes += (expert_gu_bytes + expert_dn_bytes) as u64;
            let _ = opts;
        }
        bytes += (self.final_mixer.down_w.byte_len() + self.final_mixer.up_perm.byte_len()) as u64;
        bytes
    }
}

fn load_metal_gr_mixer(
    source: &dyn TensorSource,
    prefix: &str,
    ctx: &MetalContext,
    dims: &Qwen4Dims,
    has_inject: bool,
    gr_quant: DenseQuantMode,
) -> Result<MetalGrMixerWeights, RuntimeError> {
    let hc_norm_vec = tensor_f32(source, &format!("{prefix}.hc_norm.weight"), 0.0)?;
    let down_vec = tensor_u16_bf16(source, &format!("{prefix}.input_mix_weight_down.weight"))?;
    let up_raw = tensor_u16_bf16(source, &format!("{prefix}.input_mix_weight_up.weight"))?;

    let h = dims.hidden_size;
    let s_cnt = dims.hc_count;
    let lr = dims.hc_lowrank;
    let mut up_perm_vec = vec![0u16; up_raw.len()];
    for d in 0..h {
        for s in 0..s_cnt {
            let src_row = s * h + d;
            let dst_row = d * s_cnt + s;
            up_perm_vec[dst_row * lr..(dst_row + 1) * lr]
                .copy_from_slice(&up_raw[src_row * lr..(src_row + 1) * lr]);
        }
    }

    let inj_w = if has_inject {
        Some(ctx.upload_pod(&tensor_u16_bf16(
            source,
            &format!("{prefix}.block_inject_weight.weight"),
        )?)?)
    } else {
        None
    };

    let (down_w, up_perm) = match gr_quant {
        DenseQuantMode::Bf16 => (
            MetalGrMatrix::Bf16(ctx.upload_pod(&down_vec)?),
            MetalGrMatrix::Bf16(ctx.upload_pod(&up_perm_vec)?),
        ),
        DenseQuantMode::Fp8 => {
            let (dw_u8, ds) = quantize_bf16_to_fp8_host(&down_vec, lr, s_cnt * h);
            let (uw_u8, us) = quantize_bf16_to_fp8_host(&up_perm_vec, h * s_cnt, lr);
            (
                MetalGrMatrix::Fp8 {
                    w: ctx.upload_bytes(&dw_u8)?,
                    scales: ctx.upload_pod(&ds)?,
                },
                MetalGrMatrix::Fp8 {
                    w: ctx.upload_bytes(&uw_u8)?,
                    scales: ctx.upload_pod(&us)?,
                },
            )
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            return Err(RuntimeError::InvalidArgument(
                "gr_quant supports only bf16 or fp8".into(),
            ));
        }
    };

    Ok(MetalGrMixerWeights {
        hc_norm: ctx.upload_pod(&hc_norm_vec)?,
        down_w,
        up_perm,
        inj_w,
    })
}

fn load_metal_qwen4_linear(
    source: &dyn TensorSource,
    name: &str,
    rows: usize,
    cols: usize,
    ctx: &MetalContext,
    mode: DenseQuantMode,
) -> Result<MetalLinear, RuntimeError> {
    let raw = tensor_u16_bf16(source, name)?;
    if raw.len() != rows * cols {
        return Err(QuantError::InvalidShape(format!(
            "{name}: expected {}x{} ({}), got {}",
            rows,
            cols,
            rows * cols,
            raw.len()
        ))
        .into());
    }
    upload_bf16_linear(ctx, &raw, rows, cols, mode)
}

fn load_qwen4_routed_experts(
    archive: &SafetensorsArchive,
    lp: &str,
    l: usize,
    dims: &Qwen4Dims,
    ctx: &MetalContext,
    mode: DenseQuantMode,
) -> Result<MetalExperts, RuntimeError> {
    let probe_scale = format!("{lp}.mlp.experts.0.gate_proj.weight_scale");
    if archive.tensor_meta(&probe_scale).is_none() {
        let triples = load_expert_triples(archive, l, dims.num_experts, dims.hidden_size, dims.moe_inter)?;
        return upload_metal_experts(ctx, triples, dims.hidden_size, dims.moe_inter, mode);
    }

    let gu_w_expert = dims.moe_inter * 2 * (dims.hidden_size / 2);
    let gu_s_expert = dims.moe_inter * 2 * (dims.hidden_size / 16);
    let dn_w_expert = dims.hidden_size * (dims.moe_inter / 2);
    let dn_s_expert = dims.hidden_size * (dims.moe_inter / 16);
    let half_gu_w = gu_w_expert / 2;
    let half_gu_s = gu_s_expert / 2;

    let mut stg_gu_w = vec![0u8; dims.num_experts * gu_w_expert];
    let mut stg_gu_s = vec![0u8; dims.num_experts * gu_s_expert];
    let mut stg_dn_w = vec![0u8; dims.num_experts * dn_w_expert];
    let mut stg_dn_s = vec![0u8; dims.num_experts * dn_s_expert];
    let mut stg_gs2 = vec![0.0f32; dims.num_experts];
    let mut stg_us2 = vec![0.0f32; dims.num_experts];
    let mut stg_ds2 = vec![0.0f32; dims.num_experts];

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

        stg_gs2[e] = read_f32_scalar(archive, &format!("{ep}.gate_proj.weight_scale_2"))?;
        stg_us2[e] = read_f32_scalar(archive, &format!("{ep}.up_proj.weight_scale_2"))?;
        stg_ds2[e] = read_f32_scalar(archive, &format!("{ep}.down_proj.weight_scale_2"))?;
    }

    Ok(MetalExperts::Nvfp4 {
        gate_up_packed: ctx.upload_bytes(&stg_gu_w)?,
        gate_up_scales: ctx.upload_bytes(&stg_gu_s)?,
        gate_scale2: ctx.upload_pod(&stg_gs2)?,
        up_scale2: ctx.upload_pod(&stg_us2)?,
        down_packed: ctx.upload_bytes(&stg_dn_w)?,
        down_scales: ctx.upload_bytes(&stg_dn_s)?,
        down_scale2: ctx.upload_pod(&stg_ds2)?,
    })
}

pub fn load_qwen4_metal_weights(
    dir: &Path,
    ctx: &MetalContext,
    dims: &Qwen4Dims,
    opts: &Qwen4Options,
) -> Result<(Qwen4MetalWeights, Option<HostPleStore>), RuntimeError> {
    let archive = SafetensorsArchive::open(dir)?;

    let embed_bf16 = tensor_u16_bf16(&archive, "model.language_model.embed_tokens.weight")?;
    let embed_tokens = ctx.upload_pod(&embed_bf16)?;
    drop(embed_bf16);

    let lm_bf16 = tensor_u16_bf16(&archive, "lm_head.weight")?;
    let lm_mode = match opts.lm_head_quant {
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => DenseQuantMode::Nvfp4NoHad,
        other => other,
    };
    let lm_head = upload_bf16_linear(ctx, &lm_bf16, dims.vocab_size, dims.hidden_size, lm_mode)?;
    drop(lm_bf16);

    let final_mixer = load_metal_gr_mixer(
        &archive,
        "model.language_model.hyper_connection_mixer",
        ctx,
        dims,
        false,
        opts.gr_quant,
    )?;

    let mut layers = Vec::with_capacity(dims.num_layers);
    let mut has_ple = false;
    for l in 0..dims.num_layers {
        let lp = format!("model.language_model.layers.{l}");
        let attn_hc = load_metal_gr_mixer(
            &archive,
            &format!("{lp}.attn_hyper_connection"),
            ctx,
            dims,
            true,
            opts.gr_quant,
        )?;
        let mlp_hc = load_metal_gr_mixer(
            &archive,
            &format!("{lp}.mlp_hyper_connection"),
            ctx,
            dims,
            true,
            opts.gr_quant,
        )?;

        let attn = if dims.is_qsa[l] {
            let sa = format!("{lp}.self_attn");
            MetalAttnBranchWeights::Qsa(MetalQsaLayerWeights {
                q_proj: load_metal_qwen4_linear(
                    &archive,
                    &format!("{sa}.q_proj.weight"),
                    dims.num_heads * dims.head_dim * 2,
                    dims.hidden_size,
                    ctx,
                    opts.dense_quant,
                )?,
                k_proj: load_metal_qwen4_linear(
                    &archive,
                    &format!("{sa}.k_proj.weight"),
                    dims.num_kv_heads * dims.head_dim,
                    dims.hidden_size,
                    ctx,
                    opts.dense_quant,
                )?,
                v_proj: load_metal_qwen4_linear(
                    &archive,
                    &format!("{sa}.v_proj.weight"),
                    dims.num_kv_heads * dims.head_dim,
                    dims.hidden_size,
                    ctx,
                    opts.dense_quant,
                )?,
                o_proj: load_metal_qwen4_linear(
                    &archive,
                    &format!("{sa}.o_proj.weight"),
                    dims.hidden_size,
                    dims.num_heads * dims.head_dim,
                    ctx,
                    opts.dense_quant,
                )?,
                q_norm_p1: ctx.upload_pod(&tensor_f32(&archive, &format!("{sa}.q_norm.weight"), 1.0)?)?,
                k_norm_p1: ctx.upload_pod(&tensor_f32(&archive, &format!("{sa}.k_norm.weight"), 1.0)?)?,
                index_qk_proj: load_metal_qwen4_linear(
                    &archive,
                    &format!("{sa}.indexer.index_qk_proj.weight"),
                    (dims.idx_q_heads + dims.idx_kv_heads) * dims.idx_head_dim,
                    dims.hidden_size,
                    ctx,
                    opts.dense_quant,
                )?,
                idx_q_norm_p1: ctx.upload_pod(&tensor_f32(
                    &archive,
                    &format!("{sa}.indexer.q_layernorm.weight"),
                    1.0,
                )?)?,
                idx_k_norm_p1: ctx.upload_pod(&tensor_f32(
                    &archive,
                    &format!("{sa}.indexer.k_layernorm.weight"),
                    1.0,
                )?)?,
            })
        } else {
            let la = format!("{lp}.linear_attn");
            let gate_quant = DenseQuantMode::Fp8;
            MetalAttnBranchWeights::Gdn(MetalGdnLayerWeights {
                in_proj_qkv: load_metal_qwen4_linear(
                    &archive,
                    &format!("{la}.in_proj_qkv.weight"),
                    dims.gdn_d_tot,
                    dims.hidden_size,
                    ctx,
                    opts.dense_quant,
                )?,
                in_proj_z: load_metal_qwen4_linear(
                    &archive,
                    &format!("{la}.in_proj_z.weight"),
                    dims.gdn_v_heads * dims.gdn_head_dim,
                    dims.hidden_size,
                    ctx,
                    opts.dense_quant,
                )?,
                in_proj_a: load_metal_qwen4_linear(
                    &archive,
                    &format!("{la}.in_proj_a.weight"),
                    dims.gdn_v_heads,
                    dims.hidden_size,
                    ctx,
                    gate_quant,
                )?,
                in_proj_b: load_metal_qwen4_linear(
                    &archive,
                    &format!("{la}.in_proj_b.weight"),
                    dims.gdn_v_heads,
                    dims.hidden_size,
                    ctx,
                    gate_quant,
                )?,
                conv_w: ctx.upload_pod(&tensor_f32(&archive, &format!("{la}.conv1d.weight"), 0.0)?)?,
                dt_bias: ctx.upload_pod(&tensor_f32(&archive, &format!("{la}.dt_bias"), 0.0)?)?,
                a_log: ctx.upload_pod(&tensor_f32(&archive, &format!("{la}.A_log"), 0.0)?)?,
                norm_w: ctx.upload_pod(&tensor_f32(&archive, &format!("{la}.norm.weight"), 0.0)?)?,
                out_proj: load_metal_qwen4_linear(
                    &archive,
                    &format!("{la}.out_proj.weight"),
                    dims.hidden_size,
                    dims.gdn_v_heads * dims.gdn_head_dim,
                    ctx,
                    opts.dense_quant,
                )?,
            })
        };

        let router_gate = load_metal_qwen4_linear(
            &archive,
            &format!("{lp}.mlp.gate.weight"),
            dims.num_experts,
            dims.hidden_size,
            ctx,
            DenseQuantMode::Fp8,
        )?;
        let shared_gate_w = ctx.upload_pod(&tensor_u16_bf16(
            &archive,
            &format!("{lp}.mlp.shared_expert_gate.weight"),
        )?)?;
        let se_gate = tensor_u16_bf16(&archive, &format!("{lp}.mlp.shared_expert.gate_proj.weight"))?;
        let se_up = tensor_u16_bf16(&archive, &format!("{lp}.mlp.shared_expert.up_proj.weight"))?;
        let shared_gate_up = upload_bf16_gated_pair(
            ctx,
            &se_gate,
            &se_up,
            dims.shared_inter,
            dims.hidden_size,
            opts.dense_quant,
        )?;
        let shared_down = load_metal_qwen4_linear(
            &archive,
            &format!("{lp}.mlp.shared_expert.down_proj.weight"),
            dims.hidden_size,
            dims.shared_inter,
            ctx,
            opts.dense_quant,
        )?;
        let experts = load_qwen4_routed_experts(&archive, &lp, l, dims, ctx, opts.dense_quant)?;

        let ple_prefix = format!("{lp}.ple");
        let ple = if archive.tensor_meta(&format!("{ple_prefix}.conv1d.weight")).is_some() {
            has_ple = true;
            Some(MetalPleWeights {
                key_proj: load_metal_qwen4_linear(
                    &archive,
                    &format!("{ple_prefix}.key_proj.weight"),
                    dims.hc_count * dims.hidden_size,
                    dims.hidden_size,
                    ctx,
                    opts.dense_quant,
                )?,
                value_proj: load_metal_qwen4_linear(
                    &archive,
                    &format!("{ple_prefix}.value_proj.weight"),
                    dims.hidden_size,
                    dims.hidden_size,
                    ctx,
                    opts.dense_quant,
                )?,
                conv_w: ctx.upload_pod(&tensor_f32(
                    &archive,
                    &format!("{ple_prefix}.conv1d.weight"),
                    0.0,
                )?)?,
                norm_key_p1: ctx.upload_pod(&tensor_f32(
                    &archive,
                    &format!("{ple_prefix}.norm_key.weight"),
                    1.0,
                )?)?,
                norm_query_p1: ctx.upload_pod(&tensor_f32(
                    &archive,
                    &format!("{ple_prefix}.norm_query.weight"),
                    1.0,
                )?)?,
                norm_conv_p1: ctx.upload_pod(&tensor_f32(
                    &archive,
                    &format!("{ple_prefix}.norm_conv.weight"),
                    1.0,
                )?)?,
            })
        } else {
            None
        };

        layers.push(Qwen4MetalLayerWeights {
            attn_hc,
            attn,
            mlp_hc,
            moe: MetalQwen4MoeWeights {
                router_gate,
                shared_gate_w,
                shared_gate_up,
                shared_down,
                experts,
            },
            ple,
        });
    }

    let ple_store = if has_ple {
        Some(HostPleStore::open(dir, &archive, dims.eos_token_id as i32)?)
    } else {
        None
    };

    let half_rot = dims.rotary_dim / 2;
    let inv_freq: Vec<f32> = (0..half_rot)
        .map(|i| 1.0f32 / dims.rope_theta.powf((2 * i) as f32 / (dims.rotary_dim as f32)))
        .collect();
    let qsa_rope_inv_freq = ctx.upload_pod(&inv_freq)?;

    let mut total_bytes =
        embed_tokens.bytes + lm_head.byte_len() + final_mixer.byte_len() + qsa_rope_inv_freq.bytes;
    for l in &layers {
        total_bytes += l.byte_len();
    }

    Ok((
        Qwen4MetalWeights {
            embed_tokens,
            lm_head,
            final_mixer,
            layers,
            qsa_rope_inv_freq,
            total_bytes,
        },
        ple_store,
    ))
}

pub struct Qwen4MetalState {
    pub tok_dev: MetalBuffer,
    pub dummy: MetalBuffer,
    pub r: MetalBuffer,
    pub xn: MetalBuffer,
    pub gr_r: MetalBuffer,
    pub gr_inj: MetalBuffer,
    pub x: MetalBuffer,
    pub final_h: MetalBuffer,
    pub qkv: MetalBuffer,
    pub z: MetalBuffer,
    pub g_a: MetalBuffer,
    pub g_b: MetalBuffer,
    pub gdn_y: MetalBuffer,
    pub q_gate: MetalBuffer,
    pub k_in: MetalBuffer,
    pub v_in: MetalBuffer,
    pub iqk: MetalBuffer,
    pub q_rot: MetalBuffer,
    pub gate_buf: MetalBuffer,
    pub iq_rot: MetalBuffer,
    pub qsa_scores: MetalBuffer,
    pub qsa_sel_blocks: MetalBuffer,
    pub qsa_sel_counts: MetalBuffer,
    pub qsa_splitk_o: MetalBuffer,
    pub qsa_splitk_m: MetalBuffer,
    pub qsa_splitk_l: MetalBuffer,
    pub qsa_y: MetalBuffer,
    pub branch_out: MetalBuffer,
    pub router_logits: MetalBuffer,
    pub topk_ids: MetalBuffer,
    pub topk_weights: MetalBuffer,
    pub shared_scale: MetalBuffer,
    pub shared_h: MetalBuffer,
    pub shared_y: MetalBuffer,
    pub moe_h: MetalBuffer,
    pub y_accum: MetalBuffer,
    pub ple_conv_state: MetalBuffer,
    pub ple_fp8_dev: MetalBuffer,
    pub ple_bf16_dev: MetalBuffer,
    pub ple_k_dev: MetalBuffer,
    pub ple_v_dev: MetalBuffer,
    pub ple_u_dev: MetalBuffer,
    pub ple_c_dev: MetalBuffer,
    pub gdn_conv_states: Vec<MetalBuffer>,
    pub gdn_states: Vec<MetalBuffer>,
    pub qsa_kv_k: Vec<MetalBuffer>,
    pub qsa_kv_v: Vec<MetalBuffer>,
    pub qsa_kv_scale_k: Vec<MetalBuffer>,
    pub qsa_kv_scale_v: Vec<MetalBuffer>,
    pub qsa_raw_ik: Vec<MetalBuffer>,
    pub qsa_pooled_k: Vec<MetalBuffer>,
    pub lm_topk_part_scores: MetalBuffer,
    pub lm_topk_part_ids: MetalBuffer,
    pub lm_topk_out_scores: MetalBuffer,
    pub lm_topk_out_ids: MetalBuffer,
    pub lm_logits_dev: MetalBuffer,
    pub ple_history: NgramHistory,
    pub ple_row_ids_host: Vec<u64>,
    pub ple_fp8_host: Vec<u8>,
    pub max_blocks: usize,
    pub idx_budget_blocks: usize,
    pub total_bytes: usize,
}

impl Qwen4MetalState {
    pub fn allocate(
        ctx: &MetalContext,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
    ) -> Result<Self, RuntimeError> {
        let t = QWEN4_METAL_T_CHUNK;
        let h = dims.hidden_size;
        let sh = dims.hc_count * h;
        let max_seq = opts.max_seq_len.max(16);
        let max_blocks = (max_seq / 4).max(1);
        let idx_budget_blocks = (dims.idx_budget / dims.idx_compress_ratio.max(1)).max(1);

        let tok_dev = ctx.alloc_zeroed(t * 4)?;
        let dummy = ctx.alloc_zeroed(64)?;
        let r = ctx.alloc_zeroed(t * sh * 2)?;
        let xn = ctx.alloc_zeroed(t * sh * 2)?;
        let gr_r = ctx.alloc_zeroed(t * dims.hc_lowrank * 2)?;
        let gr_inj = ctx.alloc_zeroed(t * dims.hc_count * 4)?;
        let x = ctx.alloc_zeroed(t * h * 2)?;
        let final_h = ctx.alloc_zeroed(t * h * 2)?;

        let qkv = ctx.alloc_zeroed(t * dims.gdn_d_tot * 2)?;
        let z = ctx.alloc_zeroed(t * dims.gdn_v_heads * dims.gdn_head_dim * 2)?;
        let g_a = ctx.alloc_zeroed(t * dims.gdn_v_heads * 2)?;
        let g_b = ctx.alloc_zeroed(t * dims.gdn_v_heads * 2)?;
        let gdn_y = ctx.alloc_zeroed(t * dims.gdn_v_heads * dims.gdn_head_dim * 2)?;

        let q_gate = ctx.alloc_zeroed(t * dims.num_heads * dims.head_dim * 4)?;
        let k_in = ctx.alloc_zeroed(t * dims.num_kv_heads * dims.head_dim * 2)?;
        let v_in = ctx.alloc_zeroed(t * dims.num_kv_heads * dims.head_dim * 2)?;
        let iqk =
            ctx.alloc_zeroed(t * (dims.idx_q_heads + dims.idx_kv_heads) * dims.idx_head_dim * 2)?;
        let q_rot = ctx.alloc_zeroed(t * dims.num_heads * dims.head_dim * 2)?;
        let gate_buf = ctx.alloc_zeroed(t * dims.num_heads * dims.head_dim * 2)?;
        let iq_rot = ctx.alloc_zeroed(t * dims.idx_q_heads * dims.idx_head_dim * 2)?;
        let qsa_scores = ctx.alloc_zeroed(t * max_blocks * 4)?;
        let qsa_sel_blocks = ctx.alloc_zeroed(t * idx_budget_blocks * 4)?;
        let qsa_sel_counts = ctx.alloc_zeroed(t * 4)?;
        let qsa_splitk_o =
            ctx.alloc_zeroed(t * dims.num_heads * QWEN4_METAL_QSA_SPLITS * dims.head_dim * 4)?;
        let qsa_splitk_m = ctx.alloc_zeroed(t * dims.num_heads * QWEN4_METAL_QSA_SPLITS * 4)?;
        let qsa_splitk_l = ctx.alloc_zeroed(t * dims.num_heads * QWEN4_METAL_QSA_SPLITS * 4)?;
        let qsa_y = ctx.alloc_zeroed(t * dims.num_heads * dims.head_dim * 2)?;
        let branch_out = ctx.alloc_zeroed(t * h * 2)?;

        let router_logits = ctx.alloc_zeroed(t * dims.num_experts * 4)?;
        let topk_ids = ctx.alloc_zeroed(t * dims.top_k * 4)?;
        let topk_weights = ctx.alloc_zeroed(t * dims.top_k * 4)?;
        let shared_scale = ctx.alloc_zeroed(t * 4)?;
        let shared_h = ctx.alloc_zeroed(t * dims.shared_inter * 2)?;
        let shared_y = ctx.alloc_zeroed(t * h * 2)?;
        let moe_h = ctx.alloc_zeroed(t * dims.top_k * dims.moe_inter * 2)?;
        let y_accum = ctx.alloc_zeroed(t * dims.top_k * h * 4)?;

        let ple_conv_state = ctx.alloc_zeroed(9 * sh * 2)?;
        let ple_fp8_dev = ctx.alloc_zeroed(t * h)?;
        let ple_bf16_dev = ctx.alloc_zeroed(t * h * 2)?;
        let ple_k_dev = ctx.alloc_zeroed(t * sh * 2)?;
        let ple_v_dev = ctx.alloc_zeroed(t * h * 2)?;
        let ple_u_dev = ctx.alloc_zeroed(t * sh * 2)?;
        let ple_c_dev = ctx.alloc_zeroed(t * sh * 2)?;

        let mut gdn_conv_states = Vec::with_capacity(dims.gdn_layer_count);
        let mut gdn_states = Vec::with_capacity(dims.gdn_layer_count);
        for _ in 0..dims.gdn_layer_count {
            gdn_conv_states.push(ctx.alloc_zeroed(3 * dims.gdn_d_tot * 2)?);
            gdn_states.push(ctx.alloc_zeroed(
                dims.gdn_v_heads * dims.gdn_head_dim * dims.gdn_head_dim * 4,
            )?);
        }

        let kv_elem_bytes = if opts.kv_cache.is_int8() { 1 } else { 2 };
        let mut qsa_kv_k = Vec::with_capacity(dims.qsa_layer_count);
        let mut qsa_kv_v = Vec::with_capacity(dims.qsa_layer_count);
        let mut qsa_kv_scale_k = Vec::with_capacity(dims.qsa_layer_count);
        let mut qsa_kv_scale_v = Vec::with_capacity(dims.qsa_layer_count);
        let mut qsa_raw_ik = Vec::with_capacity(dims.qsa_layer_count);
        let mut qsa_pooled_k = Vec::with_capacity(dims.qsa_layer_count);
        for _ in 0..dims.qsa_layer_count {
            qsa_kv_k.push(ctx.alloc_zeroed(
                max_seq * dims.num_kv_heads * dims.head_dim * kv_elem_bytes,
            )?);
            qsa_kv_v.push(ctx.alloc_zeroed(
                max_seq * dims.num_kv_heads * dims.head_dim * kv_elem_bytes,
            )?);
            qsa_kv_scale_k.push(ctx.alloc_zeroed(max_seq * dims.num_kv_heads * 4)?);
            qsa_kv_scale_v.push(ctx.alloc_zeroed(max_seq * dims.num_kv_heads * 4)?);
            qsa_raw_ik.push(ctx.alloc_zeroed(max_seq * dims.idx_head_dim * 2)?);
            qsa_pooled_k.push(ctx.alloc_zeroed(max_blocks * dims.idx_head_dim * 2)?);
        }

        let lm_topk_part_scores = ctx.alloc_zeroed(t * METAL_TOPK_PARTS_CAP * 16 * 4)?;
        let lm_topk_part_ids = ctx.alloc_zeroed(t * METAL_TOPK_PARTS_CAP * 16 * 4)?;
        let lm_topk_out_scores = ctx.alloc_zeroed(t * METAL_TOPK_CANDIDATES * 4)?;
        let lm_topk_out_ids = ctx.alloc_zeroed(t * METAL_TOPK_CANDIDATES * 4)?;
        let lm_logits_dev = ctx.alloc_zeroed(t * dims.vocab_size * 4)?;

        let mut st = Self {
            tok_dev,
            dummy,
            r,
            xn,
            gr_r,
            gr_inj,
            x,
            final_h,
            qkv,
            z,
            g_a,
            g_b,
            gdn_y,
            q_gate,
            k_in,
            v_in,
            iqk,
            q_rot,
            gate_buf,
            iq_rot,
            qsa_scores,
            qsa_sel_blocks,
            qsa_sel_counts,
            qsa_splitk_o,
            qsa_splitk_m,
            qsa_splitk_l,
            qsa_y,
            branch_out,
            router_logits,
            topk_ids,
            topk_weights,
            shared_scale,
            shared_h,
            shared_y,
            moe_h,
            y_accum,
            ple_conv_state,
            ple_fp8_dev,
            ple_bf16_dev,
            ple_k_dev,
            ple_v_dev,
            ple_u_dev,
            ple_c_dev,
            gdn_conv_states,
            gdn_states,
            qsa_kv_k,
            qsa_kv_v,
            qsa_kv_scale_k,
            qsa_kv_scale_v,
            qsa_raw_ik,
            qsa_pooled_k,
            lm_topk_part_scores,
            lm_topk_part_ids,
            lm_topk_out_scores,
            lm_topk_out_ids,
            lm_logits_dev,
            ple_history: NgramHistory::new(dims.eos_token_id as i32),
            ple_row_ids_host: vec![0u64; t * PLE_NGRAM_HEADS],
            ple_fp8_host: vec![0u8; t * PLE_TOKEN_BYTES],
            max_blocks,
            idx_budget_blocks,
            total_bytes: 0,
        };
        st.total_bytes = st.compute_total_bytes();
        Ok(st)
    }

    fn compute_total_bytes(&self) -> usize {
        let mut sum = self.tok_dev.bytes
            + self.dummy.bytes
            + self.r.bytes
            + self.xn.bytes
            + self.gr_r.bytes
            + self.gr_inj.bytes
            + self.x.bytes
            + self.final_h.bytes
            + self.qkv.bytes
            + self.z.bytes
            + self.g_a.bytes
            + self.g_b.bytes
            + self.gdn_y.bytes
            + self.q_gate.bytes
            + self.k_in.bytes
            + self.v_in.bytes
            + self.iqk.bytes
            + self.q_rot.bytes
            + self.gate_buf.bytes
            + self.iq_rot.bytes
            + self.qsa_scores.bytes
            + self.qsa_sel_blocks.bytes
            + self.qsa_sel_counts.bytes
            + self.qsa_splitk_o.bytes
            + self.qsa_splitk_m.bytes
            + self.qsa_splitk_l.bytes
            + self.qsa_y.bytes
            + self.branch_out.bytes
            + self.router_logits.bytes
            + self.topk_ids.bytes
            + self.topk_weights.bytes
            + self.shared_scale.bytes
            + self.shared_h.bytes
            + self.shared_y.bytes
            + self.moe_h.bytes
            + self.y_accum.bytes
            + self.ple_conv_state.bytes
            + self.ple_fp8_dev.bytes
            + self.ple_bf16_dev.bytes
            + self.ple_k_dev.bytes
            + self.ple_v_dev.bytes
            + self.ple_u_dev.bytes
            + self.ple_c_dev.bytes
            + self.lm_topk_part_scores.bytes
            + self.lm_topk_part_ids.bytes
            + self.lm_topk_out_scores.bytes
            + self.lm_topk_out_ids.bytes
            + self.lm_logits_dev.bytes;
        for b in self
            .gdn_conv_states
            .iter()
            .chain(self.gdn_states.iter())
            .chain(self.qsa_kv_k.iter())
            .chain(self.qsa_kv_v.iter())
            .chain(self.qsa_kv_scale_k.iter())
            .chain(self.qsa_kv_scale_v.iter())
            .chain(self.qsa_raw_ik.iter())
            .chain(self.qsa_pooled_k.iter())
        {
            sum += b.bytes;
        }
        sum
    }

    pub fn reset(&mut self, dims: &Qwen4Dims) -> Result<(), RuntimeError> {
        self.ple_history = NgramHistory::new(dims.eos_token_id as i32);
        self.ple_conv_state.zero_fill();
        self.y_accum.zero_fill();
        for b in self.gdn_conv_states.iter().chain(self.gdn_states.iter()) {
            b.zero_fill();
        }
        Ok(())
    }

    pub fn reconfigure_kv_cache(
        &mut self,
        ctx: &MetalContext,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
    ) -> Result<(), RuntimeError> {
        let max_seq = opts.max_seq_len.max(16);
        let kv_elem_bytes = if opts.kv_cache.is_int8() { 1 } else { 2 };
        let kv_bytes = max_seq * dims.num_kv_heads * dims.head_dim * kv_elem_bytes;
        self.qsa_kv_k.clear();
        self.qsa_kv_v.clear();
        for _ in 0..dims.qsa_layer_count {
            self.qsa_kv_k.push(ctx.alloc_zeroed(kv_bytes)?);
            self.qsa_kv_v.push(ctx.alloc_zeroed(kv_bytes)?);
        }
        self.total_bytes = self.compute_total_bytes();
        Ok(())
    }
}

pub struct Qwen4MetalEngine {
    pub ctx: Arc<MetalContext>,
    pub kernels: Qwen4MetalKernels,
    pub config: ModelConfig,
    pub dims: Qwen4Dims,
    pub opts: Qwen4Options,
    pub weights: Qwen4MetalWeights,
    pub state: Qwen4MetalState,
    pub ple_store: Option<HostPleStore>,
    pub tokenizer: Tokenizer,
    pub seq_pos: usize,
    pub last_row: usize,
}

impl Qwen4MetalEngine {
    pub fn open(model_dir: impl AsRef<Path>, opts: Qwen4Options) -> Result<Self, RuntimeError> {
        let dir = model_dir.as_ref();
        let cfg_path = dir.join("config.json");
        let cfg_raw = std::fs::read_to_string(&cfg_path)?;
        let config = ModelConfig::from_hf_config_json(&cfg_raw)?;
        let dims = Qwen4Dims::from_model_config(&config)?;
        let tokenizer = Tokenizer::open_model_dir(dir)?
            .ok_or_else(|| RuntimeError::InvalidArgument("missing tokenizer in model dir".into()))?;

        let ordinal = opts.device_ordinal.max(0) as usize;
        let ctx = MetalContext::open(ordinal)?;
        let kernels = Qwen4MetalKernels::compile_and_load(&ctx)?;
        let (weights, ple_store) = load_qwen4_metal_weights(dir, &ctx, &dims, &opts)?;
        let state = Qwen4MetalState::allocate(&ctx, &dims, &opts)?;

        Ok(Self {
            ctx,
            kernels,
            config,
            dims,
            opts,
            weights,
            state,
            ple_store,
            tokenizer,
            seq_pos: 0,
            last_row: 0,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn dims(&self) -> &Qwen4Dims {
        &self.dims
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.info.name
    }

    pub fn quant_mode(&self) -> &'static str {
        match self.opts.dense_quant {
            DenseQuantMode::Bf16 => "bf16",
            DenseQuantMode::Fp8 => "fp8",
            DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => "nvfp4",
        }
    }

    pub fn active_bytes_per_token(&self) -> u64 {
        self.weights.active_bytes_per_token(&self.dims, &self.opts)
    }

    pub fn vram_used_bytes(&self) -> usize {
        self.weights.total_bytes + self.state.total_bytes
    }

    pub fn vram_total_bytes(&self) -> usize {
        (self.ctx.info.recommended_max_working_set_bytes as usize).max(self.vram_used_bytes())
    }

    pub fn reset(&mut self) -> Result<(), RuntimeError> {
        self.seq_pos = 0;
        self.last_row = 0;
        self.state.reset(&self.dims)
    }

    pub fn reconfigure_kv_cache(&mut self, mode: KvCacheMode) -> Result<(), RuntimeError> {
        if self.opts.kv_cache != mode {
            self.opts.kv_cache = mode;
            self.state
                .reconfigure_kv_cache(&self.ctx, &self.dims, &self.opts)?;
        }
        self.reset()
    }

    fn gather_ple_for_tokens(&mut self, tokens: &[u32], advance: bool) -> Result<(), RuntimeError> {
        let Some(ref store) = self.ple_store else {
            return Ok(());
        };
        let t_count = tokens.len();
        let tok_i32: Vec<i32> = tokens.iter().map(|&id| id as i32).collect();
        let next_hist = store.gather_tokens(
            &tok_i32,
            self.state.ple_history,
            &mut self.state.ple_row_ids_host,
            &mut self.state.ple_fp8_host,
        )?;
        if advance {
            self.state.ple_history = next_hist;
        }
        self.state
            .ple_fp8_dev
            .write_bytes(0, &self.state.ple_fp8_host[..t_count * PLE_TOKEN_BYTES])?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gr_mix(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        hc: &MetalGrMixerWeights,
        state: &Qwen4MetalState,
        dims: &Qwen4Dims,
        t_count: usize,
        with_inject: bool,
        out_x: &MetalBuffer,
    ) {
        let t_u = t_count as u32;
        let h_u = dims.hidden_size as u32;
        let s_u = dims.hc_count as u32;
        let sh_u = (dims.hc_count * dims.hidden_size) as u32;
        let lr_u = dims.hc_lowrank as u32;

        let norm_p = MslQwen4GrNormParams {
            t_count: t_u,
            h_dim: h_u,
            s_streams: s_u,
            w_stride: h_u,
            eps: dims.rms_norm_eps,
            add_one: 1.0,
        };
        enc.set_pipeline(&kernels.gr_norm_grouped);
        enc.set_buffer(0, &state.r, 0);
        enc.set_buffer(1, &hc.hc_norm, 0);
        enc.set_buffer(2, &state.xn, 0);
        enc.set_bytes(3, &norm_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * dims.hc_count), tg_1d(256));

        let down_rows = dims.hc_lowrank + if with_inject { dims.hc_count } else { 0 };
        let down_p = MslQwen4GrDownParams {
            t_count: t_u,
            sh_dim: sh_u,
            lowrank: lr_u,
            s_streams: s_u,
            with_inject: u32::from(with_inject),
            _pad0: 0,
        };
        let inj_buf = hc.inj_w.as_ref().unwrap_or(&state.dummy);
        match &hc.down_w {
            MetalGrMatrix::Bf16(dw) => {
                enc.set_pipeline(&kernels.gr_down_silu_inject_bf16);
                enc.set_buffer(0, &state.xn, 0);
                enc.set_buffer(1, dw, 0);
                enc.set_buffer(2, inj_buf, 0);
                enc.set_buffer(3, &state.gr_r, 0);
                enc.set_buffer(4, &state.gr_inj, 0);
                enc.set_bytes(5, &down_p);
                enc.dispatch_threadgroups(MtlSize::grid_2d(down_rows, t_count), tg_1d(256));
            }
            MetalGrMatrix::Fp8 { w, scales } => {
                enc.set_pipeline(&kernels.gr_down_silu_inject_fp8);
                enc.set_buffer(0, &state.xn, 0);
                enc.set_buffer(1, w, 0);
                enc.set_buffer(2, scales, 0);
                enc.set_buffer(3, inj_buf, 0);
                enc.set_buffer(4, &state.gr_r, 0);
                enc.set_buffer(5, &state.gr_inj, 0);
                enc.set_bytes(6, &down_p);
                enc.dispatch_threadgroups(MtlSize::grid_2d(down_rows, t_count), tg_1d(256));
            }
        }

        let up_p = MslQwen4GrUpParams {
            t_count: t_u,
            h_dim: h_u,
            lowrank: lr_u,
            s_streams: s_u,
        };
        let up_grid = MtlSize::grid_2d(dims.hidden_size.div_ceil(8), t_count);
        match &hc.up_perm {
            MetalGrMatrix::Bf16(up) => {
                enc.set_pipeline(&kernels.gr_up_mix_reduce_bf16);
                enc.set_buffer(0, &state.xn, 0);
                enc.set_buffer(1, &state.gr_r, 0);
                enc.set_buffer(2, up, 0);
                enc.set_buffer(3, out_x, 0);
                enc.set_bytes(4, &up_p);
                enc.dispatch_threadgroups(up_grid, tg_1d(256));
            }
            MetalGrMatrix::Fp8 { w, scales } => {
                enc.set_pipeline(&kernels.gr_up_mix_reduce_fp8);
                enc.set_buffer(0, &state.xn, 0);
                enc.set_buffer(1, &state.gr_r, 0);
                enc.set_buffer(2, w, 0);
                enc.set_buffer(3, scales, 0);
                enc.set_buffer(4, out_x, 0);
                enc.set_bytes(5, &up_p);
                enc.dispatch_threadgroups(up_grid, tg_1d(256));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_ple_block(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        ple: &MetalPleWeights,
        state: &Qwen4MetalState,
        weight_scale: f32,
        t_count: usize,
        dims: &Qwen4Dims,
        write_state: bool,
    ) {
        let total_elems = t_count * dims.hidden_size;
        let dq_p = MslQwen4PleDequantParams {
            total_elems: total_elems as u32,
            weight_scale,
        };
        enc.set_pipeline(&kernels.ple_dequant_fp8);
        enc.set_buffer(0, &state.ple_fp8_dev, 0);
        enc.set_buffer(1, &state.ple_bf16_dev, 0);
        enc.set_bytes(2, &dq_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(total_elems.div_ceil(256)), tg_1d(256));

        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            &ple.key_proj,
            &state.ple_bf16_dev,
            0,
            &state.ple_k_dev,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            &ple.value_proj,
            &state.ple_bf16_dev,
            0,
            &state.ple_v_dev,
            &state.dummy,
            t_count,
            0,
        );

        let gate_p = MslQwen4PleGateParams {
            t_count: t_count as u32,
            h_dim: dims.hidden_size as u32,
            s_streams: dims.hc_count as u32,
            eps: dims.rms_norm_eps,
        };
        enc.set_pipeline(&kernels.ple_gate_gv_conv_norm);
        enc.set_buffer(0, &state.r, 0);
        enc.set_buffer(1, &state.ple_k_dev, 0);
        enc.set_buffer(2, &state.ple_v_dev, 0);
        enc.set_buffer(3, &ple.norm_key_p1, 0);
        enc.set_buffer(4, &ple.norm_query_p1, 0);
        enc.set_buffer(5, &ple.norm_conv_p1, 0);
        enc.set_buffer(6, &state.ple_u_dev, 0);
        enc.set_buffer(7, &state.ple_c_dev, 0);
        enc.set_bytes(8, &gate_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * dims.hc_count), tg_1d(256));

        let sh_dim = dims.hc_count * dims.hidden_size;
        let conv_p = MslQwen4PleConvParams {
            t_count: t_count as u32,
            sh_dim: sh_dim as u32,
            write_state: u32::from(write_state),
            _pad0: 0,
        };
        enc.set_pipeline(&kernels.ple_dilated_conv_inject);
        enc.set_buffer(0, &state.r, 0);
        enc.set_buffer(1, &state.ple_u_dev, 0);
        enc.set_buffer(2, &state.ple_c_dev, 0);
        enc.set_buffer(3, &ple.conv_w, 0);
        enc.set_buffer(4, &state.ple_conv_state, 0);
        enc.set_bytes(5, &conv_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(sh_dim.div_ceil(256)), tg_1d(256));
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_gdn_branch(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        gdn: &MetalGdnLayerWeights,
        state: &Qwen4MetalState,
        g_idx: usize,
        dims: &Qwen4Dims,
        t_count: usize,
        write_in_place: bool,
    ) {
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            &gdn.in_proj_qkv,
            &state.x,
            0,
            &state.qkv,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            &gdn.in_proj_z,
            &state.x,
            0,
            &state.z,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            &gdn.in_proj_a,
            &state.x,
            0,
            &state.g_a,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            &gdn.in_proj_b,
            &state.x,
            0,
            &state.g_b,
            &state.dummy,
            t_count,
            0,
        );

        let conv_p = MslQwen4GdnConvParams {
            t_count: t_count as u32,
            d_tot: dims.gdn_d_tot as u32,
            write_in_place: u32::from(write_in_place),
            _pad0: 0,
        };
        enc.set_pipeline(&kernels.gdn_conv4_silu);
        enc.set_buffer(0, &state.qkv, 0);
        enc.set_buffer(1, &gdn.conv_w, 0);
        enc.set_buffer(2, &state.gdn_conv_states[g_idx], 0);
        enc.set_bytes(3, &conv_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_1d(dims.gdn_d_tot.div_ceil(256)),
            tg_1d(256),
        );

        let rec_p = MslQwen4GdnRecParams {
            t_count: t_count as u32,
            qk_heads: dims.gdn_qk_heads as u32,
            v_heads: dims.gdn_v_heads as u32,
            head_dim: dims.gdn_head_dim as u32,
            write_in_place: u32::from(write_in_place),
            tiled_heads: 0,
        };
        enc.set_pipeline(&kernels.gdn_recurrent_fp32);
        enc.set_buffer(0, &state.qkv, 0);
        enc.set_buffer(1, &state.g_a, 0);
        enc.set_buffer(2, &state.g_b, 0);
        enc.set_buffer(3, &gdn.dt_bias, 0);
        enc.set_buffer(4, &gdn.a_log, 0);
        enc.set_buffer(5, &state.gdn_states[g_idx], 0);
        enc.set_buffer(6, &state.gdn_y, 0);
        enc.set_bytes(7, &rec_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(dims.gdn_v_heads, dims.gdn_head_dim),
            tg_1d(32),
        );

        let norm_p = MslQwen4GdnOutNormParams {
            t_count: t_count as u32,
            v_heads: dims.gdn_v_heads as u32,
            head_dim: dims.gdn_head_dim as u32,
            eps: dims.rms_norm_eps,
        };
        enc.set_pipeline(&kernels.gdn_out_norm_sigmoid);
        enc.set_buffer(0, &state.gdn_y, 0);
        enc.set_buffer(1, &state.z, 0);
        enc.set_buffer(2, &gdn.norm_w, 0);
        enc.set_buffer(3, &state.gdn_y, 0);
        enc.set_bytes(4, &norm_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * dims.gdn_v_heads), tg_1d(256));

        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            &gdn.out_proj,
            &state.gdn_y,
            0,
            &state.branch_out,
            &state.dummy,
            t_count,
            0,
        );

        let inj_p = MslQwen4GrInjectParams {
            t_count: t_count as u32,
            h_dim: dims.hidden_size as u32,
            s_streams: dims.hc_count as u32,
            top_k: 0,
        };
        enc.set_pipeline(&kernels.gr_residual_inject);
        enc.set_buffer(0, &state.r, 0);
        enc.set_buffer(1, &state.branch_out, 0);
        enc.set_buffer(2, &state.gr_inj, 0);
        enc.set_bytes(3, &inj_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(dims.hidden_size.div_ceil(256), t_count),
            tg_1d(256),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_qsa_branch(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        qsa: &MetalQsaLayerWeights,
        weights: &Qwen4MetalWeights,
        state: &Qwen4MetalState,
        q_idx: usize,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        t_count: usize,
        start_pos: u32,
    ) {
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            &qsa.q_proj,
            &state.x,
            0,
            &state.q_gate,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            &qsa.k_proj,
            &state.x,
            0,
            &state.k_in,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            &qsa.v_proj,
            &state.x,
            0,
            &state.v_in,
            &state.dummy,
            t_count,
            0,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            &qsa.index_qk_proj,
            &state.x,
            0,
            &state.iqk,
            &state.dummy,
            t_count,
            0,
        );

        let kv_is_int8 = u32::from(opts.kv_cache.is_int8());
        let prep_p = MslQwen4QsaPrepParams {
            t_count: t_count as u32,
            start_pos,
            n_q: dims.num_heads as u32,
            n_kv: dims.num_kv_heads as u32,
            n_idx: dims.idx_q_heads as u32,
            head_dim: dims.head_dim as u32,
            idx_head_dim: dims.idx_head_dim as u32,
            rotary_dim: dims.rotary_dim as u32,
            kv_is_int8,
            eps: dims.rms_norm_eps,
        };
        let qk_gx = dims.num_heads + 2 * dims.num_kv_heads + dims.idx_q_heads + 1;
        enc.set_pipeline(&kernels.qsa_qk_norm_rope_kv_append);
        enc.set_buffer(0, &state.q_gate, 0);
        enc.set_buffer(1, &state.k_in, 0);
        enc.set_buffer(2, &state.v_in, 0);
        enc.set_buffer(3, &state.iqk, 0);
        enc.set_buffer(4, &qsa.q_norm_p1, 0);
        enc.set_buffer(5, &qsa.k_norm_p1, 0);
        enc.set_buffer(6, &qsa.idx_q_norm_p1, 0);
        enc.set_buffer(7, &weights.qsa_rope_inv_freq, 0);
        enc.set_buffer(8, &state.q_rot, 0);
        enc.set_buffer(9, &state.gate_buf, 0);
        enc.set_buffer(10, &state.qsa_kv_k[q_idx], 0);
        enc.set_buffer(11, &state.qsa_kv_v[q_idx], 0);
        enc.set_buffer(12, &state.qsa_kv_scale_k[q_idx], 0);
        enc.set_buffer(13, &state.qsa_kv_scale_v[q_idx], 0);
        enc.set_buffer(14, &state.iq_rot, 0);
        enc.set_buffer(15, &state.qsa_raw_ik[q_idx], 0);
        enc.set_bytes(16, &prep_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(qk_gx, t_count), tg_1d(256));

        let max_end_blocks = (((start_pos as usize) + t_count) / 4).max(1);
        let idx_gx = max_end_blocks.div_ceil(4);
        let idx_p = MslQwen4QsaIdxParams {
            t_count: t_count as u32,
            start_pos,
            n_idx: dims.idx_q_heads as u32,
            idx_head_dim: dims.idx_head_dim as u32,
            rotary_dim: dims.rotary_dim as u32,
            max_blocks: state.max_blocks as u32,
            budget_blocks: state.idx_budget_blocks as u32,
            eps: dims.rms_norm_eps,
        };
        enc.set_pipeline(&kernels.qsa_indexer_update_and_score);
        enc.set_buffer(0, &state.qsa_raw_ik[q_idx], 0);
        enc.set_buffer(1, &qsa.idx_k_norm_p1, 0);
        enc.set_buffer(2, &weights.qsa_rope_inv_freq, 0);
        enc.set_buffer(3, &state.qsa_pooled_k[q_idx], 0);
        enc.set_buffer(4, &state.iq_rot, 0);
        enc.set_buffer(5, &state.qsa_scores, 0);
        enc.set_bytes(6, &idx_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(idx_gx, t_count), tg_1d(128));

        let top_p = MslQwen4QsaTopkParams {
            t_count: t_count as u32,
            start_pos,
            max_blocks: state.max_blocks as u32,
            budget_blocks: state.idx_budget_blocks as u32,
        };
        enc.set_pipeline(&kernels.qsa_indexer_top512);
        enc.set_buffer(0, &state.qsa_scores, 0);
        enc.set_buffer(1, &state.qsa_sel_blocks, 0);
        enc.set_buffer(2, &state.qsa_sel_counts, 0);
        enc.set_bytes(3, &top_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));

        let attn_p = MslQwen4QsaAttnParams {
            t_count: t_count as u32,
            start_pos,
            n_q: dims.num_heads as u32,
            n_kv: dims.num_kv_heads as u32,
            head_dim: dims.head_dim as u32,
            num_splits: QWEN4_METAL_QSA_SPLITS as u32,
            kv_is_int8,
            budget_blocks: state.idx_budget_blocks as u32,
            attn_scale: 1.0f32 / (dims.head_dim as f32).sqrt(),
            _pad0: 0,
        };
        enc.set_pipeline(&kernels.qsa_attention_splitk);
        enc.set_buffer(0, &state.q_rot, 0);
        enc.set_buffer(1, &state.qsa_kv_k[q_idx], 0);
        enc.set_buffer(2, &state.qsa_kv_v[q_idx], 0);
        enc.set_buffer(3, &state.qsa_kv_scale_k[q_idx], 0);
        enc.set_buffer(4, &state.qsa_kv_scale_v[q_idx], 0);
        enc.set_buffer(5, &state.qsa_sel_blocks, 0);
        enc.set_buffer(6, &state.qsa_sel_counts, 0);
        enc.set_buffer(7, &state.qsa_splitk_o, 0);
        enc.set_buffer(8, &state.qsa_splitk_m, 0);
        enc.set_buffer(9, &state.qsa_splitk_l, 0);
        enc.set_bytes(10, &attn_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_3d(QWEN4_METAL_QSA_SPLITS, dims.num_heads, t_count),
            tg_1d(256),
        );

        let merge_p = MslQwen4QsaMergeParams {
            t_count: t_count as u32,
            n_q: dims.num_heads as u32,
            head_dim: dims.head_dim as u32,
            num_splits: QWEN4_METAL_QSA_SPLITS as u32,
        };
        enc.set_pipeline(&kernels.qsa_attention_merge_sigmoid);
        enc.set_buffer(0, &state.qsa_splitk_o, 0);
        enc.set_buffer(1, &state.qsa_splitk_m, 0);
        enc.set_buffer(2, &state.qsa_splitk_l, 0);
        enc.set_buffer(3, &state.gate_buf, 0);
        enc.set_buffer(4, &state.qsa_y, 0);
        enc.set_bytes(5, &merge_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(dims.num_heads, t_count), tg_1d(256));

        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            &qsa.o_proj,
            &state.qsa_y,
            0,
            &state.branch_out,
            &state.dummy,
            t_count,
            0,
        );

        let inj_p = MslQwen4GrInjectParams {
            t_count: t_count as u32,
            h_dim: dims.hidden_size as u32,
            s_streams: dims.hc_count as u32,
            top_k: 0,
        };
        enc.set_pipeline(&kernels.gr_residual_inject);
        enc.set_buffer(0, &state.r, 0);
        enc.set_buffer(1, &state.branch_out, 0);
        enc.set_buffer(2, &state.gr_inj, 0);
        enc.set_bytes(3, &inj_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(dims.hidden_size.div_ceil(256), t_count),
            tg_1d(256),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_moe_branch(
        enc: &mut MetalComputeEncoder<'_>,
        kernels: &Qwen4MetalKernels,
        moe: &MetalQwen4MoeWeights,
        state: &Qwen4MetalState,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        t_count: usize,
    ) {
        let t_u = t_count as u32;
        let h_u = dims.hidden_size as u32;
        let ne_u = dims.num_experts as u32;
        let tk_u = dims.top_k as u32;
        let inter_u = dims.moe_inter as u32;

        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            &moe.router_gate,
            &state.x,
            0,
            &state.dummy,
            &state.router_logits,
            t_count,
            1,
        );

        let route_p = MslMoeRouteParams {
            t_count: t_u,
            num_experts: ne_u,
            top_k: tk_u,
            h_dim: h_u,
            norm_topk_prob: u32::from(opts.norm_topk_prob),
            has_shared_gate: 1,
        };
        enc.set_pipeline(&kernels.unified.moe_route_and_shared_gate);
        enc.set_buffer(0, &state.router_logits, 0);
        enc.set_buffer(1, &state.x, 0);
        enc.set_buffer(2, &moe.shared_gate_w, 0);
        enc.set_buffer(3, &state.topk_ids, 0);
        enc.set_buffer(4, &state.topk_weights, 0);
        enc.set_buffer(5, &state.shared_scale, 0);
        enc.set_bytes(6, &route_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));

        encode_gated_pair(
            enc,
            &kernels.unified,
            &state.dummy,
            &moe.shared_gate_up,
            &state.x,
            &state.shared_h,
            t_count,
            2,
        );
        encode_linear(
            enc,
            &kernels.unified,
            &state.dummy,
            &moe.shared_down,
            &state.shared_h,
            0,
            &state.shared_y,
            &state.dummy,
            t_count,
            0,
        );

        let ffn_p = MslMoeFfnParams {
            t_count: t_u,
            top_k: tk_u,
            h_dim: h_u,
            inter_dim: inter_u,
            act_kind: 0,
            _pad0: 0,
        };
        let tk_total = t_count * dims.top_k;
        let up_grid = MtlSize::grid_2d(dims.moe_inter.div_ceil(8), tk_total);
        let dn_grid = MtlSize::grid_2d(dims.hidden_size.div_ceil(8), tk_total);

        match &moe.experts {
            MetalExperts::Bf16 { gate_up_w, down_w } => {
                enc.set_pipeline(&kernels.unified.moe_up_act_bf16);
                enc.set_buffer(0, &state.x, 0);
                enc.set_buffer(1, &state.topk_ids, 0);
                enc.set_buffer(2, gate_up_w, 0);
                enc.set_buffer(3, &state.moe_h, 0);
                enc.set_bytes(4, &ffn_p);
                enc.dispatch_threadgroups(up_grid, tg_1d(256));

                enc.set_pipeline(&kernels.unified.moe_down_combine_bf16);
                enc.set_buffer(0, &state.moe_h, 0);
                enc.set_buffer(1, &state.topk_ids, 0);
                enc.set_buffer(2, &state.topk_weights, 0);
                enc.set_buffer(3, down_w, 0);
                enc.set_buffer(4, &state.y_accum, 0);
                enc.set_bytes(5, &ffn_p);
                enc.dispatch_threadgroups(dn_grid, tg_1d(256));
            }
            MetalExperts::Fp8 {
                gate_up_w,
                gate_up_scales,
                down_w,
                down_scales,
            } => {
                enc.set_pipeline(&kernels.unified.moe_up_act_fp8);
                enc.set_buffer(0, &state.x, 0);
                enc.set_buffer(1, &state.topk_ids, 0);
                enc.set_buffer(2, gate_up_w, 0);
                enc.set_buffer(3, gate_up_scales, 0);
                enc.set_buffer(4, &state.moe_h, 0);
                enc.set_bytes(5, &ffn_p);
                enc.dispatch_threadgroups(up_grid, tg_1d(256));

                enc.set_pipeline(&kernels.unified.moe_down_combine_fp8);
                enc.set_buffer(0, &state.moe_h, 0);
                enc.set_buffer(1, &state.topk_ids, 0);
                enc.set_buffer(2, &state.topk_weights, 0);
                enc.set_buffer(3, down_w, 0);
                enc.set_buffer(4, down_scales, 0);
                enc.set_buffer(5, &state.y_accum, 0);
                enc.set_bytes(6, &ffn_p);
                enc.dispatch_threadgroups(dn_grid, tg_1d(256));
            }
            MetalExperts::Nvfp4 {
                gate_up_packed,
                gate_up_scales,
                gate_scale2,
                up_scale2,
                down_packed,
                down_scales,
                down_scale2,
            } => {
                enc.set_pipeline(&kernels.unified.moe_up_act_nvfp4);
                enc.set_buffer(0, &state.x, 0);
                enc.set_buffer(1, &state.topk_ids, 0);
                enc.set_buffer(2, gate_up_packed, 0);
                enc.set_buffer(3, gate_up_scales, 0);
                enc.set_buffer(4, gate_scale2, 0);
                enc.set_buffer(5, up_scale2, 0);
                enc.set_buffer(6, &state.moe_h, 0);
                enc.set_bytes(7, &ffn_p);
                enc.dispatch_threadgroups(up_grid, tg_1d(256));

                enc.set_pipeline(&kernels.unified.moe_down_combine_nvfp4);
                enc.set_buffer(0, &state.moe_h, 0);
                enc.set_buffer(1, &state.topk_ids, 0);
                enc.set_buffer(2, &state.topk_weights, 0);
                enc.set_buffer(3, down_packed, 0);
                enc.set_buffer(4, down_scales, 0);
                enc.set_buffer(5, down_scale2, 0);
                enc.set_buffer(6, &state.y_accum, 0);
                enc.set_bytes(7, &ffn_p);
                enc.dispatch_threadgroups(dn_grid, tg_1d(256));
            }
        }

        let fin_p = MslQwen4GrInjectParams {
            t_count: t_u,
            h_dim: h_u,
            s_streams: dims.hc_count as u32,
            top_k: tk_u,
        };
        enc.set_pipeline(&kernels.moe_shared_gr_finalize);
        enc.set_buffer(0, &state.r, 0);
        enc.set_buffer(1, &state.y_accum, 0);
        enc.set_buffer(2, &state.shared_y, 0);
        enc.set_buffer(3, &state.shared_scale, 0);
        enc.set_buffer(4, &state.gr_inj, 0);
        enc.set_bytes(5, &fin_p);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(dims.hidden_size.div_ceil(256), t_count),
            tg_1d(256),
        );
    }

    fn run_hidden_forward_chunk(
        &mut self,
        tokens: &[u32],
        mut prof: Option<&mut Qwen4Profile>,
    ) -> Result<usize, RuntimeError> {
        let t_count = tokens.len();
        if t_count == 0 || t_count > QWEN4_METAL_T_CHUNK {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid Qwen4 Metal chunk len {t_count}"
            )));
        }
        if self.seq_pos + t_count > self.opts.max_seq_len {
            return Err(RuntimeError::StateError(format!(
                "sequence length {} exceeds max_seq_len {}",
                self.seq_pos + t_count,
                self.opts.max_seq_len
            )));
        }

        let start_pos = self.seq_pos as u32;
        self.gather_ple_for_tokens(tokens, true)?;
        self.state.tok_dev.write_pod(0, tokens)?;

        let ple_scale = self
            .ple_store
            .as_ref()
            .map_or(1.0, |p| p.params().weight_scale);
        let emb_p = MslQwen4EmbedParams {
            t_count: t_count as u32,
            h_dim: self.dims.hidden_size as u32,
            s_streams: self.dims.hc_count as u32,
            vocab_size: self.dims.vocab_size as u32,
        };
        let emb_grid = MtlSize::grid_2d(self.dims.hidden_size.div_ceil(256), t_count);

        if let Some(ref mut p) = prof {
            let t0 = Instant::now();
            let mut cmd = self.ctx.command_buffer()?;
            {
                let mut enc = cmd.compute_encoder()?;
                enc.set_pipeline(&self.kernels.embed_gather_4stream);
                enc.set_buffer(0, &self.state.tok_dev, 0);
                enc.set_buffer(1, &self.weights.embed_tokens, 0);
                enc.set_buffer(2, &self.state.r, 0);
                enc.set_bytes(3, &emb_p);
                enc.dispatch_threadgroups(emb_grid, tg_1d(256));
                enc.end();
            }
            cmd.commit_and_wait()?;
            p.embed_ple_ms += t0.elapsed().as_secs_f64() * 1000.0;

            for l in 0..self.dims.num_layers {
                let lw = &self.weights.layers[l];
                if !self.opts.ple_post_mlp
                    && let Some(ref ple) = lw.ple
                {
                    let t_s = Instant::now();
                    let mut cmd = self.ctx.command_buffer()?;
                    {
                        let mut enc = cmd.compute_encoder()?;
                        Self::encode_ple_block(
                            &mut enc,
                            &self.kernels,
                            ple,
                            &self.state,
                            ple_scale,
                            t_count,
                            &self.dims,
                            true,
                        );
                        enc.end();
                    }
                    cmd.commit_and_wait()?;
                    p.embed_ple_ms += t_s.elapsed().as_secs_f64() * 1000.0;
                }

                let t_gr = Instant::now();
                let mut cmd = self.ctx.command_buffer()?;
                {
                    let mut enc = cmd.compute_encoder()?;
                    Self::encode_gr_mix(
                        &mut enc,
                        &self.kernels,
                        &lw.attn_hc,
                        &self.state,
                        &self.dims,
                        t_count,
                        true,
                        &self.state.x,
                    );
                    enc.end();
                }
                cmd.commit_and_wait()?;
                p.gr_mix_ms += t_gr.elapsed().as_secs_f64() * 1000.0;

                let t_br = Instant::now();
                let mut cmd = self.ctx.command_buffer()?;
                {
                    let mut enc = cmd.compute_encoder()?;
                    match &lw.attn {
                        MetalAttnBranchWeights::Gdn(gdn) => {
                            let g_idx = self.dims.gdn_index_of_layer[l].expect("gdn index");
                            Self::encode_gdn_branch(
                                &mut enc,
                                &self.kernels,
                                gdn,
                                &self.state,
                                g_idx,
                                &self.dims,
                                t_count,
                                true,
                            );
                        }
                        MetalAttnBranchWeights::Qsa(qsa) => {
                            let q_idx = self.dims.qsa_index_of_layer[l].expect("qsa index");
                            Self::encode_qsa_branch(
                                &mut enc,
                                &self.kernels,
                                qsa,
                                &self.weights,
                                &self.state,
                                q_idx,
                                &self.dims,
                                &self.opts,
                                t_count,
                                start_pos,
                            );
                        }
                    }
                    enc.end();
                }
                cmd.commit_and_wait()?;
                if self.dims.is_qsa[l] {
                    p.qsa_ms += t_br.elapsed().as_secs_f64() * 1000.0;
                } else {
                    p.gdn_ms += t_br.elapsed().as_secs_f64() * 1000.0;
                }

                let t_gr2 = Instant::now();
                let mut cmd = self.ctx.command_buffer()?;
                {
                    let mut enc = cmd.compute_encoder()?;
                    Self::encode_gr_mix(
                        &mut enc,
                        &self.kernels,
                        &lw.mlp_hc,
                        &self.state,
                        &self.dims,
                        t_count,
                        true,
                        &self.state.x,
                    );
                    enc.end();
                }
                cmd.commit_and_wait()?;
                p.gr_mix_ms += t_gr2.elapsed().as_secs_f64() * 1000.0;

                let t_moe = Instant::now();
                let mut cmd = self.ctx.command_buffer()?;
                {
                    let mut enc = cmd.compute_encoder()?;
                    Self::encode_moe_branch(
                        &mut enc,
                        &self.kernels,
                        &lw.moe,
                        &self.state,
                        &self.dims,
                        &self.opts,
                        t_count,
                    );
                    enc.end();
                }
                cmd.commit_and_wait()?;
                p.moe_ms += t_moe.elapsed().as_secs_f64() * 1000.0;

                if self.opts.ple_post_mlp
                    && let Some(ref ple) = lw.ple
                {
                    let t_s = Instant::now();
                    let mut cmd = self.ctx.command_buffer()?;
                    {
                        let mut enc = cmd.compute_encoder()?;
                        Self::encode_ple_block(
                            &mut enc,
                            &self.kernels,
                            ple,
                            &self.state,
                            ple_scale,
                            t_count,
                            &self.dims,
                            true,
                        );
                        enc.end();
                    }
                    cmd.commit_and_wait()?;
                    p.embed_ple_ms += t_s.elapsed().as_secs_f64() * 1000.0;
                }
            }

            let t_fin = Instant::now();
            let mut cmd = self.ctx.command_buffer()?;
            {
                let mut enc = cmd.compute_encoder()?;
                Self::encode_gr_mix(
                    &mut enc,
                    &self.kernels,
                    &self.weights.final_mixer,
                    &self.state,
                    &self.dims,
                    t_count,
                    false,
                    &self.state.final_h,
                );
                enc.end();
            }
            cmd.commit_and_wait()?;
            p.gr_mix_ms += t_fin.elapsed().as_secs_f64() * 1000.0;
        } else {
            let mut cmd = self.ctx.command_buffer()?;
            {
                let mut enc = cmd.compute_encoder()?;
                enc.set_pipeline(&self.kernels.embed_gather_4stream);
                enc.set_buffer(0, &self.state.tok_dev, 0);
                enc.set_buffer(1, &self.weights.embed_tokens, 0);
                enc.set_buffer(2, &self.state.r, 0);
                enc.set_bytes(3, &emb_p);
                enc.dispatch_threadgroups(emb_grid, tg_1d(256));

                for l in 0..self.dims.num_layers {
                    let lw = &self.weights.layers[l];
                    if !self.opts.ple_post_mlp
                        && let Some(ref ple) = lw.ple
                    {
                        Self::encode_ple_block(
                            &mut enc,
                            &self.kernels,
                            ple,
                            &self.state,
                            ple_scale,
                            t_count,
                            &self.dims,
                            true,
                        );
                    }

                    Self::encode_gr_mix(
                        &mut enc,
                        &self.kernels,
                        &lw.attn_hc,
                        &self.state,
                        &self.dims,
                        t_count,
                        true,
                        &self.state.x,
                    );

                    match &lw.attn {
                        MetalAttnBranchWeights::Gdn(gdn) => {
                            let g_idx = self.dims.gdn_index_of_layer[l].expect("gdn index");
                            Self::encode_gdn_branch(
                                &mut enc,
                                &self.kernels,
                                gdn,
                                &self.state,
                                g_idx,
                                &self.dims,
                                t_count,
                                true,
                            );
                        }
                        MetalAttnBranchWeights::Qsa(qsa) => {
                            let q_idx = self.dims.qsa_index_of_layer[l].expect("qsa index");
                            Self::encode_qsa_branch(
                                &mut enc,
                                &self.kernels,
                                qsa,
                                &self.weights,
                                &self.state,
                                q_idx,
                                &self.dims,
                                &self.opts,
                                t_count,
                                start_pos,
                            );
                        }
                    }

                    Self::encode_gr_mix(
                        &mut enc,
                        &self.kernels,
                        &lw.mlp_hc,
                        &self.state,
                        &self.dims,
                        t_count,
                        true,
                        &self.state.x,
                    );

                    Self::encode_moe_branch(
                        &mut enc,
                        &self.kernels,
                        &lw.moe,
                        &self.state,
                        &self.dims,
                        &self.opts,
                        t_count,
                    );

                    if self.opts.ple_post_mlp
                        && let Some(ref ple) = lw.ple
                    {
                        Self::encode_ple_block(
                            &mut enc,
                            &self.kernels,
                            ple,
                            &self.state,
                            ple_scale,
                            t_count,
                            &self.dims,
                            true,
                        );
                    }
                }

                Self::encode_gr_mix(
                    &mut enc,
                    &self.kernels,
                    &self.weights.final_mixer,
                    &self.state,
                    &self.dims,
                    t_count,
                    false,
                    &self.state.final_h,
                );
                enc.end();
            }
            cmd.commit_and_wait()?;
        }

        self.seq_pos += t_count;
        self.last_row = t_count.saturating_sub(1);
        Ok(self.last_row)
    }

    fn run_prefill_chunks(
        &mut self,
        tokens: &[u32],
        mut prof: Option<&mut Qwen4Profile>,
    ) -> Result<usize, RuntimeError> {
        if tokens.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "prefill requires at least one token".into(),
            ));
        }
        self.reset()?;
        let mut last_row = 0usize;
        for chunk in tokens.chunks(QWEN4_METAL_T_CHUNK) {
            last_row = self.run_hidden_forward_chunk(chunk, prof.as_deref_mut())?;
        }
        Ok(last_row)
    }

    fn compute_logits_rows(
        &mut self,
        t_count: usize,
        start_row: usize,
        prof: Option<&mut Qwen4Profile>,
    ) -> Result<Vec<f32>, RuntimeError> {
        let hidden = self.dims.hidden_size;
        let vocab = self.dims.vocab_size;
        let h_off = start_row * hidden * 2;
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);

        let t0 = Instant::now();
        let mut cmd = self.ctx.command_buffer()?;
        {
            let mut enc = cmd.compute_encoder()?;
            encode_lm_head_logits(
                &mut enc,
                &self.kernels.unified,
                &self.weights.lm_head,
                &self.state.final_h,
                h_off,
                &self.state.lm_logits_dev,
                t_count,
                vocab,
                hidden,
                softcap,
            );
            enc.end();
        }
        cmd.commit_and_wait()?;
        if let Some(p) = prof {
            p.lm_head_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        let mut logits = vec![0.0f32; t_count * vocab];
        self.state.lm_logits_dev.read_pod(0, &mut logits)?;
        Ok(logits)
    }

    fn compute_topk_rows(
        &mut self,
        t_count: usize,
        start_row: usize,
        k_top: usize,
        prof: Option<&mut Qwen4Profile>,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        let hidden = self.dims.hidden_size;
        let vocab = self.dims.vocab_size;
        let k_top = k_top.clamp(1, METAL_TOPK_CANDIDATES).min(vocab);
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
        let h_off = start_row * hidden * 2;
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);

        let t0 = Instant::now();
        let mut cmd = self.ctx.command_buffer()?;
        {
            let mut enc = cmd.compute_encoder()?;
            encode_lm_head_topk(
                &mut enc,
                &self.kernels.unified,
                &self.weights.lm_head,
                &self.state.final_h,
                h_off,
                &self.state.lm_topk_part_scores,
                &self.state.lm_topk_part_ids,
                &self.state.lm_topk_out_scores,
                &self.state.lm_topk_out_ids,
                t_count,
                vocab,
                hidden,
                n_parts,
                k_top,
                softcap,
            );
            enc.end();
        }
        cmd.commit_and_wait()?;
        if let Some(p) = prof {
            p.lm_head_ms += t0.elapsed().as_secs_f64() * 1000.0;
        }

        let mut scores = vec![0.0f32; t_count * k_top];
        let mut ids = vec![0u32; t_count * k_top];
        self.state.lm_topk_out_scores.read_pod(0, &mut scores)?;
        self.state.lm_topk_out_ids.read_pod(0, &mut ids)?;
        Ok((scores, ids))
    }

    pub fn prefill(&mut self, prompt_ids: &[u32]) -> Result<u32, RuntimeError> {
        let last_row = self.run_prefill_chunks(prompt_ids, None)?;
        let (_scores, ids) = self.compute_topk_rows(1, last_row, 1, None)?;
        Ok(ids[0])
    }

    pub fn prefill_with_logits(&mut self, prompt_ids: &[u32]) -> Result<(u32, Vec<f32>), RuntimeError> {
        let last_row = self.run_prefill_chunks(prompt_ids, None)?;
        let logits = self.compute_logits_rows(1, last_row, None)?;
        let next_tok = argmax_f32(&logits);
        Ok((next_tok, logits))
    }

    pub fn decode_step_greedy(&mut self, token: u32) -> Result<u32, RuntimeError> {
        let last_row = self.run_hidden_forward_chunk(&[token], None)?;
        let (_scores, ids) = self.compute_topk_rows(1, last_row, 1, None)?;
        Ok(ids[0])
    }

    pub fn decode_step_with_logits(&mut self, token: u32) -> Result<(u32, Vec<f32>), RuntimeError> {
        let last_row = self.run_hidden_forward_chunk(&[token], None)?;
        let logits = self.compute_logits_rows(1, last_row, None)?;
        let next_tok = argmax_f32(&logits);
        Ok((next_tok, logits))
    }

    pub fn decode_step_into(
        &mut self,
        token: u32,
        out_logits: &mut [f32],
    ) -> Result<u32, RuntimeError> {
        let vocab = self.dims.vocab_size;
        if out_logits.len() < vocab {
            return Err(RuntimeError::InvalidArgument(format!(
                "out_logits len {} < vocab_size {vocab}",
                out_logits.len()
            )));
        }
        let (next_tok, logits) = self.decode_step_with_logits(token)?;
        out_logits[..vocab].copy_from_slice(&logits);
        Ok(next_tok)
    }

    pub fn verify_tokens_with_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let vocab = self.dims.vocab_size;
        let mut out = Vec::with_capacity(tokens.len());
        for chunk in tokens.chunks(QWEN4_METAL_T_CHUNK) {
            self.run_hidden_forward_chunk(chunk, None)?;
            let logits = self.compute_logits_rows(chunk.len(), 0, None)?;
            for t in 0..chunk.len() {
                out.push(logits[t * vocab..(t + 1) * vocab].to_vec());
            }
        }
        Ok(out)
    }

    pub fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(tokens.len());
        for chunk in tokens.chunks(QWEN4_METAL_T_CHUNK) {
            self.run_hidden_forward_chunk(chunk, None)?;
            let (_scores, ids) = self.compute_topk_rows(chunk.len(), 0, 1, None)?;
            out.extend_from_slice(&ids);
        }
        Ok(out)
    }

    pub fn generate_greedy_mode(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        use_full_logits: bool,
    ) -> Result<(Vec<u32>, Qwen4RunStats), RuntimeError> {
        let t0 = Instant::now();
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut prof = self.opts.profile.then(Qwen4Profile::default);
        let mut ttft_ms: Option<f64> = None;
        let mut decode_start: Option<Instant> = None;

        if max_new_tokens > 0 {
            let mut last_row = self.run_prefill_chunks(prompt_ids, prof.as_mut())?;
            for step in 0..max_new_tokens {
                if step > 0 {
                    if self.seq_pos + 1 > self.opts.max_seq_len {
                        break;
                    }
                    let prev = *generated.last().expect("step > 0 implies generated");
                    last_row = self.run_hidden_forward_chunk(&[prev], prof.as_mut())?;
                }
                let tok = if use_full_logits {
                    let logits = self.compute_logits_rows(1, last_row, prof.as_mut())?;
                    argmax_f32(&logits)
                } else {
                    let (_scores, ids) = self.compute_topk_rows(1, last_row, 1, prof.as_mut())?;
                    ids[0]
                };
                if let Some(ref mut p) = prof {
                    p.steps += 1;
                }
                if ttft_ms.is_none() {
                    ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    decode_start = Some(Instant::now());
                }
                generated.push(tok);
                if stop_on_eos && self.config.eos_token_ids.contains(&tok) {
                    break;
                }
            }
        }

        let ttft_ms = ttft_ms.unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0);
        let decode_ms = decode_start
            .map(|start| start.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let stats = self.build_run_stats(prompt_ids.len(), generated.len(), ttft_ms, decode_ms, prof);
        Ok((generated, stats))
    }

    pub fn generate_greedy(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
    ) -> Result<(Vec<u32>, Qwen4RunStats), RuntimeError> {
        self.generate_greedy_mode(prompt_ids, max_new_tokens, stop_on_eos, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream<F>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        sampling: &SamplingParams,
        automaton: Option<&mut JsonSchemaAutomaton>,
        cancel: Option<&AtomicBool>,
        on_token: F,
    ) -> Result<(Vec<u32>, Qwen4RunStats), RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        let (toks, stats, _) = self.generate_stream_with_guard(
            prompt_ids,
            max_new_tokens,
            stop_on_eos,
            sampling,
            automaton,
            false,
            None,
            None,
            cancel,
            on_token,
        )?;
        Ok((toks, stats))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_with_guard<F>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        sampling: &SamplingParams,
        mut automaton: Option<&mut JsonSchemaAutomaton>,
        defer_schema_until_answer: bool,
        mut guard: Option<&mut LoopGuard>,
        guard_tokenizer: Option<&Tokenizer>,
        cancel: Option<&AtomicBool>,
        mut on_token: F,
    ) -> Result<(Vec<u32>, Qwen4RunStats, bool), RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        let t0 = Instant::now();
        let vocab = self.dims.vocab_size;
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut prof = self.opts.profile.then(Qwen4Profile::default);
        let mut bitmask = automaton.as_ref().map(|_| TokenBitmask::new(vocab));
        let mut rng = SplitMix64(sampling.seed);
        let track_history = sampling.has_token_penalties() || sampling.has_dry() || guard.is_some();
        let mut history = if track_history {
            let mut v = Vec::with_capacity(prompt_ids.len() + max_new_tokens);
            v.extend_from_slice(prompt_ids);
            v
        } else {
            Vec::new()
        };
        let mut utf8_tail = [0u8; 8];
        let mut utf8_len = 0usize;
        let mut piece_scratch = [0u8; 64];
        let mut repetition_stopped = false;
        let mut ttft_ms: Option<f64> = None;
        let mut decode_start: Option<Instant> = None;

        if max_new_tokens > 0 {
            let mut last_row = self.run_prefill_chunks(prompt_ids, prof.as_mut())?;

            for step in 0..max_new_tokens {
                if let Some(c) = cancel
                    && c.load(Ordering::Relaxed)
                {
                    break;
                }
                if step > 0 {
                    if self.seq_pos + 1 > self.opts.max_seq_len {
                        break;
                    }
                    let prev_tok = *generated
                        .last()
                        .ok_or_else(|| RuntimeError::StateError("missing previous token".into()))?;
                    last_row = self.run_hidden_forward_chunk(&[prev_tok], prof.as_mut())?;
                }

                let guard_action = guard.as_deref().map(LoopGuard::next_action);
                if guard_action == Some(GuardAction::StopRepetition) {
                    repetition_stopped = true;
                    break;
                }

                let schema_active = automaton.is_some()
                    && (!defer_schema_until_answer
                        || !guard.as_deref().is_some_and(LoopGuard::in_thinking));

                let picked = if schema_active
                    && let Some(aut) = automaton.as_deref_mut()
                    && let Some(bm_ref) = bitmask.as_mut()
                {
                    match aut
                        .compute_mask_into(bm_ref)
                        .map_err(|e| RuntimeError::StateError(e.to_string()))?
                    {
                        MaskResult::ForcedTokens(forced) => {
                            let tok = *forced.first().ok_or_else(|| {
                                RuntimeError::StateError("forced schema mask empty".into())
                            })?;
                            let accepted = aut
                                .try_accept_token(tok)
                                .map_err(|e| RuntimeError::StateError(e.to_string()))?;
                            if !accepted {
                                return Err(RuntimeError::StateError(format!(
                                    "automaton rejected forced token {tok}"
                                )));
                            }
                            Some((tok, true))
                        }
                        MaskResult::AllAllowed => {
                            let logits = self.compute_logits_rows(1, last_row, prof.as_mut())?;
                            let logit_bias = match guard_action {
                                Some(GuardAction::BiasToken { token, bias }) => Some((token, bias)),
                                _ => None,
                            };
                            let tok = sample_logits_with_bias(
                                &logits,
                                None,
                                None,
                                &history,
                                sampling,
                                logit_bias,
                                &mut rng,
                            );
                            if let Some(t) = tok {
                                let accepted = aut
                                    .try_accept_token(t)
                                    .map_err(|e| RuntimeError::StateError(e.to_string()))?;
                                if !accepted {
                                    return Err(RuntimeError::StateError(format!(
                                        "automaton rejected token {t}"
                                    )));
                                }
                            }
                            tok.map(|t| (t, false))
                        }
                        MaskResult::Bitmask(_) => {
                            let logits = self.compute_logits_rows(1, last_row, prof.as_mut())?;
                            let logit_bias = match guard_action {
                                Some(GuardAction::BiasToken { token, bias }) => Some((token, bias)),
                                _ => None,
                            };
                            let tok = sample_logits_with_bias(
                                &logits,
                                Some(bm_ref),
                                None,
                                &history,
                                sampling,
                                logit_bias,
                                &mut rng,
                            );
                            if let Some(t) = tok {
                                let accepted = aut
                                    .try_accept_token(t)
                                    .map_err(|e| RuntimeError::StateError(e.to_string()))?;
                                if !accepted {
                                    return Err(RuntimeError::StateError(format!(
                                        "automaton rejected masked token {t}"
                                    )));
                                }
                            }
                            tok.map(|t| (t, false))
                        }
                        MaskResult::Terminated => None,
                    }
                } else {
                    match guard_action {
                        Some(GuardAction::ForceToken(tok)) => Some((tok, false)),
                        _ => {
                            let logit_bias = match guard_action {
                                Some(GuardAction::BiasToken { token, bias }) => Some((token, bias)),
                                _ => None,
                            };
                            let needs_full = sampling.needs_full_logits(&history, logit_bias);
                            let is_greedy = !sampling.temperature.is_finite()
                                || sampling.temperature <= 0.0
                                || sampling.top_k == 1;
                            if is_greedy && !needs_full {
                                let (_scores, ids) =
                                    self.compute_topk_rows(1, last_row, 1, prof.as_mut())?;
                                Some((ids[0], false))
                            } else if is_greedy {
                                let (_scores, ids) =
                                    self.compute_topk_rows(1, last_row, 1, prof.as_mut())?;
                                if sampling.greedy_argmax_unaffected(ids[0], &history, logit_bias) {
                                    Some((ids[0], false))
                                } else {
                                    let logits =
                                        self.compute_logits_rows(1, last_row, prof.as_mut())?;
                                    sample_logits_with_bias(
                                        &logits,
                                        None,
                                        None,
                                        &history,
                                        sampling,
                                        logit_bias,
                                        &mut rng,
                                    )
                                    .map(|t| (t, false))
                                }
                            } else if !needs_full
                                && sampling.top_k > 1
                                && sampling.top_k <= METAL_TOPK_CANDIDATES
                            {
                                let (scores, ids) = self.compute_topk_rows(
                                    1,
                                    last_row,
                                    sampling.top_k,
                                    prof.as_mut(),
                                )?;
                                let tok = sample_topk_candidates(&scores, &ids, sampling, &mut rng);
                                Some((tok, false))
                            } else if sampling.top_k > 1 && sampling.top_k <= METAL_TOPK_CANDIDATES {
                                let (scores, ids) = self.compute_topk_rows(
                                    1,
                                    last_row,
                                    sampling.top_k,
                                    prof.as_mut(),
                                )?;
                                match sample_topk_candidates_with_adjustments(
                                    &scores,
                                    &ids,
                                    vocab,
                                    &history,
                                    sampling,
                                    logit_bias,
                                    &mut rng,
                                ) {
                                    TopKAdjustedOutcome::Picked(t) => Some((t, false)),
                                    TopKAdjustedOutcome::NeedFullLogits => {
                                        let logits =
                                            self.compute_logits_rows(1, last_row, prof.as_mut())?;
                                        sample_logits_with_bias(
                                            &logits,
                                            None,
                                            None,
                                            &history,
                                            sampling,
                                            logit_bias,
                                            &mut rng,
                                        )
                                        .map(|t| (t, false))
                                    }
                                }
                            } else {
                                let logits =
                                    self.compute_logits_rows(1, last_row, prof.as_mut())?;
                                sample_logits_with_bias(
                                    &logits,
                                    None,
                                    None,
                                    &history,
                                    sampling,
                                    logit_bias,
                                    &mut rng,
                                )
                                .map(|t| (t, false))
                            }
                        }
                    }
                };

                if let Some(ref mut p) = prof {
                    p.steps += 1;
                }
                if ttft_ms.is_none() {
                    ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                    decode_start = Some(Instant::now());
                }

                let Some((tok, is_forced_schema)) = picked else {
                    if guard_action == Some(GuardAction::StopRepetition) {
                        repetition_stopped = true;
                    }
                    break;
                };

                let is_eos_stop = stop_on_eos
                    && (self.config.eos_token_ids.contains(&tok)
                        || self.tokenizer.eos_id() == Some(tok)
                        || guard_tokenizer.is_some_and(|t| t.eos_id() == Some(tok)));
                generated.push(tok);
                if track_history {
                    history.push(tok);
                }
                let cont = on_token(tok);
                if !cont || is_eos_stop {
                    break;
                }

                if let Some(g) = guard.as_deref_mut() {
                    let tok_ref = guard_tokenizer.unwrap_or(&self.tokenizer);
                    let piece = decode_guard_piece(
                        tok,
                        Some(tok_ref),
                        &mut utf8_tail,
                        &mut utf8_len,
                        &mut piece_scratch,
                    );
                    if g.observe_token(tok, piece, is_forced_schema) == GuardAction::StopRepetition {
                        repetition_stopped = true;
                        break;
                    }
                }
                if schema_active
                    && let Some(aut_ref) = automaton.as_deref()
                    && aut_ref.is_accepting()
                    && matches!(
                        aut_ref
                            .accepted_bytes()
                            .iter()
                            .rev()
                            .find(|b| !b.is_ascii_whitespace()),
                        Some(b'}' | b']')
                    )
                {
                    break;
                }
            }
        }

        let ttft_ms = ttft_ms.unwrap_or_else(|| t0.elapsed().as_secs_f64() * 1000.0);
        let decode_ms = decode_start
            .map(|start| start.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let stats = self.build_run_stats(prompt_ids.len(), generated.len(), ttft_ms, decode_ms, prof);
        Ok((generated, stats, repetition_stopped))
    }

    fn build_run_stats(
        &self,
        prompt_tokens: usize,
        generated_tokens: usize,
        ttft_ms: f64,
        decode_ms: f64,
        profile: Option<Qwen4Profile>,
    ) -> Qwen4RunStats {
        let gen_decode_cnt = generated_tokens.saturating_sub(1);
        let decode_tps = if gen_decode_cnt > 0 && decode_ms > 0.0 {
            (gen_decode_cnt as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let active_bytes = self.active_bytes_per_token();
        let effective_bw = if decode_tps > 0.0 {
            (active_bytes as f64) * decode_tps / 1e9
        } else {
            0.0
        };
        let vram_used = self.vram_used_bytes();
        let vram_total = self.vram_total_bytes();
        Qwen4RunStats {
            prompt_tokens,
            generated_tokens,
            ttft_ms,
            decode_ms,
            decode_tps,
            active_bytes_per_token: active_bytes,
            effective_bw_gb_s: effective_bw,
            vram_used_bytes: vram_used,
            vram_total_bytes: vram_total,
            device_name: self.ctx.info.name.clone(),
            sm_count: 0,
            measured_d2d_gb_s: 0.0,
            theoretical_bw_gb_s: 0.0,
            mean_accept_len: 1.0,
            decode_rounds: generated_tokens,
            true_round_ms: if generated_tokens > 0 {
                decode_ms / (generated_tokens as f64)
            } else {
                0.0
            },
            profile,
        }
    }
}

fn argmax_f32(vals: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v.is_finite() && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendPreference;
    use crate::engine::LoadedModel;
    use crate::metal::quantize_bf16_to_nvfp4_host;
    use athanor_ir::vram::{HardwareProbe, SyntheticHardwareProbe};
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDirGuard(PathBuf);

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0); // ignore: best-effort test cleanup
        }
    }

    struct StTensor<'a> {
        dtype: &'a str,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    struct StBuilder<'a> {
        tensors: BTreeMap<String, StTensor<'a>>,
        seed: u64,
    }

    impl<'a> StBuilder<'a> {
        fn new(seed: u64) -> Self {
            Self {
                tensors: BTreeMap::new(),
                seed,
            }
        }

        fn push_bf16(&mut self, name: String, shape: Vec<usize>, scale: f32) -> Vec<u16> {
            self.seed += 1;
            let n: usize = shape.iter().product();
            let (u16s, bytes) = bf16_bytes(n, self.seed, scale);
            self.tensors.insert(
                name,
                StTensor {
                    dtype: "BF16",
                    shape,
                    bytes,
                },
            );
            u16s
        }

        fn push_f32_const(&mut self, name: String, shape: Vec<usize>, val: f32) {
            let n: usize = shape.iter().product();
            self.tensors.insert(
                name,
                StTensor {
                    dtype: "F32",
                    shape,
                    bytes: f32_bytes(vec![val; n]),
                },
            );
        }

        fn push_gr(&mut self, prefix: &str, with_inj: bool, hc: usize, h: usize, lr: usize) {
            let sh = hc * h;
            self.push_f32_const(format!("{prefix}.hc_norm.weight"), vec![sh], 0.5);
            self.push_bf16(
                format!("{prefix}.input_mix_weight_down.weight"),
                vec![lr, sh],
                0.12,
            );
            self.push_bf16(
                format!("{prefix}.input_mix_weight_up.weight"),
                vec![sh, lr],
                0.12,
            );
            if with_inj {
                self.push_bf16(
                    format!("{prefix}.block_inject_weight.weight"),
                    vec![hc, sh],
                    0.12,
                );
            }
        }

        fn push_raw(&mut self, name: String, dtype: &'a str, shape: Vec<usize>, bytes: Vec<u8>) {
            self.tensors.insert(name, StTensor { dtype, shape, bytes });
        }
    }

    fn bf16_bytes(count: usize, seed: u64, scale: f32) -> (Vec<u16>, Vec<u8>) {
        let mut s = seed.wrapping_add(1);
        let mut u16s = Vec::with_capacity(count);
        let mut out = Vec::with_capacity(count * 2);
        for _ in 0..count {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((s >> 40) as u32) & 0xffff;
            let u = ((bits as f32) / 65535.0 - 0.5) * 2.0 * scale;
            let b = ((u.to_bits() + 0x7fff + ((u.to_bits() >> 16) & 1)) >> 16) as u16;
            u16s.push(b);
            out.extend_from_slice(&b.to_le_bytes());
        }
        (u16s, out)
    }

    fn f32_bytes(vals: Vec<f32>) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn write_safetensors(path: &Path, tensors: BTreeMap<String, StTensor<'_>>) {
        let mut offset = 0usize;
        let mut header_parts = Vec::with_capacity(tensors.len());
        let mut total_data = 0usize;
        for (name, t) in &tensors {
            let start = offset;
            let end = start + t.bytes.len();
            offset = end;
            total_data += t.bytes.len();
            header_parts.push(format!(
                "{}: {{\"dtype\": \"{}\", \"shape\": {:?}, \"data_offsets\": [{}, {}]}}",
                serde_json::to_string(name).unwrap(),
                t.dtype,
                t.shape,
                start,
                end
            ));
        }
        let mut header = format!("{{{}}}", header_parts.join(", "));
        while !header.len().is_multiple_of(8) {
            header.push(' ');
        }
        let header_len = header.len() as u64;
        let mut file_bytes = Vec::with_capacity(8 + header.len() + total_data);
        file_bytes.extend_from_slice(&header_len.to_le_bytes());
        file_bytes.extend_from_slice(header.as_bytes());
        for (_, t) in tensors {
            file_bytes.extend_from_slice(&t.bytes);
        }
        std::fs::write(path, file_bytes).unwrap();
    }

    fn build_mini_qwen4_dir(tag: &str) -> TempDirGuard {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "athanor_metal_qwen4_{tag}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir); // ignore: clean pre-existing path if any
        std::fs::create_dir_all(&dir).unwrap();

        let h = 128usize;
        let hc = 4usize;
        let lr = 32usize;
        let n_q = 4usize;
        let n_kv = 2usize;
        let hd = 64usize;
        let n_idx_q = 2usize;
        let n_idx_kv = 1usize;
        let idx_hd = 64usize;
        let gdn_qk = 2usize;
        let gdn_v = 4usize;
        let gdn_hd = 64usize;
        let gdn_d_tot = (2 * gdn_qk + gdn_v) * gdn_hd;
        let n_exp = 8usize;
        let moe_inter = 64usize;
        let shared_inter = 64usize;
        let vocab = 256usize;

        let cfg = format!(
            r#"{{
  "architectures": ["Qwen4MoeForConditionalGeneration"],
  "model_type": "qwen4_moe",
  "text_config": {{
    "model_type": "qwen4_moe_text",
    "vocab_size": {vocab},
    "hidden_size": {h},
    "num_hidden_layers": 2,
    "num_attention_heads": {n_q},
    "num_key_value_heads": {n_kv},
    "head_dim": {hd},
    "partial_rotary_factor": 0.5,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 4096,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "layer_types": ["linear_attention", "full_attention"],
    "hc_count": {hc},
    "hc_lowrank": {lr},
    "indexer_n_heads": {n_idx_q},
    "indexer_kv_heads": {n_idx_kv},
    "indexer_head_dim": {idx_hd},
    "indexer_compress_ratio": 4,
    "indexer_budget": 16,
    "linear_num_key_heads": {gdn_qk},
    "linear_num_value_heads": {gdn_v},
    "linear_key_head_dim": {gdn_hd},
    "linear_value_head_dim": {gdn_hd},
    "linear_conv_kernel_dim": 4,
    "num_experts": {n_exp},
    "num_experts_per_tok": 2,
    "moe_intermediate_size": {moe_inter},
    "shared_expert_intermediate_size": {shared_inter},
    "rope_parameters": {{"rope_theta": 1000000.0, "partial_rotary_factor": 0.5, "rope_type": "default"}}
  }},
  "tie_word_embeddings": false
}}"#
        );
        std::fs::write(dir.join("config.json"), cfg).unwrap();

        let mut vocab_map = serde_json::Map::new();
        vocab_map.insert("<unk>".into(), serde_json::json!(0));
        vocab_map.insert("<bos>".into(), serde_json::json!(1));
        vocab_map.insert("<eos>".into(), serde_json::json!(2));
        for tid in 3..vocab {
            let key = if tid < 29 {
                char::from(b'a' + (tid - 3) as u8).to_string()
            } else {
                format!("w_{tid}")
            };
            vocab_map.insert(key, serde_json::json!(tid));
        }
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": {
                "type": "BPE",
                "vocab": vocab_map,
                "merges": []
            },
            "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true},
                {"id": 1, "content": "<bos>", "special": true},
                {"id": 2, "content": "<eos>", "special": true}
            ]
        });
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_string_pretty(&tok_json).unwrap(),
        )
        .unwrap();

        let mut st = StBuilder::new(100);
        st.push_bf16("model.language_model.embed_tokens.weight".into(), vec![vocab, h], 0.2);
        st.push_bf16("lm_head.weight".into(), vec![vocab, h], 0.15);
        st.push_gr("model.language_model.hyper_connection_mixer", false, hc, h, lr);

        for l in 0..2 {
            let lp = format!("model.language_model.layers.{l}");
            st.push_gr(&format!("{lp}.attn_hyper_connection"), true, hc, h, lr);
            st.push_gr(&format!("{lp}.mlp_hyper_connection"), true, hc, h, lr);

            if l == 0 {
                let la = format!("{lp}.linear_attn");
                st.push_bf16(format!("{la}.in_proj_qkv.weight"), vec![gdn_d_tot, h], 0.1);
                st.push_bf16(format!("{la}.in_proj_z.weight"), vec![gdn_v * gdn_hd, h], 0.1);
                st.push_bf16(format!("{la}.in_proj_a.weight"), vec![gdn_v, h], 0.1);
                st.push_bf16(format!("{la}.in_proj_b.weight"), vec![gdn_v, h], 0.1);
                st.push_f32_const(format!("{la}.conv1d.weight"), vec![gdn_d_tot, 1, 4], 0.1);
                st.push_f32_const(format!("{la}.dt_bias"), vec![gdn_v], 0.05);
                st.push_f32_const(format!("{la}.A_log"), vec![gdn_v], -1.0);
                st.push_f32_const(format!("{la}.norm.weight"), vec![gdn_hd], 1.0);
                st.push_bf16(format!("{la}.out_proj.weight"), vec![h, gdn_v * gdn_hd], 0.1);
            } else {
                let sa = format!("{lp}.self_attn");
                st.push_bf16(format!("{sa}.q_proj.weight"), vec![n_q * hd * 2, h], 0.1);
                st.push_bf16(format!("{sa}.k_proj.weight"), vec![n_kv * hd, h], 0.1);
                st.push_bf16(format!("{sa}.v_proj.weight"), vec![n_kv * hd, h], 0.1);
                st.push_bf16(format!("{sa}.o_proj.weight"), vec![h, n_q * hd], 0.1);
                st.push_f32_const(format!("{sa}.q_norm.weight"), vec![hd], 0.0);
                st.push_f32_const(format!("{sa}.k_norm.weight"), vec![hd], 0.0);
                st.push_bf16(
                    format!("{sa}.indexer.index_qk_proj.weight"),
                    vec![(n_idx_q + n_idx_kv) * idx_hd, h],
                    0.1,
                );
                st.push_f32_const(format!("{sa}.indexer.q_layernorm.weight"), vec![idx_hd], 0.0);
                st.push_f32_const(format!("{sa}.indexer.k_layernorm.weight"), vec![idx_hd], 0.0);
            }

            st.push_bf16(format!("{lp}.mlp.gate.weight"), vec![n_exp, h], 0.15);
            st.push_bf16(format!("{lp}.mlp.shared_expert_gate.weight"), vec![1, h], 0.15);
            st.push_bf16(
                format!("{lp}.mlp.shared_expert.gate_proj.weight"),
                vec![shared_inter, h],
                0.1,
            );
            st.push_bf16(
                format!("{lp}.mlp.shared_expert.up_proj.weight"),
                vec![shared_inter, h],
                0.1,
            );
            st.push_bf16(
                format!("{lp}.mlp.shared_expert.down_proj.weight"),
                vec![h, shared_inter],
                0.1,
            );

            for e in 0..n_exp {
                let ep = format!("{lp}.mlp.experts.{e}");
                for (proj, rows, cols, s_off) in [
                    ("gate_proj", moe_inter, h, 1u64),
                    ("up_proj", moe_inter, h, 2u64),
                    ("down_proj", h, moe_inter, 3u64),
                ] {
                    let (raw, _) = bf16_bytes(rows * cols, 500 + e as u64 * 10 + s_off, 0.12);
                    let (packed, scales, scale2) =
                        quantize_bf16_to_nvfp4_host(&raw, rows, cols, false);
                    st.push_raw(
                        format!("{ep}.{proj}.weight"),
                        "U8",
                        vec![rows, cols / 2],
                        packed,
                    );
                    st.push_raw(
                        format!("{ep}.{proj}.weight_scale"),
                        "U8",
                        vec![rows, cols / 16],
                        scales,
                    );
                    st.push_raw(
                        format!("{ep}.{proj}.weight_scale_2"),
                        "F32",
                        vec![1],
                        scale2.to_le_bytes().to_vec(),
                    );
                }
            }
        }

        write_safetensors(&dir.join("model.safetensors"), st.tensors);
        TempDirGuard(dir)
    }

    #[test]
    fn qwen4_metal_engine_end_to_end_nvfp4_sparse_qsa_and_parity() {
        if athanor_quant::probe_metal_device(0).is_none() {
            return;
        }
        let model_dir = build_mini_qwen4_dir("e2e");
        let hw = SyntheticHardwareProbe::with_single_card(16, 32, (0, 0))
            .probe()
            .unwrap();

        let loaded = LoadedModel::open_path_with_backend(&model_dir.0, &hw, BackendPreference::Metal)
            .expect("LoadedModel should route mini qwen4_moe to Qwen4Metal");
        assert!(loaded.is_qwen4());
        assert!(loaded.is_metal());
        drop(loaded);

        let opts = Qwen4Options {
            device_ordinal: 0,
            max_seq_len: 256,
            dense_quant: DenseQuantMode::Nvfp4,
            draft_quant: DenseQuantMode::Bf16,
            gr_quant: DenseQuantMode::Fp8,
            lm_head_quant: DenseQuantMode::Bf16,
            kv_cache: KvCacheMode::Bf16,
            profile: true,
            ..Qwen4Options::default()
        };
        let mut engine = Qwen4MetalEngine::open(&model_dir.0, opts).expect("Qwen4MetalEngine::open");
        assert!(engine.vram_used_bytes() > 0);

        // 24 tokens exceeds indexer_budget=16 (4 blocks vs 6 closed blocks -> exercises sparse QSA).
        let prompt_ids: Vec<u32> = (0..24).map(|i| 3 + ((i * 7) % 26) as u32).collect();
        let (toks_full, stats_full) = engine
            .generate_greedy_mode(&prompt_ids, 12, false, true)
            .expect("FullLogits-KvBf16");
        assert_eq!(toks_full.len(), 12);
        assert!(stats_full.profile.is_some());
        assert!(stats_full.decode_tps > 0.0);

        let (toks_topk, _) = engine
            .generate_greedy_mode(&prompt_ids, 12, false, false)
            .expect("FastTopK-KvBf16");
        assert_eq!(
            toks_topk, toks_full,
            "FastTopK must match FullLogits greedy output on Qwen4MetalEngine"
        );

        let mut streamed = Vec::new();
        let (toks_stream, _) = engine
            .generate_stream(
                &prompt_ids,
                12,
                false,
                &SamplingParams::default(),
                None,
                None,
                |t| {
                    streamed.push(t);
                    true
                },
            )
            .expect("generate_stream greedy");
        assert_eq!(streamed, toks_full);
        assert_eq!(toks_stream, toks_full);

        engine
            .reconfigure_kv_cache(KvCacheMode::Int8)
            .expect("reconfigure_kv_cache Int8");
        let (toks_i8_a, stats_i8) = engine
            .generate_greedy_mode(&prompt_ids, 12, false, false)
            .expect("FastTopK-KvInt8 pass A");
        let (toks_i8_b, _) = engine
            .generate_greedy_mode(&prompt_ids, 12, false, false)
            .expect("FastTopK-KvInt8 pass B");
        assert_eq!(
            toks_i8_a, toks_i8_b,
            "FastTopK-KvInt8 must be deterministically repeatable"
        );
        assert!(stats_i8.profile.is_some());
        assert!(stats_i8.vram_used_bytes > 0);
    }
}
