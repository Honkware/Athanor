use crate::engine::RuntimeError;
use crate::loop_guard::{GuardAction, LoopGuard};
use crate::metal::{
    MetalExperts, MetalFfnWeights, MetalGatedPair, MetalKernels, MetalLinear, MetalMoeWeights,
    MetalTokenMixerWeights, MetalUnifiedWeights, load_metal_unified_weights,
    resolve_auto_quant_metal,
};
use crate::qwen4::{DenseQuantMode, Qwen4Profile, Qwen4RunStats};
use crate::sampling::{
    SamplingParams, TopKAdjustedOutcome, sample_logits, sample_logits_with_bias,
    sample_topk_candidates, sample_topk_candidates_with_adjustments,
};
use crate::unified::forward::decode_guard_piece;
use crate::unified::kv_cache::{SlotPageTable, UNIFIED_KV_PAGE_TOKENS};
use crate::unified::{UnifiedOptions, estimate_kv_cache_bytes};
use athanor_ir::model::{ActivationKind, LayerKind, ModelConfig};
use athanor_quant::msl::{
    MslAttnParams, MslEmbedParams, MslLinearParams, MslLmHeadParams, MslMoeFfnParams,
    MslMoeReduceParams, MslMoeRouteParams, MslNormParams, MslQkNormRopeParams,
    MslQwen4GdnConvParams, MslQwen4GdnOutNormParams, MslQwen4GdnRecParams, MslSoftcapParams,
    build_msl_qwen4_module,
};
use athanor_quant::{
    MetalBuffer, MetalComputeEncoder, MetalContext, MetalLibrary, MetalPipeline, MtlSize,
    QuantError, TensorSource, Tokenizer,
};
use athanor_sched::spec::SplitMix64;
use athanor_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask};
use half::bf16;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const METAL_T_CHUNK: usize = 64;
pub const METAL_LOGITS_CHUNK: usize = 8;
pub const METAL_TOPK_CANDIDATES: usize = 128;
pub const METAL_TOPK_PARTS_CAP: usize = 256;

pub struct MetalPagedKvLayer {
    pub k_pool: MetalBuffer,
    pub v_pool: MetalBuffer,
}

pub struct MetalPagedKvPool {
    pub layers: Vec<MetalPagedKvLayer>,
    pub slot_page_tables: Vec<MetalBuffer>,
    pub max_pages_per_slot: usize,
    pub total_bytes: usize,
}

impl MetalPagedKvPool {
    pub fn allocate(
        ctx: &MetalContext,
        cfg: &ModelConfig,
        total_pages: usize,
        max_slots: usize,
        max_pages_per_slot: usize,
    ) -> Result<Self, QuantError> {
        let mut layers = Vec::with_capacity(cfg.kv_layer_count());
        let mut total_bytes = 0usize;

        for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
            if matches!(kind, LayerKind::GatedDeltaNet { .. }) {
                continue;
            }
            let spec = cfg.layer_attn_spec(l);
            let pool_bytes = total_pages
                * (spec.num_kv_heads as usize)
                * UNIFIED_KV_PAGE_TOKENS
                * (spec.head_dim as usize)
                * 2;
            let k_pool = ctx.alloc_zeroed(pool_bytes)?;
            let v_pool = ctx.alloc_zeroed(pool_bytes)?;
            total_bytes += pool_bytes * 2;
            layers.push(MetalPagedKvLayer { k_pool, v_pool });
        }

        let pt_bytes = (max_pages_per_slot * 4).max(16);
        let mut slot_page_tables = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            let buf = ctx.alloc_zeroed(pt_bytes)?;
            total_bytes += buf.bytes;
            slot_page_tables.push(buf);
        }

        Ok(Self {
            layers,
            slot_page_tables,
            max_pages_per_slot,
            total_bytes,
        })
    }

    pub fn sync_slot_page_table(&self, slot: usize, pages: &[u32]) -> Result<(), QuantError> {
        if pages.is_empty() {
            return Ok(());
        }
        let buf = self.slot_page_tables.get(slot).ok_or_else(|| {
            QuantError::OutOfBounds(format!("slot {slot} out of page table range"))
        })?;
        buf.write_pod(0, pages)
    }
}

pub struct MetalGdnKernels {
    _lib: Arc<MetalLibrary>,
    pub conv4_silu: MetalPipeline,
    pub recurrent_fp32: MetalPipeline,
    pub out_norm_sigmoid: MetalPipeline,
}

impl MetalGdnKernels {
    pub fn compile_and_load(ctx: &Arc<MetalContext>) -> Result<Self, QuantError> {
        let src = build_msl_qwen4_module();
        let lib = ctx.compile_library(&src)?;
        Ok(Self {
            conv4_silu: lib.pipeline("qwen4_gdn_conv4_silu")?,
            recurrent_fp32: lib.pipeline("qwen4_gdn_recurrent_fp32")?,
            out_norm_sigmoid: lib.pipeline("qwen4_gdn_out_norm_sigmoid")?,
            _lib: lib,
        })
    }
}

pub struct MetalGdnLayerState {
    pub conv_state: MetalBuffer,
    pub s_state: MetalBuffer,
}

pub struct MetalGdnSlotState {
    pub layers: Vec<MetalGdnLayerState>,
}

pub struct MetalGdnStatePool {
    pub slots: Vec<MetalGdnSlotState>,
    pub total_bytes: usize,
}

impl MetalGdnStatePool {
    pub fn estimate_total_bytes(cfg: &ModelConfig, max_slots: usize) -> usize {
        let mut per_slot = 0usize;
        for &kind in &cfg.layer_kinds {
            if let LayerKind::GatedDeltaNet {
                qk_heads,
                value_heads,
                state_dim,
                conv_width,
            } = kind
            {
                let conv_channels = ((2 * qk_heads + value_heads) * state_dim) as usize;
                let conv_elems = (conv_width as usize) * conv_channels;
                let s_elems = (value_heads as usize) * (state_dim as usize) * (state_dim as usize);
                per_slot += conv_elems * 2 + s_elems * 4;
            }
        }
        per_slot * max_slots
    }

    pub fn allocate(
        ctx: &MetalContext,
        cfg: &ModelConfig,
        max_slots: usize,
    ) -> Result<Self, QuantError> {
        if cfg.gdn_layer_count() == 0 {
            return Ok(Self {
                slots: Vec::new(),
                total_bytes: 0,
            });
        }
        let mut slots = Vec::with_capacity(max_slots);
        let mut total_bytes = 0usize;
        for _ in 0..max_slots {
            let mut layers = Vec::with_capacity(cfg.gdn_layer_count());
            for &kind in &cfg.layer_kinds {
                if let LayerKind::GatedDeltaNet {
                    qk_heads,
                    value_heads,
                    state_dim,
                    conv_width,
                } = kind
                {
                    let conv_channels = ((2 * qk_heads + value_heads) * state_dim) as usize;
                    let conv_bytes = (conv_width as usize) * conv_channels * 2;
                    let s_bytes =
                        (value_heads as usize) * (state_dim as usize) * (state_dim as usize) * 4;
                    let conv_state = ctx.alloc_zeroed(conv_bytes)?;
                    let s_state = ctx.alloc_zeroed(s_bytes)?;
                    total_bytes += conv_state.bytes + s_state.bytes;
                    layers.push(MetalGdnLayerState {
                        conv_state,
                        s_state,
                    });
                }
            }
            slots.push(MetalGdnSlotState { layers });
        }
        Ok(Self { slots, total_bytes })
    }

    pub fn reset_slot(&self, slot: usize) -> Result<(), RuntimeError> {
        if self.slots.is_empty() {
            return Ok(());
        }
        let slot_st = self.slots.get(slot).ok_or_else(|| {
            RuntimeError::InvalidPlan(format!(
                "GDN state slot {slot} >= {}",
                self.slots.len()
            ))
        })?;
        for layer in &slot_st.layers {
            layer.conv_state.zero_fill();
            layer.s_state.zero_fill();
        }
        Ok(())
    }
}

pub struct MetalScratch {
    pub dummy: MetalBuffer,
    pub tok_dev: MetalBuffer,
    pub x_res: MetalBuffer,
    pub x_norm: MetalBuffer,
    pub x_had: MetalBuffer,
    pub q_buf: MetalBuffer,
    pub q_gate_buf: MetalBuffer,
    pub k_buf: MetalBuffer,
    pub v_buf: MetalBuffer,
    pub attn_out: MetalBuffer,
    pub gdn_qkv: MetalBuffer,
    pub gdn_z: MetalBuffer,
    pub gdn_a: MetalBuffer,
    pub gdn_b: MetalBuffer,
    pub gdn_y: MetalBuffer,
    pub branch_out: MetalBuffer,
    pub ffn_h: MetalBuffer,
    pub router_logits: MetalBuffer,
    pub topk_ids: MetalBuffer,
    pub topk_weights: MetalBuffer,
    pub shared_scale: MetalBuffer,
    pub moe_h: MetalBuffer,
    pub shared_y: MetalBuffer,
    pub y_accum: MetalBuffer,
    pub lm_topk_part_scores: MetalBuffer,
    pub lm_topk_part_ids: MetalBuffer,
    pub lm_topk_out_scores: MetalBuffer,
    pub lm_topk_out_ids: MetalBuffer,
    pub lm_logits_dev: MetalBuffer,
    pub total_bytes: usize,
}

impl MetalScratch {
    pub fn allocate(
        ctx: &MetalContext,
        cfg: &ModelConfig,
        max_ffn_cols: usize,
    ) -> Result<Self, QuantError> {
        let _ = max_ffn_cols;
        let t = METAL_T_CHUNK;
        let hidden = cfg.hidden_size as usize;
        let mut max_q_dim = 1usize;
        let mut max_kv_dim = 1usize;
        let mut max_gdn_conv_ch = 0usize;
        let mut max_gdn_v_dim = 0usize;
        let mut max_gdn_v_heads = 0usize;
        for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
            if let LayerKind::GatedDeltaNet {
                qk_heads,
                value_heads,
                state_dim,
                ..
            } = kind
            {
                let conv_ch = ((2 * qk_heads + value_heads) * state_dim) as usize;
                let v_dim = (value_heads * state_dim) as usize;
                max_gdn_conv_ch = max_gdn_conv_ch.max(conv_ch);
                max_gdn_v_dim = max_gdn_v_dim.max(v_dim);
                max_gdn_v_heads = max_gdn_v_heads.max(value_heads as usize);
            } else {
                let spec = cfg.layer_attn_spec(l);
                max_q_dim = max_q_dim.max((spec.num_heads * spec.head_dim) as usize);
                max_kv_dim = max_kv_dim.max((spec.num_kv_heads * spec.head_dim) as usize);
            }
        }
        let max_inter = cfg
            .moe
            .as_ref()
            .map_or(cfg.intermediate_size as usize, |m| {
                (cfg.intermediate_size as usize)
                    .max(m.moe_intermediate_size as usize)
                    .max(m.shared_expert_intermediate_size.unwrap_or(0) as usize)
            })
            .max(1);
        let max_experts = cfg.moe.as_ref().map_or(1usize, |m| m.num_experts as usize);
        let max_topk = cfg
            .moe
            .as_ref()
            .map_or(1usize, |m| m.num_experts_per_tok as usize);
        let moe_inter = cfg
            .moe
            .as_ref()
            .map_or(1usize, |m| (m.moe_intermediate_size as usize).max(1));
        let vocab = cfg.vocab_size as usize;

        let max_had_cols = hidden
            .max(max_q_dim)
            .max(max_inter)
            .max(max_gdn_v_dim)
            .max(16);

        let dummy = ctx.alloc_zeroed(16)?;
        let tok_dev = ctx.alloc_zeroed(t * 4)?;
        let x_res = ctx.alloc_zeroed(t * hidden * 2)?;
        let x_norm = ctx.alloc_zeroed(t * hidden * 2)?;
        let x_had = ctx.alloc_zeroed(max_had_cols * 2)?;
        let q_buf = ctx.alloc_zeroed(t * max_q_dim * 2)?;
        let q_gate_buf = ctx.alloc_zeroed(t * max_q_dim * 2)?;
        let k_buf = ctx.alloc_zeroed(t * max_kv_dim * 2)?;
        let v_buf = ctx.alloc_zeroed(t * max_kv_dim * 2)?;
        let attn_out = ctx.alloc_zeroed(t * max_q_dim * 2)?;
        let gdn_qkv = ctx.alloc_zeroed(if max_gdn_conv_ch > 0 {
            t * max_gdn_conv_ch * 2
        } else {
            16
        })?;
        let gdn_z = ctx.alloc_zeroed(if max_gdn_v_dim > 0 {
            t * max_gdn_v_dim * 2
        } else {
            16
        })?;
        let gdn_a = ctx.alloc_zeroed(if max_gdn_v_heads > 0 {
            t * max_gdn_v_heads * 2
        } else {
            16
        })?;
        let gdn_b = ctx.alloc_zeroed(if max_gdn_v_heads > 0 {
            t * max_gdn_v_heads * 2
        } else {
            16
        })?;
        let gdn_y = ctx.alloc_zeroed(if max_gdn_v_dim > 0 {
            t * max_gdn_v_dim * 2
        } else {
            16
        })?;
        let branch_out = ctx.alloc_zeroed(t * hidden * 2)?;
        let ffn_h = ctx.alloc_zeroed(t * max_inter * 2)?;
        let router_logits = ctx.alloc_zeroed(t * max_experts * 4)?;
        let topk_ids = ctx.alloc_zeroed(t * max_topk * 4)?;
        let topk_weights = ctx.alloc_zeroed(t * max_topk * 4)?;
        let shared_scale = ctx.alloc_zeroed(t * 4)?;
        let moe_h = ctx.alloc_zeroed(t * max_topk * moe_inter * 2)?;
        let shared_y = ctx.alloc_zeroed(t * hidden * 2)?;
        let y_accum = ctx.alloc_zeroed(t * max_topk * hidden * 4)?;
        let lm_topk_part_scores = ctx.alloc_zeroed(METAL_LOGITS_CHUNK * METAL_TOPK_PARTS_CAP * 16 * 4)?;
        let lm_topk_part_ids = ctx.alloc_zeroed(METAL_LOGITS_CHUNK * METAL_TOPK_PARTS_CAP * 16 * 4)?;
        let lm_topk_out_scores = ctx.alloc_zeroed(METAL_LOGITS_CHUNK * METAL_TOPK_CANDIDATES * 4)?;
        let lm_topk_out_ids = ctx.alloc_zeroed(METAL_LOGITS_CHUNK * METAL_TOPK_CANDIDATES * 4)?;
        let lm_logits_dev = ctx.alloc_zeroed(METAL_LOGITS_CHUNK * vocab * 4)?;

        let total_bytes = dummy.bytes
            + tok_dev.bytes
            + x_res.bytes
            + x_norm.bytes
            + x_had.bytes
            + q_buf.bytes
            + q_gate_buf.bytes
            + k_buf.bytes
            + v_buf.bytes
            + attn_out.bytes
            + gdn_qkv.bytes
            + gdn_z.bytes
            + gdn_a.bytes
            + gdn_b.bytes
            + gdn_y.bytes
            + branch_out.bytes
            + ffn_h.bytes
            + router_logits.bytes
            + topk_ids.bytes
            + topk_weights.bytes
            + shared_scale.bytes
            + moe_h.bytes
            + shared_y.bytes
            + y_accum.bytes
            + lm_topk_part_scores.bytes
            + lm_topk_part_ids.bytes
            + lm_topk_out_scores.bytes
            + lm_topk_out_ids.bytes
            + lm_logits_dev.bytes;

        Ok(Self {
            dummy,
            tok_dev,
            x_res,
            x_norm,
            x_had,
            q_buf,
            q_gate_buf,
            k_buf,
            v_buf,
            attn_out,
            gdn_qkv,
            gdn_z,
            gdn_a,
            gdn_b,
            gdn_y,
            branch_out,
            ffn_h,
            router_logits,
            topk_ids,
            topk_weights,
            shared_scale,
            moe_h,
            shared_y,
            y_accum,
            lm_topk_part_scores,
            lm_topk_part_ids,
            lm_topk_out_scores,
            lm_topk_out_ids,
            lm_logits_dev,
            total_bytes,
        })
    }
}

#[inline]
pub(crate) fn tg_1d(width: usize) -> MtlSize {
    MtlSize::new(width, 1, 1)
}

#[inline]
fn linear_uses_hadamard(mat: &MetalLinear) -> bool {
    matches!(mat, MetalLinear::Nvfp4 { use_hadamard: 1, .. })
}

#[inline]
fn gated_pair_uses_hadamard(pair: &MetalGatedPair) -> bool {
    matches!(pair, MetalGatedPair::Nvfp4 { use_hadamard: 1, .. })
}

fn encode_hadamard16_bf16(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    x_in: &MetalBuffer,
    x_out: &MetalBuffer,
    elem_count: usize,
) {
    let p = MslSoftcapParams {
        n: elem_count as u32,
        softcap: 0.0,
    };
    enc.set_pipeline(&kernels.hadamard16_bf16);
    enc.set_buffer(0, x_in, 0);
    enc.set_buffer(1, x_out, 0);
    enc.set_bytes(2, &p);
    let n_blks = elem_count.div_ceil(16);
    enc.dispatch_threadgroups(MtlSize::grid_1d(n_blks.div_ceil(256)), tg_1d(256));
}

#[allow(clippy::too_many_arguments)]
fn encode_linear_prehad(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    dummy: &MetalBuffer,
    mat: &MetalLinear,
    x: &MetalBuffer,
    x_had: Option<&MetalBuffer>,
    x_offset: usize,
    out_bf16: &MetalBuffer,
    out_f32: &MetalBuffer,
    t_count: usize,
    epilogue: u32,
) {
    let rows = mat.rows();
    let cols = mat.cols();
    let t_u = t_count as u32;
    let grid = if t_count == 1 {
        MtlSize::grid_1d((rows as usize).div_ceil(8))
    } else {
        MtlSize::grid_2d((rows as usize).div_ceil(8), t_count.div_ceil(8))
    };

    match mat {
        MetalLinear::Bf16 { w, .. } => {
            let pso = if t_count == 1 {
                &kernels.gemv_bf16
            } else {
                &kernels.linear_bf16
            };
            let params = MslLinearParams {
                t_count: t_u,
                rows,
                cols,
                epilogue,
                use_hadamard: 0,
                _pad0: 0,
            };
            enc.set_pipeline(pso);
            enc.set_buffer(0, x, x_offset);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, out_bf16, 0);
            enc.set_buffer(3, out_f32, 0);
            enc.set_bytes(4, &params);
            enc.dispatch_threadgroups(grid, tg_1d(256));
        }
        MetalLinear::Fp8 { w, scales, .. } => {
            let pso = if t_count == 1 {
                &kernels.gemv_fp8
            } else {
                &kernels.linear_fp8
            };
            let params = MslLinearParams {
                t_count: t_u,
                rows,
                cols,
                epilogue,
                use_hadamard: 0,
                _pad0: 0,
            };
            enc.set_pipeline(pso);
            enc.set_buffer(0, x, x_offset);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, out_bf16, 0);
            enc.set_buffer(4, out_f32, 0);
            enc.set_bytes(5, &params);
            enc.dispatch_threadgroups(grid, tg_1d(256));
        }
        MetalLinear::Nvfp4 {
            packed,
            scales,
            scale2,
            use_hadamard,
            ..
        } => {
            let use_prehad = t_count == 1 && *use_hadamard != 0 && x_offset == 0 && x_had.is_some();
            let (in_buf, had_flag) = if use_prehad {
                (x_had.unwrap(), 0u32)
            } else {
                (x, *use_hadamard)
            };
            let (pso, grid, tg) = if t_count == 1 {
                let rpt = if epilogue >= 2 { 4 } else { 8 };
                let pso = if had_flag == 0 {
                    &kernels.gemv_nvfp4
                } else {
                    &kernels.gemv_nvfp4_had
                };
                (pso, MtlSize::grid_1d((rows as usize).div_ceil(rpt)), tg_1d(128))
            } else {
                (&kernels.linear_nvfp4, grid, tg_1d(256))
            };
            let params = MslLinearParams {
                t_count: t_u,
                rows,
                cols,
                epilogue,
                use_hadamard: had_flag,
                _pad0: 0,
            };
            enc.set_pipeline(pso);
            enc.set_buffer(0, in_buf, x_offset);
            enc.set_buffer(1, packed, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, scale2, 0);
            enc.set_buffer(4, out_bf16, 0);
            enc.set_buffer(5, out_f32, 0);
            enc.set_bytes(6, &params);
            enc.dispatch_threadgroups(grid, tg);
        }
    }
    let _ = dummy;
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_linear(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    dummy: &MetalBuffer,
    mat: &MetalLinear,
    x: &MetalBuffer,
    x_offset: usize,
    out_bf16: &MetalBuffer,
    out_f32: &MetalBuffer,
    t_count: usize,
    epilogue: u32,
) {
    encode_linear_prehad(
        enc, kernels, dummy, mat, x, None, x_offset, out_bf16, out_f32, t_count, epilogue,
    );
}

#[allow(clippy::too_many_arguments)]
fn encode_gated_pair_prehad(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    dummy: &MetalBuffer,
    pair: &MetalGatedPair,
    x: &MetalBuffer,
    x_had: Option<&MetalBuffer>,
    out_bf16: &MetalBuffer,
    t_count: usize,
    epilogue: u32,
) {
    let t_u = t_count as u32;
    let (inter, cols) = match pair {
        MetalGatedPair::Bf16 { inter, cols, .. }
        | MetalGatedPair::Fp8 { inter, cols, .. }
        | MetalGatedPair::Nvfp4 { inter, cols, .. } => (*inter, *cols),
    };
    let grid = if t_count == 1 {
        MtlSize::grid_1d((inter as usize).div_ceil(8))
    } else {
        MtlSize::grid_2d((inter as usize).div_ceil(8), t_count.div_ceil(8))
    };

    match pair {
        MetalGatedPair::Bf16 { w, .. } => {
            let pso = if t_count == 1 {
                &kernels.gemv_bf16
            } else {
                &kernels.linear_bf16
            };
            let params = MslLinearParams {
                t_count: t_u,
                rows: inter,
                cols,
                epilogue,
                use_hadamard: 0,
                _pad0: 0,
            };
            enc.set_pipeline(pso);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, out_bf16, 0);
            enc.set_buffer(3, dummy, 0);
            enc.set_bytes(4, &params);
            enc.dispatch_threadgroups(grid, tg_1d(256));
        }
        MetalGatedPair::Fp8 { w, scales, .. } => {
            let pso = if t_count == 1 {
                &kernels.gemv_fp8
            } else {
                &kernels.linear_fp8
            };
            let params = MslLinearParams {
                t_count: t_u,
                rows: inter,
                cols,
                epilogue,
                use_hadamard: 0,
                _pad0: 0,
            };
            enc.set_pipeline(pso);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, out_bf16, 0);
            enc.set_buffer(4, dummy, 0);
            enc.set_bytes(5, &params);
            enc.dispatch_threadgroups(grid, tg_1d(256));
        }
        MetalGatedPair::Nvfp4 {
            packed,
            scales,
            scale2,
            use_hadamard,
            ..
        } => {
            let use_prehad = t_count == 1 && *use_hadamard != 0 && x_had.is_some();
            let (in_buf, had_flag) = if use_prehad {
                (x_had.unwrap(), 0u32)
            } else {
                (x, *use_hadamard)
            };
            let (pso, grid, tg) = if t_count == 1 {
                let pso = if had_flag == 0 {
                    &kernels.gemv_nvfp4
                } else {
                    &kernels.gemv_nvfp4_had
                };
                (pso, MtlSize::grid_1d((inter as usize).div_ceil(4)), tg_1d(128))
            } else {
                (&kernels.linear_nvfp4, grid, tg_1d(256))
            };
            let params = MslLinearParams {
                t_count: t_u,
                rows: inter,
                cols,
                epilogue,
                use_hadamard: had_flag,
                _pad0: 0,
            };
            enc.set_pipeline(pso);
            enc.set_buffer(0, in_buf, 0);
            enc.set_buffer(1, packed, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, scale2, 0);
            enc.set_buffer(4, out_bf16, 0);
            enc.set_buffer(5, dummy, 0);
            enc.set_bytes(6, &params);
            enc.dispatch_threadgroups(grid, tg);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_gated_pair(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    dummy: &MetalBuffer,
    pair: &MetalGatedPair,
    x: &MetalBuffer,
    out_bf16: &MetalBuffer,
    t_count: usize,
    epilogue: u32,
) {
    encode_gated_pair_prehad(
        enc, kernels, dummy, pair, x, None, out_bf16, t_count, epilogue,
    );
}

fn encode_moe_ffn(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    moe: &MetalMoeWeights,
    scratch: &MetalScratch,
    hidden: usize,
    t_count: usize,
    act_kind: u32,
) {
    let t_u = t_count as u32;
    let h_u = hidden as u32;
    let ne_u = moe.num_experts;
    let tk_u = moe.top_k;
    let inter_u = moe.expert_inter;

    encode_linear(
        enc,
        kernels,
        &scratch.dummy,
        &moe.router_w,
        &scratch.x_norm,
        0,
        &scratch.dummy,
        &scratch.router_logits,
        t_count,
        1,
    );

    let route_params = MslMoeRouteParams {
        t_count: t_u,
        num_experts: ne_u,
        top_k: tk_u,
        h_dim: h_u,
        norm_topk_prob: u32::from(moe.norm_topk_prob),
        has_shared_gate: u32::from(moe.shared_gate_w.is_some()),
    };
    enc.set_pipeline(&kernels.moe_route_and_shared_gate);
    enc.set_buffer(0, &scratch.router_logits, 0);
    enc.set_buffer(1, &scratch.x_norm, 0);
    enc.set_buffer(
        2,
        moe.shared_gate_w.as_ref().unwrap_or(&scratch.dummy),
        0,
    );
    enc.set_buffer(3, &scratch.topk_ids, 0);
    enc.set_buffer(4, &scratch.topk_weights, 0);
    enc.set_buffer(5, &scratch.shared_scale, 0);
    enc.set_bytes(6, &route_params);
    enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));

    let ffn_params = MslMoeFfnParams {
        t_count: t_u,
        top_k: tk_u,
        h_dim: h_u,
        inter_dim: inter_u,
        act_kind,
        _pad0: 0,
    };
    let tk_total = t_count * (tk_u as usize);
    let up_grid = MtlSize::grid_2d((inter_u as usize).div_ceil(8), tk_total);
    let dn_grid = MtlSize::grid_2d((h_u as usize).div_ceil(8), tk_total);

    match &moe.experts {
        MetalExperts::Bf16 { gate_up_w, down_w } => {
            enc.set_pipeline(&kernels.moe_up_act_bf16);
            enc.set_buffer(0, &scratch.x_norm, 0);
            enc.set_buffer(1, &scratch.topk_ids, 0);
            enc.set_buffer(2, gate_up_w, 0);
            enc.set_buffer(3, &scratch.moe_h, 0);
            enc.set_bytes(4, &ffn_params);
            enc.dispatch_threadgroups(up_grid, tg_1d(256));

            enc.set_pipeline(&kernels.moe_down_combine_bf16);
            enc.set_buffer(0, &scratch.moe_h, 0);
            enc.set_buffer(1, &scratch.topk_ids, 0);
            enc.set_buffer(2, &scratch.topk_weights, 0);
            enc.set_buffer(3, down_w, 0);
            enc.set_buffer(4, &scratch.y_accum, 0);
            enc.set_bytes(5, &ffn_params);
            enc.dispatch_threadgroups(dn_grid, tg_1d(256));
        }
        MetalExperts::Fp8 {
            gate_up_w,
            gate_up_scales,
            down_w,
            down_scales,
        } => {
            enc.set_pipeline(&kernels.moe_up_act_fp8);
            enc.set_buffer(0, &scratch.x_norm, 0);
            enc.set_buffer(1, &scratch.topk_ids, 0);
            enc.set_buffer(2, gate_up_w, 0);
            enc.set_buffer(3, gate_up_scales, 0);
            enc.set_buffer(4, &scratch.moe_h, 0);
            enc.set_bytes(5, &ffn_params);
            enc.dispatch_threadgroups(up_grid, tg_1d(256));

            enc.set_pipeline(&kernels.moe_down_combine_fp8);
            enc.set_buffer(0, &scratch.moe_h, 0);
            enc.set_buffer(1, &scratch.topk_ids, 0);
            enc.set_buffer(2, &scratch.topk_weights, 0);
            enc.set_buffer(3, down_w, 0);
            enc.set_buffer(4, down_scales, 0);
            enc.set_buffer(5, &scratch.y_accum, 0);
            enc.set_bytes(6, &ffn_params);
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
            enc.set_pipeline(&kernels.moe_up_act_nvfp4);
            enc.set_buffer(0, &scratch.x_norm, 0);
            enc.set_buffer(1, &scratch.topk_ids, 0);
            enc.set_buffer(2, gate_up_packed, 0);
            enc.set_buffer(3, gate_up_scales, 0);
            enc.set_buffer(4, gate_scale2, 0);
            enc.set_buffer(5, up_scale2, 0);
            enc.set_buffer(6, &scratch.moe_h, 0);
            enc.set_bytes(7, &ffn_params);
            enc.dispatch_threadgroups(up_grid, tg_1d(256));

            enc.set_pipeline(&kernels.moe_down_combine_nvfp4);
            enc.set_buffer(0, &scratch.moe_h, 0);
            enc.set_buffer(1, &scratch.topk_ids, 0);
            enc.set_buffer(2, &scratch.topk_weights, 0);
            enc.set_buffer(3, down_packed, 0);
            enc.set_buffer(4, down_scales, 0);
            enc.set_buffer(5, down_scale2, 0);
            enc.set_buffer(6, &scratch.y_accum, 0);
            enc.set_bytes(7, &ffn_params);
            enc.dispatch_threadgroups(dn_grid, tg_1d(256));
        }
    }

    let has_shared = moe.shared_gate_up.is_some() && moe.shared_down.is_some();
    if let (Some(sh_gu), Some(sh_dn)) = (&moe.shared_gate_up, &moe.shared_down) {
        let epilogue = if act_kind == 0 { 2 } else { 3 };
        let sh_gu_had = (t_count == 1 && gated_pair_uses_hadamard(sh_gu)).then(|| {
            encode_hadamard16_bf16(enc, kernels, &scratch.x_norm, &scratch.x_had, hidden);
            &scratch.x_had
        });
        encode_gated_pair_prehad(
            enc,
            kernels,
            &scratch.dummy,
            sh_gu,
            &scratch.x_norm,
            sh_gu_had,
            &scratch.ffn_h,
            t_count,
            epilogue,
        );
        let sh_dn_had = (t_count == 1 && linear_uses_hadamard(sh_dn)).then(|| {
            let cols = sh_dn.cols() as usize;
            encode_hadamard16_bf16(enc, kernels, &scratch.ffn_h, &scratch.x_had, cols);
            &scratch.x_had
        });
        encode_linear_prehad(
            enc,
            kernels,
            &scratch.dummy,
            sh_dn,
            &scratch.ffn_h,
            sh_dn_had,
            0,
            &scratch.shared_y,
            &scratch.dummy,
            t_count,
            0,
        );
    }

    let red_params = MslMoeReduceParams {
        t_count: t_u,
        h_dim: h_u,
        top_k: tk_u,
        has_shared_y: u32::from(has_shared),
        has_shared_scale: u32::from(has_shared && moe.shared_gate_w.is_some()),
        _pad0: 0,
    };
    enc.set_pipeline(&kernels.moe_reduce_bf16);
    enc.set_buffer(0, &scratch.y_accum, 0);
    enc.set_buffer(1, &scratch.shared_y, 0);
    enc.set_buffer(2, &scratch.shared_scale, 0);
    enc.set_buffer(3, &scratch.branch_out, 0);
    enc.set_bytes(4, &red_params);
    enc.dispatch_threadgroups(MtlSize::grid_2d(hidden.div_ceil(256), t_count), tg_1d(256));
}

pub struct UnifiedMetalEngine {
    pub ctx: Arc<MetalContext>,
    pub kernels: MetalKernels,
    pub gdn_kernels: Option<MetalGdnKernels>,
    pub config: ModelConfig,
    pub opts: UnifiedOptions,
    pub quant_mode: DenseQuantMode,
    pub weights: MetalUnifiedWeights,
    pub kv_pool: MetalPagedKvPool,
    pub gdn_pool: MetalGdnStatePool,
    pub kv_mgr: SlotPageTable,
    pub scratch: MetalScratch,
}

impl UnifiedMetalEngine {
    pub fn open_from_source(
        source: &dyn TensorSource,
        cfg: ModelConfig,
        opts: UnifiedOptions,
    ) -> Result<Self, RuntimeError> {
        if cfg.is_qwen4_moe() {
            return Err(RuntimeError::InvalidArgument(
                "UnifiedMetalEngine supports transformer and dense+GDN architectures only (Qwen4 uses Qwen4MetalEngine)".into(),
            ));
        }

        let ordinal = opts.device_ordinal.max(0) as usize;
        let ctx = MetalContext::open(ordinal)?;
        let kernels = MetalKernels::compile_and_load(&ctx)?;
        let gdn_kernels = if cfg.gdn_layer_count() > 0 {
            Some(MetalGdnKernels::compile_and_load(&ctx)?)
        } else {
            None
        };
        let working_set = ctx.info.recommended_max_working_set_bytes;
        let quant_mode = resolve_auto_quant_metal(&cfg, &opts, working_set);

        let weights = load_metal_unified_weights(source, &cfg, &ctx, quant_mode)?;
        let scratch = MetalScratch::allocate(&ctx, &cfg, weights.max_ffn_cols)?;

        let max_slots = opts.max_slots.max(1);
        let max_pages_per_slot = opts.max_seq_len.div_ceil(UNIFIED_KV_PAGE_TOKENS).max(1);
        let desired_pages = max_slots * max_pages_per_slot;

        let gdn_state_bytes = MetalGdnStatePool::estimate_total_bytes(&cfg, max_slots);
        let per_page_bytes = estimate_kv_cache_bytes(&cfg, UNIFIED_KV_PAGE_TOKENS).max(1) as usize;
        let headroom = (working_set as usize / 8).max(256 << 20);
        let avail_kv = (working_set as usize).saturating_sub(
            weights.total_bytes + scratch.total_bytes + gdn_state_bytes + headroom,
        );
        let max_by_mem = if working_set > 0 {
            avail_kv / per_page_bytes
        } else {
            desired_pages
        };
        let total_pages = max_by_mem
            .min(desired_pages)
            .max(max_pages_per_slot.min(desired_pages))
            .max(1);

        let kv_pool = MetalPagedKvPool::allocate(
            &ctx,
            &cfg,
            total_pages,
            max_slots,
            max_pages_per_slot,
        )?;
        let gdn_pool = MetalGdnStatePool::allocate(&ctx, &cfg, max_slots)?;
        let kv_mgr = SlotPageTable::new(max_slots, total_pages, max_pages_per_slot)?;

        Ok(Self {
            ctx,
            kernels,
            gdn_kernels,
            config: cfg,
            opts,
            quant_mode,
            weights,
            kv_pool,
            gdn_pool,
            kv_mgr,
            scratch,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.info.name
    }

    pub fn quant_mode(&self) -> &'static str {
        match self.quant_mode {
            DenseQuantMode::Bf16 => "bf16",
            DenseQuantMode::Fp8 => "fp8",
            DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => "nvfp4",
        }
    }

    pub fn max_slots(&self) -> usize {
        self.kv_mgr.max_slots()
    }

    pub fn slot_seq_len(&self, slot: usize) -> Result<usize, RuntimeError> {
        self.kv_mgr.slot_seq_len(slot)
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), RuntimeError> {
        self.kv_mgr.reset_slot(slot)?;
        self.gdn_pool.reset_slot(slot)?;
        Ok(())
    }

    pub fn rewind_slot(&mut self, slot: usize, new_len: usize) -> Result<(), RuntimeError> {
        self.kv_mgr.rewind_slot(slot, new_len)
    }

    pub fn verify_tokens_with_logits(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let vocab = self.config.vocab_size as usize;
        let mut out = Vec::with_capacity(tokens.len());
        for chunk in tokens.chunks(METAL_LOGITS_CHUNK) {
            let start_pos = self.kv_mgr.slot_seq_len(slot)?;
            let _last_row = self.run_hidden_forward_chunk(slot, chunk, start_pos)?;
            let all_logits = self.compute_logits_rows(chunk.len(), 0)?;
            for t in 0..chunk.len() {
                out.push(all_logits[t * vocab..(t + 1) * vocab].to_vec());
            }
        }
        Ok(out)
    }

    pub fn verify_tokens_greedy(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<Vec<u32>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(tokens.len());
        for chunk in tokens.chunks(METAL_LOGITS_CHUNK) {
            let start_pos = self.kv_mgr.slot_seq_len(slot)?;
            let _last_row = self.run_hidden_forward_chunk(slot, chunk, start_pos)?;
            let (_scores, ids) = self.compute_topk_rows(chunk.len(), 0, 1)?;
            out.extend_from_slice(&ids);
        }
        Ok(out)
    }

    pub fn greedy_argmax_rows(&mut self, rows: usize) -> Result<Vec<u32>, RuntimeError> {
        if rows == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(rows);
        let mut start = 0usize;
        while start < rows {
            let count = (rows - start).min(METAL_LOGITS_CHUNK);
            let (_scores, ids) = self.compute_topk_rows(count, start, 1)?;
            out.extend_from_slice(&ids);
            start += count;
        }
        Ok(out)
    }

    pub fn prefill_with_logits(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<(u32, Vec<f32>), RuntimeError> {
        let last_row = self.run_prefill_sequence(slot, tokens)?;
        let logits = self.compute_logits_rows(1, last_row)?;
        let next_tok = sample_logits(
            &logits,
            None,
            None,
            tokens,
            &SamplingParams::default(),
            &mut SplitMix64(1),
        )
        .unwrap_or(0);
        Ok((next_tok, logits))
    }

    pub fn decode_step_into(
        &mut self,
        slot: usize,
        token: u32,
        out_logits: &mut [f32],
    ) -> Result<u32, RuntimeError> {
        let vocab = self.config.vocab_size as usize;
        if out_logits.len() < vocab {
            return Err(RuntimeError::InvalidArgument(format!(
                "out_logits len {} < vocab_size {vocab}",
                out_logits.len()
            )));
        }
        let logits = self.run_decode_step_with_logits(slot, token)?;
        out_logits[..vocab].copy_from_slice(&logits[..vocab]);
        let next_tok = sample_logits(
            &out_logits[..vocab],
            None,
            None,
            &[],
            &SamplingParams::default(),
            &mut SplitMix64(1),
        )
        .unwrap_or(0);
        Ok(next_tok)
    }

    pub fn decode_step_greedy(&mut self, slot: usize, token: u32) -> Result<u32, RuntimeError> {
        let (_scores, ids) = self.run_decode_step_with_topk(slot, token, 1)?;
        Ok(ids[0])
    }

    pub fn prefill_greedy(&mut self, slot: usize, tokens: &[u32]) -> Result<u32, RuntimeError> {
        let last_row = self.run_prefill_sequence(slot, tokens)?;
        let (_scores, ids) = self.compute_topk_rows(1, last_row, 1)?;
        Ok(ids[0])
    }

    pub fn hidden_states(&mut self, tokens: &[u32]) -> Result<Vec<f32>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.reset_slot(0)?;
        let hidden = self.config.hidden_size as usize;
        let mut out = Vec::with_capacity(tokens.len() * hidden);
        let mut bf16_buf = vec![0u16; tokens.len().min(METAL_T_CHUNK) * hidden];
        let mut cursor = 0usize;
        for chunk in tokens.chunks(METAL_T_CHUNK) {
            let _last_row = self.run_hidden_forward_chunk(0, chunk, cursor)?;
            let elem_count = chunk.len() * hidden;
            self.scratch.x_norm.read_pod(0, &mut bf16_buf[..elem_count])?;
            out.extend(
                bf16_buf[..elem_count]
                    .iter()
                    .map(|&bits| bf16::from_bits(bits).to_f32()),
            );
            cursor += chunk.len();
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream<F>(
        &mut self,
        slot: usize,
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
        let (generated, stats, _) = self.generate_stream_with_guard(
            slot,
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
        Ok((generated, stats))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_with_guard<F>(
        &mut self,
        slot: usize,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        sampling: &SamplingParams,
        mut automaton: Option<&mut JsonSchemaAutomaton>,
        defer_schema_until_answer: bool,
        mut guard: Option<&mut LoopGuard>,
        tokenizer: Option<&Tokenizer>,
        cancel: Option<&AtomicBool>,
        mut on_token: F,
    ) -> Result<(Vec<u32>, Qwen4RunStats, bool), RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        if prompt_ids.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "generate_stream requires non-empty prompt".into(),
            ));
        }

        let t0 = Instant::now();
        let vocab = self.config.vocab_size as usize;
        let track_history = sampling.has_token_penalties() || sampling.has_dry() || guard.is_some();
        let mut history = if track_history {
            prompt_ids.to_vec()
        } else {
            Vec::new()
        };
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut rng = SplitMix64(sampling.seed ^ (slot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut bitmask = automaton.as_ref().map(|_| TokenBitmask::new(vocab));
        let mut utf8_tail = [0u8; 8];
        let mut utf8_len = 0usize;
        let mut piece_scratch = [0u8; 64];
        let mut repetition_stopped = false;
        let mut ttft_ms: Option<f64> = None;
        let mut decode_start: Option<Instant> = None;

        if max_new_tokens > 0 {
            let last_row = self.run_prefill_sequence(slot, prompt_ids)?;

            for step in 0..max_new_tokens {
                if let Some(c) = cancel
                    && c.load(Ordering::Relaxed)
                {
                    break;
                }

                let guard_action = guard.as_deref().map(|g| g.next_action());
                if guard_action == Some(GuardAction::StopRepetition) {
                    repetition_stopped = true;
                    break;
                }

                let schema_active = automaton.is_some()
                    && (!defer_schema_until_answer
                        || !guard.as_deref().is_some_and(LoopGuard::in_thinking));

                let prev_tok = if step > 0 {
                    Some(
                        *generated
                            .last()
                            .ok_or_else(|| RuntimeError::StateError("missing previous token".into()))?,
                    )
                } else {
                    None
                };

                let picked = if schema_active
                    && let Some(aut) = automaton.as_deref_mut()
                    && let Some(bm_ref) = bitmask.as_mut()
                {
                    let row = if let Some(tok) = prev_tok {
                        let pos = self.kv_mgr.slot_seq_len(slot)?;
                        self.run_hidden_forward_chunk(slot, &[tok], pos)?
                    } else {
                        last_row
                    };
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
                            let logits = self.compute_logits_rows(1, row)?;
                            let logit_bias = match guard_action {
                                Some(GuardAction::BiasToken { token, bias }) => {
                                    Some((token, bias))
                                }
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
                            let logits = self.compute_logits_rows(1, row)?;
                            let logit_bias = match guard_action {
                                Some(GuardAction::BiasToken { token, bias }) => {
                                    Some((token, bias))
                                }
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
                        Some(GuardAction::ForceToken(tok)) => {
                            if let Some(ptok) = prev_tok {
                                let pos = self.kv_mgr.slot_seq_len(slot)?;
                                self.run_hidden_forward_chunk(slot, &[ptok], pos)?;
                            }
                            Some((tok, false))
                        }
                        _ => {
                            let logit_bias = match guard_action {
                                Some(GuardAction::BiasToken { token, bias }) => {
                                    Some((token, bias))
                                }
                                _ => None,
                            };
                            let needs_full = sampling.needs_full_logits(&history, logit_bias);
                            let is_greedy = !sampling.temperature.is_finite()
                                || sampling.temperature <= 0.0
                                || sampling.top_k == 1;
                            let fetch_topk = |engine: &mut Self, k_top: usize| -> Result<(Vec<f32>, Vec<u32>, usize), RuntimeError> {
                                if let Some(ptok) = prev_tok {
                                    let (scores, ids) = engine.run_decode_step_with_topk(slot, ptok, k_top)?;
                                    Ok((scores, ids, 0))
                                } else {
                                    let (scores, ids) = engine.compute_topk_rows(1, last_row, k_top)?;
                                    Ok((scores, ids, last_row))
                                }
                            };
                            let fetch_logits = |engine: &mut Self| -> Result<Vec<f32>, RuntimeError> {
                                if let Some(ptok) = prev_tok {
                                    engine.run_decode_step_with_logits(slot, ptok)
                                } else {
                                    engine.compute_logits_rows(1, last_row)
                                }
                            };

                            if is_greedy && !needs_full {
                                let (_scores, ids, _) = fetch_topk(self, 1)?;
                                Some((ids[0], false))
                            } else if is_greedy {
                                let (_scores, ids, row_idx) = fetch_topk(self, 1)?;
                                if sampling.greedy_argmax_unaffected(ids[0], &history, logit_bias) {
                                    Some((ids[0], false))
                                } else {
                                    let logits = self.compute_logits_rows(1, row_idx)?;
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
                                let (scores, ids, _) = fetch_topk(self, sampling.top_k)?;
                                let tok =
                                    sample_topk_candidates(&scores, &ids, sampling, &mut rng);
                                Some((tok, false))
                            } else if sampling.top_k > 1 && sampling.top_k <= METAL_TOPK_CANDIDATES {
                                let (scores, ids, row_idx) = fetch_topk(self, sampling.top_k)?;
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
                                        let logits = self.compute_logits_rows(1, row_idx)?;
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
                                let logits = fetch_logits(self)?;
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
                        || tokenizer.is_some_and(|t| t.eos_id() == Some(tok)));
                generated.push(tok);
                if track_history {
                    history.push(tok);
                }
                let cont = on_token(tok);
                if !cont || is_eos_stop {
                    break;
                }

                if let Some(g) = guard.as_deref_mut() {
                    let piece = decode_guard_piece(
                        tok,
                        tokenizer,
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
        let gen_decode_cnt = generated.len().saturating_sub(1);
        let decode_tps = if gen_decode_cnt > 0 && decode_ms > 0.0 {
            (gen_decode_cnt as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let active_bytes = self.weights.total_bytes as u64;
        let effective_bw = if decode_tps > 0.0 {
            (active_bytes as f64) * decode_tps / 1e9
        } else {
            0.0
        };
        let vram_used = self.weights.total_bytes
            + self.kv_pool.total_bytes
            + self.gdn_pool.total_bytes
            + self.scratch.total_bytes;
        let vram_total = (self.ctx.info.recommended_max_working_set_bytes as usize).max(vram_used);

        let stats = Qwen4RunStats {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: generated.len(),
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
            decode_rounds: generated.len(),
            true_round_ms: if !generated.is_empty() {
                decode_ms / (generated.len() as f64)
            } else {
                0.0
            },
            profile: None::<Qwen4Profile>,
        };

        Ok((generated, stats, repetition_stopped))
    }

    fn run_prefill_sequence(&mut self, slot: usize, tokens: &[u32]) -> Result<usize, RuntimeError> {
        let matched = self.kv_mgr.prepare_prefill(slot, tokens)?;
        let pages = self.kv_mgr.slot_pages(slot)?;
        self.kv_pool.sync_slot_page_table(slot, pages)?;

        let mut last_row = 0usize;
        let mut cursor = if self.config.gdn_layer_count() > 0 {
            self.gdn_pool.reset_slot(slot)?;
            0
        } else {
            matched
        };
        while cursor < tokens.len() {
            let chunk_end = (cursor + METAL_T_CHUNK).min(tokens.len());
            last_row = self.run_hidden_forward_chunk(slot, &tokens[cursor..chunk_end], cursor)?;
            cursor = chunk_end;
        }
        Ok(last_row)
    }

    fn prepare_chunk_inputs(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(), RuntimeError> {
        let t_count = tokens.len();
        if t_count == 0 || t_count > METAL_T_CHUNK {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid forward chunk len {t_count}"
            )));
        }
        let grew = self.kv_mgr.advance_seq_len(slot, start_pos + t_count)?;
        if grew {
            let pages = self.kv_mgr.slot_pages(slot)?;
            self.kv_pool.sync_slot_page_table(slot, pages)?;
        }
        self.scratch.tok_dev.write_pod(0, tokens)?;
        Ok(())
    }

    fn run_hidden_forward_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<usize, RuntimeError> {
        let t_count = tokens.len();
        self.prepare_chunk_inputs(slot, tokens, start_pos)?;

        let mut cmd = self.ctx.command_buffer()?;
        {
            let mut enc = cmd.compute_encoder()?;
            self.encode_hidden_forward_chunk(&mut enc, slot, t_count, start_pos);
            enc.end();
        }
        cmd.commit_and_wait()?;
        Ok(t_count.saturating_sub(1))
    }

    fn run_decode_step_with_topk(
        &mut self,
        slot: usize,
        token: u32,
        k_top: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        let pos = self.kv_mgr.slot_seq_len(slot)?;
        self.prepare_chunk_inputs(slot, &[token], pos)?;

        let hidden = self.config.hidden_size as usize;
        let vocab = self.config.vocab_size as usize;
        let k_top = k_top.clamp(1, METAL_TOPK_CANDIDATES).min(vocab);
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);

        let mut cmd = self.ctx.command_buffer()?;
        {
            let mut enc = cmd.compute_encoder()?;
            self.encode_hidden_forward_chunk(&mut enc, slot, 1, pos);
            encode_lm_head_topk(
                &mut enc,
                &self.kernels,
                &self.weights.lm_head,
                &self.scratch.x_norm,
                0,
                &self.scratch.lm_topk_part_scores,
                &self.scratch.lm_topk_part_ids,
                &self.scratch.lm_topk_out_scores,
                &self.scratch.lm_topk_out_ids,
                1,
                vocab,
                hidden,
                n_parts,
                k_top,
                softcap,
            );
            enc.end();
        }
        cmd.commit_and_wait()?;

        let mut scores = vec![0.0f32; k_top];
        let mut ids = vec![0u32; k_top];
        self.scratch.lm_topk_out_scores.read_pod(0, &mut scores)?;
        self.scratch.lm_topk_out_ids.read_pod(0, &mut ids)?;
        Ok((scores, ids))
    }

    fn run_decode_step_with_logits(
        &mut self,
        slot: usize,
        token: u32,
    ) -> Result<Vec<f32>, RuntimeError> {
        let pos = self.kv_mgr.slot_seq_len(slot)?;
        self.prepare_chunk_inputs(slot, &[token], pos)?;

        let hidden = self.config.hidden_size as usize;
        let vocab = self.config.vocab_size as usize;
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);

        let mut cmd = self.ctx.command_buffer()?;
        {
            let mut enc = cmd.compute_encoder()?;
            self.encode_hidden_forward_chunk(&mut enc, slot, 1, pos);
            encode_lm_head_logits(
                &mut enc,
                &self.kernels,
                &self.weights.lm_head,
                &self.scratch.x_norm,
                0,
                &self.scratch.lm_logits_dev,
                1,
                vocab,
                hidden,
                softcap,
            );
            enc.end();
        }
        cmd.commit_and_wait()?;

        let mut logits = vec![0.0f32; vocab];
        self.scratch.lm_logits_dev.read_pod(0, &mut logits)?;
        Ok(logits)
    }

    fn encode_hidden_forward_chunk(
        &self,
        enc: &mut MetalComputeEncoder<'_>,
        slot: usize,
        t_count: usize,
        start_pos: usize,
    ) {
        let hidden = self.config.hidden_size as usize;
        let vocab = self.config.vocab_size as u32;
        let eps = self.config.rms_norm_eps;
        let add_one = if self.config.rms_norm_add_one { 1.0 } else { 0.0 };
        let act_kind = match self.config.activation {
            ActivationKind::SiLu => 0u32,
            ActivationKind::GeLuTanh => 1u32,
            ActivationKind::GeLu => 2u32,
        };
        let gated_epilogue = if act_kind == 0 { 2u32 } else { 3u32 };
        let embed_scale = self.config.embed_scale.unwrap_or(1.0);
        let num_layers = self.weights.layers.len();
        let pt_buf = &self.kv_pool.slot_page_tables[slot];

        let embed_params = MslEmbedParams {
            t_count: t_count as u32,
            h_dim: hidden as u32,
            vocab_size: vocab,
            _pad0: 0,
            scale: embed_scale,
        };
        enc.set_pipeline(&self.kernels.embed_gather_scaled_bf16);
        enc.set_buffer(0, &self.scratch.tok_dev, 0);
        enc.set_buffer(1, &self.weights.embed_bf16, 0);
        enc.set_buffer(2, &self.scratch.x_res, 0);
        enc.set_bytes(3, &embed_params);
        enc.dispatch_threadgroups(
            MtlSize::grid_2d(hidden.div_ceil(256), t_count),
            tg_1d(256),
        );

        for (l, lw) in self.weights.layers.iter().enumerate() {
            if l == 0 {
                let norm_p = MslNormParams {
                    t_count: t_count as u32,
                    h_dim: hidden as u32,
                    has_weight: 1,
                    has_next: 0,
                    has_next_weight: 0,
                    eps,
                    add_one,
                    layer_scalar: 1.0,
                };
                enc.set_pipeline(&self.kernels.rmsnorm_bf16);
                enc.set_buffer(0, &self.scratch.x_res, 0);
                enc.set_buffer(1, &lw.attn_norm, 0);
                enc.set_buffer(2, &self.scratch.x_norm, 0);
                enc.set_bytes(3, &norm_p);
                enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
            }

            match &lw.mixer {
                MetalTokenMixerWeights::Attention {
                    kv_layer_idx,
                    inv_freq_dev,
                    q_proj,
                    q_gate_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                } => {
                    let spec = self.config.layer_attn_spec(l);
                    let need_qkv_had = t_count == 1
                        && (linear_uses_hadamard(q_proj)
                            || q_gate_proj.as_ref().is_some_and(linear_uses_hadamard)
                            || linear_uses_hadamard(k_proj)
                            || v_proj.as_ref().is_some_and(linear_uses_hadamard));
                    let x_norm_had = need_qkv_had.then(|| {
                        encode_hadamard16_bf16(
                            enc,
                            &self.kernels,
                            &self.scratch.x_norm,
                            &self.scratch.x_had,
                            hidden,
                        );
                        &self.scratch.x_had
                    });
                    encode_linear_prehad(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        q_proj,
                        &self.scratch.x_norm,
                        x_norm_had,
                        0,
                        &self.scratch.q_buf,
                        &self.scratch.dummy,
                        t_count,
                        0,
                    );
                    if let Some(qg_proj) = q_gate_proj {
                        encode_linear_prehad(
                            enc,
                            &self.kernels,
                            &self.scratch.dummy,
                            qg_proj,
                            &self.scratch.x_norm,
                            x_norm_had,
                            0,
                            &self.scratch.q_gate_buf,
                            &self.scratch.dummy,
                            t_count,
                            0,
                        );
                    }
                    encode_linear_prehad(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        k_proj,
                        &self.scratch.x_norm,
                        x_norm_had,
                        0,
                        &self.scratch.k_buf,
                        &self.scratch.dummy,
                        t_count,
                        0,
                    );
                    if let Some(vp) = v_proj {
                        encode_linear_prehad(
                            enc,
                            &self.kernels,
                            &self.scratch.dummy,
                            vp,
                            &self.scratch.x_norm,
                            x_norm_had,
                            0,
                            &self.scratch.v_buf,
                            &self.scratch.dummy,
                            t_count,
                            0,
                        );
                    }

                    let flags = u32::from(self.config.rope_neox)
                        | (u32::from(self.config.has_v_norm) << 1)
                        | (u32::from(spec.k_eq_v) << 2)
                        | (u32::from(spec.proportional_rope) << 3);

                    let rotary_dim = (((spec.head_dim as f32) * spec.partial_rotary_factor)
                        .round() as u32)
                        .clamp(2, spec.head_dim)
                        & !1;
                    let kv_layer = &self.kv_pool.layers[*kv_layer_idx];
                    let qk_params = MslQkNormRopeParams {
                        t_count: t_count as u32,
                        num_heads: spec.num_heads,
                        num_kv_heads: spec.num_kv_heads,
                        head_dim: spec.head_dim,
                        rotary_dim,
                        pos_start: start_pos as u32,
                        flags,
                        has_q_bias: u32::from(q_bias.is_some()),
                        has_k_bias: u32::from(k_bias.is_some()),
                        has_v_bias: u32::from(v_bias.is_some()),
                        has_q_norm: u32::from(q_norm.is_some()),
                        has_k_norm: u32::from(k_norm.is_some()),
                        eps,
                        add_one,
                    };
                    enc.set_pipeline(&self.kernels.qk_norm_rope_paged_kv_append);
                    enc.set_buffer(0, &self.scratch.q_buf, 0);
                    enc.set_buffer(1, &self.scratch.k_buf, 0);
                    enc.set_buffer(2, &self.scratch.v_buf, 0);
                    enc.set_buffer(3, q_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                    enc.set_buffer(4, k_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                    enc.set_buffer(5, v_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
                    enc.set_buffer(6, q_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
                    enc.set_buffer(7, k_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
                    enc.set_buffer(8, inv_freq_dev, 0);
                    enc.set_buffer(9, pt_buf, 0);
                    enc.set_buffer(10, &kv_layer.k_pool, 0);
                    enc.set_buffer(11, &kv_layer.v_pool, 0);
                    enc.set_bytes(12, &qk_params);
                    let total_qk_heads = (spec.num_heads + 2 * spec.num_kv_heads) as usize;
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d(total_qk_heads, t_count),
                        tg_1d(256),
                    );

                    let attn_params = MslAttnParams {
                        t_count: t_count as u32,
                        num_heads: spec.num_heads,
                        num_kv_heads: spec.num_kv_heads,
                        head_dim: spec.head_dim,
                        pos_start: start_pos as u32,
                        sliding_window: spec.sliding_window.unwrap_or(0),
                        scale: self.config.attn_scale(l),
                        softcap: self.config.attn_logit_softcapping.unwrap_or(0.0),
                    };
                    let attn_pso = if t_count == 1 {
                        &self.kernels.paged_gqa_flash_decode
                    } else {
                        &self.kernels.paged_gqa_prefill_causal
                    };
                    enc.set_pipeline(attn_pso);
                    enc.set_buffer(0, &self.scratch.q_buf, 0);
                    enc.set_buffer(1, &kv_layer.k_pool, 0);
                    enc.set_buffer(2, &kv_layer.v_pool, 0);
                    enc.set_buffer(3, pt_buf, 0);
                    enc.set_buffer(4, &self.scratch.attn_out, 0);
                    enc.set_bytes(5, &attn_params);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d(spec.num_heads as usize, t_count),
                        tg_1d(256),
                    );

                    if q_gate_proj.is_some() {
                        let q_elems = t_count * ((spec.num_heads * spec.head_dim) as usize);
                        let sg_params = MslSoftcapParams {
                            n: q_elems as u32,
                            softcap: 0.0,
                        };
                        enc.set_pipeline(&self.kernels.mul_sigmoid_inplace_bf16);
                        enc.set_buffer(0, &self.scratch.attn_out, 0);
                        enc.set_buffer(1, &self.scratch.q_gate_buf, 0);
                        enc.set_bytes(2, &sg_params);
                        enc.dispatch_threadgroups(
                            MtlSize::grid_1d(q_elems.div_ceil(256)),
                            tg_1d(256),
                        );
                    }

                    let o_had = (t_count == 1 && linear_uses_hadamard(o_proj)).then(|| {
                        let cols = o_proj.cols() as usize;
                        encode_hadamard16_bf16(
                            enc,
                            &self.kernels,
                            &self.scratch.attn_out,
                            &self.scratch.x_had,
                            cols,
                        );
                        &self.scratch.x_had
                    });
                    encode_linear_prehad(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        o_proj,
                        &self.scratch.attn_out,
                        o_had,
                        0,
                        &self.scratch.branch_out,
                        &self.scratch.dummy,
                        t_count,
                        0,
                    );
                }
                MetalTokenMixerWeights::Gdn(gdn) => {
                    let Some(gdn_k) = self.gdn_kernels.as_ref() else {
                        unreachable!("GDN kernels must be compiled when GDN layers are present");
                    };
                    let gdn_st = &self.gdn_pool.slots[slot].layers[gdn.gdn_layer_idx];

                    let need_gdn_had = t_count == 1
                        && (linear_uses_hadamard(&gdn.in_proj_qkv)
                            || linear_uses_hadamard(&gdn.in_proj_z)
                            || linear_uses_hadamard(&gdn.in_proj_a)
                            || linear_uses_hadamard(&gdn.in_proj_b));
                    let x_norm_had = need_gdn_had.then(|| {
                        encode_hadamard16_bf16(
                            enc,
                            &self.kernels,
                            &self.scratch.x_norm,
                            &self.scratch.x_had,
                            hidden,
                        );
                        &self.scratch.x_had
                    });
                    encode_linear_prehad(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        &gdn.in_proj_qkv,
                        &self.scratch.x_norm,
                        x_norm_had,
                        0,
                        &self.scratch.gdn_qkv,
                        &self.scratch.dummy,
                        t_count,
                        0,
                    );
                    encode_linear_prehad(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        &gdn.in_proj_z,
                        &self.scratch.x_norm,
                        x_norm_had,
                        0,
                        &self.scratch.gdn_z,
                        &self.scratch.dummy,
                        t_count,
                        0,
                    );
                    encode_linear_prehad(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        &gdn.in_proj_a,
                        &self.scratch.x_norm,
                        x_norm_had,
                        0,
                        &self.scratch.gdn_a,
                        &self.scratch.dummy,
                        t_count,
                        0,
                    );
                    encode_linear_prehad(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        &gdn.in_proj_b,
                        &self.scratch.x_norm,
                        x_norm_had,
                        0,
                        &self.scratch.gdn_b,
                        &self.scratch.dummy,
                        t_count,
                        0,
                    );

                    let conv_p = MslQwen4GdnConvParams {
                        t_count: t_count as u32,
                        d_tot: gdn.conv_channels,
                        write_in_place: 1,
                        _pad0: 0,
                    };
                    enc.set_pipeline(&gdn_k.conv4_silu);
                    enc.set_buffer(0, &self.scratch.gdn_qkv, 0);
                    enc.set_buffer(1, &gdn.conv1d_w, 0);
                    enc.set_buffer(2, &gdn_st.conv_state, 0);
                    enc.set_bytes(3, &conv_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_1d((gdn.conv_channels as usize).div_ceil(256)),
                        tg_1d(256),
                    );

                    let rec_p = MslQwen4GdnRecParams {
                        t_count: t_count as u32,
                        qk_heads: gdn.qk_heads,
                        v_heads: gdn.v_heads,
                        head_dim: gdn.head_dim,
                        write_in_place: 1,
                        tiled_heads: u32::from(self.config.gdn_tiled_heads),
                    };
                    enc.set_pipeline(&gdn_k.recurrent_fp32);
                    enc.set_buffer(0, &self.scratch.gdn_qkv, 0);
                    enc.set_buffer(1, &self.scratch.gdn_a, 0);
                    enc.set_buffer(2, &self.scratch.gdn_b, 0);
                    enc.set_buffer(3, &gdn.dt_bias, 0);
                    enc.set_buffer(4, &gdn.a_log, 0);
                    enc.set_buffer(5, &gdn_st.s_state, 0);
                    enc.set_buffer(6, &self.scratch.gdn_y, 0);
                    enc.set_bytes(7, &rec_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_2d(gdn.v_heads as usize, gdn.head_dim as usize),
                        tg_1d(32),
                    );

                    let norm_p = MslQwen4GdnOutNormParams {
                        t_count: t_count as u32,
                        v_heads: gdn.v_heads,
                        head_dim: gdn.head_dim,
                        eps,
                    };
                    enc.set_pipeline(&gdn_k.out_norm_sigmoid);
                    enc.set_buffer(0, &self.scratch.gdn_y, 0);
                    enc.set_buffer(1, &self.scratch.gdn_z, 0);
                    enc.set_buffer(2, &gdn.norm_w, 0);
                    enc.set_buffer(3, &self.scratch.gdn_y, 0);
                    enc.set_bytes(4, &norm_p);
                    enc.dispatch_threadgroups(
                        MtlSize::grid_1d(t_count * (gdn.v_heads as usize)),
                        tg_1d(256),
                    );

                    let out_had = (t_count == 1 && linear_uses_hadamard(&gdn.out_proj)).then(|| {
                        let cols = gdn.out_proj.cols() as usize;
                        encode_hadamard16_bf16(
                            enc,
                            &self.kernels,
                            &self.scratch.gdn_y,
                            &self.scratch.x_had,
                            cols,
                        );
                        &self.scratch.x_had
                    });
                    encode_linear_prehad(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        &gdn.out_proj,
                        &self.scratch.gdn_y,
                        out_had,
                        0,
                        &self.scratch.branch_out,
                        &self.scratch.dummy,
                        t_count,
                        0,
                    );
                }
            }

            if let Some(post_attn_w) = &lw.post_attn_norm {
                let pnorm = MslNormParams {
                    t_count: t_count as u32,
                    h_dim: hidden as u32,
                    has_weight: 1,
                    has_next: 1,
                    has_next_weight: 1,
                    eps,
                    add_one,
                    layer_scalar: 1.0,
                };
                enc.set_pipeline(&self.kernels.post_norm_residual_pre_norm_bf16);
                enc.set_buffer(0, &self.scratch.x_res, 0);
                enc.set_buffer(1, &self.scratch.branch_out, 0);
                enc.set_buffer(2, post_attn_w, 0);
                enc.set_buffer(3, &lw.ffn_norm, 0);
                enc.set_buffer(4, &self.scratch.x_norm, 0);
                enc.set_bytes(5, &pnorm);
                enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
            } else {
                let rnorm = MslNormParams {
                    t_count: t_count as u32,
                    h_dim: hidden as u32,
                    has_weight: 0,
                    has_next: 1,
                    has_next_weight: 1,
                    eps,
                    add_one,
                    layer_scalar: 1.0,
                };
                enc.set_pipeline(&self.kernels.residual_add_rmsnorm_bf16);
                enc.set_buffer(0, &self.scratch.x_res, 0);
                enc.set_buffer(1, &self.scratch.branch_out, 0);
                enc.set_buffer(2, &lw.ffn_norm, 0);
                enc.set_buffer(3, &self.scratch.x_norm, 0);
                enc.set_bytes(4, &rnorm);
                enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
            }

            match &lw.ffn {
                MetalFfnWeights::Dense { gate_up, down } => {
                    let gu_had = (t_count == 1 && gated_pair_uses_hadamard(gate_up)).then(|| {
                        encode_hadamard16_bf16(
                            enc,
                            &self.kernels,
                            &self.scratch.x_norm,
                            &self.scratch.x_had,
                            hidden,
                        );
                        &self.scratch.x_had
                    });
                    encode_gated_pair_prehad(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        gate_up,
                        &self.scratch.x_norm,
                        gu_had,
                        &self.scratch.ffn_h,
                        t_count,
                        gated_epilogue,
                    );
                    let dn_had = (t_count == 1 && linear_uses_hadamard(down)).then(|| {
                        let cols = down.cols() as usize;
                        encode_hadamard16_bf16(
                            enc,
                            &self.kernels,
                            &self.scratch.ffn_h,
                            &self.scratch.x_had,
                            cols,
                        );
                        &self.scratch.x_had
                    });
                    encode_linear_prehad(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        down,
                        &self.scratch.ffn_h,
                        dn_had,
                        0,
                        &self.scratch.branch_out,
                        &self.scratch.dummy,
                        t_count,
                        0,
                    );
                }
                MetalFfnWeights::Moe(moe) => {
                    encode_moe_ffn(
                        enc,
                        &self.kernels,
                        moe,
                        &self.scratch,
                        hidden,
                        t_count,
                        act_kind,
                    );
                }
            }

            let next_w = if l + 1 < num_layers {
                &self.weights.layers[l + 1].attn_norm
            } else {
                &self.weights.final_norm
            };
            if let Some(post_ffn_w) = &lw.post_ffn_norm {
                let pnorm = MslNormParams {
                    t_count: t_count as u32,
                    h_dim: hidden as u32,
                    has_weight: 1,
                    has_next: 1,
                    has_next_weight: 1,
                    eps,
                    add_one,
                    layer_scalar: lw.layer_scalar,
                };
                enc.set_pipeline(&self.kernels.post_norm_residual_pre_norm_bf16);
                enc.set_buffer(0, &self.scratch.x_res, 0);
                enc.set_buffer(1, &self.scratch.branch_out, 0);
                enc.set_buffer(2, post_ffn_w, 0);
                enc.set_buffer(3, next_w, 0);
                enc.set_buffer(4, &self.scratch.x_norm, 0);
                enc.set_bytes(5, &pnorm);
                enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
            } else {
                let rnorm = MslNormParams {
                    t_count: t_count as u32,
                    h_dim: hidden as u32,
                    has_weight: 0,
                    has_next: 1,
                    has_next_weight: 1,
                    eps,
                    add_one,
                    layer_scalar: lw.layer_scalar,
                };
                enc.set_pipeline(&self.kernels.residual_add_rmsnorm_bf16);
                enc.set_buffer(0, &self.scratch.x_res, 0);
                enc.set_buffer(1, &self.scratch.branch_out, 0);
                enc.set_buffer(2, next_w, 0);
                enc.set_buffer(3, &self.scratch.x_norm, 0);
                enc.set_bytes(4, &rnorm);
                enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lm_head_logits(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    lm_head: &MetalLinear,
    h_buf: &MetalBuffer,
    h_off: usize,
    out_logits: &MetalBuffer,
    t_count: usize,
    vocab: usize,
    hidden: usize,
    softcap: f32,
) {
    let grid = MtlSize::grid_2d(vocab.div_ceil(8), t_count);
    match lm_head {
        MetalLinear::Bf16 { w, .. } => {
            let params = MslLmHeadParams {
                t_count: t_count as u32,
                vocab: vocab as u32,
                h_dim: hidden as u32,
                n_parts: 0,
                k_top: 0,
                use_hadamard: 0,
                softcap,
                tensor_scale: 1.0,
            };
            enc.set_pipeline(&kernels.lm_head_logits_bf16);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, out_logits, 0);
            enc.set_bytes(3, &params);
            enc.dispatch_threadgroups(grid, tg_1d(256));
        }
        MetalLinear::Fp8 { w, scales, .. } => {
            let params = MslLmHeadParams {
                t_count: t_count as u32,
                vocab: vocab as u32,
                h_dim: hidden as u32,
                n_parts: 0,
                k_top: 0,
                use_hadamard: 0,
                softcap,
                tensor_scale: 1.0,
            };
            enc.set_pipeline(&kernels.lm_head_logits_fp8);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, out_logits, 0);
            enc.set_bytes(4, &params);
            enc.dispatch_threadgroups(grid, tg_1d(256));
        }
        MetalLinear::Nvfp4 {
            packed,
            scales,
            scale2_host,
            use_hadamard,
            ..
        } => {
            let params = MslLmHeadParams {
                t_count: t_count as u32,
                vocab: vocab as u32,
                h_dim: hidden as u32,
                n_parts: 0,
                k_top: 0,
                use_hadamard: *use_hadamard,
                softcap,
                tensor_scale: *scale2_host,
            };
            enc.set_pipeline(&kernels.lm_head_logits_nvfp4);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, packed, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, out_logits, 0);
            enc.set_bytes(4, &params);
            enc.dispatch_threadgroups(grid, tg_1d(256));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_lm_head_topk(
    enc: &mut MetalComputeEncoder<'_>,
    kernels: &MetalKernels,
    lm_head: &MetalLinear,
    h_buf: &MetalBuffer,
    h_off: usize,
    part_scores: &MetalBuffer,
    part_ids: &MetalBuffer,
    out_scores: &MetalBuffer,
    out_ids: &MetalBuffer,
    t_count: usize,
    vocab: usize,
    hidden: usize,
    n_parts: usize,
    k_top: usize,
    softcap: f32,
) {
    let stage1_grid = MtlSize::grid_2d(n_parts, t_count);
    match lm_head {
        MetalLinear::Bf16 { w, .. } => {
            let params = MslLmHeadParams {
                t_count: t_count as u32,
                vocab: vocab as u32,
                h_dim: hidden as u32,
                n_parts: n_parts as u32,
                k_top: k_top as u32,
                use_hadamard: 0,
                softcap,
                tensor_scale: 1.0,
            };
            enc.set_pipeline(&kernels.lm_head_topk_stage1_bf16);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, part_scores, 0);
            enc.set_buffer(3, part_ids, 0);
            enc.set_bytes(4, &params);
            enc.dispatch_threadgroups(stage1_grid, tg_1d(256));
        }
        MetalLinear::Fp8 { w, scales, .. } => {
            let params = MslLmHeadParams {
                t_count: t_count as u32,
                vocab: vocab as u32,
                h_dim: hidden as u32,
                n_parts: n_parts as u32,
                k_top: k_top as u32,
                use_hadamard: 0,
                softcap,
                tensor_scale: 1.0,
            };
            enc.set_pipeline(&kernels.lm_head_topk_stage1_fp8);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, w, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, part_scores, 0);
            enc.set_buffer(4, part_ids, 0);
            enc.set_bytes(5, &params);
            enc.dispatch_threadgroups(stage1_grid, tg_1d(256));
        }
        MetalLinear::Nvfp4 {
            packed,
            scales,
            scale2_host,
            use_hadamard,
            ..
        } => {
            let params = MslLmHeadParams {
                t_count: t_count as u32,
                vocab: vocab as u32,
                h_dim: hidden as u32,
                n_parts: n_parts as u32,
                k_top: k_top as u32,
                use_hadamard: *use_hadamard,
                softcap,
                tensor_scale: *scale2_host,
            };
            enc.set_pipeline(&kernels.lm_head_topk_stage1_nvfp4);
            enc.set_buffer(0, h_buf, h_off);
            enc.set_buffer(1, packed, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, part_scores, 0);
            enc.set_buffer(4, part_ids, 0);
            enc.set_bytes(5, &params);
            enc.dispatch_threadgroups(stage1_grid, tg_1d(256));
        }
    }

    let red_params = MslLmHeadParams {
        t_count: t_count as u32,
        vocab: vocab as u32,
        h_dim: hidden as u32,
        n_parts: n_parts as u32,
        k_top: k_top as u32,
        use_hadamard: 0,
        softcap,
        tensor_scale: 1.0,
    };
    enc.set_pipeline(&kernels.lm_head_topk_reduce);
    enc.set_buffer(0, part_scores, 0);
    enc.set_buffer(1, part_ids, 0);
    enc.set_buffer(2, out_scores, 0);
    enc.set_buffer(3, out_ids, 0);
    enc.set_bytes(4, &red_params);
    enc.dispatch_threadgroups(MtlSize::grid_1d(t_count), tg_1d(256));
}

impl UnifiedMetalEngine {
    fn compute_logits_rows(&mut self, t_count: usize, start_row: usize) -> Result<Vec<f32>, RuntimeError> {
        let hidden = self.config.hidden_size as usize;
        let vocab = self.config.vocab_size as usize;
        let x_off = start_row * hidden * 2;
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);

        let mut cmd = self.ctx.command_buffer()?;
        {
            let mut enc = cmd.compute_encoder()?;
            encode_lm_head_logits(
                &mut enc,
                &self.kernels,
                &self.weights.lm_head,
                &self.scratch.x_norm,
                x_off,
                &self.scratch.lm_logits_dev,
                t_count,
                vocab,
                hidden,
                softcap,
            );
            enc.end();
        }
        cmd.commit_and_wait()?;

        let mut logits = vec![0.0f32; t_count * vocab];
        self.scratch.lm_logits_dev.read_pod(0, &mut logits)?;
        Ok(logits)
    }

    fn compute_topk_rows(
        &mut self,
        t_count: usize,
        start_row: usize,
        k_top: usize,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        let hidden = self.config.hidden_size as usize;
        let vocab = self.config.vocab_size as usize;
        let k_top = k_top.clamp(1, METAL_TOPK_CANDIDATES).min(vocab);
        let n_parts = vocab.div_ceil(8).clamp(1, METAL_TOPK_PARTS_CAP);
        let x_off = start_row * hidden * 2;
        let softcap = self.config.final_logit_softcapping.unwrap_or(0.0);

        let mut cmd = self.ctx.command_buffer()?;
        {
            let mut enc = cmd.compute_encoder()?;
            encode_lm_head_topk(
                &mut enc,
                &self.kernels,
                &self.weights.lm_head,
                &self.scratch.x_norm,
                x_off,
                &self.scratch.lm_topk_part_scores,
                &self.scratch.lm_topk_part_ids,
                &self.scratch.lm_topk_out_scores,
                &self.scratch.lm_topk_out_ids,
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

        let mut scores = vec![0.0f32; t_count * k_top];
        let mut ids = vec![0u32; t_count * k_top];
        self.scratch.lm_topk_out_scores.read_pod(0, &mut scores)?;
        self.scratch.lm_topk_out_ids.read_pod(0, &mut ids)?;
        Ok((scores, ids))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BackendPreference;
    use crate::engine::LoadedModel;
    use crate::unified::UnifiedQuantPref;
    use athanor_ir::model::GgufMetaValue;
    use athanor_ir::vram::{HardwareProbe, SyntheticHardwareProbe};
    use athanor_quant::{GgmlType, GgufArchive, probe_metal_device, write_gguf_file};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn det_f32_vec(len: usize, seed: &mut u64, scale: f32, bias: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((*seed >> 33) as f32) / ((1u64 << 31) as f32) - 0.5;
            out.push(u * scale + bias);
        }
        out
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xd = x as f64;
            let yd = y as f64;
            dot += xd * yd;
            na += xd * xd;
            nb += yd * yd;
        }
        let denom = (na.sqrt() * nb.sqrt()).max(1e-12);
        (dot / denom) as f32
    }

    #[test]
    fn qwen35_synthetic_gdn_and_gated_attention_cpu_vs_metal_parity() {
        if probe_metal_device(0).is_none() {
            return;
        }
        let hidden = 64u64;
        let inter = 128u64;
        let vocab = 256u64;
        let num_heads = 4u64;
        let num_kv_heads = 2u64;
        let head_dim = 32u64;
        let qk_heads = 2u64;
        let v_heads = 4u64;
        let state_dim = 16u64;
        let conv_ch = (2 * qk_heads + v_heads) * state_dim;
        let v_dim = v_heads * state_dim;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let kv = vec![
            ("general.architecture", GgufMetaValue::String("qwen35".into())),
            ("qwen35.block_count", GgufMetaValue::U32(5)),
            ("qwen35.nextn_predict_layers", GgufMetaValue::U32(1)),
            ("qwen35.embedding_length", GgufMetaValue::U32(hidden as u32)),
            ("qwen35.feed_forward_length", GgufMetaValue::U32(inter as u32)),
            ("qwen35.attention.head_count", GgufMetaValue::U32(num_heads as u32)),
            ("qwen35.attention.head_count_kv", GgufMetaValue::U32(num_kv_heads as u32)),
            ("qwen35.attention.key_length", GgufMetaValue::U32(head_dim as u32)),
            ("qwen35.rope.dimension_count", GgufMetaValue::U32(8)),
            ("qwen35.rope.freq_base", GgufMetaValue::F32(10_000.0)),
            ("qwen35.attention.layer_norm_rms_epsilon", GgufMetaValue::F32(1e-6)),
            ("qwen35.full_attention_interval", GgufMetaValue::U32(4)),
            ("qwen35.ssm.conv_kernel", GgufMetaValue::U32(4)),
            ("qwen35.ssm.state_size", GgufMetaValue::U32(state_dim as u32)),
            ("qwen35.ssm.group_count", GgufMetaValue::U32(qk_heads as u32)),
            ("qwen35.ssm.time_step_rank", GgufMetaValue::U32(v_heads as u32)),
            ("qwen35.vocab_size", GgufMetaValue::U32(vocab as u32)),
        ];

        let mut seed = 0x5135_2026_u64;
        let mut raw_tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
        let push_f32 = |raw: &mut Vec<(String, Vec<u64>, Vec<u8>)>,
                        s: &mut u64,
                        name: String,
                        shape: Vec<u64>,
                        scale: f32,
                        bias: f32| {
            let count: usize = shape.iter().map(|&d| d as usize).product();
            let vals = det_f32_vec(count, s, scale, bias);
            let bytes = bytemuck::cast_slice(&vals).to_vec();
            raw.push((name, shape, bytes));
        };

        push_f32(
            &mut raw_tensors,
            &mut seed,
            "token_embd.weight".into(),
            vec![hidden, vocab],
            0.5,
            0.0,
        );
        push_f32(
            &mut raw_tensors,
            &mut seed,
            "output_norm.weight".into(),
            vec![hidden],
            0.1,
            1.0,
        );
        push_f32(
            &mut raw_tensors,
            &mut seed,
            "output.weight".into(),
            vec![hidden, vocab],
            0.25,
            0.0,
        );

        for l in 0..4usize {
            push_f32(
                &mut raw_tensors,
                &mut seed,
                format!("blk.{l}.attn_norm.weight"),
                vec![hidden],
                0.1,
                1.0,
            );
            push_f32(
                &mut raw_tensors,
                &mut seed,
                format!("blk.{l}.ffn_norm.weight"),
                vec![hidden],
                0.1,
                1.0,
            );
            if l < 3 {
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_qkv.weight"),
                    vec![hidden, conv_ch],
                    0.2,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_gate.weight"),
                    vec![hidden, v_dim],
                    0.2,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.ssm_alpha.weight"),
                    vec![hidden, v_heads],
                    0.15,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.ssm_beta.weight"),
                    vec![hidden, v_heads],
                    0.15,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.ssm_conv1d.weight"),
                    vec![4, conv_ch],
                    0.2,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.ssm_dt.bias"),
                    vec![v_heads],
                    0.1,
                    0.05,
                );
                let neg_a = [-0.04f32, -0.09, -0.15, -0.25];
                raw_tensors.push((
                    format!("blk.{l}.ssm_a"),
                    vec![v_heads],
                    bytemuck::cast_slice(&neg_a).to_vec(),
                ));
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.ssm_norm.weight"),
                    vec![state_dim],
                    0.1,
                    1.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.ssm_out.weight"),
                    vec![v_dim, hidden],
                    0.2,
                    0.0,
                );
            } else {
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_q.weight"),
                    vec![hidden, q_dim * 2],
                    0.2,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_k.weight"),
                    vec![hidden, kv_dim],
                    0.2,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_v.weight"),
                    vec![hidden, kv_dim],
                    0.2,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_output.weight"),
                    vec![q_dim, hidden],
                    0.2,
                    0.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_q_norm.weight"),
                    vec![head_dim],
                    0.1,
                    1.0,
                );
                push_f32(
                    &mut raw_tensors,
                    &mut seed,
                    format!("blk.{l}.attn_k_norm.weight"),
                    vec![head_dim],
                    0.1,
                    1.0,
                );
            }
            push_f32(
                &mut raw_tensors,
                &mut seed,
                format!("blk.{l}.ffn_gate.weight"),
                vec![hidden, inter],
                0.2,
                0.0,
            );
            push_f32(
                &mut raw_tensors,
                &mut seed,
                format!("blk.{l}.ffn_up.weight"),
                vec![hidden, inter],
                0.2,
                0.0,
            );
            push_f32(
                &mut raw_tensors,
                &mut seed,
                format!("blk.{l}.ffn_down.weight"),
                vec![inter, hidden],
                0.2,
                0.0,
            );
        }

        let entries: Vec<(&str, GgmlType, &[u64], &[u8])> = raw_tensors
            .iter()
            .map(|(n, s, b)| (n.as_str(), GgmlType::F32, s.as_slice(), b.as_slice()))
            .collect();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_path = std::env::temp_dir().join(format!(
            "athanor_qwen35_parity_{}_{}.gguf",
            std::process::id(),
            nanos
        ));
        write_gguf_file(&tmp_path, &kv, &entries).unwrap();
        let gguf = GgufArchive::open(&tmp_path).unwrap();
        std::fs::remove_file(&tmp_path).unwrap();

        let cfg = gguf.model_config().expect("qwen35 config").clone();
        assert_eq!(cfg.num_layers, 4);
        assert_eq!(cfg.gdn_layer_count(), 3);
        assert_eq!(cfg.kv_layer_count(), 1);

        let hw = SyntheticHardwareProbe::with_single_card(0, 8, (0, 0))
            .probe()
            .unwrap();
        let opts = UnifiedOptions {
            quant: UnifiedQuantPref::Bf16,
            max_slots: 1,
            max_seq_len: 128,
            ..UnifiedOptions::default()
        };

        let mut cpu_model = LoadedModel::load_from_source_with_options(
            &gguf,
            Some(cfg.clone()),
            None,
            &hw,
            BackendPreference::Cpu,
            opts.clone(),
        )
        .unwrap();
        let mut metal_eng = UnifiedMetalEngine::open_from_source(&gguf, cfg, opts).unwrap();

        let prompt = [3u32, 17, 42, 91, 128, 205];
        let cpu_step0 = cpu_model.prefill(0, &prompt).unwrap();
        let (mtl_t0, mtl_l0) = metal_eng.prefill_with_logits(0, &prompt).unwrap();
        assert_eq!(cpu_step0.next_token, mtl_t0, "prefill greedy token mismatch");
        let cos0 = cosine_sim(&cpu_step0.logits, &mtl_l0);
        assert!(cos0 >= 0.999, "prefill logits cosine {cos0} < 0.999");

        let mut prev_tok = cpu_step0.next_token;
        let mut mtl_logits = vec![0.0f32; vocab as usize];
        for step in 0..4 {
            let cpu_step = cpu_model.decode_step(0, prev_tok).unwrap();
            let mtl_tok = metal_eng.decode_step_into(0, prev_tok, &mut mtl_logits).unwrap();
            assert_eq!(
                cpu_step.next_token, mtl_tok,
                "decode step {step} greedy token mismatch"
            );
            let cos = cosine_sim(&cpu_step.logits, &mtl_logits);
            assert!(cos >= 0.999, "decode step {step} cosine {cos} < 0.999");
            prev_tok = cpu_step.next_token;
        }
    }
}
