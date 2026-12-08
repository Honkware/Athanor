use crate::engine::RuntimeError;
use crate::loop_guard::{GuardAction, LoopGuard};
use crate::metal::{
    MetalExperts, MetalFfnWeights, MetalGatedPair, MetalKernels, MetalLinear, MetalMoeWeights,
    MetalUnifiedWeights, load_metal_unified_weights, resolve_auto_quant_metal,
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
};
use athanor_quant::{
    MetalBuffer, MetalComputeEncoder, MetalContext, MtlSize, QuantError, TensorSource, Tokenizer,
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

pub struct MetalScratch {
    pub dummy: MetalBuffer,
    pub tok_dev: MetalBuffer,
    pub x_res: MetalBuffer,
    pub x_norm: MetalBuffer,
    pub q_buf: MetalBuffer,
    pub k_buf: MetalBuffer,
    pub v_buf: MetalBuffer,
    pub attn_out: MetalBuffer,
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
        for l in 0..cfg.layer_kinds.len() {
            let spec = cfg.layer_attn_spec(l);
            max_q_dim = max_q_dim.max((spec.num_heads * spec.head_dim) as usize);
            max_kv_dim = max_kv_dim.max((spec.num_kv_heads * spec.head_dim) as usize);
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

        let dummy = ctx.alloc_zeroed(16)?;
        let tok_dev = ctx.alloc_zeroed(t * 4)?;
        let x_res = ctx.alloc_zeroed(t * hidden * 2)?;
        let x_norm = ctx.alloc_zeroed(t * hidden * 2)?;
        let q_buf = ctx.alloc_zeroed(t * max_q_dim * 2)?;
        let k_buf = ctx.alloc_zeroed(t * max_kv_dim * 2)?;
        let v_buf = ctx.alloc_zeroed(t * max_kv_dim * 2)?;
        let attn_out = ctx.alloc_zeroed(t * max_q_dim * 2)?;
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
            + q_buf.bytes
            + k_buf.bytes
            + v_buf.bytes
            + attn_out.bytes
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
            q_buf,
            k_buf,
            v_buf,
            attn_out,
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
            let pso = if t_count == 1 {
                &kernels.gemv_nvfp4
            } else {
                &kernels.linear_nvfp4
            };
            let params = MslLinearParams {
                t_count: t_u,
                rows,
                cols,
                epilogue,
                use_hadamard: *use_hadamard,
                _pad0: 0,
            };
            enc.set_pipeline(pso);
            enc.set_buffer(0, x, x_offset);
            enc.set_buffer(1, packed, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, scale2, 0);
            enc.set_buffer(4, out_bf16, 0);
            enc.set_buffer(5, out_f32, 0);
            enc.set_bytes(6, &params);
            enc.dispatch_threadgroups(grid, tg_1d(256));
        }
    }
    let _ = dummy;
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
            let pso = if t_count == 1 {
                &kernels.gemv_nvfp4
            } else {
                &kernels.linear_nvfp4
            };
            let params = MslLinearParams {
                t_count: t_u,
                rows: inter,
                cols,
                epilogue,
                use_hadamard: *use_hadamard,
                _pad0: 0,
            };
            enc.set_pipeline(pso);
            enc.set_buffer(0, x, 0);
            enc.set_buffer(1, packed, 0);
            enc.set_buffer(2, scales, 0);
            enc.set_buffer(3, scale2, 0);
            enc.set_buffer(4, out_bf16, 0);
            enc.set_buffer(5, dummy, 0);
            enc.set_bytes(6, &params);
            enc.dispatch_threadgroups(grid, tg_1d(256));
        }
    }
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
        encode_gated_pair(
            enc,
            kernels,
            &scratch.dummy,
            sh_gu,
            &scratch.x_norm,
            &scratch.ffn_h,
            t_count,
            epilogue,
        );
        encode_linear(
            enc,
            kernels,
            &scratch.dummy,
            sh_dn,
            &scratch.ffn_h,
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
    pub config: ModelConfig,
    pub opts: UnifiedOptions,
    pub quant_mode: DenseQuantMode,
    pub weights: MetalUnifiedWeights,
    pub kv_pool: MetalPagedKvPool,
    pub kv_mgr: SlotPageTable,
    pub scratch: MetalScratch,
}

impl UnifiedMetalEngine {
    pub fn open_from_source(
        source: &dyn TensorSource,
        cfg: ModelConfig,
        opts: UnifiedOptions,
    ) -> Result<Self, RuntimeError> {
        if cfg.gdn_layer_count() > 0 || cfg.is_qwen4_moe() {
            return Err(RuntimeError::InvalidArgument(
                "UnifiedMetalEngine supports standard attention + MoE architectures only (Qwen4 GDN/PLE is Stage 2)".into(),
            ));
        }

        let ordinal = opts.device_ordinal.max(0) as usize;
        let ctx = MetalContext::open(ordinal)?;
        let kernels = MetalKernels::compile_and_load(&ctx)?;
        let working_set = ctx.info.recommended_max_working_set_bytes;
        let quant_mode = resolve_auto_quant_metal(&cfg, &opts, working_set);

        let weights = load_metal_unified_weights(source, &cfg, &ctx, quant_mode)?;
        let scratch = MetalScratch::allocate(&ctx, &cfg, weights.max_ffn_cols)?;

        let max_slots = opts.max_slots.max(1);
        let max_pages_per_slot = opts.max_seq_len.div_ceil(UNIFIED_KV_PAGE_TOKENS).max(1);
        let desired_pages = max_slots * max_pages_per_slot;

        let per_page_bytes = estimate_kv_cache_bytes(&cfg, UNIFIED_KV_PAGE_TOKENS).max(1) as usize;
        let headroom = (working_set as usize / 8).max(256 << 20);
        let avail_kv = (working_set as usize)
            .saturating_sub(weights.total_bytes + scratch.total_bytes + headroom);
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
        let kv_mgr = SlotPageTable::new(max_slots, total_pages, max_pages_per_slot)?;

        Ok(Self {
            ctx,
            kernels,
            config: cfg,
            opts,
            quant_mode,
            weights,
            kv_pool,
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
        self.kv_mgr.reset_slot(slot)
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
        self.kv_mgr.reset_slot(0)?;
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
        let vram_used =
            self.weights.total_bytes + self.kv_pool.total_bytes + self.scratch.total_bytes;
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
        let mut cursor = matched;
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

            let spec = self.config.layer_attn_spec(l);
            encode_linear(
                enc,
                &self.kernels,
                &self.scratch.dummy,
                &lw.q_proj,
                &self.scratch.x_norm,
                0,
                &self.scratch.q_buf,
                &self.scratch.dummy,
                t_count,
                0,
            );
            encode_linear(
                enc,
                &self.kernels,
                &self.scratch.dummy,
                &lw.k_proj,
                &self.scratch.x_norm,
                0,
                &self.scratch.k_buf,
                &self.scratch.dummy,
                t_count,
                0,
            );
            if let Some(vp) = &lw.v_proj {
                encode_linear(
                    enc,
                    &self.kernels,
                    &self.scratch.dummy,
                    vp,
                    &self.scratch.x_norm,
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

            let rotary_dim = (((spec.head_dim as f32) * spec.partial_rotary_factor).round()
                as u32)
                .clamp(2, spec.head_dim)
                & !1;
            let kv_layer = &self.kv_pool.layers[l];
            let qk_params = MslQkNormRopeParams {
                t_count: t_count as u32,
                num_heads: spec.num_heads,
                num_kv_heads: spec.num_kv_heads,
                head_dim: spec.head_dim,
                rotary_dim,
                pos_start: start_pos as u32,
                flags,
                has_q_bias: u32::from(lw.q_bias.is_some()),
                has_k_bias: u32::from(lw.k_bias.is_some()),
                has_v_bias: u32::from(lw.v_bias.is_some()),
                has_q_norm: u32::from(lw.q_norm.is_some()),
                has_k_norm: u32::from(lw.k_norm.is_some()),
                eps,
                add_one,
            };
            enc.set_pipeline(&self.kernels.qk_norm_rope_paged_kv_append);
            enc.set_buffer(0, &self.scratch.q_buf, 0);
            enc.set_buffer(1, &self.scratch.k_buf, 0);
            enc.set_buffer(2, &self.scratch.v_buf, 0);
            enc.set_buffer(3, lw.q_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
            enc.set_buffer(4, lw.k_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
            enc.set_buffer(5, lw.v_bias.as_ref().unwrap_or(&self.scratch.dummy), 0);
            enc.set_buffer(6, lw.q_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
            enc.set_buffer(7, lw.k_norm.as_ref().unwrap_or(&self.scratch.dummy), 0);
            enc.set_buffer(8, &lw.inv_freq_dev, 0);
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

            encode_linear(
                enc,
                &self.kernels,
                &self.scratch.dummy,
                &lw.o_proj,
                &self.scratch.attn_out,
                0,
                &self.scratch.branch_out,
                &self.scratch.dummy,
                t_count,
                0,
            );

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
                    encode_gated_pair(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        gate_up,
                        &self.scratch.x_norm,
                        &self.scratch.ffn_h,
                        t_count,
                        gated_epilogue,
                    );
                    encode_linear(
                        enc,
                        &self.kernels,
                        &self.scratch.dummy,
                        down,
                        &self.scratch.ffn_h,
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
