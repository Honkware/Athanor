use crate::engine::RuntimeError;
use crate::loop_guard::{GuardAction, LoopGuard};
use crate::qwen4::{QuantLinear, Qwen4Profile, Qwen4RunStats};
use crate::sampling::{
    SamplingParams, sample_logits, sample_logits_with_bias, sample_topk_candidates,
};
use crate::unified::kv_cache::{GpuPagedKvPool, SlotPageTable, UNIFIED_KV_PAGE_TOKENS};
use crate::unified::weights::{
    UnifiedExperts, UnifiedFfnWeights, UnifiedGatedPair, UnifiedMoeWeights, UnifiedWeights,
    load_unified_weights,
};
use crate::unified::{UnifiedKernels, UnifiedOptions, resolve_auto_quant};
use athanor_ir::model::{ActivationKind, ModelConfig};
use athanor_quant::ptx::LinearEpilogue;
use athanor_quant::{
    CudaBuffer, CudaDriverContext, CudaGraphExec, CudaStream, PtxTarget, QuantError, TensorSource,
    Tokenizer,
};
use athanor_sched::spec::SplitMix64;
use athanor_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

const UNIFIED_T_CHUNK: usize = 16;
const UNIFIED_KV_SPLITS: usize = 16;
const UNIFIED_MAX_TOPK_PARTS: usize = 256;
const UNIFIED_MAX_GPU_TOPK: usize = 128;

pub struct UnifiedScratch {
    pub tok_dev: CudaBuffer,
    pub x_res: CudaBuffer,
    pub x_norm: CudaBuffer,
    pub q_buf: CudaBuffer,
    pub k_buf: CudaBuffer,
    pub v_buf: CudaBuffer,
    pub attn_out: CudaBuffer,
    pub branch_out: CudaBuffer,
    pub ffn_h: CudaBuffer,
    pub router_logits: CudaBuffer,
    pub topk_ids: CudaBuffer,
    pub topk_weights: CudaBuffer,
    pub shared_scale: CudaBuffer,
    pub uniq_ids: CudaBuffer,
    pub tok_mask: CudaBuffer,
    pub tok_weights: CudaBuffer,
    pub tok_kslots: CudaBuffer,
    pub uniq_count: CudaBuffer,
    pub moe_h: CudaBuffer,
    pub shared_h: CudaBuffer,
    pub shared_y: CudaBuffer,
    pub y_accum: CudaBuffer,
    pub splitk_o: CudaBuffer,
    pub splitk_m: CudaBuffer,
    pub splitk_l: CudaBuffer,
    pub lm_best_packed: CudaBuffer,
    pub lm_argmax_out: CudaBuffer,
    pub lm_topk_part_scores: CudaBuffer,
    pub lm_topk_part_ids: CudaBuffer,
    pub lm_topk_out_scores: CudaBuffer,
    pub lm_topk_out_ids: CudaBuffer,
    pub lm_logits_dev: CudaBuffer,
    pub total_vram_bytes: usize,
}

impl UnifiedScratch {
    pub fn allocate(
        ctx: &CudaDriverContext,
        stream: &CudaStream,
        cfg: &ModelConfig,
    ) -> Result<Self, QuantError> {
        let hidden = (cfg.hidden_size as usize).max(1);
        let vocab = (cfg.vocab_size as usize).max(1);

        let mut max_q_dim = (cfg.num_heads * cfg.head_dim).max(1) as usize;
        let mut max_kv_dim = (cfg.num_kv_heads * cfg.head_dim).max(1) as usize;
        let mut max_heads = cfg.num_heads.max(1) as usize;
        let mut max_hd = cfg.head_dim.max(1) as usize;
        for l in 0..cfg.num_layers as usize {
            let spec = cfg.layer_attn_spec(l);
            max_q_dim = max_q_dim.max((spec.num_heads * spec.head_dim) as usize);
            max_kv_dim = max_kv_dim.max((spec.num_kv_heads * spec.head_dim) as usize);
            max_heads = max_heads.max(spec.num_heads as usize);
            max_hd = max_hd.max(spec.head_dim as usize);
        }

        let (moe_ne, moe_tk, moe_inter, moe_shared_inter) = match &cfg.moe {
            Some(m) => (
                m.num_experts as usize,
                m.num_experts_per_tok as usize,
                m.moe_intermediate_size as usize,
                m.shared_expert_intermediate_size.unwrap_or(0) as usize,
            ),
            None => (0, 0, 0, 0),
        };
        let max_inter = (cfg.intermediate_size as usize).max(moe_shared_inter).max(1);
        let max_unique = (UNIFIED_T_CHUNK * moe_tk).max(1);

        let tok_dev = ctx.alloc(UNIFIED_T_CHUNK * 4)?;
        let x_res = ctx.alloc(UNIFIED_T_CHUNK * hidden * 2)?;
        let x_norm = ctx.alloc(UNIFIED_T_CHUNK * hidden * 2)?;
        let q_buf = ctx.alloc(UNIFIED_T_CHUNK * max_q_dim * 2)?;
        let k_buf = ctx.alloc(UNIFIED_T_CHUNK * max_kv_dim * 2)?;
        let v_buf = ctx.alloc(UNIFIED_T_CHUNK * max_kv_dim * 2)?;
        let attn_out = ctx.alloc(UNIFIED_T_CHUNK * max_q_dim * 2)?;
        let branch_out = ctx.alloc(UNIFIED_T_CHUNK * hidden * 2)?;
        let ffn_h = ctx.alloc(UNIFIED_T_CHUNK * max_inter * 2)?;

        let router_logits = ctx.alloc((UNIFIED_T_CHUNK * moe_ne * 4).max(4))?;
        let topk_ids = ctx.alloc((UNIFIED_T_CHUNK * moe_tk * 4).max(4))?;
        let topk_weights = ctx.alloc((UNIFIED_T_CHUNK * moe_tk * 4).max(4))?;
        let shared_scale = ctx.alloc((UNIFIED_T_CHUNK * 4).max(4))?;
        let uniq_ids = ctx.alloc((max_unique * 4).max(4))?;
        let tok_mask = ctx.alloc((max_unique * 4).max(4))?;
        let tok_weights = ctx.alloc((max_unique * UNIFIED_T_CHUNK * 4).max(4))?;
        let tok_kslots = ctx.alloc((max_unique * UNIFIED_T_CHUNK * 4).max(4))?;
        let uniq_count = ctx.alloc(4)?;
        let moe_h = ctx.alloc((max_unique * UNIFIED_T_CHUNK * moe_inter * 2).max(4))?;
        let shared_h = ctx.alloc((UNIFIED_T_CHUNK * moe_shared_inter * 2).max(4))?;
        let shared_y = ctx.alloc(UNIFIED_T_CHUNK * hidden * 2)?;
        let y_accum = ctx.alloc((UNIFIED_T_CHUNK * moe_tk * hidden * 4).max(4))?;

        let splitk_o = ctx.alloc(UNIFIED_KV_SPLITS * max_heads * max_hd * 4)?;
        let splitk_m = ctx.alloc(UNIFIED_KV_SPLITS * max_heads * 4)?;
        let splitk_l = ctx.alloc(UNIFIED_KV_SPLITS * max_heads * 4)?;

        let lm_best_packed = ctx.alloc(UNIFIED_T_CHUNK * 8)?;
        let lm_argmax_out = ctx.alloc(UNIFIED_T_CHUNK * 4)?;
        let lm_topk_part_scores = ctx.alloc(UNIFIED_T_CHUNK * UNIFIED_MAX_TOPK_PARTS * 16 * 4)?;
        let lm_topk_part_ids = ctx.alloc(UNIFIED_T_CHUNK * UNIFIED_MAX_TOPK_PARTS * 16 * 4)?;
        let lm_topk_out_scores = ctx.alloc(UNIFIED_MAX_GPU_TOPK * 4)?;
        let lm_topk_out_ids = ctx.alloc(UNIFIED_MAX_GPU_TOPK * 4)?;
        let lm_logits_dev = ctx.alloc(vocab * 4)?;

        x_res.memset_zero_async(x_res.bytes, stream)?;
        x_norm.memset_zero_async(x_norm.bytes, stream)?;
        shared_scale.memset_zero_async(shared_scale.bytes, stream)?;
        shared_y.memset_zero_async(shared_y.bytes, stream)?;
        y_accum.memset_zero_async(y_accum.bytes, stream)?;
        stream.sync()?;

        let total_vram_bytes = tok_dev.bytes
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
            + uniq_ids.bytes
            + tok_mask.bytes
            + tok_weights.bytes
            + tok_kslots.bytes
            + uniq_count.bytes
            + moe_h.bytes
            + shared_h.bytes
            + shared_y.bytes
            + y_accum.bytes
            + splitk_o.bytes
            + splitk_m.bytes
            + splitk_l.bytes
            + lm_best_packed.bytes
            + lm_argmax_out.bytes
            + lm_topk_part_scores.bytes
            + lm_topk_part_ids.bytes
            + lm_topk_out_scores.bytes
            + lm_topk_out_ids.bytes
            + lm_logits_dev.bytes;

        Ok(Self {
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
            uniq_ids,
            tok_mask,
            tok_weights,
            tok_kslots,
            uniq_count,
            moe_h,
            shared_h,
            shared_y,
            y_accum,
            splitk_o,
            splitk_m,
            splitk_l,
            lm_best_packed,
            lm_argmax_out,
            lm_topk_part_scores,
            lm_topk_part_ids,
            lm_topk_out_scores,
            lm_topk_out_ids,
            lm_logits_dev,
            total_vram_bytes,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_linear(
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    mat: &QuantLinear,
    x: u64,
    out: u64,
    t_count: usize,
    epi: LinearEpilogue,
    pdl: bool,
) -> Result<(), RuntimeError> {
    let t_u = t_count as u32;
    let row_div = if epi.is_gated_pair() { 4u32 } else { 8u32 };

    match mat {
        QuantLinear::Bf16 { w, rows, cols } => {
            let mut xp = x;
            let mut wp = w.dev_ptr();
            let mut op = out;
            let mut ap = 0u64;
            let mut xs = 0u64;
            let mut n_u = *rows;
            let mut c_u = *cols;
            if t_count == 1 && c_u * 4 <= 49152 {
                let gx = n_u.div_ceil(row_div);
                let smem = c_u * 4;
                if epi == LinearEpilogue::StoreBf16 {
                    let mut params = [
                        std::ptr::addr_of_mut!(xp).cast(),
                        std::ptr::addr_of_mut!(wp).cast(),
                        std::ptr::addr_of_mut!(op).cast(),
                        std::ptr::addr_of_mut!(n_u).cast(),
                        std::ptr::addr_of_mut!(c_u).cast(),
                    ];
                    // SAFETY: gemv_bf16_t1_bf16 reads cols*4 SMEM and writes out[rows] BF16.
                    unsafe {
                        kernels.gemv_bf16_t1_bf16.launch(
                            (gx, 1, 1),
                            (128, 1, 1),
                            smem,
                            stream,
                            false,
                            &mut params,
                        )?;
                    }
                } else {
                    let func = match epi {
                        LinearEpilogue::StoreF32 => &kernels.gemv_bf16_t1_f32,
                        LinearEpilogue::SwiGluPair => &kernels.gemv_bf16_t1_swiglu,
                        LinearEpilogue::GeGluPair => &kernels.gemv_bf16_t1_geglu,
                        _ => {
                            return Err(RuntimeError::InvalidArgument(format!(
                                "unsupported BF16 GEMV epilogue {epi:?}"
                            )));
                        }
                    };
                    let mut params = [
                        std::ptr::addr_of_mut!(xp).cast(),
                        std::ptr::addr_of_mut!(wp).cast(),
                        std::ptr::addr_of_mut!(op).cast(),
                        std::ptr::addr_of_mut!(ap).cast(),
                        std::ptr::addr_of_mut!(xs).cast(),
                        std::ptr::addr_of_mut!(n_u).cast(),
                        std::ptr::addr_of_mut!(c_u).cast(),
                    ];
                    // SAFETY: gemv_bf16_t1_universal matches 7-param signature and cols*4 dynamic SMEM.
                    unsafe {
                        func.launch((gx, 1, 1), (128, 1, 1), smem, stream, pdl, &mut params)?;
                    }
                }
                return Ok(());
            }

            let func = match epi {
                LinearEpilogue::StoreBf16 => &kernels.linear_bf16_bf16,
                LinearEpilogue::StoreF32 => &kernels.linear_bf16_f32,
                LinearEpilogue::SwiGluPair => &kernels.linear_bf16_swiglu,
                LinearEpilogue::GeGluPair => &kernels.linear_bf16_geglu,
                _ => {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "unsupported BF16 linear epilogue {epi:?}"
                    )));
                }
            };
            let mut t_reg = t_u;
            let mut params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(wp).cast(),
                std::ptr::addr_of_mut!(op).cast(),
                std::ptr::addr_of_mut!(ap).cast(),
                std::ptr::addr_of_mut!(xs).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
            ];
            // SAFETY: linear_bf16_* uses 16512 B static SMEM, grid (ceil(n/16), ceil(t/8), 1), 256 threads/CTA.
            unsafe {
                func.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut params,
                )?;
            }
            Ok(())
        }
        QuantLinear::Fp8 {
            w,
            scales,
            rows,
            cols,
        } => {
            let mut xp = x;
            let mut wp = w.dev_ptr();
            let mut sp = scales.dev_ptr();
            let mut op = out;
            let mut ap = 0u64;
            let mut xs = 0u64;
            let mut n_u = *rows;
            let mut c_u = *cols;
            if t_count == 1 && c_u * 4 <= 49152 {
                let func = match epi {
                    LinearEpilogue::StoreBf16 => &kernels.gemv_fp8_t1_bf16,
                    LinearEpilogue::StoreF32 => &kernels.gemv_fp8_t1_f32,
                    LinearEpilogue::SwiGluPair => &kernels.gemv_fp8_t1_swiglu,
                    LinearEpilogue::GeGluPair => &kernels.gemv_fp8_t1_geglu,
                    _ => {
                        return Err(RuntimeError::InvalidArgument(format!(
                            "unsupported FP8 GEMV epilogue {epi:?}"
                        )));
                    }
                };
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(wp).cast(),
                    std::ptr::addr_of_mut!(sp).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(xs).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                ];
                // SAFETY: gemv_fp8_t1_* reads cols*4 SMEM with 128 threads/CTA.
                unsafe {
                    func.launch(
                        (n_u.div_ceil(row_div), 1, 1),
                        (128, 1, 1),
                        c_u * 4,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }

            let func = match epi {
                LinearEpilogue::StoreBf16 => &kernels.linear_fp8_bf16,
                LinearEpilogue::StoreF32 => &kernels.linear_fp8_f32,
                LinearEpilogue::SwiGluPair => &kernels.linear_fp8_swiglu,
                LinearEpilogue::GeGluPair => &kernels.linear_fp8_geglu,
                _ => {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "unsupported FP8 linear epilogue {epi:?}"
                    )));
                }
            };
            let mut t_reg = t_u;
            let mut params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(wp).cast(),
                std::ptr::addr_of_mut!(sp).cast(),
                std::ptr::addr_of_mut!(op).cast(),
                std::ptr::addr_of_mut!(ap).cast(),
                std::ptr::addr_of_mut!(xs).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
            ];
            // SAFETY: linear_fp8_* uses static 16544 B SMEM across (ceil(n/16), ceil(t/8), 1), 256 threads/CTA.
            unsafe {
                func.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut params,
                )?;
            }
            Ok(())
        }
        QuantLinear::Nvfp4 {
            packed,
            scales,
            scale2,
            rows,
            cols,
            use_hadamard,
        } => {
            let mut xp = x;
            let mut wp = packed.dev_ptr();
            let mut sp = scales.dev_ptr();
            let mut s2p = scale2.dev_ptr();
            let mut op = out;
            let mut ap = 0u64;
            let mut xs = 0u64;
            let mut n_u = *rows;
            let mut c_u = *cols;
            let mut had_u = *use_hadamard;
            let gemv_smem = 16 + c_u * 2 + c_u.saturating_sub(2048) * 4;
            if t_count == 1 && gemv_smem <= 49152 {
                let func = match epi {
                    LinearEpilogue::StoreBf16 => &kernels.gemv_nvfp4_t1_bf16,
                    LinearEpilogue::StoreF32 => &kernels.gemv_nvfp4_t1_f32,
                    LinearEpilogue::SwiGluPair => &kernels.gemv_nvfp4_t1_swiglu,
                    LinearEpilogue::GeGluPair => &kernels.gemv_nvfp4_t1_geglu,
                    _ => {
                        return Err(RuntimeError::InvalidArgument(format!(
                            "unsupported NVFP4 GEMV epilogue {epi:?}"
                        )));
                    }
                };
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(wp).cast(),
                    std::ptr::addr_of_mut!(sp).cast(),
                    std::ptr::addr_of_mut!(s2p).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(xs).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                    std::ptr::addr_of_mut!(had_u).cast(),
                ];
                // SAFETY: gemv_nvfp4_t1_* dynamic SMEM sized by gemv_smem with 128 threads/CTA.
                unsafe {
                    func.launch(
                        (n_u.div_ceil(row_div), 1, 1),
                        (128, 1, 1),
                        gemv_smem,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }

            let func = match epi {
                LinearEpilogue::StoreBf16 => &kernels.linear_nvfp4_bf16,
                LinearEpilogue::StoreF32 => &kernels.linear_nvfp4_f32,
                LinearEpilogue::SwiGluPair => &kernels.linear_nvfp4_swiglu,
                LinearEpilogue::GeGluPair => &kernels.linear_nvfp4_geglu,
                _ => {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "unsupported NVFP4 linear epilogue {epi:?}"
                    )));
                }
            };
            let mut t_reg = t_u;
            let mut params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(wp).cast(),
                std::ptr::addr_of_mut!(sp).cast(),
                std::ptr::addr_of_mut!(s2p).cast(),
                std::ptr::addr_of_mut!(op).cast(),
                std::ptr::addr_of_mut!(ap).cast(),
                std::ptr::addr_of_mut!(xs).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
                std::ptr::addr_of_mut!(had_u).cast(),
            ];
            // SAFETY: linear_nvfp4_* uses 16576 B static SMEM, grid (ceil(n/16), ceil(t/8), 1), 256 threads/CTA.
            unsafe {
                func.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut params,
                )?;
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_gated_pair(
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    pair: &UnifiedGatedPair,
    x: u64,
    out: u64,
    t_count: usize,
    epi: LinearEpilogue,
    pdl: bool,
) -> Result<(), RuntimeError> {
    let t_u = t_count as u32;
    let mut xp = x;
    let mut op = out;
    let mut ap = 0u64;
    let mut xs = 0u64;
    match pair {
        UnifiedGatedPair::Bf16 { w, inter, cols } => {
            let mut wp = w.dev_ptr();
            let mut n_u = *inter;
            let mut c_u = *cols;
            if t_count == 1 && c_u * 4 <= 49152 {
                let func = match epi {
                    LinearEpilogue::GeGluPair => &kernels.gemv_bf16_t1_geglu,
                    _ => &kernels.gemv_bf16_t1_swiglu,
                };
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(wp).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(xs).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                ];
                // SAFETY: gemv_bf16_t1_{swiglu,geglu} reads 2*inter rows with cols*4 SMEM.
                unsafe {
                    func.launch(
                        (n_u.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        c_u * 4,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }
            let func = match epi {
                LinearEpilogue::GeGluPair => &kernels.linear_bf16_geglu,
                _ => &kernels.linear_bf16_swiglu,
            };
            let mut t_reg = t_u;
            let mut params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(wp).cast(),
                std::ptr::addr_of_mut!(op).cast(),
                std::ptr::addr_of_mut!(ap).cast(),
                std::ptr::addr_of_mut!(xs).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
            ];
            // SAFETY: linear_bf16_{swiglu,geglu} computes 16 pairs/CTA across 8-token chunks.
            unsafe {
                func.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut params,
                )?;
            }
            Ok(())
        }
        UnifiedGatedPair::Fp8 {
            w,
            scales,
            inter,
            cols,
        } => {
            let mut wp = w.dev_ptr();
            let mut sp = scales.dev_ptr();
            let mut n_u = *inter;
            let mut c_u = *cols;
            if t_count == 1 && c_u * 4 <= 49152 {
                let func = match epi {
                    LinearEpilogue::GeGluPair => &kernels.gemv_fp8_t1_geglu,
                    _ => &kernels.gemv_fp8_t1_swiglu,
                };
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(wp).cast(),
                    std::ptr::addr_of_mut!(sp).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(xs).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                ];
                // SAFETY: gemv_fp8_t1_{swiglu,geglu} computes 4 pairs/CTA with cols*4 SMEM.
                unsafe {
                    func.launch(
                        (n_u.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        c_u * 4,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }
            let func = match epi {
                LinearEpilogue::GeGluPair => &kernels.linear_fp8_geglu,
                _ => &kernels.linear_fp8_swiglu,
            };
            let mut t_reg = t_u;
            let mut params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(wp).cast(),
                std::ptr::addr_of_mut!(sp).cast(),
                std::ptr::addr_of_mut!(op).cast(),
                std::ptr::addr_of_mut!(ap).cast(),
                std::ptr::addr_of_mut!(xs).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
            ];
            // SAFETY: linear_fp8_{swiglu,geglu} computes 16 pairs/CTA across 8-token chunks.
            unsafe {
                func.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut params,
                )?;
            }
            Ok(())
        }
        UnifiedGatedPair::Nvfp4 {
            packed,
            scales,
            scale2,
            inter,
            cols,
            use_hadamard,
        } => {
            let mut wp = packed.dev_ptr();
            let mut sp = scales.dev_ptr();
            let mut s2p = scale2.dev_ptr();
            let mut n_u = *inter;
            let mut c_u = *cols;
            let mut had_u = *use_hadamard;
            let gemv_smem = 16 + c_u * 2 + c_u.saturating_sub(2048) * 4;
            if t_count == 1 && gemv_smem <= 49152 {
                let func = match epi {
                    LinearEpilogue::GeGluPair => &kernels.gemv_nvfp4_t1_geglu,
                    _ => &kernels.gemv_nvfp4_t1_swiglu,
                };
                let mut params = [
                    std::ptr::addr_of_mut!(xp).cast(),
                    std::ptr::addr_of_mut!(wp).cast(),
                    std::ptr::addr_of_mut!(sp).cast(),
                    std::ptr::addr_of_mut!(s2p).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(xs).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(c_u).cast(),
                    std::ptr::addr_of_mut!(had_u).cast(),
                ];
                // SAFETY: gemv_nvfp4_t1_{swiglu,geglu} computes 4 pairs/CTA with gemv_smem SMEM.
                unsafe {
                    func.launch(
                        (n_u.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        gemv_smem,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
                return Ok(());
            }
            let func = match epi {
                LinearEpilogue::GeGluPair => &kernels.linear_nvfp4_geglu,
                _ => &kernels.linear_nvfp4_swiglu,
            };
            let mut t_reg = t_u;
            let mut params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(wp).cast(),
                std::ptr::addr_of_mut!(sp).cast(),
                std::ptr::addr_of_mut!(s2p).cast(),
                std::ptr::addr_of_mut!(op).cast(),
                std::ptr::addr_of_mut!(ap).cast(),
                std::ptr::addr_of_mut!(xs).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
                std::ptr::addr_of_mut!(had_u).cast(),
            ];
            // SAFETY: linear_nvfp4_{swiglu,geglu} computes 16 pairs/CTA across 8-token chunks.
            unsafe {
                func.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut params,
                )?;
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_moe_ffn(
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    moe: &UnifiedMoeWeights,
    scratch: &UnifiedScratch,
    hidden: usize,
    t_count: usize,
    act_kind: u32,
    pdl: bool,
) -> Result<(), RuntimeError> {
    let t_u = t_count as u32;
    let h_u = hidden as u32;
    let ne_u = moe.num_experts;
    let tk_u = moe.top_k;
    let inter_u = moe.expert_inter;
    let mut act_u = act_kind;

    let mut x_p = scratch.x_norm.dev_ptr();
    let mut rl_p = scratch.router_logits.dev_ptr();
    launch_linear(
        stream,
        kernels,
        &moe.router_w,
        x_p,
        rl_p,
        t_count,
        LinearEpilogue::StoreF32,
        pdl,
    )?;

    let mut sgw_p = moe.shared_gate_w.as_ref().map_or(0u64, CudaBuffer::dev_ptr);
    let mut ssc_p = if moe.shared_gate_w.is_some() {
        scratch.shared_scale.dev_ptr()
    } else {
        0u64
    };
    let mut tids_p = scratch.topk_ids.dev_ptr();
    let mut tw_p = scratch.topk_weights.dev_ptr();
    let mut norm_pk_u = u32::from(moe.norm_topk_prob);
    let mut h_u_mut = h_u;
    let mut t_u_mut = t_u;
    let mut ne_u_mut = ne_u;
    let mut tk_u_mut = tk_u;
    let mut inter_u_mut = inter_u;

    let mut rt_params = [
        std::ptr::addr_of_mut!(rl_p).cast(),
        std::ptr::addr_of_mut!(x_p).cast(),
        std::ptr::addr_of_mut!(sgw_p).cast(),
        std::ptr::addr_of_mut!(tids_p).cast(),
        std::ptr::addr_of_mut!(tw_p).cast(),
        std::ptr::addr_of_mut!(ssc_p).cast(),
        std::ptr::addr_of_mut!(t_u_mut).cast(),
        std::ptr::addr_of_mut!(ne_u_mut).cast(),
        std::ptr::addr_of_mut!(tk_u_mut).cast(),
        std::ptr::addr_of_mut!(h_u_mut).cast(),
        std::ptr::addr_of_mut!(norm_pk_u).cast(),
    ];
    // SAFETY: moe_route_and_shared_gate computes softmax+top_k routing across t_u tokens.
    unsafe {
        kernels.moe_route_and_shared_gate.launch(
            (t_u, 1, 1),
            (256, 1, 1),
            0,
            stream,
            pdl,
            &mut rt_params,
        )?;
    }

    let mut moeh_p = scratch.moe_h.dev_ptr();
    let mut yacc_p = scratch.y_accum.dev_ptr();

    if t_count == 1 {
        match &moe.experts {
            UnifiedExperts::Bf16 { gate_up_w, down_w } => {
                let mut gu_p = gate_up_w.dev_ptr();
                let mut up_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(gu_p).cast(),
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(act_u).cast(),
                ];
                // SAFETY: moe_up_act_bf16_t1 processes 8 rows/CTA with 4096 B static SMEM.
                unsafe {
                    kernels.moe_up_act_bf16_t1.launch(
                        (inter_u.div_ceil(8), tk_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut up_params,
                    )?;
                }
                let mut dn_p = down_w.dev_ptr();
                let mut dn_params = [
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(tw_p).cast(),
                    std::ptr::addr_of_mut!(dn_p).cast(),
                    std::ptr::addr_of_mut!(yacc_p).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                ];
                // SAFETY: moe_down_combine_bf16_t1 processes 8 rows/CTA with 4096 B static SMEM.
                unsafe {
                    kernels.moe_down_combine_bf16_t1.launch(
                        (h_u.div_ceil(8), tk_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dn_params,
                    )?;
                }
            }
            UnifiedExperts::Fp8 {
                gate_up_w,
                gate_up_scales,
                down_w,
                down_scales,
            } => {
                let mut gu_p = gate_up_w.dev_ptr();
                let mut gus_p = gate_up_scales.dev_ptr();
                let mut up_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(gu_p).cast(),
                    std::ptr::addr_of_mut!(gus_p).cast(),
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(act_u).cast(),
                ];
                // SAFETY: moe_up_act_fp8_t1 processes 8 rows/CTA with 4096 B static SMEM.
                unsafe {
                    kernels.moe_up_act_fp8_t1.launch(
                        (inter_u.div_ceil(8), tk_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut up_params,
                    )?;
                }
                let mut dn_p = down_w.dev_ptr();
                let mut dns_p = down_scales.dev_ptr();
                let mut dn_params = [
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(tw_p).cast(),
                    std::ptr::addr_of_mut!(dn_p).cast(),
                    std::ptr::addr_of_mut!(dns_p).cast(),
                    std::ptr::addr_of_mut!(yacc_p).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                ];
                // SAFETY: moe_down_combine_fp8_t1 processes 8 rows/CTA with 4096 B static SMEM.
                unsafe {
                    kernels.moe_down_combine_fp8_t1.launch(
                        (h_u.div_ceil(8), tk_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dn_params,
                    )?;
                }
            }
            UnifiedExperts::Nvfp4 {
                gate_up_packed,
                gate_up_scales,
                gate_scale2,
                up_scale2,
                down_packed,
                down_scales,
                down_scale2,
            } => {
                let mut gup_p = gate_up_packed.dev_ptr();
                let mut gus_p = gate_up_scales.dev_ptr();
                let mut gs2_p = gate_scale2.dev_ptr();
                let mut us2_p = up_scale2.dev_ptr();
                let mut up_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(gup_p).cast(),
                    std::ptr::addr_of_mut!(gus_p).cast(),
                    std::ptr::addr_of_mut!(gs2_p).cast(),
                    std::ptr::addr_of_mut!(us2_p).cast(),
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(act_u).cast(),
                ];
                // SAFETY: moe_up_act_nvfp4_t1 processes 8 rows/CTA with 8192 B static SMEM.
                unsafe {
                    kernels.moe_up_act_nvfp4_t1.launch(
                        (inter_u.div_ceil(8), tk_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut up_params,
                    )?;
                }
                let mut dnp_p = down_packed.dev_ptr();
                let mut dns_p = down_scales.dev_ptr();
                let mut ds2_p = down_scale2.dev_ptr();
                let mut dn_params = [
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(tw_p).cast(),
                    std::ptr::addr_of_mut!(dnp_p).cast(),
                    std::ptr::addr_of_mut!(dns_p).cast(),
                    std::ptr::addr_of_mut!(ds2_p).cast(),
                    std::ptr::addr_of_mut!(yacc_p).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                ];
                // SAFETY: moe_down_combine_nvfp4_t1 processes 16 rows/CTA with 2048 B static SMEM.
                unsafe {
                    kernels.moe_down_combine_nvfp4_t1.launch(
                        (h_u.div_ceil(16), tk_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dn_params,
                    )?;
                }
            }
        }
    } else {
        let mut uid_p = scratch.uniq_ids.dev_ptr();
        let mut tmask_p = scratch.tok_mask.dev_ptr();
        let mut uwt_p = scratch.tok_weights.dev_ptr();
        let mut uks_p = scratch.tok_kslots.dev_ptr();
        let mut ucnt_p = scratch.uniq_count.dev_ptr();
        let mut cmp_params = [
            std::ptr::addr_of_mut!(tids_p).cast(),
            std::ptr::addr_of_mut!(tw_p).cast(),
            std::ptr::addr_of_mut!(uid_p).cast(),
            std::ptr::addr_of_mut!(tmask_p).cast(),
            std::ptr::addr_of_mut!(uwt_p).cast(),
            std::ptr::addr_of_mut!(uks_p).cast(),
            std::ptr::addr_of_mut!(ucnt_p).cast(),
            std::ptr::addr_of_mut!(t_u_mut).cast(),
            std::ptr::addr_of_mut!(tk_u_mut).cast(),
            std::ptr::addr_of_mut!(ne_u_mut).cast(),
        ];
        // SAFETY: moe_compact_unique reduces [t_u, top_k] into deduplicated expert tables.
        unsafe {
            kernels.moe_compact_unique.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut cmp_params,
            )?;
        }

        let max_u = t_u * tk_u;
        match &moe.experts {
            UnifiedExperts::Bf16 { gate_up_w, down_w } => {
                let mut gu_p = gate_up_w.dev_ptr();
                let mut up_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(gu_p).cast(),
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(t_u_mut).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(act_u).cast(),
                ];
                // SAFETY: moe_up_act_bf16_dedup writes deduplicated activated expert tiles.
                unsafe {
                    kernels.moe_up_act_bf16_dedup.launch(
                        (inter_u.div_ceil(8), max_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut up_params,
                    )?;
                }
                let mut dn_p = down_w.dev_ptr();
                let mut dn_params = [
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(uwt_p).cast(),
                    std::ptr::addr_of_mut!(uks_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(dn_p).cast(),
                    std::ptr::addr_of_mut!(yacc_p).cast(),
                    std::ptr::addr_of_mut!(t_u_mut).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(tk_u_mut).cast(),
                ];
                // SAFETY: moe_down_combine_bf16_dedup writes weighted y_accum[t, kslot, d].
                unsafe {
                    kernels.moe_down_combine_bf16_dedup.launch(
                        (h_u.div_ceil(8), max_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dn_params,
                    )?;
                }
            }
            UnifiedExperts::Fp8 {
                gate_up_w,
                gate_up_scales,
                down_w,
                down_scales,
            } => {
                let mut gu_p = gate_up_w.dev_ptr();
                let mut gus_p = gate_up_scales.dev_ptr();
                let mut up_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(gu_p).cast(),
                    std::ptr::addr_of_mut!(gus_p).cast(),
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(t_u_mut).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(act_u).cast(),
                ];
                // SAFETY: moe_up_act_fp8_dedup writes deduplicated activated expert tiles.
                unsafe {
                    kernels.moe_up_act_fp8_dedup.launch(
                        (inter_u.div_ceil(8), max_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut up_params,
                    )?;
                }
                let mut dn_p = down_w.dev_ptr();
                let mut dns_p = down_scales.dev_ptr();
                let mut dn_params = [
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(uwt_p).cast(),
                    std::ptr::addr_of_mut!(uks_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(dn_p).cast(),
                    std::ptr::addr_of_mut!(dns_p).cast(),
                    std::ptr::addr_of_mut!(yacc_p).cast(),
                    std::ptr::addr_of_mut!(t_u_mut).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(tk_u_mut).cast(),
                ];
                // SAFETY: moe_down_combine_fp8_dedup writes weighted y_accum[t, kslot, d].
                unsafe {
                    kernels.moe_down_combine_fp8_dedup.launch(
                        (h_u.div_ceil(8), max_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dn_params,
                    )?;
                }
            }
            UnifiedExperts::Nvfp4 {
                gate_up_packed,
                gate_up_scales,
                gate_scale2,
                up_scale2,
                down_packed,
                down_scales,
                down_scale2,
            } => {
                let mut gup_p = gate_up_packed.dev_ptr();
                let mut gus_p = gate_up_scales.dev_ptr();
                let mut gs2_p = gate_scale2.dev_ptr();
                let mut us2_p = up_scale2.dev_ptr();
                let mut up_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(gup_p).cast(),
                    std::ptr::addr_of_mut!(gus_p).cast(),
                    std::ptr::addr_of_mut!(gs2_p).cast(),
                    std::ptr::addr_of_mut!(us2_p).cast(),
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(t_u_mut).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(act_u).cast(),
                ];
                // SAFETY: moe_up_act_nvfp4_dedup processes 16 rows/CTA with 16608 B SMEM.
                unsafe {
                    kernels.moe_up_act_nvfp4_dedup.launch(
                        (inter_u.div_ceil(16), max_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut up_params,
                    )?;
                }
                let mut dnp_p = down_packed.dev_ptr();
                let mut dns_p = down_scales.dev_ptr();
                let mut ds2_p = down_scale2.dev_ptr();
                let mut dn_params = [
                    std::ptr::addr_of_mut!(moeh_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(uwt_p).cast(),
                    std::ptr::addr_of_mut!(uks_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(dnp_p).cast(),
                    std::ptr::addr_of_mut!(dns_p).cast(),
                    std::ptr::addr_of_mut!(ds2_p).cast(),
                    std::ptr::addr_of_mut!(yacc_p).cast(),
                    std::ptr::addr_of_mut!(t_u_mut).cast(),
                    std::ptr::addr_of_mut!(h_u_mut).cast(),
                    std::ptr::addr_of_mut!(inter_u_mut).cast(),
                    std::ptr::addr_of_mut!(tk_u_mut).cast(),
                ];
                // SAFETY: moe_down_combine_nvfp4_dedup processes 32 rows/CTA with 8384 B SMEM.
                unsafe {
                    kernels.moe_down_combine_nvfp4_dedup.launch(
                        (h_u.div_ceil(32), max_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dn_params,
                    )?;
                }
            }
        }
    }

    let mut sy_p = 0u64;
    if let (Some(shared_gu), Some(shared_dn)) = (&moe.shared_gate_up, &moe.shared_down) {
        let epi = if act_kind == 0 {
            LinearEpilogue::SwiGluPair
        } else {
            LinearEpilogue::GeGluPair
        };
        launch_gated_pair(
            stream,
            kernels,
            shared_gu,
            x_p,
            scratch.shared_h.dev_ptr(),
            t_count,
            epi,
            pdl,
        )?;
        sy_p = scratch.shared_y.dev_ptr();
        launch_linear(
            stream,
            kernels,
            shared_dn,
            scratch.shared_h.dev_ptr(),
            sy_p,
            t_count,
            LinearEpilogue::StoreBf16,
            pdl,
        )?;
    }

    let mut out_p = scratch.branch_out.dev_ptr();
    let mut red_params = [
        std::ptr::addr_of_mut!(yacc_p).cast(),
        std::ptr::addr_of_mut!(sy_p).cast(),
        std::ptr::addr_of_mut!(ssc_p).cast(),
        std::ptr::addr_of_mut!(out_p).cast(),
        std::ptr::addr_of_mut!(t_u_mut).cast(),
        std::ptr::addr_of_mut!(h_u_mut).cast(),
        std::ptr::addr_of_mut!(tk_u_mut).cast(),
    ];
    // SAFETY: moe_reduce_bf16 writes branch_out[t_u, h_u] cleanly without atomics.
    unsafe {
        kernels.moe_reduce_bf16.launch(
            (h_u.div_ceil(256), t_u, 1),
            (256, 1, 1),
            0,
            stream,
            pdl,
            &mut red_params,
        )?;
    }
    Ok(())
}

pub struct UnifiedEngine {
    pub ctx: Arc<CudaDriverContext>,
    pub stream: CudaStream,
    pub target: PtxTarget,
    pub config: ModelConfig,
    pub opts: UnifiedOptions,
    pub kernels: UnifiedKernels,
    pub weights: UnifiedWeights,
    pub kv_mgr: SlotPageTable,
    pub kv_pool: GpuPagedKvPool,
    pub scratch: UnifiedScratch,
    decode_graphs: HashMap<(usize, bool), CudaGraphExec>,
    measured_d2d_gb_s: f64,
    sm_count: u32,
}

impl UnifiedEngine {
    pub fn open_from_source(
        source: &dyn TensorSource,
        cfg: ModelConfig,
        opts: UnifiedOptions,
    ) -> Result<Self, RuntimeError> {
        let ctx = CudaDriverContext::open(opts.device_ordinal)?;
        ctx.make_current()?;
        let target = PtxTarget::from_device(&ctx.info);
        let stream = ctx.new_stream()?;
        let measured_d2d_gb_s = ctx.measure_d2d_bandwidth_gb_s(32 << 20, 12).unwrap_or(0.0);
        let kernels = UnifiedKernels::compile_and_load(&ctx, target)?;

        let (free_vram, _) = ctx.mem_free_total()?;
        let quant_mode = resolve_auto_quant(&cfg, target, free_vram, opts.quant);
        let weights = load_unified_weights(source, &cfg, &ctx, &stream, &kernels, quant_mode)?;

        let max_slots = opts.max_slots.clamp(1, 32);
        let max_seq_len = opts.max_seq_len.clamp(64, cfg.max_seq_len.max(64) as usize);
        let max_pages_per_slot = max_seq_len.div_ceil(UNIFIED_KV_PAGE_TOKENS).max(2);
        let total_pages = (max_slots * max_pages_per_slot).max(16);

        let kv_mgr = SlotPageTable::new(max_slots, total_pages, max_pages_per_slot)?;
        let kv_pool = GpuPagedKvPool::allocate(
            &ctx,
            &stream,
            &cfg,
            total_pages,
            max_slots,
            max_pages_per_slot,
        )?;
        let scratch = UnifiedScratch::allocate(&ctx, &stream, &cfg)?;
        let sm_count = ctx.info.sm_count.max(1) as u32;

        Ok(Self {
            ctx,
            stream,
            target,
            config: cfg,
            opts,
            kernels,
            weights,
            kv_mgr,
            kv_pool,
            scratch,
            decode_graphs: HashMap::new(),
            measured_d2d_gb_s,
            sm_count,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn device_name(&self) -> &str {
        &self.ctx.info.name
    }

    pub fn quant_mode(&self) -> &'static str {
        match self.weights.quant_mode {
            crate::qwen4::DenseQuantMode::Bf16 => "bf16",
            crate::qwen4::DenseQuantMode::Fp8 => "fp8",
            crate::qwen4::DenseQuantMode::Nvfp4 | crate::qwen4::DenseQuantMode::Nvfp4NoHad => {
                "nvfp4"
            }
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

    pub fn set_use_graphs(&mut self, use_graphs: bool) {
        self.opts.use_graphs = use_graphs;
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
        for chunk in tokens.chunks(UNIFIED_T_CHUNK) {
            let start_pos = self.kv_mgr.slot_seq_len(slot)?;
            let _last_row = self.run_hidden_forward_chunk(slot, chunk, start_pos)?;
            for row_idx in 0..chunk.len() {
                let mut row_logits = vec![0.0f32; vocab];
                self.read_logits_row(row_idx, &mut row_logits)?;
                out.push(row_logits);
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
        for chunk in tokens.chunks(UNIFIED_T_CHUNK) {
            let start_pos = self.kv_mgr.slot_seq_len(slot)?;
            let _last_row = self.run_hidden_forward_chunk(slot, chunk, start_pos)?;
            let old_len = out.len();
            out.resize(old_len + chunk.len(), 0);
            self.greedy_argmax_rows_into(0, &mut out[old_len..])?;
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_forward_chunk(
        ctx: &CudaDriverContext,
        stream: &CudaStream,
        kernels: &UnifiedKernels,
        weights: &UnifiedWeights,
        kv_pool: &GpuPagedKvPool,
        scratch: &UnifiedScratch,
        cfg: &ModelConfig,
        opts: &UnifiedOptions,
        slot: usize,
        t_count: usize,
        pos_ptr: u64,
        pos_imm: u32,
        seq_len_ptr: u64,
        seq_len_imm: u32,
        decode_splitk: bool,
    ) -> Result<(), RuntimeError> {
        let t_u = t_count as u32;
        let h_u = cfg.hidden_size;
        let eps = cfg.rms_norm_eps;
        let add_one = if cfg.rms_norm_add_one { 1.0f32 } else { 0.0f32 };
        let embed_scale = cfg.embed_scale.unwrap_or(1.0f32);
        let softcap = cfg.attn_logit_softcapping.unwrap_or(0.0f32);
        let pdl = opts.use_pdl && ctx.info.cc_major >= 9;
        let page_table_ptr = kv_pool.slot_page_table_ptr(slot);
        let act_kind: u32 = match cfg.activation {
            ActivationKind::SiLu => 0,
            ActivationKind::GeLuTanh => 1,
            ActivationKind::GeLu => 2,
        };
        let dense_epi = match cfg.activation {
            ActivationKind::SiLu => LinearEpilogue::SwiGluPair,
            ActivationKind::GeLuTanh | ActivationKind::GeLu => LinearEpilogue::GeGluPair,
        };

        let mut tok_p = scratch.tok_dev.dev_ptr();
        let mut emb_p = weights.embed_bf16.dev_ptr();
        let mut res_p = scratch.x_res.dev_ptr();
        let mut xnorm_p = scratch.x_norm.dev_ptr();
        let mut t_mut = t_u;
        let mut h_mut = h_u;
        let mut esc_mut = embed_scale;
        let mut emb_params = [
            std::ptr::addr_of_mut!(tok_p).cast(),
            std::ptr::addr_of_mut!(emb_p).cast(),
            std::ptr::addr_of_mut!(res_p).cast(),
            std::ptr::addr_of_mut!(t_mut).cast(),
            std::ptr::addr_of_mut!(h_mut).cast(),
            std::ptr::addr_of_mut!(esc_mut).cast(),
        ];
        // SAFETY: tok_dev holds t_u token IDs and x_res holds [t_u, hidden] BF16.
        unsafe {
            kernels.embed_gather_scaled_bf16.launch(
                (h_u.div_ceil(256), t_u, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut emb_params,
            )?;
        }

        let mut nw0 = weights.layers[0].attn_norm.dev_ptr();
        let mut eps_mut = eps;
        let mut add1_mut = add_one;
        let mut norm_params = [
            std::ptr::addr_of_mut!(res_p).cast(),
            std::ptr::addr_of_mut!(nw0).cast(),
            std::ptr::addr_of_mut!(xnorm_p).cast(),
            std::ptr::addr_of_mut!(t_mut).cast(),
            std::ptr::addr_of_mut!(h_mut).cast(),
            std::ptr::addr_of_mut!(eps_mut).cast(),
            std::ptr::addr_of_mut!(add1_mut).cast(),
        ];
        // SAFETY: rmsnorm_bf16 normalizes x_res into x_norm across (t_u, 1, 1) blocks of 256 threads.
        unsafe {
            kernels.rmsnorm_bf16.launch(
                (t_u, 1, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut norm_params,
            )?;
        }

        let num_layers = weights.layers.len();
        for (l, lw) in weights.layers.iter().enumerate() {
            let spec = lw.attn_spec;
            let n_heads = spec.num_heads;
            let n_kv = spec.num_kv_heads;
            let hdim = spec.head_dim;
            let rotary_dim = (((hdim as f32) * spec.partial_rotary_factor).round() as u32)
                .clamp(2, hdim)
                & !1;
            let mut flags_u = u32::from(cfg.rope_neox)
                | (u32::from(cfg.has_v_norm) << 1)
                | (u32::from(spec.k_eq_v) << 2)
                | (u32::from(spec.proportional_rope) << 3);

            let mut q_p = scratch.q_buf.dev_ptr();
            let mut k_p = scratch.k_buf.dev_ptr();
            let mut v_p = scratch.v_buf.dev_ptr();
            launch_linear(
                stream,
                kernels,
                &lw.q_proj,
                xnorm_p,
                q_p,
                t_count,
                LinearEpilogue::StoreBf16,
                pdl,
            )?;
            launch_linear(
                stream,
                kernels,
                &lw.k_proj,
                xnorm_p,
                k_p,
                t_count,
                LinearEpilogue::StoreBf16,
                pdl,
            )?;
            if let Some(ref vp) = lw.v_proj {
                launch_linear(
                    stream,
                    kernels,
                    vp,
                    xnorm_p,
                    v_p,
                    t_count,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
            }

            let mut qb_p = lw.q_bias.as_ref().map_or(0u64, CudaBuffer::dev_ptr);
            let mut kb_p = lw.k_bias.as_ref().map_or(0u64, CudaBuffer::dev_ptr);
            let mut vb_p = lw.v_bias.as_ref().map_or(0u64, CudaBuffer::dev_ptr);
            let mut qn_p = lw.q_norm.as_ref().map_or(0u64, CudaBuffer::dev_ptr);
            let mut kn_p = lw.k_norm.as_ref().map_or(0u64, CudaBuffer::dev_ptr);
            let mut inv_p = lw.inv_freq_dev.dev_ptr();
            let (kp_raw, vp_raw) = kv_pool.layer_kv_ptrs(lw.kv_layer_idx);
            let mut kp_p = kp_raw;
            let mut vp_p = vp_raw;
            let mut pt_p = page_table_ptr;
            let mut pp_mut = pos_ptr;
            let mut pi_mut = pos_imm;
            let mut nh_mut = n_heads;
            let mut nkv_mut = n_kv;
            let mut hd_mut = hdim;
            let mut rd_mut = rotary_dim;

            let mut qk_params = [
                std::ptr::addr_of_mut!(q_p).cast(),
                std::ptr::addr_of_mut!(k_p).cast(),
                std::ptr::addr_of_mut!(v_p).cast(),
                std::ptr::addr_of_mut!(qb_p).cast(),
                std::ptr::addr_of_mut!(kb_p).cast(),
                std::ptr::addr_of_mut!(vb_p).cast(),
                std::ptr::addr_of_mut!(qn_p).cast(),
                std::ptr::addr_of_mut!(kn_p).cast(),
                std::ptr::addr_of_mut!(inv_p).cast(),
                std::ptr::addr_of_mut!(kp_p).cast(),
                std::ptr::addr_of_mut!(vp_p).cast(),
                std::ptr::addr_of_mut!(pt_p).cast(),
                std::ptr::addr_of_mut!(pp_mut).cast(),
                std::ptr::addr_of_mut!(pi_mut).cast(),
                std::ptr::addr_of_mut!(t_mut).cast(),
                std::ptr::addr_of_mut!(nh_mut).cast(),
                std::ptr::addr_of_mut!(nkv_mut).cast(),
                std::ptr::addr_of_mut!(hd_mut).cast(),
                std::ptr::addr_of_mut!(rd_mut).cast(),
                std::ptr::addr_of_mut!(eps_mut).cast(),
                std::ptr::addr_of_mut!(add1_mut).cast(),
                std::ptr::addr_of_mut!(flags_u).cast(),
            ];
            // SAFETY: qk_norm_rope_paged_kv_append updates q_buf in-place and appends K/V to paged pool.
            unsafe {
                kernels.qk_norm_rope_paged_kv_append.launch(
                    (n_heads + 2 * n_kv, t_u, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut qk_params,
                )?;
            }

            let mut aout_p = scratch.attn_out.dev_ptr();
            let mut win_mut = spec.sliding_window.unwrap_or(0);
            let mut scale_mut = cfg.attn_scale(l);
            let mut cap_mut = softcap;
            if t_count > 1 {
                let mut sp_mut = pos_imm;
                let mut pf_params = [
                    std::ptr::addr_of_mut!(q_p).cast(),
                    std::ptr::addr_of_mut!(kp_p).cast(),
                    std::ptr::addr_of_mut!(vp_p).cast(),
                    std::ptr::addr_of_mut!(pt_p).cast(),
                    std::ptr::addr_of_mut!(aout_p).cast(),
                    std::ptr::addr_of_mut!(sp_mut).cast(),
                    std::ptr::addr_of_mut!(t_mut).cast(),
                    std::ptr::addr_of_mut!(nh_mut).cast(),
                    std::ptr::addr_of_mut!(nkv_mut).cast(),
                    std::ptr::addr_of_mut!(hd_mut).cast(),
                    std::ptr::addr_of_mut!(win_mut).cast(),
                    std::ptr::addr_of_mut!(scale_mut).cast(),
                    std::ptr::addr_of_mut!(cap_mut).cast(),
                ];
                // SAFETY: paged_gqa_prefill_causal reads paged KV pool [0..=pos] for each causal prefill token.
                unsafe {
                    kernels.paged_gqa_prefill_causal.launch(
                        (n_heads, t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut pf_params,
                    )?;
                }
            } else if !decode_splitk || spec.sliding_window.is_some_and(|w| w <= 128) {
                let mut slp_mut = seq_len_ptr;
                let mut sli_mut = seq_len_imm;
                let mut dec_params = [
                    std::ptr::addr_of_mut!(q_p).cast(),
                    std::ptr::addr_of_mut!(kp_p).cast(),
                    std::ptr::addr_of_mut!(vp_p).cast(),
                    std::ptr::addr_of_mut!(pt_p).cast(),
                    std::ptr::addr_of_mut!(aout_p).cast(),
                    std::ptr::addr_of_mut!(slp_mut).cast(),
                    std::ptr::addr_of_mut!(sli_mut).cast(),
                    std::ptr::addr_of_mut!(nh_mut).cast(),
                    std::ptr::addr_of_mut!(nkv_mut).cast(),
                    std::ptr::addr_of_mut!(hd_mut).cast(),
                    std::ptr::addr_of_mut!(win_mut).cast(),
                    std::ptr::addr_of_mut!(scale_mut).cast(),
                    std::ptr::addr_of_mut!(cap_mut).cast(),
                ];
                // SAFETY: paged_gqa_flash_decode_direct reduces context with online softmax per head.
                unsafe {
                    kernels.paged_gqa_flash_decode_direct.launch(
                        (n_heads, 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut dec_params,
                    )?;
                }
            } else {
                let mut po_p = scratch.splitk_o.dev_ptr();
                let mut pm_p = scratch.splitk_m.dev_ptr();
                let mut pl_p = scratch.splitk_l.dev_ptr();
                let mut slp_mut = seq_len_ptr;
                let mut sli_mut = seq_len_imm;
                let mut ns_mut = UNIFIED_KV_SPLITS as u32;
                let mut sk_params = [
                    std::ptr::addr_of_mut!(q_p).cast(),
                    std::ptr::addr_of_mut!(kp_p).cast(),
                    std::ptr::addr_of_mut!(vp_p).cast(),
                    std::ptr::addr_of_mut!(pt_p).cast(),
                    std::ptr::addr_of_mut!(po_p).cast(),
                    std::ptr::addr_of_mut!(pm_p).cast(),
                    std::ptr::addr_of_mut!(pl_p).cast(),
                    std::ptr::addr_of_mut!(slp_mut).cast(),
                    std::ptr::addr_of_mut!(sli_mut).cast(),
                    std::ptr::addr_of_mut!(nh_mut).cast(),
                    std::ptr::addr_of_mut!(nkv_mut).cast(),
                    std::ptr::addr_of_mut!(hd_mut).cast(),
                    std::ptr::addr_of_mut!(win_mut).cast(),
                    std::ptr::addr_of_mut!(ns_mut).cast(),
                    std::ptr::addr_of_mut!(scale_mut).cast(),
                    std::ptr::addr_of_mut!(cap_mut).cast(),
                ];
                // SAFETY: paged_gqa_flash_decode_splitk writes partial accumulators across num_splits CTAs/head.
                unsafe {
                    kernels.paged_gqa_flash_decode_splitk.launch(
                        (n_heads, UNIFIED_KV_SPLITS as u32, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut sk_params,
                    )?;
                }
                let mut mg_params = [
                    std::ptr::addr_of_mut!(po_p).cast(),
                    std::ptr::addr_of_mut!(pm_p).cast(),
                    std::ptr::addr_of_mut!(pl_p).cast(),
                    std::ptr::addr_of_mut!(aout_p).cast(),
                    std::ptr::addr_of_mut!(nh_mut).cast(),
                    std::ptr::addr_of_mut!(hd_mut).cast(),
                    std::ptr::addr_of_mut!(ns_mut).cast(),
                ];
                // SAFETY: paged_gqa_flash_decode_merge reduces splitk partitions into attn_out[n_heads, hdim].
                unsafe {
                    kernels.paged_gqa_flash_decode_merge.launch(
                        (n_heads, 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut mg_params,
                    )?;
                }
            }

            let mut bout_p = scratch.branch_out.dev_ptr();
            launch_linear(
                stream,
                kernels,
                &lw.o_proj,
                aout_p,
                bout_p,
                t_count,
                LinearEpilogue::StoreBf16,
                pdl,
            )?;

            let mut ffn_nw = lw.ffn_norm.dev_ptr();
            let mut one_sc = 1.0f32;
            if let Some(ref pan) = lw.post_attn_norm {
                let mut pw_p = pan.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(res_p).cast(),
                    std::ptr::addr_of_mut!(bout_p).cast(),
                    std::ptr::addr_of_mut!(pw_p).cast(),
                    std::ptr::addr_of_mut!(ffn_nw).cast(),
                    std::ptr::addr_of_mut!(xnorm_p).cast(),
                    std::ptr::addr_of_mut!(t_mut).cast(),
                    std::ptr::addr_of_mut!(h_mut).cast(),
                    std::ptr::addr_of_mut!(eps_mut).cast(),
                    std::ptr::addr_of_mut!(add1_mut).cast(),
                    std::ptr::addr_of_mut!(one_sc).cast(),
                ];
                // SAFETY: post_norm_residual_pre_norm_bf16 normalizes branch_out before residual add and pre-norms x_norm.
                unsafe {
                    kernels.post_norm_residual_pre_norm_bf16.launch(
                        (t_u, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
            } else {
                let mut params = [
                    std::ptr::addr_of_mut!(res_p).cast(),
                    std::ptr::addr_of_mut!(bout_p).cast(),
                    std::ptr::addr_of_mut!(ffn_nw).cast(),
                    std::ptr::addr_of_mut!(xnorm_p).cast(),
                    std::ptr::addr_of_mut!(t_mut).cast(),
                    std::ptr::addr_of_mut!(h_mut).cast(),
                    std::ptr::addr_of_mut!(eps_mut).cast(),
                    std::ptr::addr_of_mut!(add1_mut).cast(),
                    std::ptr::addr_of_mut!(one_sc).cast(),
                ];
                // SAFETY: residual_add_rmsnorm_bf16 adds residual+delta and pre-norms x_norm for FFN.
                unsafe {
                    kernels.residual_add_rmsnorm_bf16.launch(
                        (t_u, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }

            match &lw.ffn {
                UnifiedFfnWeights::Dense { gate_up, down, .. } => {
                    let ffnh_p = scratch.ffn_h.dev_ptr();
                    launch_gated_pair(stream, kernels, gate_up, xnorm_p, ffnh_p, t_count, dense_epi, pdl)?;
                    launch_linear(
                        stream,
                        kernels,
                        down,
                        ffnh_p,
                        bout_p,
                        t_count,
                        LinearEpilogue::StoreBf16,
                        pdl,
                    )?;
                }
                UnifiedFfnWeights::Moe(moe) => {
                    launch_moe_ffn(stream, kernels, moe, scratch, h_u as usize, t_count, act_kind, pdl)?;
                }
            }

            let mut next_nw = if l + 1 < num_layers {
                weights.layers[l + 1].attn_norm.dev_ptr()
            } else {
                weights.final_norm.dev_ptr()
            };
            let mut lsc_mut = lw.layer_scalar;
            if let Some(ref pfn) = lw.post_ffn_norm {
                let mut pw_p = pfn.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(res_p).cast(),
                    std::ptr::addr_of_mut!(bout_p).cast(),
                    std::ptr::addr_of_mut!(pw_p).cast(),
                    std::ptr::addr_of_mut!(next_nw).cast(),
                    std::ptr::addr_of_mut!(xnorm_p).cast(),
                    std::ptr::addr_of_mut!(t_mut).cast(),
                    std::ptr::addr_of_mut!(h_mut).cast(),
                    std::ptr::addr_of_mut!(eps_mut).cast(),
                    std::ptr::addr_of_mut!(add1_mut).cast(),
                    std::ptr::addr_of_mut!(lsc_mut).cast(),
                ];
                // SAFETY: post_norm_residual_pre_norm_bf16 normalizes FFN output, applies layer_scalar, and pre-norms next layer/final.
                unsafe {
                    kernels.post_norm_residual_pre_norm_bf16.launch(
                        (t_u, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
            } else {
                let mut params = [
                    std::ptr::addr_of_mut!(res_p).cast(),
                    std::ptr::addr_of_mut!(bout_p).cast(),
                    std::ptr::addr_of_mut!(next_nw).cast(),
                    std::ptr::addr_of_mut!(xnorm_p).cast(),
                    std::ptr::addr_of_mut!(t_mut).cast(),
                    std::ptr::addr_of_mut!(h_mut).cast(),
                    std::ptr::addr_of_mut!(eps_mut).cast(),
                    std::ptr::addr_of_mut!(add1_mut).cast(),
                    std::ptr::addr_of_mut!(lsc_mut).cast(),
                ];
                // SAFETY: residual_add_rmsnorm_bf16 adds FFN delta, applies layer_scalar, and pre-norms next layer/final.
                unsafe {
                    kernels.residual_add_rmsnorm_bf16.launch(
                        (t_u, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn run_hidden_forward_chunk(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<usize, RuntimeError> {
        let t_count = tokens.len();
        if t_count == 0 || t_count > UNIFIED_T_CHUNK {
            return Err(RuntimeError::InvalidArgument(format!(
                "invalid forward chunk len {t_count}"
            )));
        }

        let end_len = start_pos + t_count;
        let table_grew = self.kv_mgr.advance_seq_len(slot, end_len)?;
        if table_grew || t_count > 1 || start_pos == 0 {
            let pages = self.kv_mgr.slot_pages(slot)?;
            self.kv_pool
                .sync_slot_page_table(slot, pages, &self.stream)?;
        }

        self.scratch.tok_dev.htod_async(tokens, &self.stream)?;

        if t_count == 1 && self.opts.use_graphs {
            let kv_gt_128 = end_len > 128;
            let pos_u = [start_pos as u32];
            let sl_u = [end_len as u32];
            self.kv_pool.pos_dev.htod_async(&pos_u, &self.stream)?;
            self.kv_pool.seq_len_dev.htod_async(&sl_u, &self.stream)?;

            if let std::collections::hash_map::Entry::Vacant(e) =
                self.decode_graphs.entry((slot, kv_gt_128))
            {
                self.stream.begin_capture()?;
                Self::record_forward_chunk(
                    &self.ctx,
                    &self.stream,
                    &self.kernels,
                    &self.weights,
                    &self.kv_pool,
                    &self.scratch,
                    &self.config,
                    &self.opts,
                    slot,
                    1,
                    self.kv_pool.pos_dev.dev_ptr(),
                    0,
                    self.kv_pool.seq_len_dev.dev_ptr(),
                    0,
                    kv_gt_128,
                )?;
                let exec = self.stream.end_capture_instantiate()?;
                e.insert(exec);
            }
            self.decode_graphs[&(slot, kv_gt_128)].launch(&self.stream)?;
        } else {
            Self::record_forward_chunk(
                &self.ctx,
                &self.stream,
                &self.kernels,
                &self.weights,
                &self.kv_pool,
                &self.scratch,
                &self.config,
                &self.opts,
                slot,
                t_count,
                0,
                start_pos as u32,
                0,
                end_len as u32,
                end_len > 128,
            )?;
        }

        Ok(t_count - 1)
    }

    fn launch_lm_head_logits_row(&self, row_idx: usize) -> Result<(), RuntimeError> {
        let pdl = self.opts.use_pdl && self.ctx.info.cc_major >= 9;
        let mut h_p = self
            .scratch
            .x_norm
            .slice_ptr(row_idx * (self.config.hidden_size as usize) * 2);
        let mut out_p = self.scratch.lm_logits_dev.dev_ptr();
        let mut t_u = 1u32;
        let mut v_u = self.config.vocab_size;
        let mut h_u = self.config.hidden_size;

        match &self.weights.lm_head {
            QuantLinear::Bf16 { w, .. } => {
                let mut w_p = w.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(w_p).cast(),
                    std::ptr::addr_of_mut!(out_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: lm_head_logits_bf16 computes 4 vocab rows/CTA into lm_logits_dev[vocab].
                unsafe {
                    self.kernels.lm_head_logits_bf16.launch(
                        (v_u.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Fp8 { w, scales, .. } => {
                let mut w_p = w.dev_ptr();
                let mut s_p = scales.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(w_p).cast(),
                    std::ptr::addr_of_mut!(s_p).cast(),
                    std::ptr::addr_of_mut!(out_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: lm_head_logits_fp8 computes 4 vocab rows/CTA into lm_logits_dev[vocab].
                unsafe {
                    self.kernels.lm_head_logits_fp8.launch(
                        (v_u.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Nvfp4 { packed, scales, .. } => {
                let mut wp_p = packed.dev_ptr();
                let mut ws_p = scales.dev_ptr();
                let mut sc2 = self.weights.lm_head_nvfp4_scale2.unwrap_or(1.0);
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(wp_p).cast(),
                    std::ptr::addr_of_mut!(ws_p).cast(),
                    std::ptr::addr_of_mut!(sc2).cast(),
                    std::ptr::addr_of_mut!(out_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: lm_head_logits_nvfp4 computes 4 vocab rows/CTA into lm_logits_dev[vocab].
                unsafe {
                    self.kernels.lm_head_logits_nvfp4.launch(
                        (v_u.div_ceil(4), 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
        }

        if let Some(cap) = self.config.final_logit_softcapping
            && cap > 0.0
        {
            let mut cap_mut = cap;
            let mut n_mut = v_u;
            let mut sc_params = [
                std::ptr::addr_of_mut!(out_p).cast(),
                std::ptr::addr_of_mut!(n_mut).cast(),
                std::ptr::addr_of_mut!(cap_mut).cast(),
            ];
            // SAFETY: logit_softcap_f32 updates lm_logits_dev[vocab] in-place.
            unsafe {
                self.kernels.logit_softcap_f32.launch(
                    (v_u.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    0,
                    &self.stream,
                    pdl,
                    &mut sc_params,
                )?;
            }
        }
        Ok(())
    }

    fn read_logits_row(&self, row_idx: usize, out_logits: &mut [f32]) -> Result<(), RuntimeError> {
        let vocab = self.config.vocab_size as usize;
        self.launch_lm_head_logits_row(row_idx)?;
        self.scratch
            .lm_logits_dev
            .dtoh_async(&mut out_logits[..vocab], &self.stream)?;
        self.stream.sync()?;
        Ok(())
    }

    fn launch_lm_head_topk_row(&self, row_idx: usize, k_top: usize, apply_softcap: bool) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        let pdl = self.opts.use_pdl && self.ctx.info.cc_major >= 9;
        let k_clamped = k_top.clamp(1, UNIFIED_MAX_GPU_TOPK);
        let mut h_p = self
            .scratch
            .x_norm
            .slice_ptr(row_idx * (self.config.hidden_size as usize) * 2);
        let mut ps_p = self.scratch.lm_topk_part_scores.dev_ptr();
        let mut pi_p = self.scratch.lm_topk_part_ids.dev_ptr();
        let mut os_p = self.scratch.lm_topk_out_scores.dev_ptr();
        let mut oi_p = self.scratch.lm_topk_out_ids.dev_ptr();
        let mut t_u = 1u32;
        let mut v_u = self.config.vocab_size;
        let mut h_u = self.config.hidden_size;
        let mut n_parts = v_u.div_ceil(64).clamp(1, UNIFIED_MAX_TOPK_PARTS as u32);

        match &self.weights.lm_head {
            QuantLinear::Bf16 { w, .. } => {
                let mut w_p = w.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(w_p).cast(),
                    std::ptr::addr_of_mut!(ps_p).cast(),
                    std::ptr::addr_of_mut!(pi_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(n_parts).cast(),
                ];
                // SAFETY: lm_head_topk_bf16 writes n_parts * 16 candidate scores/IDs.
                unsafe {
                    self.kernels.lm_head_topk_bf16.launch(
                        (n_parts, 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Fp8 { w, scales, .. } => {
                let mut w_p = w.dev_ptr();
                let mut s_p = scales.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(w_p).cast(),
                    std::ptr::addr_of_mut!(s_p).cast(),
                    std::ptr::addr_of_mut!(ps_p).cast(),
                    std::ptr::addr_of_mut!(pi_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(n_parts).cast(),
                ];
                // SAFETY: lm_head_topk_fp8 writes n_parts * 16 candidate scores/IDs.
                unsafe {
                    self.kernels.lm_head_topk_fp8.launch(
                        (n_parts, 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Nvfp4 { packed, scales, .. } => {
                let mut wp_p = packed.dev_ptr();
                let mut ws_p = scales.dev_ptr();
                let mut sc2 = self.weights.lm_head_nvfp4_scale2.unwrap_or(1.0);
                let mut params = [
                    std::ptr::addr_of_mut!(h_p).cast(),
                    std::ptr::addr_of_mut!(wp_p).cast(),
                    std::ptr::addr_of_mut!(ws_p).cast(),
                    std::ptr::addr_of_mut!(sc2).cast(),
                    std::ptr::addr_of_mut!(ps_p).cast(),
                    std::ptr::addr_of_mut!(pi_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(n_parts).cast(),
                ];
                // SAFETY: lm_head_topk_nvfp4 writes n_parts * 16 candidate scores/IDs.
                unsafe {
                    self.kernels.lm_head_topk_nvfp4.launch(
                        (n_parts, 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
        }

        let mut k_u = k_clamped as u32;
        let mut cap_mut = if apply_softcap {
            self.config.final_logit_softcapping.unwrap_or(0.0)
        } else {
            0.0
        };
        let mut red_params = [
            std::ptr::addr_of_mut!(ps_p).cast(),
            std::ptr::addr_of_mut!(pi_p).cast(),
            std::ptr::addr_of_mut!(os_p).cast(),
            std::ptr::addr_of_mut!(oi_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(n_parts).cast(),
            std::ptr::addr_of_mut!(k_u).cast(),
            std::ptr::addr_of_mut!(cap_mut).cast(),
        ];
        // SAFETY: lm_head_topk_reduce reduces n_parts*16 entries into k_clamped outputs cleanly.
        unsafe {
            self.kernels.lm_head_topk_reduce.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                &self.stream,
                pdl,
                &mut red_params,
            )?;
        }

        let mut scores = vec![0.0f32; UNIFIED_MAX_GPU_TOPK];
        let mut ids = vec![u32::MAX; UNIFIED_MAX_GPU_TOPK];
        self.scratch
            .lm_topk_out_scores
            .dtoh_async(&mut scores, &self.stream)?;
        self.scratch
            .lm_topk_out_ids
            .dtoh_async(&mut ids, &self.stream)?;
        self.stream.sync()?;
        scores.truncate(k_clamped);
        ids.truncate(k_clamped);
        Ok((scores, ids))
    }

    fn greedy_argmax_rows_into(&self, start_row: usize, out: &mut [u32]) -> Result<(), RuntimeError> {
        let count = out.len();
        if count == 0 {
            return Ok(());
        }
        if start_row + count > UNIFIED_T_CHUNK {
            return Err(RuntimeError::InvalidArgument(format!(
                "greedy_argmax_rows range [{start_row}..{}) exceeds chunk limit {UNIFIED_T_CHUNK}",
                start_row + count
            )));
        }
        let pdl = self.opts.use_pdl && self.ctx.info.cc_major >= 9;
        let h_u = self.config.hidden_size;
        if h_u <= 3072 && h_u.is_multiple_of(32) {
            self.scratch
                .lm_best_packed
                .memset_zero_async(count * 8, &self.stream)?;
            let mut h_p = self
                .scratch
                .x_norm
                .slice_ptr(start_row * (h_u as usize) * 2);
            let mut bp_p = self.scratch.lm_best_packed.dev_ptr();
            let mut arg_p = self.scratch.lm_argmax_out.dev_ptr();
            let mut t_u = count as u32;
            let mut v_u = self.config.vocab_size;
            let mut h_u_mut = h_u;
            let full_smem = 8 * h_u * 2;
            let full_ctas = (self.sm_count * 2).clamp(32, 512);
            let grid_y = t_u.div_ceil(8);

            match &self.weights.lm_head {
                QuantLinear::Bf16 { w, .. } => {
                    let mut w_p = w.dev_ptr();
                    let mut params = [
                        std::ptr::addr_of_mut!(h_p).cast(),
                        std::ptr::addr_of_mut!(w_p).cast(),
                        std::ptr::addr_of_mut!(bp_p).cast(),
                        std::ptr::addr_of_mut!(t_u).cast(),
                        std::ptr::addr_of_mut!(v_u).cast(),
                        std::ptr::addr_of_mut!(h_u_mut).cast(),
                    ];
                    // SAFETY: lm_head_full_argmax_bf16 computes row argmax into lm_best_packed[0..t_u].
                    unsafe {
                        self.kernels.lm_head_full_argmax_bf16.launch(
                            (full_ctas, grid_y, 1),
                            (128, 1, 1),
                            full_smem,
                            &self.stream,
                            false,
                            &mut params,
                        )?;
                    }
                }
                QuantLinear::Fp8 { w, scales, .. } => {
                    let mut w_p = w.dev_ptr();
                    let mut s_p = scales.dev_ptr();
                    let mut params = [
                        std::ptr::addr_of_mut!(h_p).cast(),
                        std::ptr::addr_of_mut!(w_p).cast(),
                        std::ptr::addr_of_mut!(s_p).cast(),
                        std::ptr::addr_of_mut!(bp_p).cast(),
                        std::ptr::addr_of_mut!(t_u).cast(),
                        std::ptr::addr_of_mut!(v_u).cast(),
                        std::ptr::addr_of_mut!(h_u_mut).cast(),
                    ];
                    // SAFETY: lm_head_full_argmax_fp8 computes row argmax into lm_best_packed[0..t_u].
                    unsafe {
                        self.kernels.lm_head_full_argmax_fp8.launch(
                            (full_ctas, grid_y, 1),
                            (128, 1, 1),
                            full_smem,
                            &self.stream,
                            false,
                            &mut params,
                        )?;
                    }
                }
                QuantLinear::Nvfp4 {
                    packed,
                    scales,
                    scale2,
                    ..
                } => {
                    let mut wp_p = packed.dev_ptr();
                    let mut ws_p = scales.dev_ptr();
                    let mut s2_p = scale2.dev_ptr();
                    let mut params = [
                        std::ptr::addr_of_mut!(h_p).cast(),
                        std::ptr::addr_of_mut!(wp_p).cast(),
                        std::ptr::addr_of_mut!(ws_p).cast(),
                        std::ptr::addr_of_mut!(s2_p).cast(),
                        std::ptr::addr_of_mut!(bp_p).cast(),
                        std::ptr::addr_of_mut!(t_u).cast(),
                        std::ptr::addr_of_mut!(v_u).cast(),
                        std::ptr::addr_of_mut!(h_u_mut).cast(),
                    ];
                    // SAFETY: lm_head_full_argmax_nvfp4 computes row argmax into lm_best_packed[0..t_u].
                    unsafe {
                        self.kernels.lm_head_full_argmax_nvfp4.launch(
                            (full_ctas, grid_y, 1),
                            (128, 1, 1),
                            full_smem,
                            &self.stream,
                            false,
                            &mut params,
                        )?;
                    }
                }
            }

            let mut unpk_params = [
                std::ptr::addr_of_mut!(bp_p).cast(),
                std::ptr::addr_of_mut!(arg_p).cast(),
                std::ptr::addr_of_mut!(t_u).cast(),
            ];
            // SAFETY: lm_head_unpack_argmax extracts best token IDs to lm_argmax_out[0..t_u].
            unsafe {
                self.kernels.lm_head_unpack_argmax.launch(
                    (1, 1, 1),
                    (64, 1, 1),
                    0,
                    &self.stream,
                    pdl,
                    &mut unpk_params,
                )?;
            }
            self.scratch.lm_argmax_out.dtoh_async(out, &self.stream)?;
            self.stream.sync()?;
            return Ok(());
        }

        for (r, dst) in out.iter_mut().enumerate() {
            let (_, ids) = self.launch_lm_head_topk_row(start_row + r, 1, false)?;
            *dst = ids.first().copied().unwrap_or(0);
        }
        Ok(())
    }

    pub fn greedy_argmax_rows(
        &self,
        start_row: usize,
        count: usize,
    ) -> Result<Vec<u32>, RuntimeError> {
        let mut out = vec![0u32; count];
        self.greedy_argmax_rows_into(start_row, &mut out)?;
        Ok(out)
    }

    fn greedy_argmax_row(&self, row_idx: usize) -> Result<u32, RuntimeError> {
        let mut tok = [0u32; 1];
        self.greedy_argmax_rows_into(row_idx, &mut tok)?;
        Ok(tok[0])
    }

    fn run_prefill_sequence(&mut self, slot: usize, tokens: &[u32]) -> Result<usize, RuntimeError> {
        let matched = self.kv_mgr.prepare_prefill(slot, tokens)?;
        let pages = self.kv_mgr.slot_pages(slot)?;
        self.kv_pool
            .sync_slot_page_table(slot, pages, &self.stream)?;

        let mut last_row = 0usize;
        let mut cursor = matched;
        while cursor < tokens.len() {
            let chunk_end = (cursor + UNIFIED_T_CHUNK).min(tokens.len());
            last_row = self.run_hidden_forward_chunk(slot, &tokens[cursor..chunk_end], cursor)?;
            cursor = chunk_end;
        }
        Ok(last_row)
    }

    pub fn prefill_with_logits(
        &mut self,
        slot: usize,
        tokens: &[u32],
    ) -> Result<(u32, Vec<f32>), RuntimeError> {
        let last_row = self.run_prefill_sequence(slot, tokens)?;
        let vocab = self.config.vocab_size as usize;
        let mut logits = vec![0.0f32; vocab];
        self.read_logits_row(last_row, &mut logits)?;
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
        let start_pos = self.kv_mgr.slot_seq_len(slot)?;
        let last_row = self.run_hidden_forward_chunk(slot, &[token], start_pos)?;
        self.read_logits_row(last_row, out_logits)?;
        let vocab = self.config.vocab_size as usize;
        let next_tok = sample_logits(
            &out_logits[..vocab],
            None,
            None,
            &[token],
            &SamplingParams::default(),
            &mut SplitMix64(1),
        )
        .unwrap_or(0);
        Ok(next_tok)
    }

    pub fn decode_step_greedy(&mut self, slot: usize, token: u32) -> Result<u32, RuntimeError> {
        let start_pos = self.kv_mgr.slot_seq_len(slot)?;
        let last_row = self.run_hidden_forward_chunk(slot, &[token], start_pos)?;
        self.greedy_argmax_row(last_row)
    }

    pub fn prefill_greedy(&mut self, slot: usize, tokens: &[u32]) -> Result<u32, RuntimeError> {
        if tokens.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "prefill_greedy requires non-empty tokens".into(),
            ));
        }
        let last_row = self.run_prefill_sequence(slot, tokens)?;
        self.greedy_argmax_row(last_row)
    }

    pub fn hidden_states(&mut self, tokens: &[u32]) -> Result<Vec<f32>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        self.kv_mgr.reset_slot(0)?;
        let hidden = self.config.hidden_size as usize;
        let mut out = Vec::with_capacity(tokens.len() * hidden);
        let mut bf16_buf = vec![0u16; tokens.len().min(UNIFIED_T_CHUNK) * hidden];
        let mut cursor = 0usize;
        for chunk in tokens.chunks(UNIFIED_T_CHUNK) {
            let _last_row = self.run_hidden_forward_chunk(0, chunk, cursor)?;
            let elem_count = chunk.len() * hidden;
            self.scratch
                .x_norm
                .dtoh_async(&mut bf16_buf[..elem_count], &self.stream)?;
            self.stream.sync()?;
            out.extend(
                bf16_buf[..elem_count]
                    .iter()
                    .copied()
                    .map(|b| half::bf16::from_bits(b).to_f32()),
            );
            cursor += chunk.len();
        }
        self.kv_mgr.reset_slot(0)?;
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
        let (tokens, stats, _) = self.generate_stream_with_guard(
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
        Ok((tokens, stats))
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
            let mut v = Vec::with_capacity(prompt_ids.len() + max_new_tokens);
            v.extend_from_slice(prompt_ids);
            v
        } else {
            Vec::new()
        };
        let mut bitmask = automaton.as_ref().map(|_| TokenBitmask::new(vocab));
        let mut logits_buf: Vec<f32> = Vec::new();
        let mut rng = SplitMix64(sampling.seed);

        let pick_token = |engine: &Self,
                          row_idx: usize,
                          hist: &[u32],
                          aut: &mut Option<&mut JsonSchemaAutomaton>,
                          bm: &mut Option<TokenBitmask>,
                          logits: &mut Vec<f32>,
                          guard_action: Option<GuardAction>,
                          schema_active: bool,
                          rng: &mut SplitMix64|
         -> Result<Option<(u32, bool)>, RuntimeError> {
            let mut active_bias = None;
            if let Some(action) = guard_action {
                match action {
                    GuardAction::StopRepetition => return Ok(None),
                    GuardAction::ForceToken(forced_tok) => {
                        if schema_active && let Some(aut_ref) = aut.as_deref_mut() {
                            if aut_ref
                                .try_accept_token(forced_tok)
                                .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                            {
                                return Ok(Some((forced_tok, false)));
                            }
                        } else {
                            return Ok(Some((forced_tok, false)));
                        }
                    }
                    GuardAction::BiasToken { token, bias } => {
                        active_bias = Some((token, bias));
                    }
                    GuardAction::Continue => {}
                }
            }

            if schema_active && let Some(aut_ref) = aut.as_deref_mut() {
                let bm_ref = bm.as_mut().expect("bitmask allocated with automaton");
                match aut_ref
                    .compute_mask_into(bm_ref)
                    .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                {
                    MaskResult::Terminated => return Ok(None),
                    MaskResult::ForcedTokens(ff) => {
                        if let Some(&forced_tok) = ff.first() {
                            let _ = aut_ref.try_accept_token(forced_tok); // ignore: best-effort advance
                            return Ok(Some((forced_tok, true)));
                        }
                        return Ok(None);
                    }
                    MaskResult::AllAllowed => {
                        if logits.len() != vocab {
                            logits.resize(vocab, 0.0);
                        }
                        engine.read_logits_row(row_idx, logits)?;
                        let tok = sample_logits_with_bias(
                            logits,
                            None,
                            None,
                            hist,
                            sampling,
                            active_bias,
                            rng,
                        )
                        .unwrap_or(0);
                        let _ = aut_ref.try_accept_token(tok); // ignore: best-effort advance
                        return Ok(Some((tok, false)));
                    }
                    MaskResult::Bitmask(_) => {
                        if logits.len() != vocab {
                            logits.resize(vocab, 0.0);
                        }
                        engine.read_logits_row(row_idx, logits)?;
                        let tok = sample_logits_with_bias(
                            logits,
                            Some(bm_ref),
                            None,
                            hist,
                            sampling,
                            active_bias,
                            rng,
                        )
                        .unwrap_or(0);
                        let _ = aut_ref.try_accept_token(tok); // ignore: best-effort advance
                        return Ok(Some((tok, false)));
                    }
                }
            }

            let need_full = sampling.needs_full_logits(hist, active_bias);
            let is_greedy = !sampling.temperature.is_finite()
                || sampling.temperature <= 0.0
                || sampling.top_k == 1;
            if !need_full && is_greedy {
                return Ok(Some((engine.greedy_argmax_row(row_idx)?, false)));
            }
            if !need_full
                && sampling.top_k > 1
                && sampling.top_k <= UNIFIED_MAX_GPU_TOPK
            {
                let (scores, ids) = engine.launch_lm_head_topk_row(row_idx, sampling.top_k, true)?;
                return Ok(Some((sample_topk_candidates(&scores, &ids, sampling, rng), false)));
            }

            if logits.len() != vocab {
                logits.resize(vocab, 0.0);
            }
            engine.read_logits_row(row_idx, logits)?;
            let tok = sample_logits_with_bias(
                logits,
                None,
                None,
                hist,
                sampling,
                active_bias,
                rng,
            )
            .unwrap_or(0);
            Ok(Some((tok, false)))
        };

        let last_row = self.run_prefill_sequence(slot, prompt_ids)?;
        let mut ttft_ms: Option<f64> = None;
        let mut decode_start: Option<Instant> = None;

        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut repetition_stopped = false;
        let mut utf8_tail = [0u8; 8];
        let mut utf8_len = 0usize;
        let mut piece_scratch = [0u8; 64];

        if max_new_tokens > 0 && !cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            let mut row_idx = last_row;
            for step in 0..max_new_tokens {
                if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                    break;
                }
                let guard_action = guard.as_deref().map(LoopGuard::next_action);
                if guard_action == Some(GuardAction::StopRepetition) {
                    repetition_stopped = true;
                    break;
                }
                let schema_active = automaton.is_some()
                    && (!defer_schema_until_answer
                        || !guard.as_deref().is_some_and(LoopGuard::in_thinking));

                if step > 0 {
                    let prev_tok = *generated.last().expect("step > 0 implies generated non-empty");
                    let start_pos = self.kv_mgr.slot_seq_len(slot)?;
                    row_idx = self.run_hidden_forward_chunk(slot, &[prev_tok], start_pos)?;
                }

                let picked = pick_token(
                    self,
                    row_idx,
                    &history,
                    &mut automaton,
                    &mut bitmask,
                    &mut logits_buf,
                    guard_action,
                    schema_active,
                    &mut rng,
                )?;
                if step == 0 {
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

        let ttft_ms = if let Some(ms) = ttft_ms {
            ms
        } else {
            self.stream.sync()?;
            t0.elapsed().as_secs_f64() * 1000.0
        };
        let decode_ms = decode_start
            .map(|start| start.elapsed().as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let gen_decode_cnt = generated.len().saturating_sub(1);
        let decode_tps = if gen_decode_cnt > 0 && decode_ms > 0.0 {
            (gen_decode_cnt as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let active_bytes = self.weights.total_vram_bytes as u64;
        let effective_bw = if decode_tps > 0.0 {
            (active_bytes as f64) * decode_tps / 1e9
        } else {
            0.0
        };
        let vram_used =
            self.weights.total_vram_bytes + self.kv_pool.total_vram_bytes + self.scratch.total_vram_bytes;
        let (_free_b, vram_total) = self.ctx.mem_free_total().unwrap_or((0, vram_used));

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
            sm_count: self.ctx.info.sm_count,
            measured_d2d_gb_s: self.measured_d2d_gb_s,
            theoretical_bw_gb_s: self.ctx.info.theoretical_bw_gb_s(),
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
}

pub(crate) fn decode_guard_piece<'a>(
    tok: u32,
    tokenizer: Option<&'a Tokenizer>,
    tail: &mut [u8; 8],
    tail_len: &mut usize,
    scratch: &'a mut [u8; 64],
) -> &'a str {
    let Some(bytes) = tokenizer.and_then(|t| t.token_bytes(tok)) else {
        return "";
    };
    if *tail_len == 0
        && let Ok(s) = std::str::from_utf8(bytes)
    {
        return s;
    }
    let mut out_len = 0usize;
    let mut idx = 0usize;
    while idx < bytes.len() && out_len < scratch.len() {
        if *tail_len == 0 {
            match std::str::from_utf8(&bytes[idx..]) {
                Ok(rest) => {
                    let mut take = rest.len().min(scratch.len() - out_len);
                    while take > 0 && !rest.is_char_boundary(take) {
                        take -= 1;
                    }
                    scratch[out_len..out_len + take].copy_from_slice(&rest.as_bytes()[..take]);
                    out_len += take;
                    break;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        let take = valid.min(scratch.len() - out_len);
                        scratch[out_len..out_len + take].copy_from_slice(&bytes[idx..idx + take]);
                        out_len += take;
                        idx += valid;
                    }
                    if err.error_len().is_none() {
                        let rem = bytes.len() - idx;
                        if rem <= tail.len() {
                            tail[..rem].copy_from_slice(&bytes[idx..]);
                            *tail_len = rem;
                        }
                        break;
                    }
                    idx += err.error_len().unwrap_or(1);
                }
            }
        } else {
            let take = (tail.len() - *tail_len).min(bytes.len() - idx);
            if take == 0 {
                *tail_len = 0;
                continue;
            }
            tail[*tail_len..*tail_len + take].copy_from_slice(&bytes[idx..idx + take]);
            *tail_len += take;
            idx += take;
            match std::str::from_utf8(&tail[..*tail_len]) {
                Ok(s) => {
                    let cp = s.len().min(scratch.len() - out_len);
                    scratch[out_len..out_len + cp].copy_from_slice(&s.as_bytes()[..cp]);
                    out_len += cp;
                    *tail_len = 0;
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    if valid > 0 {
                        let cp = valid.min(scratch.len() - out_len);
                        scratch[out_len..out_len + cp].copy_from_slice(&tail[..cp]);
                        out_len += cp;
                        tail.copy_within(valid..*tail_len, 0);
                        *tail_len -= valid;
                    } else if let Some(bad) = err.error_len() {
                        tail.copy_within(bad..*tail_len, 0);
                        *tail_len -= bad;
                    }
                }
            }
        }
    }
    std::str::from_utf8(&scratch[..out_len]).unwrap_or("")
}
