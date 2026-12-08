use crate::engine::RuntimeError;
use crate::qwen4::dflash::DFlash2Module;
use crate::sampling::{
    TopKAdjustedOutcome, sample_logits, sample_topk_candidates_with_adjustments,
};
use crate::qwen4::weights::{AttnBranchWeights, QuantLinear, QuantSwiGlu, Qwen4Kernels, Qwen4Weights};
use crate::qwen4::{
    CapturedRoundGraph, LmHeadMode, QWEN4_GPU_TOPK, QWEN4_MAX_TOPK_PARTS, QWEN4_QSA_SPLITS,
    QWEN4_T_MAX, Qwen4Dims, Qwen4Engine, Qwen4Options, Qwen4Profile, Qwen4RunStats,
    Qwen4SamplingParams, SpecMode,
};
use athanor_quant::ple::{NgramHistory, PLE_TOKEN_BYTES};
use athanor_quant::ptx::LinearEpilogue;
use athanor_quant::{
    CudaBuffer, CudaDriverContext, CudaEvent, CudaPinnedBuf, CudaStream, HostPleStore, QuantError,
};
use athanor_sched::spec::SplitMix64;
use athanor_sched::voi::SpecArbiterPlan;
use athanor_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub const QWEN4_MAX_LM_SURV: usize = 8192;

#[derive(Clone, Copy, Debug)]
pub(crate) struct FusedGrNormParams {
    pub hc_norm_ptr: u64,
    pub xn_ptr: u64,
    pub w_stride: u32,
    pub add_one: f32,
    pub eps: f32,
}

pub struct Qwen4State {
    pub gdn_state_arena: CudaBuffer,
    pub gdn_state_scale: CudaBuffer,
    pub gdn_conv_states: CudaBuffer,
    pub gdn_trace_decay: CudaBuffer,
    pub gdn_trace_k: CudaBuffer,
    pub gdn_trace_delta: CudaBuffer,
    pub gdn_trace_conv: CudaBuffer,
    pub gdn_layer_table: CudaBuffer,
    pub gdn_state_stride: usize,
    pub gdn_scale_stride: usize,
    pub gdn_conv_stride: usize,
    pub gdn_tr_decay_stride: usize,
    pub gdn_tr_kd_stride: usize,
    pub gdn_tr_conv_stride: usize,
    pub ple_conv_state: CudaBuffer,
    pub ple_fp8_dev: CudaBuffer,
    pub ple_bf16_dev: CudaBuffer,
    pub ple_k_dev: CudaBuffer,
    pub ple_v_dev: CudaBuffer,
    pub ple_u_dev: CudaBuffer,
    pub ple_c_dev: CudaBuffer,
    pub qsa_kv_k: Vec<CudaBuffer>,
    pub qsa_kv_v: Vec<CudaBuffer>,
    pub qsa_kv_scale_k: Vec<CudaBuffer>,
    pub qsa_kv_scale_v: Vec<CudaBuffer>,
    pub qsa_raw_ik: Vec<CudaBuffer>,
    pub qsa_pooled_k: Vec<CudaBuffer>,
    pub qsa_scores: CudaBuffer,
    pub qsa_sel_blocks: CudaBuffer,
    pub qsa_sel_counts: CudaBuffer,
    pub qsa_splitk_o: CudaBuffer,
    pub qsa_splitk_m: CudaBuffer,
    pub qsa_splitk_l: CudaBuffer,
    pub max_blocks: usize,
    pub tok_ids_dev: CudaBuffer,
    pub r: CudaBuffer,
    pub xn: CudaBuffer,
    pub gr_r: CudaBuffer,
    pub gr_inj: CudaBuffer,
    pub gr_down_part: CudaBuffer,
    pub lin_splitk_part: CudaBuffer,
    pub x: CudaBuffer,
    pub qkv: CudaBuffer,
    pub z: CudaBuffer,
    pub g_a: CudaBuffer,
    pub g_b: CudaBuffer,
    pub g_out: CudaBuffer,
    pub beta_out: CudaBuffer,
    pub gdn_y: CudaBuffer,
    pub q_gate: CudaBuffer,
    pub k_in: CudaBuffer,
    pub v_in: CudaBuffer,
    pub iqk: CudaBuffer,
    pub q_rot: CudaBuffer,
    pub gate_buf: CudaBuffer,
    pub iq_rot: CudaBuffer,
    pub qsa_y: CudaBuffer,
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
    pub final_h: CudaBuffer,
    pub h_norm: CudaBuffer,
    pub h_sketch: CudaBuffer,
    pub best_packed: CudaBuffer,
    pub surv_clusters: CudaBuffer,
    pub surv_counts: CudaBuffer,
    pub surv_ids: CudaBuffer,
    pub target_argmax: CudaBuffer,
    pub lm_topk_part_scores: CudaBuffer,
    pub lm_topk_part_ids: CudaBuffer,
    pub lm_topk_out_scores: CudaBuffer,
    pub lm_topk_out_ids: CudaBuffer,
    pub emitted_tokens: CudaBuffer,
    pub scb_accept: CudaBuffer,
    pub scb_next_tok: CudaBuffer,
    pub scb_pos: CudaBuffer,
    pub tap_buf: CudaBuffer,
    pub tmp_tap: CudaBuffer,
    pub ple_pinned: CudaPinnedBuf,
    pub scb_pinned: CudaPinnedBuf,
    pub tok_in_pinned: CudaPinnedBuf,
    pub topk_scores_pinned: CudaPinnedBuf,
    pub topk_ids_pinned: CudaPinnedBuf,
    pub ple_history: NgramHistory,
    pub stream_aux: CudaStream,
    pub stream_dflash: CudaStream,
    pub ev_aux_start: CudaEvent,
    pub ev_aux_done: CudaEvent,
    pub ev_taps_ready: CudaEvent,
    pub ev_ingest_done: CudaEvent,
    pub ev_verify_done: CudaEvent,
    pub ev_draft_done: CudaEvent,
    pub sm_count: u32,
    pub total_vram_bytes: usize,
}

impl Qwen4State {
    pub fn allocate(
        ctx: &Arc<CudaDriverContext>,
        stream: &CudaStream,
        weights: &Qwen4Weights,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
    ) -> Result<Self, RuntimeError> {
        let g_layers = dims.gdn_layer_count;
        let state_elem = if opts.gdn_state.is_fp16() { 2 } else { 4 };
        let gdn_state_stride = dims.gdn_v_heads * dims.gdn_head_dim * dims.gdn_head_dim * state_elem;
        let gdn_scale_stride = dims.gdn_v_heads * 8 * dims.gdn_head_dim * 4;
        let gdn_conv_stride = 3 * dims.gdn_d_tot * 2;
        let gdn_tr_decay_stride = QWEN4_T_MAX * dims.gdn_v_heads * 4;
        let gdn_tr_kd_stride = QWEN4_T_MAX * dims.gdn_v_heads * dims.gdn_head_dim * 4;
        let gdn_tr_conv_stride = QWEN4_T_MAX * dims.gdn_d_tot * 2;

        let gdn_state_arena = ctx.alloc(g_layers * gdn_state_stride)?;
        let gdn_state_scale = ctx.alloc(g_layers * gdn_scale_stride)?;
        let gdn_conv_states = ctx.alloc(g_layers * gdn_conv_stride)?;
        let gdn_trace_decay = ctx.alloc(g_layers * gdn_tr_decay_stride)?;
        let gdn_trace_k = ctx.alloc(g_layers * gdn_tr_kd_stride)?;
        let gdn_trace_delta = ctx.alloc(g_layers * gdn_tr_kd_stride)?;
        let gdn_trace_conv = ctx.alloc(g_layers * gdn_tr_conv_stride)?;
        let gdn_layer_table = ctx.alloc(g_layers * 7 * 8)?;

        // Configure ChronoState-L2 persisting L2 cache window sized cleanly to hardware/RTX5090 budget.
        let l2_cap_bytes = opts.l2_cap_mb * 1024 * 1024;
        let pin_bytes = gdn_state_arena
            .bytes
            .min(ctx.info.persisting_l2_max_bytes)
            .min(l2_cap_bytes);
        if pin_bytes > 0 {
            ctx.set_persisting_l2_cache_size(pin_bytes)?;
            stream.set_l2_persisting_window(gdn_state_arena.dev_ptr(), pin_bytes, 1.0)?;
        }

        let mut table_host = vec![0u64; g_layers * 7];
        for l in 0..g_layers {
            let base = l * 7;
            table_host[base] = gdn_state_arena.slice_ptr(l * gdn_state_stride);
            table_host[base + 1] = gdn_state_scale.slice_ptr(l * gdn_scale_stride);
            table_host[base + 2] = gdn_trace_decay.slice_ptr(l * gdn_tr_decay_stride);
            table_host[base + 3] = gdn_trace_k.slice_ptr(l * gdn_tr_kd_stride);
            table_host[base + 4] = gdn_trace_delta.slice_ptr(l * gdn_tr_kd_stride);
            table_host[base + 5] = gdn_conv_states.slice_ptr(l * gdn_conv_stride);
            table_host[base + 6] = gdn_trace_conv.slice_ptr(l * gdn_tr_conv_stride);
        }
        gdn_layer_table.htod_async(&table_host, stream)?;

        let sh_dim = dims.hc_count * dims.hidden_size;
        let q_layers = dims.qsa_layer_count;
        let kv_elem = if opts.kv_cache.is_int8() { 1 } else { 2 };
        let kv_bytes = opts.max_seq_len * dims.num_kv_heads * dims.head_dim * kv_elem;
        let kv_sc_bytes = opts.max_seq_len * dims.num_kv_heads * 4;
        let max_blocks = opts.max_seq_len.div_ceil(dims.idx_compress_ratio).max(1);
        let raw_ik_bytes = opts.max_seq_len * dims.idx_head_dim * 2;
        let pooled_k_bytes = max_blocks * dims.idx_head_dim * 4;

        let mut qsa_kv_k = Vec::with_capacity(q_layers);
        let mut qsa_kv_v = Vec::with_capacity(q_layers);
        let mut qsa_kv_scale_k = Vec::with_capacity(q_layers);
        let mut qsa_kv_scale_v = Vec::with_capacity(q_layers);
        let mut qsa_raw_ik = Vec::with_capacity(q_layers);
        let mut qsa_pooled_k = Vec::with_capacity(q_layers);
        for _ in 0..q_layers {
            qsa_kv_k.push(ctx.alloc(kv_bytes)?);
            qsa_kv_v.push(ctx.alloc(kv_bytes)?);
            qsa_kv_scale_k.push(ctx.alloc(kv_sc_bytes.max(16))?);
            qsa_kv_scale_v.push(ctx.alloc(kv_sc_bytes.max(16))?);
            qsa_raw_ik.push(ctx.alloc(raw_ik_bytes)?);
            qsa_pooled_k.push(ctx.alloc(pooled_k_bytes)?);
        }

        let max_unique = QWEN4_T_MAX * dims.top_k;
        let split_elems = QWEN4_T_MAX * dims.num_heads * QWEN4_QSA_SPLITS;
        let ple_pinned = ctx.alloc_pinned(QWEN4_T_MAX * PLE_TOKEN_BYTES)?;
        let scb_pinned = ctx.alloc_pinned(64 * 4)?;
        let tok_in_pinned = ctx.alloc_pinned(4)?;
        let topk_scores_pinned = ctx.alloc_pinned(QWEN4_GPU_TOPK * 4)?;
        let topk_ids_pinned = ctx.alloc_pinned(QWEN4_GPU_TOPK * 4)?;

        let mut st = Self {
            gdn_state_arena,
            gdn_state_scale,
            gdn_conv_states,
            gdn_trace_decay,
            gdn_trace_k,
            gdn_trace_delta,
            gdn_trace_conv,
            gdn_layer_table,
            gdn_state_stride,
            gdn_scale_stride,
            gdn_conv_stride,
            gdn_tr_decay_stride,
            gdn_tr_kd_stride,
            gdn_tr_conv_stride,
            ple_conv_state: ctx.alloc(9 * sh_dim * 2)?,
            ple_fp8_dev: ctx.alloc(QWEN4_T_MAX * PLE_TOKEN_BYTES)?,
            ple_bf16_dev: ctx.alloc(QWEN4_T_MAX * dims.hidden_size * 2)?,
            ple_k_dev: ctx.alloc(QWEN4_T_MAX * sh_dim * 2)?,
            ple_v_dev: ctx.alloc(QWEN4_T_MAX * dims.hidden_size * 2)?,
            ple_u_dev: ctx.alloc(QWEN4_T_MAX * sh_dim * 2)?,
            ple_c_dev: ctx.alloc(QWEN4_T_MAX * sh_dim * 2)?,
            qsa_kv_k,
            qsa_kv_v,
            qsa_kv_scale_k,
            qsa_kv_scale_v,
            qsa_raw_ik,
            qsa_pooled_k,
            qsa_scores: ctx.alloc(QWEN4_T_MAX * max_blocks * 4)?,
            qsa_sel_blocks: ctx.alloc(QWEN4_T_MAX * 512 * 4)?,
            qsa_sel_counts: ctx.alloc(QWEN4_T_MAX * 4)?,
            qsa_splitk_o: ctx.alloc(split_elems * dims.head_dim * 4)?,
            qsa_splitk_m: ctx.alloc(split_elems * 4)?,
            qsa_splitk_l: ctx.alloc(split_elems * 4)?,
            max_blocks,
            tok_ids_dev: ctx.alloc(QWEN4_T_MAX * 4)?,
            r: ctx.alloc(QWEN4_T_MAX * sh_dim * 2)?,
            xn: ctx.alloc(QWEN4_T_MAX * sh_dim * 2)?,
            gr_r: ctx.alloc(QWEN4_T_MAX * dims.hc_lowrank * 2)?,
            gr_inj: ctx.alloc(QWEN4_T_MAX * dims.hc_count * 4)?,
            gr_down_part: ctx.alloc(
                QWEN4_T_MAX * (dims.hc_lowrank + dims.hc_count) * sh_dim.div_ceil(256) * 4,
            )?,
            lin_splitk_part: ctx.alloc(QWEN4_T_MAX * dims.hidden_size * 16 * 4)?,
            x: ctx.alloc(QWEN4_T_MAX * dims.hidden_size * 2)?,
            qkv: ctx.alloc(QWEN4_T_MAX * dims.gdn_d_tot * 2)?,
            z: ctx.alloc(QWEN4_T_MAX * dims.gdn_v_heads * dims.gdn_head_dim * 2)?,
            g_a: ctx.alloc(QWEN4_T_MAX * dims.gdn_v_heads * 2)?,
            g_b: ctx.alloc(QWEN4_T_MAX * dims.gdn_v_heads * 2)?,
            g_out: ctx.alloc(QWEN4_T_MAX * dims.gdn_v_heads * 4)?,
            beta_out: ctx.alloc(QWEN4_T_MAX * dims.gdn_v_heads * 4)?,
            gdn_y: ctx.alloc(QWEN4_T_MAX * dims.gdn_v_heads * dims.gdn_head_dim * 2)?,
            q_gate: ctx.alloc(QWEN4_T_MAX * dims.num_heads * dims.head_dim * 2 * 2)?,
            k_in: ctx.alloc(QWEN4_T_MAX * dims.num_kv_heads * dims.head_dim * 2)?,
            v_in: ctx.alloc(QWEN4_T_MAX * dims.num_kv_heads * dims.head_dim * 2)?,
            iqk: ctx.alloc(
                QWEN4_T_MAX * (dims.idx_q_heads + dims.idx_kv_heads) * dims.idx_head_dim * 2,
            )?,
            q_rot: ctx.alloc(QWEN4_T_MAX * dims.num_heads * dims.head_dim * 2)?,
            gate_buf: ctx.alloc(QWEN4_T_MAX * dims.num_heads * dims.head_dim * 2)?,
            iq_rot: ctx.alloc(QWEN4_T_MAX * dims.idx_q_heads * dims.idx_head_dim * 2)?,
            qsa_y: ctx.alloc(QWEN4_T_MAX * dims.num_heads * dims.head_dim * 2)?,
            router_logits: ctx.alloc(QWEN4_T_MAX * dims.num_experts * 4)?,
            topk_ids: ctx.alloc(QWEN4_T_MAX * dims.top_k * 4)?,
            topk_weights: ctx.alloc(QWEN4_T_MAX * dims.top_k * 4)?,
            shared_scale: ctx.alloc(QWEN4_T_MAX * 4)?,
            uniq_ids: ctx.alloc(max_unique * 4)?,
            tok_mask: ctx.alloc(max_unique * 4)?,
            tok_weights: ctx.alloc(max_unique * QWEN4_T_MAX * 4)?,
            tok_kslots: ctx.alloc(max_unique * QWEN4_T_MAX * 4)?,
            uniq_count: ctx.alloc(4)?,
            moe_h: ctx.alloc(max_unique * QWEN4_T_MAX * dims.moe_inter * 2)?,
            shared_h: ctx.alloc(QWEN4_T_MAX * dims.shared_inter * 2)?,
            shared_y: ctx.alloc(QWEN4_T_MAX * dims.hidden_size * 2)?,
            y_accum: ctx.alloc(QWEN4_T_MAX * dims.top_k * dims.hidden_size * 4)?,
            final_h: ctx.alloc(QWEN4_T_MAX * dims.hidden_size * 2)?,
            h_norm: ctx.alloc(QWEN4_T_MAX * 4)?,
            h_sketch: ctx.alloc(QWEN4_T_MAX * 16 * 4)?,
            best_packed: ctx.alloc(QWEN4_T_MAX * 8)?,
            surv_clusters: ctx.alloc(QWEN4_T_MAX * (weights.hypercone.n_clusters as usize) * 4)?,
            surv_counts: ctx.alloc(QWEN4_T_MAX * 4)?,
            surv_ids: ctx.alloc(QWEN4_T_MAX * QWEN4_MAX_LM_SURV * 4)?,
            target_argmax: ctx.alloc(QWEN4_T_MAX * 4)?,
            lm_topk_part_scores: ctx.alloc(QWEN4_MAX_TOPK_PARTS * 16 * 4)?,
            lm_topk_part_ids: ctx.alloc(QWEN4_MAX_TOPK_PARTS * 16 * 4)?,
            lm_topk_out_scores: ctx.alloc(QWEN4_GPU_TOPK * 4)?,
            lm_topk_out_ids: ctx.alloc(QWEN4_GPU_TOPK * 4)?,
            emitted_tokens: ctx.alloc(QWEN4_T_MAX * 4)?,
            scb_accept: ctx.alloc(4)?,
            scb_next_tok: ctx.alloc(4)?,
            scb_pos: ctx.alloc(4)?,
            tap_buf: ctx.alloc(QWEN4_T_MAX * 5 * dims.hidden_size * 2)?,
            tmp_tap: ctx.alloc(QWEN4_T_MAX * dims.hidden_size * 2)?,
            ple_pinned,
            scb_pinned,
            tok_in_pinned,
            topk_scores_pinned,
            topk_ids_pinned,
            ple_history: NgramHistory::new(dims.eos_token_id as i32),
            stream_aux: ctx.new_stream()?,
            stream_dflash: ctx.new_stream()?,
            ev_aux_start: ctx.new_event(true)?,
            ev_aux_done: ctx.new_event(true)?,
            ev_taps_ready: ctx.new_event(true)?,
            ev_ingest_done: ctx.new_event(true)?,
            ev_verify_done: ctx.new_event(true)?,
            ev_draft_done: ctx.new_event(true)?,
            sm_count: ctx.info.sm_count.max(1) as u32,
            total_vram_bytes: 0,
        };
        st.total_vram_bytes = st.sum_bytes();
        st.reset(ctx, stream, dims)?;
        stream.sync()?;
        Ok(st)
    }

    fn sum_bytes(&self) -> usize {
        let mut total = self.gdn_state_arena.bytes
            + self.gdn_state_scale.bytes
            + self.gdn_conv_states.bytes
            + self.gdn_trace_decay.bytes
            + self.gdn_trace_k.bytes
            + self.gdn_trace_delta.bytes
            + self.gdn_trace_conv.bytes
            + self.gdn_layer_table.bytes
            + self.ple_conv_state.bytes
            + self.ple_fp8_dev.bytes
            + self.ple_bf16_dev.bytes
            + self.ple_k_dev.bytes
            + self.ple_v_dev.bytes
            + self.ple_u_dev.bytes
            + self.ple_c_dev.bytes
            + self.qsa_scores.bytes
            + self.qsa_sel_blocks.bytes
            + self.qsa_sel_counts.bytes
            + self.qsa_splitk_o.bytes
            + self.qsa_splitk_m.bytes
            + self.qsa_splitk_l.bytes
            + self.tok_ids_dev.bytes
            + self.r.bytes
            + self.xn.bytes
            + self.gr_r.bytes
            + self.gr_inj.bytes
            + self.gr_down_part.bytes
            + self.lin_splitk_part.bytes
            + self.x.bytes
            + self.qkv.bytes
            + self.z.bytes
            + self.g_a.bytes
            + self.g_b.bytes
            + self.g_out.bytes
            + self.beta_out.bytes
            + self.gdn_y.bytes
            + self.q_gate.bytes
            + self.k_in.bytes
            + self.v_in.bytes
            + self.iqk.bytes
            + self.q_rot.bytes
            + self.gate_buf.bytes
            + self.iq_rot.bytes
            + self.qsa_y.bytes
            + self.router_logits.bytes
            + self.topk_ids.bytes
            + self.topk_weights.bytes
            + self.shared_scale.bytes
            + self.uniq_ids.bytes
            + self.tok_mask.bytes
            + self.tok_weights.bytes
            + self.tok_kslots.bytes
            + self.uniq_count.bytes
            + self.moe_h.bytes
            + self.shared_h.bytes
            + self.shared_y.bytes
            + self.y_accum.bytes
            + self.final_h.bytes
            + self.h_norm.bytes
            + self.h_sketch.bytes
            + self.best_packed.bytes
            + self.surv_clusters.bytes
            + self.surv_counts.bytes
            + self.surv_ids.bytes
            + self.target_argmax.bytes
            + self.lm_topk_part_scores.bytes
            + self.lm_topk_part_ids.bytes
            + self.lm_topk_out_scores.bytes
            + self.lm_topk_out_ids.bytes
            + self.emitted_tokens.bytes
            + self.scb_accept.bytes
            + self.scb_next_tok.bytes
            + self.scb_pos.bytes
            + self.tap_buf.bytes
            + self.tmp_tap.bytes;
        for b in self
            .qsa_kv_k
            .iter()
            .chain(&self.qsa_kv_v)
            .chain(&self.qsa_kv_scale_k)
            .chain(&self.qsa_kv_scale_v)
            .chain(&self.qsa_raw_ik)
            .chain(&self.qsa_pooled_k)
        {
            total += b.bytes;
        }
        total
    }

    pub fn reset(
        &mut self,
        _ctx: &CudaDriverContext,
        stream: &CudaStream,
        dims: &Qwen4Dims,
    ) -> Result<(), RuntimeError> {
        self.ple_history = NgramHistory::new(dims.eos_token_id as i32);
        self.gdn_state_arena
            .memset_zero_async(self.gdn_state_arena.bytes, stream)?;
        let ones = vec![1.0f32; self.gdn_state_scale.bytes / 4];
        self.gdn_state_scale.htod_async(&ones, stream)?;
        stream.sync()?;
        self.gdn_conv_states
            .memset_zero_async(self.gdn_conv_states.bytes, stream)?;
        self.ple_conv_state
            .memset_zero_async(self.ple_conv_state.bytes, stream)?;
        self.y_accum.memset_zero_async(self.y_accum.bytes, stream)?;
        self.scb_accept.memset_zero_async(4, stream)?;
        self.scb_next_tok.memset_zero_async(4, stream)?;
        self.scb_pos.memset_zero_async(4, stream)?;
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_linear(
    stream: &CudaStream,
    kernels: &Qwen4Kernels,
    mat: &QuantLinear,
    x: u64,
    out: u64,
    aux: u64,
    x_streams: u64,
    t_count: usize,
    epi: LinearEpilogue,
    pdl: bool,
) -> Result<(), RuntimeError> {
    let t_u = t_count as u32;
    match mat {
        QuantLinear::Bf16 { w, rows, cols } => {
            if t_count != 1 || epi != LinearEpilogue::StoreBf16 {
                return Err(RuntimeError::InvalidArgument(
                    "BF16 linear only supported for T=1 StoreBf16".into(),
                ));
            }
            let mut xp = x;
            let mut wp = w.dev_ptr();
            let mut yp = out;
            let mut n_u = *rows;
            let mut c_u = *cols;
            let gx = n_u.div_ceil(8);
            let smem = c_u * 4;
            let mut params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(wp).cast(),
                std::ptr::addr_of_mut!(yp).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
            ];
            // SAFETY: gemv_bf16_t1_bf16 matches cols * 4 SMEM and out[rows] BF16.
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
            let mut ap = aux;
            let mut xs = x_streams;
            let mut n_u = *rows;
            let mut c_u = *cols;
            let func = match epi {
                LinearEpilogue::StoreBf16 => &kernels.linear_fp8_bf16,
                LinearEpilogue::StoreF32 => &kernels.linear_fp8_f32,
                LinearEpilogue::GrScatterAdd => &kernels.linear_fp8_gr_scatter,
                LinearEpilogue::SharedScaleAdd => &kernels.linear_fp8_shared_add,
                LinearEpilogue::SwiGluPair => &kernels.linear_fp8_swiglu,
                LinearEpilogue::GeGluPair => {
                    return Err(RuntimeError::InvalidArgument(
                        "GeGluPair epilogue is only valid on unified PTX engine".into(),
                    ));
                }
            };
            let mut t_reg = t_u;
            let gx = n_u.div_ceil(16);
            let gy = t_u.div_ceil(8);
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
            // SAFETY: linear_fp8_* uses static 16544 B SMEM (8 warps, K=1024) and 16-row MMA grid (ceil(n/16), ceil(t/8)).
            unsafe {
                func.launch((gx, gy, 1), (256, 1, 1), 0, stream, pdl, &mut params)?;
            }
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
            let mut ap = aux;
            let mut xs = x_streams;
            let mut n_u = *rows;
            let mut c_u = *cols;
            let mut had_u = *use_hadamard;
            let func = match epi {
                LinearEpilogue::StoreBf16 => &kernels.linear_nvfp4_bf16,
                LinearEpilogue::StoreF32 => &kernels.linear_nvfp4_f32,
                LinearEpilogue::GrScatterAdd => &kernels.linear_nvfp4_gr_scatter,
                LinearEpilogue::SharedScaleAdd => &kernels.linear_nvfp4_shared_add,
                LinearEpilogue::SwiGluPair => &kernels.linear_nvfp4_swiglu,
                LinearEpilogue::GeGluPair => {
                    return Err(RuntimeError::InvalidArgument(
                        "GeGluPair epilogue is only valid on unified PTX engine".into(),
                    ));
                }
            };
            let mut t_reg = t_u;
            let gx = n_u.div_ceil(16);
            let gy = t_u.div_ceil(8);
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
            // SAFETY: linear_nvfp4_* uses static 16576 B SMEM and 16-row MMA grid (ceil(n/16), ceil(t/8)) for all t_count.
            unsafe {
                func.launch((gx, gy, 1), (256, 1, 1), 0, stream, pdl, &mut params)?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_linear_splitk(
    stream: &CudaStream,
    kernels: &Qwen4Kernels,
    mat: &QuantLinear,
    x: u64,
    out: u64,
    aux: u64,
    x_streams: u64,
    t_count: usize,
    epi: LinearEpilogue,
    splitk_part: u64,
    max_splitk_rows: usize,
    max_k_splits: usize,
    pdl: bool,
) -> Result<(), RuntimeError> {
    launch_linear_splitk_fused(
        stream,
        kernels,
        mat,
        x,
        out,
        aux,
        x_streams,
        0,
        t_count,
        epi,
        splitk_part,
        max_splitk_rows,
        max_k_splits,
        pdl,
        None,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_linear_splitk_fused(
    stream: &CudaStream,
    kernels: &Qwen4Kernels,
    mat: &QuantLinear,
    x: u64,
    out: u64,
    aux: u64,
    x_streams: u64,
    s_streams: u32,
    t_count: usize,
    epi: LinearEpilogue,
    splitk_part: u64,
    max_splitk_rows: usize,
    max_k_splits: usize,
    pdl: bool,
    fused_norm: Option<FusedGrNormParams>,
) -> Result<bool, RuntimeError> {
    if let QuantLinear::Nvfp4 {
        packed,
        scales,
        scale2,
        rows,
        cols,
        use_hadamard,
    } = mat
    {
        let ks_u = cols.div_ceil(512);
        if matches!(epi, LinearEpilogue::GrScatterAdd | LinearEpilogue::StoreBf16)
            && (*rows as usize) <= max_splitk_rows
            && *cols >= 1024
            && (ks_u as usize) <= max_k_splits
            && t_count <= QWEN4_T_MAX
            && splitk_part != 0
        {
            let mut xp = x;
            let mut wp = packed.dev_ptr();
            let mut sp = scales.dev_ptr();
            let mut s2p = scale2.dev_ptr();
            let mut pp = splitk_part;
            let mut op = out;
            let mut ap = aux;
            let mut xs = x_streams;
            let mut t_u = t_count as u32;
            let mut n_u = *rows;
            let mut c_u = *cols;
            let mut ks_reg = ks_u;
            let mut had_u = *use_hadamard;
            let mut sk_params = [
                std::ptr::addr_of_mut!(xp).cast(),
                std::ptr::addr_of_mut!(wp).cast(),
                std::ptr::addr_of_mut!(sp).cast(),
                std::ptr::addr_of_mut!(s2p).cast(),
                std::ptr::addr_of_mut!(pp).cast(),
                std::ptr::addr_of_mut!(t_u).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(c_u).cast(),
                std::ptr::addr_of_mut!(had_u).cast(),
            ];
            // SAFETY: splitk_part accommodates QWEN4_T_MAX * max_splitk_rows * max_k_splits f32 partials.
            unsafe {
                kernels.linear_nvfp4_splitk_f32.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), ks_u),
                    (128, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut sk_params,
                )?;
            }
            if epi == LinearEpilogue::GrScatterAdd
                && s_streams > 0
                && let Some(mut fn_p) = fused_norm
                && n_u <= 2048
                && n_u.is_multiple_of(8)
                && fn_p.w_stride.is_multiple_of(4)
            {
                let mut s_u = s_streams;
                let mut fused_params = [
                    std::ptr::addr_of_mut!(pp).cast(),
                    std::ptr::addr_of_mut!(op).cast(),
                    std::ptr::addr_of_mut!(ap).cast(),
                    std::ptr::addr_of_mut!(fn_p.hc_norm_ptr).cast(),
                    std::ptr::addr_of_mut!(fn_p.xn_ptr).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(n_u).cast(),
                    std::ptr::addr_of_mut!(s_u).cast(),
                    std::ptr::addr_of_mut!(ks_reg).cast(),
                    std::ptr::addr_of_mut!(fn_p.w_stride).cast(),
                    std::ptr::addr_of_mut!(fn_p.add_one).cast(),
                    std::ptr::addr_of_mut!(fn_p.eps).cast(),
                ];
                // SAFETY: linear_splitk_reduce_gr_scatter_norm fuses GR scatter-add and RMSNorm into xn.
                unsafe {
                    kernels.linear_splitk_reduce_gr_scatter_norm.launch(
                        (t_u * s_u, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut fused_params,
                    )?;
                }
                return Ok(true);
            }
            let red_fn = match epi {
                LinearEpilogue::StoreBf16 => &kernels.linear_splitk_reduce_bf16,
                LinearEpilogue::GrScatterAdd => &kernels.linear_splitk_reduce_gr_scatter,
                _ => unreachable!(),
            };
            let mut red_params = [
                std::ptr::addr_of_mut!(pp).cast(),
                std::ptr::addr_of_mut!(op).cast(),
                std::ptr::addr_of_mut!(ap).cast(),
                std::ptr::addr_of_mut!(xs).cast(),
                std::ptr::addr_of_mut!(t_u).cast(),
                std::ptr::addr_of_mut!(n_u).cast(),
                std::ptr::addr_of_mut!(ks_reg).cast(),
            ];
            // SAFETY: red_fn sums ks_u partials and stores into bounds-checked linear destination.
            unsafe {
                red_fn.launch(
                    (n_u.div_ceil(64), t_u, 1),
                    (64, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut red_params,
                )?;
            }
            return Ok(false);
        }
    }
    launch_linear(stream, kernels, mat, x, out, aux, x_streams, t_count, epi, pdl)?;
    Ok(false)
}

#[allow(clippy::type_complexity)]
pub(crate) fn launch_linear_kway_nvfp4(
    stream: &CudaStream,
    kernels: &Qwen4Kernels,
    projs: &[(&QuantLinear, u64)],
    x: u64,
    t_count: usize,
    pdl: bool,
) -> Result<bool, RuntimeError> {
    if projs.is_empty() || projs.len() > 4 {
        return Ok(false);
    }
    let mut wp = [0u64; 4];
    let mut ws = [0u64; 4];
    let mut s2 = [0u64; 4];
    let mut outs = [0u64; 4];
    let mut ns = [0u32; 4];
    let mut ends = [0u32; 4];
    let mut cols_ref = None;
    let mut had_ref = None;
    let mut total_rows = 0u32;
    for &(mat, _) in projs {
        let QuantLinear::Nvfp4 {
            rows,
            cols,
            use_hadamard,
            ..
        } = mat
        else {
            return Ok(false);
        };
        if let Some(c0) = cols_ref {
            if c0 != *cols || had_ref != Some(*use_hadamard) {
                return Ok(false);
            }
        } else {
            cols_ref = Some(*cols);
            had_ref = Some(*use_hadamard);
        }
        total_rows += *rows;
    }
    let mut acc_cta = 0u32;
    let rows_per_cta = if total_rows >= 4096 { 32u32 } else { 16u32 };
    for (i, &(mat, out_p)) in projs.iter().enumerate() {
        let QuantLinear::Nvfp4 {
            packed,
            scales,
            scale2,
            rows,
            ..
        } = mat
        else {
            return Ok(false);
        };
        wp[i] = packed.dev_ptr();
        ws[i] = scales.dev_ptr();
        s2[i] = scale2.dev_ptr();
        outs[i] = out_p;
        ns[i] = *rows;
        acc_cta += (*rows).div_ceil(rows_per_cta);
        ends[i] = acc_cta;
    }
    if acc_cta == 0 {
        return Ok(true);
    }
    for i in projs.len()..4 {
        wp[i] = wp[0];
        ws[i] = ws[0];
        s2[i] = s2[0];
        outs[i] = outs[0];
        ns[i] = 0;
        ends[i] = acc_cta;
    }
    let mut xp = x;
    let mut c_u = cols_ref.unwrap_or(0);
    let mut had_u = had_ref.unwrap_or(0);
    let mut t_u = t_count as u32;
    let [mut wp0, mut wp1, mut wp2, mut wp3] = wp;
    let [mut ws0, mut ws1, mut ws2, mut ws3] = ws;
    let [mut s20, mut s21, mut s22, mut s23] = s2;
    let [mut o0, mut o1, mut o2, mut o3] = outs;
    let [mut n0, mut n1, mut n2, mut n3] = ns;
    let [mut e0, mut e1, mut e2, mut e3] = ends;
    let mut params = [
        std::ptr::addr_of_mut!(xp).cast(),
        std::ptr::addr_of_mut!(wp0).cast(),
        std::ptr::addr_of_mut!(ws0).cast(),
        std::ptr::addr_of_mut!(s20).cast(),
        std::ptr::addr_of_mut!(o0).cast(),
        std::ptr::addr_of_mut!(n0).cast(),
        std::ptr::addr_of_mut!(e0).cast(),
        std::ptr::addr_of_mut!(wp1).cast(),
        std::ptr::addr_of_mut!(ws1).cast(),
        std::ptr::addr_of_mut!(s21).cast(),
        std::ptr::addr_of_mut!(o1).cast(),
        std::ptr::addr_of_mut!(n1).cast(),
        std::ptr::addr_of_mut!(e1).cast(),
        std::ptr::addr_of_mut!(wp2).cast(),
        std::ptr::addr_of_mut!(ws2).cast(),
        std::ptr::addr_of_mut!(s22).cast(),
        std::ptr::addr_of_mut!(o2).cast(),
        std::ptr::addr_of_mut!(n2).cast(),
        std::ptr::addr_of_mut!(e2).cast(),
        std::ptr::addr_of_mut!(wp3).cast(),
        std::ptr::addr_of_mut!(ws3).cast(),
        std::ptr::addr_of_mut!(s23).cast(),
        std::ptr::addr_of_mut!(o3).cast(),
        std::ptr::addr_of_mut!(n3).cast(),
        std::ptr::addr_of_mut!(e3).cast(),
        std::ptr::addr_of_mut!(t_u).cast(),
        std::ptr::addr_of_mut!(c_u).cast(),
        std::ptr::addr_of_mut!(had_u).cast(),
    ];
    let k_4way = if rows_per_cta == 32 {
        &kernels.linear_nvfp4_4way_32r_t8
    } else {
        &kernels.linear_nvfp4_4way_t8
    };
    // SAFETY: linear_nvfp4_4way_{t8,32r_t8} use static 16576 B SMEM across (acc_cta, ceil(t/8), 1).
    unsafe {
        k_4way.launch(
            (acc_cta, t_u.div_ceil(8), 1),
            (256, 1, 1),
            0,
            stream,
            pdl,
            &mut params,
        )?;
    }
    Ok(true)
}

pub(crate) fn launch_linear_2way_fp8(
    stream: &CudaStream,
    kernels: &Qwen4Kernels,
    a: (&QuantLinear, u64),
    b: (&QuantLinear, u64),
    x: u64,
    t_count: usize,
    pdl: bool,
) -> Result<bool, RuntimeError> {
    let (
        QuantLinear::Fp8 {
            w: w0,
            scales: s0,
            rows: r0,
            cols: c0,
        },
        o0_p,
    ) = a
    else {
        return Ok(false);
    };
    let (
        QuantLinear::Fp8 {
            w: w1,
            scales: s1,
            rows: r1,
            cols: c1,
        },
        o1_p,
    ) = b
    else {
        return Ok(false);
    };
    if *c0 != *c1 {
        return Ok(false);
    }
    let e0_u = r0.div_ceil(16);
    let e1_u = r1.div_ceil(16);
    let gx = e0_u + e1_u;
    if gx == 0 {
        return Ok(true);
    }
    let mut xp = x;
    let mut w0p = w0.dev_ptr();
    let mut s0p = s0.dev_ptr();
    let mut o0 = o0_p;
    let mut n0 = *r0;
    let mut e0 = e0_u;
    let mut w1p = w1.dev_ptr();
    let mut s1p = s1.dev_ptr();
    let mut o1 = o1_p;
    let mut n1 = *r1;
    let mut t_u = t_count as u32;
    let mut c_u = *c0;
    let mut params = [
        std::ptr::addr_of_mut!(xp).cast(),
        std::ptr::addr_of_mut!(w0p).cast(),
        std::ptr::addr_of_mut!(s0p).cast(),
        std::ptr::addr_of_mut!(o0).cast(),
        std::ptr::addr_of_mut!(n0).cast(),
        std::ptr::addr_of_mut!(e0).cast(),
        std::ptr::addr_of_mut!(w1p).cast(),
        std::ptr::addr_of_mut!(s1p).cast(),
        std::ptr::addr_of_mut!(o1).cast(),
        std::ptr::addr_of_mut!(n1).cast(),
        std::ptr::addr_of_mut!(t_u).cast(),
        std::ptr::addr_of_mut!(c_u).cast(),
    ];
    // SAFETY: linear_fp8_2way_bf16 uses static 16544 B SMEM across (e0+ceil(n1/16), ceil(t/8), 1) with 256 threads/CTA.
    unsafe {
        kernels.linear_fp8_2way_bf16.launch(
            (gx, t_u.div_ceil(8), 1),
            (256, 1, 1),
            0,
            stream,
            pdl,
            &mut params,
        )?;
    }
    Ok(true)
}

pub(crate) fn launch_swiglu(
    stream: &CudaStream,
    kernels: &Qwen4Kernels,
    mat: &QuantSwiGlu,
    x: u64,
    out: u64,
    t_count: usize,
    pdl: bool,
) -> Result<(), RuntimeError> {
    let t_u = t_count as u32;
    match mat {
        QuantSwiGlu::Fp8 {
            w,
            scales,
            inter,
            cols,
        } => {
            let mut xp = x;
            let mut wp = w.dev_ptr();
            let mut sp = scales.dev_ptr();
            let mut op = out;
            let mut ap = 0u64;
            let mut xs = 0u64;
            let mut n_u = *inter;
            let mut c_u = *cols;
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
            // SAFETY: linear_fp8_swiglu writes out[t_u, inter] with static 16544 B SMEM and 256 threads/CTA.
            unsafe {
                kernels.linear_fp8_swiglu.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut params,
                )?;
            }
        }
        QuantSwiGlu::Nvfp4 {
            packed,
            scales,
            scale2,
            inter,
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
            let mut n_u = *inter;
            let mut c_u = *cols;
            let mut had_u = *use_hadamard;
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
            // SAFETY: linear_nvfp4_swiglu uses 16576 B static SMEM and writes out[t_u, inter] with 16 pairs/CTA.
            unsafe {
                kernels.linear_nvfp4_swiglu.launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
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

impl Qwen4Engine {
    #[allow(clippy::too_many_arguments)]
    fn record_forward_batch(
        ctx: &CudaDriverContext,
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        weights: &Qwen4Weights,
        state: &Qwen4State,
        dflash: Option<&DFlash2Module>,
        ple_store: Option<&HostPleStore>,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        t_count: usize,
        write_in_place: bool,
        start_pos: u32,
        scb_pos_ptr: u64,
        overlap_ingest: bool,
        run_lm_head: bool,
        mut prof: Option<&mut Qwen4Profile>,
    ) -> Result<bool, RuntimeError> {
        let t_u = t_count as u32;
        let h_u = dims.hidden_size as u32;
        let s_u = dims.hc_count as u32;
        let sh_u = (dims.hc_count * dims.hidden_size) as u32;
        let lr_u = dims.hc_lowrank as u32;
        let eps_f = dims.rms_norm_eps;
        let add_one_f = 1.0f32;
        let w_stride_u = dims.hidden_size as u32;
        let pdl = opts.use_pdl && ctx.info.cc_major >= 9;

        let ple_scale = ple_store.map(|p| p.params().weight_scale).unwrap_or(1.0);
        let timed = prof.is_some();
        let make_ev = || -> Result<Option<(CudaEvent, CudaEvent)>, QuantError> {
            if timed {
                Ok(Some((ctx.new_event(false)?, ctx.new_event(false)?)))
            } else {
                Ok(None)
            }
        };
        let ev_emb = make_ev()?;
        let ev_stage0 = make_ev()?;
        let ev_stage1 = make_ev()?;
        if let Some((ref s, _)) = ev_emb {
            s.record(stream)?;
        }

        let mut tok_p = state.tok_ids_dev.dev_ptr();
        let mut emb_p = weights.embed_tokens.dev_ptr();
        let mut r_p = state.r.dev_ptr();
        let mut t_reg = t_u;
        let mut h_reg = h_u;
        let mut s_reg = s_u;
        let mut emb_params = [
            std::ptr::addr_of_mut!(tok_p).cast(),
            std::ptr::addr_of_mut!(emb_p).cast(),
            std::ptr::addr_of_mut!(r_p).cast(),
            std::ptr::addr_of_mut!(t_reg).cast(),
            std::ptr::addr_of_mut!(h_reg).cast(),
            std::ptr::addr_of_mut!(s_reg).cast(),
        ];
        // SAFETY: tok_ids_dev holds t_u u32 IDs and R holds [t_u, 4, hidden] BF16.
        unsafe {
            kernels.embed_gather_4stream.launch(
                (t_u, 1, 1),
                (256, 1, 1),
                0,
                stream,
                false,
                &mut emb_params,
            )?;
        }
        if let Some((ref s, ref e)) = ev_emb
            && let Some(ref mut p) = prof
        {
            e.record(stream)?;
            e.sync()?;
            p.embed_ple_ms += s.elapsed_ms(e)? as f64;
        }

        let target_layers = dflash.map(|d| d.target_layer_ids.as_slice()).unwrap_or(&[]);
        let n_taps = target_layers.len() as u32;
        let max_tap_l = target_layers.iter().map(|&tl| tl + 1).max();
        let mut ingest_launched = false;
        let mut skip_attn_norm = false;

        for l in 0..dims.num_layers {
            let lw = &weights.layers[l];
            if !opts.ple_post_mlp
                && let Some(ref ple) = lw.ple
            {
                Self::launch_ple_block(
                    stream,
                    kernels,
                    ple,
                    state,
                    ple_scale,
                    t_count,
                    dims,
                    write_in_place,
                    pdl,
                )?;
                skip_attn_norm = false;
            }

            if let Some((ref s, _)) = ev_stage0 {
                s.record(stream)?;
            }
            Self::launch_gr_mix(
                stream,
                kernels,
                &lw.attn_hc,
                state,
                t_count,
                h_u,
                s_u,
                sh_u,
                lr_u,
                w_stride_u,
                add_one_f,
                eps_f,
                true,
                skip_attn_norm,
                pdl,
            )?;
            if let Some((ref s, ref e)) = ev_stage0
                && let Some(ref mut p) = prof
            {
                e.record(stream)?;
                e.sync()?;
                p.gr_mix_ms += s.elapsed_ms(e)? as f64;
            }

            if l > 0
                && let Some(tap_idx) = target_layers.iter().position(|&tl| tl + 1 == l)
            {
                let mut src_x_p = state.x.dev_ptr();
                let mut tap_p = state.tap_buf.dev_ptr();
                let mut tap_i_u = tap_idx as u32;
                let mut ntaps_u = n_taps;
                let mut cap_params = [
                    std::ptr::addr_of_mut!(src_x_p).cast(),
                    std::ptr::addr_of_mut!(tap_p).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(tap_i_u).cast(),
                    std::ptr::addr_of_mut!(ntaps_u).cast(),
                    std::ptr::addr_of_mut!(h_reg).cast(),
                ];
                // SAFETY: state.x holds [t_u, h_u] BF16 after attn_hc mix; tap_buf holds [t_u, n_taps, h_u] BF16.
                unsafe {
                    kernels.dflash_capture_tap.launch(
                        (h_u.div_ceil(512), t_u, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut cap_params,
                    )?;
                }
                if overlap_ingest
                    && !timed
                    && max_tap_l == Some(l)
                    && let Some(df) = dflash
                {
                    state.ev_taps_ready.record(stream)?;
                    state.stream_dflash.wait_event(&state.ev_taps_ready)?;
                    df.ingest_context_taps(
                        &state.stream_dflash,
                        kernels,
                        state.tap_buf.dev_ptr(),
                        t_count,
                        scb_pos_ptr,
                        start_pos,
                        pdl,
                    )?;
                    state.ev_ingest_done.record(&state.stream_dflash)?;
                    ingest_launched = true;
                }
            }

            if let Some((ref s, _)) = ev_stage0 {
                s.record(stream)?;
            }
            let fused_attn_norm = FusedGrNormParams {
                hc_norm_ptr: lw.mlp_hc.hc_norm.dev_ptr(),
                xn_ptr: state.xn.dev_ptr(),
                w_stride: w_stride_u,
                add_one: add_one_f,
                eps: eps_f,
            };
            let skip_mlp_norm = match &lw.attn {
                AttnBranchWeights::Gdn(gdn) => {
                    let g_idx = dims.gdn_index_of_layer[l].expect("gdn index");
                    let fused = Self::launch_gdn_branch(
                        stream,
                        kernels,
                        gdn,
                        state,
                        g_idx,
                        dims,
                        opts,
                        t_count,
                        write_in_place,
                        pdl,
                        prof.is_none(),
                        Some(fused_attn_norm),
                    )?;
                    if let Some((ref s, ref e)) = ev_stage0
                        && let Some(ref mut p) = prof
                    {
                        e.record(stream)?;
                        e.sync()?;
                        p.gdn_ms += s.elapsed_ms(e)? as f64;
                    }
                    fused
                }
                AttnBranchWeights::Qsa(qsa) => {
                    let q_idx = dims.qsa_index_of_layer[l].expect("qsa index");
                    let fused = Self::launch_qsa_branch(
                        stream,
                        kernels,
                        qsa,
                        weights,
                        state,
                        q_idx,
                        dims,
                        opts,
                        t_count,
                        start_pos,
                        scb_pos_ptr,
                        pdl,
                        Some(fused_attn_norm),
                    )?;
                    if let Some((ref s, ref e)) = ev_stage0
                        && let Some(ref mut p) = prof
                    {
                        e.record(stream)?;
                        e.sync()?;
                        p.qsa_ms += s.elapsed_ms(e)? as f64;
                    }
                    fused
                }
            };

            if let Some((ref s, _)) = ev_stage0 {
                s.record(stream)?;
            }
            Self::launch_gr_mix(
                stream,
                kernels,
                &lw.mlp_hc,
                state,
                t_count,
                h_u,
                s_u,
                sh_u,
                lr_u,
                w_stride_u,
                add_one_f,
                eps_f,
                true,
                skip_mlp_norm,
                pdl,
            )?;
            if let Some((ref s, ref e)) = ev_stage0
                && let Some(ref mut p) = prof
            {
                e.record(stream)?;
                e.sync()?;
                p.gr_mix_ms += s.elapsed_ms(e)? as f64;
            }

            if let Some((ref s, _)) = ev_stage1 {
                s.record(stream)?;
            }
            let next_hc_norm = if l + 1 < dims.num_layers {
                if !opts.ple_post_mlp
                    && weights.layers.get(l + 1).is_some_and(|nx| nx.ple.is_none())
                {
                    Some(FusedGrNormParams {
                        hc_norm_ptr: weights.layers[l + 1].attn_hc.hc_norm.dev_ptr(),
                        xn_ptr: state.xn.dev_ptr(),
                        w_stride: w_stride_u,
                        add_one: add_one_f,
                        eps: eps_f,
                    })
                } else {
                    None
                }
            } else if !opts.ple_post_mlp || lw.ple.is_none() {
                Some(FusedGrNormParams {
                    hc_norm_ptr: weights.final_mixer.hc_norm.dev_ptr(),
                    xn_ptr: state.xn.dev_ptr(),
                    w_stride: w_stride_u,
                    add_one: add_one_f,
                    eps: eps_f,
                })
            } else {
                None
            };
            skip_attn_norm = Self::launch_moe_branch(
                stream,
                kernels,
                &lw.moe,
                state,
                dims,
                opts,
                t_count,
                pdl,
                next_hc_norm,
            )?;
            if let Some((ref s, ref e)) = ev_stage1
                && let Some(ref mut p) = prof
            {
                e.record(stream)?;
                e.sync()?;
                p.moe_ms += s.elapsed_ms(e)? as f64;
            }

            if opts.ple_post_mlp
                && let Some(ref ple) = lw.ple
            {
                Self::launch_ple_block(
                    stream,
                    kernels,
                    ple,
                    state,
                    ple_scale,
                    t_count,
                    dims,
                    write_in_place,
                    pdl,
                )?;
                skip_attn_norm = false;
            }
        }

        Self::launch_gr_mix(
            stream,
            kernels,
            &weights.final_mixer,
            state,
            t_count,
            h_u,
            s_u,
            sh_u,
            lr_u,
            w_stride_u,
            add_one_f,
            eps_f,
            false,
            skip_attn_norm,
            pdl,
        )?;

        if let Some(tap_idx) = target_layers
            .iter()
            .position(|&tl| tl + 1 == dims.num_layers)
        {
            let mut src_x_p = state.final_h.dev_ptr();
            let mut tap_p = state.tap_buf.dev_ptr();
            let mut tap_i_u = tap_idx as u32;
            let mut ntaps_u = n_taps;
            let mut cap_params = [
                std::ptr::addr_of_mut!(src_x_p).cast(),
                std::ptr::addr_of_mut!(tap_p).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(tap_i_u).cast(),
                std::ptr::addr_of_mut!(ntaps_u).cast(),
                std::ptr::addr_of_mut!(h_reg).cast(),
            ];
            // SAFETY: state.final_h holds [t_u, h_u] BF16 after final_mixer; tap_buf holds [t_u, n_taps, h_u] BF16.
            unsafe {
                kernels.dflash_capture_tap.launch(
                    (h_u.div_ceil(512), t_u, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut cap_params,
                )?;
            }
        }

        if run_lm_head {
            if let Some((ref s, _)) = ev_stage0 {
                s.record(stream)?;
            }
            Self::launch_lm_head(stream, kernels, weights, state, dims, opts, t_count, pdl)?;
            if let Some((ref s, ref e)) = ev_stage0
                && let Some(ref mut p) = prof
            {
                e.record(stream)?;
                e.sync()?;
                p.lm_head_ms += s.elapsed_ms(e)? as f64;
                let mut cnts = vec![0u32; t_count];
                state.surv_counts.dtoh_async(&mut cnts, stream)?;
                stream.sync()?;
                let mean_surv = cnts
                    .iter()
                    .map(|&c| (c as usize).min(dims.vocab_size) as f64)
                    .sum::<f64>()
                    / (t_count.max(1) as f64);
                p.hypercone_surviving_pct += 100.0 * mean_surv / (dims.vocab_size.max(1) as f64);
            }
        }
        Ok(ingest_launched)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gr_mix(
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        hc: &crate::qwen4::weights::GrMixerWeights,
        state: &Qwen4State,
        t_count: usize,
        mut h_u: u32,
        mut s_u: u32,
        mut sh_u: u32,
        mut lr_u: u32,
        mut w_stride_u: u32,
        mut add_one_f: f32,
        mut eps_f: f32,
        with_inject: bool,
        skip_norm: bool,
        pdl: bool,
    ) -> Result<(), RuntimeError> {
        let mut xn_p = state.xn.dev_ptr();
        let mut t_reg = t_count as u32;
        if !skip_norm {
            let mut r_p = state.r.dev_ptr();
            let mut hn_p = hc.hc_norm.dev_ptr();
            let mut norm_params = [
                std::ptr::addr_of_mut!(r_p).cast(),
                std::ptr::addr_of_mut!(hn_p).cast(),
                std::ptr::addr_of_mut!(xn_p).cast(),
                std::ptr::addr_of_mut!(t_reg).cast(),
                std::ptr::addr_of_mut!(h_u).cast(),
                std::ptr::addr_of_mut!(s_u).cast(),
                std::ptr::addr_of_mut!(w_stride_u).cast(),
                std::ptr::addr_of_mut!(add_one_f).cast(),
                std::ptr::addr_of_mut!(eps_f).cast(),
            ];
            // SAFETY: gr_norm_grouped normalizes R[t_reg, s_u, h_u] -> xn.
            unsafe {
                kernels.gr_norm_grouped.launch(
                    (t_reg * s_u, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut norm_params,
                )?;
            }
        }

        let mut gr_r_p = state.gr_r.dev_ptr();
        let mut gr_i_p = state.gr_inj.dev_ptr();
        let down_rows = if with_inject { lr_u + s_u } else { lr_u };
        match &hc.down_w {
            crate::qwen4::weights::GrMatrix::Bf16(dw) => {
                let mut dw_p = dw.dev_ptr();
                let mut iw_p = hc
                    .inj_w
                    .as_ref()
                    .map(CudaBuffer::dev_ptr)
                    .unwrap_or_else(|| dw.dev_ptr());
                let mut gdp_p = state.gr_down_part.dev_ptr();
                let mut tot_rows_u = down_rows;
                let mut ks_u = sh_u.div_ceil(256);
                let mut mma_params = [
                    std::ptr::addr_of_mut!(xn_p).cast(),
                    std::ptr::addr_of_mut!(dw_p).cast(),
                    std::ptr::addr_of_mut!(iw_p).cast(),
                    std::ptr::addr_of_mut!(gdp_p).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(sh_u).cast(),
                    std::ptr::addr_of_mut!(lr_u).cast(),
                    std::ptr::addr_of_mut!(tot_rows_u).cast(),
                    std::ptr::addr_of_mut!(ks_u).cast(),
                ];
                // SAFETY: gr_down_mma_splitk uses 4224 B static SMEM across 16-row x 8-tok x 256-K CTAs (4 warps).
                unsafe {
                    kernels.gr_down_mma_splitk.launch(
                        (down_rows.div_ceil(16), t_reg.div_ceil(8), ks_u),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut mma_params,
                    )?;
                }
                let mut red_params = [
                    std::ptr::addr_of_mut!(gdp_p).cast(),
                    std::ptr::addr_of_mut!(gr_r_p).cast(),
                    std::ptr::addr_of_mut!(gr_i_p).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(lr_u).cast(),
                    std::ptr::addr_of_mut!(tot_rows_u).cast(),
                    std::ptr::addr_of_mut!(s_u).cast(),
                    std::ptr::addr_of_mut!(ks_u).cast(),
                ];
                // SAFETY: gr_down_splitk_reduce sums k_splits partials identically for all t_reg.
                unsafe {
                    kernels.gr_down_splitk_reduce.launch(
                        (down_rows.div_ceil(32), t_reg, 1),
                        (32, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut red_params,
                    )?;
                }
            }
            crate::qwen4::weights::GrMatrix::Bf16Packed { buf, k_blocks } => {
                let mut wp_p = buf.dev_ptr();
                let mut gdp_p = state.gr_down_part.dev_ptr();
                let mut tot_rows_u = down_rows;
                let mut kb_u = *k_blocks;
                let mut ks_u = sh_u.div_ceil(512);
                let mut mma_params = [
                    std::ptr::addr_of_mut!(xn_p).cast(),
                    std::ptr::addr_of_mut!(wp_p).cast(),
                    std::ptr::addr_of_mut!(gdp_p).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(sh_u).cast(),
                    std::ptr::addr_of_mut!(tot_rows_u).cast(),
                    std::ptr::addr_of_mut!(kb_u).cast(),
                ];
                // SAFETY: gr_down_mma_packed_splitk uses 8320 B SMEM across 16-row x 8-tok x 512-K CTAs (4 warps).
                unsafe {
                    kernels.gr_down_mma_packed_splitk.launch(
                        (down_rows.div_ceil(16), t_reg.div_ceil(8), ks_u),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut mma_params,
                    )?;
                }
                let mut red_params = [
                    std::ptr::addr_of_mut!(gdp_p).cast(),
                    std::ptr::addr_of_mut!(gr_r_p).cast(),
                    std::ptr::addr_of_mut!(gr_i_p).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(lr_u).cast(),
                    std::ptr::addr_of_mut!(tot_rows_u).cast(),
                    std::ptr::addr_of_mut!(s_u).cast(),
                    std::ptr::addr_of_mut!(ks_u).cast(),
                ];
                // SAFETY: gr_down_splitk_reduce sums k_splits partials identically for all t_reg.
                unsafe {
                    kernels.gr_down_splitk_reduce.launch(
                        (down_rows.div_ceil(32), t_reg, 1),
                        (32, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut red_params,
                    )?;
                }
            }
            crate::qwen4::weights::GrMatrix::Fp8 { w, scales } => {
                let mut dw_p = w.dev_ptr();
                let mut ds_p = scales.dev_ptr();
                let mut iw_p = hc
                    .inj_w
                    .as_ref()
                    .map(CudaBuffer::dev_ptr)
                    .unwrap_or_else(|| w.dev_ptr());
                let mut down_params = [
                    std::ptr::addr_of_mut!(xn_p).cast(),
                    std::ptr::addr_of_mut!(dw_p).cast(),
                    std::ptr::addr_of_mut!(ds_p).cast(),
                    std::ptr::addr_of_mut!(iw_p).cast(),
                    std::ptr::addr_of_mut!(gr_r_p).cast(),
                    std::ptr::addr_of_mut!(gr_i_p).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(sh_u).cast(),
                    std::ptr::addr_of_mut!(lr_u).cast(),
                    std::ptr::addr_of_mut!(s_u).cast(),
                ];
                if t_reg == 1 {
                    // SAFETY: gr_down_silu_inject_fp8_t1 launches 8 warps/row across [0..down_rows).
                    unsafe {
                        kernels.gr_down_silu_inject_fp8_t1.launch(
                            (down_rows, 1, 1),
                            (256, 1, 1),
                            0,
                            stream,
                            false,
                            &mut down_params,
                        )?;
                    }
                } else {
                    // SAFETY: gr_down_silu_inject_fp8_batch streams FP8 weights once per T_CHUNK=8 tile across 8 warps/row.
                    unsafe {
                        kernels.gr_down_silu_inject_fp8_batch.launch(
                            (down_rows, t_reg.div_ceil(8), 1),
                            (256, 1, 1),
                            0,
                            stream,
                            false,
                            &mut down_params,
                        )?;
                    }
                }
            }
        }

        let mut x_p = if with_inject {
            state.x.dev_ptr()
        } else {
            state.final_h.dev_ptr()
        };
        match &hc.up_perm {
            crate::qwen4::weights::GrMatrix::Bf16(up) => {
                let mut up_p = up.dev_ptr();
                let mut up_params = [
                    std::ptr::addr_of_mut!(xn_p).cast(),
                    std::ptr::addr_of_mut!(gr_r_p).cast(),
                    std::ptr::addr_of_mut!(up_p).cast(),
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(lr_u).cast(),
                    std::ptr::addr_of_mut!(s_u).cast(),
                ];
                if t_reg == 1 {
                    let up_smem = (lr_u + 8) * 2;
                    // SAFETY: gr_up_mix_reduce_t1 stages (lowrank + 8) * 2 B BF16 in SMEM across 4 rows/CTA (4 warps).
                    unsafe {
                        kernels.gr_up_mix_reduce_t1.launch(
                            (h_u.div_ceil(4), 1, 1),
                            (128, 1, 1),
                            up_smem,
                            stream,
                            pdl,
                            &mut up_params,
                        )?;
                    }
                } else {
                    let up_smem = t_reg.min(8) * (lr_u + 8) * 2;
                    // SAFETY: gr_up_mix_reduce_batch uses min(t_reg, 8) * (lowrank + 8) * 2 B SMEM across 4 rows/CTA.
                    unsafe {
                        kernels.gr_up_mix_reduce_batch.launch(
                            (h_u.div_ceil(4), t_reg.div_ceil(8), 1),
                            (128, 1, 1),
                            up_smem,
                            stream,
                            pdl,
                            &mut up_params,
                        )?;
                    }
                }
            }
            crate::qwen4::weights::GrMatrix::Bf16Packed { buf, k_blocks } => {
                if s_u != 4 {
                    return Err(RuntimeError::InvalidArgument(
                        "Bf16Packed GR up_perm requires hc_count == 4".into(),
                    ));
                }
                let mut up_p = buf.dev_ptr();
                let mut kb_u = *k_blocks;
                let mut up_params = [
                    std::ptr::addr_of_mut!(xn_p).cast(),
                    std::ptr::addr_of_mut!(gr_r_p).cast(),
                    std::ptr::addr_of_mut!(up_p).cast(),
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(lr_u).cast(),
                    std::ptr::addr_of_mut!(s_u).cast(),
                    std::ptr::addr_of_mut!(kb_u).cast(),
                ];
                if t_reg == 1 {
                    let up_smem = (lr_u + 8) * 2;
                    // SAFETY: gr_up_mix_reduce_packed_t1 uses (lowrank + 8) * 2 B SMEM across 4-warp Split-K ceil(h_u/4) CTAs.
                    unsafe {
                        kernels.gr_up_mix_reduce_packed_t1.launch(
                            (h_u.div_ceil(4), 1, 1),
                            (128, 1, 1),
                            up_smem,
                            stream,
                            pdl,
                            &mut up_params,
                        )?;
                    }
                } else {
                    let up_smem = t_reg.min(8) * (lr_u + 8) * 2;
                    // SAFETY: gr_up_mix_reduce_packed_batch uses min(t_reg, 8)*(lowrank + 8)*2 B SMEM across 4-warp Split-K CTAs.
                    unsafe {
                        kernels.gr_up_mix_reduce_packed_batch.launch(
                            (h_u.div_ceil(4), t_reg.div_ceil(8), 1),
                            (128, 1, 1),
                            up_smem,
                            stream,
                            pdl,
                            &mut up_params,
                        )?;
                    }
                }
            }
            crate::qwen4::weights::GrMatrix::Fp8 { w, scales } => {
                let mut up_p = w.dev_ptr();
                let mut us_p = scales.dev_ptr();
                let mut up_params = [
                    std::ptr::addr_of_mut!(xn_p).cast(),
                    std::ptr::addr_of_mut!(gr_r_p).cast(),
                    std::ptr::addr_of_mut!(up_p).cast(),
                    std::ptr::addr_of_mut!(us_p).cast(),
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(t_reg).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(lr_u).cast(),
                    std::ptr::addr_of_mut!(s_u).cast(),
                ];
                if t_reg == 1 {
                    let up_smem = lr_u * 4;
                    // SAFETY: gr_up_mix_reduce_fp8_t1 uses lowrank*4 B SMEM and emits single-token output.
                    unsafe {
                        kernels.gr_up_mix_reduce_fp8_t1.launch(
                            (h_u.div_ceil(4), 1, 1),
                            (128, 1, 1),
                            up_smem,
                            stream,
                            false,
                            &mut up_params,
                        )?;
                    }
                } else {
                    let up_smem = t_reg.min(8) * lr_u * 4;
                    // SAFETY: gr_up_mix_reduce_fp8_batch uses min(t_reg, 8) * lowrank * 4 B SMEM cleanly across CHUNK=8.
                    unsafe {
                        kernels.gr_up_mix_reduce_fp8_batch.launch(
                            (h_u.div_ceil(4), t_reg.div_ceil(8), 1),
                            (128, 1, 1),
                            up_smem,
                            stream,
                            false,
                            &mut up_params,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_ple_block(
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        ple: &crate::qwen4::weights::PleWeights,
        state: &Qwen4State,
        mut weight_scale: f32,
        t_count: usize,
        dims: &Qwen4Dims,
        write_state: bool,
        pdl: bool,
    ) -> Result<(), RuntimeError> {
        let mut t_u = t_count as u32;
        let mut h_u = dims.hidden_size as u32;
        let mut s_u = dims.hc_count as u32;
        let mut sh_u = h_u * s_u;
        let mut total_elems = t_u * h_u;
        let mut fp8_p = state.ple_fp8_dev.dev_ptr();
        let mut bf16_p = state.ple_bf16_dev.dev_ptr();
        let mut dq_params = [
            std::ptr::addr_of_mut!(fp8_p).cast(),
            std::ptr::addr_of_mut!(bf16_p).cast(),
            std::ptr::addr_of_mut!(total_elems).cast(),
            std::ptr::addr_of_mut!(weight_scale).cast(),
        ];
        // SAFETY: ple_fp8_dev and ple_bf16_dev hold t_u * h_u elements.
        unsafe {
            kernels.ple_dequant_fp8.launch(
                (total_elems.div_ceil(1024), 1, 1),
                (256, 1, 1),
                0,
                stream,
                false,
                &mut dq_params,
            )?;
        }

        launch_linear(
            stream,
            kernels,
            &ple.key_proj,
            bf16_p,
            state.ple_k_dev.dev_ptr(),
            0,
            0,
            t_count,
            LinearEpilogue::StoreBf16,
            pdl,
        )?;
        launch_linear(
            stream,
            kernels,
            &ple.value_proj,
            bf16_p,
            state.ple_v_dev.dev_ptr(),
            0,
            0,
            t_count,
            LinearEpilogue::StoreBf16,
            pdl,
        )?;

        let mut r_p = state.r.dev_ptr();
        let mut kp_p = state.ple_k_dev.dev_ptr();
        let mut vp_p = state.ple_v_dev.dev_ptr();
        let mut nk_p = ple.norm_key_p1.dev_ptr();
        let mut nq_p = ple.norm_query_p1.dev_ptr();
        let mut nc_p = ple.norm_conv_p1.dev_ptr();
        let mut u_p = state.ple_u_dev.dev_ptr();
        let mut c_p = state.ple_c_dev.dev_ptr();
        let mut eps_f = dims.rms_norm_eps;
        let mut gv_params = [
            std::ptr::addr_of_mut!(r_p).cast(),
            std::ptr::addr_of_mut!(kp_p).cast(),
            std::ptr::addr_of_mut!(vp_p).cast(),
            std::ptr::addr_of_mut!(nk_p).cast(),
            std::ptr::addr_of_mut!(nq_p).cast(),
            std::ptr::addr_of_mut!(nc_p).cast(),
            std::ptr::addr_of_mut!(u_p).cast(),
            std::ptr::addr_of_mut!(c_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(h_u).cast(),
            std::ptr::addr_of_mut!(s_u).cast(),
            std::ptr::addr_of_mut!(eps_f).cast(),
        ];
        // SAFETY: ple_gate_gv_conv_norm sizes match sh_u and pre-offset norms.
        unsafe {
            kernels.ple_gate_gv_conv_norm.launch(
                (t_u * s_u, 1, 1),
                (256, 1, 1),
                0,
                stream,
                false,
                &mut gv_params,
            )?;
        }

        let mut cw_p = ple.conv_w.dev_ptr();
        let mut cs_p = state.ple_conv_state.dev_ptr();
        let mut ocs_p = state.ple_conv_state.dev_ptr();
        let mut ws_u = u32::from(write_state);
        let mut conv_params = [
            std::ptr::addr_of_mut!(r_p).cast(),
            std::ptr::addr_of_mut!(u_p).cast(),
            std::ptr::addr_of_mut!(c_p).cast(),
            std::ptr::addr_of_mut!(cw_p).cast(),
            std::ptr::addr_of_mut!(cs_p).cast(),
            std::ptr::addr_of_mut!(ocs_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(sh_u).cast(),
            std::ptr::addr_of_mut!(ws_u).cast(),
        ];
        // SAFETY: ple_dilated_conv_inject updates R[t, sh_dim] and optionally 9-frame ring.
        unsafe {
            kernels.ple_dilated_conv_inject.launch(
                (sh_u.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                false,
                &mut conv_params,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_gdn_branch(
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        gdn: &crate::qwen4::weights::GdnLayerWeights,
        state: &Qwen4State,
        g_idx: usize,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        t_count: usize,
        write_in_place: bool,
        pdl: bool,
        async_aux: bool,
        fused_attn_norm: Option<FusedGrNormParams>,
    ) -> Result<bool, RuntimeError> {
        let x_p = state.x.dev_ptr();
        let mut qkv_p = state.qkv.dev_ptr();
        let mut z_p = state.z.dev_ptr();
        let mut ga_p = state.g_a.dev_ptr();
        let mut gb_p = state.g_b.dev_ptr();
        if async_aux {
            state.ev_aux_start.record(stream)?;
            state.stream_aux.wait_event(&state.ev_aux_start)?;
            if !launch_linear_2way_fp8(
                &state.stream_aux,
                kernels,
                (&gdn.in_proj_a, ga_p),
                (&gdn.in_proj_b, gb_p),
                x_p,
                t_count,
                pdl,
            )? {
                launch_linear(
                    &state.stream_aux,
                    kernels,
                    &gdn.in_proj_a,
                    x_p,
                    ga_p,
                    0,
                    0,
                    t_count,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
                launch_linear(
                    &state.stream_aux,
                    kernels,
                    &gdn.in_proj_b,
                    x_p,
                    gb_p,
                    0,
                    0,
                    t_count,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
            }
            state.ev_aux_done.record(&state.stream_aux)?;

            if !launch_linear_kway_nvfp4(
                stream,
                kernels,
                &[(&gdn.in_proj_qkv, qkv_p), (&gdn.in_proj_z, z_p)],
                x_p,
                t_count,
                pdl,
            )? && !launch_linear_2way_fp8(
                stream,
                kernels,
                (&gdn.in_proj_qkv, qkv_p),
                (&gdn.in_proj_z, z_p),
                x_p,
                t_count,
                pdl,
            )? {
                launch_linear(
                    stream,
                    kernels,
                    &gdn.in_proj_qkv,
                    x_p,
                    qkv_p,
                    0,
                    0,
                    t_count,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
                launch_linear(
                    stream,
                    kernels,
                    &gdn.in_proj_z,
                    x_p,
                    z_p,
                    0,
                    0,
                    t_count,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
            }
        } else if !launch_linear_kway_nvfp4(
            stream,
            kernels,
            &[
                (&gdn.in_proj_qkv, qkv_p),
                (&gdn.in_proj_z, z_p),
                (&gdn.in_proj_a, ga_p),
                (&gdn.in_proj_b, gb_p),
            ],
            x_p,
            t_count,
            pdl,
        )? {
            if !launch_linear_2way_fp8(
                stream,
                kernels,
                (&gdn.in_proj_qkv, qkv_p),
                (&gdn.in_proj_z, z_p),
                x_p,
                t_count,
                pdl,
            )? {
                launch_linear(
                    stream,
                    kernels,
                    &gdn.in_proj_qkv,
                    x_p,
                    qkv_p,
                    0,
                    0,
                    t_count,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
                launch_linear(
                    stream,
                    kernels,
                    &gdn.in_proj_z,
                    x_p,
                    z_p,
                    0,
                    0,
                    t_count,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
            }
            if !launch_linear_2way_fp8(
                stream,
                kernels,
                (&gdn.in_proj_a, ga_p),
                (&gdn.in_proj_b, gb_p),
                x_p,
                t_count,
                pdl,
            )? {
                launch_linear(
                    stream,
                    kernels,
                    &gdn.in_proj_a,
                    x_p,
                    ga_p,
                    0,
                    0,
                    t_count,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
                launch_linear(
                    stream,
                    kernels,
                    &gdn.in_proj_b,
                    x_p,
                    gb_p,
                    0,
                    0,
                    t_count,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
            }
        }

        let mut t_u = t_count as u32;
        let mut dtot_u = dims.gdn_d_tot as u32;
        let mut wip_u = u32::from(write_in_place);
        let mut cw_p = gdn.conv_w.dev_ptr();
        let mut cstate_p = state
            .gdn_conv_states
            .slice_ptr(g_idx * state.gdn_conv_stride);
        let mut tr_conv_p = state
            .gdn_trace_conv
            .slice_ptr(g_idx * state.gdn_tr_conv_stride);
        let mut conv_params = [
            std::ptr::addr_of_mut!(qkv_p).cast(),
            std::ptr::addr_of_mut!(cw_p).cast(),
            std::ptr::addr_of_mut!(cstate_p).cast(),
            std::ptr::addr_of_mut!(qkv_p).cast(),
            std::ptr::addr_of_mut!(tr_conv_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(dtot_u).cast(),
            std::ptr::addr_of_mut!(wip_u).cast(),
        ];
        // SAFETY: Each thread processes independent column d across t_count frames in-place safely.
        unsafe {
            kernels.gdn_conv4_silu.launch(
                (dtot_u.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut conv_params,
            )?;
        }
        if async_aux {
            stream.wait_event(&state.ev_aux_done)?;
        }

        let mut vh_u = dims.gdn_v_heads as u32;
        let mut qkh_u = dims.gdn_qk_heads as u32;
        let mut dtb_p = gdn.dt_bias.dev_ptr();
        let mut alog_p = gdn.a_log.dev_ptr();

        let mut st_p = state
            .gdn_state_arena
            .slice_ptr(g_idx * state.gdn_state_stride);
        let mut sc_p = state
            .gdn_state_scale
            .slice_ptr(g_idx * state.gdn_scale_stride);
        let mut gy_p = state.gdn_y.dev_ptr();
        let mut tr_d_p = state
            .gdn_trace_decay
            .slice_ptr(g_idx * state.gdn_tr_decay_stride);
        let mut tr_k_p = state.gdn_trace_k.slice_ptr(g_idx * state.gdn_tr_kd_stride);
        let mut tr_del_p = state
            .gdn_trace_delta
            .slice_ptr(g_idx * state.gdn_tr_kd_stride);
        let mut no_fork = u32::MAX;
        let mut no_rest = u32::MAX;
        let rec_fn = if opts.gdn_state.is_fp16() {
            &kernels.gdn_recurrent_chronostate16_fused
        } else {
            &kernels.gdn_recurrent_fp32_fused
        };
        let mut rec_params = [
            std::ptr::addr_of_mut!(qkv_p).cast(),
            std::ptr::addr_of_mut!(ga_p).cast(),
            std::ptr::addr_of_mut!(gb_p).cast(),
            std::ptr::addr_of_mut!(dtb_p).cast(),
            std::ptr::addr_of_mut!(alog_p).cast(),
            std::ptr::addr_of_mut!(st_p).cast(),
            std::ptr::addr_of_mut!(sc_p).cast(),
            std::ptr::addr_of_mut!(gy_p).cast(),
            std::ptr::addr_of_mut!(tr_d_p).cast(),
            std::ptr::addr_of_mut!(tr_k_p).cast(),
            std::ptr::addr_of_mut!(tr_del_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(qkh_u).cast(),
            std::ptr::addr_of_mut!(vh_u).cast(),
            std::ptr::addr_of_mut!(wip_u).cast(),
            std::ptr::addr_of_mut!(no_fork).cast(),
            std::ptr::addr_of_mut!(no_rest).cast(),
        ];
        // SAFETY: ChronoState-L2 Split-GDN-16 fused recurrence buffers match layer g_idx slice bounds.
        unsafe {
            rec_fn.launch((vh_u, 16, 1), (32, 1, 1), 0, stream, pdl, &mut rec_params)?;
        }

        let mut nw_p = gdn.norm_w.dev_ptr();
        let mut eps_f = dims.rms_norm_eps;
        let mut on_params = [
            std::ptr::addr_of_mut!(gy_p).cast(),
            std::ptr::addr_of_mut!(z_p).cast(),
            std::ptr::addr_of_mut!(nw_p).cast(),
            std::ptr::addr_of_mut!(gy_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(vh_u).cast(),
            std::ptr::addr_of_mut!(eps_f).cast(),
        ];
        // SAFETY: gdn_out_norm_sigmoid normalizes per head CTA [128] in-place cleanly.
        unsafe {
            kernels.gdn_out_norm_sigmoid.launch(
                (t_u * vh_u, 1, 1),
                (128, 1, 1),
                0,
                stream,
                pdl,
                &mut on_params,
            )?;
        }

        let r_p = state.r.dev_ptr();
        let inj_p = state.gr_inj.dev_ptr();
        launch_linear_splitk_fused(
            stream,
            kernels,
            &gdn.out_proj,
            gy_p,
            r_p,
            inj_p,
            r_p,
            dims.hc_count as u32,
            t_count,
            LinearEpilogue::GrScatterAdd,
            state.lin_splitk_part.dev_ptr(),
            dims.hidden_size,
            16,
            pdl,
            fused_attn_norm,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_qsa_branch(
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        qsa: &crate::qwen4::weights::QsaLayerWeights,
        weights: &Qwen4Weights,
        state: &Qwen4State,
        q_idx: usize,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        t_count: usize,
        start_pos: u32,
        scb_pos_ptr: u64,
        pdl: bool,
        fused_attn_norm: Option<FusedGrNormParams>,
    ) -> Result<bool, RuntimeError> {
        let x_p = state.x.dev_ptr();
        let qg_p = state.q_gate.dev_ptr();
        let k_p = state.k_in.dev_ptr();
        let v_p = state.v_in.dev_ptr();
        let iqk_p = state.iqk.dev_ptr();
        if !launch_linear_kway_nvfp4(
            stream,
            kernels,
            &[
                (&qsa.q_proj, qg_p),
                (&qsa.k_proj, k_p),
                (&qsa.v_proj, v_p),
                (&qsa.index_qk_proj, iqk_p),
            ],
            x_p,
            t_count,
            pdl,
        )? {
            launch_linear(
                stream,
                kernels,
                &qsa.q_proj,
                x_p,
                qg_p,
                0,
                0,
                t_count,
                LinearEpilogue::StoreBf16,
                pdl,
            )?;
            launch_linear(
                stream,
                kernels,
                &qsa.k_proj,
                x_p,
                k_p,
                0,
                0,
                t_count,
                LinearEpilogue::StoreBf16,
                pdl,
            )?;
            launch_linear(
                stream,
                kernels,
                &qsa.v_proj,
                x_p,
                v_p,
                0,
                0,
                t_count,
                LinearEpilogue::StoreBf16,
                pdl,
            )?;
            launch_linear(
                stream,
                kernels,
                &qsa.index_qk_proj,
                x_p,
                iqk_p,
                0,
                0,
                t_count,
                LinearEpilogue::StoreBf16,
                pdl,
            )?;
        }

        let mut qg_r = qg_p;
        let mut kin_r = k_p;
        let mut vin_r = v_p;
        let mut iqk_r = iqk_p;
        let mut qnp_r = qsa.q_norm_p1.dev_ptr();
        let mut knp_r = qsa.k_norm_p1.dev_ptr();
        let mut iqnp_r = qsa.idx_q_norm_p1.dev_ptr();
        let mut rope_r = weights.qsa_rope_inv_freq.dev_ptr();
        let mut qrot_r = state.q_rot.dev_ptr();
        let mut gate_r = state.gate_buf.dev_ptr();
        let mut kvk_r = state.qsa_kv_k[q_idx].dev_ptr();
        let mut kvv_r = state.qsa_kv_v[q_idx].dev_ptr();
        let mut kvsk_r = state.qsa_kv_scale_k[q_idx].dev_ptr();
        let mut kvsv_r = state.qsa_kv_scale_v[q_idx].dev_ptr();
        let mut iqrot_r = state.iq_rot.dev_ptr();
        let mut raw_ik_r = state.qsa_raw_ik[q_idx].dev_ptr();
        let mut scb_p = scb_pos_ptr;
        let mut t_u = t_count as u32;
        let mut spos_u = start_pos;
        let mut n_q_u = dims.num_heads as u32;
        let mut n_kv_u = dims.num_kv_heads as u32;
        let mut n_idx_u = dims.idx_q_heads as u32;
        let mut rot_u = dims.rotary_dim as u32;
        let mut kv_i8_u = u32::from(opts.kv_cache.is_int8());
        let mut eps_b = dims.rms_norm_eps.to_bits();
        let qk_grid_x = n_q_u + 2 * n_kv_u + n_idx_u + 1;

        let mut qk_params = [
            std::ptr::addr_of_mut!(qg_r).cast(),
            std::ptr::addr_of_mut!(kin_r).cast(),
            std::ptr::addr_of_mut!(vin_r).cast(),
            std::ptr::addr_of_mut!(iqk_r).cast(),
            std::ptr::addr_of_mut!(qnp_r).cast(),
            std::ptr::addr_of_mut!(knp_r).cast(),
            std::ptr::addr_of_mut!(iqnp_r).cast(),
            std::ptr::addr_of_mut!(rope_r).cast(),
            std::ptr::addr_of_mut!(qrot_r).cast(),
            std::ptr::addr_of_mut!(gate_r).cast(),
            std::ptr::addr_of_mut!(kvk_r).cast(),
            std::ptr::addr_of_mut!(kvv_r).cast(),
            std::ptr::addr_of_mut!(kvsk_r).cast(),
            std::ptr::addr_of_mut!(kvsv_r).cast(),
            std::ptr::addr_of_mut!(iqrot_r).cast(),
            std::ptr::addr_of_mut!(raw_ik_r).cast(),
            std::ptr::addr_of_mut!(scb_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(spos_u).cast(),
            std::ptr::addr_of_mut!(n_q_u).cast(),
            std::ptr::addr_of_mut!(n_kv_u).cast(),
            std::ptr::addr_of_mut!(n_idx_u).cast(),
            std::ptr::addr_of_mut!(rot_u).cast(),
            std::ptr::addr_of_mut!(kv_i8_u).cast(),
            std::ptr::addr_of_mut!(eps_b).cast(),
        ];
        // SAFETY: QSA QK norm/RoPE/KV append parameters and grid planes match PTX contract.
        unsafe {
            kernels.qsa_qk_norm_rope_kv_append.launch(
                (qk_grid_x, t_u, 1),
                (256, 1, 1),
                0,
                stream,
                false,
                &mut qk_params,
            )?;
        }

        let mut kln_r = qsa.idx_k_norm_p1.dev_ptr();
        let mut pooled_r = state.qsa_pooled_k[q_idx].dev_ptr();
        let mut scores_r = state.qsa_scores.dev_ptr();
        let mut max_blks_u = state.max_blocks as u32;
        let idx_gx = max_blks_u.div_ceil(4);
        let mut idx_params = [
            std::ptr::addr_of_mut!(raw_ik_r).cast(),
            std::ptr::addr_of_mut!(kln_r).cast(),
            std::ptr::addr_of_mut!(rope_r).cast(),
            std::ptr::addr_of_mut!(pooled_r).cast(),
            std::ptr::addr_of_mut!(iqrot_r).cast(),
            std::ptr::addr_of_mut!(scores_r).cast(),
            std::ptr::addr_of_mut!(scb_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(spos_u).cast(),
            std::ptr::addr_of_mut!(n_idx_u).cast(),
            std::ptr::addr_of_mut!(rot_u).cast(),
            std::ptr::addr_of_mut!(max_blks_u).cast(),
            std::ptr::addr_of_mut!(eps_b).cast(),
        ];
        // SAFETY: qsa_indexer_update_and_score computes block scores up to max_blocks.
        unsafe {
            kernels.qsa_indexer_update_and_score.launch(
                (idx_gx, t_u, 1),
                (128, 1, 1),
                0,
                stream,
                false,
                &mut idx_params,
            )?;
        }

        let mut sel_r = state.qsa_sel_blocks.dev_ptr();
        let mut cnt_r = state.qsa_sel_counts.dev_ptr();
        let mut top_params = [
            std::ptr::addr_of_mut!(scores_r).cast(),
            std::ptr::addr_of_mut!(sel_r).cast(),
            std::ptr::addr_of_mut!(cnt_r).cast(),
            std::ptr::addr_of_mut!(scb_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(spos_u).cast(),
            std::ptr::addr_of_mut!(max_blks_u).cast(),
        ];
        // SAFETY: qsa_indexer_top512 selects <= 512 blocks per token t_u.
        unsafe {
            kernels.qsa_indexer_top512.launch(
                (t_u, 1, 1),
                (256, 1, 1),
                0,
                stream,
                false,
                &mut top_params,
            )?;
        }

        let mut o_r = state.qsa_splitk_o.dev_ptr();
        let mut m_r = state.qsa_splitk_m.dev_ptr();
        let mut l_r = state.qsa_splitk_l.dev_ptr();
        let mut splits_u = QWEN4_QSA_SPLITS as u32;
        let mut attn_sc = 1.0f32 / (dims.head_dim as f32).sqrt();
        let mut sk_params = [
            std::ptr::addr_of_mut!(qrot_r).cast(),
            std::ptr::addr_of_mut!(kvk_r).cast(),
            std::ptr::addr_of_mut!(kvv_r).cast(),
            std::ptr::addr_of_mut!(kvsk_r).cast(),
            std::ptr::addr_of_mut!(kvsv_r).cast(),
            std::ptr::addr_of_mut!(sel_r).cast(),
            std::ptr::addr_of_mut!(cnt_r).cast(),
            std::ptr::addr_of_mut!(o_r).cast(),
            std::ptr::addr_of_mut!(m_r).cast(),
            std::ptr::addr_of_mut!(l_r).cast(),
            std::ptr::addr_of_mut!(scb_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(spos_u).cast(),
            std::ptr::addr_of_mut!(n_q_u).cast(),
            std::ptr::addr_of_mut!(n_kv_u).cast(),
            std::ptr::addr_of_mut!(splits_u).cast(),
            std::ptr::addr_of_mut!(kv_i8_u).cast(),
            std::ptr::addr_of_mut!(attn_sc).cast(),
        ];
        // SAFETY: Split-K buffers match [t_u, n_q_u, splits_u, 256] F32 contract.
        unsafe {
            kernels.qsa_attention_splitk.launch(
                (splits_u, n_q_u, t_u),
                (256, 1, 1),
                0,
                stream,
                false,
                &mut sk_params,
            )?;
        }

        let mut qsay_r = state.qsa_y.dev_ptr();
        let mut merge_params = [
            std::ptr::addr_of_mut!(o_r).cast(),
            std::ptr::addr_of_mut!(m_r).cast(),
            std::ptr::addr_of_mut!(l_r).cast(),
            std::ptr::addr_of_mut!(gate_r).cast(),
            std::ptr::addr_of_mut!(qsay_r).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(n_q_u).cast(),
            std::ptr::addr_of_mut!(splits_u).cast(),
        ];
        // SAFETY: qsa_attention_merge_sigmoid writes gated BF16 output qsa_y[t_u, n_q_u, 256].
        unsafe {
            kernels.qsa_attention_merge_sigmoid.launch(
                (n_q_u, t_u, 1),
                (256, 1, 1),
                0,
                stream,
                false,
                &mut merge_params,
            )?;
        }

        let r_p = state.r.dev_ptr();
        let inj_p = state.gr_inj.dev_ptr();
        launch_linear_splitk_fused(
            stream,
            kernels,
            &qsa.o_proj,
            qsay_r,
            r_p,
            inj_p,
            r_p,
            dims.hc_count as u32,
            t_count,
            LinearEpilogue::GrScatterAdd,
            state.lin_splitk_part.dev_ptr(),
            dims.hidden_size,
            16,
            pdl,
            fused_attn_norm,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe_branch(
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        moe: &crate::qwen4::weights::MoeLayerWeights,
        state: &Qwen4State,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        t_count: usize,
        pdl: bool,
        next_hc_norm: Option<FusedGrNormParams>,
    ) -> Result<bool, RuntimeError> {
        let mut x_p = state.x.dev_ptr();
        let mut rl_p = state.router_logits.dev_ptr();
        state.ev_aux_start.record(stream)?;
        state.stream_aux.wait_event(&state.ev_aux_start)?;
        launch_swiglu(
            &state.stream_aux,
            kernels,
            &moe.shared_gate_up,
            x_p,
            state.shared_h.dev_ptr(),
            t_count,
            pdl,
        )?;
        launch_linear(
            &state.stream_aux,
            kernels,
            &moe.shared_down,
            state.shared_h.dev_ptr(),
            state.shared_y.dev_ptr(),
            0,
            0,
            t_count,
            LinearEpilogue::StoreBf16,
            pdl,
        )?;
        state.ev_aux_done.record(&state.stream_aux)?;

        let mut sgw_p = moe.shared_gate_w.dev_ptr();
        let mut tids_p = state.topk_ids.dev_ptr();
        let mut tw_p = state.topk_weights.dev_ptr();
        let mut ssc_p = state.shared_scale.dev_ptr();
        let mut uid_p = state.uniq_ids.dev_ptr();
        let mut tmask_p = state.tok_mask.dev_ptr();
        let mut uwt_p = state.tok_weights.dev_ptr();
        let mut uks_p = state.tok_kslots.dev_ptr();
        let mut ucnt_p = state.uniq_count.dev_ptr();
        let mut t_u = t_count as u32;
        let mut ne_u = dims.num_experts as u32;
        let mut tk_u = dims.top_k as u32;
        let mut h_u = dims.hidden_size as u32;
        let mut norm_pk_u = u32::from(opts.norm_topk_prob);

        let used_fused_router = match &moe.router_gate {
            QuantLinear::Fp8 {
                w,
                scales,
                rows,
                cols,
            } if t_count > 0
                && t_count <= 8
                && dims.num_experts <= 256
                && dims.top_k <= 8
                && *cols >= 512
                && cols.div_ceil(256) <= 16
                && (*rows as usize) <= dims.hidden_size =>
            {
                let mut rw_p = w.dev_ptr();
                let mut rsc_p = scales.dev_ptr();
                let mut rpart_p = state.lin_splitk_part.dev_ptr();
                let mut rw_rows = *rows;
                let mut rw_cols = *cols;
                let mut ks_u = rw_cols.div_ceil(256);
                let mut sk_params = [
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(rw_p).cast(),
                    std::ptr::addr_of_mut!(rsc_p).cast(),
                    std::ptr::addr_of_mut!(rpart_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(rw_rows).cast(),
                    std::ptr::addr_of_mut!(rw_cols).cast(),
                ];
                // SAFETY: linear_fp8_splitk_f32 partials [ks_u, t_u, rw_rows] fit inside state.lin_splitk_part.
                unsafe {
                    kernels.linear_fp8_splitk_f32.launch(
                        (rw_rows.div_ceil(16), t_u.div_ceil(8), ks_u),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut sk_params,
                    )?;
                }
                let mut rc_params = [
                    std::ptr::addr_of_mut!(rpart_p).cast(),
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(sgw_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(tw_p).cast(),
                    std::ptr::addr_of_mut!(ssc_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(uwt_p).cast(),
                    std::ptr::addr_of_mut!(uks_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(ne_u).cast(),
                    std::ptr::addr_of_mut!(tk_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(ks_u).cast(),
                    std::ptr::addr_of_mut!(norm_pk_u).cast(),
                ];
                // SAFETY: moe_reduce_route_compact_t8 matches [ks_u, t_u, ne_u] and T <= 8 bounds.
                unsafe {
                    kernels.moe_reduce_route_compact_t8.launch(
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut rc_params,
                    )?;
                }
                true
            }
            _ => {
                launch_linear(
                    stream,
                    kernels,
                    &moe.router_gate,
                    x_p,
                    rl_p,
                    0,
                    0,
                    t_count,
                    LinearEpilogue::StoreF32,
                    pdl,
                )?;
                let mut rt_params = [
                    std::ptr::addr_of_mut!(rl_p).cast(),
                    std::ptr::addr_of_mut!(x_p).cast(),
                    std::ptr::addr_of_mut!(sgw_p).cast(),
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(tw_p).cast(),
                    std::ptr::addr_of_mut!(ssc_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(ne_u).cast(),
                    std::ptr::addr_of_mut!(tk_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(norm_pk_u).cast(),
                ];
                // SAFETY: moe_route_and_shared_gate sizes match [t_u, num_experts/top_k].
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
                false
            }
        };

        let mut inter_u = dims.moe_inter as u32;
        let mut gup_p = moe.gate_up_packed.dev_ptr();
        let mut gus_p = moe.gate_up_scales.dev_ptr();
        let mut gs2_p = moe.gate_scale2.dev_ptr();
        let mut us2_p = moe.up_scale2.dev_ptr();
        let mut dnp_p = moe.down_packed.dev_ptr();
        let mut dns_p = moe.down_scales.dev_ptr();
        let mut ds2_p = moe.down_scale2.dev_ptr();
        let mut moeh_p = state.moe_h.dev_ptr();
        let mut yacc_p = state.y_accum.dev_ptr();

        if t_count == 1 {
            let mut up_params = [
                std::ptr::addr_of_mut!(x_p).cast(),
                std::ptr::addr_of_mut!(tids_p).cast(),
                std::ptr::addr_of_mut!(gup_p).cast(),
                std::ptr::addr_of_mut!(gus_p).cast(),
                std::ptr::addr_of_mut!(gs2_p).cast(),
                std::ptr::addr_of_mut!(us2_p).cast(),
                std::ptr::addr_of_mut!(moeh_p).cast(),
                std::ptr::addr_of_mut!(h_u).cast(),
                std::ptr::addr_of_mut!(inter_u).cast(),
            ];
            // SAFETY: moe_up_swiglu_nvfp4_t1 processes 8 rows/CTA with static 8192 B SMEM across 8 warps.
            unsafe {
                kernels.moe_up_swiglu_nvfp4_t1.launch(
                    (inter_u.div_ceil(8), tk_u, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut up_params,
                )?;
            }
            let mut dn_params = [
                std::ptr::addr_of_mut!(moeh_p).cast(),
                std::ptr::addr_of_mut!(tids_p).cast(),
                std::ptr::addr_of_mut!(tw_p).cast(),
                std::ptr::addr_of_mut!(dnp_p).cast(),
                std::ptr::addr_of_mut!(dns_p).cast(),
                std::ptr::addr_of_mut!(ds2_p).cast(),
                std::ptr::addr_of_mut!(yacc_p).cast(),
                std::ptr::addr_of_mut!(h_u).cast(),
                std::ptr::addr_of_mut!(inter_u).cast(),
            ];
            // SAFETY: moe_down_combine_nvfp4_t1 processes 16 rows/CTA with static 2048 B SMEM across 8 warps.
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
        } else {
            if !used_fused_router {
                let mut cmp_params = [
                    std::ptr::addr_of_mut!(tids_p).cast(),
                    std::ptr::addr_of_mut!(tw_p).cast(),
                    std::ptr::addr_of_mut!(uid_p).cast(),
                    std::ptr::addr_of_mut!(tmask_p).cast(),
                    std::ptr::addr_of_mut!(uwt_p).cast(),
                    std::ptr::addr_of_mut!(uks_p).cast(),
                    std::ptr::addr_of_mut!(ucnt_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(tk_u).cast(),
                    std::ptr::addr_of_mut!(ne_u).cast(),
                ];
                // SAFETY: moe_compact_unique reduces [t_u, top_k] into unique expert arrays.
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
            }
            let max_u = t_u * tk_u;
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
                std::ptr::addr_of_mut!(t_u).cast(),
                std::ptr::addr_of_mut!(h_u).cast(),
                std::ptr::addr_of_mut!(inter_u).cast(),
            ];
            // SAFETY: moe_up_swiglu_nvfp4_dedup uses static 16608 B SMEM across 16 rows/CTA and 8 warps.
            unsafe {
                kernels.moe_up_swiglu_nvfp4_dedup.launch(
                    (inter_u.div_ceil(16), max_u, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut up_params,
                )?;
            }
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
                std::ptr::addr_of_mut!(t_u).cast(),
                std::ptr::addr_of_mut!(h_u).cast(),
                std::ptr::addr_of_mut!(inter_u).cast(),
                std::ptr::addr_of_mut!(tk_u).cast(),
            ];
            // SAFETY: moe_down_combine_nvfp4_dedup uses static 8384 B SMEM across 32 rows/CTA and 8 warps.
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

        stream.wait_event(&state.ev_aux_done)?;
        let mut r_p = state.r.dev_ptr();
        let mut sy_p = state.shared_y.dev_ptr();
        let mut inj_p = state.gr_inj.dev_ptr();
        let mut s_u = dims.hc_count as u32;
        if let Some(mut fn_p) = next_hc_norm
            && h_u <= 2048
            && h_u.is_multiple_of(8)
            && fn_p.w_stride.is_multiple_of(4)
        {
            let mut fin_params = [
                std::ptr::addr_of_mut!(r_p).cast(),
                std::ptr::addr_of_mut!(yacc_p).cast(),
                std::ptr::addr_of_mut!(sy_p).cast(),
                std::ptr::addr_of_mut!(ssc_p).cast(),
                std::ptr::addr_of_mut!(inj_p).cast(),
                std::ptr::addr_of_mut!(fn_p.hc_norm_ptr).cast(),
                std::ptr::addr_of_mut!(fn_p.xn_ptr).cast(),
                std::ptr::addr_of_mut!(t_u).cast(),
                std::ptr::addr_of_mut!(h_u).cast(),
                std::ptr::addr_of_mut!(s_u).cast(),
                std::ptr::addr_of_mut!(tk_u).cast(),
                std::ptr::addr_of_mut!(fn_p.w_stride).cast(),
                std::ptr::addr_of_mut!(fn_p.add_one).cast(),
                std::ptr::addr_of_mut!(fn_p.eps).cast(),
            ];
            // SAFETY: moe_shared_gr_finalize_norm reduces y_accum + shared_y, updates R, and writes normalized xn.
            unsafe {
                kernels.moe_shared_gr_finalize_norm.launch(
                    (t_u * s_u, 1, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut fin_params,
                )?;
            }
            return Ok(true);
        }
        let mut fin_params = [
            std::ptr::addr_of_mut!(r_p).cast(),
            std::ptr::addr_of_mut!(yacc_p).cast(),
            std::ptr::addr_of_mut!(sy_p).cast(),
            std::ptr::addr_of_mut!(ssc_p).cast(),
            std::ptr::addr_of_mut!(inj_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(h_u).cast(),
            std::ptr::addr_of_mut!(s_u).cast(),
            std::ptr::addr_of_mut!(tk_u).cast(),
        ];
        // SAFETY: moe_shared_and_gr_finalize deterministically reduces y_accum[t, 0..top_k] and shared_y.
        unsafe {
            kernels.moe_shared_and_gr_finalize.launch(
                (h_u.div_ceil(256), t_u, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut fin_params,
            )?;
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_lm_head(
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        weights: &Qwen4Weights,
        state: &Qwen4State,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        t_count: usize,
        pdl: bool,
    ) -> Result<(), RuntimeError> {
        let mut fh_p = state.final_h.dev_ptr();
        let mut bp_p = state.best_packed.dev_ptr();
        let mut scnt_p = state.surv_counts.dev_ptr();
        let mut t_u = t_count as u32;
        let mut v_u = dims.vocab_size as u32;
        let mut h_u = dims.hidden_size as u32;

        let mut init_params = [
            std::ptr::addr_of_mut!(bp_p).cast(),
            std::ptr::addr_of_mut!(scnt_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
        ];
        // SAFETY: hypercone_init_best resets best_packed[t_u] and surv_counts[t_u].
        unsafe {
            kernels.hypercone_init_best.launch(
                (1, 1, 1),
                (64, 1, 1),
                0,
                stream,
                pdl,
                &mut init_params,
            )?;
        }

        match (opts.lm_head_mode, &weights.lm_head) {
            (LmHeadMode::HyperCone, QuantLinear::Bf16 { w, .. })
                if weights.lm_head_nvfp4_shadow.is_some()
                    && weights.lm_head_residual_l2.is_some() =>
            {
                let Some(QuantLinear::Nvfp4 {
                    packed,
                    scales,
                    scale2,
                    ..
                }) = weights.lm_head_nvfp4_shadow.as_ref()
                else {
                    unreachable!();
                };
                let res_l2 = weights
                    .lm_head_residual_l2
                    .as_ref()
                    .expect("lm_head_residual_l2");
                let mut lmw_p = w.dev_ptr();
                let mut hot_p = weights.hypercone.hot_ids.dev_ptr();
                let mut hn_p = state.h_norm.dev_ptr();
                let mut n_hot_u = weights.hypercone.n_hot;
                let mut nh_params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(lmw_p).cast(),
                    std::ptr::addr_of_mut!(hot_p).cast(),
                    std::ptr::addr_of_mut!(hn_p).cast(),
                    std::ptr::addr_of_mut!(bp_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(n_hot_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                let norm_smem = t_u.min(8) * h_u * 2;
                let scr_mult = if t_u <= 4 { 4 } else { 3 };
                let screen_ctas = (state.sm_count * scr_mult).clamp(64, 768);
                let hot_ctas = weights.hypercone.n_hot.div_ceil(16).min(state.sm_count * 2).max(64);
                // SAFETY: lm_head_norm_and_hot_bf16 fills h_norm[t_u] and updates best_packed[t_u] over hot_ids.
                unsafe {
                    kernels.lm_head_norm_and_hot_bf16.launch(
                        (hot_ctas, t_u.div_ceil(8), 1),
                        (128, 1, 1),
                        norm_smem,
                        stream,
                        pdl,
                        &mut nh_params,
                    )?;
                }

                let mut lmp_p = packed.dev_ptr();
                let mut lms_p = scales.dev_ptr();
                let mut lm2_p = scale2.dev_ptr();
                let mut res_p = res_l2.dev_ptr();
                let mut sid_p = state.surv_ids.dev_ptr();
                let mut max_surv_u = QWEN4_MAX_LM_SURV as u32;
                let mut scr_params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(hn_p).cast(),
                    std::ptr::addr_of_mut!(lmp_p).cast(),
                    std::ptr::addr_of_mut!(lms_p).cast(),
                    std::ptr::addr_of_mut!(lm2_p).cast(),
                    std::ptr::addr_of_mut!(res_p).cast(),
                    std::ptr::addr_of_mut!(bp_p).cast(),
                    std::ptr::addr_of_mut!(sid_p).cast(),
                    std::ptr::addr_of_mut!(scnt_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(max_surv_u).cast(),
                ];
                if t_u == 1 {
                    let screen_ctas_t1 = (state.sm_count * 6).clamp(64, 1536);
                    let scr_smem_t1 = h_u.div_ceil(32) * 80;
                    // SAFETY: lm_head_screen_nvfp4_exact_t1 stages h[0] once at 80 B/blk32 stride for streaming T=1 screening.
                    unsafe {
                        kernels.lm_head_screen_nvfp4_exact_t1.launch(
                            (screen_ctas_t1, 1, 1),
                            (256, 1, 1),
                            scr_smem_t1,
                            stream,
                            pdl,
                            &mut scr_params,
                        )?;
                    }
                } else {
                    let scr_smem = t_u.min(8) * (h_u + 8) * 2;
                    // SAFETY: lm_head_screen_nvfp4_exact screens vocab once via mma_m16n8k16_f16_f32 into surv_ids.
                    unsafe {
                        kernels.lm_head_screen_nvfp4_exact.launch(
                            (screen_ctas, t_u.div_ceil(8), 1),
                            (256, 1, 1),
                            scr_smem,
                            stream,
                            pdl,
                            &mut scr_params,
                        )?;
                    }
                }

                let mut ver_params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(lmw_p).cast(),
                    std::ptr::addr_of_mut!(sid_p).cast(),
                    std::ptr::addr_of_mut!(scnt_p).cast(),
                    std::ptr::addr_of_mut!(bp_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(max_surv_u).cast(),
                ];
                // SAFETY: lm_head_verify_surviving_bf16 checks surviving rows (or falls back to full vocab on overflow).
                unsafe {
                    kernels.lm_head_verify_surviving_bf16.launch(
                        (256, t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut ver_params,
                    )?;
                }
            }
            (LmHeadMode::HyperCone, QuantLinear::Bf16 { w, .. }) if t_count == 1 => {
                let hc = &weights.hypercone;
                let mut rad_p = hc.rademacher_signs.dev_ptr();
                let mut hn_p = state.h_norm.dev_ptr();
                let mut hsk_p = state.h_sketch.dev_ptr();
                let mut sk_params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(rad_p).cast(),
                    std::ptr::addr_of_mut!(hn_p).cast(),
                    std::ptr::addr_of_mut!(hsk_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: hypercone_sketch_and_norm fills h_norm[t_u] and h_sketch[t_u, 16].
                unsafe {
                    kernels.hypercone_sketch_and_norm.launch(
                        (t_u, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        false,
                        &mut sk_params,
                    )?;
                }

                let mut lmw_p = w.dev_ptr();
                let mut hot_p = hc.hot_ids.dev_ptr();
                let mut n_hot_u = hc.n_hot;
                let mut hot_params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(lmw_p).cast(),
                    std::ptr::addr_of_mut!(hot_p).cast(),
                    std::ptr::addr_of_mut!(bp_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(n_hot_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: hypercone_hot_bf16 establishes exact lower bound tau_t over hot rows.
                unsafe {
                    kernels.hypercone_hot_bf16.launch(
                        (n_hot_u.div_ceil(4), t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        false,
                        &mut hot_params,
                    )?;
                }

                let mut cen_p = hc.centroids_bf16.dev_ptr();
                let mut rad_c_p = hc.rad.dev_ptr();
                let mut invmu_p = hc.inv_mu_norm.dev_ptr();
                let mut cmin_p = hc.c_min.dev_ptr();
                let mut cmax_p = hc.c_max.dev_ptr();
                let mut rperp_p = hc.r_perp_max.dev_ptr();
                let mut sclu_p = state.surv_clusters.dev_ptr();
                let mut n_clu_u = hc.n_clusters;
                let mut scr_params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(hn_p).cast(),
                    std::ptr::addr_of_mut!(cen_p).cast(),
                    std::ptr::addr_of_mut!(rad_c_p).cast(),
                    std::ptr::addr_of_mut!(invmu_p).cast(),
                    std::ptr::addr_of_mut!(cmin_p).cast(),
                    std::ptr::addr_of_mut!(cmax_p).cast(),
                    std::ptr::addr_of_mut!(rperp_p).cast(),
                    std::ptr::addr_of_mut!(bp_p).cast(),
                    std::ptr::addr_of_mut!(sclu_p).cast(),
                    std::ptr::addr_of_mut!(scnt_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(n_clu_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: hypercone_screen_cones appends cluster IDs whose dual bound >= tau_t.
                unsafe {
                    kernels.hypercone_screen_cones.launch(
                        (n_clu_u, t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        false,
                        &mut scr_params,
                    )?;
                }

                let mut cst_p = hc.cluster_starts.dev_ptr();
                let mut cln_p = hc.cluster_lens.dev_ptr();
                let mut sid_p = hc.sorted_ids.dev_ptr();
                let mut cs_u = hc.cluster_size;
                let eval_gx = (n_clu_u * cs_u).div_ceil(4);
                let mut ev_params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(lmw_p).cast(),
                    std::ptr::addr_of_mut!(sclu_p).cast(),
                    std::ptr::addr_of_mut!(scnt_p).cast(),
                    std::ptr::addr_of_mut!(cst_p).cast(),
                    std::ptr::addr_of_mut!(cln_p).cast(),
                    std::ptr::addr_of_mut!(sid_p).cast(),
                    std::ptr::addr_of_mut!(bp_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(n_clu_u).cast(),
                    std::ptr::addr_of_mut!(cs_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: hypercone_eval_surviving_bf16 evaluates all surviving cluster rows.
                unsafe {
                    kernels.hypercone_eval_surviving_bf16.launch(
                        (eval_gx, t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        false,
                        &mut ev_params,
                    )?;
                }
            }
            (
                LmHeadMode::HyperCone,
                QuantLinear::Nvfp4 {
                    packed,
                    scales,
                    scale2,
                    ..
                },
            ) if t_count == 1 => {
                let hc = &weights.hypercone;
                let mut rad_p = hc.rademacher_signs.dev_ptr();
                let mut hn_p = state.h_norm.dev_ptr();
                let mut hsk_p = state.h_sketch.dev_ptr();
                let mut sk_params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(rad_p).cast(),
                    std::ptr::addr_of_mut!(hn_p).cast(),
                    std::ptr::addr_of_mut!(hsk_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: hypercone_sketch_and_norm fills h_norm[t_u] and h_sketch[t_u, 16].
                unsafe {
                    kernels.hypercone_sketch_and_norm.launch(
                        (t_u, 1, 1),
                        (256, 1, 1),
                        0,
                        stream,
                        false,
                        &mut sk_params,
                    )?;
                }

                let mut lmp_p = packed.dev_ptr();
                let mut lms_p = scales.dev_ptr();
                let mut lm2_p = scale2.dev_ptr();
                let mut hot_p = hc.hot_ids.dev_ptr();
                let mut n_hot_u = hc.n_hot;
                let mut hot_params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(lmp_p).cast(),
                    std::ptr::addr_of_mut!(lms_p).cast(),
                    std::ptr::addr_of_mut!(lm2_p).cast(),
                    std::ptr::addr_of_mut!(hot_p).cast(),
                    std::ptr::addr_of_mut!(bp_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(n_hot_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: hypercone_hot_nvfp4 establishes lower bound tau_t over NVFP4 hot rows.
                unsafe {
                    kernels.hypercone_hot_nvfp4.launch(
                        (n_hot_u.div_ceil(4), t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        false,
                        &mut hot_params,
                    )?;
                }

                let mut cen_p = hc.centroids_bf16.dev_ptr();
                let mut rad_c_p = hc.rad.dev_ptr();
                let mut invmu_p = hc.inv_mu_norm.dev_ptr();
                let mut cmin_p = hc.c_min.dev_ptr();
                let mut cmax_p = hc.c_max.dev_ptr();
                let mut rperp_p = hc.r_perp_max.dev_ptr();
                let mut sclu_p = state.surv_clusters.dev_ptr();
                let mut n_clu_u = hc.n_clusters;
                let mut scr_params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(hn_p).cast(),
                    std::ptr::addr_of_mut!(cen_p).cast(),
                    std::ptr::addr_of_mut!(rad_c_p).cast(),
                    std::ptr::addr_of_mut!(invmu_p).cast(),
                    std::ptr::addr_of_mut!(cmin_p).cast(),
                    std::ptr::addr_of_mut!(cmax_p).cast(),
                    std::ptr::addr_of_mut!(rperp_p).cast(),
                    std::ptr::addr_of_mut!(bp_p).cast(),
                    std::ptr::addr_of_mut!(sclu_p).cast(),
                    std::ptr::addr_of_mut!(scnt_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(n_clu_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: hypercone_screen_cones screens cones matching NVFP4 dequantized bounds.
                unsafe {
                    kernels.hypercone_screen_cones.launch(
                        (n_clu_u, t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        false,
                        &mut scr_params,
                    )?;
                }

                let mut cst_p = hc.cluster_starts.dev_ptr();
                let mut cln_p = hc.cluster_lens.dev_ptr();
                let mut sid_p = hc.sorted_ids.dev_ptr();
                let mut cs_u = hc.cluster_size;
                let eval_gx = (n_clu_u * cs_u).div_ceil(4);
                let mut ev_params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(lmp_p).cast(),
                    std::ptr::addr_of_mut!(lms_p).cast(),
                    std::ptr::addr_of_mut!(lm2_p).cast(),
                    std::ptr::addr_of_mut!(sclu_p).cast(),
                    std::ptr::addr_of_mut!(scnt_p).cast(),
                    std::ptr::addr_of_mut!(cst_p).cast(),
                    std::ptr::addr_of_mut!(cln_p).cast(),
                    std::ptr::addr_of_mut!(sid_p).cast(),
                    std::ptr::addr_of_mut!(bp_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(n_clu_u).cast(),
                    std::ptr::addr_of_mut!(cs_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: hypercone_eval_surviving_nvfp4 evaluates surviving clusters in NVFP4.
                unsafe {
                    kernels.hypercone_eval_surviving_nvfp4.launch(
                        (eval_gx, t_u, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        false,
                        &mut ev_params,
                    )?;
                }
            }
            (_, QuantLinear::Bf16 { w, .. }) => {
                let mut lmw_p = w.dev_ptr();
                let mut full_params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(lmw_p).cast(),
                    std::ptr::addr_of_mut!(bp_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                let full_smem = 8 * h_u * 2;
                let full_ctas = (state.sm_count * 2).clamp(64, 512);
                // SAFETY: TensorCone-MMA lm_head_full_argmax_bf16 streams vocab once across zero-padded CHUNK_T=8 SMEM.
                unsafe {
                    kernels.lm_head_full_argmax_bf16.launch(
                        (full_ctas, t_u.div_ceil(8), 1),
                        (128, 1, 1),
                        full_smem,
                        stream,
                        false,
                        &mut full_params,
                    )?;
                }
            }
            (
                _,
                QuantLinear::Nvfp4 {
                    packed,
                    scales,
                    scale2,
                    ..
                },
            ) => {
                let mut lmp_p = packed.dev_ptr();
                let mut lms_p = scales.dev_ptr();
                let mut lm2_p = scale2.dev_ptr();
                let mut full_params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(lmp_p).cast(),
                    std::ptr::addr_of_mut!(lms_p).cast(),
                    std::ptr::addr_of_mut!(lm2_p).cast(),
                    std::ptr::addr_of_mut!(bp_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                let full_smem = t_u.min(8) * h_u * 2;
                let full_ctas = (state.sm_count * 2).clamp(64, 512);
                // SAFETY: FluxCone-Batch lm_head_full_argmax_nvfp4 streams vocab once across CHUNK_T=8.
                unsafe {
                    kernels.lm_head_full_argmax_nvfp4.launch(
                        (full_ctas, t_u.div_ceil(8), 1),
                        (128, 1, 1),
                        full_smem,
                        stream,
                        false,
                        &mut full_params,
                    )?;
                }
            }
            (_, QuantLinear::Fp8 { .. }) => {
                return Err(RuntimeError::InvalidArgument(
                    "lm_head must be bf16 or nvfp4".into(),
                ));
            }
        }

        let mut arg_p = state.target_argmax.dev_ptr();
        let mut unpk_params = [
            std::ptr::addr_of_mut!(bp_p).cast(),
            std::ptr::addr_of_mut!(arg_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
        ];
        // SAFETY: lm_head_unpack_argmax unpacks t_u argmax token IDs.
        unsafe {
            kernels.lm_head_unpack_argmax.launch(
                (1, 1, 1),
                (64, 1, 1),
                0,
                stream,
                pdl,
                &mut unpk_params,
            )?;
        }
        Ok(())
    }

    fn gather_ple_to_pinned(&mut self, tokens: &[u32], advance: bool) -> Result<(), RuntimeError> {
        let Some(ref store) = self.ple_store else {
            return Ok(());
        };
        let i32_toks: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let needed_rows = tokens.len() * athanor_quant::ple::PLE_NGRAM_HEADS;
        let mut stack_rows = [0u64; QWEN4_T_MAX * athanor_quant::ple::PLE_NGRAM_HEADS];
        let mut heap_rows;
        let row_ids: &mut [u64] = if needed_rows <= stack_rows.len() {
            &mut stack_rows[..needed_rows]
        } else {
            heap_rows = vec![0u64; needed_rows];
            &mut heap_rows
        };
        let bytes = self.state.ple_pinned.as_mut_slice();
        let next_hist = store.gather_tokens(
            &i32_toks,
            self.state.ple_history,
            row_ids,
            &mut bytes[..tokens.len() * PLE_TOKEN_BYTES],
        )?;
        if advance {
            self.state.ple_history = next_hist;
        }
        Ok(())
    }

    pub fn prefill(&mut self, prompt_ids: &[u32]) -> Result<u32, RuntimeError> {
        if prompt_ids.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "prefill requires at least one token".into(),
            ));
        }
        self.ctx.make_current()?;
        if self.seq_pos + prompt_ids.len() >= self.opts.max_seq_len {
            return Err(RuntimeError::InvalidArgument(
                "prompt exceeds max_seq_len".into(),
            ));
        }

        let mut last_pred = 0u32;
        let total_chunks = prompt_ids.len().div_ceil(QWEN4_T_MAX);
        for (chunk_idx, chunk) in prompt_ids.chunks(QWEN4_T_MAX).enumerate() {
            let is_last_chunk = chunk_idx + 1 == total_chunks;
            self.gather_ple_to_pinned(chunk, true)?;
            if self.ple_store.is_some() {
                // SAFETY: ple_pinned holds at least chunk.len() * PLE_TOKEN_BYTES bytes.
                unsafe {
                    self.stream.htod_ptr_async(
                        self.state.ple_fp8_dev.dev_ptr(),
                        self.state.ple_pinned.as_ptr(),
                        chunk.len() * PLE_TOKEN_BYTES,
                    )?;
                }
            }
            self.state.tok_ids_dev.htod_async(chunk, &self.stream)?;
            let pdl = self.opts.use_pdl && self.ctx.info.cc_major >= 9;
            Self::record_forward_batch(
                &self.ctx,
                &self.stream,
                &self.kernels,
                &self.weights,
                &self.state,
                self.dflash.as_ref(),
                self.ple_store.as_ref(),
                &self.dims,
                &self.opts,
                chunk.len(),
                true,
                self.seq_pos as u32,
                0,
                false,
                is_last_chunk,
                None,
            )?;
            if let Some(ref df) = self.dflash
                && self.opts.spec_mode != SpecMode::Off
            {
                df.ingest_context_taps(
                    &self.stream,
                    &self.kernels,
                    self.state.tap_buf.dev_ptr(),
                    chunk.len(),
                    0,
                    self.seq_pos as u32,
                    pdl,
                )?;
            }
            if is_last_chunk {
                let mut out_args = vec![0u32; chunk.len()];
                self.state.target_argmax.dtoh_async(&mut out_args, &self.stream)?;
                self.stream.sync()?;
                last_pred = out_args[chunk.len() - 1];
            } else {
                self.stream.sync()?;
            }
            self.seq_pos += chunk.len();
        }

        self.state.scb_next_tok.htod_async(&[last_pred], &self.stream)?;
        self.state
            .scb_pos
            .htod_async(&[self.seq_pos as u32], &self.stream)?;
        self.stream.sync()?;
        self.last_prefix_tokens.extend_from_slice(prompt_ids);
        self.last_prefix_pred = Some(last_pred);
        self.scb_next_tok_cached = Some(last_pred);
        Ok(last_pred)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_t1_round(
        ctx: &CudaDriverContext,
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        weights: &Qwen4Weights,
        state: &mut Qwen4State,
        dflash: Option<&DFlash2Module>,
        ple_store: Option<&HostPleStore>,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        mut prof: Option<&mut Qwen4Profile>,
    ) -> Result<(), RuntimeError> {
        let pdl = opts.use_pdl && ctx.info.cc_major >= 9;
        if ple_store.is_some() {
            // SAFETY: ple_pinned hosts the current token's gathered FP8 PLE embedding.
            unsafe {
                stream.htod_ptr_async(
                    state.ple_fp8_dev.dev_ptr(),
                    state.ple_pinned.as_ptr(),
                    PLE_TOKEN_BYTES,
                )?;
            }
        }
        stream.dtod_copy_async(&state.tok_ids_dev, &state.scb_next_tok, 4)?;
        Self::record_forward_batch(
            ctx,
            stream,
            kernels,
            weights,
            state,
            dflash,
            ple_store,
            dims,
            opts,
            1,
            true,
            0,
            state.scb_pos.dev_ptr(),
            false,
            true,
            prof.as_deref_mut(),
        )?;
        if let Some(df) = dflash
            && opts.spec_mode != SpecMode::Off
        {
            df.ingest_context_taps(
                stream,
                kernels,
                state.tap_buf.dev_ptr(),
                1,
                state.scb_pos.dev_ptr(),
                0,
                pdl,
            )?;
        }
        Self::launch_verify_greedy_and_roll(
            stream,
            kernels,
            state,
            state.target_argmax.dev_ptr(),
            1,
        )?;
        // SAFETY: scb_pinned holds 256 bytes; offset 4 receives u32 next_tok after verify.
        unsafe {
            stream.dtoh_ptr_async(
                state.scb_pinned.as_mut_slice()[4..8].as_mut_ptr().cast(),
                state.scb_next_tok.dev_ptr(),
                4,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_lm_head_topk_row(
        ctx: &CudaDriverContext,
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        weights: &Qwen4Weights,
        state: &Qwen4State,
        dims: &Qwen4Dims,
        row_idx: usize,
        nvfp4_scale: f32,
        pdl: bool,
        mut prof: Option<&mut Qwen4Profile>,
    ) -> Result<(), RuntimeError> {
        let ev = if prof.is_some() {
            Some((ctx.new_event(false)?, ctx.new_event(false)?))
        } else {
            None
        };
        if let Some((ref s, _)) = ev {
            s.record(stream)?;
        }

        let mut h_p = state.final_h.slice_ptr(row_idx * dims.hidden_size * 2);
        let mut ps_p = state.lm_topk_part_scores.dev_ptr();
        let mut pi_p = state.lm_topk_part_ids.dev_ptr();
        let mut os_p = state.lm_topk_out_scores.dev_ptr();
        let mut oi_p = state.lm_topk_out_ids.dev_ptr();
        let mut t_u = 1u32;
        let mut v_u = dims.vocab_size as u32;
        let mut h_u = dims.hidden_size as u32;
        let mut n_parts = v_u.div_ceil(64).clamp(1, QWEN4_MAX_TOPK_PARTS as u32);

        match &weights.lm_head {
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
                    kernels.lm_head_topk_bf16.launch(
                        (n_parts, 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Nvfp4 { packed, scales, .. } => {
                let mut wp_p = packed.dev_ptr();
                let mut ws_p = scales.dev_ptr();
                let mut sc2 = nvfp4_scale;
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
                    kernels.lm_head_topk_nvfp4.launch(
                        (n_parts, 1, 1),
                        (128, 1, 1),
                        0,
                        stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Fp8 { .. } => {
                return Err(RuntimeError::InvalidArgument(
                    "lm_head must be bf16 or nvfp4".into(),
                ));
            }
        }

        let mut k_u = dims.vocab_size.min(QWEN4_GPU_TOPK) as u32;
        let mut cap_mut = 0.0f32;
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
        // SAFETY: lm_head_topk_reduce reduces n_parts * 16 entries into k_u outputs cleanly.
        unsafe {
            kernels.lm_head_topk_reduce.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut red_params,
            )?;
        }

        if let Some((ref s, ref e)) = ev
            && let Some(ref mut p) = prof
        {
            e.record(stream)?;
            e.sync()?;
            p.lm_head_ms += s.elapsed_ms(e)? as f64;
            p.hypercone_surviving_pct += 100.0;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_t1_topk_round(
        ctx: &CudaDriverContext,
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        weights: &Qwen4Weights,
        state: &mut Qwen4State,
        dflash: Option<&DFlash2Module>,
        ple_store: Option<&HostPleStore>,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        nvfp4_scale: f32,
        mut prof: Option<&mut Qwen4Profile>,
    ) -> Result<(), RuntimeError> {
        let pdl = opts.use_pdl && ctx.info.cc_major >= 9;
        if ple_store.is_some() {
            // SAFETY: ple_pinned hosts the current token's gathered FP8 PLE embedding.
            unsafe {
                stream.htod_ptr_async(
                    state.ple_fp8_dev.dev_ptr(),
                    state.ple_pinned.as_ptr(),
                    PLE_TOKEN_BYTES,
                )?;
            }
        }
        // SAFETY: tok_in_pinned holds 4 bytes containing the current u32 token ID.
        unsafe {
            stream.htod_ptr_async(state.tok_ids_dev.dev_ptr(), state.tok_in_pinned.as_ptr(), 4)?;
        }
        Self::record_forward_batch(
            ctx,
            stream,
            kernels,
            weights,
            state,
            dflash,
            ple_store,
            dims,
            opts,
            1,
            true,
            0,
            state.scb_pos.dev_ptr(),
            false,
            false,
            prof.as_deref_mut(),
        )?;
        if let Some(df) = dflash
            && opts.spec_mode != SpecMode::Off
        {
            df.ingest_context_taps(
                stream,
                kernels,
                state.tap_buf.dev_ptr(),
                1,
                state.scb_pos.dev_ptr(),
                0,
                pdl,
            )?;
        }
        Self::launch_lm_head_topk_row(
            ctx,
            stream,
            kernels,
            weights,
            state,
            dims,
            0,
            nvfp4_scale,
            pdl,
            prof.as_deref_mut(),
        )?;
        Self::launch_verify_greedy_and_roll(
            stream,
            kernels,
            state,
            state.lm_topk_out_ids.dev_ptr(),
            1,
        )?;
        let k_eff = dims.vocab_size.min(QWEN4_GPU_TOPK);
        // SAFETY: topk_scores_pinned and topk_ids_pinned hold at least QWEN4_GPU_TOPK * 4 bytes.
        unsafe {
            stream.dtoh_ptr_async(
                state.topk_scores_pinned.as_mut_slice().as_mut_ptr().cast(),
                state.lm_topk_out_scores.dev_ptr(),
                k_eff * 4,
            )?;
            stream.dtoh_ptr_async(
                state.topk_ids_pinned.as_mut_slice().as_mut_ptr().cast(),
                state.lm_topk_out_ids.dev_ptr(),
                k_eff * 4,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_spec_round(
        ctx: &CudaDriverContext,
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        weights: &Qwen4Weights,
        state: &mut Qwen4State,
        df: &DFlash2Module,
        ple_store: Option<&HostPleStore>,
        dims: &Qwen4Dims,
        opts: &Qwen4Options,
        block_size: usize,
        mut prof: Option<&mut Qwen4Profile>,
    ) -> Result<(), RuntimeError> {
        let pdl = opts.use_pdl && ctx.info.cc_major >= 9;
        if ple_store.is_some() {
            // SAFETY: ple_pinned holds [block_size, PLE_TOKEN_BYTES] gathered on host.
            unsafe {
                stream.htod_ptr_async(
                    state.ple_fp8_dev.dev_ptr(),
                    state.ple_pinned.as_ptr(),
                    block_size * PLE_TOKEN_BYTES,
                )?;
            }
        }
        stream.dtod_copy_async(&state.tok_ids_dev, &df.draft_tokens, block_size * 4)?;

        let overlap_ingest = prof.is_none();
        let ingest_launched = Self::record_forward_batch(
            ctx,
            stream,
            kernels,
            weights,
            state,
            Some(df),
            ple_store,
            dims,
            opts,
            block_size,
            false,
            0,
            state.scb_pos.dev_ptr(),
            overlap_ingest,
            true,
            prof.as_deref_mut(),
        )?;

        if ingest_launched {
            stream.wait_event(&state.ev_ingest_done)?;
        }

        let ev_c = if prof.is_some() {
            Some((ctx.new_event(false)?, ctx.new_event(false)?))
        } else {
            None
        };
        if let Some((ref s, _)) = ev_c {
            s.record(stream)?;
        }
        if !ingest_launched {
            df.ingest_context_taps(
                stream,
                kernels,
                state.tap_buf.dev_ptr(),
                block_size,
                state.scb_pos.dev_ptr(),
                0,
                pdl,
            )?;
        }
        Self::launch_verify_greedy_and_roll(
            stream,
            kernels,
            state,
            state.target_argmax.dev_ptr(),
            block_size as u32,
        )?;
        if let Some((ref s, ref e)) = ev_c
            && let Some(ref mut p) = prof
        {
            Self::launch_commit_gdn_and_ple(
                stream,
                kernels,
                state,
                dims,
                opts.gdn_state.is_fp16(),
                pdl,
            )?;
            e.record(stream)?;
            e.sync()?;
            p.commit_ms += s.elapsed_ms(e)? as f64;

            let ev_d = (ctx.new_event(false)?, ctx.new_event(false)?);
            ev_d.0.record(stream)?;
            df.draft_block(
                stream,
                kernels,
                weights,
                &state.scb_next_tok,
                state.scb_pos.dev_ptr(),
                0,
                state.lin_splitk_part.dev_ptr(),
                dims.hidden_size,
                pdl,
            )?;
            ev_d.1.record(stream)?;
            ev_d.1.sync()?;
            p.dflash_ms += ev_d.0.elapsed_ms(&ev_d.1)? as f64;
        } else {
            state.ev_verify_done.record(stream)?;
            state.stream_dflash.wait_event(&state.ev_verify_done)?;
            df.draft_block(
                &state.stream_dflash,
                kernels,
                weights,
                &state.scb_next_tok,
                state.scb_pos.dev_ptr(),
                0,
                state.lin_splitk_part.dev_ptr(),
                dims.hidden_size,
                pdl,
            )?;
            state.ev_draft_done.record(&state.stream_dflash)?;
            Self::launch_commit_gdn_and_ple(
                stream,
                kernels,
                state,
                dims,
                opts.gdn_state.is_fp16(),
                pdl,
            )?;
            stream.wait_event(&state.ev_draft_done)?;
        }

        // Batched pinned readback: accept(0..4), next_tok(4..8), emitted[0..16](12..76), draft[0..16](76..140), probs[0..15](140..200).
        // SAFETY: scb_pinned holds 256 bytes and all device pointers match the copied byte spans.
        unsafe {
            let base = state.scb_pinned.as_mut_slice().as_mut_ptr();
            stream.dtoh_ptr_async(base.cast(), state.scb_accept.dev_ptr(), 4)?;
            stream.dtoh_ptr_async(base.add(4).cast(), state.scb_next_tok.dev_ptr(), 4)?;
            stream.dtoh_ptr_async(
                base.add(12).cast(),
                state.emitted_tokens.dev_ptr(),
                block_size * 4,
            )?;
            stream.dtoh_ptr_async(
                base.add(76).cast(),
                df.draft_tokens.dev_ptr(),
                block_size * 4,
            )?;
            stream.dtoh_ptr_async(
                base.add(140).cast(),
                df.slot_probs.dev_ptr(),
                (block_size - 1) * 4,
            )?;
        }
        Ok(())
    }

    fn launch_verify_greedy_and_roll(
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        state: &Qwen4State,
        target_argmax_ptr: u64,
        t_count: u32,
    ) -> Result<(), RuntimeError> {
        let mut targ_p = target_argmax_ptr;
        let mut drft_p = state.tok_ids_dev.dev_ptr();
        let mut emit_p = state.emitted_tokens.dev_ptr();
        let mut acc_p = state.scb_accept.dev_ptr();
        let mut nxt_p = state.scb_next_tok.dev_ptr();
        let mut pos_p = state.scb_pos.dev_ptr();
        let mut t_u = t_count;
        let mut params = [
            std::ptr::addr_of_mut!(targ_p).cast(),
            std::ptr::addr_of_mut!(drft_p).cast(),
            std::ptr::addr_of_mut!(emit_p).cast(),
            std::ptr::addr_of_mut!(acc_p).cast(),
            std::ptr::addr_of_mut!(nxt_p).cast(),
            std::ptr::addr_of_mut!(pos_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
        ];
        // SAFETY: verify_greedy_and_roll runs 1 warp writing SCB outputs atomically for downstream commit.
        unsafe {
            kernels.verify_greedy_and_roll.launch(
                (1, 1, 1),
                (32, 1, 1),
                0,
                stream,
                false,
                &mut params,
            )?;
        }
        Ok(())
    }

    fn launch_commit_gdn_and_ple(
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        state: &Qwen4State,
        dims: &Qwen4Dims,
        state_fp16: bool,
        pdl: bool,
    ) -> Result<(), RuntimeError> {
        let mut tbl_p = state.gdn_layer_table.dev_ptr();
        let mut acc_p = state.scb_accept.dev_ptr();
        let mut nl_u = dims.gdn_layer_count as u32;
        let mut vh_u = dims.gdn_v_heads as u32;
        let mut dtot_u = dims.gdn_d_tot as u32;
        let mut fp16_u = u32::from(state_fp16);
        let mut gdn_params = [
            std::ptr::addr_of_mut!(tbl_p).cast(),
            std::ptr::addr_of_mut!(acc_p).cast(),
            std::ptr::addr_of_mut!(nl_u).cast(),
            std::ptr::addr_of_mut!(vh_u).cast(),
            std::ptr::addr_of_mut!(dtot_u).cast(),
            std::ptr::addr_of_mut!(fp16_u).cast(),
        ];
        // SAFETY: gdn_layer_table holds nl_u entries pointing to GDN state and trace buffers.
        unsafe {
            kernels.gdn_commit_all_layers.launch(
                (nl_u * vh_u, 1, 1),
                (128, 1, 1),
                0,
                stream,
                pdl,
                &mut gdn_params,
            )?;
        }

        let mut pcs_p = state.ple_conv_state.dev_ptr();
        let mut ptc_p = state.ple_c_dev.dev_ptr();
        let mut sh_u = (dims.hc_count * dims.hidden_size) as u32;
        let mut ple_params = [
            std::ptr::addr_of_mut!(pcs_p).cast(),
            std::ptr::addr_of_mut!(ptc_p).cast(),
            std::ptr::addr_of_mut!(acc_p).cast(),
            std::ptr::addr_of_mut!(sh_u).cast(),
        ];
        // SAFETY: ple_conv_commit shifts 9-frame ring in-place by *scb_accept frames.
        unsafe {
            kernels.ple_conv_commit.launch(
                (sh_u.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                stream,
                false,
                &mut ple_params,
            )?;
        }
        Ok(())
    }

    pub fn compute_logits(&mut self, t_count: usize) -> Result<Vec<f32>, RuntimeError> {
        if t_count == 0 {
            return Ok(Vec::new());
        }
        if t_count > QWEN4_T_MAX {
            return Err(RuntimeError::InvalidArgument(format!(
                "compute_logits t_count {t_count} > QWEN4_T_MAX {QWEN4_T_MAX}"
            )));
        }
        self.ctx.make_current()?;
        let vocab = self.dims.vocab_size;
        let need_bytes = QWEN4_T_MAX * vocab * 4;
        if self.logits_dev.as_ref().is_none_or(|b| b.bytes < need_bytes) {
            self.logits_dev = Some(self.ctx.alloc(need_bytes)?);
        }
        let mut out_logits_p = self.logits_dev.as_ref().expect("logits_dev allocated").dev_ptr();
        let pdl = self.opts.use_pdl && self.ctx.info.cc_major >= 9;
        let mut fh_p = self.state.final_h.dev_ptr();
        let mut t_u = t_count as u32;
        let mut v_u = vocab as u32;
        let mut h_u = self.dims.hidden_size as u32;
        let gx = v_u.div_ceil(4);

        match &self.weights.lm_head {
            QuantLinear::Bf16 { w, .. } => {
                let mut w_p = w.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(w_p).cast(),
                    std::ptr::addr_of_mut!(out_logits_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: lm_head_logits_bf16 writes [t_u, vocab] f32 logits into logits_dev.
                unsafe {
                    self.kernels.lm_head_logits_bf16.launch(
                        (gx, t_u, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        pdl,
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
                let mut tensor_scale = match self.logits_nvfp4_scale {
                    Some(s) => s,
                    None => {
                        let mut sc = [0.0f32; 1];
                        scale2.dtoh_async(&mut sc, &self.stream)?;
                        self.stream.sync()?;
                        self.logits_nvfp4_scale = Some(sc[0]);
                        sc[0]
                    }
                };
                let mut wp_p = packed.dev_ptr();
                let mut ws_p = scales.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(wp_p).cast(),
                    std::ptr::addr_of_mut!(ws_p).cast(),
                    std::ptr::addr_of_mut!(tensor_scale).cast(),
                    std::ptr::addr_of_mut!(out_logits_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: lm_head_logits_nvfp4 writes [t_u, vocab] scaled f32 logits into logits_dev.
                unsafe {
                    self.kernels.lm_head_logits_nvfp4.launch(
                        (gx, t_u, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Fp8 { .. } => {
                return Err(RuntimeError::InvalidArgument(
                    "lm_head must be bf16 or nvfp4".into(),
                ));
            }
        }

        let mut host_logits = vec![0.0f32; t_count * vocab];
        self.logits_dev
            .as_ref()
            .expect("logits_dev allocated")
            .dtoh_async(&mut host_logits, &self.stream)?;
        self.stream.sync()?;
        Ok(host_logits)
    }

    fn ensure_lm_head_nvfp4_scale(&mut self) -> Result<f32, RuntimeError> {
        match &self.weights.lm_head {
            QuantLinear::Nvfp4 { scale2, .. } => match self.logits_nvfp4_scale {
                Some(s) => Ok(s),
                None => {
                    let mut sc = [0.0f32; 1];
                    scale2.dtoh_async(&mut sc, &self.stream)?;
                    self.stream.sync()?;
                    self.logits_nvfp4_scale = Some(sc[0]);
                    Ok(sc[0])
                }
            },
            _ => Ok(1.0),
        }
    }

    pub fn compute_logits_row(&mut self, row_idx: usize) -> Result<Vec<f32>, RuntimeError> {
        if row_idx >= QWEN4_T_MAX {
            return Err(RuntimeError::InvalidArgument(format!(
                "compute_logits_row row_idx {row_idx} >= QWEN4_T_MAX {QWEN4_T_MAX}"
            )));
        }
        self.ctx.make_current()?;
        let vocab = self.dims.vocab_size;
        let need_bytes = vocab * 4;
        if self.logits_dev.as_ref().is_none_or(|b| b.bytes < need_bytes) {
            self.logits_dev = Some(self.ctx.alloc(need_bytes)?);
        }
        let mut tensor_scale = self.ensure_lm_head_nvfp4_scale()?;
        let pdl = self.opts.use_pdl && self.ctx.info.cc_major >= 9;
        let mut out_logits_p = self.logits_dev.as_ref().expect("logits_dev allocated").dev_ptr();
        let mut fh_p = self.state.final_h.slice_ptr(row_idx * self.dims.hidden_size * 2);
        let mut t_u = 1u32;
        let mut v_u = vocab as u32;
        let mut h_u = self.dims.hidden_size as u32;
        let gx = v_u.div_ceil(4);

        match &self.weights.lm_head {
            QuantLinear::Bf16 { w, .. } => {
                let mut w_p = w.dev_ptr();
                let mut params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(w_p).cast(),
                    std::ptr::addr_of_mut!(out_logits_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: lm_head_logits_bf16 writes [1, vocab] f32 logits into logits_dev.
                unsafe {
                    self.kernels.lm_head_logits_bf16.launch(
                        (gx, 1, 1),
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
                let mut params = [
                    std::ptr::addr_of_mut!(fh_p).cast(),
                    std::ptr::addr_of_mut!(wp_p).cast(),
                    std::ptr::addr_of_mut!(ws_p).cast(),
                    std::ptr::addr_of_mut!(tensor_scale).cast(),
                    std::ptr::addr_of_mut!(out_logits_p).cast(),
                    std::ptr::addr_of_mut!(t_u).cast(),
                    std::ptr::addr_of_mut!(v_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                ];
                // SAFETY: lm_head_logits_nvfp4 writes [1, vocab] scaled f32 logits into logits_dev.
                unsafe {
                    self.kernels.lm_head_logits_nvfp4.launch(
                        (gx, 1, 1),
                        (128, 1, 1),
                        0,
                        &self.stream,
                        pdl,
                        &mut params,
                    )?;
                }
            }
            QuantLinear::Fp8 { .. } => {
                return Err(RuntimeError::InvalidArgument(
                    "lm_head must be bf16 or nvfp4".into(),
                ));
            }
        }

        let mut host_logits = vec![0.0f32; vocab];
        self.logits_dev
            .as_ref()
            .expect("logits_dev allocated")
            .dtoh_async(&mut host_logits, &self.stream)?;
        self.stream.sync()?;
        Ok(host_logits)
    }

    pub(crate) fn compute_topk_row(&mut self, row_idx: usize) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        if row_idx >= QWEN4_T_MAX {
            return Err(RuntimeError::InvalidArgument(format!(
                "compute_topk_row row_idx {row_idx} >= QWEN4_T_MAX {QWEN4_T_MAX}"
            )));
        }
        self.ctx.make_current()?;
        let nvfp4_scale = self.ensure_lm_head_nvfp4_scale()?;
        let pdl = self.opts.use_pdl && self.ctx.info.cc_major >= 9;
        Self::launch_lm_head_topk_row(
            &self.ctx,
            &self.stream,
            &self.kernels,
            &self.weights,
            &self.state,
            &self.dims,
            row_idx,
            nvfp4_scale,
            pdl,
            None,
        )?;
        let k_eff = self.dims.vocab_size.min(QWEN4_GPU_TOPK);
        // SAFETY: topk_scores_pinned and topk_ids_pinned hold at least QWEN4_GPU_TOPK * 4 bytes.
        unsafe {
            self.stream.dtoh_ptr_async(
                self.state
                    .topk_scores_pinned
                    .as_mut_slice()
                    .as_mut_ptr()
                    .cast(),
                self.state.lm_topk_out_scores.dev_ptr(),
                k_eff * 4,
            )?;
            self.stream.dtoh_ptr_async(
                self.state.topk_ids_pinned.as_mut_slice().as_mut_ptr().cast(),
                self.state.lm_topk_out_ids.dev_ptr(),
                k_eff * 4,
            )?;
        }
        self.stream.sync()?;
        let scores = self
            .state
            .topk_scores_pinned
            .as_slice()
            .chunks_exact(4)
            .take(k_eff)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let ids = self
            .state
            .topk_ids_pinned
            .as_slice()
            .chunks_exact(4)
            .take(k_eff)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        Ok((scores, ids))
    }

    pub fn prefill_with_logits(&mut self, prompt_ids: &[u32]) -> Result<(u32, Vec<f32>), RuntimeError> {
        if prompt_ids.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "prefill requires at least one token".into(),
            ));
        }
        self.reset()?;
        let pred = self.prefill(prompt_ids)?;
        let last_chunk_len = ((prompt_ids.len() - 1) % QWEN4_T_MAX) + 1;
        let logits = self.compute_logits_row(last_chunk_len - 1)?;
        Ok((pred, logits))
    }

    pub(crate) fn decode_step_greedy_profiled(
        &mut self,
        token: u32,
        mut prof: Option<&mut Qwen4Profile>,
    ) -> Result<u32, RuntimeError> {
        self.ctx.make_current()?;
        if self.seq_pos + 1 >= self.opts.max_seq_len {
            return Err(RuntimeError::InvalidArgument(
                "decode exceeds max_seq_len".into(),
            ));
        }
        if (token as usize) >= self.dims.vocab_size {
            return Err(RuntimeError::InvalidArgument(format!(
                "token {token} >= vocab_size {}",
                self.dims.vocab_size
            )));
        }
        self.gather_ple_to_pinned(&[token], true)?;
        if self.scb_next_tok_cached != Some(token) {
            self.state.scb_next_tok.htod_async(&[token], &self.stream)?;
        }
        if self.opts.use_graphs && prof.is_none() {
            if self.graphed_t1.is_none() {
                self.stream.begin_capture()?;
                Self::record_t1_round(
                    &self.ctx,
                    &self.stream,
                    &self.kernels,
                    &self.weights,
                    &mut self.state,
                    self.dflash.as_ref(),
                    self.ple_store.as_ref(),
                    &self.dims,
                    &self.opts,
                    None,
                )?;
                let exec = self.stream.end_capture_instantiate()?;
                self.graphed_t1 = Some(CapturedRoundGraph { exec });
            }
            self.graphed_t1
                .as_ref()
                .expect("graphed_t1")
                .exec
                .launch(&self.stream)?;
        } else {
            Self::record_t1_round(
                &self.ctx,
                &self.stream,
                &self.kernels,
                &self.weights,
                &mut self.state,
                self.dflash.as_ref(),
                self.ple_store.as_ref(),
                &self.dims,
                &self.opts,
                prof.as_deref_mut(),
            )?;
        }
        self.stream.sync()?;
        let pred = u32::from_le_bytes(
            self.state.scb_pinned.as_slice()[4..8]
                .try_into()
                .map_err(|_| QuantError::CodecError("scb read".into()))?,
        );
        self.seq_pos += 1;
        self.scb_next_tok_cached = Some(pred);
        if let Some(ref mut p) = prof {
            p.steps += 1;
            p.accepted_tokens += 1;
        }
        Ok(pred)
    }

    pub fn decode_step_greedy(&mut self, token: u32) -> Result<u32, RuntimeError> {
        self.decode_step_greedy_profiled(token, None)
    }

    pub(crate) fn decode_step_topk_profiled(
        &mut self,
        token: u32,
        mut prof: Option<&mut Qwen4Profile>,
    ) -> Result<(Vec<f32>, Vec<u32>), RuntimeError> {
        self.ctx.make_current()?;
        if self.seq_pos + 1 >= self.opts.max_seq_len {
            return Err(RuntimeError::InvalidArgument(
                "decode exceeds max_seq_len".into(),
            ));
        }
        if (token as usize) >= self.dims.vocab_size {
            return Err(RuntimeError::InvalidArgument(format!(
                "token {token} >= vocab_size {}",
                self.dims.vocab_size
            )));
        }
        let nvfp4_scale = self.ensure_lm_head_nvfp4_scale()?;
        self.gather_ple_to_pinned(&[token], true)?;
        self.state.tok_in_pinned.as_mut_slice()[..4].copy_from_slice(&token.to_le_bytes());

        if self.opts.use_graphs && prof.is_none() {
            if self.graphed_t1_topk.is_none() {
                self.stream.begin_capture()?;
                Self::record_t1_topk_round(
                    &self.ctx,
                    &self.stream,
                    &self.kernels,
                    &self.weights,
                    &mut self.state,
                    self.dflash.as_ref(),
                    self.ple_store.as_ref(),
                    &self.dims,
                    &self.opts,
                    nvfp4_scale,
                    None,
                )?;
                let exec = self.stream.end_capture_instantiate()?;
                self.graphed_t1_topk = Some(CapturedRoundGraph { exec });
            }
            self.graphed_t1_topk
                .as_ref()
                .expect("graphed_t1_topk")
                .exec
                .launch(&self.stream)?;
        } else {
            Self::record_t1_topk_round(
                &self.ctx,
                &self.stream,
                &self.kernels,
                &self.weights,
                &mut self.state,
                self.dflash.as_ref(),
                self.ple_store.as_ref(),
                &self.dims,
                &self.opts,
                nvfp4_scale,
                prof.as_deref_mut(),
            )?;
        }
        self.stream.sync()?;
        self.seq_pos += 1;

        let k_eff = self.dims.vocab_size.min(QWEN4_GPU_TOPK);
        let scores: Vec<f32> = self
            .state
            .topk_scores_pinned
            .as_slice()
            .chunks_exact(4)
            .take(k_eff)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        let ids: Vec<u32> = self
            .state
            .topk_ids_pinned
            .as_slice()
            .chunks_exact(4)
            .take(k_eff)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        self.scb_next_tok_cached = ids.first().copied();
        if let Some(ref mut p) = prof {
            p.steps += 1;
            p.accepted_tokens += 1;
        }
        Ok((scores, ids))
    }

    pub fn decode_step_with_logits(&mut self, token: u32) -> Result<(u32, Vec<f32>), RuntimeError> {
        let pred = self.decode_step_greedy(token)?;
        let logits = self.compute_logits_row(0)?;
        Ok((pred, logits))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_run_stats(
        &self,
        prompt_tokens: usize,
        generated_tokens: usize,
        ttft_ms: f64,
        decode_ms: f64,
        acc_rounds: usize,
        acc_tokens: usize,
        drafted_tokens: usize,
        mut prof: Option<Qwen4Profile>,
        query_vram: bool,
    ) -> Qwen4RunStats {
        let decode_gen = generated_tokens.saturating_sub(1);
        let decode_tps = if decode_ms > 0.0 && decode_gen > 0 {
            (decode_gen as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let active_bpt = self.active_bytes_per_token();
        let effective_bw_gb_s = decode_tps * (active_bpt as f64) / 1e9;
        let mean_accept_len = if acc_rounds > 0 {
            (acc_tokens as f64) / (acc_rounds as f64)
        } else {
            1.0
        };
        let true_round_ms = if acc_rounds > 0 {
            decode_ms / (acc_rounds as f64)
        } else {
            0.0
        };
        let (vram_used_bytes, vram_total_bytes) = if query_vram {
            let (free_vram, total_vram) = self
                .ctx
                .mem_free_total()
                .unwrap_or((0, self.weights.total_vram_bytes));
            (total_vram.saturating_sub(free_vram), total_vram)
        } else {
            (0, self.weights.total_vram_bytes)
        };
        if let Some(ref mut p) = prof {
            p.drafted_tokens = drafted_tokens;
            if p.steps > 0 {
                p.hypercone_surviving_pct /= p.steps as f64;
            }
        }
        Qwen4RunStats {
            prompt_tokens,
            generated_tokens,
            ttft_ms,
            decode_ms,
            decode_tps,
            active_bytes_per_token: active_bpt,
            effective_bw_gb_s,
            vram_used_bytes,
            vram_total_bytes,
            device_name: self.ctx.info.name.clone(),
            sm_count: self.ctx.info.sm_count,
            measured_d2d_gb_s: self.measured_d2d_gb_s,
            theoretical_bw_gb_s: self.ctx.info.theoretical_bw_gb_s(),
            mean_accept_len,
            decode_rounds: acc_rounds,
            true_round_ms,
            profile: prof,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream<F>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        sampling: &Qwen4SamplingParams,
        mut automaton: Option<&mut JsonSchemaAutomaton>,
        cancel: Option<&AtomicBool>,
        mut on_token: F,
    ) -> Result<(Vec<u32>, Qwen4RunStats), RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        if max_new_tokens == 0 || cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Ok((
                Vec::new(),
                self.build_run_stats(prompt_ids.len(), 0, 0.0, 0.0, 0, 0, 0, None, false),
            ));
        }

        let greedy_fast_path = sampling.temperature <= 0.0
            && sampling.repetition_penalty == 1.0
            && sampling.top_k == 0
            && (sampling.top_p >= 1.0 || !sampling.top_p.is_finite())
            && automaton.is_none();

        if greedy_fast_path {
            self.reset()?;
            let t0 = Instant::now();
            let mut next_tok = self.prefill(prompt_ids)?;
            let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut generated = Vec::with_capacity(max_new_tokens);
            let eos = self.dims.eos_token_id;
            let mut prof = self.opts.profile.then(Qwen4Profile::default);

            let mut acc_rounds = 0usize;
            let mut acc_tokens = 0usize;
            let mut drafted_tokens = 0usize;

            let mut keep_going = !cancel.is_some_and(|c| c.load(Ordering::Acquire));
            if keep_going {
                generated.push(next_tok);
                keep_going = on_token(next_tok) && !(stop_on_eos && next_tok == eos);
            }

            let t_dec = Instant::now();
            let mut cur_draft_buf: Vec<u32> = Vec::new();
            let mut has_draft = false;

            while keep_going && generated.len() < max_new_tokens {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    break;
                }
                if self.seq_pos + QWEN4_T_MAX >= self.opts.max_seq_len {
                    break;
                }
                let rem = max_new_tokens - generated.len();
                let use_spec = if rem < 2 || self.dflash.is_none() {
                    false
                } else {
                    match self.opts.spec_mode {
                        SpecMode::Off => false,
                        SpecMode::DFlash2 => true,
                        SpecMode::BayesianCascade => !matches!(
                            self.arbiter.choose_pre_draft(0, 0, true),
                            SpecArbiterPlan::PlainDecode
                        ),
                    }
                };

                if !use_spec {
                    self.gather_ple_to_pinned(&[next_tok], true)?;
                    let round_start = Instant::now();
                    if self.opts.use_graphs && !self.opts.profile {
                        if self.graphed_t1.is_none() {
                            self.stream.begin_capture()?;
                            Self::record_t1_round(
                                &self.ctx,
                                &self.stream,
                                &self.kernels,
                                &self.weights,
                                &mut self.state,
                                self.dflash.as_ref(),
                                self.ple_store.as_ref(),
                                &self.dims,
                                &self.opts,
                                None,
                            )?;
                            let exec = self.stream.end_capture_instantiate()?;
                            self.graphed_t1 = Some(CapturedRoundGraph { exec });
                        }
                        self.graphed_t1
                            .as_ref()
                            .expect("graphed_t1")
                            .exec
                            .launch(&self.stream)?;
                    } else {
                        Self::record_t1_round(
                            &self.ctx,
                            &self.stream,
                            &self.kernels,
                            &self.weights,
                            &mut self.state,
                            self.dflash.as_ref(),
                            self.ple_store.as_ref(),
                            &self.dims,
                            &self.opts,
                            prof.as_mut(),
                        )?;
                    }
                    self.stream.sync()?;
                    let round_ms = round_start.elapsed().as_secs_f64() * 1000.0;
                    if !self.opts.profile {
                        self.arbiter.update_step_cost(1, round_ms, None);
                    }
                    next_tok = u32::from_le_bytes(
                        self.state.scb_pinned.as_slice()[4..8]
                            .try_into()
                            .map_err(|_| QuantError::CodecError("scb read".into()))?,
                    );
                    self.scb_next_tok_cached = Some(next_tok);
                    self.seq_pos += 1;
                    generated.push(next_tok);
                    acc_rounds += 1;
                    acc_tokens += 1;
                    has_draft = false;
                    if let Some(ref mut p) = prof {
                        p.steps += 1;
                        p.accepted_tokens += 1;
                    }
                    if !on_token(next_tok) || (stop_on_eos && next_tok == eos) {
                        break;
                    }
                } else {
                    let block_size = self.dflash.as_ref().expect("dflash").block_size;
                    if !has_draft {
                        let pdl = self.opts.use_pdl && self.ctx.info.cc_major >= 9;
                        let df = self.dflash.as_ref().expect("dflash");
                        df.draft_block(
                            &self.stream,
                            &self.kernels,
                            &self.weights,
                            &self.state.scb_next_tok,
                            self.state.scb_pos.dev_ptr(),
                            0,
                            self.state.lin_splitk_part.dev_ptr(),
                            self.dims.hidden_size,
                            pdl,
                        )?;
                        cur_draft_buf.resize(block_size, 0);
                        df.draft_tokens.dtoh_async(&mut cur_draft_buf, &self.stream)?;
                        self.stream.sync()?;
                    }

                    self.gather_ple_to_pinned(&cur_draft_buf[..block_size], false)?;
                    let round_start = Instant::now();
                    let df = self.dflash.as_ref().expect("dflash");
                    if self.opts.use_graphs && !self.opts.profile {
                        if !self.graphed_spec.contains_key(&block_size) {
                            self.stream.begin_capture()?;
                            Self::record_spec_round(
                                &self.ctx,
                                &self.stream,
                                &self.kernels,
                                &self.weights,
                                &mut self.state,
                                df,
                                self.ple_store.as_ref(),
                                &self.dims,
                                &self.opts,
                                block_size,
                                None,
                            )?;
                            let exec = self.stream.end_capture_instantiate()?;
                            self.graphed_spec
                                .insert(block_size, CapturedRoundGraph { exec });
                        }
                        self.graphed_spec[&block_size].exec.launch(&self.stream)?;
                    } else {
                        Self::record_spec_round(
                            &self.ctx,
                            &self.stream,
                            &self.kernels,
                            &self.weights,
                            &mut self.state,
                            df,
                            self.ple_store.as_ref(),
                            &self.dims,
                            &self.opts,
                            block_size,
                            prof.as_mut(),
                        )?;
                    }
                    self.stream.sync()?;
                    let round_ms = round_start.elapsed().as_secs_f64() * 1000.0;

                    let scb_bytes = self.state.scb_pinned.as_slice();
                    let rd_u32 = |off: usize| -> u32 {
                        u32::from_le_bytes([
                            scb_bytes[off],
                            scb_bytes[off + 1],
                            scb_bytes[off + 2],
                            scb_bytes[off + 3],
                        ])
                    };
                    let acc = (rd_u32(0) as usize).clamp(1, block_size);
                    next_tok = rd_u32(4);
                    self.scb_next_tok_cached = Some(next_tok);

                    let consumed_ple: Vec<i32> =
                        cur_draft_buf[..acc].iter().map(|&v| v as i32).collect();
                    self.state.ple_history = self
                        .state
                        .ple_history
                        .advance(&consumed_ple, eos as i32);

                    let mut committed = Vec::with_capacity(acc);
                    for j in 0..acc {
                        committed.push(rd_u32(12 + j * 4));
                    }
                    cur_draft_buf.resize(block_size, 0);
                    for (j, slot) in cur_draft_buf.iter_mut().enumerate() {
                        *slot = rd_u32(76 + j * 4);
                    }

                    self.arbiter.observe_dflash_round(block_size - 1, acc - 1);
                    if !self.opts.profile {
                        self.arbiter.dflash_round_ms = 0.0;
                        self.arbiter.update_step_cost(block_size, round_ms, None);
                    }

                    self.seq_pos += acc;
                    acc_rounds += 1;
                    acc_tokens += acc;
                    drafted_tokens += block_size - 1;
                    if let Some(ref mut p) = prof {
                        p.steps += 1;
                        p.accepted_tokens += acc;
                        p.drafted_tokens += block_size - 1;
                    }

                    for tok in committed {
                        generated.push(tok);
                        if !on_token(tok)
                            || generated.len() >= max_new_tokens
                            || (stop_on_eos && tok == eos)
                        {
                            next_tok = tok;
                            keep_going = false;
                            break;
                        }
                    }
                    has_draft = true;
                }
            }

            let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            let generated_tokens = generated.len();
            return Ok((
                generated,
                self.build_run_stats(
                    prompt_ids.len(),
                    generated_tokens,
                    ttft_ms,
                    decode_ms,
                    acc_rounds,
                    acc_tokens,
                    drafted_tokens,
                    prof,
                    true,
                ),
            ));
        }

        // Graphed greedy and top-K paths preserve exact GDN recurrence and 9-frame PLE state while
        // falling back to single-row full logits only on bitmasks or tail-exceeding adjustments.
        enum MaskChoice {
            None,
            AllAllowed,
            Forced(u32),
            Bitmask,
        }

        let mut prof = self.opts.profile.then(Qwen4Profile::default);
        self.reset()?;
        let t0 = Instant::now();
        let mut greedy_pred = self.prefill(prompt_ids)?;

        let mut generated = Vec::with_capacity(max_new_tokens);
        let eos = self.dims.eos_token_id;
        let vocab = self.dims.vocab_size;
        let mut bitmask = automaton.as_ref().map(|_| TokenBitmask::new(vocab));
        let mut rng = SplitMix64(sampling.seed);
        let track_recent = sampling.has_token_penalties() || sampling.has_dry();
        let mut recent = if track_recent {
            let keep = sampling.dry_penalty_last_n.max(64);
            let tail = prompt_ids.len().saturating_sub(keep);
            prompt_ids[tail..].to_vec()
        } else {
            Vec::new()
        };

        let mut acc_rounds = 0usize;
        let mut acc_tokens = 0usize;
        let mut cur_row = (prompt_ids.len() - 1) % QWEN4_T_MAX;
        let mut step_topk: Option<(Vec<f32>, Vec<u32>)> = None;
        let mut step_logits: Option<Vec<f32>> = None;
        let mut ttft_ms = 0.0_f64;
        let mut t_dec: Option<Instant> = None;

        let is_greedy_cfg =
            !sampling.temperature.is_finite() || sampling.temperature <= 0.0 || sampling.top_k == 1;
        let use_topk_graph =
            !is_greedy_cfg && automaton.is_none() && sampling.top_k <= QWEN4_GPU_TOPK;

        for step in 0..max_new_tokens {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                break;
            }
            let mask_choice = if let Some(auto) = automaton.as_deref_mut() {
                let mask_buf = bitmask.as_mut().expect("bitmask initialized");
                match auto
                    .compute_mask_into(mask_buf)
                    .map_err(|e| RuntimeError::InvalidArgument(format!("automaton mask: {e}")))?
                {
                    MaskResult::Terminated => break,
                    MaskResult::AllAllowed => MaskChoice::AllAllowed,
                    MaskResult::ForcedTokens(ff) => match ff.first().copied() {
                        Some(tok) => MaskChoice::Forced(tok),
                        None => break,
                    },
                    MaskResult::Bitmask(_) => MaskChoice::Bitmask,
                }
            } else {
                MaskChoice::None
            };

            if step > 0 {
                if self.seq_pos + 1 >= self.opts.max_seq_len {
                    break;
                }
                let cur_tok = *generated.last().expect("step > 0 implies generated non-empty");
                cur_row = 0;
                step_topk = None;
                step_logits = None;
                if use_topk_graph && !matches!(mask_choice, MaskChoice::Forced(_)) {
                    let (scores, ids) = self.decode_step_topk_profiled(cur_tok, prof.as_mut())?;
                    greedy_pred = ids.first().copied().unwrap_or(0);
                    step_topk = Some((scores, ids));
                } else {
                    greedy_pred = self.decode_step_greedy_profiled(cur_tok, prof.as_mut())?;
                }
                acc_rounds += 1;
                acc_tokens += 1;
            }

            let chosen_opt = match mask_choice {
                MaskChoice::Forced(tok) => ((tok as usize) < vocab).then_some(tok),
                MaskChoice::Bitmask => {
                    let mask_buf = bitmask.as_ref().expect("bitmask initialized");
                    if step_logits.is_none() {
                        step_logits = Some(self.compute_logits_row(cur_row)?);
                    }
                    sample_logits(
                        step_logits.as_ref().expect("step_logits populated"),
                        Some(mask_buf),
                        None,
                        &recent,
                        sampling,
                        &mut rng,
                    )
                }
                MaskChoice::None | MaskChoice::AllAllowed => {
                    if is_greedy_cfg
                        && sampling.greedy_argmax_unaffected(greedy_pred, &recent, None)
                    {
                        Some(greedy_pred)
                    } else {
                        let mut topk_pick = None;
                        if sampling.top_k <= QWEN4_GPU_TOPK {
                            if step_topk.is_none() {
                                step_topk = Some(self.compute_topk_row(cur_row)?);
                            }
                            if let Some((ref scores, ref ids)) = step_topk
                                && let TopKAdjustedOutcome::Picked(t) =
                                    sample_topk_candidates_with_adjustments(
                                        scores,
                                        ids,
                                        vocab,
                                        &recent,
                                        sampling,
                                        None,
                                        &mut rng,
                                    )
                            {
                                topk_pick = Some(t);
                            }
                        }
                        if let Some(t) = topk_pick {
                            Some(t)
                        } else {
                            if step_logits.is_none() {
                                step_logits = Some(self.compute_logits_row(cur_row)?);
                            }
                            sample_logits(
                                step_logits.as_ref().expect("step_logits populated"),
                                None,
                                None,
                                &recent,
                                sampling,
                                &mut rng,
                            )
                        }
                    }
                }
            };

            let Some(chosen) = chosen_opt else {
                break;
            };
            if step == 0 {
                ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
                t_dec = Some(Instant::now());
            }
            if let Some(auto) = automaton.as_deref_mut() {
                let accepted = auto
                    .try_accept_token(chosen)
                    .map_err(|e| RuntimeError::InvalidArgument(format!("automaton accept: {e}")))?;
                if !accepted {
                    break;
                }
            }

            generated.push(chosen);
            if track_recent {
                recent.push(chosen);
            }
            if !on_token(chosen) || (stop_on_eos && chosen == eos) {
                break;
            }
        }

        let decode_ms = t_dec.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        let generated_tokens = generated.len();
        Ok((
            generated,
            self.build_run_stats(
                prompt_ids.len(),
                generated_tokens,
                ttft_ms,
                decode_ms,
                acc_rounds,
                acc_tokens,
                0,
                prof,
                true,
            ),
        ))
    }

    pub fn generate_greedy(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
    ) -> Result<(Vec<u32>, Qwen4RunStats), RuntimeError> {
        self.generate_stream(
            prompt_ids,
            max_new_tokens,
            stop_on_eos,
            &Qwen4SamplingParams::default(),
            None,
            None,
            |_| true,
        )
    }
}
