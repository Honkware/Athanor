use crate::engine::RuntimeError;
use crate::qwen4::forward::{
    launch_linear, launch_linear_kway_nvfp4, launch_linear_splitk, launch_swiglu,
};
use crate::qwen4::weights::{QuantLinear, QuantSwiGlu, Qwen4Kernels, Qwen4Weights};
use athanor_quant::ptx::LinearEpilogue;
use athanor_quant::{CudaBuffer, CudaDriverContext, CudaStream};
use std::sync::Arc;

pub const DFLASH_KV_CAP: usize = 4096;
pub const DFLASH_N_PARTS: u32 = 216;

pub struct DFlash2LayerWeights {
    pub input_layernorm: CudaBuffer,
    pub post_attention_layernorm: CudaBuffer,
    pub attn_conv_base: CudaBuffer,
    pub attn_conv_proj: QuantLinear,
    pub mlp_conv_base: CudaBuffer,
    pub mlp_conv_proj: QuantLinear,
    pub q_proj: QuantLinear,
    pub k_proj: QuantLinear,
    pub v_proj: QuantLinear,
    pub o_proj: QuantLinear,
    pub q_norm: CudaBuffer,
    pub k_norm: CudaBuffer,
    pub mlp_gate_up: QuantSwiGlu,
    pub mlp_down: QuantLinear,
}

pub struct DFlash2Module {
    pub target_layer_ids: Vec<usize>,
    pub block_size: usize,
    pub n_parts: u32,
    pub mask_token_id: u32,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub inter_size: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub window: usize,
    pub is_causal: bool,
    pub group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub rms_eps: f32,
    pub rope_inv_freq: CudaBuffer,
    pub fc: QuantLinear,
    pub hidden_norm: CudaBuffer,
    pub final_norm: CudaBuffer,
    pub hidden_projection: QuantLinear,
    pub pred_codebook: CudaBuffer,
    pub succ_codebook: CudaBuffer,
    pub layers: Vec<DFlash2LayerWeights>,
    pub kv_k: Vec<CudaBuffer>,
    pub kv_v: Vec<CudaBuffer>,
    pub mask_input_tokens: CudaBuffer,
    pub blk_h: CudaBuffer,
    pub norm_h: CudaBuffer,
    pub delta_k: CudaBuffer,
    pub prep_h: CudaBuffer,
    pub q: CudaBuffer,
    pub blk_k_raw: CudaBuffer,
    pub blk_k_rot: CudaBuffer,
    pub blk_v: CudaBuffer,
    pub attn_out: CudaBuffer,
    pub o_out: CudaBuffer,
    pub residual_tmp: CudaBuffer,
    pub mlp_mid: CudaBuffer,
    pub mlp_out: CudaBuffer,
    pub norm_final: CudaBuffer,
    pub proj_h: CudaBuffer,
    pub part_scores: CudaBuffer,
    pub part_ids: CudaBuffer,
    pub unary_scores: CudaBuffer,
    pub cand_ids: CudaBuffer,
    pub draft_tokens: CudaBuffer,
    pub slot_probs: CudaBuffer,
    pub fc_in: CudaBuffer,
    pub target_feat: CudaBuffer,
}

impl DFlash2Module {
    #[allow(clippy::too_many_arguments)]
    pub fn allocate(
        ctx: &Arc<CudaDriverContext>,
        stream: &CudaStream,
        target_layer_ids: Vec<usize>,
        block_size: usize,
        mask_token_id: u32,
        vocab_size: usize,
        hidden_size: usize,
        inter_size: usize,
        n_q: usize,
        n_kv: usize,
        head_dim: usize,
        window: usize,
        is_causal: bool,
        group_size: usize,
        selector_rank: usize,
        selector_top_k: usize,
        rms_eps: f32,
        rope_inv_freq: CudaBuffer,
        fc: QuantLinear,
        hidden_norm: CudaBuffer,
        final_norm: CudaBuffer,
        hidden_projection: QuantLinear,
        pred_codebook: CudaBuffer,
        succ_codebook: CudaBuffer,
        layers: Vec<DFlash2LayerWeights>,
    ) -> Result<Self, RuntimeError> {
        let num_layers = layers.len();
        let mut kv_k = Vec::with_capacity(num_layers);
        let mut kv_v = Vec::with_capacity(num_layers);
        let kv_bytes = DFLASH_KV_CAP * n_kv * head_dim * 2;
        for _ in 0..num_layers {
            kv_k.push(ctx.alloc(kv_bytes)?);
            kv_v.push(ctx.alloc(kv_bytes)?);
        }

        let mut init_mask = vec![mask_token_id; block_size];
        init_mask[0] = 0;
        let mask_input_tokens = ctx.alloc(block_size * 4)?;
        mask_input_tokens.htod_async(&init_mask, stream)?;
        stream.sync()?;

        let max_ingest = 16usize.max(block_size);
        let conv_proj_rows = 2 * 2 * (hidden_size / group_size);
        let n_slots = block_size - 1;
        let n_parts_mult = if n_slots <= 4 { 4 } else { 2 };
        let n_parts = ((ctx.info.sm_count.max(1) as u32) * n_parts_mult).clamp(64, 768);

        Ok(Self {
            target_layer_ids,
            block_size,
            n_parts,
            mask_token_id,
            vocab_size,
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
            rope_inv_freq,
            fc,
            hidden_norm,
            final_norm,
            hidden_projection,
            pred_codebook,
            succ_codebook,
            layers,
            kv_k,
            kv_v,
            mask_input_tokens,
            blk_h: ctx.alloc(block_size * hidden_size * 2)?,
            norm_h: ctx.alloc(block_size * hidden_size * 2)?,
            delta_k: ctx.alloc(block_size * conv_proj_rows * 2)?,
            prep_h: ctx.alloc(block_size * hidden_size * 2)?,
            q: ctx.alloc(block_size * n_q * head_dim * 2)?,
            blk_k_raw: ctx.alloc(max_ingest * n_kv * head_dim * 2)?,
            blk_k_rot: ctx.alloc(block_size * n_kv * head_dim * 2)?,
            blk_v: ctx.alloc(max_ingest * n_kv * head_dim * 2)?,
            attn_out: ctx.alloc(block_size * n_q * head_dim * 2)?,
            o_out: ctx.alloc(block_size * hidden_size * 2)?,
            residual_tmp: ctx.alloc(block_size * hidden_size * 2)?,
            mlp_mid: ctx.alloc(block_size * inter_size * 2)?,
            mlp_out: ctx.alloc(block_size * hidden_size * 2)?,
            norm_final: ctx.alloc(block_size * hidden_size * 2)?,
            proj_h: ctx.alloc(n_slots * selector_rank * 2)?,
            part_scores: ctx.alloc(n_slots * (n_parts as usize) * 16 * 4)?,
            part_ids: ctx.alloc(n_slots * (n_parts as usize) * 16 * 4)?,
            unary_scores: ctx.alloc(n_slots * selector_top_k * 4)?,
            cand_ids: ctx.alloc(n_slots * selector_top_k * 4)?,
            draft_tokens: ctx.alloc(block_size * 4)?,
            slot_probs: ctx.alloc(n_slots * 4)?,
            fc_in: ctx.alloc(max_ingest * hidden_size * 2)?,
            target_feat: ctx.alloc(max_ingest * hidden_size * 2)?,
        })
    }

    pub fn reset(&self, stream: &CudaStream) -> Result<(), RuntimeError> {
        let mut init_mask = vec![self.mask_token_id; self.block_size];
        init_mask[0] = 0;
        self.mask_input_tokens.htod_async(&init_mask, stream)?;
        stream.sync()?;
        self.draft_tokens
            .memset_zero_async(self.block_size * 4, stream)?;
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        let mut total = self.rope_inv_freq.bytes
            + self.fc.byte_len()
            + self.hidden_norm.bytes
            + self.final_norm.bytes
            + self.hidden_projection.byte_len()
            + self.pred_codebook.bytes
            + self.succ_codebook.bytes
            + self.mask_input_tokens.bytes
            + self.blk_h.bytes
            + self.norm_h.bytes
            + self.delta_k.bytes
            + self.prep_h.bytes
            + self.q.bytes
            + self.blk_k_raw.bytes
            + self.blk_k_rot.bytes
            + self.blk_v.bytes
            + self.attn_out.bytes
            + self.o_out.bytes
            + self.residual_tmp.bytes
            + self.mlp_mid.bytes
            + self.mlp_out.bytes
            + self.norm_final.bytes
            + self.proj_h.bytes
            + self.part_scores.bytes
            + self.part_ids.bytes
            + self.unary_scores.bytes
            + self.cand_ids.bytes
            + self.draft_tokens.bytes
            + self.slot_probs.bytes
            + self.fc_in.bytes
            + self.target_feat.bytes;
        for (k, v) in self.kv_k.iter().zip(&self.kv_v) {
            total += k.bytes + v.bytes;
        }
        for l in &self.layers {
            total += l.input_layernorm.bytes
                + l.post_attention_layernorm.bytes
                + l.attn_conv_base.bytes
                + l.attn_conv_proj.byte_len()
                + l.mlp_conv_base.bytes
                + l.mlp_conv_proj.byte_len()
                + l.q_proj.byte_len()
                + l.k_proj.byte_len()
                + l.v_proj.byte_len()
                + l.o_proj.byte_len()
                + l.q_norm.bytes
                + l.k_norm.bytes
                + l.mlp_gate_up.byte_len()
                + l.mlp_down.byte_len();
        }
        total
    }

    fn launch_rmsnorm(
        &self,
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        x: u64,
        w: u64,
        out: u64,
        t_count: usize,
        pdl: bool,
    ) -> Result<(), RuntimeError> {
        let mut x_p = x;
        let mut w_p = w;
        let mut out_p = out;
        let mut t_u = t_count as u32;
        let mut h_u = self.hidden_size as u32;
        let mut eps_b = self.rms_eps.to_bits();
        let mut params = [
            std::ptr::addr_of_mut!(x_p).cast(),
            std::ptr::addr_of_mut!(w_p).cast(),
            std::ptr::addr_of_mut!(out_p).cast(),
            std::ptr::addr_of_mut!(t_u).cast(),
            std::ptr::addr_of_mut!(h_u).cast(),
            std::ptr::addr_of_mut!(eps_b).cast(),
        ];
        // SAFETY: dflash_rmsnorm reads x[t_u, h_u] and w[h_u], writes out[t_u, h_u].
        unsafe {
            kernels
                .dflash_rmsnorm
                .launch((t_u, 1, 1), (256, 1, 1), 0, stream, pdl, &mut params)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dyn_conv(
        &self,
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        x: u64,
        delta: u64,
        base: u64,
        out: u64,
        side: u32,
        add_to_out: u32,
        pdl: bool,
    ) -> Result<(), RuntimeError> {
        let mut x_p = x;
        let mut d_p = delta;
        let mut b_p = base;
        let mut o_p = out;
        let mut blk_u = self.block_size as u32;
        let mut h_u = self.hidden_size as u32;
        let mut grp_u = self.group_size as u32;
        let mut side_u = side;
        let mut add_u = add_to_out;
        let gx = h_u.div_ceil(256);
        let mut params = [
            std::ptr::addr_of_mut!(x_p).cast(),
            std::ptr::addr_of_mut!(d_p).cast(),
            std::ptr::addr_of_mut!(b_p).cast(),
            std::ptr::addr_of_mut!(o_p).cast(),
            std::ptr::addr_of_mut!(blk_u).cast(),
            std::ptr::addr_of_mut!(h_u).cast(),
            std::ptr::addr_of_mut!(grp_u).cast(),
            std::ptr::addr_of_mut!(side_u).cast(),
            std::ptr::addr_of_mut!(add_u).cast(),
        ];
        // SAFETY: dflash_grouped_dyn_conv bounds match blk_u x h_u and delta_k[blk_u, 2, 2, h/g].
        unsafe {
            kernels.dflash_grouped_dyn_conv.launch(
                (gx, blk_u, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut params,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ingest_context_taps(
        &self,
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        tap_buf: u64,
        t_count: usize,
        scb_pos_ptr: u64,
        start_pos: u32,
        pdl: bool,
    ) -> Result<(), RuntimeError> {
        if t_count == 0 {
            return Ok(());
        }
        launch_linear(
            stream,
            kernels,
            &self.fc,
            tap_buf,
            self.fc_in.dev_ptr(),
            0,
            0,
            t_count,
            LinearEpilogue::StoreBf16,
            pdl,
        )?;
        self.launch_rmsnorm(
            stream,
            kernels,
            self.fc_in.dev_ptr(),
            self.hidden_norm.dev_ptr(),
            self.target_feat.dev_ptr(),
            t_count,
            pdl,
        )?;

        let mut kv_cap_u = DFLASH_KV_CAP as u32;
        let mut n_kv_u = self.n_kv as u32;
        let mut t_u = t_count as u32;
        let mut start_u = start_pos;
        let mut w_t_only = 0u32;
        let mut eps_b = self.rms_eps.to_bits();
        let mut scb_p = scb_pos_ptr;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            if !launch_linear_kway_nvfp4(
                stream,
                kernels,
                &[
                    (&layer.k_proj, self.blk_k_raw.dev_ptr()),
                    (&layer.v_proj, self.blk_v.dev_ptr()),
                ],
                self.target_feat.dev_ptr(),
                t_count,
                pdl,
            )? {
                launch_linear(
                    stream,
                    kernels,
                    &layer.k_proj,
                    self.target_feat.dev_ptr(),
                    self.blk_k_raw.dev_ptr(),
                    0,
                    0,
                    t_count,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
                launch_linear(
                    stream,
                    kernels,
                    &layer.v_proj,
                    self.target_feat.dev_ptr(),
                    self.blk_v.dev_ptr(),
                    0,
                    0,
                    t_count,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
            }
            let mut k_in_p = self.blk_k_raw.dev_ptr();
            let mut v_in_p = self.blk_v.dev_ptr();
            let mut kn_p = layer.k_norm.dev_ptr();
            let mut rope_p = self.rope_inv_freq.dev_ptr();
            let mut kv_k_p = self.kv_k[l_idx].dev_ptr();
            let mut kv_v_p = self.kv_v[l_idx].dev_ptr();
            let mut params = [
                std::ptr::addr_of_mut!(k_in_p).cast(),
                std::ptr::addr_of_mut!(v_in_p).cast(),
                std::ptr::addr_of_mut!(kn_p).cast(),
                std::ptr::addr_of_mut!(rope_p).cast(),
                std::ptr::addr_of_mut!(kv_k_p).cast(),
                std::ptr::addr_of_mut!(kv_v_p).cast(),
                std::ptr::addr_of_mut!(scb_p).cast(),
                std::ptr::addr_of_mut!(t_u).cast(),
                std::ptr::addr_of_mut!(start_u).cast(),
                std::ptr::addr_of_mut!(n_kv_u).cast(),
                std::ptr::addr_of_mut!(kv_cap_u).cast(),
                std::ptr::addr_of_mut!(w_t_only).cast(),
                std::ptr::addr_of_mut!(eps_b).cast(),
            ];
            // SAFETY: PTX parameters and ring capacity DFLASH_KV_CAP match kernel signature.
            unsafe {
                kernels.dflash_kv_norm_rope_append.launch(
                    (n_kv_u, t_u, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut params,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_block(
        &self,
        stream: &CudaStream,
        kernels: &Qwen4Kernels,
        weights: &Qwen4Weights,
        anchor_buf: &CudaBuffer,
        scb_pos_ptr: u64,
        ctx_len_override: u32,
        splitk_part: u64,
        max_splitk_rows: usize,
        pdl: bool,
    ) -> Result<(), RuntimeError> {
        stream.dtod_copy_async(&self.mask_input_tokens, anchor_buf, 4)?;

        let mut tok_p = self.mask_input_tokens.dev_ptr();
        let mut emb_p = weights.embed_tokens.dev_ptr();
        let mut out_x_p = self.blk_h.dev_ptr();
        let mut blk_u = self.block_size as u32;
        let mut h_u = self.hidden_size as u32;
        let mut s1_u = 1u32;
        let mut emb_params = [
            std::ptr::addr_of_mut!(tok_p).cast(),
            std::ptr::addr_of_mut!(emb_p).cast(),
            std::ptr::addr_of_mut!(out_x_p).cast(),
            std::ptr::addr_of_mut!(blk_u).cast(),
            std::ptr::addr_of_mut!(h_u).cast(),
            std::ptr::addr_of_mut!(s1_u).cast(),
        ];
        // SAFETY: embed_gather_4stream with s_streams=1 embeds [block_size, hidden_size] cleanly.
        unsafe {
            kernels.embed_gather_4stream.launch(
                (blk_u, 1, 1),
                (256, 1, 1),
                0,
                stream,
                false,
                &mut emb_params,
            )?;
        }

        let mut scb_p = scb_pos_ptr;
        let mut ctx_u = ctx_len_override;
        let mut n_q_u = self.n_q as u32;
        let mut n_kv_u = self.n_kv as u32;
        let mut win_u = self.window as u32;
        let mut kv_cap_zero = 0u32;
        let mut kv_cap_ring = DFLASH_KV_CAP as u32;
        let mut w_t_only = 1u32;
        let mut eps_b = self.rms_eps.to_bits();
        let mut attn_sc = 1.0f32 / (self.head_dim as f32).sqrt();
        let mut is_causal_u = u32::from(self.is_causal);

        for (l_idx, layer) in self.layers.iter().enumerate() {
            self.launch_rmsnorm(
                stream,
                kernels,
                self.blk_h.dev_ptr(),
                layer.input_layernorm.dev_ptr(),
                self.norm_h.dev_ptr(),
                self.block_size,
                pdl,
            )?;
            launch_linear(
                stream,
                kernels,
                &layer.attn_conv_proj,
                self.norm_h.dev_ptr(),
                self.delta_k.dev_ptr(),
                0,
                0,
                self.block_size,
                LinearEpilogue::StoreBf16,
                pdl,
            )?;
            self.launch_dyn_conv(
                stream,
                kernels,
                self.norm_h.dev_ptr(),
                self.delta_k.dev_ptr(),
                layer.attn_conv_base.dev_ptr(),
                self.prep_h.dev_ptr(),
                0,
                0,
                pdl,
            )?;
            if !launch_linear_kway_nvfp4(
                stream,
                kernels,
                &[
                    (&layer.q_proj, self.q.dev_ptr()),
                    (&layer.k_proj, self.blk_k_raw.dev_ptr()),
                    (&layer.v_proj, self.blk_v.dev_ptr()),
                ],
                self.prep_h.dev_ptr(),
                self.block_size,
                pdl,
            )? {
                launch_linear(
                    stream,
                    kernels,
                    &layer.q_proj,
                    self.prep_h.dev_ptr(),
                    self.q.dev_ptr(),
                    0,
                    0,
                    self.block_size,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
                launch_linear(
                    stream,
                    kernels,
                    &layer.k_proj,
                    self.prep_h.dev_ptr(),
                    self.blk_k_raw.dev_ptr(),
                    0,
                    0,
                    self.block_size,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
                launch_linear(
                    stream,
                    kernels,
                    &layer.v_proj,
                    self.prep_h.dev_ptr(),
                    self.blk_v.dev_ptr(),
                    0,
                    0,
                    self.block_size,
                    LinearEpilogue::StoreBf16,
                    pdl,
                )?;
            }

            let mut k_in_p = self.blk_k_raw.dev_ptr();
            let mut v_in_p = self.blk_v.dev_ptr();
            let mut kn_p = layer.k_norm.dev_ptr();
            let mut rope_p = self.rope_inv_freq.dev_ptr();
            let mut blk_k_rot_p = self.blk_k_rot.dev_ptr();
            let mut kv_params = [
                std::ptr::addr_of_mut!(k_in_p).cast(),
                std::ptr::addr_of_mut!(v_in_p).cast(),
                std::ptr::addr_of_mut!(kn_p).cast(),
                std::ptr::addr_of_mut!(rope_p).cast(),
                std::ptr::addr_of_mut!(blk_k_rot_p).cast(),
                std::ptr::addr_of_mut!(v_in_p).cast(),
                std::ptr::addr_of_mut!(scb_p).cast(),
                std::ptr::addr_of_mut!(blk_u).cast(),
                std::ptr::addr_of_mut!(ctx_u).cast(),
                std::ptr::addr_of_mut!(n_kv_u).cast(),
                std::ptr::addr_of_mut!(kv_cap_zero).cast(),
                std::ptr::addr_of_mut!(w_t_only).cast(),
                std::ptr::addr_of_mut!(eps_b).cast(),
            ];
            // SAFETY: write_at_t_only=1 stores RoPE'd block keys into blk_k_rot[0..block_size].
            unsafe {
                kernels.dflash_kv_norm_rope_append.launch(
                    (n_kv_u, blk_u, 1),
                    (128, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut kv_params,
                )?;
            }

            let mut q_p = self.q.dev_ptr();
            let mut kv_k_p = self.kv_k[l_idx].dev_ptr();
            let mut kv_v_p = self.kv_v[l_idx].dev_ptr();
            let mut qn_p = layer.q_norm.dev_ptr();
            let mut attn_o_p = self.attn_out.dev_ptr();
            let mut attn_params = [
                std::ptr::addr_of_mut!(q_p).cast(),
                std::ptr::addr_of_mut!(kv_k_p).cast(),
                std::ptr::addr_of_mut!(kv_v_p).cast(),
                std::ptr::addr_of_mut!(blk_k_rot_p).cast(),
                std::ptr::addr_of_mut!(v_in_p).cast(),
                std::ptr::addr_of_mut!(qn_p).cast(),
                std::ptr::addr_of_mut!(rope_p).cast(),
                std::ptr::addr_of_mut!(attn_o_p).cast(),
                std::ptr::addr_of_mut!(scb_p).cast(),
                std::ptr::addr_of_mut!(blk_u).cast(),
                std::ptr::addr_of_mut!(ctx_u).cast(),
                std::ptr::addr_of_mut!(kv_cap_ring).cast(),
                std::ptr::addr_of_mut!(n_q_u).cast(),
                std::ptr::addr_of_mut!(n_kv_u).cast(),
                std::ptr::addr_of_mut!(win_u).cast(),
                std::ptr::addr_of_mut!(is_causal_u).cast(),
                std::ptr::addr_of_mut!(eps_b).cast(),
                std::ptr::addr_of_mut!(attn_sc).cast(),
            ];
            // SAFETY: dflash_rope_swa_attn uses 8 warps across context window + current block with 4160 B static SMEM.
            unsafe {
                kernels.dflash_rope_swa_attn.launch(
                    (n_q_u, blk_u, 1),
                    (256, 1, 1),
                    0,
                    stream,
                    pdl,
                    &mut attn_params,
                )?;
            }

            launch_linear_splitk(
                stream,
                kernels,
                &layer.o_proj,
                self.attn_out.dev_ptr(),
                self.o_out.dev_ptr(),
                0,
                0,
                self.block_size,
                LinearEpilogue::StoreBf16,
                splitk_part,
                max_splitk_rows,
                16,
                pdl,
            )?;
            self.launch_dyn_conv(
                stream,
                kernels,
                self.o_out.dev_ptr(),
                self.delta_k.dev_ptr(),
                layer.attn_conv_base.dev_ptr(),
                self.blk_h.dev_ptr(),
                1,
                1,
                pdl,
            )?;

            self.launch_rmsnorm(
                stream,
                kernels,
                self.blk_h.dev_ptr(),
                layer.post_attention_layernorm.dev_ptr(),
                self.norm_h.dev_ptr(),
                self.block_size,
                pdl,
            )?;
            launch_linear_splitk(
                stream,
                kernels,
                &layer.mlp_conv_proj,
                self.norm_h.dev_ptr(),
                self.delta_k.dev_ptr(),
                0,
                0,
                self.block_size,
                LinearEpilogue::StoreBf16,
                splitk_part,
                max_splitk_rows,
                16,
                pdl,
            )?;
            self.launch_dyn_conv(
                stream,
                kernels,
                self.norm_h.dev_ptr(),
                self.delta_k.dev_ptr(),
                layer.mlp_conv_base.dev_ptr(),
                self.prep_h.dev_ptr(),
                0,
                0,
                pdl,
            )?;
            launch_swiglu(
                stream,
                kernels,
                &layer.mlp_gate_up,
                self.prep_h.dev_ptr(),
                self.mlp_mid.dev_ptr(),
                self.block_size,
                pdl,
            )?;
            launch_linear_splitk(
                stream,
                kernels,
                &layer.mlp_down,
                self.mlp_mid.dev_ptr(),
                self.mlp_out.dev_ptr(),
                0,
                0,
                self.block_size,
                LinearEpilogue::StoreBf16,
                splitk_part,
                max_splitk_rows,
                16,
                pdl,
            )?;
            self.launch_dyn_conv(
                stream,
                kernels,
                self.mlp_out.dev_ptr(),
                self.delta_k.dev_ptr(),
                layer.mlp_conv_base.dev_ptr(),
                self.blk_h.dev_ptr(),
                1,
                1,
                pdl,
            )?;
        }

        self.launch_rmsnorm(
            stream,
            kernels,
            self.blk_h.dev_ptr(),
            self.final_norm.dev_ptr(),
            self.norm_final.dev_ptr(),
            self.block_size,
            pdl,
        )?;

        let mut slots_p = self.norm_final.slice_ptr(self.hidden_size * 2);
        let mut ps_p = self.part_scores.dev_ptr();
        let mut pi_p = self.part_ids.dev_ptr();
        let mut n_slots_u = (self.block_size - 1) as u32;
        let mut vocab_u = self.vocab_size as u32;
        let mut n_parts_u = self.n_parts;
        let gy_stage1 = n_slots_u.div_ceil(8);
        let stage1_smem = (4096 + 8 * (self.hidden_size + 8) * 2) as u32;
        let stage1_smem_nvfp4 =
            (8192 + (n_slots_u.min(8) as usize) * (self.hidden_size + 8) * 2) as u32;
        match weights.lm_head_nvfp4_shadow.as_ref().unwrap_or(&weights.lm_head) {
            QuantLinear::Bf16 { w, .. } => {
                let mut lmw_p = w.dev_ptr();
                let mut s1_params = [
                    std::ptr::addr_of_mut!(slots_p).cast(),
                    std::ptr::addr_of_mut!(lmw_p).cast(),
                    std::ptr::addr_of_mut!(ps_p).cast(),
                    std::ptr::addr_of_mut!(pi_p).cast(),
                    std::ptr::addr_of_mut!(n_slots_u).cast(),
                    std::ptr::addr_of_mut!(vocab_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(n_parts_u).cast(),
                ];
                // SAFETY: stage1 BF16 reads lm_head[vocab, hidden] once across n_slots <= 8.
                unsafe {
                    kernels.dflash_top16_stage1_bf16.launch(
                        (n_parts_u, gy_stage1, 1),
                        (128, 1, 1),
                        stage1_smem,
                        stream,
                        false,
                        &mut s1_params,
                    )?;
                }
            }
            QuantLinear::Nvfp4 {
                packed,
                scales,
                scale2,
                ..
            } => {
                let mut lmp_p = packed.dev_ptr();
                let mut lms_p = scales.dev_ptr();
                let mut lm2_p = scale2.dev_ptr();
                let mut s1_params = [
                    std::ptr::addr_of_mut!(slots_p).cast(),
                    std::ptr::addr_of_mut!(lmp_p).cast(),
                    std::ptr::addr_of_mut!(lms_p).cast(),
                    std::ptr::addr_of_mut!(lm2_p).cast(),
                    std::ptr::addr_of_mut!(ps_p).cast(),
                    std::ptr::addr_of_mut!(pi_p).cast(),
                    std::ptr::addr_of_mut!(n_slots_u).cast(),
                    std::ptr::addr_of_mut!(vocab_u).cast(),
                    std::ptr::addr_of_mut!(h_u).cast(),
                    std::ptr::addr_of_mut!(n_parts_u).cast(),
                ];
                // SAFETY: stage1 NVFP4 uses 8 warps across 8192 + 8*(h+8)*2 B SMEM for n_slots <= 8.
                unsafe {
                    kernels.dflash_top16_stage1_nvfp4.launch(
                        (n_parts_u, gy_stage1, 1),
                        (256, 1, 1),
                        stage1_smem_nvfp4,
                        stream,
                        pdl,
                        &mut s1_params,
                    )?;
                }
            }
            QuantLinear::Fp8 { .. } => {
                return Err(RuntimeError::InvalidArgument(
                    "dflash_top16_stage1 requires bf16 or nvfp4 lm_head".into(),
                ));
            }
        }

        let mut us_p = self.unary_scores.dev_ptr();
        let mut ci_p = self.cand_ids.dev_ptr();
        let mut k_top_u = self.selector_top_k as u32;
        let mut red_params = [
            std::ptr::addr_of_mut!(ps_p).cast(),
            std::ptr::addr_of_mut!(pi_p).cast(),
            std::ptr::addr_of_mut!(us_p).cast(),
            std::ptr::addr_of_mut!(ci_p).cast(),
            std::ptr::addr_of_mut!(n_slots_u).cast(),
            std::ptr::addr_of_mut!(n_parts_u).cast(),
            std::ptr::addr_of_mut!(k_top_u).cast(),
        ];
        // SAFETY: part_scores and part_ids contain n_slots * n_parts * 16 elements.
        unsafe {
            kernels.dflash_top16_reduce.launch(
                (n_slots_u, 1, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut red_params,
            )?;
        }

        launch_linear(
            stream,
            kernels,
            &self.hidden_projection,
            slots_p,
            self.proj_h.dev_ptr(),
            0,
            0,
            n_slots_u as usize,
            LinearEpilogue::StoreBf16,
            pdl,
        )?;

        let mut ph_p = self.proj_h.dev_ptr();
        let mut pr_p = self.pred_codebook.dev_ptr();
        let mut su_p = self.succ_codebook.dev_ptr();
        let mut anc_p = anchor_buf.dev_ptr();
        let mut dt_p = self.draft_tokens.dev_ptr();
        let mut sp_p = self.slot_probs.dev_ptr();
        let mut rank_u = self.selector_rank as u32;
        let mut sel_params = [
            std::ptr::addr_of_mut!(us_p).cast(),
            std::ptr::addr_of_mut!(ci_p).cast(),
            std::ptr::addr_of_mut!(ph_p).cast(),
            std::ptr::addr_of_mut!(pr_p).cast(),
            std::ptr::addr_of_mut!(su_p).cast(),
            std::ptr::addr_of_mut!(anc_p).cast(),
            std::ptr::addr_of_mut!(dt_p).cast(),
            std::ptr::addr_of_mut!(sp_p).cast(),
            std::ptr::addr_of_mut!(n_slots_u).cast(),
            std::ptr::addr_of_mut!(k_top_u).cast(),
            std::ptr::addr_of_mut!(rank_u).cast(),
        ];
        // SAFETY: CandidateSelector runs 1 CTA over [n_slots, k_top] writing draft_tokens[0..block_size].
        unsafe {
            kernels.dflash_candidate_selector.launch(
                (1, 1, 1),
                (256, 1, 1),
                0,
                stream,
                pdl,
                &mut sel_params,
            )?;
        }
        Ok(())
    }
}
