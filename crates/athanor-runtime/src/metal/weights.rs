use crate::backend::layer_candidates;
use crate::engine::RuntimeError;
use crate::hybrid_state::GdnLayerShape;
use crate::qwen4::DenseQuantMode;
use crate::unified::weights::{
    DecodedMatrix, effective_quant_mode, load_expert_triples, load_f32_candidates,
    load_matrix_candidates, nvfp4_layer_modes, nvfp4_lm_head_mode, try_load_f32_candidates,
    try_load_matrix_candidates,
};
use athanor_ir::model::{LayerKind, ModelConfig};
use athanor_quant::blocks::UE4M3_LUT;
use athanor_quant::{MetalBuffer, MetalContext, TensorSource, encode_ue4m3};
use half::bf16;

const E2M1_POSITIVE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

pub enum MetalLinear {
    Bf16 {
        w: MetalBuffer,
        rows: u32,
        cols: u32,
    },
    Fp8 {
        w: MetalBuffer,
        scales: MetalBuffer,
        rows: u32,
        cols: u32,
    },
    Nvfp4 {
        packed: MetalBuffer,
        scales: MetalBuffer,
        scale2: MetalBuffer,
        scale2_host: f32,
        rows: u32,
        cols: u32,
        use_hadamard: u32,
    },
}

impl MetalLinear {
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
}

pub enum MetalGatedPair {
    Bf16 {
        w: MetalBuffer,
        inter: u32,
        cols: u32,
    },
    Fp8 {
        w: MetalBuffer,
        scales: MetalBuffer,
        inter: u32,
        cols: u32,
    },
    Nvfp4 {
        packed: MetalBuffer,
        scales: MetalBuffer,
        scale2: MetalBuffer,
        inter: u32,
        cols: u32,
        use_hadamard: u32,
    },
}

impl MetalGatedPair {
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
}

pub enum MetalExperts {
    Bf16 {
        gate_up_w: MetalBuffer,
        down_w: MetalBuffer,
    },
    Fp8 {
        gate_up_w: MetalBuffer,
        gate_up_scales: MetalBuffer,
        down_w: MetalBuffer,
        down_scales: MetalBuffer,
    },
    Nvfp4 {
        gate_up_packed: MetalBuffer,
        gate_up_scales: MetalBuffer,
        gate_scale2: MetalBuffer,
        up_scale2: MetalBuffer,
        down_packed: MetalBuffer,
        down_scales: MetalBuffer,
        down_scale2: MetalBuffer,
    },
}

impl MetalExperts {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Bf16 { gate_up_w, down_w } => gate_up_w.bytes + down_w.bytes,
            Self::Fp8 {
                gate_up_w,
                gate_up_scales,
                down_w,
                down_scales,
            } => gate_up_w.bytes + gate_up_scales.bytes + down_w.bytes + down_scales.bytes,
            Self::Nvfp4 {
                gate_up_packed,
                gate_up_scales,
                gate_scale2,
                up_scale2,
                down_packed,
                down_scales,
                down_scale2,
            } => {
                gate_up_packed.bytes
                    + gate_up_scales.bytes
                    + gate_scale2.bytes
                    + up_scale2.bytes
                    + down_packed.bytes
                    + down_scales.bytes
                    + down_scale2.bytes
            }
        }
    }
}

pub struct MetalMoeWeights {
    pub num_experts: u32,
    pub top_k: u32,
    pub expert_inter: u32,
    pub norm_topk_prob: bool,
    pub router_w: MetalLinear,
    pub experts: MetalExperts,
    pub shared_gate_up: Option<MetalGatedPair>,
    pub shared_down: Option<MetalLinear>,
    pub shared_gate_w: Option<MetalBuffer>,
}

impl MetalMoeWeights {
    pub fn byte_len(&self) -> usize {
        self.router_w.byte_len()
            + self.experts.byte_len()
            + self.shared_gate_up.as_ref().map_or(0, MetalGatedPair::byte_len)
            + self.shared_down.as_ref().map_or(0, MetalLinear::byte_len)
            + self.shared_gate_w.as_ref().map_or(0, |b| b.bytes)
    }
}

pub enum MetalFfnWeights {
    Dense {
        gate_up: MetalGatedPair,
        down: MetalLinear,
    },
    Moe(MetalMoeWeights),
}

impl MetalFfnWeights {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Dense { gate_up, down } => gate_up.byte_len() + down.byte_len(),
            Self::Moe(moe) => moe.byte_len(),
        }
    }
}

pub struct MetalGdnWeights {
    pub gdn_layer_idx: usize,
    pub qk_heads: u32,
    pub v_heads: u32,
    pub head_dim: u32,
    pub conv_channels: u32,
    pub in_proj_qkv: MetalLinear,
    pub in_proj_z: MetalLinear,
    pub in_proj_a: MetalLinear,
    pub in_proj_b: MetalLinear,
    pub conv1d_w: MetalBuffer,
    pub a_log: MetalBuffer,
    pub dt_bias: MetalBuffer,
    pub norm_w: MetalBuffer,
    pub out_proj: MetalLinear,
}

impl MetalGdnWeights {
    pub fn byte_len(&self) -> usize {
        self.in_proj_qkv.byte_len()
            + self.in_proj_z.byte_len()
            + self.in_proj_a.byte_len()
            + self.in_proj_b.byte_len()
            + self.conv1d_w.bytes
            + self.a_log.bytes
            + self.dt_bias.bytes
            + self.norm_w.bytes
            + self.out_proj.byte_len()
    }
}

pub enum MetalTokenMixerWeights {
    Attention {
        kv_layer_idx: usize,
        inv_freq_dev: MetalBuffer,
        q_proj: MetalLinear,
        q_gate_proj: Option<MetalLinear>,
        k_proj: MetalLinear,
        v_proj: Option<MetalLinear>,
        o_proj: MetalLinear,
        q_bias: Option<MetalBuffer>,
        k_bias: Option<MetalBuffer>,
        v_bias: Option<MetalBuffer>,
        q_norm: Option<MetalBuffer>,
        k_norm: Option<MetalBuffer>,
    },
    Gdn(MetalGdnWeights),
}

impl MetalTokenMixerWeights {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Attention {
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
                ..
            } => {
                inv_freq_dev.bytes
                    + q_proj.byte_len()
                    + q_gate_proj.as_ref().map_or(0, MetalLinear::byte_len)
                    + k_proj.byte_len()
                    + v_proj.as_ref().map_or(0, MetalLinear::byte_len)
                    + o_proj.byte_len()
                    + q_bias.as_ref().map_or(0, |b| b.bytes)
                    + k_bias.as_ref().map_or(0, |b| b.bytes)
                    + v_bias.as_ref().map_or(0, |b| b.bytes)
                    + q_norm.as_ref().map_or(0, |b| b.bytes)
                    + k_norm.as_ref().map_or(0, |b| b.bytes)
            }
            Self::Gdn(gdn) => gdn.byte_len(),
        }
    }
}

pub struct MetalLayerWeights {
    pub attn_norm: MetalBuffer,
    pub post_attn_norm: Option<MetalBuffer>,
    pub ffn_norm: MetalBuffer,
    pub post_ffn_norm: Option<MetalBuffer>,
    pub layer_scalar: f32,
    pub mixer: MetalTokenMixerWeights,
    pub ffn: MetalFfnWeights,
}

impl MetalLayerWeights {
    pub fn byte_len(&self) -> usize {
        self.attn_norm.bytes
            + self.post_attn_norm.as_ref().map_or(0, |b| b.bytes)
            + self.ffn_norm.bytes
            + self.post_ffn_norm.as_ref().map_or(0, |b| b.bytes)
            + self.mixer.byte_len()
            + self.ffn.byte_len()
    }
}

pub struct MetalUnifiedWeights {
    pub embed_bf16: MetalBuffer,
    pub final_norm: MetalBuffer,
    pub lm_head: MetalLinear,
    pub layers: Vec<MetalLayerWeights>,
    pub total_bytes: usize,
    pub max_ffn_cols: usize,
}

#[inline]
pub(crate) fn f32_to_signed_e4m3(val: f32) -> u8 {
    if !val.is_finite() || val == 0.0 {
        return 0;
    }
    let sign = if val.is_sign_negative() { 0x80u8 } else { 0u8 };
    let mag = val.abs().min(448.0);
    if mag < 1.0 / 64.0 {
        let mant = (mag * 512.0).round() as u32;
        if mant >= 8 {
            return sign | 0x08;
        }
        return sign | (mant as u8);
    }
    let bits = mag.to_bits();
    let mut exp = ((bits >> 23) & 0xFF) as i32 - 127 + 7;
    let m23 = bits & 0x007F_FFFF;
    let rounding = 0x8_0000 + ((m23 >> 20) & 1);
    let mut mant = (m23 + rounding) >> 20;
    if mant >= 8 {
        mant = 0;
        exp += 1;
    }
    if exp >= 15 {
        exp = 15;
        if mant > 6 {
            mant = 6;
        }
    }
    sign | (((exp as u8) << 3) | (mant as u8))
}

#[inline]
fn hadamard16_host_inplace(v: &mut [f32; 16]) {
    for stride in [1usize, 2, 4, 8] {
        let mut i = 0usize;
        while i < 16 {
            for j in 0..stride {
                let a = v[i + j];
                let b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
            i += stride * 2;
        }
    }
    for x in v.iter_mut() {
        *x *= 0.25;
    }
}

#[inline]
fn quantize_e2m1_nibble(v: f32, inv_step: f32) -> (u8, f32) {
    let sign_bit = if v < 0.0 { 8u8 } else { 0u8 };
    let q = (v.abs() * inv_step).min(6.0);
    let idx = if q < 0.25 {
        0usize
    } else if q < 0.75 {
        1
    } else if q < 1.25 {
        2
    } else if q < 1.75 {
        3
    } else if q < 2.5 {
        4
    } else if q < 3.5 {
        5
    } else if q < 5.0 {
        6
    } else {
        7
    };
    let signed_val = if v < 0.0 {
        -E2M1_POSITIVE[idx]
    } else {
        E2M1_POSITIVE[idx]
    };
    (sign_bit | (idx as u8), signed_val)
}

pub fn quantize_bf16_to_fp8_host(
    bf16_data: &[u16],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<f32>) {
    let mut w_u8 = vec![0u8; rows * cols];
    let mut scales = vec![0.0f32; rows];
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows.max(1));

    if rows * cols >= 65_536 && workers > 1 {
        let chunk_rows = rows.div_ceil(workers);
        std::thread::scope(|scope| {
            for (c_idx, (w_chunk, s_chunk)) in w_u8
                .chunks_mut(chunk_rows * cols)
                .zip(scales.chunks_mut(chunk_rows))
                .enumerate()
            {
                let r_start = c_idx * chunk_rows;
                let n_rows = s_chunk.len();
                let src_chunk = &bf16_data[r_start * cols..(r_start + n_rows) * cols];
                scope.spawn(move || {
                    for r in 0..n_rows {
                        let row = &src_chunk[r * cols..(r + 1) * cols];
                        let dst = &mut w_chunk[r * cols..(r + 1) * cols];
                        let mut amax = 0.0f32;
                        for &bits in row {
                            let v = bf16::from_bits(bits).to_f32().abs();
                            if v > amax {
                                amax = v;
                            }
                        }
                        let sc = (amax / 448.0).max(1e-12);
                        let inv = 1.0 / sc;
                        s_chunk[r] = sc;
                        for (d, &bits) in dst.iter_mut().zip(row.iter()) {
                            *d = f32_to_signed_e4m3(bf16::from_bits(bits).to_f32() * inv);
                        }
                    }
                });
            }
        });
    } else {
        for r in 0..rows {
            let row = &bf16_data[r * cols..(r + 1) * cols];
            let dst = &mut w_u8[r * cols..(r + 1) * cols];
            let mut amax = 0.0f32;
            for &bits in row {
                let v = bf16::from_bits(bits).to_f32().abs();
                if v > amax {
                    amax = v;
                }
            }
            let sc = (amax / 448.0).max(1e-12);
            let inv = 1.0 / sc;
            scales[r] = sc;
            for (d, &bits) in dst.iter_mut().zip(row.iter()) {
                *d = f32_to_signed_e4m3(bf16::from_bits(bits).to_f32() * inv);
            }
        }
    }
    (w_u8, scales)
}

pub fn quantize_bf16_to_nvfp4_host(
    bf16_data: &[u16],
    rows: usize,
    cols: usize,
    use_hadamard: bool,
) -> (Vec<u8>, Vec<u8>, f32) {
    debug_assert!(cols.is_multiple_of(16));
    let blk_cols = cols / 16;
    let half_cols = cols / 2;

    let mut transformed = vec![0.0f32; rows * cols];
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows.max(1));

    let amax = if rows * cols >= 65_536 && workers > 1 {
        let chunk_rows = rows.div_ceil(workers);
        let mut chunk_maxes = vec![0.0f32; rows.div_ceil(chunk_rows)];
        std::thread::scope(|scope| {
            for (c_idx, (dst_chunk, max_slot)) in transformed
                .chunks_mut(chunk_rows * cols)
                .zip(chunk_maxes.iter_mut())
                .enumerate()
            {
                let r_start = c_idx * chunk_rows;
                let n_rows = dst_chunk.len() / cols;
                let src_chunk = &bf16_data[r_start * cols..(r_start + n_rows) * cols];
                scope.spawn(move || {
                    let mut local_amax = 0.0f32;
                    for r in 0..n_rows {
                        let src = &src_chunk[r * cols..(r + 1) * cols];
                        let dst = &mut dst_chunk[r * cols..(r + 1) * cols];
                        for b in 0..blk_cols {
                            let off = b * 16;
                            let mut blk = [0.0f32; 16];
                            for j in 0..16 {
                                blk[j] = bf16::from_bits(src[off + j]).to_f32();
                            }
                            if use_hadamard {
                                hadamard16_host_inplace(&mut blk);
                            }
                            for &v in &blk {
                                let av = v.abs();
                                if av > local_amax {
                                    local_amax = av;
                                }
                            }
                            dst[off..off + 16].copy_from_slice(&blk);
                        }
                    }
                    *max_slot = local_amax;
                });
            }
        });
        chunk_maxes.into_iter().fold(0.0f32, f32::max)
    } else {
        let mut local_amax = 0.0f32;
        for r in 0..rows {
            let src = &bf16_data[r * cols..(r + 1) * cols];
            let dst = &mut transformed[r * cols..(r + 1) * cols];
            for b in 0..blk_cols {
                let off = b * 16;
                let mut blk = [0.0f32; 16];
                for j in 0..16 {
                    blk[j] = bf16::from_bits(src[off + j]).to_f32();
                }
                if use_hadamard {
                    hadamard16_host_inplace(&mut blk);
                }
                for &v in &blk {
                    let av = v.abs();
                    if av > local_amax {
                        local_amax = av;
                    }
                }
                dst[off..off + 16].copy_from_slice(&blk);
            }
        }
        local_amax
    };

    let scale2 = (amax / (6.0 * 448.0)).max(1e-8);
    let denom = 6.0 * scale2;
    let min_bs = f32::from_bits(0x3b00_0000);

    let mut packed = vec![0u8; rows * half_cols];
    let mut scales = vec![0u8; rows * blk_cols];

    let quant_row = |row: &[f32], p_row: &mut [u8], s_row: &mut [u8]| {
        for b in 0..blk_cols {
            let blk = &row[b * 16..(b + 1) * 16];
            let mut bmax = 0.0f32;
            for &v in blk {
                let av = v.abs();
                if av > bmax {
                    bmax = av;
                }
            }
            let raw_bs = (bmax / denom).max(min_bs);
            let base = encode_ue4m3(raw_bs).clamp(0x01, 0x7e) as i32;

            let mut best_code = base as usize;
            let mut best_err = f32::MAX;
            for delta in [-1i32, 0, 1] {
                let cand = (base + delta).clamp(0x01, 0x7e) as usize;
                let step = UE4M3_LUT[cand] * scale2;
                let inv_step = 1.0 / step;
                let mut err = 0.0f32;
                for &v in blk {
                    let (_, qv) = quantize_e2m1_nibble(v, inv_step);
                    let diff = v - qv * step;
                    err += diff * diff;
                }
                if err < best_err {
                    best_err = err;
                    best_code = cand;
                }
            }

            let step = UE4M3_LUT[best_code] * scale2;
            let inv_step = 1.0 / step;
            s_row[b] = best_code as u8;
            for pair in 0..8 {
                let (lo, _) = quantize_e2m1_nibble(blk[pair * 2], inv_step);
                let (hi, _) = quantize_e2m1_nibble(blk[pair * 2 + 1], inv_step);
                p_row[b * 8 + pair] = lo | (hi << 4);
            }
        }
    };

    if rows * cols >= 65_536 && workers > 1 {
        let chunk_rows = rows.div_ceil(workers);
        std::thread::scope(|scope| {
            for (c_idx, (p_chunk, s_chunk)) in packed
                .chunks_mut(chunk_rows * half_cols)
                .zip(scales.chunks_mut(chunk_rows * blk_cols))
                .enumerate()
            {
                let r_start = c_idx * chunk_rows;
                let n_rows = s_chunk.len() / blk_cols;
                let t_chunk = &transformed[r_start * cols..(r_start + n_rows) * cols];
                scope.spawn(move || {
                    for r in 0..n_rows {
                        quant_row(
                            &t_chunk[r * cols..(r + 1) * cols],
                            &mut p_chunk[r * half_cols..(r + 1) * half_cols],
                            &mut s_chunk[r * blk_cols..(r + 1) * blk_cols],
                        );
                    }
                });
            }
        });
    } else {
        for r in 0..rows {
            quant_row(
                &transformed[r * cols..(r + 1) * cols],
                &mut packed[r * half_cols..(r + 1) * half_cols],
                &mut scales[r * blk_cols..(r + 1) * blk_cols],
            );
        }
    }

    (packed, scales, scale2)
}

pub(crate) fn upload_bf16_linear(
    ctx: &MetalContext,
    bf16_data: &[u16],
    rows: usize,
    cols: usize,
    mode: DenseQuantMode,
) -> Result<MetalLinear, RuntimeError> {
    let eff = effective_quant_mode(mode, cols);
    match eff {
        DenseQuantMode::Bf16 => Ok(MetalLinear::Bf16 {
            w: ctx.upload_pod(bf16_data)?,
            rows: rows as u32,
            cols: cols as u32,
        }),
        DenseQuantMode::Fp8 => {
            let (w_u8, scales) = quantize_bf16_to_fp8_host(bf16_data, rows, cols);
            Ok(MetalLinear::Fp8 {
                w: ctx.upload_bytes(&w_u8)?,
                scales: ctx.upload_pod(&scales)?,
                rows: rows as u32,
                cols: cols as u32,
            })
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            let use_had = eff == DenseQuantMode::Nvfp4;
            let (packed, scales, scale2_host) =
                quantize_bf16_to_nvfp4_host(bf16_data, rows, cols, use_had);
            Ok(MetalLinear::Nvfp4 {
                packed: ctx.upload_bytes(&packed)?,
                scales: ctx.upload_bytes(&scales)?,
                scale2: ctx.upload_pod(&[scale2_host])?,
                scale2_host,
                rows: rows as u32,
                cols: cols as u32,
                use_hadamard: u32::from(use_had),
            })
        }
    }
}

fn upload_metal_linear(
    ctx: &MetalContext,
    mat: DecodedMatrix,
    mode: DenseQuantMode,
) -> Result<MetalLinear, RuntimeError> {
    let rows = mat.rows();
    let cols = mat.cols();
    let eff = effective_quant_mode(mode, cols);
    if let DecodedMatrix::PreFp8 {
        w_u8, row_scales, ..
    } = &mat
        && eff == DenseQuantMode::Fp8
    {
        return Ok(MetalLinear::Fp8 {
            w: ctx.upload_bytes(w_u8)?,
            scales: ctx.upload_pod(row_scales)?,
            rows: rows as u32,
            cols: cols as u32,
        });
    }
    let bf16_vec = mat.into_bf16();
    upload_bf16_linear(ctx, &bf16_vec, rows, cols, eff)
}

pub(crate) fn upload_bf16_gated_pair(
    ctx: &MetalContext,
    gate_bf16: &[u16],
    up_bf16: &[u16],
    inter: usize,
    cols: usize,
    mode: DenseQuantMode,
) -> Result<MetalGatedPair, RuntimeError> {
    let eff = effective_quant_mode(mode, cols);
    match eff {
        DenseQuantMode::Bf16 => {
            let mut combined = Vec::with_capacity(gate_bf16.len() + up_bf16.len());
            combined.extend_from_slice(gate_bf16);
            combined.extend_from_slice(up_bf16);
            Ok(MetalGatedPair::Bf16 {
                w: ctx.upload_pod(&combined)?,
                inter: inter as u32,
                cols: cols as u32,
            })
        }
        DenseQuantMode::Fp8 => {
            let (gw, gs) = quantize_bf16_to_fp8_host(gate_bf16, inter, cols);
            let (uw, us) = quantize_bf16_to_fp8_host(up_bf16, inter, cols);
            let mut combined_w = gw;
            combined_w.extend_from_slice(&uw);
            let mut combined_s = gs;
            combined_s.extend_from_slice(&us);
            Ok(MetalGatedPair::Fp8 {
                w: ctx.upload_bytes(&combined_w)?,
                scales: ctx.upload_pod(&combined_s)?,
                inter: inter as u32,
                cols: cols as u32,
            })
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            let use_had = eff == DenseQuantMode::Nvfp4;
            let (gp, gs, gs2) = quantize_bf16_to_nvfp4_host(gate_bf16, inter, cols, use_had);
            let (up_p, up_s, us2) = quantize_bf16_to_nvfp4_host(up_bf16, inter, cols, use_had);
            let mut combined_p = gp;
            combined_p.extend_from_slice(&up_p);
            let mut combined_s = gs;
            combined_s.extend_from_slice(&up_s);
            Ok(MetalGatedPair::Nvfp4 {
                packed: ctx.upload_bytes(&combined_p)?,
                scales: ctx.upload_bytes(&combined_s)?,
                scale2: ctx.upload_pod(&[gs2, us2])?,
                inter: inter as u32,
                cols: cols as u32,
                use_hadamard: u32::from(use_had),
            })
        }
    }
}

fn upload_metal_gated_pair(
    ctx: &MetalContext,
    gate: DecodedMatrix,
    up: DecodedMatrix,
    mode: DenseQuantMode,
) -> Result<MetalGatedPair, RuntimeError> {
    let inter = gate.rows();
    let cols = gate.cols();
    if up.rows() != inter || up.cols() != cols {
        return Err(RuntimeError::InvalidArgument(format!(
            "gated pair shape mismatch: gate {}x{} vs up {}x{}",
            inter,
            cols,
            up.rows(),
            up.cols()
        )));
    }
    let eff = effective_quant_mode(mode, cols);
    match eff {
        DenseQuantMode::Bf16 => {
            let mut combined = gate.into_bf16();
            combined.extend_from_slice(&up.into_bf16());
            Ok(MetalGatedPair::Bf16 {
                w: ctx.upload_pod(&combined)?,
                inter: inter as u32,
                cols: cols as u32,
            })
        }
        DenseQuantMode::Fp8 => {
            let (gw, gs) = match gate {
                DecodedMatrix::PreFp8 {
                    w_u8, row_scales, ..
                } => (w_u8, row_scales),
                other => quantize_bf16_to_fp8_host(&other.into_bf16(), inter, cols),
            };
            let (uw, us) = match up {
                DecodedMatrix::PreFp8 {
                    w_u8, row_scales, ..
                } => (w_u8, row_scales),
                other => quantize_bf16_to_fp8_host(&other.into_bf16(), inter, cols),
            };
            let mut combined_w = gw;
            combined_w.extend_from_slice(&uw);
            let mut combined_s = gs;
            combined_s.extend_from_slice(&us);
            Ok(MetalGatedPair::Fp8 {
                w: ctx.upload_bytes(&combined_w)?,
                scales: ctx.upload_pod(&combined_s)?,
                inter: inter as u32,
                cols: cols as u32,
            })
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            let use_had = eff == DenseQuantMode::Nvfp4;
            let (gp, gs, gs2) =
                quantize_bf16_to_nvfp4_host(&gate.into_bf16(), inter, cols, use_had);
            let (up_p, up_s, us2) =
                quantize_bf16_to_nvfp4_host(&up.into_bf16(), inter, cols, use_had);
            let mut combined_p = gp;
            combined_p.extend_from_slice(&up_p);
            let mut combined_s = gs;
            combined_s.extend_from_slice(&up_s);
            Ok(MetalGatedPair::Nvfp4 {
                packed: ctx.upload_bytes(&combined_p)?,
                scales: ctx.upload_bytes(&combined_s)?,
                scale2: ctx.upload_pod(&[gs2, us2])?,
                inter: inter as u32,
                cols: cols as u32,
                use_hadamard: u32::from(use_had),
            })
        }
    }
}

pub(crate) fn upload_metal_experts(
    ctx: &MetalContext,
    triples: Vec<(Vec<u16>, Vec<u16>, Vec<u16>)>,
    hidden: usize,
    inter: usize,
    mode: DenseQuantMode,
) -> Result<MetalExperts, RuntimeError> {
    let ne = triples.len();
    let eff_gu = effective_quant_mode(mode, hidden);
    let eff_dn = effective_quant_mode(mode, inter);
    let use_fp8 = eff_gu == DenseQuantMode::Fp8 && eff_dn == DenseQuantMode::Fp8;
    let use_nvfp4 = matches!(eff_gu, DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad)
        && matches!(eff_dn, DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad);

    if !use_fp8 && !use_nvfp4 {
        let mut gu_all = Vec::with_capacity(ne * 2 * inter * hidden);
        let mut dn_all = Vec::with_capacity(ne * hidden * inter);
        for (g, u, d) in triples {
            gu_all.extend_from_slice(&g);
            gu_all.extend_from_slice(&u);
            dn_all.extend_from_slice(&d);
        }
        return Ok(MetalExperts::Bf16 {
            gate_up_w: ctx.upload_pod(&gu_all)?,
            down_w: ctx.upload_pod(&dn_all)?,
        });
    }

    if use_fp8 {
        let mut gu_w = Vec::with_capacity(ne * 2 * inter * hidden);
        let mut gu_s = Vec::with_capacity(ne * 2 * inter);
        let mut dn_w = Vec::with_capacity(ne * hidden * inter);
        let mut dn_s = Vec::with_capacity(ne * hidden);
        for (g, u, d) in triples {
            let (gw, gs) = quantize_bf16_to_fp8_host(&g, inter, hidden);
            let (uw, us) = quantize_bf16_to_fp8_host(&u, inter, hidden);
            let (dw, ds) = quantize_bf16_to_fp8_host(&d, hidden, inter);
            gu_w.extend_from_slice(&gw);
            gu_w.extend_from_slice(&uw);
            gu_s.extend_from_slice(&gs);
            gu_s.extend_from_slice(&us);
            dn_w.extend_from_slice(&dw);
            dn_s.extend_from_slice(&ds);
        }
        return Ok(MetalExperts::Fp8 {
            gate_up_w: ctx.upload_bytes(&gu_w)?,
            gate_up_scales: ctx.upload_pod(&gu_s)?,
            down_w: ctx.upload_bytes(&dn_w)?,
            down_scales: ctx.upload_pod(&dn_s)?,
        });
    }

    let mut gu_p = Vec::with_capacity(ne * 2 * inter * (hidden / 2));
    let mut gu_s = Vec::with_capacity(ne * 2 * inter * (hidden / 16));
    let mut g_s2 = Vec::with_capacity(ne);
    let mut u_s2 = Vec::with_capacity(ne);
    let mut dn_p = Vec::with_capacity(ne * hidden * (inter / 2));
    let mut dn_s = Vec::with_capacity(ne * hidden * (inter / 16));
    let mut dn_s2 = Vec::with_capacity(ne);

    for (g, u, d) in triples {
        let (gp, gs, gs2) = quantize_bf16_to_nvfp4_host(&g, inter, hidden, false);
        let (up_p, up_s, us2) = quantize_bf16_to_nvfp4_host(&u, inter, hidden, false);
        let (dp, ds, ds2) = quantize_bf16_to_nvfp4_host(&d, hidden, inter, false);
        gu_p.extend_from_slice(&gp);
        gu_p.extend_from_slice(&up_p);
        gu_s.extend_from_slice(&gs);
        gu_s.extend_from_slice(&up_s);
        g_s2.push(gs2);
        u_s2.push(us2);
        dn_p.extend_from_slice(&dp);
        dn_s.extend_from_slice(&ds);
        dn_s2.push(ds2);
    }

    Ok(MetalExperts::Nvfp4 {
        gate_up_packed: ctx.upload_bytes(&gu_p)?,
        gate_up_scales: ctx.upload_bytes(&gu_s)?,
        gate_scale2: ctx.upload_pod(&g_s2)?,
        up_scale2: ctx.upload_pod(&u_s2)?,
        down_packed: ctx.upload_bytes(&dn_p)?,
        down_scales: ctx.upload_bytes(&dn_s)?,
        down_scale2: ctx.upload_pod(&dn_s2)?,
    })
}

pub fn load_metal_unified_weights(
    source: &dyn TensorSource,
    cfg: &ModelConfig,
    ctx: &MetalContext,
    mode: DenseQuantMode,
) -> Result<MetalUnifiedWeights, RuntimeError> {
    let hidden = cfg.hidden_size as usize;
    let num_layers = cfg.layer_kinds.len();

    let (_, embed_mat) = load_matrix_candidates(
        source,
        &[
            "token_embd.weight".into(),
            "tok_embd.weight".into(),
            "model.embed_tokens.weight".into(),
            "language_model.model.embed_tokens.weight".into(),
            "model.language_model.embed_tokens.weight".into(),
        ],
    )?;
    let embed_bf16_host = embed_mat.to_bf16();
    let embed_bf16 = ctx.upload_pod(&embed_bf16_host)?;

    let final_norm_vec = load_f32_candidates(
        source,
        &[
            "output_norm.weight".into(),
            "model.norm.weight".into(),
            "language_model.model.norm.weight".into(),
            "model.language_model.norm.weight".into(),
        ],
    )?;
    let final_norm = ctx.upload_pod(&final_norm_vec)?;

    let lm_mode = nvfp4_lm_head_mode(mode, num_layers, cfg.vocab_size as usize);
    let lm_head = match try_load_matrix_candidates(
        source,
        &[
            "output.weight".into(),
            "lm_head.weight".into(),
            "language_model.lm_head.weight".into(),
        ],
    )? {
        Some((_, mat)) => upload_metal_linear(ctx, mat, lm_mode)?,
        None if cfg.tie_word_embeddings
            || (embed_mat.rows() == cfg.vocab_size as usize
                && embed_mat.cols() == cfg.hidden_size as usize) =>
        {
            upload_bf16_linear(ctx, &embed_bf16_host, embed_mat.rows(), embed_mat.cols(), lm_mode)?
        }
        None => {
            return Err(RuntimeError::MissingTensor(
                "output.weight | lm_head.weight".into(),
            ));
        }
    };

    let mut max_ffn_cols = embed_mat.cols().max(lm_head.cols() as usize);
    let mut layers = Vec::with_capacity(num_layers);
    let mut kv_layer_idx = 0usize;
    let mut gdn_layer_idx = 0usize;

    for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
        let attn_norm_v = load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_norm.weight"], &["input_layernorm.weight"]),
        )?;
        let attn_norm = ctx.upload_pod(&attn_norm_v)?;

        let (post_attn_norm, ffn_norm, post_ffn_norm) = if cfg.has_post_attn_norm {
            let post_attn_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["post_attention_norm.weight", "attn_post_norm.weight"],
                    &["post_attention_layernorm.weight"],
                ),
            )?;
            let pre_ffn_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_norm.weight", "pre_ffn_norm.weight"],
                    &["pre_feedforward_layernorm.weight"],
                ),
            )?;
            let post_ffn_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["post_ffw_norm.weight", "post_ffn_norm.weight"],
                    &["post_feedforward_layernorm.weight"],
                ),
            )?;
            (
                Some(ctx.upload_pod(&post_attn_v)?),
                ctx.upload_pod(&pre_ffn_v)?,
                Some(ctx.upload_pod(&post_ffn_v)?),
            )
        } else {
            let ffn_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_norm.weight", "post_attention_norm.weight"],
                    &["post_attention_layernorm.weight"],
                ),
            )?;
            (None, ctx.upload_pod(&ffn_v)?, None)
        };

        let layer_scalar = try_load_f32_candidates(
            source,
            &layer_candidates(
                l,
                &["layer_output_scale.weight"],
                &["layer_scalar", "layer_scalar.weight"],
            ),
        )?
        .and_then(|v| v.first().copied())
        .unwrap_or(1.0);

        let (attn_mode, ffn_mode) = nvfp4_layer_modes(mode, num_layers, l);

        let mixer = if matches!(kind, LayerKind::GatedDeltaNet { .. }) {
            let shape = GdnLayerShape::from_layer_kind(l, kind).ok_or_else(|| {
                RuntimeError::InvalidArgument(format!("layer {l} has invalid GDN layer shape"))
            })?;
            if shape.conv_width != 3 {
                return Err(RuntimeError::InvalidArgument(format!(
                    "layer {l} Metal GDN requires conv_width == 3 (conv_kernel 4), got {}",
                    shape.conv_width
                )));
            }
            if shape.state_dim == 0 || shape.state_dim > 128 {
                return Err(RuntimeError::InvalidArgument(format!(
                    "layer {l} Metal GDN state_dim {} outside 1..=128",
                    shape.state_dim
                )));
            }
            if shape.qk_heads == 0
                || shape.value_heads == 0
                || !shape.value_heads.is_multiple_of(shape.qk_heads)
            {
                return Err(RuntimeError::InvalidArgument(format!(
                    "layer {l} Metal GDN requires positive v_heads divisible by qk_heads (got {} / {})",
                    shape.value_heads, shape.qk_heads
                )));
            }

            let v_dim = shape.value_heads * shape.state_dim;
            let (qkv_mat, z_mat) = if let Some((_, qkv)) = try_load_matrix_candidates(
                source,
                &layer_candidates(
                    l,
                    &["attn_qkv.weight", "ssm_in.weight"],
                    &["linear_attn.in_proj_qkv.weight"],
                ),
            )? {
                let (_, z) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_gate.weight"], &["linear_attn.in_proj_z.weight"]),
                )?;
                (qkv, z)
            } else {
                let (_, qkvz) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &[], &["linear_attn.in_proj_qkvz.weight"]),
                )?;
                let qkv = qkvz.slice_rows(0, shape.conv_channels)?;
                let z = qkvz.slice_rows(shape.conv_channels, v_dim)?;
                (qkv, z)
            };

            let (b_mat, a_mat) = if let Some((_, ba)) = try_load_matrix_candidates(
                source,
                &layer_candidates(l, &["ssm_ba.weight"], &["linear_attn.in_proj_ba.weight"]),
            )? {
                (
                    ba.slice_rows(0, shape.value_heads)?,
                    ba.slice_rows(shape.value_heads, shape.value_heads)?,
                )
            } else {
                let (_, b) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["ssm_beta.weight"], &["linear_attn.in_proj_b.weight"]),
                )?;
                let (_, a) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["ssm_alpha.weight"], &["linear_attn.in_proj_a.weight"]),
                )?;
                (b, a)
            };

            let conv1d_w_vec = load_f32_candidates(
                source,
                &layer_candidates(l, &["ssm_conv1d.weight"], &["linear_attn.conv1d.weight"]),
            )?;
            let expected_conv = shape.conv_channels * 4;
            if conv1d_w_vec.len() != expected_conv {
                return Err(RuntimeError::InvalidPlan(format!(
                    "layer {l} ssm_conv1d.weight len {} != expected {}",
                    conv1d_w_vec.len(),
                    expected_conv
                )));
            }

            let mut a_log_vec = load_f32_candidates(
                source,
                &layer_candidates(l, &["ssm_a"], &["linear_attn.a_log"]),
            )?;
            if a_log_vec.len() != shape.value_heads {
                return Err(RuntimeError::InvalidPlan(format!(
                    "layer {l} ssm_a len {} != v_heads {}",
                    a_log_vec.len(),
                    shape.value_heads
                )));
            }
            if matches!(cfg.model_type.as_str(), "qwen35" | "qwen35moe")
                && a_log_vec.iter().all(|&v| v < 0.0)
            {
                for v in &mut a_log_vec {
                    *v = (-*v).max(1e-30).ln();
                }
            }

            let dt_bias_vec = load_f32_candidates(
                source,
                &layer_candidates(l, &["ssm_dt.bias"], &["linear_attn.dt_bias"]),
            )?;
            if dt_bias_vec.len() != shape.value_heads {
                return Err(RuntimeError::InvalidPlan(format!(
                    "layer {l} ssm_dt.bias len {} != v_heads {}",
                    dt_bias_vec.len(),
                    shape.value_heads
                )));
            }

            let norm_w_vec = load_f32_candidates(
                source,
                &layer_candidates(l, &["ssm_norm.weight"], &["linear_attn.norm.weight"]),
            )?;
            if norm_w_vec.len() != shape.state_dim {
                return Err(RuntimeError::InvalidPlan(format!(
                    "layer {l} ssm_norm.weight len {} != state_dim {}",
                    norm_w_vec.len(),
                    shape.state_dim
                )));
            }

            let (_, out_mat) = load_matrix_candidates(
                source,
                &layer_candidates(l, &["ssm_out.weight"], &["linear_attn.out_proj.weight"]),
            )?;

            let gate_mode = DenseQuantMode::Bf16;
            let in_proj_qkv = upload_metal_linear(ctx, qkv_mat, attn_mode)?;
            let in_proj_z = upload_metal_linear(ctx, z_mat, attn_mode)?;
            let in_proj_a = upload_metal_linear(ctx, a_mat, gate_mode)?;
            let in_proj_b = upload_metal_linear(ctx, b_mat, gate_mode)?;
            let out_proj = upload_metal_linear(ctx, out_mat, attn_mode)?;

            max_ffn_cols = max_ffn_cols
                .max(in_proj_qkv.cols() as usize)
                .max(out_proj.cols() as usize);

            let idx = gdn_layer_idx;
            gdn_layer_idx += 1;
            MetalTokenMixerWeights::Gdn(MetalGdnWeights {
                gdn_layer_idx: idx,
                qk_heads: shape.qk_heads as u32,
                v_heads: shape.value_heads as u32,
                head_dim: shape.state_dim as u32,
                conv_channels: shape.conv_channels as u32,
                in_proj_qkv,
                in_proj_z,
                in_proj_a,
                in_proj_b,
                conv1d_w: ctx.upload_pod(&conv1d_w_vec)?,
                a_log: ctx.upload_pod(&a_log_vec)?,
                dt_bias: ctx.upload_pod(&dt_bias_vec)?,
                norm_w: ctx.upload_pod(&norm_w_vec)?,
                out_proj,
            })
        } else {
            let spec = cfg.layer_attn_spec(l);
            let q_dim = (spec.num_heads * spec.head_dim) as usize;
            let kv_dim = (spec.num_kv_heads * spec.head_dim) as usize;

            let inv_freq = cfg.compute_rope_inv_freq(l);
            let inv_freq_dev = ctx.upload_pod(&inv_freq)?;

            let (q_mat_raw, k_mat, v_mat) = if let Some((_, qm)) = try_load_matrix_candidates(
                source,
                &layer_candidates(l, &["attn_q.weight"], &["self_attn.q_proj.weight"]),
            )? {
                let (_, km) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_k.weight"], &["self_attn.k_proj.weight"]),
                )?;
                let vm = if spec.k_eq_v {
                    try_load_matrix_candidates(
                        source,
                        &layer_candidates(l, &["attn_v.weight"], &["self_attn.v_proj.weight"]),
                    )?
                    .map(|(_, m)| m)
                } else {
                    Some(
                        load_matrix_candidates(
                            source,
                            &layer_candidates(l, &["attn_v.weight"], &["self_attn.v_proj.weight"]),
                        )?
                        .1,
                    )
                };
                (qm, km, vm)
            } else {
                let (_, fused) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["attn_qkv.weight"], &["self_attn.qkv_proj.weight"]),
                )?;
                let q_rows = if fused.rows() == q_dim * 2 + 2 * kv_dim {
                    q_dim * 2
                } else {
                    q_dim
                };
                let qm = fused.slice_rows(0, q_rows)?;
                let km = fused.slice_rows(q_rows, kv_dim)?;
                let vm = if spec.k_eq_v && fused.rows() < q_rows + 2 * kv_dim {
                    None
                } else {
                    Some(fused.slice_rows(q_rows + kv_dim, kv_dim)?)
                };
                (qm, km, vm)
            };
            let (q_mat, q_gate_mat) = if q_mat_raw.rows() == q_dim * 2 {
                let (qh, gh) = q_mat_raw.split_interleaved_head_halves(
                    spec.num_heads as usize,
                    spec.head_dim as usize,
                )?;
                (qh, Some(gh))
            } else {
                (q_mat_raw, None)
            };
            let (_, o_mat) = load_matrix_candidates(
                source,
                &layer_candidates(l, &["attn_output.weight"], &["self_attn.o_proj.weight"]),
            )?;

            let q_proj = upload_metal_linear(ctx, q_mat, attn_mode)?;
            let q_gate_proj = q_gate_mat
                .map(|gm| upload_metal_linear(ctx, gm, attn_mode))
                .transpose()?;
            let k_proj = upload_metal_linear(ctx, k_mat, attn_mode)?;
            let v_proj = v_mat
                .map(|vm| upload_metal_linear(ctx, vm, attn_mode))
                .transpose()?;
            let o_proj = upload_metal_linear(ctx, o_mat, attn_mode)?;

            max_ffn_cols = max_ffn_cols
                .max(q_proj.cols() as usize)
                .max(q_gate_proj.as_ref().map_or(0, |g| g.cols() as usize))
                .max(o_proj.cols() as usize);

            let q_bias = try_load_f32_candidates(
                source,
                &layer_candidates(l, &["attn_q.bias"], &["self_attn.q_proj.bias"]),
            )?
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;
            let k_bias = try_load_f32_candidates(
                source,
                &layer_candidates(l, &["attn_k.bias"], &["self_attn.k_proj.bias"]),
            )?
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;
            let v_bias = try_load_f32_candidates(
                source,
                &layer_candidates(l, &["attn_v.bias"], &["self_attn.v_proj.bias"]),
            )?
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;

            let q_norm = try_load_f32_candidates(
                source,
                &layer_candidates(l, &["attn_q_norm.weight"], &["self_attn.q_norm.weight"]),
            )?
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;
            let k_norm = try_load_f32_candidates(
                source,
                &layer_candidates(l, &["attn_k_norm.weight"], &["self_attn.k_norm.weight"]),
            )?
            .map(|v| ctx.upload_pod(&v))
            .transpose()?;

            let idx = kv_layer_idx;
            kv_layer_idx += 1;
            MetalTokenMixerWeights::Attention {
                kv_layer_idx: idx,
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
            }
        };

        let ffn = if let Some(moe) = &cfg.moe {
            let ne = moe.num_experts as usize;
            let moe_inter = moe.moe_intermediate_size as usize;
            let (_, router_mat) = load_matrix_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_gate_inp.weight"],
                    &[
                        "mlp.gate.weight",
                        "block_sparse_moe.gate.weight",
                        "router.proj.weight",
                        "mlp.router.proj.weight",
                    ],
                ),
            )?;
            let router_w = upload_metal_linear(ctx, router_mat, DenseQuantMode::Bf16)?;

            let triples = load_expert_triples(source, l, ne, hidden, moe_inter)?;
            let experts = upload_metal_experts(ctx, triples, hidden, moe_inter, ffn_mode)?;

            let (shared_gate_up, shared_down) = if let Some((_, sg)) = try_load_matrix_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_gate_shexp.weight"],
                    &["mlp.shared_expert.gate_proj.weight"],
                ),
            )? {
                let (_, su) = load_matrix_candidates(
                    source,
                    &layer_candidates(
                        l,
                        &["ffn_up_shexp.weight"],
                        &["mlp.shared_expert.up_proj.weight"],
                    ),
                )?;
                let (_, sd) = load_matrix_candidates(
                    source,
                    &layer_candidates(
                        l,
                        &["ffn_down_shexp.weight"],
                        &["mlp.shared_expert.down_proj.weight"],
                    ),
                )?;
                (
                    Some(upload_metal_gated_pair(ctx, sg, su, ffn_mode)?),
                    Some(upload_metal_linear(ctx, sd, ffn_mode)?),
                )
            } else {
                (None, None)
            };

            let shared_gate_w = try_load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_gate_inp_shexp.weight"],
                    &["mlp.shared_expert_gate.weight"],
                ),
            )?
            .map(|v| crate::unified::weights::f32_slice_to_bf16_bits(&v))
            .map(|bits| ctx.upload_pod(&bits))
            .transpose()?;

            max_ffn_cols = max_ffn_cols.max(hidden).max(moe_inter);

            MetalFfnWeights::Moe(MetalMoeWeights {
                num_experts: moe.num_experts,
                top_k: moe.num_experts_per_tok,
                expert_inter: moe.moe_intermediate_size,
                norm_topk_prob: moe.norm_topk_prob,
                router_w,
                experts,
                shared_gate_up,
                shared_down,
                shared_gate_w,
            })
        } else {
            let (gate_mat, up_mat) = if let Some((_, gm)) = try_load_matrix_candidates(
                source,
                &layer_candidates(l, &["ffn_gate.weight"], &["mlp.gate_proj.weight"]),
            )? {
                let (_, um) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["ffn_up.weight"], &["mlp.up_proj.weight"]),
                )?;
                (gm, um)
            } else {
                let (_, fused) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["ffn_gate_up.weight"], &["mlp.gate_up_proj.weight"]),
                )?;
                let half = fused.rows() / 2;
                (fused.slice_rows(0, half)?, fused.slice_rows(half, half)?)
            };
            let (_, dn_mat) = load_matrix_candidates(
                source,
                &layer_candidates(l, &["ffn_down.weight"], &["mlp.down_proj.weight"]),
            )?;
            let gate_up = upload_metal_gated_pair(ctx, gate_mat, up_mat, ffn_mode)?;
            let down = upload_metal_linear(ctx, dn_mat, ffn_mode)?;
            max_ffn_cols = max_ffn_cols.max(down.cols() as usize);
            MetalFfnWeights::Dense { gate_up, down }
        };

        layers.push(MetalLayerWeights {
            attn_norm,
            post_attn_norm,
            ffn_norm,
            post_ffn_norm,
            layer_scalar,
            mixer,
            ffn,
        });
    }

    let mut total_bytes = embed_bf16.bytes + final_norm.bytes + lm_head.byte_len();
    for layer in &layers {
        total_bytes += layer.byte_len();
    }

    Ok(MetalUnifiedWeights {
        embed_bf16,
        final_norm,
        lm_head,
        layers,
        total_bytes,
        max_ffn_cols,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use athanor_quant::blocks::UE4M3_LUT;

    #[inline]
    fn host_e4m3_to_f32(b: u8) -> f32 {
        let mag = b & 0x7F;
        if mag == 0x7F {
            return 0.0;
        }
        let exp = ((mag >> 3) & 0xF) as u32;
        let mant = (mag & 7) as u32;
        let abs_v = if exp == 0 {
            (mant as f32) / 512.0
        } else {
            f32::from_bits(((exp + 120) << 23) | (mant << 20))
        };
        if (b & 0x80) != 0 { -abs_v } else { abs_v }
    }

    #[test]
    fn host_fp8_and_nvfp4_quantizers_roundtrip_accurately() {
        let rows = 4usize;
        let cols = 64usize;
        let mut src_f32 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                src_f32[r * cols + c] = (((r * 17 + c * 11) % 41) as f32 - 20.0) * 0.05;
            }
        }
        let src_bf16: Vec<u16> = src_f32.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();

        let (fp8_w, fp8_s) = quantize_bf16_to_fp8_host(&src_bf16, rows, cols);
        for r in 0..rows {
            for c in 0..cols {
                let got = host_e4m3_to_f32(fp8_w[r * cols + c]) * fp8_s[r];
                let expect = bf16::from_bits(src_bf16[r * cols + c]).to_f32();
                assert!((got - expect).abs() < 0.09, "fp8 mismatch at ({r},{c}): {got} vs {expect}");
            }
        }

        for use_had in [false, true] {
            let (packed, scales, s2) = quantize_bf16_to_nvfp4_host(&src_bf16, rows, cols, use_had);
            let half_cols = cols / 2;
            let blk_cols = cols / 16;
            let mut mse = 0.0f64;
            for r in 0..rows {
                for b in 0..blk_cols {
                    let bs = UE4M3_LUT[scales[r * blk_cols + b] as usize] * s2;
                    let mut x = [0.0f32; 16];
                    for j in 0..16 {
                        x[j] = bf16::from_bits(src_bf16[r * cols + b * 16 + j]).to_f32();
                    }
                    if use_had {
                        hadamard16_host_inplace(&mut x);
                    }
                    for pair in 0..8 {
                        let byte = packed[r * half_cols + b * 8 + pair];
                        let q0 = {
                            let nib = byte & 0xF;
                            let mag = E2M1_POSITIVE[(nib & 7) as usize];
                            if (nib & 8) != 0 { -mag } else { mag }
                        } * bs;
                        let q1 = {
                            let nib = byte >> 4;
                            let mag = E2M1_POSITIVE[(nib & 7) as usize];
                            if (nib & 8) != 0 { -mag } else { mag }
                        } * bs;
                        let d0 = (x[pair * 2] - q0) as f64;
                        let d1 = (x[pair * 2 + 1] - q1) as f64;
                        mse += d0 * d0 + d1 * d1;
                    }
                }
            }
            let rms = (mse / ((rows * cols) as f64)).sqrt();
            assert!(rms < 0.08, "nvfp4 use_had={use_had} rms too high: {rms}");
        }
    }
}
