use crate::backend::{WeightMatrix, layer_candidates};
use crate::engine::RuntimeError;
use crate::qwen4::weights::{quantize_bf16_matrix_fns, upload_slice};
use crate::qwen4::{DenseQuantMode, GpuQuantScratch, QuantLinear};
use crate::unified::UnifiedKernels;
use athanor_ir::model::{DType, LayerAttentionSpec, LayerKind, ModelConfig};
use athanor_quant::blocks::UE4M3_LUT;
use athanor_quant::{
    CudaBuffer, CudaDriverContext, CudaStream, QuantError, TensorMeta, TensorSource,
};
use half::{bf16, f16};

pub enum UnifiedGatedPair {
    Bf16 {
        w: CudaBuffer,
        inter: u32,
        cols: u32,
    },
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

impl UnifiedGatedPair {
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

pub enum UnifiedExperts {
    Bf16 {
        gate_up_w: CudaBuffer,
        down_w: CudaBuffer,
    },
    Fp8 {
        gate_up_w: CudaBuffer,
        gate_up_scales: CudaBuffer,
        down_w: CudaBuffer,
        down_scales: CudaBuffer,
    },
    Nvfp4 {
        gate_up_packed: CudaBuffer,
        gate_up_scales: CudaBuffer,
        gate_scale2: CudaBuffer,
        up_scale2: CudaBuffer,
        down_packed: CudaBuffer,
        down_scales: CudaBuffer,
        down_scale2: CudaBuffer,
    },
}

impl UnifiedExperts {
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

pub struct UnifiedMoeWeights {
    pub router_w: QuantLinear,
    pub experts: UnifiedExperts,
    pub shared_gate_up: Option<UnifiedGatedPair>,
    pub shared_down: Option<QuantLinear>,
    pub shared_gate_w: Option<CudaBuffer>,
    pub num_experts: u32,
    pub top_k: u32,
    pub expert_inter: u32,
    pub shared_inter: u32,
    pub norm_topk_prob: bool,
}

impl UnifiedMoeWeights {
    pub fn byte_len(&self) -> usize {
        self.router_w.byte_len()
            + self.experts.byte_len()
            + self
                .shared_gate_up
                .as_ref()
                .map_or(0, UnifiedGatedPair::byte_len)
            + self.shared_down.as_ref().map_or(0, QuantLinear::byte_len)
            + self.shared_gate_w.as_ref().map_or(0, |b| b.bytes)
    }
}

#[allow(clippy::large_enum_variant)]
pub enum UnifiedFfnWeights {
    Dense {
        gate_up: UnifiedGatedPair,
        down: QuantLinear,
        inter: u32,
    },
    Moe(Box<UnifiedMoeWeights>),
}

impl UnifiedFfnWeights {
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Dense { gate_up, down, .. } => gate_up.byte_len() + down.byte_len(),
            Self::Moe(moe) => moe.byte_len(),
        }
    }
}

pub struct UnifiedLayerWeights {
    pub kv_layer_idx: usize,
    pub attn_spec: LayerAttentionSpec,
    pub inv_freq_dev: CudaBuffer,
    pub attn_norm: CudaBuffer,
    pub q_proj: QuantLinear,
    pub k_proj: QuantLinear,
    pub v_proj: Option<QuantLinear>,
    pub o_proj: QuantLinear,
    pub q_bias: Option<CudaBuffer>,
    pub k_bias: Option<CudaBuffer>,
    pub v_bias: Option<CudaBuffer>,
    pub q_norm: Option<CudaBuffer>,
    pub k_norm: Option<CudaBuffer>,
    pub post_attn_norm: Option<CudaBuffer>,
    pub ffn_norm: CudaBuffer,
    pub ffn: UnifiedFfnWeights,
    pub post_ffn_norm: Option<CudaBuffer>,
    pub layer_scalar: f32,
}

impl UnifiedLayerWeights {
    pub fn byte_len(&self) -> usize {
        self.inv_freq_dev.bytes
            + self.attn_norm.bytes
            + self.q_proj.byte_len()
            + self.k_proj.byte_len()
            + self.v_proj.as_ref().map_or(0, QuantLinear::byte_len)
            + self.o_proj.byte_len()
            + self.q_bias.as_ref().map_or(0, |b| b.bytes)
            + self.k_bias.as_ref().map_or(0, |b| b.bytes)
            + self.v_bias.as_ref().map_or(0, |b| b.bytes)
            + self.q_norm.as_ref().map_or(0, |b| b.bytes)
            + self.k_norm.as_ref().map_or(0, |b| b.bytes)
            + self.post_attn_norm.as_ref().map_or(0, |b| b.bytes)
            + self.ffn_norm.bytes
            + self.ffn.byte_len()
            + self.post_ffn_norm.as_ref().map_or(0, |b| b.bytes)
    }
}

pub struct UnifiedWeights {
    pub quant_mode: DenseQuantMode,
    pub embed_bf16: CudaBuffer,
    pub layers: Vec<UnifiedLayerWeights>,
    pub final_norm: CudaBuffer,
    pub lm_head: QuantLinear,
    pub lm_head_nvfp4_scale2: Option<f32>,
    pub total_vram_bytes: usize,
}

#[inline]
fn signed_e4m3_to_f32(b: u8) -> f32 {
    let mag = UE4M3_LUT[(b & 0x7F) as usize];
    if (b & 0x80) != 0 { -mag } else { mag }
}

fn infer_rows_cols(meta: &TensorMeta) -> Result<(usize, usize), RuntimeError> {
    let is_gguf = meta.ggml_type.is_some();
    if meta.shape.is_empty() {
        return Err(QuantError::InvalidShape(format!("{} empty shape", meta.name)).into());
    }
    if meta.shape.len() == 1 {
        Ok((1, meta.shape[0] as usize))
    } else if is_gguf {
        let cols = meta.shape[0] as usize;
        let mut rows = 1usize;
        for &d in &meta.shape[1..] {
            rows = rows.saturating_mul(d as usize);
        }
        Ok((rows, cols))
    } else {
        let rows = meta.shape[0] as usize;
        let mut cols = 1usize;
        for &d in &meta.shape[1..] {
            cols = cols.saturating_mul(d as usize);
        }
        Ok((rows, cols))
    }
}

fn find_fp8_scale_tensor(source: &dyn TensorSource, name: &str) -> Option<(TensorMeta, Vec<f32>)> {
    let mut cands = Vec::with_capacity(6);
    if let Some(stem) = name.strip_suffix(".weight") {
        cands.push(format!("{stem}.weight_scale_inv"));
        cands.push(format!("{stem}.weight_scale"));
        cands.push(format!("{stem}.scale"));
    }
    cands.push(format!("{name}_scale_inv"));
    cands.push(format!("{name}_scale"));
    for cname in cands {
        if let Some(smeta) = source.tensor_meta(&cname)
            && let Ok(sbytes) = source.tensor_bytes(&cname)
            && let Ok(mat) = WeightMatrix::from_tensor(smeta, sbytes)
            && let Ok(vals) = mat.to_f32_vec()
        {
            return Some((smeta.clone(), vals));
        }
    }
    None
}

pub(crate) enum DecodedMatrix {
    Bf16 {
        rows: usize,
        cols: usize,
        bf16: Vec<u16>,
    },
    PreFp8 {
        rows: usize,
        cols: usize,
        w_u8: Vec<u8>,
        row_scales: Vec<f32>,
    },
}

impl DecodedMatrix {
    pub(crate) fn rows(&self) -> usize {
        match self {
            Self::Bf16 { rows, .. } | Self::PreFp8 { rows, .. } => *rows,
        }
    }

    pub(crate) fn cols(&self) -> usize {
        match self {
            Self::Bf16 { cols, .. } | Self::PreFp8 { cols, .. } => *cols,
        }
    }

    pub(crate) fn to_bf16(&self) -> Vec<u16> {
        match self {
            Self::Bf16 { bf16, .. } => bf16.clone(),
            Self::PreFp8 {
                rows,
                cols,
                w_u8,
                row_scales,
            } => {
                let mut out = Vec::with_capacity(rows * cols);
                for r in 0..*rows {
                    let s = row_scales[r];
                    for &b in &w_u8[r * cols..(r + 1) * cols] {
                        out.push(bf16::from_f32(signed_e4m3_to_f32(b) * s).to_bits());
                    }
                }
                out
            }
        }
    }

    pub(crate) fn into_bf16(self) -> Vec<u16> {
        match self {
            Self::Bf16 { bf16, .. } => bf16,
            other => other.to_bf16(),
        }
    }

    pub(crate) fn to_f32(&self) -> Vec<f32> {
        match self {
            Self::Bf16 { bf16, .. } => bf16
                .iter()
                .map(|&bits| half::bf16::from_bits(bits).to_f32())
                .collect(),
            Self::PreFp8 {
                rows,
                cols,
                w_u8,
                row_scales,
            } => {
                let mut out = Vec::with_capacity(rows * cols);
                for r in 0..*rows {
                    let s = row_scales[r];
                    for &b in &w_u8[r * cols..(r + 1) * cols] {
                        out.push(signed_e4m3_to_f32(b) * s);
                    }
                }
                out
            }
        }
    }

    pub(crate) fn slice_rows(&self, start_row: usize, count: usize) -> Result<Self, RuntimeError> {
        let rows = self.rows();
        let cols = self.cols();
        if start_row.saturating_add(count) > rows {
            return Err(RuntimeError::InvalidArgument(format!(
                "slice_rows [{start_row}, {}) out of bounds for {rows} rows",
                start_row + count
            )));
        }
        match self {
            Self::Bf16 { bf16, .. } => Ok(Self::Bf16 {
                rows: count,
                cols,
                bf16: bf16[start_row * cols..(start_row + count) * cols].to_vec(),
            }),
            Self::PreFp8 {
                w_u8, row_scales, ..
            } => Ok(Self::PreFp8 {
                rows: count,
                cols,
                w_u8: w_u8[start_row * cols..(start_row + count) * cols].to_vec(),
                row_scales: row_scales[start_row..start_row + count].to_vec(),
            }),
        }
    }

    pub(crate) fn split_interleaved_head_halves(
        &self,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<(Self, Self), RuntimeError> {
        let half_rows = num_heads * head_dim;
        if self.rows() != half_rows * 2 {
            return Err(RuntimeError::InvalidPlan(format!(
                "split_interleaved_head_halves expected {} rows, got {}",
                half_rows * 2,
                self.rows()
            )));
        }
        let cols = self.cols();
        let span = head_dim * cols;
        match self {
            Self::Bf16 { bf16, .. } => {
                let mut left = Vec::with_capacity(half_rows * cols);
                let mut right = Vec::with_capacity(half_rows * cols);
                for h in 0..num_heads {
                    let q0 = h * 2 * head_dim * cols;
                    let g0 = q0 + span;
                    left.extend_from_slice(&bf16[q0..q0 + span]);
                    right.extend_from_slice(&bf16[g0..g0 + span]);
                }
                Ok((
                    Self::Bf16 { rows: half_rows, cols, bf16: left },
                    Self::Bf16 { rows: half_rows, cols, bf16: right },
                ))
            }
            Self::PreFp8 { w_u8, row_scales, .. } => {
                let mut lw = Vec::with_capacity(half_rows * cols);
                let mut rw = Vec::with_capacity(half_rows * cols);
                let mut ls = Vec::with_capacity(half_rows);
                let mut rs = Vec::with_capacity(half_rows);
                for h in 0..num_heads {
                    let q_row = h * 2 * head_dim;
                    let g_row = q_row + head_dim;
                    lw.extend_from_slice(&w_u8[q_row * cols..(q_row + head_dim) * cols]);
                    rw.extend_from_slice(&w_u8[g_row * cols..(g_row + head_dim) * cols]);
                    ls.extend_from_slice(&row_scales[q_row..q_row + head_dim]);
                    rs.extend_from_slice(&row_scales[g_row..g_row + head_dim]);
                }
                Ok((
                    Self::PreFp8 { rows: half_rows, cols, w_u8: lw, row_scales: ls },
                    Self::PreFp8 { rows: half_rows, cols, w_u8: rw, row_scales: rs },
                ))
            }
        }
    }
}

pub(crate) fn decode_tensor_matrix(
    source: &dyn TensorSource,
    name: &str,
) -> Result<(TensorMeta, DecodedMatrix), RuntimeError> {
    let meta = source
        .tensor_meta(name)
        .ok_or_else(|| RuntimeError::MissingTensor(name.to_string()))?;
    let bytes = source.tensor_bytes(name)?;
    let (rows, cols) = infer_rows_cols(meta)?;

    if meta.dtype == Some(DType::F8E4m3) {
        if bytes.len() != rows * cols {
            return Err(QuantError::InvalidShape(format!(
                "{name} F8_E4M3 byte len {} != {}x{cols}",
                bytes.len(),
                rows
            ))
            .into());
        }
        let scale_opt = find_fp8_scale_tensor(source, name);
        match scale_opt {
            None => {
                return Ok((
                    meta.clone(),
                    DecodedMatrix::PreFp8 {
                        rows,
                        cols,
                        w_u8: bytes.to_vec(),
                        row_scales: vec![1.0f32; rows],
                    },
                ));
            }
            Some((_, svals)) if svals.len() == 1 => {
                return Ok((
                    meta.clone(),
                    DecodedMatrix::PreFp8 {
                        rows,
                        cols,
                        w_u8: bytes.to_vec(),
                        row_scales: vec![svals[0]; rows],
                    },
                ));
            }
            Some((_, svals)) if svals.len() == rows => {
                return Ok((
                    meta.clone(),
                    DecodedMatrix::PreFp8 {
                        rows,
                        cols,
                        w_u8: bytes.to_vec(),
                        row_scales: svals,
                    },
                ));
            }
            Some((smeta, svals)) if smeta.shape.len() == 2 => {
                let sr = smeta.shape[0] as usize;
                let sc = smeta.shape[1] as usize;
                if sr > 0 && sc > 0 && svals.len() == sr * sc {
                    let br = rows.div_ceil(sr);
                    let bc = cols.div_ceil(sc);
                    let mut out = Vec::with_capacity(rows * cols);
                    for r in 0..rows {
                        let sb_r = r / br;
                        for c in 0..cols {
                            let s = svals[sb_r * sc + (c / bc)];
                            out.push(
                                bf16::from_f32(signed_e4m3_to_f32(bytes[r * cols + c]) * s)
                                    .to_bits(),
                            );
                        }
                    }
                    return Ok((
                        meta.clone(),
                        DecodedMatrix::Bf16 {
                            rows,
                            cols,
                            bf16: out,
                        },
                    ));
                }
            }
            Some(_) => {}
        }
        let bf16_vec: Vec<u16> = bytes
            .iter()
            .map(|&b| bf16::from_f32(signed_e4m3_to_f32(b)).to_bits())
            .collect();
        return Ok((
            meta.clone(),
            DecodedMatrix::Bf16 {
                rows,
                cols,
                bf16: bf16_vec,
            },
        ));
    }

    let wm = WeightMatrix::from_tensor(meta, bytes)?;
    let w_rows = wm.rows();
    let w_cols = wm.cols();
    let bf16_vec = wm.to_bf16_bits_vec()?;
    Ok((
        meta.clone(),
        DecodedMatrix::Bf16 {
            rows: w_rows,
            cols: w_cols,
            bf16: bf16_vec,
        },
    ))
}

pub(crate) fn load_matrix_candidates(
    source: &dyn TensorSource,
    names: &[String],
) -> Result<(TensorMeta, DecodedMatrix), RuntimeError> {
    for name in names {
        if source.tensor_meta(name).is_some() {
            return decode_tensor_matrix(source, name);
        }
    }
    Err(RuntimeError::MissingTensor(names.join(" | ")))
}

pub(crate) fn try_load_matrix_candidates(
    source: &dyn TensorSource,
    names: &[String],
) -> Result<Option<(TensorMeta, DecodedMatrix)>, RuntimeError> {
    for name in names {
        if source.tensor_meta(name).is_some() {
            return Ok(Some(decode_tensor_matrix(source, name)?));
        }
    }
    Ok(None)
}

pub(crate) fn load_f32_candidates(
    source: &dyn TensorSource,
    names: &[String],
) -> Result<Vec<f32>, RuntimeError> {
    let (_, mat) = load_matrix_candidates(source, names)?;
    Ok(mat.to_f32())
}

pub(crate) fn try_load_f32_candidates(
    source: &dyn TensorSource,
    names: &[String],
) -> Result<Option<Vec<f32>>, RuntimeError> {
    let Some((_, mat)) = try_load_matrix_candidates(source, names)? else {
        return Ok(None);
    };
    Ok(Some(mat.to_f32()))
}

pub(crate) fn f32_slice_to_bf16_bits(vals: &[f32]) -> Vec<u16> {
    vals.iter().map(|&v| f16_or_bf16_from_f32(v)).collect()
}

#[inline]
fn f16_or_bf16_from_f32(v: f32) -> u16 {
    let _ = f16::ZERO;
    bf16::from_f32(v).to_bits()
}

pub(crate) fn effective_quant_mode(mode: DenseQuantMode, cols: usize) -> DenseQuantMode {
    match mode {
        DenseQuantMode::Bf16 => DenseQuantMode::Bf16,
        DenseQuantMode::Fp8 => {
            if cols >= 4 && cols.is_multiple_of(4) {
                DenseQuantMode::Fp8
            } else {
                DenseQuantMode::Bf16
            }
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            if cols >= 16 && cols.is_multiple_of(16) {
                mode
            } else if cols >= 4 && cols.is_multiple_of(4) {
                DenseQuantMode::Fp8
            } else {
                DenseQuantMode::Bf16
            }
        }
    }
}

pub(crate) fn nvfp4_lm_head_mode(
    mode: DenseQuantMode,
    num_layers: usize,
    vocab_size: usize,
) -> DenseQuantMode {
    match mode {
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            if num_layers >= 8 && vocab_size >= 8192 {
                DenseQuantMode::Fp8
            } else {
                DenseQuantMode::Nvfp4NoHad
            }
        }
        other => other,
    }
}

pub(crate) fn nvfp4_layer_modes(
    mode: DenseQuantMode,
    num_layers: usize,
    layer_idx: usize,
) -> (DenseQuantMode, DenseQuantMode) {
    match mode {
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad if num_layers >= 8 => {
            if layer_idx == 0 || layer_idx + 1 == num_layers {
                (DenseQuantMode::Fp8, DenseQuantMode::Fp8)
            } else if layer_idx <= 2 {
                (mode, DenseQuantMode::Fp8)
            } else {
                (mode, mode)
            }
        }
        other => (other, other),
    }
}

#[allow(clippy::too_many_arguments)]
fn upload_quant_linear(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    scratch: &mut GpuQuantScratch,
    mat: DecodedMatrix,
    mode: DenseQuantMode,
) -> Result<QuantLinear, RuntimeError> {
    let rows = mat.rows();
    let cols = mat.cols();
    let eff = effective_quant_mode(mode, cols);
    if let DecodedMatrix::PreFp8 {
        w_u8, row_scales, ..
    } = &mat
        && eff == DenseQuantMode::Fp8
    {
        return Ok(QuantLinear::Fp8 {
            w: upload_slice(ctx, stream, w_u8)?,
            scales: upload_slice(ctx, stream, row_scales)?,
            rows: rows as u32,
            cols: cols as u32,
        });
    }
    let bf16_vec = mat.into_bf16();
    quantize_bf16_matrix_fns(
        ctx,
        stream,
        &kernels.reduce_absmax_bf16,
        &kernels.quantize_bf16_to_fp8,
        &kernels.quantize_bf16_to_nvfp4,
        scratch,
        &bf16_vec,
        rows,
        cols,
        eff,
    )
}

#[allow(clippy::too_many_arguments)]
fn upload_gated_pair(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    scratch: &mut GpuQuantScratch,
    gate: DecodedMatrix,
    up: DecodedMatrix,
    mode: DenseQuantMode,
) -> Result<UnifiedGatedPair, RuntimeError> {
    let inter = gate.rows();
    let cols = gate.cols();
    if up.rows() != inter || up.cols() != cols {
        return Err(QuantError::InvalidShape(format!(
            "gated pair mismatch: gate ({inter}, {cols}) vs up ({}, {})",
            up.rows(),
            up.cols()
        ))
        .into());
    }
    let eff = effective_quant_mode(mode, cols);

    if let (
        DecodedMatrix::PreFp8 {
            w_u8: gw,
            row_scales: gs,
            ..
        },
        DecodedMatrix::PreFp8 {
            w_u8: uw,
            row_scales: us,
            ..
        },
    ) = (&gate, &up)
        && eff == DenseQuantMode::Fp8
    {
        let mut combined_w = Vec::with_capacity(gw.len() + uw.len());
        combined_w.extend_from_slice(gw);
        combined_w.extend_from_slice(uw);
        let mut combined_s = Vec::with_capacity(gs.len() + us.len());
        combined_s.extend_from_slice(gs);
        combined_s.extend_from_slice(us);
        return Ok(UnifiedGatedPair::Fp8 {
            w: upload_slice(ctx, stream, &combined_w)?,
            scales: upload_slice(ctx, stream, &combined_s)?,
            inter: inter as u32,
            cols: cols as u32,
        });
    }

    let g_bf16 = gate.into_bf16();
    let u_bf16 = up.into_bf16();
    let mut combined = Vec::with_capacity(g_bf16.len() + u_bf16.len());
    combined.extend_from_slice(&g_bf16);
    combined.extend_from_slice(&u_bf16);

    match eff {
        DenseQuantMode::Bf16 => Ok(UnifiedGatedPair::Bf16 {
            w: upload_slice(ctx, stream, &combined)?,
            inter: inter as u32,
            cols: cols as u32,
        }),
        DenseQuantMode::Fp8 => match quantize_bf16_matrix_fns(
            ctx,
            stream,
            &kernels.reduce_absmax_bf16,
            &kernels.quantize_bf16_to_fp8,
            &kernels.quantize_bf16_to_nvfp4,
            scratch,
            &combined,
            inter * 2,
            cols,
            DenseQuantMode::Fp8,
        )? {
            QuantLinear::Fp8 { w, scales, .. } => Ok(UnifiedGatedPair::Fp8 {
                w,
                scales,
                inter: inter as u32,
                cols: cols as u32,
            }),
            _ => unreachable!(),
        },
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            let gq = quantize_bf16_matrix_fns(
                ctx,
                stream,
                &kernels.reduce_absmax_bf16,
                &kernels.quantize_bf16_to_fp8,
                &kernels.quantize_bf16_to_nvfp4,
                scratch,
                &g_bf16,
                inter,
                cols,
                eff,
            )?;
            let uq = quantize_bf16_matrix_fns(
                ctx,
                stream,
                &kernels.reduce_absmax_bf16,
                &kernels.quantize_bf16_to_fp8,
                &kernels.quantize_bf16_to_nvfp4,
                scratch,
                &u_bf16,
                inter,
                cols,
                eff,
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
                        packed: up_buf,
                        scales: us,
                        scale2: us2,
                        ..
                    },
                ) => {
                    let mut g_s2 = [0.0f32; 1];
                    let mut u_s2 = [0.0f32; 1];
                    gs2.dtoh_async(&mut g_s2, stream)?;
                    us2.dtoh_async(&mut u_s2, stream)?;
                    stream.sync()?;
                    let half_w = inter * cols / 2;
                    let half_s = inter * cols / 16;
                    let packed = ctx.alloc(half_w * 2)?;
                    let scales = ctx.alloc(half_s * 2)?;
                    let scale2 = ctx.alloc(8)?;
                    scale2.htod_async(&[g_s2[0], u_s2[0]], stream)?;
                    stream.sync()?;
                    let mut host_p = vec![0u8; half_w * 2];
                    let mut host_s = vec![0u8; half_s * 2];
                    gp.dtoh_async(&mut host_p[..half_w], stream)?;
                    up_buf.dtoh_async(&mut host_p[half_w..], stream)?;
                    gs.dtoh_async(&mut host_s[..half_s], stream)?;
                    us.dtoh_async(&mut host_s[half_s..], stream)?;
                    stream.sync()?;
                    packed.htod_async(&host_p, stream)?;
                    scales.htod_async(&host_s, stream)?;
                    stream.sync()?;
                    Ok(UnifiedGatedPair::Nvfp4 {
                        packed,
                        scales,
                        scale2,
                        inter: inter as u32,
                        cols: cols as u32,
                        use_hadamard,
                    })
                }
                _ => Err(RuntimeError::InvalidArgument(
                    "expected nvfp4 gated pair".into(),
                )),
            }
        }
    }
}

pub(crate) fn transpose_bf16_rows_cols(src: &[u16], src_rows: usize, src_cols: usize) -> Vec<u16> {
    let mut dst = vec![0u16; src.len()];
    for r in 0..src_rows {
        let r_off = r * src_cols;
        for c in 0..src_cols {
            dst[c * src_rows + r] = src[r_off + c];
        }
    }
    dst
}

pub(crate) type ExpertTripleBf16 = (Vec<u16>, Vec<u16>, Vec<u16>);

pub(crate) fn load_expert_triples(
    source: &dyn TensorSource,
    layer: usize,
    ne: usize,
    hidden: usize,
    inter: usize,
) -> Result<Vec<ExpertTripleBf16>, RuntimeError> {
    let e0_gate_names = layer_candidates(
        layer,
        &["ffn_gate.0.weight"],
        &[
            "mlp.experts.0.gate_proj.weight",
            "block_sparse_moe.experts.0.w1.weight",
            "experts.0.gate_proj.weight",
        ],
    );
    if try_load_matrix_candidates(source, &e0_gate_names)?.is_some() {
        let mut out = Vec::with_capacity(ne);
        for e in 0..ne {
            let g_gguf = format!("ffn_gate.{e}.weight");
            let u_gguf = format!("ffn_up.{e}.weight");
            let d_gguf = format!("ffn_down.{e}.weight");
            let g_hf0 = format!("mlp.experts.{e}.gate_proj.weight");
            let g_hf1 = format!("block_sparse_moe.experts.{e}.w1.weight");
            let g_hf2 = format!("experts.{e}.gate_proj.weight");
            let u_hf0 = format!("mlp.experts.{e}.up_proj.weight");
            let u_hf1 = format!("block_sparse_moe.experts.{e}.w3.weight");
            let u_hf2 = format!("experts.{e}.up_proj.weight");
            let d_hf0 = format!("mlp.experts.{e}.down_proj.weight");
            let d_hf1 = format!("block_sparse_moe.experts.{e}.w2.weight");
            let d_hf2 = format!("experts.{e}.down_proj.weight");
            let (_, ge) = load_matrix_candidates(
                source,
                &layer_candidates(layer, &[&g_gguf], &[&g_hf0, &g_hf1, &g_hf2]),
            )?;
            let (_, ue) = load_matrix_candidates(
                source,
                &layer_candidates(layer, &[&u_gguf], &[&u_hf0, &u_hf1, &u_hf2]),
            )?;
            let (_, de) = load_matrix_candidates(
                source,
                &layer_candidates(layer, &[&d_gguf], &[&d_hf0, &d_hf1, &d_hf2]),
            )?;
            out.push((ge.into_bf16(), ue.into_bf16(), de.into_bf16()));
        }
        return Ok(out);
    }

    let fused_gu_cands = layer_candidates(
        layer,
        &[],
        &["mlp.experts.gate_up_proj", "mlp.experts.gate_up_proj.weight"],
    );
    if let Some((gu_meta, gu_all)) = try_load_matrix_candidates(source, &fused_gu_cands)? {
        let dn_cands = layer_candidates(
            layer,
            &[],
            &["mlp.experts.down_proj", "mlp.experts.down_proj.weight"],
        );
        let (dn_meta, dn_all) = load_matrix_candidates(source, &dn_cands)?;
        let gu_bf16 = gu_all.into_bf16();
        let dn_bf16 = dn_all.into_bf16();
        let gu_transposed = gu_meta.shape.len() == 3
            && gu_meta.shape[1] as usize == hidden
            && gu_meta.shape[2] as usize == 2 * inter
            && hidden != 2 * inter;
        let dn_transposed = dn_meta.shape.len() == 3
            && dn_meta.shape[1] as usize == inter
            && dn_meta.shape[2] as usize == hidden
            && hidden != inter;

        let gu_exp_elems = 2 * inter * hidden;
        let half_elems = inter * hidden;
        let dn_exp_elems = hidden * inter;
        if gu_bf16.len() != ne * gu_exp_elems || dn_bf16.len() != ne * dn_exp_elems {
            return Err(QuantError::InvalidShape(format!(
                "layer {layer} fused 3D MoE shape mismatch"
            ))
            .into());
        }
        let mut out = Vec::with_capacity(ne);
        for e in 0..ne {
            let raw_gu = &gu_bf16[e * gu_exp_elems..(e + 1) * gu_exp_elems];
            let gu_rc = if gu_transposed {
                transpose_bf16_rows_cols(raw_gu, hidden, 2 * inter)
            } else {
                raw_gu.to_vec()
            };
            let g_vec = gu_rc[..half_elems].to_vec();
            let u_vec = gu_rc[half_elems..].to_vec();
            let raw_dn = &dn_bf16[e * dn_exp_elems..(e + 1) * dn_exp_elems];
            let d_vec = if dn_transposed {
                transpose_bf16_rows_cols(raw_dn, inter, hidden)
            } else {
                raw_dn.to_vec()
            };
            out.push((g_vec, u_vec, d_vec));
        }
        return Ok(out);
    }

    let (_, g_all) =
        load_matrix_candidates(source, &[format!("blk.{layer}.ffn_gate_exps.weight")])?;
    let (_, u_all) =
        load_matrix_candidates(source, &[format!("blk.{layer}.ffn_up_exps.weight")])?;
    let (_, d_all) =
        load_matrix_candidates(source, &[format!("blk.{layer}.ffn_down_exps.weight")])?;
    let mut out = Vec::with_capacity(ne);
    for e in 0..ne {
        let g = g_all.slice_rows(e * inter, inter)?.into_bf16();
        let u = u_all.slice_rows(e * inter, inter)?.into_bf16();
        let d = d_all.slice_rows(e * hidden, hidden)?.into_bf16();
        out.push((g, u, d));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn upload_experts(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    scratch: &mut GpuQuantScratch,
    triples: Vec<(Vec<u16>, Vec<u16>, Vec<u16>)>,
    hidden: usize,
    inter: usize,
    mode: DenseQuantMode,
) -> Result<UnifiedExperts, RuntimeError> {
    let ne = triples.len();
    let eff = match mode {
        DenseQuantMode::Bf16 => DenseQuantMode::Bf16,
        DenseQuantMode::Fp8 => {
            if hidden.is_multiple_of(4) && inter.is_multiple_of(4) && hidden >= 4 && inter >= 4 {
                DenseQuantMode::Fp8
            } else {
                DenseQuantMode::Bf16
            }
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            if hidden >= 16
                && inter >= 16
                && hidden.is_multiple_of(16)
                && inter.is_multiple_of(16)
            {
                // Routed MoE kernels consume un-rotated NVFP4 without Hadamard transform.
                DenseQuantMode::Nvfp4NoHad
            } else if hidden >= 4 && inter >= 4 && hidden.is_multiple_of(4) && inter.is_multiple_of(4)
            {
                DenseQuantMode::Fp8
            } else {
                DenseQuantMode::Bf16
            }
        }
    };

    match eff {
        DenseQuantMode::Bf16 => {
            let mut gu = Vec::with_capacity(ne * 2 * inter * hidden);
            let mut dn = Vec::with_capacity(ne * hidden * inter);
            for (g, u, d) in triples {
                gu.extend_from_slice(&g);
                gu.extend_from_slice(&u);
                dn.extend_from_slice(&d);
            }
            Ok(UnifiedExperts::Bf16 {
                gate_up_w: upload_slice(ctx, stream, &gu)?,
                down_w: upload_slice(ctx, stream, &dn)?,
            })
        }
        DenseQuantMode::Fp8 => {
            let mut gu_w = vec![0u8; ne * 2 * inter * hidden];
            let mut gu_s = vec![0.0f32; ne * 2 * inter];
            let mut dn_w = vec![0u8; ne * hidden * inter];
            let mut dn_s = vec![0.0f32; ne * hidden];
            let gu_w_len = 2 * inter * hidden;
            let gu_s_len = 2 * inter;
            let dn_w_len = hidden * inter;

            for (e, (g, u, d)) in triples.into_iter().enumerate() {
                let mut combined = Vec::with_capacity(gu_w_len);
                combined.extend_from_slice(&g);
                combined.extend_from_slice(&u);
                let QuantLinear::Fp8 { w, scales, .. } = quantize_bf16_matrix_fns(
                    ctx,
                    stream,
                    &kernels.reduce_absmax_bf16,
                    &kernels.quantize_bf16_to_fp8,
                    &kernels.quantize_bf16_to_nvfp4,
                    scratch,
                    &combined,
                    2 * inter,
                    hidden,
                    DenseQuantMode::Fp8,
                )?
                else {
                    unreachable!();
                };
                w.dtoh_async(&mut gu_w[e * gu_w_len..(e + 1) * gu_w_len], stream)?;
                scales.dtoh_async(&mut gu_s[e * gu_s_len..(e + 1) * gu_s_len], stream)?;

                let QuantLinear::Fp8 { w: dw, scales: ds, .. } = quantize_bf16_matrix_fns(
                    ctx,
                    stream,
                    &kernels.reduce_absmax_bf16,
                    &kernels.quantize_bf16_to_fp8,
                    &kernels.quantize_bf16_to_nvfp4,
                    scratch,
                    &d,
                    hidden,
                    inter,
                    DenseQuantMode::Fp8,
                )?
                else {
                    unreachable!();
                };
                dw.dtoh_async(&mut dn_w[e * dn_w_len..(e + 1) * dn_w_len], stream)?;
                ds.dtoh_async(&mut dn_s[e * hidden..(e + 1) * hidden], stream)?;
                stream.sync()?;
            }

            Ok(UnifiedExperts::Fp8 {
                gate_up_w: upload_slice(ctx, stream, &gu_w)?,
                gate_up_scales: upload_slice(ctx, stream, &gu_s)?,
                down_w: upload_slice(ctx, stream, &dn_w)?,
                down_scales: upload_slice(ctx, stream, &dn_s)?,
            })
        }
        DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
            let half_gu_w = inter * (hidden / 2);
            let half_gu_s = inter * (hidden / 16);
            let gu_w_exp = half_gu_w * 2;
            let gu_s_exp = half_gu_s * 2;
            let dn_w_exp = hidden * (inter / 2);
            let dn_s_exp = hidden * (inter / 16);

            let mut stg_gu_w = vec![0u8; ne * gu_w_exp];
            let mut stg_gu_s = vec![0u8; ne * gu_s_exp];
            let mut stg_dn_w = vec![0u8; ne * dn_w_exp];
            let mut stg_dn_s = vec![0u8; ne * dn_s_exp];
            let mut stg_gs2 = vec![0.0f32; ne];
            let mut stg_us2 = vec![0.0f32; ne];
            let mut stg_ds2 = vec![0.0f32; ne];

            for (e, (g, u, d)) in triples.into_iter().enumerate() {
                let QuantLinear::Nvfp4 {
                    packed: gp,
                    scales: gs,
                    scale2: gs2,
                    ..
                } = quantize_bf16_matrix_fns(
                    ctx,
                    stream,
                    &kernels.reduce_absmax_bf16,
                    &kernels.quantize_bf16_to_fp8,
                    &kernels.quantize_bf16_to_nvfp4,
                    scratch,
                    &g,
                    inter,
                    hidden,
                    DenseQuantMode::Nvfp4NoHad,
                )?
                else {
                    unreachable!();
                };
                let QuantLinear::Nvfp4 {
                    packed: up,
                    scales: us,
                    scale2: us2,
                    ..
                } = quantize_bf16_matrix_fns(
                    ctx,
                    stream,
                    &kernels.reduce_absmax_bf16,
                    &kernels.quantize_bf16_to_fp8,
                    &kernels.quantize_bf16_to_nvfp4,
                    scratch,
                    &u,
                    inter,
                    hidden,
                    DenseQuantMode::Nvfp4NoHad,
                )?
                else {
                    unreachable!();
                };
                let QuantLinear::Nvfp4 {
                    packed: dp,
                    scales: ds,
                    scale2: ds2,
                    ..
                } = quantize_bf16_matrix_fns(
                    ctx,
                    stream,
                    &kernels.reduce_absmax_bf16,
                    &kernels.quantize_bf16_to_fp8,
                    &kernels.quantize_bf16_to_nvfp4,
                    scratch,
                    &d,
                    hidden,
                    inter,
                    DenseQuantMode::Nvfp4NoHad,
                )?
                else {
                    unreachable!();
                };

                gp.dtoh_async(&mut stg_gu_w[e * gu_w_exp..e * gu_w_exp + half_gu_w], stream)?;
                up.dtoh_async(
                    &mut stg_gu_w[e * gu_w_exp + half_gu_w..(e + 1) * gu_w_exp],
                    stream,
                )?;
                gs.dtoh_async(&mut stg_gu_s[e * gu_s_exp..e * gu_s_exp + half_gu_s], stream)?;
                us.dtoh_async(
                    &mut stg_gu_s[e * gu_s_exp + half_gu_s..(e + 1) * gu_s_exp],
                    stream,
                )?;
                dp.dtoh_async(&mut stg_dn_w[e * dn_w_exp..(e + 1) * dn_w_exp], stream)?;
                ds.dtoh_async(&mut stg_dn_s[e * dn_s_exp..(e + 1) * dn_s_exp], stream)?;
                gs2.dtoh_async(&mut stg_gs2[e..e + 1], stream)?;
                us2.dtoh_async(&mut stg_us2[e..e + 1], stream)?;
                ds2.dtoh_async(&mut stg_ds2[e..e + 1], stream)?;
                stream.sync()?;
            }

            Ok(UnifiedExperts::Nvfp4 {
                gate_up_packed: upload_slice(ctx, stream, &stg_gu_w)?,
                gate_up_scales: upload_slice(ctx, stream, &stg_gu_s)?,
                gate_scale2: upload_slice(ctx, stream, &stg_gs2)?,
                up_scale2: upload_slice(ctx, stream, &stg_us2)?,
                down_packed: upload_slice(ctx, stream, &stg_dn_w)?,
                down_scales: upload_slice(ctx, stream, &stg_dn_s)?,
                down_scale2: upload_slice(ctx, stream, &stg_ds2)?,
            })
        }
    }
}

pub fn load_unified_weights(
    source: &dyn TensorSource,
    cfg: &ModelConfig,
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    kernels: &UnifiedKernels,
    mode: DenseQuantMode,
) -> Result<UnifiedWeights, RuntimeError> {
    let hidden = cfg.hidden_size as usize;
    let inter = cfg.intermediate_size as usize;
    let mut scratch = GpuQuantScratch::new(ctx, (hidden * inter.max(hidden)).max(65536))?;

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
    let embed_bf16 = upload_slice(ctx, stream, &embed_bf16_host)?;

    let final_norm_vec = load_f32_candidates(
        source,
        &[
            "output_norm.weight".into(),
            "model.norm.weight".into(),
            "language_model.model.norm.weight".into(),
            "model.language_model.norm.weight".into(),
        ],
    )?;
    let final_norm = upload_slice(ctx, stream, &final_norm_vec)?;

    let num_layers = cfg.layer_kinds.len();
    let lm_mode = nvfp4_lm_head_mode(mode, num_layers, cfg.vocab_size as usize);
    let lm_head = match try_load_matrix_candidates(
        source,
        &[
            "output.weight".into(),
            "lm_head.weight".into(),
            "language_model.lm_head.weight".into(),
        ],
    )? {
        Some((_, mat)) => upload_quant_linear(ctx, stream, kernels, &mut scratch, mat, lm_mode)?,
        None if cfg.tie_word_embeddings
            || (embed_mat.rows() == cfg.vocab_size as usize && embed_mat.cols() == hidden) =>
        {
            upload_quant_linear(ctx, stream, kernels, &mut scratch, embed_mat, lm_mode)?
        }
        None => {
            return Err(RuntimeError::MissingTensor(
                "output.weight | lm_head.weight".into(),
            ));
        }
    };
    let lm_head_nvfp4_scale2 = match &lm_head {
        QuantLinear::Nvfp4 { scale2, .. } => {
            let mut s = [0.0f32; 1];
            scale2.dtoh_async(&mut s, stream)?;
            stream.sync()?;
            Some(s[0])
        }
        _ => None,
    };

    let mut total_vram_bytes = embed_bf16.bytes + final_norm.bytes + lm_head.byte_len();
    let mut layers = Vec::with_capacity(cfg.num_layers as usize);

    for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
        if matches!(kind, LayerKind::GatedDeltaNet { .. }) {
            return Err(RuntimeError::InvalidPlan(
                "Unified PTX backend supports Attention + MoE models; GDN hybrids use Qwen4 or CPU backend".into(),
            ));
        }
        let (layer_mode, down_mode) = nvfp4_layer_modes(mode, num_layers, l);
        let spec = cfg.layer_attn_spec(l);
        let q_dim = (spec.num_heads * spec.head_dim) as usize;
        let kv_dim = (spec.num_kv_heads * spec.head_dim) as usize;
        let inv_freq = cfg.compute_rope_inv_freq(l);
        let inv_freq_dev = upload_slice(ctx, stream, &inv_freq)?;

        let attn_norm_vec = load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_norm.weight"], &["input_layernorm.weight"]),
        )?;
        let attn_norm = upload_slice(ctx, stream, &attn_norm_vec)?;

        let (q_mat, k_mat, v_mat) = if let Some((_, qm)) = try_load_matrix_candidates(
            source,
            &layer_candidates(l, &["attn_q.weight"], &["self_attn.q_proj.weight"]),
        )? {
            let (_, km) = load_matrix_candidates(
                source,
                &layer_candidates(l, &["attn_k.weight"], &["self_attn.k_proj.weight"]),
            )?;
            let vm = if spec.k_eq_v {
                None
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
            let qm = fused.slice_rows(0, q_dim)?;
            let km = fused.slice_rows(q_dim, kv_dim)?;
            let vm = if spec.k_eq_v && fused.rows() < q_dim + 2 * kv_dim {
                None
            } else {
                Some(fused.slice_rows(q_dim + kv_dim, kv_dim)?)
            };
            (qm, km, vm)
        };
        let (_, o_mat) = load_matrix_candidates(
            source,
            &layer_candidates(l, &["attn_output.weight"], &["self_attn.o_proj.weight"]),
        )?;

        let q_proj = upload_quant_linear(ctx, stream, kernels, &mut scratch, q_mat, layer_mode)?;
        let k_proj = upload_quant_linear(ctx, stream, kernels, &mut scratch, k_mat, layer_mode)?;
        let v_proj = match v_mat {
            Some(vm) => Some(upload_quant_linear(
                ctx,
                stream,
                kernels,
                &mut scratch,
                vm,
                layer_mode,
            )?),
            None => None,
        };
        let o_proj = upload_quant_linear(ctx, stream, kernels, &mut scratch, o_mat, layer_mode)?;

        let q_bias = match try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_q.bias"], &["self_attn.q_proj.bias"]),
        )? {
            Some(v) => Some(upload_slice(ctx, stream, &v)?),
            None => None,
        };
        let k_bias = match try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_k.bias"], &["self_attn.k_proj.bias"]),
        )? {
            Some(v) => Some(upload_slice(ctx, stream, &v)?),
            None => None,
        };
        let v_bias = match try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_v.bias"], &["self_attn.v_proj.bias"]),
        )? {
            Some(v) => Some(upload_slice(ctx, stream, &v)?),
            None => None,
        };
        let q_norm = match try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_q_norm.weight"], &["self_attn.q_norm.weight"]),
        )? {
            Some(v) => Some(upload_slice(ctx, stream, &v)?),
            None => None,
        };
        let k_norm = match try_load_f32_candidates(
            source,
            &layer_candidates(l, &["attn_k_norm.weight"], &["self_attn.k_norm.weight"]),
        )? {
            Some(v) => Some(upload_slice(ctx, stream, &v)?),
            None => None,
        };

        let (post_attn_vec, ffn_norm_vec, post_ffn_vec) = if cfg.has_post_attn_norm {
            let pa = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["post_attention_norm.weight", "attn_post_norm.weight"],
                    &["post_attention_layernorm.weight"],
                ),
            )?;
            let pn = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_norm.weight", "pre_ffn_norm.weight"],
                    &["pre_feedforward_layernorm.weight"],
                ),
            )?;
            let pf = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["post_ffw_norm.weight", "post_ffn_norm.weight"],
                    &["post_feedforward_layernorm.weight"],
                ),
            )?;
            (Some(pa), pn, Some(pf))
        } else {
            let fn_v = load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_norm.weight", "post_attention_norm.weight"],
                    &["post_attention_layernorm.weight"],
                ),
            )?;
            (None, fn_v, None)
        };
        let post_attn_norm = match post_attn_vec {
            Some(v) => Some(upload_slice(ctx, stream, &v)?),
            None => None,
        };
        let ffn_norm = upload_slice(ctx, stream, &ffn_norm_vec)?;
        let post_ffn_norm = match post_ffn_vec {
            Some(v) => Some(upload_slice(ctx, stream, &v)?),
            None => None,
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

        let ffn = if let Some(moe) = &cfg.moe {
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
            let router_w = upload_quant_linear(
                ctx,
                stream,
                kernels,
                &mut scratch,
                router_mat,
                DenseQuantMode::Bf16,
            )?;

            let ne = moe.num_experts as usize;
            let e_inter = moe.moe_intermediate_size as usize;
            let triples = load_expert_triples(source, l, ne, hidden, e_inter)?;
            let experts = upload_experts(
                ctx,
                stream,
                kernels,
                &mut scratch,
                triples,
                hidden,
                e_inter,
                mode,
            )?;

            let shared_mats = if let Some((_, sg)) = try_load_matrix_candidates(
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
                Some((sg, su, sd))
            } else if let Some((_, sg)) = try_load_matrix_candidates(
                source,
                &layer_candidates(l, &["ffn_gate.weight"], &["mlp.gate_proj.weight"]),
            )? {
                let (_, su) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["ffn_up.weight"], &["mlp.up_proj.weight"]),
                )?;
                let (_, sd) = load_matrix_candidates(
                    source,
                    &layer_candidates(l, &["ffn_down.weight"], &["mlp.down_proj.weight"]),
                )?;
                Some((sg, su, sd))
            } else {
                None
            };
            let (shared_gate_up, shared_down, shared_inter) = match shared_mats {
                Some((sg, su, sd)) => {
                    let s_inter = sg.rows() as u32;
                    let sgu =
                        upload_gated_pair(ctx, stream, kernels, &mut scratch, sg, su, layer_mode)?;
                    let sdn =
                        upload_quant_linear(ctx, stream, kernels, &mut scratch, sd, down_mode)?;
                    (Some(sgu), Some(sdn), s_inter)
                }
                None => (None, None, 0),
            };
            let shared_gate_w = match try_load_f32_candidates(
                source,
                &layer_candidates(
                    l,
                    &["ffn_gate_inp_shexp.weight"],
                    &["mlp.shared_expert_gate.weight"],
                ),
            )? {
                Some(v) => Some(upload_slice(ctx, stream, &f32_slice_to_bf16_bits(&v))?),
                None => None,
            };

            UnifiedFfnWeights::Moe(Box::new(UnifiedMoeWeights {
                router_w,
                experts,
                shared_gate_up,
                shared_down,
                shared_gate_w,
                num_experts: moe.num_experts,
                top_k: moe.num_experts_per_tok,
                expert_inter: moe.moe_intermediate_size,
                shared_inter,
                norm_topk_prob: moe.norm_topk_prob,
            }))
        } else {
            let (_, gate) = load_matrix_candidates(
                source,
                &layer_candidates(l, &["ffn_gate.weight"], &["mlp.gate_proj.weight"]),
            )?;
            let (_, up) = load_matrix_candidates(
                source,
                &layer_candidates(l, &["ffn_up.weight"], &["mlp.up_proj.weight"]),
            )?;
            let (_, down) = load_matrix_candidates(
                source,
                &layer_candidates(l, &["ffn_down.weight"], &["mlp.down_proj.weight"]),
            )?;
            let dense_inter = gate.rows() as u32;
            let gate_up =
                upload_gated_pair(ctx, stream, kernels, &mut scratch, gate, up, layer_mode)?;
            let down_q = upload_quant_linear(ctx, stream, kernels, &mut scratch, down, down_mode)?;
            UnifiedFfnWeights::Dense {
                gate_up,
                down: down_q,
                inter: dense_inter,
            }
        };

        let lw = UnifiedLayerWeights {
            kv_layer_idx: l,
            attn_spec: spec,
            inv_freq_dev,
            attn_norm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            q_bias,
            k_bias,
            v_bias,
            q_norm,
            k_norm,
            post_attn_norm,
            ffn_norm,
            ffn,
            post_ffn_norm,
            layer_scalar,
        };
        total_vram_bytes += lw.byte_len();
        layers.push(lw);
    }

    stream.sync()?;
    Ok(UnifiedWeights {
        quant_mode: mode,
        embed_bf16,
        layers,
        final_norm,
        lm_head,
        lm_head_nvfp4_scale2,
        total_vram_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::{DenseQuantMode, nvfp4_layer_modes, nvfp4_lm_head_mode};

    #[test]
    fn nvfp4_mixed_precision_policy_protects_real_models_only() {
        assert_eq!(
            nvfp4_lm_head_mode(DenseQuantMode::Nvfp4, 2, 2048),
            DenseQuantMode::Nvfp4NoHad
        );
        assert_eq!(nvfp4_layer_modes(DenseQuantMode::Nvfp4, 2, 0), (DenseQuantMode::Nvfp4, DenseQuantMode::Nvfp4));
        assert_eq!(nvfp4_layer_modes(DenseQuantMode::Nvfp4, 2, 1), (DenseQuantMode::Nvfp4, DenseQuantMode::Nvfp4));

        assert_eq!(
            nvfp4_lm_head_mode(DenseQuantMode::Nvfp4, 28, 151936),
            DenseQuantMode::Fp8
        );
        assert_eq!(
            nvfp4_lm_head_mode(DenseQuantMode::Nvfp4NoHad, 28, 151936),
            DenseQuantMode::Fp8
        );
        assert_eq!(nvfp4_layer_modes(DenseQuantMode::Nvfp4, 28, 0), (DenseQuantMode::Fp8, DenseQuantMode::Fp8));
        assert_eq!(nvfp4_layer_modes(DenseQuantMode::Nvfp4, 28, 1), (DenseQuantMode::Nvfp4, DenseQuantMode::Fp8));
        assert_eq!(nvfp4_layer_modes(DenseQuantMode::Nvfp4, 28, 2), (DenseQuantMode::Nvfp4, DenseQuantMode::Fp8));
        assert_eq!(nvfp4_layer_modes(DenseQuantMode::Nvfp4, 28, 3), (DenseQuantMode::Nvfp4, DenseQuantMode::Nvfp4));
        assert_eq!(nvfp4_layer_modes(DenseQuantMode::Nvfp4, 28, 27), (DenseQuantMode::Fp8, DenseQuantMode::Fp8));

        for mode in [DenseQuantMode::Bf16, DenseQuantMode::Fp8] {
            assert_eq!(nvfp4_lm_head_mode(mode, 28, 151936), mode);
            for l in 0..28 {
                assert_eq!(nvfp4_layer_modes(mode, 28, l), (mode, mode));
            }
        }
    }
}
