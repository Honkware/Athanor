use crate::arena::AlignedHostArena;
use crate::engine::{RuntimeError, StepTimingsNs};
use crate::hybrid_state::{GdnLayerShape, HybridStatePool, ReplaySsm};
use athanor_ir::model::{ArchitectureKind, DType, LayerKind, ModelConfig};
use athanor_ir::plan::{BatchLadder, ContextBucket, DecodePlan, TopologySignature};
use athanor_ir::quant::WeightFormat;
use athanor_quant::blocks::{
    BlockNvfp4Gguf, BlockQ4K, BlockQ6K, BlockQ8_0, QK_8_0, QK_K, QK_NVFP4, QuantFormat,
    dequantize_tensor_to_f32, quantize_row_q8k_into,
};
use athanor_quant::checkpoint::{TensorMeta, TensorSource};
use athanor_quant::matmul::{MatmulScratch, QuantizedMatmul, default_matmul};
use athanor_quant::pack_abi::{
    GpuLayerUpload, GpuModelConfig, GpuModelHandle, GpuTensorDesc, KernelTableV1, PackInfo,
    builtin_pack_info, kernel_table_v1, probe_cuda_device,
};
use athanor_verify::parity::LayerTap;
use half::{bf16, f16};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BackendPreference {
    #[default]
    Auto,
    Cpu,
    Cuda,
}

#[derive(Clone, Copy, Debug)]
pub struct StepArgs<'a> {
    pub batch_size: u32,
    pub bucket: ContextBucket,
    pub slots: &'a [i32],
    pub reuse_device_loopback: bool,
    pub host_input_ids: &'a [i32],
    pub host_positions: &'a [i32],
}

pub trait DecodeBackend {
    fn prepare_plan(&mut self, plan: &DecodePlan) -> Result<(), RuntimeError>;

    fn step(
        &mut self,
        plan: &DecodePlan,
        args: &StepArgs<'_>,
        out_tokens: &mut [i32],
    ) -> Result<StepTimingsNs, RuntimeError>;

    fn backend_name(&self) -> &'static str;
}

#[derive(Clone, Debug)]
pub enum WeightMatrix {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    F16 {
        rows: usize,
        cols: usize,
        data: Vec<u16>,
    },
    Bf16 {
        rows: usize,
        cols: usize,
        data: Vec<u16>,
    },
    Q8_0 {
        rows: usize,
        cols: usize,
        blocks: Vec<BlockQ8_0>,
    },
    Q4K {
        rows: usize,
        cols: usize,
        blocks: Vec<BlockQ4K>,
    },
    Q6K {
        rows: usize,
        cols: usize,
        blocks: Vec<BlockQ6K>,
    },
    Nvfp4 {
        rows: usize,
        cols: usize,
        blocks: Vec<BlockNvfp4Gguf>,
    },
}

impl WeightMatrix {
    pub fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. }
            | Self::F16 { rows, .. }
            | Self::Bf16 { rows, .. }
            | Self::Q8_0 { rows, .. }
            | Self::Q4K { rows, .. }
            | Self::Q6K { rows, .. }
            | Self::Nvfp4 { rows, .. } => *rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. }
            | Self::F16 { cols, .. }
            | Self::Bf16 { cols, .. }
            | Self::Q8_0 { cols, .. }
            | Self::Q4K { cols, .. }
            | Self::Q6K { cols, .. }
            | Self::Nvfp4 { cols, .. } => *cols,
        }
    }

    pub(crate) fn as_gpu_slice(&self) -> Option<(u32, &[u8])> {
        match self {
            Self::F32 { data, .. } => Some((0, bytemuck::cast_slice(data))),
            Self::F16 { data, .. } => Some((1, bytemuck::cast_slice(data))),
            Self::Bf16 { data, .. } => Some((2, bytemuck::cast_slice(data))),
            Self::Q8_0 { blocks, .. } => Some((3, bytemuck::cast_slice(blocks))),
            Self::Q4K { blocks, .. } => Some((4, bytemuck::cast_slice(blocks))),
            Self::Q6K { blocks, .. } => Some((5, bytemuck::cast_slice(blocks))),
            Self::Nvfp4 { blocks, .. } => Some((6, bytemuck::cast_slice(blocks))),
        }
    }

    pub fn from_tensor(meta: &TensorMeta, bytes: &[u8]) -> Result<Self, RuntimeError> {
        let is_gguf = meta.ggml_type.is_some();
        let (rows, cols) = if meta.shape.len() == 1 {
            (1usize, meta.shape[0] as usize)
        } else if is_gguf {
            let c = meta.shape[0] as usize;
            let mut r = 1usize;
            for &d in &meta.shape[1..] {
                r = r.saturating_mul(d as usize);
            }
            (r, c)
        } else {
            let r = meta.shape[0] as usize;
            let mut c = 1usize;
            for &d in &meta.shape[1..] {
                c = c.saturating_mul(d as usize);
            }
            (r, c)
        };

        match meta.format {
            WeightFormat::F16 if bytes.len() == rows * cols * 2 => {
                let mut data = Vec::with_capacity(rows * cols);
                for ch in bytes.as_chunks::<2>().0 {
                    data.push(u16::from_le_bytes(*ch));
                }
                Ok(Self::F16 { rows, cols, data })
            }
            WeightFormat::Bf16
                if (meta.dtype.is_none() || meta.dtype == Some(DType::Bf16))
                    && bytes.len() == rows * cols * 2 =>
            {
                let mut data = Vec::with_capacity(rows * cols);
                for ch in bytes.as_chunks::<2>().0 {
                    data.push(u16::from_le_bytes(*ch));
                }
                Ok(Self::Bf16 { rows, cols, data })
            }
            WeightFormat::Q8_0 if cols.is_multiple_of(QK_8_0) => {
                let bpr = cols / QK_8_0;
                let expected_blocks = rows * bpr;
                if bytes.len() != expected_blocks * 34 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "tensor {} Q8_0 byte len {} != {}",
                        meta.name,
                        bytes.len(),
                        expected_blocks * 34
                    )));
                }
                let mut blocks = Vec::with_capacity(expected_blocks);
                for ch in bytes.as_chunks::<34>().0 {
                    let d = u16::from_le_bytes([ch[0], ch[1]]);
                    let mut qs = [0i8; 32];
                    for (i, &b) in ch[2..34].iter().enumerate() {
                        qs[i] = b as i8;
                    }
                    blocks.push(BlockQ8_0 { d, qs });
                }
                Ok(Self::Q8_0 { rows, cols, blocks })
            }
            WeightFormat::Q4K if cols.is_multiple_of(QK_K) => {
                let bpr = cols / QK_K;
                let expected_blocks = rows * bpr;
                if bytes.len() != expected_blocks * 144 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "tensor {} Q4_K byte len {} != {}",
                        meta.name,
                        bytes.len(),
                        expected_blocks * 144
                    )));
                }
                let mut blocks = Vec::with_capacity(expected_blocks);
                for ch in bytes.as_chunks::<144>().0 {
                    let d = u16::from_le_bytes([ch[0], ch[1]]);
                    let dmin = u16::from_le_bytes([ch[2], ch[3]]);
                    let mut scales = [0u8; 12];
                    scales.copy_from_slice(&ch[4..16]);
                    let mut qs = [0u8; 128];
                    qs.copy_from_slice(&ch[16..144]);
                    blocks.push(BlockQ4K {
                        d,
                        dmin,
                        scales,
                        qs,
                    });
                }
                Ok(Self::Q4K { rows, cols, blocks })
            }
            WeightFormat::Q6K if cols.is_multiple_of(QK_K) => {
                let bpr = cols / QK_K;
                let expected_blocks = rows * bpr;
                if bytes.len() != expected_blocks * 210 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "tensor {} Q6_K byte len {} != {}",
                        meta.name,
                        bytes.len(),
                        expected_blocks * 210
                    )));
                }
                let mut blocks = Vec::with_capacity(expected_blocks);
                for ch in bytes.as_chunks::<210>().0 {
                    let mut ql = [0u8; 128];
                    ql.copy_from_slice(&ch[0..128]);
                    let mut qh = [0u8; 64];
                    qh.copy_from_slice(&ch[128..192]);
                    let mut scales = [0i8; 16];
                    for (i, &b) in ch[192..208].iter().enumerate() {
                        scales[i] = b as i8;
                    }
                    let d = u16::from_le_bytes([ch[208], ch[209]]);
                    blocks.push(BlockQ6K { ql, qh, scales, d });
                }
                Ok(Self::Q6K { rows, cols, blocks })
            }
            WeightFormat::Nvfp4Gguf if cols.is_multiple_of(QK_NVFP4) => {
                let bpr = cols / QK_NVFP4;
                let expected_blocks = rows * bpr;
                if bytes.len() != expected_blocks * 36 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "tensor {} NVFP4 byte len {} != {}",
                        meta.name,
                        bytes.len(),
                        expected_blocks * 36
                    )));
                }
                let mut blocks = Vec::with_capacity(expected_blocks);
                for ch in bytes.as_chunks::<36>().0 {
                    let mut d = [0u8; 4];
                    d.copy_from_slice(&ch[0..4]);
                    let mut qs = [0u8; 32];
                    qs.copy_from_slice(&ch[4..36]);
                    blocks.push(BlockNvfp4Gguf { d, qs });
                }
                Ok(Self::Nvfp4 { rows, cols, blocks })
            }
            fmt => {
                let data = dequantize_tensor_to_f32(fmt, bytes, &meta.shape)?;
                if data.len() != rows * cols {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "tensor {} element count {} != {rows}x{cols}",
                        meta.name,
                        data.len()
                    )));
                }
                Ok(Self::F32 { rows, cols, data })
            }
        }
    }

    pub fn to_f32_vec(&self) -> Result<Vec<f32>, RuntimeError> {
        let rows = self.rows();
        let cols = self.cols();
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            self.gather_row(r, &mut out[r * cols..(r + 1) * cols])?;
        }
        Ok(out)
    }

    pub fn slice_rows(&self, start_row: usize, count: usize) -> Result<Self, RuntimeError> {
        let rows = self.rows();
        let cols = self.cols();
        if start_row.saturating_add(count) > rows {
            return Err(RuntimeError::InvalidArgument(format!(
                "slice_rows [{start_row}, {}) out of bounds for {rows} rows",
                start_row + count
            )));
        }
        match self {
            Self::F32 { data, .. } => Ok(Self::F32 {
                rows: count,
                cols,
                data: data[start_row * cols..(start_row + count) * cols].to_vec(),
            }),
            Self::F16 { data, .. } => Ok(Self::F16 {
                rows: count,
                cols,
                data: data[start_row * cols..(start_row + count) * cols].to_vec(),
            }),
            Self::Bf16 { data, .. } => Ok(Self::Bf16 {
                rows: count,
                cols,
                data: data[start_row * cols..(start_row + count) * cols].to_vec(),
            }),
            Self::Q8_0 { blocks, .. } => {
                let bpr = cols / QK_8_0;
                Ok(Self::Q8_0 {
                    rows: count,
                    cols,
                    blocks: blocks[start_row * bpr..(start_row + count) * bpr].to_vec(),
                })
            }
            Self::Q4K { blocks, .. } => {
                let bpr = cols / QK_K;
                Ok(Self::Q4K {
                    rows: count,
                    cols,
                    blocks: blocks[start_row * bpr..(start_row + count) * bpr].to_vec(),
                })
            }
            Self::Q6K { blocks, .. } => {
                let bpr = cols / QK_K;
                Ok(Self::Q6K {
                    rows: count,
                    cols,
                    blocks: blocks[start_row * bpr..(start_row + count) * bpr].to_vec(),
                })
            }
            Self::Nvfp4 { blocks, .. } => {
                let bpr = cols / QK_NVFP4;
                Ok(Self::Nvfp4 {
                    rows: count,
                    cols,
                    blocks: blocks[start_row * bpr..(start_row + count) * bpr].to_vec(),
                })
            }
        }
    }

    pub fn gather_row(&self, row: usize, out: &mut [f32]) -> Result<(), RuntimeError> {
        let rows = self.rows();
        let cols = self.cols();
        if row >= rows || out.len() < cols {
            return Err(RuntimeError::InvalidArgument(format!(
                "gather_row row={row} (rows={rows}) out_len={} (cols={cols})",
                out.len()
            )));
        }
        match self {
            Self::F32 { data, .. } => {
                out[..cols].copy_from_slice(&data[row * cols..(row + 1) * cols]);
            }
            Self::F16 { data, .. } => {
                for (dst, &bits) in out[..cols]
                    .iter_mut()
                    .zip(&data[row * cols..(row + 1) * cols])
                {
                    *dst = f16::from_bits(bits).to_f32();
                }
            }
            Self::Bf16 { data, .. } => {
                for (dst, &bits) in out[..cols]
                    .iter_mut()
                    .zip(&data[row * cols..(row + 1) * cols])
                {
                    *dst = bf16::from_bits(bits).to_f32();
                }
            }
            Self::Q8_0 { blocks, .. } => {
                let bpr = cols / QK_8_0;
                let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
                let mut tmp = [0.0f32; QK_8_0];
                for (bi, blk) in row_blocks.iter().enumerate() {
                    blk.dequantize_block(&mut tmp)?;
                    out[bi * QK_8_0..(bi + 1) * QK_8_0].copy_from_slice(&tmp);
                }
            }
            Self::Q4K { blocks, .. } => {
                let bpr = cols / QK_K;
                let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
                let mut tmp = [0.0f32; QK_K];
                for (bi, blk) in row_blocks.iter().enumerate() {
                    blk.dequantize_block(&mut tmp)?;
                    out[bi * QK_K..(bi + 1) * QK_K].copy_from_slice(&tmp);
                }
            }
            Self::Q6K { blocks, .. } => {
                let bpr = cols / QK_K;
                let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
                let mut tmp = [0.0f32; QK_K];
                for (bi, blk) in row_blocks.iter().enumerate() {
                    blk.dequantize_block(&mut tmp)?;
                    out[bi * QK_K..(bi + 1) * QK_K].copy_from_slice(&tmp);
                }
            }
            Self::Nvfp4 { blocks, .. } => {
                let bpr = cols / QK_NVFP4;
                let row_blocks = &blocks[row * bpr..(row + 1) * bpr];
                let mut tmp = [0.0f32; QK_NVFP4];
                for (bi, blk) in row_blocks.iter().enumerate() {
                    blk.dequantize_block(&mut tmp)?;
                    out[bi * QK_NVFP4..(bi + 1) * QK_NVFP4].copy_from_slice(&tmp);
                }
            }
        }
        Ok(())
    }

    pub fn matvec(
        &self,
        mm: &dyn QuantizedMatmul,
        x: &[f32],
        out: &mut [f32],
        scratch: &mut MatmulScratch,
    ) -> Result<(), RuntimeError> {
        let rows = self.rows();
        let cols = self.cols();
        if x.len() != cols || out.len() < rows {
            return Err(RuntimeError::InvalidArgument(format!(
                "matvec shape mismatch: matrix=({rows},{cols}), x={}, out={}",
                x.len(),
                out.len()
            )));
        }
        match self {
            Self::F32 { data, .. } => {
                for (r, dst) in out[..rows].iter_mut().enumerate() {
                    *dst = mm.dot_f32(&data[r * cols..(r + 1) * cols], x, scratch)?;
                }
            }
            Self::F16 { data, .. } => {
                let mut tmp = [0.0f32; 256];
                for (r, dst) in out[..rows].iter_mut().enumerate() {
                    let row = &data[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    let mut c = 0usize;
                    while c < cols {
                        let chunk = (cols - c).min(256);
                        for i in 0..chunk {
                            tmp[i] = f16::from_bits(row[c + i]).to_f32();
                        }
                        acc += mm.dot_f32(&tmp[..chunk], &x[c..c + chunk], scratch)?;
                        c += chunk;
                    }
                    *dst = acc;
                }
            }
            Self::Bf16 { data, .. } => {
                let mut tmp = [0.0f32; 256];
                for (r, dst) in out[..rows].iter_mut().enumerate() {
                    let row = &data[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    let mut c = 0usize;
                    while c < cols {
                        let chunk = (cols - c).min(256);
                        for i in 0..chunk {
                            tmp[i] = bf16::from_bits(row[c + i]).to_f32();
                        }
                        acc += mm.dot_f32(&tmp[..chunk], &x[c..c + chunk], scratch)?;
                        c += chunk;
                    }
                    *dst = acc;
                }
            }
            Self::Q8_0 { blocks, .. } => {
                let bpr = cols / QK_8_0;
                for (r, dst) in out[..rows].iter_mut().enumerate() {
                    *dst = mm.dot_q8_0_f32(&blocks[r * bpr..(r + 1) * bpr], x, scratch)?;
                }
            }
            Self::Q4K { blocks, .. } => {
                let bpr = cols / QK_K;
                quantize_row_q8k_into(x, &mut scratch.q8k_buf)?;
                let mut dummy = MatmulScratch::default();
                let q8_slice = &scratch.q8k_buf[..bpr];
                for (r, dst) in out[..rows].iter_mut().enumerate() {
                    *dst = mm.dot_q4k_q8k(&blocks[r * bpr..(r + 1) * bpr], q8_slice, &mut dummy)?;
                }
            }
            Self::Q6K { blocks, .. } => {
                let bpr = cols / QK_K;
                let mut tmp = [0.0f32; QK_K];
                for (r, dst) in out[..rows].iter_mut().enumerate() {
                    let row_blocks = &blocks[r * bpr..(r + 1) * bpr];
                    let mut acc = 0.0f32;
                    for (bi, blk) in row_blocks.iter().enumerate() {
                        blk.dequantize_block(&mut tmp)?;
                        acc += mm.dot_f32(&tmp, &x[bi * QK_K..(bi + 1) * QK_K], scratch)?;
                    }
                    *dst = acc;
                }
            }
            Self::Nvfp4 { blocks, .. } => {
                let bpr = cols / QK_NVFP4;
                for (r, dst) in out[..rows].iter_mut().enumerate() {
                    *dst = mm.dot_nvfp4_f32(&blocks[r * bpr..(r + 1) * bpr], x, scratch)?;
                }
            }
        }
        Ok(())
    }
}

struct AttentionWeights {
    q_proj: WeightMatrix,
    k_proj: WeightMatrix,
    v_proj: WeightMatrix,
    o_proj: WeightMatrix,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
}

struct GdnWeights {
    shape: GdnLayerShape,
    in_proj_qkv: WeightMatrix,
    in_proj_z: WeightMatrix,
    in_proj_b: WeightMatrix,
    in_proj_a: WeightMatrix,
    conv1d_w: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm_w: Vec<f32>,
    out_proj: WeightMatrix,
}

enum TokenMixerWeights {
    Attention(AttentionWeights),
    GatedDeltaNet(GdnWeights),
}

struct MlpExpert {
    gate: WeightMatrix,
    up: WeightMatrix,
    down: WeightMatrix,
}

enum FfnWeights {
    Dense(MlpExpert),
    Moe {
        router: WeightMatrix,
        experts: Vec<MlpExpert>,
        shared: Option<MlpExpert>,
        shared_gate: Option<Vec<f32>>,
    },
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    mixer: TokenMixerWeights,
    ffn: FfnWeights,
}

struct ModelWeights {
    embed: WeightMatrix,
    layers: Vec<LayerWeights>,
    output_norm: Vec<f32>,
    lm_head: WeightMatrix,
    max_cols: usize,
}

fn load_tensor_candidates(
    source: &dyn TensorSource,
    names: &[String],
) -> Result<(TensorMeta, WeightMatrix), RuntimeError> {
    for name in names {
        if let Some(meta) = source.tensor_meta(name) {
            let bytes = source.tensor_bytes(name)?;
            let mat = WeightMatrix::from_tensor(meta, bytes)?;
            return Ok((meta.clone(), mat));
        }
    }
    Err(RuntimeError::MissingTensor(names.join(" | ")))
}

fn try_load_tensor_candidates(
    source: &dyn TensorSource,
    names: &[String],
) -> Result<Option<(TensorMeta, WeightMatrix)>, RuntimeError> {
    for name in names {
        if let Some(meta) = source.tensor_meta(name) {
            let bytes = source.tensor_bytes(name)?;
            let mat = WeightMatrix::from_tensor(meta, bytes)?;
            return Ok(Some((meta.clone(), mat)));
        }
    }
    Ok(None)
}

fn load_f32_vec_candidates(
    source: &dyn TensorSource,
    names: &[String],
) -> Result<Vec<f32>, RuntimeError> {
    let (_, mat) = load_tensor_candidates(source, names)?;
    mat.to_f32_vec()
}

fn try_load_f32_vec_candidates(
    source: &dyn TensorSource,
    names: &[String],
) -> Result<Option<Vec<f32>>, RuntimeError> {
    let Some((_, mat)) = try_load_tensor_candidates(source, names)? else {
        return Ok(None);
    };
    Ok(Some(mat.to_f32_vec()?))
}

fn load_model_weights(
    source: &dyn TensorSource,
    cfg: &ModelConfig,
) -> Result<ModelWeights, RuntimeError> {
    let (_, embed) = load_tensor_candidates(
        source,
        &[
            "token_embd.weight".into(),
            "tok_embd.weight".into(),
            "model.embed_tokens.weight".into(),
        ],
    )?;
    let output_norm = load_f32_vec_candidates(
        source,
        &["output_norm.weight".into(), "model.norm.weight".into()],
    )?;
    let lm_head = match try_load_tensor_candidates(
        source,
        &["output.weight".into(), "lm_head.weight".into()],
    )? {
        Some((_, mat)) => mat,
        None if cfg.tie_word_embeddings
            || (embed.rows() == cfg.vocab_size as usize
                && embed.cols() == cfg.hidden_size as usize) =>
        {
            embed.clone()
        }
        None => {
            return Err(RuntimeError::MissingTensor(
                "output.weight | lm_head.weight".into(),
            ));
        }
    };

    let mut max_cols = embed.cols().max(lm_head.cols());
    let mut layers = Vec::with_capacity(cfg.num_layers as usize);
    let q_dim = (cfg.num_heads * cfg.head_dim) as usize;
    let kv_dim = (cfg.num_kv_heads * cfg.head_dim) as usize;

    for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
        let attn_norm = load_f32_vec_candidates(
            source,
            &[
                format!("blk.{l}.attn_norm.weight"),
                format!("model.layers.{l}.input_layernorm.weight"),
            ],
        )?;
        let ffn_norm = load_f32_vec_candidates(
            source,
            &[
                format!("blk.{l}.ffn_norm.weight"),
                format!("blk.{l}.post_attention_norm.weight"),
                format!("model.layers.{l}.post_attention_layernorm.weight"),
            ],
        )?;

        let mixer = match kind {
            LayerKind::FullAttention | LayerKind::SlidingWindowAttention { .. } => {
                let (q_proj, k_proj, v_proj) = if let Some((_, q_mat)) = try_load_tensor_candidates(
                    source,
                    &[
                        format!("blk.{l}.attn_q.weight"),
                        format!("model.layers.{l}.self_attn.q_proj.weight"),
                    ],
                )? {
                    let (_, k_mat) = load_tensor_candidates(
                        source,
                        &[
                            format!("blk.{l}.attn_k.weight"),
                            format!("model.layers.{l}.self_attn.k_proj.weight"),
                        ],
                    )?;
                    let (_, v_mat) = load_tensor_candidates(
                        source,
                        &[
                            format!("blk.{l}.attn_v.weight"),
                            format!("model.layers.{l}.self_attn.v_proj.weight"),
                        ],
                    )?;
                    (q_mat, k_mat, v_mat)
                } else {
                    let (_, fused) = load_tensor_candidates(
                        source,
                        &[
                            format!("blk.{l}.attn_qkv.weight"),
                            format!("model.layers.{l}.self_attn.qkv_proj.weight"),
                        ],
                    )?;
                    let q_mat = fused.slice_rows(0, q_dim)?;
                    let k_mat = fused.slice_rows(q_dim, kv_dim)?;
                    let v_mat = fused.slice_rows(q_dim + kv_dim, kv_dim)?;
                    (q_mat, k_mat, v_mat)
                };
                let (_, o_proj) = load_tensor_candidates(
                    source,
                    &[
                        format!("blk.{l}.attn_output.weight"),
                        format!("model.layers.{l}.self_attn.o_proj.weight"),
                    ],
                )?;
                let q_bias = try_load_f32_vec_candidates(
                    source,
                    &[
                        format!("blk.{l}.attn_q.bias"),
                        format!("model.layers.{l}.self_attn.q_proj.bias"),
                    ],
                )?;
                let k_bias = try_load_f32_vec_candidates(
                    source,
                    &[
                        format!("blk.{l}.attn_k.bias"),
                        format!("model.layers.{l}.self_attn.k_proj.bias"),
                    ],
                )?;
                let v_bias = try_load_f32_vec_candidates(
                    source,
                    &[
                        format!("blk.{l}.attn_v.bias"),
                        format!("model.layers.{l}.self_attn.v_proj.bias"),
                    ],
                )?;
                let q_norm = try_load_f32_vec_candidates(
                    source,
                    &[
                        format!("blk.{l}.attn_q_norm.weight"),
                        format!("model.layers.{l}.self_attn.q_norm.weight"),
                    ],
                )?;
                let k_norm = try_load_f32_vec_candidates(
                    source,
                    &[
                        format!("blk.{l}.attn_k_norm.weight"),
                        format!("model.layers.{l}.self_attn.k_norm.weight"),
                    ],
                )?;
                max_cols = max_cols
                    .max(q_proj.cols())
                    .max(k_proj.cols())
                    .max(v_proj.cols())
                    .max(o_proj.cols());
                TokenMixerWeights::Attention(AttentionWeights {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_bias,
                    k_bias,
                    v_bias,
                    q_norm,
                    k_norm,
                })
            }
            LayerKind::GatedDeltaNet { .. } => {
                let shape = GdnLayerShape::from_layer_kind(l, kind)
                    .ok_or_else(|| RuntimeError::InvalidPlan("invalid GDN layer kind".into()))?;
                let v_dim = shape.value_heads * shape.state_dim;
                let (in_proj_qkv, in_proj_z) = if let Some((_, qkv)) = try_load_tensor_candidates(
                    source,
                    &[
                        format!("blk.{l}.attn_qkv.weight"),
                        format!("blk.{l}.ssm_in.weight"),
                        format!("model.layers.{l}.linear_attn.in_proj_qkv.weight"),
                    ],
                )? {
                    let (_, z) = load_tensor_candidates(
                        source,
                        &[
                            format!("blk.{l}.attn_gate.weight"),
                            format!("model.layers.{l}.linear_attn.in_proj_z.weight"),
                        ],
                    )?;
                    (qkv, z)
                } else {
                    let (_, qkvz) = load_tensor_candidates(
                        source,
                        &[format!("model.layers.{l}.linear_attn.in_proj_qkvz.weight")],
                    )?;
                    let qkv = qkvz.slice_rows(0, shape.conv_channels)?;
                    let z = qkvz.slice_rows(shape.conv_channels, v_dim)?;
                    (qkv, z)
                };
                let (in_proj_b, in_proj_a) = if let Some((_, ba)) = try_load_tensor_candidates(
                    source,
                    &[
                        format!("blk.{l}.ssm_ba.weight"),
                        format!("model.layers.{l}.linear_attn.in_proj_ba.weight"),
                    ],
                )? {
                    (
                        ba.slice_rows(0, shape.value_heads)?,
                        ba.slice_rows(shape.value_heads, shape.value_heads)?,
                    )
                } else {
                    let (_, b) = load_tensor_candidates(
                        source,
                        &[
                            format!("blk.{l}.ssm_beta.weight"),
                            format!("model.layers.{l}.linear_attn.in_proj_b.weight"),
                        ],
                    )?;
                    let (_, a) = load_tensor_candidates(
                        source,
                        &[
                            format!("blk.{l}.ssm_alpha.weight"),
                            format!("model.layers.{l}.linear_attn.in_proj_a.weight"),
                        ],
                    )?;
                    (b, a)
                };
                let conv1d_w = load_f32_vec_candidates(
                    source,
                    &[
                        format!("blk.{l}.ssm_conv1d.weight"),
                        format!("model.layers.{l}.linear_attn.conv1d.weight"),
                    ],
                )?;
                let a_log = load_f32_vec_candidates(
                    source,
                    &[
                        format!("blk.{l}.ssm_a"),
                        format!("model.layers.{l}.linear_attn.a_log"),
                    ],
                )?;
                let dt_bias = load_f32_vec_candidates(
                    source,
                    &[
                        format!("blk.{l}.ssm_dt.bias"),
                        format!("model.layers.{l}.linear_attn.dt_bias"),
                    ],
                )?;
                let norm_w = load_f32_vec_candidates(
                    source,
                    &[
                        format!("blk.{l}.ssm_norm.weight"),
                        format!("model.layers.{l}.linear_attn.norm.weight"),
                    ],
                )?;
                let (_, out_proj) = load_tensor_candidates(
                    source,
                    &[
                        format!("blk.{l}.ssm_out.weight"),
                        format!("model.layers.{l}.linear_attn.out_proj.weight"),
                    ],
                )?;
                max_cols = max_cols
                    .max(in_proj_qkv.cols())
                    .max(in_proj_z.cols())
                    .max(out_proj.cols());
                TokenMixerWeights::GatedDeltaNet(GdnWeights {
                    shape,
                    in_proj_qkv,
                    in_proj_z,
                    in_proj_b,
                    in_proj_a,
                    conv1d_w,
                    a_log,
                    dt_bias,
                    norm_w,
                    out_proj,
                })
            }
        };

        let ffn = if let Some(moe) = &cfg.moe {
            let (_, router) = load_tensor_candidates(
                source,
                &[
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    format!("model.layers.{l}.mlp.gate.weight"),
                ],
            )?;
            let ne = moe.num_experts as usize;
            let mut experts = Vec::with_capacity(ne);
            let first_per_exp = try_load_tensor_candidates(
                source,
                &[
                    format!("blk.{l}.ffn_gate.0.weight"),
                    format!("model.layers.{l}.mlp.experts.0.gate_proj.weight"),
                ],
            )?;
            if let Some((_, g0)) = first_per_exp {
                let (_, u0) = load_tensor_candidates(
                    source,
                    &[
                        format!("blk.{l}.ffn_up.0.weight"),
                        format!("model.layers.{l}.mlp.experts.0.up_proj.weight"),
                    ],
                )?;
                let (_, d0) = load_tensor_candidates(
                    source,
                    &[
                        format!("blk.{l}.ffn_down.0.weight"),
                        format!("model.layers.{l}.mlp.experts.0.down_proj.weight"),
                    ],
                )?;
                max_cols = max_cols.max(g0.cols()).max(d0.cols());
                experts.push(MlpExpert {
                    gate: g0,
                    up: u0,
                    down: d0,
                });
                for e in 1..ne {
                    let (_, ge) = load_tensor_candidates(
                        source,
                        &[
                            format!("blk.{l}.ffn_gate.{e}.weight"),
                            format!("model.layers.{l}.mlp.experts.{e}.gate_proj.weight"),
                        ],
                    )?;
                    let (_, ue) = load_tensor_candidates(
                        source,
                        &[
                            format!("blk.{l}.ffn_up.{e}.weight"),
                            format!("model.layers.{l}.mlp.experts.{e}.up_proj.weight"),
                        ],
                    )?;
                    let (_, de) = load_tensor_candidates(
                        source,
                        &[
                            format!("blk.{l}.ffn_down.{e}.weight"),
                            format!("model.layers.{l}.mlp.experts.{e}.down_proj.weight"),
                        ],
                    )?;
                    max_cols = max_cols.max(ge.cols()).max(de.cols());
                    experts.push(MlpExpert {
                        gate: ge,
                        up: ue,
                        down: de,
                    });
                }
            } else {
                let (_, g_all) =
                    load_tensor_candidates(source, &[format!("blk.{l}.ffn_gate_exps.weight")])?;
                let (_, u_all) =
                    load_tensor_candidates(source, &[format!("blk.{l}.ffn_up_exps.weight")])?;
                let (_, d_all) =
                    load_tensor_candidates(source, &[format!("blk.{l}.ffn_down_exps.weight")])?;
                let inter = moe.moe_intermediate_size as usize;
                let h = cfg.hidden_size as usize;
                max_cols = max_cols.max(h).max(inter);
                for e in 0..ne {
                    experts.push(MlpExpert {
                        gate: g_all.slice_rows(e * inter, inter)?,
                        up: u_all.slice_rows(e * inter, inter)?,
                        down: d_all.slice_rows(e * h, h)?,
                    });
                }
            }

            let shared = if let Some((_, sg)) = try_load_tensor_candidates(
                source,
                &[
                    format!("blk.{l}.ffn_gate_shexp.weight"),
                    format!("model.layers.{l}.mlp.shared_expert.gate_proj.weight"),
                ],
            )? {
                let (_, su) = load_tensor_candidates(
                    source,
                    &[
                        format!("blk.{l}.ffn_up_shexp.weight"),
                        format!("model.layers.{l}.mlp.shared_expert.up_proj.weight"),
                    ],
                )?;
                let (_, sd) = load_tensor_candidates(
                    source,
                    &[
                        format!("blk.{l}.ffn_down_shexp.weight"),
                        format!("model.layers.{l}.mlp.shared_expert.down_proj.weight"),
                    ],
                )?;
                max_cols = max_cols.max(sg.cols()).max(sd.cols());
                Some(MlpExpert {
                    gate: sg,
                    up: su,
                    down: sd,
                })
            } else {
                None
            };
            let shared_gate = try_load_f32_vec_candidates(
                source,
                &[
                    format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                    format!("model.layers.{l}.mlp.shared_expert_gate.weight"),
                ],
            )?;
            max_cols = max_cols.max(router.cols());
            FfnWeights::Moe {
                router,
                experts,
                shared,
                shared_gate,
            }
        } else {
            let (_, gate) = load_tensor_candidates(
                source,
                &[
                    format!("blk.{l}.ffn_gate.weight"),
                    format!("model.layers.{l}.mlp.gate_proj.weight"),
                ],
            )?;
            let (_, up) = load_tensor_candidates(
                source,
                &[
                    format!("blk.{l}.ffn_up.weight"),
                    format!("model.layers.{l}.mlp.up_proj.weight"),
                ],
            )?;
            let (_, down) = load_tensor_candidates(
                source,
                &[
                    format!("blk.{l}.ffn_down.weight"),
                    format!("model.layers.{l}.mlp.down_proj.weight"),
                ],
            )?;
            max_cols = max_cols.max(gate.cols()).max(down.cols());
            FfnWeights::Dense(MlpExpert { gate, up, down })
        };

        layers.push(LayerWeights {
            attn_norm,
            ffn_norm,
            mixer,
            ffn,
        });
    }

    Ok(ModelWeights {
        embed,
        layers,
        output_norm,
        lm_head,
        max_cols,
    })
}

struct DecodeWorkBuffers {
    x: Vec<f32>,
    res: Vec<f32>,
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_heads: Vec<f32>,
    attn_out: Vec<f32>,
    attn_scores: Vec<f32>,
    mlp_gate: Vec<f32>,
    mlp_up: Vec<f32>,
    mlp_out: Vec<f32>,
    moe_acc: Vec<f32>,
    router_logits: Vec<f32>,
    router_probs: Vec<f32>,
    topk_experts: Vec<(usize, f32)>,
    gdn_qkv: Vec<f32>,
    gdn_z: Vec<f32>,
    gdn_b: Vec<f32>,
    gdn_a: Vec<f32>,
    gdn_conv_act: Vec<f32>,
    gdn_y: Vec<f32>,
    gdn_q_norm: Vec<f32>,
    gdn_k_norm: Vec<f32>,
    gdn_v_pred: Vec<f32>,
    mm_scratch: MatmulScratch,
}

impl DecodeWorkBuffers {
    fn new(cfg: &ModelConfig, max_cols: usize, max_score_len: usize) -> Self {
        let hidden = cfg.hidden_size as usize;
        let q_dim = (cfg.num_heads * cfg.head_dim) as usize;
        let kv_dim = (cfg.num_kv_heads * cfg.head_dim) as usize;
        let moe_inter = cfg
            .moe
            .as_ref()
            .map(|m| {
                m.moe_intermediate_size
                    .max(m.shared_expert_intermediate_size.unwrap_or(0))
            })
            .unwrap_or(0) as usize;
        let max_inter = (cfg.intermediate_size as usize).max(moe_inter).max(1);
        let num_experts = cfg.moe.as_ref().map(|m| m.num_experts as usize).unwrap_or(0);
        let topk = cfg
            .moe
            .as_ref()
            .map(|m| m.num_experts_per_tok as usize)
            .unwrap_or(0);

        let mut max_conv_ch = 0usize;
        let mut max_v_dim = 0usize;
        let mut max_vh = 0usize;
        let mut max_sd = 0usize;
        for &kind in &cfg.layer_kinds {
            if let Some(shape) = GdnLayerShape::from_layer_kind(0, kind) {
                max_conv_ch = max_conv_ch.max(shape.conv_channels);
                max_v_dim = max_v_dim.max(shape.value_heads * shape.state_dim);
                max_vh = max_vh.max(shape.value_heads);
                max_sd = max_sd.max(shape.state_dim);
            }
        }

        let mut mm_scratch = MatmulScratch::default();
        mm_scratch.q8k_buf.reserve(max_cols.div_ceil(QK_K).max(1));
        mm_scratch.f32_buf.reserve(max_cols.max(1));

        Self {
            x: vec![0.0; hidden],
            res: vec![0.0; hidden],
            normed: vec![0.0; hidden],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn_heads: vec![0.0; q_dim],
            attn_out: vec![0.0; hidden],
            attn_scores: vec![0.0; max_score_len.max(1)],
            mlp_gate: vec![0.0; max_inter],
            mlp_up: vec![0.0; max_inter],
            mlp_out: vec![0.0; hidden],
            moe_acc: vec![0.0; hidden],
            router_logits: vec![0.0; num_experts],
            router_probs: vec![0.0; num_experts],
            topk_experts: vec![(0, 0.0); topk],
            gdn_qkv: vec![0.0; max_conv_ch],
            gdn_z: vec![0.0; max_v_dim],
            gdn_b: vec![0.0; max_vh],
            gdn_a: vec![0.0; max_vh],
            gdn_conv_act: vec![0.0; max_conv_ch],
            gdn_y: vec![0.0; max_v_dim],
            gdn_q_norm: vec![0.0; max_sd],
            gdn_k_norm: vec![0.0; max_sd],
            gdn_v_pred: vec![0.0; max_sd],
            mm_scratch,
        }
    }
}

enum StateTarget<'a> {
    Pool {
        pool: &'a mut HybridStatePool,
        slot: usize,
    },
    Throwaway {
        kv_layer_map: &'a [Option<usize>],
        gdn_layer_map: &'a [Option<usize>],
        gdn_shapes: &'a [GdnLayerShape],
        conv_offsets: &'a [usize],
        s_offsets: &'a [usize],
        k_buf: &'a mut [f32],
        v_buf: &'a mut [f32],
        kv_stride: usize,
        kv_dim: usize,
        head_dim: usize,
        gdn_conv: &'a mut [f32],
        gdn_s: &'a mut [f32],
    },
}

fn rms_norm_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut sum_sq = 0.0f64;
    for &val in x {
        let vf = val as f64;
        sum_sq += vf * vf;
    }
    let inv_rms = (sum_sq / (x.len() as f64) + eps as f64).sqrt().recip() as f32;
    for ((dst, &xi), &wi) in out.iter_mut().zip(x).zip(w) {
        *dst = xi * inv_rms * wi;
    }
}

fn rms_norm_head_inplace(head: &mut [f32], w: &[f32], eps: f32) {
    let mut sum_sq = 0.0f64;
    for &val in head.iter() {
        let vf = val as f64;
        sum_sq += vf * vf;
    }
    let inv_rms = (sum_sq / (head.len() as f64) + eps as f64).sqrt().recip() as f32;
    for (dst, &wi) in head.iter_mut().zip(w) {
        *dst = *dst * inv_rms * wi;
    }
}

#[derive(Clone, Copy)]
struct RopeCache<'a> {
    cos: &'a [f32],
    sin: &'a [f32],
    precomputed_len: usize,
    theta: f32,
}

fn apply_rope_heads(
    vecs: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    rope: RopeCache<'_>,
    rope_neox: bool,
) {
    let half_d = head_dim / 2;
    for h in 0..num_heads {
        let hv = &mut vecs[h * head_dim..(h + 1) * head_dim];
        for i in 0..half_d {
            let (c, s) = if pos < rope.precomputed_len {
                let idx = pos * half_d + i;
                (rope.cos[idx], rope.sin[idx])
            } else {
                let freq = rope.theta.powf(-2.0 * (i as f32) / (head_dim as f32));
                let angle = (pos as f32) * freq;
                (angle.cos(), angle.sin())
            };
            let (idx0, idx1) = if rope_neox {
                (i, i + half_d)
            } else {
                (2 * i, 2 * i + 1)
            };
            let x0 = hv[idx0];
            let x1 = hv[idx1];
            hv[idx0] = x0 * c - x1 * s;
            hv[idx1] = x0 * s + x1 * c;
        }
    }
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn run_swiglu_expert(
    expert: &MlpExpert,
    mm: &dyn QuantizedMatmul,
    work: &mut DecodeWorkBuffers,
) -> Result<(), RuntimeError> {
    let inter = expert.gate.rows();
    expert
        .gate
        .matvec(mm, &work.normed, &mut work.mlp_gate[..inter], &mut work.mm_scratch)?;
    expert
        .up
        .matvec(mm, &work.normed, &mut work.mlp_up[..inter], &mut work.mm_scratch)?;
    for i in 0..inter {
        work.mlp_gate[i] = silu_f32(work.mlp_gate[i]) * work.mlp_up[i];
    }
    expert
        .down
        .matvec(mm, &work.mlp_gate[..inter], &mut work.mlp_out, &mut work.mm_scratch)
}

#[allow(clippy::too_many_arguments)]
fn run_token_forward(
    cfg: &ModelConfig,
    weights: &ModelWeights,
    mm: &dyn QuantizedMatmul,
    rope_cos: &[f32],
    rope_sin: &[f32],
    precomputed_rope: usize,
    layer_tap: Option<&LayerTap>,
    token: u32,
    pos: usize,
    state: &mut StateTarget<'_>,
    work: &mut DecodeWorkBuffers,
    out_hidden: Option<&mut [f32]>,
    out_logits: Option<&mut [f32]>,
) -> Result<(), RuntimeError> {
    let tok_idx = token as usize;
    if tok_idx >= cfg.vocab_size as usize {
        return Err(RuntimeError::InvalidArgument(format!(
            "token {token} >= vocab_size {}",
            cfg.vocab_size
        )));
    }
    let hidden = cfg.hidden_size as usize;
    weights.embed.gather_row(tok_idx, &mut work.x[..hidden])?;
    let q_dim = (cfg.num_heads * cfg.head_dim) as usize;
    let kv_dim = (cfg.num_kv_heads * cfg.head_dim) as usize;
    let head_dim = cfg.head_dim as usize;
    let num_heads = cfg.num_heads as usize;
    let num_kv_heads = cfg.num_kv_heads as usize;
    let gqa_group = num_heads / num_kv_heads.max(1);
    let attn_scale = (head_dim as f32).sqrt().recip();

    for (l, lw) in weights.layers.iter().enumerate() {
        work.res.copy_from_slice(&work.x);
        rms_norm_into(&work.x, &lw.attn_norm, cfg.rms_norm_eps, &mut work.normed);

        match &lw.mixer {
            TokenMixerWeights::Attention(attn) => {
                attn.q_proj
                    .matvec(mm, &work.normed, &mut work.q[..q_dim], &mut work.mm_scratch)?;
                attn.k_proj
                    .matvec(mm, &work.normed, &mut work.k[..kv_dim], &mut work.mm_scratch)?;
                attn.v_proj
                    .matvec(mm, &work.normed, &mut work.v[..kv_dim], &mut work.mm_scratch)?;
                if let Some(qb) = &attn.q_bias {
                    for (d, &b) in work.q[..q_dim].iter_mut().zip(qb) {
                        *d += b;
                    }
                }
                if let Some(kb) = &attn.k_bias {
                    for (d, &b) in work.k[..kv_dim].iter_mut().zip(kb) {
                        *d += b;
                    }
                }
                if let Some(vb) = &attn.v_bias {
                    for (d, &b) in work.v[..kv_dim].iter_mut().zip(vb) {
                        *d += b;
                    }
                }
                if let Some(qn) = &attn.q_norm {
                    for h in 0..num_heads {
                        rms_norm_head_inplace(
                            &mut work.q[h * head_dim..(h + 1) * head_dim],
                            qn,
                            cfg.rms_norm_eps,
                        );
                    }
                }
                if let Some(kn) = &attn.k_norm {
                    for h in 0..num_kv_heads {
                        rms_norm_head_inplace(
                            &mut work.k[h * head_dim..(h + 1) * head_dim],
                            kn,
                            cfg.rms_norm_eps,
                        );
                    }
                }
                let rope = RopeCache {
                    cos: rope_cos,
                    sin: rope_sin,
                    precomputed_len: precomputed_rope,
                    theta: cfg.rope_theta,
                };
                apply_rope_heads(&mut work.q[..q_dim], num_heads, head_dim, pos, rope, cfg.rope_neox);
                apply_rope_heads(&mut work.k[..kv_dim], num_kv_heads, head_dim, pos, rope, cfg.rope_neox);

                let window = match cfg.layer_kinds[l] {
                    LayerKind::SlidingWindowAttention { window } => window as usize,
                    _ => 0,
                };
                let start_pos = if window > 0 {
                    (pos + 1).saturating_sub(window)
                } else {
                    0
                };
                let hist_len = pos - start_pos + 1;
                if hist_len > work.attn_scores.len() {
                    return Err(RuntimeError::StateError(format!(
                        "sequence length {} exceeds pre-allocated attn_scores {}",
                        hist_len,
                        work.attn_scores.len()
                    )));
                }

                match state {
                    StateTarget::Pool { pool, slot } => {
                        let kv_layer = pool.kv_layer_index(l).ok_or_else(|| {
                            RuntimeError::InvalidPlan(format!("layer {l} missing KV slot"))
                        })?;
                        pool.write_kv(*slot, kv_layer, pos, &work.k[..kv_dim], &work.v[..kv_dim])?;
                        for qh in 0..num_heads {
                            let kvh = qh / gqa_group;
                            let q_vec = &work.q[qh * head_dim..(qh + 1) * head_dim];
                            let mut max_score = f32::NEG_INFINITY;
                            for (si, t) in (start_pos..=pos).enumerate() {
                                let (k_t, _) = pool.read_kv_head(*slot, kv_layer, t, kvh)?;
                                let score = mm.dot_f32(q_vec, k_t, &mut work.mm_scratch)? * attn_scale;
                                work.attn_scores[si] = score;
                                if score > max_score {
                                    max_score = score;
                                }
                            }
                            let mut sum_exp = 0.0f64;
                            for s in &mut work.attn_scores[..hist_len] {
                                let e = ((*s - max_score) as f64).exp();
                                *s = e as f32;
                                sum_exp += e;
                            }
                            let inv_sum = (1.0 / sum_exp.max(1e-30)) as f32;
                            let out_h = &mut work.attn_heads[qh * head_dim..(qh + 1) * head_dim];
                            out_h.fill(0.0);
                            for (si, t) in (start_pos..=pos).enumerate() {
                                let p = work.attn_scores[si] * inv_sum;
                                let (_, v_t) = pool.read_kv_head(*slot, kv_layer, t, kvh)?;
                                for (dst, &vt) in out_h.iter_mut().zip(v_t) {
                                    *dst += p * vt;
                                }
                            }
                        }
                    }
                    StateTarget::Throwaway {
                        kv_layer_map,
                        k_buf,
                        v_buf,
                        kv_stride,
                        kv_dim: s_kv_dim,
                        head_dim: s_head_dim,
                        ..
                    } => {
                        let kv_layer = kv_layer_map[l].ok_or_else(|| {
                            RuntimeError::InvalidPlan(format!("layer {l} missing KV map"))
                        })?;
                        let write_off = kv_layer * (*kv_stride) + pos * (*s_kv_dim);
                        k_buf[write_off..write_off + *s_kv_dim]
                            .copy_from_slice(&work.k[..*s_kv_dim]);
                        v_buf[write_off..write_off + *s_kv_dim]
                            .copy_from_slice(&work.v[..*s_kv_dim]);

                        for qh in 0..num_heads {
                            let kvh = qh / gqa_group;
                            let q_vec = &work.q[qh * head_dim..(qh + 1) * head_dim];
                            let mut max_score = f32::NEG_INFINITY;
                            for (si, t) in (start_pos..=pos).enumerate() {
                                let off = kv_layer * (*kv_stride) + t * (*s_kv_dim) + kvh * (*s_head_dim);
                                let k_t = &k_buf[off..off + *s_head_dim];
                                let score = mm.dot_f32(q_vec, k_t, &mut work.mm_scratch)? * attn_scale;
                                work.attn_scores[si] = score;
                                if score > max_score {
                                    max_score = score;
                                }
                            }
                            let mut sum_exp = 0.0f64;
                            for s in &mut work.attn_scores[..hist_len] {
                                let e = ((*s - max_score) as f64).exp();
                                *s = e as f32;
                                sum_exp += e;
                            }
                            let inv_sum = (1.0 / sum_exp.max(1e-30)) as f32;
                            let out_h = &mut work.attn_heads[qh * head_dim..(qh + 1) * head_dim];
                            out_h.fill(0.0);
                            for (si, t) in (start_pos..=pos).enumerate() {
                                let p = work.attn_scores[si] * inv_sum;
                                let off = kv_layer * (*kv_stride) + t * (*s_kv_dim) + kvh * (*s_head_dim);
                                let v_t = &v_buf[off..off + *s_head_dim];
                                for (dst, &vt) in out_h.iter_mut().zip(v_t) {
                                    *dst += p * vt;
                                }
                            }
                        }
                    }
                }

                attn.o_proj
                    .matvec(mm, &work.attn_heads[..q_dim], &mut work.attn_out, &mut work.mm_scratch)?;
            }
            TokenMixerWeights::GatedDeltaNet(gdn) => {
                let sh = gdn.shape;
                let v_dim = sh.value_heads * sh.state_dim;
                let qk_dim = sh.qk_heads * sh.state_dim;
                let conv_ch = sh.conv_channels;
                gdn.in_proj_qkv.matvec(
                    mm,
                    &work.normed,
                    &mut work.gdn_qkv[..conv_ch],
                    &mut work.mm_scratch,
                )?;
                gdn.in_proj_z.matvec(
                    mm,
                    &work.normed,
                    &mut work.gdn_z[..v_dim],
                    &mut work.mm_scratch,
                )?;
                gdn.in_proj_b.matvec(
                    mm,
                    &work.normed,
                    &mut work.gdn_b[..sh.value_heads],
                    &mut work.mm_scratch,
                )?;
                gdn.in_proj_a.matvec(
                    mm,
                    &work.normed,
                    &mut work.gdn_a[..sh.value_heads],
                    &mut work.mm_scratch,
                )?;

                let (conv_state, s_state) = match state {
                    StateTarget::Pool { pool, slot } => {
                        let g_idx = pool.gdn_layer_index(l).ok_or_else(|| {
                            RuntimeError::InvalidPlan(format!("layer {l} missing GDN slot"))
                        })?;
                        pool.gdn_state_slices_mut(*slot, g_idx)?
                    }
                    StateTarget::Throwaway {
                        gdn_layer_map,
                        gdn_shapes,
                        conv_offsets,
                        s_offsets,
                        gdn_conv,
                        gdn_s,
                        ..
                    } => {
                        let g_idx = gdn_layer_map[l].ok_or_else(|| {
                            RuntimeError::InvalidPlan(format!("layer {l} missing GDN map"))
                        })?;
                        let c_off = conv_offsets[g_idx];
                        let s_off = s_offsets[g_idx];
                        let gsh = gdn_shapes[g_idx];
                        (
                            &mut gdn_conv[c_off..c_off + gsh.conv_elems],
                            &mut gdn_s[s_off..s_off + gsh.s_elems],
                        )
                    }
                };

                let k_dim = sh.conv_width + 1;
                for ch in 0..conv_ch {
                    let c_base = ch * sh.conv_width;
                    let w_base = ch * k_dim;
                    let mut conv_val = 0.0f32;
                    for tap in 0..sh.conv_width {
                        conv_val += conv_state[c_base + tap] * gdn.conv1d_w[w_base + tap];
                    }
                    conv_val += work.gdn_qkv[ch] * gdn.conv1d_w[w_base + sh.conv_width];
                    for tap in 0..sh.conv_width.saturating_sub(1) {
                        conv_state[c_base + tap] = conv_state[c_base + tap + 1];
                    }
                    if sh.conv_width > 0 {
                        conv_state[c_base + sh.conv_width - 1] = work.gdn_qkv[ch];
                    }
                    work.gdn_conv_act[ch] = silu_f32(conv_val);
                }

                let q_all = &work.gdn_conv_act[0..qk_dim];
                let k_all = &work.gdn_conv_act[qk_dim..2 * qk_dim];
                let v_all = &work.gdn_conv_act[2 * qk_dim..2 * qk_dim + v_dim];
                let d = sh.state_dim;
                let group_size = sh.value_heads / sh.qk_heads;
                let q_scale = (d as f32).sqrt().recip();

                for vh in 0..sh.value_heads {
                    let kh = vh / group_size;
                    let beta = 1.0f32 / (1.0 + (-work.gdn_b[vh]).exp());
                    let sp_in = work.gdn_a[vh] + gdn.dt_bias[vh];
                    let softplus = if sp_in > 20.0 {
                        sp_in
                    } else {
                        (1.0 + sp_in.exp()).ln()
                    };
                    let decay = (-gdn.a_log[vh].exp() * softplus).exp().clamp(0.0, 1.0);

                    ReplaySsm::l2_norm_into(&q_all[kh * d..(kh + 1) * d], &mut work.gdn_q_norm[..d]);
                    for qv in &mut work.gdn_q_norm[..d] {
                        *qv *= q_scale;
                    }
                    ReplaySsm::l2_norm_into(&k_all[kh * d..(kh + 1) * d], &mut work.gdn_k_norm[..d]);

                    let s_head = &mut s_state[vh * d * d..(vh + 1) * d * d];
                    for i in 0..d {
                        let row = &s_head[i * d..(i + 1) * d];
                        let mut pred = 0.0f32;
                        for j in 0..d {
                            pred += (decay * row[j]) * work.gdn_k_norm[j];
                        }
                        work.gdn_v_pred[i] = pred;
                    }

                    let v_h = &v_all[vh * d..(vh + 1) * d];
                    let y_h = &mut work.gdn_y[vh * d..(vh + 1) * d];
                    for i in 0..d {
                        let dl = beta * (v_h[i] - work.gdn_v_pred[i]);
                        let row = &mut s_head[i * d..(i + 1) * d];
                        let mut y_acc = 0.0f32;
                        for j in 0..d {
                            let next_s = decay * row[j] + dl * work.gdn_k_norm[j];
                            row[j] = next_s;
                            y_acc += next_s * work.gdn_q_norm[j];
                        }
                        y_h[i] = y_acc;
                    }

                    let mut sum_sq = 0.0f64;
                    for &yv in y_h.iter() {
                        sum_sq += (yv as f64) * (yv as f64);
                    }
                    let inv_rms =
                        (sum_sq / (d as f64) + cfg.rms_norm_eps as f64).sqrt().recip() as f32;
                    for i in 0..d {
                        let nw = if gdn.norm_w.len() == v_dim {
                            gdn.norm_w[vh * d + i]
                        } else {
                            gdn.norm_w[i % gdn.norm_w.len()]
                        };
                        y_h[i] = y_h[i] * inv_rms * nw * silu_f32(work.gdn_z[vh * d + i]);
                    }
                }

                gdn.out_proj
                    .matvec(mm, &work.gdn_y[..v_dim], &mut work.attn_out, &mut work.mm_scratch)?;
            }
        }

        for i in 0..hidden {
            work.x[i] = work.res[i] + work.attn_out[i];
        }
        work.res.copy_from_slice(&work.x);
        rms_norm_into(&work.x, &lw.ffn_norm, cfg.rms_norm_eps, &mut work.normed);

        match &lw.ffn {
            FfnWeights::Dense(expert) => {
                run_swiglu_expert(expert, mm, work)?;
            }
            FfnWeights::Moe {
                router,
                experts,
                shared,
                shared_gate,
            } => {
                let moe_cfg = cfg.moe.as_ref().ok_or_else(|| {
                    RuntimeError::InvalidPlan("MoE weights present without MoeConfig".into())
                })?;
                let ne = experts.len();
                let topk = (moe_cfg.num_experts_per_tok as usize).min(ne);
                router.matvec(
                    mm,
                    &work.normed,
                    &mut work.router_logits[..ne],
                    &mut work.mm_scratch,
                )?;
                let max_r = work.router_logits[..ne]
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut sum_e = 0.0f64;
                for i in 0..ne {
                    let e = ((work.router_logits[i] - max_r) as f64).exp();
                    work.router_probs[i] = e as f32;
                    sum_e += e;
                }
                let inv_r = (1.0 / sum_e.max(1e-30)) as f32;
                for p in &mut work.router_probs[..ne] {
                    *p *= inv_r;
                }

                for k_slot in 0..topk {
                    let mut best_idx = 0usize;
                    let mut best_p = f32::NEG_INFINITY;
                    for (cand, &p) in work.router_probs[..ne].iter().enumerate() {
                        let already = work.topk_experts[..k_slot]
                            .iter()
                            .any(|&(picked, _)| picked == cand);
                        if !already && p > best_p {
                            best_p = p;
                            best_idx = cand;
                        }
                    }
                    work.topk_experts[k_slot] = (best_idx, best_p);
                }

                if moe_cfg.norm_topk_prob && topk > 0 {
                    let sum_top: f32 = work.topk_experts[..topk].iter().map(|&(_, w)| w).sum();
                    if sum_top > 0.0 {
                        let inv_top = 1.0 / sum_top;
                        for entry in &mut work.topk_experts[..topk] {
                            entry.1 *= inv_top;
                        }
                    }
                }

                work.moe_acc.fill(0.0);
                for k_slot in 0..topk {
                    let (eid, weight) = work.topk_experts[k_slot];
                    run_swiglu_expert(&experts[eid], mm, work)?;
                    for i in 0..hidden {
                        work.moe_acc[i] += weight * work.mlp_out[i];
                    }
                }

                if let Some(sh_exp) = shared {
                    run_swiglu_expert(sh_exp, mm, work)?;
                    let gate_scale = if let Some(sg_w) = shared_gate {
                        let g_dot = mm.dot_f32(sg_w, &work.normed, &mut work.mm_scratch)?;
                        1.0f32 / (1.0 + (-g_dot).exp())
                    } else {
                        1.0f32
                    };
                    for i in 0..hidden {
                        work.moe_acc[i] += gate_scale * work.mlp_out[i];
                    }
                }
                work.mlp_out.copy_from_slice(&work.moe_acc);
            }
        }

        for i in 0..hidden {
            work.x[i] = work.res[i] + work.mlp_out[i];
        }
        if let Some(tap) = layer_tap
            && tap.is_enabled()
        {
            match l {
                0 => tap.emit("layer.0", &work.x[..hidden]),
                1 => tap.emit("layer.1", &work.x[..hidden]),
                2 => tap.emit("layer.2", &work.x[..hidden]),
                3 => tap.emit("layer.3", &work.x[..hidden]),
                _ => tap.emit("layer.n", &work.x[..hidden]),
            }
        }
    }

    rms_norm_into(&work.x, &weights.output_norm, cfg.rms_norm_eps, &mut work.normed);
    if let Some(tap) = layer_tap
        && tap.is_enabled()
    {
        tap.emit("final_norm", &work.normed[..hidden]);
    }
    if let Some(h_dst) = out_hidden {
        h_dst.copy_from_slice(&work.normed[..hidden]);
    }
    if let Some(l_dst) = out_logits {
        let vocab = cfg.vocab_size as usize;
        weights
            .lm_head
            .matvec(mm, &work.normed, &mut l_dst[..vocab], &mut work.mm_scratch)?;
        if let Some(tap) = layer_tap
            && tap.is_enabled()
        {
            tap.emit("logits", &l_dst[..vocab]);
        }
    }
    Ok(())
}

pub struct CpuReferenceBackend {
    cfg: ModelConfig,
    weights: ModelWeights,
    matmul: Box<dyn QuantizedMatmul>,
    arena: AlignedHostArena,
    state_pool: HybridStatePool,
    work: DecodeWorkBuffers,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    precomputed_rope: usize,
    prepared_sig: Option<TopologySignature>,
    layer_tap: Option<Arc<LayerTap>>,
}

impl CpuReferenceBackend {
    pub fn from_tensor_source(
        source: &dyn TensorSource,
        cfg: ModelConfig,
        max_slots: usize,
        page_size: usize,
        total_pages: usize,
    ) -> Result<Self, RuntimeError> {
        let weights = load_model_weights(source, &cfg)?;
        let state_pool = HybridStatePool::new(&cfg, max_slots, page_size, total_pages)?;
        let initial_plan =
            athanor_ir::plan::build_decode_plan(&cfg, 1, max_slots as u32, total_pages as u32);
        let arena = AlignedHostArena::from_layout(&initial_plan.scratch_layout)?;
        let max_score_len = (cfg.max_seq_len as usize).clamp(64, 32_768);
        let work = DecodeWorkBuffers::new(&cfg, weights.max_cols, max_score_len);

        let precomputed_rope = (cfg.max_seq_len as usize).min(4096);
        let half_d = (cfg.head_dim as usize) / 2;
        let mut rope_cos = vec![0.0f32; precomputed_rope * half_d];
        let mut rope_sin = vec![0.0f32; precomputed_rope * half_d];
        for pos in 0..precomputed_rope {
            for i in 0..half_d {
                let freq = cfg.rope_theta.powf(-2.0 * (i as f32) / (cfg.head_dim as f32));
                let angle = (pos as f32) * freq;
                rope_cos[pos * half_d + i] = angle.cos();
                rope_sin[pos * half_d + i] = angle.sin();
            }
        }

        Ok(Self {
            cfg,
            weights,
            matmul: default_matmul(),
            arena,
            state_pool,
            work,
            rope_cos,
            rope_sin,
            precomputed_rope,
            prepared_sig: Some(initial_plan.topology_signature()),
            layer_tap: None,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    pub fn matmul_name(&self) -> &'static str {
        self.matmul.name()
    }

    pub fn state_pool(&self) -> &HybridStatePool {
        &self.state_pool
    }

    pub fn state_pool_mut(&mut self) -> &mut HybridStatePool {
        &mut self.state_pool
    }

    pub fn slot_seq_len(&self, slot: usize) -> Result<usize, RuntimeError> {
        self.state_pool.seq_len(slot)
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), RuntimeError> {
        self.state_pool.reset_slot(slot)
    }

    pub fn set_layer_tap(&mut self, tap: Option<Arc<LayerTap>>) {
        self.layer_tap = tap;
    }

    pub fn arena_logits_slice(&self, plan: &DecodePlan) -> Result<&[f32], RuntimeError> {
        self.arena
            .region_f32(&plan.scratch_layout, plan.frame.logits)
    }

    /// Computes post-norm hidden states `[tokens.len(), hidden_size]` using throwaway scratch so decode state stays untouched.
    pub fn hidden_states(&self, tokens: &[u32]) -> Result<Vec<f32>, RuntimeError> {
        let hidden = self.cfg.hidden_size as usize;
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let n_toks = tokens.len();
        if n_toks > self.cfg.max_seq_len as usize {
            return Err(RuntimeError::InvalidArgument(format!(
                "hidden_states len {n_toks} exceeds max_seq_len {}",
                self.cfg.max_seq_len
            )));
        }

        let mut local_work =
            DecodeWorkBuffers::new(&self.cfg, self.weights.max_cols, n_toks.max(64));
        let mut kv_layer_map = Vec::with_capacity(self.cfg.layer_kinds.len());
        let mut gdn_layer_map = Vec::with_capacity(self.cfg.layer_kinds.len());
        let mut gdn_shapes = Vec::new();
        let mut conv_offsets = Vec::new();
        let mut s_offsets = Vec::new();
        let mut total_conv = 0usize;
        let mut total_s = 0usize;
        let mut num_kv = 0usize;

        for (idx, &kind) in self.cfg.layer_kinds.iter().enumerate() {
            if let Some(sh) = GdnLayerShape::from_layer_kind(idx, kind) {
                gdn_layer_map.push(Some(gdn_shapes.len()));
                kv_layer_map.push(None);
                conv_offsets.push(total_conv);
                s_offsets.push(total_s);
                total_conv += sh.conv_elems;
                total_s += sh.s_elems;
                gdn_shapes.push(sh);
            } else {
                kv_layer_map.push(Some(num_kv));
                gdn_layer_map.push(None);
                num_kv += 1;
            }
        }

        let kv_dim = (self.cfg.num_kv_heads * self.cfg.head_dim) as usize;
        let kv_stride = n_toks * kv_dim;
        let mut k_buf = vec![0.0f32; num_kv * kv_stride];
        let mut v_buf = vec![0.0f32; num_kv * kv_stride];
        let mut gdn_conv = vec![0.0f32; total_conv];
        let mut gdn_s = vec![0.0f32; total_s];
        let mut out = vec![0.0f32; n_toks * hidden];

        let mut target = StateTarget::Throwaway {
            kv_layer_map: &kv_layer_map,
            gdn_layer_map: &gdn_layer_map,
            gdn_shapes: &gdn_shapes,
            conv_offsets: &conv_offsets,
            s_offsets: &s_offsets,
            k_buf: &mut k_buf,
            v_buf: &mut v_buf,
            kv_stride,
            kv_dim,
            head_dim: self.cfg.head_dim as usize,
            gdn_conv: &mut gdn_conv,
            gdn_s: &mut gdn_s,
        };

        for (pos, &tok) in tokens.iter().enumerate() {
            run_token_forward(
                &self.cfg,
                &self.weights,
                self.matmul.as_ref(),
                &self.rope_cos,
                &self.rope_sin,
                self.precomputed_rope,
                self.layer_tap.as_deref(),
                tok,
                pos,
                &mut target,
                &mut local_work,
                Some(&mut out[pos * hidden..(pos + 1) * hidden]),
                None,
            )?;
        }

        Ok(out)
    }
}

impl DecodeBackend for CpuReferenceBackend {
    fn backend_name(&self) -> &'static str {
        "cpu-reference"
    }

    fn prepare_plan(&mut self, plan: &DecodePlan) -> Result<(), RuntimeError> {
        if plan.frame.batch_slots == 0 {
            return Err(RuntimeError::InvalidPlan("batch_slots must be > 0".into()));
        }
        self.arena.ensure_capacity(plan.scratch_layout.peak_bytes)?;
        let _ = self
            .arena
            .region_i32(&plan.scratch_layout, plan.frame.input_ids)?;
        let _ = self
            .arena
            .region_i32(&plan.scratch_layout, plan.frame.positions)?;
        let _ = self
            .arena
            .region_i32(&plan.scratch_layout, plan.frame.slot_indices)?;
        let _ = self
            .arena
            .region_i32(&plan.scratch_layout, plan.frame.kv_seqlens)?;
        let _ = self
            .arena
            .region_f32(&plan.scratch_layout, plan.frame.logits)?;
        let _ = self
            .arena
            .region_i32(&plan.scratch_layout, plan.frame.next_tokens)?;
        self.prepared_sig = Some(plan.topology_signature());
        Ok(())
    }

    fn step(
        &mut self,
        plan: &DecodePlan,
        args: &StepArgs<'_>,
        out_tokens: &mut [i32],
    ) -> Result<StepTimingsNs, RuntimeError> {
        let t_start = Instant::now();
        let bs = args.batch_size as usize;
        if bs == 0 || args.batch_size > plan.frame.batch_slots {
            return Err(RuntimeError::InvalidArgument(format!(
                "batch_size {} outside 1..={}",
                args.batch_size, plan.frame.batch_slots
            )));
        }
        if args.slots.len() < bs || out_tokens.len() < bs {
            return Err(RuntimeError::InvalidArgument(
                "slots or out_tokens shorter than batch_size".into(),
            ));
        }
        if self.arena.byte_len() < plan.scratch_layout.peak_bytes {
            return Err(RuntimeError::InvalidPlan(
                "arena smaller than plan peak_bytes; call prepare_plan first".into(),
            ));
        }
        if !args.reuse_device_loopback {
            if args.host_input_ids.len() < bs || args.host_positions.len() < bs {
                return Err(RuntimeError::InvalidArgument(
                    "host_input_ids or host_positions shorter than batch_size".into(),
                ));
            }
            let ids = self
                .arena
                .region_i32_mut(&plan.scratch_layout, plan.frame.input_ids)?;
            ids[..bs].copy_from_slice(&args.host_input_ids[..bs]);
            let pos = self
                .arena
                .region_i32_mut(&plan.scratch_layout, plan.frame.positions)?;
            pos[..bs].copy_from_slice(&args.host_positions[..bs]);
        }
        let slot_buf = self
            .arena
            .region_i32_mut(&plan.scratch_layout, plan.frame.slot_indices)?;
        slot_buf[..bs].copy_from_slice(&args.slots[..bs]);

        let t_compute = Instant::now();
        let host_submit_ns = t_compute.duration_since(t_start).as_nanos() as u64;
        let vocab = self.cfg.vocab_size as usize;
        let bucket_cap = args.bucket.max_tokens() as usize;

        for b in 0..bs {
            let tok = self
                .arena
                .region_i32(&plan.scratch_layout, plan.frame.input_ids)?[b];
            let pos = self
                .arena
                .region_i32(&plan.scratch_layout, plan.frame.positions)?[b];
            let slot = self
                .arena
                .region_i32(&plan.scratch_layout, plan.frame.slot_indices)?[b];
            if tok < 0 || pos < 0 || slot < 0 {
                return Err(RuntimeError::InvalidArgument(format!(
                    "negative input id ({tok}), position ({pos}), or slot ({slot})"
                )));
            }
            let pos_u = pos as usize;
            let slot_u = slot as usize;
            if pos_u >= bucket_cap || pos_u >= self.cfg.max_seq_len as usize {
                return Err(RuntimeError::InvalidArgument(format!(
                    "position {pos_u} exceeds bucket cap {bucket_cap} or max_seq_len {}",
                    self.cfg.max_seq_len
                )));
            }

            let logits_slice = self
                .arena
                .region_f32_mut(&plan.scratch_layout, plan.frame.logits)?;
            let row_logits = &mut logits_slice[b * vocab..(b + 1) * vocab];
            let mut target = StateTarget::Pool {
                pool: &mut self.state_pool,
                slot: slot_u,
            };
            run_token_forward(
                &self.cfg,
                &self.weights,
                self.matmul.as_ref(),
                &self.rope_cos,
                &self.rope_sin,
                self.precomputed_rope,
                self.layer_tap.as_deref(),
                tok as u32,
                pos_u,
                &mut target,
                &mut self.work,
                None,
                Some(row_logits),
            )?;
            self.state_pool.set_seq_len(slot_u, pos_u + 1)?;

            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &v) in row_logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = idx;
                }
            }
            let next_tok = best_idx as i32;
            out_tokens[b] = next_tok;

            self.arena
                .region_i32_mut(&plan.scratch_layout, plan.frame.next_tokens)?[b] = next_tok;
            self.arena
                .region_i32_mut(&plan.scratch_layout, plan.frame.input_ids)?[b] = next_tok;
            self.arena
                .region_i32_mut(&plan.scratch_layout, plan.frame.positions)?[b] = (pos_u + 1) as i32;
            let seqlens = self
                .arena
                .region_i32_mut(&plan.scratch_layout, plan.frame.kv_seqlens)?;
            if slot_u < seqlens.len() {
                seqlens[slot_u] = (pos_u + 1) as i32;
            }
        }

        let compute_ns = t_compute.elapsed().as_nanos() as u64;
        Ok(StepTimingsNs {
            host_submit_ns,
            compute_ns,
            gpu_compute_ns: None,
        })
    }
}

pub struct CudaGraphBackend {
    kernel_table: KernelTableV1,
    pack_info: PackInfo,
    max_batch: u32,
    ladder: Vec<u32>,
    prepared_signature: Option<TopologySignature>,
    prepared_batch_slots: u32,
    captured_rungs: Vec<(u32, ContextBucket, TopologySignature)>,
    has_gpu: bool,
}

impl CudaGraphBackend {
    pub fn new(max_batch: u32) -> Result<Self, RuntimeError> {
        if max_batch == 0 {
            return Err(RuntimeError::InvalidArgument(
                "CudaGraphBackend max_batch must be > 0".into(),
            ));
        }
        let kernel_table = kernel_table_v1();
        let pack_info = builtin_pack_info();
        let ladder = BatchLadder::build(max_batch);
        let has_gpu = kernel_table.rmsnorm_f32.is_some()
            && std::path::Path::new("/dev/nvidia0").exists();
        Ok(Self {
            kernel_table,
            pack_info,
            max_batch,
            ladder,
            prepared_signature: None,
            prepared_batch_slots: 0,
            captured_rungs: Vec::new(),
            has_gpu,
        })
    }

    pub fn kernel_table(&self) -> &KernelTableV1 {
        &self.kernel_table
    }

    pub fn pack_info(&self) -> &PackInfo {
        &self.pack_info
    }

    pub fn batch_ladder(&self) -> &[u32] {
        &self.ladder
    }

    pub fn prepared_signature(&self) -> Option<TopologySignature> {
        self.prepared_signature
    }

    pub fn captured_rungs(&self) -> &[(u32, ContextBucket, TopologySignature)] {
        &self.captured_rungs
    }

    pub fn snap_batch_size(&self, batch: u32) -> Option<u32> {
        if batch == 0 {
            return None;
        }
        self.ladder.iter().copied().find(|&r| r >= batch)
    }

    pub fn validate_step_topology(
        &self,
        plan: &DecodePlan,
        args: &StepArgs<'_>,
    ) -> Result<u32, RuntimeError> {
        let sig = plan.topology_signature();
        if self.prepared_signature != Some(sig) {
            return Err(RuntimeError::InvalidPlan(
                "DecodePlan topology not prepared on CudaGraphBackend".into(),
            ));
        }
        if args.batch_size == 0 || args.batch_size > self.prepared_batch_slots {
            return Err(RuntimeError::InvalidArgument(format!(
                "batch_size {} outside 1..={}",
                args.batch_size, self.prepared_batch_slots
            )));
        }
        let snapped = self.snap_batch_size(args.batch_size).ok_or_else(|| {
            RuntimeError::InvalidPlan(format!(
                "batch_size {} exceeds max ladder capacity {}",
                args.batch_size, self.max_batch
            ))
        })?;
        let bs = args.batch_size as usize;
        if args.slots.len() < bs {
            return Err(RuntimeError::InvalidArgument(
                "slots slice shorter than batch_size".into(),
            ));
        }
        if !args.reuse_device_loopback {
            if args.host_input_ids.len() < bs || args.host_positions.len() < bs {
                return Err(RuntimeError::InvalidArgument(
                    "host_input_ids or host_positions shorter than batch_size".into(),
                ));
            }
            let max_toks = args.bucket.max_tokens() as i32;
            for &pos in &args.host_positions[..bs] {
                if pos < 0 || pos >= max_toks {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "position {pos} out of bucket {:?} (max {max_toks})",
                        args.bucket
                    )));
                }
            }
        }
        for &(_, site_bucket) in &plan.patch_sites {
            if args.bucket > site_bucket {
                return Err(RuntimeError::InvalidPlan(format!(
                    "step bucket {:?} exceeds patch site bucket {:?}",
                    args.bucket, site_bucket
                )));
            }
        }
        Ok(snapped)
    }
}

impl DecodeBackend for CudaGraphBackend {
    fn backend_name(&self) -> &'static str {
        "cuda-graph"
    }

    fn prepare_plan(&mut self, plan: &DecodePlan) -> Result<(), RuntimeError> {
        if plan.frame.batch_slots == 0 {
            return Err(RuntimeError::InvalidPlan("batch_slots must be > 0".into()));
        }
        if plan.frame.batch_slots > self.max_batch {
            return Err(RuntimeError::InvalidPlan(format!(
                "plan batch_slots {} exceeds CudaGraphBackend max_batch {}",
                plan.frame.batch_slots, self.max_batch
            )));
        }
        let n_regions = plan.scratch_layout.regions.len() as u32;
        for id in [
            plan.frame.input_ids,
            plan.frame.positions,
            plan.frame.slot_indices,
            plan.frame.kv_seqlens,
            plan.frame.block_table,
            plan.frame.logits,
            plan.frame.next_tokens,
        ] {
            if id.0 >= n_regions {
                return Err(RuntimeError::InvalidPlan(format!(
                    "frame region {} out of bounds",
                    id.0
                )));
            }
        }
        let sig = plan.topology_signature();
        let default_bucket = plan
            .patch_sites
            .iter()
            .map(|&(_, b)| b)
            .max()
            .unwrap_or(ContextBucket::K2);
        self.captured_rungs.clear();
        for &rung in &self.ladder {
            if rung <= plan.frame.batch_slots {
                self.captured_rungs.push((rung, default_bucket, sig));
            }
        }
        self.prepared_signature = Some(sig);
        self.prepared_batch_slots = plan.frame.batch_slots;
        Ok(())
    }

    fn step(
        &mut self,
        plan: &DecodePlan,
        args: &StepArgs<'_>,
        out_tokens: &mut [i32],
    ) -> Result<StepTimingsNs, RuntimeError> {
        let _snapped = self.validate_step_topology(plan, args)?;
        if out_tokens.len() < args.batch_size as usize {
            return Err(RuntimeError::InvalidArgument(
                "out_tokens slice shorter than batch_size".into(),
            ));
        }
        if !self.has_gpu {
            return Err(RuntimeError::CudaUnavailable(
                "no CUDA GPU or static kernel pack active on host".into(),
            ));
        }
        Err(RuntimeError::CudaUnavailable(
            "CUDA graph dispatch requires an active device context".into(),
        ))
    }
}

fn mat_to_gpu_desc(mat: &WeightMatrix, name: &str) -> Result<GpuTensorDesc, RuntimeError> {
    let (fmt, bytes) = mat.as_gpu_slice().ok_or_else(|| {
        RuntimeError::InvalidArgument(format!("tensor {name} cannot be represented for GPU upload"))
    })?;
    Ok(GpuTensorDesc::from_bytes(bytes, mat.rows(), mat.cols(), fmt))
}

pub struct GpuDenseModel {
    cfg: ModelConfig,
    handle: Mutex<GpuModelHandle>,
    slot_seq_lens: Vec<usize>,
    max_slots: usize,
    kv_max_seq: usize,
}

impl GpuDenseModel {
    pub fn from_tensor_source(
        source: &dyn TensorSource,
        cfg: ModelConfig,
        max_slots: usize,
    ) -> Result<Self, RuntimeError> {
        if cfg.arch != ArchitectureKind::DenseTransformer {
            return Err(RuntimeError::CudaUnavailable(
                "GPU dense backend supports DenseTransformer models only".into(),
            ));
        }
        if cfg.head_dim == 0
            || cfg.head_dim > 256
            || !cfg.head_dim.is_multiple_of(2)
            || cfg.num_kv_heads == 0
            || !cfg.num_heads.is_multiple_of(cfg.num_kv_heads)
            || cfg.hidden_size == 0
            || cfg.vocab_size == 0
        {
            return Err(RuntimeError::InvalidArgument(
                "invalid dense geometry for GpuDenseModel".into(),
            ));
        }

        let dev = probe_cuda_device(0).ok_or_else(|| {
            RuntimeError::CudaUnavailable("no CUDA device available for GpuDenseModel".into())
        })?;

        let kv_max_seq = (cfg.max_seq_len as usize).clamp(1, 4096);
        let q_dim = (cfg.num_heads * cfg.head_dim) as usize;
        let kv_dim = (cfg.num_kv_heads * cfg.head_dim) as usize;
        let hidden = cfg.hidden_size as usize;
        let head_dim = cfg.head_dim as usize;
        let kv_per_slot = (cfg.num_layers as u64) * (kv_max_seq as u64) * (kv_dim as u64) * 8;
        let free_vram = dev.free_vram_bytes;
        let max_fit = if kv_per_slot > 0 && free_vram > 0 {
            ((free_vram / 3) / kv_per_slot)
                .saturating_sub(1)
                .clamp(1, 8) as usize
        } else {
            1
        };
        let gpu_slots = max_slots.clamp(1, max_fit);

        let (_, embed) = load_tensor_candidates(
            source,
            &[
                "token_embd.weight".into(),
                "tok_embd.weight".into(),
                "model.embed_tokens.weight".into(),
            ],
        )?;
        let output_norm = load_f32_vec_candidates(
            source,
            &["output_norm.weight".into(), "model.norm.weight".into()],
        )?;
        if output_norm.len() != hidden {
            return Err(RuntimeError::InvalidArgument(format!(
                "output_norm length {} != hidden_size {hidden}",
                output_norm.len()
            )));
        }

        let (lm_head_opt, tied_lm_head) = match try_load_tensor_candidates(
            source,
            &["output.weight".into(), "lm_head.weight".into()],
        )? {
            Some((_, mat)) => (Some(mat), false),
            None if cfg.tie_word_embeddings
                || (embed.rows() == cfg.vocab_size as usize && embed.cols() == hidden) =>
            {
                (None, true)
            }
            None => {
                return Err(RuntimeError::MissingTensor(
                    "output.weight | lm_head.weight".into(),
                ));
            }
        };

        if embed.cols() != hidden || embed.rows() < cfg.vocab_size as usize {
            return Err(RuntimeError::InvalidArgument(format!(
                "embed shape ({}, {}) incompatible with vocab {} hidden {hidden}",
                embed.rows(),
                embed.cols(),
                cfg.vocab_size
            )));
        }
        let (lm_rows, lm_cols) = match &lm_head_opt {
            Some(mat) => (mat.rows(), mat.cols()),
            None => (embed.rows(), embed.cols()),
        };
        if lm_rows != cfg.vocab_size as usize || lm_cols != hidden {
            return Err(RuntimeError::InvalidArgument(format!(
                "lm_head shape ({lm_rows}, {lm_cols}) != ({}, {hidden})",
                cfg.vocab_size
            )));
        }

        let embed_desc = mat_to_gpu_desc(&embed, "embed")?;
        let lm_desc = match &lm_head_opt {
            Some(mat) => Some(mat_to_gpu_desc(mat, "lm_head")?),
            None => None,
        };

        let gpu_cfg = GpuModelConfig {
            num_layers: cfg.num_layers,
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            max_seq_len: kv_max_seq as u32,
            max_slots: gpu_slots as u32,
            rope_neox: u32::from(cfg.rope_neox),
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
        };

        let mut handle = GpuModelHandle::create(
            &gpu_cfg,
            &embed_desc,
            &output_norm,
            lm_desc.as_ref(),
            tied_lm_head,
        )?;
        drop(embed);
        drop(output_norm);
        drop(lm_head_opt);

        for l in 0..cfg.num_layers as usize {
            let kind = cfg.layer_kinds.get(l).copied().ok_or_else(|| {
                RuntimeError::InvalidPlan(format!("layer_kinds missing layer {l}"))
            })?;
            let window = match kind {
                LayerKind::FullAttention => 0u32,
                LayerKind::SlidingWindowAttention { window } => window,
                LayerKind::GatedDeltaNet { .. } => {
                    return Err(RuntimeError::CudaUnavailable(format!(
                        "GpuDenseModel does not support GatedDeltaNet at layer {l}"
                    )));
                }
            };

            let attn_norm = load_f32_vec_candidates(
                source,
                &[
                    format!("blk.{l}.attn_norm.weight"),
                    format!("model.layers.{l}.input_layernorm.weight"),
                ],
            )?;
            let ffn_norm = load_f32_vec_candidates(
                source,
                &[
                    format!("blk.{l}.ffn_norm.weight"),
                    format!("blk.{l}.post_attention_norm.weight"),
                    format!("model.layers.{l}.post_attention_layernorm.weight"),
                ],
            )?;
            if attn_norm.len() != hidden || ffn_norm.len() != hidden {
                return Err(RuntimeError::InvalidArgument(format!(
                    "layer {l} norm lengths ({}, {}) != hidden_size {hidden}",
                    attn_norm.len(),
                    ffn_norm.len()
                )));
            }

            let (q_proj, k_proj, v_proj) = if let Some((_, q_mat)) = try_load_tensor_candidates(
                source,
                &[
                    format!("blk.{l}.attn_q.weight"),
                    format!("model.layers.{l}.self_attn.q_proj.weight"),
                ],
            )? {
                let (_, k_mat) = load_tensor_candidates(
                    source,
                    &[
                        format!("blk.{l}.attn_k.weight"),
                        format!("model.layers.{l}.self_attn.k_proj.weight"),
                    ],
                )?;
                let (_, v_mat) = load_tensor_candidates(
                    source,
                    &[
                        format!("blk.{l}.attn_v.weight"),
                        format!("model.layers.{l}.self_attn.v_proj.weight"),
                    ],
                )?;
                (q_mat, k_mat, v_mat)
            } else {
                let (_, fused) = load_tensor_candidates(
                    source,
                    &[
                        format!("blk.{l}.attn_qkv.weight"),
                        format!("model.layers.{l}.self_attn.qkv_proj.weight"),
                    ],
                )?;
                let q_mat = fused.slice_rows(0, q_dim)?;
                let k_mat = fused.slice_rows(q_dim, kv_dim)?;
                let v_mat = fused.slice_rows(q_dim + kv_dim, kv_dim)?;
                (q_mat, k_mat, v_mat)
            };

            let (_, o_proj) = load_tensor_candidates(
                source,
                &[
                    format!("blk.{l}.attn_output.weight"),
                    format!("model.layers.{l}.self_attn.o_proj.weight"),
                ],
            )?;
            if q_proj.rows() != q_dim
                || q_proj.cols() != hidden
                || k_proj.rows() != kv_dim
                || k_proj.cols() != hidden
                || v_proj.rows() != kv_dim
                || v_proj.cols() != hidden
                || o_proj.rows() != hidden
                || o_proj.cols() != q_dim
            {
                return Err(RuntimeError::InvalidArgument(format!(
                    "layer {l} attention projection shape mismatch"
                )));
            }

            let q_bias = try_load_f32_vec_candidates(
                source,
                &[
                    format!("blk.{l}.attn_q.bias"),
                    format!("model.layers.{l}.self_attn.q_proj.bias"),
                ],
            )?;
            let k_bias = try_load_f32_vec_candidates(
                source,
                &[
                    format!("blk.{l}.attn_k.bias"),
                    format!("model.layers.{l}.self_attn.k_proj.bias"),
                ],
            )?;
            let v_bias = try_load_f32_vec_candidates(
                source,
                &[
                    format!("blk.{l}.attn_v.bias"),
                    format!("model.layers.{l}.self_attn.v_proj.bias"),
                ],
            )?;
            let q_norm = try_load_f32_vec_candidates(
                source,
                &[
                    format!("blk.{l}.attn_q_norm.weight"),
                    format!("model.layers.{l}.self_attn.q_norm.weight"),
                ],
            )?;
            let k_norm = try_load_f32_vec_candidates(
                source,
                &[
                    format!("blk.{l}.attn_k_norm.weight"),
                    format!("model.layers.{l}.self_attn.k_norm.weight"),
                ],
            )?;
            if q_bias.as_ref().is_some_and(|b| b.len() != q_dim)
                || k_bias.as_ref().is_some_and(|b| b.len() != kv_dim)
                || v_bias.as_ref().is_some_and(|b| b.len() != kv_dim)
                || q_norm.as_ref().is_some_and(|n| n.len() != head_dim)
                || k_norm.as_ref().is_some_and(|n| n.len() != head_dim)
            {
                return Err(RuntimeError::InvalidArgument(format!(
                    "layer {l} optional attention bias/norm length mismatch"
                )));
            }

            let (_, gate_proj) = load_tensor_candidates(
                source,
                &[
                    format!("blk.{l}.ffn_gate.weight"),
                    format!("model.layers.{l}.mlp.gate_proj.weight"),
                ],
            )?;
            let (_, up_proj) = load_tensor_candidates(
                source,
                &[
                    format!("blk.{l}.ffn_up.weight"),
                    format!("model.layers.{l}.mlp.up_proj.weight"),
                ],
            )?;
            let (_, down_proj) = load_tensor_candidates(
                source,
                &[
                    format!("blk.{l}.ffn_down.weight"),
                    format!("model.layers.{l}.mlp.down_proj.weight"),
                ],
            )?;
            if gate_proj.cols() != hidden
                || up_proj.cols() != hidden
                || up_proj.rows() != gate_proj.rows()
                || down_proj.rows() != hidden
                || down_proj.cols() != gate_proj.rows()
            {
                return Err(RuntimeError::InvalidArgument(format!(
                    "layer {l} MLP projection shape mismatch"
                )));
            }

            let upload = GpuLayerUpload {
                layer_idx: l as u32,
                window,
                attn_norm: &attn_norm,
                ffn_norm: &ffn_norm,
                q_proj: mat_to_gpu_desc(&q_proj, "q_proj")?,
                k_proj: mat_to_gpu_desc(&k_proj, "k_proj")?,
                v_proj: mat_to_gpu_desc(&v_proj, "v_proj")?,
                o_proj: mat_to_gpu_desc(&o_proj, "o_proj")?,
                q_bias: q_bias.as_deref(),
                k_bias: k_bias.as_deref(),
                v_bias: v_bias.as_deref(),
                q_norm: q_norm.as_deref(),
                k_norm: k_norm.as_deref(),
                gate_proj: mat_to_gpu_desc(&gate_proj, "gate_proj")?,
                up_proj: mat_to_gpu_desc(&up_proj, "up_proj")?,
                down_proj: mat_to_gpu_desc(&down_proj, "down_proj")?,
            };
            handle.upload_layer(&upload)?;
        }

        Ok(Self {
            cfg,
            handle: Mutex::new(handle),
            slot_seq_lens: vec![0; gpu_slots],
            max_slots: gpu_slots,
            kv_max_seq,
        })
    }

    pub fn backend_name(&self) -> &'static str {
        "cuda-gpu"
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn kv_max_seq(&self) -> usize {
        self.kv_max_seq
    }

    pub fn slot_seq_len(&self, slot: usize) -> Result<usize, RuntimeError> {
        self.slot_seq_lens
            .get(slot)
            .copied()
            .ok_or_else(|| RuntimeError::InvalidArgument(format!("slot {slot} out of bounds")))
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::InvalidArgument(format!(
                "slot {slot} >= max_slots {}",
                self.max_slots
            )));
        }
        let mut guard = self.handle.lock().unwrap_or_else(|p| p.into_inner());
        guard.reset_slot(slot as u32)?;
        self.slot_seq_lens[slot] = 0;
        Ok(())
    }

    pub fn step_into(
        &mut self,
        slot: usize,
        token: u32,
        use_graph: bool,
        out_logits: Option<&mut [f32]>,
    ) -> Result<(u32, StepTimingsNs), RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::InvalidArgument(format!(
                "slot {slot} >= max_slots {}",
                self.max_slots
            )));
        }
        let pos = self.slot_seq_lens[slot];
        if pos >= self.kv_max_seq {
            return Err(RuntimeError::InvalidArgument(format!(
                "position {pos} >= kv_max_seq {}",
                self.kv_max_seq
            )));
        }
        if token >= self.cfg.vocab_size {
            return Err(RuntimeError::InvalidArgument(format!(
                "token {token} >= vocab_size {}",
                self.cfg.vocab_size
            )));
        }
        let vocab = self.cfg.vocab_size as usize;
        let logits_slice = match out_logits {
            Some(buf) => {
                if buf.len() < vocab {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "out_logits len {} < vocab_size {vocab}",
                        buf.len()
                    )));
                }
                Some(&mut buf[..vocab])
            }
            None => None,
        };

        let t0 = Instant::now();
        let mut guard = self.handle.lock().unwrap_or_else(|p| p.into_inner());
        let (next_tok, gpu_ns) = guard.step(
            slot as u32,
            token as i32,
            pos as i32,
            use_graph,
            logits_slice,
            None,
        )?;
        self.slot_seq_lens[slot] = pos + 1;
        let compute_ns = t0.elapsed().as_nanos() as u64;
        Ok((
            next_tok,
            StepTimingsNs {
                host_submit_ns: 0,
                compute_ns,
                gpu_compute_ns: Some(gpu_ns),
            },
        ))
    }

    pub fn decode_greedy_loop(
        &mut self,
        slot: usize,
        first_token: u32,
        steps: u32,
        use_graph: bool,
    ) -> Result<(Vec<u32>, f64), RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::InvalidArgument(format!(
                "slot {slot} >= max_slots {}",
                self.max_slots
            )));
        }
        let start_pos = self.slot_seq_lens[slot];
        if start_pos + (steps as usize) > self.kv_max_seq {
            return Err(RuntimeError::InvalidArgument(format!(
                "start_pos {start_pos} + steps {steps} > kv_max_seq {}",
                self.kv_max_seq
            )));
        }
        if first_token >= self.cfg.vocab_size {
            return Err(RuntimeError::InvalidArgument(format!(
                "first_token {first_token} >= vocab_size {}",
                self.cfg.vocab_size
            )));
        }
        let mut guard = self.handle.lock().unwrap_or_else(|p| p.into_inner());
        let (tokens, total_ms) = guard.decode_greedy_loop(
            slot as u32,
            first_token as i32,
            start_pos as i32,
            steps,
            use_graph,
        )?;
        self.slot_seq_lens[slot] = start_pos + (steps as usize);
        Ok((tokens, total_ms))
    }

    pub fn hidden_states(&self, tokens: &[u32]) -> Result<Vec<f32>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() > self.kv_max_seq {
            return Err(RuntimeError::InvalidArgument(format!(
                "hidden_states len {} > kv_max_seq {}",
                tokens.len(),
                self.kv_max_seq
            )));
        }
        let hidden = self.cfg.hidden_size as usize;
        let scratch_slot = self.max_slots as u32;
        let mut out = vec![0.0f32; tokens.len() * hidden];
        let mut guard = self.handle.lock().unwrap_or_else(|p| p.into_inner());
        guard.reset_slot(scratch_slot)?;
        for (pos, &tok) in tokens.iter().enumerate() {
            if tok >= self.cfg.vocab_size {
                return Err(RuntimeError::InvalidArgument(format!(
                    "token {tok} >= vocab_size {}",
                    self.cfg.vocab_size
                )));
            }
            guard.step(
                scratch_slot,
                tok as i32,
                pos as i32,
                false,
                None,
                Some(&mut out[pos * hidden..(pos + 1) * hidden]),
            )?;
        }
        guard.reset_slot(scratch_slot)?;
        Ok(out)
    }
}

pub fn f32_slice_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

pub fn f32_slice_to_f16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}
