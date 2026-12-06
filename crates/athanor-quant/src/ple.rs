use crate::checkpoint::{QuantError, SafetensorsArchive, TensorSource};
use athanor_ir::model::DType;
use half::bf16;
use memmap2::Mmap;
use std::fs::File;
use std::path::Path;

pub const PLE_NGRAM_HEADS: usize = 16;
pub const PLE_HEADS_PER_ORDER: usize = 8;
pub const PLE_SHARDS: usize = 128;
pub const PLE_ROW_BYTES: usize = 128;
pub const PLE_TOKEN_BYTES: usize = PLE_NGRAM_HEADS * PLE_ROW_BYTES; // 2048

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramHistory {
    pub prev1: i32,
    pub prev2: i32,
}

impl NgramHistory {
    pub const fn new(eos: i32) -> Self {
        Self {
            prev1: eos,
            prev2: eos,
        }
    }

    pub fn advance(&self, tokens: &[i32], eos: i32) -> Self {
        if tokens.is_empty() {
            return *self;
        }
        if tokens.len() == 1 {
            return Self {
                prev1: tokens[0],
                prev2: if self.prev1 == eos { eos } else { self.prev1 },
            };
        }
        Self {
            prev1: tokens[tokens.len() - 1],
            prev2: tokens[tokens.len() - 2],
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PleParams {
    pub multipliers: [i64; 3],
    pub head_sizes: [i64; PLE_NGRAM_HEADS],
    pub head_offsets: [i64; PLE_NGRAM_HEADS],
    pub weight_scale: f32,
    pub shard_rows: u64,
    pub total_rows: u64,
    pub eos: i32,
}

impl PleParams {
    pub fn compute_row_ids(&self, tokens: &[i32], history: NgramHistory, out_rows: &mut [u64]) -> Result<(), QuantError> {
        let need = tokens.len() * PLE_NGRAM_HEADS;
        if out_rows.len() < need {
            return Err(QuantError::InvalidShape(format!(
                "PLE out_rows len {} < needed {need}",
                out_rows.len()
            )));
        }
        let mut prev1 = history.prev1;
        let mut prev2 = history.prev2;
        let [m0, m1, m2] = self.multipliers;
        for (t, &x0) in tokens.iter().enumerate() {
            let h1 = prev1;
            let h2 = if prev1 == self.eos { self.eos } else { prev2 };
            let mixed2 = (x0 as i64).wrapping_mul(m0) ^ (h1 as i64).wrapping_mul(m1);
            let mixed3 = mixed2 ^ (h2 as i64).wrapping_mul(m2);
            let row = &mut out_rows[t * PLE_NGRAM_HEADS..(t + 1) * PLE_NGRAM_HEADS];
            for h in 0..PLE_HEADS_PER_ORDER {
                row[h] = (mixed2.rem_euclid(self.head_sizes[h]) + self.head_offsets[h]) as u64;
            }
            for h in PLE_HEADS_PER_ORDER..PLE_NGRAM_HEADS {
                row[h] = (mixed3.rem_euclid(self.head_sizes[h]) + self.head_offsets[h]) as u64;
            }
            prev2 = prev1;
            prev1 = x0;
        }
        Ok(())
    }
}

/// Zero-VRAM host-RAM mmap store for Qwen4-35B-A3B 128-shard FP8 PLE n-gram tables.
pub struct HostPleStore {
    params: PleParams,
    _ple_mmap: Mmap,
    shard_offsets: [usize; PLE_SHARDS],
}

impl HostPleStore {
    pub fn open(
        dir: &Path,
        main_archive: &SafetensorsArchive,
        eos: i32,
    ) -> Result<Self, QuantError> {
        const PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding.";

        let ple_file = dir.join("model-fp8-mtp-ple.safetensors");
        let ple_archive = if ple_file.is_file() {
            Some(SafetensorsArchive::open(&ple_file)?)
        } else {
            None
        };

        let find_bytes = |name: &str| -> Result<(DType, Vec<u64>, &[u8]), QuantError> {
            if let Some(meta) = main_archive.tensor_meta(name) {
                let bytes = main_archive.tensor_bytes(name)?;
                let dtype = meta.dtype.ok_or_else(|| QuantError::InvalidDType(name.into()))?;
                return Ok((dtype, meta.shape.clone(), bytes));
            }
            if let Some(ref pa) = ple_archive
                && let Some(meta) = pa.tensor_meta(name)
            {
                let bytes = pa.tensor_bytes(name)?;
                let dtype = meta.dtype.ok_or_else(|| QuantError::InvalidDType(name.into()))?;
                return Ok((dtype, meta.shape.clone(), bytes));
            }
            Err(QuantError::MissingTensor(name.to_string()))
        };

        let read_i64_slice = |name: &str, out: &mut [i64]| -> Result<(), QuantError> {
            let (dt, _shape, bytes) = find_bytes(name)?;
            if dt != DType::I64 || bytes.len() != out.len() * 8 {
                return Err(QuantError::InvalidShape(format!(
                    "PLE tensor {name} expected I64 x {}, got {dt:?} ({} B)",
                    out.len(),
                    bytes.len()
                )));
            }
            for (i, dst) in out.iter_mut().enumerate() {
                let raw: [u8; 8] = bytes[i * 8..(i + 1) * 8].try_into().unwrap();
                *dst = i64::from_le_bytes(raw);
            }
            Ok(())
        };

        let mut multipliers = [0i64; 3];
        let mut head_sizes = [0i64; PLE_NGRAM_HEADS];
        let mut head_offsets = [0i64; PLE_NGRAM_HEADS];
        read_i64_slice(&format!("{PREFIX}layer_multipliers"), &mut multipliers)?;
        read_i64_slice(&format!("{PREFIX}ngram_heads_vocab_sizes"), &mut head_sizes)?;
        read_i64_slice(&format!("{PREFIX}ngram_heads_offsets"), &mut head_offsets)?;

        let (ws_dt, _ws_shape, ws_bytes) = find_bytes(&format!("{PREFIX}ngram_embedding.weight_scale"))?;
        let weight_scale = match (ws_dt, ws_bytes.len()) {
            (DType::F32, 4) => f32::from_le_bytes(ws_bytes.try_into().unwrap()),
            (DType::Bf16, 2) => {
                bf16::from_bits(u16::from_le_bytes(ws_bytes.try_into().unwrap())).to_f32()
            }
            _ => {
                return Err(QuantError::InvalidDType(format!(
                    "PLE weight_scale unsupported: {ws_dt:?} ({} B)",
                    ws_bytes.len()
                )));
            }
        };

        // Locate file containing shards (prefer model-fp8-mtp-ple.safetensors if present).
        let shard_src_path = if let Some(ref pa) = ple_archive
            && pa.tensor_meta(&format!("{PREFIX}ngram_embedding.shard_0.weight")).is_some()
        {
            ple_file.clone()
        } else {
            return Err(QuantError::MissingTensor(format!(
                "{PREFIX}ngram_embedding.shard_0.weight (model-fp8-mtp-ple.safetensors not found)"
            )));
        };

        let pa = ple_archive.as_ref().expect("checked ple_archive");
        let file = File::open(&shard_src_path)?;
        // SAFETY: shard file is opened read-only and immutable for lifetime of HostPleStore.
        let mmap = unsafe { Mmap::map(&file)? };

        let mut shard_offsets = [0usize; PLE_SHARDS];
        let mut shard_rows = 0u64;
        for (s, slot) in shard_offsets.iter_mut().enumerate() {
            let name = format!("{PREFIX}ngram_embedding.shard_{s}.weight");
            let meta = pa
                .tensor_meta(&name)
                .ok_or_else(|| QuantError::MissingTensor(name.clone()))?;
            if meta.dtype != Some(DType::F8E4m3)
                || meta.shape.len() != 2
                || meta.shape[1] != PLE_ROW_BYTES as u64
            {
                return Err(QuantError::InvalidShape(format!(
                    "unexpected PLE shard {name}: {:?} {:?}",
                    meta.dtype, meta.shape
                )));
            }
            if s == 0 {
                shard_rows = meta.shape[0];
            } else if meta.shape[0] != shard_rows {
                return Err(QuantError::InvalidShape(format!(
                    "unequal shard row count in {name}"
                )));
            }
            let off = usize::try_from(meta.range.offset)
                .map_err(|_| QuantError::OutOfBounds("PLE shard offset overflow".into()))?;
            let len = usize::try_from(meta.range.len)
                .map_err(|_| QuantError::OutOfBounds("PLE shard len overflow".into()))?;
            if off.saturating_add(len) > mmap.len() {
                return Err(QuantError::OutOfBounds(format!("PLE shard {s} out of bounds")));
            }
            *slot = off;
        }

        let total_rows = shard_rows
            .checked_mul(PLE_SHARDS as u64)
            .ok_or_else(|| QuantError::OutOfBounds("PLE total_rows overflow".into()))?;
        for h in 0..PLE_NGRAM_HEADS {
            if head_sizes[h] <= 0
                || head_offsets[h] < 0
                || (head_offsets[h] + head_sizes[h]) as u64 > total_rows
            {
                return Err(QuantError::OutOfBounds(format!(
                    "PLE head {h} offset/size out of bounds"
                )));
            }
        }

        Ok(Self {
            params: PleParams {
                multipliers,
                head_sizes,
                head_offsets,
                weight_scale,
                shard_rows,
                total_rows,
                eos,
            },
            _ple_mmap: mmap,
            shard_offsets,
        })
    }

    pub const fn params(&self) -> &PleParams {
        &self.params
    }

    pub fn table_bytes(&self) -> u64 {
        self.params.total_rows * PLE_ROW_BYTES as u64
    }

    /// Gathers T tokens * 16 heads * 128 B = T * 2048 bytes into caller buffer (zero heap alloc).
    pub fn gather_tokens(
        &self,
        tokens: &[i32],
        history: NgramHistory,
        row_ids_scratch: &mut [u64],
        out_fp8_bytes: &mut [u8],
    ) -> Result<NgramHistory, QuantError> {
        let need_bytes = tokens.len() * PLE_TOKEN_BYTES;
        if out_fp8_bytes.len() < need_bytes {
            return Err(QuantError::InvalidShape(format!(
                "PLE output buf {} < {need_bytes}",
                out_fp8_bytes.len()
            )));
        }
        self.params
            .compute_row_ids(tokens, history, row_ids_scratch)?;
        let shard_rows = self.params.shard_rows as usize;
        let data: &[u8] = &self._ple_mmap;
        for (i, &global_row) in row_ids_scratch[..tokens.len() * PLE_NGRAM_HEADS]
            .iter()
            .enumerate()
        {
            let r = global_row as usize;
            let shard = r / shard_rows;
            let local_row = r - shard * shard_rows;
            let src_start = self.shard_offsets[shard] + local_row * PLE_ROW_BYTES;
            let dst_start = i * PLE_ROW_BYTES;
            out_fp8_bytes[dst_start..dst_start + PLE_ROW_BYTES]
                .copy_from_slice(&data[src_start..src_start + PLE_ROW_BYTES]);
        }
        Ok(history.advance(tokens, self.params.eos))
    }
}
