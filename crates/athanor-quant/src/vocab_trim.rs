use crate::checkpoint::QuantError;
use athanor_ir::quant::WeightFormat;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VocabTrimMap {
    ranks: Vec<u32>,
    base_to_trimmed: Vec<u32>,
    base_vocab_size: usize,
}

impl VocabTrimMap {
    pub fn validate_ranks(ranks: &[u32], base_vocab_size: usize) -> Result<(), QuantError> {
        if ranks.is_empty() {
            return Err(QuantError::InvalidVocabTrim("ranks slice must not be empty".into()));
        }
        if base_vocab_size == 0 {
            return Err(QuantError::InvalidVocabTrim(
                "base_vocab_size must be > 0".into(),
            ));
        }
        let mut seen = vec![0u64; base_vocab_size.div_ceil(64)];
        for &id in ranks {
            let idx = id as usize;
            if idx >= base_vocab_size {
                return Err(QuantError::InvalidVocabTrim(format!(
                    "rank id {id} out of bounds for base_vocab_size {base_vocab_size}"
                )));
            }
            let word = idx >> 6;
            let bit = 1u64 << (idx & 63);
            if (seen[word] & bit) != 0 {
                return Err(QuantError::InvalidVocabTrim(format!(
                    "duplicate rank id {id} in vocab trim map"
                )));
            }
            seen[word] |= bit;
        }
        Ok(())
    }

    pub fn from_ranks(ranks: Vec<u32>, base_vocab_size: usize) -> Result<Self, QuantError> {
        Self::validate_ranks(&ranks, base_vocab_size)?;
        let mut base_to_trimmed = vec![u32::MAX; base_vocab_size];
        for (trimmed_id, &base_id) in ranks.iter().enumerate() {
            base_to_trimmed[base_id as usize] = trimmed_id as u32;
        }
        Ok(Self {
            ranks,
            base_to_trimmed,
            base_vocab_size,
        })
    }

    pub fn trimmed_vocab_size(&self) -> usize {
        self.ranks.len()
    }

    pub fn base_vocab_size(&self) -> usize {
        self.base_vocab_size
    }

    pub fn ranks(&self) -> &[u32] {
        &self.ranks
    }

    /// Copies quantized rows verbatim without re-quantization when `format` permits row slicing.
    pub fn gather_quant_rows(
        &self,
        src: &[u8],
        row_bytes: usize,
        format: WeightFormat,
    ) -> Result<Vec<u8>, QuantError> {
        if !format.allows_row_gather() {
            return Err(QuantError::UnsupportedFormat(format!(
                "weight format {format:?} is row-interleaved/swizzled and cannot be row-gathered"
            )));
        }
        if row_bytes == 0 {
            return Err(QuantError::InvalidShape("row_bytes must be > 0".into()));
        }
        let expected_src = self
            .base_vocab_size
            .checked_mul(row_bytes)
            .ok_or_else(|| QuantError::InvalidShape("source byte size overflow".into()))?;
        if src.len() != expected_src {
            return Err(QuantError::InvalidShape(format!(
                "source bytes {} != base_vocab_size * row_bytes ({expected_src})",
                src.len()
            )));
        }
        let out_bytes = self
            .ranks
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| QuantError::InvalidShape("trimmed byte size overflow".into()))?;
        let mut out = Vec::with_capacity(out_bytes);
        for &base_id in &self.ranks {
            let start = (base_id as usize) * row_bytes;
            out.extend_from_slice(&src[start..start + row_bytes]);
        }
        Ok(out)
    }

    pub fn remap_to_target(&self, trimmed_id: u32) -> Option<u32> {
        self.ranks.get(trimmed_id as usize).copied()
    }

    pub fn target_to_trimmed(&self, base_id: u32) -> Option<u32> {
        self.base_to_trimmed
            .get(base_id as usize)
            .copied()
            .filter(|&id| id != u32::MAX)
    }

    pub fn project_mask(&self, base_mask: &[bool]) -> Result<Vec<bool>, QuantError> {
        if base_mask.len() != self.base_vocab_size {
            return Err(QuantError::InvalidShape(format!(
                "base_mask length {} != base_vocab_size {}",
                base_mask.len(),
                self.base_vocab_size
            )));
        }
        Ok(self
            .ranks
            .iter()
            .map(|&base_id| base_mask[base_id as usize])
            .collect())
    }
}
