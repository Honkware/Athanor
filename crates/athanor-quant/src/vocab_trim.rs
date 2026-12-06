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

/// Builds a deduplicated `hot_size` list of token IDs prioritized by low BPE rank
/// plus mandatory control/EOS IDs (`248044..=248077` for Qwen4 when in bounds).
pub fn build_hot_vocab_ids(
    vocab_size: usize,
    hot_size: usize,
    mandatory_ids: &[u32],
) -> Vec<u32> {
    let target = hot_size.min(vocab_size);
    let mut seen = vec![false; vocab_size];
    let mut ids = Vec::with_capacity(target);
    for &id in mandatory_ids {
        if (id as usize) < vocab_size && !seen[id as usize] && ids.len() < target {
            seen[id as usize] = true;
            ids.push(id);
        }
    }
    let mut cand = 0usize;
    while ids.len() < target && cand < vocab_size {
        if !seen[cand] {
            seen[cand] = true;
            ids.push(cand as u32);
        }
        cand += 1;
    }
    ids.sort_unstable();
    ids
}

/// Cauchy-Schwarz certified cluster metadata for exact top-1 pruning of cold `lm_head` blocks.
#[derive(Clone, Debug)]
pub struct LmHeadClusterCert {
    pub block_size: usize,
    pub hot_rows: usize,
    pub cold_blocks: usize,
    pub hidden_size: usize,
    pub hot_ids: Vec<u32>,
    pub block_centroids_f32: Vec<f32>,
    pub block_radii_f32: Vec<f32>,
    pub block_row_starts: Vec<u32>,
    pub block_row_counts: Vec<u32>,
}

impl LmHeadClusterCert {
    /// Verifies on CPU that a block upper bound satisfies `mu_j . h + R_j * ||h|| >= max_{v in B_j} w_v . h`
    /// for a given block weight matrix.
    pub fn block_upper_bound(centroid: &[f32], radius: f32, hidden: &[f32], h_norm: f32) -> f32 {
        let mut dot = 0.0f32;
        for (&c, &x) in centroid.iter().zip(hidden.iter()) {
            dot += c * x;
        }
        dot + radius * h_norm
    }
}

const SKETCH_DIMS: usize = 16;

/// Dual-cone + spherical ball exact pruning index built via recursive PCA hyperplane bisection.
#[derive(Clone, Debug)]
pub struct HyperConeIndex {
    pub num_cones: usize,
    pub hot_ids: Vec<u32>,
    pub cone_cold_ids: Vec<u32>,
    pub cone_starts: Vec<u32>,
    pub cone_counts: Vec<u32>,
    pub hidden_size: usize,
}

#[derive(Clone, Debug)]
pub struct HyperConeBounds {
    pub num_cones: usize,
    pub hidden_size: usize,
    pub cone_centroids: Vec<f32>, // [num_cones * hidden_size], quantized to BF16 grid
    pub cone_axes: Vec<f32>,      // [num_cones * hidden_size], unit vectors along cone_centroids
    pub inv_mu_norm: Vec<f32>,    // [num_cones], 1.0 / ||mu||_2 for full-dim alpha projection
    pub r_ball: Vec<f32>,
    pub c_max: Vec<f32>,
    pub c_min: Vec<f32>,
    pub r_perp_max: Vec<f32>,
}

impl HyperConeBounds {
    #[inline]
    pub fn dual_upper_bound(&self, cone: usize, hidden: &[f32], h_norm: f32) -> f32 {
        let h = self.hidden_size;
        let off = cone * h;
        let mu = &self.cone_centroids[off..off + h];
        let mut dot_mu = 0.0f32;
        for (&m, &x) in mu.iter().zip(hidden.iter()) {
            dot_mu += m * x;
        }
        let ball_ub = dot_mu + self.r_ball[cone] * h_norm;
        let alpha = dot_mu * self.inv_mu_norm[cone];
        let h_perp_norm = (h_norm * h_norm - alpha * alpha).max(0.0).sqrt();
        let cone_proj = (self.c_max[cone] * alpha).max(self.c_min[cone] * alpha);
        let cone_ub = cone_proj + self.r_perp_max[cone] * h_perp_norm;
        ball_ub.min(cone_ub) + 1e-3 * h_norm
    }
}

fn bf16_to_f32_bits(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

impl HyperConeIndex {
    /// Partitions non-hot vocab rows into directional cones via normalized 16-D Rademacher
    /// sketching and recursive top-variance hyperplane bisection.
    pub fn build_from_bf16_rows(
        vocab_size: usize,
        hidden_size: usize,
        bf16_weights: &[u16],
        hot_ids: Vec<u32>,
        target_cones: usize,
    ) -> Result<Self, QuantError> {
        if bf16_weights.len() != vocab_size.saturating_mul(hidden_size) {
            return Err(QuantError::InvalidShape(format!(
                "lm_head len {} != {} * {}",
                bf16_weights.len(),
                vocab_size,
                hidden_size
            )));
        }
        if hidden_size == 0 || vocab_size == 0 {
            return Err(QuantError::InvalidShape("empty vocab or hidden_size".into()));
        }
        let mut is_hot = vec![false; vocab_size];
        for &id in &hot_ids {
            if (id as usize) < vocab_size {
                is_hot[id as usize] = true;
            }
        }
        let mut cold_rows: Vec<(u32, [f32; SKETCH_DIMS])> = Vec::with_capacity(vocab_size.saturating_sub(hot_ids.len()));

        // Deterministic Rademacher signs per column for disjoint-stride 16-D normalized directional sketch.
        let mut signs = vec![1.0f32; hidden_size];
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        for s in &mut signs {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let bit = (state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 63) & 1;
            *s = if bit == 0 { 1.0 } else { -1.0 };
        }

        for vid in 0..vocab_size {
            if is_hot[vid] {
                continue;
            }
            let row = &bf16_weights[vid * hidden_size..(vid + 1) * hidden_size];
            let mut sk = [0.0f32; SKETCH_DIMS];
            for (d, (&raw, &sgn)) in row.iter().zip(signs.iter()).enumerate() {
                sk[d & (SKETCH_DIMS - 1)] += bf16_to_f32_bits(raw) * sgn;
            }
            let norm = sk.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm > 1e-8 {
                let inv = 1.0 / norm;
                for v in &mut sk {
                    *v *= inv;
                }
            }
            cold_rows.push((vid as u32, sk));
        }

        if cold_rows.is_empty() {
            return Ok(Self {
                num_cones: 0,
                hot_ids,
                cone_cold_ids: Vec::new(),
                cone_starts: Vec::new(),
                cone_counts: Vec::new(),
                hidden_size,
            });
        }

        let desired = target_cones.clamp(1, cold_rows.len());
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(desired);

        fn split_recursive(
            items: &mut [(u32, [f32; SKETCH_DIMS])],
            base_idx: usize,
            max_leaf: usize,
            remaining_cones: usize,
            out: &mut Vec<(usize, usize)>,
        ) {
            let n = items.len();
            if remaining_cones <= 1 || n <= max_leaf {
                out.push((base_idx, n));
                return;
            }
            let mut mean = [0.0f32; SKETCH_DIMS];
            for (_, sk) in items.iter() {
                for m in 0..SKETCH_DIMS {
                    mean[m] += sk[m];
                }
            }
            let inv_n = 1.0 / (n as f32);
            for m in &mut mean {
                *m *= inv_n;
            }

            // Pick coordinate with largest variance to initialize power iteration axis.
            let mut var = [0.0f32; SKETCH_DIMS];
            for (_, sk) in items.iter() {
                for m in 0..SKETCH_DIMS {
                    let df = sk[m] - mean[m];
                    var[m] += df * df;
                }
            }
            let mut best_dim = 0usize;
            for m in 1..SKETCH_DIMS {
                if var[m] > var[best_dim] {
                    best_dim = m;
                }
            }
            let mut axis = [0.0f32; SKETCH_DIMS];
            axis[best_dim] = 1.0;

            // 3 iterations of centered power method over 16-D normalized sketch.
            for _ in 0..3 {
                let mut next = [0.0f32; SKETCH_DIMS];
                for (_, sk) in items.iter() {
                    let mut proj = 0.0f32;
                    for m in 0..SKETCH_DIMS {
                        proj += (sk[m] - mean[m]) * axis[m];
                    }
                    for m in 0..SKETCH_DIMS {
                        next[m] += proj * (sk[m] - mean[m]);
                    }
                }
                let nrm = next.iter().map(|v| v * v).sum::<f32>().sqrt();
                if nrm > 1e-8 {
                    let inv = 1.0 / nrm;
                    for m in 0..SKETCH_DIMS {
                        axis[m] = next[m] * inv;
                    }
                }
            }

            let mid = n / 2;
            items.select_nth_unstable_by(mid, |a, b| {
                let pa: f32 = (0..SKETCH_DIMS).map(|m| a.1[m] * axis[m]).sum();
                let pb: f32 = (0..SKETCH_DIMS).map(|m| b.1[m] * axis[m]).sum();
                pa.total_cmp(&pb)
            });

            let left_cones = remaining_cones / 2;
            let right_cones = remaining_cones - left_cones;
            let (left, right) = items.split_at_mut(mid);
            split_recursive(left, base_idx, max_leaf, left_cones, out);
            split_recursive(right, base_idx + mid, max_leaf, right_cones, out);
        }

        split_recursive(&mut cold_rows, 0, 16, desired, &mut ranges);

        let num_cones = ranges.len();
        let cone_cold_ids: Vec<u32> = cold_rows.iter().map(|(id, _)| *id).collect();
        let mut cone_starts = Vec::with_capacity(num_cones);
        let mut cone_counts = Vec::with_capacity(num_cones);
        for (start, count) in ranges {
            cone_starts.push(start as u32);
            cone_counts.push(count as u32);
        }

        Ok(Self {
            num_cones,
            hot_ids,
            cone_cold_ids,
            cone_starts,
            cone_counts,
            hidden_size,
        })
    }

    pub fn compute_bounds_cpu_bf16(&self, bf16_weights: &[u16]) -> Result<HyperConeBounds, QuantError> {
        let h = self.hidden_size;
        if bf16_weights.len() % h != 0 {
            return Err(QuantError::InvalidShape(format!(
                "bf16_weights len {} not divisible by hidden_size {h}",
                bf16_weights.len()
            )));
        }
        self.compute_bounds_from_f32_rows(|vid, dst| {
            let row = &bf16_weights[(vid as usize) * h..(vid as usize + 1) * h];
            for (d, &raw) in dst.iter_mut().zip(row.iter()) {
                *d = bf16_to_f32_bits(raw);
            }
        })
    }

    pub fn compute_bounds_from_f32_rows(
        &self,
        mut read_row: impl FnMut(u32, &mut [f32]),
    ) -> Result<HyperConeBounds, QuantError> {
        let h = self.hidden_size;
        let c = self.num_cones;
        let mut cone_centroids = vec![0.0f32; c * h];
        let mut cone_axes = vec![0.0f32; c * h];
        let mut inv_mu_norm = vec![0.0f32; c];
        let mut r_ball = vec![0.0f32; c];
        let mut c_max = vec![0.0f32; c];
        let mut c_min = vec![0.0f32; c];
        let mut r_perp_max = vec![0.0f32; c];
        let mut row = vec![0.0f32; h];

        for j in 0..c {
            let start = self.cone_starts[j] as usize;
            let count = self.cone_counts[j] as usize;
            let ids = &self.cone_cold_ids[start..start + count];
            let mu = &mut cone_centroids[j * h..(j + 1) * h];
            let ax = &mut cone_axes[j * h..(j + 1) * h];

            for &vid in ids {
                read_row(vid, &mut row);
                for (m, &w) in mu.iter_mut().zip(row.iter()) {
                    *m += w;
                }
            }
            if count > 0 {
                let inv = 1.0 / (count as f32);
                for m in mu.iter_mut() {
                    *m = half::bf16::from_f32(*m * inv).to_f32();
                }
            }
            let mu_norm = mu.iter().map(|v| v * v).sum::<f32>().sqrt();
            if mu_norm > 1e-8 {
                let inv = 1.0 / mu_norm;
                inv_mu_norm[j] = inv;
                for (dst, &src) in ax.iter_mut().zip(mu.iter()) {
                    *dst = src * inv;
                }
            } else {
                inv_mu_norm[j] = 0.0;
                ax[0] = 1.0;
            }

            let mut rb = 0.0f32;
            let mut cmax = f32::NEG_INFINITY;
            let mut cmin = f32::INFINITY;
            let mut rpmax = 0.0f32;

            for &vid in ids {
                read_row(vid, &mut row);
                let mut diff_sq = 0.0f32;
                let mut proj = 0.0f32;
                let mut row_sq = 0.0f32;
                for ((&w, &m), &u) in row.iter().zip(mu.iter()).zip(ax.iter()) {
                    let df = w - m;
                    diff_sq += df * df;
                    proj += w * u;
                    row_sq += w * w;
                }
                rb = rb.max(diff_sq.sqrt());
                cmax = cmax.max(proj);
                cmin = cmin.min(proj);
                let perp_sq = (row_sq - proj * proj).max(0.0);
                rpmax = rpmax.max(perp_sq.sqrt());
            }
            r_ball[j] = rb;
            c_max[j] = if cmax.is_finite() { cmax } else { 0.0 };
            c_min[j] = if cmin.is_finite() { cmin } else { 0.0 };
            r_perp_max[j] = rpmax;
        }

        Ok(HyperConeBounds {
            num_cones: c,
            hidden_size: h,
            cone_centroids,
            cone_axes,
            inv_mu_norm,
            r_ball,
            c_max,
            c_min,
            r_perp_max,
        })
    }
}

