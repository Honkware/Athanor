use crate::VerifyError;
use athanor_ir::model::ModelConfig;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

pub const KL_NOISE: f64 = 1e-3;
pub const KL_WRONG: f64 = 1e-2;
pub const STEP_TOP_K: usize = 10;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GeometryManifest {
    pub hidden_dim: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub n_rot: u32,
    pub rope_theta: f64,
    pub sliding_window: u32,
    pub quant_scheme: String,
}

impl GeometryManifest {
    pub fn from_kv_str(raw: &str) -> Result<Self, VerifyError> {
        if raw.trim().is_empty() {
            return Err(VerifyError::GeometryError(
                "geometry manifest is empty".into(),
            ));
        }
        let mut map = HashMap::new();
        for (line_no, raw_line) in raw.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(VerifyError::GeometryError(format!(
                    "malformed key=value line {} in geometry manifest",
                    line_no + 1
                )));
            };
            let key = k.trim();
            let val = v.trim();
            if key.is_empty() || val.is_empty() {
                return Err(VerifyError::GeometryError(format!(
                    "empty key or value at line {}",
                    line_no + 1
                )));
            }
            if map.insert(key.to_string(), val.to_string()).is_some() {
                return Err(VerifyError::GeometryError(format!(
                    "duplicate key {key:?} in geometry manifest"
                )));
            }
        }

        let parse_u32 = |key: &str| -> Result<u32, VerifyError> {
            let s = map.get(key).ok_or_else(|| {
                VerifyError::GeometryError(format!("missing required geometry key {key:?}"))
            })?;
            s.parse::<u32>().map_err(|_| {
                VerifyError::GeometryError(format!("invalid u32 for {key:?}: {s:?}"))
            })
        };

        let hidden_dim = parse_u32("hidden_dim")?;
        let n_heads = parse_u32("n_heads")?;
        let n_kv_heads = parse_u32("n_kv_heads")?;
        let head_dim = parse_u32("head_dim")?;
        let n_rot = parse_u32("n_rot")?;
        let sliding_window = match map.get("sliding_window").map(String::as_str) {
            None => {
                return Err(VerifyError::GeometryError(
                    "missing required geometry key \"sliding_window\"".into(),
                ));
            }
            Some("none") | Some("null") => 0,
            Some(s) => s.parse::<u32>().map_err(|_| {
                VerifyError::GeometryError(format!("invalid u32 for \"sliding_window\": {s:?}"))
            })?,
        };
        let rope_theta_str = map.get("rope_theta").ok_or_else(|| {
            VerifyError::GeometryError("missing required geometry key \"rope_theta\"".into())
        })?;
        let rope_theta = rope_theta_str.parse::<f64>().map_err(|_| {
            VerifyError::GeometryError(format!("invalid f64 for \"rope_theta\": {rope_theta_str:?}"))
        })?;
        let quant_scheme = map
            .get("quant_scheme")
            .ok_or_else(|| {
                VerifyError::GeometryError("missing required geometry key \"quant_scheme\"".into())
            })?
            .clone();

        let manifest = Self {
            hidden_dim,
            n_heads,
            n_kv_heads,
            head_dim,
            n_rot,
            rope_theta,
            sliding_window,
            quant_scheme,
        };
        manifest.validate_fields()?;
        Ok(manifest)
    }

    pub fn from_file(path: &Path) -> Result<Self, VerifyError> {
        let meta = fs::metadata(path).map_err(|e| {
            VerifyError::GeometryError(format!(
                "cannot stat geometry manifest {}: {e}",
                path.display()
            ))
        })?;
        if meta.len() == 0 {
            return Err(VerifyError::GeometryError(format!(
                "geometry manifest {} is empty",
                path.display()
            )));
        }
        let raw = fs::read_to_string(path).map_err(|e| {
            VerifyError::GeometryError(format!(
                "cannot read geometry manifest {}: {e}",
                path.display()
            ))
        })?;
        Self::from_kv_str(&raw)
    }

    pub fn to_kv_string(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "hidden_dim={}", self.hidden_dim);
        let _ = writeln!(out, "n_heads={}", self.n_heads);
        let _ = writeln!(out, "n_kv_heads={}", self.n_kv_heads);
        let _ = writeln!(out, "head_dim={}", self.head_dim);
        let _ = writeln!(out, "n_rot={}", self.n_rot);
        let _ = writeln!(out, "rope_theta={}", self.rope_theta);
        let _ = writeln!(out, "sliding_window={}", self.sliding_window);
        let _ = writeln!(out, "quant_scheme={}", self.quant_scheme);
        out
    }

    pub fn validate_fields(&self) -> Result<(), VerifyError> {
        if self.hidden_dim == 0
            || self.n_heads == 0
            || self.n_kv_heads == 0
            || self.head_dim == 0
        {
            return Err(VerifyError::GeometryError(
                "geometry dimensions must all be non-zero".into(),
            ));
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return Err(VerifyError::GeometryError(format!(
                "n_heads ({}) must be divisible by n_kv_heads ({})",
                self.n_heads, self.n_kv_heads
            )));
        }
        if self.n_rot > self.head_dim {
            return Err(VerifyError::GeometryError(format!(
                "n_rot ({}) exceeds head_dim ({})",
                self.n_rot, self.head_dim
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(VerifyError::GeometryError(format!(
                "invalid rope_theta {}",
                self.rope_theta
            )));
        }
        if self.quant_scheme.trim().is_empty() {
            return Err(VerifyError::GeometryError(
                "quant_scheme must be non-empty".into(),
            ));
        }
        Ok(())
    }

    pub fn verify_dimensions_match(&self, other: &Self) -> Result<(), VerifyError> {
        if self.hidden_dim != other.hidden_dim
            || self.n_heads != other.n_heads
            || self.n_kv_heads != other.n_kv_heads
            || self.head_dim != other.head_dim
            || self.n_rot != other.n_rot
            || self.sliding_window != other.sliding_window
        {
            return Err(VerifyError::GeometryError(format!(
                "geometry dimension mismatch: ref=(hidden={},heads={},kv_heads={},head_dim={},rot={},swa={}) vs cand=(hidden={},heads={},kv_heads={},head_dim={},rot={},swa={})",
                self.hidden_dim,
                self.n_heads,
                self.n_kv_heads,
                self.head_dim,
                self.n_rot,
                self.sliding_window,
                other.hidden_dim,
                other.n_heads,
                other.n_kv_heads,
                other.head_dim,
                other.n_rot,
                other.sliding_window
            )));
        }
        let theta_tol = 1e-3 * self.rope_theta.abs().max(1.0);
        if (self.rope_theta - other.rope_theta).abs() > theta_tol {
            return Err(VerifyError::GeometryError(format!(
                "rope_theta mismatch: {} vs {}",
                self.rope_theta, other.rope_theta
            )));
        }
        Ok(())
    }

    pub fn verify_matches(&self, expected: &Self) -> Result<(), VerifyError> {
        self.verify_dimensions_match(expected)?;
        if self.quant_scheme != expected.quant_scheme {
            return Err(VerifyError::GeometryError(format!(
                "quant_scheme mismatch: {:?} vs {:?}",
                self.quant_scheme, expected.quant_scheme
            )));
        }
        Ok(())
    }

    pub fn from_model_config(
        cfg: &ModelConfig,
        n_rot: u32,
        sliding_window: u32,
        quant_scheme: impl Into<String>,
    ) -> Result<Self, VerifyError> {
        let g = Self {
            hidden_dim: cfg.hidden_size,
            n_heads: cfg.num_heads,
            n_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            n_rot,
            rope_theta: cfg.rope_theta as f64,
            sliding_window,
            quant_scheme: quant_scheme.into(),
        };
        g.validate_fields()?;
        Ok(g)
    }
}

#[inline]
pub fn ulps_between(a: f32, b: f32) -> i64 {
    if a.is_nan() || b.is_nan() {
        return i64::MAX;
    }
    let map_ordered = |x: f32| -> i64 {
        let bits = x.to_bits();
        if (bits & 0x8000_0000) != 0 {
            -((bits & 0x7fff_ffff) as i64)
        } else {
            bits as i64
        }
    };
    (map_ordered(a) - map_ordered(b)).abs()
}

pub fn softmax_f64(logits: &[f32]) -> Vec<f64> {
    if logits.is_empty() {
        return Vec::new();
    }
    let mut max_val = f64::NEG_INFINITY;
    for &x in logits {
        let xf = x as f64;
        if xf.is_nan() {
            return vec![f64::NAN; logits.len()];
        }
        if xf > max_val {
            max_val = xf;
        }
    }
    if max_val == f64::NEG_INFINITY {
        return vec![1.0 / logits.len() as f64; logits.len()];
    }
    if max_val == f64::INFINITY {
        let inf_count = logits.iter().filter(|&&x| x == f32::INFINITY).count() as f64;
        return logits
            .iter()
            .map(|&x| if x == f32::INFINITY { 1.0 / inf_count } else { 0.0 })
            .collect();
    }
    let mut out = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &x in logits {
        let e = ((x as f64) - max_val).exp();
        sum += e;
        out.push(e);
    }
    let inv = 1.0 / sum;
    for v in &mut out {
        *v *= inv;
    }
    out
}

pub fn kl_divergence(p: &[f64], q: &[f64]) -> f64 {
    if p.len() != q.len() || p.is_empty() {
        return f64::NAN;
    }
    let mut kl = 0.0f64;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        if pi.is_nan() || qi.is_nan() {
            return f64::NAN;
        }
        if pi > 0.0 {
            let q_safe = qi.max(f64::MIN_POSITIVE);
            kl += pi * (pi / q_safe).ln();
        }
    }
    kl.max(0.0)
}

// Returns (0.5 * L1 total variation, max_i |p_i - q_i|).
pub fn total_variation(p: &[f64], q: &[f64]) -> (f64, f64) {
    if p.len() != q.len() || p.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let mut l1 = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        let d = (pi - qi).abs();
        if d.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        l1 += d;
        if d > max_abs {
            max_abs = d;
        }
    }
    (0.5 * l1, max_abs)
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 || !na.is_finite() || !nb.is_finite() || !dot.is_finite() {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
}

pub fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return f64::NAN;
    }
    let mut diff_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        let d = xf - yf;
        diff_sq += d * d;
        ref_sq += xf * xf;
    }
    if ref_sq == 0.0 {
        if diff_sq == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        (diff_sq / ref_sq).sqrt()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Spread {
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub count: usize,
}

impl Spread {
    pub fn from_slice(values: &[f64]) -> Result<Self, VerifyError> {
        if values.is_empty() {
            return Err(VerifyError::ParityError(
                "cannot compute spread of empty slice".into(),
            ));
        }
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        let mut sum = 0.0f64;
        for &v in values {
            if !v.is_finite() {
                return Err(VerifyError::ParityError(format!(
                    "non-finite value {v} in spread"
                )));
            }
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
            sum += v;
        }
        Ok(Self {
            min,
            max,
            mean: sum / values.len() as f64,
            count: values.len(),
        })
    }
}

impl Default for Spread {
    fn default() -> Self {
        Self {
            min: 0.0,
            max: 0.0,
            mean: 0.0,
            count: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalibrationBand {
    pub kl_spread: Spread,
    pub noise_kl: f64,
    pub wrong_kl: f64,
    pub tie_margin: f64,
}

impl Default for CalibrationBand {
    fn default() -> Self {
        Self {
            kl_spread: Spread::default(),
            noise_kl: KL_NOISE,
            wrong_kl: KL_WRONG,
            tie_margin: 1e-2,
        }
    }
}

impl CalibrationBand {
    pub fn nvfp4_vs_fp32() -> Self {
        Self {
            kl_spread: Spread::default(),
            noise_kl: 0.02,
            wrong_kl: 0.15,
            tie_margin: 0.25,
        }
    }

    pub fn for_quant_mode(quant_mode: &str) -> Self {
        match quant_mode {
            "nvfp4" => Self::nvfp4_vs_fp32(),
            _ => Self::default(),
        }
    }

    pub fn calibrate(kl_samples: &[f64], tie_margin: f64) -> Result<Self, VerifyError> {
        if !tie_margin.is_finite() || tie_margin < 0.0 {
            return Err(VerifyError::ParityError(format!(
                "invalid tie_margin {tie_margin}"
            )));
        }
        let kl_spread = Spread::from_slice(kl_samples)?;
        let noise_kl = KL_NOISE.max(kl_spread.max * 1.5);
        let wrong_kl = KL_WRONG.max(noise_kl * 2.0);
        Ok(Self {
            kl_spread,
            noise_kl,
            wrong_kl,
            tie_margin,
        })
    }
}

// Ordered worst-last so max() propagates the most severe verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Verdict {
    Match = 0,
    Drift = 1,
    TieFlip = 2,
    Wrong = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MarginClause {
    Preserved,
    Tightened,
    NearTieMatched,
    NearTieFlipped,
    DecisiveFlip,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArgmaxMarginRow {
    pub step: usize,
    pub ref_argmax: usize,
    pub cand_argmax: usize,
    pub ref_margin: f64,
    pub cand_margin: f64,
    pub gap_shift: f64,
    pub clause: MarginClause,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogitParityReport {
    pub verdict: Verdict,
    pub kl_div: f64,
    pub tv_distance: f64,
    pub max_prob_delta: f64,
    pub cosine_sim: f64,
    pub rel_l2: f64,
    pub max_ulps: i64,
    pub top_k_overlap: usize,
    pub argmax_in_ref_topk: bool,
    pub margin_row: ArgmaxMarginRow,
}

fn top_k_indices(logits: &[f32], k: usize) -> Vec<usize> {
    let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    pairs.into_iter().take(k).map(|(i, _)| i).collect()
}

pub fn compare_logits(
    ref_logits: &[f32],
    cand_logits: &[f32],
    band: &CalibrationBand,
    step: usize,
) -> Result<LogitParityReport, VerifyError> {
    if ref_logits.is_empty() || ref_logits.len() != cand_logits.len() {
        return Err(VerifyError::ParityError(format!(
            "logit slice length mismatch: {} vs {}",
            ref_logits.len(),
            cand_logits.len()
        )));
    }
    for (idx, (&r, &c)) in ref_logits.iter().zip(cand_logits.iter()).enumerate() {
        if r.is_nan() || c.is_nan() {
            return Err(VerifyError::ParityError(format!(
                "NaN encountered in logits at index {idx}"
            )));
        }
    }

    let p = softmax_f64(ref_logits);
    let q = softmax_f64(cand_logits);
    let kl_div = kl_divergence(&p, &q);
    let (tv_distance, max_prob_delta) = total_variation(&p, &q);
    let cosine_sim = cosine_similarity(ref_logits, cand_logits);
    let rel_l2_err = rel_l2(ref_logits, cand_logits);

    let mut max_ulps = 0i64;
    for (&r, &c) in ref_logits.iter().zip(cand_logits.iter()) {
        let u = ulps_between(r, c);
        if u > max_ulps {
            max_ulps = u;
        }
    }

    let k = STEP_TOP_K.min(ref_logits.len());
    let ref_topk = top_k_indices(ref_logits, k);
    let cand_topk = top_k_indices(cand_logits, k);
    let ref_set: HashSet<usize> = ref_topk.iter().copied().collect();
    let top_k_overlap = cand_topk.iter().filter(|idx| ref_set.contains(idx)).count();

    let ref_argmax = ref_topk[0];
    let cand_argmax = cand_topk[0];
    let argmax_in_ref_topk = ref_set.contains(&cand_argmax);

    let (ref_margin, cand_margin, gap_shift, clause) = if ref_logits.len() == 1 {
        (f64::INFINITY, f64::INFINITY, 0.0, MarginClause::Preserved)
    } else {
        let rm = (ref_logits[ref_topk[0]] as f64) - (ref_logits[ref_topk[1]] as f64);
        let cm = (cand_logits[cand_topk[0]] as f64) - (cand_logits[cand_topk[1]] as f64);
        let shift = cm - rm;
        let cl = if ref_argmax == cand_argmax {
            if rm <= band.tie_margin {
                MarginClause::NearTieMatched
            } else if cm <= band.tie_margin {
                MarginClause::Tightened
            } else {
                MarginClause::Preserved
            }
        } else {
            let ref_winner_gap = (ref_logits[ref_argmax] as f64) - (ref_logits[cand_argmax] as f64);
            if ref_winner_gap <= band.tie_margin {
                MarginClause::NearTieFlipped
            } else {
                MarginClause::DecisiveFlip
            }
        };
        (rm, cm, shift, cl)
    };

    let verdict = if !kl_div.is_finite() || kl_div > band.wrong_kl {
        Verdict::Wrong
    } else if ref_argmax != cand_argmax {
        if clause == MarginClause::NearTieFlipped {
            Verdict::TieFlip
        } else {
            Verdict::Wrong
        }
    } else if kl_div > band.noise_kl {
        Verdict::Drift
    } else {
        Verdict::Match
    };

    Ok(LogitParityReport {
        verdict,
        kl_div,
        tv_distance,
        max_prob_delta,
        cosine_sim,
        rel_l2: rel_l2_err,
        max_ulps,
        top_k_overlap,
        argmax_in_ref_topk,
        margin_row: ArgmaxMarginRow {
            step,
            ref_argmax,
            cand_argmax,
            ref_margin,
            cand_margin,
            gap_shift,
            clause,
        },
    })
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HiddenParityReport {
    pub verdict: Verdict,
    pub cosine_sim: f64,
    pub rel_l2: f64,
    pub max_abs_diff: f32,
    pub len: usize,
}

pub fn compare_hidden_states(
    ref_vals: &[f32],
    cand_vals: &[f32],
) -> Result<HiddenParityReport, VerifyError> {
    if ref_vals.is_empty() || ref_vals.len() != cand_vals.len() {
        return Err(VerifyError::ParityError(format!(
            "hidden state length mismatch: {} vs {}",
            ref_vals.len(),
            cand_vals.len()
        )));
    }
    let mut max_abs_diff = 0.0f32;
    for (idx, (&r, &c)) in ref_vals.iter().zip(cand_vals.iter()).enumerate() {
        if !r.is_finite() || !c.is_finite() {
            return Err(VerifyError::ParityError(format!(
                "non-finite value encountered in hidden states at index {idx}"
            )));
        }
        let d = (r - c).abs();
        if d > max_abs_diff {
            max_abs_diff = d;
        }
    }
    let cosine_sim = cosine_similarity(ref_vals, cand_vals);
    let rel_l2 = rel_l2(ref_vals, cand_vals);
    let verdict = if !cosine_sim.is_finite() || !rel_l2.is_finite() || cosine_sim < 0.97 {
        Verdict::Wrong
    } else if cosine_sim < 0.999 || rel_l2 > 1e-2 {
        Verdict::Drift
    } else {
        Verdict::Match
    };
    Ok(HiddenParityReport {
        verdict,
        cosine_sim,
        rel_l2,
        max_abs_diff,
        len: ref_vals.len(),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KvQualityGate {
    pub min_cosine: f64,
    pub min_top5_overlap: usize,
    pub require_argmax_in_top5: bool,
}

impl Default for KvQualityGate {
    fn default() -> Self {
        Self {
            min_cosine: 0.85,
            min_top5_overlap: 2,
            require_argmax_in_top5: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KvQualityOutcome {
    pub passed: bool,
    pub cosine: f64,
    pub top5_overlap: usize,
    pub argmax_in_top5: bool,
    pub reason: Option<String>,
}

impl KvQualityGate {
    pub fn evaluate(
        &self,
        ref_logits: &[f32],
        cand_logits: &[f32],
    ) -> Result<KvQualityOutcome, VerifyError> {
        if ref_logits.is_empty() || ref_logits.len() != cand_logits.len() {
            return Err(VerifyError::ParityError(format!(
                "KV gate length mismatch: {} vs {}",
                ref_logits.len(),
                cand_logits.len()
            )));
        }
        if ref_logits.iter().any(|x| x.is_nan()) || cand_logits.iter().any(|x| x.is_nan()) {
            return Err(VerifyError::ParityError(
                "NaN encountered in KV quality gate logits".into(),
            ));
        }
        let cosine = cosine_similarity(ref_logits, cand_logits);
        let k = 5usize.min(ref_logits.len());
        let ref_top5 = top_k_indices(ref_logits, k);
        let cand_top5 = top_k_indices(cand_logits, k);
        let ref_set: HashSet<usize> = ref_top5.iter().copied().collect();
        let top5_overlap = cand_top5.iter().filter(|idx| ref_set.contains(idx)).count();
        let argmax_in_top5 = ref_set.contains(&cand_top5[0]);

        let mut failures = Vec::new();
        if cosine.is_nan() || cosine <= self.min_cosine {
            failures.push(format!("cosine {cosine:.4} <= {:.4}", self.min_cosine));
        }
        if top5_overlap < self.min_top5_overlap {
            failures.push(format!(
                "top5_overlap {top5_overlap} < {}",
                self.min_top5_overlap
            ));
        }
        if self.require_argmax_in_top5 && !argmax_in_top5 {
            failures.push("candidate argmax not in reference top5".into());
        }
        let passed = failures.is_empty();
        let reason = if passed {
            None
        } else {
            Some(failures.join("; "))
        };
        Ok(KvQualityOutcome {
            passed,
            cosine,
            top5_overlap,
            argmax_in_top5,
            reason,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TensorParityRow {
    pub name: String,
    pub len: usize,
    pub cosine_sim: f64,
    pub rel_l2: f64,
    pub max_ulps: i64,
    pub logit_report: Option<LogitParityReport>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActivationDirReport {
    pub ref_geometry: GeometryManifest,
    pub cand_geometry: GeometryManifest,
    pub worst_verdict: Verdict,
    pub rows: Vec<TensorParityRow>,
}

#[derive(Clone, Debug)]
struct ManifestTsvEntry {
    name: String,
    rel_file: String,
    expected_len: Option<usize>,
}

fn load_dir_geometry(dir: &Path) -> Result<GeometryManifest, VerifyError> {
    for candidate in ["geometry.manifest", "geometry.txt", "geometry.kv"] {
        let p = dir.join(candidate);
        if p.exists() {
            return GeometryManifest::from_file(&p);
        }
    }
    Err(VerifyError::GeometryError(format!(
        "missing geometry manifest in {}",
        dir.display()
    )))
}

fn load_manifest_tsv(dir: &Path) -> Result<Vec<ManifestTsvEntry>, VerifyError> {
    let path = dir.join("manifest.tsv");
    let meta = fs::metadata(&path).map_err(|e| {
        VerifyError::ParityError(format!("cannot stat {}: {e}", path.display()))
    })?;
    if meta.len() == 0 {
        return Err(VerifyError::ParityError(format!(
            "manifest.tsv in {} is empty",
            dir.display()
        )));
    }
    let raw = fs::read_to_string(&path)?;
    let mut entries = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if idx == 0 && (cols[0] == "name" || cols[0] == "tensor") {
            continue;
        }
        if cols.len() < 2 {
            return Err(VerifyError::ParityError(format!(
                "malformed manifest.tsv row {} in {}",
                idx + 1,
                dir.display()
            )));
        }
        let expected_len = if cols.len() >= 3 {
            Some(cols[2].trim().parse::<usize>().map_err(|_| {
                VerifyError::ParityError(format!(
                    "invalid element count {:?} at row {}",
                    cols[2],
                    idx + 1
                ))
            })?)
        } else {
            None
        };
        entries.push(ManifestTsvEntry {
            name: cols[0].trim().to_string(),
            rel_file: cols[1].trim().to_string(),
            expected_len,
        });
    }
    if entries.is_empty() {
        return Err(VerifyError::ParityError(format!(
            "manifest.tsv in {} has zero tensor rows",
            dir.display()
        )));
    }
    Ok(entries)
}

fn read_f32_tensor_file(path: &Path, expected_len: Option<usize>) -> Result<Vec<f32>, VerifyError> {
    let bytes = fs::read(path).map_err(|e| {
        VerifyError::ParityError(format!("cannot read tensor {}: {e}", path.display()))
    })?;
    if bytes.is_empty() || bytes.len() % 4 != 0 {
        return Err(VerifyError::ParityError(format!(
            "tensor {} byte length {} is empty or not divisible by 4",
            path.display(),
            bytes.len()
        )));
    }
    let count = bytes.len() / 4;
    if let Some(exp) = expected_len
        && exp != count
    {
        return Err(VerifyError::ParityError(format!(
            "tensor {} element count {} != manifest len {exp}",
            path.display(),
            count
        )));
    }
    let mut out = Vec::with_capacity(count);
    for &chunk in bytes.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

pub fn compare_activation_dirs(
    ref_dir: &Path,
    cand_dir: &Path,
    expected_geom: Option<&GeometryManifest>,
    band: &CalibrationBand,
) -> Result<ActivationDirReport, VerifyError> {
    // Validate geometry metadata before touching any activation float buffers.
    let ref_geom = load_dir_geometry(ref_dir)?;
    let cand_geom = load_dir_geometry(cand_dir)?;
    ref_geom.verify_dimensions_match(&cand_geom)?;
    if let Some(exp) = expected_geom {
        ref_geom.verify_dimensions_match(exp)?;
        cand_geom.verify_dimensions_match(exp)?;
    }

    let ref_entries = load_manifest_tsv(ref_dir)?;
    let cand_entries = load_manifest_tsv(cand_dir)?;
    if ref_entries.len() != cand_entries.len() {
        return Err(VerifyError::ParityError(format!(
            "manifest.tsv row count mismatch: {} vs {}",
            ref_entries.len(),
            cand_entries.len()
        )));
    }

    let cand_by_name: HashMap<&str, &ManifestTsvEntry> = cand_entries
        .iter()
        .map(|e| (e.name.as_str(), e))
        .collect();

    let mut rows = Vec::with_capacity(ref_entries.len());
    let mut worst_verdict = Verdict::Match;

    for (step, ref_ent) in ref_entries.iter().enumerate() {
        let Some(cand_ent) = cand_by_name.get(ref_ent.name.as_str()) else {
            return Err(VerifyError::ParityError(format!(
                "tensor {:?} missing from candidate manifest.tsv",
                ref_ent.name
            )));
        };
        let ref_vals = read_f32_tensor_file(&ref_dir.join(&ref_ent.rel_file), ref_ent.expected_len)?;
        let cand_vals =
            read_f32_tensor_file(&cand_dir.join(&cand_ent.rel_file), cand_ent.expected_len)?;
        if ref_vals.len() != cand_vals.len() {
            return Err(VerifyError::ParityError(format!(
                "tensor {:?} length mismatch: {} vs {}",
                ref_ent.name,
                ref_vals.len(),
                cand_vals.len()
            )));
        }

        let cos = cosine_similarity(&ref_vals, &cand_vals);
        let rl2 = rel_l2(&ref_vals, &cand_vals);
        let max_ulps = ref_vals
            .iter()
            .zip(cand_vals.iter())
            .map(|(&a, &b)| ulps_between(a, b))
            .max()
            .unwrap_or(0);

        let logit_report = if ref_ent.name.contains("logit") {
            let report = compare_logits(&ref_vals, &cand_vals, band, step)?;
            worst_verdict = worst_verdict.max(report.verdict);
            Some(report)
        } else {
            if rl2 > 1e-1 || cos < 0.99 {
                worst_verdict = worst_verdict.max(Verdict::Wrong);
            } else if rl2 > 1e-3 {
                worst_verdict = worst_verdict.max(Verdict::Drift);
            }
            None
        };

        rows.push(TensorParityRow {
            name: ref_ent.name.clone(),
            len: ref_vals.len(),
            cosine_sim: cos,
            rel_l2: rl2,
            max_ulps,
            logit_report,
        });
    }

    Ok(ActivationDirReport {
        ref_geometry: ref_geom,
        cand_geometry: cand_geom,
        worst_verdict,
        rows,
    })
}

pub type TapCallback = Arc<dyn Fn(&str, &[f32]) + Send + Sync>;

pub struct LayerTap {
    enabled: AtomicBool,
    generation: AtomicU64,
    callback: RwLock<Option<TapCallback>>,
}

pub struct TapGuard<'a> {
    tap: &'a LayerTap,
    generation: u64,
}

impl Default for LayerTap {
    fn default() -> Self {
        Self::new()
    }
}

impl LayerTap {
    pub const fn new() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            callback: RwLock::new(None),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    pub fn install(&self, cb: TapCallback) -> TapGuard<'_> {
        let mut slot = self
            .callback
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let next_gen = self.generation.fetch_add(1, Ordering::AcqRel) + 1;
        *slot = Some(cb);
        self.enabled.store(true, Ordering::Release);
        TapGuard {
            tap: self,
            generation: next_gen,
        }
    }

    #[inline]
    pub fn emit(&self, layer_name: &str, tensor: &[f32]) {
        if !self.enabled.load(Ordering::Acquire) {
            return;
        }
        let cb = {
            let guard = self
                .callback
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.as_ref().map(Arc::clone)
        };
        if let Some(f) = cb {
            f(layer_name, tensor);
        }
    }
}

impl Drop for TapGuard<'_> {
    fn drop(&mut self) {
        let mut slot = self
            .tap
            .callback
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if self.tap.generation.load(Ordering::Acquire) == self.generation {
            self.tap.enabled.store(false, Ordering::Release);
            *slot = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::CalibrationBand;

    #[test]
    fn calibration_band_for_quant_mode_respects_nvfp4_and_keeps_fp_strict() {
        assert_eq!(CalibrationBand::for_quant_mode("bf16"), CalibrationBand::default());
        assert_eq!(CalibrationBand::for_quant_mode("fp8"), CalibrationBand::default());
        assert_eq!(CalibrationBand::for_quant_mode("f32"), CalibrationBand::default());

        let nvfp4 = CalibrationBand::for_quant_mode("nvfp4");
        assert_eq!(nvfp4, CalibrationBand::nvfp4_vs_fp32());
        assert!(nvfp4.wrong_kl > CalibrationBand::default().wrong_kl);
        assert!(nvfp4.noise_kl > CalibrationBand::default().noise_kl);
    }
}
