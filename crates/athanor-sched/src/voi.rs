use crate::SchedError;
use athanor_ir::plan::BatchLadder;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StepUncertainty {
    pub logit_entropy: f32,
    pub top1_top2_margin: f32,
    pub draft_accept_ema: f32,
    pub last_accepted: usize,
    pub hidden_norm_delta: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiDecision {
    pub draft_block_b: usize,
    pub verifier_lookahead: usize,
    pub precision_tier: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VoiConfig {
    pub cum_vt: f32,
    pub ladder_vt: f32,
    pub margin_warn: f32,
    pub margin_crit: f32,
    pub entropy_warn: f32,
    pub entropy_crit: f32,
    pub accept_crit: f32,
    pub norm_warn: f32,
    pub norm_crit: f32,
    pub ema_decay: f32,
    pub min_block_b: usize,
    pub max_block_b: usize,
}

impl Default for VoiConfig {
    fn default() -> Self {
        Self {
            cum_vt: 0.45,
            ladder_vt: 0.40,
            margin_warn: 0.15,
            margin_crit: 0.04,
            entropy_warn: 2.5,
            entropy_crit: 4.5,
            accept_crit: 0.20,
            norm_warn: 1.5,
            norm_crit: 3.0,
            ema_decay: 0.90,
            min_block_b: 1,
            max_block_b: 15,
        }
    }
}

pub struct VoiController {
    pub cfg: VoiConfig,
    ladder: Vec<u32>,
}

impl VoiController {
    pub fn new(cfg: VoiConfig) -> Result<Self, SchedError> {
        if cfg.max_block_b < cfg.min_block_b {
            return Err(SchedError::InvalidConfig(format!(
                "max_block_b {} < min_block_b {}",
                cfg.max_block_b, cfg.min_block_b
            )));
        }
        let max_lookahead = (cfg.max_block_b + 1) as u32;
        let mut ladder = BatchLadder::build(max_lookahead.max(1));
        if ladder.is_empty() {
            ladder.push(1);
        }
        Ok(Self { cfg, ladder })
    }

    pub fn ladder(&self) -> &[u32] {
        &self.ladder
    }

    /// Computes per-step max probabilities from `[steps, vocab_size]` logits using exact `T > 0`
    /// temperature scaling in `f64`.
    pub fn dflash2_sampled_max_probs(
        logits: &[f32],
        vocab_size: usize,
        temperature: f32,
        out: &mut Vec<f32>,
    ) -> Result<(), SchedError> {
        if vocab_size == 0 {
            return Err(SchedError::InvalidConfig("vocab_size must be > 0".into()));
        }
        if !logits.len().is_multiple_of(vocab_size) {
            return Err(SchedError::LengthMismatch {
                expected: logits.len().div_ceil(vocab_size) * vocab_size,
                got: logits.len(),
            });
        }
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(SchedError::InvalidConfig(format!(
                "invalid temperature {temperature}"
            )));
        }

        out.clear();
        let steps = logits.len() / vocab_size;
        let inv_temp = if temperature > 0.0 {
            1.0 / (temperature as f64)
        } else {
            1.0
        };

        for s in 0..steps {
            let row = &logits[s * vocab_size..(s + 1) * vocab_size];
            let mut max_scaled = f64::NEG_INFINITY;
            for &raw in row {
                if raw.is_finite() {
                    let scaled = (raw as f64) * inv_temp;
                    if scaled > max_scaled {
                        max_scaled = scaled;
                    }
                }
            }
            if !max_scaled.is_finite() {
                out.push(0.0);
                continue;
            }
            let mut sum_exp = 0.0_f64;
            for &raw in row {
                if raw.is_finite() {
                    sum_exp += ((raw as f64) * inv_temp - max_scaled).exp();
                }
            }
            // Maximum entry has exp(0) = 1.0, so max probability is 1.0 / sum_exp.
            let max_p = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
            out.push((max_p as f32).clamp(0.0, 1.0));
        }
        Ok(())
    }

    pub fn dflash2_selector_cum_vt(
        step_probs: &[f32],
        cum_vt: f32,
        min_b: usize,
        max_b: usize,
    ) -> usize {
        let cap = max_b.min(step_probs.len());
        let mut cum = 1.0_f64;
        let mut chosen = 0usize;
        let threshold = (cum_vt.clamp(0.0, 1.0)) as f64;

        for &p_raw in step_probs.iter().take(cap) {
            let p = if p_raw.is_finite() {
                (p_raw as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
            cum *= p;
            if cum >= threshold {
                chosen += 1;
            } else {
                break;
            }
        }
        chosen.clamp(min_b.min(cap), cap)
    }

    /// Snaps a candidate draft block size onto the discrete `BatchLadder` lookahead rungs
    /// under `ladder_vt`, returning `(draft_block_b, verifier_lookahead)`.
    pub fn ladder_vt(&self, step_probs: &[f32], target_b: usize) -> (usize, usize) {
        let desired_lookahead = (target_b + 1) as u32;
        let mut best_rung = self.ladder[0] as usize;
        let mut cum = 1.0_f64;
        let mut cum_len = 0usize;
        let threshold = self.cfg.ladder_vt.clamp(0.0, 1.0) as f64;

        for &rung in &self.ladder {
            let rung_usize = rung as usize;
            let need_b = rung_usize.saturating_sub(1);
            if rung <= desired_lookahead {
                best_rung = rung_usize;
                continue;
            }
            // Allow promoting one rung upward only if cumulative survival up to `need_b` clears ladder_vt.
            while cum_len < need_b && cum_len < step_probs.len() {
                let p = step_probs[cum_len];
                cum *= if p.is_finite() {
                    (p as f64).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                cum_len += 1;
            }
            if need_b <= step_probs.len() && need_b <= self.cfg.max_block_b && cum >= threshold {
                best_rung = rung_usize;
            }
            break;
        }

        let snapped_b = best_rung
            .saturating_sub(1)
            .clamp(self.cfg.min_block_b, self.cfg.max_block_b);
        (snapped_b, snapped_b + 1)
    }

    pub fn update_ema(&self, prev_ema: f32, accepted: usize, drafted: usize) -> f32 {
        if drafted == 0 {
            return prev_ema;
        }
        let rate = (accepted as f32 / drafted as f32).clamp(0.0, 1.0);
        let d = self.cfg.ema_decay.clamp(0.0, 0.9999);
        d * prev_ema + (1.0 - d) * rate
    }

    pub fn decide(&self, unc: &StepUncertainty, step_probs: &[f32]) -> VoiDecision {
        let base_b = Self::dflash2_selector_cum_vt(
            step_probs,
            self.cfg.cum_vt,
            self.cfg.min_block_b,
            self.cfg.max_block_b,
        );

        let non_finite = !unc.logit_entropy.is_finite()
            || !unc.top1_top2_margin.is_finite()
            || !unc.draft_accept_ema.is_finite()
            || !unc.hidden_norm_delta.is_finite();

        let crit = non_finite
            || (unc.top1_top2_margin <= self.cfg.margin_crit
                && unc.logit_entropy >= self.cfg.entropy_crit)
            || unc.draft_accept_ema < self.cfg.accept_crit
            || unc.hidden_norm_delta >= self.cfg.norm_crit;

        let warn = !crit
            && (unc.top1_top2_margin <= self.cfg.margin_warn
                || unc.logit_entropy >= self.cfg.entropy_warn
                || unc.hidden_norm_delta >= self.cfg.norm_warn
                || unc.last_accepted == 0);

        let (precision_tier, escalated_b) = if crit {
            (2u8, self.cfg.min_block_b)
        } else if warn {
            let shrunk = (base_b / 2).max(self.cfg.min_block_b);
            (1u8, shrunk)
        } else {
            (0u8, base_b)
        };

        let (mut draft_block_b, mut verifier_lookahead) = self.ladder_vt(step_probs, escalated_b);
        if precision_tier > 0 && draft_block_b > escalated_b {
            draft_block_b = escalated_b.max(self.cfg.min_block_b);
            verifier_lookahead = draft_block_b + 1;
        }
        VoiDecision {
            draft_block_b,
            verifier_lookahead,
            precision_tier,
        }
    }
}
