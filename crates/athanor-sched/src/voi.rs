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

/// Discounted conjugate Beta(alpha, beta) posterior over conditional token acceptance.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConjugateBeta {
    pub alpha: f64,
    pub beta: f64,
}

impl ConjugateBeta {
    pub fn from_prior(mean: f64, strength: f64) -> Self {
        let p = mean.clamp(0.01, 0.99);
        let s = strength.max(0.5);
        Self {
            alpha: p * s,
            beta: (1.0 - p) * s,
        }
    }

    #[inline]
    pub fn mean(&self) -> f64 {
        let denom = self.alpha + self.beta;
        if denom > 0.0 { self.alpha / denom } else { 0.5 }
    }

    pub fn observe(&mut self, accepted: bool, decay: f64, cap: f64) {
        let d = decay.clamp(0.5, 0.9999);
        self.alpha = self.alpha * d + if accepted { 1.0 } else { 0.0 };
        self.beta = self.beta * d + if accepted { 0.0 } else { 1.0 };
        let sum = self.alpha + self.beta;
        if sum > cap {
            let scale = cap / sum;
            self.alpha *= scale;
            self.beta *= scale;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpecArbiterPlan {
    PlainDecode,
    AutomatonForced { count: usize },
    DFlash1Hop { verify_width: usize },
    DFlashPlusSuffix { verify_width: usize, dflash_k: usize, suffix_k: usize },
    DFlash2Hop { verify_width: usize },
    SuffixOnly { verify_width: usize },
}

/// Bayesian Value-of-Information speculative arbiter maximizing E[accepted_tokens] / E[round_ms]
/// across captured CUDA graph widths {1, 4, 8, 12, 16}.
const DEFAULT_VERIFY_MS: [f64; 5] = [2.25, 2.75, 3.45, 4.10, 4.75];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BayesianVoiArbiter {
    pub dflash_pos_post: [ConjugateBeta; 14],
    pub suffix_pos_post: [ConjugateBeta; 15],
    pub dflash_round_ms: f64,
    pub verify_ms: [f64; 5], // widths [1, 4, 8, 12, 16]
    #[serde(default)]
    pub has_obs: [bool; 5],
    #[serde(default)]
    pub has_dflash_obs: bool,
    pub posterior_decay: f64,
    pub two_hop_conf_threshold: f64,
}

impl Default for BayesianVoiArbiter {
    fn default() -> Self {
        let df_priors = [
            0.90, 0.82, 0.74, 0.67, 0.61, 0.55, 0.50,
            0.46, 0.42, 0.38, 0.35, 0.32, 0.30, 0.28,
        ];
        let mut dflash_pos_post = [ConjugateBeta::from_prior(0.5, 4.0); 14];
        for (i, &p) in df_priors.iter().enumerate() {
            dflash_pos_post[i] = ConjugateBeta::from_prior(p, 4.0);
        }
        let mut suffix_pos_post = [ConjugateBeta::from_prior(0.65, 3.0); 15];
        for (i, slot) in suffix_pos_post.iter_mut().enumerate() {
            let prior = (0.78 - 0.035 * (i as f64)).clamp(0.25, 0.88);
            *slot = ConjugateBeta::from_prior(prior, 3.0);
        }
        Self {
            dflash_pos_post,
            suffix_pos_post,
            dflash_round_ms: 0.72,
            verify_ms: DEFAULT_VERIFY_MS,
            has_obs: [false; 5],
            has_dflash_obs: false,
            posterior_decay: 0.94,
            two_hop_conf_threshold: 0.22,
        }
    }
}

impl BayesianVoiArbiter {
    pub fn width_cost_ms(&self, width: usize) -> f64 {
        match width {
            0..=1 => self.verify_ms[0],
            2..=4 => self.verify_ms[1],
            5..=8 => self.verify_ms[2],
            9..=12 => self.verify_ms[3],
            _ => self.verify_ms[4],
        }
    }

    pub fn update_step_cost(&mut self, width: usize, verify_ms: f64, dflash_ms: Option<f64>) {
        if verify_ms.is_finite() && verify_ms > 0.0 {
            let idx = match width {
                0..=1 => 0,
                2..=4 => 1,
                5..=8 => 2,
                9..=12 => 3,
                _ => 4,
            };
            if self.has_obs[idx] {
                self.verify_ms[idx] = 0.85 * self.verify_ms[idx] + 0.15 * verify_ms;
            } else {
                self.verify_ms[idx] = verify_ms;
                self.has_obs[idx] = true;
            }
            let (obs_sum, def_sum) = self
                .verify_ms
                .iter()
                .zip(DEFAULT_VERIFY_MS)
                .zip(self.has_obs)
                .filter(|((_, _), seen)| *seen)
                .fold((0.0_f64, 0.0_f64), |(o, d), ((cur, def), _)| (o + *cur, d + def));
            if def_sum > 0.0 {
                let scale = obs_sum / def_sum;
                for ((cur, def), seen) in self
                    .verify_ms
                    .iter_mut()
                    .zip(DEFAULT_VERIFY_MS)
                    .zip(self.has_obs)
                {
                    if !seen {
                        *cur = def * scale;
                    }
                }
            }
        }
        if let Some(df) = dflash_ms
            && df.is_finite()
            && df > 0.0
        {
            if self.has_dflash_obs {
                self.dflash_round_ms = 0.85 * self.dflash_round_ms + 0.15 * df;
            } else {
                self.dflash_round_ms = df;
                self.has_dflash_obs = true;
            }
        }
    }

    pub fn observe_dflash_round(&mut self, drafted: usize, accepted: usize) {
        let cap = 32.0;
        for i in 0..drafted.min(self.dflash_pos_post.len()) {
            if i < accepted {
                self.dflash_pos_post[i].observe(true, self.posterior_decay, cap);
            } else if i == accepted {
                self.dflash_pos_post[i].observe(false, self.posterior_decay, cap);
                break;
            }
        }
    }

    pub fn observe_suffix_round(&mut self, drafted: usize, accepted: usize) {
        let cap = 32.0;
        for i in 0..drafted.min(self.suffix_pos_post.len()) {
            if i < accepted {
                self.suffix_pos_post[i].observe(true, self.posterior_decay, cap);
            } else if i == accepted {
                self.suffix_pos_post[i].observe(false, self.posterior_decay, cap);
                break;
            }
        }
    }

    pub fn expected_dflash_tokens(&self, k: usize, slot_probs: Option<&[f32]>) -> f64 {
        let mut expected = 1.0;
        let mut surv = 1.0;
        for i in 0..k.min(self.dflash_pos_post.len()) {
            let post_p = self.dflash_pos_post[i].mean();
            let eff_p = if let Some(sp) = slot_probs
                && i < sp.len()
                && sp[i].is_finite()
            {
                let obs = (sp[i] as f64).clamp(0.05, 0.99);
                0.5 * post_p + 0.5 * obs
            } else {
                post_p
            };
            surv *= eff_p;
            expected += surv;
        }
        expected
    }

    pub fn choose_pre_draft(
        &self,
        forced_automaton_tokens: usize,
        suffix_only_k: usize,
        allow_dflash: bool,
    ) -> SpecArbiterPlan {
        if forced_automaton_tokens >= 2 {
            return SpecArbiterPlan::AutomatonForced {
                count: forced_automaton_tokens.min(15),
            };
        }
        let plain_rate = 1.0 / self.verify_ms[0].max(1e-3);
        let mut best_rate = plain_rate;
        let mut best_plan = SpecArbiterPlan::PlainDecode;

        if suffix_only_k > 0 {
            let mut surv = 1.0;
            let mut exp_tok = 1.0;
            for i in 0..suffix_only_k.min(15) {
                surv *= self.suffix_pos_post[i].mean();
                exp_tok += surv;
            }
            let width = (suffix_only_k + 1).clamp(1, 16);
            let snapped = snap_width(width);
            let rate = exp_tok / self.width_cost_ms(snapped).max(1e-3);
            if rate > best_rate * 1.02 {
                best_rate = rate;
                best_plan = SpecArbiterPlan::SuffixOnly { verify_width: snapped };
            }
        }

        if allow_dflash {
            let exp_df = self.expected_dflash_tokens(7, None);
            let df_rate = exp_df / (self.verify_ms[2] + self.dflash_round_ms).max(1e-3);
            if df_rate > best_rate {
                return SpecArbiterPlan::DFlash1Hop { verify_width: 8 };
            }
        }
        best_plan
    }

    pub fn choose_post_dflash1(
        &self,
        slot_probs: &[f32],
        suffix_extend_k: usize,
        allow_two_hop: bool,
    ) -> SpecArbiterPlan {
        let mut prod_p = 1.0;
        for &p in slot_probs.iter().take(7) {
            if p.is_finite() {
                prod_p *= (p as f64).clamp(0.05, 1.0);
            }
        }

        let exp_7 = self.expected_dflash_tokens(7, Some(slot_probs));
        let mut best_rate = exp_7 / (self.verify_ms[2] + self.dflash_round_ms).max(1e-3);
        let mut best_plan = SpecArbiterPlan::DFlash1Hop { verify_width: 8 };

        if suffix_extend_k >= 2 {
            let use_suf = suffix_extend_k.min(8);
            let target_w = snap_width(8 + use_suf);
            let avail_suf = target_w.saturating_sub(8);
            let mut surv = 1.0;
            for &p in slot_probs.iter().take(7) {
                surv *= (p as f64).clamp(0.05, 0.99);
            }
            let mut exp_ext = exp_7;
            for i in 0..avail_suf.min(15) {
                surv *= self.suffix_pos_post[i].mean();
                exp_ext += surv;
            }
            let rate_ext = exp_ext / (self.width_cost_ms(target_w) + self.dflash_round_ms).max(1e-3);
            if rate_ext > best_rate * 1.02 {
                best_rate = rate_ext;
                best_plan = SpecArbiterPlan::DFlashPlusSuffix {
                    verify_width: target_w,
                    dflash_k: 7,
                    suffix_k: avail_suf,
                };
            }
        }

        if allow_two_hop && prod_p >= self.two_hop_conf_threshold {
            let exp_14 = self.expected_dflash_tokens(14, Some(slot_probs));
            let rate_2hop = exp_14 / (self.verify_ms[4] + 2.0 * self.dflash_round_ms).max(1e-3);
            if rate_2hop > best_rate * 1.03 {
                return SpecArbiterPlan::DFlash2Hop { verify_width: 16 };
            }
        }

        best_plan
    }
}

fn snap_width(w: usize) -> usize {
    if w <= 1 {
        1
    } else if w <= 4 {
        4
    } else if w <= 8 {
        8
    } else if w <= 12 {
        12
    } else {
        16
    }
}
