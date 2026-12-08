use athanor_sched::spec::SplitMix64;
use athanor_verify::VerifyError;
use athanor_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask};
use std::cmp::Ordering;

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub min_p: f32,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub dry_count_multiplier: f32,
    pub dry_count_base: f32,
    pub dry_count_allowed: usize,
    pub dry_count_min_match: usize,
    pub dry_penalty_last_n: usize,
    pub dry_sequence_breakers: Vec<u32>,
}

pub type SamplingParams = Qwen4SamplingParams;

impl Default for Qwen4SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 0x4154_484E_4F52_0001,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            min_p: 0.0,
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 2,
            dry_count_multiplier: 0.0,
            dry_count_base: 1.75,
            dry_count_allowed: 3,
            dry_count_min_match: 2,
            dry_penalty_last_n: 256,
            dry_sequence_breakers: Vec::new(),
        }
    }
}

impl Qwen4SamplingParams {
    pub fn interactive_default() -> Self {
        Self {
            dry_count_multiplier: 0.8,
            dry_count_base: 1.75,
            dry_count_allowed: 3,
            dry_count_min_match: 2,
            dry_penalty_last_n: 256,
            ..Self::default()
        }
    }

    pub fn has_token_penalties(&self) -> bool {
        let has_rep = self.repetition_penalty.is_finite()
            && self.repetition_penalty > 0.0
            && self.repetition_penalty != 1.0;
        let has_pres = self.presence_penalty.is_finite() && self.presence_penalty != 0.0;
        let has_freq = self.frequency_penalty.is_finite() && self.frequency_penalty != 0.0;
        has_rep || has_pres || has_freq
    }

    pub fn has_dry(&self) -> bool {
        if self.dry_penalty_last_n == 0 {
            return false;
        }
        let classic = self.dry_multiplier.is_finite()
            && self.dry_multiplier > 0.0
            && self.dry_base.is_finite()
            && self.dry_base > 0.0;
        let count_only = self.dry_count_multiplier.is_finite()
            && self.dry_count_multiplier > 0.0
            && self.dry_count_base.is_finite()
            && self.dry_count_base > 0.0
            && self.dry_count_min_match > 0;
        classic || count_only
    }

    pub fn needs_full_logits(&self, recent_tokens: &[u32], logit_bias: Option<(u32, f64)>) -> bool {
        self.has_token_penalties()
            || logit_bias.is_some_and(|(_, b)| b.is_finite() && b != 0.0)
            || !compute_dry_penalties(recent_tokens, self).is_empty()
    }

    pub fn greedy_argmax_unaffected(
        &self,
        argmax_tok: u32,
        recent_tokens: &[u32],
        logit_bias: Option<(u32, f64)>,
    ) -> bool {
        if let Some((btok, bias_val)) = logit_bias {
            if !bias_val.is_finite() {
                return false;
            }
            if bias_val > 0.0 && btok != argmax_tok {
                return false;
            }
            if bias_val < 0.0 && btok == argmax_tok {
                return false;
            }
        }
        let argmax_recent = recent_tokens.contains(&argmax_tok);
        let use_rep = self.repetition_penalty.is_finite()
            && self.repetition_penalty > 0.0
            && self.repetition_penalty != 1.0;
        if use_rep {
            if self.repetition_penalty < 1.0 && !recent_tokens.is_empty() {
                return false;
            }
            if self.repetition_penalty > 1.0 && argmax_recent {
                return false;
            }
        }
        if !self.frequency_penalty.is_finite() || !self.presence_penalty.is_finite() {
            return false;
        }
        if (self.frequency_penalty < 0.0 || self.presence_penalty < 0.0) && !recent_tokens.is_empty()
        {
            return false;
        }
        if (self.frequency_penalty > 0.0 || self.presence_penalty > 0.0) && argmax_recent {
            return false;
        }
        if self.has_dry() {
            for (t, p) in compute_dry_penalties(recent_tokens, self) {
                if !p.is_finite() || p < 0.0 || (p > 0.0 && t == argmax_tok) {
                    return false;
                }
            }
        }
        true
    }
}

pub fn compute_dry_penalties(recent_tokens: &[u32], params: &SamplingParams) -> Vec<(u32, f64)> {
    if !params.has_dry() || recent_tokens.len() < 2 {
        return Vec::new();
    }
    let win = &recent_tokens[recent_tokens.len().saturating_sub(params.dry_penalty_last_n)..];
    let n = win.len();
    if n < 2 {
        return Vec::new();
    }

    let mut out: Vec<(u32, f64)> = Vec::new();

    let classic_active = params.dry_multiplier.is_finite()
        && params.dry_multiplier > 0.0
        && params.dry_base.is_finite()
        && params.dry_base > 0.0;
    if classic_active {
        let min_m = params.dry_allowed_length.max(1);
        if n > min_m {
            let breakers = &params.dry_sequence_breakers;
            let mut s_max = 0usize;
            while s_max < n && !breakers.contains(&win[n - 1 - s_max]) {
                s_max += 1;
            }
            if s_max >= min_m && win[..n - 1].contains(&win[n - 1]) {
                let mut z_stack = [0usize; 512];
                let mut z_heap = Vec::new();
                let z: &mut [usize] = if n <= 512 {
                    &mut z_stack[..n]
                } else {
                    z_heap.resize(n, 0);
                    &mut z_heap
                };

                let mut raw_matches: Vec<(u32, usize)> = Vec::new();
                let mut l = 0usize;
                let mut r = 0usize;
                for idx in 1..n {
                    let mut zi = if idx <= r {
                        (r - idx + 1).min(z[idx - l])
                    } else {
                        0
                    };
                    while idx + zi < n && win[n - 1 - zi] == win[n - 1 - (idx + zi)] {
                        zi += 1;
                    }
                    z[idx] = zi;
                    if idx + zi > r + 1 {
                        l = idx;
                        r = idx + zi - 1;
                    }
                    let m = zi.min(s_max);
                    if m >= min_m {
                        raw_matches.push((win[n - idx], m));
                    }
                }
                if !raw_matches.is_empty() {
                    raw_matches.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
                    raw_matches.dedup_by(|a, b| a.0 == b.0);
                    for (tok, m) in raw_matches {
                        let exp = (m as i32) - (params.dry_allowed_length as i32);
                        let mut pen =
                            (params.dry_multiplier as f64) * (params.dry_base as f64).powi(exp);
                        if !pen.is_finite() {
                            pen = 1e30;
                        }
                        if pen > 0.0 {
                            out.push((tok, pen));
                        }
                    }
                }
            }
        }
    }

    let count_active = params.dry_count_multiplier.is_finite()
        && params.dry_count_multiplier > 0.0
        && params.dry_count_base.is_finite()
        && params.dry_count_base > 0.0
        && params.dry_count_min_match > 0;
    if count_active {
        let k = params.dry_count_min_match;
        let min_c = params.dry_count_allowed.max(1);
        if n >= k + min_c {
            let tail = &win[n - k..];
            let mut stack_hits = [0u32; 64];
            let mut hit_len = 0usize;
            let mut spill: Vec<u32> = Vec::new();
            let limit = n - k;
            for start in 0..limit {
                if &win[start..start + k] == tail {
                    let next_tok = win[start + k];
                    if spill.is_empty() {
                        if hit_len < stack_hits.len() {
                            stack_hits[hit_len] = next_tok;
                            hit_len += 1;
                        } else {
                            spill.extend_from_slice(&stack_hits);
                            spill.push(next_tok);
                        }
                    } else {
                        spill.push(next_tok);
                    }
                }
            }
            let hits: &mut [u32] = if !spill.is_empty() {
                &mut spill
            } else if hit_len >= min_c {
                &mut stack_hits[..hit_len]
            } else {
                &mut []
            };
            if !hits.is_empty() {
                hits.sort_unstable();
                let mut idx = 0usize;
                while idx < hits.len() {
                    let tok = hits[idx];
                    let start = idx;
                    idx += 1;
                    while idx < hits.len() && hits[idx] == tok {
                        idx += 1;
                    }
                    let c = idx - start;
                    if c >= min_c {
                        let exp = (c as i32) - (params.dry_count_allowed as i32);
                        let mut pen = (params.dry_count_multiplier as f64)
                            * (params.dry_count_base as f64).powi(exp);
                        if !pen.is_finite() {
                            pen = 1e30;
                        }
                        if pen > 0.0 {
                            out.push((tok, pen));
                        }
                    }
                }
            }
        }
    }

    if out.len() > 1 {
        out.sort_unstable_by_key(|a| a.0);
        let mut write = 0usize;
        for read in 1..out.len() {
            if out[read].0 == out[write].0 {
                out[write].1 += out[read].1;
            } else {
                write += 1;
                out[write] = out[read];
            }
        }
        out.truncate(write + 1);
    }
    out
}

struct LogitAdjustments {
    recent_counts: Vec<(u32, u32)>,
    dry_penalties: Vec<(u32, f64)>,
    rep_penalty: f64,
    use_rep: bool,
    freq_penalty: f64,
    pres_penalty: f64,
    logit_bias: Option<(u32, f64)>,
}

impl LogitAdjustments {
    fn build(
        recent_tokens: &[u32],
        vocab_size: usize,
        params: &Qwen4SamplingParams,
        logit_bias: Option<(u32, f64)>,
    ) -> Self {
        let use_rep = params.repetition_penalty.is_finite()
            && params.repetition_penalty > 0.0
            && params.repetition_penalty != 1.0;
        let freq_penalty = if params.frequency_penalty.is_finite() {
            params.frequency_penalty as f64
        } else {
            0.0
        };
        let pres_penalty = if params.presence_penalty.is_finite() {
            params.presence_penalty as f64
        } else {
            0.0
        };
        let recent_counts = if (use_rep || freq_penalty != 0.0 || pres_penalty != 0.0)
            && !recent_tokens.is_empty()
        {
            let mut ids: Vec<u32> = recent_tokens
                .iter()
                .copied()
                .filter(|&tok| (tok as usize) < vocab_size)
                .collect();
            ids.sort_unstable();
            let mut counts = Vec::new();
            let mut idx = 0usize;
            while idx < ids.len() {
                let tok = ids[idx];
                let start = idx;
                idx += 1;
                while idx < ids.len() && ids[idx] == tok {
                    idx += 1;
                }
                counts.push((tok, (idx - start) as u32));
            }
            counts
        } else {
            Vec::new()
        };

        let dry_penalties = compute_dry_penalties(recent_tokens, params);
        Self {
            recent_counts,
            dry_penalties,
            rep_penalty: params.repetition_penalty as f64,
            use_rep,
            freq_penalty,
            pres_penalty,
            logit_bias,
        }
    }

    #[inline]
    fn apply(&self, tok: u32, raw: f32, r_cur: &mut usize, d_cur: &mut usize) -> Option<f64> {
        if !raw.is_finite() {
            return None;
        }
        let mut v = raw as f64;
        if !self.recent_counts.is_empty() {
            while *r_cur < self.recent_counts.len() && self.recent_counts[*r_cur].0 < tok {
                *r_cur += 1;
            }
            if *r_cur < self.recent_counts.len() && self.recent_counts[*r_cur].0 == tok {
                let count = self.recent_counts[*r_cur].1;
                if self.use_rep {
                    v = if v > 0.0 {
                        v / self.rep_penalty
                    } else {
                        v * self.rep_penalty
                    };
                    if !v.is_finite() {
                        return None;
                    }
                }
                if self.freq_penalty != 0.0 || self.pres_penalty != 0.0 {
                    v -= self.freq_penalty * (count as f64) + self.pres_penalty;
                    if !v.is_finite() {
                        return None;
                    }
                }
            }
        }
        if !self.dry_penalties.is_empty() {
            while *d_cur < self.dry_penalties.len() && self.dry_penalties[*d_cur].0 < tok {
                *d_cur += 1;
            }
            if *d_cur < self.dry_penalties.len() && self.dry_penalties[*d_cur].0 == tok {
                v -= self.dry_penalties[*d_cur].1;
                if !v.is_finite() {
                    return None;
                }
            }
        }
        if let Some((bias_tok, bias_val)) = self.logit_bias
            && tok == bias_tok
            && bias_val.is_finite()
        {
            v += bias_val;
            if !v.is_finite() {
                return None;
            }
        }
        if v == 0.0 {
            v = 0.0;
        }
        Some(v)
    }

    #[inline]
    fn apply_unordered(&self, tok: u32, raw: f32) -> Option<f64> {
        if !raw.is_finite() {
            return None;
        }
        let mut v = raw as f64;
        if !self.recent_counts.is_empty()
            && let Ok(idx) = self.recent_counts.binary_search_by_key(&tok, |&(t, _)| t)
        {
            let count = self.recent_counts[idx].1;
            if self.use_rep {
                v = if v > 0.0 {
                    v / self.rep_penalty
                } else {
                    v * self.rep_penalty
                };
                if !v.is_finite() {
                    return None;
                }
            }
            if self.freq_penalty != 0.0 || self.pres_penalty != 0.0 {
                v -= self.freq_penalty * (count as f64) + self.pres_penalty;
                if !v.is_finite() {
                    return None;
                }
            }
        }
        if !self.dry_penalties.is_empty()
            && let Ok(idx) = self.dry_penalties.binary_search_by_key(&tok, |&(t, _)| t)
        {
            v -= self.dry_penalties[idx].1;
            if !v.is_finite() {
                return None;
            }
        }
        if let Some((bias_tok, bias_val)) = self.logit_bias
            && tok == bias_tok
            && bias_val.is_finite()
        {
            v += bias_val;
            if !v.is_finite() {
                return None;
            }
        }
        if v == 0.0 {
            v = 0.0;
        }
        Some(v)
    }
}

fn visit_allowed_logits<F>(
    logits: &[f32],
    bitmask: Option<&TokenBitmask>,
    adj: &LogitAdjustments,
    mut f: F,
) where
    F: FnMut(u32, f64),
{
    let mut r_cur = 0usize;
    let mut d_cur = 0usize;

    if let Some(bm) = bitmask {
        let limit = logits.len().min(bm.vocab_size());
        for (w_idx, &word) in bm.words().iter().enumerate() {
            let mut w = word;
            let base = w_idx * 32;
            if base >= limit {
                break;
            }
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let idx = base + tz;
                if idx >= limit {
                    break;
                }
                let tok = idx as u32;
                if let Some(val) = adj.apply(tok, logits[idx], &mut r_cur, &mut d_cur) {
                    f(tok, val);
                }
                w &= w - 1;
            }
        }
    } else {
        for (idx, &raw) in logits.iter().enumerate() {
            let tok = idx as u32;
            if let Some(val) = adj.apply(tok, raw, &mut r_cur, &mut d_cur) {
                f(tok, val);
            }
        }
    }
}

fn build_filtered_nucleus(
    logits: &[f32],
    bitmask: Option<&TokenBitmask>,
    adj: &LogitAdjustments,
    params: &Qwen4SamplingParams,
) -> Vec<(u32, f64)> {
    let inv_temp = 1.0_f64 / (params.temperature as f64);
    let top_p = if params.top_p.is_finite() {
        params.top_p as f64
    } else {
        1.0
    };
    let min_p_active = params.min_p.is_finite() && params.min_p > 0.0;
    let min_p_ln = if min_p_active {
        (params.min_p as f64).ln()
    } else {
        0.0
    };

    let cmp_desc = |(a_tok, a_val): &(u32, f64), (b_tok, b_val): &(u32, f64)| -> Ordering {
        b_val
            .partial_cmp(a_val)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a_tok.cmp(b_tok))
    };

    let mut cands: Vec<(u32, f64)> = if params.top_k > 0 {
        let mut all = Vec::new();
        visit_allowed_logits(logits, bitmask, adj, |tok, v| {
            let scaled = v * inv_temp;
            if scaled.is_finite() {
                all.push((tok, if scaled == 0.0 { 0.0 } else { scaled }));
            }
        });
        if all.is_empty() {
            return Vec::new();
        }
        if params.top_k < all.len() {
            all.select_nth_unstable_by(params.top_k - 1, cmp_desc);
            all.truncate(params.top_k);
        }
        all.sort_unstable_by(cmp_desc);
        if min_p_active {
            let cutoff = all[0].1 + min_p_ln;
            let keep = all.iter().take_while(|&&(_, s)| s >= cutoff).count().max(1);
            all.truncate(keep);
        }
        all
    } else {
        let mut max_scaled = f64::NEG_INFINITY;
        let mut best_tok = None;
        visit_allowed_logits(logits, bitmask, adj, |tok, v| {
            let scaled = v * inv_temp;
            if scaled.is_finite() && (best_tok.is_none() || scaled > max_scaled) {
                max_scaled = scaled;
                best_tok = Some(tok);
            }
        });
        let Some(top1) = best_tok else {
            return Vec::new();
        };
        if top_p <= 0.0 {
            return vec![(top1, 1.0)];
        }
        let min_p_cutoff = if min_p_active {
            max_scaled + min_p_ln
        } else {
            f64::NEG_INFINITY
        };
        let cutoff = if top_p < 1.0 {
            (max_scaled - 16.0).max(min_p_cutoff)
        } else {
            min_p_cutoff
        };
        let mut kept = Vec::new();
        visit_allowed_logits(logits, bitmask, adj, |tok, v| {
            let scaled = v * inv_temp;
            if scaled.is_finite() && scaled >= cutoff {
                kept.push((tok, if scaled == 0.0 { 0.0 } else { scaled }));
            }
        });
        if kept.is_empty() {
            kept.push((top1, if max_scaled == 0.0 { 0.0 } else { max_scaled }));
        } else {
            kept.sort_unstable_by(cmp_desc);
        }
        kept
    };

    if top_p <= 0.0 {
        let top_tok = cands[0].0;
        return vec![(top_tok, 1.0)];
    }

    let max_s = cands[0].1;
    let mut sum_exp = 0.0_f64;
    for (_, s) in &mut cands {
        let e = (*s - max_s).exp();
        *s = e;
        sum_exp += e;
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        let top_tok = cands[0].0;
        return vec![(top_tok, 1.0)];
    }

    if top_p < 1.0 {
        let inv_sum = 1.0 / sum_exp;
        let mut cum = 0.0_f64;
        let mut keep_len = 0usize;
        for &(_, e) in &cands {
            keep_len += 1;
            cum += e * inv_sum;
            if cum >= top_p {
                break;
            }
        }
        cands.truncate(keep_len);
        sum_exp = cands.iter().map(|&(_, e)| e).sum();
    }

    let inv_norm = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
    for (_, e) in &mut cands {
        *e *= inv_norm;
    }
    cands
}

pub fn sample_logits_with_bias(
    logits: &[f32],
    bitmask: Option<&TokenBitmask>,
    forced: Option<&[u32]>,
    recent_tokens: &[u32],
    params: &SamplingParams,
    logit_bias: Option<(u32, f64)>,
    rng: &mut SplitMix64,
) -> Option<u32> {
    if let Some(forced_toks) = forced {
        let &tok = forced_toks.first()?;
        if (tok as usize) >= logits.len() {
            return None;
        }
        if let Some(bm) = bitmask
            && !bm.is_allowed(tok)
        {
            return None;
        }
        return Some(tok);
    }
    if logits.is_empty() {
        return None;
    }

    let adj = LogitAdjustments::build(recent_tokens, logits.len(), params, logit_bias);

    if !params.temperature.is_finite() || params.temperature <= 0.0 {
        let mut best: Option<(u32, f64)> = None;
        visit_allowed_logits(logits, bitmask, &adj, |tok, v| {
            if best.is_none_or(|(_, best_v)| v > best_v) {
                best = Some((tok, v));
            }
        });
        return best.map(|(tok, _)| tok);
    }

    let top_p = if params.top_p.is_finite() {
        params.top_p as f64
    } else {
        1.0
    };
    let min_p_active = params.min_p.is_finite() && params.min_p > 0.0;
    if params.top_k == 0 && top_p >= 1.0 && !min_p_active {
        let inv_temp = 1.0_f64 / (params.temperature as f64);
        let mut max_scaled = f64::NEG_INFINITY;
        let mut best_tok = None;
        visit_allowed_logits(logits, bitmask, &adj, |tok, v| {
            let scaled = v * inv_temp;
            if scaled.is_finite() && (best_tok.is_none() || scaled > max_scaled) {
                max_scaled = scaled;
                best_tok = Some(tok);
            }
        });
        best_tok?;

        let mut sum_exp = 0.0_f64;
        let mut last_tok = None;
        visit_allowed_logits(logits, bitmask, &adj, |tok, v| {
            let scaled = v * inv_temp;
            if scaled.is_finite() {
                sum_exp += (scaled - max_scaled).exp();
                last_tok = Some(tok);
            }
        });
        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            return best_tok;
        }

        let target = rng.next_f64_unit() * sum_exp;
        let mut cdf = 0.0_f64;
        let mut chosen = None;
        visit_allowed_logits(logits, bitmask, &adj, |tok, v| {
            if chosen.is_some() {
                return;
            }
            let scaled = v * inv_temp;
            if scaled.is_finite() {
                cdf += (scaled - max_scaled).exp();
                if cdf > target {
                    chosen = Some(tok);
                }
            }
        });
        return chosen.or(last_tok);
    }

    let cands = build_filtered_nucleus(logits, bitmask, &adj, params);
    if cands.is_empty() {
        return None;
    }
    let total: f64 = cands.iter().map(|&(_, p)| p).sum();
    if total <= 0.0 || !total.is_finite() {
        return Some(cands[0].0);
    }
    let target = rng.next_f64_unit() * total;
    let mut cdf = 0.0_f64;
    let mut last_nonzero = cands[0].0;
    for &(tok, p) in &cands {
        if p > 0.0 {
            last_nonzero = tok;
            cdf += p;
            if cdf > target {
                return Some(tok);
            }
        }
    }
    Some(last_nonzero)
}

pub fn sample_logits(
    logits: &[f32],
    bitmask: Option<&TokenBitmask>,
    forced: Option<&[u32]>,
    recent_tokens: &[u32],
    params: &Qwen4SamplingParams,
    rng: &mut SplitMix64,
) -> Option<u32> {
    sample_logits_with_bias(logits, bitmask, forced, recent_tokens, params, None, rng)
}

pub fn target_probs_from_logits(
    logits: &[f32],
    bitmask: Option<&TokenBitmask>,
    recent_tokens: &[u32],
    params: &Qwen4SamplingParams,
) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0.0_f32; logits.len()];
    let adj = LogitAdjustments::build(recent_tokens, logits.len(), params, None);

    if !params.temperature.is_finite() || params.temperature <= 0.0 {
        let mut best: Option<(u32, f64)> = None;
        visit_allowed_logits(logits, bitmask, &adj, |tok, v| {
            if best.is_none_or(|(_, best_v)| v > best_v) {
                best = Some((tok, v));
            }
        });
        if let Some((tok, _)) = best {
            out[tok as usize] = 1.0;
        }
        return out;
    }

    let top_p = if params.top_p.is_finite() {
        params.top_p as f64
    } else {
        1.0
    };
    let min_p_active = params.min_p.is_finite() && params.min_p > 0.0;
    if params.top_k == 0 && top_p >= 1.0 && !min_p_active {
        let inv_temp = 1.0_f64 / (params.temperature as f64);
        let mut max_scaled = f64::NEG_INFINITY;
        let mut has_finite = false;
        visit_allowed_logits(logits, bitmask, &adj, |_, v| {
            let scaled = v * inv_temp;
            if scaled.is_finite() && (!has_finite || scaled > max_scaled) {
                max_scaled = scaled;
                has_finite = true;
            }
        });
        if !has_finite {
            return out;
        }
        let mut sum_exp = 0.0_f64;
        visit_allowed_logits(logits, bitmask, &adj, |_, v| {
            let scaled = v * inv_temp;
            if scaled.is_finite() {
                sum_exp += (scaled - max_scaled).exp();
            }
        });
        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            return out;
        }
        let inv_sum = 1.0 / sum_exp;
        visit_allowed_logits(logits, bitmask, &adj, |tok, v| {
            let scaled = v * inv_temp;
            if scaled.is_finite() {
                out[tok as usize] = ((scaled - max_scaled).exp() * inv_sum) as f32;
            }
        });
        return out;
    }

    let cands = build_filtered_nucleus(logits, bitmask, &adj, params);
    for (tok, p) in cands {
        out[tok as usize] = p as f32;
    }
    out
}

fn verify_stochastic_step(
    draft_tok: u32,
    draft_prob_row: &[f32],
    logits: &[f32],
    mask: Option<&TokenBitmask>,
    recent_tokens: &[u32],
    params: &Qwen4SamplingParams,
    rng: &mut SplitMix64,
) -> (bool, Option<u32>) {
    let p_raw = target_probs_from_logits(logits, mask, recent_tokens, params);
    let mut sum_p = 0.0_f64;
    for &v in &p_raw {
        if v.is_finite() && v > 0.0 {
            sum_p += v as f64;
        }
    }
    if sum_p <= 0.0 {
        return (false, None);
    }
    let inv_p = 1.0 / sum_p;

    let mut sum_q = 0.0_f64;
    for &v in draft_prob_row {
        if v.is_finite() && v > 0.0 {
            sum_q += v as f64;
        }
    }
    let inv_q = if sum_q > 0.0 { 1.0 / sum_q } else { 0.0 };

    let p_tok = p_raw
        .get(draft_tok as usize)
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |v| (v as f64) * inv_p);
    let q_tok = draft_prob_row
        .get(draft_tok as usize)
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .map_or(0.0, |v| (v as f64) * inv_q);

    let u = rng.next_f64_unit();
    if p_tok > 0.0 && (p_tok >= q_tok || u < p_tok / q_tok) {
        return (true, Some(draft_tok));
    }

    let mut sum_r = 0.0_f64;
    for (idx, &pv_raw) in p_raw.iter().enumerate() {
        let pv = if pv_raw.is_finite() && pv_raw > 0.0 {
            (pv_raw as f64) * inv_p
        } else {
            0.0
        };
        let qv = draft_prob_row
            .get(idx)
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or(0.0, |v| (v as f64) * inv_q);
        sum_r += (pv - qv).max(0.0);
    }

    let use_residual = sum_r > 0.0 && sum_r.is_finite();
    let total = if use_residual { sum_r } else { 1.0 };
    let target = rng.next_f64_unit() * total;
    let mut cdf = 0.0_f64;
    let mut last_nonzero = None;
    for (idx, &pv_raw) in p_raw.iter().enumerate() {
        let pv = if pv_raw.is_finite() && pv_raw > 0.0 {
            (pv_raw as f64) * inv_p
        } else {
            0.0
        };
        let w = if use_residual {
            let qv = draft_prob_row
                .get(idx)
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .map_or(0.0, |v| (v as f64) * inv_q);
            (pv - qv).max(0.0)
        } else {
            pv
        };
        if w > 0.0 {
            last_nonzero = Some(idx as u32);
            cdf += w;
            if cdf > target {
                return (false, Some(idx as u32));
            }
        }
    }
    (false, last_nonzero)
}

pub fn verify_speculative_block(
    draft_tokens: &[u32],
    draft_probs: &[Vec<f32>],
    target_logits: &[&[f32]],
    target_masks: &[Option<&TokenBitmask>],
    recent_tokens: &[u32],
    params: &Qwen4SamplingParams,
    rng: &mut SplitMix64,
) -> Vec<u32> {
    let n_draft = draft_tokens
        .len()
        .min(draft_probs.len())
        .min(target_logits.len());
    let track_history = params.has_token_penalties() || params.has_dry();
    let mut history = if track_history {
        recent_tokens.to_vec()
    } else {
        Vec::new()
    };
    let mut accepted = Vec::with_capacity(n_draft + 1);
    let greedy = !params.temperature.is_finite() || params.temperature <= 0.0;

    for step in 0..n_draft {
        let logits = target_logits[step];
        let mask = target_masks.get(step).copied().flatten();
        let cur_recent = if track_history {
            history.as_slice()
        } else {
            recent_tokens
        };
        let draft_tok = draft_tokens[step];

        if greedy {
            let Some(target_tok) = sample_logits(logits, mask, None, cur_recent, params, rng) else {
                return accepted;
            };
            if draft_tok == target_tok {
                accepted.push(draft_tok);
                if track_history {
                    history.push(draft_tok);
                }
            } else {
                accepted.push(target_tok);
                return accepted;
            }
        } else {
            let (ok, tok_opt) = verify_stochastic_step(
                draft_tok,
                &draft_probs[step],
                logits,
                mask,
                cur_recent,
                params,
                rng,
            );
            let Some(tok) = tok_opt else {
                return accepted;
            };
            accepted.push(tok);
            if !ok {
                return accepted;
            }
            if track_history {
                history.push(tok);
            }
        }
    }

    if let Some(&bonus_logits) = target_logits.get(n_draft) {
        let bonus_mask = target_masks.get(n_draft).copied().flatten();
        let cur_recent = if track_history {
            history.as_slice()
        } else {
            recent_tokens
        };
        if let Some(bonus) = sample_logits(bonus_logits, bonus_mask, None, cur_recent, params, rng)
        {
            accepted.push(bonus);
        }
    }
    accepted
}

pub fn verify_constrained_speculative_block(
    draft_tokens: &[u32],
    draft_probs: &[Vec<f32>],
    target_logits: &[&[f32]],
    automaton: &mut JsonSchemaAutomaton,
    recent_tokens: &[u32],
    params: &Qwen4SamplingParams,
    rng: &mut SplitMix64,
) -> Result<Vec<u32>, VerifyError> {
    let Some(first_row) = target_logits.first() else {
        return Ok(Vec::new());
    };
    let vocab_size = first_row.len();
    let mut mask = TokenBitmask::new(vocab_size);
    let n_draft = draft_tokens
        .len()
        .min(draft_probs.len())
        .min(target_logits.len());
    let track_history = params.has_token_penalties() || params.has_dry();
    let mut history = if track_history {
        recent_tokens.to_vec()
    } else {
        Vec::new()
    };
    let mut accepted = Vec::with_capacity(n_draft + 1);
    let greedy = !params.temperature.is_finite() || params.temperature <= 0.0;

    for step in 0..n_draft {
        let logits = target_logits[step];
        if logits.len() != vocab_size {
            return Err(VerifyError::TrieBuild(format!(
                "target logits len {} != vocab_size {vocab_size}",
                logits.len()
            )));
        }

        let mask_opt = match automaton.compute_mask_into(&mut mask)? {
            MaskResult::Terminated => return Ok(accepted),
            MaskResult::ForcedTokens(ff) => {
                let Some(&forced_tok) = ff.first() else {
                    return Ok(accepted);
                };
                let ok = draft_tokens[step] == forced_tok;
                if !automaton.try_accept_token(forced_tok)? {
                    return Ok(accepted);
                }
                accepted.push(forced_tok);
                if !ok {
                    return Ok(accepted);
                }
                if track_history {
                    history.push(forced_tok);
                }
                continue;
            }
            MaskResult::AllAllowed => None,
            MaskResult::Bitmask(_) => Some(&mask),
        };

        let cur_recent = if track_history {
            history.as_slice()
        } else {
            recent_tokens
        };
        let draft_tok = draft_tokens[step];

        if greedy {
            let Some(target_tok) = sample_logits(logits, mask_opt, None, cur_recent, params, rng)
            else {
                return Ok(accepted);
            };
            if draft_tok == target_tok {
                if !automaton.try_accept_token(draft_tok)? {
                    return Ok(accepted);
                }
                accepted.push(draft_tok);
                if track_history {
                    history.push(draft_tok);
                }
            } else {
                if !automaton.try_accept_token(target_tok)? {
                    return Ok(accepted);
                }
                accepted.push(target_tok);
                return Ok(accepted);
            }
        } else {
            let (ok, tok_opt) = verify_stochastic_step(
                draft_tok,
                &draft_probs[step],
                logits,
                mask_opt,
                cur_recent,
                params,
                rng,
            );
            let Some(tok) = tok_opt else {
                return Ok(accepted);
            };
            if !automaton.try_accept_token(tok)? {
                return Ok(accepted);
            }
            accepted.push(tok);
            if !ok {
                return Ok(accepted);
            }
            if track_history {
                history.push(tok);
            }
        }
    }

    if let Some(&bonus_logits) = target_logits.get(n_draft) {
        if bonus_logits.len() != vocab_size {
            return Err(VerifyError::TrieBuild(format!(
                "target logits len {} != vocab_size {vocab_size}",
                bonus_logits.len()
            )));
        }
        let cur_recent = if track_history {
            history.as_slice()
        } else {
            recent_tokens
        };
        match automaton.compute_mask_into(&mut mask)? {
            MaskResult::Terminated => {}
            MaskResult::ForcedTokens(ff) => {
                if let Some(&forced_tok) = ff.first()
                    && automaton.try_accept_token(forced_tok)?
                {
                    accepted.push(forced_tok);
                }
            }
            MaskResult::AllAllowed => {
                if let Some(bonus) = sample_logits(bonus_logits, None, None, cur_recent, params, rng)
                    && automaton.try_accept_token(bonus)?
                {
                    accepted.push(bonus);
                }
            }
            MaskResult::Bitmask(_) => {
                if let Some(bonus) =
                    sample_logits(bonus_logits, Some(&mask), None, cur_recent, params, rng)
                    && automaton.try_accept_token(bonus)?
                {
                    accepted.push(bonus);
                }
            }
        }
    }

    Ok(accepted)
}

pub fn sample_topk_candidates(
    scores: &[f32],
    ids: &[u32],
    params: &SamplingParams,
    rng: &mut SplitMix64,
) -> u32 {
    let n = scores.len().min(ids.len());
    let mut valid: Vec<(u32, f64)> = Vec::with_capacity(n);
    for i in 0..n {
        let tok = ids[i];
        let raw = scores[i];
        if tok != u32::MAX && raw.is_finite() {
            let v = raw as f64;
            valid.push((tok, if v == 0.0 { 0.0 } else { v }));
        }
    }
    if valid.is_empty() {
        return 0;
    }

    let cmp_desc = |(a_tok, a_val): &(u32, f64), (b_tok, b_val): &(u32, f64)| -> Ordering {
        b_val
            .partial_cmp(a_val)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a_tok.cmp(b_tok))
    };

    if !params.temperature.is_finite() || params.temperature <= 0.0 {
        valid.sort_unstable_by(cmp_desc);
        return valid[0].0;
    }

    let inv_temp = 1.0_f64 / (params.temperature as f64);
    for (_, val) in &mut valid {
        let scaled = *val * inv_temp;
        *val = if scaled == 0.0 { 0.0 } else { scaled };
    }
    valid.retain(|(_, s)| s.is_finite());
    if valid.is_empty() {
        return 0;
    }
    valid.sort_unstable_by(cmp_desc);

    if params.top_k > 0 && params.top_k < valid.len() {
        valid.truncate(params.top_k);
    }

    if params.min_p.is_finite() && params.min_p > 0.0 {
        let cutoff = valid[0].1 + (params.min_p as f64).ln();
        let keep = valid.iter().take_while(|&&(_, s)| s >= cutoff).count().max(1);
        valid.truncate(keep);
    }

    let top_p = if params.top_p.is_finite() {
        params.top_p as f64
    } else {
        1.0
    };
    if top_p <= 0.0 {
        return valid[0].0;
    }

    let max_s = valid[0].1;
    let mut sum_exp = 0.0_f64;
    for (_, s) in &mut valid {
        let e = (*s - max_s).exp();
        *s = e;
        sum_exp += e;
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return valid[0].0;
    }

    if top_p < 1.0 {
        let inv_sum = 1.0 / sum_exp;
        let mut cum = 0.0_f64;
        let mut keep_len = 0usize;
        for &(_, e) in &valid {
            keep_len += 1;
            cum += e * inv_sum;
            if cum >= top_p {
                break;
            }
        }
        valid.truncate(keep_len);
        sum_exp = valid.iter().map(|&(_, e)| e).sum();
        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            return valid[0].0;
        }
    }

    let target = rng.next_f64_unit() * sum_exp;
    let mut cdf = 0.0_f64;
    let mut last_nonzero = valid[0].0;
    for &(tok, p) in &valid {
        if p > 0.0 {
            last_nonzero = tok;
            cdf += p;
            if cdf > target {
                return tok;
            }
        }
    }
    last_nonzero
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopKAdjustedOutcome {
    Picked(u32),
    NeedFullLogits,
}

pub fn sample_topk_candidates_with_adjustments(
    scores: &[f32],
    ids: &[u32],
    vocab_size: usize,
    recent_tokens: &[u32],
    params: &SamplingParams,
    logit_bias: Option<(u32, f64)>,
    rng: &mut SplitMix64,
) -> TopKAdjustedOutcome {
    let k_avail = scores.len().min(ids.len());
    if k_avail == 0 || vocab_size == 0 {
        return TopKAdjustedOutcome::NeedFullLogits;
    }
    let covers_all = k_avail >= vocab_size;
    if !covers_all && params.top_k > k_avail {
        return TopKAdjustedOutcome::NeedFullLogits;
    }

    let adj = LogitAdjustments::build(recent_tokens, vocab_size, params, logit_bias);
    if !covers_all {
        if let Some((btok, b)) = logit_bias
            && (!b.is_finite() || (b > 0.0 && !ids[..k_avail].contains(&btok)))
        {
            return TopKAdjustedOutcome::NeedFullLogits;
        }
        if ((adj.use_rep && adj.rep_penalty < 1.0)
            || adj.freq_penalty < 0.0
            || adj.pres_penalty < 0.0)
            && !adj.recent_counts.is_empty()
        {
            return TopKAdjustedOutcome::NeedFullLogits;
        }
        if adj
            .dry_penalties
            .iter()
            .any(|&(_, p)| !p.is_finite() || p < 0.0)
        {
            return TopKAdjustedOutcome::NeedFullLogits;
        }
    }

    let mut tail_floor = f64::INFINITY;
    let mut valid: Vec<(u32, f64)> = Vec::with_capacity(k_avail);
    for i in 0..k_avail {
        let tok = ids[i];
        let raw = scores[i];
        if tok == u32::MAX || (tok as usize) >= vocab_size || !raw.is_finite() {
            continue;
        }
        let raw_f64 = raw as f64;
        if raw_f64 < tail_floor {
            tail_floor = raw_f64;
        }
        if let Some(v) = adj.apply_unordered(tok, raw) {
            valid.push((tok, v));
        }
    }
    if valid.is_empty() {
        return TopKAdjustedOutcome::NeedFullLogits;
    }

    let cmp_desc = |(a_tok, a_val): &(u32, f64), (b_tok, b_val): &(u32, f64)| -> Ordering {
        b_val
            .partial_cmp(a_val)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a_tok.cmp(b_tok))
    };

    valid.sort_unstable_by(cmp_desc);
    if !covers_all && valid[0].1 < tail_floor {
        return TopKAdjustedOutcome::NeedFullLogits;
    }

    if !params.temperature.is_finite() || params.temperature <= 0.0 || params.top_k == 1 {
        return TopKAdjustedOutcome::Picked(valid[0].0);
    }

    let inv_temp = 1.0_f64 / (params.temperature as f64);
    for (_, val) in &mut valid {
        let scaled = *val * inv_temp;
        *val = if scaled == 0.0 { 0.0 } else { scaled };
    }
    valid.retain(|(_, s)| s.is_finite());
    if valid.is_empty() {
        return TopKAdjustedOutcome::NeedFullLogits;
    }
    valid.sort_unstable_by(cmp_desc);

    if params.top_k > 0 && params.top_k < valid.len() {
        valid.truncate(params.top_k);
    }

    if params.min_p.is_finite() && params.min_p > 0.0 {
        let cutoff = valid[0].1 + (params.min_p as f64).ln();
        let keep = valid.iter().take_while(|&&(_, s)| s >= cutoff).count().max(1);
        valid.truncate(keep);
    }

    let top_p = if params.top_p.is_finite() {
        params.top_p as f64
    } else {
        1.0
    };
    if top_p <= 0.0 {
        return TopKAdjustedOutcome::Picked(valid[0].0);
    }

    let max_s = valid[0].1;
    let mut sum_exp = 0.0_f64;
    for (_, s) in &mut valid {
        let e = (*s - max_s).exp();
        *s = e;
        sum_exp += e;
    }
    if sum_exp <= 0.0 || !sum_exp.is_finite() {
        return TopKAdjustedOutcome::Picked(valid[0].0);
    }

    if top_p < 1.0 {
        let inv_sum = 1.0 / sum_exp;
        let mut cum = 0.0_f64;
        let mut keep_len = 0usize;
        for &(_, e) in &valid {
            keep_len += 1;
            cum += e * inv_sum;
            if cum >= top_p {
                break;
            }
        }
        valid.truncate(keep_len);
        sum_exp = valid.iter().map(|&(_, e)| e).sum();
        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            return TopKAdjustedOutcome::Picked(valid[0].0);
        }
    }

    let target = rng.next_f64_unit() * sum_exp;
    let mut cdf = 0.0_f64;
    let mut last_nonzero = valid[0].0;
    for &(tok, p) in &valid {
        if p > 0.0 {
            last_nonzero = tok;
            cdf += p;
            if cdf > target {
                return TopKAdjustedOutcome::Picked(tok);
            }
        }
    }
    TopKAdjustedOutcome::Picked(last_nonzero)
}

#[cfg(test)]
mod tests {
    use super::*;
    use athanor_verify::automaton::TokTrie;
    use serde_json::Value;
    use std::sync::Arc;

    fn naive_dry_penalties(recent_tokens: &[u32], params: &SamplingParams) -> Vec<(u32, f64)> {
        use std::collections::BTreeMap;
        if !params.has_dry() || recent_tokens.len() < 2 {
            return Vec::new();
        }
        let win = &recent_tokens[recent_tokens.len().saturating_sub(params.dry_penalty_last_n)..];
        if win.len() < 2 {
            return Vec::new();
        }
        let mut totals: BTreeMap<u32, f64> = BTreeMap::new();

        if params.dry_multiplier.is_finite()
            && params.dry_multiplier > 0.0
            && params.dry_base.is_finite()
            && params.dry_base > 0.0
        {
            let min_m = params.dry_allowed_length.max(1);
            let mut max_match: BTreeMap<u32, usize> = BTreeMap::new();
            for i in 0..win.len() - 1 {
                let mut m = 0usize;
                while m <= i
                    && win[i - m] == win[win.len() - 1 - m]
                    && !params.dry_sequence_breakers.contains(&win[win.len() - 1 - m])
                {
                    m += 1;
                }
                if m >= min_m {
                    let next_tok = win[i + 1];
                    max_match
                        .entry(next_tok)
                        .and_modify(|cur| *cur = (*cur).max(m))
                        .or_insert(m);
                }
            }
            for (tok, m) in max_match {
                let exp = (m as i32) - (params.dry_allowed_length as i32);
                let mut pen = (params.dry_multiplier as f64) * (params.dry_base as f64).powi(exp);
                if !pen.is_finite() {
                    pen = 1e30;
                }
                if pen > 0.0 {
                    *totals.entry(tok).or_insert(0.0) += pen;
                }
            }
        }

        if params.dry_count_multiplier.is_finite()
            && params.dry_count_multiplier > 0.0
            && params.dry_count_base.is_finite()
            && params.dry_count_base > 0.0
            && params.dry_count_min_match > 0
        {
            let k = params.dry_count_min_match;
            let min_c = params.dry_count_allowed.max(1);
            if win.len() > k {
                let tail = &win[win.len() - k..];
                let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
                for start in 0..win.len() - k {
                    if &win[start..start + k] == tail {
                        *counts.entry(win[start + k]).or_insert(0) += 1;
                    }
                }
                for (tok, c) in counts {
                    if c >= min_c {
                        let exp = (c as i32) - (params.dry_count_allowed as i32);
                        let mut pen = (params.dry_count_multiplier as f64)
                            * (params.dry_count_base as f64).powi(exp);
                        if !pen.is_finite() {
                            pen = 1e30;
                        }
                        if pen > 0.0 {
                            *totals.entry(tok).or_insert(0.0) += pen;
                        }
                    }
                }
            }
        }

        totals.into_iter().collect()
    }

    fn naive_fp64_probs_and_order_with_bias(
        logits: &[f32],
        bitmask: Option<&TokenBitmask>,
        recent_tokens: &[u32],
        params: &Qwen4SamplingParams,
        logit_bias: Option<(u32, f64)>,
    ) -> (Vec<f64>, Vec<(u32, f64)>) {
        use std::collections::HashMap;
        let n = logits.len();
        let mut probs = vec![0.0_f64; n];
        if n == 0 {
            return (probs, Vec::new());
        }
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &t in recent_tokens {
            if (t as usize) < n {
                *counts.entry(t).or_insert(0) += 1;
            }
        }
        let use_rep = params.repetition_penalty.is_finite()
            && params.repetition_penalty > 0.0
            && params.repetition_penalty != 1.0;
        let rep_penalty = params.repetition_penalty as f64;
        let freq_penalty = if params.frequency_penalty.is_finite() {
            params.frequency_penalty as f64
        } else {
            0.0
        };
        let pres_penalty = if params.presence_penalty.is_finite() {
            params.presence_penalty as f64
        } else {
            0.0
        };
        let dry: HashMap<u32, f64> = naive_dry_penalties(recent_tokens, params)
            .into_iter()
            .collect();

        let mut cands: Vec<(u32, f64)> = Vec::new();
        for (idx, &raw) in logits.iter().enumerate() {
            let tok = idx as u32;
            if let Some(bm) = bitmask
                && !bm.is_allowed(tok)
            {
                continue;
            }
            if !raw.is_finite() {
                continue;
            }
            let mut v = raw as f64;
            if let Some(&cnt) = counts.get(&tok) {
                if use_rep {
                    v = if v > 0.0 {
                        v / rep_penalty
                    } else {
                        v * rep_penalty
                    };
                    if !v.is_finite() {
                        continue;
                    }
                }
                if freq_penalty != 0.0 || pres_penalty != 0.0 {
                    v -= freq_penalty * (cnt as f64) + pres_penalty;
                    if !v.is_finite() {
                        continue;
                    }
                }
            }
            if let Some(&dry_pen) = dry.get(&tok) {
                v -= dry_pen;
                if !v.is_finite() {
                    continue;
                }
            }
            if let Some((bt, bv)) = logit_bias
                && tok == bt
                && bv.is_finite()
            {
                v += bv;
                if !v.is_finite() {
                    continue;
                }
            }
            if v == 0.0 {
                v = 0.0;
            }
            cands.push((tok, v));
        }
        if cands.is_empty() {
            return (probs, Vec::new());
        }

        cands.sort_by(|(ta, va), (tb, vb)| {
            vb.partial_cmp(va)
                .unwrap_or(Ordering::Equal)
                .then_with(|| ta.cmp(tb))
        });

        if !params.temperature.is_finite() || params.temperature <= 0.0 {
            let winner = cands[0].0;
            probs[winner as usize] = 1.0;
            return (probs, vec![(winner, 1.0)]);
        }

        let inv_t = 1.0_f64 / (params.temperature as f64);
        for (_, v) in &mut cands {
            *v *= inv_t;
        }
        if params.min_p.is_finite() && params.min_p > 0.0 {
            let cutoff = cands[0].1 + (params.min_p as f64).ln();
            let keep = cands.iter().take_while(|&&(_, s)| s >= cutoff).count().max(1);
            cands.truncate(keep);
        }
        if params.top_k > 0 && params.top_k < cands.len() {
            cands.truncate(params.top_k);
        }
        let max_s = cands[0].1;
        let top_p = if params.top_p.is_finite() {
            params.top_p as f64
        } else {
            1.0
        };
        if top_p <= 0.0 {
            let winner = cands[0].0;
            probs[winner as usize] = 1.0;
            return (probs, vec![(winner, 1.0)]);
        }
        let mut sum_e = 0.0_f64;
        for (_, v) in &mut cands {
            let e = (*v - max_s).exp();
            *v = e;
            sum_e += e;
        }
        if top_p < 1.0 {
            let inv = 1.0 / sum_e;
            let mut cum = 0.0_f64;
            let mut keep = 0usize;
            for &(_, e) in &cands {
                keep += 1;
                cum += e * inv;
                if cum >= top_p {
                    break;
                }
            }
            cands.truncate(keep);
            sum_e = cands.iter().map(|&(_, e)| e).sum();
        }
        let inv = 1.0 / sum_e;
        for (tok, e) in &mut cands {
            *e *= inv;
            probs[*tok as usize] = *e;
        }
        (probs, cands)
    }

    fn naive_fp64_probs_and_order(
        logits: &[f32],
        bitmask: Option<&TokenBitmask>,
        recent_tokens: &[u32],
        params: &Qwen4SamplingParams,
    ) -> (Vec<f64>, Vec<(u32, f64)>) {
        naive_fp64_probs_and_order_with_bias(logits, bitmask, recent_tokens, params, None)
    }

    fn naive_sample_sorted_with_bias(
        logits: &[f32],
        bitmask: Option<&TokenBitmask>,
        forced: Option<&[u32]>,
        recent_tokens: &[u32],
        params: &Qwen4SamplingParams,
        logit_bias: Option<(u32, f64)>,
        rng: &mut SplitMix64,
    ) -> Option<u32> {
        if let Some(f) = forced {
            let &tok = f.first()?;
            if (tok as usize) >= logits.len() {
                return None;
            }
            if let Some(bm) = bitmask
                && !bm.is_allowed(tok)
            {
                return None;
            }
            return Some(tok);
        }
        let (_, ordered) =
            naive_fp64_probs_and_order_with_bias(logits, bitmask, recent_tokens, params, logit_bias);
        if ordered.is_empty() {
            return None;
        }
        if !params.temperature.is_finite() || params.temperature <= 0.0 {
            return Some(ordered[0].0);
        }
        let target = rng.next_f64_unit();
        let mut cdf = 0.0_f64;
        let mut last = ordered[0].0;
        for &(tok, p) in &ordered {
            if p > 0.0 {
                last = tok;
                cdf += p;
                if cdf > target {
                    return Some(tok);
                }
            }
        }
        Some(last)
    }

    fn naive_sample_sorted(
        logits: &[f32],
        bitmask: Option<&TokenBitmask>,
        forced: Option<&[u32]>,
        recent_tokens: &[u32],
        params: &Qwen4SamplingParams,
        rng: &mut SplitMix64,
    ) -> Option<u32> {
        naive_sample_sorted_with_bias(logits, bitmask, forced, recent_tokens, params, None, rng)
    }

    #[test]
    fn oracle_sample_logits_matches_naive_sort() {
        let mut all_zero_mask = TokenBitmask::new(8);
        all_zero_mask.clear();

        let mut partial_mask = TokenBitmask::new(8);
        partial_mask.allow_token(1);
        partial_mask.allow_token(3);
        partial_mask.allow_token(6);

        let tie_logits = [-0.0_f32, 0.0, 2.5, 2.5, 1.0, 2.5, -1.0, 0.0];
        let inf_nan_logits = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1.5,
            -2.0,
            1.5,
            f32::NAN,
            0.25,
        ];
        let only_bad = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        let wide_logits = [12.0_f32, -30.0, 11.4, -20.0, 9.5, 11.8, -50.0, 10.2];

        // Greedy exact tie-breaking (lowest ID wins, including -0.0 vs +0.0).
        let greedy = Qwen4SamplingParams::default();
        assert_eq!(
            sample_logits(&tie_logits, None, None, &[], &greedy, &mut SplitMix64(1)),
            Some(2)
        );
        assert_eq!(
            sample_logits(
                &[-0.0_f32, 0.0, -1.0],
                None,
                None,
                &[],
                &greedy,
                &mut SplitMix64(1)
            ),
            Some(0)
        );
        // Repetition penalty applied strictly once per unique recent token (positive / p, negative * p).
        let greedy_rep = Qwen4SamplingParams {
            repetition_penalty: 2.0,
            ..Default::default()
        };
        assert_eq!(
            sample_logits(
                &[1.0_f32, 2.5, 2.5, -2.0],
                None,
                None,
                &[1, 1, 99],
                &greedy_rep,
                &mut SplitMix64(1)
            ),
            Some(2)
        );
        // Forced tokens override logits and respect bounds/bitmask.
        assert_eq!(
            sample_logits(
                &[10.0, f32::NEG_INFINITY, 5.0],
                None,
                Some(&[1, 2]),
                &[],
                &greedy,
                &mut SplitMix64(1)
            ),
            Some(1)
        );
        assert_eq!(
            sample_logits(
                &[10.0, 5.0, 1.0],
                None,
                Some(&[]),
                &[],
                &greedy,
                &mut SplitMix64(1)
            ),
            None
        );
        assert_eq!(
            sample_logits(
                &tie_logits,
                Some(&partial_mask),
                Some(&[2, 3]),
                &[],
                &greedy,
                &mut SplitMix64(1)
            ),
            None
        );
        assert_eq!(
            sample_logits(
                &tie_logits,
                Some(&partial_mask),
                Some(&[6, 3]),
                &[],
                &greedy,
                &mut SplitMix64(1)
            ),
            Some(6)
        );
        // All-masked and all non-finite return None and zero probs.
        assert_eq!(
            sample_logits(
                &tie_logits,
                Some(&all_zero_mask),
                None,
                &[],
                &greedy,
                &mut SplitMix64(1)
            ),
            None
        );
        assert_eq!(
            sample_logits(&only_bad, None, None, &[], &greedy, &mut SplitMix64(1)),
            None
        );
        assert!(
            target_probs_from_logits(&only_bad, None, &[], &greedy)
                .iter()
                .all(|&p| p == 0.0)
        );

        let configs = [
            Qwen4SamplingParams {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                repetition_penalty: 1.0,
                seed: 1,
                ..Default::default()
            },
            Qwen4SamplingParams {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                repetition_penalty: 1.35,
                seed: 2,
                ..Default::default()
            },
            Qwen4SamplingParams {
                temperature: 0.8,
                top_k: 3,
                top_p: 1.0,
                repetition_penalty: 1.25,
                seed: 3,
                ..Default::default()
            },
            Qwen4SamplingParams {
                temperature: 0.7,
                top_k: 2,
                top_p: 0.75,
                repetition_penalty: 1.5,
                seed: 4,
                ..Default::default()
            },
            Qwen4SamplingParams {
                temperature: 1.1,
                top_k: 0,
                top_p: 0.85,
                repetition_penalty: 1.2,
                seed: 5,
                ..Default::default()
            },
            Qwen4SamplingParams {
                temperature: 0.9,
                top_k: 0,
                top_p: 0.5,
                repetition_penalty: 1.0,
                seed: 6,
                ..Default::default()
            },
            Qwen4SamplingParams {
                temperature: 0.6,
                top_k: 12,
                top_p: 0.9,
                repetition_penalty: 0.85,
                seed: 7,
                ..Default::default()
            },
        ];

        let logit_sets: [&[f32]; 3] = [&tie_logits, &inf_nan_logits, &wide_logits];
        let masks: [Option<&TokenBitmask>; 2] = [None, Some(&partial_mask)];
        let recents: [&[u32]; 2] = [&[], &[0, 2, 2, 5, 6, 999]];

        for params in &configs {
            for &logits in &logit_sets {
                for &mask in &masks {
                    for &recent in &recents {
                        let got_probs = target_probs_from_logits(logits, mask, recent, params);
                        let (oracle_probs, _) =
                            naive_fp64_probs_and_order(logits, mask, recent, params);
                        for (idx, (&g, &o)) in got_probs.iter().zip(&oracle_probs).enumerate() {
                            assert!(
                                ((g as f64) - o).abs() < 1e-6,
                                "prob mismatch at tok {idx} for params={params:?}: got={g}, oracle={o}"
                            );
                        }
                        for trial in 0..32u64 {
                            let seed = 0x517C_C1B7_2722_0A95 ^ trial.wrapping_mul(0x9E37_79B9);
                            let mut r_fast = SplitMix64(seed);
                            let mut r_oracle = SplitMix64(seed);
                            let fast_tok =
                                sample_logits(logits, mask, None, recent, params, &mut r_fast);
                            let oracle_tok =
                                naive_sample_sorted(logits, mask, None, recent, params, &mut r_oracle);
                            assert_eq!(
                                fast_tok, oracle_tok,
                                "token mismatch for params={params:?}, trial={trial}"
                            );
                        }
                    }
                }
            }
        }

        // Unfiltered stochastic path (top_k=0, top_p=1.0): verify target_probs_from_logits + MC TVD.
        let unfilt = Qwen4SamplingParams {
            temperature: 0.9,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.15,
            seed: 99,
            ..Default::default()
        };
        let (oracle_p, _) =
            naive_fp64_probs_and_order(&wide_logits, Some(&partial_mask), &[0, 5], &unfilt);
        let got_p = target_probs_from_logits(&wide_logits, Some(&partial_mask), &[0, 5], &unfilt);
        for (g, o) in got_p.iter().zip(&oracle_p) {
            assert!(((*g as f64) - o).abs() < 1e-6);
        }
        let mut counts = vec![0usize; wide_logits.len()];
        let mut rng = SplitMix64(0x1234_5678_9ABC_DEF0);
        let trials = 100_000usize;
        for _ in 0..trials {
            let tok = sample_logits(
                &wide_logits,
                Some(&partial_mask),
                None,
                &[0, 5],
                &unfilt,
                &mut rng,
            )
            .unwrap();
            counts[tok as usize] += 1;
        }
        let tvd: f64 = counts
            .iter()
            .zip(&oracle_p)
            .map(|(&c, &p)| ((c as f64) / (trials as f64) - p).abs())
            .sum::<f64>()
            * 0.5;
        assert!(tvd < 0.005, "unfiltered MC TVD {tvd} >= 0.005");
    }

    #[test]
    fn oracle_speculative_rejection_preserves_target_distribution() {
        let params = Qwen4SamplingParams {
            temperature: 0.85,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 42,
            ..Default::default()
        };
        let target_l0 = [2.2_f32, 0.8, 1.4, -0.5, 0.3, -1.2];
        let bonus_l1 = [0.1_f32, 1.9, -0.2, 0.7, 1.1, -0.9];
        let p0 = target_probs_from_logits(&target_l0, None, &[], &params);
        let q0 = [0.15_f32, 0.25, 0.20, 0.15, 0.15, 0.10];

        // 1. 200k-trial Monte Carlo proving TVD < 0.005 against exact target distribution p(x).
        let trials = 200_000usize;
        let mut counts = vec![0usize; target_l0.len()];
        let mut draft_rng = SplitMix64(0xDEAD_BEEF_1122_3344);
        let mut verify_rng = SplitMix64(0xCAFE_BABE_5566_7788);
        let q_vec = vec![q0.to_vec()];
        let t_rows: [&[f32]; 2] = [&target_l0, &bonus_l1];

        for _ in 0..trials {
            let u = draft_rng.next_f64_unit();
            let mut cdf = 0.0_f64;
            let mut d_tok = (q0.len() - 1) as u32;
            for (i, &qp) in q0.iter().enumerate() {
                cdf += qp as f64;
                if cdf > u {
                    d_tok = i as u32;
                    break;
                }
            }
            let out = verify_speculative_block(
                &[d_tok],
                &q_vec,
                &t_rows,
                &[],
                &[],
                &params,
                &mut verify_rng,
            );
            assert!(!out.is_empty());
            counts[out[0] as usize] += 1;
        }
        let tvd: f64 = counts
            .iter()
            .zip(&p0)
            .map(|(&c, &p)| ((c as f64) / (trials as f64) - (p as f64)).abs())
            .sum::<f64>()
            * 0.5;
        assert!(tvd < 0.005, "speculative rejection TVD {tvd} >= 0.005");

        // 2. q == p: 100% acceptance across multi-step draft + bonus token.
        let p1 = target_probs_from_logits(&bonus_l1, None, &[], &params);
        let exact_q = vec![p0.clone(), p1.clone()];
        let t_rows_3: [&[f32]; 3] = [&target_l0, &bonus_l1, &target_l0];
        let mut rng_eq = SplitMix64(0x1111_2222_3333_4444);
        for _ in 0..10_000 {
            let d0 = sample_logits(&target_l0, None, None, &[], &params, &mut rng_eq).unwrap();
            let d1 = sample_logits(&bonus_l1, None, None, &[], &params, &mut rng_eq).unwrap();
            let out = verify_speculative_block(
                &[d0, d1],
                &exact_q,
                &t_rows_3,
                &[],
                &[],
                &params,
                &mut rng_eq,
            );
            assert_eq!(out.len(), 3);
            assert_eq!(out[0], d0);
            assert_eq!(out[1], d1);
        }

        // 3. Disjoint q: 0% acceptance with exact target p recovery.
        let p_mask_logits = [3.0_f32, 1.5, 0.5, f32::NEG_INFINITY, f32::NEG_INFINITY];
        let p_disj = target_probs_from_logits(&p_mask_logits, None, &[], &params);
        let q_disj = vec![vec![0.0_f32, 0.0, 0.0, 0.6, 0.4]];
        let t_disj: [&[f32]; 2] = [&p_mask_logits, &p_mask_logits];
        let mut disj_counts = [0usize; 5];
        let disj_trials = 50_000usize;
        for step in 0..disj_trials {
            let draft_tok = if step % 2 == 0 { 3 } else { 4 };
            let out = verify_speculative_block(
                &[draft_tok],
                &q_disj,
                &t_disj,
                &[],
                &[],
                &params,
                &mut verify_rng,
            );
            assert_eq!(out.len(), 1);
            assert!(out[0] < 3);
            disj_counts[out[0] as usize] += 1;
        }
        let disj_tvd: f64 = disj_counts
            .iter()
            .zip(&p_disj)
            .map(|(&c, &p)| ((c as f64) / (disj_trials as f64) - (p as f64)).abs())
            .sum::<f64>()
            * 0.5;
        assert!(
            disj_tvd < 0.005,
            "disjoint q recovery TVD {disj_tvd} >= 0.005"
        );

        // 4. Edge cases: empty draft, empty target_logits, mismatched lengths, greedy mode.
        assert!(verify_speculative_block(&[], &[], &[], &[], &[], &params, &mut verify_rng).is_empty());
        let bonus_only =
            verify_speculative_block(&[], &[], &[&target_l0], &[], &[], &params, &mut verify_rng);
        assert_eq!(bonus_only.len(), 1);
        let greedy = Qwen4SamplingParams::default();
        let greedy_out = verify_speculative_block(
            &[0, 2, 99],
            &[q0.to_vec(), q0.to_vec()],
            &[&target_l0, &bonus_l1],
            &[],
            &[],
            &greedy,
            &mut verify_rng,
        );
        assert_eq!(greedy_out, vec![0, 1]);
    }

    #[test]
    fn oracle_constrained_speculative_valid_json() {
        let vocab_strs = [
            "<eos>",       // 0
            "{",           // 1
            "}",           // 2
            "[",           // 3
            "]",           // 4
            ":",           // 5
            ",",           // 6
            "\"id\"",      // 7
            "\"ok\"",      // 8
            "\"tags\"",    // 9
            "\"extra\"",   // 10 (disallowed by additionalProperties: false)
            "true",        // 11
            "false",       // 12
            "0",           // 13
            "42",          // 14
            "01",          // 15 (invalid JSON integer)
            "\"a\"",       // 16
            "\"b\"",       // 17
        ];
        let trie = Arc::new(TokTrie::from_strings(vocab_strs, &[0]).unwrap());
        let vocab_size = trie.vocab_size();
        let schema_str = r#"{
            "type": "object",
            "properties": {
                "id": { "type": "integer" },
                "ok": { "type": "boolean" },
                "tags": { "type": "array", "items": { "enum": ["a", "b"] }, "maxItems": 2 }
            },
            "required": ["id", "ok"],
            "additionalProperties": false
        }"#;
        let schema_val: Value = serde_json::from_str(schema_str).unwrap();

        let param_variants = [
            Qwen4SamplingParams {
                temperature: 0.85,
                top_k: 6,
                top_p: 0.92,
                repetition_penalty: 1.05,
                seed: 1,
                ..Default::default()
            },
            Qwen4SamplingParams::default(),
        ];

        let mut rng = SplitMix64(0x9E37_79B9_7F4A_7C15);
        for (variant_idx, params) in param_variants.iter().enumerate() {
            for doc_idx in 0..32u64 {
                let mut aut = JsonSchemaAutomaton::new(schema_str, Arc::clone(&trie)).unwrap();
                let mut mask = TokenBitmask::new(vocab_size);
                let mut emitted: Vec<u32> = Vec::new();

                for round in 0..64 {
                    if matches!(aut.compute_mask_into(&mut mask).unwrap(), MaskResult::Terminated) {
                        break;
                    }
                    let mut raw_logits = vec![vec![0.0_f32; vocab_size]; 5];
                    for row in &mut raw_logits {
                        for (tid, val) in row.iter_mut().enumerate() {
                            *val = ((rng.next_f64_unit() - 0.5) * 4.0) as f32;
                            // Bias adversarial tokens heavily in target logits to test masking.
                            if tid == 10 || tid == 15 {
                                *val += 12.0;
                            }
                        }
                    }
                    let logit_refs: Vec<&[f32]> = raw_logits.iter().map(Vec::as_slice).collect();

                    // Mix adversarial out-of-vocab / disallowed draft tokens with random proposals.
                    let mut draft_tokens = Vec::with_capacity(4);
                    let mut draft_probs = Vec::with_capacity(4);
                    for s in 0..4 {
                        let d = match (round + s + doc_idx as usize + variant_idx) % 5 {
                            0 => 15, // "01" invalid integer
                            1 => 10, // "\"extra\"" disallowed key
                            2 => 999, // out-of-vocab
                            _ => (rng.next_u64() as usize % vocab_size) as u32,
                        };
                        draft_tokens.push(d);
                        let mut q = vec![0.02_f32; vocab_size];
                        if (d as usize) < vocab_size {
                            q[d as usize] = 0.66;
                        }
                        draft_probs.push(q);
                    }

                    let step_toks = verify_constrained_speculative_block(
                        &draft_tokens,
                        &draft_probs,
                        &logit_refs,
                        &mut aut,
                        &emitted,
                        params,
                        &mut rng,
                    )
                    .unwrap();
                    assert!(!step_toks.is_empty(), "stalled at round {round}");
                    for &t in &step_toks {
                        assert!((t as usize) < vocab_size);
                        if t != 0 {
                            emitted.push(t);
                        }
                    }
                }

                // Force clean closure if max rounds reached before EOS.
                while !matches!(aut.compute_mask_into(&mut mask).unwrap(), MaskResult::Terminated) {
                    if aut.is_accepting() {
                        assert!(aut.try_accept_token(0).unwrap());
                        break;
                    }
                    let mut row = vec![0.0_f32; vocab_size];
                    for (tid, v) in row.iter_mut().enumerate() {
                        *v = ((rng.next_f64_unit() - 0.5) * 3.0) as f32;
                        if tid == 2 && mask.is_allowed(2) {
                            *v += 5.0;
                        }
                    }
                    let out = verify_constrained_speculative_block(
                        &[15],
                        &[vec![1.0 / (vocab_size as f32); vocab_size]],
                        &[&row],
                        &mut aut,
                        &emitted,
                        params,
                        &mut rng,
                    )
                    .unwrap();
                    for &t in &out {
                        if t != 0 {
                            emitted.push(t);
                        }
                    }
                }

                let json_bytes: Vec<u8> = emitted
                    .iter()
                    .flat_map(|&t| vocab_strs[t as usize].as_bytes().iter().copied())
                    .collect();
                assert_eq!(aut.accepted_bytes(), json_bytes.as_slice());
                let parsed: Value = serde_json::from_slice(&json_bytes).unwrap_or_else(|e| {
                    panic!(
                        "invalid JSON {:?}: {e}",
                        String::from_utf8_lossy(&json_bytes)
                    )
                });
                let obj = parsed.as_object().unwrap();
                let json_str = String::from_utf8_lossy(&json_bytes);
                let id_val = obj.get("id").unwrap_or_else(|| panic!("missing id in {json_str}"));
                assert!(
                    id_val.is_i64() || id_val.is_u64() || id_val.as_f64().is_some_and(|x| x.fract() == 0.0),
                    "id is not an integer in {json_str}: {id_val:?}"
                );
                assert!(
                    obj.get("ok").is_some_and(Value::is_boolean),
                    "ok is not a boolean in {json_str}"
                );
                assert!(!obj.contains_key("extra"));
                assert_eq!(schema_val["additionalProperties"], Value::Bool(false));
            }
        }

        // Deterministic ForcedTokens chain + Terminated boundary checks.
        let char_trie = Arc::new(
            TokTrie::from_strings(["<eos>", "{", "\"", "o", "k", ":", "1", "0", "}"], &[0])
                .unwrap(),
        );
        let compact_schema = r#"{"type":"object","properties":{"ok":{"enum":[1,10]}},"required":["ok"],"additionalProperties":false}"#;
        let mut ff_aut = JsonSchemaAutomaton::with_options(
            compact_schema,
            Arc::clone(&char_trie),
            athanor_verify::automaton::JsonSchemaOptions {
                allow_whitespace: false,
            },
        )
        .unwrap();
        let cv = char_trie.vocab_size();
        let row = vec![1.0_f32; cv];
        let rows5 = [&row[..], &row[..], &row[..], &row[..], &row[..]];
        let uni = vec![1.0 / (cv as f32); cv];
        let q4 = [uni.clone(), uni.clone(), uni.clone(), uni.clone()];
        let stoch = Qwen4SamplingParams {
            temperature: 0.7,
            top_k: 4,
            top_p: 0.9,
            repetition_penalty: 1.0,
            seed: 7,
            ..Default::default()
        };
        // Partial match on ForcedTokens &[1, 2, 3, 4, 2, 5, 6]: accepts 1, 2, replaces 999 -> 3.
        let r1 = verify_constrained_speculative_block(
            &[1, 2, 999, 4],
            &q4,
            &rows5,
            &mut ff_aut,
            &[],
            &stoch,
            &mut rng,
        )
        .unwrap();
        assert_eq!(r1, vec![1, 2, 3]);
        // Matching remaining forced tokens [4, 2, 5, 6] plus bonus valid token (7 or 8).
        let r2 = verify_constrained_speculative_block(
            &[4, 2, 5, 6],
            &q4,
            &rows5,
            &mut ff_aut,
            &[],
            &stoch,
            &mut rng,
        )
        .unwrap();
        assert_eq!(&r2[..4], &[4, 2, 5, 6]);
        assert!(matches!(r2[4], 7 | 8));
        if r2[4] == 7 {
            let close = verify_constrained_speculative_block(
                &[8, 0, 1],
                &q4[..3],
                &rows5[..4],
                &mut ff_aut,
                &[],
                &stoch,
                &mut rng,
            )
            .unwrap();
            assert_eq!(close, vec![8, 0]);
        } else {
            let close = verify_constrained_speculative_block(
                &[0, 1],
                &q4[..2],
                &rows5[..3],
                &mut ff_aut,
                &[],
                &stoch,
                &mut rng,
            )
            .unwrap();
            assert_eq!(close, vec![0]);
        }
        // Subsequent call after Terminated yields empty output without error.
        let after_term = verify_constrained_speculative_block(
            &[1],
            &q4[..1],
            &rows5[..2],
            &mut ff_aut,
            &[],
            &stoch,
            &mut rng,
        )
        .unwrap();
        assert!(after_term.is_empty());
    }

    #[test]
    fn oracle_sample_topk_candidates_matches_sample_logits() {
        let logits = vec![-2.5_f32, 3.1, 0.4, 3.1, -0.7, 1.8, -1.2, 2.4];
        let mut pairs: Vec<(u32, f32)> = logits
            .iter()
            .copied()
            .enumerate()
            .map(|(i, v)| (i as u32, v))
            .collect();
        pairs.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let top_k = 5usize;
        let mut scores: Vec<f32> = pairs[..top_k].iter().map(|p| p.1).collect();
        let mut ids: Vec<u32> = pairs[..top_k].iter().map(|p| p.0).collect();
        scores.push(99.0);
        ids.push(u32::MAX);

        let greedy = SamplingParams {
            temperature: 0.0,
            top_k,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 42,
            ..Default::default()
        };
        let mut r0 = SplitMix64(greedy.seed);
        let mut r1 = SplitMix64(greedy.seed);
        assert_eq!(
            sample_topk_candidates(&scores, &ids, &greedy, &mut r0),
            sample_logits(&logits, None, None, &[], &greedy, &mut r1).unwrap()
        );

        let topk_p = SamplingParams {
            temperature: 0.75,
            top_k,
            top_p: 0.9,
            min_p: 0.2,
            repetition_penalty: 1.0,
            seed: 99,
            ..Default::default()
        };
        assert!(!topk_p.needs_full_logits(&[0, 1, 2], None));
        let mut s0 = SplitMix64(topk_p.seed);
        let mut s1 = SplitMix64(topk_p.seed);
        for _ in 0..32 {
            assert_eq!(
                sample_topk_candidates(&scores, &ids, &topk_p, &mut s0),
                sample_logits(&logits, None, None, &[], &topk_p, &mut s1).unwrap()
            );
        }
    }

    #[test]
    fn oracle_dry_c_vs_naive() {
        let mut rng = SplitMix64(0xD87C_0001_55AA_1234);
        for case in 0..300u32 {
            let hist_len = (rng.next_u64() as usize) % 120;
            let alphabet = 2 + ((rng.next_u64() as usize) % 6);
            let mut history: Vec<u32> = (0..hist_len)
                .map(|_| (rng.next_u64() as usize % alphabet) as u32)
                .collect();
            if case % 2 == 0 && hist_len >= 4 {
                let pat = [1u32, 99, 2, 1, 99, 2];
                for _ in 0..3 {
                    history.extend_from_slice(&pat);
                }
                history.extend_from_slice(&[1, 99]);
            }

            let breakers = if case % 3 == 0 { vec![99, 0] } else { Vec::new() };
            let params = SamplingParams {
                dry_multiplier: if case % 4 == 1 { 0.0 } else { 0.8 },
                dry_base: 1.75,
                dry_allowed_length: 1 + ((rng.next_u64() as usize) % 4),
                dry_count_multiplier: if case % 5 == 1 { 0.0 } else { 0.75 },
                dry_count_base: 1.5,
                dry_count_allowed: 1 + ((rng.next_u64() as usize) % 4),
                dry_count_min_match: 1 + ((rng.next_u64() as usize) % 3),
                dry_penalty_last_n: match case % 6 {
                    0 => 0,
                    1 => 8,
                    2 => 32,
                    _ => 256,
                },
                dry_sequence_breakers: breakers,
                ..Default::default()
            };

            let got = compute_dry_penalties(&history, &params);
            let want = naive_dry_penalties(&history, &params);
            assert_eq!(got.len(), want.len(), "len mismatch on case {case}");
            for ((gt, gp), (wt, wp)) in got.iter().zip(&want) {
                assert_eq!(gt, wt, "tok mismatch on case {case}");
                assert!(
                    (gp - wp).abs() < 1e-10,
                    "penalty mismatch tok={gt} case={case}: got={gp} want={wp}"
                );
            }
        }

        // Large lookback (>512 tokens) exercises heap fallback for Z-array + >64 hit spill.
        let mut long_hist = Vec::with_capacity(700);
        for _ in 0..175 {
            long_hist.extend_from_slice(&[3u32, 4, 5, 6]);
        }
        long_hist.extend_from_slice(&[3u32, 4, 5]);
        let long_params = SamplingParams {
            dry_multiplier: 0.6,
            dry_allowed_length: 3,
            dry_count_multiplier: 0.8,
            dry_count_allowed: 3,
            dry_count_min_match: 2,
            dry_penalty_last_n: 700,
            ..Default::default()
        };
        let got_long = compute_dry_penalties(&long_hist, &long_params);
        let want_long = naive_dry_penalties(&long_hist, &long_params);
        assert_eq!(got_long.len(), want_long.len());
        for ((gt, gp), (wt, wp)) in got_long.iter().zip(&want_long) {
            assert_eq!(gt, wt);
            assert!((gp - wp).abs() < 1e-8);
        }
    }

    #[test]
    fn oracle_min_p_and_penalties_vs_naive() {
        let logits = [4.2_f32, 3.8, 2.9, 1.1, -0.5, 3.8, f32::NEG_INFINITY, 0.2];
        let mut mask = TokenBitmask::new(8);
        mask.allow_token(0);
        mask.allow_token(1);
        mask.allow_token(2);
        mask.allow_token(4);
        mask.allow_token(5);
        mask.allow_token(7);

        let recent = [0u32, 1, 5, 0, 1, 5, 0, 1, 5, 0, 1];
        let biases: [Option<(u32, f64)>; 3] = [None, Some((2, 3.5)), Some((4, -1.5))];
        let masks: [Option<&TokenBitmask>; 2] = [None, Some(&mask)];
        let configs = [
            SamplingParams {
                temperature: 0.8,
                min_p: 0.05,
                presence_penalty: 0.4,
                frequency_penalty: 0.25,
                repetition_penalty: 1.15,
                dry_multiplier: 0.5,
                dry_count_multiplier: 0.8,
                dry_count_allowed: 2,
                ..Default::default()
            },
            SamplingParams {
                temperature: 0.7,
                top_k: 4,
                top_p: 0.9,
                min_p: 0.15,
                frequency_penalty: 0.6,
                ..Default::default()
            },
            SamplingParams {
                temperature: 1.0,
                min_p: 1.5, // >1.0 must still keep top-1
                presence_penalty: -0.3,
                ..Default::default()
            },
            SamplingParams {
                temperature: 0.0, // greedy with penalties and logit_bias
                presence_penalty: 0.8,
                frequency_penalty: 0.5,
                dry_count_multiplier: 0.8,
                dry_count_allowed: 2,
                ..Default::default()
            },
        ];

        for params in &configs {
            for &bm in &masks {
                for &bias in &biases {
                    let got_probs = target_probs_from_logits(&logits, bm, &recent, params);
                    let (oracle_probs, _) =
                        naive_fp64_probs_and_order_with_bias(&logits, bm, &recent, params, None);
                    for (tok, (&g, &o)) in got_probs.iter().zip(&oracle_probs).enumerate() {
                        assert!(
                            ((g as f64) - o).abs() < 1e-6,
                            "prob mismatch tok={tok} params={params:?}: got={g} oracle={o}"
                        );
                    }
                    for trial in 0..24u64 {
                        let seed = 0xBEEF_0001 ^ trial.wrapping_mul(0x9E37_79B9);
                        let mut r0 = SplitMix64(seed);
                        let mut r1 = SplitMix64(seed);
                        assert_eq!(
                            sample_logits_with_bias(&logits, bm, None, &recent, params, bias, &mut r0),
                            naive_sample_sorted_with_bias(
                                &logits, bm, None, &recent, params, bias, &mut r1
                            ),
                            "sample mismatch params={params:?} bias={bias:?} trial={trial}"
                        );
                    }
                }
            }
        }

        // Speculative verifier must update penalties per accepted token.
        let greedy_pres = SamplingParams {
            presence_penalty: 3.0,
            ..Default::default()
        };
        let row0 = [5.0_f32, 4.0, 1.0];
        let row1 = [5.0_f32, 4.0, 1.0];
        let mut r_spec = SplitMix64(1);
        let acc = verify_speculative_block(
            &[0, 0],
            &[vec![0.9, 0.05, 0.05], vec![0.9, 0.05, 0.05]],
            &[&row0, &row1],
            &[],
            &[],
            &greedy_pres,
            &mut r_spec,
        );
        // Step 0 accepts 0 (logit 5.0). Step 1 sees presence_penalty=3.0 on 0 -> 2.0 < 4.0 -> picks 1.
        assert_eq!(acc, vec![0, 1]);
    }

    #[test]
    fn test_dry_c_breaks_newline_breaker_blind_spot() {
        const NL: u32 = 99;
        // Repeated short lines: classic DRY stops at '\n' (m=1 < allowed=2), returning empty penalties.
        let hist = [10u32, NL, 10, NL, 10, NL, 10, NL, 10];

        let classic_only = SamplingParams {
            dry_multiplier: 0.8,
            dry_allowed_length: 2,
            dry_count_multiplier: 0.0,
            dry_sequence_breakers: vec![NL],
            ..Default::default()
        };
        assert!(
            compute_dry_penalties(&hist, &classic_only).is_empty(),
            "classic DRY should be blind across newline sequence breakers"
        );

        let mut dry_c = SamplingParams::interactive_default();
        dry_c.dry_sequence_breakers = vec![NL];
        let pens = compute_dry_penalties(&hist, &dry_c);
        assert_eq!(pens.len(), 1);
        assert_eq!(pens[0].0, NL);
        assert!((pens[0].1 - (0.8_f32 as f64)).abs() < 1e-12);
        assert!(dry_c.needs_full_logits(&hist, None));
    }

    #[test]
    fn test_dry_c_count_only_preserves_double_math_repetition() {
        // Two occurrences of the 2-token pattern [10, 11] -> 12 (typical math LHS/RHS repetition).
        let double_hist = [10u32, 11, 12, 50, 51, 10, 11, 12, 52, 10, 11];

        let classic = SamplingParams {
            dry_multiplier: 0.8,
            dry_allowed_length: 2,
            ..Default::default()
        };
        assert!(
            !compute_dry_penalties(&double_hist, &classic).is_empty(),
            "classic DRY penalizes legitimate 2x repetition"
        );

        let interactive = SamplingParams::interactive_default();
        assert!(
            compute_dry_penalties(&double_hist, &interactive).is_empty(),
            "interactive DRY-C preserves 2x math/code repetition (c=2 < allowed=3)"
        );
        assert!(!interactive.needs_full_logits(&double_hist, None));

        // 3rd prior occurrence (c=3 >= allowed=3) triggers DRY-C.
        let triple_hist = [10u32, 11, 12, 50, 10, 11, 12, 51, 10, 11, 12, 52, 10, 11];
        let pens = compute_dry_penalties(&triple_hist, &interactive);
        assert_eq!(pens.len(), 1);
        assert_eq!(pens[0].0, 12);
        assert!((pens[0].1 - (0.8_f32 as f64)).abs() < 1e-12);
    }

    #[test]
    fn oracle_greedy_argmax_unaffected_matches_full_logits() {
        let mut rng = SplitMix64(0x6AED_4001_9988_7766);
        for case in 0..450u32 {
            let vocab = 16 + ((rng.next_u64() as usize) % 113);
            let logits: Vec<f32> = (0..vocab)
                .map(|_| {
                    let u = rng.next_f64_unit() as f32;
                    u * 12.0 - 6.0
                })
                .collect();
            let mut r_raw = SplitMix64(1);
            let argmax_tok =
                sample_logits(&logits, None, None, &[], &SamplingParams::default(), &mut r_raw)
                    .unwrap();

            let hist_len = (rng.next_u64() as usize) % 36;
            let mut history: Vec<u32> = (0..hist_len)
                .map(|_| (rng.next_u64() as usize % vocab) as u32)
                .collect();
            if case % 5 == 0 && hist_len >= 4 {
                let pat = [1u32, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2];
                history.extend_from_slice(&pat);
            }

            let rep = [0.75_f32, 1.0, 1.35][(rng.next_u64() as usize) % 3];
            let freq = [-0.2_f32, 0.0, 0.25][(rng.next_u64() as usize) % 3];
            let pres = [-0.2_f32, 0.0, 0.4][(rng.next_u64() as usize) % 3];
            let mut params = match case % 3 {
                0 => SamplingParams::default(),
                1 => SamplingParams::interactive_default(),
                _ => SamplingParams {
                    dry_multiplier: 0.8,
                    dry_allowed_length: 2,
                    ..Default::default()
                },
            };
            params.repetition_penalty = rep;
            params.frequency_penalty = freq;
            params.presence_penalty = pres;

            let other = (argmax_tok + 1) % (vocab as u32);
            let bias = match case % 5 {
                0 => None,
                1 => Some((other, 3.0)),
                2 => Some((other, -3.0)),
                3 => Some((argmax_tok, 2.0)),
                _ => Some((argmax_tok, -2.0)),
            };

            if params.greedy_argmax_unaffected(argmax_tok, &history, bias) {
                let mut r_full = SplitMix64(1);
                let full_pick = sample_logits_with_bias(
                    &logits,
                    None,
                    None,
                    &history,
                    &params,
                    bias,
                    &mut r_full,
                )
                .unwrap();
                assert_eq!(
                    argmax_tok, full_pick,
                    "case {case}: greedy_argmax_unaffected certified true but full_logits picked {full_pick}"
                );
            }
        }

        // Targeted contract cases for true vs false certification.
        let mut dry_p = SamplingParams::interactive_default();
        dry_p.repetition_penalty = 1.25;
        dry_p.frequency_penalty = 0.2;
        dry_p.presence_penalty = 0.3;
        let dry_hist = [5u32, 6, 7, 20, 5, 6, 7, 21, 5, 6, 7, 22, 5, 6];
        assert!(dry_p.greedy_argmax_unaffected(1, &dry_hist, None));
        assert!(dry_p.greedy_argmax_unaffected(1, &dry_hist, Some((1, 1.5))));
        assert!(dry_p.greedy_argmax_unaffected(1, &dry_hist, Some((2, -1.5))));
        assert!(!dry_p.greedy_argmax_unaffected(1, &dry_hist, Some((2, 1.5))));
        assert!(!dry_p.greedy_argmax_unaffected(1, &dry_hist, Some((1, -1.5))));
        assert!(!dry_p.greedy_argmax_unaffected(1, &dry_hist, Some((1, f64::NAN))));
        assert!(!dry_p.greedy_argmax_unaffected(5, &dry_hist, None));
        assert!(!dry_p.greedy_argmax_unaffected(7, &dry_hist, None));

        let mut rev_rep = SamplingParams::default();
        rev_rep.repetition_penalty = 0.8;
        assert!(!rev_rep.greedy_argmax_unaffected(1, &[2, 3], None));
        let mut neg_freq = SamplingParams::default();
        neg_freq.frequency_penalty = -0.1;
        assert!(!neg_freq.greedy_argmax_unaffected(1, &[2, 3], None));
    }

    #[test]
    fn oracle_sample_topk_candidates_with_adjustments_matches_full_logits() {
        let mut rng = SplitMix64(0x709A_C0DE_1234_5678);

        let extract_topk = |logits: &[f32], k: usize| -> (Vec<f32>, Vec<u32>) {
            let mut pairs: Vec<(u32, f32)> = logits
                .iter()
                .copied()
                .enumerate()
                .map(|(i, v)| (i as u32, v))
                .collect();
            pairs.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            pairs.truncate(k);
            (
                pairs.iter().map(|p| p.1).collect(),
                pairs.iter().map(|p| p.0).collect(),
            )
        };

        // (a) Full coverage (vocab <= 128): DRY-C + penalties + bias + sampling parity across 32 seeds.
        let vocab_a = 96usize;
        let logits_a: Vec<f32> = (0..vocab_a)
            .map(|i| ((rng.next_f64_unit() * 8.0) - 4.0) as f32 + if i == 11 { 3.5 } else { 0.0 })
            .collect();
        let (scores_a, ids_a) = extract_topk(&logits_a, vocab_a);
        let hist_a = [11u32, 12, 13, 40, 11, 12, 13, 41, 11, 12, 13, 42, 11, 12];
        let mut params_a = SamplingParams::interactive_default();
        params_a.temperature = 0.6;
        params_a.top_p = 0.9;
        params_a.min_p = 0.05;
        params_a.repetition_penalty = 1.15;
        params_a.frequency_penalty = 0.1;
        params_a.presence_penalty = 0.2;
        let bias_a = Some((13u32, -0.5));
        for seed in 1..=32u64 {
            let mut r0 = SplitMix64(seed);
            let mut r1 = SplitMix64(seed);
            let out = sample_topk_candidates_with_adjustments(
                &scores_a,
                &ids_a,
                vocab_a,
                &hist_a,
                &params_a,
                bias_a,
                &mut r0,
            );
            let full = sample_logits_with_bias(
                &logits_a,
                None,
                None,
                &hist_a,
                &params_a,
                bias_a,
                &mut r1,
            )
            .unwrap();
            assert_eq!(out, TopKAdjustedOutcome::Picked(full));
            assert_eq!(r0.next_u64(), r1.next_u64());
        }

        // (b) vocab = 1024, k = 128 greedy: Picked parity + NeedFullLogits when omitted token can win.
        let vocab_b = 1024usize;
        let k_b = 128usize;
        let logits_b: Vec<f32> = (0..vocab_b)
            .map(|i| {
                let tier = 5.0 - (i as f32) * 0.02;
                let jitter = (rng.next_f64_unit() * 0.2) as f32;
                tier + jitter
            })
            .collect();
        let (scores_b, ids_b) = extract_topk(&logits_b, k_b);
        let mut params_b = SamplingParams::interactive_default();
        params_b.temperature = 0.0;
        params_b.repetition_penalty = 1.25;
        params_b.presence_penalty = 0.4;
        let hist_b = [
            ids_b[0], ids_b[1], ids_b[2], 900, ids_b[0], ids_b[1], ids_b[2], 901, ids_b[0],
            ids_b[1], ids_b[2], 902, ids_b[0], ids_b[1],
        ];
        let mut r0 = SplitMix64(7);
        let mut r1 = SplitMix64(7);
        let greedy_out = sample_topk_candidates_with_adjustments(
            &scores_b,
            &ids_b,
            vocab_b,
            &hist_b,
            &params_b,
            Some((ids_b[0], -0.2)),
            &mut r0,
        );
        let greedy_full = sample_logits_with_bias(
            &logits_b,
            None,
            None,
            &hist_b,
            &params_b,
            Some((ids_b[0], -0.2)),
            &mut r1,
        )
        .unwrap();
        assert_eq!(greedy_out, TopKAdjustedOutcome::Picked(greedy_full));

        let omitted_tok = (0..vocab_b as u32)
            .find(|t| !ids_b.contains(t))
            .expect("omitted vocab token");
        assert_eq!(
            sample_topk_candidates_with_adjustments(
                &scores_b,
                &ids_b,
                vocab_b,
                &hist_b,
                &params_b,
                Some((omitted_tok, 5.0)),
                &mut r0,
            ),
            TopKAdjustedOutcome::NeedFullLogits
        );

        let all_penalized: Vec<u32> = ids_b.clone();
        let mut heavy_p = SamplingParams::default();
        heavy_p.repetition_penalty = 2.0;
        heavy_p.presence_penalty = 50.0;
        assert_eq!(
            sample_topk_candidates_with_adjustments(
                &scores_b,
                &ids_b,
                vocab_b,
                &all_penalized,
                &heavy_p,
                None,
                &mut r0,
            ),
            TopKAdjustedOutcome::NeedFullLogits
        );

        // (c) vocab = 1024, k = 128 sampled with top_k = 32 and min_p = 0.05.
        let mut params_c = SamplingParams::default();
        params_c.temperature = 0.6;
        params_c.top_k = 32;
        params_c.min_p = 0.05;
        params_c.top_p = 0.95;
        for seed in 1..=32u64 {
            let mut rc0 = SplitMix64(seed);
            let mut rc1 = SplitMix64(seed);
            let out_c = sample_topk_candidates_with_adjustments(
                &scores_b,
                &ids_b,
                vocab_b,
                &[],
                &params_c,
                None,
                &mut rc0,
            );
            let full_c = sample_logits_with_bias(
                &logits_b,
                None,
                None,
                &[],
                &params_c,
                None,
                &mut rc1,
            )
            .unwrap();
            assert_eq!(out_c, TopKAdjustedOutcome::Picked(full_c));
            assert_eq!(rc0.next_u64(), rc1.next_u64());
        }
    }
}
