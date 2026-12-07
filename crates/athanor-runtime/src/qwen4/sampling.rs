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
}

impl Default for Qwen4SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 0x4154_484E_4F52_0001,
        }
    }
}

fn collect_penalized_ids(recent_tokens: &[u32], vocab_size: usize, penalty: f32) -> Vec<u32> {
    if !penalty.is_finite() || penalty <= 0.0 || penalty == 1.0 || recent_tokens.is_empty() {
        return Vec::new();
    }
    let mut ids: Vec<u32> = recent_tokens
        .iter()
        .copied()
        .filter(|&tok| (tok as usize) < vocab_size)
        .collect();
    ids.sort_unstable();
    ids.dedup();
    ids
}

fn visit_allowed_logits<F>(
    logits: &[f32],
    bitmask: Option<&TokenBitmask>,
    penalized_ids: &[u32],
    penalty: f64,
    mut f: F,
) where
    F: FnMut(u32, f64),
{
    let mut p_cursor = 0usize;
    let apply = |tok: u32, raw: f32, cursor: &mut usize| -> Option<f64> {
        if !raw.is_finite() {
            return None;
        }
        let mut v = raw as f64;
        if !penalized_ids.is_empty() {
            while *cursor < penalized_ids.len() && penalized_ids[*cursor] < tok {
                *cursor += 1;
            }
            if *cursor < penalized_ids.len() && penalized_ids[*cursor] == tok {
                v = if v > 0.0 { v / penalty } else { v * penalty };
                if !v.is_finite() {
                    return None;
                }
            }
        }
        if v == 0.0 {
            v = 0.0;
        }
        Some(v)
    };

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
                if let Some(adj) = apply(tok, logits[idx], &mut p_cursor) {
                    f(tok, adj);
                }
                w &= w - 1;
            }
        }
    } else {
        for (idx, &raw) in logits.iter().enumerate() {
            let tok = idx as u32;
            if let Some(adj) = apply(tok, raw, &mut p_cursor) {
                f(tok, adj);
            }
        }
    }
}

fn build_filtered_nucleus(
    logits: &[f32],
    bitmask: Option<&TokenBitmask>,
    recent_tokens: &[u32],
    params: &Qwen4SamplingParams,
) -> Vec<(u32, f64)> {
    let penalized = collect_penalized_ids(recent_tokens, logits.len(), params.repetition_penalty);
    let penalty = params.repetition_penalty as f64;
    let inv_temp = 1.0_f64 / (params.temperature as f64);
    let top_p = if params.top_p.is_finite() {
        params.top_p as f64
    } else {
        1.0
    };

    let cmp_desc = |(a_tok, a_val): &(u32, f64), (b_tok, b_val): &(u32, f64)| -> Ordering {
        b_val
            .partial_cmp(a_val)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a_tok.cmp(b_tok))
    };

    let mut cands: Vec<(u32, f64)> = if params.top_k > 0 {
        let mut all = Vec::new();
        visit_allowed_logits(logits, bitmask, &penalized, penalty, |tok, adj| {
            let scaled = adj * inv_temp;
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
        all
    } else {
        // top_k == 0, top_p < 1.0: prefilter entries more than 16 nats below max before sorting.
        let mut max_scaled = f64::NEG_INFINITY;
        let mut best_tok = None;
        visit_allowed_logits(logits, bitmask, &penalized, penalty, |tok, adj| {
            let scaled = adj * inv_temp;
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
        let cutoff = max_scaled - 16.0;
        let mut kept = Vec::new();
        visit_allowed_logits(logits, bitmask, &penalized, penalty, |tok, adj| {
            let scaled = adj * inv_temp;
            if scaled.is_finite() && scaled >= cutoff {
                kept.push((tok, if scaled == 0.0 { 0.0 } else { scaled }));
            }
        });
        kept.sort_unstable_by(cmp_desc);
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

pub fn sample_logits(
    logits: &[f32],
    bitmask: Option<&TokenBitmask>,
    forced: Option<&[u32]>,
    recent_tokens: &[u32],
    params: &Qwen4SamplingParams,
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

    let penalized = collect_penalized_ids(recent_tokens, logits.len(), params.repetition_penalty);
    let penalty = params.repetition_penalty as f64;

    if !params.temperature.is_finite() || params.temperature <= 0.0 {
        let mut best: Option<(u32, f64)> = None;
        visit_allowed_logits(logits, bitmask, &penalized, penalty, |tok, adj| {
            if best.is_none_or(|(_, best_v)| adj > best_v) {
                best = Some((tok, adj));
            }
        });
        return best.map(|(tok, _)| tok);
    }

    let top_p = if params.top_p.is_finite() {
        params.top_p as f64
    } else {
        1.0
    };
    if params.top_k == 0 && top_p >= 1.0 {
        let inv_temp = 1.0_f64 / (params.temperature as f64);
        let mut max_scaled = f64::NEG_INFINITY;
        let mut best_tok = None;
        visit_allowed_logits(logits, bitmask, &penalized, penalty, |tok, adj| {
            let scaled = adj * inv_temp;
            if scaled.is_finite() && (best_tok.is_none() || scaled > max_scaled) {
                max_scaled = scaled;
                best_tok = Some(tok);
            }
        });
        best_tok?;

        let mut sum_exp = 0.0_f64;
        let mut last_tok = None;
        visit_allowed_logits(logits, bitmask, &penalized, penalty, |tok, adj| {
            let scaled = adj * inv_temp;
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
        visit_allowed_logits(logits, bitmask, &penalized, penalty, |tok, adj| {
            if chosen.is_some() {
                return;
            }
            let scaled = adj * inv_temp;
            if scaled.is_finite() {
                cdf += (scaled - max_scaled).exp();
                if cdf > target {
                    chosen = Some(tok);
                }
            }
        });
        return chosen.or(last_tok);
    }

    let cands = build_filtered_nucleus(logits, bitmask, recent_tokens, params);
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

    if !params.temperature.is_finite() || params.temperature <= 0.0 {
        let penalized =
            collect_penalized_ids(recent_tokens, logits.len(), params.repetition_penalty);
        let penalty = params.repetition_penalty as f64;
        let mut best: Option<(u32, f64)> = None;
        visit_allowed_logits(logits, bitmask, &penalized, penalty, |tok, adj| {
            if best.is_none_or(|(_, best_v)| adj > best_v) {
                best = Some((tok, adj));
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
    if params.top_k == 0 && top_p >= 1.0 {
        let penalized =
            collect_penalized_ids(recent_tokens, logits.len(), params.repetition_penalty);
        let penalty = params.repetition_penalty as f64;
        let inv_temp = 1.0_f64 / (params.temperature as f64);
        let mut max_scaled = f64::NEG_INFINITY;
        let mut has_finite = false;
        visit_allowed_logits(logits, bitmask, &penalized, penalty, |_, adj| {
            let scaled = adj * inv_temp;
            if scaled.is_finite() && (!has_finite || scaled > max_scaled) {
                max_scaled = scaled;
                has_finite = true;
            }
        });
        if !has_finite {
            return out;
        }
        let mut sum_exp = 0.0_f64;
        visit_allowed_logits(logits, bitmask, &penalized, penalty, |_, adj| {
            let scaled = adj * inv_temp;
            if scaled.is_finite() {
                sum_exp += (scaled - max_scaled).exp();
            }
        });
        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            return out;
        }
        let inv_sum = 1.0 / sum_exp;
        visit_allowed_logits(logits, bitmask, &penalized, penalty, |tok, adj| {
            let scaled = adj * inv_temp;
            if scaled.is_finite() {
                out[tok as usize] = ((scaled - max_scaled).exp() * inv_sum) as f32;
            }
        });
        return out;
    }

    let cands = build_filtered_nucleus(logits, bitmask, recent_tokens, params);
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
    let use_penalty = params.repetition_penalty.is_finite()
        && params.repetition_penalty > 0.0
        && params.repetition_penalty != 1.0;
    let mut history = if use_penalty {
        recent_tokens.to_vec()
    } else {
        Vec::new()
    };
    let mut accepted = Vec::with_capacity(n_draft + 1);
    let greedy = !params.temperature.is_finite() || params.temperature <= 0.0;

    for step in 0..n_draft {
        let logits = target_logits[step];
        let mask = target_masks.get(step).copied().flatten();
        let cur_recent = if use_penalty {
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
                if use_penalty {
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
            if use_penalty {
                history.push(tok);
            }
        }
    }

    if let Some(&bonus_logits) = target_logits.get(n_draft) {
        let bonus_mask = target_masks.get(n_draft).copied().flatten();
        let cur_recent = if use_penalty {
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
    let use_penalty = params.repetition_penalty.is_finite()
        && params.repetition_penalty > 0.0
        && params.repetition_penalty != 1.0;
    let mut history = if use_penalty {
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
                if use_penalty {
                    history.push(forced_tok);
                }
                continue;
            }
            MaskResult::AllAllowed => None,
            MaskResult::Bitmask(_) => Some(&mask),
        };

        let cur_recent = if use_penalty {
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
                if use_penalty {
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
            if use_penalty {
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
        let cur_recent = if use_penalty {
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

#[cfg(test)]
mod tests {
    use super::*;
    use athanor_verify::automaton::TokTrie;
    use serde_json::Value;
    use std::sync::Arc;

    fn naive_fp64_probs_and_order(
        logits: &[f32],
        bitmask: Option<&TokenBitmask>,
        recent_tokens: &[u32],
        params: &Qwen4SamplingParams,
    ) -> (Vec<f64>, Vec<(u32, f64)>) {
        let n = logits.len();
        let mut probs = vec![0.0_f64; n];
        if n == 0 {
            return (probs, Vec::new());
        }
        let mut penalized_set = Vec::new();
        if params.repetition_penalty.is_finite()
            && params.repetition_penalty > 0.0
            && params.repetition_penalty != 1.0
        {
            for &t in recent_tokens {
                if (t as usize) < n && !penalized_set.contains(&t) {
                    penalized_set.push(t);
                }
            }
        }
        let penalty = params.repetition_penalty as f64;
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
            if penalized_set.contains(&tok) {
                v = if v > 0.0 { v / penalty } else { v * penalty };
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

    fn naive_sample_sorted(
        logits: &[f32],
        bitmask: Option<&TokenBitmask>,
        forced: Option<&[u32]>,
        recent_tokens: &[u32],
        params: &Qwen4SamplingParams,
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
        let (_, ordered) = naive_fp64_probs_and_order(logits, bitmask, recent_tokens, params);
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
            },
            Qwen4SamplingParams {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                repetition_penalty: 1.35,
                seed: 2,
            },
            Qwen4SamplingParams {
                temperature: 0.8,
                top_k: 3,
                top_p: 1.0,
                repetition_penalty: 1.25,
                seed: 3,
            },
            Qwen4SamplingParams {
                temperature: 0.7,
                top_k: 2,
                top_p: 0.75,
                repetition_penalty: 1.5,
                seed: 4,
            },
            Qwen4SamplingParams {
                temperature: 1.1,
                top_k: 0,
                top_p: 0.85,
                repetition_penalty: 1.2,
                seed: 5,
            },
            Qwen4SamplingParams {
                temperature: 0.9,
                top_k: 0,
                top_p: 0.5,
                repetition_penalty: 1.0,
                seed: 6,
            },
            Qwen4SamplingParams {
                temperature: 0.6,
                top_k: 12,
                top_p: 0.9,
                repetition_penalty: 0.85,
                seed: 7,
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
}
