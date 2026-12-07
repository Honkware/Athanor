use crate::engine::{LoadedModel, RuntimeError};
use crate::loop_guard::{GuardAction, LoopEvent, LoopGuard};
use crate::sampling::{
    SamplingParams, sample_logits_with_bias, target_probs_from_logits,
    verify_constrained_speculative_block, verify_speculative_block,
};
use athanor_quant::Tokenizer;
use athanor_sched::spec::SplitMix64;
use athanor_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpeculativeRunStats {
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
    pub events: Vec<LoopEvent>,
    pub repetition_stopped: bool,
    pub ttft_ms: f64,
    pub decode_ms: f64,
}

struct StackUtf8 {
    buf: [u8; 8],
    len: usize,
}

impl StackUtf8 {
    fn new() -> Self {
        Self {
            buf: [0u8; 8],
            len: 0,
        }
    }

    fn push<'a>(&'a mut self, tok: u32, tokenizer: &'a Tokenizer, scratch: &'a mut [u8; 64]) -> &'a str {
        let Some(bytes) = tokenizer.token_bytes(tok) else {
            return "";
        };
        if self.len == 0
            && let Ok(s) = std::str::from_utf8(bytes)
        {
            return s;
        }
        let mut out_len = 0usize;
        let mut idx = 0usize;
        while idx < bytes.len() && out_len < scratch.len() {
            if self.len == 0 {
                match std::str::from_utf8(&bytes[idx..]) {
                    Ok(rest) => {
                        let mut take = rest.len().min(scratch.len() - out_len);
                        while take > 0 && !rest.is_char_boundary(take) {
                            take -= 1;
                        }
                        scratch[out_len..out_len + take]
                            .copy_from_slice(&rest.as_bytes()[..take]);
                        out_len += take;
                        break;
                    }
                    Err(err) => {
                        let valid = err.valid_up_to();
                        if valid > 0 {
                            let take = valid.min(scratch.len() - out_len);
                            scratch[out_len..out_len + take]
                                .copy_from_slice(&bytes[idx..idx + take]);
                            out_len += take;
                            idx += valid;
                        }
                        if err.error_len().is_none() {
                            let rem = bytes.len() - idx;
                            if rem <= self.buf.len() {
                                self.buf[..rem].copy_from_slice(&bytes[idx..]);
                                self.len = rem;
                            }
                            break;
                        }
                        idx += err.error_len().unwrap_or(1);
                    }
                }
            } else {
                let take = (self.buf.len() - self.len).min(bytes.len() - idx);
                if take == 0 {
                    self.len = 0;
                    continue;
                }
                self.buf[self.len..self.len + take].copy_from_slice(&bytes[idx..idx + take]);
                self.len += take;
                idx += take;
                match std::str::from_utf8(&self.buf[..self.len]) {
                    Ok(s) => {
                        let cp = s.len().min(scratch.len() - out_len);
                        scratch[out_len..out_len + cp].copy_from_slice(&s.as_bytes()[..cp]);
                        out_len += cp;
                        self.len = 0;
                    }
                    Err(err) => {
                        let valid = err.valid_up_to();
                        if valid > 0 {
                            let cp = valid.min(scratch.len() - out_len);
                            scratch[out_len..out_len + cp].copy_from_slice(&self.buf[..cp]);
                            out_len += cp;
                            self.buf.copy_within(valid..self.len, 0);
                            self.len -= valid;
                        } else if let Some(bad) = err.error_len() {
                            self.buf.copy_within(bad..self.len, 0);
                            self.len -= bad;
                        }
                    }
                }
            }
        }
        std::str::from_utf8(&scratch[..out_len]).unwrap_or("")
    }
}

fn pick_single_step_token(
    logits: &[f32],
    sampling: &SamplingParams,
    history: &[u32],
    automaton: Option<&mut JsonSchemaAutomaton>,
    bitmask: Option<&mut TokenBitmask>,
    guard: Option<&LoopGuard>,
    eos: u32,
    rng: &mut SplitMix64,
) -> Result<Option<(u32, bool)>, RuntimeError> {
    let mut active_bias = None;
    if let Some(g) = guard {
        match g.next_action() {
            GuardAction::StopRepetition => return Ok(None),
            GuardAction::ForceToken(ftok) => {
                if let Some(aut) = automaton {
                    if aut
                        .try_accept_token(ftok)
                        .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                    {
                        return Ok(Some((ftok, false)));
                    }
                    return Err(RuntimeError::StateError(format!(
                        "forced token {ftok} rejected by schema automaton"
                    )));
                }
                return Ok(Some((ftok, false)));
            }
            GuardAction::BiasToken { token, bias } => active_bias = Some((token, bias)),
            GuardAction::Continue => {}
        }
    }

    if let Some(aut) = automaton {
        let bm = bitmask.expect("bitmask allocated with automaton");
        match aut
            .compute_mask_into(bm)
            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
        {
            MaskResult::Terminated => return Ok(None),
            MaskResult::ForcedTokens(ff) => {
                let Some(&ftok) = ff.first() else {
                    return Ok(None);
                };
                if !aut
                    .try_accept_token(ftok)
                    .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                {
                    return Ok(None);
                }
                return Ok(Some((ftok, true)));
            }
            MaskResult::AllAllowed => {
                let Some(tok) =
                    sample_logits_with_bias(logits, None, None, history, sampling, active_bias, rng)
                else {
                    return Ok(None);
                };
                if !aut
                    .try_accept_token(tok)
                    .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                {
                    return Ok(None);
                }
                return Ok(Some((tok, false)));
            }
            MaskResult::Bitmask(_) => {
                let Some(tok) = sample_logits_with_bias(
                    logits,
                    Some(bm),
                    None,
                    history,
                    sampling,
                    active_bias,
                    rng,
                ) else {
                    return Ok(None);
                };
                if !aut
                    .try_accept_token(tok)
                    .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                {
                    return Ok(None);
                }
                return Ok(Some((tok, false)));
            }
        }
    }

    let tok = sample_logits_with_bias(logits, None, None, history, sampling, active_bias, rng)
        .unwrap_or(eos);
    Ok(Some((tok, false)))
}

fn run_target_only_fallback<F>(
    target: &mut LoadedModel,
    slot: u32,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    sampling: &SamplingParams,
    mut automaton: Option<&mut JsonSchemaAutomaton>,
    defer_schema_until_answer: bool,
    mut guard: Option<&mut LoopGuard>,
    cancel: Option<&AtomicBool>,
    mut on_token: F,
) -> Result<(Vec<u32>, SpeculativeRunStats), RuntimeError>
where
    F: FnMut(u32) -> bool,
{
    if let Some((toks, run_stats, report)) = target.try_generate_stream_with_guard(
        slot,
        prompt_ids,
        max_new_tokens,
        true,
        sampling,
        automaton.as_deref_mut(),
        defer_schema_until_answer,
        guard.as_deref_mut(),
        cancel,
        |t| on_token(t),
    )? {
        return Ok((
            toks,
            SpeculativeRunStats {
                drafted_tokens: 0,
                accepted_tokens: 0,
                events: report.events,
                repetition_stopped: report.repetition_stopped,
                ttft_ms: run_stats.ttft_ms,
                decode_ms: run_stats.decode_ms,
            },
        ));
    }

    let t0 = Instant::now();
    target.reset_sequence(slot)?;
    let pre = target.prefill(slot, prompt_ids)?;
    let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let vocab = target.config().vocab_size as usize;
    let eos = target.config().eos_token_ids.first().copied().unwrap_or(2);
    let mut bitmask = automaton.as_ref().map(|_| TokenBitmask::new(vocab));
    let mut rng = SplitMix64(sampling.seed);
    let track_history = sampling.has_token_penalties() || sampling.has_dry() || guard.is_some();
    let mut history = if track_history {
        prompt_ids.to_vec()
    } else {
        Vec::new()
    };
    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut cur_logits = pre.logits;
    let mut utf8 = StackUtf8::new();
    let mut piece_buf = [0u8; 64];
    let mut repetition_stopped = false;
    let decode_start = Instant::now();

    for step in 0..max_new_tokens {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            break;
        }
        if guard
            .as_deref()
            .is_some_and(|g| g.next_action() == GuardAction::StopRepetition)
        {
            repetition_stopped = true;
            break;
        }

        let schema_active = automaton.is_some()
            && (!defer_schema_until_answer
                || !guard.as_deref().is_some_and(LoopGuard::in_thinking));

        if step > 0 {
            let prev_tok = *generated.last().expect("step > 0 implies generated");
            let step_res = target.decode_step(slot, prev_tok)?;
            cur_logits = step_res.logits;
        }

        let aut_opt = if schema_active {
            automaton.as_deref_mut()
        } else {
            None
        };
        let picked = pick_single_step_token(
            &cur_logits,
            sampling,
            &history,
            aut_opt,
            bitmask.as_mut(),
            guard.as_deref(),
            eos,
            &mut rng,
        )?;
        let Some((tok, is_forced_schema)) = picked else {
            if guard
                .as_deref()
                .is_some_and(|g| g.next_action() == GuardAction::StopRepetition)
            {
                repetition_stopped = true;
            }
            break;
        };

        let is_eos = target.config().eos_token_ids.contains(&tok)
            || target.tokenizer().eos_id() == Some(tok);
        generated.push(tok);
        if track_history {
            history.push(tok);
        }
        let cont = on_token(tok);
        if !cont || is_eos {
            break;
        }

        if let Some(g) = guard.as_deref_mut() {
            let piece = utf8.push(tok, target.tokenizer(), &mut piece_buf);
            if g.observe_token(tok, piece, is_forced_schema) == GuardAction::StopRepetition {
                repetition_stopped = true;
                break;
            }
        }
        if schema_active
            && let Some(aut) = automaton.as_deref()
            && aut.is_accepting()
            && matches!(
                aut.accepted_bytes()
                    .iter()
                    .rev()
                    .find(|b| !b.is_ascii_whitespace()),
                Some(b'}' | b']')
            )
        {
            break;
        }
    }

    let events = guard
        .as_deref()
        .map(|g| g.events().to_vec())
        .unwrap_or_default();
    Ok((
        generated,
        SpeculativeRunStats {
            drafted_tokens: 0,
            accepted_tokens: 0,
            events,
            repetition_stopped,
            ttft_ms,
            decode_ms: decode_start.elapsed().as_secs_f64() * 1000.0,
        },
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn generate_speculative_stream<F>(
    target: &mut LoadedModel,
    draft: &mut LoadedModel,
    slot: u32,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    draft_k: usize,
    sampling: &SamplingParams,
    automaton: Option<&mut JsonSchemaAutomaton>,
    guard: Option<&mut LoopGuard>,
    cancel: Option<&AtomicBool>,
    on_token: F,
) -> Result<(Vec<u32>, SpeculativeRunStats), RuntimeError>
where
    F: FnMut(u32) -> bool,
{
    generate_speculative_inner(
        target,
        draft,
        slot,
        prompt_ids,
        max_new_tokens,
        draft_k,
        sampling,
        automaton,
        false,
        guard,
        cancel,
        on_token,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn generate_speculative_stream_deferred<F>(
    target: &mut LoadedModel,
    draft: &mut LoadedModel,
    slot: u32,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    draft_k: usize,
    sampling: &SamplingParams,
    automaton: Option<&mut JsonSchemaAutomaton>,
    defer_schema_until_answer: bool,
    guard: Option<&mut LoopGuard>,
    cancel: Option<&AtomicBool>,
    on_token: F,
) -> Result<(Vec<u32>, SpeculativeRunStats), RuntimeError>
where
    F: FnMut(u32) -> bool,
{
    generate_speculative_inner(
        target,
        draft,
        slot,
        prompt_ids,
        max_new_tokens,
        draft_k,
        sampling,
        automaton,
        defer_schema_until_answer,
        guard,
        cancel,
        on_token,
    )
}

#[allow(clippy::too_many_arguments)]
fn generate_speculative_inner<F>(
    target: &mut LoadedModel,
    draft: &mut LoadedModel,
    slot: u32,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    draft_k: usize,
    sampling: &SamplingParams,
    mut automaton: Option<&mut JsonSchemaAutomaton>,
    defer_schema_until_answer: bool,
    mut guard: Option<&mut LoopGuard>,
    cancel: Option<&AtomicBool>,
    mut on_token: F,
) -> Result<(Vec<u32>, SpeculativeRunStats), RuntimeError>
where
    F: FnMut(u32) -> bool,
{
    if prompt_ids.is_empty() {
        return Err(RuntimeError::InvalidArgument(
            "generate_speculative_stream requires non-empty prompt".into(),
        ));
    }
    if max_new_tokens == 0 || cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        let events = guard
            .as_deref()
            .map(|g| g.events().to_vec())
            .unwrap_or_default();
        return Ok((
            Vec::new(),
            SpeculativeRunStats {
                events,
                ..SpeculativeRunStats::default()
            },
        ));
    }

    // GatedDeltaNet recurrent states cannot rewind across speculative rejections.
    if target.config().gdn_layer_count() > 0 || draft.config().gdn_layer_count() > 0 {
        return run_target_only_fallback(
            target,
            slot,
            prompt_ids,
            max_new_tokens,
            sampling,
            automaton,
            defer_schema_until_answer,
            guard,
            cancel,
            on_token,
        );
    }

    let greedy = !sampling.temperature.is_finite() || sampling.temperature <= 0.0;
    if greedy && !sampling.has_token_penalties() && automaton.is_none() {
        return generate_speculative_greedy_fast(
            target,
            draft,
            slot,
            prompt_ids,
            max_new_tokens,
            draft_k,
            sampling,
            guard,
            cancel,
            on_token,
        );
    }

    let draft_slot = 0u32;
    let k_step = draft_k.clamp(1, 16);
    let max_ctx = (target.config().max_seq_len as usize).min(draft.config().max_seq_len as usize);
    if prompt_ids.len() >= max_ctx {
        return Err(RuntimeError::InvalidArgument(format!(
            "prompt len {} exceeds context limit {max_ctx}",
            prompt_ids.len()
        )));
    }

    let t0 = Instant::now();
    target.reset_sequence(slot)?;
    draft.reset_sequence(draft_slot)?;
    let target_pre = target.prefill(slot, prompt_ids)?;
    let draft_pre = draft.prefill(draft_slot, prompt_ids)?;
    let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut cur_target_logits = target_pre.logits;
    let mut cur_draft_logits = draft_pre.logits;
    let vocab = target.config().vocab_size as usize;
    let eos = target.config().eos_token_ids.first().copied().unwrap_or(2);
    let greedy = !sampling.temperature.is_finite() || sampling.temperature <= 0.0;
    let track_history = sampling.has_token_penalties() || sampling.has_dry() || guard.is_some();
    let mut history = if track_history {
        prompt_ids.to_vec()
    } else {
        Vec::new()
    };
    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut bitmask = automaton.as_ref().map(|_| TokenBitmask::new(vocab));
    let mut rng = SplitMix64(sampling.seed);
    let mut drafted_tokens_total = 0usize;
    let mut accepted_tokens_total = 0usize;
    let mut repetition_stopped = false;
    let mut utf8 = StackUtf8::new();
    let mut piece_buf = [0u8; 64];

    let decode_start = Instant::now();

    while generated.len() < max_new_tokens {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            break;
        }
        if guard
            .as_deref()
            .is_some_and(|g| g.next_action() == GuardAction::StopRepetition)
        {
            repetition_stopped = true;
            break;
        }

        let committed_len = prompt_ids.len() + generated.len();
        let remaining_ctx = max_ctx.saturating_sub(committed_len);
        if remaining_ctx == 0 {
            break;
        }
        let remaining_gen = max_new_tokens - generated.len();
        let schema_active = automaton.is_some()
            && (!defer_schema_until_answer
                || !guard.as_deref().is_some_and(LoopGuard::in_thinking));
        let guard_intervening = guard
            .as_deref()
            .is_some_and(|g| g.next_action() != GuardAction::Continue);

        if remaining_gen == 1 || remaining_ctx <= 2 || guard_intervening {
            let aut_opt = if schema_active {
                automaton.as_deref_mut()
            } else {
                None
            };
            let picked = pick_single_step_token(
                &cur_target_logits,
                sampling,
                &history,
                aut_opt,
                bitmask.as_mut(),
                guard.as_deref(),
                eos,
                &mut rng,
            )?;
            let Some((tok, is_forced_schema)) = picked else {
                if guard
                    .as_deref()
                    .is_some_and(|g| g.next_action() == GuardAction::StopRepetition)
                {
                    repetition_stopped = true;
                }
                break;
            };

            let is_eos = target.config().eos_token_ids.contains(&tok)
                || target.tokenizer().eos_id() == Some(tok);
            generated.push(tok);
            if track_history {
                history.push(tok);
            }
            let cont = on_token(tok);
            let guard_stop = if !is_eos
                && let Some(g) = guard.as_deref_mut()
            {
                let piece = utf8.push(tok, target.tokenizer(), &mut piece_buf);
                g.observe_token(tok, piece, is_forced_schema) == GuardAction::StopRepetition
            } else {
                false
            };
            if guard_stop {
                repetition_stopped = true;
                break;
            }
            if !cont || is_eos || generated.len() >= max_new_tokens {
                break;
            }
            if schema_active
                && let Some(aut) = automaton.as_deref()
                && aut.is_accepting()
                && matches!(
                    aut.accepted_bytes()
                        .iter()
                        .rev()
                        .find(|b| !b.is_ascii_whitespace()),
                    Some(b'}' | b']')
                )
            {
                break;
            }

            if committed_len + 1 >= max_ctx {
                break;
            }
            cur_target_logits = target.decode_step(slot, tok)?.logits;
            cur_draft_logits = draft.decode_step(draft_slot, tok)?.logits;
            continue;
        }

        let block_k = k_step.min(remaining_gen - 1).min(remaining_ctx - 1);
        let mut draft_tokens = Vec::with_capacity(block_k);
        let mut draft_probs: Vec<Vec<f32>> = Vec::with_capacity(block_k);
        let mut draft_history = if sampling.has_token_penalties() || sampling.has_dry() {
            history.clone()
        } else {
            Vec::new()
        };
        let mut draft_rng = SplitMix64(rng.0 ^ 0xD2AF_7000_0000_0001);

        for step in 0..block_k {
            let d_tok = sample_logits_with_bias(
                &cur_draft_logits,
                None,
                None,
                &draft_history,
                sampling,
                None,
                &mut draft_rng,
            )
            .unwrap_or(eos);
            if greedy {
                draft_probs.push(Vec::new());
            } else {
                draft_probs.push(target_probs_from_logits(
                    &cur_draft_logits,
                    None,
                    &draft_history,
                    sampling,
                ));
            }
            draft_tokens.push(d_tok);
            if !draft_history.is_empty() {
                draft_history.push(d_tok);
            }
            if step + 1 < block_k {
                cur_draft_logits = draft.decode_step(draft_slot, d_tok)?.logits;
            }
        }
        drafted_tokens_total += draft_tokens.len();

        let verified_rows = target.verify_tokens_with_logits(slot, &draft_tokens)?;
        let mut target_logit_refs: Vec<&[f32]> = Vec::with_capacity(verified_rows.len() + 1);
        target_logit_refs.push(&cur_target_logits);
        for row in &verified_rows {
            target_logit_refs.push(row.as_slice());
        }

        let mut accepted = if schema_active {
            let aut = automaton.as_deref_mut().expect("schema_active checked");
            verify_constrained_speculative_block(
                &draft_tokens,
                &draft_probs,
                &target_logit_refs,
                aut,
                &history,
                sampling,
                &mut rng,
            )
            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
        } else {
            let masks = vec![None; target_logit_refs.len()];
            verify_speculative_block(
                &draft_tokens,
                &draft_probs,
                &target_logit_refs,
                &masks,
                &history,
                sampling,
                &mut rng,
            )
        };

        if accepted.is_empty() {
            target.rewind_slot(slot, committed_len)?;
            draft.rewind_slot(draft_slot, committed_len)?;
            break;
        }
        if accepted.len() > remaining_gen {
            accepted.truncate(remaining_gen);
        }

        let mut commit_count = 0usize;
        let mut done = false;
        for &tok in &accepted {
            let is_eos = target.config().eos_token_ids.contains(&tok)
                || target.tokenizer().eos_id() == Some(tok);
            generated.push(tok);
            commit_count += 1;
            if track_history {
                history.push(tok);
            }

            let was_in_thinking = guard.as_deref().is_some_and(LoopGuard::in_thinking);
            let cont = on_token(tok);
            let mut guard_intervene = false;
            if !is_eos
                && let Some(g) = guard.as_deref_mut()
            {
                let piece = utf8.push(tok, target.tokenizer(), &mut piece_buf);
                let act = g.observe_token(tok, piece, false);
                if act == GuardAction::StopRepetition {
                    repetition_stopped = true;
                    done = true;
                    break;
                }
                guard_intervene = act != GuardAction::Continue;
            }
            let thinking_just_ended = defer_schema_until_answer
                && automaton.is_some()
                && was_in_thinking
                && !guard.as_deref().is_some_and(LoopGuard::in_thinking);

            if !cont || is_eos || generated.len() >= max_new_tokens {
                done = true;
                break;
            }
            if schema_active
                && let Some(aut) = automaton.as_deref()
                && aut.is_accepting()
                && matches!(
                    aut.accepted_bytes()
                        .iter()
                        .rev()
                        .find(|b| !b.is_ascii_whitespace()),
                    Some(b'}' | b']')
                )
            {
                done = true;
                break;
            }
            // Truncate remaining speculative tokens if LoopGuard intervened or deferred schema just armed.
            if guard_intervene || thinking_just_ended {
                break;
            }
        }

        let matching_draft = draft_tokens
            .iter()
            .zip(&accepted[..commit_count])
            .take_while(|(d, a)| d == a)
            .count();
        accepted_tokens_total += matching_draft;

        if done || generated.len() >= max_new_tokens {
            break;
        }

        // Synchronize both KV caches to committed_len + commit_count and grab next-step logits.
        let target_keep = committed_len + commit_count - 1;
        if commit_count <= block_k {
            target.rewind_slot(slot, target_keep)?;
            let last_tok = accepted[commit_count - 1];
            cur_target_logits = target.decode_step(slot, last_tok)?.logits;
        } else {
            let bonus_tok = accepted[block_k];
            cur_target_logits = target.decode_step(slot, bonus_tok)?.logits;
        }

        if commit_count <= block_k {
            let draft_keep = committed_len + commit_count - 1;
            if draft.sequence_len(draft_slot)? > draft_keep {
                draft.rewind_slot(draft_slot, draft_keep)?;
            }
            let last_tok = accepted[commit_count - 1];
            cur_draft_logits = draft.decode_step(draft_slot, last_tok)?.logits;
        } else {
            let tail_toks = [draft_tokens[block_k - 1], accepted[block_k]];
            let mut rows = draft.verify_tokens_with_logits(draft_slot, &tail_toks)?;
            cur_draft_logits = rows.pop().expect("two tail rows returned");
        }
    }

    target.reset_sequence(slot)?;
    draft.reset_sequence(draft_slot)?;

    let events = guard
        .as_deref()
        .map(|g| g.events().to_vec())
        .unwrap_or_default();
    Ok((
        generated,
        SpeculativeRunStats {
            drafted_tokens: drafted_tokens_total,
            accepted_tokens: accepted_tokens_total,
            events,
            repetition_stopped,
            ttft_ms,
            decode_ms: decode_start.elapsed().as_secs_f64() * 1000.0,
        },
    ))
}

enum StepPred {
    Greedy(u32),
    Logits(Vec<f32>),
}

fn next_step_needs_logits(
    sampling: &SamplingParams,
    history: &[u32],
    guard: Option<&LoopGuard>,
) -> bool {
    guard.is_some_and(|g| matches!(g.next_action(), GuardAction::BiasToken { .. }))
        || sampling.needs_full_logits(history, None)
}

fn prefill_pred(
    model: &mut LoadedModel,
    slot: u32,
    tokens: &[u32],
    need_logits: bool,
) -> Result<StepPred, RuntimeError> {
    if need_logits {
        Ok(StepPred::Logits(model.prefill(slot, tokens)?.logits))
    } else {
        let (tok, _) = model.prefill_greedy(slot, tokens)?;
        Ok(StepPred::Greedy(tok))
    }
}

fn decode_pred(
    model: &mut LoadedModel,
    slot: u32,
    token: u32,
    need_logits: bool,
) -> Result<StepPred, RuntimeError> {
    if need_logits {
        Ok(StepPred::Logits(model.decode_step(slot, token)?.logits))
    } else {
        let (tok, _) = model.decode_step_greedy(slot, token)?;
        Ok(StepPred::Greedy(tok))
    }
}

struct SpecDepthArbiter {
    k_max: usize,
    alpha: [f64; 15],
    beta: [f64; 15],
    draft_step_ms: f64,
    verify_ms: f64,
    plain_ms: f64,
    has_draft_obs: bool,
    has_verify_obs: bool,
    has_plain_obs: bool,
    rounds: usize,
    cooldown_steps: usize,
    cooldown_budget: usize,
    probe_due: bool,
}

impl SpecDepthArbiter {
    fn new(draft_k: usize) -> Self {
        Self {
            k_max: draft_k.clamp(1, 15),
            alpha: [1.6; 15],
            beta: [1.4; 15],
            draft_step_ms: 0.0,
            verify_ms: 0.0,
            plain_ms: 0.0,
            has_draft_obs: false,
            has_verify_obs: false,
            has_plain_obs: false,
            rounds: 0,
            cooldown_steps: 0,
            cooldown_budget: 16,
            probe_due: false,
        }
    }

    fn observe_round(
        &mut self,
        drafted: usize,
        accepted: usize,
        draft_ms: f64,
        draft_calls: usize,
        verify_ms: f64,
    ) {
        let decay = 0.90;
        let cap = 24.0;
        for i in 0..drafted.min(self.alpha.len()) {
            let is_accept = i < accepted;
            if is_accept {
                self.alpha[i] = self.alpha[i] * decay + 1.0;
                self.beta[i] *= decay;
            } else {
                self.alpha[i] *= decay;
                self.beta[i] = self.beta[i] * decay + 1.0;
            }
            let sum = self.alpha[i] + self.beta[i];
            if sum > cap {
                let s = cap / sum;
                self.alpha[i] *= s;
                self.beta[i] *= s;
            }
            if !is_accept {
                break;
            }
        }

        if draft_calls > 0 && draft_ms.is_finite() && draft_ms > 0.0 {
            let per_step = draft_ms / (draft_calls as f64);
            if self.has_draft_obs {
                self.draft_step_ms = 0.75 * self.draft_step_ms + 0.25 * per_step;
            } else {
                self.draft_step_ms = per_step;
                self.has_draft_obs = true;
            }
        }

        if verify_ms.is_finite() && verify_ms > 0.0 {
            if self.has_verify_obs {
                self.verify_ms = 0.75 * self.verify_ms + 0.25 * verify_ms;
            } else {
                self.verify_ms = verify_ms;
                self.has_verify_obs = true;
            }
        }

        self.rounds += 1;
    }

    fn observe_plain_step(&mut self, step_ms: f64) {
        if step_ms.is_finite() && step_ms > 0.0 {
            if self.has_plain_obs {
                self.plain_ms = 0.75 * self.plain_ms + 0.25 * step_ms;
            } else {
                self.plain_ms = step_ms;
                self.has_plain_obs = true;
            }
        }
    }

    fn consume_cooldown_step(&mut self) {
        if self.cooldown_steps > 0 {
            self.cooldown_steps -= 1;
            if self.cooldown_steps == 0 {
                self.probe_due = true;
            }
        }
    }

    fn expected_tokens(&self, k: usize) -> f64 {
        let mut expected = 1.0;
        let mut surv = 1.0;
        for i in 0..k.min(self.alpha.len()) {
            let denom = (self.alpha[i] + self.beta[i]).max(1e-9);
            let p_i = self.alpha[i] / denom;
            surv *= p_i;
            expected += surv;
        }
        expected
    }

    fn best_nonzero_k(&self, cap: usize) -> (usize, f64) {
        let mut best_k = 1usize;
        let mut best_rate = f64::NEG_INFINITY;
        for k in 1..=cap {
            let round_ms = ((k as f64) * self.draft_step_ms + self.verify_ms).max(1e-6);
            let rate = self.expected_tokens(k) / round_ms;
            if rate > best_rate {
                best_rate = rate;
                best_k = k;
            }
        }
        (best_k, best_rate)
    }

    fn choose_k(&mut self, max_allowed: usize) -> usize {
        let cap = self.k_max.min(max_allowed);
        if cap == 0 {
            return 0;
        }
        if self.rounds == 0 {
            return cap.min(4);
        }
        if self.cooldown_steps > 0 {
            return 0;
        }
        if !self.has_plain_obs {
            return 0;
        }
        if self.probe_due {
            self.probe_due = false;
            return self.best_nonzero_k(cap).0.min(2).max(1);
        }
        if !self.has_draft_obs || !self.has_verify_obs {
            return cap.min(2);
        }
        let plain_rate = 1.0 / self.plain_ms.max(1e-6);
        let (best_k, best_rate) = self.best_nonzero_k(cap);
        if plain_rate > best_rate {
            self.cooldown_steps = self.cooldown_budget;
            self.cooldown_budget = (self.cooldown_budget * 2).min(64);
            0
        } else {
            self.cooldown_budget = 16;
            best_k
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn generate_speculative_greedy_fast<F>(
    target: &mut LoadedModel,
    draft: &mut LoadedModel,
    slot: u32,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    draft_k: usize,
    sampling: &SamplingParams,
    mut guard: Option<&mut LoopGuard>,
    cancel: Option<&AtomicBool>,
    mut on_token: F,
) -> Result<(Vec<u32>, SpeculativeRunStats), RuntimeError>
where
    F: FnMut(u32) -> bool,
{
    let draft_slot = 0u32;
    let k_step = draft_k.clamp(1, 15);
    let max_ctx = (target.config().max_seq_len as usize).min(draft.config().max_seq_len as usize);
    if prompt_ids.len() >= max_ctx {
        return Err(RuntimeError::InvalidArgument(format!(
            "prompt len {} exceeds context limit {max_ctx}",
            prompt_ids.len()
        )));
    }

    let eos = target.config().eos_token_ids.first().copied().unwrap_or(2);
    let track_history = sampling.has_token_penalties() || sampling.has_dry() || guard.is_some();
    let mut history = if track_history {
        prompt_ids.to_vec()
    } else {
        Vec::new()
    };

    let init_action = guard.as_deref().map(LoopGuard::next_action);
    if init_action == Some(GuardAction::StopRepetition) {
        let events = guard
            .as_deref()
            .map(|g| g.events().to_vec())
            .unwrap_or_default();
        return Ok((
            Vec::new(),
            SpeculativeRunStats {
                events,
                repetition_stopped: true,
                ..SpeculativeRunStats::default()
            },
        ));
    }

    let t0 = Instant::now();
    target.reset_sequence(slot)?;
    draft.reset_sequence(draft_slot)?;

    let mut rng = SplitMix64(sampling.seed);
    let first_opt = if let Some(GuardAction::ForceToken(ftok)) = init_action {
        let _ = target.prefill_greedy(slot, prompt_ids)?; // ignore: KV state warmed; forced token overrides first argmax
        Some(ftok)
    } else {
        let init_need = next_step_needs_logits(sampling, &history, guard.as_deref());
        match prefill_pred(target, slot, prompt_ids, init_need)? {
            StepPred::Greedy(t) => Some(t),
            StepPred::Logits(logits) => pick_single_step_token(
                &logits,
                sampling,
                &history,
                None,
                None,
                guard.as_deref(),
                eos,
                &mut rng,
            )?
            .map(|(t, _)| t),
        }
    };

    let Some(first_tok) = first_opt else {
        let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let repetition_stopped = guard
            .as_deref()
            .is_some_and(|g| g.next_action() == GuardAction::StopRepetition);
        target.reset_sequence(slot)?;
        draft.reset_sequence(draft_slot)?;
        let events = guard
            .as_deref()
            .map(|g| g.events().to_vec())
            .unwrap_or_default();
        return Ok((
            Vec::new(),
            SpeculativeRunStats {
                events,
                repetition_stopped,
                ttft_ms,
                decode_ms: 0.0,
                ..SpeculativeRunStats::default()
            },
        ));
    };

    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut drafted_tokens_total = 0usize;
    let mut accepted_tokens_total = 0usize;
    let mut repetition_stopped = false;
    let mut utf8 = StackUtf8::new();
    let mut piece_buf = [0u8; 64];

    let first_is_eos = target.config().eos_token_ids.contains(&first_tok)
        || target.tokenizer().eos_id() == Some(first_tok);
    generated.push(first_tok);
    if track_history {
        history.push(first_tok);
    }
    let first_cont = on_token(first_tok);
    let first_guard_stop = if !first_is_eos
        && let Some(g) = guard.as_deref_mut()
    {
        let piece = utf8.push(first_tok, target.tokenizer(), &mut piece_buf);
        g.observe_token(first_tok, piece, false) == GuardAction::StopRepetition
    } else {
        false
    };
    if first_guard_stop {
        repetition_stopped = true;
    }
    let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if !first_cont
        || first_is_eos
        || first_guard_stop
        || generated.len() >= max_new_tokens
        || prompt_ids.len() + 1 >= max_ctx
    {
        target.reset_sequence(slot)?;
        draft.reset_sequence(draft_slot)?;
        let events = guard
            .as_deref()
            .map(|g| g.events().to_vec())
            .unwrap_or_default();
        return Ok((
            generated,
            SpeculativeRunStats {
                events,
                repetition_stopped,
                ttft_ms,
                decode_ms: 0.0,
                ..SpeculativeRunStats::default()
            },
        ));
    }

    let mut draft_init = Vec::with_capacity(prompt_ids.len() + 1);
    draft_init.extend_from_slice(prompt_ids);
    draft_init.push(first_tok);
    let (mut cur_draft_tok, _) = draft.prefill_greedy(draft_slot, &draft_init)?;
    let mut draft_synced_len = prompt_ids.len() + 1;
    let mut arbiter = SpecDepthArbiter::new(k_step);
    let decode_start = Instant::now();
    let mut pending_tok = first_tok;

    while generated.len() < max_new_tokens {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            break;
        }
        let guard_action = guard.as_deref().map(LoopGuard::next_action);
        if guard_action == Some(GuardAction::StopRepetition) {
            repetition_stopped = true;
            break;
        }

        let committed_len = prompt_ids.len() + generated.len();
        let remaining_ctx = max_ctx.saturating_sub(committed_len);
        if remaining_ctx == 0 {
            break;
        }
        let remaining_gen = max_new_tokens - generated.len();
        let guard_intervening = guard_action.is_some_and(|act| act != GuardAction::Continue);

        if remaining_gen == 1
            || remaining_ctx <= 2
            || guard_intervening
            || sampling.needs_full_logits(&history, None)
        {
            if let Some(GuardAction::ForceToken(ftok)) = guard_action {
                let is_eos = target.config().eos_token_ids.contains(&ftok)
                    || target.tokenizer().eos_id() == Some(ftok);
                generated.push(ftok);
                if track_history {
                    history.push(ftok);
                }
                let cont = on_token(ftok);
                let guard_stop = if !is_eos
                    && let Some(g) = guard.as_deref_mut()
                {
                    let piece = utf8.push(ftok, target.tokenizer(), &mut piece_buf);
                    g.observe_token(ftok, piece, false) == GuardAction::StopRepetition
                } else {
                    false
                };
                if guard_stop {
                    repetition_stopped = true;
                }
                if !cont
                    || is_eos
                    || guard_stop
                    || generated.len() >= max_new_tokens
                    || committed_len + 1 >= max_ctx
                {
                    break;
                }
                let _ = target.decode_step_greedy(slot, pending_tok)?; // ignore: KV state advanced; forced token already emitted
                pending_tok = ftok;
                continue;
            }

            let need_logits = next_step_needs_logits(sampling, &history, guard.as_deref());
            let t_plain = Instant::now();
            let pred = decode_pred(target, slot, pending_tok, need_logits)?;
            if !need_logits {
                arbiter.observe_plain_step(t_plain.elapsed().as_secs_f64() * 1000.0);
            }
            let picked = match pred {
                StepPred::Greedy(t) => Some(t),
                StepPred::Logits(logits) => pick_single_step_token(
                    &logits,
                    sampling,
                    &history,
                    None,
                    None,
                    guard.as_deref(),
                    eos,
                    &mut rng,
                )?
                .map(|(t, _)| t),
            };
            let Some(tok) = picked else {
                if guard
                    .as_deref()
                    .is_some_and(|g| g.next_action() == GuardAction::StopRepetition)
                {
                    repetition_stopped = true;
                }
                break;
            };

            let is_eos = target.config().eos_token_ids.contains(&tok)
                || target.tokenizer().eos_id() == Some(tok);
            generated.push(tok);
            if track_history {
                history.push(tok);
            }
            let cont = on_token(tok);
            let guard_stop = if !is_eos
                && let Some(g) = guard.as_deref_mut()
            {
                let piece = utf8.push(tok, target.tokenizer(), &mut piece_buf);
                g.observe_token(tok, piece, false) == GuardAction::StopRepetition
            } else {
                false
            };
            if guard_stop {
                repetition_stopped = true;
            }
            if !cont
                || is_eos
                || guard_stop
                || generated.len() >= max_new_tokens
                || committed_len + 1 >= max_ctx
            {
                break;
            }
            pending_tok = tok;
            continue;
        }

        let max_block = k_step.min(remaining_gen - 1).min(remaining_ctx - 1);
        let block_k = arbiter.choose_k(max_block);
        if block_k == 0 {
            let t_plain = Instant::now();
            let (tok, _) = target.decode_step_greedy(slot, pending_tok)?;
            arbiter.observe_plain_step(t_plain.elapsed().as_secs_f64() * 1000.0);
            arbiter.consume_cooldown_step();

            let is_eos = target.config().eos_token_ids.contains(&tok)
                || target.tokenizer().eos_id() == Some(tok);
            generated.push(tok);
            if track_history {
                history.push(tok);
            }
            let cont = on_token(tok);
            let guard_stop = if !is_eos
                && let Some(g) = guard.as_deref_mut()
            {
                let piece = utf8.push(tok, target.tokenizer(), &mut piece_buf);
                g.observe_token(tok, piece, false) == GuardAction::StopRepetition
            } else {
                false
            };
            if guard_stop {
                repetition_stopped = true;
            }
            if !cont
                || is_eos
                || guard_stop
                || generated.len() >= max_new_tokens
                || committed_len + 1 >= max_ctx
            {
                break;
            }
            pending_tok = tok;
            continue;
        }

        if draft_synced_len < committed_len {
            let missed_start = draft_synced_len - prompt_ids.len();
            let missed = &generated[missed_start..];
            let catchup = draft.verify_tokens_greedy(draft_slot, missed)?;
            cur_draft_tok = *catchup.last().expect("missed tokens non-empty");
        }

        let t_draft = Instant::now();
        let mut draft_tokens = Vec::with_capacity(block_k);
        draft_tokens.push(cur_draft_tok);
        let mut prev_d = cur_draft_tok;
        for _ in 1..block_k {
            let (next_d, _) = draft.decode_step_greedy(draft_slot, prev_d)?;
            draft_tokens.push(next_d);
            prev_d = next_d;
        }
        let mut draft_time_ms = t_draft.elapsed().as_secs_f64() * 1000.0;
        let mut draft_calls = block_k.saturating_sub(1);
        drafted_tokens_total += draft_tokens.len();

        let mut verify_batch = Vec::with_capacity(block_k + 1);
        verify_batch.push(pending_tok);
        verify_batch.extend_from_slice(&draft_tokens);

        let dry_triggers_in_block = if sampling.has_dry() {
            let mut probe_hist = history.clone();
            let mut triggered = false;
            for &dt in &draft_tokens {
                probe_hist.push(dt);
                if sampling.needs_full_logits(&probe_hist, None) {
                    triggered = true;
                    break;
                }
            }
            triggered
        } else {
            false
        };

        let mut accepted = Vec::with_capacity(block_k + 1);
        let verify_ms = if !dry_triggers_in_block {
            let t_ver = Instant::now();
            let target_preds = target.verify_tokens_greedy(slot, &verify_batch)?;
            let elapsed_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
            let mut mismatch = false;
            for i in 0..block_k {
                let expected = target_preds[i];
                if draft_tokens[i] == expected {
                    accepted.push(draft_tokens[i]);
                } else {
                    accepted.push(expected);
                    mismatch = true;
                    break;
                }
            }
            if !mismatch && let Some(&bonus) = target_preds.get(block_k) {
                accepted.push(bonus);
            }
            elapsed_ms
        } else {
            let verified_rows = target.verify_tokens_with_logits(slot, &verify_batch)?;
            let mut cand_hist = history.clone();
            let mut mismatch = false;
            for i in 0..block_k {
                let Some(expected) = sample_logits_with_bias(
                    &verified_rows[i],
                    None,
                    None,
                    &cand_hist,
                    sampling,
                    None,
                    &mut rng,
                ) else {
                    mismatch = true;
                    break;
                };
                if draft_tokens[i] == expected {
                    accepted.push(draft_tokens[i]);
                    cand_hist.push(draft_tokens[i]);
                } else {
                    accepted.push(expected);
                    mismatch = true;
                    break;
                }
            }
            if !mismatch
                && let Some(bonus_row) = verified_rows.get(block_k)
                && let Some(bonus) = sample_logits_with_bias(
                    bonus_row,
                    None,
                    None,
                    &cand_hist,
                    sampling,
                    None,
                    &mut rng,
                )
            {
                accepted.push(bonus);
            }
            0.0
        };

        if accepted.is_empty() {
            target.rewind_slot(slot, committed_len - 1)?;
            draft.rewind_slot(draft_slot, committed_len)?;
            break;
        }
        if accepted.len() > remaining_gen {
            accepted.truncate(remaining_gen);
        }

        let mut commit_count = 0usize;
        let mut done = false;
        for &tok in &accepted {
            let is_eos = target.config().eos_token_ids.contains(&tok)
                || target.tokenizer().eos_id() == Some(tok);
            generated.push(tok);
            commit_count += 1;
            if track_history {
                history.push(tok);
            }

            let cont = on_token(tok);
            let mut guard_intervene = false;
            if !is_eos
                && let Some(g) = guard.as_deref_mut()
            {
                let piece = utf8.push(tok, target.tokenizer(), &mut piece_buf);
                let act = g.observe_token(tok, piece, false);
                if act == GuardAction::StopRepetition {
                    repetition_stopped = true;
                    done = true;
                    break;
                }
                guard_intervene = act != GuardAction::Continue;
            }
            if !cont || is_eos || generated.len() >= max_new_tokens {
                done = true;
                break;
            }
            if guard_intervene {
                break;
            }
        }

        let matching_draft = draft_tokens
            .iter()
            .zip(&accepted[..commit_count])
            .take_while(|(d, a)| d == a)
            .count();
        accepted_tokens_total += matching_draft;

        if done || generated.len() >= max_new_tokens || committed_len + commit_count >= max_ctx {
            break;
        }

        let target_keep = committed_len + commit_count - 1;
        if target.sequence_len(slot)? > target_keep {
            target.rewind_slot(slot, target_keep)?;
        }

        let new_pending = accepted[commit_count - 1];
        let t_resync = Instant::now();
        if commit_count <= block_k {
            let draft_keep = committed_len + commit_count - 1;
            if draft.sequence_len(draft_slot)? > draft_keep {
                draft.rewind_slot(draft_slot, draft_keep)?;
            }
            cur_draft_tok = draft.decode_step_greedy(draft_slot, new_pending)?.0;
            draft_calls += 1;
        } else {
            let tail_toks = [draft_tokens[block_k - 1], new_pending];
            let tail = draft.verify_tokens_greedy(draft_slot, &tail_toks)?;
            cur_draft_tok = *tail.last().expect("two tail predictions returned");
            draft_calls += 2;
        }
        draft_time_ms += t_resync.elapsed().as_secs_f64() * 1000.0;
        draft_synced_len = committed_len + commit_count;
        arbiter.observe_round(
            block_k,
            matching_draft,
            draft_time_ms,
            draft_calls,
            verify_ms,
        );
        pending_tok = new_pending;
    }

    target.reset_sequence(slot)?;
    draft.reset_sequence(draft_slot)?;

    let events = guard
        .as_deref()
        .map(|g| g.events().to_vec())
        .unwrap_or_default();
    Ok((
        generated,
        SpeculativeRunStats {
            drafted_tokens: drafted_tokens_total,
            accepted_tokens: accepted_tokens_total,
            events,
            repetition_stopped,
            ttft_ms,
            decode_ms: decode_start.elapsed().as_secs_f64() * 1000.0,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::build_synthetic_gguf_bytes;
    use crate::loop_guard::{LoopGuardConfig, ThinkingTags};
    use athanor_ir::model::{ArchitectureKind, ModelConfig};
    use athanor_ir::vram::{HardwareProbe, SyntheticHardwareProbe};
    use athanor_quant::checkpoint::GgufArchive;
    use athanor_verify::automaton::TokTrie;
    use std::sync::Arc;

    fn run_target_only_greedy(
        target: &mut LoadedModel,
        prompt_ids: &[u32],
        max_new: usize,
    ) -> Vec<u32> {
        let mut out = Vec::with_capacity(max_new);
        target.reset_sequence(0).unwrap();
        let pre = target.prefill(0, prompt_ids).unwrap();
        let eos = target.config().eos_token_ids.first().copied().unwrap_or(2);
        let mut tok = pre.next_token;
        for step in 0..max_new {
            if step > 0 {
                let (next_t, _) = target.decode_step_greedy(0, tok).unwrap();
                tok = next_t;
            }
            out.push(tok);
            if tok == eos {
                break;
            }
        }
        target.reset_sequence(0).unwrap();
        out
    }

    #[test]
    fn oracle_speculative_greedy_matches_target_only() {
        let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
            .probe()
            .unwrap();
        let cfg = ModelConfig::tiny_dense();
        let target_bytes = build_synthetic_gguf_bytes(&cfg, 0x1001).unwrap();
        let draft_diff_bytes = build_synthetic_gguf_bytes(&cfg, 0x9999).unwrap();

        let target_gguf = GgufArchive::from_bytes(target_bytes.clone()).unwrap();
        let same_draft_gguf = GgufArchive::from_bytes(target_bytes).unwrap();
        let diff_draft_gguf = GgufArchive::from_bytes(draft_diff_bytes).unwrap();

        let mut target = LoadedModel::load_from_source(&target_gguf, Some(cfg.clone()), None, &hw)
            .unwrap();
        let mut same_draft =
            LoadedModel::load_from_source(&same_draft_gguf, Some(cfg.clone()), None, &hw).unwrap();
        let mut diff_draft =
            LoadedModel::load_from_source(&diff_draft_gguf, Some(cfg), None, &hw).unwrap();

        let prompt = [1u32, 17, 42, 65, 99];
        let expected = run_target_only_greedy(&mut target, &prompt, 20);
        assert!(!expected.is_empty());

        let greedy = SamplingParams::default();
        let (spec_same, stats_same) = generate_speculative_stream(
            &mut target,
            &mut same_draft,
            0,
            &prompt,
            20,
            4,
            &greedy,
            None,
            None,
            None,
            |_| true,
        )
        .unwrap();
        assert_eq!(spec_same, expected);
        assert!(stats_same.drafted_tokens > 0);
        assert_eq!(stats_same.accepted_tokens, stats_same.drafted_tokens);

        let (spec_diff, stats_diff) = generate_speculative_stream(
            &mut target,
            &mut diff_draft,
            0,
            &prompt,
            20,
            4,
            &greedy,
            None,
            None,
            None,
            |_| true,
        )
        .unwrap();
        assert_eq!(spec_diff, expected);
        assert!(stats_diff.drafted_tokens > 0);
    }

    #[test]
    fn speculative_constrained_and_guard_budget_respects_rewinds() {
        let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
            .probe()
            .unwrap();
        let mut target =
            LoadedModel::synthetic_tiny(ArchitectureKind::DenseTransformer, &hw).unwrap();
        let mut draft =
            LoadedModel::synthetic_tiny(ArchitectureKind::DenseTransformer, &hw).unwrap();

        let vocab = target.config().vocab_size as usize;
        let mut tokens = Vec::with_capacity(vocab);
        for id in 0..vocab as u32 {
            tokens.push(target.tokenizer().token_bytes(id).unwrap_or(&[]).to_vec());
        }
        let trie = Arc::new(TokTrie::from_bytes(tokens, &target.config().eos_token_ids).unwrap());
        let schema = r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}"#;
        let mut aut = JsonSchemaAutomaton::new(schema, trie).unwrap();

        let prompt = [1u32, 12, 34];
        let (toks, _) = generate_speculative_stream(
            &mut target,
            &mut draft,
            0,
            &prompt,
            64,
            3,
            &SamplingParams::default(),
            Some(&mut aut),
            None,
            None,
            |_| true,
        )
        .unwrap();
        assert!(!toks.is_empty());
        let text = target.tokenizer().decode(&toks);
        let parsed: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
        assert!(parsed["ok"].is_boolean());

        let tags = ThinkingTags {
            open_text: "<think>".into(),
            close_text: "</think>".into(),
            open_tokens: vec![10],
            close_tokens: vec![11],
        };
        let gcfg = LoopGuardConfig {
            thinking_budget: Some(0),
            ramp_steps: 0,
            ..LoopGuardConfig::default()
        };
        let mut guard = LoopGuard::new(gcfg, tags, true);
        let (guarded_toks, gstats) = generate_speculative_stream(
            &mut target,
            &mut draft,
            0,
            &prompt,
            6,
            3,
            &SamplingParams::default(),
            None,
            Some(&mut guard),
            None,
            |_| true,
        )
        .unwrap();
        assert_eq!(guarded_toks.first().copied(), Some(11));
        assert!(gstats.events.contains(&LoopEvent::ThinkingBudgetReached));

        // Hybrid GDN target falls back cleanly without erroring on rewind.
        let mut gdn_target =
            LoadedModel::synthetic_tiny(ArchitectureKind::HybridAttentionGdn, &hw).unwrap();
        let (gdn_toks, gdn_stats) = generate_speculative_stream(
            &mut gdn_target,
            &mut draft,
            0,
            &prompt,
            6,
            3,
            &SamplingParams::default(),
            None,
            None,
            None,
            |_| true,
        )
        .unwrap();
        assert_eq!(gdn_toks.len(), 6);
        assert_eq!(gdn_stats.drafted_tokens, 0);
    }

    #[test]
    fn oracle_speculative_fast_greedy_matches_target_only_with_dry_c() {
        let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
            .probe()
            .unwrap();
        let cfg = ModelConfig::tiny_dense();
        let target_bytes = build_synthetic_gguf_bytes(&cfg, 0x2026).unwrap();
        let draft_diff_bytes = build_synthetic_gguf_bytes(&cfg, 0x7777).unwrap();

        let target_gguf = GgufArchive::from_bytes(target_bytes.clone()).unwrap();
        let same_draft_gguf = GgufArchive::from_bytes(target_bytes).unwrap();
        let diff_draft_gguf = GgufArchive::from_bytes(draft_diff_bytes).unwrap();

        let mut target =
            LoadedModel::load_from_source(&target_gguf, Some(cfg.clone()), None, &hw).unwrap();
        let mut same_draft =
            LoadedModel::load_from_source(&same_draft_gguf, Some(cfg.clone()), None, &hw).unwrap();
        let mut diff_draft =
            LoadedModel::load_from_source(&diff_draft_gguf, Some(cfg), None, &hw).unwrap();

        let prompt = [1u32, 17, 42, 65, 99];
        let aggressive_dry = SamplingParams {
            dry_count_multiplier: 5.0,
            dry_count_base: 1.75,
            dry_count_allowed: 1,
            dry_count_min_match: 1,
            dry_penalty_last_n: 64,
            ..SamplingParams::default()
        };

        for sampling in [SamplingParams::interactive_default(), aggressive_dry] {
            let (expected, _) = run_target_only_fallback(
                &mut target,
                0,
                &prompt,
                32,
                &sampling,
                None,
                false,
                None,
                None,
                |_| true,
            )
            .unwrap();
            assert!(!expected.is_empty());

            let (spec_same, stats_same) = generate_speculative_stream(
                &mut target,
                &mut same_draft,
                0,
                &prompt,
                32,
                4,
                &sampling,
                None,
                None,
                None,
                |_| true,
            )
            .unwrap();
            assert_eq!(spec_same, expected);
            assert!(stats_same.drafted_tokens > 0);

            let (spec_diff, stats_diff) = generate_speculative_stream(
                &mut target,
                &mut diff_draft,
                0,
                &prompt,
                32,
                4,
                &sampling,
                None,
                None,
                None,
                |_| true,
            )
            .unwrap();
            assert_eq!(spec_diff, expected);
            assert!(stats_diff.drafted_tokens > 0);
        }
    }

    #[test]
    fn spec_depth_arbiter_bypasses_slow_low_accept_and_scales_fast_high_accept() {
        let mut slow_arb = SpecDepthArbiter::new(4);
        assert_eq!(slow_arb.choose_k(4), 4);
        slow_arb.observe_plain_step(5.2);
        slow_arb.observe_round(4, 0, 2.8 * 4.0, 4, 5.5);
        slow_arb.observe_round(4, 0, 2.8 * 4.0, 4, 5.5);
        assert_eq!(slow_arb.choose_k(4), 0);
        for _ in 0..15 {
            slow_arb.consume_cooldown_step();
            assert_eq!(slow_arb.choose_k(4), 0);
        }
        slow_arb.consume_cooldown_step();
        let probe_k = slow_arb.choose_k(4);
        assert!((1..=2).contains(&probe_k));

        let mut fast_arb = SpecDepthArbiter::new(8);
        fast_arb.observe_plain_step(8.0);
        for _ in 0..6 {
            fast_arb.observe_round(6, 6, 6.0, 6, 6.0);
        }
        let chosen = fast_arb.choose_k(8);
        assert!(chosen >= 4, "expected deep draft for fast high-accept pair, got {chosen}");
    }

    #[test]
    fn oracle_speculative_adaptive_bypass_and_reprobe_matches_target_only() {
        let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
            .probe()
            .unwrap();
        let cfg = ModelConfig::tiny_dense();
        let target_bytes = build_synthetic_gguf_bytes(&cfg, 0x2026).unwrap();
        let diff_bytes = build_synthetic_gguf_bytes(&cfg, 0x7777).unwrap();

        let target_gguf = GgufArchive::from_bytes(target_bytes).unwrap();
        let diff_gguf = GgufArchive::from_bytes(diff_bytes).unwrap();

        let mut target =
            LoadedModel::load_from_source(&target_gguf, Some(cfg.clone()), None, &hw).unwrap();
        let mut diff_draft =
            LoadedModel::load_from_source(&diff_gguf, Some(cfg), None, &hw).unwrap();

        let prompt = [1u32, 17, 42, 65, 99];
        let expected = run_target_only_greedy(&mut target, &prompt, 48);
        assert_eq!(expected.len(), 48);

        let (spec_diff, stats_diff) = generate_speculative_stream(
            &mut target,
            &mut diff_draft,
            0,
            &prompt,
            48,
            4,
            &SamplingParams::default(),
            None,
            None,
            None,
            |_| true,
        )
        .unwrap();
        assert_eq!(spec_diff, expected);
        assert!(stats_diff.drafted_tokens > 0);
        assert!(
            stats_diff.drafted_tokens < 48,
            "expected arbiter cooldown to keep drafted_tokens bounded, got {}",
            stats_diff.drafted_tokens
        );
    }
}
