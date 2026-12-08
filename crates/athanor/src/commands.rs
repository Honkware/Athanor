use crate::chat_cli::{
    CacheTableRow, ChatSession, ChatStreamPrinter, SlashEffect, format_cache_table,
    parse_slash_command,
};
use crate::chat_template::{ChatRenderOptions, render_chat_prompt, stop_strings};
use crate::config::{AthanorConfig, render_toml_with_auto_budget};
use crate::draft_compat::{DrafterKind, validate_draft_compatibility};
use crate::lifecycle::{
    ActiveModel, EngineSlot, LiveModelLoader, ModelTarget, block_on_async,
};
use crate::metal_checks::run_metal_checks;
use crate::ptx_checks::run_ptx_checks;
use crate::pull::{
    PullOptions, ResolveHfOptions, download_file, fetch_hf_metadata_only, hf_resolve_url,
    list_cached_models, list_hf_repo_tree, parse_hf_spec, pull_hf_files, remove_cached_model,
    resolve_and_pull_hf, resolve_hf_cache_dir, safe_join_rel, select_repo_files,
    validate_rel_path,
};
use crate::qwen4_cli::{
    Qwen4CliArgs, bench_qwen4_metal, bench_qwen4_with_dflash, is_qwen4_model_dir,
    parity_qwen4_metal, parity_qwen4_with_dflash,
};
use crate::tool_stream::{ToolStreamEmitter, Utf8ChunkDecoder};
use anyhow::{Context, Result, bail};
use athanor_ir::model::{ArchitectureKind, LayerKind, ModelConfig};
use athanor_ir::vram::{
    CardClass, CardReading, HardwareProbe, HostHardwareProfile, LinuxSysfsProbe,
    SyntheticHardwareProbe, load_config_from_dir, plan_vram,
};
use athanor_quant::blocks::{
    QuantFormat, quantize_row_iq4ks, quantize_row_nvfp4_gguf, quantize_row_q4k,
    quantize_row_q8k_into, repack_iq4ks_to_r4, repack_nvfp4_gguf_to_row_major, repack_q4k_to_r4,
};
use athanor_quant::kv_codec::{IsoQuantKvCodec, KvCodec};
use athanor_quant::matmul::{MatmulScratch, QuantizedMatmul, ScalarMatmul, default_matmul};
use athanor_quant::ptx::build_all_unified_modules;
use athanor_quant::{
    Avx2Matmul, GgufArchive, PtxTarget, cuda_device_count, metal_device_count, probe_cuda_device,
    probe_metal_device,
};
use athanor_runtime::sampling::{SamplingParams, sample_logits_with_bias};
use athanor_runtime::{
    BackendPreference, GuardAction, LoadedModel, LoopGuard, LoopGuardConfig, Qwen4Profile,
    TraceRecorder, UnifiedOptions, UnifiedQuantPref, generate_speculative_stream,
    prompt_opens_thinking,
};
use athanor_sched::radix::{KV_PAGE_TOKENS, PhysicalPagePool, RadixState, RetainedPayload};
use athanor_sched::spec::SplitMix64;
use athanor_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask, TokTrie};
use athanor_verify::bench_guard::{
    BenchGuard, BenchRepInput, BenchSample, DecodeBenchConfig, WARMUP_REPS, WorkloadDigest,
    greedy_pick,
};
use athanor_verify::kernel_check::{CellRunConfig, CellSpec, CellTracker};
use athanor_verify::parity::{
    CalibrationBand, GeometryManifest, Verdict, compare_activation_dirs, compare_hidden_states,
    compare_logits,
};
use serde_json::json;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Default)]
pub struct CliModelOptions {
    pub draft: Option<String>,
    pub offline: bool,
    pub refresh: bool,
    pub strict_vram: bool,
    pub no_loop_guard: bool,
    pub thinking_budget: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CliUnifiedQuant {
    #[default]
    Auto,
    Bf16,
    Fp8,
    Nvfp4,
}

impl CliUnifiedQuant {
    pub const fn to_pref(self) -> UnifiedQuantPref {
        match self {
            Self::Auto => UnifiedQuantPref::Auto,
            Self::Bf16 => UnifiedQuantPref::Bf16,
            Self::Fp8 => UnifiedQuantPref::Fp8,
            Self::Nvfp4 => UnifiedQuantPref::Nvfp4,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CliBackend {
    #[default]
    Auto,
    Cpu,
    Cuda,
    Metal,
}

impl CliBackend {
    pub const fn to_pref(self) -> BackendPreference {
        match self {
            Self::Auto => BackendPreference::Auto,
            Self::Cpu => BackendPreference::Cpu,
            Self::Cuda => BackendPreference::Cuda,
            Self::Metal => BackendPreference::Metal,
        }
    }
}

pub fn probe_hardware(synthetic: bool) -> HostHardwareProfile {
    if synthetic {
        return SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
            .probe()
            .expect("synthetic probe is infallible");
    }
    let mut hw = LinuxSysfsProbe
        .probe()
        .unwrap_or_else(|_| {
            SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
                .probe()
                .expect("synthetic fallback probe is infallible")
        });
    if hw.cards.is_empty() {
        let count = cuda_device_count();
        for idx in 0..count {
            if let Some(dev) = probe_cuda_device(idx) {
                hw.cards.push(CardReading {
                    index: idx as usize,
                    name: dev.name,
                    total_vram_bytes: dev.total_vram_bytes as u64,
                    free_vram_bytes: dev.free_vram_bytes as u64,
                    compute_capability: Some((dev.cc_major as u32, dev.cc_minor as u32)),
                    card_class: CardClass::from_vram_bytes(dev.total_vram_bytes as u64),
                });
            }
        }
        if !hw.cards.is_empty() && hw.pcie_bandwidth_gbps <= 0.0 {
            hw.pcie_bandwidth_gbps = 24.0;
        }
    }
    if hw.cards.is_empty() {
        let count = metal_device_count();
        for idx in 0..count {
            if let Some(dev) = probe_metal_device(idx) {
                let working_set = dev.recommended_max_working_set_bytes;
                hw.cards.push(CardReading {
                    index: idx,
                    name: dev.name,
                    total_vram_bytes: working_set,
                    free_vram_bytes: working_set,
                    compute_capability: None,
                    card_class: CardClass::from_vram_bytes(working_set),
                });
            }
        }
        if !hw.cards.is_empty() && hw.pcie_bandwidth_gbps <= 0.0 {
            hw.pcie_bandwidth_gbps = 400.0;
        }
    }
    hw
}

fn resolve_hf_target_for_cli(
    spec: &str,
    offline: bool,
    refresh: bool,
) -> Result<PathBuf> {
    if let Some(hf) = parse_hf_spec(spec) {
        let opts = ResolveHfOptions {
            offline,
            refresh,
            ..ResolveHfOptions::default()
        };
        let path = block_on_async(resolve_and_pull_hf(&hf, &opts))
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(path)
    } else {
        Ok(PathBuf::from(spec))
    }
}

fn resolve_dflash_for_cli(
    target_path: &Path,
    draft_spec: Option<&str>,
    hw: &HostHardwareProfile,
    offline: bool,
    refresh: bool,
) -> Result<Option<PathBuf>> {
    let Some(raw) = draft_spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let resolve_opts = ResolveHfOptions {
        offline,
        refresh,
        ..ResolveHfOptions::default()
    };
    let draft_hf = parse_hf_spec(raw);
    let draft_meta = if let Some(ref spec) = draft_hf {
        block_on_async(fetch_hf_metadata_only(spec, &resolve_opts))
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .map_err(|e| anyhow::anyhow!("{e}"))?
    } else {
        PathBuf::from(raw)
    };
    let report = validate_draft_compatibility(target_path, &draft_meta, hw)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if !report.is_ok() {
        bail!("draft compatibility failed: {}", report.errors.join("; "));
    }
    for warn in &report.warnings {
        eprintln!("warning: {warn}");
    }
    let final_dir = if let Some(ref spec) = draft_hf {
        block_on_async(resolve_and_pull_hf(spec, &resolve_opts))
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .map_err(|e| anyhow::anyhow!("{e}"))?
    } else {
        draft_meta
    };
    match report.kind {
        DrafterKind::DFlash2 => Ok(Some(final_dir)),
        other => bail!("Q4 MoE target does not support drafter kind {other:?}"),
    }
}

fn load_active_for_cli(
    model_spec: &str,
    synthetic: bool,
    hw: &HostHardwareProfile,
    backend: CliBackend,
    unified_opts: &UnifiedOptions,
    qwen4: &Qwen4CliArgs,
    cli_opts: &CliModelOptions,
) -> Result<ActiveModel> {
    let loader = LiveModelLoader {
        qwen4_opts: qwen4.to_options(),
        unified_opts: unified_opts.clone(),
        backend: backend.to_pref(),
        resolve_opts: ResolveHfOptions {
            offline: cli_opts.offline,
            refresh: cli_opts.refresh,
            ..ResolveHfOptions::default()
        },
        strict_vram: cli_opts.strict_vram,
    };
    let target = ModelTarget::parse_with_draft(model_spec, cli_opts.draft.as_deref(), synthetic);
    let id = target.display_id();
    let prepared = loader.prepare(&id, &target, hw).map_err(|e| anyhow::anyhow!("{e}"))?;
    loader.load(prepared, hw).map_err(|e| anyhow::anyhow!("{e}"))
}

pub fn load_model_for_cli(
    model_spec: Option<&str>,
    synthetic: bool,
    hw: &HostHardwareProfile,
    backend: CliBackend,
    unified_opts: &UnifiedOptions,
) -> Result<LoadedModel> {
    load_model_for_cli_opts(model_spec, synthetic, hw, backend, unified_opts, false, false)
}

fn load_model_for_cli_opts(
    model_spec: Option<&str>,
    synthetic: bool,
    hw: &HostHardwareProfile,
    backend: CliBackend,
    unified_opts: &UnifiedOptions,
    offline: bool,
    refresh: bool,
) -> Result<LoadedModel> {
    let pref = backend.to_pref();
    let target = match model_spec {
        Some(spec) => ModelTarget::parse(spec, synthetic),
        None => ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
    };
    let loaded = match target {
        ModelTarget::Synthetic(arch) => LoadedModel::synthetic_tiny_with_backend(arch, hw, pref)?,
        ModelTarget::Hf(raw) => {
            if synthetic {
                LoadedModel::synthetic_tiny_with_backend(
                    ArchitectureKind::DenseTransformer,
                    hw,
                    pref,
                )?
            } else {
                let path = resolve_hf_target_for_cli(&raw, offline, refresh)?;
                LoadedModel::open_path_with_options(&path, hw, pref, unified_opts.clone())?
            }
        }
        ModelTarget::Path(path) => {
            if synthetic {
                LoadedModel::synthetic_tiny_with_backend(
                    ArchitectureKind::DenseTransformer,
                    hw,
                    pref,
                )?
            } else {
                LoadedModel::open_path_with_options(&path, hw, pref, unified_opts.clone())?
            }
        }
        ModelTarget::WithDraft { target, .. } => match *target {
            ModelTarget::Synthetic(arch) => LoadedModel::synthetic_tiny_with_backend(arch, hw, pref)?,
            ModelTarget::Hf(raw) => {
                let path = resolve_hf_target_for_cli(&raw, offline, refresh)?;
                LoadedModel::open_path_with_options(&path, hw, pref, unified_opts.clone())?
            }
            ModelTarget::Path(path) => {
                LoadedModel::open_path_with_options(&path, hw, pref, unified_opts.clone())?
            }
            ModelTarget::WithDraft { .. } => bail!("nested draft target is unsupported"),
        },
    };
    Ok(loaded)
}

fn push_cli_piece(
    out_text: &mut String,
    piece: &str,
    stop_seqs: &[String],
    on_piece: &mut impl FnMut(&str) -> Result<bool>,
) -> Result<bool> {
    if piece.is_empty() {
        return Ok(true);
    }
    let prev_len = out_text.len();
    out_text.push_str(piece);
    let mut earliest: Option<usize> = None;
    for s in stop_seqs {
        if s.is_empty() {
            continue;
        }
        let mut from = prev_len.saturating_sub(s.len().saturating_sub(1));
        while !out_text.is_char_boundary(from) {
            from -= 1;
        }
        if let Some(rel) = out_text[from..].find(s.as_str()) {
            let abs = from + rel;
            earliest = Some(earliest.map_or(abs, |cur| cur.min(abs)));
        }
    }
    if let Some(cut) = earliest {
        if cut > prev_len {
            let _ = on_piece(&out_text[prev_len..cut])?; // ignore: stop sequence reached; discard continuation bool.
        }
        out_text.truncate(cut);
        return Ok(false);
    }
    on_piece(piece)
}

struct CliTurnSummary {
    text: String,
    generated_tokens: u32,
    ttft_ms: f64,
    decode_tps: f64,
    backend_name: &'static str,
    drafted_tokens: usize,
    accepted_tokens: usize,
    hit_max_tokens: bool,
    vram_used_bytes: usize,
    vram_total_bytes: usize,
    profile: Option<Qwen4Profile>,
}

#[allow(clippy::too_many_arguments)]
fn generate_cli_turn(
    active: &ActiveModel,
    prompt_tokens: &[u32],
    max_tokens: u32,
    sampling: &SamplingParams,
    mut automaton: Option<&mut JsonSchemaAutomaton>,
    mut guard: Option<&mut LoopGuard>,
    stop_seqs: &[String],
    mut on_piece: impl FnMut(&str) -> Result<bool>,
) -> Result<CliTurnSummary> {
    let slot = 0u32;
    let mut utf8 = Utf8ChunkDecoder::default();
    let mut out_text = String::new();
    let mut generated_tokens = 0u32;
    let mut stopped_by_eos = false;
    let mut stopped_by_seq = false;
    let mut callback_err: Option<anyhow::Error> = None;

    if let Some(ref draft_mutex) = active.draft_model {
        let mut target = active.model.lock().unwrap_or_else(|p| p.into_inner());
        let mut draft = draft_mutex.lock().unwrap_or_else(|p| p.into_inner());
        let backend_name = target.backend_name();
        let bos_id = active.config.bos_token_id;
        let (_toks, stats) = generate_speculative_stream(
            &mut target,
            &mut draft,
            slot,
            prompt_tokens,
            max_tokens as usize,
            4,
            sampling,
            automaton.as_deref_mut(),
            guard.as_deref_mut(),
            None,
            |tok| {
                if active.trie.is_eos(tok) || active.config.eos_token_ids.contains(&tok) {
                    stopped_by_eos = true;
                    return false;
                }
                generated_tokens += 1;
                let piece = if bos_id == Some(tok) {
                    String::new()
                } else if let Ok(bytes) = active.trie.token_bytes(tok) {
                    utf8.push(bytes)
                } else {
                    String::new()
                };
                match push_cli_piece(&mut out_text, &piece, stop_seqs, &mut on_piece) {
                    Ok(true) => true,
                    Ok(false) => {
                        stopped_by_seq = true;
                        false
                    }
                    Err(err) => {
                        callback_err = Some(err);
                        false
                    }
                }
            },
        )?;
        if let Some(err) = callback_err {
            return Err(err);
        }
        let tail = utf8.finish();
        if !tail.is_empty() {
            out_text.push_str(&tail);
            let _ = on_piece(&tail)?; // ignore: final UTF-8 tail completes generation turn.
        }
        let decode_steps = generated_tokens.saturating_sub(1);
        let decode_tps = if decode_steps > 0 && stats.decode_ms > 0.0 {
            (decode_steps as f64) / (stats.decode_ms / 1000.0)
        } else {
            0.0
        };
        let hit_max_tokens = max_tokens > 0
            && generated_tokens >= max_tokens
            && !stopped_by_eos
            && !stopped_by_seq
            && !stats.repetition_stopped;
        return Ok(CliTurnSummary {
            text: out_text,
            generated_tokens,
            ttft_ms: stats.ttft_ms,
            decode_tps,
            backend_name,
            drafted_tokens: stats.drafted_tokens,
            accepted_tokens: stats.accepted_tokens,
            hit_max_tokens,
            vram_used_bytes: 0,
            vram_total_bytes: 0,
            profile: None,
        });
    }

    let mut model = active.model.lock().unwrap_or_else(|p| p.into_inner());
    let backend_name = model.backend_name();
    if model.supports_gpu_stream() {
        let bos_id = active.config.bos_token_id;
        if let Some((_toks, stats, report)) = model.try_generate_stream_with_guard(
            slot,
            prompt_tokens,
            max_tokens as usize,
            true,
            sampling,
            automaton.as_deref_mut(),
            false,
            guard.as_deref_mut(),
            None,
            |tok| {
                if active.trie.is_eos(tok) || active.config.eos_token_ids.contains(&tok) {
                    stopped_by_eos = true;
                    return false;
                }
                generated_tokens += 1;
                let piece = if bos_id == Some(tok) {
                    String::new()
                } else if let Ok(bytes) = active.trie.token_bytes(tok) {
                    utf8.push(bytes)
                } else {
                    String::new()
                };
                match push_cli_piece(&mut out_text, &piece, stop_seqs, &mut on_piece) {
                    Ok(true) => true,
                    Ok(false) => {
                        stopped_by_seq = true;
                        false
                    }
                    Err(err) => {
                        callback_err = Some(err);
                        false
                    }
                }
            },
        )? {
            model.reset_sequence(slot)?;
            if let Some(err) = callback_err {
                return Err(err);
            }
            let tail = utf8.finish();
            if !tail.is_empty() {
                out_text.push_str(&tail);
                let _ = on_piece(&tail)?; // ignore: final UTF-8 tail completes generation turn.
            }
            let hit_max_tokens = max_tokens > 0
                && generated_tokens >= max_tokens
                && !stopped_by_eos
                && !stopped_by_seq
                && !report.repetition_stopped;
            return Ok(CliTurnSummary {
                text: out_text,
                generated_tokens,
                ttft_ms: stats.ttft_ms,
                decode_tps: stats.decode_tps,
                backend_name,
                drafted_tokens: 0,
                accepted_tokens: 0,
                hit_max_tokens,
                vram_used_bytes: stats.vram_used_bytes,
                vram_total_bytes: stats.vram_total_bytes,
                profile: stats.profile,
            });
        }
    }

    let vocab = model.tokenizer().vocab_size();
    let mut bitmask = TokenBitmask::new(vocab);
    let mut rng = SplitMix64(sampling.seed);
    let track_history = sampling.has_token_penalties() || sampling.has_dry() || guard.is_some();
    let mut history = if track_history {
        let mut v = Vec::with_capacity(prompt_tokens.len() + max_tokens as usize);
        v.extend_from_slice(prompt_tokens);
        v
    } else {
        Vec::new()
    };

    let t0 = Instant::now();
    let prefill_res = model.prefill(slot, prompt_tokens)?;
    let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let t_decode = Instant::now();

    let mut cur_tok = 0u32;
    for step in 0..max_tokens {
        let guard_action = guard.as_deref().map(LoopGuard::next_action);
        if guard_action == Some(GuardAction::StopRepetition) {
            stopped_by_seq = true;
            break;
        }
        let step_logits_owned;
        let step_next_tok;
        let logits_ref: &[f32] = if step == 0 {
            step_next_tok = prefill_res.next_token;
            &prefill_res.logits
        } else {
            let step_res = model.decode_step(slot, cur_tok)?;
            step_next_tok = step_res.next_token;
            step_logits_owned = step_res.logits;
            &step_logits_owned
        };

        let mut active_bias = None;
        let mut forced_guard = None;
        if let Some(act) = guard_action {
            match act {
                GuardAction::ForceToken(ft) => forced_guard = Some(ft),
                GuardAction::BiasToken { token, bias } => active_bias = Some((token, bias)),
                GuardAction::Continue | GuardAction::StopRepetition => {}
            }
        }

        let mut is_forced_schema = false;
        let chosen_opt = if let Some(ft) = forced_guard {
            if let Some(auto) = automaton.as_deref_mut() {
                if auto.try_accept_token(ft)? {
                    Some(ft)
                } else {
                    None
                }
            } else {
                Some(ft)
            }
        } else if let Some(auto) = automaton.as_deref_mut() {
            match auto.compute_mask_into(&mut bitmask)? {
                MaskResult::Terminated => None,
                MaskResult::AllAllowed => sample_logits_with_bias(
                    logits_ref,
                    None,
                    None,
                    &history,
                    sampling,
                    active_bias,
                    &mut rng,
                ),
                MaskResult::ForcedTokens(toks) => {
                    is_forced_schema = true;
                    toks.first().copied()
                }
                MaskResult::Bitmask(_) => sample_logits_with_bias(
                    logits_ref,
                    Some(&bitmask),
                    None,
                    &history,
                    sampling,
                    active_bias,
                    &mut rng,
                ),
            }
        } else if sampling.temperature <= 0.0
            && !sampling.needs_full_logits(&history, active_bias)
        {
            Some(step_next_tok)
        } else {
            sample_logits_with_bias(
                logits_ref,
                None,
                None,
                &history,
                sampling,
                active_bias,
                &mut rng,
            )
        };

        let Some(chosen) = chosen_opt else {
            stopped_by_seq = true;
            break;
        };
        cur_tok = chosen;

        if forced_guard.is_none()
            && let Some(auto) = automaton.as_deref_mut()
            && !auto.try_accept_token(cur_tok)?
        {
            stopped_by_seq = true;
            break;
        }
        if model.config().eos_token_ids.contains(&cur_tok)
            || model.tokenizer().eos_id() == Some(cur_tok)
        {
            stopped_by_eos = true;
            break;
        }

        generated_tokens += 1;
        if track_history {
            history.push(cur_tok);
        }
        let piece = if let Some(bytes) = model.tokenizer().token_bytes(cur_tok) {
            if bytes.is_ascii() && model.tokenizer().decode(&[cur_tok]).is_empty() {
                String::new()
            } else {
                utf8.push(bytes)
            }
        } else {
            model.tokenizer().decode(&[cur_tok])
        };

        if !push_cli_piece(&mut out_text, &piece, stop_seqs, &mut on_piece)? {
            stopped_by_seq = true;
            break;
        }
        if let Some(g) = guard.as_deref_mut()
            && g.observe_token(cur_tok, &piece, is_forced_schema) == GuardAction::StopRepetition
        {
            stopped_by_seq = true;
            break;
        }
        if let Some(auto) = automaton.as_deref()
            && auto.is_accepting()
            && matches!(
                auto.accepted_bytes()
                    .iter()
                    .rev()
                    .find(|b| !b.is_ascii_whitespace()),
                Some(b'}' | b']')
            )
        {
            stopped_by_seq = true;
            break;
        }
    }

    let decode_sec = t_decode.elapsed().as_secs_f64().max(1e-6);
    let decode_steps = generated_tokens.saturating_sub(1);
    let decode_tps = if decode_steps > 0 {
        (decode_steps as f64) / decode_sec
    } else {
        0.0
    };
    let tail = utf8.finish();
    if !tail.is_empty() {
        out_text.push_str(&tail);
        let _ = on_piece(&tail)?; // ignore: final UTF-8 tail completes generation turn.
    }
    model.reset_sequence(slot)?;

    let hit_max_tokens =
        max_tokens > 0 && generated_tokens >= max_tokens && !stopped_by_eos && !stopped_by_seq;
    Ok(CliTurnSummary {
        text: out_text,
        generated_tokens,
        ttft_ms,
        decode_tps,
        backend_name,
        drafted_tokens: 0,
        accepted_tokens: 0,
        hit_max_tokens,
        vram_used_bytes: 0,
        vram_total_bytes: 0,
        profile: None,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn run_once(
    model_spec: &str,
    prompt: &str,
    max_tokens: u32,
    temperature: f32,
    schema_arg: Option<&str>,
    synthetic: bool,
    backend: CliBackend,
    quant: CliUnifiedQuant,
    max_slots: usize,
    qwen4: &Qwen4CliArgs,
    cli_opts: &CliModelOptions,
) -> Result<()> {
    let hw = probe_hardware(synthetic);
    let unified_opts = UnifiedOptions {
        device_ordinal: 0,
        max_seq_len: qwen4.max_seq,
        max_slots: max_slots.clamp(1, 32),
        quant: quant.to_pref(),
        use_graphs: !qwen4.no_graphs,
        use_pdl: !qwen4.no_pdl,
    };
    let active = load_active_for_cli(
        model_spec,
        synthetic,
        &hw,
        backend,
        &unified_opts,
        qwen4,
        cli_opts,
    )?;

    let mut automaton = if let Some(raw_or_path) = schema_arg {
        let schema_str = if raw_or_path.trim_start().starts_with('{') {
            raw_or_path.to_string()
        } else {
            fs::read_to_string(raw_or_path)
                .with_context(|| format!("read schema file {raw_or_path}"))?
        };
        Some(JsonSchemaAutomaton::new(&schema_str, Arc::clone(&active.trie))?)
    } else {
        None
    };

    let mut prompt_tokens = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        model.tokenizer().encode(prompt, true)
    };
    if prompt_tokens.is_empty() {
        prompt_tokens.push(active.config.bos_token_id.unwrap_or(0));
    }

    let starts_in_thinking = prompt_opens_thinking(prompt, &active.thinking_tags);
    let mut guard = (!cli_opts.no_loop_guard).then(|| {
        LoopGuard::new(
            LoopGuardConfig {
                enabled: true,
                thinking_budget: cli_opts.thinking_budget,
                ..LoopGuardConfig::default()
            },
            active.thinking_tags.clone(),
            starts_in_thinking,
        )
    });
    let sampling = qwen4.to_interactive_sampling_params(temperature);
    let t_total = Instant::now();
    let summary = generate_cli_turn(
        &active,
        &prompt_tokens,
        max_tokens,
        &sampling,
        automaton.as_mut(),
        guard.as_mut(),
        &[],
        |_| Ok(true),
    )?;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    println!("{}", summary.text);
    if summary.drafted_tokens > 0 {
        eprintln!(
            "backend={} prompt_tokens={} generated_tokens={} drafted={} accepted={} ttft_ms={:.3} decode_tps={:.2} total_ms={:.3}",
            summary.backend_name,
            prompt_tokens.len(),
            summary.generated_tokens,
            summary.drafted_tokens,
            summary.accepted_tokens,
            summary.ttft_ms,
            summary.decode_tps,
            total_ms
        );
    } else {
        eprintln!(
            "backend={} prompt_tokens={} generated_tokens={} ttft_ms={:.3} decode_tps={:.2} total_ms={:.3}",
            summary.backend_name,
            prompt_tokens.len(),
            summary.generated_tokens,
            summary.ttft_ms,
            summary.decode_tps,
            total_ms
        );
    }
    if qwen4.profile {
        if summary.vram_total_bytes > 0 {
            let gib = 1024.0 * 1024.0 * 1024.0;
            eprintln!(
                "vram_used_gib={:.2} vram_total_gib={:.2}",
                (summary.vram_used_bytes as f64) / gib,
                (summary.vram_total_bytes as f64) / gib
            );
        }
        if let Some(ref prof) = summary.profile
            && prof.steps > 0
        {
            let s = prof.steps as f64;
            eprintln!(
                "profile_ms_per_step embed_ple={:.3} gr_mix={:.3} gdn={:.3} qsa={:.3} moe={:.3} lm_head={:.3} dflash={:.3} commit={:.3} hc_survive_pct={:.2}",
                prof.embed_ple_ms / s,
                prof.gr_mix_ms / s,
                prof.gdn_ms / s,
                prof.qsa_ms / s,
                prof.moe_ms / s,
                prof.lm_head_ms / s,
                prof.dflash_ms / s,
                prof.commit_ms / s,
                prof.hypercone_surviving_pct
            );
        }
    }
    Ok(())
}

fn resolve_chat_thinking_budget(
    explicit: Option<usize>,
    enable_thinking: bool,
    turn_max: u32,
) -> Option<usize> {
    if !enable_thinking {
        Some(0)
    } else if let Some(b) = explicit {
        Some(b)
    } else if turn_max >= 512 {
        let m = turn_max as usize;
        Some((m * 3 / 4).min(m - 256))
    } else {
        Some((turn_max as usize) / 2)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn chat_cmd(
    model_spec: &str,
    system: Option<String>,
    max_tokens: u32,
    temperature: f32,
    enable_thinking: bool,
    synthetic: bool,
    backend: CliBackend,
    quant: CliUnifiedQuant,
    max_slots: usize,
    qwen4: &Qwen4CliArgs,
    cli_opts: &CliModelOptions,
) -> Result<()> {
    let hw = probe_hardware(synthetic);
    let unified_opts = UnifiedOptions {
        device_ordinal: 0,
        max_seq_len: qwen4.max_seq,
        max_slots: max_slots.clamp(1, 32),
        quant: quant.to_pref(),
        use_graphs: !qwen4.no_graphs,
        use_pdl: !qwen4.no_pdl,
    };
    let active = load_active_for_cli(
        model_spec,
        synthetic,
        &hw,
        backend,
        &unified_opts,
        qwen4,
        cli_opts,
    )?;

    let mut session = ChatSession::new(system, enable_thinking);
    let is_tty = io::stdin().is_terminal();
    let mut printer = ChatStreamPrinter::new(io::stdout().is_terminal());
    let stop_seqs: Vec<String> = stop_strings(active.chat_template.family)
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let sampling = qwen4.to_interactive_sampling_params(temperature);
    let stdin = io::stdin();
    let mut reader = io::BufReader::new(stdin.lock());
    let mut line = String::new();

    loop {
        if is_tty {
            let mut err_out = io::stderr().lock();
            write!(err_out, "> ")?;
            err_out.flush()?;
        }
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(cmd_res) = parse_slash_command(trimmed) {
            match cmd_res {
                Ok(cmd) => match session.apply_command(&cmd) {
                    SlashEffect::Output(msg) => println!("{msg}"),
                    SlashEffect::Exit => break,
                },
                Err(msg) => eprintln!("{msg}"),
            }
            continue;
        }

        session.push_user(trimmed);
        let prompt_str = render_chat_prompt(
            &active.chat_template,
            &session.messages(),
            &ChatRenderOptions {
                tools: None,
                enable_thinking: Some(session.enable_thinking),
                add_generation_prompt: true,
            },
        );
        let starts_in_thinking = prompt_opens_thinking(&prompt_str, &active.thinking_tags);
        let mut prompt_tokens = {
            let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
            model.tokenizer().encode(&prompt_str, true)
        };
        if prompt_tokens.is_empty() {
            prompt_tokens.push(active.config.bos_token_id.unwrap_or(0));
        }
        let max_ctx = active.config.max_seq_len as usize;
        if prompt_tokens.len() >= max_ctx {
            eprintln!(
                "prompt exceeds context length ({} >= {max_ctx}); use /clear to reset conversation",
                prompt_tokens.len()
            );
            continue;
        }
        let turn_max = max_tokens.min((max_ctx - prompt_tokens.len()) as u32);

        let mut emitter = if starts_in_thinking {
            ToolStreamEmitter::new_in_thinking(
                &active.thinking_tags.open_text,
                &active.thinking_tags.close_text,
            )
        } else {
            ToolStreamEmitter::with_thinking_tags(
                &active.thinking_tags.open_text,
                &active.thinking_tags.close_text,
            )
        };
        let eff_budget = resolve_chat_thinking_budget(
            cli_opts.thinking_budget,
            session.enable_thinking,
            turn_max,
        );
        let mut guard = (!cli_opts.no_loop_guard).then(|| {
            LoopGuard::new(
                LoopGuardConfig {
                    enabled: true,
                    thinking_budget: eff_budget,
                    ..LoopGuardConfig::default()
                },
                active.thinking_tags.clone(),
                starts_in_thinking,
            )
        });

        let mut stdout = io::stdout().lock();
        let turn_res = generate_cli_turn(
            &active,
            &prompt_tokens,
            turn_max,
            &sampling,
            None,
            guard.as_mut(),
            &stop_seqs,
            |piece| {
                for ev in emitter.push_str(piece) {
                    printer.push_event(&ev, &mut stdout)?;
                }
                Ok(true)
            },
        )?;
        for ev in emitter.finish() {
            printer.push_event(&ev, &mut stdout)?;
        }
        printer.finish(&mut stdout)?;
        drop(stdout);

        if turn_res.hit_max_tokens {
            let mut err_out = io::stderr().lock();
            if printer.answer_text().is_empty() && !printer.thinking_text().is_empty() {
                writeln!(
                    err_out,
                    "[truncated: reached max_tokens={turn_max} while thinking; pass --max-tokens or --thinking-budget]"
                )?;
            } else {
                writeln!(
                    err_out,
                    "[truncated: reached max_tokens={turn_max}; pass --max-tokens to allow longer replies]"
                )?;
            }
        }

        let reply = if !printer.answer_text().is_empty() {
            printer.answer_text().to_string()
        } else {
            turn_res.text
        };
        printer.reset();
        session.push_assistant(reply);
    }

    Ok(())
}

pub async fn pull_cmd(
    spec_raw: &str,
    revision: Option<&str>,
    files: &[String],
    out_dir: Option<&Path>,
    offline: bool,
    refresh: bool,
) -> Result<()> {
    if let Some(mut spec) = parse_hf_spec(spec_raw) {
        if let Some(rev) = revision {
            validate_rel_path(rev)?;
            spec.revision = rev.to_string();
        }
        if out_dir.is_none() && files.is_empty() {
            let opts = ResolveHfOptions {
                pull: PullOptions::default(),
                cache_dir: resolve_hf_cache_dir(),
                offline,
                refresh,
            };
            let snapshot_path = resolve_and_pull_hf(&spec, &opts).await?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "repo_id": spec.repo_id,
                    "revision": spec.revision,
                    "quant_tag": spec.quant_tag,
                    "filename": spec.filename,
                    "snapshot_path": snapshot_path.display().to_string(),
                    "cache_dir": opts.cache_dir.display().to_string(),
                }))?
            );
            return Ok(());
        }

        let dir = out_dir.map(PathBuf::from).unwrap_or_else(|| {
            PathBuf::from("models").join(spec.repo_id.replace('/', "--"))
        });
        let pull_opts = PullOptions::default();
        if files.is_empty() && (spec.quant_tag.is_some() || spec.filename.is_some()) {
            let client = reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(30))
                .build()?;
            let (entries, _) = list_hf_repo_tree(
                &client,
                &pull_opts.base_url,
                &spec.repo_id,
                &spec.revision,
                pull_opts.bearer_token.as_deref(),
            )
            .await?;
            let selected = select_repo_files(&entries, &spec)?;
            let mut summary = Vec::with_capacity(selected.len());
            for entry in &selected {
                let dest = safe_join_rel(&dir, &entry.path)?;
                let url = hf_resolve_url(&pull_opts.base_url, &spec.repo_id, &spec.revision, &entry.path)?;
                let o = download_file(
                    &client,
                    &url,
                    &dest,
                    entry.lfs.as_ref().map(|l| l.oid.as_str()),
                    &pull_opts,
                )
                .await?;
                summary.push(json!({
                    "path": o.dest_path.display().to_string(),
                    "total_bytes": o.total_bytes,
                    "bytes_downloaded": o.bytes_downloaded,
                    "segments_total": o.segments_total,
                    "segments_resumed": o.segments_resumed,
                    "sha256": o.sha256_hex,
                }));
            }
            println!("{}", serde_json::to_string_pretty(&summary)?);
            return Ok(());
        }

        let outcomes =
            pull_hf_files(&spec.repo_id, &spec.revision, files, &dir, &pull_opts).await?;
        let summary: Vec<serde_json::Value> = outcomes
            .iter()
            .map(|o| {
                json!({
                    "path": o.dest_path.display().to_string(),
                    "total_bytes": o.total_bytes,
                    "bytes_downloaded": o.bytes_downloaded,
                    "segments_total": o.segments_total,
                    "segments_resumed": o.segments_resumed,
                    "sha256": o.sha256_hex,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
    }

    validate_rel_path(spec_raw)?;
    let rev = revision.unwrap_or("main");
    let dir = out_dir.map(PathBuf::from).unwrap_or_else(|| {
        let sanitized = spec_raw.replace('/', "--");
        PathBuf::from("models").join(sanitized)
    });
    let outcomes = pull_hf_files(spec_raw, rev, files, &dir, &PullOptions::default()).await?;
    let summary: Vec<serde_json::Value> = outcomes
        .iter()
        .map(|o| {
            json!({
                "path": o.dest_path.display().to_string(),
                "total_bytes": o.total_bytes,
                "bytes_downloaded": o.bytes_downloaded,
                "segments_total": o.segments_total,
                "segments_resumed": o.segments_resumed,
                "sha256": o.sha256_hex,
            })
        })
        .collect();
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

pub fn cache_list_cmd(json_out: bool) -> Result<()> {
    let cache_dir = resolve_hf_cache_dir();
    let entries = list_cached_models(&cache_dir)?;
    if json_out {
        let payload: Vec<serde_json::Value> = entries
            .iter()
            .map(|e| {
                json!({
                    "repo_id": e.repo_id,
                    "revision": e.revision,
                    "snapshot_path": e.snapshot_path.display().to_string(),
                    "total_bytes": e.total_bytes,
                    "files": e.files,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        let rows: Vec<CacheTableRow> = entries
            .into_iter()
            .map(|e| CacheTableRow {
                repo_id: e.repo_id,
                revision: e.revision,
                total_bytes: e.total_bytes,
                files: e.files,
                snapshot_path: e.snapshot_path.display().to_string(),
            })
            .collect();
        print!("{}", format_cache_table(&rows));
    }
    Ok(())
}

pub fn cache_rm_cmd(target: &str) -> Result<()> {
    let cache_dir = resolve_hf_cache_dir();
    let removed = remove_cached_model(&cache_dir, target)?;
    println!("Removed {removed} cached snapshot(s) for {target}.");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn bench_cmd(
    model_spec: Option<&str>,
    synthetic: bool,
    reps: usize,
    out_json: Option<&Path>,
    out_csv: Option<&Path>,
    trace_dir: Option<&Path>,
    backend: CliBackend,
    quant: CliUnifiedQuant,
    max_slots: usize,
    qwen4: &Qwen4CliArgs,
    cli_opts: &CliModelOptions,
) -> Result<()> {
    let reps = reps.max(1);
    let use_synth = synthetic || model_spec.is_none();
    let hw = probe_hardware(use_synth);
    let resolved_path = match model_spec {
        Some(spec) if !use_synth => {
            Some(resolve_hf_target_for_cli(spec, cli_opts.offline, cli_opts.refresh)?)
        }
        _ => None,
    };
    if !use_synth
        && let Some(ref path) = resolved_path
        && is_qwen4_model_dir(path)
    {
        if matches!(backend, CliBackend::Auto | CliBackend::Cuda)
            && (backend == CliBackend::Cuda || probe_cuda_device(0).is_some())
        {
            let dflash_dir = resolve_dflash_for_cli(
                path,
                cli_opts.draft.as_deref(),
                &hw,
                cli_opts.offline,
                cli_opts.refresh,
            )?;
            return bench_qwen4_with_dflash(
                path,
                reps,
                out_json,
                out_csv,
                qwen4,
                dflash_dir.as_deref(),
            );
        }
        if matches!(backend, CliBackend::Auto | CliBackend::Metal)
            && (backend == CliBackend::Metal || probe_metal_device(0).is_some())
        {
            return bench_qwen4_metal(path, reps, out_json, out_csv, qwen4);
        }
    }
    let spec_str = resolved_path
        .as_ref()
        .map(|p| p.display().to_string());
    let unified_opts = UnifiedOptions {
        device_ordinal: 0,
        max_seq_len: qwen4.max_seq,
        max_slots: max_slots.clamp(1, 32),
        quant: quant.to_pref(),
        use_graphs: !qwen4.no_graphs,
        use_pdl: !qwen4.no_pdl,
    };

    let t_load = Instant::now();
    let mut model = load_model_for_cli_opts(
        spec_str.as_deref(),
        use_synth,
        &hw,
        backend,
        &unified_opts,
        cli_opts.offline,
        cli_opts.refresh,
    )?;
    let cold_start_ms = t_load.elapsed().as_secs_f64() * 1000.0;

    let prompt = "Explain quantized KV cache paging and radix prefix reuse briefly.";
    let mut prompt_tokens = model.tokenizer().encode(prompt, true);
    if prompt_tokens.is_empty() {
        prompt_tokens.push(model.config().bos_token_id.unwrap_or(0));
    }

    let bench_cfg = DecodeBenchConfig {
        max_new_tokens: 16,
        temperature: 0.0,
        top_p: 1.0,
        batch_size: 1,
        seed: 42,
    };

    let mut recorder = TraceRecorder::new();
    let mut trace_clock_us = 0u64;

    // Run required discarded warmup pass before measured reps.
    for _ in 0..WARMUP_REPS {
        let slot = 0u32;
        model.reset_sequence(slot)?;
        let pre = model.prefill(slot, &prompt_tokens)?;
        let mut tok = pre.next_token;
        for _ in 1..bench_cfg.max_new_tokens {
            let st = model.decode_step(slot, tok)?;
            tok = st.next_token;
        }
        model.reset_sequence(slot)?;
    }

    let kv_width = model.config().num_kv_heads as usize * model.config().head_dim as usize;
    let mut rep_inputs = Vec::with_capacity(reps);
    for rep_idx in 0..reps {
        let slot = 0u32;
        model.reset_sequence(slot)?;
        let seq_len = model.sequence_len(slot)?;
        let cache_probe = athanor_verify::bench_guard::CacheProbe {
            seq_len,
            k_width: kv_width,
            v_width: kv_width,
            positions: (0..seq_len).collect(),
            host_kv_checked: true,
        };

        let t_pre = Instant::now();
        let pre = model.prefill(slot, &prompt_tokens)?;
        let prefill_sec = t_pre.elapsed().as_secs_f64().max(1e-6);
        let ttft_ms = prefill_sec * 1000.0;
        let prefill_tps = (prompt_tokens.len() as f64) / prefill_sec;
        let pre_dur_us = (prefill_sec * 1e6).max(1.0) as u64;
        recorder.span(
            "prefill",
            "prefill_batch1",
            "host",
            trace_clock_us,
            pre_dur_us,
            json!({ "rep": rep_idx, "tokens": prompt_tokens.len() }),
        );
        model.record_trace_span(
            "prefill",
            "prefill_batch1",
            "host",
            trace_clock_us,
            pre_dur_us,
            json!({ "rep": rep_idx, "tokens": prompt_tokens.len() }),
        );
        trace_clock_us += pre_dur_us;

        let mut greedy_tokens = Vec::with_capacity(bench_cfg.max_new_tokens as usize);
        let first = greedy_pick(&pre.logits).unwrap_or(pre.next_token);
        greedy_tokens.push(first);

        let t_dec = Instant::now();
        let mut cur = first;
        for _ in 1..bench_cfg.max_new_tokens {
            let step = model.decode_step(slot, cur)?;
            let next = greedy_pick(&step.logits).unwrap_or(step.next_token);
            greedy_tokens.push(next);
            cur = next;
        }
        let decode_sec = t_dec.elapsed().as_secs_f64().max(1e-6);
        let decode_tps = ((greedy_tokens.len().saturating_sub(1)).max(1) as f64) / decode_sec;
        let dec_dur_us = (decode_sec * 1e6).max(1.0) as u64;
        recorder.span(
            "decode",
            "decode_loop",
            "host",
            trace_clock_us,
            dec_dur_us,
            json!({ "rep": rep_idx, "tokens": greedy_tokens.len() }),
        );
        model.record_trace_span(
            "decode",
            "decode_loop",
            "host",
            trace_clock_us,
            dec_dur_us,
            json!({ "rep": rep_idx, "tokens": greedy_tokens.len() }),
        );
        trace_clock_us += dec_dur_us;

        model.reset_sequence(slot)?;
        let digest = WorkloadDigest::compute(&prompt_tokens, &greedy_tokens, &bench_cfg);
        rep_inputs.push(BenchRepInput {
            sample: BenchSample {
                cold_start_ms: if rep_idx == 0 { cold_start_ms } else { 0.0 },
                ttft_ms,
                decode_tps,
                prefill_tps,
                greedy_tokens,
            },
            cache_probe,
            digest,
        });
    }

    let receipt = BenchGuard::validate(WARMUP_REPS, true, &rep_inputs)?;
    let receipt_json = receipt.to_json()?;

    if let Some(path) = out_json {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, &receipt_json)?;
    }
    if let Some(path) = out_csv {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, receipt.to_csv())?;
    }
    if let Some(dir) = trace_dir {
        fs::create_dir_all(dir)?;
        recorder.write_perfetto_json(&dir.join("trace.json"))?;
        model.export_trace(&dir.join("runtime_trace.json"))?;
    }

    println!("{receipt_json}");

    if model.is_cuda() {
        let slot = 0u32;
        let bench_steps =
            64u32.min((4096usize.saturating_sub(prompt_tokens.len())).max(1) as u32);
        model.reset_sequence(slot)?;
        let pre_eager = model.prefill(slot, &prompt_tokens)?;
        let (eager_toks, eager_ms) =
            model.decode_greedy_loop(slot, pre_eager.next_token, bench_steps, false)?;
        model.reset_sequence(slot)?;
        let pre_graph = model.prefill(slot, &prompt_tokens)?;
        let (graph_toks, graph_ms) =
            model.decode_greedy_loop(slot, pre_graph.next_token, bench_steps, true)?;
        model.reset_sequence(slot)?;
        let tokens_match =
            pre_eager.next_token == pre_graph.next_token && eager_toks == graph_toks;
        if !tokens_match {
            bail!("GPU Eager vs CUDA Graph decode mismatch over {bench_steps} steps");
        }
        let eager_tps = (bench_steps as f64) / (eager_ms / 1000.0).max(1e-9);
        let graph_tps = (bench_steps as f64) / (graph_ms / 1000.0).max(1e-9);
        let speedup = graph_tps / eager_tps.max(1e-9);
        eprintln!(
            "gpu_decode_{bench_steps} backend={} eager_tps={eager_tps:.2} graph_tps={graph_tps:.2} speedup={speedup:.2}x tokens_match={tokens_match}",
            model.backend_name()
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn parity_cmd(
    model_spec: Option<&str>,
    synthetic: bool,
    reference_dir: Option<&Path>,
    dump_layers: Option<&Path>,
    geometry_path: Option<&Path>,
    backend: CliBackend,
    compare_cpu_gpu: bool,
    quant: CliUnifiedQuant,
    max_slots: usize,
    qwen4: &Qwen4CliArgs,
    cli_opts: &CliModelOptions,
) -> Result<()> {
    let use_synth = synthetic || model_spec.is_none();
    let hw = probe_hardware(use_synth);
    let resolved_path = match model_spec {
        Some(spec) if !use_synth => {
            Some(resolve_hf_target_for_cli(spec, cli_opts.offline, cli_opts.refresh)?)
        }
        _ => None,
    };
    if !use_synth
        && !compare_cpu_gpu
        && reference_dir.is_none()
        && let Some(ref path) = resolved_path
        && is_qwen4_model_dir(path)
    {
        if matches!(backend, CliBackend::Auto | CliBackend::Cuda)
            && (backend == CliBackend::Cuda || probe_cuda_device(0).is_some())
        {
            let dflash_dir = resolve_dflash_for_cli(
                path,
                cli_opts.draft.as_deref(),
                &hw,
                cli_opts.offline,
                cli_opts.refresh,
            )?;
            return parity_qwen4_with_dflash(path, qwen4, dflash_dir.as_deref());
        }
        if matches!(backend, CliBackend::Auto | CliBackend::Metal)
            && (backend == CliBackend::Metal || probe_metal_device(0).is_some())
        {
            return parity_qwen4_metal(path, qwen4);
        }
    }
    let spec = resolved_path.as_ref().map(|p| p.display().to_string());
    let unified_opts = UnifiedOptions {
        device_ordinal: 0,
        max_seq_len: qwen4.max_seq,
        max_slots: max_slots.clamp(1, 32),
        quant: quant.to_pref(),
        use_graphs: !qwen4.no_graphs,
        use_pdl: !qwen4.no_pdl,
    };

    if compare_cpu_gpu {
        let gpu_backend = match backend {
            CliBackend::Cuda => {
                if probe_cuda_device(0).is_none() {
                    bail!("--compare-cpu-gpu requires an active CUDA GPU");
                }
                CliBackend::Cuda
            }
            CliBackend::Metal => {
                if probe_metal_device(0).is_none() {
                    bail!("--compare-cpu-gpu requires an active Metal GPU");
                }
                CliBackend::Metal
            }
            CliBackend::Cpu => bail!("--compare-cpu-gpu cannot use --backend cpu"),
            CliBackend::Auto => {
                if probe_cuda_device(0).is_some() {
                    CliBackend::Cuda
                } else if probe_metal_device(0).is_some() {
                    CliBackend::Metal
                } else {
                    bail!("--compare-cpu-gpu requires an active CUDA or Metal GPU");
                }
            }
        };
        let mut cpu_model = load_model_for_cli_opts(
            spec.as_deref(),
            use_synth,
            &hw,
            CliBackend::Cpu,
            &unified_opts,
            cli_opts.offline,
            cli_opts.refresh,
        )?;
        let mut gpu_model = load_model_for_cli_opts(
            spec.as_deref(),
            use_synth,
            &hw,
            gpu_backend,
            &unified_opts,
            cli_opts.offline,
            cli_opts.refresh,
        )?;

        let mut prompt_tokens = cpu_model.tokenizer().encode("parity probe prompt", true);
        if prompt_tokens.is_empty() {
            prompt_tokens.push(cpu_model.config().bos_token_id.unwrap_or(0));
        }

        let cpu_hidden = cpu_model.extract_hidden_states(&prompt_tokens)?;
        let gpu_hidden = gpu_model.extract_hidden_states(&prompt_tokens)?;

        cpu_model.reset_sequence(0)?;
        let cpu_pre = cpu_model.prefill(0, &prompt_tokens)?;
        gpu_model.reset_sequence(0)?;
        let gpu_pre = gpu_model.prefill(0, &prompt_tokens)?;

        let quant_mode = gpu_model.quant_mode();
        let band = CalibrationBand::for_quant_mode(quant_mode);
        let logits_parity = compare_logits(&cpu_pre.logits, &gpu_pre.logits, &band, 0)?;
        let hidden_parity = compare_hidden_states(&cpu_hidden, &gpu_hidden)?;
        let hidden_dim = cpu_model.config().hidden_size as usize;
        let last_off = cpu_hidden.len().saturating_sub(hidden_dim);
        let last_token_hidden_parity =
            compare_hidden_states(&cpu_hidden[last_off..], &gpu_hidden[last_off..])?;

        let steps = 8u32;
        let (cpu_tokens, _) = cpu_model.decode_greedy_loop(0, cpu_pre.next_token, steps, false)?;
        cpu_model.reset_sequence(0)?;

        gpu_model.reset_sequence(0)?;
        let gpu_eager_pre = gpu_model.prefill(0, &prompt_tokens)?;
        let (gpu_eager_tokens, _) =
            gpu_model.decode_greedy_loop(0, gpu_eager_pre.next_token, steps, false)?;

        gpu_model.reset_sequence(0)?;
        let gpu_graph_pre = gpu_model.prefill(0, &prompt_tokens)?;
        let (gpu_graph_tokens, _) =
            gpu_model.decode_greedy_loop(0, gpu_graph_pre.next_token, steps, true)?;
        gpu_model.reset_sequence(0)?;

        let cpu_gpu_exact_match =
            cpu_pre.next_token == gpu_pre.next_token && cpu_tokens == gpu_eager_tokens;
        let eager_graph_exact_match = gpu_eager_pre.next_token == gpu_graph_pre.next_token
            && gpu_eager_tokens == gpu_graph_tokens;

        let out = json!({
            "quant_mode": quant_mode,
            "calibration_band": band,
            "prompt_tokens": prompt_tokens,
            "prefill_next_token": {
                "cpu": cpu_pre.next_token,
                "gpu": gpu_pre.next_token,
            },
            "logits_parity": logits_parity,
            "hidden_parity": hidden_parity,
            "last_token_hidden_parity": last_token_hidden_parity,
            "cpu_tokens": cpu_tokens,
            "gpu_eager_tokens": gpu_eager_tokens,
            "gpu_graph_tokens": gpu_graph_tokens,
            "cpu_gpu_exact_match": cpu_gpu_exact_match,
            "eager_graph_exact_match": eager_graph_exact_match,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        let parity_failed = if quant_mode == "nvfp4" {
            logits_parity.verdict == Verdict::Wrong
                || logits_parity.cosine_sim < 0.95
                || !logits_parity.argmax_in_ref_topk
                || last_token_hidden_parity.cosine_sim < 0.95
                || hidden_parity.cosine_sim < 0.85
                || !eager_graph_exact_match
        } else {
            logits_parity.verdict == Verdict::Wrong
                || hidden_parity.verdict == Verdict::Wrong
                || !eager_graph_exact_match
        };
        if parity_failed {
            bail!("CPU vs GPU differential parity check failed");
        }
        return Ok(());
    }

    let mut model = load_model_for_cli(spec.as_deref(), use_synth, &hw, backend, &unified_opts)?;

    let swa = model
        .config()
        .layer_kinds
        .iter()
        .find_map(|k| match *k {
            LayerKind::SlidingWindowAttention { window } => Some(window),
            _ => None,
        })
        .unwrap_or(0);
    let cand_geom = GeometryManifest::from_model_config(
        model.config(),
        model.config().head_dim,
        swa,
        format!("{:?}", model.vram_plan().weight_format),
    )?;
    let expected_geom = if let Some(gp) = geometry_path {
        let g = GeometryManifest::from_file(gp)?;
        g.verify_dimensions_match(&cand_geom)?;
        Some(g)
    } else {
        None
    };

    let mut prompt_tokens = model.tokenizer().encode("parity probe prompt", true);
    if prompt_tokens.is_empty() {
        prompt_tokens.push(model.config().bos_token_id.unwrap_or(0));
    }

    let hidden = model.extract_hidden_states(&prompt_tokens)?;
    model.reset_sequence(0)?;
    let step_res = model.prefill(0, &prompt_tokens)?;
    model.reset_sequence(0)?;

    let mut temp_dump: Option<PathBuf> = None;
    let active_dump_dir = if let Some(dir) = dump_layers {
        Some(dir.to_path_buf())
    } else if reference_dir.is_some() {
        let p = std::env::temp_dir().join(format!("athanor_parity_{}", std::process::id()));
        temp_dump = Some(p.clone());
        Some(p)
    } else {
        None
    };

    if let Some(dir) = &active_dump_dir {
        fs::create_dir_all(dir)?;
        fs::write(dir.join("geometry.manifest"), cand_geom.to_kv_string())?;
        write_f32_le(&dir.join("hidden_states.bin"), &hidden)?;
        write_f32_le(&dir.join("logits.bin"), &step_res.logits)?;
        let mut manifest_tsv = String::from("name\tfile\tlen\n");
        // ignore: fmt::Write for String is infallible.
        let _ = writeln!(manifest_tsv, "hidden_states\thidden_states.bin\t{}", hidden.len());
        // ignore: fmt::Write for String is infallible.
        let _ = writeln!(manifest_tsv, "logits\tlogits.bin\t{}", step_res.logits.len());
        fs::write(dir.join("manifest.tsv"), manifest_tsv)?;
    }

    if let Some(ref_dir) = reference_dir {
        let cand_dir = active_dump_dir.as_ref().expect("candidate dump dir created");
        let report = compare_activation_dirs(
            ref_dir,
            cand_dir,
            expected_geom.as_ref(),
            &CalibrationBand::default(),
        )?;
        if let Some(tmp) = &temp_dump {
            let _ = fs::remove_dir_all(tmp); // ignore: temporary comparison folder cleanup.
        }
        println!("{}", serde_json::to_string_pretty(&report)?);
        if report.worst_verdict == Verdict::Wrong {
            bail!("parity check failed with Verdict::Wrong");
        }
        return Ok(());
    }

    let self_report = compare_logits(
        &step_res.logits,
        &step_res.logits,
        &CalibrationBand::default(),
        0,
    )?;
    let out = json!({
        "backend": model.backend_name(),
        "geometry": cand_geom,
        "hidden_len": hidden.len(),
        "logits_len": step_res.logits.len(),
        "self_parity": self_report,
    });
    println!("{}", serde_json::to_string_pretty(&out)?);
    if self_report.verdict == Verdict::Wrong {
        bail!("self parity check returned Verdict::Wrong");
    }
    Ok(())
}

fn write_f32_le(path: &Path, vals: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes)?;
    Ok(())
}

pub fn kernel_check_cmd(fast: bool, only: Option<&str>, require_manifest: bool) -> Result<()> {
    let has_cuda_driver = athanor_quant::CudaDriverContext::open(0).is_ok();
    let has_metal_driver = athanor_quant::MetalContext::open(0).is_ok();
    let mut manifest = vec![
        CellSpec { name: "ptx.static_oracle_all_targets".into(), required: true },
        CellSpec { name: "msl.static_oracle".into(), required: true },
        CellSpec { name: "quant.q4k_r4_roundtrip".into(), required: true },
        CellSpec { name: "quant.iq4ks_r4_roundtrip".into(), required: true },
        CellSpec { name: "quant.nvfp4_matmul".into(), required: true },
        CellSpec { name: "quant.matmul_q4k_q8k".into(), required: true },
        CellSpec { name: "kv.isoprot_4b".into(), required: true },
        CellSpec { name: "sched.radix_prefix".into(), required: true },
        CellSpec { name: "verify.json_automaton".into(), required: true },
        CellSpec { name: "runtime.synthetic_dense".into(), required: true },
        CellSpec { name: "runtime.synthetic_moe".into(), required: false },
        CellSpec { name: "runtime.synthetic_hybrid_gdn".into(), required: false },
    ];
    if has_cuda_driver {
        for name in [
            "ptx.module_jit_all",
            "ptx.linear_nvfp4_parity",
            "ptx.linear_fp8_parity",
            "ptx.gr_ple_parity",
            "ptx.gdn_chronostate_parity",
            "ptx.qsa_sparse_parity",
            "ptx.moe_dedup_parity",
            "ptx.hypercone_exact_parity",
            "ptx.dflash2_block_parity",
            "ptx.transformer_parity",
        ] {
            manifest.push(CellSpec {
                name: name.into(),
                required: true,
            });
        }
    }
    if has_metal_driver {
        for name in [
            "metal.shader_compile_all",
            "metal.linear_parity",
            "metal.transformer_parity",
            "metal.qwen4_parity",
        ] {
            manifest.push(CellSpec {
                name: name.into(),
                required: true,
            });
        }
    }

    let csv_filters: Option<Vec<String>> = only.and_then(|s| {
        if s.contains(',') {
            Some(
                s.split(',')
                    .map(|item| item.trim().to_string())
                    .filter(|item| !item.is_empty())
                    .collect(),
            )
        } else {
            None
        }
    });
    let cfg = CellRunConfig {
        only: if csv_filters.is_some() {
            None
        } else {
            only.map(ToString::to_string)
        },
        fast,
        require_manifest,
    };
    let mut tracker = CellTracker::new(manifest, cfg)?;

    let matches_filter = |name: &str| -> bool {
        match &csv_filters {
            None => true,
            Some(pats) => pats.iter().any(|p| name.contains(p.as_str())),
        }
    };

    if matches_filter("ptx.static_oracle_all_targets") {
        tracker.run_cell("ptx.static_oracle_all_targets", || {
            for target in [
                PtxTarget::Sm80,
                PtxTarget::Sm89,
                PtxTarget::Sm90a,
                PtxTarget::Sm120a,
            ] {
                let modules = build_all_unified_modules(target);
                if modules.len() != 7 || modules.iter().any(|(_, ptx)| ptx.is_empty()) {
                    return Err(format!(
                        "expected 7 non-empty unified PTX modules for {:?}, got {}",
                        target,
                        modules.len()
                    ));
                }
            }
            Ok(())
        })?;
    }

    if matches_filter("quant.q4k_r4_roundtrip") {
        tracker.run_cell("quant.q4k_r4_roundtrip", || {
            let mut src = vec![0.0f32; 4 * 256];
            for (i, slot) in src.iter_mut().enumerate() {
                *slot = ((i % 97) as f32 - 48.0) * 0.03125;
            }
            let q4 = quantize_row_q4k(&src).map_err(|e| e.to_string())?;
            let r4 = repack_q4k_to_r4(&q4, 4, 256).map_err(|e| e.to_string())?;
            let mut d_q4 = [0.0f32; 256];
            let mut d_r4 = [0.0f32; 1024];
            r4[0].dequantize_block(&mut d_r4).map_err(|e| e.to_string())?;
            for row in 0..4 {
                q4[row].dequantize_block(&mut d_q4).map_err(|e| e.to_string())?;
                for c in 0..256 {
                    if (d_q4[c] - d_r4[row * 256 + c]).abs() > 1e-6 {
                        return Err(format!("Q4K_R4 mismatch at ({row}, {c})"));
                    }
                }
            }
            Ok(())
        })?;
    }

    if matches_filter("quant.iq4ks_r4_roundtrip") {
        tracker.run_cell("quant.iq4ks_r4_roundtrip", || {
            let mut src = vec![0.0f32; 4 * 256];
            for (i, slot) in src.iter_mut().enumerate() {
                *slot = ((i % 73) as f32 - 36.0) * 0.04;
            }
            let iq = quantize_row_iq4ks(&src).map_err(|e| e.to_string())?;
            let r4 = repack_iq4ks_to_r4(&iq, 4, 256).map_err(|e| e.to_string())?;
            let mut d_iq = [0.0f32; 256];
            let mut d_r4 = [0.0f32; 1024];
            r4[0].dequantize_block(&mut d_r4).map_err(|e| e.to_string())?;
            for row in 0..4 {
                iq[row].dequantize_block(&mut d_iq).map_err(|e| e.to_string())?;
                for c in 0..256 {
                    if (d_iq[c] - d_r4[row * 256 + c]).abs() > 1e-6 {
                        return Err(format!("IQ4_KS_R4 mismatch at ({row}, {c})"));
                    }
                }
            }
            Ok(())
        })?;
    }

    if matches_filter("quant.nvfp4_matmul") {
        tracker.run_cell("quant.nvfp4_matmul", || {
            let w: Vec<f32> = (0..128).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
            let x: Vec<f32> = (0..128).map(|i| ((i % 11) as f32 - 5.0) * 0.25).collect();
            let nv = quantize_row_nvfp4_gguf(&w).map_err(|e| e.to_string())?;
            let _rm = repack_nvfp4_gguf_to_row_major(&nv).map_err(|e| e.to_string())?;
            let mut scratch = MatmulScratch::default();
            let mm = default_matmul();
            let fast_dot = mm.dot_nvfp4_f32(&nv, &x, &mut scratch).map_err(|e| e.to_string())?;
            let ref_dot = ScalarMatmul
                .dot_nvfp4_f32(&nv, &x, &mut scratch)
                .map_err(|e| e.to_string())?;
            if (fast_dot - ref_dot).abs() > 1e-3 {
                return Err(format!("nvfp4 dot mismatch: {fast_dot} vs {ref_dot}"));
            }
            Ok(())
        })?;
    }

    if matches_filter("quant.matmul_q4k_q8k") {
        tracker.run_cell("quant.matmul_q4k_q8k", || {
            let w: Vec<f32> = (0..512).map(|i| ((i % 31) as f32 - 15.0) * 0.05).collect();
            let x: Vec<f32> = (0..512).map(|i| ((i % 23) as f32 - 11.0) * 0.07).collect();
            let q4 = quantize_row_q4k(&w).map_err(|e| e.to_string())?;
            let mut scratch = MatmulScratch::default();
            quantize_row_q8k_into(&x, &mut scratch.q8k_buf).map_err(|e| e.to_string())?;
            let mut dummy = MatmulScratch::default();
            let mm = default_matmul();
            let got = mm
                .dot_q4k_q8k(&q4, &scratch.q8k_buf, &mut dummy)
                .map_err(|e| e.to_string())?;
            let expected = ScalarMatmul
                .dot_q4k_q8k(&q4, &scratch.q8k_buf, &mut dummy)
                .map_err(|e| e.to_string())?;
            if (got - expected).abs() > 1e-2 {
                return Err(format!("q4k_q8k dot mismatch: {got} vs {expected}"));
            }
            Ok(())
        })?;
    }

    if matches_filter("kv.isoprot_4b") {
        tracker.run_cell("kv.isoprot_4b", || {
            let codec = IsoQuantKvCodec::new(4, 4, false, 0xA74A).map_err(|e| e.to_string())?;
            let k: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.1).sin()).collect();
            let v: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.1).cos()).collect();
            let q: Vec<f32> = (0..64).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
            let bytes = codec.encoded_bytes(64).map_err(|e| e.to_string())?;
            let mut buf = vec![0u8; bytes];
            codec.encode_kv_head(&k, &v, &mut buf).map_err(|e| e.to_string())?;
            let mut ko = vec![0.0f32; 64];
            let mut vo = vec![0.0f32; 64];
            codec.decode_kv_head(&buf, &mut ko, &mut vo).map_err(|e| e.to_string())?;
            let exact: f32 = q.iter().zip(&k).map(|(a, b)| a * b).sum();
            let est = codec.estimate_qk_dot(&q, &buf).map_err(|e| e.to_string())?;
            if (exact - est).abs() > 0.75 {
                return Err(format!("IsoQuant QK estimate error too large: {est} vs {exact}"));
            }
            Ok(())
        })?;
    }

    if matches_filter("sched.radix_prefix") {
        tracker.run_cell("sched.radix_prefix", || {
            let mut pool = PhysicalPagePool::new(16);
            let mut radix = RadixState::new(16, false).map_err(|e| e.to_string())?;
            let toks: Vec<u32> = (0..(KV_PAGE_TOKENS * 2)).collect();
            let ins = radix
                .insert_text_tokens(&mut pool, &toks, RetainedPayload::KvPagesOnly, false)
                .map_err(|e| e.to_string())?;
            if ins.inserted_tokens != toks.len() {
                return Err(format!("unexpected inserted_tokens {}", ins.inserted_tokens));
            }
            let m = radix.match_text_tokens(&toks);
            if m.matched_tokens != toks.len() {
                return Err(format!("radix matched {} != {}", m.matched_tokens, toks.len()));
            }
            Ok(())
        })?;
    }

    if matches_filter("verify.json_automaton") {
        tracker.run_cell("verify.json_automaton", || {
            let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
            vocab.push(b"</s>".to_vec());
            let eos = (vocab.len() - 1) as u32;
            let trie = Arc::new(TokTrie::from_bytes(vocab, &[eos]).map_err(|e| e.to_string())?);
            let schema = r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}"#;
            let mut auto = JsonSchemaAutomaton::new(schema, trie).map_err(|e| e.to_string())?;
            let mut mask = TokenBitmask::new(257);
            for &b in br#"{"ok":true}"# {
                let res = auto.compute_mask_into(&mut mask).map_err(|e| e.to_string())?;
                if matches!(res, MaskResult::Terminated) {
                    return Err("automaton terminated early".into());
                }
                if !auto.try_accept_token(b as u32).map_err(|e| e.to_string())? {
                    return Err(format!("automaton rejected byte {}", b as char));
                }
            }
            if !auto.is_accepting() {
                return Err("automaton not accepting after complete JSON".into());
            }
            Ok(())
        })?;
    }

    let hw = probe_hardware(true);
    for (cell_name, arch) in [
        ("runtime.synthetic_dense", ArchitectureKind::DenseTransformer),
        ("runtime.synthetic_moe", ArchitectureKind::MixtureOfExperts),
        ("runtime.synthetic_hybrid_gdn", ArchitectureKind::HybridAttentionGdn),
    ] {
        if matches_filter(cell_name) {
            tracker.run_cell(cell_name, || {
                let mut m = LoadedModel::synthetic_tiny(arch, &hw).map_err(|e| e.to_string())?;
                let pre = m.prefill(0, &[1, 2, 3]).map_err(|e| e.to_string())?;
                let _dec = m
                    .decode_step(0, pre.next_token)
                    .map_err(|e| e.to_string())?;
                m.reset_sequence(0).map_err(|e| e.to_string())?;
                Ok(())
            })?;
        }
    }

    if has_cuda_driver {
        run_ptx_checks(&mut tracker, &matches_filter)?;
    }
    run_metal_checks(&mut tracker, &matches_filter, has_metal_driver)?;

    let report = tracker.finish()?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    let ok = if only.is_some() && !require_manifest {
        report.failed == 0 && report.passed > 0
    } else {
        report.all_passed()
    };
    if !ok {
        bail!(
            "kernel-check failed: passed={}, failed={}, missing={:?}",
            report.passed,
            report.failed,
            report.missing_required
        );
    }
    Ok(())
}

pub fn tune_cmd(model_or_dir: &str, vram_gb: Option<u64>) -> Result<()> {
    let hw = probe_hardware(false);
    let path = Path::new(model_or_dir);
    let cfg = if model_or_dir.starts_with("synthetic") {
        match model_or_dir {
            "synthetic:moe" => ModelConfig::tiny_moe(),
            "synthetic:hybrid" | "synthetic:gdn" => ModelConfig::tiny_hybrid_gdn(),
            _ => ModelConfig::tiny_dense(),
        }
    } else if path.is_dir() {
        load_config_from_dir(path)?
    } else if path.is_file() {
        let gguf = GgufArchive::open(path)?;
        ModelConfig::from_gguf_kv(gguf.kv_metadata())?
    } else {
        bail!("tune target not found: {model_or_dir}");
    };

    let vram_override = vram_gb.map(|g| g * 1024 * 1024 * 1024);
    let plan = plan_vram(&cfg, &hw, vram_override)?;
    let budget_bytes = plan.estimated_weight_bytes
        + plan.allocator_slack_bytes
        + plan.kv_pool_bytes
        + plan.gdn_state_bytes_per_slot;

    let toml_cfg = AthanorConfig {
        model: Some(model_or_dir.to_string()),
        host: Some("127.0.0.1".into()),
        port: Some(8080),
        idle_unload_sec: Some(if plan.fits_in_vram { 300 } else { 60 }),
        max_concurrent_slots: Some(plan.max_concurrent_slots),
        max_kv_tokens: Some(plan.max_kv_tokens),
        vram_budget_gb: vram_gb,
        ws_idle_timeout_sec: Some(300),
        synthetic: None,
        ..AthanorConfig::default()
    };
    let rendered = render_toml_with_auto_budget(&toml_cfg, budget_bytes)?;

    println!("{}", serde_json::to_string_pretty(&plan)?);
    println!("\n# Suggested athanor.toml\n{rendered}");
    Ok(())
}

pub fn doctor_cmd() -> Result<()> {
    let hw = probe_hardware(false);
    let avx2 = Avx2Matmul::new();
    let mm = default_matmul();

    let mut cuda_devices = Vec::new();
    let count = cuda_device_count();
    for idx in 0..count {
        if let Some(dev) = probe_cuda_device(idx) {
            cuda_devices.push(json!({
                "index": idx,
                "name": dev.name,
                "compute_capability": format!("{}.{}", dev.cc_major, dev.cc_minor),
                "ptx_target": PtxTarget::from_device(&dev).target_str(),
                "sm_count": dev.sm_count,
                "total_vram_gib": (dev.total_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                "free_vram_gib": (dev.free_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                "mem_bus_width_bits": dev.mem_bus_width_bits,
                "mem_clock_khz": dev.mem_clock_khz,
                "theoretical_bw_gb_s": dev.theoretical_bw_gb_s(),
                "driver_mode": "pure-rust-libcuda",
            }));
        }
    }

    let mut metal_devices = Vec::new();
    let metal_count = metal_device_count();
    for idx in 0..metal_count {
        if let Some(dev) = probe_metal_device(idx) {
            metal_devices.push(json!({
                "index": dev.ordinal,
                "registry_id": dev.registry_id,
                "name": dev.name,
                "has_unified_memory": dev.has_unified_memory,
                "recommended_max_working_set_gib": (dev.recommended_max_working_set_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                "max_buffer_length_gib": (dev.max_buffer_length as f64) / (1024.0 * 1024.0 * 1024.0),
                "max_threadgroup_memory_bytes": dev.max_threadgroup_memory_bytes,
                "driver_mode": "pure-rust-libobjc",
            }));
        }
    }

    let report = json!({
        "cpu_brand": hw.cpu_brand,
        "cpu_cores": hw.cpu_cores,
        "avx2": hw.avx2,
        "avx512f": hw.avx512f,
        "fma": hw.fma,
        "avx2_fma_active": avx2.is_active(),
        "matmul_backend": mm.name(),
        "total_ram_gib": (hw.total_ram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        "available_ram_gib": (hw.available_ram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        "cards": hw.cards,
        "cuda_devices": cuda_devices,
        "metal_devices": metal_devices,
        "ptx_runtime": {
            "mode": "pure-rust-ptx",
            "targets": ["sm_80", "sm_89", "sm_90a", "sm_120a"],
            "nvcc_required": false,
        },
        "msl_runtime": {
            "mode": "pure-rust-msl",
            "modules": ["msl_linear", "msl_transformer", "msl_moe_lmhead", "msl_qwen4"],
            "xcode_required": false,
        },
        "vram_ready": !hw.cards.is_empty() || !cuda_devices.is_empty() || !metal_devices.is_empty(),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::resolve_chat_thinking_budget;

    #[test]
    fn resolve_chat_thinking_budget_reserves_answer_headroom() {
        assert_eq!(resolve_chat_thinking_budget(None, false, 2048), Some(0));
        assert_eq!(resolve_chat_thinking_budget(Some(900), false, 2048), Some(0));
        assert_eq!(resolve_chat_thinking_budget(Some(600), true, 2048), Some(600));
        assert_eq!(resolve_chat_thinking_budget(None, true, 2048), Some(1536));
        assert_eq!(resolve_chat_thinking_budget(None, true, 512), Some(256));
        assert_eq!(resolve_chat_thinking_budget(None, true, 128), Some(64));
    }
}
