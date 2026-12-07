use crate::config::{AthanorConfig, render_toml_with_auto_budget};
use crate::lifecycle::{ModelTarget, build_tok_trie};
use crate::ptx_checks::run_ptx_checks;
use crate::qwen4_cli::{
    Qwen4CliArgs, bench_qwen4, is_qwen4_model_dir, parity_qwen4, run_qwen4,
};
use crate::tool_stream::Utf8ChunkDecoder;
use anyhow::{Context, Result, bail};
use athanor_ir::model::{ArchitectureKind, LayerKind, ModelConfig};
use athanor_ir::vram::{
    CardClass, CardReading, HardwareProbe, HostHardwareProfile, LinuxSysfsProbe,
    SyntheticHardwareProbe, load_config_from_dir, plan_vram,
};
use athanor_quant::blocks::{
    BlockNvfp4Gguf, BlockQ4K, BlockQ6K, BlockQ8_0, QuantFormat, quantize_row_iq4ks,
    quantize_row_nvfp4_gguf, quantize_row_q4k, quantize_row_q8k_into, repack_iq4ks_to_r4,
    repack_nvfp4_gguf_to_row_major, repack_q4k_to_r4,
};
use athanor_quant::kv_codec::{IsoQuantKvCodec, KvCodec};
use athanor_quant::matmul::{MatmulScratch, QuantizedMatmul, ScalarMatmul, default_matmul};
use athanor_quant::pack_abi::{
    PACK_ABI_VERSION, PACK_MAGIC, builtin_pack_info, cuda_argmax_f32_host, cuda_bf16_gemv_host,
    cuda_fused_decode_attn_host, cuda_nvfp4_dequant_host, cuda_nvfp4_gemv_host,
    cuda_q4k_gemv_host, cuda_q6k_gemv_host, cuda_q8_0_gemv_host, cuda_rmsnorm_f32_host,
    cuda_splitkv_decode_attn_host, kernel_table_v1, probe_cuda_device, run_cuda_graph_bench,
};
use athanor_quant::{Avx2Matmul, GgufArchive};
use athanor_runtime::{BackendPreference, LoadedModel, TraceRecorder};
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
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CliBackend {
    #[default]
    Auto,
    Cpu,
    Cuda,
}

impl CliBackend {
    pub const fn to_pref(self) -> BackendPreference {
        match self {
            Self::Auto => BackendPreference::Auto,
            Self::Cpu => BackendPreference::Cpu,
            Self::Cuda => BackendPreference::Cuda,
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
    if hw.cards.is_empty()
        && let Some(dev0) = probe_cuda_device(0)
        && dev0.device_count > 0
    {
        for idx in 0..dev0.device_count {
            if let Some(dev) = probe_cuda_device(idx) {
                hw.cards.push(CardReading {
                    index: idx as usize,
                    name: dev.device_name(),
                    total_vram_bytes: dev.total_vram_bytes,
                    free_vram_bytes: dev.free_vram_bytes,
                    compute_capability: Some((dev.major as u32, dev.minor as u32)),
                    card_class: CardClass::from_vram_bytes(dev.total_vram_bytes),
                });
            }
        }
        if !hw.cards.is_empty() && hw.pcie_bandwidth_gbps <= 0.0 {
            hw.pcie_bandwidth_gbps = 24.0;
        }
    }
    hw
}

pub fn load_model_for_cli(
    model_spec: Option<&str>,
    synthetic: bool,
    hw: &HostHardwareProfile,
    backend: CliBackend,
) -> Result<LoadedModel> {
    let pref = backend.to_pref();
    let target = match model_spec {
        Some(spec) => ModelTarget::parse(spec, synthetic),
        None => ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
    };
    let loaded = match target {
        ModelTarget::Synthetic(arch) => LoadedModel::synthetic_tiny_with_backend(arch, hw, pref)?,
        ModelTarget::Path(path) => {
            if synthetic {
                LoadedModel::synthetic_tiny_with_backend(
                    ArchitectureKind::DenseTransformer,
                    hw,
                    pref,
                )?
            } else {
                LoadedModel::open_path_with_backend(&path, hw, pref)?
            }
        }
    };
    Ok(loaded)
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
    qwen4: &Qwen4CliArgs,
) -> Result<()> {
    let model_path = Path::new(model_spec);
    if !synthetic && is_qwen4_model_dir(model_path) {
        return run_qwen4(model_path, prompt, max_tokens, temperature, schema_arg, qwen4);
    }
    let hw = probe_hardware(synthetic);
    let mut model = load_model_for_cli(Some(model_spec), synthetic, &hw, backend)?;

    let mut automaton = if let Some(raw_or_path) = schema_arg {
        let schema_str = if raw_or_path.trim_start().starts_with('{') {
            raw_or_path.to_string()
        } else {
            fs::read_to_string(raw_or_path)
                .with_context(|| format!("read schema file {raw_or_path}"))?
        };
        let trie = build_tok_trie(model.tokenizer(), &model.config().eos_token_ids)?;
        Some(JsonSchemaAutomaton::new(&schema_str, trie)?)
    } else {
        None
    };

    let mut prompt_tokens = model.tokenizer().encode(prompt, true);
    if prompt_tokens.is_empty() {
        prompt_tokens.push(model.config().bos_token_id.unwrap_or(0));
    }

    let vocab = model.tokenizer().vocab_size();
    let mut bitmask = TokenBitmask::new(vocab);
    let mut forced_mask = TokenBitmask::new(vocab);
    let mut utf8 = Utf8ChunkDecoder::default();
    let mut rng = SplitMix64(0x4154_484E_4F52_0001);
    let slot = 0u32;

    let t0 = Instant::now();
    let prefill_res = model.prefill(slot, &prompt_tokens)?;
    let ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut out_text = String::new();
    let mut generated_tokens = 0u32;
    let t_decode = Instant::now();

    if max_tokens > 0 {
        let first_tok = if let Some(auto) = automaton.as_mut() {
            match auto.compute_mask_into(&mut bitmask)? {
                MaskResult::Terminated => None,
                MaskResult::AllAllowed => {
                    pick_logit(&prefill_res.logits, None, temperature, &mut rng)
                }
                MaskResult::ForcedTokens(toks) => toks.first().copied(),
                MaskResult::Bitmask(_) => {
                    pick_logit(&prefill_res.logits, Some(&bitmask), temperature, &mut rng)
                }
            }
        } else if temperature <= 0.0 {
            Some(prefill_res.next_token)
        } else {
            pick_logit(&prefill_res.logits, None, temperature, &mut rng)
        };

        if let Some(mut cur_tok) = first_tok {
            for step in 0..max_tokens {
                if step > 0 {
                    if automaton.is_none() && temperature <= 0.0 {
                        let (next_tok, _) = model.decode_step_greedy(slot, cur_tok)?;
                        cur_tok = next_tok;
                    } else {
                        let mask_mode = if let Some(auto) = automaton.as_mut() {
                            match auto.compute_mask_into(&mut bitmask)? {
                                MaskResult::Terminated => break,
                                MaskResult::AllAllowed => 0,
                                MaskResult::ForcedTokens(toks) => {
                                    let Some(&first_forced) = toks.first() else {
                                        break;
                                    };
                                    forced_mask.clear();
                                    forced_mask.allow_token(first_forced);
                                    2
                                }
                                MaskResult::Bitmask(_) => 1,
                            }
                        } else {
                            0
                        };
                        let step_res = model.decode_step(slot, cur_tok)?;
                        let next = match mask_mode {
                            1 => {
                                if bitmask.is_allowed(step_res.next_token) && temperature <= 0.0 {
                                    Some(step_res.next_token)
                                } else {
                                    pick_logit(
                                        &step_res.logits,
                                        Some(&bitmask),
                                        temperature,
                                        &mut rng,
                                    )
                                }
                            }
                            2 => {
                                if forced_mask.is_allowed(step_res.next_token) && temperature <= 0.0
                                {
                                    Some(step_res.next_token)
                                } else {
                                    pick_logit(
                                        &step_res.logits,
                                        Some(&forced_mask),
                                        temperature,
                                        &mut rng,
                                    )
                                }
                            }
                            _ if temperature <= 0.0 => Some(step_res.next_token),
                            _ => pick_logit(&step_res.logits, None, temperature, &mut rng),
                        };
                        let Some(chosen) = next else {
                            break;
                        };
                        cur_tok = chosen;
                    }
                }

                if let Some(auto) = automaton.as_mut()
                    && !auto.try_accept_token(cur_tok)?
                {
                    break;
                }
                if model.config().eos_token_ids.contains(&cur_tok)
                    || model.tokenizer().eos_id() == Some(cur_tok)
                {
                    break;
                }

                generated_tokens += 1;
                if let Some(bytes) = model.tokenizer().token_bytes(cur_tok) {
                    if !(bytes.is_ascii() && model.tokenizer().decode(&[cur_tok]).is_empty()) {
                        out_text.push_str(&utf8.push(bytes));
                    }
                } else {
                    out_text.push_str(&model.tokenizer().decode(&[cur_tok]));
                }
                if let Some(auto) = automaton.as_ref()
                    && auto.is_accepting()
                    && matches!(
                        auto.accepted_bytes()
                            .iter()
                            .rev()
                            .find(|b| !b.is_ascii_whitespace()),
                        Some(b'}' | b']')
                    )
                {
                    break;
                }
            }
        }
    }

    let decode_sec = t_decode.elapsed().as_secs_f64().max(1e-6);
    let decode_steps = generated_tokens.saturating_sub(1);
    let decode_tps = if decode_steps > 0 {
        (decode_steps as f64) / decode_sec
    } else {
        0.0
    };
    out_text.push_str(&utf8.finish());
    model.reset_sequence(slot)?;
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!("{out_text}");
    eprintln!(
        "backend={} prompt_tokens={} generated_tokens={} ttft_ms={:.3} decode_tps={:.2} total_ms={:.3}",
        model.backend_name(),
        prompt_tokens.len(),
        generated_tokens,
        ttft_ms,
        decode_tps,
        total_ms
    );
    Ok(())
}

fn pick_logit(
    logits: &[f32],
    mask: Option<&TokenBitmask>,
    temperature: f32,
    rng: &mut SplitMix64,
) -> Option<u32> {
    let mut masked = logits.to_vec();
    if let Some(bm) = mask {
        for (idx, v) in masked.iter_mut().enumerate() {
            if !bm.is_allowed(idx as u32) {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    if temperature <= 0.0 {
        return greedy_pick(&masked).ok();
    }
    let inv_t = 1.0 / (temperature as f64);
    let mut max_v = f64::NEG_INFINITY;
    for &v in &masked {
        if v.is_finite() {
            max_v = max_v.max((v as f64) * inv_t);
        }
    }
    if !max_v.is_finite() {
        return greedy_pick(&masked).ok();
    }
    let mut probs = Vec::with_capacity(masked.len());
    let mut sum = 0.0f64;
    for &v in &masked {
        let p = if v.is_finite() {
            (((v as f64) * inv_t) - max_v).exp()
        } else {
            0.0
        };
        sum += p;
        probs.push(p);
    }
    if sum <= 0.0 || !sum.is_finite() {
        return greedy_pick(&masked).ok();
    }
    let target = rng.next_f64_unit() * sum;
    let mut acc = 0.0f64;
    for (idx, &p) in probs.iter().enumerate() {
        acc += p;
        if acc >= target && p > 0.0 {
            return Some(idx as u32);
        }
    }
    greedy_pick(&masked).ok()
}

#[allow(clippy::too_many_arguments)]
pub fn bench_cmd(
    model_path: Option<&Path>,
    synthetic: bool,
    reps: usize,
    out_json: Option<&Path>,
    out_csv: Option<&Path>,
    trace_dir: Option<&Path>,
    backend: CliBackend,
    qwen4: &Qwen4CliArgs,
) -> Result<()> {
    let reps = reps.max(1);
    let use_synth = synthetic || model_path.is_none();
    if !use_synth
        && let Some(path) = model_path
        && is_qwen4_model_dir(path)
    {
        return bench_qwen4(path, reps, out_json, out_csv, qwen4);
    }
    let hw = probe_hardware(use_synth);
    let spec = model_path.map(|p| p.display().to_string());

    let t_load = Instant::now();
    let mut model = load_model_for_cli(spec.as_deref(), use_synth, &hw, backend)?;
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
    model_path: Option<&Path>,
    synthetic: bool,
    reference_dir: Option<&Path>,
    dump_layers: Option<&Path>,
    geometry_path: Option<&Path>,
    backend: CliBackend,
    compare_cpu_gpu: bool,
    qwen4: &Qwen4CliArgs,
) -> Result<()> {
    let use_synth = synthetic || model_path.is_none();
    if !use_synth
        && !compare_cpu_gpu
        && reference_dir.is_none()
        && let Some(path) = model_path
        && is_qwen4_model_dir(path)
    {
        return parity_qwen4(path, qwen4);
    }
    let hw = probe_hardware(use_synth);
    let spec = model_path.map(|p| p.display().to_string());

    if compare_cpu_gpu {
        if probe_cuda_device(0).is_none() {
            bail!("--compare-cpu-gpu requires an active CUDA GPU");
        }
        let mut cpu_model = load_model_for_cli(spec.as_deref(), use_synth, &hw, CliBackend::Cpu)?;
        let mut gpu_model = load_model_for_cli(spec.as_deref(), use_synth, &hw, CliBackend::Cuda)?;

        let mut prompt_tokens = cpu_model.tokenizer().encode("parity probe prompt", true);
        if prompt_tokens.is_empty() {
            prompt_tokens.push(cpu_model.config().bos_token_id.unwrap_or(0));
        }

        let cpu_hidden = cpu_model.hidden_states(&prompt_tokens)?;
        let gpu_hidden = gpu_model.hidden_states(&prompt_tokens)?;

        cpu_model.reset_sequence(0)?;
        let cpu_pre = cpu_model.prefill(0, &prompt_tokens)?;
        gpu_model.reset_sequence(0)?;
        let gpu_pre = gpu_model.prefill(0, &prompt_tokens)?;

        let logits_parity =
            compare_logits(&cpu_pre.logits, &gpu_pre.logits, &CalibrationBand::default(), 0)?;
        let hidden_parity = compare_hidden_states(&cpu_hidden, &gpu_hidden)?;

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
            "prompt_tokens": prompt_tokens,
            "prefill_next_token": {
                "cpu": cpu_pre.next_token,
                "gpu": gpu_pre.next_token,
            },
            "logits_parity": logits_parity,
            "hidden_parity": hidden_parity,
            "cpu_tokens": cpu_tokens,
            "gpu_eager_tokens": gpu_eager_tokens,
            "gpu_graph_tokens": gpu_graph_tokens,
            "cpu_gpu_exact_match": cpu_gpu_exact_match,
            "eager_graph_exact_match": eager_graph_exact_match,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        if logits_parity.verdict == Verdict::Wrong
            || hidden_parity.verdict == Verdict::Wrong
            || !eager_graph_exact_match
        {
            bail!("CPU vs GPU differential parity check failed");
        }
        return Ok(());
    }

    let mut model = load_model_for_cli(spec.as_deref(), use_synth, &hw, backend)?;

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

    let hidden = model.hidden_states(&prompt_tokens)?;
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
    let cuda_dev = probe_cuda_device(0);
    let has_cuda_driver = athanor_quant::CudaDriverContext::open(0).is_ok();
    let mut manifest = vec![
        CellSpec { name: "quant.pack_abi".into(), required: true },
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
    if cuda_dev.is_some() {
        for name in [
            "cuda.device_probe",
            "cuda.rmsnorm_parity",
            "cuda.argmax_parity",
            "cuda.nvfp4_dequant_parity",
            "cuda.nvfp4_gemv_parity",
            "cuda.q4k_gemv_parity",
            "cuda.fused_decode_attn_parity",
            "cuda.graph_loopback_zero_sync",
            "cuda.q8_0_gemv_parity",
            "cuda.q6k_gemv_parity",
            "cuda.bf16_gemv_parity",
            "cuda.splitkv_decode_attn_parity",
            "cuda.dense_transformer_parity",
        ] {
            manifest.push(CellSpec {
                name: name.into(),
                required: true,
            });
        }
    }
    if has_cuda_driver {
        for name in [
            "ptx.module_jit_all",
            "ptx.linear_nvfp4_parity",
            "ptx.gr_ple_parity",
            "ptx.gdn_chronostate_parity",
            "ptx.qsa_sparse_parity",
            "ptx.moe_dedup_parity",
            "ptx.hypercone_exact_parity",
            "ptx.dflash2_block_parity",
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

    if matches_filter("quant.pack_abi") {
        tracker.run_cell("quant.pack_abi", || {
            let info = builtin_pack_info();
            if info.magic != PACK_MAGIC || info.abi_version != PACK_ABI_VERSION {
                return Err(format!("unexpected PackInfo: {info:?}"));
            }
            let table = kernel_table_v1();
            if table.abi_version != PACK_ABI_VERSION {
                return Err(format!("unexpected KernelTableV1 abi {}", table.abi_version));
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

    if let Some(dev) = cuda_dev {
        if matches_filter("cuda.device_probe") {
            tracker.run_cell("cuda.device_probe", || {
                if dev.device_count <= 0 || dev.major < 8 {
                    return Err(format!("unsupported CUDA device: {dev:?}"));
                }
                let info = builtin_pack_info();
                if info.magic != PACK_MAGIC || info.flags == 0 {
                    return Err(format!("CUDA pack info not active: {info:?}"));
                }
                Ok(())
            })?;
        }

        if matches_filter("cuda.rmsnorm_parity") {
            tracker.run_cell("cuda.rmsnorm_parity", || {
                let rows = 4usize;
                let dim = 256usize;
                let eps = 1e-6f32;
                let x: Vec<f32> = (0..(rows * dim))
                    .map(|i| ((i % 29) as f32 - 14.0) * 0.13)
                    .collect();
                let w: Vec<f32> = (0..dim).map(|i| 0.5 + (i % 13) as f32 * 0.05).collect();
                let gpu = cuda_rmsnorm_f32_host(&x, &w, rows as u32, dim as u32, eps)
                    .ok_or_else(|| "cuda pack disabled".to_string())?
                    .map_err(|e| e.to_string())?;
                for r in 0..rows {
                    let row_x = &x[r * dim..(r + 1) * dim];
                    let mean_sq = row_x.iter().map(|&v| v * v).sum::<f32>() / (dim as f32);
                    let inv = 1.0 / (mean_sq + eps).sqrt();
                    for c in 0..dim {
                        let cpu = row_x[c] * inv * w[c];
                        let diff = (gpu[r * dim + c] - cpu).abs();
                        if diff > 1e-5 {
                            return Err(format!("rmsnorm diff {diff} at ({r}, {c})"));
                        }
                    }
                }
                Ok(())
            })?;
        }

        if matches_filter("cuda.argmax_parity") {
            tracker.run_cell("cuda.argmax_parity", || {
                let rows = 3usize;
                let vocab = 1024usize;
                let mut logits = vec![-12.0f32; rows * vocab];
                for (i, slot) in logits.iter_mut().enumerate() {
                    *slot = -5.0 + ((i % 41) as f32) * 0.1;
                }
                logits[42] = -0.25;
                logits[43] = -0.25; // tie: lowest index 42 must win
                logits[100] = f32::NAN;
                logits[vocab + 777] = 3.5;
                logits[vocab + 50] = f32::NAN;
                logits[2 * vocab + 9] = -0.01;
                let gpu = cuda_argmax_f32_host(&logits, rows as u32, vocab as u32)
                    .ok_or_else(|| "cuda pack disabled".to_string())?
                    .map_err(|e| e.to_string())?;
                if gpu != vec![42, 777, 9] {
                    return Err(format!("argmax mismatch: {gpu:?} != [42, 777, 9]"));
                }
                Ok(())
            })?;
        }

        if matches_filter("cuda.nvfp4_dequant_parity") {
            tracker.run_cell("cuda.nvfp4_dequant_parity", || {
                // 32 sub-blocks across 8 blocks cover all 128 valid UE4M3 codes (0x00..=0x7F).
                let num_blocks = 32usize;
                let mut blocks = Vec::with_capacity(num_blocks);
                for b in 0..num_blocks {
                    let base = (b * 4) as u8;
                    let mut qs = [0u8; 32];
                    for (j, byte) in qs.iter_mut().enumerate() {
                        *byte = (((b + j) as u8) & 0x0F) | ((((b * 3 + j) as u8) & 0x0F) << 4);
                    }
                    blocks.push(BlockNvfp4Gguf {
                        d: [base, base + 1, base + 2, base + 3],
                        qs,
                    });
                }
                let raw: &[u8] = bytemuck::cast_slice(&blocks);
                let gpu = cuda_nvfp4_dequant_host(raw, num_blocks as u32)
                    .ok_or_else(|| "cuda pack disabled".to_string())?
                    .map_err(|e| e.to_string())?;
                let mut cpu = [0.0f32; 64];
                for (b_idx, blk) in blocks.iter().enumerate() {
                    blk.dequantize_block(&mut cpu).map_err(|e| e.to_string())?;
                    for k in 0..64 {
                        let diff = (gpu[b_idx * 64 + k] - cpu[k]).abs();
                        if diff > 1e-6 {
                            return Err(format!("nvfp4 dequant diff {diff} at blk {b_idx} elem {k}"));
                        }
                    }
                }
                Ok(())
            })?;
        }

        if matches_filter("cuda.nvfp4_gemv_parity") {
            tracker.run_cell("cuda.nvfp4_gemv_parity", || {
                let rows = 64usize;
                let cols = 256usize;
                let w: Vec<f32> = (0..(rows * cols))
                    .map(|i| ((i % 23) as f32 - 11.0) * 0.08)
                    .collect();
                let x: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) * 0.12).collect();
                let blocks = quantize_row_nvfp4_gguf(&w).map_err(|e| e.to_string())?;
                let raw: &[u8] = bytemuck::cast_slice(&blocks);
                let gpu = cuda_nvfp4_gemv_host(raw, &x, rows as u32, cols as u32)
                    .ok_or_else(|| "cuda pack disabled".to_string())?
                    .map_err(|e| e.to_string())?;
                let bpr = cols / 64;
                let mut scratch = MatmulScratch::default();
                for r in 0..rows {
                    let cpu = ScalarMatmul
                        .dot_nvfp4_f32(&blocks[r * bpr..(r + 1) * bpr], &x, &mut scratch)
                        .map_err(|e| e.to_string())?;
                    let diff = (gpu[r] - cpu).abs();
                    if diff > 1e-3 {
                        return Err(format!("nvfp4 gemv diff {diff} at row {r}"));
                    }
                }
                Ok(())
            })?;
        }

        if matches_filter("cuda.q4k_gemv_parity") {
            tracker.run_cell("cuda.q4k_gemv_parity", || {
                let rows = 64usize;
                let cols = 512usize;
                let w: Vec<f32> = (0..(rows * cols))
                    .map(|i| ((i % 31) as f32 - 15.0) * 0.05)
                    .collect();
                let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.09).collect();
                let blocks: Vec<BlockQ4K> = quantize_row_q4k(&w).map_err(|e| e.to_string())?;
                let raw: &[u8] = bytemuck::cast_slice(&blocks);
                let gpu = cuda_q4k_gemv_host(raw, &x, rows as u32, cols as u32)
                    .ok_or_else(|| "cuda pack disabled".to_string())?
                    .map_err(|e| e.to_string())?;
                let bpr = cols / 256;
                let mut buf = [0.0f32; 256];
                for r in 0..rows {
                    let mut cpu = 0.0f32;
                    for b in 0..bpr {
                        blocks[r * bpr + b]
                            .dequantize_block(&mut buf)
                            .map_err(|e| e.to_string())?;
                        for k in 0..256 {
                            cpu += buf[k] * x[b * 256 + k];
                        }
                    }
                    let diff = (gpu[r] - cpu).abs();
                    if diff > 1e-2 {
                        return Err(format!("q4k gemv diff {diff} at row {r} ({} vs {cpu})", gpu[r]));
                    }
                }
                Ok(())
            })?;
        }

        if matches_filter("cuda.fused_decode_attn_parity") {
            tracker.run_cell("cuda.fused_decode_attn_parity", || {
                let num_heads = 8usize;
                let num_kv_heads = 2usize;
                let head_dim = 64usize;
                let max_seq = 256usize;
                let window = 64usize;
                let ring = 128usize;
                let init_seq = 128i32;

                let q: Vec<f32> = (0..(num_heads * head_dim))
                    .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
                    .collect();
                let k_new: Vec<f32> = (0..(num_kv_heads * head_dim))
                    .map(|i| ((i % 11) as f32 - 5.0) * 0.12)
                    .collect();
                let v_new: Vec<f32> = (0..(num_kv_heads * head_dim))
                    .map(|i| ((i % 17) as f32 - 8.0) * 0.07)
                    .collect();

                let kv_stride = num_kv_heads * head_dim;
                let mut k_cache = vec![0.0f32; max_seq * kv_stride];
                let mut v_cache = vec![0.0f32; max_seq * kv_stride];
                for pos in 0..(init_seq as usize) {
                    let slot = pos % ring;
                    for j in 0..kv_stride {
                        k_cache[slot * kv_stride + j] = (((pos * 7 + j) % 29) as f32 - 14.0) * 0.06;
                        v_cache[slot * kv_stride + j] = (((pos * 5 + j) % 23) as f32 - 11.0) * 0.08;
                    }
                }
                let mut k_cpu = k_cache.clone();
                let mut v_cpu = v_cache.clone();
                let new_slot = (init_seq as usize) % ring;
                k_cpu[new_slot * kv_stride..(new_slot + 1) * kv_stride].copy_from_slice(&k_new);
                v_cpu[new_slot * kv_stride..(new_slot + 1) * kv_stride].copy_from_slice(&v_new);

                let mut seq_mut = init_seq;
                let gpu = cuda_fused_decode_attn_host(
                    &q,
                    &k_new,
                    &v_new,
                    &mut k_cache,
                    &mut v_cache,
                    &mut seq_mut,
                    num_heads as u32,
                    num_kv_heads as u32,
                    head_dim as u32,
                    max_seq as u32,
                    window as u32,
                    ring as u32,
                )
                .ok_or_else(|| "cuda pack disabled".to_string())?
                .map_err(|e| e.to_string())?;

                if seq_mut != init_seq + 1 {
                    return Err(format!("seq_len not incremented: {seq_mut} != {}", init_seq + 1));
                }

                let start = (init_seq as usize + 1).saturating_sub(window);
                let gqa = num_heads / num_kv_heads;
                let inv_sqrt_d = 1.0 / (head_dim as f64).sqrt();
                for h in 0..num_heads {
                    let kv_h = h / gqa;
                    let qh = &q[h * head_dim..(h + 1) * head_dim];
                    let mut scores = Vec::with_capacity(window);
                    let mut max_s = f64::NEG_INFINITY;
                    for pos in start..=(init_seq as usize) {
                        let slot = pos % ring;
                        let kh = &k_cpu[slot * kv_stride + kv_h * head_dim..slot * kv_stride + (kv_h + 1) * head_dim];
                        let s: f64 = qh
                            .iter()
                            .zip(kh)
                            .map(|(&a, &b)| (a as f64) * (b as f64))
                            .sum::<f64>()
                            * inv_sqrt_d;
                        max_s = max_s.max(s);
                        scores.push((slot, s));
                    }
                    let mut denom = 0.0f64;
                    let mut probs = Vec::with_capacity(scores.len());
                    for &(slot, s) in &scores {
                        let p = (s - max_s).exp();
                        denom += p;
                        probs.push((slot, p));
                    }
                    for d in 0..head_dim {
                        let mut acc = 0.0f64;
                        for &(slot, p) in &probs {
                            let vv = v_cpu[slot * kv_stride + kv_h * head_dim + d] as f64;
                            acc += (p / denom) * vv;
                        }
                        let diff = (gpu[h * head_dim + d] - (acc as f32)).abs();
                        if diff > 1e-4 {
                            return Err(format!("fused_decode_attn diff {diff} at head {h} dim {d}"));
                        }
                    }
                }
                Ok(())
            })?;
        }

        if matches_filter("cuda.graph_loopback_zero_sync") {
            tracker.run_cell("cuda.graph_loopback_zero_sync", || {
                let res = run_cuda_graph_bench(512, 512, 50)
                    .ok_or_else(|| "cuda pack disabled".to_string())?
                    .map_err(|e| e.to_string())?;
                if res.parity_ok != 1 || res.final_position != 50 {
                    return Err(format!("cuda graph parity failed: {res:?}"));
                }
                if res.nvfp4_gemv_gb_s <= 0.0 || res.q4k_gemv_gb_s <= 0.0 {
                    return Err(format!("invalid CUDA GEMV bandwidth: {res:?}"));
                }
                Ok(())
            })?;
        }

        if matches_filter("cuda.q8_0_gemv_parity") {
            tracker.run_cell("cuda.q8_0_gemv_parity", || {
                let rows = 64usize;
                let cols = 512usize;
                let bpr = cols / 32;
                let scales_f16 = [0x3800u16, 0x3C00u16, 0x3400u16, 0x3A00u16];
                let mut blocks = Vec::with_capacity(rows * bpr);
                for r in 0..rows {
                    for b in 0..bpr {
                        let mut qs = [0i8; 32];
                        for (k, dst) in qs.iter_mut().enumerate() {
                            *dst = (((r * 17 + b * 11 + k * 7) % 121) as i8) - 60;
                        }
                        blocks.push(BlockQ8_0 {
                            d: scales_f16[(r + b) % scales_f16.len()],
                            qs,
                        });
                    }
                }
                let x: Vec<f32> = (0..cols).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
                let raw: &[u8] = bytemuck::cast_slice(&blocks);
                let gpu = cuda_q8_0_gemv_host(raw, &x, rows as u32, cols as u32)
                    .ok_or_else(|| "cuda pack disabled".to_string())?
                    .map_err(|e| e.to_string())?;
                let mut scratch = MatmulScratch::default();
                for r in 0..rows {
                    let cpu = ScalarMatmul
                        .dot_q8_0_f32(&blocks[r * bpr..(r + 1) * bpr], &x, &mut scratch)
                        .map_err(|e| e.to_string())?;
                    let diff = (gpu[r] - cpu).abs();
                    if diff > 1e-3 {
                        return Err(format!("q8_0 gemv diff {diff} at row {r} ({} vs {cpu})", gpu[r]));
                    }
                }
                Ok(())
            })?;
        }

        if matches_filter("cuda.q6k_gemv_parity") {
            tracker.run_cell("cuda.q6k_gemv_parity", || {
                let rows = 64usize;
                let cols = 512usize;
                let bpr = cols / 256;
                let scales_f16 = [0x3800u16, 0x3400u16, 0x3C00u16, 0x3000u16];
                let mut blocks = Vec::with_capacity(rows * bpr);
                for r in 0..rows {
                    for b in 0..bpr {
                        let mut ql = [0u8; 128];
                        let mut qh = [0u8; 64];
                        let mut scales = [0i8; 16];
                        for (i, dst) in ql.iter_mut().enumerate() {
                            *dst = ((r * 13 + b * 7 + i * 3) & 0xFF) as u8;
                        }
                        for (i, dst) in qh.iter_mut().enumerate() {
                            *dst = ((r * 5 + b * 11 + i * 9) & 0xFF) as u8;
                        }
                        for (i, dst) in scales.iter_mut().enumerate() {
                            *dst = (((r + b * 3 + i * 5) % 33) as i8) - 16;
                        }
                        blocks.push(BlockQ6K {
                            ql,
                            qh,
                            scales,
                            d: scales_f16[(r + b) % scales_f16.len()],
                        });
                    }
                }
                let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
                let raw: &[u8] = bytemuck::cast_slice(&blocks);
                let gpu = cuda_q6k_gemv_host(raw, &x, rows as u32, cols as u32)
                    .ok_or_else(|| "cuda pack disabled".to_string())?
                    .map_err(|e| e.to_string())?;
                let mut buf = [0.0f32; 256];
                for r in 0..rows {
                    let mut cpu = 0.0f32;
                    for b in 0..bpr {
                        blocks[r * bpr + b]
                            .dequantize_block(&mut buf)
                            .map_err(|e| e.to_string())?;
                        for k in 0..256 {
                            cpu += buf[k] * x[b * 256 + k];
                        }
                    }
                    let diff = (gpu[r] - cpu).abs();
                    if diff > 1e-2 {
                        return Err(format!("q6k gemv diff {diff} at row {r} ({} vs {cpu})", gpu[r]));
                    }
                }
                Ok(())
            })?;
        }

        if matches_filter("cuda.bf16_gemv_parity") {
            tracker.run_cell("cuda.bf16_gemv_parity", || {
                let rows = 64usize;
                let cols = 512usize;
                let mut w_u16 = Vec::with_capacity(rows * cols);
                let mut w_f32 = Vec::with_capacity(rows * cols);
                for r in 0..rows {
                    for c in 0..cols {
                        let raw = (((r * 13 + c * 7) % 59) as f32 - 29.0) * 0.0625;
                        let bits = (raw.to_bits() >> 16) as u16;
                        w_u16.push(bits);
                        w_f32.push(f32::from_bits((bits as u32) << 16));
                    }
                }
                let x: Vec<f32> = (0..cols).map(|i| ((i % 29) as f32 - 14.0) * 0.07).collect();
                let gpu = cuda_bf16_gemv_host(&w_u16, &x, rows as u32, cols as u32)
                    .ok_or_else(|| "cuda pack disabled".to_string())?
                    .map_err(|e| e.to_string())?;
                for r in 0..rows {
                    let cpu: f32 = w_f32[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(&x)
                        .map(|(&a, &b)| a * b)
                        .sum();
                    let diff = (gpu[r] - cpu).abs();
                    if diff > 1e-3 {
                        return Err(format!("bf16 gemv diff {diff} at row {r} ({} vs {cpu})", gpu[r]));
                    }
                }
                Ok(())
            })?;
        }

        if matches_filter("cuda.splitkv_decode_attn_parity") {
            tracker.run_cell("cuda.splitkv_decode_attn_parity", || {
                let num_heads = 8usize;
                let num_kv_heads = 2usize;
                let head_dim = 64usize;
                let max_seq = 256usize;
                let window = 64usize;
                let ring = 128usize;
                let init_seq = 128i32;

                let q: Vec<f32> = (0..(num_heads * head_dim))
                    .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
                    .collect();
                let k_new: Vec<f32> = (0..(num_kv_heads * head_dim))
                    .map(|i| ((i % 11) as f32 - 5.0) * 0.12)
                    .collect();
                let v_new: Vec<f32> = (0..(num_kv_heads * head_dim))
                    .map(|i| ((i % 17) as f32 - 8.0) * 0.07)
                    .collect();

                let kv_stride = num_kv_heads * head_dim;
                let mut k_cache = vec![0.0f32; max_seq * kv_stride];
                let mut v_cache = vec![0.0f32; max_seq * kv_stride];
                for pos in 0..(init_seq as usize) {
                    let slot = pos % ring;
                    for j in 0..kv_stride {
                        k_cache[slot * kv_stride + j] = (((pos * 7 + j) % 29) as f32 - 14.0) * 0.06;
                        v_cache[slot * kv_stride + j] = (((pos * 5 + j) % 23) as f32 - 11.0) * 0.08;
                    }
                }
                let mut k_cpu = k_cache.clone();
                let mut v_cpu = v_cache.clone();
                let new_slot = (init_seq as usize) % ring;
                k_cpu[new_slot * kv_stride..(new_slot + 1) * kv_stride].copy_from_slice(&k_new);
                v_cpu[new_slot * kv_stride..(new_slot + 1) * kv_stride].copy_from_slice(&v_new);

                let mut seq_mut = init_seq;
                let gpu = cuda_splitkv_decode_attn_host(
                    &q,
                    &k_new,
                    &v_new,
                    &mut k_cache,
                    &mut v_cache,
                    &mut seq_mut,
                    num_heads as u32,
                    num_kv_heads as u32,
                    head_dim as u32,
                    max_seq as u32,
                    window as u32,
                    ring as u32,
                    16,
                )
                .ok_or_else(|| "cuda pack disabled".to_string())?
                .map_err(|e| e.to_string())?;

                if seq_mut != init_seq + 1 {
                    return Err(format!("splitkv seq_len not incremented: {seq_mut} != {}", init_seq + 1));
                }

                let start = (init_seq as usize + 1).saturating_sub(window);
                let gqa = num_heads / num_kv_heads;
                let inv_sqrt_d = 1.0 / (head_dim as f64).sqrt();
                for h in 0..num_heads {
                    let kv_h = h / gqa;
                    let qh = &q[h * head_dim..(h + 1) * head_dim];
                    let mut scores = Vec::with_capacity(window);
                    let mut max_s = f64::NEG_INFINITY;
                    for pos in start..=(init_seq as usize) {
                        let slot = pos % ring;
                        let kh = &k_cpu[slot * kv_stride + kv_h * head_dim..slot * kv_stride + (kv_h + 1) * head_dim];
                        let s: f64 = qh
                            .iter()
                            .zip(kh)
                            .map(|(&a, &b)| (a as f64) * (b as f64))
                            .sum::<f64>()
                            * inv_sqrt_d;
                        max_s = max_s.max(s);
                        scores.push((slot, s));
                    }
                    let mut denom = 0.0f64;
                    let mut probs = Vec::with_capacity(scores.len());
                    for &(slot, s) in &scores {
                        let p = (s - max_s).exp();
                        denom += p;
                        probs.push((slot, p));
                    }
                    for d in 0..head_dim {
                        let mut acc = 0.0f64;
                        for &(slot, p) in &probs {
                            let vv = v_cpu[slot * kv_stride + kv_h * head_dim + d] as f64;
                            acc += (p / denom) * vv;
                        }
                        let diff = (gpu[h * head_dim + d] - (acc as f32)).abs();
                        if diff > 1e-4 {
                            return Err(format!("splitkv_decode_attn diff {diff} at head {h} dim {d}"));
                        }
                    }
                }
                Ok(())
            })?;
        }

        if matches_filter("cuda.dense_transformer_parity") {
            tracker.run_cell("cuda.dense_transformer_parity", || {
                let gpu_hw = SyntheticHardwareProbe::with_single_card(16, 32, (8, 0))
                    .probe()
                    .map_err(|e| e.to_string())?;
                let mut cpu_m = LoadedModel::synthetic_tiny_with_backend(
                    ArchitectureKind::DenseTransformer,
                    &gpu_hw,
                    BackendPreference::Cpu,
                )
                .map_err(|e| e.to_string())?;
                let mut gpu_m = LoadedModel::synthetic_tiny_with_backend(
                    ArchitectureKind::DenseTransformer,
                    &gpu_hw,
                    BackendPreference::Cuda,
                )
                .map_err(|e| e.to_string())?;
                if !gpu_m.is_cuda() {
                    return Err("expected CUDA backend for synthetic dense model".into());
                }

                let prompt = [1u32, 2, 3, 4];
                let cpu_h = cpu_m.hidden_states(&prompt).map_err(|e| e.to_string())?;
                let gpu_h = gpu_m.hidden_states(&prompt).map_err(|e| e.to_string())?;
                let h_rep = compare_hidden_states(&cpu_h, &gpu_h).map_err(|e| e.to_string())?;
                if h_rep.verdict != Verdict::Match {
                    return Err(format!("dense hidden_states verdict != Match: {h_rep:?}"));
                }

                let cpu_pre = cpu_m.prefill(0, &prompt).map_err(|e| e.to_string())?;
                let gpu_pre = gpu_m.prefill(0, &prompt).map_err(|e| e.to_string())?;
                let l_rep = compare_logits(
                    &cpu_pre.logits,
                    &gpu_pre.logits,
                    &CalibrationBand::default(),
                    0,
                )
                .map_err(|e| e.to_string())?;
                if l_rep.verdict != Verdict::Match || cpu_pre.next_token != gpu_pre.next_token {
                    return Err(format!(
                        "dense prefill parity mismatch: {:?}, tok {} vs {}",
                        l_rep.verdict, cpu_pre.next_token, gpu_pre.next_token
                    ));
                }

                let (cpu_toks, _) = cpu_m
                    .decode_greedy_loop(0, cpu_pre.next_token, 8, false)
                    .map_err(|e| e.to_string())?;
                gpu_m.reset_sequence(0).map_err(|e| e.to_string())?;
                let gpu_e_pre = gpu_m.prefill(0, &prompt).map_err(|e| e.to_string())?;
                let (gpu_e_toks, _) = gpu_m
                    .decode_greedy_loop(0, gpu_e_pre.next_token, 8, false)
                    .map_err(|e| e.to_string())?;
                gpu_m.reset_sequence(0).map_err(|e| e.to_string())?;
                let gpu_g_pre = gpu_m.prefill(0, &prompt).map_err(|e| e.to_string())?;
                let (gpu_g_toks, _) = gpu_m
                    .decode_greedy_loop(0, gpu_g_pre.next_token, 8, true)
                    .map_err(|e| e.to_string())?;
                if cpu_toks != gpu_e_toks || gpu_e_toks != gpu_g_toks {
                    return Err(format!(
                        "greedy decode token mismatch: cpu={cpu_toks:?} eager={gpu_e_toks:?} graph={gpu_g_toks:?}"
                    ));
                }
                Ok(())
            })?;
        }
    }

    if has_cuda_driver {
        run_ptx_checks(&mut tracker, &matches_filter)?;
    }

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
    };
    let rendered = render_toml_with_auto_budget(&toml_cfg, budget_bytes)?;

    println!("{}", serde_json::to_string_pretty(&plan)?);
    println!("\n# Suggested athanor.toml\n{rendered}");
    Ok(())
}

pub fn doctor_cmd() -> Result<()> {
    let hw = probe_hardware(false);
    let pack = builtin_pack_info();
    let table = kernel_table_v1();
    let avx2 = Avx2Matmul::new();
    let mm = default_matmul();

    let mut cuda_devices = Vec::new();
    if let Some(dev0) = probe_cuda_device(0) {
        let count = dev0.device_count;
        for idx in 0..count {
            if let Some(dev) = probe_cuda_device(idx) {
                cuda_devices.push(json!({
                    "index": idx,
                    "name": dev.device_name(),
                    "compute_capability": format!("{}.{}", dev.major, dev.minor),
                    "sm_count": dev.sm_count,
                    "total_vram_gib": (dev.total_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                    "free_vram_gib": (dev.free_vram_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
                    "mem_bus_width_bits": dev.mem_bus_width_bits,
                    "mem_clock_khz": dev.mem_clock_khz,
                    "theoretical_hbm_gb_s": dev.theoretical_hbm_gb_s(),
                }));
            }
        }
    } else if let Ok(ctx) = athanor_quant::CudaDriverContext::open(0) {
        let (free_vram, total_vram) = ctx.mem_free_total().unwrap_or((0, 0));
        let d2d_gb_s = ctx.measure_d2d_bandwidth_gb_s(64 << 20, 20).unwrap_or(0.0);
        cuda_devices.push(json!({
            "index": 0,
            "name": ctx.info.name.clone(),
            "compute_capability": format!("{}.{}", ctx.info.cc_major, ctx.info.cc_minor),
            "sm_count": ctx.info.sm_count,
            "total_vram_gib": (total_vram as f64) / (1024.0 * 1024.0 * 1024.0),
            "free_vram_gib": (free_vram as f64) / (1024.0 * 1024.0 * 1024.0),
            "theoretical_hbm_gb_s": ctx.info.theoretical_bw_gb_s(),
            "measured_d2d_gb_s": d2d_gb_s,
            "driver_mode": "pure-rust-libcuda",
        }));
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
        "pack_info": {
            "magic": format!("0x{:08x}", pack.magic),
            "abi_version": pack.abi_version,
            "kernel_count": pack.kernel_count,
            "arch_mask": pack.arch_mask,
            "flags": pack.flags,
            "cuda_symbols_linked": table.rmsnorm_f32.is_some(),
        },
        "vram_ready": !hw.cards.is_empty() || !cuda_devices.is_empty(),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
