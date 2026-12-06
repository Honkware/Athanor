use anyhow::{Context, Result, bail};
use athanor_ir::vram::load_config_from_dir;
use athanor_runtime::qwen4::{
    DenseQuantMode, GdnStateMode, KvCacheMode, LmHeadMode, Qwen4Engine, Qwen4Options,
    Qwen4RunStats, SpecMode,
};
use serde_json::json;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

pub const RTX5090_SPEC_BW_GB_S: f64 = 1792.0;
pub const RTX5090_D2D_BW_GB_S: f64 = 1520.0;
pub const RTX5090_L2_CAP_MB: usize = 48;
pub const RTX5090_BUDGET_GIB: f64 = 26.0;
pub const RTX5090_TOTAL_GIB: f64 = 32.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CliDenseQuant {
    Bf16,
    Fp8,
    #[default]
    Nvfp4,
    Nvfp4NoHad,
}

impl From<CliDenseQuant> for DenseQuantMode {
    fn from(v: CliDenseQuant) -> Self {
        match v {
            CliDenseQuant::Bf16 => Self::Bf16,
            CliDenseQuant::Fp8 => Self::Fp8,
            CliDenseQuant::Nvfp4 => Self::Nvfp4,
            CliDenseQuant::Nvfp4NoHad => Self::Nvfp4NoHad,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CliLmHeadMode {
    #[default]
    Hypercone,
    Full,
}

impl From<CliLmHeadMode> for LmHeadMode {
    fn from(v: CliLmHeadMode) -> Self {
        match v {
            CliLmHeadMode::Hypercone => Self::HyperCone,
            CliLmHeadMode::Full => Self::Full,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CliGdnState {
    #[default]
    Chronostate16,
    Fp32,
}

impl From<CliGdnState> for GdnStateMode {
    fn from(v: CliGdnState) -> Self {
        match v {
            CliGdnState::Chronostate16 => Self::ChronoState16,
            CliGdnState::Fp32 => Self::Fp32,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CliKvCache {
    #[default]
    Int8,
    Bf16,
}

impl From<CliKvCache> for KvCacheMode {
    fn from(v: CliKvCache) -> Self {
        match v {
            CliKvCache::Int8 => Self::Int8,
            CliKvCache::Bf16 => Self::Bf16,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum CliSpecMode {
    Off,
    Dflash2,
    #[default]
    Bayesian,
}

impl From<CliSpecMode> for SpecMode {
    fn from(v: CliSpecMode) -> Self {
        match v {
            CliSpecMode::Off => Self::Off,
            CliSpecMode::Dflash2 => Self::DFlash2,
            CliSpecMode::Bayesian => Self::BayesianCascade,
        }
    }
}

#[derive(clap::Args, Clone, Debug)]
pub struct Qwen4CliArgs {
    #[arg(long, value_enum, default_value_t = CliDenseQuant::Nvfp4)]
    pub dense_quant: CliDenseQuant,
    #[arg(long, value_enum, default_value_t = CliDenseQuant::Nvfp4)]
    pub draft_quant: CliDenseQuant,
    #[arg(long, value_enum, default_value_t = CliDenseQuant::Bf16)]
    pub gr_quant: CliDenseQuant,
    #[arg(long, value_enum, default_value_t = CliDenseQuant::Bf16)]
    pub lm_head_quant: CliDenseQuant,
    #[arg(long, value_enum, default_value_t = CliLmHeadMode::Hypercone)]
    pub lm_head_mode: CliLmHeadMode,
    #[arg(long, value_enum, default_value_t = CliGdnState::Fp32)]
    pub gdn_state: CliGdnState,
    #[arg(long, value_enum, default_value_t = CliKvCache::Int8)]
    pub kv_cache: CliKvCache,
    #[arg(long, value_enum, default_value_t = CliSpecMode::Bayesian)]
    pub spec: CliSpecMode,
    #[arg(long, default_value_t = 4)]
    pub dflash_block_size: usize,
    #[arg(long, default_value_t = 0.25)]
    pub dflash_tap_scale: f32,
    #[arg(long)]
    pub no_graphs: bool,
    #[arg(long)]
    pub no_pdl: bool,
    #[arg(long)]
    pub ple_post_mlp: bool,
    #[arg(long)]
    pub ple_gpu: bool,
    #[arg(long, default_value_t = RTX5090_L2_CAP_MB)]
    pub l2_cap_mb: usize,
    #[arg(long, default_value_t = 4096)]
    pub hot_vocab_size: usize,
    #[arg(long, default_value_t = 512)]
    pub hypercone_count: usize,
    #[arg(long, default_value_t = 16384)]
    pub max_seq: usize,
    #[arg(long)]
    pub stop_eos: bool,
    #[arg(long)]
    pub profile: bool,
    #[arg(long, default_value_t = 128)]
    pub bench_tokens: usize,
    #[arg(long)]
    pub bench_prompt: Option<String>,
}

impl Qwen4CliArgs {
    pub fn to_options(&self) -> Qwen4Options {
        Qwen4Options {
            device_ordinal: 0,
            max_seq_len: self.max_seq,
            dense_quant: self.dense_quant.into(),
            draft_quant: self.draft_quant.into(),
            gr_quant: self.gr_quant.into(),
            lm_head_quant: self.lm_head_quant.into(),
            lm_head_mode: self.lm_head_mode.into(),
            gdn_state: self.gdn_state.into(),
            kv_cache: self.kv_cache.into(),
            use_graphs: !self.no_graphs,
            use_pdl: !self.no_pdl,
            spec_mode: self.spec.into(),
            dflash_block_size: self.dflash_block_size.max(2),
            dflash_tap_scale: self.dflash_tap_scale,
            ple_host: !self.ple_gpu,
            ple_post_mlp: self.ple_post_mlp,
            l2_cap_mb: self.l2_cap_mb,
            hot_vocab_size: self.hot_vocab_size,
            hypercone_count: self.hypercone_count,
            norm_topk_prob: true,
            profile: self.profile,
        }
    }
}

pub fn is_qwen4_model_dir(path: &Path) -> bool {
    path.is_dir()
        && load_config_from_dir(path)
            .map(|c| c.is_qwen4_moe())
            .unwrap_or(false)
}

pub fn rtx5090_imputation(stats: &Qwen4RunStats) -> serde_json::Value {
    rtx5090_imputation_for_tps(
        stats.decode_tps,
        stats.mean_accept_len,
        stats.theoretical_bw_gb_s,
        stats.measured_d2d_gb_s,
        stats.vram_used_bytes,
    )
}

pub fn rtx5090_imputation_for_tps(
    decode_tps: f64,
    mean_accept_len: f64,
    theoretical_bw_gb_s: f64,
    measured_d2d_gb_s: f64,
    vram_used_bytes: usize,
) -> serde_json::Value {
    let spec_ratio = if theoretical_bw_gb_s > 0.0 {
        RTX5090_SPEC_BW_GB_S / theoretical_bw_gb_s
    } else {
        1.0
    };
    let d2d_ratio = if measured_d2d_gb_s > 0.0 {
        RTX5090_D2D_BW_GB_S / measured_d2d_gb_s
    } else {
        spec_ratio
    };
    let imputed_spec_tps = decode_tps * spec_ratio;
    let imputed_d2d_tps = decode_tps * d2d_ratio;
    let round_ms_src = if decode_tps > 0.0 {
        1000.0 * mean_accept_len.max(1.0) / decode_tps
    } else {
        0.0
    };
    let imputed_spec_round_ms = if imputed_spec_tps > 0.0 {
        1000.0 * mean_accept_len.max(1.0) / imputed_spec_tps
    } else {
        0.0
    };
    let imputed_d2d_round_ms = if imputed_d2d_tps > 0.0 {
        1000.0 * mean_accept_len.max(1.0) / imputed_d2d_tps
    } else {
        0.0
    };
    let vram_used_gib = (vram_used_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
    json!({
        "rtx5090_spec_bw_gb_s": RTX5090_SPEC_BW_GB_S,
        "rtx5090_d2d_ref_gb_s": RTX5090_D2D_BW_GB_S,
        "spec_bw_ratio": spec_ratio,
        "d2d_bw_ratio": d2d_ratio,
        "source_round_ms": round_ms_src,
        "imputed_5090_spec_tps": imputed_spec_tps,
        "imputed_5090_d2d_tps": imputed_d2d_tps,
        "imputed_5090_spec_round_ms": imputed_spec_round_ms,
        "imputed_5090_d2d_round_ms": imputed_d2d_round_ms,
        "vram_used_gib": vram_used_gib,
        "fits_5090_budget_26gib": vram_used_gib <= RTX5090_BUDGET_GIB,
        "fits_5090_total_32gib": vram_used_gib <= RTX5090_TOTAL_GIB,
    })
}

fn stats_to_json(stats: &Qwen4RunStats) -> serde_json::Value {
    let bw_eff_pct = if stats.measured_d2d_gb_s > 0.0 {
        100.0 * stats.effective_bw_gb_s / stats.measured_d2d_gb_s
    } else {
        0.0
    };
    let profile = stats.profile.as_ref().map(|p| {
        json!({
            "embed_ple_ms": p.embed_ple_ms,
            "gr_mix_ms": p.gr_mix_ms,
            "gdn_ms": p.gdn_ms,
            "qsa_ms": p.qsa_ms,
            "moe_ms": p.moe_ms,
            "lm_head_ms": p.lm_head_ms,
            "dflash_ms": p.dflash_ms,
            "commit_ms": p.commit_ms,
            "steps": p.steps,
            "accepted_tokens": p.accepted_tokens,
            "drafted_tokens": p.drafted_tokens,
            "hypercone_surviving_pct": p.hypercone_surviving_pct,
        })
    });
    json!({
        "device_name": stats.device_name,
        "sm_count": stats.sm_count,
        "prompt_tokens": stats.prompt_tokens,
        "generated_tokens": stats.generated_tokens,
        "ttft_ms": stats.ttft_ms,
        "decode_ms": stats.decode_ms,
        "decode_tps": stats.decode_tps,
        "ms_per_token": if stats.decode_tps > 0.0 { 1000.0 / stats.decode_tps } else { 0.0 },
        "mean_accept_len": stats.mean_accept_len,
        "active_bytes_per_token": stats.active_bytes_per_token,
        "effective_bw_gb_s": stats.effective_bw_gb_s,
        "measured_d2d_gb_s": stats.measured_d2d_gb_s,
        "theoretical_bw_gb_s": stats.theoretical_bw_gb_s,
        "bw_efficiency_pct": bw_eff_pct,
        "vram_used_bytes": stats.vram_used_bytes,
        "vram_total_bytes": stats.vram_total_bytes,
        "rtx5090_imputation": rtx5090_imputation(stats),
        "profile": profile,
    })
}

fn encode_qwen4_prompt(engine: &Qwen4Engine, prompt: &str) -> Vec<u32> {
    let mut ids = engine.tokenizer().encode(prompt, true);
    if ids.is_empty() {
        ids.push(engine.dims().bos_token_id);
    }
    ids
}

pub fn run_qwen4(
    model_path: &Path,
    prompt: &str,
    max_tokens: u32,
    qwen4: &Qwen4CliArgs,
) -> Result<()> {
    let mut engine = Qwen4Engine::open(model_path, qwen4.to_options())
        .with_context(|| format!("open Qwen4 engine from {}", model_path.display()))?;
    let prompt_ids = encode_qwen4_prompt(&engine, prompt);
    let (toks, stats) = engine.generate_greedy(&prompt_ids, max_tokens as usize, qwen4.stop_eos)?;
    let out_text = engine.tokenizer().decode(&toks);
    println!("{out_text}");
    let imp = rtx5090_imputation(&stats);
    let summary = stats_to_json(&stats);
    eprintln!(
        "qwen4 device=\"{}\" prompt_tokens={} generated_tokens={} ttft_ms={:.3} decode_tps={:.2} mean_accept={:.2} eff_bw_gb_s={:.2} d2d_gb_s={:.2} vram_gib={:.2} imputed_5090_spec_tps={:.2} imputed_5090_d2d_tps={:.2}",
        stats.device_name,
        stats.prompt_tokens,
        stats.generated_tokens,
        stats.ttft_ms,
        stats.decode_tps,
        stats.mean_accept_len,
        stats.effective_bw_gb_s,
        stats.measured_d2d_gb_s,
        imp["vram_used_gib"].as_f64().unwrap_or(0.0),
        imp["imputed_5090_spec_tps"].as_f64().unwrap_or(0.0),
        imp["imputed_5090_d2d_tps"].as_f64().unwrap_or(0.0),
    );
    eprintln!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

pub fn bench_qwen4(
    model_path: &Path,
    reps: usize,
    out_json: Option<&Path>,
    out_csv: Option<&Path>,
    qwen4: &Qwen4CliArgs,
) -> Result<()> {
    let reps = reps.max(1);
    let t_open = std::time::Instant::now();
    let mut engine = Qwen4Engine::open(model_path, qwen4.to_options())
        .with_context(|| format!("open Qwen4 engine from {}", model_path.display()))?;
    let cold_start_ms = t_open.elapsed().as_secs_f64() * 1000.0;

    let prompt = qwen4.bench_prompt.as_deref().unwrap_or(
        "Implement a lock-free work-stealing Chase-Lev deque in Rust with Acquire/Release memory orderings and explain the ABA proof briefly:\n```rust\n",
    );
    let prompt_ids = encode_qwen4_prompt(&engine, prompt);
    let max_new = qwen4.bench_tokens.max(2);

    // Discard 1 warmup rep so CUDA Graphs capture and clock ramp stabilize before timing.
    let (warmup_toks, _) = engine.generate_greedy(&prompt_ids, max_new, qwen4.stop_eos)?;
    if warmup_toks.is_empty() {
        bail!("Qwen4 warmup generated zero tokens");
    }

    let mut baseline_toks: Option<Vec<u32>> = None;
    let mut run_stats: Vec<Qwen4RunStats> = Vec::with_capacity(reps);
    for r in 0..reps {
        let (toks, stats) = engine.generate_greedy(&prompt_ids, max_new, qwen4.stop_eos)?;
        if let Some(ref base) = baseline_toks {
            if base != &toks {
                bail!(
                    "non-deterministic Qwen4 greedy bench output at rep {r}: len {} vs {}",
                    base.len(),
                    toks.len()
                );
            }
        } else {
            baseline_toks = Some(toks);
        }
        run_stats.push(stats);
    }

    let mut tps_vals: Vec<f64> = run_stats.iter().map(|s| s.decode_tps).collect();
    tps_vals.sort_by(f64::total_cmp);
    let median_tps = tps_vals[tps_vals.len() / 2];
    let min_tps = tps_vals[0];
    let max_tps = tps_vals[tps_vals.len() - 1];

    let mut ttft_vals: Vec<f64> = run_stats.iter().map(|s| s.ttft_ms).collect();
    ttft_vals.sort_by(f64::total_cmp);
    let median_ttft_ms = ttft_vals[ttft_vals.len() / 2];

    let last = run_stats.last().expect("at least one rep");
    let eff_bw = median_tps * (last.active_bytes_per_token as f64) / 1e9;
    let bw_eff_pct = if last.measured_d2d_gb_s > 0.0 {
        100.0 * eff_bw / last.measured_d2d_gb_s
    } else {
        0.0
    };
    let median_round_ms = if median_tps > 0.0 {
        1000.0 * last.mean_accept_len.max(1.0) / median_tps
    } else {
        0.0
    };
    let imputation = rtx5090_imputation_for_tps(
        median_tps,
        last.mean_accept_len,
        last.theoretical_bw_gb_s,
        last.measured_d2d_gb_s,
        last.vram_used_bytes,
    );

    let report = json!({
        "model_path": model_path.display().to_string(),
        "cold_start_ms": cold_start_ms,
        "reps": reps,
        "bench_tokens": max_new,
        "options": format!("{:?}", engine.opts),
        "median_tps": median_tps,
        "min_tps": min_tps,
        "max_tps": max_tps,
        "median_ttft_ms": median_ttft_ms,
        "median_round_ms": median_round_ms,
        "mean_accept_len": last.mean_accept_len,
        "active_bytes_per_token": last.active_bytes_per_token,
        "effective_bw_gb_s": eff_bw,
        "bw_efficiency_pct": bw_eff_pct,
        "rtx5090_imputation": imputation,
        "reps_detail": run_stats.iter().map(stats_to_json).collect::<Vec<_>>(),
    });
    let pretty = serde_json::to_string_pretty(&report)?;

    if let Some(path) = out_json {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, &pretty)?;
    }
    if let Some(path) = out_csv {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let mut csv = String::from(
            "rep,decode_tps,ttft_ms,mean_accept_len,effective_bw_gb_s,vram_used_gib\n",
        );
        for (i, s) in run_stats.iter().enumerate() {
            let vram_gib = (s.vram_used_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            // ignore: fmt::Write for String is infallible.
            let _ = writeln!(
                csv,
                "{i},{:.4},{:.4},{:.4},{:.4},{:.4}",
                s.decode_tps, s.ttft_ms, s.mean_accept_len, s.effective_bw_gb_s, vram_gib
            );
        }
        fs::write(path, csv)?;
    }

    println!("{pretty}");
    eprintln!(
        "decode_tps={median_tps:.4} round_ms={median_round_ms:.4} accept={:.3} bw_eff_pct={bw_eff_pct:.2} 5090_spec_tps={:.2} 5090_d2d_tps={:.2}",
        last.mean_accept_len,
        imputation["imputed_5090_spec_tps"].as_f64().unwrap_or(0.0),
        imputation["imputed_5090_d2d_tps"].as_f64().unwrap_or(0.0),
    );
    Ok(())
}

pub fn parity_qwen4(model_path: &Path, qwen4: &Qwen4CliArgs) -> Result<()> {
    let mut base_opts = qwen4.to_options();
    base_opts.use_graphs = false;
    base_opts.use_pdl = false;
    base_opts.lm_head_mode = LmHeadMode::Full;
    base_opts.gdn_state = GdnStateMode::Fp32;
    base_opts.spec_mode = SpecMode::Off;

    let mut engine = Qwen4Engine::open(model_path, base_opts)
        .with_context(|| format!("open Qwen4 engine from {}", model_path.display()))?;
    let prompt = qwen4.bench_prompt.as_deref().unwrap_or(
        "Write a concise Rust implementation of binary search over a sorted slice of i64 values:\n```rust\n",
    );
    let prompt_ids = encode_qwen4_prompt(&engine, prompt);
    let n_tokens = qwen4.bench_tokens.max(1);

    let (eager_toks, eager_stats) = engine.generate_greedy(&prompt_ids, n_tokens, false)?;

    struct ParityCase {
        label: &'static str,
        use_graphs: bool,
        use_pdl: bool,
        lm_head: LmHeadMode,
        gdn_state: GdnStateMode,
        spec: SpecMode,
    }
    let cases = [
        ParityCase {
            label: "FluxGraph-PDL",
            use_graphs: true,
            use_pdl: true,
            lm_head: LmHeadMode::Full,
            gdn_state: GdnStateMode::Fp32,
            spec: SpecMode::Off,
        },
        ParityCase {
            label: "HyperCone",
            use_graphs: true,
            use_pdl: true,
            lm_head: LmHeadMode::HyperCone,
            gdn_state: GdnStateMode::Fp32,
            spec: SpecMode::Off,
        },
        ParityCase {
            label: "ChronoState16",
            use_graphs: true,
            use_pdl: true,
            lm_head: LmHeadMode::HyperCone,
            gdn_state: GdnStateMode::ChronoState16,
            spec: SpecMode::Off,
        },
        ParityCase {
            label: "DFlash2",
            use_graphs: true,
            use_pdl: true,
            lm_head: LmHeadMode::HyperCone,
            gdn_state: GdnStateMode::Fp32,
            spec: SpecMode::DFlash2,
        },
        ParityCase {
            label: "BayesianCascade",
            use_graphs: true,
            use_pdl: true,
            lm_head: LmHeadMode::HyperCone,
            gdn_state: GdnStateMode::Fp32,
            spec: SpecMode::BayesianCascade,
        },
    ];

    let mut all_exact = true;
    let mut results = Vec::with_capacity(cases.len() + 1);
    results.push(json!({
        "mode": "Eager",
        "reference": "Self",
        "match_count": eager_toks.len(),
        "total": eager_toks.len(),
        "exact_match": true,
        "decode_tps": eager_stats.decode_tps,
        "mean_accept_len": eager_stats.mean_accept_len,
    }));

    for case in cases {
        if matches!(case.spec, SpecMode::DFlash2 | SpecMode::BayesianCascade)
            && engine.dflash.is_none()
        {
            bail!("model directory does not contain dflash2/ for speculative parity check");
        }
        engine.reconfigure_mode(
            case.use_graphs,
            case.use_pdl,
            case.lm_head,
            case.gdn_state,
            case.spec,
        )?;
        let (toks, stats) = engine.generate_greedy(&prompt_ids, n_tokens, false)?;
        let fp32_prefix_match = toks
            .iter()
            .zip(&eager_toks)
            .take_while(|(a, b)| a == b)
            .count();
        let exact_match = fp32_prefix_match == eager_toks.len() && toks.len() == eager_toks.len();
        let is_lossy = case.gdn_state == GdnStateMode::ChronoState16;
        if !exact_match && !is_lossy {
            all_exact = false;
        }
        let first_mismatch = if exact_match {
            None
        } else {
            Some(json!({
                "index": fp32_prefix_match,
                "expected": eager_toks.get(fp32_prefix_match).copied(),
                "actual": toks.get(fp32_prefix_match).copied(),
            }))
        };
        let mut entry = json!({
            "mode": case.label,
            "reference": "Eager",
            "lossy_state": is_lossy,
            "match_count": fp32_prefix_match,
            "total": eager_toks.len(),
            "exact_match": exact_match,
            "first_mismatch": first_mismatch,
            "decode_tps": stats.decode_tps,
            "mean_accept_len": stats.mean_accept_len,
            "rtx5090_imputation": rtx5090_imputation(&stats),
        });
        if is_lossy
            && let Some(obj) = entry.as_object_mut()
        {
            obj.insert(
                "vs_fp32_prefix_match".to_string(),
                json!(fp32_prefix_match),
            );
        }
        results.push(entry);
    }

    let report = json!({
        "model_path": model_path.display().to_string(),
        "prompt_tokens": prompt_ids.len(),
        "target_tokens": eager_toks.len(),
        "all_exact": all_exact,
        "modes": results,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    if !all_exact {
        bail!("Qwen4 greedy parity failed across one or more execution modes");
    }
    Ok(())
}
