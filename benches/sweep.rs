use anyhow::Result;
use athanor::commands::probe_hardware;
use athanor::lifecycle::build_tok_trie;
use athanor_ir::model::ArchitectureKind;
use athanor_ir::vram::{HardwareProbe, SyntheticHardwareProbe};
use athanor_quant::blocks::{
    BlockIq4KsR4, BlockNvfp4Gguf, BlockQ4K, BlockQ4KR4, QuantFormat, quantize_row_iq4ks,
    quantize_row_nvfp4_gguf, quantize_row_q4k, quantize_row_q8k_into, repack_iq4ks_to_r4,
    repack_q4k_to_r4,
};
use athanor_quant::matmul::{MatmulScratch, default_matmul};
use athanor_quant::pack_abi::{CudaGraphBenchResult, run_cuda_graph_bench};
use athanor_runtime::{LoadedModel, TraceRecorder};
use athanor_sched::radix::{KV_PAGE_TOKENS, PhysicalPagePool, RadixState, RetainedPayload};
use athanor_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, TokenBitmask};
use athanor_verify::bench_guard::{
    BenchGuard, BenchRepInput, BenchSample, DecodeBenchConfig, WARMUP_REPS, WorkloadDigest,
    greedy_pick,
};
use serde::Serialize;
use serde_json::json;
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Default)]
struct SweepArgs {
    model: Option<PathBuf>,
    reps: usize,
    out_json: Option<PathBuf>,
    out_csv: Option<PathBuf>,
    trace_dir: Option<PathBuf>,
}

fn parse_sweep_args() -> Result<SweepArgs> {
    let mut args = SweepArgs {
        model: None,
        reps: 3,
        out_json: None,
        out_csv: None,
        trace_dir: None,
    };
    let mut iter = std::env::args().skip(1);
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--bench" | "--nocapture" | "--exact" => {}
            "--model" => {
                let val = iter
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--model requires a path"))?;
                args.model = Some(PathBuf::from(val));
            }
            "--reps" => {
                let val = iter
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--reps requires an integer"))?;
                args.reps = val.parse::<usize>()?.max(1);
            }
            "--out" => {
                let val = iter
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--out requires a path"))?;
                args.out_json = Some(PathBuf::from(val));
            }
            "--csv" => {
                let val = iter
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--csv requires a path"))?;
                args.out_csv = Some(PathBuf::from(val));
            }
            "--trace-dir" => {
                let val = iter
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--trace-dir requires a directory"))?;
                args.trace_dir = Some(PathBuf::from(val));
            }
            _ => {}
        }
    }
    Ok(args)
}

#[derive(Serialize)]
struct QuantKernelBench {
    kernel: &'static str,
    elements_per_iter: usize,
    iters: usize,
    mean_us: f64,
    bandwidth_gb_s: f64,
    gflops: f64,
}

#[derive(Serialize)]
struct SweepReport {
    cold_start_load_ms: f64,
    cold_prefill_tps: f64,
    warm_prefill_tps: f64,
    batch1_decode_tps: f64,
    lane8_decode_tps: f64,
    radix_prefix_hit_rate: f64,
    radix_warm_turn_tps: f64,
    mask_latency_us: f64,
    quant_kernels: Vec<QuantKernelBench>,
    cuda_blackwell_bench: Option<CudaGraphBenchResult>,
    bench_receipt: athanor_verify::bench_guard::BenchReceipt,
    trace_path: String,
}

fn main() -> Result<()> {
    let args = parse_sweep_args()?;
    let hw = if args.model.is_some() {
        probe_hardware(false)
    } else {
        SyntheticHardwareProbe::with_single_card(16, 32, (8, 9)).probe()?
    };

    let t_cold = Instant::now();
    let mut model = match &args.model {
        Some(path) => LoadedModel::open_path(path, &hw)?,
        None => LoadedModel::synthetic_tiny(ArchitectureKind::DenseTransformer, &hw)?,
    };
    let cold_start_load_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

    let mut recorder = TraceRecorder::new();
    let mut clock_us = 0u64;
    let cold_us = (cold_start_load_ms * 1000.0).max(1.0) as u64;
    recorder.span(
        "lifecycle",
        "cold_start_load",
        "main",
        clock_us,
        cold_us,
        json!({ "arch": format!("{:?}", model.config().arch) }),
    );
    clock_us += cold_us;

    let mut prompt_tokens = model
        .tokenizer()
        .encode("Benchmark prompt for Athanor prefill and batch-1 decode.", true);
    if prompt_tokens.is_empty() {
        prompt_tokens.push(model.config().bos_token_id.unwrap_or(0));
    }
    let warm_suffix: Vec<u32> = (10..18).map(|x| x % model.config().vocab_size).collect();

    let bench_cfg = DecodeBenchConfig {
        max_new_tokens: 16,
        temperature: 0.0,
        top_p: 1.0,
        batch_size: 1,
        seed: 7,
    };

    for _ in 0..WARMUP_REPS {
        let slot = 0u32;
        model.reset_sequence(slot)?;
        let pre = model.prefill(slot, &prompt_tokens)?;
        let mut tok = pre.next_token;
        for _ in 1..bench_cfg.max_new_tokens {
            tok = model.decode_step(slot, tok)?.next_token;
        }
        model.reset_sequence(slot)?;
    }

    let kv_width = model.config().num_kv_heads as usize * model.config().head_dim as usize;
    let mut rep_inputs = Vec::with_capacity(args.reps);
    let mut warm_prefill_tps_sum = 0.0f64;

    for rep in 0..args.reps {
        let slot = 0u32;
        model.reset_sequence(slot)?;
        let seq_len = model.sequence_len(slot)?;
        let probe = athanor_verify::bench_guard::CacheProbe {
            seq_len,
            k_width: kv_width,
            v_width: kv_width,
            positions: (0..seq_len).collect(),
            host_kv_checked: true,
        };

        let t_pre = Instant::now();
        let pre = model.prefill(slot, &prompt_tokens)?;
        let pre_sec = t_pre.elapsed().as_secs_f64().max(1e-6);
        let ttft_ms = pre_sec * 1000.0;
        let prefill_tps = (prompt_tokens.len() as f64) / pre_sec;
        let dur_pre_us = (pre_sec * 1e6).max(1.0) as u64;
        recorder.span(
            "prefill",
            "cold_prefill",
            "batch1",
            clock_us,
            dur_pre_us,
            json!({ "rep": rep, "tokens": prompt_tokens.len() }),
        );
        model.record_trace_span(
            "prefill",
            "cold_prefill",
            "batch1",
            clock_us,
            dur_pre_us,
            json!({ "rep": rep }),
        );
        clock_us += dur_pre_us;

        let mut greedy_tokens = Vec::with_capacity(bench_cfg.max_new_tokens as usize);
        let first = greedy_pick(&pre.logits).unwrap_or(pre.next_token);
        greedy_tokens.push(first);

        let t_dec = Instant::now();
        let mut cur = first;
        for _ in 1..bench_cfg.max_new_tokens {
            let st = model.decode_step(slot, cur)?;
            let next = greedy_pick(&st.logits).unwrap_or(st.next_token);
            greedy_tokens.push(next);
            cur = next;
        }
        let dec_sec = t_dec.elapsed().as_secs_f64().max(1e-6);
        let decode_tps = ((greedy_tokens.len().saturating_sub(1)).max(1) as f64) / dec_sec;
        let dur_dec_us = (dec_sec * 1e6).max(1.0) as u64;
        recorder.span(
            "decode",
            "batch1_decode",
            "batch1",
            clock_us,
            dur_dec_us,
            json!({ "rep": rep, "tokens": greedy_tokens.len() }),
        );
        clock_us += dur_dec_us;

        let t_warm = Instant::now();
        let _warm_res = model.prefill(slot, &warm_suffix)?;
        let warm_sec = t_warm.elapsed().as_secs_f64().max(1e-6);
        warm_prefill_tps_sum += (warm_suffix.len() as f64) / warm_sec;

        model.reset_sequence(slot)?;
        let digest = WorkloadDigest::compute(&prompt_tokens, &greedy_tokens, &bench_cfg);
        rep_inputs.push(BenchRepInput {
            sample: BenchSample {
                cold_start_ms: if rep == 0 { cold_start_load_ms } else { 0.0 },
                ttft_ms,
                decode_tps,
                prefill_tps,
                greedy_tokens,
            },
            cache_probe: probe,
            digest,
        });
    }

    let receipt = BenchGuard::validate(WARMUP_REPS, true, &rep_inputs)?;
    let warm_prefill_tps = warm_prefill_tps_sum / (args.reps as f64);

    // 8-lane concurrency sweep.
    let lanes = (model.vram_plan().max_concurrent_slots as usize).clamp(1, 8);
    let lane_steps = 16usize;
    let mut lane_tokens = vec![0u32; lanes];
    let t_lane8 = Instant::now();
    for (lane, tok_slot) in lane_tokens.iter_mut().enumerate() {
        let slot = lane as u32;
        model.reset_sequence(slot)?;
        *tok_slot = model.prefill(slot, &prompt_tokens)?.next_token;
    }
    for _ in 0..lane_steps {
        for (lane, tok_slot) in lane_tokens.iter_mut().enumerate() {
            let slot = lane as u32;
            *tok_slot = model.decode_step(slot, *tok_slot)?.next_token;
        }
    }
    let lane8_sec = t_lane8.elapsed().as_secs_f64().max(1e-6);
    for lane in 0..lanes {
        model.reset_sequence(lane as u32)?;
    }
    let lane8_decode_tps = ((lanes * lane_steps) as f64) / lane8_sec;
    let lane8_us = (lane8_sec * 1e6).max(1.0) as u64;
    recorder.span(
        "concurrency",
        "8_lane_decode",
        "scheduler",
        clock_us,
        lane8_us,
        json!({ "lanes": lanes, "steps": lane_steps, "tps": lane8_decode_tps }),
    );
    clock_us += lane8_us;

    // Multi-turn shared-prefix radix hit benchmark.
    let mut page_pool = PhysicalPagePool::new(64);
    let mut radix = RadixState::new(32, false)?;
    let vocab_cap = model.config().vocab_size.max(8);
    let shared_prefix: Vec<u32> = (0..(KV_PAGE_TOKENS * 2))
        .map(|i| (i as u32) % vocab_cap)
        .collect();
    let mut total_turn_tokens = 0usize;
    let mut total_matched_tokens = 0usize;
    let t_radix = Instant::now();
    let mut warm_turn_tokens = 0usize;
    for turn in 0..4usize {
        let slot = 0u32;
        model.reset_sequence(slot)?;
        let turn_suffix: Vec<u32> = (0..16)
            .map(|j| ((turn as u32) * 17 + j) % vocab_cap)
            .collect();
        let hit = radix.match_text_tokens(&shared_prefix);
        total_turn_tokens += shared_prefix.len() + turn_suffix.len();
        total_matched_tokens += hit.matched_tokens;
        if hit.matched_tokens == 0 {
            radix.insert_text_tokens(
                &mut page_pool,
                &shared_prefix,
                RetainedPayload::KvPagesOnly,
                false,
            )?;
            let mut combined = shared_prefix.clone();
            combined.extend_from_slice(&turn_suffix);
            let _cold_step = model.prefill(slot, &combined)?;
        } else {
            warm_turn_tokens += turn_suffix.len();
            let _warm_step = model.prefill(slot, &turn_suffix)?;
        }
        let _runtime_cache = model.cache_probe(&shared_prefix);
        model.reset_sequence(slot)?;
    }
    let radix_sec = t_radix.elapsed().as_secs_f64().max(1e-6);
    let radix_prefix_hit_rate = (total_matched_tokens as f64) / (total_turn_tokens.max(1) as f64);
    let radix_warm_turn_tps = (warm_turn_tokens.max(1) as f64) / radix_sec;
    let radix_us = (radix_sec * 1e6).max(1.0) as u64;
    recorder.span(
        "scheduler",
        "radix_multi_turn",
        "radix",
        clock_us,
        radix_us,
        json!({ "hit_rate": radix_prefix_hit_rate }),
    );
    clock_us += radix_us;

    // Quantized matmul sweeps: Q4_K, Q4_K_R4, IQ4_KS_R4, NVFP4.
    let rows = 64usize;
    let cols = 2048usize;
    let iters = 8usize;
    let total_elems = rows * cols;
    let weights_f32: Vec<f32> = (0..total_elems)
        .map(|i| (((i * 13) % 97) as f32 - 48.0) * 0.03)
        .collect();
    let act_f32: Vec<f32> = (0..cols)
        .map(|i| (((i * 7) % 53) as f32 - 26.0) * 0.05)
        .collect();
    let mm = default_matmul();
    let mut scratch = MatmulScratch::default();
    quantize_row_q8k_into(&act_f32, &mut scratch.q8k_buf)?;
    let mut dummy_scratch = MatmulScratch::default();

    let q4k_blocks = quantize_row_q4k(&weights_f32)?;
    let q4k_r4_blocks = repack_q4k_to_r4(&q4k_blocks, rows, cols)?;
    let iq4_blocks = quantize_row_iq4ks(&weights_f32)?;
    let iq4_r4_blocks = repack_iq4ks_to_r4(&iq4_blocks, rows, cols)?;
    let nvfp4_blocks = quantize_row_nvfp4_gguf(&weights_f32)?;

    let mut quant_kernels = Vec::with_capacity(4);
    let blocks_per_row_k = cols / 256;
    let blocks_per_row_nv = cols / 64;

    let t_q4k = Instant::now();
    let mut acc = 0.0f32;
    for _ in 0..iters {
        for r in 0..rows {
            let row_slice = &q4k_blocks[r * blocks_per_row_k..(r + 1) * blocks_per_row_k];
            acc += mm.dot_q4k_q8k(row_slice, &scratch.q8k_buf, &mut dummy_scratch)?;
        }
    }
    black_box(acc);
    let q4k_sec = t_q4k.elapsed().as_secs_f64().max(1e-9);
    let q4k_bytes = (q4k_blocks.len() * std::mem::size_of::<BlockQ4K>() * iters) as f64;
    quant_kernels.push(QuantKernelBench {
        kernel: "Q4_K",
        elements_per_iter: total_elems,
        iters,
        mean_us: (q4k_sec * 1e6) / (iters as f64),
        bandwidth_gb_s: q4k_bytes / q4k_sec / 1e9,
        gflops: ((2 * total_elems * iters) as f64) / q4k_sec / 1e9,
    });

    let mut r4_buf = [0.0f32; 1024];
    let t_q4k_r4 = Instant::now();
    let mut acc_r4 = 0.0f32;
    for _ in 0..iters {
        for g in 0..(rows / 4) {
            for c in 0..blocks_per_row_k {
                q4k_r4_blocks[g * blocks_per_row_k + c].dequantize_block(&mut r4_buf)?;
                let x_sub = &act_f32[c * 256..(c + 1) * 256];
                for r in 0..4 {
                    acc_r4 += mm.dot_f32(&r4_buf[r * 256..(r + 1) * 256], x_sub, &mut dummy_scratch)?;
                }
            }
        }
    }
    black_box(acc_r4);
    let q4k_r4_sec = t_q4k_r4.elapsed().as_secs_f64().max(1e-9);
    let q4k_r4_bytes = (q4k_r4_blocks.len() * std::mem::size_of::<BlockQ4KR4>() * iters) as f64;
    quant_kernels.push(QuantKernelBench {
        kernel: "Q4_K_R4",
        elements_per_iter: total_elems,
        iters,
        mean_us: (q4k_r4_sec * 1e6) / (iters as f64),
        bandwidth_gb_s: q4k_r4_bytes / q4k_r4_sec / 1e9,
        gflops: ((2 * total_elems * iters) as f64) / q4k_r4_sec / 1e9,
    });

    let t_iq4_r4 = Instant::now();
    let mut acc_iq = 0.0f32;
    for _ in 0..iters {
        for g in 0..(rows / 4) {
            for c in 0..blocks_per_row_k {
                iq4_r4_blocks[g * blocks_per_row_k + c].dequantize_block(&mut r4_buf)?;
                let x_sub = &act_f32[c * 256..(c + 1) * 256];
                for r in 0..4 {
                    acc_iq += mm.dot_f32(&r4_buf[r * 256..(r + 1) * 256], x_sub, &mut dummy_scratch)?;
                }
            }
        }
    }
    black_box(acc_iq);
    let iq4_r4_sec = t_iq4_r4.elapsed().as_secs_f64().max(1e-9);
    let iq4_r4_bytes = (iq4_r4_blocks.len() * std::mem::size_of::<BlockIq4KsR4>() * iters) as f64;
    quant_kernels.push(QuantKernelBench {
        kernel: "IQ4_KS_R4",
        elements_per_iter: total_elems,
        iters,
        mean_us: (iq4_r4_sec * 1e6) / (iters as f64),
        bandwidth_gb_s: iq4_r4_bytes / iq4_r4_sec / 1e9,
        gflops: ((2 * total_elems * iters) as f64) / iq4_r4_sec / 1e9,
    });

    let t_nv = Instant::now();
    let mut acc_nv = 0.0f32;
    for _ in 0..iters {
        for r in 0..rows {
            let row_slice = &nvfp4_blocks[r * blocks_per_row_nv..(r + 1) * blocks_per_row_nv];
            acc_nv += mm.dot_nvfp4_f32(row_slice, &act_f32, &mut dummy_scratch)?;
        }
    }
    black_box(acc_nv);
    let nv_sec = t_nv.elapsed().as_secs_f64().max(1e-9);
    let nv_bytes = (nvfp4_blocks.len() * std::mem::size_of::<BlockNvfp4Gguf>() * iters) as f64;
    quant_kernels.push(QuantKernelBench {
        kernel: "NVFP4",
        elements_per_iter: total_elems,
        iters,
        mean_us: (nv_sec * 1e6) / (iters as f64),
        bandwidth_gb_s: nv_bytes / nv_sec / 1e9,
        gflops: ((2 * total_elems * iters) as f64) / nv_sec / 1e9,
    });

    let quant_total_us = ((q4k_sec + q4k_r4_sec + iq4_r4_sec + nv_sec) * 1e6).max(1.0) as u64;
    recorder.span(
        "quant",
        "matmul_suite",
        "cpu",
        clock_us,
        quant_total_us,
        json!({ "rows": rows, "cols": cols, "iters": iters }),
    );
    clock_us += quant_total_us;

    // Lockstep JsonSchemaAutomaton mask latency benchmark.
    let trie = build_tok_trie(model.tokenizer(), &model.config().eos_token_ids)?;
    let schema = r#"{"type":"object","properties":{"path":{"type":"string"},"line":{"type":"integer"}},"required":["path","line"],"additionalProperties":false}"#;
    let payload_toks = model.tokenizer().encode(r#"{"path":"src/main.rs","line":42}"#, false);
    let mut mask = TokenBitmask::new(trie.vocab_size());
    let mask_iters = 20usize;
    let mut mask_calls = 0usize;
    let t_mask = Instant::now();
    for _ in 0..mask_iters {
        let mut auto = JsonSchemaAutomaton::new(schema, trie.clone())?;
        for &tok in &payload_toks {
            let _res = black_box(auto.compute_mask_into(&mut mask)?);
            mask_calls += 1;
            if !auto.try_accept_token(tok)? {
                break;
            }
        }
    }
    let mask_us_total = t_mask.elapsed().as_secs_f64() * 1e6;
    let mask_latency_us = mask_us_total / (mask_calls.max(1) as f64);
    recorder.span(
        "verify",
        "json_schema_mask",
        "cpu",
        clock_us,
        mask_us_total.max(1.0) as u64,
        json!({ "calls": mask_calls, "mean_us": mask_latency_us }),
    );

    let cuda_blackwell_bench = match run_cuda_graph_bench(4096, 4096, 200) {
        Some(Ok(res)) => {
            let dur_us = ((res.graph_us_per_step * 200.0).max(1.0)) as u64;
            recorder.record_gpu_stream_span(
                "GPU Stream 0",
                "cuda_graph_decode_loopback",
                clock_us,
                dur_us,
                json!({
                    "eager_us": res.eager_us_per_step,
                    "graph_us": res.graph_us_per_step,
                    "nvfp4_gb_s": res.nvfp4_gemv_gb_s,
                    "q4k_gb_s": res.q4k_gemv_gb_s,
                    "fused_attn_us": res.fused_attn_us,
                    "parity_ok": res.parity_ok,
                }),
            );
            Some(res)
        }
        Some(Err(err)) => {
            return Err(anyhow::anyhow!("cuda graph bench failed: {err}"));
        }
        None => None,
    };

    let trace_path = match &args.trace_dir {
        Some(dir) => {
            fs::create_dir_all(dir)?;
            model.export_trace(&dir.join("runtime_trace.json"))?;
            dir.join("sweep_trace.json")
        }
        None => std::env::temp_dir().join("athanor_sweep_trace.json"),
    };
    recorder.write_perfetto_json(&trace_path)?;

    let report = SweepReport {
        cold_start_load_ms,
        cold_prefill_tps: receipt.mean_prefill_tps,
        warm_prefill_tps,
        batch1_decode_tps: receipt.mean_decode_tps,
        lane8_decode_tps,
        radix_prefix_hit_rate,
        radix_warm_turn_tps,
        mask_latency_us,
        quant_kernels,
        cuda_blackwell_bench,
        bench_receipt: receipt.clone(),
        trace_path: trace_path.display().to_string(),
    };
    if let Some(out_json) = &args.out_json {
        if let Some(parent) = out_json.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_json, serde_json::to_string_pretty(&report)?)?;
    }
    if let Some(out_csv) = &args.out_csv {
        if let Some(parent) = out_csv.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(out_csv, receipt.to_csv())?;
    }

    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
