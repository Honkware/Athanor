use athanor_quant::msl::{
    MslAttnParams, MslEmbedParams, MslLinearParams, MslLmHeadParams, MslNormParams,
    MslQkNormRopeParams, MslQwen4EmbedParams, MslQwen4GdnConvParams, MslQwen4GdnOutNormParams,
    MslQwen4GdnRecParams, MslQwen4GrDownParams, MslQwen4GrInjectParams, MslQwen4GrNormParams,
    MslQwen4GrUpParams, MslQwen4PleConvParams, MslQwen4PleDequantParams, MslQwen4PleGateParams,
    MslQwen4QsaAttnParams, MslQwen4QsaIdxParams, MslQwen4QsaMergeParams, MslQwen4QsaPrepParams,
    MslQwen4QsaTopkParams, MslSoftcapParams, build_all_qwen4_msl_modules,
    build_all_unified_msl_modules,
};
use athanor_quant::{MetalContext, MtlSize};
use athanor_runtime::metal::{
    MetalKernels, Qwen4MetalKernels, quantize_bf16_to_fp8_host, quantize_bf16_to_nvfp4_host,
};
use athanor_verify::kernel_check::CellTracker;

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

#[inline]
fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn lcg_next(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let top = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    top * 2.0 - 1.0
}

fn make_bf16_vec(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| f32_to_bf16_bits(lcg_next(&mut s) * scale))
        .collect()
}

fn make_f32_vec(len: usize, seed: u64, scale: f32, bias: f32) -> Vec<f32> {
    let mut s = seed ^ 0xA24B_AED4_963E_E407;
    (0..len)
        .map(|_| lcg_next(&mut s) * scale + bias)
        .collect()
}

fn cosine_f64(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na <= 0.0 || nb <= 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn compare_vectors(label: &str, got: &[f32], expected: &[f32], min_cos: f64, max_allowed_abs: Option<f32>) -> Result<(), String> {
    if got.len() != expected.len() {
        return Err(format!("{label}: length mismatch ({} vs {})", got.len(), expected.len()));
    }
    let mut max_abs = 0.0f32;
    for (&g, &e) in got.iter().zip(expected) {
        if !g.is_finite() {
            return Err(format!("{label}: non-finite GPU output {g}"));
        }
        max_abs = max_abs.max((g - e).abs());
    }
    let cos = cosine_f64(got, expected);
    if cos < min_cos {
        return Err(format!("{label}: cosine {cos:.6} < {min_cos:.6} (max_abs={max_abs:.5})"));
    }
    if let Some(limit) = max_allowed_abs
        && max_abs > limit
    {
        return Err(format!("{label}: max_abs {max_abs:.5} > {limit:.5} (cos={cos:.6})"));
    }
    Ok(())
}

fn check_balanced_delimiters(src: &str, name: &str) -> Result<(), String> {
    let mut braces = 0isize;
    let mut parens = 0isize;
    for ch in src.chars() {
        match ch {
            '{' => braces += 1,
            '}' => {
                braces -= 1;
                if braces < 0 {
                    return Err(format!("{name}: unmatched closing brace"));
                }
            }
            '(' => parens += 1,
            ')' => {
                parens -= 1;
                if parens < 0 {
                    return Err(format!("{name}: unmatched closing paren"));
                }
            }
            _ => {}
        }
    }
    if braces != 0 || parens != 0 {
        return Err(format!("{name}: unbalanced delimiters (braces={braces}, parens={parens})"));
    }
    Ok(())
}

pub fn run_metal_checks(
    tracker: &mut CellTracker,
    matches_filter: &dyn Fn(&str) -> bool,
    has_metal_driver: bool,
) -> anyhow::Result<()> {
    if matches_filter("msl.static_oracle") {
        tracker.run_cell("msl.static_oracle", cell_msl_static_oracle)?;
    }

    if has_metal_driver {
        if matches_filter("metal.shader_compile_all") {
            tracker.run_cell("metal.shader_compile_all", cell_shader_compile_all)?;
        }
        if matches_filter("metal.linear_parity") {
            tracker.run_cell("metal.linear_parity", cell_linear_parity)?;
        }
        if matches_filter("metal.transformer_parity") {
            tracker.run_cell("metal.transformer_parity", cell_transformer_parity)?;
        }
        if matches_filter("metal.qwen4_parity") {
            tracker.run_cell("metal.qwen4_parity", cell_qwen4_parity)?;
        }
    }

    Ok(())
}

fn cell_msl_static_oracle() -> Result<(), String> {
    let modules = build_all_unified_msl_modules();
    if modules.len() != 3 {
        return Err(format!("expected 3 unified MSL modules, got {}", modules.len()));
    }
    let expected = [
        (
            "msl_linear",
            [
                "gemv_bf16",
                "linear_bf16",
                "gemv_fp8",
                "linear_fp8",
                "gemv_nvfp4",
                "gemv_nvfp4_had",
                "linear_nvfp4",
            ]
            .as_slice(),
        ),
        (
            "msl_transformer",
            [
                "embed_gather_scaled_bf16",
                "rmsnorm_bf16",
                "residual_add_rmsnorm_bf16",
                "post_norm_residual_pre_norm_bf16",
                "qk_norm_rope_paged_kv_append",
                "paged_gqa_flash_decode",
                "paged_gqa_prefill_causal",
                "logit_softcap_f32",
                "mul_sigmoid_inplace_bf16",
                "hadamard16_bf16",
            ]
            .as_slice(),
        ),
        (
            "msl_moe_lmhead",
            [
                "moe_route_and_shared_gate",
                "moe_up_act_bf16",
                "moe_up_act_fp8",
                "moe_up_act_nvfp4",
                "moe_down_combine_bf16",
                "moe_down_combine_fp8",
                "moe_down_combine_nvfp4",
                "moe_reduce_bf16",
                "lm_head_logits_bf16",
                "lm_head_logits_fp8",
                "lm_head_logits_nvfp4",
                "lm_head_topk_stage1_bf16",
                "lm_head_topk_stage1_fp8",
                "lm_head_topk_stage1_nvfp4",
                "lm_head_topk_reduce",
            ]
            .as_slice(),
        ),
    ];

    let mut total_kernels = 0usize;
    for ((mod_name, src), (exp_name, kernels)) in modules.iter().zip(expected.iter()) {
        if mod_name != exp_name {
            return Err(format!("unexpected MSL module name {mod_name}, expected {exp_name}"));
        }
        if src.is_empty() {
            return Err(format!("empty MSL module {mod_name}"));
        }
        if !src.contains("#include <metal_stdlib>") || !src.contains("using namespace metal;") {
            return Err(format!("{mod_name}: missing Metal stdlib header"));
        }
        for forbidden in ["bfloat", "INFINITY", "isnan(", "div_ceil"] {
            if src.contains(forbidden) {
                return Err(format!("{mod_name}: contains forbidden token `{forbidden}`"));
            }
        }
        check_balanced_delimiters(src, mod_name)?;
        for &kernel in *kernels {
            let decl = format!("kernel void {kernel}(");
            if !src.contains(&decl) {
                return Err(format!("{mod_name}: missing `{decl}`"));
            }
            total_kernels += 1;
        }
    }
    if total_kernels != 32 {
        return Err(format!("expected 32 MSL kernels, verified {total_kernels}"));
    }

    let qwen4_modules = build_all_qwen4_msl_modules();
    if qwen4_modules.len() != 4 {
        return Err(format!("expected 4 Qwen4 MSL modules, got {}", qwen4_modules.len()));
    }
    let mut qwen4_total_kernels = 0usize;
    for (name, src) in &qwen4_modules {
        check_balanced_delimiters(src, name)?;
        for forbidden in ["bfloat", "INFINITY", "isnan(", "div_ceil"] {
            if src.contains(forbidden) {
                return Err(format!("Qwen4 MSL module `{name}` contains forbidden `{forbidden}`"));
            }
        }
        qwen4_total_kernels += src.matches("kernel void ").count();
    }
    if qwen4_total_kernels != 51 {
        return Err(format!(
            "expected 51 total Qwen4 MSL kernels, verified {qwen4_total_kernels}"
        ));
    }
    Ok(())
}

fn cell_shader_compile_all() -> Result<(), String> {
    let ctx = MetalContext::open(0).map_err(|e| e.to_string())?;
    MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;
    Qwen4MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;
    Ok(())
}

fn cpu_linear_ref(x: &[f32], w: &[f32], t_count: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t_count * rows];
    for t in 0..t_count {
        let xr = &x[t * cols..(t + 1) * cols];
        for r in 0..rows {
            let wr = &w[r * cols..(r + 1) * cols];
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += xr[c] * wr[c];
            }
            out[t * rows + r] = acc;
        }
    }
    out
}

fn cell_linear_parity() -> Result<(), String> {
    let ctx = MetalContext::open(0).map_err(|e| e.to_string())?;
    let kernels = MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;

    let rows = 64usize;
    let cols = 256usize;
    let t_max = 4usize;

    let x_bf16 = make_bf16_vec(t_max * cols, 101, 0.25);
    let w_bf16 = make_bf16_vec(rows * cols, 202, 0.2);
    let w_gated_bf16 = make_bf16_vec(2 * rows * cols, 303, 0.2);

    let x_f32: Vec<f32> = x_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    let w_f32: Vec<f32> = w_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    let w_gated_f32: Vec<f32> = w_gated_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();

    let x_dev = ctx.upload_pod(&x_bf16).map_err(|e| e.to_string())?;
    let w_dev = ctx.upload_pod(&w_bf16).map_err(|e| e.to_string())?;
    let w_gated_dev = ctx.upload_pod(&w_gated_bf16).map_err(|e| e.to_string())?;
    let out_bf16 = ctx.alloc_zeroed(t_max * rows * 2).map_err(|e| e.to_string())?;
    let out_f32 = ctx.alloc_zeroed(t_max * rows * 4).map_err(|e| e.to_string())?;
    let tg = MtlSize::new(256, 1, 1);

    let ref_t1 = cpu_linear_ref(&x_f32, &w_f32, 1, rows, cols);
    let ref_t4 = cpu_linear_ref(&x_f32, &w_f32, t_max, rows, cols);

    // BF16 gemv (T=1), linear (T=4), f32 epilogue (epilogue=1), and SiLU gated pair (epilogue=2).
    {
        let p_t1 = MslLinearParams {
            t_count: 1,
            rows: rows as u32,
            cols: cols as u32,
            epilogue: 0,
            use_hadamard: 0,
            _pad0: 0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.gemv_bf16);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &w_dev, 0);
            enc.set_buffer(2, &out_bf16, 0);
            enc.set_buffer(3, &out_f32, 0);
            enc.set_bytes(4, &p_t1);
            enc.dispatch_threadgroups(MtlSize::grid_1d(rows.div_ceil(8)), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_b = vec![0u16; rows];
        out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors("gemv_bf16", &got, &ref_t1, 0.9999, Some(0.05))?;

        let p_t4 = MslLinearParams {
            t_count: t_max as u32,
            rows: rows as u32,
            cols: cols as u32,
            epilogue: 0,
            use_hadamard: 0,
            _pad0: 0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.linear_bf16);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &w_dev, 0);
            enc.set_buffer(2, &out_bf16, 0);
            enc.set_buffer(3, &out_f32, 0);
            enc.set_bytes(4, &p_t4);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(8), t_max.div_ceil(8)), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_b = vec![0u16; t_max * rows];
        out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors("linear_bf16", &got, &ref_t4, 0.9999, Some(0.05))?;

        let p_f32 = MslLinearParams { epilogue: 1, ..p_t4 };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.linear_bf16);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &w_dev, 0);
            enc.set_buffer(2, &out_bf16, 0);
            enc.set_buffer(3, &out_f32, 0);
            enc.set_bytes(4, &p_f32);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(8), t_max.div_ceil(8)), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_f32 = vec![0.0f32; t_max * rows];
        out_f32.read_pod(0, &mut got_f32).map_err(|e| e.to_string())?;
        compare_vectors("linear_bf16_epilogue1", &got_f32, &ref_t4, 0.9999, Some(0.05))?;

        let p_silu = MslLinearParams { epilogue: 2, ..p_t4 };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.linear_bf16);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &w_gated_dev, 0);
            enc.set_buffer(2, &out_bf16, 0);
            enc.set_buffer(3, &out_f32, 0);
            enc.set_bytes(4, &p_silu);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(8), t_max.div_ceil(8)), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_b = vec![0u16; t_max * rows];
        out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let mut ref_silu = vec![0.0f32; t_max * rows];
        for t in 0..t_max {
            let xr = &x_f32[t * cols..(t + 1) * cols];
            for r in 0..rows {
                let wr_gate = &w_gated_f32[r * cols..(r + 1) * cols];
                let wr_up = &w_gated_f32[(r + rows) * cols..(r + rows + 1) * cols];
                let mut g_acc = 0.0f32;
                let mut u_acc = 0.0f32;
                for c in 0..cols {
                    g_acc += xr[c] * wr_gate[c];
                    u_acc += xr[c] * wr_up[c];
                }
                let silu = g_acc / (1.0 + (-g_acc).exp());
                ref_silu[t * rows + r] = silu * u_acc;
            }
        }
        compare_vectors("linear_bf16_epilogue2_silu", &got, &ref_silu, 0.9999, Some(0.05))?;
    }

    // FP8 gemv + linear.
    {
        let (w_fp8, scales_fp8) = quantize_bf16_to_fp8_host(&w_bf16, rows, cols);
        let w_fp8_dev = ctx.upload_bytes(&w_fp8).map_err(|e| e.to_string())?;
        let s_fp8_dev = ctx.upload_pod(&scales_fp8).map_err(|e| e.to_string())?;

        let p_t1 = MslLinearParams {
            t_count: 1,
            rows: rows as u32,
            cols: cols as u32,
            epilogue: 0,
            use_hadamard: 0,
            _pad0: 0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.gemv_fp8);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &w_fp8_dev, 0);
            enc.set_buffer(2, &s_fp8_dev, 0);
            enc.set_buffer(3, &out_bf16, 0);
            enc.set_buffer(4, &out_f32, 0);
            enc.set_bytes(5, &p_t1);
            enc.dispatch_threadgroups(MtlSize::grid_1d(rows.div_ceil(8)), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_b = vec![0u16; rows];
        out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors("gemv_fp8", &got, &ref_t1, 0.995, None)?;

        let p_t4 = MslLinearParams { t_count: t_max as u32, ..p_t1 };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.linear_fp8);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &w_fp8_dev, 0);
            enc.set_buffer(2, &s_fp8_dev, 0);
            enc.set_buffer(3, &out_bf16, 0);
            enc.set_buffer(4, &out_f32, 0);
            enc.set_bytes(5, &p_t4);
            enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(8), t_max.div_ceil(8)), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_b = vec![0u16; t_max * rows];
        out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors("linear_fp8", &got, &ref_t4, 0.995, None)?;
    }

    // NVFP4 gemv (pre-Hadamard + fallback had + non-Hadamard + gated tail) + linear (with Hadamard).
    let x_had_dev = ctx.alloc_zeroed(cols * 2).map_err(|e| e.to_string())?;
    let tg_nv = MtlSize::grid_1d(128);
    for use_had in [true, false] {
        let (packed, scales, scale2) = quantize_bf16_to_nvfp4_host(&w_bf16, rows, cols, use_had);
        let p_dev = ctx.upload_bytes(&packed).map_err(|e| e.to_string())?;
        let s_dev = ctx.upload_bytes(&scales).map_err(|e| e.to_string())?;
        let s2_dev = ctx.upload_pod(&[scale2]).map_err(|e| e.to_string())?;
        let had_u = u32::from(use_had);

        let p_t1 = MslLinearParams {
            t_count: 1,
            rows: rows as u32,
            cols: cols as u32,
            epilogue: 0,
            use_hadamard: had_u,
            _pad0: 0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            if use_had {
                let hp = MslSoftcapParams {
                    n: cols as u32,
                    softcap: 0.0,
                };
                enc.set_pipeline(&kernels.hadamard16_bf16);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &x_had_dev, 0);
                enc.set_bytes(2, &hp);
                enc.dispatch_threadgroups(MtlSize::grid_1d((cols / 16).div_ceil(256)), tg);
            }
            let p_nohad = MslLinearParams { use_hadamard: 0, ..p_t1 };
            enc.set_pipeline(&kernels.gemv_nvfp4);
            enc.set_buffer(0, if use_had { &x_had_dev } else { &x_dev }, 0);
            enc.set_buffer(1, &p_dev, 0);
            enc.set_buffer(2, &s_dev, 0);
            enc.set_buffer(3, &s2_dev, 0);
            enc.set_buffer(4, &out_bf16, 0);
            enc.set_buffer(5, &out_f32, 0);
            enc.set_bytes(6, &p_nohad);
            enc.dispatch_threadgroups(MtlSize::grid_1d(rows.div_ceil(8)), tg_nv);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_b = vec![0u16; rows];
        out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors(
            if use_had { "gemv_nvfp4_prehad" } else { "gemv_nvfp4_nohad" },
            &got,
            &ref_t1,
            0.97,
            None,
        )?;

        if use_had {
            let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
            {
                let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                enc.set_pipeline(&kernels.gemv_nvfp4_had);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &p_dev, 0);
                enc.set_buffer(2, &s_dev, 0);
                enc.set_buffer(3, &s2_dev, 0);
                enc.set_buffer(4, &out_bf16, 0);
                enc.set_buffer(5, &out_f32, 0);
                enc.set_bytes(6, &p_t1);
                enc.dispatch_threadgroups(MtlSize::grid_1d(rows.div_ceil(8)), tg_nv);
                enc.end();
            }
            cmd.commit_and_wait().map_err(|e| e.to_string())?;
            let mut got_b = vec![0u16; rows];
            out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
            let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
            compare_vectors("gemv_nvfp4_had", &got, &ref_t1, 0.97, None)?;

            let p_t4 = MslLinearParams { t_count: t_max as u32, ..p_t1 };
            let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
            {
                let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
                enc.set_pipeline(&kernels.linear_nvfp4);
                enc.set_buffer(0, &x_dev, 0);
                enc.set_buffer(1, &p_dev, 0);
                enc.set_buffer(2, &s_dev, 0);
                enc.set_buffer(3, &s2_dev, 0);
                enc.set_buffer(4, &out_bf16, 0);
                enc.set_buffer(5, &out_f32, 0);
                enc.set_bytes(6, &p_t4);
                enc.dispatch_threadgroups(MtlSize::grid_2d(rows.div_ceil(8), t_max.div_ceil(8)), tg);
                enc.end();
            }
            cmd.commit_and_wait().map_err(|e| e.to_string())?;
            let mut got_b = vec![0u16; t_max * rows];
            out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
            let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
            compare_vectors("linear_nvfp4_had", &got, &ref_t4, 0.97, None)?;
        }
    }

    // Exact E2M1 nibble-0..15 (incl +/-0.5) & gated tail-row check on gemv_nvfp4.
    {
        let nib_rows = 19usize;
        let nib_cols = 4096usize;
        let blks = nib_cols / 16;
        let x_nibs: Vec<u16> = (0..nib_cols)
            .map(|i| f32_to_bf16_bits(((i as f32) * 0.17).sin() * 0.002))
            .collect();
        let x_nibs_f: Vec<f32> = x_nibs.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let mut wp = vec![0u8; nib_rows * 2 * (nib_cols / 2)];
        let mut ws = vec![0u8; nib_rows * 2 * blks];
        const E2M1: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0,
            -6.0,
        ];
        let mut ref_lin = vec![0.0f32; nib_rows];
        for r in 0..(nib_rows * 2) {
            let mut row_acc = 0.0f32;
            for b in 0..blks {
                let mut lo = 0u32;
                let mut hi = 0u32;
                for i in 0..8 {
                    let n0 = (r + b * 3 + i) & 0xF;
                    let n1 = (r * 5 + b + i + 1) & 0xF;
                    lo |= (n0 as u32) << (i * 4);
                    hi |= (n1 as u32) << (i * 4);
                }
                if r == 0 && b == 0 {
                    lo = 0x7654_3210;
                    hi = 0xFEDC_BA98;
                }
                let sc = ((r * 7 + b * 11) % 127) as u8;
                let p_off = (r * blks + b) * 8;
                wp[p_off..p_off + 4].copy_from_slice(&lo.to_le_bytes());
                wp[p_off + 4..p_off + 8].copy_from_slice(&hi.to_le_bytes());
                ws[r * blks + b] = sc;
                let mut blk_acc = 0.0f32;
                for i in 0..8 {
                    blk_acc += E2M1[((lo >> (i * 4)) & 0xF) as usize] * x_nibs_f[b * 16 + i];
                    blk_acc += E2M1[((hi >> (i * 4)) & 0xF) as usize] * x_nibs_f[b * 16 + 8 + i];
                }
                row_acc += blk_acc * athanor_quant::blocks::UE4M3_LUT[(sc & 0x7F) as usize];
            }
            if r < nib_rows {
                ref_lin[r] = row_acc * 0.5;
            }
        }
        let xn_dev = ctx.upload_pod(&x_nibs).map_err(|e| e.to_string())?;
        let wp_dev = ctx.upload_bytes(&wp).map_err(|e| e.to_string())?;
        let ws_dev = ctx.upload_bytes(&ws).map_err(|e| e.to_string())?;
        let s2_dev = ctx.upload_pod(&[0.5f32, 0.5f32]).map_err(|e| e.to_string())?;
        let out_n = ctx.alloc_zeroed(nib_rows * 2).map_err(|e| e.to_string())?;
        let p_lin = MslLinearParams {
            t_count: 1,
            rows: nib_rows as u32,
            cols: nib_cols as u32,
            epilogue: 0,
            use_hadamard: 0,
            _pad0: 0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.gemv_nvfp4);
            enc.set_buffer(0, &xn_dev, 0);
            enc.set_buffer(1, &wp_dev, 0);
            enc.set_buffer(2, &ws_dev, 0);
            enc.set_buffer(3, &s2_dev, 0);
            enc.set_buffer(4, &out_n, 0);
            enc.set_buffer(5, &out_f32, 0);
            enc.set_bytes(6, &p_lin);
            enc.dispatch_threadgroups(MtlSize::grid_1d(nib_rows.div_ceil(8)), tg_nv);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_n = vec![0u16; nib_rows];
        out_n.read_pod(0, &mut got_n).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_n.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors("gemv_nvfp4_e2m1_tail", &got, &ref_lin, 0.99999, Some(0.25))?;

        let mut ref_gat = vec![0.0f32; nib_rows];
        for r in 0..nib_rows {
            let mut g_acc = 0.0f32;
            let mut u_acc = 0.0f32;
            for b in 0..blks {
                let mut g_blk = 0.0f32;
                let mut u_blk = 0.0f32;
                let gp = (r * blks + b) * 8;
                let up = ((r + nib_rows) * blks + b) * 8;
                for i in 0..8 {
                    let gb = wp[gp + i];
                    let ub = wp[up + i];
                    g_blk += E2M1[(gb & 0xF) as usize] * x_nibs_f[b * 16 + i * 2]
                        + E2M1[(gb >> 4) as usize] * x_nibs_f[b * 16 + i * 2 + 1];
                    u_blk += E2M1[(ub & 0xF) as usize] * x_nibs_f[b * 16 + i * 2]
                        + E2M1[(ub >> 4) as usize] * x_nibs_f[b * 16 + i * 2 + 1];
                }
                g_acc += g_blk * athanor_quant::blocks::UE4M3_LUT[(ws[r * blks + b] & 0x7F) as usize];
                u_acc += u_blk
                    * athanor_quant::blocks::UE4M3_LUT[(ws[(r + nib_rows) * blks + b] & 0x7F) as usize];
            }
            let gv = g_acc * 0.5;
            let uv = u_acc * 0.5;
            ref_gat[r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
        let p_gat = MslLinearParams { epilogue: 2, ..p_lin };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.gemv_nvfp4);
            enc.set_buffer(0, &xn_dev, 0);
            enc.set_buffer(1, &wp_dev, 0);
            enc.set_buffer(2, &ws_dev, 0);
            enc.set_buffer(3, &s2_dev, 0);
            enc.set_buffer(4, &out_n, 0);
            enc.set_buffer(5, &out_f32, 0);
            enc.set_bytes(6, &p_gat);
            enc.dispatch_threadgroups(MtlSize::grid_1d(nib_rows.div_ceil(4)), tg_nv);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        out_n.read_pod(0, &mut got_n).map_err(|e| e.to_string())?;
        let got_g: Vec<f32> = got_n.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors("gemv_nvfp4_e2m1_gated_tail", &got_g, &ref_gat, 0.99999, Some(0.25))?;
    }

    Ok(())
}

fn cpu_rmsnorm_rows(x: &[f32], weight: &[f32], t_count: usize, h_dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; t_count * h_dim];
    for t in 0..t_count {
        let xr = &x[t * h_dim..(t + 1) * h_dim];
        let mut sq = 0.0f32;
        for &v in xr {
            sq += v * v;
        }
        let inv_rms = 1.0 / (sq / (h_dim as f32) + eps).sqrt();
        for d in 0..h_dim {
            out[t * h_dim + d] = xr[d] * inv_rms * weight[d];
        }
    }
    out
}

fn cpu_apply_neox_rope_and_norm(
    head_vecs: &mut [f32],
    norm_w: &[f32],
    inv_freq: &[f32],
    t_count: usize,
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos_start: usize,
    eps: f32,
) {
    let half_rot = rotary_dim / 2;
    for t in 0..t_count {
        let pos = (pos_start + t) as f32;
        for h in 0..heads {
            let base = (t * heads + h) * head_dim;
            let vec = &mut head_vecs[base..base + head_dim];
            let mut sq = 0.0f32;
            for &v in vec.iter() {
                sq += v * v;
            }
            let inv_rms = 1.0 / (sq / (head_dim as f32) + eps).sqrt();
            for d in 0..head_dim {
                vec[d] = vec[d] * inv_rms * norm_w[d];
            }
            for i in 0..half_rot {
                let angle = pos * inv_freq[i];
                let (sn, cs) = angle.sin_cos();
                let x0 = vec[i];
                let x1 = vec[i + half_rot];
                vec[i] = x0 * cs - x1 * sn;
                vec[i + half_rot] = x0 * sn + x1 * cs;
            }
        }
    }
}

fn cell_transformer_parity() -> Result<(), String> {
    let ctx = MetalContext::open(0).map_err(|e| e.to_string())?;
    let kernels = MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;
    let tg = MtlSize::new(256, 1, 1);

    let num_heads = 4usize;
    let num_kv_heads = 2usize;
    let head_dim = 64usize;
    let rotary_dim = 64usize;
    let hidden = num_heads * head_dim;
    let vocab = 256usize;
    let t_prefill = 4usize;
    let eps = 1e-6f32;
    let scale = 1.0 / (head_dim as f32).sqrt();

    // 1. Embedding gather + RMSNorm.
    let tokens_pre: [u32; 4] = [3, 17, 42, 9];
    let embed_bf16 = make_bf16_vec(vocab * hidden, 501, 0.3);
    let norm_w = make_f32_vec(hidden, 502, 0.2, 1.0);
    let embed_scale = 1.25f32;

    let tok_dev = ctx.upload_pod(&tokens_pre).map_err(|e| e.to_string())?;
    let embed_dev = ctx.upload_pod(&embed_bf16).map_err(|e| e.to_string())?;
    let norm_w_dev = ctx.upload_pod(&norm_w).map_err(|e| e.to_string())?;
    let x_res_dev = ctx.alloc_zeroed(t_prefill * hidden * 2).map_err(|e| e.to_string())?;
    let x_norm_dev = ctx.alloc_zeroed(t_prefill * hidden * 2).map_err(|e| e.to_string())?;

    {
        let embed_p = MslEmbedParams {
            t_count: t_prefill as u32,
            h_dim: hidden as u32,
            vocab_size: vocab as u32,
            _pad0: 0,
            scale: embed_scale,
        };
        let norm_p = MslNormParams {
            t_count: t_prefill as u32,
            h_dim: hidden as u32,
            has_weight: 1,
            has_next: 0,
            has_next_weight: 0,
            eps,
            add_one: 0.0,
            layer_scalar: 1.0,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.embed_gather_scaled_bf16);
            enc.set_buffer(0, &tok_dev, 0);
            enc.set_buffer(1, &embed_dev, 0);
            enc.set_buffer(2, &x_res_dev, 0);
            enc.set_bytes(3, &embed_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(hidden.div_ceil(256), t_prefill), tg);

            enc.set_pipeline(&kernels.rmsnorm_bf16);
            enc.set_buffer(0, &x_res_dev, 0);
            enc.set_buffer(1, &norm_w_dev, 0);
            enc.set_buffer(2, &x_norm_dev, 0);
            enc.set_bytes(3, &norm_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(t_prefill), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
    }

    let mut x_res_ref = vec![0.0f32; t_prefill * hidden];
    for (t, &tok) in tokens_pre.iter().enumerate() {
        let base = (tok as usize) * hidden;
        for d in 0..hidden {
            x_res_ref[t * hidden + d] = bf16_bits_to_f32(embed_bf16[base + d]) * embed_scale;
        }
    }
    let x_norm_ref = cpu_rmsnorm_rows(&x_res_ref, &norm_w, t_prefill, hidden, eps);

    let mut norm_got_b = vec![0u16; t_prefill * hidden];
    x_norm_dev.read_pod(0, &mut norm_got_b).map_err(|e| e.to_string())?;
    let norm_got: Vec<f32> = norm_got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    compare_vectors("embed+rmsnorm_bf16", &norm_got, &x_norm_ref, 0.999, Some(0.05))?;

    // 2. QK-norm + NeoX RoPE + Paged GQA prefill causal (T=4) + flash decode (T=1, pos=4).
    let q_pre_bf16 = make_bf16_vec(t_prefill * num_heads * head_dim, 601, 0.35);
    let k_pre_bf16 = make_bf16_vec(t_prefill * num_kv_heads * head_dim, 602, 0.35);
    let v_pre_bf16 = make_bf16_vec(t_prefill * num_kv_heads * head_dim, 603, 0.35);
    let q_dec_bf16 = make_bf16_vec(num_heads * head_dim, 604, 0.35);
    let k_dec_bf16 = make_bf16_vec(num_kv_heads * head_dim, 605, 0.35);
    let v_dec_bf16 = make_bf16_vec(num_kv_heads * head_dim, 606, 0.35);
    let q_norm_w = make_f32_vec(head_dim, 607, 0.2, 1.0);
    let k_norm_w = make_f32_vec(head_dim, 608, 0.2, 1.0);
    let inv_freq: Vec<f32> = (0..rotary_dim / 2)
        .map(|i| 1.0 / 10000.0f32.powf((2 * i) as f32 / (rotary_dim as f32)))
        .collect();

    let dummy = ctx.alloc_zeroed(16).map_err(|e| e.to_string())?;
    let q_buf = ctx.upload_pod(&q_pre_bf16).map_err(|e| e.to_string())?;
    let k_buf = ctx.upload_pod(&k_pre_bf16).map_err(|e| e.to_string())?;
    let v_buf = ctx.upload_pod(&v_pre_bf16).map_err(|e| e.to_string())?;
    let q_norm_dev = ctx.upload_pod(&q_norm_w).map_err(|e| e.to_string())?;
    let k_norm_dev = ctx.upload_pod(&k_norm_w).map_err(|e| e.to_string())?;
    let inv_freq_dev = ctx.upload_pod(&inv_freq).map_err(|e| e.to_string())?;
    let pt_dev = ctx.upload_pod(&[0u32]).map_err(|e| e.to_string())?;
    let kv_pool_bytes = num_kv_heads * 64 * head_dim * 2;
    let k_pool = ctx.alloc_zeroed(kv_pool_bytes).map_err(|e| e.to_string())?;
    let v_pool = ctx.alloc_zeroed(kv_pool_bytes).map_err(|e| e.to_string())?;
    let attn_out = ctx.alloc_zeroed(t_prefill * hidden * 2).map_err(|e| e.to_string())?;

    {
        let qk_p = MslQkNormRopeParams {
            t_count: t_prefill as u32,
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            pos_start: 0,
            flags: 1,
            has_q_bias: 0,
            has_k_bias: 0,
            has_v_bias: 0,
            has_q_norm: 1,
            has_k_norm: 1,
            eps,
            add_one: 0.0,
        };
        let attn_p = MslAttnParams {
            t_count: t_prefill as u32,
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            pos_start: 0,
            sliding_window: 0,
            scale,
            softcap: 0.0,
        };
        let total_qk = num_heads + 2 * num_kv_heads;
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.qk_norm_rope_paged_kv_append);
            enc.set_buffer(0, &q_buf, 0);
            enc.set_buffer(1, &k_buf, 0);
            enc.set_buffer(2, &v_buf, 0);
            enc.set_buffer(3, &dummy, 0);
            enc.set_buffer(4, &dummy, 0);
            enc.set_buffer(5, &dummy, 0);
            enc.set_buffer(6, &q_norm_dev, 0);
            enc.set_buffer(7, &k_norm_dev, 0);
            enc.set_buffer(8, &inv_freq_dev, 0);
            enc.set_buffer(9, &pt_dev, 0);
            enc.set_buffer(10, &k_pool, 0);
            enc.set_buffer(11, &v_pool, 0);
            enc.set_bytes(12, &qk_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(total_qk, t_prefill), tg);

            enc.set_pipeline(&kernels.paged_gqa_prefill_causal);
            enc.set_buffer(0, &q_buf, 0);
            enc.set_buffer(1, &k_pool, 0);
            enc.set_buffer(2, &v_pool, 0);
            enc.set_buffer(3, &pt_dev, 0);
            enc.set_buffer(4, &attn_out, 0);
            enc.set_bytes(5, &attn_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(num_heads, t_prefill), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
    }

    let mut q_all = q_pre_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect::<Vec<_>>();
    let mut k_all = k_pre_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect::<Vec<_>>();
    let mut v_all = v_pre_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect::<Vec<_>>();
    cpu_apply_neox_rope_and_norm(&mut q_all, &q_norm_w, &inv_freq, t_prefill, num_heads, head_dim, rotary_dim, 0, eps);
    cpu_apply_neox_rope_and_norm(&mut k_all, &k_norm_w, &inv_freq, t_prefill, num_kv_heads, head_dim, rotary_dim, 0, eps);

    let gqa_ratio = num_heads / num_kv_heads;
    let mut prefill_ref = vec![0.0f32; t_prefill * hidden];
    for q_pos in 0..t_prefill {
        for h in 0..num_heads {
            let kvh = h / gqa_ratio;
            let qv = &q_all[(q_pos * num_heads + h) * head_dim..][..head_dim];
            let mut scores = Vec::with_capacity(q_pos + 1);
            let mut max_s = f32::NEG_INFINITY;
            for k_pos in 0..=q_pos {
                let kv = &k_all[(k_pos * num_kv_heads + kvh) * head_dim..][..head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qv[d] * kv[d];
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let out_slice = &mut prefill_ref[(q_pos * num_heads + h) * head_dim..][..head_dim];
            for (k_pos, &w) in scores.iter().enumerate() {
                let prob = w / sum_e;
                let vv = &v_all[(k_pos * num_kv_heads + kvh) * head_dim..][..head_dim];
                for d in 0..head_dim {
                    out_slice[d] += prob * vv[d];
                }
            }
        }
    }

    let mut pre_got_b = vec![0u16; t_prefill * hidden];
    attn_out.read_pod(0, &mut pre_got_b).map_err(|e| e.to_string())?;
    let pre_got: Vec<f32> = pre_got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    compare_vectors("paged_gqa_prefill_causal", &pre_got, &prefill_ref, 0.999, Some(0.05))?;

    // Flash decode step at pos_start=4 attending to positions 0..=4.
    q_buf.write_pod(0, &q_dec_bf16).map_err(|e| e.to_string())?;
    k_buf.write_pod(0, &k_dec_bf16).map_err(|e| e.to_string())?;
    v_buf.write_pod(0, &v_dec_bf16).map_err(|e| e.to_string())?;
    {
        let qk_p = MslQkNormRopeParams {
            t_count: 1,
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            rotary_dim: rotary_dim as u32,
            pos_start: t_prefill as u32,
            flags: 1,
            has_q_bias: 0,
            has_k_bias: 0,
            has_v_bias: 0,
            has_q_norm: 1,
            has_k_norm: 1,
            eps,
            add_one: 0.0,
        };
        let attn_p = MslAttnParams {
            t_count: 1,
            num_heads: num_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
            pos_start: t_prefill as u32,
            sliding_window: 0,
            scale,
            softcap: 0.0,
        };
        let total_qk = num_heads + 2 * num_kv_heads;
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.qk_norm_rope_paged_kv_append);
            enc.set_buffer(0, &q_buf, 0);
            enc.set_buffer(1, &k_buf, 0);
            enc.set_buffer(2, &v_buf, 0);
            enc.set_buffer(3, &dummy, 0);
            enc.set_buffer(4, &dummy, 0);
            enc.set_buffer(5, &dummy, 0);
            enc.set_buffer(6, &q_norm_dev, 0);
            enc.set_buffer(7, &k_norm_dev, 0);
            enc.set_buffer(8, &inv_freq_dev, 0);
            enc.set_buffer(9, &pt_dev, 0);
            enc.set_buffer(10, &k_pool, 0);
            enc.set_buffer(11, &v_pool, 0);
            enc.set_bytes(12, &qk_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(total_qk, 1), tg);

            enc.set_pipeline(&kernels.paged_gqa_flash_decode);
            enc.set_buffer(0, &q_buf, 0);
            enc.set_buffer(1, &k_pool, 0);
            enc.set_buffer(2, &v_pool, 0);
            enc.set_buffer(3, &pt_dev, 0);
            enc.set_buffer(4, &attn_out, 0);
            enc.set_bytes(5, &attn_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(num_heads, 1), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
    }

    let mut q_dec_ref = q_dec_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect::<Vec<_>>();
    let mut k_dec_ref = k_dec_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect::<Vec<_>>();
    cpu_apply_neox_rope_and_norm(&mut q_dec_ref, &q_norm_w, &inv_freq, 1, num_heads, head_dim, rotary_dim, t_prefill, eps);
    cpu_apply_neox_rope_and_norm(&mut k_dec_ref, &k_norm_w, &inv_freq, 1, num_kv_heads, head_dim, rotary_dim, t_prefill, eps);
    k_all.extend_from_slice(&k_dec_ref);
    v_all.extend(v_dec_bf16.iter().map(|&b| bf16_bits_to_f32(b)));

    let mut dec_ref = vec![0.0f32; hidden];
    for h in 0..num_heads {
        let kvh = h / gqa_ratio;
        let qv = &q_dec_ref[h * head_dim..(h + 1) * head_dim];
        let mut scores = Vec::with_capacity(t_prefill + 1);
        let mut max_s = f32::NEG_INFINITY;
        for k_pos in 0..=t_prefill {
            let kv = &k_all[(k_pos * num_kv_heads + kvh) * head_dim..][..head_dim];
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += qv[d] * kv[d];
            }
            let s = dot * scale;
            max_s = max_s.max(s);
            scores.push(s);
        }
        let mut sum_e = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_e += *s;
        }
        let out_slice = &mut dec_ref[h * head_dim..(h + 1) * head_dim];
        for (k_pos, &w) in scores.iter().enumerate() {
            let prob = w / sum_e;
            let vv = &v_all[(k_pos * num_kv_heads + kvh) * head_dim..][..head_dim];
            for d in 0..head_dim {
                out_slice[d] += prob * vv[d];
            }
        }
    }

    let mut dec_got_b = vec![0u16; hidden];
    attn_out.read_pod(0, &mut dec_got_b).map_err(|e| e.to_string())?;
    let dec_got: Vec<f32> = dec_got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    compare_vectors("paged_gqa_flash_decode", &dec_got, &dec_ref, 0.999, Some(0.05))?;

    // 3. LM head full logits + stage1/stage2 GPU top-K.
    let h_vec_bf16 = make_bf16_vec(hidden, 701, 0.25);
    let lm_w_bf16 = make_bf16_vec(vocab * hidden, 702, 0.2);
    let h_dev = ctx.upload_pod(&h_vec_bf16).map_err(|e| e.to_string())?;
    let lm_w_dev = ctx.upload_pod(&lm_w_bf16).map_err(|e| e.to_string())?;
    let logits_dev = ctx.alloc_zeroed(vocab * 4).map_err(|e| e.to_string())?;
    let n_parts = vocab.div_ceil(8).clamp(1, 256);
    let k_top = 8usize;
    let part_scores_dev = ctx.alloc_zeroed(n_parts * 16 * 4).map_err(|e| e.to_string())?;
    let part_ids_dev = ctx.alloc_zeroed(n_parts * 16 * 4).map_err(|e| e.to_string())?;
    let top_scores_dev = ctx.alloc_zeroed(k_top * 4).map_err(|e| e.to_string())?;
    let top_ids_dev = ctx.alloc_zeroed(k_top * 4).map_err(|e| e.to_string())?;

    let lm_p = MslLmHeadParams {
        t_count: 1,
        vocab: vocab as u32,
        h_dim: hidden as u32,
        n_parts: n_parts as u32,
        k_top: k_top as u32,
        use_hadamard: 0,
        softcap: 0.0,
        tensor_scale: 1.0,
    };
    {
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.lm_head_logits_bf16);
            enc.set_buffer(0, &h_dev, 0);
            enc.set_buffer(1, &lm_w_dev, 0);
            enc.set_buffer(2, &logits_dev, 0);
            enc.set_bytes(3, &lm_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(vocab.div_ceil(8), 1), tg);

            enc.set_pipeline(&kernels.lm_head_topk_stage1_bf16);
            enc.set_buffer(0, &h_dev, 0);
            enc.set_buffer(1, &lm_w_dev, 0);
            enc.set_buffer(2, &part_scores_dev, 0);
            enc.set_buffer(3, &part_ids_dev, 0);
            enc.set_bytes(4, &lm_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_parts, 1), tg);

            enc.set_pipeline(&kernels.lm_head_topk_reduce);
            enc.set_buffer(0, &part_scores_dev, 0);
            enc.set_buffer(1, &part_ids_dev, 0);
            enc.set_buffer(2, &top_scores_dev, 0);
            enc.set_buffer(3, &top_ids_dev, 0);
            enc.set_bytes(4, &lm_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(1), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
    }

    let h_f32: Vec<f32> = h_vec_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    let lm_w_f32: Vec<f32> = lm_w_bf16.iter().map(|&b| bf16_bits_to_f32(b)).collect();
    let logits_ref = cpu_linear_ref(&h_f32, &lm_w_f32, 1, vocab, hidden);

    let mut logits_got = vec![0.0f32; vocab];
    logits_dev.read_pod(0, &mut logits_got).map_err(|e| e.to_string())?;
    compare_vectors("lm_head_logits_bf16", &logits_got, &logits_ref, 0.999, Some(0.05))?;

    let ref_argmax = logits_ref
        .iter()
        .enumerate()
        .max_by(|(ia, a), (ib, b)| a.total_cmp(b).then_with(|| ib.cmp(ia)))
        .map(|(i, _)| i as u32)
        .unwrap_or(0);
    let mut top_scores = vec![0.0f32; k_top];
    let mut top_ids = vec![0u32; k_top];
    top_scores_dev.read_pod(0, &mut top_scores).map_err(|e| e.to_string())?;
    top_ids_dev.read_pod(0, &mut top_ids).map_err(|e| e.to_string())?;
    if top_ids[0] != ref_argmax {
        return Err(format!(
            "lm_head_topk argmax mismatch: gpu={} vs cpu={ref_argmax} (scores: gpu={} vs cpu={})",
            top_ids[0], top_scores[0], logits_ref[ref_argmax as usize]
        ));
    }

    Ok(())
}

fn e4m3_bits_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0f) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant * 0.125) * 2.0f32.powi(-6)
    } else if exp == 15 && (b & 0x07) == 7 {
        0.0
    } else {
        sign * (1.0 + mant * 0.125) * 2.0f32.powi(exp - 7)
    }
}

fn silu_f64(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

fn bf16_roundtrip_f64(v: f64) -> f64 {
    bf16_bits_to_f32(f32_to_bf16_bits(v as f32)) as f64
}

fn check_qwen4_hyperconn_parity(
    ctx: &std::sync::Arc<MetalContext>,
    kernels: &Qwen4MetalKernels,
) -> Result<(), String> {
    let t_count = 3usize;
    let h_dim = 128usize;
    let s_streams = 4usize;
    let sh_dim = s_streams * h_dim;
    let lowrank = 32usize;
    let vocab_size = 16usize;
    let eps = 1e-6f32;
    let top_k = 3usize;

    let tok_ids = vec![2u32, 7, 13];
    let embed_bf16 = make_bf16_vec(vocab_size * h_dim, 810, 0.35);
    let hc_norm_w = make_f32_vec(s_streams * h_dim, 811, 0.25, 0.9);
    let down_bf16 = make_bf16_vec(lowrank * sh_dim, 812, 0.12);
    let inj_bf16 = make_bf16_vec(s_streams * sh_dim, 813, 0.15);
    let up_perm_bf16 = make_bf16_vec(sh_dim * lowrank, 814, 0.14);
    let branch_bf16 = make_bf16_vec(t_count * h_dim, 815, 0.2);
    let y_accum_f32 = make_f32_vec(t_count * top_k * h_dim, 816, 0.18, 0.02);
    let shared_bf16 = make_bf16_vec(t_count * h_dim, 817, 0.16);
    let shared_scale_f32 = vec![0.35f32, 0.65, 0.9];

    let (down_fp8_bytes, down_fp8_scales) = quantize_bf16_to_fp8_host(&down_bf16, lowrank, sh_dim);
    let (up_fp8_bytes, up_fp8_scales) = quantize_bf16_to_fp8_host(&up_perm_bf16, sh_dim, lowrank);

    let tok_dev = ctx.upload_pod(&tok_ids).map_err(|e| e.to_string())?;
    let embed_dev = ctx.upload_pod(&embed_bf16).map_err(|e| e.to_string())?;
    let r_dev = ctx.alloc_zeroed(t_count * sh_dim * 2).map_err(|e| e.to_string())?;
    let hc_norm_dev = ctx.upload_pod(&hc_norm_w).map_err(|e| e.to_string())?;
    let xn_dev = ctx.alloc_zeroed(t_count * sh_dim * 2).map_err(|e| e.to_string())?;

    let down_bf16_dev = ctx.upload_pod(&down_bf16).map_err(|e| e.to_string())?;
    let down_fp8_dev = ctx.upload_bytes(&down_fp8_bytes).map_err(|e| e.to_string())?;
    let down_sc_dev = ctx.upload_pod(&down_fp8_scales).map_err(|e| e.to_string())?;
    let inj_dev = ctx.upload_pod(&inj_bf16).map_err(|e| e.to_string())?;
    let r_lat_bf16_dev = ctx.alloc_zeroed(t_count * lowrank * 2).map_err(|e| e.to_string())?;
    let r_lat_fp8_dev = ctx.alloc_zeroed(t_count * lowrank * 2).map_err(|e| e.to_string())?;
    let gr_inj_bf16_dev = ctx.alloc_zeroed(t_count * s_streams * 4).map_err(|e| e.to_string())?;
    let gr_inj_fp8_dev = ctx.alloc_zeroed(t_count * s_streams * 4).map_err(|e| e.to_string())?;

    let up_bf16_dev = ctx.upload_pod(&up_perm_bf16).map_err(|e| e.to_string())?;
    let up_fp8_dev = ctx.upload_bytes(&up_fp8_bytes).map_err(|e| e.to_string())?;
    let up_sc_dev = ctx.upload_pod(&up_fp8_scales).map_err(|e| e.to_string())?;
    let x_bf16_dev = ctx.alloc_zeroed(t_count * h_dim * 2).map_err(|e| e.to_string())?;
    let x_fp8_dev = ctx.alloc_zeroed(t_count * h_dim * 2).map_err(|e| e.to_string())?;

    let branch_dev = ctx.upload_pod(&branch_bf16).map_err(|e| e.to_string())?;
    let y_accum_dev = ctx.upload_pod(&y_accum_f32).map_err(|e| e.to_string())?;
    let shared_dev = ctx.upload_pod(&shared_bf16).map_err(|e| e.to_string())?;
    let shared_scale_dev = ctx.upload_pod(&shared_scale_f32).map_err(|e| e.to_string())?;

    let embed_p = MslQwen4EmbedParams {
        t_count: t_count as u32,
        h_dim: h_dim as u32,
        s_streams: s_streams as u32,
        vocab_size: vocab_size as u32,
    };
    let norm_p = MslQwen4GrNormParams {
        t_count: t_count as u32,
        h_dim: h_dim as u32,
        s_streams: s_streams as u32,
        w_stride: h_dim as u32,
        eps,
        add_one: 1.0,
    };
    let down_p = MslQwen4GrDownParams {
        t_count: t_count as u32,
        sh_dim: sh_dim as u32,
        lowrank: lowrank as u32,
        s_streams: s_streams as u32,
        with_inject: 1,
        _pad0: 0,
    };
    let up_p = MslQwen4GrUpParams {
        t_count: t_count as u32,
        h_dim: h_dim as u32,
        lowrank: lowrank as u32,
        s_streams: s_streams as u32,
    };
    let inj_p = MslQwen4GrInjectParams {
        t_count: t_count as u32,
        h_dim: h_dim as u32,
        s_streams: s_streams as u32,
        top_k: top_k as u32,
    };
    let tg256 = MtlSize::grid_1d(256);

    let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
    {
        let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
        enc.set_pipeline(&kernels.embed_gather_4stream);
        enc.set_buffer(0, &tok_dev, 0);
        enc.set_buffer(1, &embed_dev, 0);
        enc.set_buffer(2, &r_dev, 0);
        enc.set_bytes(3, &embed_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(h_dim.div_ceil(256), t_count), tg256);

        enc.set_pipeline(&kernels.gr_norm_grouped);
        enc.set_buffer(0, &r_dev, 0);
        enc.set_buffer(1, &hc_norm_dev, 0);
        enc.set_buffer(2, &xn_dev, 0);
        enc.set_bytes(3, &norm_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * s_streams), tg256);

        enc.set_pipeline(&kernels.gr_down_silu_inject_bf16);
        enc.set_buffer(0, &xn_dev, 0);
        enc.set_buffer(1, &down_bf16_dev, 0);
        enc.set_buffer(2, &inj_dev, 0);
        enc.set_buffer(3, &r_lat_bf16_dev, 0);
        enc.set_buffer(4, &gr_inj_bf16_dev, 0);
        enc.set_bytes(5, &down_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(lowrank + s_streams, t_count), tg256);

        enc.set_pipeline(&kernels.gr_down_silu_inject_fp8);
        enc.set_buffer(0, &xn_dev, 0);
        enc.set_buffer(1, &down_fp8_dev, 0);
        enc.set_buffer(2, &down_sc_dev, 0);
        enc.set_buffer(3, &inj_dev, 0);
        enc.set_buffer(4, &r_lat_fp8_dev, 0);
        enc.set_buffer(5, &gr_inj_fp8_dev, 0);
        enc.set_bytes(6, &down_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(lowrank + s_streams, t_count), tg256);

        enc.set_pipeline(&kernels.gr_up_mix_reduce_bf16);
        enc.set_buffer(0, &xn_dev, 0);
        enc.set_buffer(1, &r_lat_bf16_dev, 0);
        enc.set_buffer(2, &up_bf16_dev, 0);
        enc.set_buffer(3, &x_bf16_dev, 0);
        enc.set_bytes(4, &up_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(h_dim.div_ceil(8), t_count), tg256);

        enc.set_pipeline(&kernels.gr_up_mix_reduce_fp8);
        enc.set_buffer(0, &xn_dev, 0);
        enc.set_buffer(1, &r_lat_bf16_dev, 0);
        enc.set_buffer(2, &up_fp8_dev, 0);
        enc.set_buffer(3, &up_sc_dev, 0);
        enc.set_buffer(4, &x_fp8_dev, 0);
        enc.set_bytes(5, &up_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(h_dim.div_ceil(8), t_count), tg256);

        enc.set_pipeline(&kernels.gr_residual_inject);
        enc.set_buffer(0, &r_dev, 0);
        enc.set_buffer(1, &branch_dev, 0);
        enc.set_buffer(2, &gr_inj_bf16_dev, 0);
        enc.set_bytes(3, &inj_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(h_dim.div_ceil(256), t_count), tg256);

        enc.set_pipeline(&kernels.moe_shared_gr_finalize);
        enc.set_buffer(0, &r_dev, 0);
        enc.set_buffer(1, &y_accum_dev, 0);
        enc.set_buffer(2, &shared_dev, 0);
        enc.set_buffer(3, &shared_scale_dev, 0);
        enc.set_buffer(4, &gr_inj_bf16_dev, 0);
        enc.set_bytes(5, &inj_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(h_dim.div_ceil(256), t_count), tg256);
        enc.end();
    }
    cmd.commit_and_wait().map_err(|e| e.to_string())?;

    // Independent CPU FP64 oracle for HyperConn chain.
    let mut r_ref = vec![0.0f64; t_count * sh_dim];
    for (t, &tok) in tok_ids.iter().enumerate() {
        for s in 0..s_streams {
            for d in 0..h_dim {
                let v = bf16_bits_to_f32(embed_bf16[(tok as usize) * h_dim + d]) as f64;
                r_ref[t * sh_dim + s * h_dim + d] = v;
            }
        }
    }
    let mut xn_ref = vec![0.0f64; t_count * sh_dim];
    for t in 0..t_count {
        for s in 0..s_streams {
            let base = t * sh_dim + s * h_dim;
            let sq: f64 = (0..h_dim).map(|d| r_ref[base + d] * r_ref[base + d]).sum();
            let inv = 1.0 / (sq / (h_dim as f64) + eps as f64).sqrt();
            for d in 0..h_dim {
                let w = hc_norm_w[s * h_dim + d] as f64 + 1.0;
                xn_ref[base + d] = bf16_roundtrip_f64(r_ref[base + d] * inv * w);
            }
        }
    }

    let mut r_lat_bf16_ref = vec![0.0f64; t_count * lowrank];
    let mut r_lat_fp8_ref = vec![0.0f64; t_count * lowrank];
    let mut inj_ref = vec![0.0f64; t_count * s_streams];
    for t in 0..t_count {
        for row in 0..lowrank {
            let mut acc_bf = 0.0f64;
            let mut acc_fp8 = 0.0f64;
            for d in 0..sh_dim {
                let xv = xn_ref[t * sh_dim + d];
                acc_bf += xv * (bf16_bits_to_f32(down_bf16[row * sh_dim + d]) as f64);
                acc_fp8 += xv * (e4m3_bits_to_f32(down_fp8_bytes[row * sh_dim + d]) as f64);
            }
            r_lat_bf16_ref[t * lowrank + row] = bf16_roundtrip_f64(silu_f64(acc_bf / s_streams as f64));
            let scaled_fp8 = (acc_fp8 * down_fp8_scales[row] as f64) / (s_streams as f64);
            r_lat_fp8_ref[t * lowrank + row] = bf16_roundtrip_f64(silu_f64(scaled_fp8));
        }
        for s in 0..s_streams {
            let mut acc = 0.0f64;
            for d in 0..sh_dim {
                acc += xn_ref[t * sh_dim + d] * (bf16_bits_to_f32(inj_bf16[s * sh_dim + d]) as f64);
            }
            inj_ref[t * s_streams + s] = 2.0 * sigmoid_f64(acc / s_streams as f64);
        }
    }

    let mut x_bf16_ref = vec![0.0f64; t_count * h_dim];
    let mut x_fp8_ref = vec![0.0f64; t_count * h_dim];
    for t in 0..t_count {
        for d in 0..h_dim {
            let mut sum_bf = 0.0f64;
            let mut sum_fp8 = 0.0f64;
            for s in 0..s_streams {
                let row = d * s_streams + s;
                let mut dot_bf = 0.0f64;
                let mut dot_fp8 = 0.0f64;
                for lr in 0..lowrank {
                    let rv = r_lat_bf16_ref[t * lowrank + lr];
                    dot_bf += rv * (bf16_bits_to_f32(up_perm_bf16[row * lowrank + lr]) as f64);
                    dot_fp8 += rv * (e4m3_bits_to_f32(up_fp8_bytes[row * lowrank + lr]) as f64);
                }
                let xv = xn_ref[t * sh_dim + s * h_dim + d];
                sum_bf += sigmoid_f64(dot_bf) * xv;
                sum_fp8 += sigmoid_f64(dot_fp8 * up_fp8_scales[row] as f64) * xv;
            }
            x_bf16_ref[t * h_dim + d] = sum_bf / (s_streams as f64);
            x_fp8_ref[t * h_dim + d] = sum_fp8 / (s_streams as f64);
        }
    }

    for t in 0..t_count {
        for d in 0..h_dim {
            let br = bf16_bits_to_f32(branch_bf16[t * h_dim + d]) as f64;
            let mut moe_acc = 0.0f64;
            for k in 0..top_k {
                moe_acc += y_accum_f32[(t * top_k + k) * h_dim + d] as f64;
            }
            moe_acc += (shared_scale_f32[t] as f64) * (bf16_bits_to_f32(shared_bf16[t * h_dim + d]) as f64);
            for s in 0..s_streams {
                let idx = t * sh_dim + s * h_dim + d;
                let g = inj_ref[t * s_streams + s];
                let r1 = bf16_roundtrip_f64(r_ref[idx] + g * br);
                r_ref[idx] = bf16_roundtrip_f64(r1 + g * moe_acc);
            }
        }
    }

    let read_bf16 = |buf: &athanor_quant::MetalBuffer, len: usize| -> Result<Vec<f32>, String> {
        let mut raw = vec![0u16; len];
        buf.read_pod(0, &mut raw).map_err(|e| e.to_string())?;
        Ok(raw.into_iter().map(bf16_bits_to_f32).collect())
    };
    let read_f32 = |buf: &athanor_quant::MetalBuffer, len: usize| -> Result<Vec<f32>, String> {
        let mut out = vec![0.0f32; len];
        buf.read_pod(0, &mut out).map_err(|e| e.to_string())?;
        Ok(out)
    };
    let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };

    compare_vectors("qwen4_gr_norm_grouped", &read_bf16(&xn_dev, t_count * sh_dim)?, &to_f32(&xn_ref), 0.9995, Some(0.03))?;
    compare_vectors("qwen4_gr_down_silu_inject_bf16(r)", &read_bf16(&r_lat_bf16_dev, t_count * lowrank)?, &to_f32(&r_lat_bf16_ref), 0.9995, Some(0.03))?;
    compare_vectors("qwen4_gr_down_silu_inject_fp8(r)", &read_bf16(&r_lat_fp8_dev, t_count * lowrank)?, &to_f32(&r_lat_fp8_ref), 0.9995, Some(0.03))?;
    compare_vectors("qwen4_gr_down_silu_inject(inj)", &read_f32(&gr_inj_bf16_dev, t_count * s_streams)?, &to_f32(&inj_ref), 0.9999, Some(0.01))?;
    compare_vectors("qwen4_gr_down_silu_inject_fp8(inj)", &read_f32(&gr_inj_fp8_dev, t_count * s_streams)?, &to_f32(&inj_ref), 0.9999, Some(0.01))?;
    compare_vectors("qwen4_gr_up_mix_reduce_bf16", &read_bf16(&x_bf16_dev, t_count * h_dim)?, &to_f32(&x_bf16_ref), 0.9995, Some(0.03))?;
    compare_vectors("qwen4_gr_up_mix_reduce_fp8", &read_bf16(&x_fp8_dev, t_count * h_dim)?, &to_f32(&x_fp8_ref), 0.9995, Some(0.03))?;
    compare_vectors("qwen4_moe_shared_gr_finalize(r)", &read_bf16(&r_dev, t_count * sh_dim)?, &to_f32(&r_ref), 0.9995, Some(0.04))?;
    Ok(())
}

fn check_qwen4_ple_parity(
    ctx: &std::sync::Arc<MetalContext>,
    kernels: &Qwen4MetalKernels,
) -> Result<(), String> {
    let t_count = 3usize;
    let h_dim = 64usize;
    let s_streams = 4usize;
    let sh_dim = s_streams * h_dim;
    let eps = 1e-6f32;
    let ple_scale = 0.125f32;

    let ple_raw_bf16 = make_bf16_vec(t_count * h_dim, 820, 0.4);
    let (ple_fp8, _) = quantize_bf16_to_fp8_host(&ple_raw_bf16, t_count, h_dim);
    let r_init_bf16 = make_bf16_vec(t_count * sh_dim, 821, 0.3);
    let k_proj_bf16 = make_bf16_vec(t_count * sh_dim, 822, 0.28);
    let norm_k_p1 = make_f32_vec(sh_dim, 823, 0.2, 0.9);
    let norm_q_p1 = make_f32_vec(sh_dim, 824, 0.2, 0.9);
    let norm_c_p1 = make_f32_vec(sh_dim, 825, 0.2, 0.9);
    let conv_w = make_f32_vec(sh_dim * 4, 826, 0.25, 0.05);
    let conv_state_init = make_bf16_vec(9 * sh_dim, 827, 0.2);

    let ple_fp8_dev = ctx.upload_bytes(&ple_fp8).map_err(|e| e.to_string())?;
    let v_proj_dev = ctx.alloc_zeroed(t_count * h_dim * 2).map_err(|e| e.to_string())?;
    let r_dev = ctx.upload_pod(&r_init_bf16).map_err(|e| e.to_string())?;
    let k_proj_dev = ctx.upload_pod(&k_proj_bf16).map_err(|e| e.to_string())?;
    let nk_dev = ctx.upload_pod(&norm_k_p1).map_err(|e| e.to_string())?;
    let nq_dev = ctx.upload_pod(&norm_q_p1).map_err(|e| e.to_string())?;
    let nc_dev = ctx.upload_pod(&norm_c_p1).map_err(|e| e.to_string())?;
    let u_dev = ctx.alloc_zeroed(t_count * sh_dim * 2).map_err(|e| e.to_string())?;
    let c_dev = ctx.alloc_zeroed(t_count * sh_dim * 2).map_err(|e| e.to_string())?;
    let conv_w_dev = ctx.upload_pod(&conv_w).map_err(|e| e.to_string())?;
    let conv_st_dev = ctx.upload_pod(&conv_state_init).map_err(|e| e.to_string())?;

    let dq_p = MslQwen4PleDequantParams {
        total_elems: (t_count * h_dim) as u32,
        weight_scale: ple_scale,
    };
    let gate_p = MslQwen4PleGateParams {
        t_count: t_count as u32,
        h_dim: h_dim as u32,
        s_streams: s_streams as u32,
        eps,
    };
    let conv_p = MslQwen4PleConvParams {
        t_count: t_count as u32,
        sh_dim: sh_dim as u32,
        write_state: 1,
        _pad0: 0,
    };
    let tg256 = MtlSize::grid_1d(256);

    let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
    {
        let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
        enc.set_pipeline(&kernels.ple_dequant_fp8);
        enc.set_buffer(0, &ple_fp8_dev, 0);
        enc.set_buffer(1, &v_proj_dev, 0);
        enc.set_bytes(2, &dq_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d((t_count * h_dim).div_ceil(256)), tg256);

        enc.set_pipeline(&kernels.ple_gate_gv_conv_norm);
        enc.set_buffer(0, &r_dev, 0);
        enc.set_buffer(1, &k_proj_dev, 0);
        enc.set_buffer(2, &v_proj_dev, 0);
        enc.set_buffer(3, &nk_dev, 0);
        enc.set_buffer(4, &nq_dev, 0);
        enc.set_buffer(5, &nc_dev, 0);
        enc.set_buffer(6, &u_dev, 0);
        enc.set_buffer(7, &c_dev, 0);
        enc.set_bytes(8, &gate_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * s_streams), tg256);

        enc.set_pipeline(&kernels.ple_dilated_conv_inject);
        enc.set_buffer(0, &r_dev, 0);
        enc.set_buffer(1, &u_dev, 0);
        enc.set_buffer(2, &c_dev, 0);
        enc.set_buffer(3, &conv_w_dev, 0);
        enc.set_buffer(4, &conv_st_dev, 0);
        enc.set_bytes(5, &conv_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(sh_dim.div_ceil(256)), tg256);
        enc.end();
    }
    cmd.commit_and_wait().map_err(|e| e.to_string())?;

    let v_ref: Vec<f64> = ple_fp8
        .iter()
        .map(|&b| bf16_roundtrip_f64((e4m3_bits_to_f32(b) * ple_scale) as f64))
        .collect();
    let mut u_ref = vec![0.0f64; t_count * sh_dim];
    let mut c_ref = vec![0.0f64; t_count * sh_dim];
    let mut r_ref: Vec<f64> = r_init_bf16.iter().map(|&b| bf16_bits_to_f32(b) as f64).collect();
    let mut st_ref: Vec<f64> = conv_state_init.iter().map(|&b| bf16_bits_to_f32(b) as f64).collect();

    for t in 0..t_count {
        for s in 0..s_streams {
            let ts_base = t * sh_dim + s * h_dim;
            let s_base = s * h_dim;
            let mut ksq = 0.0f64;
            let mut qsq = 0.0f64;
            let mut kq = 0.0f64;
            for d in 0..h_dim {
                let kv = bf16_bits_to_f32(k_proj_bf16[ts_base + d]) as f64;
                let qv = r_ref[ts_base + d];
                ksq += kv * kv;
                qsq += qv * qv;
                kq += kv * (norm_k_p1[s_base + d] as f64) * qv * (norm_q_p1[s_base + d] as f64);
            }
            let inv_k = 1.0 / (ksq / (h_dim as f64) + eps as f64).sqrt();
            let inv_q = 1.0 / (qsq / (h_dim as f64) + eps as f64).sqrt();
            let dot = kq * inv_k * inv_q / (h_dim as f64).sqrt();
            let g_abs = dot.abs().max(1e-6).sqrt();
            let sig = sigmoid_f64(if dot >= 0.0 { g_abs } else { -g_abs });
            let mut usq = 0.0f64;
            for d in 0..h_dim {
                let uv = sig * v_ref[t * h_dim + d];
                u_ref[ts_base + d] = bf16_roundtrip_f64(uv);
                usq += uv * uv;
            }
            let inv_u = 1.0 / (usq / (h_dim as f64) + eps as f64).sqrt();
            for d in 0..h_dim {
                let uv = sig * v_ref[t * h_dim + d];
                c_ref[ts_base + d] = bf16_roundtrip_f64(uv * inv_u * (norm_c_p1[s_base + d] as f64));
            }
        }
    }

    for d in 0..sh_dim {
        let mut h = [0.0f64; 9];
        for f in 0..9 {
            h[f] = st_ref[f * sh_dim + d];
        }
        for t in 0..t_count {
            let idx = t * sh_dim + d;
            let conv = (conv_w[d * 4] as f64) * h[0]
                + (conv_w[d * 4 + 1] as f64) * h[3]
                + (conv_w[d * 4 + 2] as f64) * h[6]
                + (conv_w[d * 4 + 3] as f64) * c_ref[idx];
            r_ref[idx] = bf16_roundtrip_f64(r_ref[idx] + u_ref[idx] + silu_f64(conv));
            for f in 0..8 {
                h[f] = h[f + 1];
            }
            h[8] = c_ref[idx];
        }
        for f in 0..9 {
            st_ref[f * sh_dim + d] = bf16_roundtrip_f64(h[f]);
        }
    }

    let mut r_got_b = vec![0u16; t_count * sh_dim];
    let mut st_got_b = vec![0u16; 9 * sh_dim];
    r_dev.read_pod(0, &mut r_got_b).map_err(|e| e.to_string())?;
    conv_st_dev.read_pod(0, &mut st_got_b).map_err(|e| e.to_string())?;
    let r_got: Vec<f32> = r_got_b.into_iter().map(bf16_bits_to_f32).collect();
    let st_got: Vec<f32> = st_got_b.into_iter().map(bf16_bits_to_f32).collect();
    let r_exp: Vec<f32> = r_ref.into_iter().map(|x| x as f32).collect();
    let st_exp: Vec<f32> = st_ref.into_iter().map(|x| x as f32).collect();
    compare_vectors("qwen4_ple_dilated_conv_inject(r)", &r_got, &r_exp, 0.9995, Some(0.03))?;
    compare_vectors("qwen4_ple_dilated_conv_inject(state)", &st_got, &st_exp, 0.9995, Some(0.03))?;
    Ok(())
}

fn check_qwen4_gdn_parity(
    ctx: &std::sync::Arc<MetalContext>,
    kernels: &Qwen4MetalKernels,
) -> Result<(), String> {
    let t_count = 4usize;
    let qk_heads = 2usize;
    let v_heads = 4usize;
    let head_dim = 64usize;
    let d_tot = (2 * qk_heads + v_heads) * head_dim;
    let eps = 1e-6f32;

    let qkv_init = make_bf16_vec(t_count * d_tot, 830, 0.25);
    let conv_w = make_f32_vec(d_tot * 4, 831, 0.2, 0.05);
    let conv_st_init = make_bf16_vec(3 * d_tot, 832, 0.18);
    let a_in = make_bf16_vec(t_count * v_heads, 833, 0.3);
    let b_in = make_bf16_vec(t_count * v_heads, 834, 0.35);
    let dt_bias = make_f32_vec(v_heads, 835, 0.15, 0.1);
    let a_log = make_f32_vec(v_heads, 836, 0.2, -1.2);
    let state_init = make_f32_vec(v_heads * head_dim * head_dim, 837, 0.05, 0.01);
    let z_in = make_bf16_vec(t_count * v_heads * head_dim, 838, 0.25);
    let norm_w = make_f32_vec(head_dim, 839, 0.2, 1.0);

    let qkv_dev = ctx.upload_pod(&qkv_init).map_err(|e| e.to_string())?;
    let conv_w_dev = ctx.upload_pod(&conv_w).map_err(|e| e.to_string())?;
    let conv_st_dev = ctx.upload_pod(&conv_st_init).map_err(|e| e.to_string())?;
    let a_dev = ctx.upload_pod(&a_in).map_err(|e| e.to_string())?;
    let b_dev = ctx.upload_pod(&b_in).map_err(|e| e.to_string())?;
    let dt_dev = ctx.upload_pod(&dt_bias).map_err(|e| e.to_string())?;
    let alog_dev = ctx.upload_pod(&a_log).map_err(|e| e.to_string())?;
    let st_batch_dev = ctx.upload_pod(&state_init).map_err(|e| e.to_string())?;
    let st_step_dev = ctx.upload_pod(&state_init).map_err(|e| e.to_string())?;
    let y_batch_dev = ctx.alloc_zeroed(t_count * v_heads * head_dim * 2).map_err(|e| e.to_string())?;
    let y_step_dev = ctx.alloc_zeroed(t_count * v_heads * head_dim * 2).map_err(|e| e.to_string())?;
    let z_dev = ctx.upload_pod(&z_in).map_err(|e| e.to_string())?;
    let norm_dev = ctx.upload_pod(&norm_w).map_err(|e| e.to_string())?;
    let out_norm_dev = ctx.alloc_zeroed(t_count * v_heads * head_dim * 2).map_err(|e| e.to_string())?;

    let conv_p = MslQwen4GdnConvParams {
        t_count: t_count as u32,
        d_tot: d_tot as u32,
        write_in_place: 1,
        _pad0: 0,
    };
    let rec_p = MslQwen4GdnRecParams {
        t_count: t_count as u32,
        qk_heads: qk_heads as u32,
        v_heads: v_heads as u32,
        head_dim: head_dim as u32,
        write_in_place: 1,
        tiled_heads: 0,
    };
    let onorm_p = MslQwen4GdnOutNormParams {
        t_count: t_count as u32,
        v_heads: v_heads as u32,
        head_dim: head_dim as u32,
        eps,
    };

    let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
    {
        let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
        enc.set_pipeline(&kernels.gdn_conv4_silu);
        enc.set_buffer(0, &qkv_dev, 0);
        enc.set_buffer(1, &conv_w_dev, 0);
        enc.set_buffer(2, &conv_st_dev, 0);
        enc.set_bytes(3, &conv_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(d_tot.div_ceil(256)), MtlSize::grid_1d(256));

        enc.set_pipeline(&kernels.gdn_recurrent_fp32);
        enc.set_buffer(0, &qkv_dev, 0);
        enc.set_buffer(1, &a_dev, 0);
        enc.set_buffer(2, &b_dev, 0);
        enc.set_buffer(3, &dt_dev, 0);
        enc.set_buffer(4, &alog_dev, 0);
        enc.set_buffer(5, &st_batch_dev, 0);
        enc.set_buffer(6, &y_batch_dev, 0);
        enc.set_bytes(7, &rec_p);
        enc.dispatch_threadgroups(MtlSize::grid_2d(v_heads, head_dim), MtlSize::grid_1d(32));

        for t in 0..t_count {
            let step_p = MslQwen4GdnRecParams { t_count: 1, ..rec_p };
            enc.set_pipeline(&kernels.gdn_recurrent_fp32);
            enc.set_buffer(0, &qkv_dev, t * d_tot * 2);
            enc.set_buffer(1, &a_dev, t * v_heads * 2);
            enc.set_buffer(2, &b_dev, t * v_heads * 2);
            enc.set_buffer(3, &dt_dev, 0);
            enc.set_buffer(4, &alog_dev, 0);
            enc.set_buffer(5, &st_step_dev, 0);
            enc.set_buffer(6, &y_step_dev, t * v_heads * head_dim * 2);
            enc.set_bytes(7, &step_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(v_heads, head_dim), MtlSize::grid_1d(32));
        }

        enc.set_pipeline(&kernels.gdn_out_norm_sigmoid);
        enc.set_buffer(0, &y_batch_dev, 0);
        enc.set_buffer(1, &z_dev, 0);
        enc.set_buffer(2, &norm_dev, 0);
        enc.set_buffer(3, &out_norm_dev, 0);
        enc.set_bytes(4, &onorm_p);
        enc.dispatch_threadgroups(MtlSize::grid_1d(t_count * v_heads), MtlSize::grid_1d(256));
        enc.end();
    }
    cmd.commit_and_wait().map_err(|e| e.to_string())?;

    // Independent CPU FP64 oracle for GDN.
    let mut qkv_ref = vec![0.0f64; t_count * d_tot];
    let mut conv_st_ref: Vec<f64> = conv_st_init.iter().map(|&b| bf16_bits_to_f32(b) as f64).collect();
    for d in 0..d_tot {
        let mut h0 = conv_st_ref[d];
        let mut h1 = conv_st_ref[d_tot + d];
        let mut h2 = conv_st_ref[2 * d_tot + d];
        for t in 0..t_count {
            let td = t * d_tot + d;
            let cur = bf16_bits_to_f32(qkv_init[td]) as f64;
            let c = (conv_w[d * 4] as f64) * h0
                + (conv_w[d * 4 + 1] as f64) * h1
                + (conv_w[d * 4 + 2] as f64) * h2
                + (conv_w[d * 4 + 3] as f64) * cur;
            qkv_ref[td] = bf16_roundtrip_f64(silu_f64(c));
            h0 = h1;
            h1 = h2;
            h2 = cur;
        }
        conv_st_ref[d] = bf16_roundtrip_f64(h0);
        conv_st_ref[d_tot + d] = bf16_roundtrip_f64(h1);
        conv_st_ref[2 * d_tot + d] = bf16_roundtrip_f64(h2);
    }

    let mut st_ref: Vec<f64> = state_init.iter().map(|&x| x as f64).collect();
    let mut y_ref = vec![0.0f64; t_count * v_heads * head_dim];
    let ratio = v_heads / qk_heads;
    let q_scale = 1.0 / (head_dim as f64).sqrt();
    for vh in 0..v_heads {
        let qkh = vh / ratio;
        let q_off = qkh * head_dim;
        let k_off = qk_heads * head_dim + qkh * head_dim;
        let v_base = 2 * qk_heads * head_dim + vh * head_dim;
        let dt_b = dt_bias[vh] as f64;
        let neg_exp_a = -(a_log[vh] as f64).clamp(-40.0, 40.0).exp();
        for t in 0..t_count {
            let a_v = (bf16_bits_to_f32(a_in[t * v_heads + vh]) as f64) + dt_b;
            let sp = if a_v > 20.0 { a_v } else { (1.0 + a_v.max(-80.0).exp()).ln() };
            let decay = (neg_exp_a * sp).max(-80.0).exp();
            let beta = sigmoid_f64(bf16_bits_to_f32(b_in[t * v_heads + vh]) as f64);

            let t_base = t * d_tot;
            let q_sq: f64 = (0..head_dim).map(|dk| qkv_ref[t_base + q_off + dk].powi(2)).sum();
            let k_sq: f64 = (0..head_dim).map(|dk| qkv_ref[t_base + k_off + dk].powi(2)).sum();
            let inv_q = 1.0 / (q_sq + 1e-6).sqrt() * q_scale;
            let inv_k = 1.0 / (k_sq + 1e-6).sqrt();
            for dv in 0..head_dim {
                let row = (vh * head_dim + dv) * head_dim;
                let mut sk = 0.0f64;
                for dk in 0..head_dim {
                    st_ref[row + dk] *= decay;
                    sk += st_ref[row + dk] * (qkv_ref[t_base + k_off + dk] * inv_k);
                }
                let delta = (qkv_ref[t_base + v_base + dv] - sk) * beta;
                let mut o = 0.0f64;
                for dk in 0..head_dim {
                    st_ref[row + dk] += qkv_ref[t_base + k_off + dk] * inv_k * delta;
                    o += st_ref[row + dk] * (qkv_ref[t_base + q_off + dk] * inv_q);
                }
                y_ref[(t * v_heads + vh) * head_dim + dv] = bf16_roundtrip_f64(o);
            }
        }
    }

    let mut out_norm_ref = vec![0.0f64; t_count * v_heads * head_dim];
    for t in 0..t_count {
        for vh in 0..v_heads {
            let base = (t * v_heads + vh) * head_dim;
            let sq: f64 = (0..head_dim).map(|d| y_ref[base + d].powi(2)).sum();
            let inv = 1.0 / (sq / (head_dim as f64) + eps as f64).sqrt();
            for d in 0..head_dim {
                let zv = bf16_bits_to_f32(z_in[base + d]) as f64;
                out_norm_ref[base + d] =
                    bf16_roundtrip_f64(y_ref[base + d] * inv * (norm_w[d] as f64) * silu_f64(zv));
            }
        }
    }

    let mut qkv_got_b = vec![0u16; t_count * d_tot];
    let mut y_batch_b = vec![0u16; t_count * v_heads * head_dim];
    let mut y_step_b = vec![0u16; t_count * v_heads * head_dim];
    let mut onorm_b = vec![0u16; t_count * v_heads * head_dim];
    let mut st_batch_got = vec![0.0f32; v_heads * head_dim * head_dim];
    let mut st_step_got = vec![0.0f32; v_heads * head_dim * head_dim];
    qkv_dev.read_pod(0, &mut qkv_got_b).map_err(|e| e.to_string())?;
    y_batch_dev.read_pod(0, &mut y_batch_b).map_err(|e| e.to_string())?;
    y_step_dev.read_pod(0, &mut y_step_b).map_err(|e| e.to_string())?;
    out_norm_dev.read_pod(0, &mut onorm_b).map_err(|e| e.to_string())?;
    st_batch_dev.read_pod(0, &mut st_batch_got).map_err(|e| e.to_string())?;
    st_step_dev.read_pod(0, &mut st_step_got).map_err(|e| e.to_string())?;

    let to_f32_vec = |b: Vec<u16>| b.into_iter().map(bf16_bits_to_f32).collect::<Vec<_>>();
    let exp_f32 = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<_>>();
    compare_vectors("qwen4_gdn_conv4_silu", &to_f32_vec(qkv_got_b), &exp_f32(qkv_ref), 0.9995, Some(0.03))?;
    let y_batch_f32 = to_f32_vec(y_batch_b);
    let y_step_f32 = to_f32_vec(y_step_b);
    let y_exp_f32 = exp_f32(y_ref);
    compare_vectors("qwen4_gdn_recurrent_fp32(batch)", &y_batch_f32, &y_exp_f32, 0.9995, Some(0.03))?;
    compare_vectors("qwen4_gdn_recurrent_fp32(step)", &y_step_f32, &y_batch_f32, 0.9999, Some(0.02))?;
    compare_vectors("qwen4_gdn_recurrent_fp32(state)", &st_batch_got, &exp_f32(st_ref), 0.9999, Some(0.01))?;
    compare_vectors("qwen4_gdn_recurrent_fp32(state_batch_vs_step)", &st_step_got, &st_batch_got, 0.99999, Some(1e-4))?;
    compare_vectors("qwen4_gdn_out_norm_sigmoid", &to_f32_vec(onorm_b), &exp_f32(out_norm_ref), 0.9995, Some(0.03))?;
    Ok(())
}

fn check_qwen4_qsa_parity(
    ctx: &std::sync::Arc<MetalContext>,
    kernels: &Qwen4MetalKernels,
) -> Result<(), String> {
    // 1. Standalone deterministic tie-breaking test on qsa_indexer_top512 with num_blocks > budget_blocks.
    {
        let t_cnt = 1usize;
        let max_blocks = 20usize;
        let budget_blocks = 6usize;
        // Ties at 5.0 across indices {2, 7, 11, 15, 19} plus larger scores {12.0 @ 1, 9.0 @ 14, 7.0 @ 4}.
        let mut scores = vec![0.5f32; max_blocks];
        scores[1] = 12.0;
        scores[14] = 9.0;
        scores[4] = 7.0;
        for &idx in &[2usize, 7, 11, 15, 19] {
            scores[idx] = 5.0;
        }
        let sc_dev = ctx.upload_pod(&scores).map_err(|e| e.to_string())?;
        let sel_dev = ctx.alloc_zeroed(budget_blocks * 4).map_err(|e| e.to_string())?;
        let cnt_dev = ctx.alloc_zeroed(4).map_err(|e| e.to_string())?;
        let topk_p = MslQwen4QsaTopkParams {
            t_count: t_cnt as u32,
            start_pos: (max_blocks * 4 - 1) as u32,
            max_blocks: max_blocks as u32,
            budget_blocks: budget_blocks as u32,
        };
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            enc.set_pipeline(&kernels.qsa_indexer_top512);
            enc.set_buffer(0, &sc_dev, 0);
            enc.set_buffer(1, &sel_dev, 0);
            enc.set_buffer(2, &cnt_dev, 0);
            enc.set_bytes(3, &topk_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(t_cnt), MtlSize::grid_1d(256));
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut sel = vec![0u32; budget_blocks];
        let mut cnt = vec![0u32; 1];
        sel_dev.read_pod(0, &mut sel).map_err(|e| e.to_string())?;
        cnt_dev.read_pod(0, &mut cnt).map_err(|e| e.to_string())?;
        sel.sort_unstable();
        if cnt[0] != budget_blocks as u32 || sel != vec![1, 2, 4, 7, 11, 14] {
            return Err(format!(
                "qsa_indexer_top512 tie-break mismatch: cnt={} sel={:?} expected=[1, 2, 4, 7, 11, 14]",
                cnt[0], sel
            ));
        }
    }

    // 2. End-to-end QSA pipeline (prefill 16 tokens dense -> sparse decode/prefill over 6 tokens with budget=4 blocks).
    let n_q = 4usize;
    let n_kv = 2usize;
    let n_idx = 2usize;
    let head_dim = 64usize;
    let idx_head_dim = 64usize;
    let rotary_dim = 32usize;
    let budget_blocks = 4usize;
    let total_t = 22usize;
    let split1 = 16usize;
    let split2 = total_t - split1;
    let max_blocks = total_t / 4;
    let num_splits = 4usize;
    let eps = 1e-6f32;
    let attn_scale = 1.0f32 / (head_dim as f32).sqrt();

    let q_gate_all = make_bf16_vec(total_t * n_q * head_dim * 2, 840, 0.25);
    let k_all = make_bf16_vec(total_t * n_kv * head_dim, 841, 0.25);
    let v_all = make_bf16_vec(total_t * n_kv * head_dim, 842, 0.25);
    let iqk_all = make_bf16_vec(total_t * (n_idx + 1) * idx_head_dim, 843, 0.25);
    let q_norm = make_f32_vec(head_dim, 844, 0.2, 0.9);
    let k_norm = make_f32_vec(head_dim, 845, 0.2, 0.9);
    let iq_norm = make_f32_vec(idx_head_dim, 846, 0.2, 0.9);
    let k_ln_p1 = make_f32_vec(idx_head_dim, 847, 0.2, 0.9);
    let inv_freq: Vec<f32> = (0..(rotary_dim / 2))
        .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / rotary_dim as f32))
        .collect();

    let q_norm_dev = ctx.upload_pod(&q_norm).map_err(|e| e.to_string())?;
    let k_norm_dev = ctx.upload_pod(&k_norm).map_err(|e| e.to_string())?;
    let iq_norm_dev = ctx.upload_pod(&iq_norm).map_err(|e| e.to_string())?;
    let k_ln_dev = ctx.upload_pod(&k_ln_p1).map_err(|e| e.to_string())?;
    let inv_freq_dev = ctx.upload_pod(&inv_freq).map_err(|e| e.to_string())?;

    let qg_dev = ctx.upload_pod(&q_gate_all).map_err(|e| e.to_string())?;
    let k_dev = ctx.upload_pod(&k_all).map_err(|e| e.to_string())?;
    let v_dev = ctx.upload_pod(&v_all).map_err(|e| e.to_string())?;
    let iqk_dev = ctx.upload_pod(&iqk_all).map_err(|e| e.to_string())?;

    for &kv_is_int8 in &[0u32, 1u32] {
        let kv_elem_bytes = if kv_is_int8 != 0 { 1usize } else { 2usize };
        let kv_k_dev = ctx.alloc_zeroed(total_t * n_kv * head_dim * kv_elem_bytes).map_err(|e| e.to_string())?;
        let kv_v_dev = ctx.alloc_zeroed(total_t * n_kv * head_dim * kv_elem_bytes).map_err(|e| e.to_string())?;
        let kv_sk_dev = ctx.alloc_zeroed(total_t * n_kv * 4).map_err(|e| e.to_string())?;
        let kv_sv_dev = ctx.alloc_zeroed(total_t * n_kv * 4).map_err(|e| e.to_string())?;
        let raw_ik_dev = ctx.alloc_zeroed(total_t * idx_head_dim * 2).map_err(|e| e.to_string())?;
        let pooled_k_dev = ctx.alloc_zeroed(max_blocks.max(1) * idx_head_dim * 2).map_err(|e| e.to_string())?;

        // Scratch buffers sized for split1 (max chunk).
        let out_q_dev = ctx.alloc_zeroed(split1 * n_q * head_dim * 2).map_err(|e| e.to_string())?;
        let out_gate_dev = ctx.alloc_zeroed(split1 * n_q * head_dim * 2).map_err(|e| e.to_string())?;
        let out_iq_dev = ctx.alloc_zeroed(split1 * n_idx * idx_head_dim * 2).map_err(|e| e.to_string())?;
        let scores_dev = ctx.alloc_zeroed(split1 * max_blocks.max(1) * 4).map_err(|e| e.to_string())?;
        let sel_dev = ctx.alloc_zeroed(split1 * budget_blocks * 4).map_err(|e| e.to_string())?;
        let sel_cnt_dev = ctx.alloc_zeroed(split1 * 4).map_err(|e| e.to_string())?;
        let part_o_dev = ctx.alloc_zeroed(split1 * n_q * num_splits * head_dim * 4).map_err(|e| e.to_string())?;
        let part_m_dev = ctx.alloc_zeroed(split1 * n_q * num_splits * 4).map_err(|e| e.to_string())?;
        let part_l_dev = ctx.alloc_zeroed(split1 * n_q * num_splits * 4).map_err(|e| e.to_string())?;
        let out_y2_dev = ctx.alloc_zeroed(split2 * n_q * head_dim * 2).map_err(|e| e.to_string())?;

        let encode_chunk = |enc: &mut athanor_quant::MetalComputeEncoder, start_pos: usize, t_cnt: usize, y_dst: &athanor_quant::MetalBuffer| {
            let prep_p = MslQwen4QsaPrepParams {
                t_count: t_cnt as u32,
                start_pos: start_pos as u32,
                n_q: n_q as u32,
                n_kv: n_kv as u32,
                n_idx: n_idx as u32,
                head_dim: head_dim as u32,
                idx_head_dim: idx_head_dim as u32,
                rotary_dim: rotary_dim as u32,
                kv_is_int8,
                eps,
            };
            enc.set_pipeline(&kernels.qsa_qk_norm_rope_kv_append);
            enc.set_buffer(0, &qg_dev, start_pos * n_q * head_dim * 2 * 2);
            enc.set_buffer(1, &k_dev, start_pos * n_kv * head_dim * 2);
            enc.set_buffer(2, &v_dev, start_pos * n_kv * head_dim * 2);
            enc.set_buffer(3, &iqk_dev, start_pos * (n_idx + 1) * idx_head_dim * 2);
            enc.set_buffer(4, &q_norm_dev, 0);
            enc.set_buffer(5, &k_norm_dev, 0);
            enc.set_buffer(6, &iq_norm_dev, 0);
            enc.set_buffer(7, &inv_freq_dev, 0);
            enc.set_buffer(8, &out_q_dev, 0);
            enc.set_buffer(9, &out_gate_dev, 0);
            enc.set_buffer(10, &kv_k_dev, 0);
            enc.set_buffer(11, &kv_v_dev, 0);
            enc.set_buffer(12, &kv_sk_dev, 0);
            enc.set_buffer(13, &kv_sv_dev, 0);
            enc.set_buffer(14, &out_iq_dev, 0);
            enc.set_buffer(15, &raw_ik_dev, 0);
            enc.set_bytes(16, &prep_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_q + 2 * n_kv + n_idx + 1, t_cnt), MtlSize::grid_1d(256));

            let end_blocks = (start_pos + t_cnt) >> 2;
            let idx_p = MslQwen4QsaIdxParams {
                t_count: t_cnt as u32,
                start_pos: start_pos as u32,
                n_idx: n_idx as u32,
                idx_head_dim: idx_head_dim as u32,
                rotary_dim: rotary_dim as u32,
                max_blocks: max_blocks as u32,
                budget_blocks: budget_blocks as u32,
                eps,
            };
            enc.set_pipeline(&kernels.qsa_indexer_update_and_score);
            enc.set_buffer(0, &raw_ik_dev, 0);
            enc.set_buffer(1, &k_ln_dev, 0);
            enc.set_buffer(2, &inv_freq_dev, 0);
            enc.set_buffer(3, &pooled_k_dev, 0);
            enc.set_buffer(4, &out_iq_dev, 0);
            enc.set_buffer(5, &scores_dev, 0);
            enc.set_bytes(6, &idx_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(end_blocks.div_ceil(4).max(1), t_cnt), MtlSize::grid_1d(128));

            let top_p = MslQwen4QsaTopkParams {
                t_count: t_cnt as u32,
                start_pos: start_pos as u32,
                max_blocks: max_blocks as u32,
                budget_blocks: budget_blocks as u32,
            };
            enc.set_pipeline(&kernels.qsa_indexer_top512);
            enc.set_buffer(0, &scores_dev, 0);
            enc.set_buffer(1, &sel_dev, 0);
            enc.set_buffer(2, &sel_cnt_dev, 0);
            enc.set_bytes(3, &top_p);
            enc.dispatch_threadgroups(MtlSize::grid_1d(t_cnt), MtlSize::grid_1d(256));

            let attn_p = MslQwen4QsaAttnParams {
                t_count: t_cnt as u32,
                start_pos: start_pos as u32,
                n_q: n_q as u32,
                n_kv: n_kv as u32,
                head_dim: head_dim as u32,
                num_splits: num_splits as u32,
                kv_is_int8,
                budget_blocks: budget_blocks as u32,
                attn_scale,
                _pad0: 0,
            };
            enc.set_pipeline(&kernels.qsa_attention_splitk);
            enc.set_buffer(0, &out_q_dev, 0);
            enc.set_buffer(1, &kv_k_dev, 0);
            enc.set_buffer(2, &kv_v_dev, 0);
            enc.set_buffer(3, &kv_sk_dev, 0);
            enc.set_buffer(4, &kv_sv_dev, 0);
            enc.set_buffer(5, &sel_dev, 0);
            enc.set_buffer(6, &sel_cnt_dev, 0);
            enc.set_buffer(7, &part_o_dev, 0);
            enc.set_buffer(8, &part_m_dev, 0);
            enc.set_buffer(9, &part_l_dev, 0);
            enc.set_bytes(10, &attn_p);
            enc.dispatch_threadgroups(MtlSize::new(num_splits, n_q, t_cnt), MtlSize::grid_1d(256));

            let merge_p = MslQwen4QsaMergeParams {
                t_count: t_cnt as u32,
                n_q: n_q as u32,
                head_dim: head_dim as u32,
                num_splits: num_splits as u32,
            };
            enc.set_pipeline(&kernels.qsa_attention_merge_sigmoid);
            enc.set_buffer(0, &part_o_dev, 0);
            enc.set_buffer(1, &part_m_dev, 0);
            enc.set_buffer(2, &part_l_dev, 0);
            enc.set_buffer(3, &out_gate_dev, 0);
            enc.set_buffer(4, y_dst, 0);
            enc.set_bytes(5, &merge_p);
            enc.dispatch_threadgroups(MtlSize::grid_2d(n_q, t_cnt), MtlSize::grid_1d(256));
        };

        let out_y1_dev = ctx.alloc_zeroed(split1 * n_q * head_dim * 2).map_err(|e| e.to_string())?;
        let mut cmd = ctx.command_buffer().map_err(|e| e.to_string())?;
        {
            let mut enc = cmd.compute_encoder().map_err(|e| e.to_string())?;
            encode_chunk(&mut enc, 0, split1, &out_y1_dev);
            encode_chunk(&mut enc, split1, split2, &out_y2_dev);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;

        // Independent CPU FP64 oracle for split2 (covers both dense prefix blocks and sparse top-K selection).
        let norm_rope = |vals: &[f64], w: &[f32], dim: usize, pos: usize| -> Vec<f64> {
            let sq: f64 = vals.iter().map(|v| v * v).sum();
            let inv = 1.0 / (sq / (dim as f64) + eps as f64).sqrt();
            let mut out: Vec<f64> = (0..dim).map(|d| vals[d] * inv * (w[d] as f64)).collect();
            let half = rotary_dim / 2;
            for i in 0..half {
                let ang = (pos as f64) * (inv_freq[i] as f64);
                let (sn, cs) = ang.sin_cos();
                let x0 = out[i];
                let x1 = out[i + half];
                out[i] = x0 * cs - x1 * sn;
                out[i + half] = x1 * cs + x0 * sn;
            }
            out
        };

        let mut k_cache_f64 = vec![vec![0.0f64; head_dim]; total_t * n_kv];
        let mut v_cache_f64 = vec![vec![0.0f64; head_dim]; total_t * n_kv];
        for pos in 0..total_t {
            for kh in 0..n_kv {
                let base = (pos * n_kv + kh) * head_dim;
                let kf: Vec<f64> = (0..head_dim).map(|d| bf16_bits_to_f32(k_all[base + d]) as f64).collect();
                let vf: Vec<f64> = (0..head_dim).map(|d| bf16_bits_to_f32(v_all[base + d]) as f64).collect();
                k_cache_f64[pos * n_kv + kh] = norm_rope(&kf, &k_norm, head_dim, pos);
                v_cache_f64[pos * n_kv + kh] = vf;
            }
        }
        let mut pooled_k_f64 = vec![vec![0.0f64; idx_head_dim]; max_blocks];
        for b in 0..max_blocks {
            let mut mean4 = vec![0.0f64; idx_head_dim];
            for sub in 0..4 {
                let pos = b * 4 + sub;
                let base = pos * (n_idx + 1) * idx_head_dim + n_idx * idx_head_dim;
                for d in 0..idx_head_dim {
                    mean4[d] += (bf16_bits_to_f32(iqk_all[base + d]) as f64) * 0.25;
                }
            }
            pooled_k_f64[b] = norm_rope(&mean4, &k_ln_p1, idx_head_dim, b * 4);
        }

        let mut y2_ref = vec![0.0f64; split2 * n_q * head_dim];
        let q_per_kv = n_q / n_kv;
        for t in 0..split2 {
            let pos = split1 + t;
            let seq_len = pos + 1;
            let num_blocks = seq_len >> 2;
            let tail_start = num_blocks << 2;
            let selected_blocks: Vec<usize> = if num_blocks <= budget_blocks {
                (0..num_blocks).collect()
            } else {
                let mut iq_heads = Vec::with_capacity(n_idx);
                for ih in 0..n_idx {
                    let base = pos * (n_idx + 1) * idx_head_dim + ih * idx_head_dim;
                    let iv: Vec<f64> = (0..idx_head_dim).map(|d| bf16_bits_to_f32(iqk_all[base + d]) as f64).collect();
                    iq_heads.push(norm_rope(&iv, &iq_norm, idx_head_dim, pos));
                }
                let mut blk_scores: Vec<(f32, usize)> = (0..num_blocks)
                    .map(|b| {
                        let mut sc = 0.0f64;
                        for iq in &iq_heads {
                            let dot: f64 = (0..idx_head_dim).map(|d| iq[d] * pooled_k_f64[b][d]).sum();
                            sc += dot.max(0.0);
                        }
                        let s = (sc * 0.088388348f64) as f32;
                        (if s <= 0.0 { 0.0 } else { s }, b)
                    })
                    .collect();
                blk_scores.sort_by(|a, b| {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                });
                blk_scores.into_iter().take(budget_blocks).map(|(_, b)| b).collect()
            };

            let mut vis_positions = Vec::new();
            for b in selected_blocks {
                for sub in 0..4 {
                    vis_positions.push(b * 4 + sub);
                }
            }
            for vp in tail_start..seq_len {
                vis_positions.push(vp);
            }

            for qh in 0..n_q {
                let kvh = qh / q_per_kv;
                let base_in = (pos * n_q + qh) * head_dim * 2;
                let qf: Vec<f64> = (0..head_dim).map(|d| bf16_bits_to_f32(q_gate_all[base_in + d]) as f64).collect();
                let qr = norm_rope(&qf, &q_norm, head_dim, pos);
                let mut logits = Vec::with_capacity(vis_positions.len());
                let mut max_l = f64::NEG_INFINITY;
                for &vp in &vis_positions {
                    let dot: f64 = (0..head_dim).map(|d| qr[d] * k_cache_f64[vp * n_kv + kvh][d]).sum();
                    let s = dot * (attn_scale as f64);
                    max_l = max_l.max(s);
                    logits.push(s);
                }
                let exps: Vec<f64> = logits.iter().map(|&s| (s - max_l).exp()).collect();
                let sum_e: f64 = exps.iter().sum();
                let out_base = (t * n_q + qh) * head_dim;
                for d in 0..head_dim {
                    let mut o = 0.0f64;
                    for (vi, &vp) in vis_positions.iter().enumerate() {
                        o += (exps[vi] / sum_e) * v_cache_f64[vp * n_kv + kvh][d];
                    }
                    let gv = bf16_bits_to_f32(q_gate_all[base_in + head_dim + d]) as f64;
                    y2_ref[out_base + d] = o * sigmoid_f64(gv);
                }
            }
        }

        let mut y2_got_b = vec![0u16; split2 * n_q * head_dim];
        out_y2_dev.read_pod(0, &mut y2_got_b).map_err(|e| e.to_string())?;
        let y2_got: Vec<f32> = y2_got_b.into_iter().map(bf16_bits_to_f32).collect();
        let y2_exp: Vec<f32> = y2_ref.into_iter().map(|x| x as f32).collect();
        let min_cos = if kv_is_int8 != 0 { 0.995 } else { 0.9995 };
        let max_abs = if kv_is_int8 != 0 { Some(0.05) } else { Some(0.03) };
        compare_vectors(&format!("qwen4_qsa_end_to_end(kv_is_int8={kv_is_int8})"), &y2_got, &y2_exp, min_cos, max_abs)?;
    }

    Ok(())
}

fn cell_qwen4_parity() -> Result<(), String> {
    let ctx = MetalContext::open(0).map_err(|e| e.to_string())?;
    let kernels = Qwen4MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;
    check_qwen4_hyperconn_parity(&ctx, &kernels)?;
    check_qwen4_ple_parity(&ctx, &kernels)?;
    check_qwen4_gdn_parity(&ctx, &kernels)?;
    check_qwen4_qsa_parity(&ctx, &kernels)?;
    Ok(())
}
