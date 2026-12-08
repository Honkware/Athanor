use athanor_quant::msl::{
    MslAttnParams, MslEmbedParams, MslLinearParams, MslLmHeadParams, MslNormParams,
    MslQkNormRopeParams, build_all_unified_msl_modules,
};
use athanor_quant::{MetalContext, MtlSize};
use athanor_runtime::metal::{MetalKernels, quantize_bf16_to_fp8_host, quantize_bf16_to_nvfp4_host};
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
    if total_kernels != 29 {
        return Err(format!("expected 29 MSL kernels, verified {total_kernels}"));
    }
    Ok(())
}

fn cell_shader_compile_all() -> Result<(), String> {
    let ctx = MetalContext::open(0).map_err(|e| e.to_string())?;
    MetalKernels::compile_and_load(&ctx).map_err(|e| e.to_string())?;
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

    // NVFP4 gemv (with/without Hadamard) + linear (with Hadamard).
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
            enc.set_pipeline(&kernels.gemv_nvfp4);
            enc.set_buffer(0, &x_dev, 0);
            enc.set_buffer(1, &p_dev, 0);
            enc.set_buffer(2, &s_dev, 0);
            enc.set_buffer(3, &s2_dev, 0);
            enc.set_buffer(4, &out_bf16, 0);
            enc.set_buffer(5, &out_f32, 0);
            enc.set_bytes(6, &p_t1);
            enc.dispatch_threadgroups(MtlSize::grid_1d(rows.div_ceil(8)), tg);
            enc.end();
        }
        cmd.commit_and_wait().map_err(|e| e.to_string())?;
        let mut got_b = vec![0u16; rows];
        out_bf16.read_pod(0, &mut got_b).map_err(|e| e.to_string())?;
        let got: Vec<f32> = got_b.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        compare_vectors(
            if use_had { "gemv_nvfp4_had" } else { "gemv_nvfp4_nohad" },
            &got,
            &ref_t1,
            0.97,
            None,
        )?;

        if use_had {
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
