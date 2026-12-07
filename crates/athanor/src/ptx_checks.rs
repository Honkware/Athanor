use athanor_quant::blocks::{UE4M3_LUT, decode_ue4m3};
use athanor_quant::ptx::build_all_unified_modules;
use athanor_quant::{
    CudaBuffer, CudaDriverContext, CudaStream, HyperConeIndex, PtxTarget, build_hot_vocab_ids,
    pack_bf16_mma_16x32,
};
use athanor_runtime::qwen4::{
    DenseQuantMode, GpuQuantScratch, QuantLinear, Qwen4Kernels, build_rademacher_signs,
    dequant_nvfp4_row_f32, quantize_bf16_matrix_gpu, upload_slice,
};
use athanor_runtime::unified::UnifiedKernels;
use athanor_verify::kernel_check::CellTracker;
use std::ptr::addr_of_mut;
use std::sync::Arc;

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

fn make_f32_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0xA24B_AED4_963E_E407;
    (0..len).map(|_| lcg_next(&mut s) * scale).collect()
}

fn alloc_dev_bytes(
    ctx: &CudaDriverContext,
    stream: &CudaStream,
    bytes: usize,
) -> Result<CudaBuffer, String> {
    let buf = ctx.alloc(bytes.max(4)).map_err(|e| e.to_string())?;
    buf.memset_zero_async(buf.bytes, stream).map_err(|e| e.to_string())?;
    Ok(buf)
}

fn cosine_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na <= 0.0 || nb <= 0.0 {
        return 1.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn init_ptx_context() -> Result<(Arc<CudaDriverContext>, CudaStream, PtxTarget, Qwen4Kernels), String> {
    let ctx = CudaDriverContext::open(0).map_err(|e| e.to_string())?;
    ctx.make_current().map_err(|e| e.to_string())?;
    let stream = ctx.new_stream().map_err(|e| e.to_string())?;
    let target = PtxTarget::from_device(&ctx.info);
    let kernels = Qwen4Kernels::compile_and_load(&ctx, target).map_err(|e| e.to_string())?;
    Ok((ctx, stream, target, kernels))
}

#[allow(clippy::too_many_arguments)]
pub fn run_ptx_checks(
    tracker: &mut CellTracker,
    matches_filter: &dyn Fn(&str) -> bool,
) -> anyhow::Result<()> {
    if matches_filter("ptx.module_jit_all") {
        tracker.run_cell("ptx.module_jit_all", || {
            let (ctx, _stream, target, _kernels) = init_ptx_context()?;
            let modules = build_all_unified_modules(target);
            if modules.len() != 7 {
                return Err(format!("expected 7 unified PTX modules, got {}", modules.len()));
            }
            for (name, ptx) in &modules {
                if ptx.is_empty() {
                    return Err(format!("empty PTX module {name}"));
                }
                ctx.load_ptx(ptx).map_err(|e| format!("JIT {name}: {e}"))?;
            }
            UnifiedKernels::compile_and_load(&ctx, target).map_err(|e| e.to_string())?;
            Ok(())
        })?;
    }

    if matches_filter("ptx.linear_nvfp4_parity") {
        tracker.run_cell("ptx.linear_nvfp4_parity", cell_linear_nvfp4)?;
    }

    if matches_filter("ptx.linear_fp8_parity") {
        tracker.run_cell("ptx.linear_fp8_parity", cell_linear_fp8)?;
    }

    if matches_filter("ptx.gr_ple_parity") {
        tracker.run_cell("ptx.gr_ple_parity", cell_gr_ple)?;
    }

    if matches_filter("ptx.gdn_chronostate_parity") {
        tracker.run_cell("ptx.gdn_chronostate_parity", cell_gdn_chronostate)?;
    }

    if matches_filter("ptx.qsa_sparse_parity") {
        tracker.run_cell("ptx.qsa_sparse_parity", cell_qsa_sparse)?;
    }

    if matches_filter("ptx.moe_dedup_parity") {
        tracker.run_cell("ptx.moe_dedup_parity", cell_moe_dedup)?;
    }

    if matches_filter("ptx.hypercone_exact_parity") {
        tracker.run_cell("ptx.hypercone_exact_parity", cell_hypercone_exact)?;
    }

    if matches_filter("ptx.dflash2_block_parity") {
        tracker.run_cell("ptx.dflash2_block_parity", cell_dflash2_block)?;
    }

    if matches_filter("ptx.transformer_parity") {
        tracker.run_cell("ptx.transformer_parity", cell_transformer_parity)?;
    }

    Ok(())
}

fn cell_linear_fp8() -> Result<(), String> {
    let (ctx, stream, _target, kernels) = init_ptx_context()?;
    let mut scratch = GpuQuantScratch::new(&ctx, 128 * 3072).map_err(|e| e.to_string())?;

    for (rows, cols, t_count, with_outliers) in [
        (64usize, 512usize, 4usize, false),
        (64usize, 3072usize, 4usize, true),
    ] {
        let w_bf16 = make_bf16_vec(rows * cols, 301 + (cols as u64), 0.2);
        let mut x_bf16 = make_bf16_vec(t_count * cols, 401 + (cols as u64), 0.25);
        if with_outliers {
            x_bf16[0] = f32_to_bf16_bits(1500.0);
            x_bf16[2 * cols + 17] = f32_to_bf16_bits(-1200.0);
        }

        let x_dev = upload_slice(&ctx, &stream, &x_bf16).map_err(|e| e.to_string())?;
        let y_t1_dev = alloc_dev_bytes(&ctx, &stream, rows * 2)?;
        let y_tm_dev = alloc_dev_bytes(&ctx, &stream, t_count * rows * 4)?;
        let q = quantize_bf16_matrix_gpu(
            &ctx,
            &stream,
            &kernels,
            &mut scratch,
            &w_bf16,
            rows,
            cols,
            DenseQuantMode::Fp8,
        )
        .map_err(|e| e.to_string())?;

        let QuantLinear::Fp8 { w, scales, .. } = &q else {
            return Err("expected Fp8 linear weights".into());
        };

        let mut xp = x_dev.dev_ptr();
        let mut wp = w.dev_ptr();
        let mut sp = scales.dev_ptr();
        let mut yt1 = y_t1_dev.dev_ptr();
        let mut ytm = y_tm_dev.dev_ptr();
        let mut aux = 0u64;
        let mut xs = 0u64;
        let mut n_u = rows as u32;
        let mut c_u = cols as u32;
        let mut t_u = t_count as u32;

        let mut p_t1 = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(wp).cast(),
            addr_of_mut!(sp).cast(),
            addr_of_mut!(yt1).cast(),
            addr_of_mut!(aux).cast(),
            addr_of_mut!(xs).cast(),
            addr_of_mut!(n_u).cast(),
            addr_of_mut!(c_u).cast(),
        ];
        // SAFETY: Buffers and kernel params match gemv_fp8_t1_bf16 contract.
        unsafe {
            kernels
                .gemv_fp8_t1_bf16
                .launch((n_u.div_ceil(8), 1, 1), (128, 1, 1), c_u * 4, &stream, false, &mut p_t1)
                .map_err(|e| e.to_string())?;
        }

        let mut p_tm = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(wp).cast(),
            addr_of_mut!(sp).cast(),
            addr_of_mut!(ytm).cast(),
            addr_of_mut!(aux).cast(),
            addr_of_mut!(xs).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(n_u).cast(),
            addr_of_mut!(c_u).cast(),
        ];
        // SAFETY: Buffers and kernel params match linear_fp8_f32 contract.
        unsafe {
            kernels
                .linear_fp8_f32
                .launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    false,
                    &mut p_tm,
                )
                .map_err(|e| e.to_string())?;
        }

        let mut y_t1_host = vec![0u16; rows];
        let mut y_tm_host = vec![0.0f32; t_count * rows];
        y_t1_dev.dtoh_async(&mut y_t1_host, &stream).map_err(|e| e.to_string())?;
        y_tm_dev.dtoh_async(&mut y_tm_host, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        for r in 0..rows {
            let g1 = bf16_bits_to_f32(y_t1_host[r]) as f64;
            let gm = y_tm_host[r] as f64;
            let tol = 0.05f64.max(gm.abs() * 2e-2);
            if (g1 - gm).abs() > tol {
                return Err(format!("fp8 cols={cols} t1 vs tm row {r}: {g1} vs {gm}"));
            }
        }

        let mut gpu_all = Vec::with_capacity(t_count * rows);
        let mut ref_all = Vec::with_capacity(t_count * rows);
        for t in 0..t_count {
            for r in 0..rows {
                let mut sum = 0.0f64;
                for c in 0..cols {
                    sum += (bf16_bits_to_f32(w_bf16[r * cols + c]) as f64)
                        * (bf16_bits_to_f32(x_bf16[t * cols + c]) as f64);
                }
                gpu_all.push(y_tm_host[t * rows + r] as f64);
                ref_all.push(sum);
            }
        }
        let cos = cosine_f64(&gpu_all, &ref_all);
        if !(cos >= 0.998) {
            return Err(format!("fp8 cols={cols} cosine {cos:.5} < 0.998"));
        }
    }

    {
        let inter = 64usize;
        let cols = 1024usize;
        let t_count = 4usize;
        let g_bf16 = make_bf16_vec(inter * cols, 501, 0.2);
        let u_bf16 = make_bf16_vec(inter * cols, 502, 0.2);
        let x_bf16 = make_bf16_vec(t_count * cols, 503, 0.25);
        let mut comb = Vec::with_capacity(g_bf16.len() + u_bf16.len());
        comb.extend_from_slice(&g_bf16);
        comb.extend_from_slice(&u_bf16);

        let x_dev = upload_slice(&ctx, &stream, &x_bf16).map_err(|e| e.to_string())?;
        let y_t1_dev = alloc_dev_bytes(&ctx, &stream, inter * 2)?;
        let y_tm_dev = alloc_dev_bytes(&ctx, &stream, t_count * inter * 2)?;
        let q = quantize_bf16_matrix_gpu(
            &ctx,
            &stream,
            &kernels,
            &mut scratch,
            &comb,
            inter * 2,
            cols,
            DenseQuantMode::Fp8,
        )
        .map_err(|e| e.to_string())?;

        let QuantLinear::Fp8 { w, scales, .. } = &q else {
            return Err("expected Fp8 swiglu weights".into());
        };

        let mut xp = x_dev.dev_ptr();
        let mut wp = w.dev_ptr();
        let mut sp = scales.dev_ptr();
        let mut yt1 = y_t1_dev.dev_ptr();
        let mut ytm = y_tm_dev.dev_ptr();
        let mut aux = 0u64;
        let mut xs = 0u64;
        let mut n_u = inter as u32;
        let mut c_u = cols as u32;
        let mut t_u = t_count as u32;

        let mut p_t1 = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(wp).cast(),
            addr_of_mut!(sp).cast(),
            addr_of_mut!(yt1).cast(),
            addr_of_mut!(aux).cast(),
            addr_of_mut!(xs).cast(),
            addr_of_mut!(n_u).cast(),
            addr_of_mut!(c_u).cast(),
        ];
        // SAFETY: Buffers match gemv_fp8_t1_swiglu contract.
        unsafe {
            kernels
                .gemv_fp8_t1_swiglu
                .launch((n_u.div_ceil(4), 1, 1), (128, 1, 1), c_u * 4, &stream, false, &mut p_t1)
                .map_err(|e| e.to_string())?;
        }

        let mut p_tm = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(wp).cast(),
            addr_of_mut!(sp).cast(),
            addr_of_mut!(ytm).cast(),
            addr_of_mut!(aux).cast(),
            addr_of_mut!(xs).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(n_u).cast(),
            addr_of_mut!(c_u).cast(),
        ];
        // SAFETY: Buffers match linear_fp8_swiglu contract.
        unsafe {
            kernels
                .linear_fp8_swiglu
                .launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    false,
                    &mut p_tm,
                )
                .map_err(|e| e.to_string())?;
        }

        let mut y_t1_host = vec![0u16; inter];
        let mut y_tm_host = vec![0u16; t_count * inter];
        y_t1_dev.dtoh_async(&mut y_t1_host, &stream).map_err(|e| e.to_string())?;
        y_tm_dev.dtoh_async(&mut y_tm_host, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        for r in 0..inter {
            let g1 = bf16_bits_to_f32(y_t1_host[r]) as f64;
            let gm = bf16_bits_to_f32(y_tm_host[r]) as f64;
            let tol = 0.05f64.max(gm.abs() * 2e-2);
            if (g1 - gm).abs() > tol {
                return Err(format!("fp8 swiglu t1 vs tm row {r}: {g1} vs {gm}"));
            }
        }

        let mut gpu_all = Vec::with_capacity(t_count * inter);
        let mut ref_all = Vec::with_capacity(t_count * inter);
        for t in 0..t_count {
            for r in 0..inter {
                let mut gd = 0.0f64;
                let mut ud = 0.0f64;
                for c in 0..cols {
                    let xv = bf16_bits_to_f32(x_bf16[t * cols + c]) as f64;
                    gd += (bf16_bits_to_f32(g_bf16[r * cols + c]) as f64) * xv;
                    ud += (bf16_bits_to_f32(u_bf16[r * cols + c]) as f64) * xv;
                }
                let sw = (gd / (1.0 + (-gd).exp())) * ud;
                gpu_all.push(bf16_bits_to_f32(y_tm_host[t * inter + r]) as f64);
                ref_all.push(sw);
            }
        }
        let cos = cosine_f64(&gpu_all, &ref_all);
        if !(cos >= 0.998) {
            return Err(format!("fp8 swiglu cosine {cos:.5} < 0.998"));
        }
    }

    Ok(())
}

fn cell_linear_nvfp4() -> Result<(), String> {
    let (ctx, stream, target, kernels) = init_ptx_context()?;
    let mut scratch = GpuQuantScratch::new(&ctx, 64 * 512).map_err(|e| e.to_string())?;
    let rows = 64usize;
    let cols = 512usize;
    let t_count = 4usize;

    let w_bf16 = make_bf16_vec(rows * cols, 101, 0.2);
    let x_bf16 = make_bf16_vec(t_count * cols, 202, 0.25);
    let x_dev = upload_slice(&ctx, &stream, &x_bf16).map_err(|e| e.to_string())?;
    let y_t1_dev = alloc_dev_bytes(&ctx, &stream, rows * 2)?;
    let y_tm_dev = alloc_dev_bytes(&ctx, &stream, t_count * rows * 4)?;

    for (mode, had) in [
        (DenseQuantMode::Nvfp4NoHad, 0u32),
        (DenseQuantMode::Nvfp4, 1u32),
    ] {
        let q = quantize_bf16_matrix_gpu(
            &ctx,
            &stream,
            &kernels,
            &mut scratch,
            &w_bf16,
            rows,
            cols,
            mode,
        )
        .map_err(|e| e.to_string())?;

        let QuantLinear::Nvfp4 {
            packed,
            scales,
            scale2,
            ..
        } = &q
        else {
            return Err("expected Nvfp4 linear weights".into());
        };

        let mut xp = x_dev.dev_ptr();
        let mut wp = packed.dev_ptr();
        let mut sp = scales.dev_ptr();
        let mut s2p = scale2.dev_ptr();
        let mut yt1 = y_t1_dev.dev_ptr();
        let mut ytm = y_tm_dev.dev_ptr();
        let mut aux = 0u64;
        let mut xs = 0u64;
        let mut n_u = rows as u32;
        let mut c_u = cols as u32;
        let mut t_u = t_count as u32;
        let mut had_u = had;

        let mut p_t1 = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(wp).cast(),
            addr_of_mut!(sp).cast(),
            addr_of_mut!(s2p).cast(),
            addr_of_mut!(yt1).cast(),
            addr_of_mut!(aux).cast(),
            addr_of_mut!(xs).cast(),
            addr_of_mut!(n_u).cast(),
            addr_of_mut!(c_u).cast(),
            addr_of_mut!(had_u).cast(),
        ];
        // SAFETY: Buffers and kernel params match gemv_nvfp4_t1_bf16 contract.
        unsafe {
            kernels
                .gemv_nvfp4_t1_bf16
                .launch(
                    (n_u.div_ceil(8), 1, 1),
                    (128, 1, 1),
                    16 + c_u * 2 + c_u.saturating_sub(2048) * 4,
                    &stream,
                    false,
                    &mut p_t1,
                )
                .map_err(|e| e.to_string())?;
        }

        let mut p_tm = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(wp).cast(),
            addr_of_mut!(sp).cast(),
            addr_of_mut!(s2p).cast(),
            addr_of_mut!(ytm).cast(),
            addr_of_mut!(aux).cast(),
            addr_of_mut!(xs).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(n_u).cast(),
            addr_of_mut!(c_u).cast(),
            addr_of_mut!(had_u).cast(),
        ];
        // SAFETY: Buffers and kernel params match linear_nvfp4_f32 (16 rows/CTA, T_CHUNK=8) contract.
        unsafe {
            kernels
                .linear_nvfp4_f32
                .launch(
                    (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                    (256, 1, 1),
                    0,
                    &stream,
                    false,
                    &mut p_tm,
                )
                .map_err(|e| e.to_string())?;
        }

        let mut y_t1_host = vec![0u16; rows];
        let mut y_tm_host = vec![0.0f32; t_count * rows];
        y_t1_dev
            .dtoh_async(&mut y_t1_host, &stream)
            .map_err(|e| e.to_string())?;
        y_tm_dev
            .dtoh_async(&mut y_tm_host, &stream)
            .map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        // Check T=1 matches token 0 of T=4 and compares cleanly against CPU reference.
        for r in 0..rows {
            let g1 = bf16_bits_to_f32(y_t1_host[r]);
            let gm = y_tm_host[r];
            if (g1 - gm).abs() > 0.03 {
                return Err(format!("had={had} t1 vs tm mismatch row {r}: {g1} vs {gm}"));
            }
        }

        if had == 0 {
            let mut h_p = vec![0u8; packed.bytes];
            let mut h_s = vec![0u8; scales.bytes];
            let mut h_s2 = [0.0f32; 1];
            packed.dtoh_async(&mut h_p, &stream).map_err(|e| e.to_string())?;
            scales.dtoh_async(&mut h_s, &stream).map_err(|e| e.to_string())?;
            scale2.dtoh_async(&mut h_s2, &stream).map_err(|e| e.to_string())?;
            stream.sync().map_err(|e| e.to_string())?;

            let mut row_f32 = vec![0.0f32; cols];
            let mut gpu_all = Vec::with_capacity(t_count * rows);
            let mut ref_all = Vec::with_capacity(t_count * rows);
            for r in 0..rows {
                dequant_nvfp4_row_f32(
                    &h_p[r * (cols / 2)..(r + 1) * (cols / 2)],
                    &h_s[r * (cols / 16)..(r + 1) * (cols / 16)],
                    h_s2[0],
                    cols,
                    &mut row_f32,
                );
                for t in 0..t_count {
                    let mut sum = 0.0f64;
                    for c in 0..cols {
                        sum += (row_f32[c] as f64) * (bf16_bits_to_f32(x_bf16[t * cols + c]) as f64);
                    }
                    let got = y_tm_host[t * rows + r] as f64;
                    let diff = (got - sum).abs();
                    if diff > 2e-2 {
                        return Err(format!("nvfp4 parity err ({t},{r}): {diff} ({got} vs {sum})"));
                    }
                    gpu_all.push(got);
                    ref_all.push(sum);
                }
            }
            if cosine_f64(&gpu_all, &ref_all) < 0.999 {
                return Err("nvfp4 dequant cosine below 0.999".into());
            }
        } else {
            let mut gpu_all = Vec::with_capacity(t_count * rows);
            let mut ref_all = Vec::with_capacity(t_count * rows);
            for t in 0..t_count {
                for r in 0..rows {
                    let mut sum = 0.0f64;
                    for c in 0..cols {
                        sum += (bf16_bits_to_f32(w_bf16[r * cols + c]) as f64)
                            * (bf16_bits_to_f32(x_bf16[t * cols + c]) as f64);
                    }
                    gpu_all.push(y_tm_host[t * rows + r] as f64);
                    ref_all.push(sum);
                }
            }
            let cos = cosine_f64(&gpu_all, &ref_all);
            if cos < 0.995 {
                return Err(format!("WHT-NVFP4 cosine {cos:.5} < 0.995"));
            }
        }

        // Verify 4-way fused NVFP4 launches match separate single-matrix outputs bit-identically.
        let slice_ns = [16usize, 24, 8, 16];
        let mut s_offs = [0usize; 4];
        let mut cur_r = 0usize;
        for i in 0..4 {
            s_offs[i] = cur_r;
            cur_r += slice_ns[i];
        }
        let y_sep_t1 = alloc_dev_bytes(&ctx, &stream, rows * 2)?;
        let y_4w_t1 = alloc_dev_bytes(&ctx, &stream, rows * 2)?;
        let y_sep_tm = alloc_dev_bytes(&ctx, &stream, t_count * rows * 2)?;
        let y_4w_tm = alloc_dev_bytes(&ctx, &stream, t_count * rows * 2)?;
        let seg_mats: Vec<QuantLinear> = (0..4)
            .map(|i| {
                let r0 = s_offs[i];
                let rn = slice_ns[i];
                quantize_bf16_matrix_gpu(
                    &ctx,
                    &stream,
                    &kernels,
                    &mut scratch,
                    &w_bf16[r0 * cols..(r0 + rn) * cols],
                    rn,
                    cols,
                    mode,
                )
                .map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut wp_arr = [0u64; 4];
        let mut ws_arr = [0u64; 4];
        let mut s2_arr = [0u64; 4];
        let mut o_sep_t1 = [0u64; 4];
        let mut o_4w_t1 = [0u64; 4];
        let mut o_sep_tm = [0u64; 4];
        let mut o_4w_tm = [0u64; 4];
        let mut n_arr = [0u32; 4];
        let mut e_t1 = [0u32; 4];
        let mut e_tm = [0u32; 4];
        let mut a1 = 0u32;
        let mut a8 = 0u32;
        for (i, m) in seg_mats.iter().enumerate() {
            let QuantLinear::Nvfp4 { packed, scales, scale2, rows: rn, .. } = m else {
                return Err("expected Nvfp4 segment".into());
            };
            wp_arr[i] = packed.dev_ptr();
            ws_arr[i] = scales.dev_ptr();
            s2_arr[i] = scale2.dev_ptr();
            n_arr[i] = *rn;
            a1 += (*rn).div_ceil(8);
            a8 += (*rn).div_ceil(16);
            e_t1[i] = a1;
            e_tm[i] = a8;
            o_sep_t1[i] = y_sep_t1.slice_ptr(s_offs[i] * 2);
            o_4w_t1[i] = y_4w_t1.slice_ptr(s_offs[i] * 2);
            o_sep_tm[i] = y_sep_tm.slice_ptr(s_offs[i] * t_count * 2);
            o_4w_tm[i] = y_4w_tm.slice_ptr(s_offs[i] * t_count * 2);

            let mut sxp = xp;
            let mut swp = wp_arr[i];
            let mut sws = ws_arr[i];
            let mut ss2 = s2_arr[i];
            let mut so1 = o_sep_t1[i];
            let mut so8 = o_sep_tm[i];
            let mut sn = n_arr[i];
            let mut p1 = [
                addr_of_mut!(sxp).cast(),
                addr_of_mut!(swp).cast(),
                addr_of_mut!(sws).cast(),
                addr_of_mut!(ss2).cast(),
                addr_of_mut!(so1).cast(),
                addr_of_mut!(aux).cast(),
                addr_of_mut!(xs).cast(),
                addr_of_mut!(sn).cast(),
                addr_of_mut!(c_u).cast(),
                addr_of_mut!(had_u).cast(),
            ];
            let mut p8 = [
                addr_of_mut!(sxp).cast(),
                addr_of_mut!(swp).cast(),
                addr_of_mut!(sws).cast(),
                addr_of_mut!(ss2).cast(),
                addr_of_mut!(so8).cast(),
                addr_of_mut!(aux).cast(),
                addr_of_mut!(xs).cast(),
                addr_of_mut!(t_u).cast(),
                addr_of_mut!(sn).cast(),
                addr_of_mut!(c_u).cast(),
                addr_of_mut!(had_u).cast(),
            ];
            // SAFETY: Standalone per-segment BF16 NVFP4 launches match buffer bounds cleanly.
            unsafe {
                kernels
                    .gemv_nvfp4_t1_bf16
                    .launch(
                        (sn.div_ceil(8), 1, 1),
                        (128, 1, 1),
                        16 + c_u * 2 + c_u.saturating_sub(2048) * 4,
                        &stream,
                        false,
                        &mut p1,
                    )
                    .map_err(|e| e.to_string())?;
                kernels
                    .linear_nvfp4_bf16
                    .launch(
                        (sn.div_ceil(16), t_u.div_ceil(8), 1),
                        (256, 1, 1),
                        0,
                        &stream,
                        false,
                        &mut p8,
                    )
                    .map_err(|e| e.to_string())?;
            }
        }
        let mut p_4w1 = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(wp_arr[0]).cast(),
            addr_of_mut!(ws_arr[0]).cast(),
            addr_of_mut!(s2_arr[0]).cast(),
            addr_of_mut!(o_4w_t1[0]).cast(),
            addr_of_mut!(n_arr[0]).cast(),
            addr_of_mut!(e_t1[0]).cast(),
            addr_of_mut!(wp_arr[1]).cast(),
            addr_of_mut!(ws_arr[1]).cast(),
            addr_of_mut!(s2_arr[1]).cast(),
            addr_of_mut!(o_4w_t1[1]).cast(),
            addr_of_mut!(n_arr[1]).cast(),
            addr_of_mut!(e_t1[1]).cast(),
            addr_of_mut!(wp_arr[2]).cast(),
            addr_of_mut!(ws_arr[2]).cast(),
            addr_of_mut!(s2_arr[2]).cast(),
            addr_of_mut!(o_4w_t1[2]).cast(),
            addr_of_mut!(n_arr[2]).cast(),
            addr_of_mut!(e_t1[2]).cast(),
            addr_of_mut!(wp_arr[3]).cast(),
            addr_of_mut!(ws_arr[3]).cast(),
            addr_of_mut!(s2_arr[3]).cast(),
            addr_of_mut!(o_4w_t1[3]).cast(),
            addr_of_mut!(n_arr[3]).cast(),
            addr_of_mut!(e_t1[3]).cast(),
            addr_of_mut!(c_u).cast(),
            addr_of_mut!(had_u).cast(),
        ];
        let mut p_4w8 = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(wp_arr[0]).cast(),
            addr_of_mut!(ws_arr[0]).cast(),
            addr_of_mut!(s2_arr[0]).cast(),
            addr_of_mut!(o_4w_tm[0]).cast(),
            addr_of_mut!(n_arr[0]).cast(),
            addr_of_mut!(e_tm[0]).cast(),
            addr_of_mut!(wp_arr[1]).cast(),
            addr_of_mut!(ws_arr[1]).cast(),
            addr_of_mut!(s2_arr[1]).cast(),
            addr_of_mut!(o_4w_tm[1]).cast(),
            addr_of_mut!(n_arr[1]).cast(),
            addr_of_mut!(e_tm[1]).cast(),
            addr_of_mut!(wp_arr[2]).cast(),
            addr_of_mut!(ws_arr[2]).cast(),
            addr_of_mut!(s2_arr[2]).cast(),
            addr_of_mut!(o_4w_tm[2]).cast(),
            addr_of_mut!(n_arr[2]).cast(),
            addr_of_mut!(e_tm[2]).cast(),
            addr_of_mut!(wp_arr[3]).cast(),
            addr_of_mut!(ws_arr[3]).cast(),
            addr_of_mut!(s2_arr[3]).cast(),
            addr_of_mut!(o_4w_tm[3]).cast(),
            addr_of_mut!(n_arr[3]).cast(),
            addr_of_mut!(e_tm[3]).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(c_u).cast(),
            addr_of_mut!(had_u).cast(),
        ];
        // SAFETY: 4-way NVFP4 parameter tuples match linear_nvfp4_4way_{t1,t8} contract.
        unsafe {
            kernels
                .linear_nvfp4_4way_t1
                .launch(
                    (a1, 1, 1),
                    (128, 1, 1),
                    16 + c_u * 2 + c_u.saturating_sub(2048) * 4,
                    &stream,
                    false,
                    &mut p_4w1,
                )
                .map_err(|e| e.to_string())?;
            kernels
                .linear_nvfp4_4way_t8
                .launch((a8, t_u.div_ceil(8), 1), (256, 1, 1), 0, &stream, false, &mut p_4w8)
                .map_err(|e| e.to_string())?;
        }
        let mut h_s1 = vec![0u16; rows];
        let mut h_41 = vec![0u16; rows];
        let mut h_s8 = vec![0u16; t_count * rows];
        let mut h_48 = vec![0u16; t_count * rows];
        y_sep_t1.dtoh_async(&mut h_s1, &stream).map_err(|e| e.to_string())?;
        y_4w_t1.dtoh_async(&mut h_41, &stream).map_err(|e| e.to_string())?;
        y_sep_tm.dtoh_async(&mut h_s8, &stream).map_err(|e| e.to_string())?;
        y_4w_tm.dtoh_async(&mut h_48, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;
        if h_s1 != h_41 {
            return Err(format!("had={had} linear_nvfp4_4way_t1 bit mismatch vs standalone"));
        }
        if h_s8 != h_48 {
            return Err(format!("had={had} linear_nvfp4_4way_t8 bit mismatch vs standalone"));
        }

        // G10: verify linear_nvfp4_4way_32r_t8 on partial segments (<32 rows) and multi-CTA 64-row matrix (0-ULP).
        let y_4w32_tm = alloc_dev_bytes(&ctx, &stream, t_count * rows * 2)?;
        let y_full_ref = alloc_dev_bytes(&ctx, &stream, t_count * rows * 2)?;
        let y_full_32 = alloc_dev_bytes(&ctx, &stream, t_count * rows * 2)?;
        let mut o_32_tm = [0u64; 4];
        let mut e_32 = [0u32; 4];
        let mut a32 = 0u32;
        for i in 0..4 {
            a32 += n_arr[i].div_ceil(32);
            e_32[i] = a32;
            o_32_tm[i] = y_4w32_tm.slice_ptr(s_offs[i] * t_count * 2);
        }
        let mut p_32 = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(wp_arr[0]).cast(),
            addr_of_mut!(ws_arr[0]).cast(),
            addr_of_mut!(s2_arr[0]).cast(),
            addr_of_mut!(o_32_tm[0]).cast(),
            addr_of_mut!(n_arr[0]).cast(),
            addr_of_mut!(e_32[0]).cast(),
            addr_of_mut!(wp_arr[1]).cast(),
            addr_of_mut!(ws_arr[1]).cast(),
            addr_of_mut!(s2_arr[1]).cast(),
            addr_of_mut!(o_32_tm[1]).cast(),
            addr_of_mut!(n_arr[1]).cast(),
            addr_of_mut!(e_32[1]).cast(),
            addr_of_mut!(wp_arr[2]).cast(),
            addr_of_mut!(ws_arr[2]).cast(),
            addr_of_mut!(s2_arr[2]).cast(),
            addr_of_mut!(o_32_tm[2]).cast(),
            addr_of_mut!(n_arr[2]).cast(),
            addr_of_mut!(e_32[2]).cast(),
            addr_of_mut!(wp_arr[3]).cast(),
            addr_of_mut!(ws_arr[3]).cast(),
            addr_of_mut!(s2_arr[3]).cast(),
            addr_of_mut!(o_32_tm[3]).cast(),
            addr_of_mut!(n_arr[3]).cast(),
            addr_of_mut!(e_32[3]).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(c_u).cast(),
            addr_of_mut!(had_u).cast(),
        ];
        let mut yf_ref_p = y_full_ref.dev_ptr();
        let mut yf_32_p = y_full_32.dev_ptr();
        let mut zero_u = 0u32;
        let mut a_full32 = n_u.div_ceil(32);
        let mut p_full_ref = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(wp).cast(),
            addr_of_mut!(sp).cast(),
            addr_of_mut!(s2p).cast(),
            addr_of_mut!(yf_ref_p).cast(),
            addr_of_mut!(aux).cast(),
            addr_of_mut!(xs).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(n_u).cast(),
            addr_of_mut!(c_u).cast(),
            addr_of_mut!(had_u).cast(),
        ];
        let mut p_full_32 = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(wp).cast(),
            addr_of_mut!(sp).cast(),
            addr_of_mut!(s2p).cast(),
            addr_of_mut!(yf_32_p).cast(),
            addr_of_mut!(n_u).cast(),
            addr_of_mut!(a_full32).cast(),
            addr_of_mut!(wp).cast(),
            addr_of_mut!(sp).cast(),
            addr_of_mut!(s2p).cast(),
            addr_of_mut!(yf_32_p).cast(),
            addr_of_mut!(zero_u).cast(),
            addr_of_mut!(a_full32).cast(),
            addr_of_mut!(wp).cast(),
            addr_of_mut!(sp).cast(),
            addr_of_mut!(s2p).cast(),
            addr_of_mut!(yf_32_p).cast(),
            addr_of_mut!(zero_u).cast(),
            addr_of_mut!(a_full32).cast(),
            addr_of_mut!(wp).cast(),
            addr_of_mut!(sp).cast(),
            addr_of_mut!(s2p).cast(),
            addr_of_mut!(yf_32_p).cast(),
            addr_of_mut!(zero_u).cast(),
            addr_of_mut!(a_full32).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(c_u).cast(),
            addr_of_mut!(had_u).cast(),
        ];
        // SAFETY: 32r 4-way NVFP4 buffers match seg_mats and full 64-row shapes.
        unsafe {
            kernels
                .linear_nvfp4_4way_32r_t8
                .launch((a32, t_u.div_ceil(8), 1), (256, 1, 1), 0, &stream, false, &mut p_32)
                .map_err(|e| e.to_string())?;
            kernels
                .linear_nvfp4_bf16
                .launch((n_u.div_ceil(16), t_u.div_ceil(8), 1), (256, 1, 1), 0, &stream, false, &mut p_full_ref)
                .map_err(|e| e.to_string())?;
            kernels
                .linear_nvfp4_4way_32r_t8
                .launch((a_full32, t_u.div_ceil(8), 1), (256, 1, 1), 0, &stream, false, &mut p_full_32)
                .map_err(|e| e.to_string())?;
        }
        let mut h_32 = vec![0u16; t_count * rows];
        let mut h_fref = vec![0u16; t_count * rows];
        let mut h_f32 = vec![0u16; t_count * rows];
        y_4w32_tm.dtoh_async(&mut h_32, &stream).map_err(|e| e.to_string())?;
        y_full_ref.dtoh_async(&mut h_fref, &stream).map_err(|e| e.to_string())?;
        y_full_32.dtoh_async(&mut h_f32, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;
        if h_32 != h_s8 || h_32 != h_48 {
            return Err(format!("had={had} linear_nvfp4_4way_32r_t8 seg bit mismatch"));
        }
        if h_f32 != h_fref {
            return Err(format!("had={had} linear_nvfp4_4way_32r_t8 full bit mismatch"));
        }
    }

    // Verify linear_nvfp4_splitk_f32 + linear_splitk_reduce_{bf16,gr_scatter} with k_splits > 1.
    {
        let sk_rows = 32usize;
        let sk_cols = 1280usize;
        let sk_t = 4usize;
        let sk_ks = sk_cols.div_ceil(512);
        let sk_w = make_bf16_vec(sk_rows * sk_cols, 131, 0.2);
        let sk_x = make_bf16_vec(sk_t * sk_cols, 242, 0.25);
        let mut sk_scratch =
            GpuQuantScratch::new(&ctx, sk_rows * sk_cols).map_err(|e| e.to_string())?;
        let sk_x_dev = upload_slice(&ctx, &stream, &sk_x).map_err(|e| e.to_string())?;
        let sk_inj: Vec<f32> = (0..(sk_t * 4)).map(|i| 0.4 + 0.1 * ((i % 7) as f32)).collect();
        let sk_inj_dev = upload_slice(&ctx, &stream, &sk_inj).map_err(|e| e.to_string())?;
        let sk_part = alloc_dev_bytes(&ctx, &stream, sk_t * sk_rows * sk_ks * 4)?;
        let sk_bf_t1 = alloc_dev_bytes(&ctx, &stream, sk_rows * 2)?;
        let sk_bf_tm = alloc_dev_bytes(&ctx, &stream, sk_t * sk_rows * 2)?;
        let ref_bf_tm = alloc_dev_bytes(&ctx, &stream, sk_t * sk_rows * 2)?;
        let sk_gr_t1 = alloc_dev_bytes(&ctx, &stream, sk_t * 4 * sk_rows * 2)?;
        let sk_gr_tm = alloc_dev_bytes(&ctx, &stream, sk_t * 4 * sk_rows * 2)?;
        let ref_gr_tm = alloc_dev_bytes(&ctx, &stream, sk_t * 4 * sk_rows * 2)?;

        for (mode, had) in [
            (DenseQuantMode::Nvfp4NoHad, 0u32),
            (DenseQuantMode::Nvfp4, 1u32),
        ] {
            let sk_q = quantize_bf16_matrix_gpu(
                &ctx,
                &stream,
                &kernels,
                &mut sk_scratch,
                &sk_w,
                sk_rows,
                sk_cols,
                mode,
            )
            .map_err(|e| e.to_string())?;
            let QuantLinear::Nvfp4 { packed, scales, scale2, .. } = &sk_q else {
                return Err("expected Nvfp4 splitk matrix".into());
            };
            let zero_streams = vec![0x3c00u16; sk_t * 4 * sk_rows];
            for buf in [&sk_gr_t1, &sk_gr_tm, &ref_gr_tm] {
                buf.htod_async(&zero_streams, &stream)
                    .map_err(|e| e.to_string())?;
            }
            stream.sync().map_err(|e| e.to_string())?;

            let mut xp = sk_x_dev.dev_ptr();
            let mut wp = packed.dev_ptr();
            let mut sp = scales.dev_ptr();
            let mut s2p = scale2.dev_ptr();
            let mut pp = sk_part.dev_ptr();
            let mut ob1 = sk_bf_t1.dev_ptr();
            let mut obm = sk_bf_tm.dev_ptr();
            let mut orbm = ref_bf_tm.dev_ptr();
            let mut og1 = sk_gr_t1.dev_ptr();
            let mut ogm = sk_gr_tm.dev_ptr();
            let mut orgm = ref_gr_tm.dev_ptr();
            let mut injp = sk_inj_dev.dev_ptr();
            let mut zero_u = 0u64;
            let mut t1_u = 1u32;
            let mut tm_u = sk_t as u32;
            let mut n_u = sk_rows as u32;
            let mut c_u = sk_cols as u32;
            let mut ks_u = sk_ks as u32;
            let mut had_u = had;

            let mut p_ref_bf = [
                addr_of_mut!(xp).cast(),
                addr_of_mut!(wp).cast(),
                addr_of_mut!(sp).cast(),
                addr_of_mut!(s2p).cast(),
                addr_of_mut!(orbm).cast(),
                addr_of_mut!(zero_u).cast(),
                addr_of_mut!(zero_u).cast(),
                addr_of_mut!(tm_u).cast(),
                addr_of_mut!(n_u).cast(),
                addr_of_mut!(c_u).cast(),
                addr_of_mut!(had_u).cast(),
            ];
            let mut p_ref_gr = [
                addr_of_mut!(xp).cast(),
                addr_of_mut!(wp).cast(),
                addr_of_mut!(sp).cast(),
                addr_of_mut!(s2p).cast(),
                addr_of_mut!(zero_u).cast(),
                addr_of_mut!(injp).cast(),
                addr_of_mut!(orgm).cast(),
                addr_of_mut!(tm_u).cast(),
                addr_of_mut!(n_u).cast(),
                addr_of_mut!(c_u).cast(),
                addr_of_mut!(had_u).cast(),
            ];
            let mut p_sk_t1 = [
                addr_of_mut!(xp).cast(),
                addr_of_mut!(wp).cast(),
                addr_of_mut!(sp).cast(),
                addr_of_mut!(s2p).cast(),
                addr_of_mut!(pp).cast(),
                addr_of_mut!(t1_u).cast(),
                addr_of_mut!(n_u).cast(),
                addr_of_mut!(c_u).cast(),
                addr_of_mut!(had_u).cast(),
            ];
            let mut p_sk_tm = [
                addr_of_mut!(xp).cast(),
                addr_of_mut!(wp).cast(),
                addr_of_mut!(sp).cast(),
                addr_of_mut!(s2p).cast(),
                addr_of_mut!(pp).cast(),
                addr_of_mut!(tm_u).cast(),
                addr_of_mut!(n_u).cast(),
                addr_of_mut!(c_u).cast(),
                addr_of_mut!(had_u).cast(),
            ];
            let mut p_rb_t1 = [
                addr_of_mut!(pp).cast(),
                addr_of_mut!(ob1).cast(),
                addr_of_mut!(zero_u).cast(),
                addr_of_mut!(zero_u).cast(),
                addr_of_mut!(t1_u).cast(),
                addr_of_mut!(n_u).cast(),
                addr_of_mut!(ks_u).cast(),
            ];
            let mut p_rb_tm = [
                addr_of_mut!(pp).cast(),
                addr_of_mut!(obm).cast(),
                addr_of_mut!(zero_u).cast(),
                addr_of_mut!(zero_u).cast(),
                addr_of_mut!(tm_u).cast(),
                addr_of_mut!(n_u).cast(),
                addr_of_mut!(ks_u).cast(),
            ];
            let mut p_rg_t1 = [
                addr_of_mut!(pp).cast(),
                addr_of_mut!(zero_u).cast(),
                addr_of_mut!(injp).cast(),
                addr_of_mut!(og1).cast(),
                addr_of_mut!(t1_u).cast(),
                addr_of_mut!(n_u).cast(),
                addr_of_mut!(ks_u).cast(),
            ];
            let mut p_rg_tm = [
                addr_of_mut!(pp).cast(),
                addr_of_mut!(zero_u).cast(),
                addr_of_mut!(injp).cast(),
                addr_of_mut!(ogm).cast(),
                addr_of_mut!(tm_u).cast(),
                addr_of_mut!(n_u).cast(),
                addr_of_mut!(ks_u).cast(),
            ];
            // SAFETY: Split-K NVFP4 buffers and launch grids match sk_rows x sk_cols x sk_ks bounds.
            unsafe {
                kernels
                    .linear_nvfp4_bf16
                    .launch((n_u.div_ceil(16), 1, 1), (256, 1, 1), 0, &stream, false, &mut p_ref_bf)
                    .map_err(|e| e.to_string())?;
                kernels
                    .linear_nvfp4_gr_scatter
                    .launch((n_u.div_ceil(16), 1, 1), (256, 1, 1), 0, &stream, false, &mut p_ref_gr)
                    .map_err(|e| e.to_string())?;
                kernels
                    .linear_nvfp4_splitk_f32
                    .launch(
                        (n_u.div_ceil(16), 1, ks_u),
                        (128, 1, 1),
                        0,
                        &stream,
                        false,
                        &mut p_sk_t1,
                    )
                    .map_err(|e| e.to_string())?;
                kernels
                    .linear_splitk_reduce_bf16
                    .launch((n_u.div_ceil(64), 1, 1), (64, 1, 1), 0, &stream, false, &mut p_rb_t1)
                    .map_err(|e| e.to_string())?;
                kernels
                    .linear_splitk_reduce_gr_scatter
                    .launch((n_u.div_ceil(64), 1, 1), (64, 1, 1), 0, &stream, false, &mut p_rg_t1)
                    .map_err(|e| e.to_string())?;
                kernels
                    .linear_nvfp4_splitk_f32
                    .launch(
                        (n_u.div_ceil(16), tm_u.div_ceil(8), ks_u),
                        (128, 1, 1),
                        0,
                        &stream,
                        false,
                        &mut p_sk_tm,
                    )
                    .map_err(|e| e.to_string())?;
                kernels
                    .linear_splitk_reduce_bf16
                    .launch((n_u.div_ceil(64), tm_u, 1), (64, 1, 1), 0, &stream, false, &mut p_rb_tm)
                    .map_err(|e| e.to_string())?;
                kernels
                    .linear_splitk_reduce_gr_scatter
                    .launch((n_u.div_ceil(64), tm_u, 1), (64, 1, 1), 0, &stream, false, &mut p_rg_tm)
                    .map_err(|e| e.to_string())?;
            }
            let mut h_bf1 = vec![0u16; sk_rows];
            let mut h_bfm = vec![0u16; sk_t * sk_rows];
            let mut h_rbf = vec![0u16; sk_t * sk_rows];
            let mut h_gr1 = vec![0u16; sk_t * 4 * sk_rows];
            let mut h_grm = vec![0u16; sk_t * 4 * sk_rows];
            let mut h_rgr = vec![0u16; sk_t * 4 * sk_rows];
            sk_bf_t1.dtoh_async(&mut h_bf1, &stream).map_err(|e| e.to_string())?;
            sk_bf_tm.dtoh_async(&mut h_bfm, &stream).map_err(|e| e.to_string())?;
            ref_bf_tm.dtoh_async(&mut h_rbf, &stream).map_err(|e| e.to_string())?;
            sk_gr_t1.dtoh_async(&mut h_gr1, &stream).map_err(|e| e.to_string())?;
            sk_gr_tm.dtoh_async(&mut h_grm, &stream).map_err(|e| e.to_string())?;
            ref_gr_tm.dtoh_async(&mut h_rgr, &stream).map_err(|e| e.to_string())?;
            stream.sync().map_err(|e| e.to_string())?;

            if h_bf1 != h_bfm[..sk_rows] {
                return Err(format!("had={had} splitk_bf16 t1 vs tm token-0 bit mismatch"));
            }
            if h_gr1[..4 * sk_rows] != h_grm[..4 * sk_rows] {
                return Err(format!("had={had} splitk_gr_scatter t1 vs tm token-0 bit mismatch"));
            }
            for i in 0..h_bfm.len() {
                let d = (bf16_bits_to_f32(h_bfm[i]) - bf16_bits_to_f32(h_rbf[i])).abs();
                if d > 0.05 {
                    return Err(format!("had={had} splitk_bf16 parity err idx={i}: {d}"));
                }
            }
            for i in 0..h_grm.len() {
                let d = (bf16_bits_to_f32(h_grm[i]) - bf16_bits_to_f32(h_rgr[i])).abs();
                if d > 0.05 {
                    return Err(format!("had={had} splitk_gr_scatter parity err idx={i}: {d}"));
                }
            }
        }
    }

    // Exhaustive GPU codec parity check across all 16 E2M1 nibbles and all 254 finite E4M3 scales.
    let c_rows = 16usize;
    let c_cols = 256usize;
    let mut c_packed = vec![0u8; c_rows * (c_cols / 2)];
    for r in 0..c_rows {
        for b in 0..(c_cols / 2) {
            let n0 = ((r + b * 2) % 16) as u8;
            let n1 = ((r + b * 2 + 1) % 16) as u8;
            c_packed[r * (c_cols / 2) + b] = n0 | (n1 << 4);
        }
    }
    let mut finite_e4m3 = Vec::with_capacity(256);
    for code in 0u8..=0x7e {
        finite_e4m3.push(code);
    }
    for code in 0x80u8..=0xfe {
        finite_e4m3.push(code);
    }
    while finite_e4m3.len() < c_rows * (c_cols / 16) {
        finite_e4m3.push(0x38);
    }
    let c_x: Vec<u16> = (0..c_cols)
        .map(|c| f32_to_bf16_bits((((c * 3 + 1) % 7) as f32 + 1.0) * 0.015625))
        .collect();

    let cp_dev = upload_slice(&ctx, &stream, &c_packed).map_err(|e| e.to_string())?;
    let cs_dev = upload_slice(&ctx, &stream, &finite_e4m3).map_err(|e| e.to_string())?;
    let cs2_dev = upload_slice(&ctx, &stream, &[1.0f32]).map_err(|e| e.to_string())?;
    let cx_dev = upload_slice(&ctx, &stream, &c_x).map_err(|e| e.to_string())?;
    let cyt1_dev = alloc_dev_bytes(&ctx, &stream, c_rows * 4)?;
    let cytm_dev = alloc_dev_bytes(&ctx, &stream, c_rows * 4)?;

    let mut cxp = cx_dev.dev_ptr();
    let mut cwp = cp_dev.dev_ptr();
    let mut csp = cs_dev.dev_ptr();
    let mut cs2p = cs2_dev.dev_ptr();
    let mut cy1p = cyt1_dev.dev_ptr();
    let mut cymp = cytm_dev.dev_ptr();
    let mut aux0 = 0u64;
    let mut xs0 = 0u64;
    let mut cn_u = c_rows as u32;
    let mut cc_u = c_cols as u32;
    let mut ct_one = 1u32;
    let mut had0 = 0u32;

    let mut cp_t1 = [
        addr_of_mut!(cxp).cast(),
        addr_of_mut!(cwp).cast(),
        addr_of_mut!(csp).cast(),
        addr_of_mut!(cs2p).cast(),
        addr_of_mut!(cy1p).cast(),
        addr_of_mut!(aux0).cast(),
        addr_of_mut!(xs0).cast(),
        addr_of_mut!(cn_u).cast(),
        addr_of_mut!(cc_u).cast(),
        addr_of_mut!(had0).cast(),
    ];
    let mut cp_tm = [
        addr_of_mut!(cxp).cast(),
        addr_of_mut!(cwp).cast(),
        addr_of_mut!(csp).cast(),
        addr_of_mut!(cs2p).cast(),
        addr_of_mut!(cymp).cast(),
        addr_of_mut!(aux0).cast(),
        addr_of_mut!(xs0).cast(),
        addr_of_mut!(ct_one).cast(),
        addr_of_mut!(cn_u).cast(),
        addr_of_mut!(cc_u).cast(),
        addr_of_mut!(had0).cast(),
    ];
    // SAFETY: Exhaustive codec test buffers cover [16, 256] NVFP4 + E4M3FN scales cleanly.
    unsafe {
        kernels
            .gemv_nvfp4_t1_f32
            .launch(
                (cn_u.div_ceil(8), 1, 1),
                (128, 1, 1),
                16 + cc_u * 2,
                &stream,
                false,
                &mut cp_t1,
            )
            .map_err(|e| e.to_string())?;
        kernels
            .linear_nvfp4_f32
            .launch(
                (cn_u.div_ceil(16), 1, 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut cp_tm,
            )
            .map_err(|e| e.to_string())?;
    }
    let mut cy1_h = vec![0.0f32; c_rows];
    let mut cym_h = vec![0.0f32; c_rows];
    cyt1_dev.dtoh_async(&mut cy1_h, &stream).map_err(|e| e.to_string())?;
    cytm_dev.dtoh_async(&mut cym_h, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;

    let mut row_buf = vec![0.0f32; c_cols];
    for r in 0..c_rows {
        let row_scales = &finite_e4m3[r * (c_cols / 16)..(r + 1) * (c_cols / 16)];
        dequant_nvfp4_row_f32(
            &c_packed[r * (c_cols / 2)..(r + 1) * (c_cols / 2)],
            row_scales,
            1.0,
            c_cols,
            &mut row_buf,
        );
        let mut expected = 0.0f64;
        for c in 0..c_cols {
            let blk_sign = if (row_scales[c / 16] & 0x80) != 0 { -1.0f64 } else { 1.0f64 };
            expected += blk_sign * (row_buf[c] as f64) * (bf16_bits_to_f32(c_x[c]) as f64);
        }
        let d1 = (cy1_h[r] as f64 - expected).abs();
        let dm = (cym_h[r] as f64 - expected).abs();
        if d1 > 1e-3 || dm > 1e-3 {
            return Err(format!(
                "exhaustive NVFP4/E4M3 codec err row {r}: t1={} tm={} expected={expected}",
                cy1_h[r], cym_h[r]
            ));
        }
    }

    // Check batched Tensor Core FP8 linear + SwiGluPair (FP8 and NVFP4) against CPU references.
    let t_sw = 5usize;
    let inter = 32usize;
    let x5_bf16 = make_bf16_vec(t_sw * cols, 212, 0.25);
    let x5_dev = upload_slice(&ctx, &stream, &x5_bf16).map_err(|e| e.to_string())?;
    let mut x5p = x5_dev.dev_ptr();
    let mut n5_u = rows as u32;
    let mut c5_u = cols as u32;
    let mut t5_u = t_sw as u32;
    let mut inter_u = inter as u32;

    let QuantLinear::Fp8 { w: fp8_w, scales: fp8_s, .. } = quantize_bf16_matrix_gpu(
        &ctx,
        &stream,
        &kernels,
        &mut scratch,
        &w_bf16,
        rows,
        cols,
        DenseQuantMode::Fp8,
    )
    .map_err(|e| e.to_string())?
    else {
        return Err("expected Fp8 linear weights".into());
    };
    let y_fp8_dev = alloc_dev_bytes(&ctx, &stream, t_sw * rows * 4)?;
    let y_fp8_sw_dev = alloc_dev_bytes(&ctx, &stream, t_sw * inter * 2)?;
    let y_fp8_2way_dev = alloc_dev_bytes(&ctx, &stream, t_sw * rows * 2)?;
    let mut f8_wp = fp8_w.dev_ptr();
    let mut f8_sp = fp8_s.dev_ptr();
    let mut f8_yp = y_fp8_dev.dev_ptr();
    let mut f8_swp = y_fp8_sw_dev.dev_ptr();
    let mut f8_lin_p = [
        addr_of_mut!(x5p).cast(),
        addr_of_mut!(f8_wp).cast(),
        addr_of_mut!(f8_sp).cast(),
        addr_of_mut!(f8_yp).cast(),
        addr_of_mut!(aux0).cast(),
        addr_of_mut!(xs0).cast(),
        addr_of_mut!(t5_u).cast(),
        addr_of_mut!(n5_u).cast(),
        addr_of_mut!(c5_u).cast(),
    ];
    let mut f8_sw_p = [
        addr_of_mut!(x5p).cast(),
        addr_of_mut!(f8_wp).cast(),
        addr_of_mut!(f8_sp).cast(),
        addr_of_mut!(f8_swp).cast(),
        addr_of_mut!(aux0).cast(),
        addr_of_mut!(xs0).cast(),
        addr_of_mut!(t5_u).cast(),
        addr_of_mut!(inter_u).cast(),
        addr_of_mut!(c5_u).cast(),
    ];
    let n0_2w = 40usize;
    let n1_2w = rows - n0_2w;
    let mut f8_w0 = fp8_w.dev_ptr();
    let mut f8_s0 = fp8_s.dev_ptr();
    let mut f8_o0 = y_fp8_2way_dev.dev_ptr();
    let mut f8_n0 = n0_2w as u32;
    let mut f8_e0 = f8_n0.div_ceil(16);
    let mut f8_w1 = fp8_w.slice_ptr(n0_2w * cols);
    let mut f8_s1 = fp8_s.slice_ptr(n0_2w * 4);
    let mut f8_o1 = y_fp8_2way_dev.slice_ptr(t_sw * n0_2w * 2);
    let mut f8_n1 = n1_2w as u32;
    let f8_e1 = f8_n1.div_ceil(16);
    let mut f8_2way_p = [
        addr_of_mut!(x5p).cast(),
        addr_of_mut!(f8_w0).cast(),
        addr_of_mut!(f8_s0).cast(),
        addr_of_mut!(f8_o0).cast(),
        addr_of_mut!(f8_n0).cast(),
        addr_of_mut!(f8_e0).cast(),
        addr_of_mut!(f8_w1).cast(),
        addr_of_mut!(f8_s1).cast(),
        addr_of_mut!(f8_o1).cast(),
        addr_of_mut!(f8_n1).cast(),
        addr_of_mut!(t5_u).cast(),
        addr_of_mut!(c5_u).cast(),
    ];
    // SAFETY: FP8 MMA parity test buffers match [64, 512] linear, [32, 512] SwiGlu, and [40+24, 512] 2-way contracts.
    unsafe {
        kernels
            .linear_fp8_f32
            .launch(
                (n5_u.div_ceil(16), t5_u.div_ceil(8), 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut f8_lin_p,
            )
            .map_err(|e| e.to_string())?;
        kernels
            .linear_fp8_swiglu
            .launch(
                (inter_u.div_ceil(16), t5_u.div_ceil(8), 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut f8_sw_p,
            )
            .map_err(|e| e.to_string())?;
        kernels
            .linear_fp8_2way_bf16
            .launch(
                (f8_e0 + f8_e1, t5_u.div_ceil(8), 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut f8_2way_p,
            )
            .map_err(|e| e.to_string())?;
    }
    let mut h_f8_w = vec![0u8; rows * cols];
    let mut h_f8_s = vec![0.0f32; rows];
    let mut h_f8_y = vec![0.0f32; t_sw * rows];
    let mut h_f8_sw = vec![0u16; t_sw * inter];
    let mut h_f8_2way = vec![0u16; t_sw * rows];
    fp8_w.dtoh_async(&mut h_f8_w, &stream).map_err(|e| e.to_string())?;
    fp8_s.dtoh_async(&mut h_f8_s, &stream).map_err(|e| e.to_string())?;
    y_fp8_dev.dtoh_async(&mut h_f8_y, &stream).map_err(|e| e.to_string())?;
    y_fp8_sw_dev.dtoh_async(&mut h_f8_sw, &stream).map_err(|e| e.to_string())?;
    y_fp8_2way_dev.dtoh_async(&mut h_f8_2way, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;

    let mut f8_dots = vec![0.0f64; t_sw * rows];
    let mut f8_gpu = Vec::with_capacity(t_sw * rows);
    for t in 0..t_sw {
        for r in 0..rows {
            let sc = h_f8_s[r] as f64;
            let mut dot = 0.0f64;
            for c in 0..cols {
                let code = h_f8_w[r * cols + c];
                let mag = decode_ue4m3(code & 0x7f).map_err(|e| e.to_string())? as f64;
                let w_v = if (code & 0x80) != 0 { -mag } else { mag } * sc;
                dot += w_v * (bf16_bits_to_f32(x5_bf16[t * cols + c]) as f64);
            }
            let got = h_f8_y[t * rows + r] as f64;
            if (got - dot).abs() > 2e-2 {
                return Err(format!("fp8 mma err ({t},{r}): {got} vs {dot}"));
            }
            let got_2way = if r < n0_2w {
                h_f8_2way[t * n0_2w + r]
            } else {
                h_f8_2way[t_sw * n0_2w + t * n1_2w + (r - n0_2w)]
            };
            let exp_2way = f32_to_bf16_bits(h_f8_y[t * rows + r]);
            if got_2way != exp_2way {
                return Err(format!(
                    "fp8 2way mma bit mismatch ({t},{r}): {got_2way:#06x} vs {exp_2way:#06x}"
                ));
            }
            f8_dots[t * rows + r] = dot;
            f8_gpu.push(got);
        }
    }
    if cosine_f64(&f8_gpu, &f8_dots) < 0.999 {
        return Err("fp8 mma cosine below 0.999".into());
    }
    let mut f8_sw_ref = Vec::with_capacity(t_sw * inter);
    let mut f8_sw_gpu = Vec::with_capacity(t_sw * inter);
    for t in 0..t_sw {
        for r in 0..inter {
            let g = f8_dots[t * rows + r];
            let u = f8_dots[t * rows + inter + r];
            let sw = (g / (1.0 + (-g).exp())) * u;
            let got = bf16_bits_to_f32(h_f8_sw[t * inter + r]) as f64;
            if (got - sw).abs() > 2e-2 {
                return Err(format!("fp8 swiglu mma err ({t},{r}): {got} vs {sw}"));
            }
            f8_sw_ref.push(sw);
            f8_sw_gpu.push(got);
        }
    }
    if cosine_f64(&f8_sw_gpu, &f8_sw_ref) < 0.999 {
        return Err("fp8 swiglu mma cosine below 0.999".into());
    }

    let QuantLinear::Nvfp4 { packed: g_pk, scales: g_sc, scale2: g_s2, .. } =
        quantize_bf16_matrix_gpu(
            &ctx,
            &stream,
            &kernels,
            &mut scratch,
            &w_bf16[..inter * cols],
            inter,
            cols,
            DenseQuantMode::Nvfp4NoHad,
        )
        .map_err(|e| e.to_string())?
    else {
        return Err("expected Nvfp4 gate".into());
    };
    let QuantLinear::Nvfp4 { packed: u_pk, scales: u_sc, scale2: u_s2, .. } =
        quantize_bf16_matrix_gpu(
            &ctx,
            &stream,
            &kernels,
            &mut scratch,
            &w_bf16[inter * cols..],
            inter,
            cols,
            DenseQuantMode::Nvfp4NoHad,
        )
        .map_err(|e| e.to_string())?
    else {
        return Err("expected Nvfp4 up".into());
    };
    let half_p = inter * cols / 2;
    let half_s = inter * cols / 16;
    let mut hp_sw = vec![0u8; half_p * 2];
    let mut hs_sw = vec![0u8; half_s * 2];
    let mut gs2_h = [0.0f32; 1];
    let mut us2_h = [0.0f32; 1];
    g_pk.dtoh_async(&mut hp_sw[..half_p], &stream).map_err(|e| e.to_string())?;
    u_pk.dtoh_async(&mut hp_sw[half_p..], &stream).map_err(|e| e.to_string())?;
    g_sc.dtoh_async(&mut hs_sw[..half_s], &stream).map_err(|e| e.to_string())?;
    u_sc.dtoh_async(&mut hs_sw[half_s..], &stream).map_err(|e| e.to_string())?;
    g_s2.dtoh_async(&mut gs2_h, &stream).map_err(|e| e.to_string())?;
    u_s2.dtoh_async(&mut us2_h, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;

    let nv_sw_pk_dev = upload_slice(&ctx, &stream, &hp_sw).map_err(|e| e.to_string())?;
    let nv_sw_sc_dev = upload_slice(&ctx, &stream, &hs_sw).map_err(|e| e.to_string())?;
    let nv_sw_s2_dev = upload_slice(&ctx, &stream, &[gs2_h[0], us2_h[0]]).map_err(|e| e.to_string())?;
    let y_nv_sw_dev = alloc_dev_bytes(&ctx, &stream, t_sw * inter * 2)?;
    let mut nv_sw_pkp = nv_sw_pk_dev.dev_ptr();
    let mut nv_sw_scp = nv_sw_sc_dev.dev_ptr();
    let mut nv_sw_s2p = nv_sw_s2_dev.dev_ptr();
    let mut nv_sw_yp = y_nv_sw_dev.dev_ptr();
    let mut had_zero = 0u32;
    let mut nv_sw_params = [
        addr_of_mut!(x5p).cast(),
        addr_of_mut!(nv_sw_pkp).cast(),
        addr_of_mut!(nv_sw_scp).cast(),
        addr_of_mut!(nv_sw_s2p).cast(),
        addr_of_mut!(nv_sw_yp).cast(),
        addr_of_mut!(aux0).cast(),
        addr_of_mut!(xs0).cast(),
        addr_of_mut!(t5_u).cast(),
        addr_of_mut!(inter_u).cast(),
        addr_of_mut!(c5_u).cast(),
        addr_of_mut!(had_zero).cast(),
    ];
    // SAFETY: Concatenated gate+up NVFP4 buffers match linear_nvfp4_swiglu [32, 512] contract.
    unsafe {
        kernels
            .linear_nvfp4_swiglu
            .launch(
                (inter_u.div_ceil(16), t5_u.div_ceil(8), 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut nv_sw_params,
            )
            .map_err(|e| e.to_string())?;
    }
    let mut h_nv_sw = vec![0u16; t_sw * inter];
    y_nv_sw_dev.dtoh_async(&mut h_nv_sw, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;

    let mut g_row = vec![0.0f32; cols];
    let mut u_row = vec![0.0f32; cols];
    let mut nv_sw_ref = Vec::with_capacity(t_sw * inter);
    let mut nv_sw_gpu = Vec::with_capacity(t_sw * inter);
    for r in 0..inter {
        dequant_nvfp4_row_f32(
            &hp_sw[r * (cols / 2)..(r + 1) * (cols / 2)],
            &hs_sw[r * (cols / 16)..(r + 1) * (cols / 16)],
            gs2_h[0],
            cols,
            &mut g_row,
        );
        dequant_nvfp4_row_f32(
            &hp_sw[half_p + r * (cols / 2)..half_p + (r + 1) * (cols / 2)],
            &hs_sw[half_s + r * (cols / 16)..half_s + (r + 1) * (cols / 16)],
            us2_h[0],
            cols,
            &mut u_row,
        );
        for t in 0..t_sw {
            let mut gd = 0.0f64;
            let mut ud = 0.0f64;
            for c in 0..cols {
                let xv = bf16_bits_to_f32(x5_bf16[t * cols + c]) as f64;
                gd += (g_row[c] as f64) * xv;
                ud += (u_row[c] as f64) * xv;
            }
            let sw = (gd / (1.0 + (-gd).exp())) * ud;
            let got = bf16_bits_to_f32(h_nv_sw[t * inter + r]) as f64;
            if (got - sw).abs() > 2e-2 {
                return Err(format!("nvfp4 swiglu mma err ({t},{r}): {got} vs {sw}"));
            }
            nv_sw_ref.push(sw);
            nv_sw_gpu.push(got);
        }
    }
    if cosine_f64(&nv_sw_gpu, &nv_sw_ref) < 0.999 {
        return Err("nvfp4 swiglu mma cosine below 0.999".into());
    }

    // Qwen3-scale NVFP4 stress (cols=3072 > 2048 overflow SMEM, multi-K_SLICE, outliers > 512).
    {
        let rows_q = 64usize;
        let cols_q = 3072usize;
        let t_q = 4usize;
        let w_q = make_bf16_vec(rows_q * cols_q, 901, 0.2);
        let mut x_q = make_bf16_vec(t_q * cols_q, 902, 0.25);
        x_q[0] = f32_to_bf16_bits(1500.0);
        x_q[2 * cols_q + 17] = f32_to_bf16_bits(-1200.0);
        let xq_dev = upload_slice(&ctx, &stream, &x_q).map_err(|e| e.to_string())?;
        let y1_q_dev = alloc_dev_bytes(&ctx, &stream, rows_q * 2)?;
        let ym_q_dev = alloc_dev_bytes(&ctx, &stream, t_q * rows_q * 4)?;

        for (mode, had) in [
            (DenseQuantMode::Nvfp4NoHad, 0u32),
            (DenseQuantMode::Nvfp4, 1u32),
        ] {
            let qq = quantize_bf16_matrix_gpu(
                &ctx,
                &stream,
                &kernels,
                &mut scratch,
                &w_q,
                rows_q,
                cols_q,
                mode,
            )
            .map_err(|e| e.to_string())?;
            let QuantLinear::Nvfp4 {
                packed,
                scales,
                scale2,
                ..
            } = &qq
            else {
                return Err("expected Nvfp4 linear weights for Qwen3 stress".into());
            };

            let mut xp = xq_dev.dev_ptr();
            let mut wp = packed.dev_ptr();
            let mut sp = scales.dev_ptr();
            let mut s2p = scale2.dev_ptr();
            let mut yt1 = y1_q_dev.dev_ptr();
            let mut ytm = ym_q_dev.dev_ptr();
            let mut aux = 0u64;
            let mut xs = 0u64;
            let mut n_u = rows_q as u32;
            let mut c_u = cols_q as u32;
            let mut t_u = t_q as u32;
            let mut had_u = had;
            let smem = 16 + c_u * 2 + c_u.saturating_sub(2048) * 4;

            let mut p1 = [
                addr_of_mut!(xp).cast(),
                addr_of_mut!(wp).cast(),
                addr_of_mut!(sp).cast(),
                addr_of_mut!(s2p).cast(),
                addr_of_mut!(yt1).cast(),
                addr_of_mut!(aux).cast(),
                addr_of_mut!(xs).cast(),
                addr_of_mut!(n_u).cast(),
                addr_of_mut!(c_u).cast(),
                addr_of_mut!(had_u).cast(),
            ];
            // SAFETY: Buffers and kernel params match gemv_nvfp4_t1_bf16 for cols=3072.
            unsafe {
                kernels
                    .gemv_nvfp4_t1_bf16
                    .launch((n_u.div_ceil(8), 1, 1), (128, 1, 1), smem, &stream, false, &mut p1)
                    .map_err(|e| e.to_string())?;
            }

            let mut pm = [
                addr_of_mut!(xp).cast(),
                addr_of_mut!(wp).cast(),
                addr_of_mut!(sp).cast(),
                addr_of_mut!(s2p).cast(),
                addr_of_mut!(ytm).cast(),
                addr_of_mut!(aux).cast(),
                addr_of_mut!(xs).cast(),
                addr_of_mut!(t_u).cast(),
                addr_of_mut!(n_u).cast(),
                addr_of_mut!(c_u).cast(),
                addr_of_mut!(had_u).cast(),
            ];
            // SAFETY: Buffers and kernel params match linear_nvfp4_f32 for cols=3072.
            unsafe {
                kernels
                    .linear_nvfp4_f32
                    .launch(
                        (n_u.div_ceil(16), t_u.div_ceil(8), 1),
                        (256, 1, 1),
                        0,
                        &stream,
                        false,
                        &mut pm,
                    )
                    .map_err(|e| e.to_string())?;
            }

            let mut y1_h = vec![0u16; rows_q];
            let mut ym_h = vec![0.0f32; t_q * rows_q];
            y1_q_dev.dtoh_async(&mut y1_h, &stream).map_err(|e| e.to_string())?;
            ym_q_dev.dtoh_async(&mut ym_h, &stream).map_err(|e| e.to_string())?;
            stream.sync().map_err(|e| e.to_string())?;

            for r in 0..rows_q {
                let g1 = bf16_bits_to_f32(y1_h[r]) as f64;
                let gm = ym_h[r] as f64;
                let tol = 0.05f64.max(gm.abs() * 2e-2);
                if (g1 - gm).abs() > tol {
                    return Err(format!(
                        "nvfp4 cols=3072 had={had} t1 vs tm row {r}: {g1} vs {gm}"
                    ));
                }
            }

            let mut gpu_all = Vec::with_capacity(t_q * rows_q);
            let mut ref_all = Vec::with_capacity(t_q * rows_q);
            for t in 0..t_q {
                for r in 0..rows_q {
                    let mut sum = 0.0f64;
                    for c in 0..cols_q {
                        sum += (bf16_bits_to_f32(w_q[r * cols_q + c]) as f64)
                            * (bf16_bits_to_f32(x_q[t * cols_q + c]) as f64);
                    }
                    gpu_all.push(ym_h[t * rows_q + r] as f64);
                    ref_all.push(sum);
                }
            }
            let cos = cosine_f64(&gpu_all, &ref_all);
            if !(cos >= 0.99) {
                return Err(format!("nvfp4 cols=3072 had={had} cosine {cos:.5} < 0.99"));
            }
        }
    }

    // Batched lm_head_full_argmax_nvfp4 vs lm_head_logits_nvfp4 across t=4 rows (h=2048).
    {
        let u_kernels = UnifiedKernels::compile_and_load(&ctx, target).map_err(|e| e.to_string())?;
        let vocab_lm = 256usize;
        let h_lm = 2048usize;
        let t_lm = 4usize;
        let h_bf16 = make_bf16_vec(t_lm * h_lm, 903, 0.3);
        let w_bf16 = make_bf16_vec(vocab_lm * h_lm, 904, 0.35);

        let h_dev = upload_slice(&ctx, &stream, &h_bf16).map_err(|e| e.to_string())?;
        let ql = quantize_bf16_matrix_gpu(
            &ctx,
            &stream,
            &kernels,
            &mut scratch,
            &w_bf16,
            vocab_lm,
            h_lm,
            DenseQuantMode::Nvfp4NoHad,
        )
        .map_err(|e| e.to_string())?;
        let QuantLinear::Nvfp4 {
            packed,
            scales,
            scale2,
            ..
        } = &ql
        else {
            return Err("expected Nvfp4 lm_head weights".into());
        };
        let mut sc2_h = [0.0f32; 1];
        scale2.dtoh_async(&mut sc2_h, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        let logits_dev = alloc_dev_bytes(&ctx, &stream, t_lm * vocab_lm * 4)?;
        let bp_dev = alloc_dev_bytes(&ctx, &stream, t_lm * 8)?;
        let arg_dev = alloc_dev_bytes(&ctx, &stream, t_lm * 4)?;

        let mut hp = h_dev.dev_ptr();
        let mut wp = packed.dev_ptr();
        let mut ws = scales.dev_ptr();
        let mut s2p = scale2.dev_ptr();
        let mut sc2_f = sc2_h[0];
        let mut out_p = logits_dev.dev_ptr();
        let mut bp_p = bp_dev.dev_ptr();
        let mut arg_p = arg_dev.dev_ptr();
        let mut t_u = t_lm as u32;
        let mut v_u = vocab_lm as u32;
        let mut h_u = h_lm as u32;

        let mut lp = [
            addr_of_mut!(hp).cast(),
            addr_of_mut!(wp).cast(),
            addr_of_mut!(ws).cast(),
            addr_of_mut!(sc2_f).cast(),
            addr_of_mut!(out_p).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(v_u).cast(),
            addr_of_mut!(h_u).cast(),
        ];
        // SAFETY: Buffers and kernel params match lm_head_logits_nvfp4 for t=4 rows.
        unsafe {
            u_kernels
                .lm_head_logits_nvfp4
                .launch((v_u.div_ceil(4), t_u, 1), (128, 1, 1), 0, &stream, false, &mut lp)
                .map_err(|e| e.to_string())?;
        }

        let mut fp = [
            addr_of_mut!(hp).cast(),
            addr_of_mut!(wp).cast(),
            addr_of_mut!(ws).cast(),
            addr_of_mut!(s2p).cast(),
            addr_of_mut!(bp_p).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(v_u).cast(),
            addr_of_mut!(h_u).cast(),
        ];
        // SAFETY: Buffers and kernel params match lm_head_full_argmax_nvfp4 for t=4 rows.
        unsafe {
            u_kernels
                .lm_head_full_argmax_nvfp4
                .launch((32, t_u.div_ceil(8), 1), (128, 1, 1), 8 * h_u * 2, &stream, false, &mut fp)
                .map_err(|e| e.to_string())?;
        }

        let mut up = [
            addr_of_mut!(bp_p).cast(),
            addr_of_mut!(arg_p).cast(),
            addr_of_mut!(t_u).cast(),
        ];
        // SAFETY: Buffers match lm_head_unpack_argmax for t=4 rows.
        unsafe {
            u_kernels
                .lm_head_unpack_argmax
                .launch((1, 1, 1), (64, 1, 1), 0, &stream, false, &mut up)
                .map_err(|e| e.to_string())?;
        }

        let mut logits_h = vec![0.0f32; t_lm * vocab_lm];
        let mut arg_h = vec![0u32; t_lm];
        logits_dev.dtoh_async(&mut logits_h, &stream).map_err(|e| e.to_string())?;
        arg_dev.dtoh_async(&mut arg_h, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        for t in 0..t_lm {
            let row = &logits_h[t * vocab_lm..(t + 1) * vocab_lm];
            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(format!("lm_head_logits_nvfp4 non-finite at row {t} col {i}"));
                }
                if v > best_val {
                    best_val = v;
                    best_id = i;
                }
            }
            if arg_h[t] != best_id as u32 {
                return Err(format!(
                    "lm_head_full_argmax_nvfp4 row {t} mismatch: got {} vs logits argmax {best_id}",
                    arg_h[t]
                ));
            }
        }
    }

    Ok(())
}

fn cell_gr_ple() -> Result<(), String> {
    let (ctx, stream, _target, kernels) = init_ptx_context()?;
    let t_count = 5usize;
    let s_streams = 4usize;
    let h_dim = 512usize;
    let sh_dim = s_streams * h_dim;
    let lowrank = 64usize;
    let vocab = 16usize;
    let eps = 1e-6f32;

    let tok_ids = vec![3u32, 9u32, 1u32, 7u32, 12u32];
    let embed_bf16 = make_bf16_vec(vocab * h_dim, 301, 0.25);
    let hc_norm = make_f32_vec(h_dim, 302, 0.25);
    let down_w = make_bf16_vec(lowrank * sh_dim, 303, 0.08);
    let inj_w = make_bf16_vec(s_streams * sh_dim, 304, 0.08);
    let up_perm = make_bf16_vec(h_dim * lowrank * s_streams, 305, 0.08);
    let tok_w_fp8: Vec<u8> = (0..(t_count * h_dim)).map(|i| (((i * 7 + 3) % 60) as u8) + 8).collect();
    let k_proj = make_bf16_vec(t_count * sh_dim, 306, 0.2);
    let v_proj = make_bf16_vec(t_count * h_dim, 307, 0.2);
    let norm_k: Vec<f32> = make_f32_vec(sh_dim, 308, 0.2).into_iter().map(|v| 1.0 + v).collect();
    let norm_q: Vec<f32> = make_f32_vec(sh_dim, 309, 0.2).into_iter().map(|v| 1.0 + v).collect();
    let norm_c: Vec<f32> = make_f32_vec(sh_dim, 310, 0.2).into_iter().map(|v| 1.0 + v).collect();
    let ple_conv_w = make_f32_vec(sh_dim * 4, 311, 0.15);
    let ple_state_init = make_bf16_vec(9 * sh_dim, 312, 0.1);

    let tok_dev = upload_slice(&ctx, &stream, &tok_ids).map_err(|e| e.to_string())?;
    let emb_dev = upload_slice(&ctx, &stream, &embed_bf16).map_err(|e| e.to_string())?;
    let r_dev = alloc_dev_bytes(&ctx, &stream, t_count * sh_dim * 2)?;
    let xn_dev = alloc_dev_bytes(&ctx, &stream, t_count * sh_dim * 2)?;
    let hc_norm_dev = upload_slice(&ctx, &stream, &hc_norm).map_err(|e| e.to_string())?;
    let dw_dev = upload_slice(&ctx, &stream, &down_w).map_err(|e| e.to_string())?;
    let iw_dev = upload_slice(&ctx, &stream, &inj_w).map_err(|e| e.to_string())?;
    let gr_r_dev = alloc_dev_bytes(&ctx, &stream, t_count * lowrank * 4)?;
    let gr_i_dev = alloc_dev_bytes(&ctx, &stream, t_count * s_streams * 4)?;
    let up_dev = upload_slice(&ctx, &stream, &up_perm).map_err(|e| e.to_string())?;
    let x_dev = alloc_dev_bytes(&ctx, &stream, t_count * h_dim * 2)?;
    let col_dev = alloc_dev_bytes(&ctx, &stream, t_count * h_dim * 2)?;

    let mut tok_p = tok_dev.dev_ptr();
    let mut emb_p = emb_dev.dev_ptr();
    let mut r_p = r_dev.dev_ptr();
    let mut t_u = t_count as u32;
    let mut h_u = h_dim as u32;
    let mut s_u = s_streams as u32;
    let mut emb_params = [
        addr_of_mut!(tok_p).cast(),
        addr_of_mut!(emb_p).cast(),
        addr_of_mut!(r_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(s_u).cast(),
    ];
    // SAFETY: Buffer dimensions match [t_count, s_streams, h_dim].
    unsafe {
        kernels
            .embed_gather_4stream
            .launch((t_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut emb_params)
            .map_err(|e| e.to_string())?;
    }

    let mut hn_p = hc_norm_dev.dev_ptr();
    let mut xn_p = xn_dev.dev_ptr();
    let mut ws_u = 0u32;
    let mut add_one = 1.0f32;
    let mut eps_f = eps;
    let mut norm_params = [
        addr_of_mut!(r_p).cast(),
        addr_of_mut!(hn_p).cast(),
        addr_of_mut!(xn_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(s_u).cast(),
        addr_of_mut!(ws_u).cast(),
        addr_of_mut!(add_one).cast(),
        addr_of_mut!(eps_f).cast(),
    ];
    // SAFETY: gr_norm_grouped processes t_u * s_u CTAs cleanly.
    unsafe {
        kernels
            .gr_norm_grouped
            .launch((t_u * s_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut norm_params)
            .map_err(|e| e.to_string())?;
    }

    let mut dw_p = dw_dev.dev_ptr();
    let mut iw_p = iw_dev.dev_ptr();
    let mut gr_r_p = gr_r_dev.dev_ptr();
    let mut gr_i_p = gr_i_dev.dev_ptr();
    let mut sh_u = sh_dim as u32;
    let mut lr_u = lowrank as u32;
    let mut down_params = [
        addr_of_mut!(xn_p).cast(),
        addr_of_mut!(dw_p).cast(),
        addr_of_mut!(iw_p).cast(),
        addr_of_mut!(gr_r_p).cast(),
        addr_of_mut!(gr_i_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(sh_u).cast(),
        addr_of_mut!(lr_u).cast(),
        addr_of_mut!(s_u).cast(),
    ];
    // SAFETY: gr_down_silu_inject_batch launches 8 warps/row across (row, 8-tok tile) for [0..lowrank + s_streams).
    unsafe {
        kernels
            .gr_down_silu_inject_batch
            .launch(
                (lr_u + s_u, t_u.div_ceil(8), 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut down_params,
            )
            .map_err(|e| e.to_string())?;
    }

    let mut up_p = up_dev.dev_ptr();
    let mut x_p = x_dev.dev_ptr();
    let mut up_params = [
        addr_of_mut!(xn_p).cast(),
        addr_of_mut!(gr_r_p).cast(),
        addr_of_mut!(up_p).cast(),
        addr_of_mut!(x_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(lr_u).cast(),
        addr_of_mut!(s_u).cast(),
    ];
    // SAFETY: gr_up_mix_reduce_batch fits min(t_u, 8) * lr_u * 4 B in dynamic SMEM across 128 threads.
    unsafe {
        kernels
            .gr_up_mix_reduce_batch
            .launch(
                (h_u.div_ceil(4), t_u.div_ceil(8), 1),
                (128, 1, 1),
                t_u.min(8) * (lr_u + 8) * 2,
                &stream,
                false,
                &mut up_params,
            )
            .map_err(|e| e.to_string())?;
    }

    // Dedicated T=1 GR path on token 0 slice of xn_dev:
    let gr_r1_dev = alloc_dev_bytes(&ctx, &stream, lowrank * 4)?;
    let gr_i1_dev = alloc_dev_bytes(&ctx, &stream, s_streams * 4)?;
    let x1_dev = alloc_dev_bytes(&ctx, &stream, h_dim * 2)?;
    let mut gr_r1_p = gr_r1_dev.dev_ptr();
    let mut gr_i1_p = gr_i1_dev.dev_ptr();
    let mut x1_p = x1_dev.dev_ptr();
    let mut t1_u = 1u32;
    let mut down1_params = [
        addr_of_mut!(xn_p).cast(),
        addr_of_mut!(dw_p).cast(),
        addr_of_mut!(iw_p).cast(),
        addr_of_mut!(gr_r1_p).cast(),
        addr_of_mut!(gr_i1_p).cast(),
        addr_of_mut!(t1_u).cast(),
        addr_of_mut!(sh_u).cast(),
        addr_of_mut!(lr_u).cast(),
        addr_of_mut!(s_u).cast(),
    ];
    let mut up1_params = [
        addr_of_mut!(xn_p).cast(),
        addr_of_mut!(gr_r1_p).cast(),
        addr_of_mut!(up_p).cast(),
        addr_of_mut!(x1_p).cast(),
        addr_of_mut!(t1_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(lr_u).cast(),
        addr_of_mut!(s_u).cast(),
    ];
    // SAFETY: T=1 GR kernels operate strictly on token-0 slice [0..sh_dim).
    unsafe {
        kernels
            .gr_down_silu_inject_t1
            .launch((lr_u + s_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut down1_params)
            .map_err(|e| e.to_string())?;
        kernels
            .gr_up_mix_reduce_t1
            .launch((h_u.div_ceil(4), 1, 1), (128, 1, 1), (lr_u + 8) * 2, &stream, false, &mut up1_params)
            .map_err(|e| e.to_string())?;
    }

    // Check gr_collapse_streams on r_dev BEFORE PLE mutates r_dev!
    let mut col_p = col_dev.dev_ptr();
    let mut scale_f = 0.25f32;
    let mut col_params = [
        addr_of_mut!(r_p).cast(),
        addr_of_mut!(col_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(s_u).cast(),
        addr_of_mut!(scale_f).cast(),
    ];
    // SAFETY: gr_collapse_streams collapses [t_count, s_streams, h_dim] -> [t_count, h_dim].
    unsafe {
        kernels
            .gr_collapse_streams
            .launch(
                (h_u.div_ceil(256), t_u, 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut col_params,
            )
            .map_err(|e| e.to_string())?;
    }

    let mut x_gpu = vec![0u16; t_count * h_dim];
    let mut x1_gpu = vec![0u16; h_dim];
    let mut col_gpu = vec![0u16; t_count * h_dim];
    x_dev.dtoh_async(&mut x_gpu, &stream).map_err(|e| e.to_string())?;
    x1_dev.dtoh_async(&mut x1_gpu, &stream).map_err(|e| e.to_string())?;
    col_dev.dtoh_async(&mut col_gpu, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;

    // CPU oracle for embed_gather + gr_collapse_streams + gr_norm/down/up_mix:
    let mut r_cpu = vec![0.0f64; t_count * sh_dim];
    for (t, &tok) in tok_ids.iter().enumerate() {
        for s in 0..s_streams {
            for d in 0..h_dim {
                r_cpu[t * sh_dim + s * h_dim + d] =
                    bf16_bits_to_f32(embed_bf16[tok as usize * h_dim + d]) as f64;
            }
        }
    }
    for t in 0..t_count {
        for d in 0..h_dim {
            let mut sum = 0.0f64;
            for s in 0..s_streams {
                sum += r_cpu[t * sh_dim + s * h_dim + d];
            }
            let ref_col = sum * 0.25;
            let got_col = bf16_bits_to_f32(col_gpu[t * h_dim + d]) as f64;
            if (got_col - ref_col).abs() > 1e-2 {
                return Err(format!("gr_collapse_streams err ({t},{d}): {got_col} vs {ref_col}"));
            }
        }
    }

    let mut xn_cpu = vec![0.0f64; t_count * sh_dim];
    for t in 0..t_count {
        for s in 0..s_streams {
            let mut sq = 0.0f64;
            for d in 0..h_dim {
                let v = r_cpu[t * sh_dim + s * h_dim + d];
                sq += v * v;
            }
            let inv = 1.0 / ((sq / h_dim as f64) + eps as f64).sqrt();
            for d in 0..h_dim {
                xn_cpu[t * sh_dim + s * h_dim + d] =
                    r_cpu[t * sh_dim + s * h_dim + d] * inv * (1.0 + hc_norm[d] as f64);
            }
        }
    }
    let mut gr_r_cpu = vec![0.0f64; t_count * lowrank];
    for t in 0..t_count {
        for lr in 0..lowrank {
            let mut sum = 0.0f64;
            for d in 0..sh_dim {
                sum += xn_cpu[t * sh_dim + d] * (bf16_bits_to_f32(down_w[lr * sh_dim + d]) as f64);
            }
            let scaled = sum / (s_streams as f64);
            let silu = scaled / (1.0 + (-scaled).exp());
            gr_r_cpu[t * lowrank + lr] = bf16_bits_to_f32(f32_to_bf16_bits(silu as f32)) as f64;
        }
    }
    for t in 0..t_count {
        for d in 0..h_dim {
            let mut sum = 0.0f64;
            for s in 0..s_streams {
                let mut dot = 0.0f64;
                for lr in 0..lowrank {
                    let w = bf16_bits_to_f32(up_perm[(d * s_streams + s) * lowrank + lr]) as f64;
                    dot += gr_r_cpu[t * lowrank + lr] * w;
                }
                let gate = 1.0 / (1.0 + (-dot).exp());
                sum += gate * xn_cpu[t * sh_dim + s * h_dim + d];
            }
            sum /= s_streams as f64;
            let got = bf16_bits_to_f32(x_gpu[t * h_dim + d]) as f64;
            if (got - sum).abs() > 1e-2 {
                return Err(format!("gr_mix err ({t},{d}): {got} vs {sum}"));
            }
            if t == 0 {
                let got1 = bf16_bits_to_f32(x1_gpu[d]) as f64;
                if (got1 - sum).abs() > 1e-2 {
                    return Err(format!("gr_mix_t1 err (0,{d}): {got1} vs {sum}"));
                }
                if x_gpu[d] != x1_gpu[d] {
                    return Err(format!(
                        "gr_mix batch/t1 bit mismatch (0,{d}): {:#06x} vs {:#06x}",
                        x_gpu[d], x1_gpu[d]
                    ));
                }
            }
        }
    }

    let ks_u = sh_u.div_ceil(256);
    let mut tot_rows_u = lr_u + s_u;
    let mma_part_dev =
        alloc_dev_bytes(&ctx, &stream, t_count * (lowrank + s_streams) * (ks_u as usize) * 4)?;
    let gr_r_mma_dev = alloc_dev_bytes(&ctx, &stream, t_count * lowrank * 2)?;
    let gr_i_mma_dev = alloc_dev_bytes(&ctx, &stream, t_count * s_streams * 4)?;
    let x_mma_dev = alloc_dev_bytes(&ctx, &stream, t_count * h_dim * 2)?;
    let mma_part1_dev =
        alloc_dev_bytes(&ctx, &stream, (lowrank + s_streams) * (ks_u as usize) * 4)?;
    let gr_r1_mma_dev = alloc_dev_bytes(&ctx, &stream, lowrank * 2)?;
    let gr_i1_mma_dev = alloc_dev_bytes(&ctx, &stream, s_streams * 4)?;

    let mut ks_val = ks_u;
    let mut mp_p = mma_part_dev.dev_ptr();
    let mut gr_r_mma_p = gr_r_mma_dev.dev_ptr();
    let mut gr_i_mma_p = gr_i_mma_dev.dev_ptr();
    let mut x_mma_p = x_mma_dev.dev_ptr();
    let mut down_mma_params = [
        addr_of_mut!(xn_p).cast(),
        addr_of_mut!(dw_p).cast(),
        addr_of_mut!(iw_p).cast(),
        addr_of_mut!(mp_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(sh_u).cast(),
        addr_of_mut!(lr_u).cast(),
        addr_of_mut!(tot_rows_u).cast(),
        addr_of_mut!(ks_val).cast(),
    ];
    let mut down_red_params = [
        addr_of_mut!(mp_p).cast(),
        addr_of_mut!(gr_r_mma_p).cast(),
        addr_of_mut!(gr_i_mma_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(lr_u).cast(),
        addr_of_mut!(tot_rows_u).cast(),
        addr_of_mut!(s_u).cast(),
        addr_of_mut!(ks_val).cast(),
    ];
    let mut up_mma_params = [
        addr_of_mut!(xn_p).cast(),
        addr_of_mut!(gr_r_mma_p).cast(),
        addr_of_mut!(up_p).cast(),
        addr_of_mut!(x_mma_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(lr_u).cast(),
        addr_of_mut!(s_u).cast(),
    ];
    let mut mp1_p = mma_part1_dev.dev_ptr();
    let mut gr_r1_mma_p = gr_r1_mma_dev.dev_ptr();
    let mut gr_i1_mma_p = gr_i1_mma_dev.dev_ptr();
    let mut down_mma1_params = [
        addr_of_mut!(xn_p).cast(),
        addr_of_mut!(dw_p).cast(),
        addr_of_mut!(iw_p).cast(),
        addr_of_mut!(mp1_p).cast(),
        addr_of_mut!(t1_u).cast(),
        addr_of_mut!(sh_u).cast(),
        addr_of_mut!(lr_u).cast(),
        addr_of_mut!(tot_rows_u).cast(),
        addr_of_mut!(ks_val).cast(),
    ];
    let mut down_red1_params = [
        addr_of_mut!(mp1_p).cast(),
        addr_of_mut!(gr_r1_mma_p).cast(),
        addr_of_mut!(gr_i1_mma_p).cast(),
        addr_of_mut!(t1_u).cast(),
        addr_of_mut!(lr_u).cast(),
        addr_of_mut!(tot_rows_u).cast(),
        addr_of_mut!(s_u).cast(),
        addr_of_mut!(ks_val).cast(),
    ];
    // SAFETY: Buffer dimensions match gr_down_mma_splitk, gr_down_splitk_reduce, and gr_up_mix_reduce_batch contracts.
    unsafe {
        kernels
            .gr_down_mma_splitk
            .launch(
                (tot_rows_u.div_ceil(16), t_u.div_ceil(8), ks_val),
                (128, 1, 1),
                0,
                &stream,
                false,
                &mut down_mma_params,
            )
            .map_err(|e| e.to_string())?;
        kernels
            .gr_down_splitk_reduce
            .launch(
                (tot_rows_u.div_ceil(32), t_u, 1),
                (32, 1, 1),
                0,
                &stream,
                false,
                &mut down_red_params,
            )
            .map_err(|e| e.to_string())?;
        kernels
            .gr_up_mix_reduce_batch
            .launch(
                (h_u.div_ceil(4), t_u.div_ceil(8), 1),
                (128, 1, 1),
                t_u.min(8) * (lr_u + 8) * 2,
                &stream,
                false,
                &mut up_mma_params,
            )
            .map_err(|e| e.to_string())?;
        kernels
            .gr_down_mma_splitk
            .launch(
                (tot_rows_u.div_ceil(16), 1, ks_val),
                (128, 1, 1),
                0,
                &stream,
                false,
                &mut down_mma1_params,
            )
            .map_err(|e| e.to_string())?;
        kernels
            .gr_down_splitk_reduce
            .launch(
                (tot_rows_u.div_ceil(32), 1, 1),
                (32, 1, 1),
                0,
                &stream,
                false,
                &mut down_red1_params,
            )
            .map_err(|e| e.to_string())?;
    }

    let mut gr_i_ref = vec![0.0f32; t_count * s_streams];
    let mut gr_r_mma_h = vec![0u16; t_count * lowrank];
    let mut gr_i_mma_h = vec![0.0f32; t_count * s_streams];
    let mut x_mma_h = vec![0u16; t_count * h_dim];
    let mut gr_r1_mma_h = vec![0u16; lowrank];
    let mut gr_i1_mma_h = vec![0.0f32; s_streams];
    gr_i_dev.dtoh_async(&mut gr_i_ref, &stream).map_err(|e| e.to_string())?;
    gr_r_mma_dev.dtoh_async(&mut gr_r_mma_h, &stream).map_err(|e| e.to_string())?;
    gr_i_mma_dev.dtoh_async(&mut gr_i_mma_h, &stream).map_err(|e| e.to_string())?;
    x_mma_dev.dtoh_async(&mut x_mma_h, &stream).map_err(|e| e.to_string())?;
    gr_r1_mma_dev.dtoh_async(&mut gr_r1_mma_h, &stream).map_err(|e| e.to_string())?;
    gr_i1_mma_dev.dtoh_async(&mut gr_i1_mma_h, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;

    for t in 0..t_count {
        for lr in 0..lowrank {
            let got = bf16_bits_to_f32(gr_r_mma_h[t * lowrank + lr]) as f64;
            let want = gr_r_cpu[t * lowrank + lr];
            if (got - want).abs() > 1e-2 {
                return Err(format!("gr_down_mma_splitk r err ({t},{lr}): {got} vs {want}"));
            }
            if t == 0 && gr_r1_mma_h[lr] != gr_r_mma_h[lr] {
                return Err(format!(
                    "gr_down_mma_splitk r batch/t1 bit mismatch (0,{lr}): {:#06x} vs {:#06x}",
                    gr_r_mma_h[lr], gr_r1_mma_h[lr]
                ));
            }
        }
        for s in 0..s_streams {
            let got = gr_i_mma_h[t * s_streams + s];
            let want = gr_i_ref[t * s_streams + s];
            if (got - want).abs() > 1e-3 {
                return Err(format!("gr_down_mma_splitk inj err ({t},{s}): {got} vs {want}"));
            }
            if t == 0 && gr_i1_mma_h[s].to_bits() != got.to_bits() {
                return Err(format!(
                    "gr_down_mma_splitk inj batch/t1 bit mismatch (0,{s}): {:#010x} vs {:#010x}",
                    got.to_bits(),
                    gr_i1_mma_h[s].to_bits()
                ));
            }
        }
        for d in 0..h_dim {
            let got = bf16_bits_to_f32(x_mma_h[t * h_dim + d]);
            let want = bf16_bits_to_f32(x_gpu[t * h_dim + d]);
            if (got - want).abs() > 2e-2 {
                return Err(format!("gr_down_mma_splitk x err ({t},{d}): {got} vs {want}"));
            }
        }
    }

    // G10: verify gr_down_mma_packed_splitk + gr_down_splitk_reduce + gr_up_mix_reduce_packed_{t1,batch}.
    {
        let mut down_comb = Vec::with_capacity(down_w.len() + inj_w.len());
        down_comb.extend_from_slice(&down_w);
        down_comb.extend_from_slice(&inj_w);
        let dw_pk_h = pack_bf16_mma_16x32(&down_comb, lowrank + s_streams, sh_dim);
        let up_pk_h = pack_bf16_mma_16x32(&up_perm, h_dim * s_streams, lowrank);
        let dw_pk_dev = upload_slice(&ctx, &stream, &dw_pk_h).map_err(|e| e.to_string())?;
        let up_pk_dev = upload_slice(&ctx, &stream, &up_pk_h).map_err(|e| e.to_string())?;

        let mut ks_pk = sh_u.div_ceil(512);
        let mut kb_dn_u = sh_u.div_ceil(32);
        let mut kb_up_u = lr_u.div_ceil(32);
        let pk_part_dev =
            alloc_dev_bytes(&ctx, &stream, t_count * (lowrank + s_streams) * (ks_pk as usize) * 4)?;
        let gr_r_pk_dev = alloc_dev_bytes(&ctx, &stream, t_count * lowrank * 2)?;
        let gr_i_pk_dev = alloc_dev_bytes(&ctx, &stream, t_count * s_streams * 4)?;
        let x_pk_dev = alloc_dev_bytes(&ctx, &stream, t_count * h_dim * 2)?;

        let pk_part1_dev =
            alloc_dev_bytes(&ctx, &stream, (lowrank + s_streams) * (ks_pk as usize) * 4)?;
        let gr_r1_pk_dev = alloc_dev_bytes(&ctx, &stream, lowrank * 2)?;
        let gr_i1_pk_dev = alloc_dev_bytes(&ctx, &stream, s_streams * 4)?;
        let x1_pk_dev = alloc_dev_bytes(&ctx, &stream, h_dim * 2)?;

        let mut dw_pkp = dw_pk_dev.dev_ptr();
        let mut up_pkp = up_pk_dev.dev_ptr();
        let mut pkp_p = pk_part_dev.dev_ptr();
        let mut grp_p = gr_r_pk_dev.dev_ptr();
        let mut gip_p = gr_i_pk_dev.dev_ptr();
        let mut xp_p = x_pk_dev.dev_ptr();

        let mut pkp1_p = pk_part1_dev.dev_ptr();
        let mut grp1_p = gr_r1_pk_dev.dev_ptr();
        let mut gip1_p = gr_i1_pk_dev.dev_ptr();
        let mut xp1_p = x1_pk_dev.dev_ptr();

        let mut dn_pk_p = [
            addr_of_mut!(xn_p).cast(),
            addr_of_mut!(dw_pkp).cast(),
            addr_of_mut!(pkp_p).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(sh_u).cast(),
            addr_of_mut!(tot_rows_u).cast(),
            addr_of_mut!(kb_dn_u).cast(),
        ];
        let mut rd_pk_p = [
            addr_of_mut!(pkp_p).cast(),
            addr_of_mut!(grp_p).cast(),
            addr_of_mut!(gip_p).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(lr_u).cast(),
            addr_of_mut!(tot_rows_u).cast(),
            addr_of_mut!(s_u).cast(),
            addr_of_mut!(ks_pk).cast(),
        ];
        let mut up_pk_p = [
            addr_of_mut!(xn_p).cast(),
            addr_of_mut!(grp_p).cast(),
            addr_of_mut!(up_pkp).cast(),
            addr_of_mut!(xp_p).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(h_u).cast(),
            addr_of_mut!(lr_u).cast(),
            addr_of_mut!(s_u).cast(),
            addr_of_mut!(kb_up_u).cast(),
        ];

        let mut dn1_pk_p = [
            addr_of_mut!(xn_p).cast(),
            addr_of_mut!(dw_pkp).cast(),
            addr_of_mut!(pkp1_p).cast(),
            addr_of_mut!(t1_u).cast(),
            addr_of_mut!(sh_u).cast(),
            addr_of_mut!(tot_rows_u).cast(),
            addr_of_mut!(kb_dn_u).cast(),
        ];
        let mut rd1_pk_p = [
            addr_of_mut!(pkp1_p).cast(),
            addr_of_mut!(grp1_p).cast(),
            addr_of_mut!(gip1_p).cast(),
            addr_of_mut!(t1_u).cast(),
            addr_of_mut!(lr_u).cast(),
            addr_of_mut!(tot_rows_u).cast(),
            addr_of_mut!(s_u).cast(),
            addr_of_mut!(ks_pk).cast(),
        ];
        let mut up1_pk_p = [
            addr_of_mut!(xn_p).cast(),
            addr_of_mut!(grp1_p).cast(),
            addr_of_mut!(up_pkp).cast(),
            addr_of_mut!(xp1_p).cast(),
            addr_of_mut!(t1_u).cast(),
            addr_of_mut!(h_u).cast(),
            addr_of_mut!(lr_u).cast(),
            addr_of_mut!(s_u).cast(),
            addr_of_mut!(kb_up_u).cast(),
        ];
        // SAFETY: Packed GR buffers match K_SLICE=512 down MMA (4 warps), Split-K reduce, and h_dim/4 up MMA contracts.
        unsafe {
            kernels
                .gr_down_mma_packed_splitk
                .launch((tot_rows_u.div_ceil(16), t_u.div_ceil(8), ks_pk), (128, 1, 1), 0, &stream, false, &mut dn_pk_p)
                .map_err(|e| e.to_string())?;
            kernels
                .gr_down_splitk_reduce
                .launch((tot_rows_u.div_ceil(32), t_u, 1), (32, 1, 1), 0, &stream, false, &mut rd_pk_p)
                .map_err(|e| e.to_string())?;
            kernels
                .gr_up_mix_reduce_packed_batch
                .launch((h_u.div_ceil(4), t_u.div_ceil(8), 1), (128, 1, 1), t_u.min(8) * (lr_u + 8) * 2, &stream, false, &mut up_pk_p)
                .map_err(|e| e.to_string())?;
            kernels
                .gr_down_mma_packed_splitk
                .launch((tot_rows_u.div_ceil(16), 1, ks_pk), (128, 1, 1), 0, &stream, false, &mut dn1_pk_p)
                .map_err(|e| e.to_string())?;
            kernels
                .gr_down_splitk_reduce
                .launch((tot_rows_u.div_ceil(32), 1, 1), (32, 1, 1), 0, &stream, false, &mut rd1_pk_p)
                .map_err(|e| e.to_string())?;
            kernels
                .gr_up_mix_reduce_packed_t1
                .launch((h_u.div_ceil(4), 1, 1), (128, 1, 1), (lr_u + 8) * 2, &stream, false, &mut up1_pk_p)
                .map_err(|e| e.to_string())?;
        }

        let mut gr_r_pk_h = vec![0u16; t_count * lowrank];
        let mut gr_i_pk_h = vec![0.0f32; t_count * s_streams];
        let mut x_pk_h = vec![0u16; t_count * h_dim];
        let mut gr_r1_pk_h = vec![0u16; lowrank];
        let mut gr_i1_pk_h = vec![0.0f32; s_streams];
        let mut x1_pk_h = vec![0u16; h_dim];
        gr_r_pk_dev.dtoh_async(&mut gr_r_pk_h, &stream).map_err(|e| e.to_string())?;
        gr_i_pk_dev.dtoh_async(&mut gr_i_pk_h, &stream).map_err(|e| e.to_string())?;
        x_pk_dev.dtoh_async(&mut x_pk_h, &stream).map_err(|e| e.to_string())?;
        gr_r1_pk_dev.dtoh_async(&mut gr_r1_pk_h, &stream).map_err(|e| e.to_string())?;
        gr_i1_pk_dev.dtoh_async(&mut gr_i1_pk_h, &stream).map_err(|e| e.to_string())?;
        x1_pk_dev.dtoh_async(&mut x1_pk_h, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        for t in 0..t_count {
            for lr in 0..lowrank {
                let got = bf16_bits_to_f32(gr_r_pk_h[t * lowrank + lr]) as f64;
                let want = gr_r_cpu[t * lowrank + lr];
                if (got - want).abs() > 1e-2 {
                    return Err(format!("gr_down_mma_packed_splitk r err ({t},{lr}): {got} vs {want}"));
                }
                if t == 0 && gr_r1_pk_h[lr] != gr_r_pk_h[lr] {
                    return Err(format!("gr_down_mma_packed_splitk r batch/t1 bit mismatch (0,{lr})"));
                }
            }
            for s in 0..s_streams {
                let got = gr_i_pk_h[t * s_streams + s];
                let want = gr_i_ref[t * s_streams + s];
                if (got - want).abs() > 1e-3 {
                    return Err(format!("gr_down_mma_packed_splitk inj err ({t},{s}): {got} vs {want}"));
                }
                if t == 0 && gr_i1_pk_h[s].to_bits() != got.to_bits() {
                    return Err(format!("gr_down_mma_packed_splitk inj batch/t1 bit mismatch (0,{s})"));
                }
            }
            for d in 0..h_dim {
                let mut sum_x = 0.0f64;
                for s in 0..s_streams {
                    let mut dot = 0.0f64;
                    for lr in 0..lowrank {
                        let w = bf16_bits_to_f32(up_perm[(d * s_streams + s) * lowrank + lr]) as f64;
                        dot += gr_r_cpu[t * lowrank + lr] * w;
                    }
                    let gate = 1.0 / (1.0 + (-dot).exp());
                    sum_x += gate * xn_cpu[t * sh_dim + s * h_dim + d];
                }
                let ref_x = sum_x / (s_streams as f64);
                let got = bf16_bits_to_f32(x_pk_h[t * h_dim + d]) as f64;
                if (got - ref_x).abs() > 1e-2 {
                    return Err(format!("gr_up_mix_reduce_packed err ({t},{d}): {got} vs {ref_x}"));
                }
                if t == 0 && x1_pk_h[d] != x_pk_h[d] {
                    return Err(format!("gr_up_mix_reduce_packed t1 vs batch bit mismatch (0,{d})"));
                }
            }
        }
    }

    // Vitrified-GR FP8 kernels check + 0-ULP T=1/batch parity:
    let mut q_scratch = GpuQuantScratch::new(&ctx, (lowrank * sh_dim).max(h_dim * s_streams * lowrank))
        .map_err(|e| e.to_string())?;
    let (dw_f8_buf, dw_f8_sc) = match quantize_bf16_matrix_gpu(
        &ctx,
        &stream,
        &kernels,
        &mut q_scratch,
        &down_w,
        lowrank,
        sh_dim,
        DenseQuantMode::Fp8,
    )
    .map_err(|e| e.to_string())?
    {
        QuantLinear::Fp8 { w, scales, .. } => (w, scales),
        _ => return Err("expected Fp8 down_w".to_string()),
    };
    let (up_f8_buf, up_f8_sc) = match quantize_bf16_matrix_gpu(
        &ctx,
        &stream,
        &kernels,
        &mut q_scratch,
        &up_perm,
        h_dim * s_streams,
        lowrank,
        DenseQuantMode::Fp8,
    )
    .map_err(|e| e.to_string())?
    {
        QuantLinear::Fp8 { w, scales, .. } => (w, scales),
        _ => return Err("expected Fp8 up_perm".to_string()),
    };

    let gr_rf8_dev = alloc_dev_bytes(&ctx, &stream, t_count * lowrank * 4)?;
    let gr_if8_dev = alloc_dev_bytes(&ctx, &stream, t_count * s_streams * 4)?;
    let xf8_dev = alloc_dev_bytes(&ctx, &stream, t_count * h_dim * 2)?;
    let gr_rf8_1_dev = alloc_dev_bytes(&ctx, &stream, lowrank * 4)?;
    let gr_if8_1_dev = alloc_dev_bytes(&ctx, &stream, s_streams * 4)?;
    let xf8_1_dev = alloc_dev_bytes(&ctx, &stream, h_dim * 2)?;

    let mut dw_f8_p = dw_f8_buf.dev_ptr();
    let mut dw_sc_p = dw_f8_sc.dev_ptr();
    let mut up_f8_p = up_f8_buf.dev_ptr();
    let mut up_sc_p = up_f8_sc.dev_ptr();
    let mut gr_rf8_p = gr_rf8_dev.dev_ptr();
    let mut gr_if8_p = gr_if8_dev.dev_ptr();
    let mut xf8_p = xf8_dev.dev_ptr();
    let mut down_f8_params = [
        addr_of_mut!(xn_p).cast(),
        addr_of_mut!(dw_f8_p).cast(),
        addr_of_mut!(dw_sc_p).cast(),
        addr_of_mut!(iw_p).cast(),
        addr_of_mut!(gr_rf8_p).cast(),
        addr_of_mut!(gr_if8_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(sh_u).cast(),
        addr_of_mut!(lr_u).cast(),
        addr_of_mut!(s_u).cast(),
    ];
    let mut up_f8_params = [
        addr_of_mut!(xn_p).cast(),
        addr_of_mut!(gr_rf8_p).cast(),
        addr_of_mut!(up_f8_p).cast(),
        addr_of_mut!(up_sc_p).cast(),
        addr_of_mut!(xf8_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(lr_u).cast(),
        addr_of_mut!(s_u).cast(),
    ];
    // SAFETY: FP8 GR batch kernel buffers and grid/SMEM match validated signatures.
    unsafe {
        kernels
            .gr_down_silu_inject_fp8_batch
            .launch(
                (lr_u + s_u, t_u.div_ceil(8), 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut down_f8_params,
            )
            .map_err(|e| e.to_string())?;
        kernels
            .gr_up_mix_reduce_fp8_batch
            .launch(
                (h_u.div_ceil(4), t_u.div_ceil(8), 1),
                (128, 1, 1),
                t_u.min(8) * lr_u * 4,
                &stream,
                false,
                &mut up_f8_params,
            )
            .map_err(|e| e.to_string())?;
    }

    let mut gr_rf8_1_p = gr_rf8_1_dev.dev_ptr();
    let mut gr_if8_1_p = gr_if8_1_dev.dev_ptr();
    let mut xf8_1_p = xf8_1_dev.dev_ptr();
    let mut down_f8_1_params = [
        addr_of_mut!(xn_p).cast(),
        addr_of_mut!(dw_f8_p).cast(),
        addr_of_mut!(dw_sc_p).cast(),
        addr_of_mut!(iw_p).cast(),
        addr_of_mut!(gr_rf8_1_p).cast(),
        addr_of_mut!(gr_if8_1_p).cast(),
        addr_of_mut!(t1_u).cast(),
        addr_of_mut!(sh_u).cast(),
        addr_of_mut!(lr_u).cast(),
        addr_of_mut!(s_u).cast(),
    ];
    let mut up_f8_1_params = [
        addr_of_mut!(xn_p).cast(),
        addr_of_mut!(gr_rf8_1_p).cast(),
        addr_of_mut!(up_f8_p).cast(),
        addr_of_mut!(up_sc_p).cast(),
        addr_of_mut!(xf8_1_p).cast(),
        addr_of_mut!(t1_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(lr_u).cast(),
        addr_of_mut!(s_u).cast(),
    ];
    // SAFETY: FP8 GR T=1 kernel buffers match token-0 slice cleanly.
    unsafe {
        kernels
            .gr_down_silu_inject_fp8_t1
            .launch((lr_u + s_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut down_f8_1_params)
            .map_err(|e| e.to_string())?;
        kernels
            .gr_up_mix_reduce_fp8_t1
            .launch((h_u.div_ceil(4), 1, 1), (128, 1, 1), lr_u * 4, &stream, false, &mut up_f8_1_params)
            .map_err(|e| e.to_string())?;
    }

    let mut x_fp8_gpu = vec![0u16; t_count * h_dim];
    let mut x1_fp8_gpu = vec![0u16; h_dim];
    xf8_dev.dtoh_async(&mut x_fp8_gpu, &stream).map_err(|e| e.to_string())?;
    xf8_1_dev.dtoh_async(&mut x1_fp8_gpu, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;

    for t in 0..t_count {
        for d in 0..h_dim {
            let mut sum = 0.0f64;
            for s in 0..s_streams {
                let mut dot = 0.0f64;
                for lr in 0..lowrank {
                    let w = bf16_bits_to_f32(up_perm[(d * s_streams + s) * lowrank + lr]) as f64;
                    dot += gr_r_cpu[t * lowrank + lr] * w;
                }
                let gate = 1.0 / (1.0 + (-dot).exp());
                sum += gate * xn_cpu[t * sh_dim + s * h_dim + d];
            }
            sum /= s_streams as f64;
            let got = bf16_bits_to_f32(x_fp8_gpu[t * h_dim + d]) as f64;
            if (got - sum).abs() > 3e-2 {
                return Err(format!("gr_mix_fp8 err ({t},{d}): {got} vs {sum}"));
            }
            if t == 0 {
                let got1 = bf16_bits_to_f32(x1_fp8_gpu[d]) as f64;
                if (got1 - sum).abs() > 3e-2 {
                    return Err(format!("gr_mix_fp8_t1 err (0,{d}): {got1} vs {sum}"));
                }
                if x_fp8_gpu[d] != x1_fp8_gpu[d] {
                    return Err(format!(
                        "gr_mix_fp8 batch/t1 bit mismatch (0,{d}): {:#06x} vs {:#06x}",
                        x_fp8_gpu[d], x1_fp8_gpu[d]
                    ));
                }
            }
        }
    }

    // PLE pipeline check: ple_dequant_fp8 + ple_gate_gv_conv_norm + ple_dilated_conv_inject.
    let fp8_dev = upload_slice(&ctx, &stream, &tok_w_fp8).map_err(|e| e.to_string())?;
    let bf16_dev = alloc_dev_bytes(&ctx, &stream, t_count * h_dim * 2)?;
    let kp_dev = upload_slice(&ctx, &stream, &k_proj).map_err(|e| e.to_string())?;
    let vp_dev = upload_slice(&ctx, &stream, &v_proj).map_err(|e| e.to_string())?;
    let nk_dev = upload_slice(&ctx, &stream, &norm_k).map_err(|e| e.to_string())?;
    let nq_dev = upload_slice(&ctx, &stream, &norm_q).map_err(|e| e.to_string())?;
    let nc_dev = upload_slice(&ctx, &stream, &norm_c).map_err(|e| e.to_string())?;
    let u_dev = alloc_dev_bytes(&ctx, &stream, t_count * sh_dim * 2)?;
    let c_dev = alloc_dev_bytes(&ctx, &stream, t_count * sh_dim * 2)?;
    let cw_dev = upload_slice(&ctx, &stream, &ple_conv_w).map_err(|e| e.to_string())?;
    let cs_dev = upload_slice(&ctx, &stream, &ple_state_init).map_err(|e| e.to_string())?;
    let ocs_dev = upload_slice(&ctx, &stream, &ple_state_init).map_err(|e| e.to_string())?;

    let mut fp8_p = fp8_dev.dev_ptr();
    let mut bf16_p = bf16_dev.dev_ptr();
    let mut tot_el = (t_count * h_dim) as u32;
    let mut ple_scale = 0.05f32;
    let mut dq_params = [
        addr_of_mut!(fp8_p).cast(),
        addr_of_mut!(bf16_p).cast(),
        addr_of_mut!(tot_el).cast(),
        addr_of_mut!(ple_scale).cast(),
    ];
    // SAFETY: Buffer sizes equal tot_el bytes and tot_el * 2 bytes.
    unsafe {
        kernels
            .ple_dequant_fp8
            .launch(
                (tot_el.div_ceil(1024), 1, 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut dq_params,
            )
            .map_err(|e| e.to_string())?;
    }

    let mut kp_p = kp_dev.dev_ptr();
    let mut vp_p = vp_dev.dev_ptr();
    let mut nk_p = nk_dev.dev_ptr();
    let mut nq_p = nq_dev.dev_ptr();
    let mut nc_p = nc_dev.dev_ptr();
    let mut u_p = u_dev.dev_ptr();
    let mut c_p = c_dev.dev_ptr();
    let mut gv_params = [
        addr_of_mut!(r_p).cast(),
        addr_of_mut!(kp_p).cast(),
        addr_of_mut!(vp_p).cast(),
        addr_of_mut!(nk_p).cast(),
        addr_of_mut!(nq_p).cast(),
        addr_of_mut!(nc_p).cast(),
        addr_of_mut!(u_p).cast(),
        addr_of_mut!(c_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(s_u).cast(),
        addr_of_mut!(eps_f).cast(),
    ];
    // SAFETY: Buffers match [t_count, s_streams, h_dim] contract.
    unsafe {
        kernels
            .ple_gate_gv_conv_norm
            .launch(
                (t_u * s_u, 1, 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut gv_params,
            )
            .map_err(|e| e.to_string())?;
    }

    let mut cw_p = cw_dev.dev_ptr();
    let mut cs_p = cs_dev.dev_ptr();
    let mut ocs_p = ocs_dev.dev_ptr();
    let mut ws_one = 1u32;
    let mut conv_params = [
        addr_of_mut!(r_p).cast(),
        addr_of_mut!(u_p).cast(),
        addr_of_mut!(c_p).cast(),
        addr_of_mut!(cw_p).cast(),
        addr_of_mut!(cs_p).cast(),
        addr_of_mut!(ocs_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(sh_u).cast(),
        addr_of_mut!(ws_one).cast(),
    ];
    // SAFETY: Depthwise conv ring and R buffer match [9, sh_dim] and [t_count, sh_dim].
    unsafe {
        kernels
            .ple_dilated_conv_inject
            .launch(
                (sh_u.div_ceil(256), 1, 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut conv_params,
            )
            .map_err(|e| e.to_string())?;
    }

    let mut dq_host = vec![0u16; t_count * h_dim];
    let mut r_after = vec![0u16; t_count * sh_dim];
    bf16_dev.dtoh_async(&mut dq_host, &stream).map_err(|e| e.to_string())?;
    r_dev.dtoh_async(&mut r_after, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;

    for (idx, &raw) in tok_w_fp8.iter().enumerate() {
        let ref_dq = decode_ue4m3(raw & 0x7F).unwrap_or(0.0) as f64
            * if (raw & 0x80) != 0 { -1.0 } else { 1.0 }
            * (ple_scale as f64);
        let got_dq = bf16_bits_to_f32(dq_host[idx]) as f64;
        if (got_dq - ref_dq).abs() > 1e-2 {
            return Err(format!("ple_dequant_fp8 err at {idx}: {got_dq} vs {ref_dq}"));
        }
    }

    let mut u_cpu = vec![0.0f64; t_count * sh_dim];
    let mut c_cpu = vec![0.0f64; t_count * sh_dim];
    for t in 0..t_count {
        for s in 0..s_streams {
            let mut ksq = 0.0f64;
            let mut qsq = 0.0f64;
            let mut kq = 0.0f64;
            for d in 0..h_dim {
                let idx = t * sh_dim + s * h_dim + d;
                let w_idx = s * h_dim + d;
                let kv = bf16_bits_to_f32(k_proj[idx]) as f64;
                let qv = r_cpu[idx];
                ksq += kv * kv;
                qsq += qv * qv;
                kq += kv * (norm_k[w_idx] as f64) * qv * (norm_q[w_idx] as f64);
            }
            let inv_k = 1.0 / ((ksq / h_dim as f64) + eps as f64).sqrt();
            let inv_q = 1.0 / ((qsq / h_dim as f64) + eps as f64).sqrt();
            let dot = kq * inv_k * inv_q / (h_dim as f64).sqrt();
            let g_abs = dot.abs().max(1e-6).sqrt();
            let g_s = if dot >= 0.0 { g_abs } else { -g_abs };
            let sig = 1.0 / (1.0 + (-g_s).exp());
            let mut usq = 0.0f64;
            for d in 0..h_dim {
                let u_v = sig * (bf16_bits_to_f32(v_proj[t * h_dim + d]) as f64);
                u_cpu[t * sh_dim + s * h_dim + d] = u_v;
                usq += u_v * u_v;
            }
            let inv_u = 1.0 / ((usq / h_dim as f64) + eps as f64).sqrt();
            for d in 0..h_dim {
                let idx = t * sh_dim + s * h_dim + d;
                c_cpu[idx] = u_cpu[idx] * inv_u * (norm_c[s * h_dim + d] as f64);
            }
        }
    }
    let mut ring: Vec<[f64; 9]> = (0..sh_dim)
        .map(|d| std::array::from_fn(|f| bf16_bits_to_f32(ple_state_init[f * sh_dim + d]) as f64))
        .collect();
    for t in 0..t_count {
        for d in 0..sh_dim {
            let idx = t * sh_dim + d;
            let conv = (ple_conv_w[d * 4] as f64) * ring[d][0]
                + (ple_conv_w[d * 4 + 1] as f64) * ring[d][3]
                + (ple_conv_w[d * 4 + 2] as f64) * ring[d][6]
                + (ple_conv_w[d * 4 + 3] as f64) * c_cpu[idx];
            let silu = conv / (1.0 + (-conv).exp());
            let ref_r = r_cpu[idx] + u_cpu[idx] + silu;
            ring[d].rotate_left(1);
            ring[d][8] = c_cpu[idx];
            let got_r = bf16_bits_to_f32(r_after[idx]) as f64;
            if (got_r - ref_r).abs() > 2e-2 {
                return Err(format!("ple_dilated_conv_inject err ({t},{d}): {got_r} vs {ref_r}"));
            }
        }
    }

    // Fused linear_splitk_reduce_gr_scatter_norm vs unfused splitk_reduce_gr_scatter + gr_norm_grouped + CPU FP64.
    {
        let ft = 4usize;
        let fh = 512usize;
        let fs = 4usize;
        let fks = 3usize;
        let fsh = fs * fh;
        let part_host = make_f32_vec(fks * ft * fh, 391, 0.2);
        let r_init = make_bf16_vec(ft * fsh, 392, 0.25);
        let inj_host = make_f32_vec(ft * fs, 393, 0.35);
        let hcn_host = make_f32_vec(fsh, 394, 0.2);

        let part_dev = upload_slice(&ctx, &stream, &part_host).map_err(|e| e.to_string())?;
        let r_unf_dev = upload_slice(&ctx, &stream, &r_init).map_err(|e| e.to_string())?;
        let r_fus_dev = upload_slice(&ctx, &stream, &r_init).map_err(|e| e.to_string())?;
        let inj_dev = upload_slice(&ctx, &stream, &inj_host).map_err(|e| e.to_string())?;
        let hcn_dev = upload_slice(&ctx, &stream, &hcn_host).map_err(|e| e.to_string())?;
        let xn_unf_dev = alloc_dev_bytes(&ctx, &stream, ft * fsh * 2)?;
        let xn_fus_dev = alloc_dev_bytes(&ctx, &stream, ft * fsh * 2)?;

        let mut pp = part_dev.dev_ptr();
        let mut zero_out = 0u64;
        let mut inj_p = inj_dev.dev_ptr();
        let mut ru_p = r_unf_dev.dev_ptr();
        let mut rf_p = r_fus_dev.dev_ptr();
        let mut hn_fp = hcn_dev.dev_ptr();
        let mut xnu_p = xn_unf_dev.dev_ptr();
        let mut xnf_p = xn_fus_dev.dev_ptr();
        let mut ft_u = ft as u32;
        let mut fh_u = fh as u32;
        let mut fs_u = fs as u32;
        let mut fks_u = fks as u32;
        let mut fws_u = fh as u32;
        let mut f_add1 = 1.0f32;
        let mut f_eps = eps;

        let mut unf_sk_p = [
            addr_of_mut!(pp).cast(),
            addr_of_mut!(zero_out).cast(),
            addr_of_mut!(inj_p).cast(),
            addr_of_mut!(ru_p).cast(),
            addr_of_mut!(ft_u).cast(),
            addr_of_mut!(fh_u).cast(),
            addr_of_mut!(fks_u).cast(),
        ];
        let mut unf_nm_p = [
            addr_of_mut!(ru_p).cast(),
            addr_of_mut!(hn_fp).cast(),
            addr_of_mut!(xnu_p).cast(),
            addr_of_mut!(ft_u).cast(),
            addr_of_mut!(fh_u).cast(),
            addr_of_mut!(fs_u).cast(),
            addr_of_mut!(fws_u).cast(),
            addr_of_mut!(f_add1).cast(),
            addr_of_mut!(f_eps).cast(),
        ];
        let mut fus_p = [
            addr_of_mut!(pp).cast(),
            addr_of_mut!(rf_p).cast(),
            addr_of_mut!(inj_p).cast(),
            addr_of_mut!(hn_fp).cast(),
            addr_of_mut!(xnf_p).cast(),
            addr_of_mut!(ft_u).cast(),
            addr_of_mut!(fh_u).cast(),
            addr_of_mut!(fs_u).cast(),
            addr_of_mut!(fks_u).cast(),
            addr_of_mut!(fws_u).cast(),
            addr_of_mut!(f_add1).cast(),
            addr_of_mut!(f_eps).cast(),
        ];
        // SAFETY: Partials, streams, and hc_norm buffers match [ft, fs, fh] and [fks, ft, fh] bounds.
        unsafe {
            kernels
                .linear_splitk_reduce_gr_scatter
                .launch((fh_u.div_ceil(64), ft_u, 1), (64, 1, 1), 0, &stream, false, &mut unf_sk_p)
                .map_err(|e| e.to_string())?;
            kernels
                .gr_norm_grouped
                .launch((ft_u * fs_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut unf_nm_p)
                .map_err(|e| e.to_string())?;
            kernels
                .linear_splitk_reduce_gr_scatter_norm
                .launch((ft_u * fs_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut fus_p)
                .map_err(|e| e.to_string())?;
        }

        let mut r_unf_h = vec![0u16; ft * fsh];
        let mut r_fus_h = vec![0u16; ft * fsh];
        let mut xn_unf_h = vec![0u16; ft * fsh];
        let mut xn_fus_h = vec![0u16; ft * fsh];
        r_unf_dev.dtoh_async(&mut r_unf_h, &stream).map_err(|e| e.to_string())?;
        r_fus_dev.dtoh_async(&mut r_fus_h, &stream).map_err(|e| e.to_string())?;
        xn_unf_dev.dtoh_async(&mut xn_unf_h, &stream).map_err(|e| e.to_string())?;
        xn_fus_dev.dtoh_async(&mut xn_fus_h, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        for t in 0..ft {
            let mut sum_d = vec![0.0f64; fh];
            for k in 0..fks {
                for d in 0..fh {
                    sum_d[d] += part_host[(k * ft + t) * fh + d] as f64;
                }
            }
            for s in 0..fs {
                let g = inj_host[t * fs + s] as f64;
                let mut r_ref = vec![0.0f64; fh];
                let mut sq = 0.0f64;
                for d in 0..fh {
                    let idx = (t * fs + s) * fh + d;
                    let r_old = bf16_bits_to_f32(r_init[idx]) as f64;
                    let rn = g * sum_d[d] + r_old;
                    r_ref[d] = rn;
                    sq += rn * rn;
                    let rf = bf16_bits_to_f32(r_fus_h[idx]) as f64;
                    let ru = bf16_bits_to_f32(r_unf_h[idx]) as f64;
                    if (rf - rn).abs() > 2e-2 || (rf - ru).abs() > 1e-2 {
                        return Err(format!(
                            "linear_splitk_reduce_gr_scatter_norm R err ({t},{s},{d}): fused={rf} unfused={ru} ref={rn}"
                        ));
                    }
                }
                let rms_inv = 1.0 / (sq / (fh as f64) + f_eps as f64).sqrt();
                for d in 0..fh {
                    let idx = (t * fs + s) * fh + d;
                    let xn_ref = r_ref[d] * rms_inv * ((hcn_host[s * fh + d] as f64) + f_add1 as f64);
                    let xf = bf16_bits_to_f32(xn_fus_h[idx]) as f64;
                    let xu = bf16_bits_to_f32(xn_unf_h[idx]) as f64;
                    if (xf - xn_ref).abs() > 3e-2 || (xf - xu).abs() > 2e-2 {
                        return Err(format!(
                            "linear_splitk_reduce_gr_scatter_norm xn err ({t},{s},{d}): fused={xf} unfused={xu} ref={xn_ref}"
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

fn cell_gdn_chronostate() -> Result<(), String> {
    let (ctx, stream, _target, kernels) = init_ptx_context()?;
    let qk_heads = 2usize;
    let v_heads = 4usize;
    let head_dim = 128usize;
    let d_tot = (2 * qk_heads + v_heads) * head_dim;
    let t_count = 4usize;
    let acc_steps = 2usize;

    let qkv_init = make_bf16_vec(t_count * d_tot, 401, 0.2);
    let conv_w = make_bf16_vec(d_tot * 4, 402, 0.2);
    let conv_st_init = make_bf16_vec(3 * d_tot, 403, 0.15);
    let a_in = make_bf16_vec(t_count * v_heads, 404, 0.25);
    let b_in = make_bf16_vec(t_count * v_heads, 405, 0.25);
    let dt_bias = make_f32_vec(v_heads, 406, 0.2);
    let a_log = make_f32_vec(v_heads, 407, 0.2);
    let norm_w = make_f32_vec(head_dim, 408, 0.2);
    let z_gate = make_bf16_vec(t_count * v_heads * head_dim, 409, 0.25);

    let qkv_fp32_dev = upload_slice(&ctx, &stream, &qkv_init).map_err(|e| e.to_string())?;
    let cw_dev = upload_slice(&ctx, &stream, &conv_w).map_err(|e| e.to_string())?;
    let cs_fp32_dev = upload_slice(&ctx, &stream, &conv_st_init).map_err(|e| e.to_string())?;
    let tr_conv_dev = alloc_dev_bytes(&ctx, &stream, t_count * d_tot * 2)?;

    let a_dev = upload_slice(&ctx, &stream, &a_in).map_err(|e| e.to_string())?;
    let b_dev = upload_slice(&ctx, &stream, &b_in).map_err(|e| e.to_string())?;
    let dtb_dev = upload_slice(&ctx, &stream, &dt_bias).map_err(|e| e.to_string())?;
    let alog_dev = upload_slice(&ctx, &stream, &a_log).map_err(|e| e.to_string())?;
    let go_dev = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * 4)?;
    let bo_dev = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * 4)?;

    let state_fp32_dev = alloc_dev_bytes(&ctx, &stream, v_heads * head_dim * head_dim * 4)?;
    let scale_fp32_dev = alloc_dev_bytes(&ctx, &stream, v_heads * 8 * head_dim * 4)?;
    let out_fp32_dev = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * head_dim * 2)?;
    let tr_d_dev = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * 4)?;
    let tr_k_dev = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * head_dim * 4)?;
    let tr_del_dev = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * head_dim * 4)?;

    let mut qkv_p = qkv_fp32_dev.dev_ptr();
    let mut cw_p = cw_dev.dev_ptr();
    let mut cs_p = cs_fp32_dev.dev_ptr();
    let mut trc_p = tr_conv_dev.dev_ptr();
    let mut t_u = t_count as u32;
    let mut dtot_u = d_tot as u32;
    let mut wip_zero = 0u32;
    let mut conv_p = [
        addr_of_mut!(qkv_p).cast(),
        addr_of_mut!(cw_p).cast(),
        addr_of_mut!(cs_p).cast(),
        addr_of_mut!(qkv_p).cast(),
        addr_of_mut!(trc_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(dtot_u).cast(),
        addr_of_mut!(wip_zero).cast(),
    ];
    // SAFETY: Buffers cover [t_count, d_tot] and [3, d_tot] cleanly.
    unsafe {
        kernels
            .gdn_conv4_silu
            .launch((dtot_u.div_ceil(256), 1, 1), (256, 1, 1), 0, &stream, false, &mut conv_p)
            .map_err(|e| e.to_string())?;
    }

    let mut ap = a_dev.dev_ptr();
    let mut bp = b_dev.dev_ptr();
    let mut dtbp = dtb_dev.dev_ptr();
    let mut alp = alog_dev.dev_ptr();
    let mut gop = go_dev.dev_ptr();
    let mut bop = bo_dev.dev_ptr();
    let mut vh_u = v_heads as u32;
    let mut qkh_u = qk_heads as u32;
    let mut gate_p = [
        addr_of_mut!(ap).cast(),
        addr_of_mut!(bp).cast(),
        addr_of_mut!(dtbp).cast(),
        addr_of_mut!(alp).cast(),
        addr_of_mut!(gop).cast(),
        addr_of_mut!(bop).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(vh_u).cast(),
    ];
    // SAFETY: gdn_gating computes scalar decay and beta in [t_count, v_heads].
    unsafe {
        kernels
            .gdn_gating
            .launch(((t_u * vh_u).div_ceil(256), 1, 1), (256, 1, 1), 0, &stream, false, &mut gate_p)
            .map_err(|e| e.to_string())?;
    }

    let mut st32_p = state_fp32_dev.dev_ptr();
    let mut sc32_p = scale_fp32_dev.dev_ptr();
    let mut out32_p = out_fp32_dev.dev_ptr();
    let mut trd_p = tr_d_dev.dev_ptr();
    let mut trk_p = tr_k_dev.dev_ptr();
    let mut trdel_p = tr_del_dev.dev_ptr();
    let mut no_fork = u32::MAX;
    let mut no_rest = u32::MAX;
    let mut rec32_p = [
        addr_of_mut!(qkv_p).cast(),
        addr_of_mut!(gop).cast(),
        addr_of_mut!(bop).cast(),
        addr_of_mut!(st32_p).cast(),
        addr_of_mut!(sc32_p).cast(),
        addr_of_mut!(out32_p).cast(),
        addr_of_mut!(trd_p).cast(),
        addr_of_mut!(trk_p).cast(),
        addr_of_mut!(trdel_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(qkh_u).cast(),
        addr_of_mut!(vh_u).cast(),
        addr_of_mut!(wip_zero).cast(),
        addr_of_mut!(no_fork).cast(),
        addr_of_mut!(no_rest).cast(),
    ];
    // SAFETY: ChronoState FP32 trace mode preserves state until commit.
    unsafe {
        kernels
            .gdn_recurrent_fp32
            .launch((vh_u, 16, 1), (32, 1, 1), 0, &stream, false, &mut rec32_p)
            .map_err(|e| e.to_string())?;
    }

    // Also run ChronoState16 and gdn_out_norm_sigmoid on FP32 output.
    let state_fp16_dev = alloc_dev_bytes(&ctx, &stream, v_heads * head_dim * head_dim * 2)?;
    let scale_fp16_dev = alloc_dev_bytes(&ctx, &stream, v_heads * 8 * head_dim * 4)?;
    let out_fp16_dev = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * head_dim * 2)?;
    let tr_d16 = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * 4)?;
    let tr_k16 = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * head_dim * 4)?;
    let tr_del16 = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * head_dim * 4)?;
    let mut st16_p = state_fp16_dev.dev_ptr();
    let mut sc16_p = scale_fp16_dev.dev_ptr();
    let mut out16_p = out_fp16_dev.dev_ptr();
    let mut trd16_p = tr_d16.dev_ptr();
    let mut trk16_p = tr_k16.dev_ptr();
    let mut trdel16_p = tr_del16.dev_ptr();
    let mut rec16_p = [
        addr_of_mut!(qkv_p).cast(),
        addr_of_mut!(gop).cast(),
        addr_of_mut!(bop).cast(),
        addr_of_mut!(st16_p).cast(),
        addr_of_mut!(sc16_p).cast(),
        addr_of_mut!(out16_p).cast(),
        addr_of_mut!(trd16_p).cast(),
        addr_of_mut!(trk16_p).cast(),
        addr_of_mut!(trdel16_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(qkh_u).cast(),
        addr_of_mut!(vh_u).cast(),
        addr_of_mut!(wip_zero).cast(),
        addr_of_mut!(no_fork).cast(),
        addr_of_mut!(no_rest).cast(),
    ];
    // SAFETY: ChronoState16 matches scaled FP16 buffer bounds cleanly.
    unsafe {
        kernels
            .gdn_recurrent_chronostate16
            .launch((vh_u, 16, 1), (32, 1, 1), 0, &stream, false, &mut rec16_p)
            .map_err(|e| e.to_string())?;
    }

    // G10: verify fused gating + recurrence matches unfused 0-ULP bit-for-bit on FP32 and ChronoState16.
    {
        let out_fp32_f_dev = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * head_dim * 2)?;
        let tr_d32_f = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * 4)?;
        let tr_k32_f = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * head_dim * 4)?;
        let tr_del32_f = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * head_dim * 4)?;
        let out_fp16_f_dev = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * head_dim * 2)?;
        let tr_d16_f = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * 4)?;
        let tr_k16_f = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * head_dim * 4)?;
        let tr_del16_f = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * head_dim * 4)?;

        let mut o32fp = out_fp32_f_dev.dev_ptr();
        let mut trd32fp = tr_d32_f.dev_ptr();
        let mut trk32fp = tr_k32_f.dev_ptr();
        let mut trdel32fp = tr_del32_f.dev_ptr();
        let mut rec32_fp = [
            addr_of_mut!(qkv_p).cast(),
            addr_of_mut!(ap).cast(),
            addr_of_mut!(bp).cast(),
            addr_of_mut!(dtbp).cast(),
            addr_of_mut!(alp).cast(),
            addr_of_mut!(st32_p).cast(),
            addr_of_mut!(sc32_p).cast(),
            addr_of_mut!(o32fp).cast(),
            addr_of_mut!(trd32fp).cast(),
            addr_of_mut!(trk32fp).cast(),
            addr_of_mut!(trdel32fp).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(qkh_u).cast(),
            addr_of_mut!(vh_u).cast(),
            addr_of_mut!(wip_zero).cast(),
            addr_of_mut!(no_fork).cast(),
            addr_of_mut!(no_rest).cast(),
        ];

        let mut o16fp = out_fp16_f_dev.dev_ptr();
        let mut trd16fp = tr_d16_f.dev_ptr();
        let mut trk16fp = tr_k16_f.dev_ptr();
        let mut trdel16fp = tr_del16_f.dev_ptr();
        let mut rec16_fp = [
            addr_of_mut!(qkv_p).cast(),
            addr_of_mut!(ap).cast(),
            addr_of_mut!(bp).cast(),
            addr_of_mut!(dtbp).cast(),
            addr_of_mut!(alp).cast(),
            addr_of_mut!(st16_p).cast(),
            addr_of_mut!(sc16_p).cast(),
            addr_of_mut!(o16fp).cast(),
            addr_of_mut!(trd16fp).cast(),
            addr_of_mut!(trk16fp).cast(),
            addr_of_mut!(trdel16fp).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(qkh_u).cast(),
            addr_of_mut!(vh_u).cast(),
            addr_of_mut!(wip_zero).cast(),
            addr_of_mut!(no_fork).cast(),
            addr_of_mut!(no_rest).cast(),
        ];
        // SAFETY: Fused gating recurrence buffers match unfused shapes cleanly before commit mutates state.
        unsafe {
            kernels
                .gdn_recurrent_fp32_fused
                .launch((vh_u, 16, 1), (32, 1, 1), 0, &stream, false, &mut rec32_fp)
                .map_err(|e| e.to_string())?;
            kernels
                .gdn_recurrent_chronostate16_fused
                .launch((vh_u, 16, 1), (32, 1, 1), 0, &stream, false, &mut rec16_fp)
                .map_err(|e| e.to_string())?;
        }

        let mut ref_o32 = vec![0u16; t_count * v_heads * head_dim];
        let mut got_o32 = vec![0u16; t_count * v_heads * head_dim];
        let mut ref_o16 = vec![0u16; t_count * v_heads * head_dim];
        let mut got_o16 = vec![0u16; t_count * v_heads * head_dim];
        let mut ref_trd = vec![0.0f32; t_count * v_heads];
        let mut got_trd = vec![0.0f32; t_count * v_heads];
        let mut ref_trk = vec![0.0f32; t_count * v_heads * head_dim];
        let mut got_trk = vec![0.0f32; t_count * v_heads * head_dim];
        let mut ref_trdel = vec![0.0f32; t_count * v_heads * head_dim];
        let mut got_trdel = vec![0.0f32; t_count * v_heads * head_dim];
        let mut ref_trd16 = vec![0.0f32; t_count * v_heads];
        let mut got_trd16 = vec![0.0f32; t_count * v_heads];
        let mut ref_trdel16 = vec![0.0f32; t_count * v_heads * head_dim];
        let mut got_trdel16 = vec![0.0f32; t_count * v_heads * head_dim];

        out_fp32_dev.dtoh_async(&mut ref_o32, &stream).map_err(|e| e.to_string())?;
        out_fp32_f_dev.dtoh_async(&mut got_o32, &stream).map_err(|e| e.to_string())?;
        out_fp16_dev.dtoh_async(&mut ref_o16, &stream).map_err(|e| e.to_string())?;
        out_fp16_f_dev.dtoh_async(&mut got_o16, &stream).map_err(|e| e.to_string())?;
        tr_d_dev.dtoh_async(&mut ref_trd, &stream).map_err(|e| e.to_string())?;
        tr_d32_f.dtoh_async(&mut got_trd, &stream).map_err(|e| e.to_string())?;
        tr_k_dev.dtoh_async(&mut ref_trk, &stream).map_err(|e| e.to_string())?;
        tr_k32_f.dtoh_async(&mut got_trk, &stream).map_err(|e| e.to_string())?;
        tr_del_dev.dtoh_async(&mut ref_trdel, &stream).map_err(|e| e.to_string())?;
        tr_del32_f.dtoh_async(&mut got_trdel, &stream).map_err(|e| e.to_string())?;
        tr_d16.dtoh_async(&mut ref_trd16, &stream).map_err(|e| e.to_string())?;
        tr_d16_f.dtoh_async(&mut got_trd16, &stream).map_err(|e| e.to_string())?;
        tr_del16.dtoh_async(&mut ref_trdel16, &stream).map_err(|e| e.to_string())?;
        tr_del16_f.dtoh_async(&mut got_trdel16, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        if got_o32 != ref_o32 {
            return Err("gdn_recurrent_fp32_fused output bit mismatch vs unfused".into());
        }
        if got_o16 != ref_o16 {
            return Err("gdn_recurrent_chronostate16_fused output bit mismatch vs unfused".into());
        }
        if got_trd.iter().zip(&ref_trd).any(|(a, b)| a.to_bits() != b.to_bits())
            || got_trd16.iter().zip(&ref_trd16).any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err("gdn_recurrent_*_fused trace_decay bit mismatch vs unfused".into());
        }
        if got_trk.iter().zip(&ref_trk).any(|(a, b)| a.to_bits() != b.to_bits()) {
            return Err("gdn_recurrent_fp32_fused trace_k bit mismatch vs unfused".into());
        }
        if got_trdel.iter().zip(&ref_trdel).any(|(a, b)| a.to_bits() != b.to_bits())
            || got_trdel16.iter().zip(&ref_trdel16).any(|(a, b)| a.to_bits() != b.to_bits())
        {
            return Err("gdn_recurrent_*_fused trace_delta bit mismatch vs unfused".into());
        }
    }

    // Commit only `acc_steps` on FP32 and compare against a clean in-place T=acc_steps run!
    let scb_acc_dev = upload_slice(&ctx, &stream, &[acc_steps as u32]).map_err(|e| e.to_string())?;
    let tbl = [
        st32_p, sc32_p, trd_p, trk_p, trdel_p, cs_p, trc_p,
    ];
    let tbl_dev = upload_slice(&ctx, &stream, &tbl).map_err(|e| e.to_string())?;
    let mut tbl_p = tbl_dev.dev_ptr();
    let mut acc_p = scb_acc_dev.dev_ptr();
    let mut nl_one = 1u32;
    let mut fp16_zero = 0u32;
    let mut com_p = [
        addr_of_mut!(tbl_p).cast(),
        addr_of_mut!(acc_p).cast(),
        addr_of_mut!(nl_one).cast(),
        addr_of_mut!(vh_u).cast(),
        addr_of_mut!(dtot_u).cast(),
        addr_of_mut!(fp16_zero).cast(),
    ];
    // SAFETY: layer_table holds 7 valid device pointers for layer 0.
    unsafe {
        kernels
            .gdn_commit_all_layers
            .launch((vh_u, 1, 1), (128, 1, 1), 0, &stream, false, &mut com_p)
            .map_err(|e| e.to_string())?;
    }

    // Also commit `acc_steps` on ChronoState-S16 (`state_is_fp16 = 1`) and verify S16 round-trip.
    let cs_s16_dev = upload_slice(&ctx, &stream, &conv_st_init).map_err(|e| e.to_string())?;
    let cs16_p = cs_s16_dev.dev_ptr();
    let tbl16 = [
        st16_p, sc16_p, trd16_p, trk16_p, trdel16_p, cs16_p, trc_p,
    ];
    let tbl16_dev = upload_slice(&ctx, &stream, &tbl16).map_err(|e| e.to_string())?;
    let mut tbl16_p = tbl16_dev.dev_ptr();
    let mut fp16_one = 1u32;
    let mut com16_p = [
        addr_of_mut!(tbl16_p).cast(),
        addr_of_mut!(acc_p).cast(),
        addr_of_mut!(nl_one).cast(),
        addr_of_mut!(vh_u).cast(),
        addr_of_mut!(dtot_u).cast(),
        addr_of_mut!(fp16_one).cast(),
    ];
    // SAFETY: tbl16 holds 7 valid device pointers matching layer 0 S16 buffers.
    unsafe {
        kernels
            .gdn_commit_all_layers
            .launch((vh_u, 1, 1), (128, 1, 1), 0, &stream, false, &mut com16_p)
            .map_err(|e| e.to_string())?;
    }

    // Test out_norm_sigmoid on FP32 recurrence outputs.
    let z_dev = upload_slice(&ctx, &stream, &z_gate).map_err(|e| e.to_string())?;
    let nw_dev = upload_slice(&ctx, &stream, &norm_w).map_err(|e| e.to_string())?;
    let norm_out_dev = alloc_dev_bytes(&ctx, &stream, t_count * v_heads * head_dim * 2)?;
    let mut zp = z_dev.dev_ptr();
    let mut nwp = nw_dev.dev_ptr();
    let mut nop = norm_out_dev.dev_ptr();
    let mut eps_f = 1e-6f32;
    let mut on_p = [
        addr_of_mut!(out32_p).cast(),
        addr_of_mut!(zp).cast(),
        addr_of_mut!(nwp).cast(),
        addr_of_mut!(nop).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(vh_u).cast(),
        addr_of_mut!(eps_f).cast(),
    ];
    // SAFETY: out_norm_sigmoid reads out32_p and z_gate matching [t_count, v_heads, 128].
    unsafe {
        kernels
            .gdn_out_norm_sigmoid
            .launch((t_u * vh_u, 1, 1), (128, 1, 1), 0, &stream, false, &mut on_p)
            .map_err(|e| e.to_string())?;
    }

    let mut out32_h = vec![0u16; t_count * v_heads * head_dim];
    let mut out16_h = vec![0u16; t_count * v_heads * head_dim];
    let mut st32_h = vec![0.0f32; v_heads * head_dim * head_dim];
    let mut st16_h = vec![0i16; v_heads * head_dim * head_dim];
    let mut sc16_h = vec![0.0f32; v_heads * 8 * head_dim];
    let mut norm_out_h = vec![0u16; t_count * v_heads * head_dim];
    out_fp32_dev.dtoh_async(&mut out32_h, &stream).map_err(|e| e.to_string())?;
    out_fp16_dev.dtoh_async(&mut out16_h, &stream).map_err(|e| e.to_string())?;
    state_fp32_dev.dtoh_async(&mut st32_h, &stream).map_err(|e| e.to_string())?;
    state_fp16_dev.dtoh_async(&mut st16_h, &stream).map_err(|e| e.to_string())?;
    scale_fp16_dev.dtoh_async(&mut sc16_h, &stream).map_err(|e| e.to_string())?;
    norm_out_dev.dtoh_async(&mut norm_out_h, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;

    for i in 0..out32_h.len() {
        let a = bf16_bits_to_f32(out32_h[i]);
        let b = bf16_bits_to_f32(out16_h[i]);
        if (a - b).abs() > 2e-2 {
            return Err(format!("ChronoState-S16 vs FP32 err at {i}: {a} vs {b}"));
        }
    }

    // CPU f64 reference for conv4_silu + gating + recurrent + acc_steps commit state.
    let mut qkv_cpu = vec![0.0f64; t_count * d_tot];
    for d in 0..d_tot {
        let mut h = [
            bf16_bits_to_f32(conv_st_init[d]) as f64,
            bf16_bits_to_f32(conv_st_init[d_tot + d]) as f64,
            bf16_bits_to_f32(conv_st_init[2 * d_tot + d]) as f64,
        ];
        for t in 0..t_count {
            let cur = bf16_bits_to_f32(qkv_init[t * d_tot + d]) as f64;
            let sum = h[0] * (bf16_bits_to_f32(conv_w[d * 4]) as f64)
                + h[1] * (bf16_bits_to_f32(conv_w[d * 4 + 1]) as f64)
                + h[2] * (bf16_bits_to_f32(conv_w[d * 4 + 2]) as f64)
                + cur * (bf16_bits_to_f32(conv_w[d * 4 + 3]) as f64);
            qkv_cpu[t * d_tot + d] = sum / (1.0 + (-sum).exp());
            h = [h[1], h[2], cur];
        }
    }
    let ratio = v_heads / qk_heads;
    let q_off = 0usize;
    let k_off = qk_heads * head_dim;
    let v_off = 2 * qk_heads * head_dim;
    let q_scale = 1.0 / (head_dim as f64).sqrt();
    let mut state_cpu = vec![0.0f64; v_heads * head_dim * head_dim];
    for t in 0..t_count {
        for vh in 0..v_heads {
            let qkh = vh / ratio;
            let a_v = bf16_bits_to_f32(a_in[t * v_heads + vh]) as f64 + dt_bias[vh] as f64;
            let sp = (1.0 + a_v.exp()).ln();
            let decay = (-(a_log[vh] as f64).exp() * sp).exp();
            let b_v = bf16_bits_to_f32(b_in[t * v_heads + vh]) as f64;
            let beta = 1.0 / (1.0 + (-b_v).exp());

            let mut qn_sq = 0.0f64;
            let mut kn_sq = 0.0f64;
            for d in 0..head_dim {
                let q = qkv_cpu[t * d_tot + q_off + qkh * head_dim + d];
                let k = qkv_cpu[t * d_tot + k_off + qkh * head_dim + d];
                qn_sq += q * q;
                kn_sq += k * k;
            }
            let iq = 1.0 / (qn_sq + 1e-6).sqrt() * q_scale;
            let ik = 1.0 / (kn_sq + 1e-6).sqrt();
            let sb = vh * head_dim * head_dim;
            let mut y = [0.0f64; 128];
            for dv in 0..head_dim {
                let mut sk = 0.0f64;
                for dk in 0..head_dim {
                    let s_dec = state_cpu[sb + dk * head_dim + dv] * decay;
                    state_cpu[sb + dk * head_dim + dv] = s_dec;
                    sk += s_dec * (qkv_cpu[t * d_tot + k_off + qkh * head_dim + dk] * ik);
                }
                let v = qkv_cpu[t * d_tot + v_off + vh * head_dim + dv];
                let delta = (v - sk) * beta;
                let mut o = 0.0f64;
                for dk in 0..head_dim {
                    let k = qkv_cpu[t * d_tot + k_off + qkh * head_dim + dk] * ik;
                    let q = qkv_cpu[t * d_tot + q_off + qkh * head_dim + dk] * iq;
                    let s_new = state_cpu[sb + dk * head_dim + dv] + k * delta;
                    state_cpu[sb + dk * head_dim + dv] = s_new;
                    o += s_new * q;
                }
                y[dv] = o;
                let got = bf16_bits_to_f32(out32_h[(t * v_heads + vh) * head_dim + dv]) as f64;
                if (got - o).abs() > 2e-2 {
                    return Err(format!("gdn_recurrent err ({t},{vh},{dv}): {got} vs {o}"));
                }
            }
            if t + 1 == acc_steps {
                for idx in 0..(head_dim * head_dim) {
                    let diff = (st32_h[sb + idx] as f64 - state_cpu[sb + idx]).abs();
                    if diff > 2e-2 {
                        return Err(format!("gdn rollback state err vh={vh} idx={idx}: {diff}"));
                    }
                    let dk = idx / head_dim;
                    let dv = idx % head_dim;
                    let g = dk / 16;
                    let s16_val = (st16_h[sb + idx] as f64) * (sc16_h[(vh * 8 + g) * head_dim + dv] as f64);
                    let diff_gpu = (s16_val - st32_h[sb + idx] as f64).abs();
                    if diff_gpu > 2e-4 {
                        return Err(format!("ChronoState-S16 vs FP32 commit err vh={vh} idx={idx}: {s16_val} vs {}", st32_h[sb + idx]));
                    }
                    let diff16 = (s16_val - state_cpu[sb + idx]).abs();
                    if diff16 > 2e-2 {
                        return Err(format!("ChronoState-S16 commit err vh={vh} idx={idx}: {s16_val} vs {}", state_cpu[sb + idx]));
                    }
                }
            }
            let y_sq: f64 = y.iter().map(|v| v * v).sum();
            let inv_y = 1.0 / ((y_sq / head_dim as f64) + eps_f as f64).sqrt();
            for dv in 0..head_dim {
                let zv = bf16_bits_to_f32(z_gate[(t * v_heads + vh) * head_dim + dv]) as f64;
                let silu_z = zv / (1.0 + (-zv).exp());
                let ref_norm = y[dv] * inv_y * (norm_w[dv] as f64) * silu_z;
                let got_norm = bf16_bits_to_f32(norm_out_h[(t * v_heads + vh) * head_dim + dv]) as f64;
                if (got_norm - ref_norm).abs() > 2e-2 {
                    return Err(format!("gdn_out_norm err ({t},{vh},{dv}): {got_norm} vs {ref_norm}"));
                }
            }
        }
    }
    Ok(())
}

fn cell_qsa_sparse() -> Result<(), String> {
    let (ctx, stream, _target, kernels) = init_ptx_context()?;
    let n_q = 4usize;
    let n_kv = 2usize;
    let n_idx = 2usize;
    let h_dim = 256usize;
    let idx_dim = 128usize;
    let rot_dim = 64usize;
    let max_seq = 64usize;
    let max_blocks = max_seq / 4;
    let init_pos = 12usize;
    let t_count = 2usize;
    let num_splits = 4usize;
    let eps = 1e-6f32;
    let rope_theta = 10000.0f64;

    let inv_freq: Vec<f32> = (0..(rot_dim / 2))
        .map(|i| (1.0 / rope_theta.powf((2 * i) as f64 / rot_dim as f64)) as f32)
        .collect();
    let q_gate = make_bf16_vec(t_count * n_q * 512, 501, 0.25);
    let k_in = make_bf16_vec(t_count * n_kv * h_dim, 502, 0.25);
    let v_in = make_bf16_vec(t_count * n_kv * h_dim, 503, 0.25);
    let iqk_in = make_bf16_vec(t_count * (n_idx + 1) * idx_dim, 504, 0.25);
    let q_norm = make_f32_vec(h_dim, 505, 0.5);
    let k_norm = make_f32_vec(h_dim, 506, 0.5);
    let iq_norm = make_f32_vec(idx_dim, 507, 0.5);
    let k_ln_p1 = make_f32_vec(idx_dim, 508, 0.2);

    // Pre-populate KV cache for positions 0..init_pos in BF16 mode.
    let kv_init_k = make_bf16_vec(init_pos * n_kv * h_dim, 509, 0.2);
    let kv_init_v = make_bf16_vec(init_pos * n_kv * h_dim, 510, 0.2);
    let ik_init = make_bf16_vec(init_pos * idx_dim, 511, 0.2);
    let mut kv_k_full = vec![0u16; max_seq * n_kv * h_dim];
    let mut kv_v_full = vec![0u16; max_seq * n_kv * h_dim];
    kv_k_full[..kv_init_k.len()].copy_from_slice(&kv_init_k);
    kv_v_full[..kv_init_v.len()].copy_from_slice(&kv_init_v);
    let mut ik_full = vec![0u16; max_seq * idx_dim];
    ik_full[..ik_init.len()].copy_from_slice(&ik_init);

    let qg_dev = upload_slice(&ctx, &stream, &q_gate).map_err(|e| e.to_string())?;
    let ki_dev = upload_slice(&ctx, &stream, &k_in).map_err(|e| e.to_string())?;
    let vi_dev = upload_slice(&ctx, &stream, &v_in).map_err(|e| e.to_string())?;
    let iqk_dev = upload_slice(&ctx, &stream, &iqk_in).map_err(|e| e.to_string())?;
    let qn_dev = upload_slice(&ctx, &stream, &q_norm).map_err(|e| e.to_string())?;
    let kn_dev = upload_slice(&ctx, &stream, &k_norm).map_err(|e| e.to_string())?;
    let iqn_dev = upload_slice(&ctx, &stream, &iq_norm).map_err(|e| e.to_string())?;
    let kln_dev = upload_slice(&ctx, &stream, &k_ln_p1).map_err(|e| e.to_string())?;
    let rope_dev = upload_slice(&ctx, &stream, &inv_freq).map_err(|e| e.to_string())?;

    let qrot_dev = alloc_dev_bytes(&ctx, &stream, t_count * n_q * h_dim * 2)?;
    let gate_dev = alloc_dev_bytes(&ctx, &stream, t_count * n_q * h_dim * 2)?;
    let iqrot_dev = alloc_dev_bytes(&ctx, &stream, t_count * n_idx * idx_dim * 2)?;
    let kvk_dev = upload_slice(&ctx, &stream, &kv_k_full).map_err(|e| e.to_string())?;
    let kvv_dev = upload_slice(&ctx, &stream, &kv_v_full).map_err(|e| e.to_string())?;
    let kvsk_dev = alloc_dev_bytes(&ctx, &stream, max_seq * n_kv * 4)?;
    let kvsv_dev = alloc_dev_bytes(&ctx, &stream, max_seq * n_kv * 4)?;
    let rawik_dev = upload_slice(&ctx, &stream, &ik_full).map_err(|e| e.to_string())?;
    let pooled_dev = alloc_dev_bytes(&ctx, &stream, max_blocks * idx_dim * 2)?;
    let scores_dev = alloc_dev_bytes(&ctx, &stream, t_count * max_blocks * 4)?;
    let sel_dev = alloc_dev_bytes(&ctx, &stream, t_count * 512 * 4)?;
    let cnt_dev = alloc_dev_bytes(&ctx, &stream, t_count * 4)?;
    let sk_o_dev = alloc_dev_bytes(&ctx, &stream, t_count * n_q * num_splits * h_dim * 4)?;
    let sk_m_dev = alloc_dev_bytes(&ctx, &stream, t_count * n_q * num_splits * 4)?;
    let sk_l_dev = alloc_dev_bytes(&ctx, &stream, t_count * n_q * num_splits * 4)?;
    let out_y_dev = alloc_dev_bytes(&ctx, &stream, t_count * n_q * h_dim * 2)?;

    let mut qgp = qg_dev.dev_ptr();
    let mut kip = ki_dev.dev_ptr();
    let mut vip = vi_dev.dev_ptr();
    let mut iqkp = iqk_dev.dev_ptr();
    let mut qnp = qn_dev.dev_ptr();
    let mut knp = kn_dev.dev_ptr();
    let mut iqnp = iqn_dev.dev_ptr();
    let mut rpp = rope_dev.dev_ptr();
    let mut qrp = qrot_dev.dev_ptr();
    let mut gp = gate_dev.dev_ptr();
    let mut kvkp = kvk_dev.dev_ptr();
    let mut kvvp = kvv_dev.dev_ptr();
    let mut kvskp = kvsk_dev.dev_ptr();
    let mut kvsvp = kvsv_dev.dev_ptr();
    let mut iqrp = iqrot_dev.dev_ptr();
    let mut rikp = rawik_dev.dev_ptr();
    let mut null_scb = 0u64;
    let mut t_u = t_count as u32;
    let mut spos_u = init_pos as u32;
    let mut nq_u = n_q as u32;
    let mut nkv_u = n_kv as u32;
    let mut nidx_u = n_idx as u32;
    let mut rot_u = rot_dim as u32;
    let mut kv_i8_u = 0u32;
    let mut eps_b = eps.to_bits();
    let mut qk_p = [
        addr_of_mut!(qgp).cast(),
        addr_of_mut!(kip).cast(),
        addr_of_mut!(vip).cast(),
        addr_of_mut!(iqkp).cast(),
        addr_of_mut!(qnp).cast(),
        addr_of_mut!(knp).cast(),
        addr_of_mut!(iqnp).cast(),
        addr_of_mut!(rpp).cast(),
        addr_of_mut!(qrp).cast(),
        addr_of_mut!(gp).cast(),
        addr_of_mut!(kvkp).cast(),
        addr_of_mut!(kvvp).cast(),
        addr_of_mut!(kvskp).cast(),
        addr_of_mut!(kvsvp).cast(),
        addr_of_mut!(iqrp).cast(),
        addr_of_mut!(rikp).cast(),
        addr_of_mut!(null_scb).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(spos_u).cast(),
        addr_of_mut!(nq_u).cast(),
        addr_of_mut!(nkv_u).cast(),
        addr_of_mut!(nidx_u).cast(),
        addr_of_mut!(rot_u).cast(),
        addr_of_mut!(kv_i8_u).cast(),
        addr_of_mut!(eps_b).cast(),
    ];
    let qk_gx = nq_u + 2 * nkv_u + nidx_u + 1;
    // SAFETY: All QSA buffers match [max_seq, n_kv, 256] and [t_count, n_q, 256].
    unsafe {
        kernels
            .qsa_qk_norm_rope_kv_append
            .launch((qk_gx, t_u, 1), (256, 1, 1), 0, &stream, false, &mut qk_p)
            .map_err(|e| e.to_string())?;
    }

    let mut klnp = kln_dev.dev_ptr();
    let mut poolp = pooled_dev.dev_ptr();
    let mut scrp = scores_dev.dev_ptr();
    let mut maxb_u = max_blocks as u32;
    let mut idx_p = [
        addr_of_mut!(rikp).cast(),
        addr_of_mut!(klnp).cast(),
        addr_of_mut!(rpp).cast(),
        addr_of_mut!(poolp).cast(),
        addr_of_mut!(iqrp).cast(),
        addr_of_mut!(scrp).cast(),
        addr_of_mut!(null_scb).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(spos_u).cast(),
        addr_of_mut!(nidx_u).cast(),
        addr_of_mut!(rot_u).cast(),
        addr_of_mut!(maxb_u).cast(),
        addr_of_mut!(eps_b).cast(),
    ];
    // SAFETY: qsa_indexer_update_and_score computes block scores within max_blocks.
    unsafe {
        kernels
            .qsa_indexer_update_and_score
            .launch((maxb_u.div_ceil(4), t_u, 1), (128, 1, 1), 0, &stream, false, &mut idx_p)
            .map_err(|e| e.to_string())?;
    }

    let mut selp = sel_dev.dev_ptr();
    let mut cntp = cnt_dev.dev_ptr();
    let mut top_p = [
        addr_of_mut!(scrp).cast(),
        addr_of_mut!(selp).cast(),
        addr_of_mut!(cntp).cast(),
        addr_of_mut!(null_scb).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(spos_u).cast(),
        addr_of_mut!(maxb_u).cast(),
    ];
    // SAFETY: qsa_indexer_top512 outputs selected block indices and counts per token.
    unsafe {
        kernels
            .qsa_indexer_top512
            .launch((t_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut top_p)
            .map_err(|e| e.to_string())?;
    }

    let mut op = sk_o_dev.dev_ptr();
    let mut mp = sk_m_dev.dev_ptr();
    let mut lp = sk_l_dev.dev_ptr();
    let mut nsp_u = num_splits as u32;
    let mut attn_sc = 1.0f32 / (h_dim as f32).sqrt();
    let mut sk_p = [
        addr_of_mut!(qrp).cast(),
        addr_of_mut!(kvkp).cast(),
        addr_of_mut!(kvvp).cast(),
        addr_of_mut!(kvskp).cast(),
        addr_of_mut!(kvsvp).cast(),
        addr_of_mut!(selp).cast(),
        addr_of_mut!(cntp).cast(),
        addr_of_mut!(op).cast(),
        addr_of_mut!(mp).cast(),
        addr_of_mut!(lp).cast(),
        addr_of_mut!(null_scb).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(spos_u).cast(),
        addr_of_mut!(nq_u).cast(),
        addr_of_mut!(nkv_u).cast(),
        addr_of_mut!(nsp_u).cast(),
        addr_of_mut!(kv_i8_u).cast(),
        addr_of_mut!(attn_sc).cast(),
    ];
    // SAFETY: Split-K attention buffers match [t_u, n_q, num_splits, 256].
    unsafe {
        kernels
            .qsa_attention_splitk
            .launch((nsp_u, nq_u, t_u), (256, 1, 1), 0, &stream, false, &mut sk_p)
            .map_err(|e| e.to_string())?;
    }

    let mut outyp = out_y_dev.dev_ptr();
    let mut mg_p = [
        addr_of_mut!(op).cast(),
        addr_of_mut!(mp).cast(),
        addr_of_mut!(lp).cast(),
        addr_of_mut!(gp).cast(),
        addr_of_mut!(outyp).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(nq_u).cast(),
        addr_of_mut!(nsp_u).cast(),
    ];
    // SAFETY: qsa_attention_merge_sigmoid writes gated BF16 output cleanly.
    unsafe {
        kernels
            .qsa_attention_merge_sigmoid
            .launch((nq_u, t_u, 1), (256, 1, 1), 0, &stream, false, &mut mg_p)
            .map_err(|e| e.to_string())?;
    }

    let mut out_y_h = vec![0u16; t_count * n_q * h_dim];
    let mut kv_k_after = vec![0u16; max_seq * n_kv * h_dim];
    let mut kv_v_after = vec![0u16; max_seq * n_kv * h_dim];
    out_y_dev.dtoh_async(&mut out_y_h, &stream).map_err(|e| e.to_string())?;
    kvk_dev.dtoh_async(&mut kv_k_after, &stream).map_err(|e| e.to_string())?;
    kvv_dev.dtoh_async(&mut kv_v_after, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;

    // Compute CPU reference for norm + NeoX RoPE on Q/K and causal attention + sigmoid gate.
    let norm_and_rope = |vals: &[u16], nw: &[f32], dim: usize, pos: usize| -> Vec<f64> {
        let sq: f64 = vals
            .iter()
            .map(|&b| {
                let x = bf16_bits_to_f32(b) as f64;
                x * x
            })
            .sum();
        let inv = 1.0 / ((sq / dim as f64) + eps as f64).sqrt();
        let mut out: Vec<f64> = vals
            .iter()
            .zip(nw)
            .map(|(&b, &w)| (bf16_bits_to_f32(b) as f64) * inv * (w as f64))
            .collect();
        let half = rot_dim / 2;
        for i in 0..half {
            let ang = (pos as f64) * (inv_freq[i] as f64);
            let c = ang.cos();
            let s = ang.sin();
            let x0 = out[i];
            let x1 = out[i + half];
            out[i] = x0 * c - x1 * s;
            out[i + half] = x1 * c + x0 * s;
        }
        out
    };
    let gqa = n_q / n_kv;
    for t in 0..t_count {
        let pos = init_pos + t;
        for kh in 0..n_kv {
            let k_rot = norm_and_rope(
                &k_in[(t * n_kv + kh) * h_dim..(t * n_kv + kh + 1) * h_dim],
                &k_norm,
                h_dim,
                pos,
            );
            for d in 0..h_dim {
                kv_k_full[(pos * n_kv + kh) * h_dim + d] = f32_to_bf16_bits(k_rot[d] as f32);
                kv_v_full[(pos * n_kv + kh) * h_dim + d] = v_in[(t * n_kv + kh) * h_dim + d];
            }
        }
        for qh in 0..n_q {
            let base_in = (t * n_q + qh) * 512;
            let q_rot = norm_and_rope(&q_gate[base_in..base_in + h_dim], &q_norm, h_dim, pos);
            let kv_h = qh / gqa;
            let mut max_s = f64::NEG_INFINITY;
            let mut scores = Vec::with_capacity(pos + 1);
            for p in 0..=pos {
                let mut dot = 0.0f64;
                for d in 0..h_dim {
                    let kv = bf16_bits_to_f32(kv_k_full[(p * n_kv + kv_h) * h_dim + d]) as f64;
                    dot += q_rot[d] * kv;
                }
                let s = dot * (attn_sc as f64);
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut denom = 0.0f64;
            let probs: Vec<f64> = scores
                .iter()
                .map(|&s| {
                    let e = (s - max_s).exp();
                    denom += e;
                    e
                })
                .collect();
            for d in 0..h_dim {
                let mut acc = 0.0f64;
                for (p, &prob) in probs.iter().enumerate() {
                    let vv = bf16_bits_to_f32(kv_v_full[(p * n_kv + kv_h) * h_dim + d]) as f64;
                    acc += (prob / denom) * vv;
                }
                let gv = bf16_bits_to_f32(q_gate[base_in + 256 + d]) as f64;
                let ref_y = (acc / (prob_one())) * (1.0 / (1.0 + (-gv).exp()));
                let got_y = bf16_bits_to_f32(out_y_h[(t * n_q + qh) * h_dim + d]) as f64;
                if (got_y - ref_y).abs() > 2e-2 {
                    return Err(format!("qsa err ({t},{qh},{d}): {got_y} vs {ref_y}"));
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn prob_one() -> f64 {
    1.0
}

fn cell_moe_dedup() -> Result<(), String> {
    let (ctx, stream, _target, kernels) = init_ptx_context()?;
    let mut scratch = GpuQuantScratch::new(&ctx, 16 * 512 * 1024).map_err(|e| e.to_string())?;
    let num_experts = 16usize;
    let top_k = 4usize;
    let t_count = 4usize;
    let h_dim = 1024usize;
    let inter_dim = 512usize;

    let x_bf16 = make_bf16_vec(t_count * h_dim, 601, 0.2);
    // Engineer router logits so tokens overlap on experts 0..5.
    let mut r_logits = vec![-10.0f32; t_count * num_experts];
    for t in 0..t_count {
        for k in 0..top_k {
            let e = (t + k) % 6;
            r_logits[t * num_experts + e] = 4.0 - (k as f32) * 0.4;
        }
    }
    let sh_gw = make_bf16_vec(h_dim, 602, 0.25);

    let mut gu_packed_all = Vec::with_capacity(num_experts * 2 * inter_dim * (h_dim / 2));
    let mut gu_scales_all = Vec::with_capacity(num_experts * 2 * inter_dim * (h_dim / 16));
    let mut gs2_all = Vec::with_capacity(num_experts);
    let mut us2_all = Vec::with_capacity(num_experts);
    let mut dn_packed_all = Vec::with_capacity(num_experts * h_dim * (inter_dim / 2));
    let mut dn_scales_all = Vec::with_capacity(num_experts * h_dim * (inter_dim / 16));
    let mut ds2_all = Vec::with_capacity(num_experts);

    let mut g_f32 = vec![vec![0.0f32; inter_dim * h_dim]; num_experts];
    let mut u_f32 = vec![vec![0.0f32; inter_dim * h_dim]; num_experts];
    let mut d_f32 = vec![vec![0.0f32; h_dim * inter_dim]; num_experts];

    for e in 0..num_experts {
        let g_b = make_bf16_vec(inter_dim * h_dim, 700 + e as u64 * 3, 0.15);
        let u_b = make_bf16_vec(inter_dim * h_dim, 701 + e as u64 * 3, 0.15);
        let d_b = make_bf16_vec(h_dim * inter_dim, 702 + e as u64 * 3, 0.15);

        let g_q = quantize_bf16_matrix_gpu(
            &ctx,
            &stream,
            &kernels,
            &mut scratch,
            &g_b,
            inter_dim,
            h_dim,
            DenseQuantMode::Nvfp4NoHad,
        )
        .map_err(|er| er.to_string())?;
        let u_q = quantize_bf16_matrix_gpu(
            &ctx,
            &stream,
            &kernels,
            &mut scratch,
            &u_b,
            inter_dim,
            h_dim,
            DenseQuantMode::Nvfp4NoHad,
        )
        .map_err(|er| er.to_string())?;
        let d_q = quantize_bf16_matrix_gpu(
            &ctx,
            &stream,
            &kernels,
            &mut scratch,
            &d_b,
            h_dim,
            inter_dim,
            DenseQuantMode::Nvfp4NoHad,
        )
        .map_err(|er| er.to_string())?;

        for (q, is_gate, is_down) in [(&g_q, true, false), (&u_q, false, false), (&d_q, false, true)] {
            let QuantLinear::Nvfp4 {
                packed,
                scales,
                scale2,
                rows,
                cols,
                ..
            } = q
            else {
                return Err("expected Nvfp4".into());
            };
            let mut hp = vec![0u8; packed.bytes];
            let mut hs = vec![0u8; scales.bytes];
            let mut hs2 = [0.0f32; 1];
            packed.dtoh_async(&mut hp, &stream).map_err(|er| er.to_string())?;
            scales.dtoh_async(&mut hs, &stream).map_err(|er| er.to_string())?;
            scale2.dtoh_async(&mut hs2, &stream).map_err(|er| er.to_string())?;
            stream.sync().map_err(|er| er.to_string())?;

            let rows_u = *rows as usize;
            let cols_u = *cols as usize;
            let target = if is_down {
                &mut d_f32[e]
            } else if is_gate {
                &mut g_f32[e]
            } else {
                &mut u_f32[e]
            };
            for r in 0..rows_u {
                dequant_nvfp4_row_f32(
                    &hp[r * (cols_u / 2)..(r + 1) * (cols_u / 2)],
                    &hs[r * (cols_u / 16)..(r + 1) * (cols_u / 16)],
                    hs2[0],
                    cols_u,
                    &mut target[r * cols_u..(r + 1) * cols_u],
                );
            }
            if is_down {
                dn_packed_all.extend_from_slice(&hp);
                dn_scales_all.extend_from_slice(&hs);
                ds2_all.push(hs2[0]);
            } else if is_gate {
                gu_packed_all.extend_from_slice(&hp);
                gu_scales_all.extend_from_slice(&hs);
                gs2_all.push(hs2[0]);
            } else {
                gu_packed_all.extend_from_slice(&hp);
                gu_scales_all.extend_from_slice(&hs);
                us2_all.push(hs2[0]);
            }
        }
    }

    let x_dev = upload_slice(&ctx, &stream, &x_bf16).map_err(|e| e.to_string())?;
    let rlog_dev = upload_slice(&ctx, &stream, &r_logits).map_err(|e| e.to_string())?;
    let shgw_dev = upload_slice(&ctx, &stream, &sh_gw).map_err(|e| e.to_string())?;
    let gup_dev = upload_slice(&ctx, &stream, &gu_packed_all).map_err(|e| e.to_string())?;
    let gus_dev = upload_slice(&ctx, &stream, &gu_scales_all).map_err(|e| e.to_string())?;
    let gs2_dev = upload_slice(&ctx, &stream, &gs2_all).map_err(|e| e.to_string())?;
    let us2_dev = upload_slice(&ctx, &stream, &us2_all).map_err(|e| e.to_string())?;
    let dnp_dev = upload_slice(&ctx, &stream, &dn_packed_all).map_err(|e| e.to_string())?;
    let dns_dev = upload_slice(&ctx, &stream, &dn_scales_all).map_err(|e| e.to_string())?;
    let ds2_dev = upload_slice(&ctx, &stream, &ds2_all).map_err(|e| e.to_string())?;

    let tk_ids_dev = alloc_dev_bytes(&ctx, &stream, t_count * top_k * 4)?;
    let tk_wts_dev = alloc_dev_bytes(&ctx, &stream, t_count * top_k * 4)?;
    let sh_sc_dev = alloc_dev_bytes(&ctx, &stream, t_count * 4)?;
    let max_unique = (t_count * top_k).min(num_experts);
    let uniq_ids_dev = alloc_dev_bytes(&ctx, &stream, max_unique * 4)?;
    let tok_mask_dev = alloc_dev_bytes(&ctx, &stream, max_unique * 4)?;
    let tok_wts_dev = alloc_dev_bytes(&ctx, &stream, max_unique * t_count * 4)?;
    let tok_ks_dev = alloc_dev_bytes(&ctx, &stream, max_unique * t_count * 4)?;
    let uniq_cnt_dev = alloc_dev_bytes(&ctx, &stream, 4)?;
    let moe_h_dev = alloc_dev_bytes(&ctx, &stream, max_unique * 16 * inter_dim * 2)?;
    let y_accum_dev = alloc_dev_bytes(&ctx, &stream, t_count * top_k * h_dim * 4)?;

    let mut rlp = rlog_dev.dev_ptr();
    let mut xp = x_dev.dev_ptr();
    let mut shgwp = shgw_dev.dev_ptr();
    let mut oidp = tk_ids_dev.dev_ptr();
    let mut owtp = tk_wts_dev.dev_ptr();
    let mut shscp = sh_sc_dev.dev_ptr();
    let mut t_u = t_count as u32;
    let mut ne_u = num_experts as u32;
    let mut tk_u = top_k as u32;
    let mut h_u = h_dim as u32;
    let mut norm_p = 1u32;
    let mut rt_p = [
        addr_of_mut!(rlp).cast(),
        addr_of_mut!(xp).cast(),
        addr_of_mut!(shgwp).cast(),
        addr_of_mut!(oidp).cast(),
        addr_of_mut!(owtp).cast(),
        addr_of_mut!(shscp).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(ne_u).cast(),
        addr_of_mut!(tk_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(norm_p).cast(),
    ];
    // SAFETY: Route buffers sized for [t_count, top_k].
    unsafe {
        kernels
            .moe_route_and_shared_gate
            .launch((t_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut rt_p)
            .map_err(|e| e.to_string())?;
    }

    let mut uidp = uniq_ids_dev.dev_ptr();
    let mut mskp = tok_mask_dev.dev_ptr();
    let mut twp = tok_wts_dev.dev_ptr();
    let mut tksp = tok_ks_dev.dev_ptr();
    let mut ucntp = uniq_cnt_dev.dev_ptr();
    let mut cmp_p = [
        addr_of_mut!(oidp).cast(),
        addr_of_mut!(owtp).cast(),
        addr_of_mut!(uidp).cast(),
        addr_of_mut!(mskp).cast(),
        addr_of_mut!(twp).cast(),
        addr_of_mut!(tksp).cast(),
        addr_of_mut!(ucntp).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(tk_u).cast(),
        addr_of_mut!(ne_u).cast(),
    ];
    // SAFETY: Compact unique writes <= max_unique entries.
    unsafe {
        kernels
            .moe_compact_unique
            .launch((1, 1, 1), (256, 1, 1), 0, &stream, false, &mut cmp_p)
            .map_err(|e| e.to_string())?;
    }

    let mut gup = gup_dev.dev_ptr();
    let mut gus = gus_dev.dev_ptr();
    let mut gs2p = gs2_dev.dev_ptr();
    let mut us2p = us2_dev.dev_ptr();
    let mut mh_p = moe_h_dev.dev_ptr();
    let mut inter_u = inter_dim as u32;
    let max_u = max_unique as u32;
    let mut up_p = [
        addr_of_mut!(xp).cast(),
        addr_of_mut!(uidp).cast(),
        addr_of_mut!(mskp).cast(),
        addr_of_mut!(ucntp).cast(),
        addr_of_mut!(gup).cast(),
        addr_of_mut!(gus).cast(),
        addr_of_mut!(gs2p).cast(),
        addr_of_mut!(us2p).cast(),
        addr_of_mut!(mh_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(inter_u).cast(),
    ];
    // SAFETY: moe_up_swiglu_nvfp4_dedup uses static 16608 B SMEM across 16 rows/CTA and 8 warps.
    unsafe {
        kernels
            .moe_up_swiglu_nvfp4_dedup
            .launch(
                (inter_u.div_ceil(16), max_u, 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut up_p,
            )
            .map_err(|e| e.to_string())?;
    }

    let mut dnp = dnp_dev.dev_ptr();
    let mut dns = dns_dev.dev_ptr();
    let mut ds2p = ds2_dev.dev_ptr();
    let mut yacp = y_accum_dev.dev_ptr();
    let mut dn_p = [
        addr_of_mut!(mh_p).cast(),
        addr_of_mut!(uidp).cast(),
        addr_of_mut!(mskp).cast(),
        addr_of_mut!(twp).cast(),
        addr_of_mut!(tksp).cast(),
        addr_of_mut!(ucntp).cast(),
        addr_of_mut!(dnp).cast(),
        addr_of_mut!(dns).cast(),
        addr_of_mut!(ds2p).cast(),
        addr_of_mut!(yacp).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(inter_u).cast(),
        addr_of_mut!(tk_u).cast(),
    ];
    // SAFETY: moe_down_combine_nvfp4_dedup uses static 8384 B SMEM across 32 rows/CTA and 8 warps.
    unsafe {
        kernels
            .moe_down_combine_nvfp4_dedup
            .launch(
                (h_u.div_ceil(32), max_u, 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut dn_p,
            )
            .map_err(|e| e.to_string())?;
    }

    let moe_h_t1_dev = alloc_dev_bytes(&ctx, &stream, top_k * inter_dim * 2)?;
    let y_t1_dev = alloc_dev_bytes(&ctx, &stream, top_k * h_dim * 4)?;
    let mut mh_t1_p = moe_h_t1_dev.dev_ptr();
    let mut y_t1_p = y_t1_dev.dev_ptr();
    let mut up_t1_p = [
        addr_of_mut!(xp).cast(),
        addr_of_mut!(oidp).cast(),
        addr_of_mut!(gup).cast(),
        addr_of_mut!(gus).cast(),
        addr_of_mut!(gs2p).cast(),
        addr_of_mut!(us2p).cast(),
        addr_of_mut!(mh_t1_p).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(inter_u).cast(),
    ];
    let mut dn_t1_p = [
        addr_of_mut!(mh_t1_p).cast(),
        addr_of_mut!(oidp).cast(),
        addr_of_mut!(owtp).cast(),
        addr_of_mut!(dnp).cast(),
        addr_of_mut!(dns).cast(),
        addr_of_mut!(ds2p).cast(),
        addr_of_mut!(y_t1_p).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(inter_u).cast(),
    ];
    // SAFETY: Token-0 _t1 streaming buffers match [top_k, inter_dim] and [top_k, h_dim] contracts.
    unsafe {
        kernels
            .moe_up_swiglu_nvfp4_t1
            .launch(
                (inter_u.div_ceil(8), tk_u, 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut up_t1_p,
            )
            .map_err(|e| e.to_string())?;
        kernels
            .moe_down_combine_nvfp4_t1
            .launch(
                (h_u.div_ceil(16), tk_u, 1),
                (256, 1, 1),
                0,
                &stream,
                false,
                &mut dn_t1_p,
            )
            .map_err(|e| e.to_string())?;
    }

    let mut y_gpu = vec![0.0f32; t_count * top_k * h_dim];
    let mut y_t1_gpu = vec![0.0f32; top_k * h_dim];
    let mut ucnt_h = [0u32; 1];
    y_accum_dev.dtoh_async(&mut y_gpu, &stream).map_err(|e| e.to_string())?;
    y_t1_dev.dtoh_async(&mut y_t1_gpu, &stream).map_err(|e| e.to_string())?;
    uniq_cnt_dev.dtoh_async(&mut ucnt_h, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;
    if ucnt_h[0] != 6 {
        return Err(format!("expected 6 unique experts, got {}", ucnt_h[0]));
    }
    // G12: _t1 runs dedicated streaming BF16->F32 GEMVs while _dedup uses mma.m16n8k16,
    // so verify tight FP32 agreement per (k_s, d) in addition to the FP64 CPU reference below.
    for (idx, (&g1, &gd)) in y_t1_gpu.iter().zip(y_gpu[..top_k * h_dim].iter()).enumerate() {
        if !g1.is_finite() || (g1 - gd).abs() > 2e-3 {
            let k_s = idx / h_dim;
            let d = idx % h_dim;
            return Err(format!(
                "moe_t1 vs dedup token-0 mismatch ({k_s},{d}): {g1} vs {gd} (diff {})",
                (g1 - gd).abs()
            ));
        }
    }

    for t in 0..t_count {
        let mut exps: Vec<(usize, f64)> = (0..num_experts)
            .map(|e| (e, r_logits[t * num_experts + e] as f64))
            .collect();
        let max_l = exps.iter().map(|v| v.1).fold(f64::NEG_INFINITY, f64::max);
        let sum_e: f64 = exps.iter().map(|v| (v.1 - max_l).exp()).sum();
        for item in &mut exps {
            item.1 = (item.1 - max_l).exp() / sum_e;
        }
        exps.sort_by(|a, b| b.1.total_cmp(&a.1));
        exps.truncate(top_k);
        let wsum: f64 = exps.iter().map(|v| v.1).sum();
        let mut acc = vec![0.0f64; h_dim];
        for (e, rw) in exps {
            let wt = rw / wsum;
            let mut hid = vec![0.0f64; inter_dim];
            for r in 0..inter_dim {
                let mut sg = 0.0f64;
                let mut su = 0.0f64;
                for c in 0..h_dim {
                    let xv = bf16_bits_to_f32(x_bf16[t * h_dim + c]) as f64;
                    sg += xv * (g_f32[e][r * h_dim + c] as f64);
                    su += xv * (u_f32[e][r * h_dim + c] as f64);
                }
                hid[r] = (sg / (1.0 + (-sg).exp())) * su;
            }
            for d in 0..h_dim {
                let mut sd = 0.0f64;
                for r in 0..inter_dim {
                    sd += hid[r] * (d_f32[e][d * inter_dim + r] as f64);
                }
                acc[d] += wt * sd;
            }
        }
        for d in 0..h_dim {
            let mut got = 0.0f64;
            for k_s in 0..top_k {
                got += y_gpu[(t * top_k + k_s) * h_dim + d] as f64;
            }
            if (got - acc[d]).abs() > 3e-2 {
                return Err(format!("moe_dedup err ({t},{d}): {got} vs {}", acc[d]));
            }
            if t == 0 {
                let mut got_t1 = 0.0f64;
                for k_s in 0..top_k {
                    got_t1 += y_t1_gpu[k_s * h_dim + d] as f64;
                }
                if (got_t1 - acc[d]).abs() > 3e-2 {
                    return Err(format!("moe_t1 err (0,{d}): {got_t1} vs {}", acc[d]));
                }
            }
        }
    }
    // G10: verify linear_fp8_splitk_f32 (0-ULP t1 vs batch, <= 5e-3 vs linear_fp8_f32)
    // and moe_reduce_route_compact_t8 (0-ULP t1 vs batch, ascending uniq_ids, exact keyed tables).
    {
        let rw_bf16 = make_bf16_vec(num_experts * h_dim, 603, 0.25);
        let QuantLinear::Fp8 {
            w: rw_dev,
            scales: rsc_dev,
            rows: mut rw_r,
            cols: mut rw_c,
        } = quantize_bf16_matrix_gpu(
            &ctx,
            &stream,
            &kernels,
            &mut scratch,
            &rw_bf16,
            num_experts,
            h_dim,
            DenseQuantMode::Fp8,
        )
        .map_err(|e| e.to_string())?
        else {
            return Err("expected Fp8 router_gate".into());
        };
        let ks_fp8 = rw_c.div_ceil(256);
        let r_f8_ref_dev = alloc_dev_bytes(&ctx, &stream, t_count * num_experts * 4)?;
        let r_sk_t1_dev =
            alloc_dev_bytes(&ctx, &stream, (ks_fp8 as usize) * num_experts * 4)?;
        let r_sk_tm_dev =
            alloc_dev_bytes(&ctx, &stream, (ks_fp8 as usize) * t_count * num_experts * 4)?;
        let mut rwp = rw_dev.dev_ptr();
        let mut rscp = rsc_dev.dev_ptr();
        let mut r_ref_p = r_f8_ref_dev.dev_ptr();
        let mut r_sk1_p = r_sk_t1_dev.dev_ptr();
        let mut r_skm_p = r_sk_tm_dev.dev_ptr();
        let mut t1_u = 1u32;
        let mut aux0 = 0u64;
        let mut xs0 = 0u64;
        let mut f8_ref_p = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(rwp).cast(),
            addr_of_mut!(rscp).cast(),
            addr_of_mut!(r_ref_p).cast(),
            addr_of_mut!(aux0).cast(),
            addr_of_mut!(xs0).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(rw_r).cast(),
            addr_of_mut!(rw_c).cast(),
        ];
        let mut f8_sk1_p = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(rwp).cast(),
            addr_of_mut!(rscp).cast(),
            addr_of_mut!(r_sk1_p).cast(),
            addr_of_mut!(t1_u).cast(),
            addr_of_mut!(rw_r).cast(),
            addr_of_mut!(rw_c).cast(),
        ];
        let mut f8_skm_p = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(rwp).cast(),
            addr_of_mut!(rscp).cast(),
            addr_of_mut!(r_skm_p).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(rw_r).cast(),
            addr_of_mut!(rw_c).cast(),
        ];
        // SAFETY: linear_fp8_f32 and linear_fp8_splitk_f32 buffers cover [ks_fp8, t_count, rw_r].
        unsafe {
            kernels
                .linear_fp8_f32
                .launch((rw_r.div_ceil(16), t_u.div_ceil(8), 1), (256, 1, 1), 0, &stream, false, &mut f8_ref_p)
                .map_err(|e| e.to_string())?;
            kernels
                .linear_fp8_splitk_f32
                .launch((rw_r.div_ceil(16), 1, ks_fp8), (128, 1, 1), 0, &stream, false, &mut f8_sk1_p)
                .map_err(|e| e.to_string())?;
            kernels
                .linear_fp8_splitk_f32
                .launch((rw_r.div_ceil(16), t_u.div_ceil(8), ks_fp8), (128, 1, 1), 0, &stream, false, &mut f8_skm_p)
                .map_err(|e| e.to_string())?;
        }
        let mut h_f8_ref = vec![0.0f32; t_count * num_experts];
        let mut h_sk1 = vec![0.0f32; (ks_fp8 as usize) * num_experts];
        let mut h_skm = vec![0.0f32; (ks_fp8 as usize) * t_count * num_experts];
        r_f8_ref_dev.dtoh_async(&mut h_f8_ref, &stream).map_err(|e| e.to_string())?;
        r_sk_t1_dev.dtoh_async(&mut h_sk1, &stream).map_err(|e| e.to_string())?;
        r_sk_tm_dev.dtoh_async(&mut h_skm, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        for ks in 0..(ks_fp8 as usize) {
            for e in 0..num_experts {
                let a = h_sk1[ks * num_experts + e];
                let b = h_skm[(ks * t_count) * num_experts + e];
                if a.to_bits() != b.to_bits() {
                    return Err(format!(
                        "linear_fp8_splitk_f32 t1 vs tm bit mismatch (ks={ks}, e={e}): {:#010x} vs {:#010x}",
                        a.to_bits(),
                        b.to_bits()
                    ));
                }
            }
        }
        for t in 0..t_count {
            for e in 0..num_experts {
                let mut sum = 0.0f32;
                for ks in 0..(ks_fp8 as usize) {
                    sum += h_skm[(ks * t_count + t) * num_experts + e];
                }
                let ref_v = h_f8_ref[t * num_experts + e];
                if (sum - ref_v).abs() > 5e-3 {
                    return Err(format!(
                        "linear_fp8_splitk_f32 parity err ({t},{e}): {sum} vs {ref_v}"
                    ));
                }
            }
        }

        // Test moe_reduce_route_compact_t8 on k_splits = 4 deterministic partial logits summing to r_logits.
        let mut ks_rc = 4u32;
        let mut part_tm_h = vec![0.0f32; (ks_rc as usize) * t_count * num_experts];
        let mut part_t1_h = vec![0.0f32; (ks_rc as usize) * num_experts];
        for t in 0..t_count {
            for e in 0..num_experts {
                let v = r_logits[t * num_experts + e];
                let splits = [0.5 * v + 1.0, 0.25 * v - 0.5, 0.125 * v - 0.25, 0.125 * v - 0.25];
                for (ks, &sv) in splits.iter().enumerate() {
                    part_tm_h[(ks * t_count + t) * num_experts + e] = sv;
                    if t == 0 {
                        part_t1_h[ks * num_experts + e] = sv;
                    }
                }
            }
        }
        let part_tm_dev = upload_slice(&ctx, &stream, &part_tm_h).map_err(|e| e.to_string())?;
        let part_t1_dev = upload_slice(&ctx, &stream, &part_t1_h).map_err(|e| e.to_string())?;

        let f_ids_dev = alloc_dev_bytes(&ctx, &stream, t_count * top_k * 4)?;
        let f_wts_dev = alloc_dev_bytes(&ctx, &stream, t_count * top_k * 4)?;
        let f_ssc_dev = alloc_dev_bytes(&ctx, &stream, t_count * 4)?;
        let f_uid_dev = alloc_dev_bytes(&ctx, &stream, max_unique * 4)?;
        let f_msk_dev = alloc_dev_bytes(&ctx, &stream, max_unique * 4)?;
        let f_tw_dev = alloc_dev_bytes(&ctx, &stream, max_unique * t_count * 4)?;
        let f_tks_dev = alloc_dev_bytes(&ctx, &stream, max_unique * t_count * 4)?;
        let f_ucnt_dev = alloc_dev_bytes(&ctx, &stream, 4)?;

        let f1_ids_dev = alloc_dev_bytes(&ctx, &stream, top_k * 4)?;
        let f1_wts_dev = alloc_dev_bytes(&ctx, &stream, top_k * 4)?;
        let f1_ssc_dev = alloc_dev_bytes(&ctx, &stream, 4)?;
        let f1_uid_dev = alloc_dev_bytes(&ctx, &stream, max_unique * 4)?;
        let f1_msk_dev = alloc_dev_bytes(&ctx, &stream, max_unique * 4)?;
        let f1_tw_dev = alloc_dev_bytes(&ctx, &stream, max_unique * 4)?;
        let f1_tks_dev = alloc_dev_bytes(&ctx, &stream, max_unique * 4)?;
        let f1_ucnt_dev = alloc_dev_bytes(&ctx, &stream, 4)?;

        let mut ptm_p = part_tm_dev.dev_ptr();
        let mut f_idp = f_ids_dev.dev_ptr();
        let mut f_wtp = f_wts_dev.dev_ptr();
        let mut f_scp = f_ssc_dev.dev_ptr();
        let mut f_uip = f_uid_dev.dev_ptr();
        let mut f_mkp = f_msk_dev.dev_ptr();
        let mut f_twp = f_tw_dev.dev_ptr();
        let mut f_tksp = f_tks_dev.dev_ptr();
        let mut f_ucp = f_ucnt_dev.dev_ptr();
        let mut rc_tm_p = [
            addr_of_mut!(ptm_p).cast(),
            addr_of_mut!(xp).cast(),
            addr_of_mut!(shgwp).cast(),
            addr_of_mut!(f_idp).cast(),
            addr_of_mut!(f_wtp).cast(),
            addr_of_mut!(f_scp).cast(),
            addr_of_mut!(f_uip).cast(),
            addr_of_mut!(f_mkp).cast(),
            addr_of_mut!(f_twp).cast(),
            addr_of_mut!(f_tksp).cast(),
            addr_of_mut!(f_ucp).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(ne_u).cast(),
            addr_of_mut!(tk_u).cast(),
            addr_of_mut!(h_u).cast(),
            addr_of_mut!(ks_rc).cast(),
            addr_of_mut!(norm_p).cast(),
        ];

        let mut pt1_p = part_t1_dev.dev_ptr();
        let mut f1_idp = f1_ids_dev.dev_ptr();
        let mut f1_wtp = f1_wts_dev.dev_ptr();
        let mut f1_scp = f1_ssc_dev.dev_ptr();
        let mut f1_uip = f1_uid_dev.dev_ptr();
        let mut f1_mkp = f1_msk_dev.dev_ptr();
        let mut f1_twp = f1_tw_dev.dev_ptr();
        let mut f1_tksp = f1_tks_dev.dev_ptr();
        let mut f1_ucp = f1_ucnt_dev.dev_ptr();
        let mut rc_t1_p = [
            addr_of_mut!(pt1_p).cast(),
            addr_of_mut!(xp).cast(),
            addr_of_mut!(shgwp).cast(),
            addr_of_mut!(f1_idp).cast(),
            addr_of_mut!(f1_wtp).cast(),
            addr_of_mut!(f1_scp).cast(),
            addr_of_mut!(f1_uip).cast(),
            addr_of_mut!(f1_mkp).cast(),
            addr_of_mut!(f1_twp).cast(),
            addr_of_mut!(f1_tksp).cast(),
            addr_of_mut!(f1_ucp).cast(),
            addr_of_mut!(t1_u).cast(),
            addr_of_mut!(ne_u).cast(),
            addr_of_mut!(tk_u).cast(),
            addr_of_mut!(h_u).cast(),
            addr_of_mut!(ks_rc).cast(),
            addr_of_mut!(norm_p).cast(),
        ];
        // SAFETY: moe_reduce_route_compact_t8 buffers match [ks_rc, t_count, num_experts] and max_unique.
        unsafe {
            kernels
                .moe_reduce_route_compact_t8
                .launch((1, 1, 1), (256, 1, 1), 0, &stream, false, &mut rc_tm_p)
                .map_err(|e| e.to_string())?;
            kernels
                .moe_reduce_route_compact_t8
                .launch((1, 1, 1), (256, 1, 1), 0, &stream, false, &mut rc_t1_p)
                .map_err(|e| e.to_string())?;
        }

        let mut ref_ids = vec![0u32; t_count * top_k];
        let mut ref_wts = vec![0.0f32; t_count * top_k];
        let mut ref_ssc = vec![0.0f32; t_count];
        let mut ref_uid = vec![0u32; max_unique];
        let mut ref_msk = vec![0u32; max_unique];
        let mut ref_tw = vec![0.0f32; max_unique * t_count];
        let mut ref_tks = vec![0u32; max_unique * t_count];

        let mut f_ids = vec![0u32; t_count * top_k];
        let mut f_wts = vec![0.0f32; t_count * top_k];
        let mut f_ssc = vec![0.0f32; t_count];
        let mut f_uid = vec![0u32; max_unique];
        let mut f_msk = vec![0u32; max_unique];
        let mut f_tw = vec![0.0f32; max_unique * t_count];
        let mut f_tks = vec![0u32; max_unique * t_count];
        let mut f_ucnt = [0u32; 1];

        let mut f1_ids = vec![0u32; top_k];
        let mut f1_wts = vec![0.0f32; top_k];
        let mut f1_ssc = [0.0f32; 1];

        tk_ids_dev.dtoh_async(&mut ref_ids, &stream).map_err(|e| e.to_string())?;
        tk_wts_dev.dtoh_async(&mut ref_wts, &stream).map_err(|e| e.to_string())?;
        sh_sc_dev.dtoh_async(&mut ref_ssc, &stream).map_err(|e| e.to_string())?;
        uniq_ids_dev.dtoh_async(&mut ref_uid, &stream).map_err(|e| e.to_string())?;
        tok_mask_dev.dtoh_async(&mut ref_msk, &stream).map_err(|e| e.to_string())?;
        tok_wts_dev.dtoh_async(&mut ref_tw, &stream).map_err(|e| e.to_string())?;
        tok_ks_dev.dtoh_async(&mut ref_tks, &stream).map_err(|e| e.to_string())?;

        f_ids_dev.dtoh_async(&mut f_ids, &stream).map_err(|e| e.to_string())?;
        f_wts_dev.dtoh_async(&mut f_wts, &stream).map_err(|e| e.to_string())?;
        f_ssc_dev.dtoh_async(&mut f_ssc, &stream).map_err(|e| e.to_string())?;
        f_uid_dev.dtoh_async(&mut f_uid, &stream).map_err(|e| e.to_string())?;
        f_msk_dev.dtoh_async(&mut f_msk, &stream).map_err(|e| e.to_string())?;
        f_tw_dev.dtoh_async(&mut f_tw, &stream).map_err(|e| e.to_string())?;
        f_tks_dev.dtoh_async(&mut f_tks, &stream).map_err(|e| e.to_string())?;
        f_ucnt_dev.dtoh_async(&mut f_ucnt, &stream).map_err(|e| e.to_string())?;

        f1_ids_dev.dtoh_async(&mut f1_ids, &stream).map_err(|e| e.to_string())?;
        f1_wts_dev.dtoh_async(&mut f1_wts, &stream).map_err(|e| e.to_string())?;
        f1_ssc_dev.dtoh_async(&mut f1_ssc, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        if f1_ids != f_ids[..top_k] {
            return Err(format!("moe_reduce_route_compact_t8 t1 vs tm topk_ids mismatch: {:?} vs {:?}", f1_ids, &f_ids[..top_k]));
        }
        for k in 0..top_k {
            if f1_wts[k].to_bits() != f_wts[k].to_bits() {
                return Err(format!("moe_reduce_route_compact_t8 t1 vs tm topk_weights[{k}] bit mismatch"));
            }
        }
        if f1_ssc[0].to_bits() != f_ssc[0].to_bits() {
            return Err("moe_reduce_route_compact_t8 t1 vs tm shared_scale bit mismatch".into());
        }
        if f_ids != ref_ids {
            return Err(format!("moe_reduce_route_compact_t8 topk_ids mismatch: {f_ids:?} vs {ref_ids:?}"));
        }
        for i in 0..f_wts.len() {
            if (f_wts[i] - ref_wts[i]).abs() > 1e-5 {
                return Err(format!("moe_reduce_route_compact_t8 topk_weights[{i}] err: {} vs {}", f_wts[i], ref_wts[i]));
            }
        }
        for t in 0..t_count {
            if (f_ssc[t] - ref_ssc[t]).abs() > 1e-5 {
                return Err(format!(
                    "moe_reduce_route_compact_t8 shared_scale[{t}] err: {} vs {}",
                    f_ssc[t], ref_ssc[t]
                ));
            }
        }
        if f_ucnt[0] != ucnt_h[0] {
            return Err(format!("moe_reduce_route_compact_t8 uniq_count mismatch: {} vs {}", f_ucnt[0], ucnt_h[0]));
        }
        let u_cnt = ucnt_h[0] as usize;
        for u in 1..u_cnt {
            if f_uid[u - 1] >= f_uid[u] {
                return Err(format!("moe_reduce_route_compact_t8 uniq_ids not ascending: {:?}", &f_uid[..u_cnt]));
            }
        }
        for u_ref in 0..u_cnt {
            let eid = ref_uid[u_ref];
            let Some(u_got) = f_uid[..u_cnt].iter().position(|&id| id == eid) else {
                return Err(format!("moe_reduce_route_compact_t8 missing expert {eid}"));
            };
            if f_msk[u_got] != ref_msk[u_ref] {
                return Err(format!("moe_reduce_route_compact_t8 mask mismatch eid={eid}: {:#x} vs {:#x}", f_msk[u_got], ref_msk[u_ref]));
            }
            for t in 0..t_count {
                let gw = f_tw[u_got * t_count + t];
                let rw = ref_tw[u_ref * t_count + t];
                if (gw - rw).abs() > 1e-5 {
                    return Err(format!("moe_reduce_route_compact_t8 tok_weight err eid={eid} t={t}: {gw} vs {rw}"));
                }
                if ((ref_msk[u_ref] >> t) & 1) != 0 && f_tks[u_got * t_count + t] != ref_tks[u_ref * t_count + t] {
                    return Err(format!("moe_reduce_route_compact_t8 tok_kslot mismatch eid={eid} t={t}"));
                }
            }
        }
    }

    // Qwen4-sized stress check: num_experts=256, top_k=8, t_count=8, k_splits=8, h_dim=2048
    // including experts >= 200 and exact logit ties.
    {
        let ne = 256usize;
        let tk = 8usize;
        let tc = 8usize;
        let ks_q = 8usize;
        let h_q = 2048usize;
        let max_u = (tc * tk).min(ne);

        let xq_bf16 = make_bf16_vec(tc * h_q, 901, 0.2);
        let sh_q_gw = make_bf16_vec(h_q, 902, 0.25);
        let mut rlog_q = vec![-12.0f32; tc * ne];
        for t in 0..tc {
            // Exact tie between expert 12 and 244 at slot 2/3, plus high expert IDs >= 200 and overlap.
            let chosen = [
                (200 + t * 5) % ne,
                (3 + t) % 10,
                12,
                244,
                (208 + (t % 3)) % ne,
                (64 + t * 7) % ne,
                (128 + t * 3) % ne,
                255 - (t % 4),
            ];
            for (slot, &e) in chosen.iter().enumerate() {
                rlog_q[t * ne + e] = match slot {
                    2 | 3 => 3.0,
                    _ => 5.0 - (slot as f32) * 0.4,
                };
            }
        }
        let mut part_tm = vec![0.0f32; ks_q * tc * ne];
        let mut part_t1 = vec![0.0f32; ks_q * ne];
        let weights_ks = [0.25f32, 0.125, 0.125, 0.125, 0.125, 0.0625, 0.0625, 0.125];
        for t in 0..tc {
            for e in 0..ne {
                let v = rlog_q[t * ne + e];
                for (k_s, &wk) in weights_ks.iter().enumerate() {
                    let pv = v * wk;
                    part_tm[(k_s * tc + t) * ne + e] = pv;
                    if t == 0 {
                        part_t1[k_s * ne + e] = pv;
                    }
                }
            }
        }

        let xq_dev = upload_slice(&ctx, &stream, &xq_bf16).map_err(|e| e.to_string())?;
        let sh_q_dev = upload_slice(&ctx, &stream, &sh_q_gw).map_err(|e| e.to_string())?;
        let rlog_q_dev = upload_slice(&ctx, &stream, &rlog_q).map_err(|e| e.to_string())?;
        let ptm_q_dev = upload_slice(&ctx, &stream, &part_tm).map_err(|e| e.to_string())?;
        let pt1_q_dev = upload_slice(&ctx, &stream, &part_t1).map_err(|e| e.to_string())?;

        let ref_ids_dev = alloc_dev_bytes(&ctx, &stream, tc * tk * 4)?;
        let ref_wts_dev = alloc_dev_bytes(&ctx, &stream, tc * tk * 4)?;
        let ref_ssc_dev = alloc_dev_bytes(&ctx, &stream, tc * 4)?;
        let ref_uid_dev = alloc_dev_bytes(&ctx, &stream, max_u * 4)?;
        let ref_msk_dev = alloc_dev_bytes(&ctx, &stream, max_u * 4)?;
        let ref_tw_dev = alloc_dev_bytes(&ctx, &stream, max_u * tc * 4)?;
        let ref_tks_dev = alloc_dev_bytes(&ctx, &stream, max_u * tc * 4)?;
        let ref_uc_dev = alloc_dev_bytes(&ctx, &stream, 4)?;

        let q_ids_dev = alloc_dev_bytes(&ctx, &stream, tc * tk * 4)?;
        let q_wts_dev = alloc_dev_bytes(&ctx, &stream, tc * tk * 4)?;
        let q_ssc_dev = alloc_dev_bytes(&ctx, &stream, tc * 4)?;
        let q_uid_dev = alloc_dev_bytes(&ctx, &stream, max_u * 4)?;
        let q_msk_dev = alloc_dev_bytes(&ctx, &stream, max_u * 4)?;
        let q_tw_dev = alloc_dev_bytes(&ctx, &stream, max_u * tc * 4)?;
        let q_tks_dev = alloc_dev_bytes(&ctx, &stream, max_u * tc * 4)?;
        let q_uc_dev = alloc_dev_bytes(&ctx, &stream, 4)?;

        let q1_ids_dev = alloc_dev_bytes(&ctx, &stream, tk * 4)?;
        let q1_wts_dev = alloc_dev_bytes(&ctx, &stream, tk * 4)?;
        let q1_ssc_dev = alloc_dev_bytes(&ctx, &stream, 4)?;
        let q1_uid_dev = alloc_dev_bytes(&ctx, &stream, max_u * 4)?;
        let q1_msk_dev = alloc_dev_bytes(&ctx, &stream, max_u * 4)?;
        let q1_tw_dev = alloc_dev_bytes(&ctx, &stream, max_u * 4)?;
        let q1_tks_dev = alloc_dev_bytes(&ctx, &stream, max_u * 4)?;
        let q1_uc_dev = alloc_dev_bytes(&ctx, &stream, 4)?;

        let mut xqp = xq_dev.dev_ptr();
        let mut shqp = sh_q_dev.dev_ptr();
        let mut rlqp = rlog_q_dev.dev_ptr();
        let mut ptmqp = ptm_q_dev.dev_ptr();
        let mut pt1qp = pt1_q_dev.dev_ptr();
        let mut r_idp = ref_ids_dev.dev_ptr();
        let mut r_wtp = ref_wts_dev.dev_ptr();
        let mut r_scp = ref_ssc_dev.dev_ptr();
        let mut r_uip = ref_uid_dev.dev_ptr();
        let mut r_mkp = ref_msk_dev.dev_ptr();
        let mut r_twp = ref_tw_dev.dev_ptr();
        let mut r_tkp = ref_tks_dev.dev_ptr();
        let mut r_ucp = ref_uc_dev.dev_ptr();

        let mut q_idp = q_ids_dev.dev_ptr();
        let mut q_wtp = q_wts_dev.dev_ptr();
        let mut q_scp = q_ssc_dev.dev_ptr();
        let mut q_uip = q_uid_dev.dev_ptr();
        let mut q_mkp = q_msk_dev.dev_ptr();
        let mut q_twp = q_tw_dev.dev_ptr();
        let mut q_tkp = q_tks_dev.dev_ptr();
        let mut q_ucp = q_uc_dev.dev_ptr();

        let mut q1_idp = q1_ids_dev.dev_ptr();
        let mut q1_wtp = q1_wts_dev.dev_ptr();
        let mut q1_scp = q1_ssc_dev.dev_ptr();
        let mut q1_uip = q1_uid_dev.dev_ptr();
        let mut q1_mkp = q1_msk_dev.dev_ptr();
        let mut q1_twp = q1_tw_dev.dev_ptr();
        let mut q1_tkp = q1_tks_dev.dev_ptr();
        let mut q1_ucp = q1_uc_dev.dev_ptr();

        let mut tc_u = tc as u32;
        let mut t1_u = 1u32;
        let mut ne_q = ne as u32;
        let mut tk_q = tk as u32;
        let mut hq_u = h_q as u32;
        let mut ksq_u = ks_q as u32;
        let mut norm_q = 1u32;

        let mut rt_q_p = [
            addr_of_mut!(rlqp).cast(),
            addr_of_mut!(xqp).cast(),
            addr_of_mut!(shqp).cast(),
            addr_of_mut!(r_idp).cast(),
            addr_of_mut!(r_wtp).cast(),
            addr_of_mut!(r_scp).cast(),
            addr_of_mut!(tc_u).cast(),
            addr_of_mut!(ne_q).cast(),
            addr_of_mut!(tk_q).cast(),
            addr_of_mut!(hq_u).cast(),
            addr_of_mut!(norm_q).cast(),
        ];
        let mut cmp_q_p = [
            addr_of_mut!(r_idp).cast(),
            addr_of_mut!(r_wtp).cast(),
            addr_of_mut!(r_uip).cast(),
            addr_of_mut!(r_mkp).cast(),
            addr_of_mut!(r_twp).cast(),
            addr_of_mut!(r_tkp).cast(),
            addr_of_mut!(r_ucp).cast(),
            addr_of_mut!(tc_u).cast(),
            addr_of_mut!(tk_q).cast(),
            addr_of_mut!(ne_q).cast(),
        ];
        let mut rc_q8_p = [
            addr_of_mut!(ptmqp).cast(),
            addr_of_mut!(xqp).cast(),
            addr_of_mut!(shqp).cast(),
            addr_of_mut!(q_idp).cast(),
            addr_of_mut!(q_wtp).cast(),
            addr_of_mut!(q_scp).cast(),
            addr_of_mut!(q_uip).cast(),
            addr_of_mut!(q_mkp).cast(),
            addr_of_mut!(q_twp).cast(),
            addr_of_mut!(q_tkp).cast(),
            addr_of_mut!(q_ucp).cast(),
            addr_of_mut!(tc_u).cast(),
            addr_of_mut!(ne_q).cast(),
            addr_of_mut!(tk_q).cast(),
            addr_of_mut!(hq_u).cast(),
            addr_of_mut!(ksq_u).cast(),
            addr_of_mut!(norm_q).cast(),
        ];
        let mut rc_q1_p = [
            addr_of_mut!(pt1qp).cast(),
            addr_of_mut!(xqp).cast(),
            addr_of_mut!(shqp).cast(),
            addr_of_mut!(q1_idp).cast(),
            addr_of_mut!(q1_wtp).cast(),
            addr_of_mut!(q1_scp).cast(),
            addr_of_mut!(q1_uip).cast(),
            addr_of_mut!(q1_mkp).cast(),
            addr_of_mut!(q1_twp).cast(),
            addr_of_mut!(q1_tkp).cast(),
            addr_of_mut!(q1_ucp).cast(),
            addr_of_mut!(t1_u).cast(),
            addr_of_mut!(ne_q).cast(),
            addr_of_mut!(tk_q).cast(),
            addr_of_mut!(hq_u).cast(),
            addr_of_mut!(ksq_u).cast(),
            addr_of_mut!(norm_q).cast(),
        ];

        // SAFETY: Reference and Qwen4-sized router buffers match [ks_q, tc, ne] and max_u.
        unsafe {
            kernels
                .moe_route_and_shared_gate
                .launch((tc_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut rt_q_p)
                .map_err(|e| e.to_string())?;
            kernels
                .moe_compact_unique
                .launch((1, 1, 1), (256, 1, 1), 0, &stream, false, &mut cmp_q_p)
                .map_err(|e| e.to_string())?;
            kernels
                .moe_reduce_route_compact_t8
                .launch((1, 1, 1), (256, 1, 1), 0, &stream, false, &mut rc_q8_p)
                .map_err(|e| e.to_string())?;
            kernels
                .moe_reduce_route_compact_t8
                .launch((1, 1, 1), (256, 1, 1), 0, &stream, false, &mut rc_q1_p)
                .map_err(|e| e.to_string())?;
        }

        let mut ref_ids = vec![0u32; tc * tk];
        let mut ref_wts = vec![0.0f32; tc * tk];
        let mut ref_ssc = vec![0.0f32; tc];
        let mut ref_uid = vec![0u32; max_u];
        let mut ref_msk = vec![0u32; max_u];
        let mut ref_tw = vec![0.0f32; max_u * tc];
        let mut ref_tks = vec![0u32; max_u * tc];
        let mut ref_uc = [0u32; 1];

        let mut q_ids = vec![0u32; tc * tk];
        let mut q_wts = vec![0.0f32; tc * tk];
        let mut q_ssc = vec![0.0f32; tc];
        let mut q_uid = vec![0u32; max_u];
        let mut q_msk = vec![0u32; max_u];
        let mut q_tw = vec![0.0f32; max_u * tc];
        let mut q_tks = vec![0u32; max_u * tc];
        let mut q_uc = [0u32; 1];

        let mut q1_ids = vec![0u32; tk];
        let mut q1_wts = vec![0.0f32; tk];
        let mut q1_ssc = [0.0f32; 1];

        ref_ids_dev.dtoh_async(&mut ref_ids, &stream).map_err(|e| e.to_string())?;
        ref_wts_dev.dtoh_async(&mut ref_wts, &stream).map_err(|e| e.to_string())?;
        ref_ssc_dev.dtoh_async(&mut ref_ssc, &stream).map_err(|e| e.to_string())?;
        ref_uid_dev.dtoh_async(&mut ref_uid, &stream).map_err(|e| e.to_string())?;
        ref_msk_dev.dtoh_async(&mut ref_msk, &stream).map_err(|e| e.to_string())?;
        ref_tw_dev.dtoh_async(&mut ref_tw, &stream).map_err(|e| e.to_string())?;
        ref_tks_dev.dtoh_async(&mut ref_tks, &stream).map_err(|e| e.to_string())?;
        ref_uc_dev.dtoh_async(&mut ref_uc, &stream).map_err(|e| e.to_string())?;

        q_ids_dev.dtoh_async(&mut q_ids, &stream).map_err(|e| e.to_string())?;
        q_wts_dev.dtoh_async(&mut q_wts, &stream).map_err(|e| e.to_string())?;
        q_ssc_dev.dtoh_async(&mut q_ssc, &stream).map_err(|e| e.to_string())?;
        q_uid_dev.dtoh_async(&mut q_uid, &stream).map_err(|e| e.to_string())?;
        q_msk_dev.dtoh_async(&mut q_msk, &stream).map_err(|e| e.to_string())?;
        q_tw_dev.dtoh_async(&mut q_tw, &stream).map_err(|e| e.to_string())?;
        q_tks_dev.dtoh_async(&mut q_tks, &stream).map_err(|e| e.to_string())?;
        q_uc_dev.dtoh_async(&mut q_uc, &stream).map_err(|e| e.to_string())?;

        q1_ids_dev.dtoh_async(&mut q1_ids, &stream).map_err(|e| e.to_string())?;
        q1_wts_dev.dtoh_async(&mut q1_wts, &stream).map_err(|e| e.to_string())?;
        q1_ssc_dev.dtoh_async(&mut q1_ssc, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        if q1_ids != q_ids[..tk] {
            return Err(format!("qwen4 t1 vs t8 topk_ids mismatch: {:?} vs {:?}", q1_ids, &q_ids[..tk]));
        }
        for k in 0..tk {
            if q1_wts[k].to_bits() != q_wts[k].to_bits() {
                return Err(format!("qwen4 t1 vs t8 topk_weights[{k}] bit mismatch"));
            }
        }
        if q1_ssc[0].to_bits() != q_ssc[0].to_bits() {
            return Err("qwen4 t1 vs t8 shared_scale bit mismatch".into());
        }
        if q_ids != ref_ids {
            return Err(format!("qwen4 router topk_ids mismatch: {q_ids:?} vs {ref_ids:?}"));
        }
        for i in 0..q_wts.len() {
            if (q_wts[i] - ref_wts[i]).abs() > 1e-5 {
                return Err(format!("qwen4 router topk_weights[{i}] err: {} vs {}", q_wts[i], ref_wts[i]));
            }
        }
        for t in 0..tc {
            if (q_ssc[t] - ref_ssc[t]).abs() > 1e-5 {
                return Err(format!("qwen4 router shared_scale[{t}] err: {} vs {}", q_ssc[t], ref_ssc[t]));
            }
        }
        if q_uc[0] != ref_uc[0] {
            return Err(format!("qwen4 router uniq_count mismatch: {} vs {}", q_uc[0], ref_uc[0]));
        }
        let uc_q = ref_uc[0] as usize;
        for u in 1..uc_q {
            if q_uid[u - 1] >= q_uid[u] {
                return Err(format!("qwen4 router uniq_ids not ascending: {:?}", &q_uid[..uc_q]));
            }
        }
        for u_ref in 0..uc_q {
            let eid = ref_uid[u_ref];
            let Some(u_got) = q_uid[..uc_q].iter().position(|&id| id == eid) else {
                return Err(format!("qwen4 router missing expert {eid}"));
            };
            if q_msk[u_got] != ref_msk[u_ref] {
                return Err(format!("qwen4 router mask mismatch eid={eid}: {:#x} vs {:#x}", q_msk[u_got], ref_msk[u_ref]));
            }
            for t in 0..tc {
                let active = ((ref_msk[u_ref] >> t) & 1) != 0;
                let gw = q_tw[u_got * tc + t];
                let rw = ref_tw[u_ref * tc + t];
                if !active {
                    if gw.to_bits() != 0 {
                        return Err(format!("qwen4 router inactive weight non-zero eid={eid} t={t}: {gw}"));
                    }
                } else {
                    if (gw - rw).abs() > 1e-5 {
                        return Err(format!("qwen4 router weight err eid={eid} t={t}: {gw} vs {rw}"));
                    }
                    if q_tks[u_got * tc + t] != ref_tks[u_ref * tc + t] {
                        return Err(format!("qwen4 router kslot mismatch eid={eid} t={t}"));
                    }
                }
            }
        }
    }

    // Fused moe_shared_gr_finalize_norm vs unfused moe_shared_and_gr_finalize + gr_norm_grouped + CPU FP64.
    for mt_k in [8usize, 4usize] {
        let mt = 4usize;
        let mh = 1024usize;
        let ms = 4usize;
        let msh = ms * mh;
        let y_acc_host = make_f32_vec(mt * mt_k * mh, 751 + mt_k as u64, 0.15);
        let sy_host = make_bf16_vec(mt * mh, 752 + mt_k as u64, 0.25);
        let ssc_host = make_f32_vec(mt, 753 + mt_k as u64, 0.5);
        let minj_host = make_f32_vec(mt * ms, 754 + mt_k as u64, 0.35);
        let mr_init = make_bf16_vec(mt * msh, 755 + mt_k as u64, 0.2);
        let mhcn_host = make_f32_vec(msh, 756 + mt_k as u64, 0.25);

        let y_acc_dev = upload_slice(&ctx, &stream, &y_acc_host).map_err(|e| e.to_string())?;
        let sy_dev = upload_slice(&ctx, &stream, &sy_host).map_err(|e| e.to_string())?;
        let ssc_dev = upload_slice(&ctx, &stream, &ssc_host).map_err(|e| e.to_string())?;
        let minj_dev = upload_slice(&ctx, &stream, &minj_host).map_err(|e| e.to_string())?;
        let mr_unf_dev = upload_slice(&ctx, &stream, &mr_init).map_err(|e| e.to_string())?;
        let mr_fus_dev = upload_slice(&ctx, &stream, &mr_init).map_err(|e| e.to_string())?;
        let mhcn_dev = upload_slice(&ctx, &stream, &mhcn_host).map_err(|e| e.to_string())?;
        let mxn_unf_dev = alloc_dev_bytes(&ctx, &stream, mt * msh * 2)?;
        let mxn_fus_dev = alloc_dev_bytes(&ctx, &stream, mt * msh * 2)?;

        let mut ru_p = mr_unf_dev.dev_ptr();
        let mut rf_p = mr_fus_dev.dev_ptr();
        let mut ya_p = y_acc_dev.dev_ptr();
        let mut sy_p = sy_dev.dev_ptr();
        let mut ssc_p = ssc_dev.dev_ptr();
        let mut inj_p = minj_dev.dev_ptr();
        let mut hcn_p = mhcn_dev.dev_ptr();
        let mut xnu_p = mxn_unf_dev.dev_ptr();
        let mut xnf_p = mxn_fus_dev.dev_ptr();
        let mut mt_u = mt as u32;
        let mut mh_u = mh as u32;
        let mut ms_u = ms as u32;
        let mut mtk_u = mt_k as u32;
        let mut mws_u = mh as u32;
        let mut m_add1 = 1.0f32;
        let mut m_eps = 1e-6f32;

        let mut unf_fin_p = [
            addr_of_mut!(ru_p).cast(),
            addr_of_mut!(ya_p).cast(),
            addr_of_mut!(sy_p).cast(),
            addr_of_mut!(ssc_p).cast(),
            addr_of_mut!(inj_p).cast(),
            addr_of_mut!(mt_u).cast(),
            addr_of_mut!(mh_u).cast(),
            addr_of_mut!(ms_u).cast(),
            addr_of_mut!(mtk_u).cast(),
        ];
        let mut unf_nm_p = [
            addr_of_mut!(ru_p).cast(),
            addr_of_mut!(hcn_p).cast(),
            addr_of_mut!(xnu_p).cast(),
            addr_of_mut!(mt_u).cast(),
            addr_of_mut!(mh_u).cast(),
            addr_of_mut!(ms_u).cast(),
            addr_of_mut!(mws_u).cast(),
            addr_of_mut!(m_add1).cast(),
            addr_of_mut!(m_eps).cast(),
        ];
        let mut fus_fin_p = [
            addr_of_mut!(rf_p).cast(),
            addr_of_mut!(ya_p).cast(),
            addr_of_mut!(sy_p).cast(),
            addr_of_mut!(ssc_p).cast(),
            addr_of_mut!(inj_p).cast(),
            addr_of_mut!(hcn_p).cast(),
            addr_of_mut!(xnf_p).cast(),
            addr_of_mut!(mt_u).cast(),
            addr_of_mut!(mh_u).cast(),
            addr_of_mut!(ms_u).cast(),
            addr_of_mut!(mtk_u).cast(),
            addr_of_mut!(mws_u).cast(),
            addr_of_mut!(m_add1).cast(),
            addr_of_mut!(m_eps).cast(),
        ];
        // SAFETY: Buffers sized to [mt, mt_k, mh] and [mt, ms, mh] for fused vs unfused finalize+norm.
        unsafe {
            kernels
                .moe_shared_and_gr_finalize
                .launch((mh_u.div_ceil(256), mt_u, 1), (256, 1, 1), 0, &stream, false, &mut unf_fin_p)
                .map_err(|e| e.to_string())?;
            kernels
                .gr_norm_grouped
                .launch((mt_u * ms_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut unf_nm_p)
                .map_err(|e| e.to_string())?;
            kernels
                .moe_shared_gr_finalize_norm
                .launch((mt_u * ms_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut fus_fin_p)
                .map_err(|e| e.to_string())?;
        }

        let mut mr_unf_h = vec![0u16; mt * msh];
        let mut mr_fus_h = vec![0u16; mt * msh];
        let mut mxn_unf_h = vec![0u16; mt * msh];
        let mut mxn_fus_h = vec![0u16; mt * msh];
        mr_unf_dev.dtoh_async(&mut mr_unf_h, &stream).map_err(|e| e.to_string())?;
        mr_fus_dev.dtoh_async(&mut mr_fus_h, &stream).map_err(|e| e.to_string())?;
        mxn_unf_dev.dtoh_async(&mut mxn_unf_h, &stream).map_err(|e| e.to_string())?;
        mxn_fus_dev.dtoh_async(&mut mxn_fus_h, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        for t in 0..mt {
            let mut tot_d = vec![0.0f64; mh];
            let sg = ssc_host[t] as f64;
            for d in 0..mh {
                let mut acc = 0.0f64;
                for k in 0..mt_k {
                    acc += y_acc_host[(t * mt_k + k) * mh + d] as f64;
                }
                let sf = bf16_bits_to_f32(sy_host[t * mh + d]) as f64;
                tot_d[d] = sg * sf + acc;
            }
            for s in 0..ms {
                let g = minj_host[t * ms + s] as f64;
                let mut r_ref = vec![0.0f64; mh];
                let mut sq = 0.0f64;
                for d in 0..mh {
                    let idx = (t * ms + s) * mh + d;
                    let r_old = bf16_bits_to_f32(mr_init[idx]) as f64;
                    let rn = g * tot_d[d] + r_old;
                    r_ref[d] = rn;
                    sq += rn * rn;
                    let rf = bf16_bits_to_f32(mr_fus_h[idx]) as f64;
                    let ru = bf16_bits_to_f32(mr_unf_h[idx]) as f64;
                    if (rf - rn).abs() > 2e-2 || (rf - ru).abs() > 1e-2 {
                        return Err(format!(
                            "moe_shared_gr_finalize_norm R err tk={mt_k} ({t},{s},{d}): fused={rf} unfused={ru} ref={rn}"
                        ));
                    }
                }
                let rms_inv = 1.0 / (sq / (mh as f64) + m_eps as f64).sqrt();
                for d in 0..mh {
                    let idx = (t * ms + s) * mh + d;
                    let xn_ref = r_ref[d] * rms_inv * ((mhcn_host[s * mh + d] as f64) + m_add1 as f64);
                    let xf = bf16_bits_to_f32(mxn_fus_h[idx]) as f64;
                    let xu = bf16_bits_to_f32(mxn_unf_h[idx]) as f64;
                    if (xf - xn_ref).abs() > 3e-2 || (xf - xu).abs() > 2e-2 {
                        return Err(format!(
                            "moe_shared_gr_finalize_norm xn err tk={mt_k} ({t},{s},{d}): fused={xf} unfused={xu} ref={xn_ref}"
                        ));
                    }
                }
            }
        }
    }

    Ok(())
}

fn cell_hypercone_exact() -> Result<(), String> {
    let (ctx, stream, _target, kernels) = init_ptx_context()?;
    let vocab_size = 4096usize;
    let h_dim = 512usize;
    let n_hot = 256usize;
    let n_cones = 64usize;
    let t_count = 16usize;

    let protos = make_f32_vec(n_cones * h_dim, 801, 0.25);
    let mut lm_bf16 = Vec::with_capacity(vocab_size * h_dim);
    for r in 0..vocab_size {
        let c = r % n_cones;
        let jitter = make_f32_vec(h_dim, 8000 + r as u64, 0.015);
        for d in 0..h_dim {
            lm_bf16.push(f32_to_bf16_bits(protos[c * h_dim + d] + jitter[d]));
        }
    }
    // Construct 16 hidden states near distinct rows across clusters to exercise high cone pruning.
    let mut h_bf16 = Vec::with_capacity(t_count * h_dim);
    for t in 0..t_count {
        let target_row = (t * 251 + 37) % vocab_size;
        let noise = make_bf16_vec(h_dim, 810 + t as u64, 0.005);
        for d in 0..h_dim {
            let v = bf16_bits_to_f32(lm_bf16[target_row * h_dim + d]) + bf16_bits_to_f32(noise[d]);
            h_bf16.push(f32_to_bf16_bits(v));
        }
    }

    let hot_ids = build_hot_vocab_ids(vocab_size, n_hot, &[0, 1]);
    let hc_idx = HyperConeIndex::build_from_bf16_rows(vocab_size, h_dim, &lm_bf16, hot_ids, n_cones)
        .map_err(|e| e.to_string())?;
    let hc_bounds = hc_idx
        .compute_bounds_cpu_bf16(&lm_bf16)
        .map_err(|e| e.to_string())?;
    let centroids_bf16: Vec<u16> = hc_bounds
        .cone_centroids
        .iter()
        .map(|&v| f32_to_bf16_bits(v))
        .collect();
    let cluster_size = hc_idx.cone_counts.iter().copied().max().unwrap_or(1).max(1);

    let lm_dev = upload_slice(&ctx, &stream, &lm_bf16).map_err(|e| e.to_string())?;
    let h_dev = upload_slice(&ctx, &stream, &h_bf16).map_err(|e| e.to_string())?;
    let rad_signs = upload_slice(&ctx, &stream, &build_rademacher_signs(h_dim))
        .map_err(|e| e.to_string())?;
    let hot_dev = upload_slice(&ctx, &stream, &hc_idx.hot_ids).map_err(|e| e.to_string())?;
    let cen_dev = upload_slice(&ctx, &stream, &centroids_bf16).map_err(|e| e.to_string())?;
    let rball_dev = upload_slice(&ctx, &stream, &hc_bounds.r_ball).map_err(|e| e.to_string())?;
    let invmu_dev = upload_slice(&ctx, &stream, &hc_bounds.inv_mu_norm).map_err(|e| e.to_string())?;
    let cmin_dev = upload_slice(&ctx, &stream, &hc_bounds.c_min).map_err(|e| e.to_string())?;
    let cmax_dev = upload_slice(&ctx, &stream, &hc_bounds.c_max).map_err(|e| e.to_string())?;
    let rperp_dev = upload_slice(&ctx, &stream, &hc_bounds.r_perp_max).map_err(|e| e.to_string())?;
    let cst_dev = upload_slice(&ctx, &stream, &hc_idx.cone_starts).map_err(|e| e.to_string())?;
    let cln_dev = upload_slice(&ctx, &stream, &hc_idx.cone_counts).map_err(|e| e.to_string())?;
    let sid_dev = upload_slice(&ctx, &stream, &hc_idx.cone_cold_ids).map_err(|e| e.to_string())?;

    let hnorm_dev = alloc_dev_bytes(&ctx, &stream, t_count * 4)?;
    let hsketch_dev = alloc_dev_bytes(&ctx, &stream, t_count * 16 * 4)?;
    let best_hc_dev = alloc_dev_bytes(&ctx, &stream, t_count * 8)?;
    let best_full_dev = alloc_dev_bytes(&ctx, &stream, t_count * 8)?;
    let sclu_dev = alloc_dev_bytes(&ctx, &stream, t_count * n_cones * 4)?;
    let scnt_dev = alloc_dev_bytes(&ctx, &stream, t_count * 4)?;
    let out_hc_dev = alloc_dev_bytes(&ctx, &stream, t_count * 4)?;
    let out_full_dev = alloc_dev_bytes(&ctx, &stream, t_count * 4)?;

    let mut hp = h_dev.dev_ptr();
    let mut lmp = lm_dev.dev_ptr();
    let mut bp_full = best_full_dev.dev_ptr();
    let mut bp_hc = best_hc_dev.dev_ptr();
    let mut scnt_p = scnt_dev.dev_ptr();
    let mut t_u = t_count as u32;
    let mut v_u = vocab_size as u32;
    let mut h_u = h_dim as u32;
    let mut n_hot_u = hc_idx.hot_ids.len() as u32;
    let mut n_clu_u = hc_idx.num_cones as u32;
    let mut cs_u = cluster_size;

    let mut init_f = [
        addr_of_mut!(bp_full).cast(),
        addr_of_mut!(scnt_p).cast(),
        addr_of_mut!(t_u).cast(),
    ];
    let mut init_h = [
        addr_of_mut!(bp_hc).cast(),
        addr_of_mut!(scnt_p).cast(),
        addr_of_mut!(t_u).cast(),
    ];
    // SAFETY: Buffers sized >= t_count elements.
    unsafe {
        kernels
            .hypercone_init_best
            .launch((1, 1, 1), (64, 1, 1), 0, &stream, false, &mut init_f)
            .map_err(|e| e.to_string())?;
        kernels
            .hypercone_init_best
            .launch((1, 1, 1), (64, 1, 1), 0, &stream, false, &mut init_h)
            .map_err(|e| e.to_string())?;
    }

    let mut full_p = [
        addr_of_mut!(hp).cast(),
        addr_of_mut!(lmp).cast(),
        addr_of_mut!(bp_full).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(v_u).cast(),
        addr_of_mut!(h_u).cast(),
    ];
    // SAFETY: TensorCone-MMA lm_head_full_argmax_bf16 stages zero-padded CHUNK_T=8 hidden rows in dynamic SMEM.
    let full_n_parts = v_u.div_ceil(4).min(64);
    let full_smem = 8 * h_u * 2;
    unsafe {
        kernels
            .lm_head_full_argmax_bf16
            .launch((full_n_parts, t_u.div_ceil(8), 1), (128, 1, 1), full_smem, &stream, false, &mut full_p)
            .map_err(|e| e.to_string())?;
    }

    let mut rdp = rad_signs.dev_ptr();
    let mut hnp = hnorm_dev.dev_ptr();
    let mut hsp = hsketch_dev.dev_ptr();
    let mut sk_p = [
        addr_of_mut!(hp).cast(),
        addr_of_mut!(rdp).cast(),
        addr_of_mut!(hnp).cast(),
        addr_of_mut!(hsp).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(h_u).cast(),
    ];
    let mut hotp = hot_dev.dev_ptr();
    let mut hot_p = [
        addr_of_mut!(hp).cast(),
        addr_of_mut!(lmp).cast(),
        addr_of_mut!(hotp).cast(),
        addr_of_mut!(bp_hc).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(n_hot_u).cast(),
        addr_of_mut!(h_u).cast(),
    ];
    let mut cenp = cen_dev.dev_ptr();
    let mut rbp = rball_dev.dev_ptr();
    let mut imp = invmu_dev.dev_ptr();
    let mut cminp = cmin_dev.dev_ptr();
    let mut cmaxp = cmax_dev.dev_ptr();
    let mut rpp = rperp_dev.dev_ptr();
    let mut sclup = sclu_dev.dev_ptr();
    let mut scr_p = [
        addr_of_mut!(hp).cast(),
        addr_of_mut!(hnp).cast(),
        addr_of_mut!(cenp).cast(),
        addr_of_mut!(rbp).cast(),
        addr_of_mut!(imp).cast(),
        addr_of_mut!(cminp).cast(),
        addr_of_mut!(cmaxp).cast(),
        addr_of_mut!(rpp).cast(),
        addr_of_mut!(bp_hc).cast(),
        addr_of_mut!(sclup).cast(),
        addr_of_mut!(scnt_p).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(n_clu_u).cast(),
        addr_of_mut!(h_u).cast(),
    ];
    let mut cstp = cst_dev.dev_ptr();
    let mut clnp = cln_dev.dev_ptr();
    let mut sidp = sid_dev.dev_ptr();
    let mut ev_p = [
        addr_of_mut!(hp).cast(),
        addr_of_mut!(lmp).cast(),
        addr_of_mut!(sclup).cast(),
        addr_of_mut!(scnt_p).cast(),
        addr_of_mut!(cstp).cast(),
        addr_of_mut!(clnp).cast(),
        addr_of_mut!(sidp).cast(),
        addr_of_mut!(bp_hc).cast(),
        addr_of_mut!(t_u).cast(),
        addr_of_mut!(n_clu_u).cast(),
        addr_of_mut!(cs_u).cast(),
        addr_of_mut!(h_u).cast(),
    ];
    let mut ohp = out_hc_dev.dev_ptr();
    let mut ofp = out_full_dev.dev_ptr();
    let mut up_hc = [
        addr_of_mut!(bp_hc).cast(),
        addr_of_mut!(ohp).cast(),
        addr_of_mut!(t_u).cast(),
    ];
    let mut up_f = [
        addr_of_mut!(bp_full).cast(),
        addr_of_mut!(ofp).cast(),
        addr_of_mut!(t_u).cast(),
    ];

    // SAFETY: HyperCone buffers and grid shapes match precomputed cone index bounds.
    unsafe {
        kernels
            .hypercone_sketch_and_norm
            .launch((t_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut sk_p)
            .map_err(|e| e.to_string())?;
        kernels
            .hypercone_hot_bf16
            .launch((n_hot_u.div_ceil(4), t_u, 1), (128, 1, 1), 0, &stream, false, &mut hot_p)
            .map_err(|e| e.to_string())?;
        kernels
            .hypercone_screen_cones
            .launch((n_clu_u, t_u, 1), (128, 1, 1), 0, &stream, false, &mut scr_p)
            .map_err(|e| e.to_string())?;
        kernels
            .hypercone_eval_surviving_bf16
            .launch(((n_clu_u * cs_u).div_ceil(4), t_u, 1), (128, 1, 1), 0, &stream, false, &mut ev_p)
            .map_err(|e| e.to_string())?;
        kernels
            .lm_head_unpack_argmax
            .launch((1, 1, 1), (64, 1, 1), 0, &stream, false, &mut up_hc)
            .map_err(|e| e.to_string())?;
        kernels
            .lm_head_unpack_argmax
            .launch((1, 1, 1), (64, 1, 1), 0, &stream, false, &mut up_f)
            .map_err(|e| e.to_string())?;
    }

    let mut tok_hc = vec![0u32; t_count];
    let mut tok_full = vec![0u32; t_count];
    let mut surv = vec![0u32; t_count];
    out_hc_dev.dtoh_async(&mut tok_hc, &stream).map_err(|e| e.to_string())?;
    out_full_dev.dtoh_async(&mut tok_full, &stream).map_err(|e| e.to_string())?;
    scnt_dev.dtoh_async(&mut surv, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;

    if tok_hc != tok_full {
        return Err(format!("HyperCone != full argmax: {tok_hc:?} vs {tok_full:?}"));
    }
    let avg_surv_frac = (surv.iter().sum::<u32>() as f64) / ((t_count * n_cones) as f64);
    if avg_surv_frac >= 0.5 {
        return Err(format!("HyperCone pruning insufficient: {avg_surv_frac:.3}"));
    }

    // Verify batched T=8 Tensor Core Cauchy-Schwarz BF16 screener: residual L2, peaked, near-tie, and forced overflow.
    let mut g_scratch = GpuQuantScratch::new(&ctx, vocab_size * h_dim).map_err(|e| e.to_string())?;
    let shadow = quantize_bf16_matrix_gpu(
        &ctx,
        &stream,
        &kernels,
        &mut g_scratch,
        &lm_bf16,
        vocab_size,
        h_dim,
        DenseQuantMode::Nvfp4NoHad,
    )
    .map_err(|e| e.to_string())?;
    let QuantLinear::Nvfp4 {
        packed: sh_p,
        scales: sh_s,
        scale2: sh_s2,
        ..
    } = shadow
    else {
        return Err("expected Nvfp4NoHad shadow".into());
    };
    let res_dev = alloc_dev_bytes(&ctx, &stream, vocab_size * 4)?;
    let mut shp = sh_p.dev_ptr();
    let mut shs = sh_s.dev_ptr();
    let mut sh2 = sh_s2.dev_ptr();
    let mut rp = res_dev.dev_ptr();
    let mut res_p = [
        addr_of_mut!(lmp).cast(),
        addr_of_mut!(shp).cast(),
        addr_of_mut!(shs).cast(),
        addr_of_mut!(sh2).cast(),
        addr_of_mut!(rp).cast(),
        addr_of_mut!(v_u).cast(),
        addr_of_mut!(h_u).cast(),
    ];
    let surv_ids_dev = alloc_dev_bytes(&ctx, &stream, 8 * 8192 * 4)?;
    let best_cs_dev = alloc_dev_bytes(&ctx, &stream, 8 * 8)?;
    let out_cs_dev = alloc_dev_bytes(&ctx, &stream, 8 * 4)?;
    let mut t8_u = 8u32;
    let mut bp_cs = best_cs_dev.dev_ptr();
    let mut ocp = out_cs_dev.dev_ptr();
    let mut sid_cs = surv_ids_dev.dev_ptr();
    // SAFETY: Buffers sized for vocab_size residual_l2 and T=8 screened verification.
    unsafe {
        kernels
            .lm_head_residual_l2_nvfp4
            .launch((v_u.div_ceil(4), 1, 1), (128, 1, 1), 0, &stream, false, &mut res_p)
            .map_err(|e| e.to_string())?;
    }

    for &(case_name, max_surv_val) in &[("peaked_t8", 8192u32), ("overflow_t8", 4u32)] {
        let mut init_cs = [
            addr_of_mut!(bp_cs).cast(),
            addr_of_mut!(scnt_p).cast(),
            addr_of_mut!(t8_u).cast(),
        ];
        let mut nh_p = [
            addr_of_mut!(hp).cast(),
            addr_of_mut!(lmp).cast(),
            addr_of_mut!(hotp).cast(),
            addr_of_mut!(hnp).cast(),
            addr_of_mut!(bp_cs).cast(),
            addr_of_mut!(t8_u).cast(),
            addr_of_mut!(n_hot_u).cast(),
            addr_of_mut!(h_u).cast(),
        ];
        let mut max_s_u = max_surv_val;
        let mut scr_cs = [
            addr_of_mut!(hp).cast(),
            addr_of_mut!(hnp).cast(),
            addr_of_mut!(shp).cast(),
            addr_of_mut!(shs).cast(),
            addr_of_mut!(sh2).cast(),
            addr_of_mut!(rp).cast(),
            addr_of_mut!(bp_cs).cast(),
            addr_of_mut!(sid_cs).cast(),
            addr_of_mut!(scnt_p).cast(),
            addr_of_mut!(t8_u).cast(),
            addr_of_mut!(v_u).cast(),
            addr_of_mut!(h_u).cast(),
            addr_of_mut!(max_s_u).cast(),
        ];
        let mut ver_cs = [
            addr_of_mut!(hp).cast(),
            addr_of_mut!(lmp).cast(),
            addr_of_mut!(sid_cs).cast(),
            addr_of_mut!(scnt_p).cast(),
            addr_of_mut!(bp_cs).cast(),
            addr_of_mut!(t8_u).cast(),
            addr_of_mut!(v_u).cast(),
            addr_of_mut!(h_u).cast(),
            addr_of_mut!(max_s_u).cast(),
        ];
        let mut up_cs = [
            addr_of_mut!(bp_cs).cast(),
            addr_of_mut!(ocp).cast(),
            addr_of_mut!(t8_u).cast(),
        ];
        // SAFETY: Screened MMA T=8 kernel sequence matches buffer capacities and SMEM budgets.
        unsafe {
            kernels
                .hypercone_init_best
                .launch((1, 1, 1), (64, 1, 1), 0, &stream, false, &mut init_cs)
                .map_err(|e| e.to_string())?;
            kernels
                .lm_head_norm_and_hot_bf16
                .launch((64, 1, 1), (128, 1, 1), 8 * h_u * 2, &stream, false, &mut nh_p)
                .map_err(|e| e.to_string())?;
            kernels
                .lm_head_screen_nvfp4_exact
                .launch((64, 1, 1), (256, 1, 1), 8 * (h_u + 8) * 2, &stream, false, &mut scr_cs)
                .map_err(|e| e.to_string())?;
            kernels
                .lm_head_verify_surviving_bf16
                .launch((64, t8_u, 1), (128, 1, 1), 0, &stream, false, &mut ver_cs)
                .map_err(|e| e.to_string())?;
            kernels
                .lm_head_unpack_argmax
                .launch((1, 1, 1), (64, 1, 1), 0, &stream, false, &mut up_cs)
                .map_err(|e| e.to_string())?;
        }
        let mut tok_cs = vec![0u32; 8];
        out_cs_dev.dtoh_async(&mut tok_cs, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;
        if tok_cs[..] != tok_full[..8] {
            return Err(format!("Cauchy-Schwarz ({case_name}) != full: {tok_cs:?} vs {:?}", &tok_full[..8]));
        }
    }

    // Near-tie verification: clone winning row 200 to row 201 and nudge one dim slightly above row 200.
    let mut lm_tie = lm_bf16.clone();
    for d in 0..h_dim {
        lm_tie[201 * h_dim + d] = lm_tie[200 * h_dim + d];
    }
    let mut h_tie = vec![0u16; h_dim];
    for d in 0..h_dim {
        h_tie[d] = lm_tie[200 * h_dim + d];
    }
    let nudge = bf16_bits_to_f32(lm_tie[201 * h_dim]) + 0.02f32.copysign(bf16_bits_to_f32(h_tie[0]));
    lm_tie[201 * h_dim] = f32_to_bf16_bits(nudge);
    let cpu_best_tie = (0..vocab_size)
        .map(|r| {
            let dot: f64 = (0..h_dim)
                .map(|d| (bf16_bits_to_f32(lm_tie[r * h_dim + d]) as f64) * (bf16_bits_to_f32(h_tie[d]) as f64))
                .sum();
            (r as u32, dot)
        })
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .expect("non-empty")
        .0;

    let lmt_dev = upload_slice(&ctx, &stream, &lm_tie).map_err(|e| e.to_string())?;
    let ht_dev = upload_slice(&ctx, &stream, &h_tie).map_err(|e| e.to_string())?;
    let sht = quantize_bf16_matrix_gpu(
        &ctx,
        &stream,
        &kernels,
        &mut g_scratch,
        &lm_tie,
        vocab_size,
        h_dim,
        DenseQuantMode::Nvfp4NoHad,
    )
    .map_err(|e| e.to_string())?;
    let QuantLinear::Nvfp4 { packed: stp, scales: sts, scale2: st2, .. } = sht else {
        return Err("expected tie shadow".into());
    };
    let mut t1_u = 1u32;
    let mut lmtp = lmt_dev.dev_ptr();
    let mut htp = ht_dev.dev_ptr();
    let mut stpp = stp.dev_ptr();
    let mut stsp = sts.dev_ptr();
    let mut st2p = st2.dev_ptr();
    let mut max_s_tie = 8192u32;
    let mut res_t = [addr_of_mut!(lmtp).cast(), addr_of_mut!(stpp).cast(), addr_of_mut!(stsp).cast(), addr_of_mut!(st2p).cast(), addr_of_mut!(rp).cast(), addr_of_mut!(v_u).cast(), addr_of_mut!(h_u).cast()];
    let mut init_t = [addr_of_mut!(bp_cs).cast(), addr_of_mut!(scnt_p).cast(), addr_of_mut!(t1_u).cast()];
    let mut nh_t = [addr_of_mut!(htp).cast(), addr_of_mut!(lmtp).cast(), addr_of_mut!(hotp).cast(), addr_of_mut!(hnp).cast(), addr_of_mut!(bp_cs).cast(), addr_of_mut!(t1_u).cast(), addr_of_mut!(n_hot_u).cast(), addr_of_mut!(h_u).cast()];
    let mut scr_t = [addr_of_mut!(htp).cast(), addr_of_mut!(hnp).cast(), addr_of_mut!(stpp).cast(), addr_of_mut!(stsp).cast(), addr_of_mut!(st2p).cast(), addr_of_mut!(rp).cast(), addr_of_mut!(bp_cs).cast(), addr_of_mut!(sid_cs).cast(), addr_of_mut!(scnt_p).cast(), addr_of_mut!(t1_u).cast(), addr_of_mut!(v_u).cast(), addr_of_mut!(h_u).cast(), addr_of_mut!(max_s_tie).cast()];
    let mut ver_t = [addr_of_mut!(htp).cast(), addr_of_mut!(lmtp).cast(), addr_of_mut!(sid_cs).cast(), addr_of_mut!(scnt_p).cast(), addr_of_mut!(bp_cs).cast(), addr_of_mut!(t1_u).cast(), addr_of_mut!(v_u).cast(), addr_of_mut!(h_u).cast(), addr_of_mut!(max_s_tie).cast()];
    let mut up_t = [addr_of_mut!(bp_cs).cast(), addr_of_mut!(ocp).cast(), addr_of_mut!(t1_u).cast()];
    // SAFETY: Near-tie buffers sized identically to vocab_size x h_dim above.
    unsafe {
        kernels.lm_head_residual_l2_nvfp4.launch((v_u.div_ceil(4), 1, 1), (128, 1, 1), 0, &stream, false, &mut res_t).map_err(|e| e.to_string())?;
        kernels.hypercone_init_best.launch((1, 1, 1), (64, 1, 1), 0, &stream, false, &mut init_t).map_err(|e| e.to_string())?;
        kernels.lm_head_norm_and_hot_bf16.launch((64, 1, 1), (128, 1, 1), h_u * 2, &stream, false, &mut nh_t).map_err(|e| e.to_string())?;
        kernels.lm_head_screen_nvfp4_exact.launch((64, 1, 1), (256, 1, 1), (h_u + 8) * 2, &stream, false, &mut scr_t).map_err(|e| e.to_string())?;
        kernels.lm_head_verify_surviving_bf16.launch((64, 1, 1), (128, 1, 1), 0, &stream, false, &mut ver_t).map_err(|e| e.to_string())?;
        kernels.lm_head_unpack_argmax.launch((1, 1, 1), (64, 1, 1), 0, &stream, false, &mut up_t).map_err(|e| e.to_string())?;
    }
    let mut tok_tie = vec![0u32; 1];
    out_cs_dev.dtoh_async(&mut tok_tie, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;
    if tok_tie[0] != cpu_best_tie {
        return Err(format!("Cauchy-Schwarz near-tie mismatch: got {} != cpu {cpu_best_tie}", tok_tie[0]));
    }
    // SAFETY: Streaming T=1 near-tie verification uses 80 B/blk32 dynamic SMEM across 8 warps.
    unsafe {
        kernels.hypercone_init_best.launch((1, 1, 1), (64, 1, 1), 0, &stream, false, &mut init_t).map_err(|e| e.to_string())?;
        kernels.lm_head_norm_and_hot_bf16.launch((64, 1, 1), (128, 1, 1), h_u * 2, &stream, false, &mut nh_t).map_err(|e| e.to_string())?;
        kernels.lm_head_screen_nvfp4_exact_t1.launch((64, 1, 1), (256, 1, 1), h_u.div_ceil(32) * 80, &stream, false, &mut scr_t).map_err(|e| e.to_string())?;
        kernels.lm_head_verify_surviving_bf16.launch((64, 1, 1), (128, 1, 1), 0, &stream, false, &mut ver_t).map_err(|e| e.to_string())?;
        kernels.lm_head_unpack_argmax.launch((1, 1, 1), (64, 1, 1), 0, &stream, false, &mut up_t).map_err(|e| e.to_string())?;
    }
    let mut tok_tie_t1 = vec![0u32; 1];
    out_cs_dev.dtoh_async(&mut tok_tie_t1, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;
    if tok_tie_t1[0] != cpu_best_tie {
        return Err(format!("Cauchy-Schwarz T=1 near-tie mismatch: got {} != cpu {cpu_best_tie}", tok_tie_t1[0]));
    }

    // Full logit extraction parity: lm_head_logits_bf16 and lm_head_logits_nvfp4 vs CPU FP64 dot(h, w).
    {
        let tl = 4usize;
        let mut tl_u = tl as u32;
        let logits_bf16_dev = alloc_dev_bytes(&ctx, &stream, tl * vocab_size * 4)?;
        let logits_nvfp4_dev = alloc_dev_bytes(&ctx, &stream, tl * vocab_size * 4)?;

        let mut ts_host = [0.0f32; 1];
        let mut sh_p_host = vec![0u8; sh_p.bytes];
        let mut sh_s_host = vec![0u8; sh_s.bytes];
        sh_s2.dtoh_async(&mut ts_host, &stream).map_err(|e| e.to_string())?;
        sh_p.dtoh_async(&mut sh_p_host, &stream).map_err(|e| e.to_string())?;
        sh_s.dtoh_async(&mut sh_s_host, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;
        let mut tensor_scale = ts_host[0];

        let mut lbf_p = logits_bf16_dev.dev_ptr();
        let mut lnv_p = logits_nvfp4_dev.dev_ptr();
        let mut bf_logit_p = [
            addr_of_mut!(hp).cast(),
            addr_of_mut!(lmp).cast(),
            addr_of_mut!(lbf_p).cast(),
            addr_of_mut!(tl_u).cast(),
            addr_of_mut!(v_u).cast(),
            addr_of_mut!(h_u).cast(),
        ];
        let mut nv_logit_p = [
            addr_of_mut!(hp).cast(),
            addr_of_mut!(shp).cast(),
            addr_of_mut!(shs).cast(),
            addr_of_mut!(tensor_scale).cast(),
            addr_of_mut!(lnv_p).cast(),
            addr_of_mut!(tl_u).cast(),
            addr_of_mut!(v_u).cast(),
            addr_of_mut!(h_u).cast(),
        ];
        // SAFETY: Output logit buffers sized for [tl, vocab_size] f32 elements.
        unsafe {
            kernels
                .lm_head_logits_bf16
                .launch((v_u.div_ceil(4), tl_u, 1), (128, 1, 1), 0, &stream, false, &mut bf_logit_p)
                .map_err(|e| e.to_string())?;
            kernels
                .lm_head_logits_nvfp4
                .launch((v_u.div_ceil(4), tl_u, 1), (128, 1, 1), 0, &stream, false, &mut nv_logit_p)
                .map_err(|e| e.to_string())?;
        }

        let mut logits_bf16_h = vec![0.0f32; tl * vocab_size];
        let mut logits_nvfp4_h = vec![0.0f32; tl * vocab_size];
        logits_bf16_dev.dtoh_async(&mut logits_bf16_h, &stream).map_err(|e| e.to_string())?;
        logits_nvfp4_dev.dtoh_async(&mut logits_nvfp4_h, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        let mut row_nv = vec![0.0f32; h_dim];
        let mut cpu_bf_best = vec![(0u32, f64::NEG_INFINITY); tl];
        let mut gpu_bf_best = vec![(0u32, f64::NEG_INFINITY); tl];
        let mut cpu_nv_best = vec![(0u32, f64::NEG_INFINITY); tl];
        let mut gpu_nv_best = vec![(0u32, f64::NEG_INFINITY); tl];
        let mut gpu_nv_all = vec![vec![0.0f64; vocab_size]; tl];
        let mut cpu_nv_all = vec![vec![0.0f64; vocab_size]; tl];

        for v in 0..vocab_size {
            dequant_nvfp4_row_f32(
                &sh_p_host[v * (h_dim / 2)..(v + 1) * (h_dim / 2)],
                &sh_s_host[v * (h_dim / 16)..(v + 1) * (h_dim / 16)],
                tensor_scale,
                h_dim,
                &mut row_nv,
            );
            for t in 0..tl {
                let mut dot_bf = 0.0f64;
                let mut dot_nv = 0.0f64;
                for d in 0..h_dim {
                    let hv = bf16_bits_to_f32(h_bf16[t * h_dim + d]) as f64;
                    dot_bf += hv * (bf16_bits_to_f32(lm_bf16[v * h_dim + d]) as f64);
                    dot_nv += hv * (row_nv[d] as f64);
                }
                let got_bf = logits_bf16_h[t * vocab_size + v] as f64;
                if !got_bf.is_finite() || (got_bf - dot_bf).abs() > 5e-3 {
                    return Err(format!(
                        "lm_head_logits_bf16 err ({t},{v}): got={got_bf} ref={dot_bf}"
                    ));
                }
                let got_nv = logits_nvfp4_h[t * vocab_size + v] as f64;
                if !got_nv.is_finite() || (got_nv - dot_nv).abs() > 1e-2 {
                    return Err(format!(
                        "lm_head_logits_nvfp4 err ({t},{v}): got={got_nv} ref={dot_nv}"
                    ));
                }
                gpu_nv_all[t][v] = got_nv;
                cpu_nv_all[t][v] = dot_nv;
                let vu = v as u32;
                if dot_bf > cpu_bf_best[t].1 {
                    cpu_bf_best[t] = (vu, dot_bf);
                }
                if got_bf > gpu_bf_best[t].1 {
                    gpu_bf_best[t] = (vu, got_bf);
                }
                if dot_nv > cpu_nv_best[t].1 {
                    cpu_nv_best[t] = (vu, dot_nv);
                }
                if got_nv > gpu_nv_best[t].1 {
                    gpu_nv_best[t] = (vu, got_nv);
                }
            }
        }
        for t in 0..tl {
            if gpu_bf_best[t].0 != cpu_bf_best[t].0 || gpu_bf_best[t].0 != tok_full[t] {
                return Err(format!(
                    "lm_head_logits_bf16 argmax mismatch t={t}: gpu={} cpu={} full={}",
                    gpu_bf_best[t].0, cpu_bf_best[t].0, tok_full[t]
                ));
            }
            if gpu_nv_best[t].0 != cpu_nv_best[t].0 {
                return Err(format!(
                    "lm_head_logits_nvfp4 argmax mismatch t={t}: gpu={} cpu={}",
                    gpu_nv_best[t].0, cpu_nv_best[t].0
                ));
            }
            let cos = cosine_f64(&gpu_nv_all[t], &cpu_nv_all[t]);
            if cos < 0.99999 {
                return Err(format!("lm_head_logits_nvfp4 cosine {cos:.6} < 0.99999 at t={t}"));
            }
        }
    }
    Ok(())
}

fn cell_dflash2_block() -> Result<(), String> {
    let (ctx, stream, _target, kernels) = init_ptx_context()?;
    let block_size = 8usize;
    let n_slots = block_size - 1;
    let h_dim = 512usize;
    let group_size = 16usize;
    let num_groups = h_dim / group_size;
    let vocab = 512usize;
    let n_parts = 4u32;
    let n_cand = 16usize;
    let rank = 64usize;
    let eps = 1e-6f32;

    let x_bf16 = make_bf16_vec(block_size * h_dim, 901, 0.25);
    let norm_w = make_f32_vec(h_dim, 902, 0.2);
    let delta_k = make_bf16_vec(block_size * 4 * num_groups, 903, 0.15);
    let base_k = make_bf16_vec(4 * h_dim, 904, 0.2);
    let lm_w = make_bf16_vec(vocab * h_dim, 905, 0.2);
    let proj_h = make_bf16_vec(n_slots * rank, 906, 0.2);
    let pred_cb = make_bf16_vec(vocab * rank, 907, 0.1);
    let succ_cb = make_bf16_vec(vocab * rank, 908, 0.1);

    let x_dev = upload_slice(&ctx, &stream, &x_bf16).map_err(|e| e.to_string())?;
    let nw_dev = upload_slice(&ctx, &stream, &norm_w).map_err(|e| e.to_string())?;
    let norm_dev = alloc_dev_bytes(&ctx, &stream, block_size * h_dim * 2)?;
    let dk_dev = upload_slice(&ctx, &stream, &delta_k).map_err(|e| e.to_string())?;
    let bk_dev = upload_slice(&ctx, &stream, &base_k).map_err(|e| e.to_string())?;
    let conv_out_dev = alloc_dev_bytes(&ctx, &stream, block_size * h_dim * 2)?;
    let lm_dev = upload_slice(&ctx, &stream, &lm_w).map_err(|e| e.to_string())?;
    let ps_dev = alloc_dev_bytes(&ctx, &stream, n_slots * (n_parts as usize) * 16 * 4)?;
    let pi_dev = alloc_dev_bytes(&ctx, &stream, n_slots * (n_parts as usize) * 16 * 4)?;
    let us_dev = alloc_dev_bytes(&ctx, &stream, n_slots * n_cand * 4)?;
    let ci_dev = alloc_dev_bytes(&ctx, &stream, n_slots * n_cand * 4)?;
    let ph_dev = upload_slice(&ctx, &stream, &proj_h).map_err(|e| e.to_string())?;
    let pr_dev = upload_slice(&ctx, &stream, &pred_cb).map_err(|e| e.to_string())?;
    let su_dev = upload_slice(&ctx, &stream, &succ_cb).map_err(|e| e.to_string())?;
    let anc_dev = upload_slice(&ctx, &stream, &[5u32]).map_err(|e| e.to_string())?;
    let dt_dev = alloc_dev_bytes(&ctx, &stream, block_size * 4)?;
    let sp_dev = alloc_dev_bytes(&ctx, &stream, n_slots * 4)?;

    let mut xp = x_dev.dev_ptr();
    let mut nwp = nw_dev.dev_ptr();
    let mut np = norm_dev.dev_ptr();
    let mut blk_u = block_size as u32;
    let mut h_u = h_dim as u32;
    let mut eps_b = eps.to_bits();
    let mut rn_p = [
        addr_of_mut!(xp).cast(),
        addr_of_mut!(nwp).cast(),
        addr_of_mut!(np).cast(),
        addr_of_mut!(blk_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(eps_b).cast(),
    ];
    let mut dkp = dk_dev.dev_ptr();
    let mut bkp = bk_dev.dev_ptr();
    let mut cop = conv_out_dev.dev_ptr();
    let mut gs_u = group_size as u32;
    let mut side_zero = 0u32;
    let mut add_zero = 0u32;
    let mut cv_p = [
        addr_of_mut!(np).cast(),
        addr_of_mut!(dkp).cast(),
        addr_of_mut!(bkp).cast(),
        addr_of_mut!(cop).cast(),
        addr_of_mut!(blk_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(gs_u).cast(),
        addr_of_mut!(side_zero).cast(),
        addr_of_mut!(add_zero).cast(),
    ];
    // SAFETY: Buffer dimensions match [block_size, h_dim] cleanly.
    unsafe {
        kernels
            .dflash_rmsnorm
            .launch((blk_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut rn_p)
            .map_err(|e| e.to_string())?;
        kernels
            .dflash_grouped_dyn_conv
            .launch((h_u.div_ceil(256), blk_u, 1), (256, 1, 1), 0, &stream, false, &mut cv_p)
            .map_err(|e| e.to_string())?;
    }

    let mut slots_p = conv_out_dev.slice_ptr(h_dim * 2);
    let mut lmp = lm_dev.dev_ptr();
    let mut psp = ps_dev.dev_ptr();
    let mut pip = pi_dev.dev_ptr();
    let mut nsl_u = n_slots as u32;
    let mut voc_u = vocab as u32;
    let mut np_u = n_parts;
    let mut s1_p = [
        addr_of_mut!(slots_p).cast(),
        addr_of_mut!(lmp).cast(),
        addr_of_mut!(psp).cast(),
        addr_of_mut!(pip).cast(),
        addr_of_mut!(nsl_u).cast(),
        addr_of_mut!(voc_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(np_u).cast(),
    ];
    let s1_smem = (4096 + 8 * h_dim * 2) as u32;
    let mut usp = us_dev.dev_ptr();
    let mut cip = ci_dev.dev_ptr();
    let mut k_u = n_cand as u32;
    let mut red_p = [
        addr_of_mut!(psp).cast(),
        addr_of_mut!(pip).cast(),
        addr_of_mut!(usp).cast(),
        addr_of_mut!(cip).cast(),
        addr_of_mut!(nsl_u).cast(),
        addr_of_mut!(np_u).cast(),
        addr_of_mut!(k_u).cast(),
    ];
    let mut php = ph_dev.dev_ptr();
    let mut prp = pr_dev.dev_ptr();
    let mut sup = su_dev.dev_ptr();
    let mut ancp = anc_dev.dev_ptr();
    let mut dtp = dt_dev.dev_ptr();
    let mut spp = sp_dev.dev_ptr();
    let mut rk_u = rank as u32;
    let mut sel_p = [
        addr_of_mut!(usp).cast(),
        addr_of_mut!(cip).cast(),
        addr_of_mut!(php).cast(),
        addr_of_mut!(prp).cast(),
        addr_of_mut!(sup).cast(),
        addr_of_mut!(ancp).cast(),
        addr_of_mut!(dtp).cast(),
        addr_of_mut!(spp).cast(),
        addr_of_mut!(nsl_u).cast(),
        addr_of_mut!(k_u).cast(),
        addr_of_mut!(rk_u).cast(),
    ];
    // SAFETY: Stage1 dynamic SMEM + reduce + candidate selector match [n_slots, k_u].
    unsafe {
        kernels
            .dflash_top16_stage1_bf16
            .launch((np_u, nsl_u.div_ceil(8), 1), (128, 1, 1), s1_smem, &stream, false, &mut s1_p)
            .map_err(|e| e.to_string())?;
        kernels
            .dflash_top16_reduce
            .launch((nsl_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut red_p)
            .map_err(|e| e.to_string())?;
        kernels
            .dflash_candidate_selector
            .launch((1, 1, 1), (256, 1, 1), 0, &stream, false, &mut sel_p)
            .map_err(|e| e.to_string())?;
    }

    // Verify greedy rollback logic (`anchor=5, draft[1]=11, draft[2]=22, draft[3]=33`,
    // `target=[11, 22, 99, ...]`: accepts 3 tokens [11, 22, 99], next anchor=99, scb_pos += 3!).
    let draft_vec = vec![5u32, 11, 22, 33, 44, 55, 66, 77];
    let target_vec = vec![11u32, 22, 99, 100, 101, 102, 103, 104];
    let d_buf = upload_slice(&ctx, &stream, &draft_vec).map_err(|e| e.to_string())?;
    let t_buf = upload_slice(&ctx, &stream, &target_vec).map_err(|e| e.to_string())?;
    let em_buf = alloc_dev_bytes(&ctx, &stream, block_size * 4)?;
    let acc_buf = alloc_dev_bytes(&ctx, &stream, 4)?;
    let nxt_buf = alloc_dev_bytes(&ctx, &stream, 4)?;
    let pos_buf = upload_slice(&ctx, &stream, &[10u32]).map_err(|e| e.to_string())?;
    let mut tp = t_buf.dev_ptr();
    let mut dp = d_buf.dev_ptr();
    let mut emp = em_buf.dev_ptr();
    let mut ap = acc_buf.dev_ptr();
    let mut nxp = nxt_buf.dev_ptr();
    let mut psp_u = pos_buf.dev_ptr();
    let mut ver_p = [
        addr_of_mut!(tp).cast(),
        addr_of_mut!(dp).cast(),
        addr_of_mut!(emp).cast(),
        addr_of_mut!(ap).cast(),
        addr_of_mut!(nxp).cast(),
        addr_of_mut!(psp_u).cast(),
        addr_of_mut!(blk_u).cast(),
    ];
    // SAFETY: verify_greedy_and_roll writes scalar counters and emitted_tokens[0..block_size].
    unsafe {
        kernels
            .verify_greedy_and_roll
            .launch((1, 1, 1), (32, 1, 1), 0, &stream, false, &mut ver_p)
            .map_err(|e| e.to_string())?;
    }

    let mut conv_h = vec![0u16; block_size * h_dim];
    let mut cand_h = vec![0u32; n_slots * n_cand];
    let mut us_h = vec![0.0f32; n_slots * n_cand];
    let mut sp_h = vec![0.0f32; n_slots];
    let mut draft_out = vec![0u32; block_size];
    let mut acc_out = [0u32; 1];
    let mut pos_out = [0u32; 1];
    let mut nxt_out = [0u32; 1];
    conv_out_dev.dtoh_async(&mut conv_h, &stream).map_err(|e| e.to_string())?;
    ci_dev.dtoh_async(&mut cand_h, &stream).map_err(|e| e.to_string())?;
    us_dev.dtoh_async(&mut us_h, &stream).map_err(|e| e.to_string())?;
    sp_dev.dtoh_async(&mut sp_h, &stream).map_err(|e| e.to_string())?;
    dt_dev.dtoh_async(&mut draft_out, &stream).map_err(|e| e.to_string())?;
    acc_buf.dtoh_async(&mut acc_out, &stream).map_err(|e| e.to_string())?;
    pos_buf.dtoh_async(&mut pos_out, &stream).map_err(|e| e.to_string())?;
    nxt_buf.dtoh_async(&mut nxt_out, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;

    if draft_out[0] != 5 || acc_out[0] != 3 || pos_out[0] != 13 || nxt_out[0] != 99 {
        return Err(format!(
            "verify_greedy_and_roll mismatch: draft0={} acc={} pos={} next={}",
            draft_out[0], acc_out[0], pos_out[0], nxt_out[0]
        ));
    }

    // Check dyn_conv CPU parity and exact top-1 token identity across slots.
    let mut norm_cpu = vec![0.0f64; block_size * h_dim];
    for t in 0..block_size {
        let mut sq = 0.0f64;
        for d in 0..h_dim {
            let v = bf16_bits_to_f32(x_bf16[t * h_dim + d]) as f64;
            sq += v * v;
        }
        let inv = 1.0 / ((sq / h_dim as f64) + eps as f64).sqrt();
        for d in 0..h_dim {
            norm_cpu[t * h_dim + d] =
                (bf16_bits_to_f32(x_bf16[t * h_dim + d]) as f64) * inv * (norm_w[d] as f64);
        }
    }
    let mut conv_cpu = vec![0.0f64; block_size * h_dim];
    for t in 0..block_size {
        for d in 0..h_dim {
            let g = d / group_size;
            let c0 = (bf16_bits_to_f32(base_k[d]) as f64)
                + (bf16_bits_to_f32(delta_k[t * 4 * num_groups + g]) as f64);
            let c1 = (bf16_bits_to_f32(base_k[h_dim + d]) as f64)
                + (bf16_bits_to_f32(delta_k[t * 4 * num_groups + num_groups + g]) as f64);
            let x0 = norm_cpu[t * h_dim + d];
            let x1 = if t > 0 { norm_cpu[(t - 1) * h_dim + d] } else { 0.0 };
            let r = c0 * x0 + c1 * x1;
            conv_cpu[t * h_dim + d] = r;
            let got = bf16_bits_to_f32(conv_h[t * h_dim + d]) as f64;
            if (got - r).abs() > 2e-2 {
                return Err(format!("dflash_dyn_conv err ({t},{d}): {got} vs {r}"));
            }
        }
    }
    let mut prev_tok = 5usize;
    for s in 0..n_slots {
        let t = s + 1;
        let mut best_v = f64::NEG_INFINITY;
        let mut best_id = 0usize;
        let dot_row = |row: usize| -> f64 {
            let mut dot = 0.0f64;
            for d in 0..h_dim {
                dot += (bf16_bits_to_f32(conv_h[t * h_dim + d]) as f64)
                    * (bf16_bits_to_f32(lm_w[row * h_dim + d]) as f64);
            }
            dot
        };
        for row in 0..vocab {
            let dot = dot_row(row);
            if dot > best_v {
                best_v = dot;
                best_id = row;
            }
        }
        let got_id = cand_h[s * n_cand] as usize;
        if got_id != best_id {
            let got_v = if got_id < vocab { dot_row(got_id) } else { f64::NAN };
            return Err(format!(
                "dflash_top16 top-1 mismatch slot {s}: got {got_id} ({got_v:.6}) vs ref {best_id} ({best_v:.6})"
            ));
        }

        let mut tots = vec![0.0f64; n_cand];
        let mut top1_tot = f64::NEG_INFINITY;
        let mut best_c = 0usize;
        for c in 0..n_cand {
            let cid = cand_h[s * n_cand + c] as usize;
            if cid >= vocab {
                return Err(format!("dflash cand_h[{s},{c}] out of range: {cid}"));
            }
            let u_ref = dot_row(cid);
            let u_got = us_h[s * n_cand + c] as f64;
            if (u_got - u_ref).abs() > 2e-2 {
                return Err(format!("dflash unary_scores mismatch ({s},{c}): {u_got} vs {u_ref}"));
            }
            let mut pair_dot = 0.0f64;
            for r_i in 0..rank {
                pair_dot += (bf16_bits_to_f32(pred_cb[prev_tok * rank + r_i]) as f64)
                    * (bf16_bits_to_f32(proj_h[s * rank + r_i]) as f64)
                    * (bf16_bits_to_f32(succ_cb[cid * rank + r_i]) as f64);
            }
            let tot = u_ref + pair_dot;
            tots[c] = tot;
            if tot > top1_tot {
                top1_tot = tot;
                best_c = c;
            }
        }
        let cpu_tok = cand_h[s * n_cand + best_c];
        if draft_out[s + 1] != cpu_tok {
            return Err(format!(
                "dflash_candidate_selector draft_out[{}] mismatch: got {} vs cpu {cpu_tok}",
                s + 1,
                draft_out[s + 1]
            ));
        }
        let sum_exp: f64 = tots.iter().map(|&v| (v - top1_tot).exp()).sum();
        let cpu_prob = 1.0 / sum_exp;
        let gpu_prob = sp_h[s] as f64;
        if (gpu_prob - cpu_prob).abs() > 5e-3 {
            return Err(format!(
                "dflash_candidate_selector slot_probs[{s}] mismatch: {gpu_prob} vs {cpu_prob}"
            ));
        }
        prev_tok = cpu_tok as usize;
    }

    // Verify add_to_out=1 in-place residual accumulate (side=1) matches CPU reference.
    let init_acc = make_bf16_vec(block_size * h_dim, 909, 0.3);
    let acc_dev = upload_slice(&ctx, &stream, &init_acc).map_err(|e| e.to_string())?;
    let mut accp = acc_dev.dev_ptr();
    let mut side_one = 1u32;
    let mut add_one = 1u32;
    let mut cv_add_p = [
        addr_of_mut!(np).cast(),
        addr_of_mut!(dkp).cast(),
        addr_of_mut!(bkp).cast(),
        addr_of_mut!(accp).cast(),
        addr_of_mut!(blk_u).cast(),
        addr_of_mut!(h_u).cast(),
        addr_of_mut!(gs_u).cast(),
        addr_of_mut!(side_one).cast(),
        addr_of_mut!(add_one).cast(),
    ];
    // SAFETY: Buffers span [block_size, h_dim] BF16 with valid side=1 / add_to_out=1 parameters.
    unsafe {
        kernels
            .dflash_grouped_dyn_conv
            .launch((h_u.div_ceil(256), blk_u, 1), (256, 1, 1), 0, &stream, false, &mut cv_add_p)
            .map_err(|e| e.to_string())?;
    }
    let mut acc_h = vec![0u16; block_size * h_dim];
    acc_dev.dtoh_async(&mut acc_h, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;
    for t in 0..block_size {
        for d in 0..h_dim {
            let g = d / group_size;
            let c0 = (bf16_bits_to_f32(base_k[2 * h_dim + d]) as f64)
                + (bf16_bits_to_f32(delta_k[t * 4 * num_groups + 2 * num_groups + g]) as f64);
            let c1 = (bf16_bits_to_f32(base_k[3 * h_dim + d]) as f64)
                + (bf16_bits_to_f32(delta_k[t * 4 * num_groups + 3 * num_groups + g]) as f64);
            let x0 = norm_cpu[t * h_dim + d];
            let x1 = if t > 0 { norm_cpu[(t - 1) * h_dim + d] } else { 0.0 };
            let r = (bf16_bits_to_f32(init_acc[t * h_dim + d]) as f64) + (c0 * x0 + c1 * x1);
            let got = bf16_bits_to_f32(acc_h[t * h_dim + d]) as f64;
            if (got - r).abs() > 2e-2 {
                return Err(format!("dflash_dyn_conv add_to_out=1 err ({t},{d}): {got} vs {r}"));
            }
        }
    }

    // Verify causal vs non-causal DFlash2 SWA masking on block_size=4, ctx_len=2.
    let swa_blk = 4usize;
    let swa_ctx = 2usize;
    let swa_cap = 16usize;
    let swa_nq = 2usize;
    let swa_nkv = 1usize;
    let swa_win = 16usize;
    let hd = 128usize;
    let swa_q = make_bf16_vec(swa_blk * swa_nq * hd, 910, 0.4);
    let swa_kvk = make_bf16_vec(swa_cap * swa_nkv * hd, 911, 0.35);
    let swa_kvv = make_bf16_vec(swa_cap * swa_nkv * hd, 912, 0.35);
    let swa_blkk = make_bf16_vec(swa_blk * swa_nkv * hd, 913, 0.35);
    let mut swa_blkv = make_bf16_vec(swa_blk * swa_nkv * hd, 914, 0.25);
    // Inject strong distinct future values at block slot t=3 so non-causal leakage shifts t=0 output.
    for d in 0..hd {
        swa_blkv[3 * hd + d] = f32_to_bf16_bits(4.0);
    }
    let swa_qn = make_f32_vec(hd, 915, 0.5);
    let swa_rope: Vec<f32> = (0..(hd / 2))
        .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / (hd as f32)))
        .collect();

    let sq_dev = upload_slice(&ctx, &stream, &swa_q).map_err(|e| e.to_string())?;
    let skk_dev = upload_slice(&ctx, &stream, &swa_kvk).map_err(|e| e.to_string())?;
    let skv_dev = upload_slice(&ctx, &stream, &swa_kvv).map_err(|e| e.to_string())?;
    let sbk_dev = upload_slice(&ctx, &stream, &swa_blkk).map_err(|e| e.to_string())?;
    let sbv_dev = upload_slice(&ctx, &stream, &swa_blkv).map_err(|e| e.to_string())?;
    let sqn_dev = upload_slice(&ctx, &stream, &swa_qn).map_err(|e| e.to_string())?;
    let srp_dev = upload_slice(&ctx, &stream, &swa_rope).map_err(|e| e.to_string())?;
    let out_c_dev = alloc_dev_bytes(&ctx, &stream, swa_blk * swa_nq * hd * 2)?;
    let out_nc_dev = alloc_dev_bytes(&ctx, &stream, swa_blk * swa_nq * hd * 2)?;

    let mut sqp = sq_dev.dev_ptr();
    let mut skkp = skk_dev.dev_ptr();
    let mut skvp = skv_dev.dev_ptr();
    let mut sbkp = sbk_dev.dev_ptr();
    let mut sbvp = sbv_dev.dev_ptr();
    let mut sqnp = sqn_dev.dev_ptr();
    let mut srpp = srp_dev.dev_ptr();
    let mut ocp = out_c_dev.dev_ptr();
    let mut oncp = out_nc_dev.dev_ptr();
    let mut scb_zero = 0u64;
    let mut sblk_u = swa_blk as u32;
    let mut sctx_u = swa_ctx as u32;
    let mut scap_u = swa_cap as u32;
    let mut snq_u = swa_nq as u32;
    let mut snkv_u = swa_nkv as u32;
    let mut swin_u = swa_win as u32;
    let mut caus_one = 1u32;
    let mut caus_zero = 0u32;
    let mut sc_f = 1.0f32 / (hd as f32).sqrt();

    let mut swa_c_p = [
        addr_of_mut!(sqp).cast(),
        addr_of_mut!(skkp).cast(),
        addr_of_mut!(skvp).cast(),
        addr_of_mut!(sbkp).cast(),
        addr_of_mut!(sbvp).cast(),
        addr_of_mut!(sqnp).cast(),
        addr_of_mut!(srpp).cast(),
        addr_of_mut!(ocp).cast(),
        addr_of_mut!(scb_zero).cast(),
        addr_of_mut!(sblk_u).cast(),
        addr_of_mut!(sctx_u).cast(),
        addr_of_mut!(scap_u).cast(),
        addr_of_mut!(snq_u).cast(),
        addr_of_mut!(snkv_u).cast(),
        addr_of_mut!(swin_u).cast(),
        addr_of_mut!(caus_one).cast(),
        addr_of_mut!(eps_b).cast(),
        addr_of_mut!(sc_f).cast(),
    ];
    let mut swa_nc_p = [
        addr_of_mut!(sqp).cast(),
        addr_of_mut!(skkp).cast(),
        addr_of_mut!(skvp).cast(),
        addr_of_mut!(sbkp).cast(),
        addr_of_mut!(sbvp).cast(),
        addr_of_mut!(sqnp).cast(),
        addr_of_mut!(srpp).cast(),
        addr_of_mut!(oncp).cast(),
        addr_of_mut!(scb_zero).cast(),
        addr_of_mut!(sblk_u).cast(),
        addr_of_mut!(sctx_u).cast(),
        addr_of_mut!(scap_u).cast(),
        addr_of_mut!(snq_u).cast(),
        addr_of_mut!(snkv_u).cast(),
        addr_of_mut!(swin_u).cast(),
        addr_of_mut!(caus_zero).cast(),
        addr_of_mut!(eps_b).cast(),
        addr_of_mut!(sc_f).cast(),
    ];
    // SAFETY: SWA buffers match [swa_blk, swa_nq/swa_nkv, 128] cleanly.
    unsafe {
        kernels
            .dflash_rope_swa_attn
            .launch((snq_u, sblk_u, 1), (256, 1, 1), 0, &stream, false, &mut swa_c_p)
            .map_err(|e| e.to_string())?;
        kernels
            .dflash_rope_swa_attn
            .launch((snq_u, sblk_u, 1), (256, 1, 1), 0, &stream, false, &mut swa_nc_p)
            .map_err(|e| e.to_string())?;
    }
    let mut out_c_h = vec![0u16; swa_blk * swa_nq * hd];
    let mut out_nc_h = vec![0u16; swa_blk * swa_nq * hd];
    out_c_dev.dtoh_async(&mut out_c_h, &stream).map_err(|e| e.to_string())?;
    out_nc_dev.dtoh_async(&mut out_nc_h, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;

    for t in 0..swa_blk {
        let pos_q = (swa_ctx + t) as f64;
        for qh in 0..swa_nq {
            let base = (t * swa_nq + qh) * hd;
            let mut sq_sum = 0.0f64;
            for d in 0..hd {
                let v = bf16_bits_to_f32(swa_q[base + d]) as f64;
                sq_sum += v * v;
            }
            let inv = 1.0 / ((sq_sum / hd as f64) + eps as f64).sqrt();
            let mut q_rot = vec![0.0f64; hd];
            for d in 0..64 {
                let a = (bf16_bits_to_f32(swa_q[base + d]) as f64) * inv * (swa_qn[d] as f64);
                let b = (bf16_bits_to_f32(swa_q[base + 64 + d]) as f64)
                    * inv
                    * (swa_qn[64 + d] as f64);
                let ang = pos_q * (swa_rope[d] as f64);
                let (sn, cs) = ang.sin_cos();
                q_rot[d] = a * cs - b * sn;
                q_rot[64 + d] = b * cs + a * sn;
            }
            let mut logits = Vec::with_capacity(swa_ctx + t + 1);
            let mut max_l = f64::NEG_INFINITY;
            for ck in 0..swa_ctx {
                let mut dot = 0.0f64;
                for d in 0..hd {
                    dot += q_rot[d] * (bf16_bits_to_f32(swa_kvk[ck * hd + d]) as f64);
                }
                let l = dot * (sc_f as f64);
                max_l = max_l.max(l);
                logits.push((l, false, ck));
            }
            for bk in 0..=t {
                let mut dot = 0.0f64;
                for d in 0..hd {
                    dot += q_rot[d] * (bf16_bits_to_f32(swa_blkk[bk * hd + d]) as f64);
                }
                let l = dot * (sc_f as f64);
                max_l = max_l.max(l);
                logits.push((l, true, bk));
            }
            let mut exp_sum = 0.0f64;
            let mut acc = vec![0.0f64; hd];
            for &(l, is_blk, kidx) in &logits {
                let w = (l - max_l).exp();
                exp_sum += w;
                let src = if is_blk { &swa_blkv } else { &swa_kvv };
                for d in 0..hd {
                    acc[d] += w * (bf16_bits_to_f32(src[kidx * hd + d]) as f64);
                }
            }
            for d in 0..hd {
                let cpu_v = acc[d] / exp_sum;
                let gpu_v = bf16_bits_to_f32(out_c_h[base + d]) as f64;
                if (gpu_v - cpu_v).abs() > 2e-2 {
                    return Err(format!("dflash_rope_swa_attn causal err ({t},{qh},{d}): {gpu_v} vs {cpu_v}"));
                }
            }
        }
    }
    let mut t0_diff = 0.0f32;
    let mut last_diff = 0.0f32;
    for qh in 0..swa_nq {
        for d in 0..hd {
            let c0 = bf16_bits_to_f32(out_c_h[qh * hd + d]);
            let nc0 = bf16_bits_to_f32(out_nc_h[qh * hd + d]);
            t0_diff = t0_diff.max((c0 - nc0).abs());
            let cl = bf16_bits_to_f32(out_c_h[((swa_blk - 1) * swa_nq + qh) * hd + d]);
            let ncl = bf16_bits_to_f32(out_nc_h[((swa_blk - 1) * swa_nq + qh) * hd + d]);
            last_diff = last_diff.max((cl - ncl).abs());
        }
    }
    if t0_diff <= 1e-2 || last_diff > 1e-5 {
        return Err(format!(
            "dflash_rope_swa_attn causal gate check failed: t0_diff={t0_diff} last_diff={last_diff}"
        ));
    }

    Ok(())
}

#[inline]
fn signed_e4m3_to_f32(b: u8) -> f32 {
    let mag = UE4M3_LUT[(b & 0x7F) as usize];
    if (b & 0x80) != 0 { -mag } else { mag }
}

#[inline]
fn gelu_tanh_f64(x: f64) -> f64 {
    let k = (2.0f64 / std::f64::consts::PI).sqrt();
    0.5 * x * (1.0 + (k * (x + 0.044715 * x * x * x)).tanh())
}

fn cell_transformer_parity() -> Result<(), String> {
    let (ctx, stream, target, q_kernels) = init_ptx_context()?;
    let kernels = UnifiedKernels::compile_and_load(&ctx, target).map_err(|e| e.to_string())?;
    let mut scratch = GpuQuantScratch::new(&ctx, 512 * 512).map_err(|e| e.to_string())?;

    // 1. embed_gather_scaled_bf16 with embed_scale != 1.0.
    {
        let vocab = 16usize;
        let h = 288usize;
        let t_cnt = 3usize;
        let scale_f = 2.75f32;
        let tokens = [2u32, 11, 5];
        let emb_bf16 = make_bf16_vec(vocab * h, 7101, 0.4);
        let tok_dev = upload_slice(&ctx, &stream, &tokens).map_err(|e| e.to_string())?;
        let emb_dev = upload_slice(&ctx, &stream, &emb_bf16).map_err(|e| e.to_string())?;
        let out_dev = alloc_dev_bytes(&ctx, &stream, t_cnt * h * 2)?;

        let mut tp = tok_dev.dev_ptr();
        let mut ep = emb_dev.dev_ptr();
        let mut op = out_dev.dev_ptr();
        let mut t_u = t_cnt as u32;
        let mut h_u = h as u32;
        let mut sc = scale_f;
        let mut params = [
            addr_of_mut!(tp).cast(),
            addr_of_mut!(ep).cast(),
            addr_of_mut!(op).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(h_u).cast(),
            addr_of_mut!(sc).cast(),
        ];
        // SAFETY: embed_gather_scaled_bf16 reads valid vocab embeddings and writes [t_cnt, h] BF16.
        unsafe {
            kernels
                .embed_gather_scaled_bf16
                .launch((h_u.div_ceil(256), t_u, 1), (256, 1, 1), 0, &stream, false, &mut params)
                .map_err(|e| e.to_string())?;
        }
        let mut out_h = vec![0u16; t_cnt * h];
        out_dev.dtoh_async(&mut out_h, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;
        for (ti, &tok) in tokens.iter().enumerate() {
            for d in 0..h {
                let cpu = (bf16_bits_to_f32(emb_bf16[(tok as usize) * h + d]) as f64) * (scale_f as f64);
                let gpu = bf16_bits_to_f32(out_h[ti * h + d]) as f64;
                if (gpu - cpu).abs() > 2e-2 {
                    return Err(format!("embed_gather_scaled_bf16 err ({ti},{d}): {gpu} vs {cpu}"));
                }
            }
        }
    }

    // 2. rmsnorm_bf16 (add_one = 0.0 and 1.0).
    for add_one in [0.0f32, 1.0f32] {
        let t_cnt = 3usize;
        let h = 300usize;
        let eps = 1e-5f32;
        let x_bf16 = make_bf16_vec(t_cnt * h, 7201 + (add_one as u64), 0.6);
        let w_f32 = make_f32_vec(h, 7205, 0.35);
        let x_dev = upload_slice(&ctx, &stream, &x_bf16).map_err(|e| e.to_string())?;
        let w_dev = upload_slice(&ctx, &stream, &w_f32).map_err(|e| e.to_string())?;
        let out_dev = alloc_dev_bytes(&ctx, &stream, t_cnt * h * 2)?;

        let mut xp = x_dev.dev_ptr();
        let mut wp = w_dev.dev_ptr();
        let mut op = out_dev.dev_ptr();
        let mut t_u = t_cnt as u32;
        let mut h_u = h as u32;
        let mut eps_u = eps;
        let mut a1_u = add_one;
        let mut params = [
            addr_of_mut!(xp).cast(),
            addr_of_mut!(wp).cast(),
            addr_of_mut!(op).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(h_u).cast(),
            addr_of_mut!(eps_u).cast(),
            addr_of_mut!(a1_u).cast(),
        ];
        // SAFETY: rmsnorm_bf16 reads [t_cnt, h] BF16 and [h] f32 weight into [t_cnt, h] BF16 out.
        unsafe {
            kernels
                .rmsnorm_bf16
                .launch((t_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut params)
                .map_err(|e| e.to_string())?;
        }
        let mut out_h = vec![0u16; t_cnt * h];
        out_dev.dtoh_async(&mut out_h, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        let mut gpu_all = Vec::with_capacity(t_cnt * h);
        let mut ref_all = Vec::with_capacity(t_cnt * h);
        for ti in 0..t_cnt {
            let mut sq = 0.0f64;
            for d in 0..h {
                let xv = bf16_bits_to_f32(x_bf16[ti * h + d]) as f64;
                sq += xv * xv;
            }
            let inv = 1.0 / (sq / (h as f64) + eps as f64).sqrt();
            for d in 0..h {
                let xv = bf16_bits_to_f32(x_bf16[ti * h + d]) as f64;
                let cpu = xv * inv * ((w_f32[d] as f64) + (add_one as f64));
                let gpu = bf16_bits_to_f32(out_h[ti * h + d]) as f64;
                if (gpu - cpu).abs() > 2e-2 {
                    return Err(format!("rmsnorm_bf16 add_one={add_one} err ({ti},{d}): {gpu} vs {cpu}"));
                }
                gpu_all.push(gpu);
                ref_all.push(cpu);
            }
        }
        if cosine_f64(&gpu_all, &ref_all) < 0.9998 {
            return Err(format!("rmsnorm_bf16 add_one={add_one} cosine below 0.9998"));
        }
    }

    // 3. residual_add_rmsnorm_bf16 and post_norm_residual_pre_norm_bf16.
    {
        let t_cnt = 2usize;
        let h = 280usize;
        let eps = 1e-5f32;
        let res_orig = make_bf16_vec(t_cnt * h, 7301, 0.5);
        let delta = make_bf16_vec(t_cnt * h, 7302, 0.4);
        let w1 = make_f32_vec(h, 7303, 0.4);
        let w2 = make_f32_vec(h, 7304, 0.4);
        let lsc = 0.85f32;

        let res_dev = upload_slice(&ctx, &stream, &res_orig).map_err(|e| e.to_string())?;
        let del_dev = upload_slice(&ctx, &stream, &delta).map_err(|e| e.to_string())?;
        let w1_dev = upload_slice(&ctx, &stream, &w1).map_err(|e| e.to_string())?;
        let w2_dev = upload_slice(&ctx, &stream, &w2).map_err(|e| e.to_string())?;
        let n_dev = alloc_dev_bytes(&ctx, &stream, t_cnt * h * 2)?;

        let mut rp = res_dev.dev_ptr();
        let mut dp = del_dev.dev_ptr();
        let mut w1p = w1_dev.dev_ptr();
        let mut np = n_dev.dev_ptr();
        let mut t_u = t_cnt as u32;
        let mut h_u = h as u32;
        let mut eps_u = eps;
        let mut a0 = 0.0f32;
        let mut lsc_u = lsc;
        let mut rar_p = [
            addr_of_mut!(rp).cast(),
            addr_of_mut!(dp).cast(),
            addr_of_mut!(w1p).cast(),
            addr_of_mut!(np).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(h_u).cast(),
            addr_of_mut!(eps_u).cast(),
            addr_of_mut!(a0).cast(),
            addr_of_mut!(lsc_u).cast(),
        ];
        // SAFETY: residual_add_rmsnorm_bf16 mutates residual and fills norm_out.
        unsafe {
            kernels
                .residual_add_rmsnorm_bf16
                .launch((t_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut rar_p)
                .map_err(|e| e.to_string())?;
        }
        let mut r_h = vec![0u16; t_cnt * h];
        let mut n_h = vec![0u16; t_cnt * h];
        res_dev.dtoh_async(&mut r_h, &stream).map_err(|e| e.to_string())?;
        n_dev.dtoh_async(&mut n_h, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        for ti in 0..t_cnt {
            let mut ref_r = vec![0.0f64; h];
            let mut sq = 0.0f64;
            for d in 0..h {
                let rv = ((bf16_bits_to_f32(res_orig[ti * h + d]) as f64)
                    + (bf16_bits_to_f32(delta[ti * h + d]) as f64))
                    * (lsc as f64);
                ref_r[d] = rv;
                sq += rv * rv;
                let gr = bf16_bits_to_f32(r_h[ti * h + d]) as f64;
                if (gr - rv).abs() > 2e-2 {
                    return Err(format!("residual_add_rmsnorm res err ({ti},{d}): {gr} vs {rv}"));
                }
            }
            let inv = 1.0 / (sq / (h as f64) + eps as f64).sqrt();
            for d in 0..h {
                let cpu_n = ref_r[d] * inv * (w1[d] as f64);
                let gn = bf16_bits_to_f32(n_h[ti * h + d]) as f64;
                if (gn - cpu_n).abs() > 2e-2 {
                    return Err(format!("residual_add_rmsnorm norm err ({ti},{d}): {gn} vs {cpu_n}"));
                }
            }
        }

        // Now test post_norm_residual_pre_norm_bf16 with add_one = 1.0 and layer_scalar = 0.9.
        res_dev.htod_async(&res_orig, &stream).map_err(|e| e.to_string())?;
        let mut w2p = w2_dev.dev_ptr();
        let mut a1 = 1.0f32;
        let mut lsc2 = 0.9f32;
        let mut pn_p = [
            addr_of_mut!(rp).cast(),
            addr_of_mut!(dp).cast(),
            addr_of_mut!(w1p).cast(),
            addr_of_mut!(w2p).cast(),
            addr_of_mut!(np).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(h_u).cast(),
            addr_of_mut!(eps_u).cast(),
            addr_of_mut!(a1).cast(),
            addr_of_mut!(lsc2).cast(),
        ];
        // SAFETY: post_norm_residual_pre_norm_bf16 uses same validated buffer geometry.
        unsafe {
            kernels
                .post_norm_residual_pre_norm_bf16
                .launch((t_u, 1, 1), (256, 1, 1), 0, &stream, false, &mut pn_p)
                .map_err(|e| e.to_string())?;
        }
        res_dev.dtoh_async(&mut r_h, &stream).map_err(|e| e.to_string())?;
        n_dev.dtoh_async(&mut n_h, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        for ti in 0..t_cnt {
            let mut sq_d = 0.0f64;
            for d in 0..h {
                let dv = bf16_bits_to_f32(delta[ti * h + d]) as f64;
                sq_d += dv * dv;
            }
            let post_inv = 1.0 / (sq_d / (h as f64) + eps as f64).sqrt();
            let mut ref_r = vec![0.0f64; h];
            let mut sq_r = 0.0f64;
            for d in 0..h {
                let d_norm = (bf16_bits_to_f32(delta[ti * h + d]) as f64) * post_inv * (w1[d] as f64 + 1.0);
                let rv = ((bf16_bits_to_f32(res_orig[ti * h + d]) as f64) + d_norm) * (lsc2 as f64);
                ref_r[d] = rv;
                sq_r += rv * rv;
                let gr = bf16_bits_to_f32(r_h[ti * h + d]) as f64;
                if (gr - rv).abs() > 3e-2 {
                    return Err(format!("post_norm_residual res err ({ti},{d}): {gr} vs {rv}"));
                }
            }
            let next_inv = 1.0 / (sq_r / (h as f64) + eps as f64).sqrt();
            for d in 0..h {
                let cpu_n = ref_r[d] * next_inv * (w2[d] as f64 + 1.0);
                let gn = bf16_bits_to_f32(n_h[ti * h + d]) as f64;
                if (gn - cpu_n).abs() > 3e-2 {
                    return Err(format!("post_norm_residual next_norm err ({ti},{d}): {gn} vs {cpu_n}"));
                }
            }
        }
    }

    // 4. qk_norm_rope_paged_kv_append (NeoX cross-page + biases vs interleaved + v_norm + k_eq_v + proportional).
    for case_idx in 0..2usize {
        let t_cnt = 4usize;
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 64usize;
        let (rdim, pos_start, neox, v_norm, k_eq_v, prop, add_one) = if case_idx == 0 {
            (64usize, 62usize, true, false, false, false, 0.0f32)
        } else {
            (32usize, 6usize, false, true, true, true, 1.0f32)
        };
        let pairs = rdim / 2;
        let eps = 1e-5f32;
        let page_table = [2u32, 0u32];
        let total_pages = 4usize;
        let pool_elems = total_pages * nkv * 64 * hd;

        let q_orig = make_bf16_vec(t_cnt * nh * hd, 7401 + case_idx as u64, 0.45);
        let k_orig = make_bf16_vec(t_cnt * nkv * hd, 7402 + case_idx as u64, 0.45);
        let v_orig = make_bf16_vec(t_cnt * nkv * hd, 7403 + case_idx as u64, 0.45);
        let qb = make_f32_vec(nh * hd, 7404, 0.15);
        let kb = make_f32_vec(nkv * hd, 7405, 0.15);
        let vb = make_f32_vec(nkv * hd, 7406, 0.15);
        let qn = make_f32_vec(hd, 7407, 0.25);
        let kn = make_f32_vec(hd, 7408, 0.25);
        let inv_f: Vec<f32> = (0..pairs)
            .map(|i| 10_000.0f32.powf(-((2 * i) as f32) / (hd as f32)))
            .collect();

        let q_dev = upload_slice(&ctx, &stream, &q_orig).map_err(|e| e.to_string())?;
        let k_dev = upload_slice(&ctx, &stream, &k_orig).map_err(|e| e.to_string())?;
        let v_dev = upload_slice(&ctx, &stream, &v_orig).map_err(|e| e.to_string())?;
        let qb_dev = upload_slice(&ctx, &stream, &qb).map_err(|e| e.to_string())?;
        let kb_dev = upload_slice(&ctx, &stream, &kb).map_err(|e| e.to_string())?;
        let vb_dev = upload_slice(&ctx, &stream, &vb).map_err(|e| e.to_string())?;
        let qn_dev = upload_slice(&ctx, &stream, &qn).map_err(|e| e.to_string())?;
        let kn_dev = upload_slice(&ctx, &stream, &kn).map_err(|e| e.to_string())?;
        let inv_dev = upload_slice(&ctx, &stream, &inv_f).map_err(|e| e.to_string())?;
        let pt_dev = upload_slice(&ctx, &stream, &page_table).map_err(|e| e.to_string())?;
        let k_pool_dev = alloc_dev_bytes(&ctx, &stream, pool_elems * 2)?;
        let v_pool_dev = alloc_dev_bytes(&ctx, &stream, pool_elems * 2)?;

        let mut q_p = q_dev.dev_ptr();
        let mut k_p = k_dev.dev_ptr();
        let mut v_p = v_dev.dev_ptr();
        let mut qbp = if case_idx == 0 { qb_dev.dev_ptr() } else { 0 };
        let mut kbp = if case_idx == 0 { kb_dev.dev_ptr() } else { 0 };
        let mut vbp = if case_idx == 0 { vb_dev.dev_ptr() } else { 0 };
        let mut qnp = qn_dev.dev_ptr();
        let mut knp = kn_dev.dev_ptr();
        let mut ip = inv_dev.dev_ptr();
        let mut kpp = k_pool_dev.dev_ptr();
        let mut vpp = v_pool_dev.dev_ptr();
        let mut ptp = pt_dev.dev_ptr();
        let mut pos_ptr = 0u64;
        let mut pos_imm = pos_start as u32;
        let mut t_u = t_cnt as u32;
        let mut nh_u = nh as u32;
        let mut nkv_u = nkv as u32;
        let mut hd_u = hd as u32;
        let mut rd_u = rdim as u32;
        let mut eps_u = eps;
        let mut a1_u = add_one;
        let mut flags_u = u32::from(neox)
            | (u32::from(v_norm) << 1)
            | (u32::from(k_eq_v) << 2)
            | (u32::from(prop) << 3);

        let mut params = [
            addr_of_mut!(q_p).cast(),
            addr_of_mut!(k_p).cast(),
            addr_of_mut!(v_p).cast(),
            addr_of_mut!(qbp).cast(),
            addr_of_mut!(kbp).cast(),
            addr_of_mut!(vbp).cast(),
            addr_of_mut!(qnp).cast(),
            addr_of_mut!(knp).cast(),
            addr_of_mut!(ip).cast(),
            addr_of_mut!(kpp).cast(),
            addr_of_mut!(vpp).cast(),
            addr_of_mut!(ptp).cast(),
            addr_of_mut!(pos_ptr).cast(),
            addr_of_mut!(pos_imm).cast(),
            addr_of_mut!(t_u).cast(),
            addr_of_mut!(nh_u).cast(),
            addr_of_mut!(nkv_u).cast(),
            addr_of_mut!(hd_u).cast(),
            addr_of_mut!(rd_u).cast(),
            addr_of_mut!(eps_u).cast(),
            addr_of_mut!(a1_u).cast(),
            addr_of_mut!(flags_u).cast(),
        ];
        // SAFETY: qk_norm_rope_paged_kv_append reads Q/K/V and writes Q + paged K/V within allocated pages.
        unsafe {
            kernels
                .qk_norm_rope_paged_kv_append
                .launch(((nh + 2 * nkv) as u32, t_u, 1), (128, 1, 1), 0, &stream, false, &mut params)
                .map_err(|e| e.to_string())?;
        }
        let mut q_h = vec![0u16; t_cnt * nh * hd];
        let mut kp_h = vec![0u16; pool_elems];
        let mut vp_h = vec![0u16; pool_elems];
        q_dev.dtoh_async(&mut q_h, &stream).map_err(|e| e.to_string())?;
        k_pool_dev.dtoh_async(&mut kp_h, &stream).map_err(|e| e.to_string())?;
        v_pool_dev.dtoh_async(&mut vp_h, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        for ti in 0..t_cnt {
            let pos = pos_start + ti;
            let phys_page = page_table[pos >> 6] as usize;
            let slot_in_page = pos & 63;

            // Check Q.
            for h_idx in 0..nh {
                let mut vec_f = vec![0.0f64; hd];
                let mut sq = 0.0f64;
                for d in 0..hd {
                    let b = if case_idx == 0 { qb[h_idx * hd + d] as f64 } else { 0.0 };
                    let val = (bf16_bits_to_f32(q_orig[(ti * nh + h_idx) * hd + d]) as f64) + b;
                    vec_f[d] = val;
                    sq += val * val;
                }
                let inv = 1.0 / (sq / (hd as f64) + eps as f64).sqrt();
                for d in 0..hd {
                    vec_f[d] *= inv * ((qn[d] as f64) + (add_one as f64));
                }
                let stride_neox = if prop { pairs } else { hd / 2 };
                for (i, &freq) in inv_f.iter().enumerate() {
                    let (idx0, idx1) = if neox {
                        (i, i + stride_neox)
                    } else {
                        (2 * i, 2 * i + 1)
                    };
                    let (sn, cs) = ((pos as f64) * (freq as f64)).sin_cos();
                    let x0 = vec_f[idx0];
                    let x1 = vec_f[idx1];
                    vec_f[idx0] = x0 * cs - x1 * sn;
                    vec_f[idx1] = x0 * sn + x1 * cs;
                }
                for d in 0..hd {
                    let gpu = bf16_bits_to_f32(q_h[(ti * nh + h_idx) * hd + d]) as f64;
                    if (gpu - vec_f[d]).abs() > 2.5e-2 {
                        return Err(format!("qk_norm_rope Q case={case_idx} err ({ti},{h_idx},{d}): {gpu} vs {}", vec_f[d]));
                    }
                }
            }

            // Check K & V in paged KV pool.
            for kh in 0..nkv {
                let pool_base = ((phys_page * nkv + kh) * 64 + slot_in_page) * hd;
                let mut kf = vec![0.0f64; hd];
                let mut sqk = 0.0f64;
                for d in 0..hd {
                    let b = if case_idx == 0 { kb[kh * hd + d] as f64 } else { 0.0 };
                    let val = (bf16_bits_to_f32(k_orig[(ti * nkv + kh) * hd + d]) as f64) + b;
                    kf[d] = val;
                    sqk += val * val;
                }
                let invk = 1.0 / (sqk / (hd as f64) + eps as f64).sqrt();
                for d in 0..hd {
                    kf[d] *= invk * ((kn[d] as f64) + (add_one as f64));
                }
                let stride_neox = if prop { pairs } else { hd / 2 };
                for (i, &freq) in inv_f.iter().enumerate() {
                    let (idx0, idx1) = if neox {
                        (i, i + stride_neox)
                    } else {
                        (2 * i, 2 * i + 1)
                    };
                    let (sn, cs) = ((pos as f64) * (freq as f64)).sin_cos();
                    let x0 = kf[idx0];
                    let x1 = kf[idx1];
                    kf[idx0] = x0 * cs - x1 * sn;
                    kf[idx1] = x0 * sn + x1 * cs;
                }
                for d in 0..hd {
                    let gpu = bf16_bits_to_f32(kp_h[pool_base + d]) as f64;
                    if (gpu - kf[d]).abs() > 2.5e-2 {
                        return Err(format!("qk_norm_rope K case={case_idx} err ({ti},{kh},{d}): {gpu} vs {}", kf[d]));
                    }
                }

                let mut vf = vec![0.0f64; hd];
                let mut sqv = 0.0f64;
                for d in 0..hd {
                    let raw = if k_eq_v {
                        bf16_bits_to_f32(k_orig[(ti * nkv + kh) * hd + d]) as f64
                    } else {
                        let b = if case_idx == 0 { vb[kh * hd + d] as f64 } else { 0.0 };
                        (bf16_bits_to_f32(v_orig[(ti * nkv + kh) * hd + d]) as f64) + b
                    };
                    vf[d] = raw;
                    sqv += raw * raw;
                }
                if v_norm {
                    let invv = 1.0 / (sqv / (hd as f64) + eps as f64).sqrt();
                    for val in &mut vf {
                        *val *= invv;
                    }
                }
                for d in 0..hd {
                    let gpu = bf16_bits_to_f32(vp_h[pool_base + d]) as f64;
                    if (gpu - vf[d]).abs() > 2.5e-2 {
                        return Err(format!("qk_norm_rope V case={case_idx} err ({ti},{kh},{d}): {gpu} vs {}", vf[d]));
                    }
                }
            }
        }
    }

    // 5. paged_gqa_flash_decode_direct, splitk+merge, and paged_gqa_prefill_causal (SWA + softcap).
    {
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 64usize;
        let seq_len = 200usize;
        let win = 40u32;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let softcap = 25.0f32;
        let num_splits = 4usize;
        let pf_start = 196usize;
        let pf_t = 4usize;
        let page_table = [3u32, 1u32, 0u32, 2u32];
        let pool_elems = 4 * nkv * 64 * hd;

        let mut k_pool_h = vec![0u16; pool_elems];
        let mut v_pool_h = vec![0u16; pool_elems];
        let k_raw = make_bf16_vec(seq_len * nkv * hd, 7501, 0.55);
        let v_raw = make_bf16_vec(seq_len * nkv * hd, 7502, 0.55);
        for tok in 0..seq_len {
            let pp = page_table[tok >> 6] as usize;
            let sp = tok & 63;
            for kh in 0..nkv {
                let dst = ((pp * nkv + kh) * 64 + sp) * hd;
                let src = (tok * nkv + kh) * hd;
                k_pool_h[dst..dst + hd].copy_from_slice(&k_raw[src..src + hd]);
                v_pool_h[dst..dst + hd].copy_from_slice(&v_raw[src..src + hd]);
            }
        }
        let q_pf = make_bf16_vec(pf_t * nh * hd, 7503, 0.55);
        let q_dec = &q_pf[(pf_t - 1) * nh * hd..];

        let qpf_dev = upload_slice(&ctx, &stream, &q_pf).map_err(|e| e.to_string())?;
        let qdec_dev = upload_slice(&ctx, &stream, q_dec).map_err(|e| e.to_string())?;
        let kp_dev = upload_slice(&ctx, &stream, &k_pool_h).map_err(|e| e.to_string())?;
        let vp_dev = upload_slice(&ctx, &stream, &v_pool_h).map_err(|e| e.to_string())?;
        let pt_dev = upload_slice(&ctx, &stream, &page_table).map_err(|e| e.to_string())?;
        let out_dir_dev = alloc_dev_bytes(&ctx, &stream, nh * hd * 2)?;
        let out_sk_dev = alloc_dev_bytes(&ctx, &stream, nh * hd * 2)?;
        let out_pf_dev = alloc_dev_bytes(&ctx, &stream, pf_t * nh * hd * 2)?;
        let po_dev = alloc_dev_bytes(&ctx, &stream, num_splits * nh * hd * 4)?;
        let pm_dev = alloc_dev_bytes(&ctx, &stream, num_splits * nh * 4)?;
        let pl_dev = alloc_dev_bytes(&ctx, &stream, num_splits * nh * 4)?;

        let mut qd_p = qdec_dev.dev_ptr();
        let mut qp_p = qpf_dev.dev_ptr();
        let mut kp_p = kp_dev.dev_ptr();
        let mut vp_p = vp_dev.dev_ptr();
        let mut pt_p = pt_dev.dev_ptr();
        let mut od_p = out_dir_dev.dev_ptr();
        let mut osk_p = out_sk_dev.dev_ptr();
        let mut opf_p = out_pf_dev.dev_ptr();
        let mut po_p = po_dev.dev_ptr();
        let mut pm_p = pm_dev.dev_ptr();
        let mut pl_p = pl_dev.dev_ptr();
        let mut slp = 0u64;
        let mut sl_u = seq_len as u32;
        let mut pf_s_u = pf_start as u32;
        let mut pf_t_u = pf_t as u32;
        let mut nh_u = nh as u32;
        let mut nkv_u = nkv as u32;
        let mut hd_u = hd as u32;
        let mut win_u = win;
        let mut ns_u = num_splits as u32;
        let mut sc_u = scale;
        let mut cap_u = softcap;

        let mut p_dir = [
            addr_of_mut!(qd_p).cast(),
            addr_of_mut!(kp_p).cast(),
            addr_of_mut!(vp_p).cast(),
            addr_of_mut!(pt_p).cast(),
            addr_of_mut!(od_p).cast(),
            addr_of_mut!(slp).cast(),
            addr_of_mut!(sl_u).cast(),
            addr_of_mut!(nh_u).cast(),
            addr_of_mut!(nkv_u).cast(),
            addr_of_mut!(hd_u).cast(),
            addr_of_mut!(win_u).cast(),
            addr_of_mut!(sc_u).cast(),
            addr_of_mut!(cap_u).cast(),
        ];
        let mut p_sk = [
            addr_of_mut!(qd_p).cast(),
            addr_of_mut!(kp_p).cast(),
            addr_of_mut!(vp_p).cast(),
            addr_of_mut!(pt_p).cast(),
            addr_of_mut!(po_p).cast(),
            addr_of_mut!(pm_p).cast(),
            addr_of_mut!(pl_p).cast(),
            addr_of_mut!(slp).cast(),
            addr_of_mut!(sl_u).cast(),
            addr_of_mut!(nh_u).cast(),
            addr_of_mut!(nkv_u).cast(),
            addr_of_mut!(hd_u).cast(),
            addr_of_mut!(win_u).cast(),
            addr_of_mut!(ns_u).cast(),
            addr_of_mut!(sc_u).cast(),
            addr_of_mut!(cap_u).cast(),
        ];
        let mut p_mg = [
            addr_of_mut!(po_p).cast(),
            addr_of_mut!(pm_p).cast(),
            addr_of_mut!(pl_p).cast(),
            addr_of_mut!(osk_p).cast(),
            addr_of_mut!(nh_u).cast(),
            addr_of_mut!(hd_u).cast(),
            addr_of_mut!(ns_u).cast(),
        ];
        let mut p_pf = [
            addr_of_mut!(qp_p).cast(),
            addr_of_mut!(kp_p).cast(),
            addr_of_mut!(vp_p).cast(),
            addr_of_mut!(pt_p).cast(),
            addr_of_mut!(opf_p).cast(),
            addr_of_mut!(pf_s_u).cast(),
            addr_of_mut!(pf_t_u).cast(),
            addr_of_mut!(nh_u).cast(),
            addr_of_mut!(nkv_u).cast(),
            addr_of_mut!(hd_u).cast(),
            addr_of_mut!(win_u).cast(),
            addr_of_mut!(sc_u).cast(),
            addr_of_mut!(cap_u).cast(),
        ];
        // SAFETY: Paged GQA attention launches match exact kernel param contracts and buffer sizes.
        unsafe {
            kernels
                .paged_gqa_flash_decode_direct
                .launch((nh_u, 1, 1), (128, 1, 1), 0, &stream, false, &mut p_dir)
                .map_err(|e| e.to_string())?;
            kernels
                .paged_gqa_flash_decode_splitk
                .launch((nh_u, ns_u, 1), (128, 1, 1), 0, &stream, false, &mut p_sk)
                .map_err(|e| e.to_string())?;
            kernels
                .paged_gqa_flash_decode_merge
                .launch((nh_u, 1, 1), (128, 1, 1), 0, &stream, false, &mut p_mg)
                .map_err(|e| e.to_string())?;
            kernels
                .paged_gqa_prefill_causal
                .launch((nh_u, pf_t_u, 1), (128, 1, 1), 0, &stream, false, &mut p_pf)
                .map_err(|e| e.to_string())?;
        }
        let mut od_h = vec![0u16; nh * hd];
        let mut osk_h = vec![0u16; nh * hd];
        let mut opf_h = vec![0u16; pf_t * nh * hd];
        out_dir_dev.dtoh_async(&mut od_h, &stream).map_err(|e| e.to_string())?;
        out_sk_dev.dtoh_async(&mut osk_h, &stream).map_err(|e| e.to_string())?;
        out_pf_dev.dtoh_async(&mut opf_h, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;

        let group = nh / nkv;
        for ti in 0..pf_t {
            let kv_end = pf_start + ti + 1;
            let t0 = kv_end.saturating_sub(win as usize);
            for qh in 0..nh {
                let kh = qh / group;
                let q_off = (ti * nh + qh) * hd;
                let mut scores = Vec::with_capacity(kv_end - t0);
                let mut max_s = f64::NEG_INFINITY;
                for kt in t0..kv_end {
                    let mut dot = 0.0f64;
                    let koff = (kt * nkv + kh) * hd;
                    for d in 0..hd {
                        dot += (bf16_bits_to_f32(q_pf[q_off + d]) as f64)
                            * (bf16_bits_to_f32(k_raw[koff + d]) as f64);
                    }
                    let raw_s = dot * (scale as f64);
                    let s = (softcap as f64) * (raw_s / (softcap as f64)).tanh();
                    max_s = max_s.max(s);
                    scores.push((kt, s));
                }
                let mut exp_sum = 0.0f64;
                let mut acc = vec![0.0f64; hd];
                for &(kt, s) in &scores {
                    let w = (s - max_s).exp();
                    exp_sum += w;
                    let voff = (kt * nkv + kh) * hd;
                    for d in 0..hd {
                        acc[d] += w * (bf16_bits_to_f32(v_raw[voff + d]) as f64);
                    }
                }
                for d in 0..hd {
                    let cpu = acc[d] / exp_sum;
                    let gpf = bf16_bits_to_f32(opf_h[q_off + d]) as f64;
                    if (gpf - cpu).abs() > 2e-2 {
                        return Err(format!("paged_gqa_prefill_causal err ({ti},{qh},{d}): {gpf} vs {cpu}"));
                    }
                    if ti == pf_t - 1 {
                        let gd = bf16_bits_to_f32(od_h[qh * hd + d]) as f64;
                        let gsk = bf16_bits_to_f32(osk_h[qh * hd + d]) as f64;
                        if (gd - cpu).abs() > 2e-2 || (gsk - cpu).abs() > 2e-2 || (gd - gsk).abs() > 1e-2 {
                            return Err(format!(
                                "paged_gqa_decode mismatch ({qh},{d}): dir={gd} sk={gsk} cpu={cpu}"
                            ));
                        }
                    }
                }
            }
        }
    }

    // 6. logit_softcap_f32.
    {
        let n = 515usize;
        let cap = 30.0f32;
        let logits_in = make_f32_vec(n, 7601, 45.0);
        let l_dev = upload_slice(&ctx, &stream, &logits_in).map_err(|e| e.to_string())?;
        let mut lp = l_dev.dev_ptr();
        let mut n_u = n as u32;
        let mut cap_u = cap;
        let mut params = [
            addr_of_mut!(lp).cast(),
            addr_of_mut!(n_u).cast(),
            addr_of_mut!(cap_u).cast(),
        ];
        // SAFETY: logit_softcap_f32 updates n floats in-place cleanly.
        unsafe {
            kernels
                .logit_softcap_f32
                .launch((n_u.div_ceil(256), 1, 1), (256, 1, 1), 0, &stream, false, &mut params)
                .map_err(|e| e.to_string())?;
        }
        let mut out_h = vec![0.0f32; n];
        l_dev.dtoh_async(&mut out_h, &stream).map_err(|e| e.to_string())?;
        stream.sync().map_err(|e| e.to_string())?;
        for i in 0..n {
            let cpu = (cap as f64) * ((logits_in[i] as f64) / (cap as f64)).tanh();
            let gpu = out_h[i] as f64;
            if (gpu - cpu).abs() > 1e-4 {
                return Err(format!("logit_softcap_f32 err {i}: {gpu} vs {cpu}"));
            }
        }
    }

    // 7. gemv_{bf16,fp8,nvfp4}_t1_geglu and linear_{bf16,fp8,nvfp4}_geglu.
    {
        let inter = 32usize;
        let cols = 256usize;
        let t_cnt = 4usize;
        let x_bf16 = make_bf16_vec(t_cnt * cols, 7701, 0.35);
        let g_bf16 = make_bf16_vec(inter * cols, 7702, 0.3);
        let u_bf16 = make_bf16_vec(inter * cols, 7703, 0.3);
        let mut comb_bf16 = Vec::with_capacity(2 * inter * cols);
        comb_bf16.extend_from_slice(&g_bf16);
        comb_bf16.extend_from_slice(&u_bf16);

        let x_dev = upload_slice(&ctx, &stream, &x_bf16).map_err(|e| e.to_string())?;
        let y1_dev = alloc_dev_bytes(&ctx, &stream, inter * 2)?;
        let ym_dev = alloc_dev_bytes(&ctx, &stream, t_cnt * inter * 2)?;

        let mut cpu_geglu = vec![0.0f64; t_cnt * inter];
        for ti in 0..t_cnt {
            for r in 0..inter {
                let mut sg = 0.0f64;
                let mut su = 0.0f64;
                for c in 0..cols {
                    let xv = bf16_bits_to_f32(x_bf16[ti * cols + c]) as f64;
                    sg += (bf16_bits_to_f32(g_bf16[r * cols + c]) as f64) * xv;
                    su += (bf16_bits_to_f32(u_bf16[r * cols + c]) as f64) * xv;
                }
                cpu_geglu[ti * inter + r] = gelu_tanh_f64(sg) * su;
            }
        }

        for mode in [DenseQuantMode::Bf16, DenseQuantMode::Fp8, DenseQuantMode::Nvfp4] {
            y1_dev.memset_zero_async(inter * 2, &stream).map_err(|e| e.to_string())?;
            ym_dev.memset_zero_async(t_cnt * inter * 2, &stream).map_err(|e| e.to_string())?;
            let mut xp = x_dev.dev_ptr();
            let mut y1p = y1_dev.dev_ptr();
            let mut ymp = ym_dev.dev_ptr();
            let mut ap = 0u64;
            let mut xs = 0u64;
            let mut n_u = inter as u32;
            let mut c_u = cols as u32;
            let mut t_u = t_cnt as u32;

            match mode {
                DenseQuantMode::Bf16 => {
                    let w_dev = upload_slice(&ctx, &stream, &comb_bf16).map_err(|e| e.to_string())?;
                    let mut wp = w_dev.dev_ptr();
                    let mut p1 = [
                        addr_of_mut!(xp).cast(),
                        addr_of_mut!(wp).cast(),
                        addr_of_mut!(y1p).cast(),
                        addr_of_mut!(ap).cast(),
                        addr_of_mut!(xs).cast(),
                        addr_of_mut!(n_u).cast(),
                        addr_of_mut!(c_u).cast(),
                    ];
                    let mut pm = [
                        addr_of_mut!(xp).cast(),
                        addr_of_mut!(wp).cast(),
                        addr_of_mut!(ymp).cast(),
                        addr_of_mut!(ap).cast(),
                        addr_of_mut!(xs).cast(),
                        addr_of_mut!(t_u).cast(),
                        addr_of_mut!(n_u).cast(),
                        addr_of_mut!(c_u).cast(),
                    ];
                    // SAFETY: BF16 GeGLU GEMV + batched linear kernels operate inside allocated bounds.
                    unsafe {
                        kernels.gemv_bf16_t1_geglu.launch(
                            (n_u.div_ceil(4), 1, 1), (128, 1, 1), c_u * 4, &stream, false, &mut p1
                        ).map_err(|e| e.to_string())?;
                        kernels.linear_bf16_geglu.launch(
                            (n_u.div_ceil(16), t_u.div_ceil(8), 1), (256, 1, 1), 0, &stream, false, &mut pm
                        ).map_err(|e| e.to_string())?;
                    }
                }
                DenseQuantMode::Fp8 => {
                    let ql = quantize_bf16_matrix_gpu(
                        &ctx, &stream, &q_kernels, &mut scratch, &comb_bf16, inter * 2, cols, DenseQuantMode::Fp8
                    ).map_err(|e| e.to_string())?;
                    let QuantLinear::Fp8 { w, scales, .. } = ql else {
                        return Err("expected Fp8 linear".into());
                    };
                    let mut wp = w.dev_ptr();
                    let mut sp = scales.dev_ptr();
                    let mut p1 = [
                        addr_of_mut!(xp).cast(),
                        addr_of_mut!(wp).cast(),
                        addr_of_mut!(sp).cast(),
                        addr_of_mut!(y1p).cast(),
                        addr_of_mut!(ap).cast(),
                        addr_of_mut!(xs).cast(),
                        addr_of_mut!(n_u).cast(),
                        addr_of_mut!(c_u).cast(),
                    ];
                    let mut pm = [
                        addr_of_mut!(xp).cast(),
                        addr_of_mut!(wp).cast(),
                        addr_of_mut!(sp).cast(),
                        addr_of_mut!(ymp).cast(),
                        addr_of_mut!(ap).cast(),
                        addr_of_mut!(xs).cast(),
                        addr_of_mut!(t_u).cast(),
                        addr_of_mut!(n_u).cast(),
                        addr_of_mut!(c_u).cast(),
                    ];
                    // SAFETY: FP8 GeGLU kernels match 2*inter weight+scale contract.
                    unsafe {
                        kernels.gemv_fp8_t1_geglu.launch(
                            (n_u.div_ceil(4), 1, 1), (128, 1, 1), c_u * 4, &stream, false, &mut p1
                        ).map_err(|e| e.to_string())?;
                        kernels.linear_fp8_geglu.launch(
                            (n_u.div_ceil(16), t_u.div_ceil(8), 1), (256, 1, 1), 0, &stream, false, &mut pm
                        ).map_err(|e| e.to_string())?;
                    }
                }
                DenseQuantMode::Nvfp4 | DenseQuantMode::Nvfp4NoHad => {
                    let gq = quantize_bf16_matrix_gpu(
                        &ctx, &stream, &q_kernels, &mut scratch, &g_bf16, inter, cols, mode
                    ).map_err(|e| e.to_string())?;
                    let uq = quantize_bf16_matrix_gpu(
                        &ctx, &stream, &q_kernels, &mut scratch, &u_bf16, inter, cols, mode
                    ).map_err(|e| e.to_string())?;
                    let (
                        QuantLinear::Nvfp4 { packed: gp, scales: gs, scale2: gs2, use_hadamard, .. },
                        QuantLinear::Nvfp4 { packed: up, scales: us, scale2: us2, .. },
                    ) = (gq, uq) else {
                        return Err("expected Nvfp4 pair".into());
                    };
                    let mut g_s2 = [0.0f32; 1];
                    let mut u_s2 = [0.0f32; 1];
                    gs2.dtoh_async(&mut g_s2, &stream).map_err(|e| e.to_string())?;
                    us2.dtoh_async(&mut u_s2, &stream).map_err(|e| e.to_string())?;
                    stream.sync().map_err(|e| e.to_string())?;
                    let half_w = inter * cols / 2;
                    let half_s = inter * cols / 16;
                    let mut hp = vec![0u8; half_w * 2];
                    let mut hs = vec![0u8; half_s * 2];
                    gp.dtoh_async(&mut hp[..half_w], &stream).map_err(|e| e.to_string())?;
                    up.dtoh_async(&mut hp[half_w..], &stream).map_err(|e| e.to_string())?;
                    gs.dtoh_async(&mut hs[..half_s], &stream).map_err(|e| e.to_string())?;
                    us.dtoh_async(&mut hs[half_s..], &stream).map_err(|e| e.to_string())?;
                    stream.sync().map_err(|e| e.to_string())?;
                    let p_dev = upload_slice(&ctx, &stream, &hp).map_err(|e| e.to_string())?;
                    let s_dev = upload_slice(&ctx, &stream, &hs).map_err(|e| e.to_string())?;
                    let s2_dev = upload_slice(&ctx, &stream, &[g_s2[0], u_s2[0]]).map_err(|e| e.to_string())?;
                    let mut wp = p_dev.dev_ptr();
                    let mut sp = s_dev.dev_ptr();
                    let mut s2p = s2_dev.dev_ptr();
                    let mut had_u = use_hadamard;
                    let gemv_smem = 16 + c_u * 2 + c_u.saturating_sub(2048) * 4;
                    let mut p1 = [
                        addr_of_mut!(xp).cast(),
                        addr_of_mut!(wp).cast(),
                        addr_of_mut!(sp).cast(),
                        addr_of_mut!(s2p).cast(),
                        addr_of_mut!(y1p).cast(),
                        addr_of_mut!(ap).cast(),
                        addr_of_mut!(xs).cast(),
                        addr_of_mut!(n_u).cast(),
                        addr_of_mut!(c_u).cast(),
                        addr_of_mut!(had_u).cast(),
                    ];
                    let mut pm = [
                        addr_of_mut!(xp).cast(),
                        addr_of_mut!(wp).cast(),
                        addr_of_mut!(sp).cast(),
                        addr_of_mut!(s2p).cast(),
                        addr_of_mut!(ymp).cast(),
                        addr_of_mut!(ap).cast(),
                        addr_of_mut!(xs).cast(),
                        addr_of_mut!(t_u).cast(),
                        addr_of_mut!(n_u).cast(),
                        addr_of_mut!(c_u).cast(),
                        addr_of_mut!(had_u).cast(),
                    ];
                    // SAFETY: NVFP4 GeGLU kernels consume concatenated [gate; up] and 2-f32 scale2.
                    unsafe {
                        kernels.gemv_nvfp4_t1_geglu.launch(
                            (n_u.div_ceil(4), 1, 1), (128, 1, 1), gemv_smem, &stream, false, &mut p1
                        ).map_err(|e| e.to_string())?;
                        kernels.linear_nvfp4_geglu.launch(
                            (n_u.div_ceil(16), t_u.div_ceil(8), 1), (256, 1, 1), 0, &stream, false, &mut pm
                        ).map_err(|e| e.to_string())?;
                    }
                }
            }
            let mut y1_h = vec![0u16; inter];
            let mut ym_h = vec![0u16; t_cnt * inter];
            y1_dev.dtoh_async(&mut y1_h, &stream).map_err(|e| e.to_string())?;
            ym_dev.dtoh_async(&mut ym_h, &stream).map_err(|e| e.to_string())?;
            stream.sync().map_err(|e| e.to_string())?;

            for r in 0..inter {
                let g1 = bf16_bits_to_f32(y1_h[r]);
                let gm = bf16_bits_to_f32(ym_h[r]);
                if (g1 - gm).abs() > 4e-2 {
                    return Err(format!("geglu {mode:?} t1 vs tm row {r}: {g1} vs {gm}"));
                }
            }
            let ym_f64: Vec<f64> = ym_h.iter().map(|&b| bf16_bits_to_f32(b) as f64).collect();
            let cos = cosine_f64(&ym_f64, &cpu_geglu);
            let min_cos = if mode == DenseQuantMode::Nvfp4 { 0.985 } else { 0.998 };
            if cos < min_cos {
                return Err(format!("geglu {mode:?} cosine {cos:.5} < {min_cos}"));
            }
        }
    }

    // 8. lm_head_logits_{bf16,fp8,nvfp4} + lm_head_topk_{bf16,fp8,nvfp4} + lm_head_topk_reduce.
    {
        let vocab = 256usize;
        let h = 256usize;
        let k_top = 8usize;
        let cap = 30.0f32;
        let n_parts = vocab.div_ceil(64);
        let h_bf16 = make_bf16_vec(h, 7801, 0.35);
        let w_bf16 = make_bf16_vec(vocab * h, 7802, 0.45);
        let h_dev = upload_slice(&ctx, &stream, &h_bf16).map_err(|e| e.to_string())?;
        let out_logits_dev = alloc_dev_bytes(&ctx, &stream, vocab * 4)?;
        let ps_dev = alloc_dev_bytes(&ctx, &stream, n_parts * 16 * 4)?;
        let pi_dev = alloc_dev_bytes(&ctx, &stream, n_parts * 16 * 4)?;
        let os_dev = alloc_dev_bytes(&ctx, &stream, k_top * 4)?;
        let oi_dev = alloc_dev_bytes(&ctx, &stream, k_top * 4)?;

        for mode in [
            DenseQuantMode::Bf16,
            DenseQuantMode::Fp8,
            DenseQuantMode::Nvfp4NoHad,
        ] {
            let mut hp = h_dev.dev_ptr();
            let mut out_lp = out_logits_dev.dev_ptr();
            let mut psp = ps_dev.dev_ptr();
            let mut pip = pi_dev.dev_ptr();
            let mut osp = os_dev.dev_ptr();
            let mut oip = oi_dev.dev_ptr();
            let mut t_u = 1u32;
            let mut v_u = vocab as u32;
            let mut h_u = h as u32;
            let mut np_u = n_parts as u32;
            let mut k_u = k_top as u32;
            let mut cap_u = cap;

            let cpu_ref: Vec<f64> = match mode {
                DenseQuantMode::Bf16 => {
                    let ql = quantize_bf16_matrix_gpu(
                        &ctx, &stream, &q_kernels, &mut scratch, &w_bf16, vocab, h, mode
                    ).map_err(|e| e.to_string())?;
                    let QuantLinear::Bf16 { w, .. } = ql else {
                        return Err("expected Bf16 lm_head".into());
                    };
                    let mut wp = w.dev_ptr();
                    let mut lp = [
                        addr_of_mut!(hp).cast(),
                        addr_of_mut!(wp).cast(),
                        addr_of_mut!(out_lp).cast(),
                        addr_of_mut!(t_u).cast(),
                        addr_of_mut!(v_u).cast(),
                        addr_of_mut!(h_u).cast(),
                    ];
                    let mut tp = [
                        addr_of_mut!(hp).cast(),
                        addr_of_mut!(wp).cast(),
                        addr_of_mut!(psp).cast(),
                        addr_of_mut!(pip).cast(),
                        addr_of_mut!(t_u).cast(),
                        addr_of_mut!(v_u).cast(),
                        addr_of_mut!(h_u).cast(),
                        addr_of_mut!(np_u).cast(),
                    ];
                    // SAFETY: lm_head BF16 logits and topk kernels match buffer bounds cleanly.
                    unsafe {
                        kernels.lm_head_logits_bf16.launch(
                            (v_u.div_ceil(4), 1, 1), (128, 1, 1), 0, &stream, false, &mut lp
                        ).map_err(|e| e.to_string())?;
                        kernels.lm_head_topk_bf16.launch(
                            (np_u, 1, 1), (128, 1, 1), 0, &stream, false, &mut tp
                        ).map_err(|e| e.to_string())?;
                    }
                    (0..vocab)
                        .map(|r| {
                            let mut dot = 0.0f64;
                            for d in 0..h {
                                dot += (bf16_bits_to_f32(w_bf16[r * h + d]) as f64)
                                    * (bf16_bits_to_f32(h_bf16[d]) as f64);
                            }
                            (cap as f64) * (dot / (cap as f64)).tanh()
                        })
                        .collect()
                }
                DenseQuantMode::Fp8 => {
                    let ql = quantize_bf16_matrix_gpu(
                        &ctx, &stream, &q_kernels, &mut scratch, &w_bf16, vocab, h, mode
                    ).map_err(|e| e.to_string())?;
                    let QuantLinear::Fp8 { w, scales, .. } = ql else {
                        return Err("expected Fp8 lm_head".into());
                    };
                    let mut h_w = vec![0u8; w.bytes];
                    let mut h_s = vec![0.0f32; vocab];
                    w.dtoh_async(&mut h_w, &stream).map_err(|e| e.to_string())?;
                    scales.dtoh_async(&mut h_s, &stream).map_err(|e| e.to_string())?;
                    stream.sync().map_err(|e| e.to_string())?;

                    let mut wp = w.dev_ptr();
                    let mut sp = scales.dev_ptr();
                    let mut lp = [
                        addr_of_mut!(hp).cast(),
                        addr_of_mut!(wp).cast(),
                        addr_of_mut!(sp).cast(),
                        addr_of_mut!(out_lp).cast(),
                        addr_of_mut!(t_u).cast(),
                        addr_of_mut!(v_u).cast(),
                        addr_of_mut!(h_u).cast(),
                    ];
                    let mut tp = [
                        addr_of_mut!(hp).cast(),
                        addr_of_mut!(wp).cast(),
                        addr_of_mut!(sp).cast(),
                        addr_of_mut!(psp).cast(),
                        addr_of_mut!(pip).cast(),
                        addr_of_mut!(t_u).cast(),
                        addr_of_mut!(v_u).cast(),
                        addr_of_mut!(h_u).cast(),
                        addr_of_mut!(np_u).cast(),
                    ];
                    // SAFETY: lm_head FP8 logits and topk kernels match buffer bounds cleanly.
                    unsafe {
                        kernels.lm_head_logits_fp8.launch(
                            (v_u.div_ceil(4), 1, 1), (128, 1, 1), 0, &stream, false, &mut lp
                        ).map_err(|e| e.to_string())?;
                        kernels.lm_head_topk_fp8.launch(
                            (np_u, 1, 1), (128, 1, 1), 0, &stream, false, &mut tp
                        ).map_err(|e| e.to_string())?;
                    }
                    (0..vocab)
                        .map(|r| {
                            let s = h_s[r] as f64;
                            let mut dot = 0.0f64;
                            for d in 0..h {
                                dot += (signed_e4m3_to_f32(h_w[r * h + d]) as f64)
                                    * s
                                    * (bf16_bits_to_f32(h_bf16[d]) as f64);
                            }
                            (cap as f64) * (dot / (cap as f64)).tanh()
                        })
                        .collect()
                }
                DenseQuantMode::Nvfp4NoHad | DenseQuantMode::Nvfp4 => {
                    let ql = quantize_bf16_matrix_gpu(
                        &ctx, &stream, &q_kernels, &mut scratch, &w_bf16, vocab, h, DenseQuantMode::Nvfp4NoHad
                    ).map_err(|e| e.to_string())?;
                    let QuantLinear::Nvfp4 { packed, scales, scale2, .. } = ql else {
                        return Err("expected Nvfp4 lm_head".into());
                    };
                    let mut hp_u8 = vec![0u8; packed.bytes];
                    let mut hs_u8 = vec![0u8; scales.bytes];
                    let mut hs2 = [0.0f32; 1];
                    packed.dtoh_async(&mut hp_u8, &stream).map_err(|e| e.to_string())?;
                    scales.dtoh_async(&mut hs_u8, &stream).map_err(|e| e.to_string())?;
                    scale2.dtoh_async(&mut hs2, &stream).map_err(|e| e.to_string())?;
                    stream.sync().map_err(|e| e.to_string())?;

                    let mut wp = packed.dev_ptr();
                    let mut sp = scales.dev_ptr();
                    let mut sc2 = hs2[0];
                    let mut lp = [
                        addr_of_mut!(hp).cast(),
                        addr_of_mut!(wp).cast(),
                        addr_of_mut!(sp).cast(),
                        addr_of_mut!(sc2).cast(),
                        addr_of_mut!(out_lp).cast(),
                        addr_of_mut!(t_u).cast(),
                        addr_of_mut!(v_u).cast(),
                        addr_of_mut!(h_u).cast(),
                    ];
                    let mut tp = [
                        addr_of_mut!(hp).cast(),
                        addr_of_mut!(wp).cast(),
                        addr_of_mut!(sp).cast(),
                        addr_of_mut!(sc2).cast(),
                        addr_of_mut!(psp).cast(),
                        addr_of_mut!(pip).cast(),
                        addr_of_mut!(t_u).cast(),
                        addr_of_mut!(v_u).cast(),
                        addr_of_mut!(h_u).cast(),
                        addr_of_mut!(np_u).cast(),
                    ];
                    // SAFETY: lm_head NVFP4 logits and topk kernels match buffer bounds cleanly.
                    unsafe {
                        kernels.lm_head_logits_nvfp4.launch(
                            (v_u.div_ceil(4), 1, 1), (128, 1, 1), 0, &stream, false, &mut lp
                        ).map_err(|e| e.to_string())?;
                        kernels.lm_head_topk_nvfp4.launch(
                            (np_u, 1, 1), (128, 1, 1), 0, &stream, false, &mut tp
                        ).map_err(|e| e.to_string())?;
                    }
                    let mut row_f32 = vec![0.0f32; h];
                    (0..vocab)
                        .map(|r| {
                            dequant_nvfp4_row_f32(
                                &hp_u8[r * (h / 2)..(r + 1) * (h / 2)],
                                &hs_u8[r * (h / 16)..(r + 1) * (h / 16)],
                                hs2[0],
                                h,
                                &mut row_f32,
                            );
                            let mut dot = 0.0f64;
                            for d in 0..h {
                                dot += (row_f32[d] as f64) * (bf16_bits_to_f32(h_bf16[d]) as f64);
                            }
                            (cap as f64) * (dot / (cap as f64)).tanh()
                        })
                        .collect()
                }
            };

            let mut sc_p = [
                addr_of_mut!(out_lp).cast(),
                addr_of_mut!(v_u).cast(),
                addr_of_mut!(cap_u).cast(),
            ];
            let mut red_p = [
                addr_of_mut!(psp).cast(),
                addr_of_mut!(pip).cast(),
                addr_of_mut!(osp).cast(),
                addr_of_mut!(oip).cast(),
                addr_of_mut!(t_u).cast(),
                addr_of_mut!(np_u).cast(),
                addr_of_mut!(k_u).cast(),
                addr_of_mut!(cap_u).cast(),
            ];
            // SAFETY: softcap and lm_head_topk_reduce consume populated logit and stage-1 buffers.
            unsafe {
                kernels.logit_softcap_f32.launch(
                    (v_u.div_ceil(256), 1, 1), (256, 1, 1), 0, &stream, false, &mut sc_p
                ).map_err(|e| e.to_string())?;
                kernels.lm_head_topk_reduce.launch(
                    (1, 1, 1), (256, 1, 1), 0, &stream, false, &mut red_p
                ).map_err(|e| e.to_string())?;
            }

            let mut gpu_logits = vec![0.0f32; vocab];
            let mut top_scores = vec![0.0f32; k_top];
            let mut top_ids = vec![0u32; k_top];
            out_logits_dev.dtoh_async(&mut gpu_logits, &stream).map_err(|e| e.to_string())?;
            os_dev.dtoh_async(&mut top_scores, &stream).map_err(|e| e.to_string())?;
            oi_dev.dtoh_async(&mut top_ids, &stream).map_err(|e| e.to_string())?;
            stream.sync().map_err(|e| e.to_string())?;

            let mut gpu_f64 = Vec::with_capacity(vocab);
            for r in 0..vocab {
                let gv = gpu_logits[r] as f64;
                gpu_f64.push(gv);
                if (gv - cpu_ref[r]).abs() > 2e-2 {
                    return Err(format!("lm_head_logits {mode:?} err row {r}: {gv} vs {}", cpu_ref[r]));
                }
            }
            if cosine_f64(&gpu_f64, &cpu_ref) < 0.9999 {
                return Err(format!("lm_head_logits {mode:?} cosine below 0.9999"));
            }

            let mut ranked: Vec<(u32, f32)> = gpu_logits
                .iter()
                .enumerate()
                .map(|(id, &val)| (id as u32, val))
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for ki in 0..k_top {
                if top_ids[ki] != ranked[ki].0 || (top_scores[ki] - ranked[ki].1).abs() > 1e-3 {
                    return Err(format!(
                        "lm_head_topk {mode:?} rank {ki} mismatch: got ({}, {}) vs expected ({}, {})",
                        top_ids[ki], top_scores[ki], ranked[ki].0, ranked[ki].1
                    ));
                }
            }
        }
    }

    check_unified_engine_parity()?;

    Ok(())
}

fn check_unified_engine_parity() -> Result<(), String> {
    use athanor_ir::model::{LayerKind, ModelConfig};
    use athanor_ir::vram::{HardwareProbe, SyntheticHardwareProbe};
    use athanor_quant::GgufArchive;
    use athanor_runtime::engine::build_synthetic_gguf_bytes;
    use athanor_runtime::{LoadedModel, UnifiedEngine, UnifiedOptions, UnifiedQuantPref};

    let mut cfg = ModelConfig::tiny_dense();
    cfg.hidden_size = 512;
    cfg.intermediate_size = 1024;
    cfg.num_layers = 2;
    cfg.num_heads = 8;
    cfg.num_kv_heads = 4;
    cfg.head_dim = 64;
    cfg.vocab_size = 256;
    cfg.max_seq_len = 64;
    cfg.layer_kinds = vec![LayerKind::FullAttention; 2];
    cfg.has_qk_norm = true;
    cfg.rope_neox = true;

    let gguf_bytes = build_synthetic_gguf_bytes(&cfg, 0xA7A0_4090)
        .map_err(|e| format!("unified parity gguf build failed: {e}"))?;
    let gguf = GgufArchive::from_bytes(gguf_bytes)
        .map_err(|e| format!("unified parity gguf parse failed: {e}"))?;

    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .map_err(|e| format!("unified parity cpu probe failed: {e}"))?;
    let mut cpu = LoadedModel::load_from_source(&gguf, Some(cfg.clone()), None, &hw)
        .map_err(|e| format!("unified parity cpu load failed: {e}"))?;

    let prompt = [1u32, 7, 19, 43, 101];
    let cpu_hidden = cpu
        .extract_hidden_states(&prompt)
        .map_err(|e| format!("unified parity cpu hidden_states failed: {e}"))?;
    let cpu_pre = cpu
        .prefill(0, &prompt)
        .map_err(|e| format!("unified parity cpu prefill failed: {e}"))?;
    let (cpu_toks, _) = cpu
        .decode_greedy_loop(0, cpu_pre.next_token, 4, false)
        .map_err(|e| format!("unified parity cpu decode failed: {e}"))?;
    cpu.reset_sequence(0)
        .map_err(|e| format!("unified parity cpu reset failed: {e}"))?;

    let cpu_hidden_f64: Vec<f64> = cpu_hidden.iter().map(|&v| v as f64).collect();
    let cpu_logits_f64: Vec<f64> = cpu_pre.logits.iter().map(|&v| v as f64).collect();

    for (quant_pref, min_hidden_cos, min_logit_cos, require_cpu_tok_match) in [
        (UnifiedQuantPref::Bf16, 0.998f64, 0.998f64, true),
        (UnifiedQuantPref::Fp8, 0.99f64, 0.99f64, false),
        (UnifiedQuantPref::Nvfp4, 0.96f64, 0.96f64, false),
    ] {
        let opts = UnifiedOptions {
            device_ordinal: 0,
            max_seq_len: 64,
            max_slots: 1,
            quant: quant_pref,
            use_graphs: true,
            use_pdl: true,
        };
        let mut eng = UnifiedEngine::open_from_source(&gguf, cfg.clone(), opts)
            .map_err(|e| format!("unified parity {quant_pref:?} open failed: {e}"))?;

        let gpu_hidden = eng
            .hidden_states(&prompt)
            .map_err(|e| format!("unified parity {quant_pref:?} hidden_states failed: {e}"))?;
        if gpu_hidden.len() != cpu_hidden.len() || !gpu_hidden.iter().all(|v| v.is_finite()) {
            return Err(format!(
                "unified parity {quant_pref:?} hidden_states shape/finite mismatch: {} vs {}",
                gpu_hidden.len(),
                cpu_hidden.len()
            ));
        }
        let gpu_hidden_f64: Vec<f64> = gpu_hidden.iter().map(|&v| v as f64).collect();
        let hidden_cos = cosine_f64(&gpu_hidden_f64, &cpu_hidden_f64);
        if !(hidden_cos >= min_hidden_cos) {
            return Err(format!(
                "unified parity {quant_pref:?} hidden cosine {hidden_cos:.6} < {min_hidden_cos}"
            ));
        }

        eng.reset_slot(0)
            .map_err(|e| format!("unified parity {quant_pref:?} reset failed: {e}"))?;
        let (gpu_pre_tok, gpu_pre_logits) = eng
            .prefill_with_logits(0, &prompt)
            .map_err(|e| format!("unified parity {quant_pref:?} prefill_with_logits failed: {e}"))?;
        if gpu_pre_logits.len() != cpu_pre.logits.len()
            || !gpu_pre_logits.iter().all(|v| v.is_finite())
        {
            return Err(format!(
                "unified parity {quant_pref:?} logits shape/finite mismatch: {} vs {}",
                gpu_pre_logits.len(),
                cpu_pre.logits.len()
            ));
        }
        let gpu_logits_f64: Vec<f64> = gpu_pre_logits.iter().map(|&v| v as f64).collect();
        let logit_cos = cosine_f64(&gpu_logits_f64, &cpu_logits_f64);
        if !(logit_cos >= min_logit_cos) {
            return Err(format!(
                "unified parity {quant_pref:?} logits cosine {logit_cos:.6} < {min_logit_cos}"
            ));
        }

        eng.reset_slot(0)
            .map_err(|e| format!("unified parity {quant_pref:?} reset failed: {e}"))?;
        let greedy_pre_tok = eng
            .prefill_greedy(0, &prompt)
            .map_err(|e| format!("unified parity {quant_pref:?} prefill_greedy failed: {e}"))?;
        if greedy_pre_tok != gpu_pre_tok {
            return Err(format!(
                "unified parity {quant_pref:?} prefill_greedy {greedy_pre_tok} != prefill_with_logits {gpu_pre_tok}"
            ));
        }

        eng.set_use_graphs(false);
        let mut eager_toks = Vec::with_capacity(4);
        let mut cur = greedy_pre_tok;
        for _ in 0..4 {
            let next = eng
                .decode_step_greedy(0, cur)
                .map_err(|e| format!("unified parity {quant_pref:?} eager decode failed: {e}"))?;
            eager_toks.push(next);
            cur = next;
        }

        eng.reset_slot(0)
            .map_err(|e| format!("unified parity {quant_pref:?} reset failed: {e}"))?;
        let graph_pre_tok = eng
            .prefill_greedy(0, &prompt)
            .map_err(|e| format!("unified parity {quant_pref:?} graph prefill failed: {e}"))?;
        eng.set_use_graphs(true);
        let mut graph_toks = Vec::with_capacity(4);
        let mut cur_g = graph_pre_tok;
        for _ in 0..4 {
            let next = eng
                .decode_step_greedy(0, cur_g)
                .map_err(|e| format!("unified parity {quant_pref:?} graph decode failed: {e}"))?;
            graph_toks.push(next);
            cur_g = next;
        }
        if eager_toks != graph_toks {
            return Err(format!(
                "unified parity {quant_pref:?} eager {eager_toks:?} != graph {graph_toks:?}"
            ));
        }
        if require_cpu_tok_match && (gpu_pre_tok != cpu_pre.next_token || eager_toks != cpu_toks) {
            return Err(format!(
                "unified parity {quant_pref:?} token mismatch vs cpu: pre ({gpu_pre_tok} vs {}), dec {eager_toks:?} vs {cpu_toks:?}",
                cpu_pre.next_token
            ));
        }

        eng.reset_slot(0)
            .map_err(|e| format!("unified parity {quant_pref:?} reset failed: {e}"))?;
        let _ = eng
            .prefill_greedy(0, &prompt)
            .map_err(|e| format!("unified parity {quant_pref:?} verify prefill failed: {e}"))?;
        let verify_input = [greedy_pre_tok, eager_toks[0], eager_toks[1], eager_toks[2]];
        let verified = eng
            .verify_tokens_greedy(0, &verify_input)
            .map_err(|e| format!("unified parity {quant_pref:?} verify_tokens_greedy failed: {e}"))?;
        if verified != eager_toks {
            return Err(format!(
                "unified parity {quant_pref:?} verify_tokens_greedy {verified:?} != decode {eager_toks:?}"
            ));
        }
    }

    Ok(())
}
