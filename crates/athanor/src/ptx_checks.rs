use athanor_quant::blocks::decode_ue4m3;
use athanor_quant::ptx::build_all_qwen4_modules;
use athanor_quant::{
    CudaBuffer, CudaDriverContext, CudaStream, HyperConeIndex, PtxTarget, build_hot_vocab_ids,
};
use athanor_runtime::qwen4::{
    DenseQuantMode, GpuQuantScratch, QuantLinear, Qwen4Kernels, build_rademacher_signs,
    dequant_nvfp4_row_f32, quantize_bf16_matrix_gpu, upload_slice,
};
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
            let modules = build_all_qwen4_modules(target);
            if modules.len() != 6 {
                return Err(format!("expected 6 PTX modules, got {}", modules.len()));
            }
            for (name, ptx) in &modules {
                if ptx.is_empty() {
                    return Err(format!("empty PTX module {name}"));
                }
                ctx.load_ptx(ptx).map_err(|e| format!("JIT {name}: {e}"))?;
            }
            Ok(())
        })?;
    }

    if matches_filter("ptx.linear_nvfp4_parity") {
        tracker.run_cell("ptx.linear_nvfp4_parity", || cell_linear_nvfp4())?;
    }

    if matches_filter("ptx.gr_ple_parity") {
        tracker.run_cell("ptx.gr_ple_parity", || cell_gr_ple())?;
    }

    if matches_filter("ptx.gdn_chronostate_parity") {
        tracker.run_cell("ptx.gdn_chronostate_parity", || cell_gdn_chronostate())?;
    }

    if matches_filter("ptx.qsa_sparse_parity") {
        tracker.run_cell("ptx.qsa_sparse_parity", || cell_qsa_sparse())?;
    }

    if matches_filter("ptx.moe_dedup_parity") {
        tracker.run_cell("ptx.moe_dedup_parity", || cell_moe_dedup())?;
    }

    if matches_filter("ptx.hypercone_exact_parity") {
        tracker.run_cell("ptx.hypercone_exact_parity", || cell_hypercone_exact())?;
    }

    if matches_filter("ptx.dflash2_block_parity") {
        tracker.run_cell("ptx.dflash2_block_parity", || cell_dflash2_block())?;
    }

    Ok(())
}

fn cell_linear_nvfp4() -> Result<(), String> {
    let (ctx, stream, _target, kernels) = init_ptx_context()?;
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
        // SAFETY: Buffers and kernel params match linear_nvfp4_f32 (T_CHUNK=8) contract.
        unsafe {
            kernels
                .linear_nvfp4_f32
                .launch(
                    (n_u.div_ceil(8), t_u.div_ceil(8), 1),
                    (128, 1, 1),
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
            a8 += (*rn).div_ceil(8);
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
                        (sn.div_ceil(8), t_u.div_ceil(8), 1),
                        (128, 1, 1),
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
                .launch((a8, t_u.div_ceil(8), 1), (128, 1, 1), 0, &stream, false, &mut p_4w8)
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
                (cn_u.div_ceil(8), 1, 1),
                (128, 1, 1),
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
    // SAFETY: gr_down_silu_inject_batch launches 8 warps/row across (row, t) for [0..lowrank + s_streams).
    unsafe {
        kernels
            .gr_down_silu_inject_batch
            .launch(
                (lr_u + s_u, t_u, 1),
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
                (h_u.div_ceil(8), t_u.div_ceil(8), 1),
                (128, 1, 1),
                t_u.min(8) * lr_u * 4,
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
            .launch((h_u.div_ceil(4), 1, 1), (128, 1, 1), lr_u * 4, &stream, false, &mut up1_params)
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
    // SAFETY: SMEM 16384 B (or h_u*2 MonoSlot) stages K_SLICE=1024 f16x2 across active tokens.
    unsafe {
        kernels
            .moe_up_swiglu_nvfp4_dedup
            .launch(
                (inter_u.div_ceil(4), max_u, 1),
                (128, 1, 1),
                16384.max(h_u * 2),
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
    // SAFETY: SMEM 8192 B (or inter_u*2 MonoSlot) stages the intermediate SwiGLU slice across 8 rows/CTA.
    unsafe {
        kernels
            .moe_down_combine_nvfp4_dedup
            .launch(
                (h_u.div_ceil(8), max_u, 1),
                (128, 1, 1),
                8192.max(inter_u * 2),
                &stream,
                false,
                &mut dn_p,
            )
            .map_err(|e| e.to_string())?;
    }

    let mut y_gpu = vec![0.0f32; t_count * top_k * h_dim];
    let mut ucnt_h = [0u32; 1];
    y_accum_dev.dtoh_async(&mut y_gpu, &stream).map_err(|e| e.to_string())?;
    uniq_cnt_dev.dtoh_async(&mut ucnt_h, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;
    if ucnt_h[0] != 6 {
        return Err(format!("expected 6 unique experts, got {}", ucnt_h[0]));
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
                .launch((64, 1, 1), (128, 1, 1), 8 * h_u * 2, &stream, false, &mut scr_cs)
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
        kernels.lm_head_screen_nvfp4_exact.launch((64, 1, 1), (128, 1, 1), 8 * h_u * 2, &stream, false, &mut scr_t).map_err(|e| e.to_string())?;
        kernels.lm_head_verify_surviving_bf16.launch((64, 1, 1), (128, 1, 1), 0, &stream, false, &mut ver_t).map_err(|e| e.to_string())?;
        kernels.lm_head_unpack_argmax.launch((1, 1, 1), (64, 1, 1), 0, &stream, false, &mut up_t).map_err(|e| e.to_string())?;
    }
    let mut tok_tie = vec![0u32; 1];
    out_cs_dev.dtoh_async(&mut tok_tie, &stream).map_err(|e| e.to_string())?;
    stream.sync().map_err(|e| e.to_string())?;
    if tok_tie[0] != cpu_best_tie {
        return Err(format!("Cauchy-Schwarz near-tie mismatch: got {} != cpu {cpu_best_tie}", tok_tie[0]));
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
    let mut draft_out = vec![0u32; block_size];
    let mut acc_out = [0u32; 1];
    let mut pos_out = [0u32; 1];
    let mut nxt_out = [0u32; 1];
    conv_out_dev.dtoh_async(&mut conv_h, &stream).map_err(|e| e.to_string())?;
    ci_dev.dtoh_async(&mut cand_h, &stream).map_err(|e| e.to_string())?;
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
            .launch((snq_u, sblk_u, 1), (32, 1, 1), 0, &stream, false, &mut swa_c_p)
            .map_err(|e| e.to_string())?;
        kernels
            .dflash_rope_swa_attn
            .launch((snq_u, sblk_u, 1), (32, 1, 1), 0, &stream, false, &mut swa_nc_p)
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
