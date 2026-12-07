use super::builder::{PtxKernel, PtxModule, PtxReg, PtxTarget, PtxType};

pub fn build_gr_ple_module(target: PtxTarget) -> String {
    let mut m = PtxModule::new(target);

    m.add_kernel("embed_gather_4stream", emit_embed_gather_4stream);
    m.add_kernel("gr_norm_grouped", emit_gr_norm_grouped);
    m.add_kernel("gr_down_silu_inject", emit_gr_down_silu_inject);
    m.add_kernel("gr_down_silu_inject_t1", emit_gr_down_silu_inject_t1);
    m.add_kernel("gr_down_silu_inject_batch", emit_gr_down_silu_inject_batch);
    m.add_kernel("gr_down_mma_splitk", emit_gr_down_mma_splitk);
    m.add_kernel("gr_down_mma_packed_splitk", emit_gr_down_mma_packed_splitk);
    m.add_kernel("gr_down_splitk_reduce", emit_gr_down_splitk_reduce);
    m.add_kernel("gr_down_silu_inject_fp8_t1", emit_gr_down_silu_inject_fp8_t1);
    m.add_kernel("gr_down_silu_inject_fp8_batch", emit_gr_down_silu_inject_fp8_batch);
    m.add_kernel("gr_up_mix_reduce", emit_gr_up_mix_reduce);
    m.add_kernel("gr_up_mix_reduce_t1", |k| emit_gr_up_mix_reduce_mma(k, true));
    m.add_kernel("gr_up_mix_reduce_batch", |k| emit_gr_up_mix_reduce_mma(k, false));
    m.add_kernel("gr_up_mix_reduce_packed_t1", |k| emit_gr_up_mix_reduce_packed_mma(k, true));
    m.add_kernel("gr_up_mix_reduce_packed_batch", |k| emit_gr_up_mix_reduce_packed_mma(k, false));
    m.add_kernel("gr_up_mix_reduce_fp8_t1", emit_gr_up_mix_reduce_fp8_t1);
    m.add_kernel("gr_up_mix_reduce_fp8_batch", emit_gr_up_mix_reduce_fp8_batch);
    m.add_kernel("gr_residual_inject", emit_gr_residual_inject);
    m.add_kernel("ple_dequant_fp8", emit_ple_dequant_fp8);
    m.add_kernel("ple_gate_gv_conv_norm", emit_ple_gate_gv_conv_norm);
    m.add_kernel("ple_dilated_conv_inject", emit_ple_dilated_conv_inject);
    m.add_kernel("ple_conv_commit", emit_ple_conv_commit);
    m.add_kernel("gr_collapse_streams", emit_gr_collapse_streams);

    m.finish()
}

/// Packs a row-major `[rows, cols]` BF16 (`u16`) weight matrix into pre-swizzled `16x32` MMA tiles
/// so each warp reads its `m16n8k16` operands in two direct `ld.global.nc.v4.b32` loads without `shfl.sync`.
pub fn pack_bf16_mma_16x32(src: &[u16], rows: usize, cols: usize) -> Vec<u16> {
    let n_tiles = rows.div_ceil(16);
    let k_blocks = cols.div_ceil(32);
    let mut out = vec![0u16; n_tiles * k_blocks * 512];
    let at = |r: usize, c: usize| -> u16 {
        if r < rows && c < cols {
            src[r * cols + c]
        } else {
            0
        }
    };
    for rt in 0..n_tiles {
        for kb in 0..k_blocks {
            let tile_base = (rt * k_blocks + kb) * 512;
            let k0 = kb * 32;
            for half in 0..2 {
                for lane in 0..32 {
                    let gid = lane >> 2;
                    let tig = lane & 3;
                    let row = rt * 16 + half * 8 + gid;
                    let dst = tile_base + half * 256 + lane * 8;
                    out[dst] = at(row, k0 + tig * 2);
                    out[dst + 1] = at(row, k0 + tig * 2 + 1);
                    out[dst + 2] = at(row, k0 + 8 + tig * 2);
                    out[dst + 3] = at(row, k0 + 8 + tig * 2 + 1);
                    out[dst + 4] = at(row, k0 + 16 + tig * 2);
                    out[dst + 5] = at(row, k0 + 16 + tig * 2 + 1);
                    out[dst + 6] = at(row, k0 + 24 + tig * 2);
                    out[dst + 7] = at(row, k0 + 24 + tig * 2 + 1);
                }
            }
        }
    }
    out
}

fn emit_embed_gather_4stream(k: &mut PtxKernel) {
    let tok_ids = k.param_u64("tok_ids");
    let embed_w = k.param_u64("embed_w");
    let out_x = k.param_u64("out_x");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let s_streams = k.param_u32("s_streams");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {cid}, {t_count};"));
    let l_done = k.label("done");
    k.bra_if(p_t, &l_done);

    let tid_ptr = k.addr_add_u32_elem(tok_ids, cid, 4);
    let tok_id = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {tok_id}, [{tid_ptr}];"));

    let row_off = k.reg(PtxType::U64);
    let src_row = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {tok_id}, {h_dim};"));
    k.emit(format!("shl.b64 {row_off}, {row_off}, 1;"));
    k.emit(format!("add.u64 {src_row}, {embed_w}, {row_off};"));

    let col = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {col}, {tid}, 2;"));
    let l_col = k.label("col");
    let l_col_end = k.label("col_end");
    let p_col = k.reg(PtxType::Pred);

    k.emit_label(&l_col);
    k.emit(format!("setp.ge.u32 {p_col}, {col}, {h_dim};"));
    k.bra_if(p_col, &l_col_end);

    let sp = k.addr_add_u32_elem(src_row, col, 2);
    let v0 = k.reg(PtxType::B32);
    let v1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{v0}, {v1}}}, [{sp}];"));

    let s_idx = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {s_idx}, 0;"));
    let l_s = k.label("s");
    let l_s_end = k.label("s_end");
    let p_s = k.reg(PtxType::Pred);
    k.emit_label(&l_s);
    k.emit(format!("setp.ge.u32 {p_s}, {s_idx}, {s_streams};"));
    k.bra_if(p_s, &l_s_end);

    let dst_row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {dst_row}, {cid}, {s_streams}, {s_idx};"));
    let dst_elem = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {dst_elem}, {dst_row}, {h_dim}, {col};"));
    let dp = k.addr_add_u32_elem(out_x, dst_elem, 2);
    k.emit(format!("st.global.v2.b32 [{dp}], {{{v0}, {v1}}};"));
    k.emit(format!("add.u32 {s_idx}, {s_idx}, 1;"));
    k.bra(&l_s);
    k.emit_label(&l_s_end);

    k.emit(format!("add.u32 {col}, {col}, 1024;"));
    k.bra(&l_col);
    k.emit_label(&l_col_end);
    k.emit_label(&l_done);
    k.ret();
}

/// Computes per-stream RMSNorm `(x / rms(x)) * (w + add_one)` where `add_one` is 1.0 or 0.0.
/// Grid: `(t_count * s_streams, 1, 1)`, Block: `256`.
fn emit_gr_norm_grouped(k: &mut PtxKernel) {
    let x = k.param_u64("x");
    let w = k.param_u64("w");
    let out = k.param_u64("out");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let s_streams = k.param_u32("s_streams");
    let w_stride = k.param_u32("w_stride");
    let add_one = k.param_f32("add_one");
    let eps = k.param_f32("eps");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(32);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let lane = k.lane_id(tid);
    let wid = k.warp_id(tid);

    let total_rows = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {total_rows}, {t_count}, {s_streams};"));
    let p_done = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_done}, {cid}, {total_rows};"));
    let l_done = k.label("done");
    k.bra_if(p_done, &l_done);

    let t_idx = k.reg(PtxType::U32);
    let s_idx = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {t_idx}, {cid}, {s_streams};"));
    k.emit(format!("rem.u32 {s_idx}, {cid}, {s_streams};"));
    let _ = t_idx;

    let row_off = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {cid}, {h_dim};"));
    k.emit(format!("shl.b64 {row_off}, {row_off}, 1;"));
    let row_in = k.reg(PtxType::U64);
    let row_out = k.reg(PtxType::U64);
    k.emit(format!("add.u64 {row_in}, {x}, {row_off};"));
    k.emit(format!("add.u64 {row_out}, {out}, {row_off};"));

    let w_off = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off}, {s_idx}, {w_stride};"));
    k.emit(format!("shl.b64 {w_off}, {w_off}, 2;"));
    let w_row = k.reg(PtxType::U64);
    k.emit(format!("add.u64 {w_row}, {w}, {w_off};"));

    let sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq}, 0f00000000;"));
    k.pdl_wait();

    // Single-pass register-cached v4 path when h_dim <= 2048, h_dim % 8 == 0, w_stride % 4 == 0.
    let l_slow = k.label("norm_slow");
    let p_le2048 = k.reg(PtxType::Pred);
    let h_rem7 = k.reg(PtxType::U32);
    let w_rem3 = k.reg(PtxType::U32);
    let p_h8 = k.reg(PtxType::Pred);
    let p_w4 = k.reg(PtxType::Pred);
    let p_hw = k.reg(PtxType::Pred);
    let p_fast = k.reg(PtxType::Pred);
    k.emit(format!("setp.le.u32 {p_le2048}, {h_dim}, 2048;"));
    k.emit(format!("and.b32 {h_rem7}, {h_dim}, 7;"));
    k.emit(format!("and.b32 {w_rem3}, {w_stride}, 3;"));
    k.emit(format!("setp.eq.u32 {p_h8}, {h_rem7}, 0;"));
    k.emit(format!("setp.eq.u32 {p_w4}, {w_rem3}, 0;"));
    k.emit(format!("and.pred {p_hw}, {p_h8}, {p_w4};"));
    k.emit(format!("and.pred {p_fast}, {p_le2048}, {p_hw};"));
    k.bra_if_not(p_fast, &l_slow);
    {
        let d_fast = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {d_fast}, {tid}, 3;"));
        let p_in = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_in}, {d_fast}, {h_dim};"));
        let xf = k.reg_array(PtxType::F32, 8);
        for &xr in &xf {
            k.emit(format!("mov.f32 {xr}, 0f00000000;"));
        }
        let l_sk_ld = k.label("f_sk_ld");
        k.bra_if_not(p_in, &l_sk_ld);
        let xp = k.addr_add_u32_elem(row_in, d_fast, 2);
        let xv = k.ld_global_nc_v4_b32(xp);
        for i in 0..4usize {
            let (f0, f1) = k.bf16x2_to_f32_pair(xv[i]);
            k.emit(format!("mov.f32 {}, {f0};", xf[i * 2]));
            k.emit(format!("mov.f32 {}, {f1};", xf[i * 2 + 1]));
            k.emit(format!("fma.rn.f32 {sq}, {f0}, {f0}, {sq};"));
            k.emit(format!("fma.rn.f32 {sq}, {f1}, {f1}, {sq};"));
        }
        k.emit_label(&l_sk_ld);

        let wsum = k.warp_reduce_sum_f32(sq);
        let p_l0 = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {wid}, 4, {smem};"));
        k.emit(format!("@{p_l0} st.shared.f32 [{sp}], {wsum};"));
        k.bar_sync();

        let p_w0 = k.reg(PtxType::Pred);
        let p_w0_l8 = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
        let p_l8 = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_l8}, {lane}, 8;"));
        k.emit(format!("and.pred {p_w0_l8}, {p_w0}, {p_l8};"));
        let bval = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {bval}, 0f00000000;"));
        let lp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {smem};"));
        k.emit(format!("@{p_w0_l8} ld.shared.f32 {bval}, [{lp}];"));
        let bsum = k.warp_reduce_sum_f32(bval);
        let h_f = k.reg(PtxType::F32);
        k.emit(format!("cvt.rn.f32.u32 {h_f}, {h_dim};"));
        let mean = k.reg(PtxType::F32);
        let var = k.reg(PtxType::F32);
        let inv = k.reg(PtxType::F32);
        k.emit(format!("div.rn.f32 {mean}, {bsum}, {h_f};"));
        k.emit(format!("add.f32 {var}, {mean}, {eps};"));
        k.emit(format!("rsqrt.approx.ftz.f32 {inv}, {var};"));
        let p_zero = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_zero}, {tid}, 0;"));
        k.emit(format!("@{p_zero} st.shared.f32 [{smem}], {inv};"));
        k.bar_sync();
        let rms_inv = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {rms_inv}, [{smem}];"));

        k.bra_if_not(p_in, &l_done);
        let wp_lo = k.addr_add_u32_elem(w_row, d_fast, 4);
        let mut w_regs = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
        for r in &mut w_regs {
            *r = k.reg(PtxType::F32);
        }
        k.emit(format!(
            "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{wp_lo}];",
            w_regs[0], w_regs[1], w_regs[2], w_regs[3]
        ));
        k.emit(format!(
            "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{wp_lo}+16];",
            w_regs[4], w_regs[5], w_regs[6], w_regs[7]
        ));
        let mut pk = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        for i in 0..4usize {
            let s0 = k.reg(PtxType::F32);
            let s1 = k.reg(PtxType::F32);
            let y0 = k.reg(PtxType::F32);
            let y1 = k.reg(PtxType::F32);
            k.emit(format!("add.f32 {s0}, {}, {add_one};", w_regs[i * 2]));
            k.emit(format!("add.f32 {s1}, {}, {add_one};", w_regs[i * 2 + 1]));
            k.emit(format!("mul.f32 {y0}, {}, {rms_inv};", xf[i * 2]));
            k.emit(format!("mul.f32 {y0}, {y0}, {s0};"));
            k.emit(format!("mul.f32 {y1}, {}, {rms_inv};", xf[i * 2 + 1]));
            k.emit(format!("mul.f32 {y1}, {y1}, {s1};"));
            pk[i] = k.f32_pair_to_bf16x2(y0, y1);
        }
        let op = k.addr_add_u32_elem(row_out, d_fast, 2);
        k.st_global_v4_b32(op, pk);
        k.bra(&l_done);
    }
    k.emit_label(&l_slow);

    let d = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d}, {tid}, 1;"));
    let l_pass1 = k.label("p1");
    let l_pass1_end = k.label("p1_end");
    let p1 = k.reg(PtxType::Pred);
    k.emit_label(&l_pass1);
    k.emit(format!("setp.ge.u32 {p1}, {d}, {h_dim};"));
    k.bra_if(p1, &l_pass1_end);
    let xp = k.addr_add_u32_elem(row_in, d, 2);
    let raw = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {raw}, [{xp}];"));
    let (x0, x1) = k.bf16x2_to_f32_pair(raw);
    k.emit(format!("fma.rn.f32 {sq}, {x0}, {x0}, {sq};"));
    k.emit(format!("fma.rn.f32 {sq}, {x1}, {x1}, {sq};"));
    k.emit(format!("add.u32 {d}, {d}, 512;"));
    k.bra(&l_pass1);
    k.emit_label(&l_pass1_end);

    let wsum = k.warp_reduce_sum_f32(sq);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {wid}, 4, {smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{sp}], {wsum};"));
    k.bar_sync();

    let p_w0 = k.reg(PtxType::Pred);
    let p_w0_l8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    let p_l8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_l8}, {lane}, 8;"));
    k.emit(format!("and.pred {p_w0_l8}, {p_w0}, {p_l8};"));
    let bval = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {bval}, 0f00000000;"));
    let lp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {smem};"));
    k.emit(format!("@{p_w0_l8} ld.shared.f32 {bval}, [{lp}];"));
    let bsum = k.warp_reduce_sum_f32(bval);
    let h_f = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {h_f}, {h_dim};"));
    let mean = k.reg(PtxType::F32);
    let var = k.reg(PtxType::F32);
    let inv = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {mean}, {bsum}, {h_f};"));
    k.emit(format!("add.f32 {var}, {mean}, {eps};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {inv}, {var};"));
    let p_zero = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_zero}, {tid}, 0;"));
    k.emit(format!("@{p_zero} st.shared.f32 [{smem}], {inv};"));
    k.bar_sync();
    let rms_inv = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {rms_inv}, [{smem}];"));

    k.emit(format!("shl.b32 {d}, {tid}, 1;"));
    let l_pass2 = k.label("p2");
    let l_pass2_end = k.label("p2_end");
    let p2 = k.reg(PtxType::Pred);
    k.emit_label(&l_pass2);
    k.emit(format!("setp.ge.u32 {p2}, {d}, {h_dim};"));
    k.bra_if(p2, &l_pass2_end);
    let xp2 = k.addr_add_u32_elem(row_in, d, 2);
    let wp2 = k.addr_add_u32_elem(w_row, d, 4);
    let op2 = k.addr_add_u32_elem(row_out, d, 2);
    let raw2 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {raw2}, [{xp2}];"));
    let (x0, x1) = k.bf16x2_to_f32_pair(raw2);
    let w0 = k.reg(PtxType::F32);
    let w1 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.v2.f32 {{{w0}, {w1}}}, [{wp2}];"));
    let s0 = k.reg(PtxType::F32);
    let s1 = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {s0}, {w0}, {add_one};"));
    k.emit(format!("add.f32 {s1}, {w1}, {add_one};"));
    let y0 = k.reg(PtxType::F32);
    let y1 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {y0}, {x0}, {rms_inv};"));
    k.emit(format!("mul.f32 {y0}, {y0}, {s0};"));
    k.emit(format!("mul.f32 {y1}, {x1}, {rms_inv};"));
    k.emit(format!("mul.f32 {y1}, {y1}, {s1};"));
    let packed = k.f32_pair_to_bf16x2(y0, y1);
    k.emit(format!("st.global.b32 [{op2}], {packed};"));
    k.emit(format!("add.u32 {d}, {d}, 512;"));
    k.bra(&l_pass2);
    k.emit_label(&l_pass2_end);
    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Computes `r[t, 0..lowrank] = bf16(silu((down_w @ xn[t]) * inv_s))` and
/// `inj[t, 0..s_streams] = 2 * sigmoid((inj_w @ xn[t]) * inv_s)` across `T <= 16` tokens
/// reading `down_w` and `inj_w` from DRAM only once per batch.
/// Grid: `(ceil((lowrank + s_streams) / 4), 1, 1)`, Block: `128` (4 warps, 1 warp/row).
fn emit_gr_down_silu_inject(k: &mut PtxKernel) {
    const T_MAX: usize = 16;
    let xn = k.param_u64("xn");
    let down_w = k.param_u64("down_w");
    let inj_w = k.param_u64("inj_w");
    let out_r = k.param_u64("out_r");
    let out_inj = k.param_u64("out_inj");
    let t_count = k.param_u32("t_count");
    let sh_dim = k.param_u32("sh_dim");
    let lowrank = k.param_u32("lowrank");
    let s_streams = k.param_u32("s_streams");

    k.set_maxntid(64);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid}, 2, {wid};"));
    let tot_rows = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {tot_rows}, {lowrank}, {s_streams};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_row}, {row}, {tot_rows};"));
    let l_done = k.label("done");
    k.bra_if(p_row, &l_done);

    let p_is_inj = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_is_inj}, {row}, {lowrank};"));
    let sub_row = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {sub_row}, {row}, {lowrank};"));

    let w_off_d = k.reg(PtxType::U64);
    let w_off_i = k.reg(PtxType::U64);
    let wp_d = k.reg(PtxType::U64);
    let wp_i = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off_d}, {row}, {sh_dim};"));
    k.emit(format!("shl.b64 {w_off_d}, {w_off_d}, 1;"));
    k.emit(format!("add.u64 {wp_d}, {down_w}, {w_off_d};"));
    k.emit(format!("mul.wide.u32 {w_off_i}, {sub_row}, {sh_dim};"));
    k.emit(format!("shl.b64 {w_off_i}, {w_off_i}, 1;"));
    k.emit(format!("add.u64 {wp_i}, {inj_w}, {w_off_i};"));
    k.emit(format!("selp.u64 {w_base}, {wp_i}, {wp_d}, {p_is_inj};"));

    let s_f = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {s_f}, {s_streams};"));
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let p_w_inj = k.reg(PtxType::Pred);
    let p_w_down = k.reg(PtxType::Pred);
    let p_n_inj = k.reg(PtxType::Pred);
    k.emit(format!("and.pred {p_w_inj}, {p_l0}, {p_is_inj};"));
    k.emit(format!("not.pred {p_n_inj}, {p_is_inj};"));
    k.emit(format!("and.pred {p_w_down}, {p_l0}, {p_n_inj};"));

    let p_t1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t1}, {t_count}, 1;"));
    let l_batch = k.label("batch");
    k.bra_if_not(p_t1, &l_batch);
    {
        let acc0 = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {acc0}, 0f00000000;"));
        let col = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {col}, {lane}, 3;"));
        let l_k1 = k.label("k1");
        let l_k1_end = k.label("k1_end");
        let p_k1 = k.reg(PtxType::Pred);
        k.emit_label(&l_k1);
        k.emit(format!("setp.ge.u32 {p_k1}, {col}, {sh_dim};"));
        k.bra_if(p_k1, &l_k1_end);
        let wptr = k.addr_add_u32_elem(w_base, col, 2);
        let xptr = k.addr_add_u32_elem(xn, col, 2);
        let wv = k.ld_global_nc_v4_b32(wptr);
        let xv = k.ld_global_nc_v4_b32(xptr);
        for i in 0..4 {
            let (w0, w1) = k.bf16x2_to_f32_pair(wv[i]);
            let (x0, x1) = k.bf16x2_to_f32_pair(xv[i]);
            k.emit(format!("fma.rn.f32 {acc0}, {w0}, {x0}, {acc0};"));
            k.emit(format!("fma.rn.f32 {acc0}, {w1}, {x1}, {acc0};"));
        }
        k.emit(format!("add.u32 {col}, {col}, 256;"));
        k.bra(&l_k1);
        k.emit_label(&l_k1_end);

        let sum = k.warp_reduce_sum_f32(acc0);
        let scaled = k.reg(PtxType::F32);
        k.emit(format!("div.rn.f32 {scaled}, {sum}, {s_f};"));
        let sig_v = k.sigmoid_f32(scaled);
        let silu_v = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {silu_v}, {scaled}, {sig_v};"));
        let two_sig = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {two_sig}, {sig_v}, 0f40000000;"));
        let bf = k.f32_to_bf16(silu_v);
        let ip = k.addr_add_u32_elem(out_inj, sub_row, 4);
        k.emit(format!("@{p_w_inj} st.global.f32 [{ip}], {two_sig};"));
        let rp = k.addr_add_u32_elem(out_r, row, 2);
        k.emit(format!("@{p_w_down} st.global.b16 [{rp}], {bf};"));
        k.bra(&l_done);
    }
    k.emit_label(&l_batch);

    let mut acc = [PtxReg { id: 0, ty: PtxType::F32 }; T_MAX];
    for t in 0..T_MAX {
        acc[t] = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {}, 0f00000000;", acc[t]));
    }

    let col = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {col}, {lane}, 3;"));
    let l_k = k.label("k");
    let l_k_end = k.label("k_end");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_k);
    k.emit(format!("setp.ge.u32 {p_k}, {col}, {sh_dim};"));
    k.bra_if(p_k, &l_k_end);

    let wptr = k.addr_add_u32_elem(w_base, col, 2);
    let wv = k.ld_global_nc_v4_b32(wptr);
    let mut wf = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
    for i in 0..4 {
        let (a, b) = k.bf16x2_to_f32_pair(wv[i]);
        wf[i * 2] = a;
        wf[i * 2 + 1] = b;
    }

    let l_kt_done = k.label("ktd");
    for t in 0..T_MAX {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_count};"));
        k.bra_if(p_t, &l_kt_done);
        let xe = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xe}, {t}, {sh_dim}, {col};"));
        let xp = k.addr_add_u32_elem(xn, xe, 2);
        let xv = k.ld_global_nc_v4_b32(xp);
        for i in 0..4 {
            let (x0, x1) = k.bf16x2_to_f32_pair(xv[i]);
            k.emit(format!("fma.rn.f32 {}, {}, {x0}, {};", acc[t], wf[i * 2], acc[t]));
            k.emit(format!("fma.rn.f32 {}, {}, {x1}, {};", acc[t], wf[i * 2 + 1], acc[t]));
        }
    }
    k.emit_label(&l_kt_done);

    k.emit(format!("add.u32 {col}, {col}, 256;"));
    k.bra(&l_k);
    k.emit_label(&l_k_end);

    for t in 0..T_MAX {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_count};"));
        k.bra_if(p_t, &l_done);

        let sum = k.warp_reduce_sum_f32(acc[t]);
        let scaled = k.reg(PtxType::F32);
        k.emit(format!("div.rn.f32 {scaled}, {sum}, {s_f};"));
        let sig_v = k.sigmoid_f32(scaled);
        let silu_v = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {silu_v}, {scaled}, {sig_v};"));
        let two_sig = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {two_sig}, {sig_v}, 0f40000000;"));
        let bf = k.f32_to_bf16(silu_v);

        let inj_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {inj_idx}, {t}, {s_streams}, {sub_row};"));
        let ip = k.addr_add_u32_elem(out_inj, inj_idx, 4);
        k.emit(format!("@{p_w_inj} st.global.f32 [{ip}], {two_sig};"));

        let r_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r_idx}, {t}, {lowrank}, {row};"));
        let rp = k.addr_add_u32_elem(out_r, r_idx, 2);
        k.emit(format!("@{p_w_down} st.global.b16 [{rp}], {bf};"));
    }
    k.emit_label(&l_done);
    k.ret();
}

/// Fused HC up-projection and weighted stream collapse using `[H, S, lowrank]` permuted `up_w`.
/// 4 warps/CTA (`d_idx = cid * 4 + wid`); inside each warp 8-lane sub-warps (`s_idx = lane >> 3`,
/// `sub_lane = lane & 7`) load `v4.b32` weights cleanly coalesced, reduce via `oct_reduce_sum_f32`,
/// and collapse 4 streams in-register via `subwarp4_strided_reduce_sum_f32`.
/// Grid: `(ceil(h_dim / 4), 1, 1)`, Block: `128`, dynamic SMEM: `t_count * lowrank * 4` B.
fn emit_gr_up_mix_reduce(k: &mut PtxKernel) {
    const T_MAX: usize = 16;
    let xn = k.param_u64("xn");
    let r = k.param_u64("r");
    let up_perm = k.param_u64("up_perm");
    let out_x = k.param_u64("out_x");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let lowrank = k.param_u32("lowrank");
    let s_streams = k.param_u32("s_streams");

    k.set_maxntid(128);
    let smem_r = k.dyn_smem_u32();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    // Cooperatively load r[0..T, 0..lowrank] into dynamic SMEM as f32.
    let n_r = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {n_r}, {t_count}, {lowrank};"));
    let ri = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {ri}, {tid}, 1;"));
    let l_r = k.label("lr");
    let l_r_end = k.label("lr_end");
    let p_r = k.reg(PtxType::Pred);
    k.emit_label(&l_r);
    k.emit(format!("setp.ge.u32 {p_r}, {ri}, {n_r};"));
    k.bra_if(p_r, &l_r_end);
    let rp = k.addr_add_u32_elem(r, ri, 2);
    let raw = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {raw}, [{rp}];"));
    let (rf0, rf1) = k.bf16x2_to_f32_pair(raw);
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {ri}, 4, {smem_r};"));
    k.emit(format!("st.shared.v2.f32 [{sp}], {{{rf0}, {rf1}}};"));
    k.emit(format!("add.u32 {ri}, {ri}, 256;"));
    k.bra(&l_r);
    k.emit_label(&l_r_end);
    k.bar_sync();

    let l_done = k.label("done");
    let d_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d_idx}, {cid}, 4, {wid};"));
    let p_d = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_d}, {d_idx}, {h_dim};"));
    k.bra_if(p_d, &l_done);

    let s_idx = k.reg(PtxType::U32);
    let sub_lane = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {s_idx}, {lane}, 3;"));
    k.emit(format!("and.b32 {sub_lane}, {lane}, 7;"));

    let p_s = k.reg(PtxType::Pred);
    let p_sub0 = k.reg(PtxType::Pred);
    let p_sub0_s = k.reg(PtxType::Pred);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_s}, {s_idx}, {s_streams};"));
    k.emit(format!("setp.eq.u32 {p_sub0}, {sub_lane}, 0;"));
    k.emit(format!("and.pred {p_sub0_s}, {p_sub0}, {p_s};"));
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));

    let sh_f = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {sh_f}, {s_streams};"));

    let up_row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {up_row}, {d_idx}, {s_streams}, {s_idx};"));
    let up_off = k.reg(PtxType::U64);
    let up_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {up_off}, {up_row}, {lowrank};"));
    k.emit(format!("shl.b64 {up_off}, {up_off}, 1;"));
    k.emit(format!("add.u64 {up_base}, {up_perm}, {up_off};"));

    let p_t1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t1}, {t_count}, 1;"));
    let l_batch = k.label("batch");
    k.bra_if_not(p_t1, &l_batch);
    {
        let dot0 = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {dot0}, 0f00000000;"));
        let k_idx = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {k_idx}, {sub_lane}, 3;"));
        let l_k1 = k.label("k1");
        let l_k1_end = k.label("k1_end");
        let p_k1 = k.reg(PtxType::Pred);
        k.emit_label(&l_k1);
        k.emit(format!("setp.ge.u32 {p_k1}, {k_idx}, {lowrank};"));
        k.bra_if(p_k1, &l_k1_end);

        let up_p = k.addr_add_u32_elem(up_base, k_idx, 2);
        let rs_off = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {rs_off}, {k_idx}, 4, {smem_r};"));
        let mut wr = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        let rf = [
            k.reg(PtxType::F32),
            k.reg(PtxType::F32),
            k.reg(PtxType::F32),
            k.reg(PtxType::F32),
            k.reg(PtxType::F32),
            k.reg(PtxType::F32),
            k.reg(PtxType::F32),
            k.reg(PtxType::F32),
        ];
        for i in 0..4 {
            wr[i] = k.reg(PtxType::B32);
            k.emit(format!("mov.b32 {}, 0;", wr[i]));
        }
        k.emit(format!(
            "@{p_s} ld.global.nc.v4.b32 {{{}, {}, {}, {}}}, [{up_p}];",
            wr[0], wr[1], wr[2], wr[3]
        ));
        k.emit(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{rs_off}];",
            rf[0], rf[1], rf[2], rf[3]
        ));
        k.emit(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{rs_off}+16];",
            rf[4], rf[5], rf[6], rf[7]
        ));
        for i in 0..4 {
            let (u0, u1) = k.bf16x2_to_f32_pair(wr[i]);
            k.emit(format!("fma.rn.f32 {dot0}, {u0}, {}, {dot0};", rf[i * 2]));
            k.emit(format!("fma.rn.f32 {dot0}, {u1}, {}, {dot0};", rf[i * 2 + 1]));
        }
        k.emit(format!("add.u32 {k_idx}, {k_idx}, 64;"));
        k.bra(&l_k1);
        k.emit_label(&l_k1_end);

        let dot_s = k.oct_reduce_sum_f32(dot0);
        let g = k.sigmoid_f32(dot_s);
        let xn_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xn_idx}, {s_idx}, {h_dim}, {d_idx};"));
        let xnp = k.addr_add_u32_elem(xn, xn_idx, 2);
        let x_raw = k.reg(PtxType::U16);
        k.emit(format!("mov.u16 {x_raw}, 0;"));
        k.emit(format!("@{p_sub0_s} ld.global.nc.u16 {x_raw}, [{xnp}];"));
        let x_f = k.bf16_to_f32(x_raw);
        let contrib = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {contrib}, {g}, {x_f};"));
        k.emit(format!("@!{p_sub0_s} mov.f32 {contrib}, 0f00000000;"));
        let sum = k.subwarp4_strided_reduce_sum_f32(contrib);
        k.emit(format!("div.rn.f32 {sum}, {sum}, {sh_f};"));
        let bf = k.f32_to_bf16(sum);
        let op = k.addr_add_u32_elem(out_x, d_idx, 2);
        k.emit(format!("@{p_l0} st.global.b16 [{op}], {bf};"));
        k.bra(&l_done);
    }
    k.emit_label(&l_batch);

    let mut dots = [PtxReg { id: 0, ty: PtxType::F32 }; T_MAX];
    for t in 0..T_MAX {
        dots[t] = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {}, 0f00000000;", dots[t]));
    }

    let k_idx = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {k_idx}, {sub_lane}, 3;"));
    let l_k = k.label("k");
    let l_k_end = k.label("k_end");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_k);
    k.emit(format!("setp.ge.u32 {p_k}, {k_idx}, {lowrank};"));
    k.bra_if(p_k, &l_k_end);

    let up_p = k.addr_add_u32_elem(up_base, k_idx, 2);
    let mut wr = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
    for i in 0..4 {
        wr[i] = k.reg(PtxType::B32);
        k.emit(format!("mov.b32 {}, 0;", wr[i]));
    }
    k.emit(format!(
        "@{p_s} ld.global.nc.v4.b32 {{{}, {}, {}, {}}}, [{up_p}];",
        wr[0], wr[1], wr[2], wr[3]
    ));
    let mut uf = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
    for i in 0..4 {
        let (a, b) = k.bf16x2_to_f32_pair(wr[i]);
        uf[i * 2] = a;
        uf[i * 2 + 1] = b;
    }

    let l_kt_done = k.label("ktd");
    for t in 0..T_MAX {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_count};"));
        k.bra_if(p_t, &l_kt_done);
        let rs_off = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {rs_off}, {t}, {lowrank}, {k_idx};"));
        k.emit(format!("mad.lo.u32 {rs_off}, {rs_off}, 4, {smem_r};"));
        let r0 = k.reg(PtxType::F32);
        let r1 = k.reg(PtxType::F32);
        let r2 = k.reg(PtxType::F32);
        let r3 = k.reg(PtxType::F32);
        let r4 = k.reg(PtxType::F32);
        let r5 = k.reg(PtxType::F32);
        let r6 = k.reg(PtxType::F32);
        let r7 = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.v4.f32 {{{r0}, {r1}, {r2}, {r3}}}, [{rs_off}];"));
        k.emit(format!("ld.shared.v4.f32 {{{r4}, {r5}, {r6}, {r7}}}, [{rs_off}+16];"));
        for (idx, rreg) in [r0, r1, r2, r3, r4, r5, r6, r7].into_iter().enumerate() {
            k.emit(format!("fma.rn.f32 {}, {}, {rreg}, {};", dots[t], uf[idx], dots[t]));
        }
    }
    k.emit_label(&l_kt_done);

    k.emit(format!("add.u32 {k_idx}, {k_idx}, 64;"));
    k.bra(&l_k);
    k.emit_label(&l_k_end);

    for t in 0..T_MAX {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_count};"));
        k.bra_if(p_t, &l_done);

        let dot_s = k.oct_reduce_sum_f32(dots[t]);
        let g = k.sigmoid_f32(dot_s);
        let xn_row = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xn_row}, {t}, {s_streams}, {s_idx};"));
        let xn_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xn_idx}, {xn_row}, {h_dim}, {d_idx};"));
        let xnp = k.addr_add_u32_elem(xn, xn_idx, 2);
        let x_raw = k.reg(PtxType::U16);
        k.emit(format!("mov.u16 {x_raw}, 0;"));
        k.emit(format!("@{p_sub0_s} ld.global.nc.u16 {x_raw}, [{xnp}];"));
        let x_f = k.bf16_to_f32(x_raw);
        let contrib = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {contrib}, {g}, {x_f};"));
        k.emit(format!("@!{p_sub0_s} mov.f32 {contrib}, 0f00000000;"));

        let sum = k.subwarp4_strided_reduce_sum_f32(contrib);
        k.emit(format!("div.rn.f32 {sum}, {sum}, {sh_f};"));
        let bf = k.f32_to_bf16(sum);
        let o_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {o_idx}, {t}, {h_dim}, {d_idx};"));
        let op = k.addr_add_u32_elem(out_x, o_idx, 2);
        k.emit(format!("@{p_l0} st.global.b16 [{op}], {bf};"));
    }

    k.emit_label(&l_done);
    k.ret();
}

/// Dedicated T=1 GR down-projection + SiLU + inject gating (`256` threads = 8 warps/row, `v4.stream` loads).
/// Grid: `(tot_rows, 1, 1)`, Block: `256`, Static SMEM: `32 B`.
fn emit_gr_down_silu_inject_t1(k: &mut PtxKernel) {
    let xn = k.param_u64("xn");
    let down_w = k.param_u64("down_w");
    let inj_w = k.param_u64("inj_w");
    let out_r = k.param_u64("out_r");
    let out_inj = k.param_u64("out_inj");
    let _t_count = k.param_u32("t_count");
    let sh_dim = k.param_u32("sh_dim");
    let lowrank = k.param_u32("lowrank");
    let s_streams = k.param_u32("s_streams");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(32);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let row = k.ctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let tot_rows = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {tot_rows}, {lowrank}, {s_streams};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_row}, {row}, {tot_rows};"));
    let l_done = k.label("done");
    k.bra_if(p_row, &l_done);

    let p_is_inj = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_is_inj}, {row}, {lowrank};"));
    let sub_row = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {sub_row}, {row}, {lowrank};"));

    let w_off_d = k.reg(PtxType::U64);
    let w_off_i = k.reg(PtxType::U64);
    let wp_d = k.reg(PtxType::U64);
    let wp_i = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off_d}, {row}, {sh_dim};"));
    k.emit(format!("shl.b64 {w_off_d}, {w_off_d}, 1;"));
    k.emit(format!("add.u64 {wp_d}, {down_w}, {w_off_d};"));
    k.emit(format!("mul.wide.u32 {w_off_i}, {sub_row}, {sh_dim};"));
    k.emit(format!("shl.b64 {w_off_i}, {w_off_i}, 1;"));
    k.emit(format!("add.u64 {wp_i}, {inj_w}, {w_off_i};"));
    k.emit(format!("selp.u64 {w_base}, {wp_i}, {wp_d}, {p_is_inj};"));
    k.pdl_wait();

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    let col = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {col}, {tid}, 3;"));
    let l_k = k.label("k");
    let l_ke = k.label("ke");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_k);
    k.emit(format!("setp.ge.u32 {p_k}, {col}, {sh_dim};"));
    k.bra_if(p_k, &l_ke);

    let col_end = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {col_end}, {col}, 8;"));
    let p_full8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.le.u32 {p_full8}, {col_end}, {sh_dim};"));
    let l_tail = k.label("tail");
    let l_knext = k.label("knext");
    k.bra_if_not(p_full8, &l_tail);
    let wptr = k.addr_add_u32_elem(w_base, col, 2);
    let xptr = k.addr_add_u32_elem(xn, col, 2);
    let wv = k.ld_global_nc_v4_stream(wptr, pol);
    let xv = k.ld_global_nc_v4_b32(xptr);
    for i in 0..4 {
        let (w0, w1) = k.bf16x2_to_f32_pair(wv[i]);
        let (x0, x1) = k.bf16x2_to_f32_pair(xv[i]);
        k.emit(format!("fma.rn.f32 {acc}, {w0}, {x0}, {acc};"));
        k.emit(format!("fma.rn.f32 {acc}, {w1}, {x1}, {acc};"));
    }
    k.bra(&l_knext);

    k.emit_label(&l_tail);
    for j in 0..8u32 {
        let cj = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {cj}, {col}, {j};"));
        let p_cj = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_cj}, {cj}, {sh_dim};"));
        let l_sk = k.label("skt");
        k.bra_if_not(p_cj, &l_sk);
        let wpj = k.addr_add_u32_elem(w_base, cj, 2);
        let xpj = k.addr_add_u32_elem(xn, cj, 2);
        let wr = k.reg(PtxType::U16);
        let xr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {wr}, [{wpj}];"));
        k.emit(format!("ld.global.nc.u16 {xr}, [{xpj}];"));
        let wf = k.bf16_to_f32(wr);
        let xf = k.bf16_to_f32(xr);
        k.emit(format!("fma.rn.f32 {acc}, {wf}, {xf}, {acc};"));
        k.emit_label(&l_sk);
    }

    k.emit_label(&l_knext);
    k.emit(format!("add.u32 {col}, {col}, 2048;"));
    k.bra(&l_k);
    k.emit_label(&l_ke);

    let w_sum = k.warp_reduce_sum_f32(acc);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let ws_p = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ws_p}, {wid}, 4, {smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{ws_p}], {w_sum};"));
    k.bar_sync();

    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.bra_if_not(p_w0, &l_done);

    let p_v8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_v8}, {lane}, 8;"));
    let part = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {part}, 0f00000000;"));
    let lp_p = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {lp_p}, {lane}, 4, {smem};"));
    k.emit(format!("@{p_v8} ld.shared.f32 {part}, [{lp_p}];"));
    let total = k.oct_reduce_sum_f32(part);

    k.bra_if_not(p_l0, &l_done);
    let s_f = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {s_f}, {s_streams};"));
    let scaled = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {scaled}, {total}, {s_f};"));
    let sig_v = k.sigmoid_f32(scaled);
    let silu_v = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {silu_v}, {scaled}, {sig_v};"));
    let two_sig = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {two_sig}, {sig_v}, 0f40000000;"));
    let bf = k.f32_to_bf16(silu_v);
    let ip = k.addr_add_u32_elem(out_inj, sub_row, 4);
    k.emit(format!("@{p_is_inj} st.global.f32 [{ip}], {two_sig};"));
    let rp = k.addr_add_u32_elem(out_r, row, 2);
    k.emit(format!("@!{p_is_inj} st.global.b16 [{rp}], {bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Batched GR down-projection + SiLU + inject gating (`256` threads = 8 warps/row, 1 CTA per `(row, 8-tok tile)`).
/// Streams `down_w`/`inj_w` once per 8-token tile with L2 evict-first while keeping `xn` hot,
/// using the exact warp -> `oct_reduce_sum_f32` tree order for 0-ULP parity with `_t1`.
/// Grid: `(tot_rows, ceil(t_count / 8), 1)`, Block: `256`, Static SMEM: `256 B`.
fn emit_gr_down_silu_inject_batch(k: &mut PtxKernel) {
    const T_CHUNK: usize = 8;

    let xn = k.param_u64("xn");
    let down_w = k.param_u64("down_w");
    let inj_w = k.param_u64("inj_w");
    let out_r = k.param_u64("out_r");
    let out_inj = k.param_u64("out_inj");
    let t_count = k.param_u32("t_count");
    let sh_dim = k.param_u32("sh_dim");
    let lowrank = k.param_u32("lowrank");
    let s_streams = k.param_u32("s_streams");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(T_CHUNK * 8 * 4);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let row = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let t0 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", T_CHUNK as u32));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_count};"));
    k.bra_if(p_t0, &l_done);

    let tot_rows = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {tot_rows}, {lowrank}, {s_streams};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_row}, {row}, {tot_rows};"));
    k.bra_if(p_row, &l_done);

    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_count}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", T_CHUNK as u32));

    let p_is_inj = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_is_inj}, {row}, {lowrank};"));
    let sub_row = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {sub_row}, {row}, {lowrank};"));

    let w_off_d = k.reg(PtxType::U64);
    let w_off_i = k.reg(PtxType::U64);
    let wp_d = k.reg(PtxType::U64);
    let wp_i = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off_d}, {row}, {sh_dim};"));
    k.emit(format!("shl.b64 {w_off_d}, {w_off_d}, 1;"));
    k.emit(format!("add.u64 {wp_d}, {down_w}, {w_off_d};"));
    k.emit(format!("mul.wide.u32 {w_off_i}, {sub_row}, {sh_dim};"));
    k.emit(format!("shl.b64 {w_off_i}, {w_off_i}, 1;"));
    k.emit(format!("add.u64 {wp_i}, {inj_w}, {w_off_i};"));
    k.emit(format!("selp.u64 {w_base}, {wp_i}, {wp_d}, {p_is_inj};"));

    let x_base_off = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {x_base_off}, {t0}, {sh_dim};"));
    let xn_base = k.addr_add_u32_elem(xn, x_base_off, 2);
    k.pdl_wait();

    let acc = k.reg_array(PtxType::F32, T_CHUNK);
    for &a in &acc {
        k.emit(format!("mov.f32 {a}, 0f00000000;"));
    }

    let col = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {col}, {tid}, 3;"));
    let l_k = k.label("k");
    let l_ke = k.label("ke");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_k);
    k.emit(format!("setp.ge.u32 {p_k}, {col}, {sh_dim};"));
    k.bra_if(p_k, &l_ke);

    let col_end = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {col_end}, {col}, 8;"));
    let p_full8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.le.u32 {p_full8}, {col_end}, {sh_dim};"));
    let l_tail = k.label("tail");
    let l_knext = k.label("knext");
    k.bra_if_not(p_full8, &l_tail);
    {
        let wptr = k.addr_add_u32_elem(w_base, col, 2);
        let wv = k.ld_global_nc_v4_stream(wptr, pol);
        let mut wf = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
        for i in 0..4 {
            let (w0, w1) = k.bf16x2_to_f32_pair(wv[i]);
            wf[i * 2] = w0;
            wf[i * 2 + 1] = w1;
        }
        let l_td = k.label("td_fast");
        for t in 0..T_CHUNK {
            let p_t = k.reg(PtxType::Pred);
            k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
            k.bra_if(p_t, &l_td);
            let x_idx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {x_idx}, {t}, {sh_dim}, {col};"));
            let xptr = k.addr_add_u32_elem(xn_base, x_idx, 2);
            let xv = k.ld_global_nc_v4_b32(xptr);
            for i in 0..4 {
                let (x0, x1) = k.bf16x2_to_f32_pair(xv[i]);
                k.emit(format!("fma.rn.f32 {}, {}, {x0}, {};", acc[t], wf[i * 2], acc[t]));
                k.emit(format!("fma.rn.f32 {}, {}, {x1}, {};", acc[t], wf[i * 2 + 1], acc[t]));
            }
        }
        k.emit_label(&l_td);
        k.bra(&l_knext);
    }

    k.emit_label(&l_tail);
    for j in 0..8u32 {
        let cj = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {cj}, {col}, {j};"));
        let p_cj = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_cj}, {cj}, {sh_dim};"));
        let l_sk = k.label("skt");
        k.bra_if_not(p_cj, &l_sk);
        let wpj = k.addr_add_u32_elem(w_base, cj, 2);
        let wr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {wr}, [{wpj}];"));
        let wf = k.bf16_to_f32(wr);
        let l_td_t = k.label("td_tail");
        for t in 0..T_CHUNK {
            let p_t = k.reg(PtxType::Pred);
            k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
            k.bra_if(p_t, &l_td_t);
            let x_idx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {x_idx}, {t}, {sh_dim}, {cj};"));
            let xpj = k.addr_add_u32_elem(xn_base, x_idx, 2);
            let xr = k.reg(PtxType::U16);
            k.emit(format!("ld.global.nc.u16 {xr}, [{xpj}];"));
            let xf = k.bf16_to_f32(xr);
            k.emit(format!("fma.rn.f32 {}, {wf}, {xf}, {};", acc[t], acc[t]));
        }
        k.emit_label(&l_td_t);
        k.emit_label(&l_sk);
    }

    k.emit_label(&l_knext);
    k.emit(format!("add.u32 {col}, {col}, 2048;"));
    k.bra(&l_k);
    k.emit_label(&l_ke);

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let l_red_done = k.label("red_done");
    for t in 0..T_CHUNK {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_red_done);
        let w_sum = k.warp_reduce_sum_f32(acc[t]);
        let ws_p = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {ws_p}, {wid}, {};", t * 8));
        k.emit(format!("mad.lo.u32 {ws_p}, {ws_p}, 4, {smem};"));
        k.emit(format!("@{p_l0} st.shared.f32 [{ws_p}], {w_sum};"));
    }
    k.emit_label(&l_red_done);
    k.bar_sync();

    let p_tw = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_tw}, {wid}, {t_cnt};"));
    k.bra_if(p_tw, &l_done);

    let p_v8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_v8}, {lane}, 8;"));
    let part = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {part}, 0f00000000;"));
    let lp_p = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {lp_p}, {wid}, 8, {lane};"));
    k.emit(format!("mad.lo.u32 {lp_p}, {lp_p}, 4, {smem};"));
    k.emit(format!("@{p_v8} ld.shared.f32 {part}, [{lp_p}];"));
    let total = k.oct_reduce_sum_f32(part);

    k.bra_if_not(p_l0, &l_done);
    let s_f = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {s_f}, {s_streams};"));
    let scaled = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {scaled}, {total}, {s_f};"));
    let sig_v = k.sigmoid_f32(scaled);
    let silu_v = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {silu_v}, {scaled}, {sig_v};"));
    let two_sig = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {two_sig}, {sig_v}, 0f40000000;"));
    let bf = k.f32_to_bf16(silu_v);

    let gt = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {gt}, {t0}, {wid};"));
    let inj_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {inj_idx}, {gt}, {s_streams}, {sub_row};"));
    let ip = k.addr_add_u32_elem(out_inj, inj_idx, 4);
    k.emit(format!("@{p_is_inj} st.global.f32 [{ip}], {two_sig};"));

    let r_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {r_idx}, {gt}, {lowrank}, {row};"));
    let rp = k.addr_add_u32_elem(out_r, r_idx, 2);
    k.emit(format!("@!{p_is_inj} st.global.b16 [{rp}], {bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// BF16 Tensor Core MMA (`m16n8k16`) GR down-projection across `K_SLICE = 256` Split-K CTAs.
/// Grid: `(ceil(tot_rows / 16), ceil(t_count / 8), k_splits)`, Block: `128`, Static SMEM: `4224 B`.
/// Writes `part_out[(k_split * t_count + gt) * tot_rows + row]` for bit-exact `t=1` vs batch parity.
fn emit_gr_down_mma_splitk(k: &mut PtxKernel) {
    const T_CHUNK: usize = 8;
    const K_SLICE: usize = 256;
    const K_SMEM_STRIDE: usize = 264;

    let xn = k.param_u64("xn");
    let down_w = k.param_u64("down_w");
    let inj_w = k.param_u64("inj_w");
    let part_out = k.param_u64("part_out");
    let t_count = k.param_u32("t_count");
    let sh_dim = k.param_u32("sh_dim");
    let lowrank = k.param_u32("lowrank");
    let tot_rows = k.param_u32("tot_rows");
    let k_splits = k.param_u32("k_splits");
    let _ = k_splits;

    k.set_maxntid(128);
    let act_smem = k.static_smem_u32(T_CHUNK * K_SMEM_STRIDE * 2);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let cid_z = k.ctaid_z();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let row_base = k.reg(PtxType::U32);
    let t0 = k.reg(PtxType::U32);
    let k_slice0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_base}, {cid_x}, 4;"));
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", T_CHUNK as u32));
    k.emit(format!("mul.lo.u32 {k_slice0}, {cid_z}, {};", K_SLICE as u32));

    let p_r0 = k.reg(PtxType::Pred);
    let p_t0 = k.reg(PtxType::Pred);
    let p_k0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_r0}, {row_base}, {tot_rows};"));
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_count};"));
    k.emit(format!("setp.ge.u32 {p_k0}, {k_slice0}, {sh_dim};"));
    k.bra_if(p_r0, &l_done);
    k.bra_if(p_t0, &l_done);
    k.bra_if(p_k0, &l_done);
    k.pdl_wait();

    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_count}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", T_CHUNK as u32));

    let k_slice_end = k.reg(PtxType::U32);
    let p_kfull = k.reg(PtxType::Pred);
    k.emit(format!("add.u32 {k_slice_end}, {k_slice0}, {};", K_SLICE as u32));
    k.emit(format!("setp.le.u32 {p_kfull}, {k_slice_end}, {sh_dim};"));

    let lane8 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lane8}, {lane}, 3;"));
    let t_cur = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t_cur}, {wid};"));
    let l_st = k.label("st_x");
    let l_ste = k.label("st_xe");
    let p_tc = k.reg(PtxType::Pred);
    k.emit_label(&l_st);
    k.emit(format!("setp.ge.u32 {p_tc}, {t_cur}, {t_cnt};"));
    k.bra_if(p_tc, &l_ste);

    let gt_st = k.reg(PtxType::U32);
    let x_row_off = k.reg(PtxType::U32);
    let s_row_off = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {gt_st}, {t0}, {t_cur};"));
    k.emit(format!("mul.lo.u32 {x_row_off}, {gt_st}, {sh_dim};"));
    k.emit(format!("mul.lo.u32 {s_row_off}, {t_cur}, {};", K_SMEM_STRIDE as u32));
    let x_row_ptr = k.addr_add_u32_elem(xn, x_row_off, 2);
    let s_row_ptr = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {s_row_ptr}, {s_row_off}, 2, {act_smem};"));

    let k_glob = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {k_glob}, {k_slice0}, {lane8};"));
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {lane8}, 2, {s_row_ptr};"));

    let l_st_tail = k.label("st_tl");
    let l_st_done = k.label("st_dn");
    k.bra_if_not(p_kfull, &l_st_tail);
    {
        let xp = k.addr_add_u32_elem(x_row_ptr, k_glob, 2);
        let xv = k.ld_global_nc_v4_b32(xp);
        k.emit(format!(
            "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
            xv[0], xv[1], xv[2], xv[3]
        ));
        k.bra(&l_st_done);
    }
    k.emit_label(&l_st_tail);
    {
        for j in 0..8u32 {
            let kj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {kj}, {k_glob}, {j};"));
            let p_kj = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_kj}, {kj}, {sh_dim};"));
            let v = k.reg(PtxType::U16);
            k.emit(format!("mov.u16 {v}, 0;"));
            let xpj = k.addr_add_u32_elem(x_row_ptr, kj, 2);
            k.emit(format!("@{p_kj} ld.global.nc.u16 {v}, [{xpj}];"));
            k.emit(format!("st.shared.u16 [{sp}+{}], {v};", j * 2));
        }
    }
    k.emit_label(&l_st_done);
    k.emit(format!("add.u32 {t_cur}, {t_cur}, 4;"));
    k.bra(&l_st);
    k.emit_label(&l_ste);
    k.bar_sync();

    let gid = k.reg(PtxType::U32);
    let tig = k.reg(PtxType::U32);
    let quad_base = k.reg(PtxType::U32);
    let tig2 = k.reg(PtxType::U32);
    let tig8 = k.reg(PtxType::U32);
    let tig_b0 = k.reg(PtxType::U32);
    let tig_b1 = k.reg(PtxType::U32);
    let p_tig0 = k.reg(PtxType::Pred);
    let p_tig1 = k.reg(PtxType::Pred);
    k.emit(format!("shr.u32 {gid}, {lane}, 2;"));
    k.emit(format!("and.b32 {tig}, {lane}, 3;"));
    k.emit(format!("and.b32 {quad_base}, {lane}, 28;"));
    k.emit(format!("shl.b32 {tig2}, {tig}, 1;"));
    k.emit(format!("shl.b32 {tig8}, {tig}, 3;"));
    k.emit(format!("and.b32 {tig_b0}, {tig}, 1;"));
    k.emit(format!("and.b32 {tig_b1}, {tig}, 2;"));
    k.emit(format!("setp.ne.u32 {p_tig0}, {tig_b0}, 0;"));
    k.emit(format!("setp.ne.u32 {p_tig1}, {tig_b1}, 0;"));

    let col0 = tig2;
    let p_gid_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_gid_t}, {gid}, {t_cnt};"));
    let gid_s_off = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {gid_s_off}, {gid}, {};", K_SMEM_STRIDE as u32));

    let row_lo = k.reg(PtxType::U32);
    let row_hi = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {row_lo}, {row_base}, {gid};"));
    k.emit(format!("add.u32 {row_hi}, {row_lo}, 8;"));
    let p_rlo = k.reg(PtxType::Pred);
    let p_rhi = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_rlo}, {row_lo}, {tot_rows};"));
    k.emit(format!("setp.lt.u32 {p_rhi}, {row_hi}, {tot_rows};"));

    let make_w_base = |k: &mut PtxKernel, row_r: PtxReg| -> PtxReg {
        let p_inj = k.reg(PtxType::Pred);
        let sub_r = k.reg(PtxType::U32);
        k.emit(format!("setp.ge.u32 {p_inj}, {row_r}, {lowrank};"));
        k.emit(format!("sub.u32 {sub_r}, {row_r}, {lowrank};"));
        let od = k.reg(PtxType::U64);
        let oi = k.reg(PtxType::U64);
        let pd = k.reg(PtxType::U64);
        let pi = k.reg(PtxType::U64);
        let wb = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {od}, {row_r}, {sh_dim};"));
        k.emit(format!("shl.b64 {od}, {od}, 1;"));
        k.emit(format!("add.u64 {pd}, {down_w}, {od};"));
        k.emit(format!("mul.wide.u32 {oi}, {sub_r}, {sh_dim};"));
        k.emit(format!("shl.b64 {oi}, {oi}, 1;"));
        k.emit(format!("add.u64 {pi}, {inj_w}, {oi};"));
        k.emit(format!("selp.u64 {wb}, {pi}, {pd}, {p_inj};"));
        wb
    };
    let w_base_lo = make_w_base(k, row_lo);
    let w_base_hi = make_w_base(k, row_hi);

    let mut c = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for acc in &mut c {
        *acc = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    }

    let wid_off = k.reg(PtxType::U32);
    let k_warp = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {wid_off}, {wid}, 6;"));
    k.emit(format!("add.u32 {k_warp}, {k_slice0}, {wid_off};"));

    let l_after_mma = k.label("after_mma");
    let p_kw_ge = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_kw_ge}, {k_warp}, {sh_dim};"));
    k.bra_if(p_kw_ge, &l_after_mma);

    for c32 in 0..2usize {
        let k_chunk = k.reg(PtxType::U32);
        let k_loc_chunk = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {k_chunk}, {k_warp}, {};", (c32 as u32) * 32));
        k.emit(format!("add.u32 {k_loc_chunk}, {wid_off}, {};", (c32 as u32) * 32));
        if c32 > 0 {
            let p_ck = k.reg(PtxType::Pred);
            k.emit(format!("setp.ge.u32 {p_ck}, {k_chunk}, {sh_dim};"));
            k.bra_if(p_ck, &l_after_mma);
        }

        let k_w = k.reg(PtxType::U32);
        let k_w8 = k.reg(PtxType::U32);
        let p_w8 = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {k_w}, {k_chunk}, {tig8};"));
        k.emit(format!("add.u32 {k_w8}, {k_w}, 8;"));
        k.emit(format!("setp.le.u32 {p_w8}, {k_w8}, {sh_dim};"));

        let load_w8 = |k: &mut PtxKernel, p_row: PtxReg, wb: PtxReg, tag: &str| -> [PtxReg; 4] {
            let w = [
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
            ];
            for r_w in &w {
                k.emit(format!("mov.b32 {r_w}, 0;"));
            }
            let p_f = k.reg(PtxType::Pred);
            let l_tl = k.label(&format!("{tag}_tl"));
            let l_dn = k.label(&format!("{tag}_dn"));
            k.emit(format!("and.pred {p_f}, {p_row}, {p_w8};"));
            k.bra_if_not(p_f, &l_tl);
            {
                let wp = k.addr_add_u32_elem(wb, k_w, 2);
                let lv = k.ld_global_nc_v4_stream(wp, pol);
                for i in 0..4 {
                    k.emit(format!("mov.b32 {}, {};", w[i], lv[i]));
                }
                k.bra(&l_dn);
            }
            k.emit_label(&l_tl);
            {
                let l_skr = k.label(&format!("{tag}_skr"));
                k.bra_if_not(p_row, &l_skr);
                for wi in 0..4u32 {
                    let h0 = k.reg(PtxType::U16);
                    let h1 = k.reg(PtxType::U16);
                    k.emit(format!("mov.u16 {h0}, 0;"));
                    k.emit(format!("mov.u16 {h1}, 0;"));
                    for (bj, hreg) in [(0u32, h0), (1u32, h1)] {
                        let kc = k.reg(PtxType::U32);
                        k.emit(format!("add.u32 {kc}, {k_w}, {};", wi * 2 + bj));
                        let p_kc = k.reg(PtxType::Pred);
                        k.emit(format!("setp.lt.u32 {p_kc}, {kc}, {sh_dim};"));
                        let l_sk = k.label(&format!("{tag}_sk_{wi}_{bj}"));
                        k.bra_if_not(p_kc, &l_sk);
                        let wph = k.addr_add_u32_elem(wb, kc, 2);
                        k.emit(format!("ld.global.nc.u16 {hreg}, [{wph}];"));
                        k.emit_label(&l_sk);
                    }
                    let u0 = k.reg(PtxType::U32);
                    let u1 = k.reg(PtxType::U32);
                    let us = k.reg(PtxType::U32);
                    let up = k.reg(PtxType::U32);
                    k.emit(format!("cvt.u32.u16 {u0}, {h0};"));
                    k.emit(format!("cvt.u32.u16 {u1}, {h1};"));
                    k.emit(format!("shl.b32 {us}, {u1}, 16;"));
                    k.emit(format!("or.b32 {up}, {u0}, {us};"));
                    k.emit(format!("mov.b32 {}, {up};", w[wi as usize]));
                }
                k.emit_label(&l_skr);
            }
            k.emit_label(&l_dn);
            w
        };

        let w_lo = load_w8(k, p_rlo, w_base_lo, &format!("c{c32}_lo"));
        let w_hi = load_w8(k, p_rhi, w_base_hi, &format!("c{c32}_hi"));

        let shfl_sel4 = |k: &mut PtxKernel, w: &[PtxReg; 4], src_lane: PtxReg| -> PtxReg {
            let mut s = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
            for i in 0..4 {
                s[i] = k.reg(PtxType::B32);
                k.emit(format!("shfl.sync.idx.b32 {}, {}, {src_lane}, 31, -1;", s[i], w[i]));
            }
            let t01 = k.reg(PtxType::B32);
            let t23 = k.reg(PtxType::B32);
            let out = k.reg(PtxType::B32);
            k.emit(format!("selp.b32 {t01}, {}, {}, {p_tig0};", s[1], s[0]));
            k.emit(format!("selp.b32 {t23}, {}, {}, {p_tig0};", s[3], s[2]));
            k.emit(format!("selp.b32 {out}, {t23}, {t01}, {p_tig1};"));
            out
        };

        for sub in 0..2usize {
            let k_sub = k.reg(PtxType::U32);
            let k_loc_sub = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {k_sub}, {k_chunk}, {};", (sub as u32) * 16));
            k.emit(format!("add.u32 {k_loc_sub}, {k_loc_chunk}, {};", (sub as u32) * 16));
            if sub > 0 {
                let p_ks = k.reg(PtxType::Pred);
                k.emit(format!("setp.ge.u32 {p_ks}, {k_sub}, {sh_dim};"));
                k.bra_if(p_ks, &l_after_mma);
            }

            let src_lo = k.reg(PtxType::U32);
            let src_hi = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {src_lo}, {quad_base}, {};", (sub as u32) * 2));
            k.emit(format!("add.u32 {src_hi}, {src_lo}, 1;"));

            let a0 = shfl_sel4(k, &w_lo, src_lo);
            let a1 = shfl_sel4(k, &w_hi, src_lo);
            let a2 = shfl_sel4(k, &w_lo, src_hi);
            let a3 = shfl_sel4(k, &w_hi, src_hi);

            let b_k0 = k.reg(PtxType::U32);
            let b_k1 = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {b_k0}, {k_sub}, {tig2};"));
            k.emit(format!("add.u32 {b_k1}, {b_k0}, 8;"));
            let p_b0 = k.reg(PtxType::Pred);
            let p_b1 = k.reg(PtxType::Pred);
            let p_lb0 = k.reg(PtxType::Pred);
            let p_lb1 = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_b0}, {b_k0}, {sh_dim};"));
            k.emit(format!("setp.lt.u32 {p_b1}, {b_k1}, {sh_dim};"));
            k.emit(format!("and.pred {p_lb0}, {p_gid_t}, {p_b0};"));
            k.emit(format!("and.pred {p_lb1}, {p_gid_t}, {p_b1};"));

            let loc_col = k.reg(PtxType::U32);
            let s_e0 = k.reg(PtxType::U32);
            let sp0 = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {loc_col}, {k_loc_sub}, {tig2};"));
            k.emit(format!("add.u32 {s_e0}, {gid_s_off}, {loc_col};"));
            k.emit(format!("mad.lo.u32 {sp0}, {s_e0}, 2, {act_smem};"));
            let b0 = k.reg(PtxType::B32);
            let b1 = k.reg(PtxType::B32);
            k.emit(format!("mov.b32 {b0}, 0;"));
            k.emit(format!("mov.b32 {b1}, 0;"));
            k.emit(format!("@{p_lb0} ld.shared.b32 {b0}, [{sp0}];"));
            k.emit(format!("@{p_lb1} ld.shared.b32 {b1}, [{sp0}+16];"));

            k.mma_m16n8k16_bf16_f32([a0, a1, a2, a3], [b0, b1], c);
        }
    }

    k.emit_label(&l_after_mma);
    k.bar_sync();

    let s_wr = k.reg(PtxType::U32);
    let w512 = k.reg(PtxType::U32);
    let gid32 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w512}, {wid}, 9;"));
    k.emit(format!("shl.b32 {gid32}, {gid}, 5;"));
    k.emit(format!("add.u32 {s_wr}, {act_smem}, {w512};"));
    k.emit(format!("add.u32 {s_wr}, {s_wr}, {gid32};"));
    k.emit(format!("mad.lo.u32 {s_wr}, {col0}, 4, {s_wr};"));
    k.emit(format!("st.shared.v2.f32 [{s_wr}], {{{}, {}}};", c[0], c[1]));
    k.emit(format!("st.shared.v2.f32 [{s_wr}+256], {{{}, {}}};", c[2], c[3]));
    k.bar_sync();

    let t_loc = k.reg(PtxType::U32);
    let r16 = k.reg(PtxType::U32);
    let row_out = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {t_loc}, {tid}, 4;"));
    k.emit(format!("and.b32 {r16}, {tid}, 15;"));
    k.emit(format!("add.u32 {row_out}, {row_base}, {r16};"));
    let p_tl = k.reg(PtxType::Pred);
    let p_ro = k.reg(PtxType::Pred);
    let p_out = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_tl}, {t_loc}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_ro}, {row_out}, {tot_rows};"));
    k.emit(format!("and.pred {p_out}, {p_tl}, {p_ro};"));
    k.bra_if_not(p_out, &l_done);

    let rd_elem = k.reg(PtxType::U32);
    let rd_addr = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {rd_elem}, {r16}, 8, {t_loc};"));
    k.emit(format!("mad.lo.u32 {rd_addr}, {rd_elem}, 4, {act_smem};"));
    let mut qs = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for w in 0..4 {
        qs[w] = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {}, [{rd_addr}+{}];", qs[w], (w as u32) * 512));
    }
    let s01 = k.reg(PtxType::F32);
    let s23 = k.reg(PtxType::F32);
    let sum = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {s01}, {}, {};", qs[0], qs[1]));
    k.emit(format!("add.f32 {s23}, {}, {};", qs[2], qs[3]));
    k.emit(format!("add.f32 {sum}, {s01}, {s23};"));

    let gt = k.reg(PtxType::U32);
    let kt = k.reg(PtxType::U32);
    let out_idx = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {gt}, {t0}, {t_loc};"));
    k.emit(format!("mad.lo.u32 {kt}, {cid_z}, {t_count}, {gt};"));
    k.emit(format!("mad.lo.u32 {out_idx}, {kt}, {tot_rows}, {row_out};"));
    let op = k.addr_add_u32_elem(part_out, out_idx, 4);
    k.emit(format!("st.global.f32 [{op}], {sum};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Zero-shuffle pre-packed BF16 Tensor Core MMA (`m16n8k16`) GR down-projection (`K_SLICE = 512`).
/// Reads `w_packed` packed via `pack_bf16_mma_16x32` across 4 warps (`128` threads, `128 K/warp`),
/// issuing two 2-Kblock (`64-K`) weight load bursts on full `K_SLICE=512` slices at `8320 B` SMEM.
/// Grid: `(ceil(tot_rows / 16), ceil(t_count / 8), ceil(sh_dim / 512))`, Block: `128`, Static SMEM: `8320 B`.
fn emit_gr_down_mma_packed_splitk(k: &mut PtxKernel) {
    const T_CHUNK: usize = 8;
    const K_SLICE: usize = 512;
    const K_SMEM_STRIDE: usize = 520;

    let xn = k.param_u64("xn");
    let w_packed = k.param_u64("w_packed");
    let part_out = k.param_u64("part_out");
    let t_count = k.param_u32("t_count");
    let sh_dim = k.param_u32("sh_dim");
    let tot_rows = k.param_u32("tot_rows");
    let k_blocks = k.param_u32("k_blocks");

    k.set_maxntid(128);
    let act_smem = k.static_smem_u32(T_CHUNK * K_SMEM_STRIDE * 2);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let cid_z = k.ctaid_z();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("pk_done");
    let row_base = k.reg(PtxType::U32);
    let t0 = k.reg(PtxType::U32);
    let k_slice0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_base}, {cid_x}, 4;"));
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", T_CHUNK as u32));
    k.emit(format!("shl.b32 {k_slice0}, {cid_z}, 9;"));

    let p_r0 = k.reg(PtxType::Pred);
    let p_t0 = k.reg(PtxType::Pred);
    let p_k0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_r0}, {row_base}, {tot_rows};"));
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_count};"));
    k.emit(format!("setp.ge.u32 {p_k0}, {k_slice0}, {sh_dim};"));
    k.bra_if(p_r0, &l_done);
    k.bra_if(p_t0, &l_done);
    k.bra_if(p_k0, &l_done);
    k.pdl_wait();

    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_count}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", T_CHUNK as u32));

    let k_slice_end = k.reg(PtxType::U32);
    let sh_rem7 = k.reg(PtxType::U32);
    let p_kslice = k.reg(PtxType::Pred);
    let p_sh8 = k.reg(PtxType::Pred);
    let p_st_fast = k.reg(PtxType::Pred);
    k.emit(format!("add.u32 {k_slice_end}, {k_slice0}, {};", K_SLICE as u32));
    k.emit(format!("setp.le.u32 {p_kslice}, {k_slice_end}, {sh_dim};"));
    k.emit(format!("and.b32 {sh_rem7}, {sh_dim}, 7;"));
    k.emit(format!("setp.eq.u32 {p_sh8}, {sh_rem7}, 0;"));
    k.emit(format!("and.pred {p_st_fast}, {p_kslice}, {p_sh8};"));

    let lane16 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lane16}, {lane}, 4;"));
    let t_cur = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t_cur}, {wid};"));
    let l_st = k.label("pk_st_x");
    let l_ste = k.label("pk_st_xe");
    let p_tc = k.reg(PtxType::Pred);
    k.emit_label(&l_st);
    k.emit(format!("setp.ge.u32 {p_tc}, {t_cur}, {t_cnt};"));
    k.bra_if(p_tc, &l_ste);

    let gt_st = k.reg(PtxType::U32);
    let x_row_off = k.reg(PtxType::U32);
    let s_row_off = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {gt_st}, {t0}, {t_cur};"));
    k.emit(format!("mul.lo.u32 {x_row_off}, {gt_st}, {sh_dim};"));
    k.emit(format!("mul.lo.u32 {s_row_off}, {t_cur}, {};", K_SMEM_STRIDE as u32));
    let x_row_ptr = k.addr_add_u32_elem(xn, x_row_off, 2);
    let s_row_ptr = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {s_row_ptr}, {s_row_off}, 2, {act_smem};"));

    let k_glob = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {k_glob}, {k_slice0}, {lane16};"));
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {lane16}, 2, {s_row_ptr};"));

    let l_st_tail = k.label("pk_st_tl");
    let l_st_done = k.label("pk_st_dn");
    k.bra_if_not(p_st_fast, &l_st_tail);
    {
        let xp0 = k.addr_add_u32_elem(x_row_ptr, k_glob, 2);
        let xp1 = k.reg(PtxType::U64);
        k.emit(format!("add.u64 {xp1}, {xp0}, 16;"));
        let xv0 = k.ld_global_nc_v4_b32(xp0);
        let xv1 = k.ld_global_nc_v4_b32(xp1);
        k.emit(format!(
            "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
            xv0[0], xv0[1], xv0[2], xv0[3]
        ));
        k.emit(format!(
            "st.shared.v4.b32 [{sp}+16], {{{}, {}, {}, {}}};",
            xv1[0], xv1[1], xv1[2], xv1[3]
        ));
        k.bra(&l_st_done);
    }
    k.emit_label(&l_st_tail);
    {
        for j in 0..16u32 {
            let kj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {kj}, {k_glob}, {j};"));
            let p_kj = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_kj}, {kj}, {sh_dim};"));
            let v = k.reg(PtxType::U16);
            k.emit(format!("mov.u16 {v}, 0;"));
            let xpj = k.addr_add_u32_elem(x_row_ptr, kj, 2);
            k.emit(format!("@{p_kj} ld.global.nc.u16 {v}, [{xpj}];"));
            k.emit(format!("st.shared.u16 [{sp}+{}], {v};", j * 2));
        }
    }
    k.emit_label(&l_st_done);
    k.emit(format!("add.u32 {t_cur}, {t_cur}, 4;"));
    k.bra(&l_st);
    k.emit_label(&l_ste);
    k.bar_sync();

    let gid = k.reg(PtxType::U32);
    let tig = k.reg(PtxType::U32);
    let tig2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {gid}, {lane}, 2;"));
    k.emit(format!("and.b32 {tig}, {lane}, 3;"));
    k.emit(format!("shl.b32 {tig2}, {tig}, 1;"));
    let col0 = tig2;
    let p_gid_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_gid_t}, {gid}, {t_cnt};"));
    let gid_s_off = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {gid_s_off}, {gid}, {};", K_SMEM_STRIDE as u32));

    let mut c = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for acc in &mut c {
        *acc = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    }

    let wid_off = k.reg(PtxType::U32);
    let k_warp = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {wid_off}, {wid}, 7;"));
    k.emit(format!("add.u32 {k_warp}, {k_slice0}, {wid_off};"));
    let l_after_mma = k.label("pk_after_mma");
    let l_mma_tail = k.label("pk_mma_tail");
    let p_kw_ge = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_kw_ge}, {k_warp}, {sh_dim};"));
    k.bra_if(p_kw_ge, &l_after_mma);

    let lane64 = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {lane64}, {lane16};"));

    let make_w_ptrs = |k: &mut PtxKernel, kc: PtxReg| -> (PtxReg, PtxReg) {
        let kb = k.reg(PtxType::U32);
        let tile_idx = k.reg(PtxType::U32);
        let tile_off = k.reg(PtxType::U64);
        let p_lo = k.reg(PtxType::U64);
        let p_hi = k.reg(PtxType::U64);
        k.emit(format!("shr.u32 {kb}, {kc}, 5;"));
        k.emit(format!("mad.lo.u32 {tile_idx}, {cid_x}, {k_blocks}, {kb};"));
        k.emit(format!("mul.wide.u32 {tile_off}, {tile_idx}, 1024;"));
        k.emit(format!("add.u64 {tile_off}, {tile_off}, {lane64};"));
        k.emit(format!("add.u64 {p_lo}, {w_packed}, {tile_off};"));
        k.emit(format!("add.u64 {p_hi}, {p_lo}, 512;"));
        (p_lo, p_hi)
    };

    let emit_chunk_mma = |k: &mut PtxKernel,
                          kc: PtxReg,
                          klc: PtxReg,
                          w_lo: &[PtxReg; 4],
                          w_hi: &[PtxReg; 4],
                          check_bounds: bool| {
        let loc_col = k.reg(PtxType::U32);
        let s_e0 = k.reg(PtxType::U32);
        let sp0 = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {loc_col}, {klc}, {tig2};"));
        k.emit(format!("add.u32 {s_e0}, {gid_s_off}, {loc_col};"));
        k.emit(format!("mad.lo.u32 {sp0}, {s_e0}, 2, {act_smem};"));

        for sub in 0..2usize {
            let b0 = k.reg(PtxType::B32);
            let b1 = k.reg(PtxType::B32);
            k.emit(format!("mov.b32 {b0}, 0;"));
            k.emit(format!("mov.b32 {b1}, 0;"));
            let off0 = (sub as u32) * 32;
            let off1 = off0 + 16;
            if check_bounds {
                let b_k0 = k.reg(PtxType::U32);
                let b_k1 = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {b_k0}, {kc}, {};", (sub as u32) * 16));
                k.emit(format!("add.u32 {b_k0}, {b_k0}, {tig2};"));
                k.emit(format!("add.u32 {b_k1}, {b_k0}, 8;"));
                let p_b0 = k.reg(PtxType::Pred);
                let p_b1 = k.reg(PtxType::Pred);
                let p_lb0 = k.reg(PtxType::Pred);
                let p_lb1 = k.reg(PtxType::Pred);
                k.emit(format!("setp.lt.u32 {p_b0}, {b_k0}, {sh_dim};"));
                k.emit(format!("setp.lt.u32 {p_b1}, {b_k1}, {sh_dim};"));
                k.emit(format!("and.pred {p_lb0}, {p_gid_t}, {p_b0};"));
                k.emit(format!("and.pred {p_lb1}, {p_gid_t}, {p_b1};"));
                k.emit(format!("@{p_lb0} ld.shared.b32 {b0}, [{sp0}+{off0}];"));
                k.emit(format!("@{p_lb1} ld.shared.b32 {b1}, [{sp0}+{off1}];"));
            } else {
                k.emit(format!("@{p_gid_t} ld.shared.b32 {b0}, [{sp0}+{off0}];"));
                k.emit(format!("@{p_gid_t} ld.shared.b32 {b1}, [{sp0}+{off1}];"));
            }
            k.mma_m16n8k16_bf16_f32(
                [w_lo[sub * 2], w_hi[sub * 2], w_lo[sub * 2 + 1], w_hi[sub * 2 + 1]],
                [b0, b1],
                c,
            );
        }
    };

    // Fast path on full K_SLICE=512: issue two 2-Kblock (64-K) global load bursts before MMA.
    k.bra_if_not(p_kslice, &l_mma_tail);
    for pair_idx in [0u32, 2u32] {
        let kc0 = k.reg(PtxType::U32);
        let klc0 = k.reg(PtxType::U32);
        let kc1 = k.reg(PtxType::U32);
        let klc1 = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {kc0}, {k_warp}, {};", pair_idx * 32));
        k.emit(format!("add.u32 {klc0}, {wid_off}, {};", pair_idx * 32));
        k.emit(format!("add.u32 {kc1}, {k_warp}, {};", (pair_idx + 1) * 32));
        k.emit(format!("add.u32 {klc1}, {wid_off}, {};", (pair_idx + 1) * 32));
        let (p_lo0, p_hi0) = make_w_ptrs(k, kc0);
        let (p_lo1, p_hi1) = make_w_ptrs(k, kc1);
        let w_lo0 = k.ld_global_nc_v4_stream(p_lo0, pol);
        let w_hi0 = k.ld_global_nc_v4_stream(p_hi0, pol);
        let w_lo1 = k.ld_global_nc_v4_stream(p_lo1, pol);
        let w_hi1 = k.ld_global_nc_v4_stream(p_hi1, pol);
        emit_chunk_mma(k, kc0, klc0, &w_lo0, &w_hi0, false);
        emit_chunk_mma(k, kc1, klc1, &w_lo1, &w_hi1, false);
    }
    k.bra(&l_after_mma);

    k.emit_label(&l_mma_tail);
    for c32 in 0..4usize {
        let k_chunk = k.reg(PtxType::U32);
        let k_loc_chunk = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {k_chunk}, {k_warp}, {};", (c32 as u32) * 32));
        k.emit(format!("add.u32 {k_loc_chunk}, {wid_off}, {};", (c32 as u32) * 32));
        if c32 > 0 {
            let p_ck = k.reg(PtxType::Pred);
            k.emit(format!("setp.ge.u32 {p_ck}, {k_chunk}, {sh_dim};"));
            k.bra_if(p_ck, &l_after_mma);
        }
        let (p_lo, p_hi) = make_w_ptrs(k, k_chunk);
        let w_lo = k.ld_global_nc_v4_stream(p_lo, pol);
        let w_hi = k.ld_global_nc_v4_stream(p_hi, pol);
        emit_chunk_mma(k, k_chunk, k_loc_chunk, &w_lo, &w_hi, true);
    }

    k.emit_label(&l_after_mma);
    k.bar_sync();

    let s_wr = k.reg(PtxType::U32);
    let w512 = k.reg(PtxType::U32);
    let gid32 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w512}, {wid}, 9;"));
    k.emit(format!("shl.b32 {gid32}, {gid}, 5;"));
    k.emit(format!("add.u32 {s_wr}, {act_smem}, {w512};"));
    k.emit(format!("add.u32 {s_wr}, {s_wr}, {gid32};"));
    k.emit(format!("mad.lo.u32 {s_wr}, {col0}, 4, {s_wr};"));
    k.emit(format!("st.shared.v2.f32 [{s_wr}], {{{}, {}}};", c[0], c[1]));
    k.emit(format!("st.shared.v2.f32 [{s_wr}+256], {{{}, {}}};", c[2], c[3]));
    k.bar_sync();

    let t_loc = k.reg(PtxType::U32);
    let r16 = k.reg(PtxType::U32);
    let row_out = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {t_loc}, {tid}, 4;"));
    k.emit(format!("and.b32 {r16}, {tid}, 15;"));
    k.emit(format!("add.u32 {row_out}, {row_base}, {r16};"));
    let p_tl = k.reg(PtxType::Pred);
    let p_ro = k.reg(PtxType::Pred);
    let p_out = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_tl}, {t_loc}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_ro}, {row_out}, {tot_rows};"));
    k.emit(format!("and.pred {p_out}, {p_tl}, {p_ro};"));
    k.bra_if_not(p_out, &l_done);

    let rd_elem = k.reg(PtxType::U32);
    let rd_addr = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {rd_elem}, {r16}, 8, {t_loc};"));
    k.emit(format!("mad.lo.u32 {rd_addr}, {rd_elem}, 4, {act_smem};"));
    let mut qs = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for w in 0..4 {
        qs[w] = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {}, [{rd_addr}+{}];", qs[w], (w as u32) * 512));
    }
    let s01 = k.reg(PtxType::F32);
    let s23 = k.reg(PtxType::F32);
    let sum = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {s01}, {}, {};", qs[0], qs[1]));
    k.emit(format!("add.f32 {s23}, {}, {};", qs[2], qs[3]));
    k.emit(format!("add.f32 {sum}, {s01}, {s23};"));

    let gt = k.reg(PtxType::U32);
    let kt = k.reg(PtxType::U32);
    let out_idx = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {gt}, {t0}, {t_loc};"));
    k.emit(format!("mad.lo.u32 {kt}, {cid_z}, {t_count}, {gt};"));
    k.emit(format!("mad.lo.u32 {out_idx}, {kt}, {tot_rows}, {row_out};"));
    let op = k.addr_add_u32_elem(part_out, out_idx, 4);
    k.emit(format!("st.global.f32 [{op}], {sum};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Split-K reduction + SiLU / 2*sigmoid inject gate for `gr_down_mma_splitk` & `gr_down_mma_packed_splitk`.
/// Grid: `(ceil(tot_rows / 32), t_count, 1)`, Block: `32`.
fn emit_gr_down_splitk_reduce(k: &mut PtxKernel) {
    let part_out = k.param_u64("part_out");
    let out_r = k.param_u64("out_r");
    let out_inj = k.param_u64("out_inj");
    let t_count = k.param_u32("t_count");
    let lowrank = k.param_u32("lowrank");
    let tot_rows = k.param_u32("tot_rows");
    let s_streams = k.param_u32("s_streams");
    let k_splits = k.param_u32("k_splits");

    k.set_maxntid(32);
    let tid = k.tid_x();
    let cid_x = k.ctaid_x();
    let gt = k.ctaid_y();

    let l_done = k.label("done");
    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid_x}, 32, {tid};"));
    let p_t = k.reg(PtxType::Pred);
    let p_r = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {gt}, {t_count};"));
    k.emit(format!("setp.ge.u32 {p_r}, {row}, {tot_rows};"));
    k.bra_if(p_t, &l_done);
    k.bra_if(p_r, &l_done);
    k.pdl_wait();

    let total = k.reg(PtxType::F32);
    let ks = k.reg(PtxType::U32);
    k.emit(format!("mov.f32 {total}, 0f00000000;"));
    k.emit(format!("mov.u32 {ks}, 0;"));
    let stride_u32 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {stride_u32}, {t_count}, {tot_rows};"));
    let l_ks4 = k.label("ks4");
    let l_ks = k.label("ks");
    let l_kse = k.label("kse");
    let p_ks4 = k.reg(PtxType::Pred);
    let ks4 = k.reg(PtxType::U32);
    k.emit_label(&l_ks4);
    k.emit(format!("add.u32 {ks4}, {ks}, 4;"));
    k.emit(format!("setp.gt.u32 {p_ks4}, {ks4}, {k_splits};"));
    k.bra_if(p_ks4, &l_ks);
    let mut vs4 = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for j in 0..4u32 {
        let kj = k.reg(PtxType::U32);
        let ktj = k.reg(PtxType::U32);
        let idxj = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {kj}, {ks}, {j};"));
        k.emit(format!("mad.lo.u32 {ktj}, {kj}, {t_count}, {gt};"));
        k.emit(format!("mad.lo.u32 {idxj}, {ktj}, {tot_rows}, {row};"));
        let ppj = k.addr_add_u32_elem(part_out, idxj, 4);
        vs4[j as usize] = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {}, [{ppj}];", vs4[j as usize]));
    }
    for pv in vs4 {
        k.emit(format!("add.f32 {total}, {total}, {pv};"));
    }
    k.emit(format!("add.u32 {ks}, {ks}, 4;"));
    k.bra(&l_ks4);

    let p_ks = k.reg(PtxType::Pred);
    k.emit_label(&l_ks);
    k.emit(format!("setp.ge.u32 {p_ks}, {ks}, {k_splits};"));
    k.bra_if(p_ks, &l_kse);
    let kt = k.reg(PtxType::U32);
    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {kt}, {ks}, {t_count}, {gt};"));
    k.emit(format!("mad.lo.u32 {idx}, {kt}, {tot_rows}, {row};"));
    let pp = k.addr_add_u32_elem(part_out, idx, 4);
    let pv = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {pv}, [{pp}];"));
    k.emit(format!("add.f32 {total}, {total}, {pv};"));
    k.emit(format!("add.u32 {ks}, {ks}, 1;"));
    k.bra(&l_ks);
    k.emit_label(&l_kse);
    let _ = stride_u32;

    let s_f = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {s_f}, {s_streams};"));
    let scaled = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {scaled}, {total}, {s_f};"));
    let sig_v = k.sigmoid_f32(scaled);
    let silu_v = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {silu_v}, {scaled}, {sig_v};"));
    let two_sig = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {two_sig}, {sig_v}, 0f40000000;"));
    let bf = k.f32_to_bf16(silu_v);

    let p_is_inj = k.reg(PtxType::Pred);
    let sub_row = k.reg(PtxType::U32);
    k.emit(format!("setp.ge.u32 {p_is_inj}, {row}, {lowrank};"));
    k.emit(format!("sub.u32 {sub_row}, {row}, {lowrank};"));

    let inj_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {inj_idx}, {gt}, {s_streams}, {sub_row};"));
    let ip = k.addr_add_u32_elem(out_inj, inj_idx, 4);
    k.emit(format!("@{p_is_inj} st.global.f32 [{ip}], {two_sig};"));

    let r_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {r_idx}, {gt}, {lowrank}, {row};"));
    let rp = k.addr_add_u32_elem(out_r, r_idx, 2);
    k.emit(format!("@!{p_is_inj} st.global.b16 [{rp}], {bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Shared BF16 Tensor Core MMA (`m16n8k16`) GR up-projection + 4-stream collapse emitter
/// (`gr_up_mix_reduce_t1` & `gr_up_mix_reduce_batch` execute bit-exact MMA math on token 0).
/// Grid: `(ceil(h_dim / 4), 1 or ceil(t_count / 8), 1)`, Block: `128` (4-way Split-K across 1 d-group),
/// Static SMEM: `2048 B`, Dynamic SMEM: `min(t_count, 8) * (lowrank + 8) * 2` B.
fn emit_gr_up_mix_reduce_mma(k: &mut PtxKernel, single_token: bool) {
    const T_CHUNK: usize = 8;

    let xn = k.param_u64("xn");
    let r = k.param_u64("r");
    let up_perm = k.param_u64("up_perm");
    let out_x = k.param_u64("out_x");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let lowrank = k.param_u32("lowrank");
    let s_streams = k.param_u32("s_streams");

    k.set_maxntid(128);
    let red_smem = k.static_smem_u32(2048);
    let r_smem = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let t0 = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    if single_token {
        let _ = (cid_y, t_count);
        k.emit(format!("mov.u32 {t0}, 0;"));
        k.emit(format!("mov.u32 {t_cnt}, 1;"));
    } else {
        k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", T_CHUNK as u32));
        let p_t0 = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_count};"));
        k.bra_if(p_t0, &l_done);
        let t_rem = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {t_rem}, {t_count}, {t0};"));
        k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", T_CHUNK as u32));
    }
    k.pdl_wait();

    // Stage r[t0..t0+t_cnt, 0..lowrank] with (+8 bf16) row padding into dynamic SMEM across 4 warps.
    let r_stride = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {r_stride}, {lowrank}, 8;"));
    let lane8 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lane8}, {lane}, 3;"));
    let t_cur = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t_cur}, {wid};"));
    let l_st_r = k.label("st_r");
    let l_st_re = k.label("st_re");
    let p_tc = k.reg(PtxType::Pred);
    k.emit_label(&l_st_r);
    k.emit(format!("setp.ge.u32 {p_tc}, {t_cur}, {t_cnt};"));
    k.bra_if(p_tc, &l_st_re);

    let gt_r = k.reg(PtxType::U32);
    let r_row_off = k.reg(PtxType::U32);
    let s_row_off = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {gt_r}, {t0}, {t_cur};"));
    k.emit(format!("mul.lo.u32 {r_row_off}, {gt_r}, {lowrank};"));
    k.emit(format!("mul.lo.u32 {s_row_off}, {t_cur}, {r_stride};"));
    let r_row_ptr = k.addr_add_u32_elem(r, r_row_off, 2);
    let s_row_ptr = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {s_row_ptr}, {s_row_off}, 2, {r_smem};"));

    let ri = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {ri}, {lane8};"));
    let l_r = k.label("lr");
    let l_r_end = k.label("lr_end");
    let p_r = k.reg(PtxType::Pred);
    k.emit_label(&l_r);
    k.emit(format!("setp.ge.u32 {p_r}, {ri}, {lowrank};"));
    k.bra_if(p_r, &l_r_end);

    let ri_end = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {ri_end}, {ri}, 8;"));
    let p_full8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.le.u32 {p_full8}, {ri_end}, {lowrank};"));
    let l_rtail = k.label("lrtail");
    let l_rnext = k.label("lrnxt");
    k.bra_if_not(p_full8, &l_rtail);

    let rp = k.addr_add_u32_elem(r_row_ptr, ri, 2);
    let r_vec = k.ld_global_nc_v4_b32(rp);
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {ri}, 2, {s_row_ptr};"));
    k.emit(format!(
        "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
        r_vec[0], r_vec[1], r_vec[2], r_vec[3]
    ));
    k.bra(&l_rnext);

    k.emit_label(&l_rtail);
    for j in 0..8u32 {
        let rj = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {rj}, {ri}, {j};"));
        let p_rj = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_rj}, {rj}, {lowrank};"));
        let l_skr = k.label("skrj");
        k.bra_if_not(p_rj, &l_skr);
        let rpj = k.addr_add_u32_elem(r_row_ptr, rj, 2);
        let r_raw = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {r_raw}, [{rpj}];"));
        let spj = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {spj}, {rj}, 2, {s_row_ptr};"));
        k.emit(format!("st.shared.u16 [{spj}], {r_raw};"));
        k.emit_label(&l_skr);
    }

    k.emit_label(&l_rnext);
    k.emit(format!("add.u32 {ri}, {ri}, 256;"));
    k.bra(&l_r);
    k.emit_label(&l_r_end);

    k.emit(format!("add.u32 {t_cur}, {t_cur}, 4;"));
    k.bra(&l_st_r);
    k.emit_label(&l_st_re);
    k.bar_sync();

    let gid = k.reg(PtxType::U32);
    let tig = k.reg(PtxType::U32);
    let quad_base = k.reg(PtxType::U32);
    let tig2 = k.reg(PtxType::U32);
    let tig8 = k.reg(PtxType::U32);
    let tig_b0 = k.reg(PtxType::U32);
    let tig_b1 = k.reg(PtxType::U32);
    let p_tig0 = k.reg(PtxType::Pred);
    let p_tig1 = k.reg(PtxType::Pred);
    k.emit(format!("shr.u32 {gid}, {lane}, 2;"));
    k.emit(format!("and.b32 {tig}, {lane}, 3;"));
    k.emit(format!("and.b32 {quad_base}, {lane}, 28;"));
    k.emit(format!("shl.b32 {tig2}, {tig}, 1;"));
    k.emit(format!("shl.b32 {tig8}, {tig}, 3;"));
    k.emit(format!("and.b32 {tig_b0}, {tig}, 1;"));
    k.emit(format!("and.b32 {tig_b1}, {tig}, 2;"));
    k.emit(format!("setp.ne.u32 {p_tig0}, {tig_b0}, 0;"));
    k.emit(format!("setp.ne.u32 {p_tig1}, {tig_b1}, 0;"));

    let col0 = tig2;
    let col1 = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {col1}, {col0}, 1;"));
    let p_gid_t = k.reg(PtxType::Pred);
    let p_col0 = k.reg(PtxType::Pred);
    let p_col1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_gid_t}, {gid}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col0}, {col0}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col1}, {col1}, {t_cnt};"));
    let gid_r_off = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {gid_r_off}, {gid}, {r_stride};"));

    let d_base = k.reg(PtxType::U32);
    let gid_d = k.reg(PtxType::U32);
    let s_idx = k.reg(PtxType::U32);
    let d_lo = k.reg(PtxType::U32);
    let d_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d_base}, {cid_x}, 2;"));
    k.emit(format!("shr.u32 {gid_d}, {gid}, 2;"));
    k.emit(format!("and.b32 {s_idx}, {gid}, 3;"));
    k.emit(format!("add.u32 {d_lo}, {d_base}, {gid_d};"));
    k.emit(format!("add.u32 {d_hi}, {d_lo}, 2;"));

    let p_dlo = k.reg(PtxType::Pred);
    let p_dhi = k.reg(PtxType::Pred);
    let p_s = k.reg(PtxType::Pred);
    let p_row_lo = k.reg(PtxType::Pred);
    let p_row_hi = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_dlo}, {d_lo}, {h_dim};"));
    k.emit(format!("setp.lt.u32 {p_dhi}, {d_hi}, {h_dim};"));
    k.emit(format!("setp.lt.u32 {p_s}, {s_idx}, {s_streams};"));
    k.emit(format!("and.pred {p_row_lo}, {p_dlo}, {p_s};"));
    k.emit(format!("and.pred {p_row_hi}, {p_dhi}, {p_s};"));

    let row_lo = k.reg(PtxType::U32);
    let row_hi = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row_lo}, {d_lo}, {s_streams}, {s_idx};"));
    k.emit(format!("mad.lo.u32 {row_hi}, {d_hi}, {s_streams}, {s_idx};"));
    let w_off_lo = k.reg(PtxType::U64);
    let w_off_hi = k.reg(PtxType::U64);
    let w_base_lo = k.reg(PtxType::U64);
    let w_base_hi = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off_lo}, {row_lo}, {lowrank};"));
    k.emit(format!("shl.b64 {w_off_lo}, {w_off_lo}, 1;"));
    k.emit(format!("add.u64 {w_base_lo}, {up_perm}, {w_off_lo};"));
    k.emit(format!("mul.wide.u32 {w_off_hi}, {row_hi}, {lowrank};"));
    k.emit(format!("shl.b64 {w_off_hi}, {w_off_hi}, 1;"));
    k.emit(format!("add.u64 {w_base_hi}, {up_perm}, {w_off_hi};"));

    let lr_rem7 = k.reg(PtxType::U32);
    let p_lr8 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {lr_rem7}, {lowrank}, 7;"));
    k.emit(format!("setp.eq.u32 {p_lr8}, {lr_rem7}, 0;"));

    let mut c = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for r_acc in &mut c {
        *r_acc = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {r_acc}, 0f00000000;"));
    }

    let k_idx = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {k_idx}, {wid}, 5;"));
    let l_k = k.label("k_up");
    let l_ke = k.label("k_up_end");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_k);
    k.emit(format!("setp.ge.u32 {p_k}, {k_idx}, {lowrank};"));
    k.bra_if(p_k, &l_ke);

    let k_g = k.reg(PtxType::U32);
    let k_g8 = k.reg(PtxType::U32);
    let p_kg8 = k.reg(PtxType::Pred);
    let p_w_fast = k.reg(PtxType::Pred);
    k.emit(format!("add.u32 {k_g}, {k_idx}, {tig8};"));
    k.emit(format!("add.u32 {k_g8}, {k_g}, 8;"));
    k.emit(format!("setp.le.u32 {p_kg8}, {k_g8}, {lowrank};"));
    k.emit(format!("and.pred {p_w_fast}, {p_lr8}, {p_kg8};"));

    let load_w_bf16 = |k: &mut PtxKernel, p_row: PtxReg, wb: PtxReg, rtag: &str| -> [PtxReg; 4] {
        let w = [
            k.reg(PtxType::B32),
            k.reg(PtxType::B32),
            k.reg(PtxType::B32),
            k.reg(PtxType::B32),
        ];
        for r_w in &w {
            k.emit(format!("mov.b32 {r_w}, 0;"));
        }
        let l_tl = k.label(&format!("{rtag}_tl"));
        let l_dn = k.label(&format!("{rtag}_dn"));
        let p_f = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_f}, {p_row}, {p_w_fast};"));
        k.bra_if_not(p_f, &l_tl);
        {
            let wp = k.addr_add_u32_elem(wb, k_g, 2);
            let lv = k.ld_global_nc_v4_stream(wp, pol);
            for i in 0..4 {
                k.emit(format!("mov.b32 {}, {};", w[i], lv[i]));
            }
            k.bra(&l_dn);
        }
        k.emit_label(&l_tl);
        {
            let l_skr = k.label(&format!("{rtag}_skr"));
            k.bra_if_not(p_row, &l_skr);
            for wi in 0..4u32 {
                let halves = [k.reg(PtxType::U16), k.reg(PtxType::U16)];
                for bj in 0..2u32 {
                    k.emit(format!("mov.u16 {}, 0;", halves[bj as usize]));
                    let kc = k.reg(PtxType::U32);
                    k.emit(format!("add.u32 {kc}, {k_g}, {};", wi * 2 + bj));
                    let p_kc = k.reg(PtxType::Pred);
                    k.emit(format!("setp.lt.u32 {p_kc}, {kc}, {lowrank};"));
                    let l_skh = k.label(&format!("{rtag}_skh_{wi}_{bj}"));
                    k.bra_if_not(p_kc, &l_skh);
                    let wph = k.addr_add_u32_elem(wb, kc, 2);
                    k.emit(format!("ld.global.nc.u16 {}, [{wph}];", halves[bj as usize]));
                    k.emit_label(&l_skh);
                }
                let u_lo = k.reg(PtxType::U32);
                let u_hi = k.reg(PtxType::U32);
                let u_sh = k.reg(PtxType::U32);
                let u_pk = k.reg(PtxType::U32);
                k.emit(format!("cvt.u32.u16 {u_lo}, {};", halves[0]));
                k.emit(format!("cvt.u32.u16 {u_hi}, {};", halves[1]));
                k.emit(format!("shl.b32 {u_sh}, {u_hi}, 16;"));
                k.emit(format!("or.b32 {u_pk}, {u_lo}, {u_sh};"));
                k.emit(format!("mov.b32 {}, {u_pk};", w[wi as usize]));
            }
            k.emit_label(&l_skr);
        }
        k.emit_label(&l_dn);
        w
    };

    let w_lo = load_w_bf16(k, p_row_lo, w_base_lo, "lo");
    let w_hi = load_w_bf16(k, p_row_hi, w_base_hi, "hi");

    let shfl_sel4 = |k: &mut PtxKernel, w: &[PtxReg; 4], src_lane: PtxReg| -> PtxReg {
        let mut s = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        for i in 0..4 {
            s[i] = k.reg(PtxType::B32);
            k.emit(format!("shfl.sync.idx.b32 {}, {}, {src_lane}, 31, -1;", s[i], w[i]));
        }
        let t01 = k.reg(PtxType::B32);
        let t23 = k.reg(PtxType::B32);
        let out = k.reg(PtxType::B32);
        k.emit(format!("selp.b32 {t01}, {}, {}, {p_tig0};", s[1], s[0]));
        k.emit(format!("selp.b32 {t23}, {}, {}, {p_tig0};", s[3], s[2]));
        k.emit(format!("selp.b32 {out}, {t23}, {t01}, {p_tig1};"));
        out
    };

    for sub in 0..2usize {
        let k_sub = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {k_sub}, {k_idx}, {};", (sub as u32) * 16));
        if sub > 0 {
            let p_ks = k.reg(PtxType::Pred);
            k.emit(format!("setp.ge.u32 {p_ks}, {k_sub}, {lowrank};"));
            k.bra_if(p_ks, &l_ke);
        }

        let src_lo = k.reg(PtxType::U32);
        let src_hi = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {src_lo}, {quad_base}, {};", (sub as u32) * 2));
        k.emit(format!("add.u32 {src_hi}, {src_lo}, 1;"));

        let a0 = shfl_sel4(k, &w_lo, src_lo);
        let a1 = shfl_sel4(k, &w_hi, src_lo);
        let a2 = shfl_sel4(k, &w_lo, src_hi);
        let a3 = shfl_sel4(k, &w_hi, src_hi);

        let b_k0 = k.reg(PtxType::U32);
        let b_k1 = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {b_k0}, {k_sub}, {tig2};"));
        k.emit(format!("add.u32 {b_k1}, {b_k0}, 8;"));
        let p_b0 = k.reg(PtxType::Pred);
        let p_b1 = k.reg(PtxType::Pred);
        let p_lb0 = k.reg(PtxType::Pred);
        let p_lb1 = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_b0}, {b_k0}, {lowrank};"));
        k.emit(format!("setp.lt.u32 {p_b1}, {b_k1}, {lowrank};"));
        k.emit(format!("and.pred {p_lb0}, {p_gid_t}, {p_b0};"));
        k.emit(format!("and.pred {p_lb1}, {p_gid_t}, {p_b1};"));

        let s_e0 = k.reg(PtxType::U32);
        let sp0 = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {s_e0}, {gid_r_off}, {b_k0};"));
        k.emit(format!("mad.lo.u32 {sp0}, {s_e0}, 2, {r_smem};"));
        let b0 = k.reg(PtxType::B32);
        let b1 = k.reg(PtxType::B32);
        k.emit(format!("mov.b32 {b0}, 0;"));
        k.emit(format!("mov.b32 {b1}, 0;"));
        k.emit(format!("@{p_lb0} ld.shared.b32 {b0}, [{sp0}];"));
        k.emit(format!("@{p_lb1} ld.shared.b32 {b1}, [{sp0}+16];"));

        k.mma_m16n8k16_bf16_f32([a0, a1, a2, a3], [b0, b1], c);
    }

    k.emit(format!("add.u32 {k_idx}, {k_idx}, 128;"));
    k.bra(&l_k);
    k.emit_label(&l_ke);

    // 4-way Split-K merge across all 4 warps via red_smem (`[0..2048)` B).
    let red_addr = k.reg(PtxType::U32);
    let w512 = k.reg(PtxType::U32);
    let gid32 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w512}, {wid}, 9;"));
    k.emit(format!("shl.b32 {gid32}, {gid}, 5;"));
    k.emit(format!("add.u32 {red_addr}, {red_smem}, {w512};"));
    k.emit(format!("add.u32 {red_addr}, {red_addr}, {gid32};"));
    k.emit(format!("mad.lo.u32 {red_addr}, {col0}, 4, {red_addr};"));

    let p_nw0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_nw0}, {wid}, 0;"));
    let l_skip_st = k.label("sk_split_st");
    k.bra_if_not(p_nw0, &l_skip_st);
    k.emit(format!("st.shared.v2.f32 [{red_addr}], {{{}, {}}};", c[0], c[1]));
    k.emit(format!("st.shared.v2.f32 [{red_addr}+256], {{{}, {}}};", c[2], c[3]));
    k.emit_label(&l_skip_st);
    k.bar_sync();

    k.bra_if(p_nw0, &l_done);

    let mut pl = [[PtxReg { id: 0, ty: PtxType::F32 }; 4]; 3];
    for w in 0..3usize {
        for r in 0..4usize {
            pl[w][r] = k.reg(PtxType::F32);
        }
        let lo_off = ((w + 1) as u32) * 512;
        let hi_off = lo_off + 256;
        k.emit(format!(
            "ld.shared.v2.f32 {{{}, {}}}, [{red_addr}+{lo_off}];",
            pl[w][0], pl[w][1]
        ));
        k.emit(format!(
            "ld.shared.v2.f32 {{{}, {}}}, [{red_addr}+{hi_off}];",
            pl[w][2], pl[w][3]
        ));
    }
    for r in 0..4usize {
        let s01 = k.reg(PtxType::F32);
        let s23 = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {s01}, {}, {};", c[r], pl[0][r]));
        k.emit(format!("add.f32 {s23}, {}, {};", pl[1][r], pl[2][r]));
        k.emit(format!("add.f32 {}, {s01}, {s23};", c[r]));
    }

    let p_s0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_s0}, {s_idx}, 0;"));
    let inv_s = format!("0f{:08x}", 0.25f32.to_bits());

    let mut emit_collapse = |d_val: PtxReg, p_d: PtxReg, col_val: PtxReg, p_c: PtxReg, dot: PtxReg| {
        let g = k.sigmoid_f32(dot);
        let p_dc = k.reg(PtxType::Pred);
        let p_val = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_dc}, {p_d}, {p_c};"));
        k.emit(format!("and.pred {p_val}, {p_dc}, {p_s};"));

        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {col_val};"));
        let xn_row = k.reg(PtxType::U32);
        let xn_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xn_row}, {gt}, {s_streams}, {s_idx};"));
        k.emit(format!("mad.lo.u32 {xn_idx}, {xn_row}, {h_dim}, {d_val};"));
        let xnp = k.addr_add_u32_elem(xn, xn_idx, 2);
        let x_raw = k.reg(PtxType::U16);
        k.emit(format!("mov.u16 {x_raw}, 0;"));
        k.emit(format!("@{p_val} ld.global.nc.u16 {x_raw}, [{xnp}];"));
        let x_f = k.bf16_to_f32(x_raw);
        let contrib = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {contrib}, {g}, {x_f};"));
        k.emit(format!("@!{p_val} mov.f32 {contrib}, 0f00000000;"));
        for mask in [8u32, 4u32] {
            let peer = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {peer}, {contrib}, {mask}, 0x1f, 0xffffffff;"));
            k.emit(format!("add.f32 {contrib}, {contrib}, {peer};"));
        }
        k.emit(format!("mul.f32 {contrib}, {contrib}, {inv_s};"));
        let bf = k.f32_to_bf16(contrib);
        let o_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {o_idx}, {gt}, {h_dim}, {d_val};"));
        let op = k.addr_add_u32_elem(out_x, o_idx, 2);
        let p_st = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_st}, {p_s0}, {p_val};"));
        k.emit(format!("@{p_st} st.global.b16 [{op}], {bf};"));
    };

    emit_collapse(d_lo, p_dlo, col0, p_col0, c[0]);
    if !single_token {
        emit_collapse(d_lo, p_dlo, col1, p_col1, c[1]);
    }
    emit_collapse(d_hi, p_dhi, col0, p_col0, c[2]);
    if !single_token {
        emit_collapse(d_hi, p_dhi, col1, p_col1, c[3]);
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Zero-shuffle pre-packed BF16 Tensor Core MMA (`m16n8k16`) GR up-projection + 4-stream collapse.
/// Grid: `(ceil(h_dim / 4), 1 or ceil(t_count / 8), 1)`, Block: `128` (1 row-tile x 4-way Split-K),
/// Static SMEM: `1536 B`, Dynamic SMEM: `min(t_count, 8) * (lowrank + 8) * 2` B.
fn emit_gr_up_mix_reduce_packed_mma(k: &mut PtxKernel, single_token: bool) {
    const T_CHUNK: usize = 8;

    let xn = k.param_u64("xn");
    let r = k.param_u64("r");
    let up_packed = k.param_u64("up_packed");
    let out_x = k.param_u64("out_x");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let lowrank = k.param_u32("lowrank");
    let s_streams = k.param_u32("s_streams");
    let k_blocks = k.param_u32("k_blocks");

    k.set_maxntid(128);
    let red_smem = k.static_smem_u32(1536);
    let r_smem = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("pk_up_done");
    let t0 = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    if single_token {
        let _ = (cid_y, t_count);
        k.emit(format!("mov.u32 {t0}, 0;"));
        k.emit(format!("mov.u32 {t_cnt}, 1;"));
    } else {
        k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", T_CHUNK as u32));
        let p_t0 = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_count};"));
        k.bra_if(p_t0, &l_done);
        let t_rem = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {t_rem}, {t_count}, {t0};"));
        k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", T_CHUNK as u32));
    }
    k.pdl_wait();

    // Stage r[t0..t0+t_cnt, 0..lowrank] (+8 bf16 padding) into dynamic SMEM across 4 warps.
    let r_stride = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {r_stride}, {lowrank}, 8;"));
    let lane8 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lane8}, {lane}, 3;"));
    let t_cur = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t_cur}, {wid};"));
    let l_st_r = k.label("pk_st_r");
    let l_st_re = k.label("pk_st_re");
    let p_tc = k.reg(PtxType::Pred);
    k.emit_label(&l_st_r);
    k.emit(format!("setp.ge.u32 {p_tc}, {t_cur}, {t_cnt};"));
    k.bra_if(p_tc, &l_st_re);

    let gt_r = k.reg(PtxType::U32);
    let r_row_off = k.reg(PtxType::U32);
    let s_row_off = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {gt_r}, {t0}, {t_cur};"));
    k.emit(format!("mul.lo.u32 {r_row_off}, {gt_r}, {lowrank};"));
    k.emit(format!("mul.lo.u32 {s_row_off}, {t_cur}, {r_stride};"));
    let r_row_ptr = k.addr_add_u32_elem(r, r_row_off, 2);
    let s_row_ptr = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {s_row_ptr}, {s_row_off}, 2, {r_smem};"));

    let ri = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {ri}, {lane8};"));
    let l_r = k.label("pk_lr");
    let l_r_end = k.label("pk_lr_end");
    let p_r = k.reg(PtxType::Pred);
    k.emit_label(&l_r);
    k.emit(format!("setp.ge.u32 {p_r}, {ri}, {lowrank};"));
    k.bra_if(p_r, &l_r_end);

    let ri_end = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {ri_end}, {ri}, 8;"));
    let p_full8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.le.u32 {p_full8}, {ri_end}, {lowrank};"));
    let l_rtail = k.label("pk_lrtail");
    let l_rnext = k.label("pk_lrnxt");
    k.bra_if_not(p_full8, &l_rtail);

    let rp = k.addr_add_u32_elem(r_row_ptr, ri, 2);
    let r_vec = k.ld_global_nc_v4_b32(rp);
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {ri}, 2, {s_row_ptr};"));
    k.emit(format!(
        "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
        r_vec[0], r_vec[1], r_vec[2], r_vec[3]
    ));
    k.bra(&l_rnext);

    k.emit_label(&l_rtail);
    for j in 0..8u32 {
        let rj = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {rj}, {ri}, {j};"));
        let p_rj = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_rj}, {rj}, {lowrank};"));
        let l_skr = k.label("pk_skrj");
        k.bra_if_not(p_rj, &l_skr);
        let rpj = k.addr_add_u32_elem(r_row_ptr, rj, 2);
        let r_raw = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {r_raw}, [{rpj}];"));
        let spj = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {spj}, {rj}, 2, {s_row_ptr};"));
        k.emit(format!("st.shared.u16 [{spj}], {r_raw};"));
        k.emit_label(&l_skr);
    }

    k.emit_label(&l_rnext);
    k.emit(format!("add.u32 {ri}, {ri}, 256;"));
    k.bra(&l_r);
    k.emit_label(&l_r_end);

    k.emit(format!("add.u32 {t_cur}, {t_cur}, 4;"));
    k.bra(&l_st_r);
    k.emit_label(&l_st_re);
    k.bar_sync();

    let gid = k.reg(PtxType::U32);
    let tig = k.reg(PtxType::U32);
    let tig2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {gid}, {lane}, 2;"));
    k.emit(format!("and.b32 {tig}, {lane}, 3;"));
    k.emit(format!("shl.b32 {tig2}, {tig}, 1;"));
    let col0 = tig2;
    let col1 = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {col1}, {col0}, 1;"));
    let p_gid_t = k.reg(PtxType::Pred);
    let p_col0 = k.reg(PtxType::Pred);
    let p_col1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_gid_t}, {gid}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col0}, {col0}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col1}, {col1}, {t_cnt};"));
    let gid_r_off = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {gid_r_off}, {gid}, {r_stride};"));

    let rt = cid_x;
    let d_base = k.reg(PtxType::U32);
    let gid_d = k.reg(PtxType::U32);
    let s_idx = k.reg(PtxType::U32);
    let d_lo = k.reg(PtxType::U32);
    let d_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d_base}, {rt}, 2;"));
    k.emit(format!("shr.u32 {gid_d}, {gid}, 2;"));
    k.emit(format!("and.b32 {s_idx}, {gid}, 3;"));
    k.emit(format!("add.u32 {d_lo}, {d_base}, {gid_d};"));
    k.emit(format!("add.u32 {d_hi}, {d_lo}, 2;"));

    let p_dlo = k.reg(PtxType::Pred);
    let p_dhi = k.reg(PtxType::Pred);
    let p_s = k.reg(PtxType::Pred);
    let p_db_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_dlo}, {d_lo}, {h_dim};"));
    k.emit(format!("setp.lt.u32 {p_dhi}, {d_hi}, {h_dim};"));
    k.emit(format!("setp.lt.u32 {p_s}, {s_idx}, {s_streams};"));
    k.emit(format!("setp.ge.u32 {p_db_oob}, {d_base}, {h_dim};"));
    k.bra_if(p_db_oob, &l_done);

    let mut c = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for r_acc in &mut c {
        *r_acc = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {r_acc}, 0f00000000;"));
    }

    let l_ke = k.label("pk_k_up_end");
    let l_kgen = k.label("pk_k_up_gen");

    let lane16 = k.reg(PtxType::U32);
    let lane64 = k.reg(PtxType::U64);
    k.emit(format!("shl.b32 {lane16}, {lane}, 4;"));
    k.emit(format!("cvt.u64.u32 {lane64}, {lane16};"));

    let emit_mma_kb = |k: &mut PtxKernel, kb_v: PtxReg, w_lo: &[PtxReg; 4], w_hi: &[PtxReg; 4], c_arr: [PtxReg; 4]| {
        let k_sub0 = k.reg(PtxType::U32);
        let k_s0_t = k.reg(PtxType::U32);
        let s_e0 = k.reg(PtxType::U32);
        let sp0 = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {k_sub0}, {kb_v}, 5;"));
        k.emit(format!("add.u32 {k_s0_t}, {k_sub0}, {tig2};"));
        k.emit(format!("add.u32 {s_e0}, {gid_r_off}, {k_s0_t};"));
        k.emit(format!("mad.lo.u32 {sp0}, {s_e0}, 2, {r_smem};"));

        for sub in 0..2usize {
            let b_k0 = k.reg(PtxType::U32);
            let b_k1 = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {b_k0}, {k_s0_t}, {};", (sub as u32) * 16));
            k.emit(format!("add.u32 {b_k1}, {b_k0}, 8;"));
            let p_b0 = k.reg(PtxType::Pred);
            let p_b1 = k.reg(PtxType::Pred);
            let p_lb0 = k.reg(PtxType::Pred);
            let p_lb1 = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_b0}, {b_k0}, {lowrank};"));
            k.emit(format!("setp.lt.u32 {p_b1}, {b_k1}, {lowrank};"));
            k.emit(format!("and.pred {p_lb0}, {p_gid_t}, {p_b0};"));
            k.emit(format!("and.pred {p_lb1}, {p_gid_t}, {p_b1};"));

            let b0 = k.reg(PtxType::B32);
            let b1 = k.reg(PtxType::B32);
            k.emit(format!("mov.b32 {b0}, 0;"));
            k.emit(format!("mov.b32 {b1}, 0;"));
            let off0 = (sub as u32) * 32;
            let off1 = off0 + 16;
            k.emit(format!("@{p_lb0} ld.shared.b32 {b0}, [{sp0}+{off0}];"));
            k.emit(format!("@{p_lb1} ld.shared.b32 {b1}, [{sp0}+{off1}];"));
            k.mma_m16n8k16_bf16_f32(
                [w_lo[sub * 2], w_hi[sub * 2], w_lo[sub * 2 + 1], w_hi[sub * 2 + 1]],
                [b0, b1],
                c_arr,
            );
        }
    };

    let make_up_ptrs = |k: &mut PtxKernel, kb_v: PtxReg| -> (PtxReg, PtxReg) {
        let tile_idx = k.reg(PtxType::U32);
        let tile_off = k.reg(PtxType::U64);
        let p_lo = k.reg(PtxType::U64);
        let p_hi = k.reg(PtxType::U64);
        k.emit(format!("mad.lo.u32 {tile_idx}, {rt}, {k_blocks}, {kb_v};"));
        k.emit(format!("mul.wide.u32 {tile_off}, {tile_idx}, 1024;"));
        k.emit(format!("add.u64 {tile_off}, {tile_off}, {lane64};"));
        k.emit(format!("add.u64 {p_lo}, {up_packed}, {tile_off};"));
        k.emit(format!("add.u64 {p_hi}, {p_lo}, 512;"));
        (p_lo, p_hi)
    };

    // Fast path for lowrank=256 (k_blocks==8): issue both K-blocks (4x v4.b32) back-to-back before MMA.
    let p_kb8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_kb8}, {k_blocks}, 8;"));
    k.bra_if_not(p_kb8, &l_kgen);
    {
        let kb0 = wid;
        let kb1 = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {kb1}, {wid}, 4;"));
        let (p_lo0, p_hi0) = make_up_ptrs(k, kb0);
        let (p_lo1, p_hi1) = make_up_ptrs(k, kb1);
        let w_lo0 = k.ld_global_nc_v4_stream(p_lo0, pol);
        let w_hi0 = k.ld_global_nc_v4_stream(p_hi0, pol);
        let w_lo1 = k.ld_global_nc_v4_stream(p_lo1, pol);
        let w_hi1 = k.ld_global_nc_v4_stream(p_hi1, pol);
        emit_mma_kb(k, kb0, &w_lo0, &w_hi0, c);
        emit_mma_kb(k, kb1, &w_lo1, &w_hi1, c);
        k.bra(&l_ke);
    }

    k.emit_label(&l_kgen);
    let kb = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {kb}, {wid};"));
    let l_k = k.label("pk_k_up");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_k);
    k.emit(format!("setp.ge.u32 {p_k}, {kb}, {k_blocks};"));
    k.bra_if(p_k, &l_ke);

    let (p_lo, p_hi) = make_up_ptrs(k, kb);
    let w_lo = k.ld_global_nc_v4_stream(p_lo, pol);
    let w_hi = k.ld_global_nc_v4_stream(p_hi, pol);
    emit_mma_kb(k, kb, &w_lo, &w_hi, c);

    k.emit(format!("add.u32 {kb}, {kb}, 4;"));
    k.bra(&l_k);
    k.emit_label(&l_ke);

    // 4-way Split-K merge across warps 1..3 -> warp 0 in red_smem ([0..1536) B).
    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    let l_skip_st = k.label("pk_up_skst");
    k.bra_if(p_w0, &l_skip_st);
    {
        let w_slot = k.reg(PtxType::U32);
        let ws512 = k.reg(PtxType::U32);
        let gid32 = k.reg(PtxType::U32);
        let red_st = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {w_slot}, {wid}, 1;"));
        k.emit(format!("shl.b32 {ws512}, {w_slot}, 9;"));
        k.emit(format!("shl.b32 {gid32}, {gid}, 5;"));
        k.emit(format!("add.u32 {red_st}, {red_smem}, {ws512};"));
        k.emit(format!("add.u32 {red_st}, {red_st}, {gid32};"));
        k.emit(format!("mad.lo.u32 {red_st}, {col0}, 4, {red_st};"));
        k.emit(format!("st.shared.v2.f32 [{red_st}], {{{}, {}}};", c[0], c[1]));
        k.emit(format!("st.shared.v2.f32 [{red_st}+256], {{{}, {}}};", c[2], c[3]));
    }
    k.emit_label(&l_skip_st);
    k.bar_sync();

    k.bra_if_not(p_w0, &l_done);

    let gid32_rd = k.reg(PtxType::U32);
    let red_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {gid32_rd}, {gid}, 5;"));
    k.emit(format!("add.u32 {red_base}, {red_smem}, {gid32_rd};"));
    k.emit(format!("mad.lo.u32 {red_base}, {col0}, 4, {red_base};"));
    let mut pr = [[PtxReg { id: 0, ty: PtxType::F32 }; 4]; 3];
    for s in 0..3usize {
        for r_acc in &mut pr[s] {
            *r_acc = k.reg(PtxType::F32);
        }
        let off_lo = (s as u32) * 512;
        let off_hi = off_lo + 256;
        k.emit(format!("ld.shared.v2.f32 {{{}, {}}}, [{red_base}+{off_lo}];", pr[s][0], pr[s][1]));
        k.emit(format!("ld.shared.v2.f32 {{{}, {}}}, [{red_base}+{off_hi}];", pr[s][2], pr[s][3]));
    }
    for r in 0..4usize {
        let c_even = k.reg(PtxType::F32);
        let c_odd = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {c_even}, {}, {};", c[r], pr[1][r]));
        k.emit(format!("add.f32 {c_odd}, {}, {};", pr[0][r], pr[2][r]));
        k.emit(format!("add.f32 {}, {c_even}, {c_odd};", c[r]));
    }

    let p_s0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_s0}, {s_idx}, 0;"));
    let inv_s = format!("0f{:08x}", 0.25f32.to_bits());

    let mut emit_collapse = |d_val: PtxReg, p_d: PtxReg, col_val: PtxReg, p_c: PtxReg, dot: PtxReg| {
        let g = k.sigmoid_f32(dot);
        let p_dc = k.reg(PtxType::Pred);
        let p_val = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_dc}, {p_d}, {p_c};"));
        k.emit(format!("and.pred {p_val}, {p_dc}, {p_s};"));

        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {col_val};"));
        let xn_row = k.reg(PtxType::U32);
        let xn_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xn_row}, {gt}, {s_streams}, {s_idx};"));
        k.emit(format!("mad.lo.u32 {xn_idx}, {xn_row}, {h_dim}, {d_val};"));
        let xnp = k.addr_add_u32_elem(xn, xn_idx, 2);
        let x_raw = k.reg(PtxType::U16);
        k.emit(format!("mov.u16 {x_raw}, 0;"));
        k.emit(format!("@{p_val} ld.global.nc.u16 {x_raw}, [{xnp}];"));
        let x_f = k.bf16_to_f32(x_raw);
        let contrib = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {contrib}, {g}, {x_f};"));
        k.emit(format!("@!{p_val} mov.f32 {contrib}, 0f00000000;"));
        for mask in [8u32, 4u32] {
            let peer = k.reg(PtxType::F32);
            k.emit(format!("shfl.sync.bfly.b32 {peer}, {contrib}, {mask}, 0x1f, 0xffffffff;"));
            k.emit(format!("add.f32 {contrib}, {contrib}, {peer};"));
        }
        k.emit(format!("mul.f32 {contrib}, {contrib}, {inv_s};"));
        let bf = k.f32_to_bf16(contrib);
        let o_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {o_idx}, {gt}, {h_dim}, {d_val};"));
        let op = k.addr_add_u32_elem(out_x, o_idx, 2);
        let p_st = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_st}, {p_s0}, {p_val};"));
        k.emit(format!("@{p_st} st.global.b16 [{op}], {bf};"));
    };

    emit_collapse(d_lo, p_dlo, col0, p_col0, c[0]);
    if !single_token {
        emit_collapse(d_lo, p_dlo, col1, p_col1, c[1]);
    }
    emit_collapse(d_hi, p_dhi, col0, p_col0, c[2]);
    if !single_token {
        emit_collapse(d_hi, p_dhi, col1, p_col1, c[3]);
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Dedicated T=1 Vitrified-GR FP8 down-projection + BF16 inject gating (`256` threads = 8 warps/row).
/// Grid: `(tot_rows, 1, 1)`, Block: `256`, Static SMEM: `32 B`.
fn emit_gr_down_silu_inject_fp8_t1(k: &mut PtxKernel) {
    let xn = k.param_u64("xn");
    let down_w = k.param_u64("down_w");
    let down_scales = k.param_u64("down_scales");
    let inj_w = k.param_u64("inj_w");
    let out_r = k.param_u64("out_r");
    let out_inj = k.param_u64("out_inj");
    let _t_count = k.param_u32("t_count");
    let sh_dim = k.param_u32("sh_dim");
    let lowrank = k.param_u32("lowrank");
    let s_streams = k.param_u32("s_streams");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(32);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let row = k.ctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let tot_rows = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {tot_rows}, {lowrank}, {s_streams};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_row}, {row}, {tot_rows};"));
    let l_done = k.label("done");
    k.bra_if(p_row, &l_done);

    let p_is_inj = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_is_inj}, {row}, {lowrank};"));
    let sub_row = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {sub_row}, {row}, {lowrank};"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    let w_sc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {w_sc}, 0f3f800000;"));
    let c8 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {c8}, 8;"));

    let l_inj_path = k.label("inj_path");
    let l_red = k.label("red");
    k.bra_if(p_is_inj, &l_inj_path);

    // FP8 down_w[row, 0..sh_dim] + down_scales[row]
    {
        let off_d = k.reg(PtxType::U64);
        let w_base = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {off_d}, {row}, {sh_dim};"));
        k.emit(format!("add.u64 {w_base}, {down_w}, {off_d};"));
        let dsp = k.addr_add_u32_elem(down_scales, row, 4);
        k.emit(format!("ld.global.nc.f32 {w_sc}, [{dsp}];"));

        let col = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {col}, {tid}, 4;"));
        let l_k = k.label("kf");
        let l_ke = k.label("kfe");
        let p_k = k.reg(PtxType::Pred);
        k.emit_label(&l_k);
        k.emit(format!("setp.ge.u32 {p_k}, {col}, {sh_dim};"));
        k.bra_if(p_k, &l_ke);

        let col_end = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {col_end}, {col}, 16;"));
        let p_full16 = k.reg(PtxType::Pred);
        k.emit(format!("setp.le.u32 {p_full16}, {col_end}, {sh_dim};"));
        let l_tail = k.label("ftail");
        let l_knext = k.label("fkn");
        k.bra_if_not(p_full16, &l_tail);

        let wptr = k.addr_add_u32_elem(w_base, col, 1);
        let wv = k.ld_global_nc_v4_stream(wptr, pol);
        let mut wf = Vec::with_capacity(16);
        for &word in &wv {
            let fs = k.e4m3x4_to_f32x4(word);
            wf.extend_from_slice(&fs);
        }
        let xp0 = k.addr_add_u32_elem(xn, col, 2);
        let xp1 = k.addr_add_u32_elem(xp0, c8, 2);
        let xv0 = k.ld_global_nc_v4_b32(xp0);
        let xv1 = k.ld_global_nc_v4_b32(xp1);
        for (i, &w_raw) in xv0.iter().chain(xv1.iter()).enumerate() {
            let (x0, x1) = k.bf16x2_to_f32_pair(w_raw);
            k.emit(format!("fma.rn.f32 {acc}, {}, {x0}, {acc};", wf[i * 2]));
            k.emit(format!("fma.rn.f32 {acc}, {}, {x1}, {acc};", wf[i * 2 + 1]));
        }
        k.bra(&l_knext);

        k.emit_label(&l_tail);
        for j in 0..16u32 {
            let cj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {cj}, {col}, {j};"));
            let p_cj = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_cj}, {cj}, {sh_dim};"));
            let l_sk = k.label("sktf");
            k.bra_if_not(p_cj, &l_sk);
            let wpj = k.addr_add_u32_elem(w_base, cj, 1);
            let xpj = k.addr_add_u32_elem(xn, cj, 2);
            let wu = k.reg(PtxType::U32);
            let xr = k.reg(PtxType::U16);
            k.emit(format!("ld.global.nc.u8 {wu}, [{wpj}];"));
            k.emit(format!("ld.global.nc.u16 {xr}, [{xpj}];"));
            let wfj = k.e4m3_to_f32_exact(wu);
            let xfj = k.bf16_to_f32(xr);
            k.emit(format!("fma.rn.f32 {acc}, {wfj}, {xfj}, {acc};"));
            k.emit_label(&l_sk);
        }

        k.emit_label(&l_knext);
        k.emit(format!("add.u32 {col}, {col}, 4096;"));
        k.bra(&l_k);
        k.emit_label(&l_ke);
        k.bra(&l_red);
    }

    // BF16 inj_w[sub_row, 0..sh_dim]
    k.emit_label(&l_inj_path);
    {
        let off_i = k.reg(PtxType::U64);
        let w_base = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {off_i}, {sub_row}, {sh_dim};"));
        k.emit(format!("shl.b64 {off_i}, {off_i}, 1;"));
        k.emit(format!("add.u64 {w_base}, {inj_w}, {off_i};"));

        let col = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {col}, {tid}, 3;"));
        let l_k = k.label("ki");
        let l_ke = k.label("kie");
        let p_k = k.reg(PtxType::Pred);
        k.emit_label(&l_k);
        k.emit(format!("setp.ge.u32 {p_k}, {col}, {sh_dim};"));
        k.bra_if(p_k, &l_ke);

        let col_end = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {col_end}, {col}, 8;"));
        let p_full8 = k.reg(PtxType::Pred);
        k.emit(format!("setp.le.u32 {p_full8}, {col_end}, {sh_dim};"));
        let l_tail = k.label("itail");
        let l_knext = k.label("ikn");
        k.bra_if_not(p_full8, &l_tail);
        let wptr = k.addr_add_u32_elem(w_base, col, 2);
        let xptr = k.addr_add_u32_elem(xn, col, 2);
        let wv = k.ld_global_nc_v4_stream(wptr, pol);
        let xv = k.ld_global_nc_v4_b32(xptr);
        for i in 0..4 {
            let (w0, w1) = k.bf16x2_to_f32_pair(wv[i]);
            let (x0, x1) = k.bf16x2_to_f32_pair(xv[i]);
            k.emit(format!("fma.rn.f32 {acc}, {w0}, {x0}, {acc};"));
            k.emit(format!("fma.rn.f32 {acc}, {w1}, {x1}, {acc};"));
        }
        k.bra(&l_knext);

        k.emit_label(&l_tail);
        for j in 0..8u32 {
            let cj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {cj}, {col}, {j};"));
            let p_cj = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_cj}, {cj}, {sh_dim};"));
            let l_sk = k.label("skti");
            k.bra_if_not(p_cj, &l_sk);
            let wpj = k.addr_add_u32_elem(w_base, cj, 2);
            let xpj = k.addr_add_u32_elem(xn, cj, 2);
            let wr = k.reg(PtxType::U16);
            let xr = k.reg(PtxType::U16);
            k.emit(format!("ld.global.nc.u16 {wr}, [{wpj}];"));
            k.emit(format!("ld.global.nc.u16 {xr}, [{xpj}];"));
            let wf = k.bf16_to_f32(wr);
            let xf = k.bf16_to_f32(xr);
            k.emit(format!("fma.rn.f32 {acc}, {wf}, {xf}, {acc};"));
            k.emit_label(&l_sk);
        }

        k.emit_label(&l_knext);
        k.emit(format!("add.u32 {col}, {col}, 2048;"));
        k.bra(&l_k);
        k.emit_label(&l_ke);
    }

    k.emit_label(&l_red);
    let w_sum = k.warp_reduce_sum_f32(acc);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let ws_p = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ws_p}, {wid}, 4, {smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{ws_p}], {w_sum};"));
    k.bar_sync();

    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.bra_if_not(p_w0, &l_done);

    let p_v8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_v8}, {lane}, 8;"));
    let part = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {part}, 0f00000000;"));
    let lp_p = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {lp_p}, {lane}, 4, {smem};"));
    k.emit(format!("@{p_v8} ld.shared.f32 {part}, [{lp_p}];"));
    let total = k.oct_reduce_sum_f32(part);

    k.bra_if_not(p_l0, &l_done);
    k.emit(format!("@!{p_is_inj} mul.f32 {total}, {total}, {w_sc};"));
    let s_f = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {s_f}, {s_streams};"));
    let scaled = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {scaled}, {total}, {s_f};"));
    let sig_v = k.sigmoid_f32(scaled);
    let silu_v = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {silu_v}, {scaled}, {sig_v};"));
    let two_sig = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {two_sig}, {sig_v}, 0f40000000;"));
    let bf = k.f32_to_bf16(silu_v);
    let ip = k.addr_add_u32_elem(out_inj, sub_row, 4);
    k.emit(format!("@{p_is_inj} st.global.f32 [{ip}], {two_sig};"));
    let rp = k.addr_add_u32_elem(out_r, row, 2);
    k.emit(format!("@!{p_is_inj} st.global.b16 [{rp}], {bf};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Batched Vitrified-GR FP8 down-projection + BF16 inject gating (`256` threads = 8 warps/row, `T_CHUNK = 8`, bit-exact with `_fp8_t1`).
/// Grid: `(tot_rows, ceil(t_count / 8), 1)`, Block: `256`, Static SMEM: `256 B`.
fn emit_gr_down_silu_inject_fp8_batch(k: &mut PtxKernel) {
    const T_CHUNK: usize = 8;
    let xn = k.param_u64("xn");
    let down_w = k.param_u64("down_w");
    let down_scales = k.param_u64("down_scales");
    let inj_w = k.param_u64("inj_w");
    let out_r = k.param_u64("out_r");
    let out_inj = k.param_u64("out_inj");
    let t_count = k.param_u32("t_count");
    let sh_dim = k.param_u32("sh_dim");
    let lowrank = k.param_u32("lowrank");
    let s_streams = k.param_u32("s_streams");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(8 * T_CHUNK * 4);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let row = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let t0 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", T_CHUNK as u32));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_count};"));
    k.bra_if(p_t0, &l_done);

    let tot_rows = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {tot_rows}, {lowrank}, {s_streams};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_row}, {row}, {tot_rows};"));
    k.bra_if(p_row, &l_done);

    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_count}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", T_CHUNK as u32));

    let p_is_inj = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_is_inj}, {row}, {lowrank};"));
    let sub_row = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {sub_row}, {row}, {lowrank};"));

    let mut acc = [PtxReg { id: 0, ty: PtxType::F32 }; T_CHUNK];
    for a in &mut acc {
        *a = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {a}, 0f00000000;"));
    }
    let w_sc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {w_sc}, 0f3f800000;"));
    let c8 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {c8}, 8;"));

    let l_inj_path = k.label("inj_path");
    let l_red = k.label("red");
    k.bra_if(p_is_inj, &l_inj_path);

    // FP8 down_w[row, 0..sh_dim] + down_scales[row]
    {
        let off_d = k.reg(PtxType::U64);
        let w_base = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {off_d}, {row}, {sh_dim};"));
        k.emit(format!("add.u64 {w_base}, {down_w}, {off_d};"));
        let dsp = k.addr_add_u32_elem(down_scales, row, 4);
        k.emit(format!("ld.global.nc.f32 {w_sc}, [{dsp}];"));

        let col = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {col}, {tid}, 4;"));
        let l_k = k.label("kf");
        let l_ke = k.label("kfe");
        let p_k = k.reg(PtxType::Pred);
        k.emit_label(&l_k);
        k.emit(format!("setp.ge.u32 {p_k}, {col}, {sh_dim};"));
        k.bra_if(p_k, &l_ke);

        let col_end = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {col_end}, {col}, 16;"));
        let p_full16 = k.reg(PtxType::Pred);
        k.emit(format!("setp.le.u32 {p_full16}, {col_end}, {sh_dim};"));
        let l_tail = k.label("ftail");
        let l_knext = k.label("fkn");
        k.bra_if_not(p_full16, &l_tail);

        let wptr = k.addr_add_u32_elem(w_base, col, 1);
        let wv = k.ld_global_nc_v4_stream(wptr, pol);
        let mut wf = Vec::with_capacity(16);
        for &word in &wv {
            let fs = k.e4m3x4_to_f32x4(word);
            wf.extend_from_slice(&fs);
        }

        let l_ktd = k.label("fktd");
        for t in 0..T_CHUNK {
            let p_t = k.reg(PtxType::Pred);
            k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
            k.bra_if(p_t, &l_ktd);
            let gt = k.reg(PtxType::U32);
            let xe = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gt}, {t0}, {t};"));
            k.emit(format!("mad.lo.u32 {xe}, {gt}, {sh_dim}, {col};"));
            let xp0 = k.addr_add_u32_elem(xn, xe, 2);
            let xp1 = k.addr_add_u32_elem(xp0, c8, 2);
            let xv0 = k.ld_global_nc_v4_b32(xp0);
            let xv1 = k.ld_global_nc_v4_b32(xp1);
            for (i, &w_raw) in xv0.iter().chain(xv1.iter()).enumerate() {
                let (x0, x1) = k.bf16x2_to_f32_pair(w_raw);
                k.emit(format!("fma.rn.f32 {}, {}, {x0}, {};", acc[t], wf[i * 2], acc[t]));
                k.emit(format!("fma.rn.f32 {}, {}, {x1}, {};", acc[t], wf[i * 2 + 1], acc[t]));
            }
        }
        k.emit_label(&l_ktd);
        k.bra(&l_knext);

        k.emit_label(&l_tail);
        for j in 0..16u32 {
            let cj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {cj}, {col}, {j};"));
            let p_cj = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_cj}, {cj}, {sh_dim};"));
            let l_skj = k.label("fskj");
            k.bra_if_not(p_cj, &l_skj);
            let wpj = k.addr_add_u32_elem(w_base, cj, 1);
            let wu = k.reg(PtxType::U32);
            k.emit(format!("ld.global.nc.u8 {wu}, [{wpj}];"));
            let wfj = k.e4m3_to_f32_exact(wu);
            let l_tj_done = k.label("ftjd");
            for t in 0..T_CHUNK {
                let p_t = k.reg(PtxType::Pred);
                k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
                k.bra_if(p_t, &l_tj_done);
                let gt = k.reg(PtxType::U32);
                let xe = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {gt}, {t0}, {t};"));
                k.emit(format!("mad.lo.u32 {xe}, {gt}, {sh_dim}, {cj};"));
                let xpj = k.addr_add_u32_elem(xn, xe, 2);
                let xr = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {xr}, [{xpj}];"));
                let xfj = k.bf16_to_f32(xr);
                k.emit(format!("fma.rn.f32 {}, {wfj}, {xfj}, {};", acc[t], acc[t]));
            }
            k.emit_label(&l_tj_done);
            k.emit_label(&l_skj);
        }

        k.emit_label(&l_knext);
        k.emit(format!("add.u32 {col}, {col}, 4096;"));
        k.bra(&l_k);
        k.emit_label(&l_ke);
        k.bra(&l_red);
    }

    // BF16 inj_w[sub_row, 0..sh_dim]
    k.emit_label(&l_inj_path);
    {
        let off_i = k.reg(PtxType::U64);
        let w_base = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {off_i}, {sub_row}, {sh_dim};"));
        k.emit(format!("shl.b64 {off_i}, {off_i}, 1;"));
        k.emit(format!("add.u64 {w_base}, {inj_w}, {off_i};"));

        let col = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {col}, {tid}, 3;"));
        let l_k = k.label("ki");
        let l_ke = k.label("kie");
        let p_k = k.reg(PtxType::Pred);
        k.emit_label(&l_k);
        k.emit(format!("setp.ge.u32 {p_k}, {col}, {sh_dim};"));
        k.bra_if(p_k, &l_ke);

        let col_end = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {col_end}, {col}, 8;"));
        let p_full8 = k.reg(PtxType::Pred);
        k.emit(format!("setp.le.u32 {p_full8}, {col_end}, {sh_dim};"));
        let l_tail = k.label("itail");
        let l_knext = k.label("ikn");
        k.bra_if_not(p_full8, &l_tail);

        let wptr = k.addr_add_u32_elem(w_base, col, 2);
        let wv = k.ld_global_nc_v4_stream(wptr, pol);
        let mut wf = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
        for i in 0..4 {
            let (wa, wb) = k.bf16x2_to_f32_pair(wv[i]);
            wf[i * 2] = wa;
            wf[i * 2 + 1] = wb;
        }

        let l_ktd = k.label("iktd");
        for t in 0..T_CHUNK {
            let p_t = k.reg(PtxType::Pred);
            k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
            k.bra_if(p_t, &l_ktd);
            let gt = k.reg(PtxType::U32);
            let xe = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gt}, {t0}, {t};"));
            k.emit(format!("mad.lo.u32 {xe}, {gt}, {sh_dim}, {col};"));
            let xp = k.addr_add_u32_elem(xn, xe, 2);
            let xv = k.ld_global_nc_v4_b32(xp);
            for i in 0..4 {
                let (x0, x1) = k.bf16x2_to_f32_pair(xv[i]);
                k.emit(format!("fma.rn.f32 {}, {}, {x0}, {};", acc[t], wf[i * 2], acc[t]));
                k.emit(format!("fma.rn.f32 {}, {}, {x1}, {};", acc[t], wf[i * 2 + 1], acc[t]));
            }
        }
        k.emit_label(&l_ktd);
        k.bra(&l_knext);

        k.emit_label(&l_tail);
        for j in 0..8u32 {
            let cj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {cj}, {col}, {j};"));
            let p_cj = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_cj}, {cj}, {sh_dim};"));
            let l_skj = k.label("iskj");
            k.bra_if_not(p_cj, &l_skj);
            let wpj = k.addr_add_u32_elem(w_base, cj, 2);
            let wr = k.reg(PtxType::U16);
            k.emit(format!("ld.global.nc.u16 {wr}, [{wpj}];"));
            let wfj = k.bf16_to_f32(wr);
            let l_tj_done = k.label("itjd");
            for t in 0..T_CHUNK {
                let p_t = k.reg(PtxType::Pred);
                k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
                k.bra_if(p_t, &l_tj_done);
                let gt = k.reg(PtxType::U32);
                let xe = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {gt}, {t0}, {t};"));
                k.emit(format!("mad.lo.u32 {xe}, {gt}, {sh_dim}, {cj};"));
                let xpj = k.addr_add_u32_elem(xn, xe, 2);
                let xr = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {xr}, [{xpj}];"));
                let xfj = k.bf16_to_f32(xr);
                k.emit(format!("fma.rn.f32 {}, {wfj}, {xfj}, {};", acc[t], acc[t]));
            }
            k.emit_label(&l_tj_done);
            k.emit_label(&l_skj);
        }

        k.emit_label(&l_knext);
        k.emit(format!("add.u32 {col}, {col}, 2048;"));
        k.bra(&l_k);
        k.emit_label(&l_ke);
    }

    k.emit_label(&l_red);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let l_red_done = k.label("rd");
    for t in 0..T_CHUNK {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_red_done);
        let w_sum = k.warp_reduce_sum_f32(acc[t]);
        let idx_s = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx_s}, {wid}, {}, {t};", T_CHUNK as u32));
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {idx_s}, 4, {smem};"));
        k.emit(format!("@{p_l0} st.shared.f32 [{sp}], {w_sum};"));
    }
    k.emit_label(&l_red_done);
    k.bar_sync();

    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.bra_if_not(p_w0, &l_done);

    let p_tslot = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_tslot}, {lane}, {t_cnt};"));
    k.bra_if_not(p_tslot, &l_done);

    let mut w_vals = Vec::with_capacity(8);
    for w in 0..8u32 {
        let lp = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {lp}, {lane}, {};", w * (T_CHUNK as u32)));
        let lpp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {lpp}, {lp}, 4, {smem};"));
        let pv = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {pv}, [{lpp}];"));
        w_vals.push(pv);
    }
    let s04 = k.reg(PtxType::F32);
    let s26 = k.reg(PtxType::F32);
    let s15 = k.reg(PtxType::F32);
    let s37 = k.reg(PtxType::F32);
    let s0246 = k.reg(PtxType::F32);
    let s1357 = k.reg(PtxType::F32);
    let sum_t = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {s04}, {}, {};", w_vals[0], w_vals[4]));
    k.emit(format!("add.f32 {s26}, {}, {};", w_vals[2], w_vals[6]));
    k.emit(format!("add.f32 {s15}, {}, {};", w_vals[1], w_vals[5]));
    k.emit(format!("add.f32 {s37}, {}, {};", w_vals[3], w_vals[7]));
    k.emit(format!("add.f32 {s0246}, {s04}, {s26};"));
    k.emit(format!("add.f32 {s1357}, {s15}, {s37};"));
    k.emit(format!("add.f32 {sum_t}, {s0246}, {s1357};"));
    k.emit(format!("@!{p_is_inj} mul.f32 {sum_t}, {sum_t}, {w_sc};"));

    let s_f = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {s_f}, {s_streams};"));
    let scaled = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {scaled}, {sum_t}, {s_f};"));
    let sig_v = k.sigmoid_f32(scaled);
    let silu_v = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {silu_v}, {scaled}, {sig_v};"));
    let two_sig = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {two_sig}, {sig_v}, 0f40000000;"));
    let bf = k.f32_to_bf16(silu_v);

    let gt_out = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {gt_out}, {t0}, {lane};"));
    let inj_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {inj_idx}, {gt_out}, {s_streams}, {sub_row};"));
    let ip = k.addr_add_u32_elem(out_inj, inj_idx, 4);
    k.emit(format!("@{p_is_inj} st.global.f32 [{ip}], {two_sig};"));

    let r_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {r_idx}, {gt_out}, {lowrank}, {row};"));
    let rp = k.addr_add_u32_elem(out_r, r_idx, 2);
    k.emit(format!("@!{p_is_inj} st.global.b16 [{rp}], {bf};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Dedicated T=1 Vitrified-GR FP8 up-projection + stream collapse (`v4.stream` 16 FP8 weights/sub-lane).
/// Grid: `(ceil(h_dim / 4), 1, 1)`, Block: `128`, Dynamic SMEM: `lowrank * 4` B.
fn emit_gr_up_mix_reduce_fp8_t1(k: &mut PtxKernel) {
    let xn = k.param_u64("xn");
    let r = k.param_u64("r");
    let up_perm = k.param_u64("up_perm");
    let up_scales = k.param_u64("up_scales");
    let out_x = k.param_u64("out_x");
    let _t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let lowrank = k.param_u32("lowrank");
    let s_streams = k.param_u32("s_streams");

    k.set_maxntid(128);
    let smem_r = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let ri = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {ri}, {tid}, 1;"));
    let l_r = k.label("lr");
    let l_r_end = k.label("lr_end");
    let p_r = k.reg(PtxType::Pred);
    k.emit_label(&l_r);
    k.emit(format!("setp.ge.u32 {p_r}, {ri}, {lowrank};"));
    k.bra_if(p_r, &l_r_end);
    let rp = k.addr_add_u32_elem(r, ri, 2);
    let raw = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {raw}, [{rp}];"));
    let (rf0, rf1) = k.bf16x2_to_f32_pair(raw);
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {ri}, 4, {smem_r};"));
    k.emit(format!("st.shared.v2.f32 [{sp}], {{{rf0}, {rf1}}};"));
    k.emit(format!("add.u32 {ri}, {ri}, 256;"));
    k.bra(&l_r);
    k.emit_label(&l_r_end);
    k.bar_sync();

    let l_done = k.label("done");
    let d_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d_idx}, {cid}, 4, {wid};"));
    let p_d = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_d}, {d_idx}, {h_dim};"));
    k.bra_if(p_d, &l_done);

    let s_idx = k.reg(PtxType::U32);
    let sub_lane = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {s_idx}, {lane}, 3;"));
    k.emit(format!("and.b32 {sub_lane}, {lane}, 7;"));

    let p_s = k.reg(PtxType::Pred);
    let p_sub0 = k.reg(PtxType::Pred);
    let p_sub0_s = k.reg(PtxType::Pred);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_s}, {s_idx}, {s_streams};"));
    k.emit(format!("setp.eq.u32 {p_sub0}, {sub_lane}, 0;"));
    k.emit(format!("and.pred {p_sub0_s}, {p_sub0}, {p_s};"));
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));

    let sh_f = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {sh_f}, {s_streams};"));

    let up_row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {up_row}, {d_idx}, {s_streams}, {s_idx};"));
    let up_off = k.reg(PtxType::U64);
    let up_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {up_off}, {up_row}, {lowrank};"));
    k.emit(format!("add.u64 {up_base}, {up_perm}, {up_off};"));

    let up_sc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {up_sc}, 0f00000000;"));
    let ups_p = k.addr_add_u32_elem(up_scales, up_row, 4);
    k.emit(format!("@{p_s} ld.global.nc.f32 {up_sc}, [{ups_p}];"));

    let dot0 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {dot0}, 0f00000000;"));
    let k_idx = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {k_idx}, {sub_lane}, 4;"));
    let l_k1 = k.label("k1");
    let l_k1_end = k.label("k1_end");
    let p_k1 = k.reg(PtxType::Pred);
    k.emit_label(&l_k1);
    k.emit(format!("setp.ge.u32 {p_k1}, {k_idx}, {lowrank};"));
    k.bra_if(p_k1, &l_k1_end);

    let k_end = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {k_end}, {k_idx}, 16;"));
    let p_full16 = k.reg(PtxType::Pred);
    k.emit(format!("setp.le.u32 {p_full16}, {k_end}, {lowrank};"));
    let l_ktail = k.label("utail");
    let l_knext = k.label("unext");
    k.bra_if_not(p_full16, &l_ktail);

    let mut wr = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
    for r_w in &mut wr {
        *r_w = k.reg(PtxType::B32);
        k.emit(format!("mov.b32 {r_w}, 0;"));
    }
    let l_skip_up = k.label("skup");
    k.bra_if_not(p_s, &l_skip_up);
    let up_p = k.addr_add_u32_elem(up_base, k_idx, 1);
    let wv = k.ld_global_nc_v4_stream(up_p, pol);
    for (dst, src) in wr.iter().zip(wv.iter()) {
        k.emit(format!("mov.b32 {dst}, {src};"));
    }
    k.emit_label(&l_skip_up);

    let rs_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {rs_off}, {k_idx}, 4, {smem_r};"));
    let mut uf = Vec::with_capacity(16);
    for &word in &wr {
        let fs = k.e4m3x4_to_f32x4(word);
        uf.extend_from_slice(&fs);
    }
    for ch in 0..4usize {
        let r0 = k.reg(PtxType::F32);
        let r1 = k.reg(PtxType::F32);
        let r2 = k.reg(PtxType::F32);
        let r3 = k.reg(PtxType::F32);
        let off = ch * 16;
        k.emit(format!("ld.shared.v4.f32 {{{r0}, {r1}, {r2}, {r3}}}, [{rs_off}+{off}];"));
        for (j, rf_reg) in [r0, r1, r2, r3].into_iter().enumerate() {
            k.emit(format!("fma.rn.f32 {dot0}, {}, {rf_reg}, {dot0};", uf[ch * 4 + j]));
        }
    }
    k.bra(&l_knext);

    k.emit_label(&l_ktail);
    for j in 0..16u32 {
        let kj = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {kj}, {k_idx}, {j};"));
        let p_kj = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_kj}, {kj}, {lowrank};"));
        let l_skj = k.label("skuj");
        k.bra_if_not(p_kj, &l_skj);
        let wu = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {wu}, 0;"));
        let uppj = k.addr_add_u32_elem(up_base, kj, 1);
        k.emit(format!("@{p_s} ld.global.nc.u8 {wu}, [{uppj}];"));
        let ufj = k.e4m3_to_f32_exact(wu);
        let rsj = k.reg(PtxType::U32);
        let rfj = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {rsj}, {kj}, 4, {smem_r};"));
        k.emit(format!("ld.shared.f32 {rfj}, [{rsj}];"));
        k.emit(format!("fma.rn.f32 {dot0}, {ufj}, {rfj}, {dot0};"));
        k.emit_label(&l_skj);
    }

    k.emit_label(&l_knext);
    k.emit(format!("add.u32 {k_idx}, {k_idx}, 128;"));
    k.bra(&l_k1);
    k.emit_label(&l_k1_end);

    let dot_s = k.oct_reduce_sum_f32(dot0);
    k.emit(format!("mul.f32 {dot_s}, {dot_s}, {up_sc};"));
    let g = k.sigmoid_f32(dot_s);
    let xn_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {xn_idx}, {s_idx}, {h_dim}, {d_idx};"));
    let xnp = k.addr_add_u32_elem(xn, xn_idx, 2);
    let x_raw = k.reg(PtxType::U16);
    k.emit(format!("mov.u16 {x_raw}, 0;"));
    k.emit(format!("@{p_sub0_s} ld.global.nc.u16 {x_raw}, [{xnp}];"));
    let x_f = k.bf16_to_f32(x_raw);
    let contrib = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {contrib}, {g}, {x_f};"));
    k.emit(format!("@!{p_sub0_s} mov.f32 {contrib}, 0f00000000;"));
    let sum = k.subwarp4_strided_reduce_sum_f32(contrib);
    k.emit(format!("div.rn.f32 {sum}, {sum}, {sh_f};"));
    let bf = k.f32_to_bf16(sum);
    let op = k.addr_add_u32_elem(out_x, d_idx, 2);
    k.emit(format!("@{p_l0} st.global.b16 [{op}], {bf};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Batched Vitrified-GR FP8 up-projection + stream collapse (`T_CHUNK = 8`, bit-exact with `_fp8_t1`).
/// Grid: `(ceil(h_dim / 4), ceil(t_count / 8), 1)`, Block: `128`, Dynamic SMEM: `min(t_count, 8) * lowrank * 4` B.
fn emit_gr_up_mix_reduce_fp8_batch(k: &mut PtxKernel) {
    const T_CHUNK: usize = 8;
    let xn = k.param_u64("xn");
    let r = k.param_u64("r");
    let up_perm = k.param_u64("up_perm");
    let up_scales = k.param_u64("up_scales");
    let out_x = k.param_u64("out_x");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let lowrank = k.param_u32("lowrank");
    let s_streams = k.param_u32("s_streams");

    k.set_maxntid(128);
    let smem_r = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let t0 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", T_CHUNK as u32));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_count};"));
    k.bra_if(p_t0, &l_done);

    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_count}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", T_CHUNK as u32));

    let r_base_off = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {r_base_off}, {t0}, {lowrank};"));
    let r_base = k.addr_add_u32_elem(r, r_base_off, 2);

    let n_r = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {n_r}, {t_cnt}, {lowrank};"));
    let ri = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {ri}, {tid}, 3;"));
    let l_r = k.label("lr");
    let l_r_end = k.label("lr_end");
    let p_r = k.reg(PtxType::Pred);
    k.emit_label(&l_r);
    k.emit(format!("setp.ge.u32 {p_r}, {ri}, {n_r};"));
    k.bra_if(p_r, &l_r_end);

    let ri_end = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {ri_end}, {ri}, 8;"));
    let p_full8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.le.u32 {p_full8}, {ri_end}, {n_r};"));
    let l_rtail = k.label("lrtail");
    let l_rnext = k.label("lrnxt");
    k.bra_if_not(p_full8, &l_rtail);

    let rp = k.addr_add_u32_elem(r_base, ri, 2);
    let r_vec = k.ld_global_nc_v4_b32(rp);
    let mut r_f = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
    for (i, w_b32) in r_vec.into_iter().enumerate() {
        let (ra, rb) = k.bf16x2_to_f32_pair(w_b32);
        r_f[i * 2] = ra;
        r_f[i * 2 + 1] = rb;
    }
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {ri}, 4, {smem_r};"));
    k.emit(format!(
        "st.shared.v4.f32 [{sp}], {{{}, {}, {}, {}}};",
        r_f[0], r_f[1], r_f[2], r_f[3]
    ));
    k.emit(format!(
        "st.shared.v4.f32 [{sp}+16], {{{}, {}, {}, {}}};",
        r_f[4], r_f[5], r_f[6], r_f[7]
    ));
    k.bra(&l_rnext);

    k.emit_label(&l_rtail);
    for j in 0..8u32 {
        let rj = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {rj}, {ri}, {j};"));
        let p_rj = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_rj}, {rj}, {n_r};"));
        let l_skr = k.label("skrj");
        k.bra_if_not(p_rj, &l_skr);
        let rpj = k.addr_add_u32_elem(r_base, rj, 2);
        let r_raw = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {r_raw}, [{rpj}];"));
        let r_fv = k.bf16_to_f32(r_raw);
        let spj = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {spj}, {rj}, 4, {smem_r};"));
        k.emit(format!("st.shared.f32 [{spj}], {r_fv};"));
        k.emit_label(&l_skr);
    }

    k.emit_label(&l_rnext);
    k.emit(format!("add.u32 {ri}, {ri}, 1024;"));
    k.bra(&l_r);
    k.emit_label(&l_r_end);
    k.bar_sync();

    let d_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d_idx}, {cid_x}, 4, {wid};"));
    let p_d = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_d}, {d_idx}, {h_dim};"));
    k.bra_if(p_d, &l_done);

    let s_idx = k.reg(PtxType::U32);
    let sub_lane = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {s_idx}, {lane}, 3;"));
    k.emit(format!("and.b32 {sub_lane}, {lane}, 7;"));

    let p_s = k.reg(PtxType::Pred);
    let p_sub0 = k.reg(PtxType::Pred);
    let p_sub0_s = k.reg(PtxType::Pred);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_s}, {s_idx}, {s_streams};"));
    k.emit(format!("setp.eq.u32 {p_sub0}, {sub_lane}, 0;"));
    k.emit(format!("and.pred {p_sub0_s}, {p_sub0}, {p_s};"));
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));

    let sh_f = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {sh_f}, {s_streams};"));

    let up_row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {up_row}, {d_idx}, {s_streams}, {s_idx};"));
    let up_off = k.reg(PtxType::U64);
    let up_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {up_off}, {up_row}, {lowrank};"));
    k.emit(format!("add.u64 {up_base}, {up_perm}, {up_off};"));

    let up_sc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {up_sc}, 0f00000000;"));
    let ups_p = k.addr_add_u32_elem(up_scales, up_row, 4);
    k.emit(format!("@{p_s} ld.global.nc.f32 {up_sc}, [{ups_p}];"));

    let dots = k.reg_array(PtxType::F32, T_CHUNK);
    for &dreg in &dots {
        k.emit(format!("mov.f32 {dreg}, 0f00000000;"));
    }
    let r_regs = k.reg_array(PtxType::F32, 4);

    let k_idx = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {k_idx}, {sub_lane}, 4;"));
    let l_k1 = k.label("k1");
    let l_k1_end = k.label("k1_end");
    let p_k1 = k.reg(PtxType::Pred);
    k.emit_label(&l_k1);
    k.emit(format!("setp.ge.u32 {p_k1}, {k_idx}, {lowrank};"));
    k.bra_if(p_k1, &l_k1_end);

    let k_end = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {k_end}, {k_idx}, 16;"));
    let p_full16 = k.reg(PtxType::Pred);
    k.emit(format!("setp.le.u32 {p_full16}, {k_end}, {lowrank};"));
    let l_ktail = k.label("utail");
    let l_knext = k.label("unext");
    k.bra_if_not(p_full16, &l_ktail);

    let mut wr = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
    for r_w in &mut wr {
        *r_w = k.reg(PtxType::B32);
        k.emit(format!("mov.b32 {r_w}, 0;"));
    }
    let l_skip_up = k.label("skup");
    k.bra_if_not(p_s, &l_skip_up);
    let up_p = k.addr_add_u32_elem(up_base, k_idx, 1);
    let wv = k.ld_global_nc_v4_stream(up_p, pol);
    for (dst, src) in wr.iter().zip(wv.iter()) {
        k.emit(format!("mov.b32 {dst}, {src};"));
    }
    k.emit_label(&l_skip_up);

    let mut uf = Vec::with_capacity(16);
    for &word in &wr {
        let fs = k.e4m3x4_to_f32x4(word);
        uf.extend_from_slice(&fs);
    }

    let l_kt_done = k.label("ktd");
    for t in 0..T_CHUNK {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_kt_done);
        let rs_off = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {rs_off}, {t}, {lowrank}, {k_idx};"));
        k.emit(format!("mad.lo.u32 {rs_off}, {rs_off}, 4, {smem_r};"));
        for ch in 0..4usize {
            let off = ch * 16;
            k.emit(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{rs_off}+{off}];",
                r_regs[0], r_regs[1], r_regs[2], r_regs[3]
            ));
            for j in 0..4usize {
                k.emit(format!(
                    "fma.rn.f32 {}, {}, {}, {};",
                    dots[t],
                    uf[ch * 4 + j],
                    r_regs[j],
                    dots[t]
                ));
            }
        }
    }
    k.emit_label(&l_kt_done);
    k.bra(&l_knext);

    k.emit_label(&l_ktail);
    for j in 0..16u32 {
        let kj = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {kj}, {k_idx}, {j};"));
        let p_kj = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_kj}, {kj}, {lowrank};"));
        let l_skj = k.label("skuj");
        k.bra_if_not(p_kj, &l_skj);
        let wu = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {wu}, 0;"));
        let uppj = k.addr_add_u32_elem(up_base, kj, 1);
        k.emit(format!("@{p_s} ld.global.nc.u8 {wu}, [{uppj}];"));
        let ufj = k.e4m3_to_f32_exact(wu);
        let l_tjd = k.label("tjd");
        for t in 0..T_CHUNK {
            let p_t = k.reg(PtxType::Pred);
            k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
            k.bra_if(p_t, &l_tjd);
            let rsj = k.reg(PtxType::U32);
            let rfj = k.reg(PtxType::F32);
            k.emit(format!("mad.lo.u32 {rsj}, {t}, {lowrank}, {kj};"));
            k.emit(format!("mad.lo.u32 {rsj}, {rsj}, 4, {smem_r};"));
            k.emit(format!("ld.shared.f32 {rfj}, [{rsj}];"));
            k.emit(format!("fma.rn.f32 {}, {ufj}, {rfj}, {};", dots[t], dots[t]));
        }
        k.emit_label(&l_tjd);
        k.emit_label(&l_skj);
    }

    k.emit_label(&l_knext);
    k.emit(format!("add.u32 {k_idx}, {k_idx}, 128;"));
    k.bra(&l_k1);
    k.emit_label(&l_k1_end);

    for t in 0..T_CHUNK {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_done);

        let dot_s = k.oct_reduce_sum_f32(dots[t]);
        k.emit(format!("mul.f32 {dot_s}, {dot_s}, {up_sc};"));
        let g = k.sigmoid_f32(dot_s);
        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t};"));
        let xn_row = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xn_row}, {gt}, {s_streams}, {s_idx};"));
        let xn_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xn_idx}, {xn_row}, {h_dim}, {d_idx};"));
        let xnp = k.addr_add_u32_elem(xn, xn_idx, 2);
        let x_raw = k.reg(PtxType::U16);
        k.emit(format!("mov.u16 {x_raw}, 0;"));
        k.emit(format!("@{p_sub0_s} ld.global.nc.u16 {x_raw}, [{xnp}];"));
        let x_f = k.bf16_to_f32(x_raw);
        let contrib = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {contrib}, {g}, {x_f};"));
        k.emit(format!("@!{p_sub0_s} mov.f32 {contrib}, 0f00000000;"));
        let sum = k.subwarp4_strided_reduce_sum_f32(contrib);
        k.emit(format!("div.rn.f32 {sum}, {sum}, {sh_f};"));
        let bf = k.f32_to_bf16(sum);
        let o_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {o_idx}, {gt}, {h_dim}, {d_idx};"));
        let op = k.addr_add_u32_elem(out_x, o_idx, 2);
        k.emit(format!("@{p_l0} st.global.b16 [{op}], {bf};"));
    }

    k.emit_label(&l_done);
    k.ret();
}

/// Residual add across streams: `r[t, s, d] += (has_inj ? inj[t, s] : 1.0) * y[t, d]`.
/// Grid: `(ceil(h_dim / 256), t_count, 1)`, Block: `256`.
fn emit_gr_residual_inject(k: &mut PtxKernel) {
    let r = k.param_u64("r");
    let y = k.param_u64("y");
    let inj = k.param_u64("inj");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let s_streams = k.param_u32("s_streams");
    let has_inj = k.param_u32("has_inj");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    let l_done = k.label("done");
    k.bra_if(p_t, &l_done);

    let d = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d}, {cid}, 256, {tid};"));
    let p_d = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
    k.bra_if(p_d, &l_done);
    k.pdl_wait();

    let y_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {y_idx}, {t_idx}, {h_dim}, {d};"));
    let yp = k.addr_add_u32_elem(y, y_idx, 2);
    let y_raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {y_raw}, [{yp}];"));
    let y_f = k.bf16_to_f32(y_raw);

    let p_hi = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_hi}, {has_inj}, 0;"));
    let s_idx = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {s_idx}, 0;"));
    let l_s = k.label("s");
    let l_s_end = k.label("s_end");
    let p_s = k.reg(PtxType::Pred);
    k.emit_label(&l_s);
    k.emit(format!("setp.ge.u32 {p_s}, {s_idx}, {s_streams};"));
    k.bra_if(p_s, &l_s_end);

    let g = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {g}, 0f3f800000;"));
    let i_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {i_idx}, {t_idx}, {s_streams}, {s_idx};"));
    let ip = k.addr_add_u32_elem(inj, i_idx, 4);
    k.emit(format!("@{p_hi} ld.global.nc.f32 {g}, [{ip}];"));

    let r_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {r_idx}, {i_idx}, {h_dim}, {d};"));
    let rp = k.addr_add_u32_elem(r, r_idx, 2);
    let r_raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.u16 {r_raw}, [{rp}];"));
    let r_f = k.bf16_to_f32(r_raw);
    let nxt = k.reg(PtxType::F32);
    k.emit(format!("fma.rn.f32 {nxt}, {g}, {y_f}, {r_f};"));
    let bf = k.f32_to_bf16(nxt);
    k.emit(format!("st.global.b16 [{rp}], {bf};"));

    k.emit(format!("add.u32 {s_idx}, {s_idx}, 1;"));
    k.bra(&l_s);
    k.emit_label(&l_s_end);
    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Dequantizes staged FP8 E4M3 PLE rows `[T, H]` with scalar multiplier -> BF16 `[T, H]`.
fn emit_ple_dequant_fp8(k: &mut PtxKernel) {
    let src = k.param_u64("src");
    let dst = k.param_u64("dst");
    let n = k.param_u32("n");
    let scale = k.param_f32("scale");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {idx}, {cid}, 256, {tid};"));
    k.emit(format!("shl.b32 {idx}, {idx}, 2;"));
    let p_done = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_done}, {idx}, {n};"));
    let l_done = k.label("done");
    k.bra_if(p_done, &l_done);

    let sp = k.addr_add_u32_elem(src, idx, 1);
    let raw = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {raw}, [{sp}];"));
    let fs = k.e4m3x4_to_f32x4(raw);
    let mut scaled = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for i in 0..4 {
        scaled[i] = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {}, {}, {scale};", scaled[i], fs[i]));
    }
    let b0 = k.f32_pair_to_bf16x2(scaled[0], scaled[1]);
    let b1 = k.f32_pair_to_bf16x2(scaled[2], scaled[3]);
    let dp = k.addr_add_u32_elem(dst, idx, 2);
    k.emit(format!("st.global.v2.b32 [{dp}], {{{b0}, {b1}}};"));
    k.emit_label(&l_done);
    k.ret();
}

/// Fused PLE gating + norm_conv precomputation:
/// `k_norm_s = rmsnorm(k_proj[t,s]) * (1+norm_key_s)`
/// `q_norm_s = rmsnorm(R[t,s]) * (1+norm_query_s)`
/// `g_s = sign(dot/sqrt(H)) * sqrt(max(|dot|/sqrt(H), 1e-6))`
/// `u[t,s] = bf16(sigmoid(g_s) * V[t])`, `conv_in[t,s] = bf16(rmsnorm(u[t,s]) * (1+norm_conv_s))`.
/// Grid: `(t_count * s_streams, 1, 1)`, Block: `256`.
fn emit_ple_gate_gv_conv_norm(k: &mut PtxKernel) {
    let r = k.param_u64("r");
    let k_proj = k.param_u64("k_proj");
    let v_proj = k.param_u64("v_proj");
    let norm_k = k.param_u64("norm_k");
    let norm_q = k.param_u64("norm_q");
    let norm_c = k.param_u64("norm_c");
    let out_u = k.param_u64("out_u");
    let out_c = k.param_u64("out_c");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let s_streams = k.param_u32("s_streams");
    let eps = k.param_f32("eps");

    k.set_maxntid(256);
    // smem[0..96]: 3 reductions (k_sq, q_sq, k.q) -> 32 B each; plus u_sq -> 32 B; 128 B total.
    let smem = k.static_smem_u32(160);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let lane = k.lane_id(tid);
    let wid = k.warp_id(tid);

    let total_rows = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {total_rows}, {t_count}, {s_streams};"));
    let p_done = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_done}, {cid}, {total_rows};"));
    let l_done = k.label("done");
    k.bra_if(p_done, &l_done);

    let t_idx = k.reg(PtxType::U32);
    let s_idx = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {t_idx}, {cid}, {s_streams};"));
    k.emit(format!("rem.u32 {s_idx}, {cid}, {s_streams};"));

    let row_off = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {cid}, {h_dim};"));
    k.emit(format!("shl.b64 {row_off}, {row_off}, 1;"));
    let r_row = k.reg(PtxType::U64);
    let k_row = k.reg(PtxType::U64);
    let u_row = k.reg(PtxType::U64);
    let c_row = k.reg(PtxType::U64);
    k.emit(format!("add.u64 {r_row}, {r}, {row_off};"));
    k.emit(format!("add.u64 {k_row}, {k_proj}, {row_off};"));
    k.emit(format!("add.u64 {u_row}, {out_u}, {row_off};"));
    k.emit(format!("add.u64 {c_row}, {out_c}, {row_off};"));

    let v_off = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {v_off}, {t_idx}, {h_dim};"));
    k.emit(format!("shl.b64 {v_off}, {v_off}, 1;"));
    let v_row = k.reg(PtxType::U64);
    k.emit(format!("add.u64 {v_row}, {v_proj}, {v_off};"));

    let n_off = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {n_off}, {s_idx}, {h_dim};"));
    k.emit(format!("shl.b64 {n_off}, {n_off}, 2;"));
    let nk_row = k.reg(PtxType::U64);
    let nq_row = k.reg(PtxType::U64);
    let nc_row = k.reg(PtxType::U64);
    k.emit(format!("add.u64 {nk_row}, {norm_k}, {n_off};"));
    k.emit(format!("add.u64 {nq_row}, {norm_q}, {n_off};"));
    k.emit(format!("add.u64 {nc_row}, {norm_c}, {n_off};"));

    // Pass 1: accumulate k_sq, q_sq, and kq_raw_weighted (scale by rms later since rms factors out!).
    let k_sq = k.reg(PtxType::F32);
    let q_sq = k.reg(PtxType::F32);
    let kq_dot = k.reg(PtxType::F32);
    let v_sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {k_sq}, 0f00000000;"));
    k.emit(format!("mov.f32 {q_sq}, 0f00000000;"));
    k.emit(format!("mov.f32 {kq_dot}, 0f00000000;"));
    k.emit(format!("mov.f32 {v_sq}, 0f00000000;"));

    let d = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d}, {tid}, 1;"));
    let l_p1 = k.label("p1");
    let l_p1_end = k.label("p1_end");
    let p1 = k.reg(PtxType::Pred);
    k.emit_label(&l_p1);
    k.emit(format!("setp.ge.u32 {p1}, {d}, {h_dim};"));
    k.bra_if(p1, &l_p1_end);

    let kp = k.addr_add_u32_elem(k_row, d, 2);
    let rp = k.addr_add_u32_elem(r_row, d, 2);
    let vp = k.addr_add_u32_elem(v_row, d, 2);
    let nkp = k.addr_add_u32_elem(nk_row, d, 4);
    let nqp = k.addr_add_u32_elem(nq_row, d, 4);

    let kr = k.reg(PtxType::B32);
    let rr = k.reg(PtxType::B32);
    let vr = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {kr}, [{kp}];"));
    k.emit(format!("ld.global.nc.b32 {rr}, [{rp}];"));
    k.emit(format!("ld.global.nc.b32 {vr}, [{vp}];"));
    let (k0, k1) = k.bf16x2_to_f32_pair(kr);
    let (q0, q1) = k.bf16x2_to_f32_pair(rr);
    let (v0, v1) = k.bf16x2_to_f32_pair(vr);

    let w_k0 = k.reg(PtxType::F32);
    let w_k1 = k.reg(PtxType::F32);
    let w_q0 = k.reg(PtxType::F32);
    let w_q1 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.v2.f32 {{{w_k0}, {w_k1}}}, [{nkp}];"));
    k.emit(format!("ld.global.nc.v2.f32 {{{w_q0}, {w_q1}}}, [{nqp}];"));

    k.emit(format!("fma.rn.f32 {k_sq}, {k0}, {k0}, {k_sq};"));
    k.emit(format!("fma.rn.f32 {k_sq}, {k1}, {k1}, {k_sq};"));
    k.emit(format!("fma.rn.f32 {q_sq}, {q0}, {q0}, {q_sq};"));
    k.emit(format!("fma.rn.f32 {q_sq}, {q1}, {q1}, {q_sq};"));
    k.emit(format!("fma.rn.f32 {v_sq}, {v0}, {v0}, {v_sq};"));
    k.emit(format!("fma.rn.f32 {v_sq}, {v1}, {v1}, {v_sq};"));

    // Offset norm weights already contain +1.0 when loaded or can be stored as (1+w);
    // here norm_k/norm_q/norm_c carry exact pre-adjusted (1.0 + w) weights!
    let t0 = k.reg(PtxType::F32);
    let t1 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {t0}, {k0}, {w_k0};"));
    k.emit(format!("mul.f32 {t0}, {t0}, {w_q0};"));
    k.emit(format!("fma.rn.f32 {kq_dot}, {t0}, {q0}, {kq_dot};"));
    k.emit(format!("mul.f32 {t1}, {k1}, {w_k1};"));
    k.emit(format!("mul.f32 {t1}, {t1}, {w_q1};"));
    k.emit(format!("fma.rn.f32 {kq_dot}, {t1}, {q1}, {kq_dot};"));

    k.emit(format!("add.u32 {d}, {d}, 512;"));
    k.bra(&l_p1);
    k.emit_label(&l_p1_end);

    // Block reduce helper for 4 accumulators across 8 warps.
    let mut blk_red = |acc: PtxReg, slot_base: u32| {
        let ws = k.warp_reduce_sum_f32(acc);
        let p_l0 = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
        let wp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {smem};"));
        k.emit(format!("add.u32 {wp}, {wp}, {slot_base};"));
        k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {ws};"));
    };
    blk_red(k_sq, 0);
    blk_red(q_sq, 32);
    blk_red(kq_dot, 64);
    blk_red(v_sq, 96);
    k.bar_sync();

    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    let p_l8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_l8}, {lane}, 8;"));
    let p_active = k.reg(PtxType::Pred);
    k.emit(format!("and.pred {p_active}, {p_w0}, {p_l8};"));

    let mut lane_sum = |slot_base: u32| -> PtxReg {
        let val = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {val}, 0f00000000;"));
        let lp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {smem};"));
        k.emit(format!("add.u32 {lp}, {lp}, {slot_base};"));
        k.emit(format!("@{p_active} ld.shared.f32 {val}, [{lp}];"));
        k.warp_reduce_sum_f32(val)
    };
    let tot_k_sq = lane_sum(0);
    let tot_q_sq = lane_sum(32);
    let tot_kq = lane_sum(64);
    let tot_v_sq = lane_sum(96);

    let l_skip_hdr = k.label("skhdr");
    k.bra_if_not(p_t0, &l_skip_hdr);
    let h_f = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {h_f}, {h_dim};"));
    let rms_inv = |k: &mut PtxKernel, s: PtxReg| -> PtxReg {
        let m = k.reg(PtxType::F32);
        let v = k.reg(PtxType::F32);
        let r_i = k.reg(PtxType::F32);
        k.emit(format!("div.rn.f32 {m}, {s}, {h_f};"));
        k.emit(format!("add.f32 {v}, {m}, {eps};"));
        k.emit(format!("rsqrt.approx.ftz.f32 {r_i}, {v};"));
        r_i
    };
    let k_inv = rms_inv(k, tot_k_sq);
    let q_inv = rms_inv(k, tot_q_sq);
    let v_inv = rms_inv(k, tot_v_sq);
    let sq_h = k.reg(PtxType::F32);
    k.emit(format!("sqrt.approx.ftz.f32 {sq_h}, {h_f};"));

    let dot = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {dot}, {tot_kq}, {k_inv};"));
    k.emit(format!("mul.f32 {dot}, {dot}, {q_inv};"));
    k.emit(format!("div.rn.f32 {dot}, {dot}, {sq_h};"));

    let adot = k.reg(PtxType::F32);
    let clmp = k.reg(PtxType::F32);
    let sgn_mag = k.reg(PtxType::F32);
    let neg_mag = k.reg(PtxType::F32);
    let p_neg = k.reg(PtxType::Pred);
    let g_nz = k.reg(PtxType::F32);
    let p_dz = k.reg(PtxType::Pred);
    let g_final = k.reg(PtxType::F32);
    k.emit(format!("abs.f32 {adot}, {dot};"));
    k.emit(format!("max.f32 {clmp}, {adot}, 0f358637bd;")); // 1e-6
    k.emit(format!("sqrt.approx.ftz.f32 {sgn_mag}, {clmp};"));
    k.emit(format!("neg.f32 {neg_mag}, {sgn_mag};"));
    k.emit(format!("setp.lt.f32 {p_neg}, {dot}, 0f00000000;"));
    k.emit(format!("selp.f32 {g_nz}, {neg_mag}, {sgn_mag}, {p_neg};"));
    k.emit(format!("setp.eq.f32 {p_dz}, {dot}, 0f00000000;"));
    k.emit(format!("selp.f32 {g_final}, 0f00000000, {g_nz}, {p_dz};"));
    let gate = k.sigmoid_f32(g_final);
    k.emit(format!("st.shared.f32 [{smem}+128], {gate};"));

    // rmsnorm(gate * V) * norm_c -> rms(gate * V) = gate * rms(V) so conv_inv = v_inv / max(|gate|, 1e-12).
    // Even safer directly from u_sq: u_inv = v_inv / gate (since gate in (0, 1) > 0)!
    let c_inv = k.reg(PtxType::F32);
    let g_safe = k.reg(PtxType::F32);
    k.emit(format!("max.f32 {g_safe}, {gate}, 0f2b8cbccc;")); // 1e-12
    k.emit(format!("div.rn.f32 {c_inv}, {v_inv}, {g_safe};"));
    k.emit(format!("st.shared.f32 [{smem}+132], {c_inv};"));
    k.emit_label(&l_skip_hdr);
    k.bar_sync();

    let g_s = k.reg(PtxType::F32);
    let c_s_inv = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {g_s}, [{smem}+128];"));
    k.emit(format!("ld.shared.f32 {c_s_inv}, [{smem}+132];"));
    // Notice (gate * v) / (rms(v) / gate * ?) -> wait: rms(gate * v + eps) differs subtly if eps non-zero vs v_inv / gate;
    // Actually rms(gate*v) = sqrt(gate^2 * mean(v^2) + eps). Compute directly on exact u!
    let _ = c_s_inv;
    // Store u[t,s] and compute exact u_sq for true rms(u + eps).
    let u_sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {u_sq}, 0f00000000;"));
    k.emit(format!("shl.b32 {d}, {tid}, 1;"));
    let l_p2 = k.label("p2");
    let l_p2_end = k.label("p2_end");
    let p2 = k.reg(PtxType::Pred);
    k.emit_label(&l_p2);
    k.emit(format!("setp.ge.u32 {p2}, {d}, {h_dim};"));
    k.bra_if(p2, &l_p2_end);
    let vp2 = k.addr_add_u32_elem(v_row, d, 2);
    let up2 = k.addr_add_u32_elem(u_row, d, 2);
    let vr2 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {vr2}, [{vp2}];"));
    let (v0, v1) = k.bf16x2_to_f32_pair(vr2);
    let u0 = k.reg(PtxType::F32);
    let u1 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {u0}, {g_s}, {v0};"));
    k.emit(format!("mul.f32 {u1}, {g_s}, {v1};"));
    let ub = k.f32_pair_to_bf16x2(u0, u1);
    k.emit(format!("st.global.b32 [{up2}], {ub};"));
    let (ub0, ub1) = k.bf16x2_to_f32_pair(ub);
    k.emit(format!("fma.rn.f32 {u_sq}, {ub0}, {ub0}, {u_sq};"));
    k.emit(format!("fma.rn.f32 {u_sq}, {ub1}, {ub1}, {u_sq};"));
    k.emit(format!("add.u32 {d}, {d}, 512;"));
    k.bra(&l_p2);
    k.emit_label(&l_p2_end);

    let u_ws = k.warp_reduce_sum_f32(u_sq);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let wp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {u_ws};"));
    k.bar_sync();

    let uval = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {uval}, 0f00000000;"));
    let lp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {smem};"));
    k.emit(format!("@{p_active} ld.shared.f32 {uval}, [{lp}];"));
    let tot_u_sq = k.warp_reduce_sum_f32(uval);
    let u_mean = k.reg(PtxType::F32);
    let u_var = k.reg(PtxType::F32);
    let u_inv = k.reg(PtxType::F32);
    let h_f2 = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {h_f2}, {h_dim};"));
    k.emit(format!("div.rn.f32 {u_mean}, {tot_u_sq}, {h_f2};"));
    k.emit(format!("add.f32 {u_var}, {u_mean}, {eps};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {u_inv}, {u_var};"));
    k.emit(format!("@{p_t0} st.shared.f32 [{smem}+136], {u_inv};"));
    k.bar_sync();
    let u_inv_b = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {u_inv_b}, [{smem}+136];"));

    k.emit(format!("shl.b32 {d}, {tid}, 1;"));
    let l_p3 = k.label("p3");
    let l_p3_end = k.label("p3_end");
    let p3 = k.reg(PtxType::Pred);
    k.emit_label(&l_p3);
    k.emit(format!("setp.ge.u32 {p3}, {d}, {h_dim};"));
    k.bra_if(p3, &l_p3_end);
    let up3 = k.addr_add_u32_elem(u_row, d, 2);
    let ncp3 = k.addr_add_u32_elem(nc_row, d, 4);
    let cp3 = k.addr_add_u32_elem(c_row, d, 2);
    let ur3 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {ur3}, [{up3}];"));
    let (u0, u1) = k.bf16x2_to_f32_pair(ur3);
    let wc0 = k.reg(PtxType::F32);
    let wc1 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.v2.f32 {{{wc0}, {wc1}}}, [{ncp3}];"));
    let c0 = k.reg(PtxType::F32);
    let c1 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {c0}, {u0}, {u_inv_b};"));
    k.emit(format!("mul.f32 {c0}, {c0}, {wc0};"));
    k.emit(format!("mul.f32 {c1}, {u1}, {u_inv_b};"));
    k.emit(format!("mul.f32 {c1}, {c1}, {wc1};"));
    let cb = k.f32_pair_to_bf16x2(c0, c1);
    k.emit(format!("st.global.b32 [{cp3}], {cb};"));
    k.emit(format!("add.u32 {d}, {d}, 512;"));
    k.bra(&l_p3);
    k.emit_label(&l_p3_end);

    k.emit_label(&l_done);
    k.ret();
}

/// Applies causal depthwise conv (kernel=4, dilation=3) sequentially for `t in 0..t_count`:
/// `R[t, d] += u[t, d] + silu(sum_{k=0..3} w[d, k] * state_or_c(t - 3*(3-k)))`
/// Saves updated 9-frame conv ring into `out_conv_state [9, sh_dim]` (optional commit or speculative snap).
/// Grid: `(ceil(sh_dim / 256), 1, 1)`, Block: `256`.
fn emit_ple_dilated_conv_inject(k: &mut PtxKernel) {
    const HIST: usize = 9;
    let r = k.param_u64("r");
    let u = k.param_u64("u");
    let c = k.param_u64("c");
    let conv_w = k.param_u64("conv_w");
    let conv_state = k.param_u64("conv_state");
    let out_conv_state = k.param_u64("out_conv_state");
    let t_count = k.param_u32("t_count");
    let sh_dim = k.param_u32("sh_dim");
    let write_state = k.param_u32("write_state");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let d = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d}, {cid}, 256, {tid};"));
    let p_d = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {sh_dim};"));
    let l_done = k.label("done");
    k.bra_if(p_d, &l_done);

    // Load depthwise conv weights [d, 0..4] in f32.
    let w_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_off}, {d}, 2;"));
    let wp = k.addr_add_u32_elem(conv_w, w_off, 4);
    let w0 = k.reg(PtxType::F32);
    let w1 = k.reg(PtxType::F32);
    let w2 = k.reg(PtxType::F32);
    let w3 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.v4.f32 {{{w0}, {w1}, {w2}, {w3}}}, [{wp}];"));

    // Load 9 history frames (`[0] = oldest (t-9) .. [8] = newest (t-1)`) in bf16 -> f32.
    let mut h = [PtxReg { id: 0, ty: PtxType::F32 }; HIST];
    for f in 0..HIST {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx}, {f}, {sh_dim}, {d};"));
        let hp = k.addr_add_u32_elem(conv_state, idx, 2);
        let hr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {hr}, [{hp}];"));
        h[f] = k.bf16_to_f32(hr);
    }

    let t = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t}, 0;"));
    let l_t = k.label("t");
    let l_t_end = k.label("t_end");
    let p_t = k.reg(PtxType::Pred);
    k.emit_label(&l_t);
    k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_count};"));
    k.bra_if(p_t, &l_t_end);

    let td = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {td}, {t}, {sh_dim}, {d};"));
    let cp = k.addr_add_u32_elem(c, td, 2);
    let up = k.addr_add_u32_elem(u, td, 2);
    let rp = k.addr_add_u32_elem(r, td, 2);

    let c_raw = k.reg(PtxType::U16);
    let u_raw = k.reg(PtxType::U16);
    let r_raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {c_raw}, [{cp}];"));
    k.emit(format!("ld.global.nc.u16 {u_raw}, [{up}];"));
    k.emit(format!("ld.global.u16 {r_raw}, [{rp}];"));
    let c_cur = k.bf16_to_f32(c_raw);
    let u_cur = k.bf16_to_f32(u_raw);
    let r_cur = k.bf16_to_f32(r_raw);

    // Dilation 3, kernel 4: taps are (t-9) = h[0], (t-6) = h[3], (t-3) = h[6], (t) = c_cur.
    let conv = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {conv}, {w0}, {};", h[0]));
    k.emit(format!("fma.rn.f32 {conv}, {w1}, {}, {conv};", h[3]));
    k.emit(format!("fma.rn.f32 {conv}, {w2}, {}, {conv};", h[6]));
    k.emit(format!("fma.rn.f32 {conv}, {w3}, {c_cur}, {conv};"));
    let sconv = k.silu_f32(conv);
    let add1 = k.reg(PtxType::F32);
    let r_next = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {add1}, {u_cur}, {sconv};"));
    k.emit(format!("add.f32 {r_next}, {r_cur}, {add1};"));
    let bf = k.f32_to_bf16(r_next);
    k.emit(format!("st.global.b16 [{rp}], {bf};"));

    // Shift sliding window: h[0..8] <- h[1..9], h[8] <- c_cur.
    for f in 0..(HIST - 1) {
        k.emit(format!("mov.f32 {}, {};", h[f], h[f + 1]));
    }
    k.emit(format!("mov.f32 {}, {c_cur};", h[HIST - 1]));

    k.emit(format!("add.u32 {t}, {t}, 1;"));
    k.bra(&l_t);
    k.emit_label(&l_t_end);

    let p_ws = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_ws}, {write_state}, 0;"));
    k.bra_if(p_ws, &l_done);
    for f in 0..HIST {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx}, {f}, {sh_dim}, {d};"));
        let op = k.addr_add_u32_elem(out_conv_state, idx, 2);
        let bf = k.f32_to_bf16(h[f]);
        k.emit(format!("st.global.b16 [{op}], {bf};"));
    }

    k.emit_label(&l_done);
    k.ret();
}

/// Commits `*accept_len_ptr` frames from `trace_c [t_cap, sh_dim]` into the 9-frame `conv_state [9, sh_dim]` ring.
/// Executed inside FluxGraph-PDL on verify/commit without host roundtrip.
/// Grid: `(ceil(sh_dim / 256), 1, 1)`, Block: `256`.
fn emit_ple_conv_commit(k: &mut PtxKernel) {
    const HIST: usize = 9;
    let conv_state = k.param_u64("conv_state");
    let trace_c = k.param_u64("trace_c");
    let accept_len_ptr = k.param_u64("accept_len_ptr");
    let sh_dim = k.param_u32("sh_dim");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let d = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d}, {cid}, 256, {tid};"));
    let p_d = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {sh_dim};"));
    let l_done = k.label("done");
    k.bra_if(p_d, &l_done);

    let accept_len = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {accept_len}, [{accept_len_ptr}];"));
    let p_zero = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_zero}, {accept_len}, 0;"));
    k.bra_if(p_zero, &l_done);

    let mut ch = [PtxReg { id: 0, ty: PtxType::U16 }; HIST];
    for f in 0..HIST {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx}, {f}, {sh_dim}, {d};"));
        let cp = k.addr_add_u32_elem(conv_state, idx, 2);
        ch[f] = k.reg(PtxType::U16);
        k.emit(format!("ld.global.u16 {}, [{cp}];", ch[f]));
    }

    let tc = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {tc}, 0;"));
    let l_tc = k.label("tc");
    let l_tc_end = k.label("tc_end");
    let p_tc = k.reg(PtxType::Pred);
    k.emit_label(&l_tc);
    k.emit(format!("setp.ge.u32 {p_tc}, {tc}, {accept_len};"));
    k.bra_if(p_tc, &l_tc_end);

    let td = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {td}, {tc}, {sh_dim}, {d};"));
    let tp = k.addr_add_u32_elem(trace_c, td, 2);
    let nxt = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {nxt}, [{tp}];"));
    for f in 0..(HIST - 1) {
        k.emit(format!("mov.u16 {}, {};", ch[f], ch[f + 1]));
    }
    k.emit(format!("mov.u16 {}, {nxt};", ch[HIST - 1]));

    k.emit(format!("add.u32 {tc}, {tc}, 1;"));
    k.bra(&l_tc);
    k.emit_label(&l_tc_end);

    for f in 0..HIST {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx}, {f}, {sh_dim}, {d};"));
        let cp = k.addr_add_u32_elem(conv_state, idx, 2);
        k.emit(format!("st.global.u16 [{cp}], {};", ch[f]));
    }

    k.emit_label(&l_done);
    k.ret();
}

fn emit_gr_collapse_streams(k: &mut PtxKernel) {
    let r = k.param_u64("r");
    let out_x = k.param_u64("out_x");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let s_streams = k.param_u32("s_streams");
    let scale = k.param_f32("scale");

    let tid = k.tid_x();
    let bx = k.ctaid_x();
    let ntid = k.ntid_x();
    let t = k.ctaid_y();
    let d = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d}, {bx}, {ntid}, {tid};"));

    let p_d_oob = k.reg(PtxType::Pred);
    let p_t_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_d_oob}, {d}, {h_dim};"));
    k.emit(format!("setp.ge.u32 {p_t_oob}, {t}, {t_count};"));
    let l_done = k.label("done");
    k.bra_if(p_d_oob, &l_done);
    k.bra_if(p_t_oob, &l_done);

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    let s = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {s}, 0;"));

    let p_no_streams = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_no_streams}, {s_streams}, 0;"));
    let l_store = k.label("store");
    k.bra_if(p_no_streams, &l_store);

    let l_loop = k.label("sum_streams");
    k.emit_label(&l_loop);
    let ts = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ts}, {t}, {s_streams}, {s};"));
    let r_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {r_idx}, {ts}, {h_dim}, {d};"));
    let r_ptr = k.addr_add_u32_elem(r, r_idx, 2);
    let raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.u16 {raw}, [{r_ptr}];"));
    let val = k.bf16_to_f32(raw);
    k.emit(format!("add.f32 {acc}, {acc}, {val};"));
    k.emit(format!("add.u32 {s}, {s}, 1;"));
    let p_more = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_more}, {s}, {s_streams};"));
    k.bra_if(p_more, &l_loop);

    k.emit_label(&l_store);
    k.emit(format!("mul.f32 {acc}, {acc}, {scale};"));
    let out_bf16 = k.f32_to_bf16(acc);
    let out_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {out_idx}, {t}, {h_dim}, {d};"));
    let out_ptr = k.addr_add_u32_elem(out_x, out_idx, 2);
    k.emit(format!("st.global.b16 [{out_ptr}], {out_bf16};"));

    k.emit_label(&l_done);
    k.ret();
}
