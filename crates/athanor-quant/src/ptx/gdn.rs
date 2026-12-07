use super::builder::{PtxKernel, PtxModule, PtxReg, PtxTarget, PtxType};

pub fn build_gdn_module(target: PtxTarget) -> String {
    let mut m = PtxModule::new(target);

    m.add_kernel("gdn_conv4_silu", emit_gdn_conv4_silu);
    m.add_kernel("gdn_gating", emit_gdn_gating);
    m.add_kernel("gdn_recurrent_chronostate16", |k| emit_gdn_recurrent(k, true, false));
    m.add_kernel("gdn_recurrent_fp32", |k| emit_gdn_recurrent(k, false, false));
    m.add_kernel("gdn_recurrent_chronostate16_fused", |k| emit_gdn_recurrent(k, true, true));
    m.add_kernel("gdn_recurrent_fp32_fused", |k| emit_gdn_recurrent(k, false, true));
    m.add_kernel("gdn_commit_all_layers", emit_gdn_commit_all_layers);
    m.add_kernel("gdn_out_norm_sigmoid", emit_gdn_out_norm_sigmoid);

    m.finish()
}

/// Depthwise causal conv (kernel 4, dilation 1) + SiLU over GDN QKV `[T, d_tot]`.
/// `conv_state` holds `[3, d_tot]` BF16 frames `[t-3, t-2, t-1]`.
/// Grid: `(ceil(d_tot / 256), 1, 1)`, Block: `256`.
fn emit_gdn_conv4_silu(k: &mut PtxKernel) {
    let qkv = k.param_u64("qkv");
    let conv_w = k.param_u64("conv_w");
    let conv_state = k.param_u64("conv_state");
    let out_qkv = k.param_u64("out_qkv");
    let trace_conv = k.param_u64("trace_conv");
    let t_count = k.param_u32("t_count");
    let d_tot = k.param_u32("d_tot");
    let write_in_place = k.param_u32("write_in_place");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let d = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d}, {cid}, 256, {tid};"));
    let p_d = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {d_tot};"));
    let l_done = k.label("done");
    k.bra_if(p_d, &l_done);
    k.pdl_wait();

    let w_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_off}, {d}, 2;"));
    let wp = k.addr_add_u32_elem(conv_w, w_off, 4);
    let w0 = k.reg(PtxType::F32);
    let w1 = k.reg(PtxType::F32);
    let w2 = k.reg(PtxType::F32);
    let w3 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.v4.f32 {{{w0}, {w1}, {w2}, {w3}}}, [{wp}];"));

    let mut h = [PtxReg { id: 0, ty: PtxType::F32 }; 3];
    for f in 0..3u32 {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx}, {f}, {d_tot}, {d};"));
        let hp = k.addr_add_u32_elem(conv_state, idx, 2);
        let hr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {hr}, [{hp}];"));
        h[f as usize] = k.bf16_to_f32(hr);
    }

    let p_wip = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_wip}, {write_in_place}, 0;"));
    let p_trace = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_trace}, {trace_conv}, 0;"));

    let t = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t}, 0;"));
    let l_t = k.label("t");
    let l_t_end = k.label("t_end");
    let p_t = k.reg(PtxType::Pred);
    k.emit_label(&l_t);
    k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_count};"));
    k.bra_if(p_t, &l_t_end);

    let td = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {td}, {t}, {d_tot}, {d};"));
    let xp = k.addr_add_u32_elem(qkv, td, 2);
    let op = k.addr_add_u32_elem(out_qkv, td, 2);
    let xr = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xr}, [{xp}];"));
    let xf = k.bf16_to_f32(xr);

    let tp = k.addr_add_u32_elem(trace_conv, td, 2);
    k.emit(format!("@{p_trace} st.global.u16 [{tp}], {xr};"));

    let conv = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {conv}, {w0}, {};", h[0]));
    k.emit(format!("fma.rn.f32 {conv}, {w1}, {}, {conv};", h[1]));
    k.emit(format!("fma.rn.f32 {conv}, {w2}, {}, {conv};", h[2]));
    k.emit(format!("fma.rn.f32 {conv}, {w3}, {xf}, {conv};"));
    let out_v = k.silu_f32(conv);
    let bf = k.f32_to_bf16(out_v);
    k.emit(format!("st.global.b16 [{op}], {bf};"));

    k.emit(format!("mov.f32 {}, {};", h[0], h[1]));
    k.emit(format!("mov.f32 {}, {};", h[1], h[2]));
    k.emit(format!("mov.f32 {}, {xf};", h[2]));
    k.emit(format!("add.u32 {t}, {t}, 1;"));
    k.bra(&l_t);
    k.emit_label(&l_t_end);

    k.bra_if_not(p_wip, &l_done);
    for f in 0..3u32 {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx}, {f}, {d_tot}, {d};"));
        let hp = k.addr_add_u32_elem(conv_state, idx, 2);
        let bf = k.f32_to_bf16(h[f as usize]);
        k.emit(format!("st.global.b16 [{hp}], {bf};"));
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Computes `g = -exp(A_log) * softplus(a + dt_bias)` and `beta = sigmoid(b)`.
/// Grid: `(ceil(t_count * v_heads / 256), 1, 1)`, Block: `256`.
fn emit_gdn_gating(k: &mut PtxKernel) {
    let a = k.param_u64("a");
    let b = k.param_u64("b");
    let dt_bias = k.param_u64("dt_bias");
    let a_log = k.param_u64("a_log");
    let out_g = k.param_u64("out_g");
    let out_beta = k.param_u64("out_beta");
    let t_count = k.param_u32("t_count");
    let v_heads = k.param_u32("v_heads");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {idx}, {cid}, 256, {tid};"));
    let n = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {n}, {t_count}, {v_heads};"));
    let p_done = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_done}, {idx}, {n};"));
    let l_done = k.label("done");
    k.bra_if(p_done, &l_done);
    k.pdl_wait();

    let h = k.reg(PtxType::U32);
    k.emit(format!("rem.u32 {h}, {idx}, {v_heads};"));
    let ap = k.addr_add_u32_elem(a, idx, 2);
    let bp = k.addr_add_u32_elem(b, idx, 2);
    let dtp = k.addr_add_u32_elem(dt_bias, h, 4);
    let alp = k.addr_add_u32_elem(a_log, h, 4);

    let ar = k.reg(PtxType::U16);
    let br = k.reg(PtxType::U16);
    let dtf = k.reg(PtxType::F32);
    let alf = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.u16 {ar}, [{ap}];"));
    k.emit(format!("ld.global.nc.u16 {br}, [{bp}];"));
    k.emit(format!("ld.global.nc.f32 {dtf}, [{dtp}];"));
    k.emit(format!("ld.global.nc.f32 {alf}, [{alp}];"));

    let af = k.bf16_to_f32(ar);
    let bf = k.bf16_to_f32(br);
    let sum_a = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {sum_a}, {af}, {dtf};"));
    let sp = k.softplus_f32(sum_a);
    let ea = k.exp_f32(alf);
    let prod = k.reg(PtxType::F32);
    let g_val = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {prod}, {ea}, {sp};"));
    k.emit(format!("neg.f32 {g_val}, {prod};"));
    let beta_val = k.sigmoid_f32(bf);

    let ogp = k.addr_add_u32_elem(out_g, idx, 4);
    let obp = k.addr_add_u32_elem(out_beta, idx, 4);
    k.emit(format!("st.global.f32 [{ogp}], {g_val};"));
    k.emit(format!("st.global.f32 [{obp}], {beta_val};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// ChronoState-L2 DeltaNet recurrence with Scaled FP16 L2-resident state and ChronoFork SMEM snapshots:
/// - `state` `[v_heads, 128, 128]` in `[dk][dv=tid]` order (`f16` or `f32`).
/// ChronoState-L2 recurrence (`q[kh, 0..128], k[kh, 0..128], v[vh, 0..128]`), updating `state` in-place
/// (only when `write_in_place != 0`) or recording per-step traces for ChronoGraph-Verify exact rollback.
/// Split-GDN-16 tiles `dv in 0..128` across `ctaid.y in 0..16` (`8` columns/tile x `4` `dk` quarters = 32 lanes)
/// holding only `32` state registers per thread and reducing `kv_mem`/`y` in 2 butterfly shuffles!
/// Grid: `(v_heads, 16, 1)`, Block: `32`.
fn emit_gdn_recurrent(k: &mut PtxKernel, state_is_fp16: bool, fused_gating: bool) {
    let qkv = k.param_u64("qkv");
    let (g, beta, g_a, g_b, dt_bias, a_log) = if fused_gating {
        (
            None,
            None,
            Some(k.param_u64("g_a")),
            Some(k.param_u64("g_b")),
            Some(k.param_u64("dt_bias")),
            Some(k.param_u64("a_log")),
        )
    } else {
        (
            Some(k.param_u64("g")),
            Some(k.param_u64("beta")),
            None,
            None,
            None,
            None,
        )
    };
    let state = k.param_u64("state");
    let state_scale = k.param_u64("state_scale");
    let out_y = k.param_u64("out_y");
    let trace_decay = k.param_u64("trace_decay");
    let trace_k = k.param_u64("trace_k");
    let trace_delta = k.param_u64("trace_delta");
    let t_count = k.param_u32("t_count");
    let qk_heads = k.param_u32("qk_heads");
    let v_heads = k.param_u32("v_heads");
    let write_in_place = k.param_u32("write_in_place");
    let fork_pos = k.param_u32("fork_pos");
    let restore_at = k.param_u32("restore_at");

    k.set_maxntid(32);
    let smem = k.static_smem_u32(1024); // q_smem[0..512) + k_smem[512..1024)
    let snap_smem = k.dyn_smem_u32(); // Optional ChronoFork snapshot [32 * 32 * 2] = 2048 B
    let q_smem = smem;
    let k_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {k_smem}, {smem}, 512;"));

    let lane = k.tid_x();
    let vh = k.ctaid_x();
    let tile = k.ctaid_y();
    let col_in_tile = k.reg(PtxType::U32);
    let q_id = k.reg(PtxType::U32);
    let dv = k.reg(PtxType::U32);
    let dk_base = k.reg(PtxType::U32);
    k.emit(format!("and.b32 {col_in_tile}, {lane}, 7;"));
    k.emit(format!("shr.u32 {q_id}, {lane}, 3;"));
    k.emit(format!("mad.lo.u32 {dv}, {tile}, 8, {col_in_tile};"));
    k.emit(format!("shl.b32 {dk_base}, {q_id}, 5;"));

    let p_vh = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_vh}, {vh}, {v_heads};"));
    let l_done = k.label("done");
    k.bra_if(p_vh, &l_done);

    let v_per_k = k.reg(PtxType::U32);
    let kh = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {v_per_k}, {v_heads}, {qk_heads};"));
    k.emit(format!("div.u32 {kh}, {vh}, {v_per_k};"));

    let qk_dim = k.reg(PtxType::U32);
    let v_dim_tot = k.reg(PtxType::U32);
    let d_tot = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {qk_dim}, {qk_heads}, 128;"));
    k.emit(format!("mul.lo.u32 {v_dim_tot}, {v_heads}, 128;"));
    k.emit(format!("shl.b32 {d_tot}, {qk_dim}, 1;"));
    k.emit(format!("add.u32 {d_tot}, {d_tot}, {v_dim_tot};"));

    // Column segment st_col = state + ((vh * 16384) + dk_base * 128 + dv) * elem_sz (32B sector per quarter).
    let elem_sz = if state_is_fp16 { 2u32 } else { 4u32 };
    let head_off = k.reg(PtxType::U64);
    let dk_dv_u32 = k.reg(PtxType::U32);
    let dk_dv_u64 = k.reg(PtxType::U64);
    let st_col = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {head_off}, {vh}, 16384;"));
    k.emit(format!("mad.lo.u32 {dk_dv_u32}, {dk_base}, 128, {dv};"));
    k.emit(format!("cvt.u64.u32 {dk_dv_u64}, {dk_dv_u32};"));
    k.emit(format!("add.u64 {head_off}, {head_off}, {dk_dv_u64};"));
    if state_is_fp16 {
        k.emit(format!("shl.b64 {head_off}, {head_off}, 1;"));
    } else {
        k.emit(format!("shl.b64 {head_off}, {head_off}, 2;"));
    }
    k.emit(format!("add.u64 {st_col}, {state}, {head_off};"));

    let g_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {g_base}, {q_id}, 1;"));
    let sc_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sc_idx}, {vh}, 1024, {dv};"));
    k.emit(format!("mad.lo.u32 {sc_idx}, {g_base}, 128, {sc_idx};"));
    let sc_base = k.addr_add_u32_elem(state_scale, sc_idx, 4);
    let col_scale = k.reg(PtxType::F32);
    let p_has_scale = k.reg(PtxType::Pred);
    if state_is_fp16 {
        k.emit(format!("setp.ne.u64 {p_has_scale}, {state_scale}, 0;"));
    }

    let mut s_reg = [PtxReg { id: 0, ty: PtxType::F32 }; 32];
    let tmp_h16 = k.reg(PtxType::B16);
    let tmp_s32 = k.reg(PtxType::S32);
    let tmp_f0 = k.reg(PtxType::F32);
    let tk0 = k.reg(PtxType::F32);
    let tk1 = k.reg(PtxType::F32);
    let tk2 = k.reg(PtxType::F32);
    let tk3 = k.reg(PtxType::F32);
    let tq0 = k.reg(PtxType::F32);
    let tq1 = k.reg(PtxType::F32);
    let tq2 = k.reg(PtxType::F32);
    let tq3 = k.reg(PtxType::F32);
    let row_stride = 128 * elem_sz;
    k.pdl_wait();
    if state_is_fp16 {
        for lg in 0..2u32 {
            let sc_off = lg * 512;
            k.emit(format!("mov.f32 {col_scale}, 0f3f800000;"));
            k.emit(format!("@{p_has_scale} ld.global.f32 {col_scale}, [{sc_base}+{sc_off}];"));
            for j in 0..16u32 {
                let dk_local = lg * 16 + j;
                s_reg[dk_local as usize] = k.reg(PtxType::F32);
                let byte_off = dk_local * row_stride;
                k.emit(format!("ld.global.s16 {tmp_s32}, [{st_col}+{byte_off}];"));
                k.emit(format!("cvt.rn.f32.s32 {tmp_f0}, {tmp_s32};"));
                k.emit(format!("mul.f32 {}, {tmp_f0}, {col_scale};", s_reg[dk_local as usize]));
            }
        }
    } else {
        for dk_local in 0..32u32 {
            s_reg[dk_local as usize] = k.reg(PtxType::F32);
            let byte_off = dk_local * row_stride;
            k.emit(format!("ld.global.f32 {}, [{st_col}+{byte_off}];", s_reg[dk_local as usize]));
        }
    }

    let snap_col = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {snap_col}, {lane}, 2, {snap_smem};"));

    let s_k_ptr = k.reg(PtxType::U32);
    let s_q_ptr = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {s_k_ptr}, {dk_base}, 4, {k_smem};"));
    k.emit(format!("mad.lo.u32 {s_q_ptr}, {dk_base}, 4, {q_smem};"));

    let p_lane0 = k.reg(PtxType::Pred);
    let p_q0 = k.reg(PtxType::Pred);
    let p_tile0 = k.reg(PtxType::Pred);
    let p_trace = k.reg(PtxType::Pred);
    let p_wip = k.reg(PtxType::Pred);
    let p_wr_trk = k.reg(PtxType::Pred);
    let p_wr_trd = k.reg(PtxType::Pred);
    let p_wr_trdel = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_lane0}, {lane}, 0;"));
    k.emit(format!("setp.eq.u32 {p_q0}, {q_id}, 0;"));
    k.emit(format!("setp.eq.u32 {p_tile0}, {tile}, 0;"));
    k.emit(format!("setp.ne.u64 {p_trace}, {trace_decay}, 0;"));
    k.emit(format!("setp.ne.u32 {p_wip}, {write_in_place}, 0;"));
    k.emit(format!("and.pred {p_wr_trk}, {p_trace}, {p_tile0};"));
    k.emit(format!("and.pred {p_wr_trd}, {p_wr_trk}, {p_lane0};"));
    k.emit(format!("and.pred {p_wr_trdel}, {p_trace}, {p_q0};"));

    let tmp_abs = k.reg(PtxType::F32);
    let snap_scale = k.reg(PtxType::F32);
    let snap_inv = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {snap_scale}, 0f3f800000;"));

    let (fused_dtf, fused_ea) = if fused_gating {
        let dtp = k.addr_add_u32_elem(dt_bias.unwrap(), vh, 4);
        let alp = k.addr_add_u32_elem(a_log.unwrap(), vh, 4);
        let dtf = k.reg(PtxType::F32);
        let alf = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {dtf}, [{dtp}];"));
        k.emit(format!("ld.global.nc.f32 {alf}, [{alp}];"));
        let ea = k.exp_f32(alf);
        (Some(dtf), Some(ea))
    } else {
        (None, None)
    };

    let d_qk = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d_qk}, {lane}, 2;")); // 4 consecutive q/k dims per lane

    let t = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t}, 0;"));
    let l_t = k.label("t");
    let l_t_end = k.label("t_end");
    let p_t = k.reg(PtxType::Pred);
    k.emit_label(&l_t);
    k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_count};"));
    k.bra_if(p_t, &l_t_end);

    // Optional ChronoFork SMEM snapshot at t == fork_pos (32 threads * 2B = 64B row stride, 32 rows/lane = 2048 B).
    let p_snap = k.reg(PtxType::Pred);
    let l_after_snap = k.label("asnap");
    k.emit(format!("setp.eq.u32 {p_snap}, {t}, {fork_pos};"));
    k.bra_if_not(p_snap, &l_after_snap);
    k.emit(format!("mov.f32 {snap_scale}, 0f00000000;"));
    for dk_local in 0..32u32 {
        k.emit(format!("abs.f32 {tmp_abs}, {};", s_reg[dk_local as usize]));
        k.emit(format!("max.f32 {snap_scale}, {snap_scale}, {tmp_abs};"));
    }
    k.emit(format!("div.rn.f32 {snap_scale}, {snap_scale}, 0f47000000;"));
    k.emit(format!("max.f32 {snap_scale}, {snap_scale}, 0f358637bd;"));
    k.emit(format!("div.rn.f32 {snap_inv}, 0f3f800000, {snap_scale};"));
    for dk_local in 0..32u32 {
        let s_off = dk_local * 64;
        k.emit(format!("mul.f32 {tmp_f0}, {}, {snap_inv};", s_reg[dk_local as usize]));
        k.emit(format!("cvt.rn.f16.f32 {tmp_h16}, {tmp_f0};"));
        k.emit(format!("st.shared.b16 [{snap_col}+{s_off}], {tmp_h16};"));
    }
    k.emit_label(&l_after_snap);

    let p_rest = k.reg(PtxType::Pred);
    let l_after_rest = k.label("arest");
    k.emit(format!("setp.eq.u32 {p_rest}, {t}, {restore_at};"));
    k.bra_if_not(p_rest, &l_after_rest);
    for dk_local in 0..32u32 {
        let s_off = dk_local * 64;
        k.emit(format!("ld.shared.b16 {tmp_h16}, [{snap_col}+{s_off}];"));
        k.emit(format!("cvt.f32.f16 {tmp_f0}, {tmp_h16};"));
        k.emit(format!("mul.f32 {}, {tmp_f0}, {snap_scale};", s_reg[dk_local as usize]));
    }
    k.emit_label(&l_after_rest);

    let row_base = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {row_base}, {t}, {d_tot};"));
    let q_off = k.reg(PtxType::U32);
    let k_off = k.reg(PtxType::U32);
    let v_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {q_off}, {kh}, 128, {d_qk};"));
    k.emit(format!("add.u32 {q_off}, {row_base}, {q_off};"));
    k.emit(format!("add.u32 {k_off}, {q_off}, {qk_dim};"));
    k.emit(format!("mad.lo.u32 {v_off}, {vh}, 128, {dv};"));
    k.emit(format!("add.u32 {v_off}, {v_off}, {qk_dim};"));
    k.emit(format!("add.u32 {v_off}, {v_off}, {qk_dim};"));
    k.emit(format!("add.u32 {v_off}, {v_off}, {row_base};"));

    let qp = k.addr_add_u32_elem(qkv, q_off, 2);
    let kp = k.addr_add_u32_elem(qkv, k_off, 2);
    let vp = k.addr_add_u32_elem(qkv, v_off, 2);
    let qr0 = k.reg(PtxType::B32);
    let qr1 = k.reg(PtxType::B32);
    let kr0 = k.reg(PtxType::B32);
    let kr1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{qr0}, {qr1}}}, [{qp}];"));
    k.emit(format!("ld.global.nc.v2.b32 {{{kr0}, {kr1}}}, [{kp}];"));
    let v_r = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {v_r}, [{vp}];"));
    let (qf0, qf1) = k.bf16x2_to_f32_pair(qr0);
    let (qf2, qf3) = k.bf16x2_to_f32_pair(qr1);
    let (kf0, kf1) = k.bf16x2_to_f32_pair(kr0);
    let (kf2, kf3) = k.bf16x2_to_f32_pair(kr1);
    let v_f = k.bf16_to_f32(v_r);

    let q2 = k.reg(PtxType::F32);
    let k2 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {q2}, {qf0}, {qf0};"));
    k.emit(format!("fma.rn.f32 {q2}, {qf1}, {qf1}, {q2};"));
    k.emit(format!("fma.rn.f32 {q2}, {qf2}, {qf2}, {q2};"));
    k.emit(format!("fma.rn.f32 {q2}, {qf3}, {qf3}, {q2};"));
    k.emit(format!("mul.f32 {k2}, {kf0}, {kf0};"));
    k.emit(format!("fma.rn.f32 {k2}, {kf1}, {kf1}, {k2};"));
    k.emit(format!("fma.rn.f32 {k2}, {kf2}, {kf2}, {k2};"));
    k.emit(format!("fma.rn.f32 {k2}, {kf3}, {kf3}, {k2};"));

    let sq_q = k.warp_reduce_sum_f32(q2);
    let sq_k = k.warp_reduce_sum_f32(k2);
    let inv_q = k.reg(PtxType::F32);
    let inv_k = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {sq_q}, {sq_q}, 0f358637bd;"));
    k.emit(format!("add.f32 {sq_k}, {sq_k}, 0f358637bd;"));
    k.emit(format!("rsqrt.approx.ftz.f32 {inv_q}, {sq_q};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {inv_k}, {sq_k};"));
    k.emit(format!("mul.f32 {inv_q}, {inv_q}, 0f3db504f3;")); // * 1/sqrt(128)

    let qn0 = k.reg(PtxType::F32);
    let qn1 = k.reg(PtxType::F32);
    let qn2 = k.reg(PtxType::F32);
    let qn3 = k.reg(PtxType::F32);
    let kn0 = k.reg(PtxType::F32);
    let kn1 = k.reg(PtxType::F32);
    let kn2 = k.reg(PtxType::F32);
    let kn3 = k.reg(PtxType::F32);
    for (dst, src, sc) in [
        (qn0, qf0, inv_q),
        (qn1, qf1, inv_q),
        (qn2, qf2, inv_q),
        (qn3, qf3, inv_q),
        (kn0, kf0, inv_k),
        (kn1, kf1, inv_k),
        (kn2, kf2, inv_k),
        (kn3, kf3, inv_k),
    ] {
        k.emit(format!("mul.f32 {dst}, {src}, {sc};"));
    }

    let q_sp = k.reg(PtxType::U32);
    let k_sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {q_sp}, {d_qk}, 4, {q_smem};"));
    k.emit(format!("mad.lo.u32 {k_sp}, {d_qk}, 4, {k_smem};"));
    k.emit(format!("st.shared.v4.f32 [{q_sp}], {{{qn0}, {qn1}, {qn2}, {qn3}}};"));
    k.emit(format!("st.shared.v4.f32 [{k_sp}], {{{kn0}, {kn1}, {kn2}, {kn3}}};"));
    k.emit("bar.warp.sync 0xffffffff;");

    let gb_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {gb_idx}, {t}, {v_heads}, {vh};"));
    let g_v = k.reg(PtxType::F32);
    let beta_v = k.reg(PtxType::F32);
    if fused_gating {
        let ap = k.addr_add_u32_elem(g_a.unwrap(), gb_idx, 2);
        let bp = k.addr_add_u32_elem(g_b.unwrap(), gb_idx, 2);
        let ar = k.reg(PtxType::U16);
        let br = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {ar}, [{ap}];"));
        k.emit(format!("ld.global.nc.u16 {br}, [{bp}];"));
        let af = k.bf16_to_f32(ar);
        let bf = k.bf16_to_f32(br);
        let sum_a = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {sum_a}, {af}, {};", fused_dtf.unwrap()));
        let sp = k.softplus_f32(sum_a);
        let prod = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {prod}, {}, {sp};", fused_ea.unwrap()));
        k.emit(format!("neg.f32 {g_v}, {prod};"));
        let sig = k.sigmoid_f32(bf);
        k.emit(format!("mov.f32 {beta_v}, {sig};"));
    } else {
        let gp = k.addr_add_u32_elem(g.unwrap(), gb_idx, 4);
        let bp = k.addr_add_u32_elem(beta.unwrap(), gb_idx, 4);
        k.emit(format!("ld.global.nc.f32 {g_v}, [{gp}];"));
        k.emit(format!("ld.global.nc.f32 {beta_v}, [{bp}];"));
    }
    let decay = k.exp_f32(g_v);

    let kv_part = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {kv_part}, 0f00000000;"));
    for g_idx in 0..8u32 {
        let s_off = g_idx * 16;
        k.emit(format!("ld.shared.v4.f32 {{{tk0}, {tk1}, {tk2}, {tk3}}}, [{s_k_ptr}+{s_off}];"));
        for (j, tkr) in [tk0, tk1, tk2, tk3].into_iter().enumerate() {
            let sr = s_reg[(g_idx as usize) * 4 + j];
            k.emit(format!("mul.f32 {sr}, {sr}, {decay};"));
            k.emit(format!("fma.rn.f32 {kv_part}, {sr}, {tkr}, {kv_part};"));
        }
    }
    let sh_a = k.reg(PtxType::B32);
    let sh_b = k.reg(PtxType::B32);
    let sh_f = k.reg(PtxType::F32);
    for off in [16u32, 8u32] {
        k.emit(format!("mov.b32 {sh_a}, {kv_part};"));
        k.emit(format!("shfl.sync.bfly.b32 {sh_b}, {sh_a}, {off}, 31, -1;"));
        k.emit(format!("mov.b32 {sh_f}, {sh_b};"));
        k.emit(format!("add.f32 {kv_part}, {kv_part}, {sh_f};"));
    }

    let diff = k.reg(PtxType::F32);
    let delta = k.reg(PtxType::F32);
    k.emit(format!("sub.f32 {diff}, {v_f}, {kv_part};"));
    k.emit(format!("mul.f32 {delta}, {diff}, {beta_v};"));

    let t_head_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {t_head_idx}, {t}, {v_heads}, {vh};"));
    let tr_d_p = k.addr_add_u32_elem(trace_decay, t_head_idx, 4);
    k.emit(format!("@{p_wr_trd} st.global.f32 [{tr_d_p}], {decay};"));

    let tr_k_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {tr_k_off}, {t_head_idx}, 128, {d_qk};"));
    let tr_k_p = k.addr_add_u32_elem(trace_k, tr_k_off, 4);
    k.emit(format!("@{p_wr_trk} st.global.v4.f32 [{tr_k_p}], {{{kn0}, {kn1}, {kn2}, {kn3}}};"));

    let tr_del_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {tr_del_off}, {t_head_idx}, 128, {dv};"));
    let tr_del_p = k.addr_add_u32_elem(trace_delta, tr_del_off, 4);
    k.emit(format!("@{p_wr_trdel} st.global.f32 [{tr_del_p}], {delta};"));

    let y_part = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {y_part}, 0f00000000;"));
    for g_idx in 0..8u32 {
        let s_off = g_idx * 16;
        k.emit(format!("ld.shared.v4.f32 {{{tk0}, {tk1}, {tk2}, {tk3}}}, [{s_k_ptr}+{s_off}];"));
        k.emit(format!("ld.shared.v4.f32 {{{tq0}, {tq1}, {tq2}, {tq3}}}, [{s_q_ptr}+{s_off}];"));
        for (j, (tkr, tqr)) in [(tk0, tq0), (tk1, tq1), (tk2, tq2), (tk3, tq3)].into_iter().enumerate() {
            let sr = s_reg[(g_idx as usize) * 4 + j];
            k.emit(format!("fma.rn.f32 {sr}, {tkr}, {delta}, {sr};"));
            k.emit(format!("fma.rn.f32 {y_part}, {sr}, {tqr}, {y_part};"));
        }
    }
    for off in [16u32, 8u32] {
        k.emit(format!("mov.b32 {sh_a}, {y_part};"));
        k.emit(format!("shfl.sync.bfly.b32 {sh_b}, {sh_a}, {off}, 31, -1;"));
        k.emit(format!("mov.b32 {sh_f}, {sh_b};"));
        k.emit(format!("add.f32 {y_part}, {y_part}, {sh_f};"));
    }

    let yo_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {yo_idx}, {t_head_idx}, 128, {dv};"));
    let yop = k.addr_add_u32_elem(out_y, yo_idx, 2);
    let y_bf = k.f32_to_bf16(y_part);
    k.emit(format!("@{p_q0} st.global.b16 [{yop}], {y_bf};"));

    k.emit(format!("add.u32 {t}, {t}, 1;"));
    k.bra(&l_t);
    k.emit_label(&l_t_end);

    k.bra_if_not(p_wip, &l_done);
    if state_is_fp16 {
        let new_scale = k.reg(PtxType::F32);
        let inv_scale = k.reg(PtxType::F32);
        for lg in 0..2u32 {
            let sc_off = lg * 512;
            k.emit(format!("mov.f32 {new_scale}, 0f00000000;"));
            for j in 0..16u32 {
                let dk_local = lg * 16 + j;
                k.emit(format!("abs.f32 {tmp_abs}, {};", s_reg[dk_local as usize]));
                k.emit(format!("max.f32 {new_scale}, {new_scale}, {tmp_abs};"));
            }
            k.emit(format!("div.rn.f32 {new_scale}, {new_scale}, 0f46fffe00;"));
            k.emit(format!("max.f32 {new_scale}, {new_scale}, 0f2b8cbccc;"));
            k.emit(format!("@{p_has_scale} st.global.f32 [{sc_base}+{sc_off}], {new_scale};"));
            k.emit(format!("div.rn.f32 {inv_scale}, 0f3f800000, {new_scale};"));
            k.emit(format!("selp.f32 {inv_scale}, {inv_scale}, 0f3f800000, {p_has_scale};"));
            for j in 0..16u32 {
                let dk_local = lg * 16 + j;
                let byte_off = dk_local * row_stride;
                k.emit(format!("mul.f32 {tmp_f0}, {}, {inv_scale};", s_reg[dk_local as usize]));
                k.emit(format!("cvt.rni.s32.f32 {tmp_s32}, {tmp_f0};"));
                k.emit(format!("min.s32 {tmp_s32}, {tmp_s32}, 32767;"));
                k.emit(format!("max.s32 {tmp_s32}, {tmp_s32}, -32767;"));
                k.emit(format!("st.global.s16 [{st_col}+{byte_off}], {tmp_s32};"));
            }
        }
    } else {
        for dk_local in 0..32u32 {
            let byte_off = dk_local * row_stride;
            k.emit(format!("st.global.f32 [{st_col}+{byte_off}], {};", s_reg[dk_local as usize]));
        }
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Commits `accept_len` (read from GPU `scb_accept_ptr`!) steps across ALL `num_layers` GDN layers
/// in a single kernel launch (`num_layers * v_heads` blocks) updating ChronoState-L2 in-place
/// (supporting scaled FP16 & FP32) and advancing each layer's GDN conv ring state.
/// `layer_table` contains `num_layers` entries of 7 u64 pointers:
/// `[state_ptr, state_scale_ptr, trace_decay_ptr, trace_k_ptr, trace_delta_ptr, conv_state_ptr, trace_conv_ptr]`.
fn emit_gdn_commit_all_layers(k: &mut PtxKernel) {
    let layer_table = k.param_u64("layer_table");
    let scb_accept_ptr = k.param_u64("scb_accept_ptr");
    let num_layers = k.param_u32("num_layers");
    let v_heads = k.param_u32("v_heads");
    let d_tot = k.param_u32("d_tot");
    let state_is_fp16 = k.param_u32("state_is_fp16");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(512); // k_norm f32[128]
    let tid = k.tid_x();
    let cid = k.ctaid_x();

    let total_blocks = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {total_blocks}, {num_layers}, {v_heads};"));
    let p_done = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_done}, {cid}, {total_blocks};"));
    let l_done = k.label("done");
    k.bra_if(p_done, &l_done);
    k.pdl_wait();

    let accept_len = k.reg(PtxType::U32);
    k.emit(format!("ld.global.u32 {accept_len}, [{scb_accept_ptr}];"));
    let p_z = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_z}, {accept_len}, 0;"));
    k.bra_if(p_z, &l_done);

    let layer = k.reg(PtxType::U32);
    let vh = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {layer}, {cid}, {v_heads};"));
    k.emit(format!("rem.u32 {vh}, {cid}, {v_heads};"));

    let tbl_idx = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {tbl_idx}, {layer}, 7;"));
    let load_tbl = |k: &mut PtxKernel, slot: u32| -> PtxReg {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {idx}, {tbl_idx}, {slot};"));
        let ptr = k.addr_add_u32_elem(layer_table, idx, 8);
        let r = k.reg(PtxType::U64);
        k.emit(format!("ld.global.nc.u64 {r}, [{ptr}];"));
        r
    };
    let state = load_tbl(k, 0);
    let state_scale = load_tbl(k, 1);
    let tr_decay = load_tbl(k, 2);
    let tr_k = load_tbl(k, 3);
    let tr_delta = load_tbl(k, 4);
    let conv_state = load_tbl(k, 5);
    let trace_conv = load_tbl(k, 6);

    // 1) Head `vh == 0` commits `conv_state` for this layer.
    let p_vh0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_vh0}, {vh}, 0;"));
    let l_after_conv = k.label("ac");
    k.bra_if_not(p_vh0, &l_after_conv);

    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_c = k.label("conv");
    let l_c_end = k.label("conv_end");
    let p_c = k.reg(PtxType::Pred);
    k.emit_label(&l_c);
    k.emit(format!("setp.ge.u32 {p_c}, {d}, {d_tot};"));
    k.bra_if(p_c, &l_c_end);

    let mut ch = [PtxReg { id: 0, ty: PtxType::U16 }; 3];
    for f in 0..3u32 {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx}, {f}, {d_tot}, {d};"));
        let cp = k.addr_add_u32_elem(conv_state, idx, 2);
        ch[f as usize] = k.reg(PtxType::U16);
        k.emit(format!("ld.global.u16 {}, [{cp}];", ch[f as usize]));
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
    k.emit(format!("mad.lo.u32 {td}, {tc}, {d_tot}, {d};"));
    let tp = k.addr_add_u32_elem(trace_conv, td, 2);
    let nxt = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {nxt}, [{tp}];"));
    k.emit(format!("mov.u16 {}, {};", ch[0], ch[1]));
    k.emit(format!("mov.u16 {}, {};", ch[1], ch[2]));
    k.emit(format!("mov.u16 {}, {nxt};", ch[2]));
    k.emit(format!("add.u32 {tc}, {tc}, 1;"));
    k.bra(&l_tc);
    k.emit_label(&l_tc_end);

    for f in 0..3u32 {
        let idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx}, {f}, {d_tot}, {d};"));
        let cp = k.addr_add_u32_elem(conv_state, idx, 2);
        k.emit(format!("st.global.u16 [{cp}], {};", ch[f as usize]));
    }

    k.emit(format!("add.u32 {d}, {d}, 128;"));
    k.bra(&l_c);
    k.emit_label(&l_c_end);
    k.emit_label(&l_after_conv);

    // 2) Load state column st_col16 / st_col32 once using constant offsets.
    let p_fp16 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_fp16}, {state_is_fp16}, 0;"));
    let p_has_scale = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_has_scale}, {state_scale}, 0;"));
    let p_use_scale = k.reg(PtxType::Pred);
    k.emit(format!("and.pred {p_use_scale}, {p_fp16}, {p_has_scale};"));

    let elem_off = k.reg(PtxType::U64);
    let tid64 = k.reg(PtxType::U64);
    let st_col16 = k.reg(PtxType::U64);
    let st_col32 = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {elem_off}, {vh}, 16384;"));
    k.emit(format!("cvt.u64.u32 {tid64}, {tid};"));
    k.emit(format!("add.u64 {elem_off}, {elem_off}, {tid64};"));
    let off_b16 = k.reg(PtxType::U64);
    let off_b32 = k.reg(PtxType::U64);
    k.emit(format!("shl.b64 {off_b16}, {elem_off}, 1;"));
    k.emit(format!("shl.b64 {off_b32}, {elem_off}, 2;"));
    k.emit(format!("add.u64 {st_col16}, {state}, {off_b16};"));
    k.emit(format!("add.u64 {st_col32}, {state}, {off_b32};"));

    let sc_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sc_idx}, {vh}, 1024, {tid};"));
    let sc_base = k.addr_add_u32_elem(state_scale, sc_idx, 4);
    let col_scale = k.reg(PtxType::F32);

    let mut s_reg = [PtxReg { id: 0, ty: PtxType::F32 }; 128];
    let tmp_s32 = k.reg(PtxType::S32);
    let tmp_f16 = k.reg(PtxType::F32);
    let tmp_f32 = k.reg(PtxType::F32);
    let tmp_k = k.reg(PtxType::F32);
    let tmp_abs = k.reg(PtxType::F32);
    for g in 0..8u32 {
        let sc_off = g * 512;
        k.emit(format!("mov.f32 {col_scale}, 0f3f800000;"));
        k.emit(format!("@{p_use_scale} ld.global.f32 {col_scale}, [{sc_base}+{sc_off}];"));
        for j in 0..16u32 {
            let dk = g * 16 + j;
            let b16 = dk * 256;
            let b32 = dk * 512;
            s_reg[dk as usize] = k.reg(PtxType::F32);
            k.emit(format!("@{p_fp16} ld.global.s16 {tmp_s32}, [{st_col16}+{b16}];"));
            k.emit(format!("@{p_fp16} cvt.rn.f32.s32 {tmp_f16}, {tmp_s32};"));
            k.emit(format!("@{p_fp16} mul.f32 {tmp_f16}, {tmp_f16}, {col_scale};"));
            k.emit(format!("@!{p_fp16} ld.global.f32 {tmp_f32}, [{st_col32}+{b32}];"));
            k.emit(format!("selp.f32 {}, {tmp_f16}, {tmp_f32}, {p_fp16};", s_reg[dk as usize]));
        }
    }

    let t = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t}, 0;"));
    let l_tr = k.label("tr");
    let l_tr_end = k.label("tr_end");
    let p_tr = k.reg(PtxType::Pred);
    k.emit_label(&l_tr);
    k.emit(format!("setp.ge.u32 {p_tr}, {t}, {accept_len};"));
    k.bra_if(p_tr, &l_tr_end);

    let th = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {th}, {t}, {v_heads}, {vh};"));
    let tdp = k.addr_add_u32_elem(tr_decay, th, 4);
    let decay = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {decay}, [{tdp}];"));

    let thd = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {thd}, {th}, 128, {tid};"));
    let tkp = k.addr_add_u32_elem(tr_k, thd, 4);
    let tdp2 = k.addr_add_u32_elem(tr_delta, thd, 4);
    let kf32 = k.reg(PtxType::F32);
    let delta = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {kf32}, [{tkp}];"));
    k.emit(format!("ld.global.nc.f32 {delta}, [{tdp2}];"));

    let k_s = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {k_s}, {tid}, 4, {smem};"));
    k.emit(format!("st.shared.f32 [{k_s}], {kf32};"));
    k.bar_sync();

    for dk in 0..128u32 {
        let s_off = dk * 4;
        k.emit(format!("ld.shared.f32 {tmp_k}, [{smem}+{s_off}];"));
        k.emit(format!("mul.f32 {}, {}, {decay};", s_reg[dk as usize], s_reg[dk as usize]));
        k.emit(format!("fma.rn.f32 {}, {tmp_k}, {delta}, {};", s_reg[dk as usize], s_reg[dk as usize]));
    }
    k.bar_sync();
    k.emit(format!("add.u32 {t}, {t}, 1;"));
    k.bra(&l_tr);
    k.emit_label(&l_tr_end);

    let new_scale = k.reg(PtxType::F32);
    let inv_scale = k.reg(PtxType::F32);
    for g in 0..8u32 {
        let sc_off = g * 512;
        k.emit(format!("mov.f32 {new_scale}, 0f00000000;"));
        for j in 0..16u32 {
            let dk = g * 16 + j;
            k.emit(format!("@{p_use_scale} abs.f32 {tmp_abs}, {};", s_reg[dk as usize]));
            k.emit(format!("@{p_use_scale} max.f32 {new_scale}, {new_scale}, {tmp_abs};"));
        }
        k.emit(format!("div.rn.f32 {new_scale}, {new_scale}, 0f46fffe00;"));
        k.emit(format!("max.f32 {new_scale}, {new_scale}, 0f2b8cbccc;"));
        k.emit(format!("@{p_use_scale} st.global.f32 [{sc_base}+{sc_off}], {new_scale};"));
        k.emit(format!("div.rn.f32 {inv_scale}, 0f3f800000, {new_scale};"));
        k.emit(format!("selp.f32 {inv_scale}, {inv_scale}, 0f3f800000, {p_use_scale};"));
        for j in 0..16u32 {
            let dk = g * 16 + j;
            let b16 = dk * 256;
            let b32 = dk * 512;
            k.emit(format!("@{p_fp16} mul.f32 {tmp_f16}, {}, {inv_scale};", s_reg[dk as usize]));
            k.emit(format!("@{p_fp16} cvt.rni.s32.f32 {tmp_s32}, {tmp_f16};"));
            k.emit(format!("@{p_fp16} min.s32 {tmp_s32}, {tmp_s32}, 32767;"));
            k.emit(format!("@{p_fp16} max.s32 {tmp_s32}, {tmp_s32}, -32767;"));
            k.emit(format!("@{p_fp16} st.global.s16 [{st_col16}+{b16}], {tmp_s32};"));
            k.emit(format!("@!{p_fp16} st.global.f32 [{st_col32}+{b32}], {};", s_reg[dk as usize]));
        }
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// GDN output norm with PLAIN weight (NO +1.0f) and sigmoid(z) gate:
/// `out = bf16((x / rms(x) * norm_w) * sigmoid(z))`.
/// Grid: `(t_count * v_heads, 1, 1)`, Block: `128`.
fn emit_gdn_out_norm_sigmoid(k: &mut PtxKernel) {
    let x = k.param_u64("x");
    let z = k.param_u64("z");
    let norm_w = k.param_u64("norm_w");
    let out = k.param_u64("out");
    let t_count = k.param_u32("t_count");
    let v_heads = k.param_u32("v_heads");
    let eps = k.param_f32("eps");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(32);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let lane = k.lane_id(tid);
    let wid = k.warp_id(tid);

    let total_rows = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {total_rows}, {t_count}, {v_heads};"));
    let p_done = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_done}, {cid}, {total_rows};"));
    let l_done = k.label("done");
    k.bra_if(p_done, &l_done);
    k.pdl_wait();

    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {idx}, {cid}, 128, {tid};"));
    let xp = k.addr_add_u32_elem(x, idx, 2);
    let zp = k.addr_add_u32_elem(z, idx, 2);
    let wp = k.addr_add_u32_elem(norm_w, tid, 4);
    let op = k.addr_add_u32_elem(out, idx, 2);

    let xr = k.reg(PtxType::U16);
    let zr = k.reg(PtxType::U16);
    let wf = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.u16 {xr}, [{xp}];"));
    k.emit(format!("ld.global.nc.u16 {zr}, [{zp}];"));
    k.emit(format!("ld.global.nc.f32 {wf}, [{wp}];"));
    let xf = k.bf16_to_f32(xr);
    let zf = k.bf16_to_f32(zr);

    let x2 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {x2}, {xf}, {xf};"));
    let ws = k.warp_reduce_sum_f32(x2);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {wid}, 4, {smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{sp}], {ws};"));
    k.bar_sync();

    let p_w0 = k.reg(PtxType::Pred);
    let p_l4 = k.reg(PtxType::Pred);
    let p_act = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.emit(format!("setp.lt.u32 {p_l4}, {lane}, 4;"));
    k.emit(format!("and.pred {p_act}, {p_w0}, {p_l4};"));
    let bval = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {bval}, 0f00000000;"));
    let lp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {smem};"));
    k.emit(format!("@{p_act} ld.shared.f32 {bval}, [{lp}];"));
    let tot = k.warp_reduce_sum_f32(bval);
    let mean = k.reg(PtxType::F32);
    let var = k.reg(PtxType::F32);
    let inv = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {mean}, {tot}, 0f43000000;"));
    k.emit(format!("add.f32 {var}, {mean}, {eps};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {inv}, {var};"));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    k.emit(format!("@{p_t0} st.shared.f32 [{smem}+16], {inv};"));
    k.bar_sync();
    let inv_b = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {inv_b}, [{smem}+16];"));

    let normed = k.reg(PtxType::F32);
    let wnorm = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {normed}, {xf}, {inv_b};"));
    k.emit(format!("mul.f32 {wnorm}, {normed}, {wf};"));
    let sig = k.sigmoid_f32(zf);
    let res = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {res}, {wnorm}, {sig};"));
    let bf = k.f32_to_bf16(res);
    k.emit(format!("st.global.b16 [{op}], {bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}
