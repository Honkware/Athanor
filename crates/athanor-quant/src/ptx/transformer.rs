use super::builder::{PtxKernel, PtxModule, PtxReg, PtxTarget, PtxType};

pub fn build_transformer_module(target: PtxTarget) -> String {
    let mut m = PtxModule::new(target);

    m.add_kernel("embed_gather_scaled_bf16", emit_embed_gather_scaled_bf16);
    m.add_kernel("rmsnorm_bf16", emit_rmsnorm_bf16);
    m.add_kernel("residual_add_rmsnorm_bf16", emit_residual_add_rmsnorm_bf16);
    m.add_kernel(
        "post_norm_residual_pre_norm_bf16",
        emit_post_norm_residual_pre_norm_bf16,
    );
    m.add_kernel(
        "qk_norm_rope_paged_kv_append",
        emit_qk_norm_rope_paged_kv_append,
    );
    m.add_kernel(
        "paged_gqa_flash_decode_direct",
        emit_paged_gqa_flash_decode_direct,
    );
    m.add_kernel(
        "paged_gqa_flash_decode_splitk",
        emit_paged_gqa_flash_decode_splitk,
    );
    m.add_kernel(
        "paged_gqa_flash_decode_merge",
        emit_paged_gqa_flash_decode_merge,
    );
    m.add_kernel("paged_gqa_prefill_causal", emit_paged_gqa_prefill_causal);
    m.add_kernel("logit_softcap_f32", emit_logit_softcap_f32);

    m.finish()
}

fn emit_block256_sum_reduce(k: &mut PtxKernel, smem: PtxReg, tid: PtxReg, val: PtxReg) -> PtxReg {
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let p_l0 = k.reg(PtxType::Pred);
    let p_w0 = k.reg(PtxType::Pred);
    let p_l8 = k.reg(PtxType::Pred);
    let p_act8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.emit(format!("setp.lt.u32 {p_l8}, {lane}, 8;"));
    k.emit(format!("and.pred {p_act8}, {p_w0}, {p_l8};"));

    let w_sum = k.warp_reduce_sum_f32(val);
    let wp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {w_sum};"));
    k.bar_sync();

    let s_in = k.reg(PtxType::F32);
    let lp = k.reg(PtxType::U32);
    k.emit(format!("mov.f32 {s_in}, 0f00000000;"));
    k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {smem};"));
    k.emit(format!("@{p_act8} ld.shared.f32 {s_in}, [{lp}];"));
    let tot = k.warp_reduce_sum_f32(s_in);
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    k.emit(format!("@{p_t0} st.shared.f32 [{smem}], {tot};"));
    k.bar_sync();

    let out = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {out}, [{smem}];"));
    out
}

fn emit_block256_rms_inv(
    k: &mut PtxKernel,
    smem: PtxReg,
    tid: PtxReg,
    sq_sum: PtxReg,
    h_dim: PtxReg,
    eps: PtxReg,
) -> PtxReg {
    let tot = emit_block256_sum_reduce(k, smem, tid, sq_sum);
    let hf = k.reg(PtxType::F32);
    let mean = k.reg(PtxType::F32);
    let mean_eps = k.reg(PtxType::F32);
    let inv = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {hf}, {h_dim};"));
    k.emit(format!("div.rn.f32 {mean}, {tot}, {hf};"));
    k.emit(format!("add.f32 {mean_eps}, {mean}, {eps};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {inv}, {mean_eps};"));
    inv
}

/// Gathers `embed_w[tokens[t]] * scale` into BF16 `out[t, 0..h_dim]`.
/// Grid: `(ceil(h_dim / 256), t_count, 1)`, Block: `256`.
fn emit_embed_gather_scaled_bf16(k: &mut PtxKernel) {
    let tokens = k.param_u64("tokens");
    let embed_w = k.param_u64("embed_w");
    let out = k.param_u64("out");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let scale = k.param_f32("scale");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid_x = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let d = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d}, {cid_x}, 256, {tid};"));

    let l_done = k.label("emb_done");
    let p_t = k.reg(PtxType::Pred);
    let p_d = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
    k.bra_if(p_d, &l_done);
    k.pdl_wait();

    let tp = k.addr_add_u32_elem(tokens, t_idx, 4);
    let tok = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {tok}, [{tp}];"));

    let row_off = k.reg(PtxType::U64);
    let d64 = k.reg(PtxType::U64);
    let el = k.reg(PtxType::U64);
    let boff = k.reg(PtxType::U64);
    let wp = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {tok}, {h_dim};"));
    k.emit(format!("cvt.u64.u32 {d64}, {d};"));
    k.emit(format!("add.u64 {el}, {row_off}, {d64};"));
    k.emit(format!("shl.b64 {boff}, {el}, 1;"));
    k.emit(format!("add.u64 {wp}, {embed_w}, {boff};"));

    let w_raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {w_raw}, [{wp}];"));
    let wf = k.bf16_to_f32(w_raw);
    let scaled = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {scaled}, {wf}, {scale};"));
    let out_bf = k.f32_to_bf16(scaled);

    let o_row = k.reg(PtxType::U64);
    let o_el = k.reg(PtxType::U64);
    let o_b = k.reg(PtxType::U64);
    let op = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {o_row}, {t_idx}, {h_dim};"));
    k.emit(format!("add.u64 {o_el}, {o_row}, {d64};"));
    k.emit(format!("shl.b64 {o_b}, {o_el}, 1;"));
    k.emit(format!("add.u64 {op}, {out}, {o_b};"));
    k.emit(format!("st.global.b16 [{op}], {out_bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Computes `out[t, d] = x[t, d] * rsqrt(mean(x[t]^2) + eps) * ((weight ? weight[d] + add_one : 1.0))`.
/// Grid: `(t_count, 1, 1)`, Block: `256`.
fn emit_rmsnorm_bf16(k: &mut PtxKernel) {
    let x = k.param_u64("x");
    let weight = k.param_u64("weight");
    let out = k.param_u64("out");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let eps = k.param_f32("eps");
    let add_one = k.param_f32("add_one");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(32);
    let tid = k.tid_x();
    let t_idx = k.ctaid_x();

    let l_done = k.label("rms_done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

    let row_off = k.reg(PtxType::U64);
    let x_row = k.reg(PtxType::U64);
    let o_row = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {t_idx}, {h_dim};"));
    k.emit(format!("shl.b64 {row_off}, {row_off}, 1;"));
    k.emit(format!("add.u64 {x_row}, {x}, {row_off};"));
    k.emit(format!("add.u64 {o_row}, {out}, {row_off};"));

    let sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_p1 = k.label("rms_p1");
    let l_p1e = k.label("rms_p1e");
    let p1 = k.reg(PtxType::Pred);
    k.emit_label(&l_p1);
    k.emit(format!("setp.ge.u32 {p1}, {d}, {h_dim};"));
    k.bra_if(p1, &l_p1e);
    let xp = k.addr_add_u32_elem(x_row, d, 2);
    let xr = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xr}, [{xp}];"));
    let xf = k.bf16_to_f32(xr);
    k.emit(format!("fma.rn.f32 {sq}, {xf}, {xf}, {sq};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_p1);
    k.emit_label(&l_p1e);

    let inv = emit_block256_rms_inv(k, smem, tid, sq, h_dim, eps);
    let p_has_w = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_has_w}, {weight}, 0;"));

    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_p2 = k.label("rms_p2");
    let l_p2e = k.label("rms_p2e");
    let p2 = k.reg(PtxType::Pred);
    k.emit_label(&l_p2);
    k.emit(format!("setp.ge.u32 {p2}, {d}, {h_dim};"));
    k.bra_if(p2, &l_p2e);

    let xp2 = k.addr_add_u32_elem(x_row, d, 2);
    let op2 = k.addr_add_u32_elem(o_row, d, 2);
    let xr2 = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xr2}, [{xp2}];"));
    let xf2 = k.bf16_to_f32(xr2);

    let w_val = k.reg(PtxType::F32);
    let w_plus = k.reg(PtxType::F32);
    let scale_w = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {w_val}, 0f00000000;"));
    let wp = k.addr_add_u32_elem(weight, d, 4);
    k.emit(format!("@{p_has_w} ld.global.nc.f32 {w_val}, [{wp}];"));
    k.emit(format!("add.f32 {w_plus}, {w_val}, {add_one};"));
    k.emit(format!("selp.f32 {scale_w}, {w_plus}, 0f3f800000, {p_has_w};"));

    let y = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {y}, {xf2}, {inv};"));
    k.emit(format!("mul.f32 {y}, {y}, {scale_w};"));
    let ybf = k.f32_to_bf16(y);
    k.emit(format!("st.global.b16 [{op2}], {ybf};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_p2);
    k.emit_label(&l_p2e);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Fuses `residual = (residual + delta) * layer_scalar` and optional `norm_out = rmsnorm(residual, weight)`.
/// When `norm_out == 0`, only updates `residual` in-place.
/// Grid: `(t_count, 1, 1)`, Block: `256`.
fn emit_residual_add_rmsnorm_bf16(k: &mut PtxKernel) {
    let residual = k.param_u64("residual");
    let delta = k.param_u64("delta");
    let weight = k.param_u64("weight");
    let norm_out = k.param_u64("norm_out");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let eps = k.param_f32("eps");
    let add_one = k.param_f32("add_one");
    let layer_scalar = k.param_f32("layer_scalar");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(32);
    let tid = k.tid_x();
    let t_idx = k.ctaid_x();

    let l_done = k.label("rar_done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

    let row_off = k.reg(PtxType::U64);
    let r_row = k.reg(PtxType::U64);
    let d_row = k.reg(PtxType::U64);
    let n_row = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {t_idx}, {h_dim};"));
    k.emit(format!("shl.b64 {row_off}, {row_off}, 1;"));
    k.emit(format!("add.u64 {r_row}, {residual}, {row_off};"));
    k.emit(format!("add.u64 {d_row}, {delta}, {row_off};"));
    k.emit(format!("add.u64 {n_row}, {norm_out}, {row_off};"));

    let p_do_norm = k.reg(PtxType::Pred);
    let p_has_w = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_do_norm}, {norm_out}, 0;"));
    k.emit(format!("setp.ne.u64 {p_has_w}, {weight}, 0;"));

    let sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_p1 = k.label("rar_p1");
    let l_p1e = k.label("rar_p1e");
    let p1 = k.reg(PtxType::Pred);
    k.emit_label(&l_p1);
    k.emit(format!("setp.ge.u32 {p1}, {d}, {h_dim};"));
    k.bra_if(p1, &l_p1e);

    let rp = k.addr_add_u32_elem(r_row, d, 2);
    let dp = k.addr_add_u32_elem(d_row, d, 2);
    let r_raw = k.reg(PtxType::U16);
    let d_raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.u16 {r_raw}, [{rp}];"));
    k.emit(format!("ld.global.nc.u16 {d_raw}, [{dp}];"));
    let rf = k.bf16_to_f32(r_raw);
    let df = k.bf16_to_f32(d_raw);
    let sum = k.reg(PtxType::F32);
    let r_new = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {sum}, {rf}, {df};"));
    k.emit(format!("mul.f32 {r_new}, {sum}, {layer_scalar};"));
    let r_bf = k.f32_to_bf16(r_new);
    k.emit(format!("st.global.b16 [{rp}], {r_bf};"));
    k.emit(format!("fma.rn.f32 {sq}, {r_new}, {r_new}, {sq};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_p1);
    k.emit_label(&l_p1e);

    k.bra_if_not(p_do_norm, &l_done);

    let inv = emit_block256_rms_inv(k, smem, tid, sq, h_dim, eps);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_p2 = k.label("rar_p2");
    let l_p2e = k.label("rar_p2e");
    let p2 = k.reg(PtxType::Pred);
    k.emit_label(&l_p2);
    k.emit(format!("setp.ge.u32 {p2}, {d}, {h_dim};"));
    k.bra_if(p2, &l_p2e);

    let rp2 = k.addr_add_u32_elem(r_row, d, 2);
    let np2 = k.addr_add_u32_elem(n_row, d, 2);
    let r_raw2 = k.reg(PtxType::U16);
    k.emit(format!("ld.global.u16 {r_raw2}, [{rp2}];"));
    let rf2 = k.bf16_to_f32(r_raw2);

    let w_val = k.reg(PtxType::F32);
    let w_plus = k.reg(PtxType::F32);
    let scale_w = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {w_val}, 0f00000000;"));
    let wp = k.addr_add_u32_elem(weight, d, 4);
    k.emit(format!("@{p_has_w} ld.global.nc.f32 {w_val}, [{wp}];"));
    k.emit(format!("add.f32 {w_plus}, {w_val}, {add_one};"));
    k.emit(format!("selp.f32 {scale_w}, {w_plus}, 0f3f800000, {p_has_w};"));

    let y = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {y}, {rf2}, {inv};"));
    k.emit(format!("mul.f32 {y}, {y}, {scale_w};"));
    let ybf = k.f32_to_bf16(y);
    k.emit(format!("st.global.b16 [{np2}], {ybf};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_p2);
    k.emit_label(&l_p2e);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Fuses 4-norm post-branch RMSNorm + residual addition + optional layer_scalar + next pre-norm:
/// `d_norm = rmsnorm(delta, post_w); residual = (residual + d_norm) * layer_scalar;`
/// and when `next_norm_out != 0`, `next_norm_out = rmsnorm(residual, next_w)`.
/// Grid: `(t_count, 1, 1)`, Block: `256`.
fn emit_post_norm_residual_pre_norm_bf16(k: &mut PtxKernel) {
    let residual = k.param_u64("residual");
    let delta = k.param_u64("delta");
    let post_w = k.param_u64("post_w");
    let next_w = k.param_u64("next_w");
    let next_norm_out = k.param_u64("next_norm_out");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let eps = k.param_f32("eps");
    let add_one = k.param_f32("add_one");
    let layer_scalar = k.param_f32("layer_scalar");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(32);
    let tid = k.tid_x();
    let t_idx = k.ctaid_x();

    let l_done = k.label("pnpn_done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

    let row_off = k.reg(PtxType::U64);
    let r_row = k.reg(PtxType::U64);
    let d_row = k.reg(PtxType::U64);
    let n_row = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {t_idx}, {h_dim};"));
    k.emit(format!("shl.b64 {row_off}, {row_off}, 1;"));
    k.emit(format!("add.u64 {r_row}, {residual}, {row_off};"));
    k.emit(format!("add.u64 {d_row}, {delta}, {row_off};"));
    k.emit(format!("add.u64 {n_row}, {next_norm_out}, {row_off};"));

    let p_has_pw = k.reg(PtxType::Pred);
    let p_do_next = k.reg(PtxType::Pred);
    let p_has_nw = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_has_pw}, {post_w}, 0;"));
    k.emit(format!("setp.ne.u64 {p_do_next}, {next_norm_out}, 0;"));
    k.emit(format!("setp.ne.u64 {p_has_nw}, {next_w}, 0;"));

    // Pass 1: sum delta^2 -> post_inv.
    let sq_d = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq_d}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_p1 = k.label("pnpn_p1");
    let l_p1e = k.label("pnpn_p1e");
    let p1 = k.reg(PtxType::Pred);
    k.emit_label(&l_p1);
    k.emit(format!("setp.ge.u32 {p1}, {d}, {h_dim};"));
    k.bra_if(p1, &l_p1e);
    let dp1 = k.addr_add_u32_elem(d_row, d, 2);
    let dr1 = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {dr1}, [{dp1}];"));
    let df1 = k.bf16_to_f32(dr1);
    k.emit(format!("fma.rn.f32 {sq_d}, {df1}, {df1}, {sq_d};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_p1);
    k.emit_label(&l_p1e);

    let post_inv = emit_block256_rms_inv(k, smem, tid, sq_d, h_dim, eps);

    // Pass 2: residual = (residual + d_norm) * layer_scalar, accumulating residual^2.
    let sq_r = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq_r}, 0f00000000;"));
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_p2 = k.label("pnpn_p2");
    let l_p2e = k.label("pnpn_p2e");
    let p2 = k.reg(PtxType::Pred);
    k.emit_label(&l_p2);
    k.emit(format!("setp.ge.u32 {p2}, {d}, {h_dim};"));
    k.bra_if(p2, &l_p2e);

    let rp2 = k.addr_add_u32_elem(r_row, d, 2);
    let dp2 = k.addr_add_u32_elem(d_row, d, 2);
    let rr2 = k.reg(PtxType::U16);
    let dr2 = k.reg(PtxType::U16);
    k.emit(format!("ld.global.u16 {rr2}, [{rp2}];"));
    k.emit(format!("ld.global.nc.u16 {dr2}, [{dp2}];"));
    let rf2 = k.bf16_to_f32(rr2);
    let df2 = k.bf16_to_f32(dr2);

    let pw = k.reg(PtxType::F32);
    let pw_plus = k.reg(PtxType::F32);
    let pw_sc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {pw}, 0f00000000;"));
    let pwp = k.addr_add_u32_elem(post_w, d, 4);
    k.emit(format!("@{p_has_pw} ld.global.nc.f32 {pw}, [{pwp}];"));
    k.emit(format!("add.f32 {pw_plus}, {pw}, {add_one};"));
    k.emit(format!("selp.f32 {pw_sc}, {pw_plus}, 0f3f800000, {p_has_pw};"));

    let d_norm = k.reg(PtxType::F32);
    let added = k.reg(PtxType::F32);
    let r_new = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {d_norm}, {df2}, {post_inv};"));
    k.emit(format!("mul.f32 {d_norm}, {d_norm}, {pw_sc};"));
    k.emit(format!("add.f32 {added}, {rf2}, {d_norm};"));
    k.emit(format!("mul.f32 {r_new}, {added}, {layer_scalar};"));
    let r_bf = k.f32_to_bf16(r_new);
    k.emit(format!("st.global.b16 [{rp2}], {r_bf};"));
    k.emit(format!("fma.rn.f32 {sq_r}, {r_new}, {r_new}, {sq_r};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_p2);
    k.emit_label(&l_p2e);

    k.bra_if_not(p_do_next, &l_done);

    // Pass 3: next_norm_out = rmsnorm(residual, next_w).
    let next_inv = emit_block256_rms_inv(k, smem, tid, sq_r, h_dim, eps);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_p3 = k.label("pnpn_p3");
    let l_p3e = k.label("pnpn_p3e");
    let p3 = k.reg(PtxType::Pred);
    k.emit_label(&l_p3);
    k.emit(format!("setp.ge.u32 {p3}, {d}, {h_dim};"));
    k.bra_if(p3, &l_p3e);

    let rp3 = k.addr_add_u32_elem(r_row, d, 2);
    let np3 = k.addr_add_u32_elem(n_row, d, 2);
    let rr3 = k.reg(PtxType::U16);
    k.emit(format!("ld.global.u16 {rr3}, [{rp3}];"));
    let rf3 = k.bf16_to_f32(rr3);

    let nw = k.reg(PtxType::F32);
    let nw_plus = k.reg(PtxType::F32);
    let nw_sc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {nw}, 0f00000000;"));
    let nwp = k.addr_add_u32_elem(next_w, d, 4);
    k.emit(format!("@{p_has_nw} ld.global.nc.f32 {nw}, [{nwp}];"));
    k.emit(format!("add.f32 {nw_plus}, {nw}, {add_one};"));
    k.emit(format!("selp.f32 {nw_sc}, {nw_plus}, 0f3f800000, {p_has_nw};"));

    let y = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {y}, {rf3}, {next_inv};"));
    k.emit(format!("mul.f32 {y}, {y}, {nw_sc};"));
    let ybf = k.f32_to_bf16(y);
    k.emit(format!("st.global.b16 [{np3}], {ybf};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_p3);
    k.emit_label(&l_p3e);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Fuses QKV bias + per-head Q/K RMSNorm + weightless V RMSNorm + `k_eq_v` + NeoX/interleaved/proportional RoPE + paged KV append.
/// `flags`: bit 0 = neox_rope, bit 1 = v_norm, bit 2 = k_eq_v, bit 3 = proportional_rope.
/// Grid: `(num_heads + 2 * num_kv_heads, t_count, 1)`, Block: `128`, Static SMEM: `4096 B`.
fn emit_qk_norm_rope_paged_kv_append(k: &mut PtxKernel) {
    let q_buf = k.param_u64("q_buf");
    let k_in = k.param_u64("k_in");
    let v_in = k.param_u64("v_in");
    let q_bias = k.param_u64("q_bias");
    let k_bias = k.param_u64("k_bias");
    let v_bias = k.param_u64("v_bias");
    let q_norm_w = k.param_u64("q_norm_w");
    let k_norm_w = k.param_u64("k_norm_w");
    let inv_freq = k.param_u64("inv_freq");
    let k_pool = k.param_u64("k_pool");
    let v_pool = k.param_u64("v_pool");
    let page_table = k.param_u64("page_table");
    let pos_ptr = k.param_u64("pos_ptr");
    let pos_imm = k.param_u32("pos_imm");
    let t_count = k.param_u32("t_count");
    let num_heads = k.param_u32("num_heads");
    let num_kv_heads = k.param_u32("num_kv_heads");
    let head_dim = k.param_u32("head_dim");
    let rotary_dim = k.param_u32("rotary_dim");
    let eps = k.param_f32("eps");
    let add_one = k.param_f32("add_one");
    let flags = k.param_u32("flags");

    k.set_maxntid(128);
    // SMEM: 2048 B head buffer (512 f32) + 2048 B scratch (16 B used for 4 warps).
    let smem = k.static_smem_u32(4096);
    let red_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {red_smem}, {smem}, 2048;"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let blk = k.ctaid_x();
    let t_idx = k.ctaid_y();

    let total_blks = k.reg(PtxType::U32);
    let two_kv = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {two_kv}, {num_kv_heads}, 1;"));
    k.emit(format!("add.u32 {total_blks}, {num_heads}, {two_kv};"));

    let l_done = k.label("qk_done");
    let p_t = k.reg(PtxType::Pred);
    let p_b = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.emit(format!("setp.ge.u32 {p_b}, {blk}, {total_blks};"));
    k.bra_if(p_b, &l_done);
    k.pdl_wait();

    let p_l0 = k.reg(PtxType::Pred);
    let p_t0 = k.reg(PtxType::Pred);
    let p_w0 = k.reg(PtxType::Pred);
    let p_l4 = k.reg(PtxType::Pred);
    let p_act4 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.emit(format!("setp.lt.u32 {p_l4}, {lane}, 4;"));
    k.emit(format!("and.pred {p_act4}, {p_w0}, {p_l4};"));

    let p_pos_ptr = k.reg(PtxType::Pred);
    let base_pos = k.reg(PtxType::U32);
    let pos = k.reg(PtxType::U32);
    k.emit(format!("setp.ne.u64 {p_pos_ptr}, {pos_ptr}, 0;"));
    k.emit(format!("mov.u32 {base_pos}, {pos_imm};"));
    k.emit(format!("@{p_pos_ptr} ld.global.nc.u32 {base_pos}, [{pos_ptr}];"));
    k.emit(format!("add.u32 {pos}, {base_pos}, {t_idx};"));

    let b0 = k.reg(PtxType::U32);
    let b1 = k.reg(PtxType::U32);
    let b2 = k.reg(PtxType::U32);
    let b3 = k.reg(PtxType::U32);
    let p_neox = k.reg(PtxType::Pred);
    let p_vnorm = k.reg(PtxType::Pred);
    let p_keqv = k.reg(PtxType::Pred);
    let p_prop = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {b0}, {flags}, 1;"));
    k.emit(format!("and.b32 {b1}, {flags}, 2;"));
    k.emit(format!("and.b32 {b2}, {flags}, 4;"));
    k.emit(format!("and.b32 {b3}, {flags}, 8;"));
    k.emit(format!("setp.ne.u32 {p_neox}, {b0}, 0;"));
    k.emit(format!("setp.ne.u32 {p_vnorm}, {b1}, 0;"));
    k.emit(format!("setp.ne.u32 {p_keqv}, {b2}, 0;"));
    k.emit(format!("setp.ne.u32 {p_prop}, {b3}, 0;"));

    let cut_k = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {cut_k}, {num_heads}, {num_kv_heads};"));
    let p_is_q = k.reg(PtxType::Pred);
    let p_is_qk = k.reg(PtxType::Pred);
    let p_is_v = k.reg(PtxType::Pred);
    let p_is_k = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_is_q}, {blk}, {num_heads};"));
    k.emit(format!("setp.lt.u32 {p_is_qk}, {blk}, {cut_k};"));
    k.emit(format!("setp.ge.u32 {p_is_v}, {blk}, {cut_k};"));
    let not_q = k.reg(PtxType::Pred);
    k.emit(format!("not.pred {not_q}, {p_is_q};"));
    k.emit(format!("and.pred {p_is_k}, {p_is_qk}, {not_q};"));

    // Head index within group: Q -> blk, K -> blk - num_heads, V -> blk - cut_k.
    let kh_k = k.reg(PtxType::U32);
    let kh_v = k.reg(PtxType::U32);
    let kh = k.reg(PtxType::U32);
    let h_idx = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {kh_k}, {blk}, {num_heads};"));
    k.emit(format!("sub.u32 {kh_v}, {blk}, {cut_k};"));
    k.emit(format!("selp.u32 {kh}, {kh_v}, {kh_k}, {p_is_v};"));
    k.emit(format!("selp.u32 {h_idx}, {blk}, {kh}, {p_is_q};"));

    // Select source vector base, bias base, and norm params uniformly across CTA.
    let n_heads_sel = k.reg(PtxType::U32);
    let p_use_v_src = k.reg(PtxType::Pred);
    let not_keqv = k.reg(PtxType::Pred);
    k.emit(format!("not.pred {not_keqv}, {p_keqv};"));
    k.emit(format!("and.pred {p_use_v_src}, {p_is_v}, {not_keqv};"));
    k.emit(format!("selp.u32 {n_heads_sel}, {num_heads}, {num_kv_heads}, {p_is_q};"));

    let t_h_off = k.reg(PtxType::U64);
    let h64 = k.reg(PtxType::U64);
    let hd64 = k.reg(PtxType::U64);
    let src_el = k.reg(PtxType::U64);
    let src_boff = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {t_h_off}, {t_idx}, {n_heads_sel};"));
    k.emit(format!("cvt.u64.u32 {h64}, {h_idx};"));
    k.emit(format!("add.u64 {t_h_off}, {t_h_off}, {h64};"));
    k.emit(format!("cvt.u64.u32 {hd64}, {head_dim};"));
    k.emit(format!("mul.lo.u64 {src_el}, {t_h_off}, {hd64};"));
    k.emit(format!("shl.b64 {src_boff}, {src_el}, 1;"));

    let src_base0 = k.reg(PtxType::U64);
    let src_base = k.reg(PtxType::U64);
    k.emit(format!("selp.u64 {src_base0}, {q_buf}, {k_in}, {p_is_q};"));
    k.emit(format!("selp.u64 {src_base0}, {v_in}, {src_base0}, {p_use_v_src};"));
    k.emit(format!("add.u64 {src_base}, {src_base0}, {src_boff};"));

    let bias_base0 = k.reg(PtxType::U64);
    let bias_off = k.reg(PtxType::U64);
    let bias_base = k.reg(PtxType::U64);
    let p_has_bias = k.reg(PtxType::Pred);
    k.emit(format!("selp.u64 {bias_base0}, {q_bias}, {k_bias}, {p_is_q};"));
    k.emit(format!("selp.u64 {bias_base0}, {v_bias}, {bias_base0}, {p_use_v_src};"));
    k.emit(format!("setp.ne.u64 {p_has_bias}, {bias_base0}, 0;"));
    k.emit(format!("mul.wide.u32 {bias_off}, {h_idx}, {head_dim};"));
    k.emit(format!("shl.b64 {bias_off}, {bias_off}, 2;"));
    k.emit(format!("add.u64 {bias_base}, {bias_base0}, {bias_off};"));

    let norm_w_base = k.reg(PtxType::U64);
    let p_has_norm_w = k.reg(PtxType::Pred);
    let p_apply_norm = k.reg(PtxType::Pred);
    let p_use_vnorm_only = k.reg(PtxType::Pred);
    k.emit(format!("selp.u64 {norm_w_base}, {q_norm_w}, {k_norm_w}, {p_is_q};"));
    k.emit(format!("selp.u64 {norm_w_base}, 0, {norm_w_base}, {p_is_v};"));
    k.emit(format!("setp.ne.u64 {p_has_norm_w}, {norm_w_base}, 0;"));
    k.emit(format!("and.pred {p_use_vnorm_only}, {p_is_v}, {p_vnorm};"));
    k.emit(format!("or.pred {p_apply_norm}, {p_has_norm_w}, {p_use_vnorm_only};"));

    // Load head vector + optional bias into SMEM and compute sq = sum(val^2).
    let sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_ld = k.label("qk_ld");
    let l_lde = k.label("qk_lde");
    let p_ld = k.reg(PtxType::Pred);
    k.emit_label(&l_ld);
    k.emit(format!("setp.ge.u32 {p_ld}, {d}, {head_dim};"));
    k.bra_if(p_ld, &l_lde);

    let sp_in = k.addr_add_u32_elem(src_base, d, 2);
    let raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {raw}, [{sp_in}];"));
    let val = k.bf16_to_f32(raw);

    let bval = k.reg(PtxType::F32);
    let v_sum = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {bval}, 0f00000000;"));
    let bp = k.addr_add_u32_elem(bias_base, d, 4);
    k.emit(format!("@{p_has_bias} ld.global.nc.f32 {bval}, [{bp}];"));
    k.emit(format!("add.f32 {v_sum}, {val}, {bval};"));

    let sm_p = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sm_p}, {d}, 4, {smem};"));
    k.emit(format!("st.shared.f32 [{sm_p}], {v_sum};"));
    k.emit(format!("fma.rn.f32 {sq}, {v_sum}, {v_sum}, {sq};"));
    k.emit(format!("add.u32 {d}, {d}, 128;"));
    k.bra(&l_ld);
    k.emit_label(&l_lde);
    k.bar_sync();

    // Optional RMSNorm step (4 warps reduce `sq`).
    let l_after_norm = k.label("qk_after_norm");
    k.bra_if_not(p_apply_norm, &l_after_norm);
    {
        let w_sum = k.warp_reduce_sum_f32(sq);
        let wp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {red_smem};"));
        k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {w_sum};"));
        k.bar_sync();

        let s_in = k.reg(PtxType::F32);
        let lp = k.reg(PtxType::U32);
        k.emit(format!("mov.f32 {s_in}, 0f00000000;"));
        k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {red_smem};"));
        k.emit(format!("@{p_act4} ld.shared.f32 {s_in}, [{lp}];"));
        let tot = k.warp_reduce_sum_f32(s_in);
        k.emit(format!("@{p_t0} st.shared.f32 [{red_smem}], {tot};"));
        k.bar_sync();

        let tot_b = k.reg(PtxType::F32);
        let hf = k.reg(PtxType::F32);
        let mean = k.reg(PtxType::F32);
        let mean_eps = k.reg(PtxType::F32);
        let inv = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {tot_b}, [{red_smem}];"));
        k.emit(format!("cvt.rn.f32.u32 {hf}, {head_dim};"));
        k.emit(format!("div.rn.f32 {mean}, {tot_b}, {hf};"));
        k.emit(format!("add.f32 {mean_eps}, {mean}, {eps};"));
        k.emit(format!("rsqrt.approx.ftz.f32 {inv}, {mean_eps};"));

        k.emit(format!("mov.u32 {d}, {tid};"));
        let l_nrm = k.label("qk_nrm");
        let l_nrme = k.label("qk_nrme");
        let p_nrm = k.reg(PtxType::Pred);
        k.emit_label(&l_nrm);
        k.emit(format!("setp.ge.u32 {p_nrm}, {d}, {head_dim};"));
        k.bra_if(p_nrm, &l_nrme);

        let sm_p = k.reg(PtxType::U32);
        let x_cur = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {sm_p}, {d}, 4, {smem};"));
        k.emit(format!("ld.shared.f32 {x_cur}, [{sm_p}];"));

        let w_val = k.reg(PtxType::F32);
        let w_plus = k.reg(PtxType::F32);
        let w_sc = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {w_val}, 0f00000000;"));
        let nwp = k.addr_add_u32_elem(norm_w_base, d, 4);
        k.emit(format!("@{p_has_norm_w} ld.global.nc.f32 {w_val}, [{nwp}];"));
        k.emit(format!("add.f32 {w_plus}, {w_val}, {add_one};"));
        k.emit(format!("selp.f32 {w_sc}, {w_plus}, 0f3f800000, {p_has_norm_w};"));

        let x_out = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {x_out}, {x_cur}, {inv};"));
        k.emit(format!("mul.f32 {x_out}, {x_out}, {w_sc};"));
        k.emit(format!("st.shared.f32 [{sm_p}], {x_out};"));
        k.emit(format!("add.u32 {d}, {d}, 128;"));
        k.bra(&l_nrm);
        k.emit_label(&l_nrme);
        k.bar_sync();
    }
    k.emit_label(&l_after_norm);

    // RoPE step for Q and K heads (V skips RoPE).
    let l_after_rope = k.label("qk_after_rope");
    k.bra_if(p_is_v, &l_after_rope);
    {
        let half_d = k.reg(PtxType::U32);
        let pairs = k.reg(PtxType::U32);
        let pos_f = k.reg(PtxType::F32);
        k.emit(format!("shr.u32 {half_d}, {head_dim}, 1;"));
        k.emit(format!("shr.u32 {pairs}, {rotary_dim}, 1;"));
        k.emit(format!("min.u32 {pairs}, {pairs}, {half_d};"));
        k.emit(format!("cvt.rn.f32.u32 {pos_f}, {pos};"));

        let stride_neox = k.reg(PtxType::U32);
        k.emit(format!("selp.u32 {stride_neox}, {half_d}, {pairs}, {p_prop};"));

        let i = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {i}, {tid};"));
        let l_rp = k.label("qk_rp");
        let l_rpe = k.label("qk_rpe");
        let p_rp = k.reg(PtxType::Pred);
        k.emit_label(&l_rp);
        k.emit(format!("setp.ge.u32 {p_rp}, {i}, {pairs};"));
        k.bra_if(p_rp, &l_rpe);

        let ifp = k.addr_add_u32_elem(inv_freq, i, 4);
        let freq = k.reg(PtxType::F32);
        let angle = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {freq}, [{ifp}];"));
        k.emit(format!("mul.f32 {angle}, {pos_f}, {freq};"));
        let (sin_v, cos_v) = k.sin_cos_f32(angle);

        let i2 = k.reg(PtxType::U32);
        let i2p1 = k.reg(PtxType::U32);
        let n_idx1 = k.reg(PtxType::U32);
        let idx0 = k.reg(PtxType::U32);
        let idx1 = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {i2}, {i}, 1;"));
        k.emit(format!("add.u32 {i2p1}, {i2}, 1;"));
        k.emit(format!("add.u32 {n_idx1}, {i}, {stride_neox};"));
        k.emit(format!("selp.u32 {idx0}, {i}, {i2}, {p_neox};"));
        k.emit(format!("selp.u32 {idx1}, {n_idx1}, {i2p1}, {p_neox};"));

        let p0 = k.reg(PtxType::U32);
        let p1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {p0}, {idx0}, 4, {smem};"));
        k.emit(format!("mad.lo.u32 {p1}, {idx1}, 4, {smem};"));
        let x0 = k.reg(PtxType::F32);
        let x1 = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {x0}, [{p0}];"));
        k.emit(format!("ld.shared.f32 {x1}, [{p1}];"));

        let x0_c = k.reg(PtxType::F32);
        let x0_s = k.reg(PtxType::F32);
        let n_x1s = k.reg(PtxType::F32);
        let y0 = k.reg(PtxType::F32);
        let y1 = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {x0_c}, {x0}, {cos_v};"));
        k.emit(format!("mul.f32 {n_x1s}, {x1}, {sin_v};"));
        k.emit(format!("sub.f32 {y0}, {x0_c}, {n_x1s};"));
        k.emit(format!("mul.f32 {x0_s}, {x0}, {sin_v};"));
        k.emit(format!("fma.rn.f32 {y1}, {x1}, {cos_v}, {x0_s};"));
        k.emit(format!("st.shared.f32 [{p0}], {y0};"));
        k.emit(format!("st.shared.f32 [{p1}], {y1};"));

        k.emit(format!("add.u32 {i}, {i}, 128;"));
        k.bra(&l_rp);
        k.emit_label(&l_rpe);
        k.bar_sync();
    }
    k.emit_label(&l_after_rope);

    // Destination base address: q_buf for Q, paged pool for K/V.
    let page_idx = k.reg(PtxType::U32);
    let slot_in_page = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {page_idx}, {pos}, 6;"));
    k.emit(format!("and.b32 {slot_in_page}, {pos}, 63;"));
    let ptp = k.addr_add_u32_elem(page_table, page_idx, 4);
    let phys_page = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {phys_page}, [{ptp}];"));

    let kv_page_head = k.reg(PtxType::U64);
    let kv_slots = k.reg(PtxType::U64);
    let sp64 = k.reg(PtxType::U64);
    let kv_row = k.reg(PtxType::U64);
    let kv_el = k.reg(PtxType::U64);
    let kv_boff = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {kv_page_head}, {phys_page}, {num_kv_heads};"));
    k.emit(format!("add.u64 {kv_page_head}, {kv_page_head}, {h64};"));
    k.emit(format!("shl.b64 {kv_slots}, {kv_page_head}, 6;"));
    k.emit(format!("cvt.u64.u32 {sp64}, {slot_in_page};"));
    k.emit(format!("add.u64 {kv_row}, {kv_slots}, {sp64};"));
    k.emit(format!("mul.lo.u64 {kv_el}, {kv_row}, {hd64};"));
    k.emit(format!("shl.b64 {kv_boff}, {kv_el}, 1;"));

    let pool_ptr = k.reg(PtxType::U64);
    let dst_kv = k.reg(PtxType::U64);
    let dst_q = k.reg(PtxType::U64);
    let dst_base = k.reg(PtxType::U64);
    k.emit(format!("selp.u64 {pool_ptr}, {k_pool}, {v_pool}, {p_is_k};"));
    k.emit(format!("add.u64 {dst_kv}, {pool_ptr}, {kv_boff};"));
    k.emit(format!("add.u64 {dst_q}, {q_buf}, {src_boff};"));
    k.emit(format!("selp.u64 {dst_base}, {dst_q}, {dst_kv}, {p_is_q};"));

    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_st = k.label("qk_st");
    let l_ste = k.label("qk_ste");
    let p_st = k.reg(PtxType::Pred);
    k.emit_label(&l_st);
    k.emit(format!("setp.ge.u32 {p_st}, {d}, {head_dim};"));
    k.bra_if(p_st, &l_ste);

    let sm_p = k.reg(PtxType::U32);
    let v_f = k.reg(PtxType::F32);
    k.emit(format!("mad.lo.u32 {sm_p}, {d}, 4, {smem};"));
    k.emit(format!("ld.shared.f32 {v_f}, [{sm_p}];"));
    let v_bf = k.f32_to_bf16(v_f);
    let dp = k.addr_add_u32_elem(dst_base, d, 2);
    k.emit(format!("st.global.b16 [{dp}], {v_bf};"));
    k.emit(format!("add.u32 {d}, {d}, 128;"));
    k.bra(&l_st);
    k.emit_label(&l_ste);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GqaMode {
    DecodeDirect,
    DecodeSplitK,
    PrefillCausal,
}

fn emit_paged_gqa_flash_decode_direct(k: &mut PtxKernel) {
    emit_paged_gqa_attn_body(k, GqaMode::DecodeDirect);
}

fn emit_paged_gqa_flash_decode_splitk(k: &mut PtxKernel) {
    emit_paged_gqa_attn_body(k, GqaMode::DecodeSplitK);
}

fn emit_paged_gqa_prefill_causal(k: &mut PtxKernel) {
    emit_paged_gqa_attn_body(k, GqaMode::PrefillCausal);
}

fn emit_paged_gqa_attn_body(k: &mut PtxKernel, mode: GqaMode) {
    let q = k.param_u64("q");
    let k_pool = k.param_u64("k_pool");
    let v_pool = k.param_u64("v_pool");
    let page_table = k.param_u64("page_table");
    let (out_or_partial, partial_m_p, partial_l_p) = match mode {
        GqaMode::DecodeSplitK => (
            k.param_u64("partial_o"),
            Some(k.param_u64("partial_m")),
            Some(k.param_u64("partial_l")),
        ),
        GqaMode::DecodeDirect | GqaMode::PrefillCausal => (k.param_u64("out"), None, None),
    };
    let (seq_len_ptr_p, seq_len_imm_p, start_pos_p, t_count_p) = match mode {
        GqaMode::DecodeDirect | GqaMode::DecodeSplitK => (
            Some(k.param_u64("seq_len_ptr")),
            Some(k.param_u32("seq_len_imm")),
            None,
            None,
        ),
        GqaMode::PrefillCausal => (
            None,
            None,
            Some(k.param_u32("start_pos")),
            Some(k.param_u32("t_count")),
        ),
    };
    let num_heads = k.param_u32("num_heads");
    let num_kv_heads = k.param_u32("num_kv_heads");
    let head_dim = k.param_u32("head_dim");
    let window_size = k.param_u32("window_size");
    let num_splits_p = (mode == GqaMode::DecodeSplitK).then(|| k.param_u32("num_splits"));
    let scale = k.param_f32("scale");
    let softcap = k.param_f32("softcap");

    k.set_maxntid(128);
    // SMEM: 2048 B q_smem[512] + 8192 B o_smem[4][512] + 64 B (warp_m[4], warp_l[4]) = 10,304 B.
    let smem = k.static_smem_u32(10304);
    let o_smem = k.reg(PtxType::U32);
    let m_smem = k.reg(PtxType::U32);
    let l_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {o_smem}, {smem}, 2048;"));
    k.emit(format!("add.u32 {m_smem}, {smem}, 10240;"));
    k.emit(format!("add.u32 {l_smem}, {smem}, 10256;"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let qh = k.ctaid_x();
    let cid_y = k.ctaid_y();

    let l_done = k.label("attn_done");
    let p_qh = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_qh}, {qh}, {num_heads};"));
    k.bra_if(p_qh, &l_done);

    if let Some(t_count) = t_count_p {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {cid_y}, {t_count};"));
        k.bra_if(p_t, &l_done);
    }
    if let Some(num_splits) = num_splits_p {
        let p_sp = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_sp}, {cid_y}, {num_splits};"));
        k.bra_if(p_sp, &l_done);
    }
    k.pdl_wait();

    // Determine KV range [t_start, t_end).
    let kv_end = match mode {
        GqaMode::DecodeDirect | GqaMode::DecodeSplitK => {
            let slp = seq_len_ptr_p.expect("seq_len_ptr");
            let sli = seq_len_imm_p.expect("seq_len_imm");
            let p_slp = k.reg(PtxType::Pred);
            let sl = k.reg(PtxType::U32);
            k.emit(format!("setp.ne.u64 {p_slp}, {slp}, 0;"));
            k.emit(format!("mov.u32 {sl}, {sli};"));
            k.emit(format!("@{p_slp} ld.global.nc.u32 {sl}, [{slp}];"));
            sl
        }
        GqaMode::PrefillCausal => {
            let start_pos = start_pos_p.expect("start_pos");
            let r = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {r}, {start_pos}, {cid_y};"));
            k.emit(format!("add.u32 {r}, {r}, 1;"));
            r
        }
    };

    let t_win_start = k.reg(PtxType::U32);
    let p_has_win = k.reg(PtxType::Pred);
    let p_over_win = k.reg(PtxType::Pred);
    let p_clamp_win = k.reg(PtxType::Pred);
    let win_sub = k.reg(PtxType::U32);
    k.emit(format!("setp.gt.u32 {p_has_win}, {window_size}, 0;"));
    k.emit(format!("setp.gt.u32 {p_over_win}, {kv_end}, {window_size};"));
    k.emit(format!("and.pred {p_clamp_win}, {p_has_win}, {p_over_win};"));
    k.emit(format!("sub.u32 {win_sub}, {kv_end}, {window_size};"));
    k.emit(format!("selp.u32 {t_win_start}, {win_sub}, 0, {p_clamp_win};"));

    let (t_start, t_end) = if let Some(num_splits) = num_splits_p {
        let win_len = k.reg(PtxType::U32);
        let num_m1 = k.reg(PtxType::U32);
        let num_num = k.reg(PtxType::U32);
        let chunk = k.reg(PtxType::U32);
        let sp_off = k.reg(PtxType::U32);
        let sp_end = k.reg(PtxType::U32);
        let s_t0 = k.reg(PtxType::U32);
        let s_t1 = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {win_len}, {kv_end}, {t_win_start};"));
        k.emit(format!("sub.u32 {num_m1}, {num_splits}, 1;"));
        k.emit(format!("add.u32 {num_num}, {win_len}, {num_m1};"));
        k.emit(format!("div.u32 {chunk}, {num_num}, {num_splits};"));
        k.emit(format!("max.u32 {chunk}, {chunk}, 1;"));
        k.emit(format!("mul.lo.u32 {sp_off}, {cid_y}, {chunk};"));
        k.emit(format!("add.u32 {sp_end}, {sp_off}, {chunk};"));
        k.emit(format!("add.u32 {s_t0}, {t_win_start}, {sp_off};"));
        k.emit(format!("add.u32 {s_t1}, {t_win_start}, {sp_end};"));
        k.emit(format!("min.u32 {s_t0}, {s_t0}, {kv_end};"));
        k.emit(format!("min.u32 {s_t1}, {s_t1}, {kv_end};"));
        (s_t0, s_t1)
    } else {
        (t_win_start, kv_end)
    };

    // Load Q head into q_smem[0..head_dim] as F32.
    let q_head_slot = if mode == GqaMode::PrefillCausal {
        let r = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {r}, {cid_y}, {num_heads}, {qh};"));
        r
    } else {
        qh
    };
    let q_el_off = k.reg(PtxType::U64);
    let q_boff = k.reg(PtxType::U64);
    let q_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {q_el_off}, {q_head_slot}, {head_dim};"));
    k.emit(format!("shl.b64 {q_boff}, {q_el_off}, 1;"));
    k.emit(format!("add.u64 {q_base}, {q}, {q_boff};"));

    let d_ld = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d_ld}, {tid};"));
    let l_qld = k.label("attn_qld");
    let l_qlde = k.label("attn_qlde");
    let p_qld = k.reg(PtxType::Pred);
    k.emit_label(&l_qld);
    k.emit(format!("setp.ge.u32 {p_qld}, {d_ld}, {head_dim};"));
    k.bra_if(p_qld, &l_qlde);
    let qp = k.addr_add_u32_elem(q_base, d_ld, 2);
    let q_raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {q_raw}, [{qp}];"));
    let q_f = k.bf16_to_f32(q_raw);
    let qsp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {qsp}, {d_ld}, 4, {smem};"));
    k.emit(format!("st.shared.f32 [{qsp}], {q_f};"));
    k.emit(format!("add.u32 {d_ld}, {d_ld}, 128;"));
    k.bra(&l_qld);
    k.emit_label(&l_qlde);
    k.bar_sync();

    let gqa_group = k.reg(PtxType::U32);
    let kvh = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {gqa_group}, {num_heads}, {num_kv_heads};"));
    k.emit(format!("max.u32 {gqa_group}, {gqa_group}, 1;"));
    k.emit(format!("div.u32 {kvh}, {qh}, {gqa_group};"));

    let kvh64 = k.reg(PtxType::U64);
    let num_kvh64 = k.reg(PtxType::U64);
    let hd64 = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {kvh64}, {kvh};"));
    k.emit(format!("cvt.u64.u32 {num_kvh64}, {num_kv_heads};"));
    k.emit(format!("cvt.u64.u32 {hd64}, {head_dim};"));

    let p_cap = k.reg(PtxType::Pred);
    let inv_cap = k.reg(PtxType::F32);
    k.emit(format!("setp.gt.f32 {p_cap}, {softcap}, 0f00000000;"));
    k.emit(format!("div.rn.f32 {inv_cap}, 0f3f800000, {softcap};"));

    // Cache lane's Q slices [lane + c * 32] in registers and initialize warp online softmax accumulators.
    let mut q_reg = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
    let mut o_acc = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
    let mut d_lane = [PtxReg { id: 0, ty: PtxType::U32 }; 16];
    let mut p_d_lane = [PtxReg { id: 0, ty: PtxType::Pred }; 16];
    for c in 0..16usize {
        q_reg[c] = k.reg(PtxType::F32);
        o_acc[c] = k.reg(PtxType::F32);
        d_lane[c] = k.reg(PtxType::U32);
        p_d_lane[c] = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {}, {lane}, {};", d_lane[c], (c as u32) * 32));
        k.emit(format!("setp.lt.u32 {}, {}, {head_dim};", p_d_lane[c], d_lane[c]));
        k.emit(format!("mov.f32 {}, 0f00000000;", q_reg[c]));
        k.emit(format!("mov.f32 {}, 0f00000000;", o_acc[c]));
        let qsp_c = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {qsp_c}, {}, 4, {smem};", d_lane[c]));
        k.emit(format!("@{} ld.shared.f32 {}, [{qsp_c}];", p_d_lane[c], q_reg[c]));
    }

    let m_i = k.reg(PtxType::F32);
    let l_i = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {m_i}, 0fff800000;"));
    k.emit(format!("mov.f32 {l_i}, 0f00000000;"));

    let t = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {t}, {t_start}, {wid};"));
    let l_kv = k.label("attn_kv");
    let l_kve = k.label("attn_kve");
    let p_kv = k.reg(PtxType::Pred);
    k.emit_label(&l_kv);
    k.emit(format!("setp.ge.u32 {p_kv}, {t}, {t_end};"));
    k.bra_if(p_kv, &l_kve);

    let page_idx = k.reg(PtxType::U32);
    let slot_in_page = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {page_idx}, {t}, 6;"));
    k.emit(format!("and.b32 {slot_in_page}, {t}, 63;"));
    let ptp = k.addr_add_u32_elem(page_table, page_idx, 4);
    let phys_page = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {phys_page}, [{ptp}];"));

    let pp64 = k.reg(PtxType::U64);
    let kv_ph = k.reg(PtxType::U64);
    let kv_slots = k.reg(PtxType::U64);
    let sp64 = k.reg(PtxType::U64);
    let kv_row = k.reg(PtxType::U64);
    let kv_el = k.reg(PtxType::U64);
    let kv_boff = k.reg(PtxType::U64);
    let kt_base = k.reg(PtxType::U64);
    let vt_base = k.reg(PtxType::U64);
    k.emit(format!("cvt.u64.u32 {pp64}, {phys_page};"));
    k.emit(format!("mul.lo.u64 {kv_ph}, {pp64}, {num_kvh64};"));
    k.emit(format!("add.u64 {kv_ph}, {kv_ph}, {kvh64};"));
    k.emit(format!("shl.b64 {kv_slots}, {kv_ph}, 6;"));
    k.emit(format!("cvt.u64.u32 {sp64}, {slot_in_page};"));
    k.emit(format!("add.u64 {kv_row}, {kv_slots}, {sp64};"));
    k.emit(format!("mul.lo.u64 {kv_el}, {kv_row}, {hd64};"));
    k.emit(format!("shl.b64 {kv_boff}, {kv_el}, 1;"));
    k.emit(format!("add.u64 {kt_base}, {k_pool}, {kv_boff};"));
    k.emit(format!("add.u64 {vt_base}, {v_pool}, {kv_boff};"));

    let dot = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {dot}, 0f00000000;"));
    for c in 0..16usize {
        let kp = k.addr_add_u32_elem(kt_base, d_lane[c], 2);
        let k_raw = k.reg(PtxType::U16);
        k.emit(format!("mov.u16 {k_raw}, 0;"));
        k.emit(format!("@{} ld.global.nc.u16 {k_raw}, [{kp}];", p_d_lane[c]));
        let kf = k.bf16_to_f32(k_raw);
        k.emit(format!("fma.rn.f32 {dot}, {}, {kf}, {dot};", q_reg[c]));
    }

    let tot_dot = k.warp_reduce_sum_f32(dot);
    let sc0 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {sc0}, {tot_dot}, {scale};"));

    let score = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {score}, {sc0};"));
    let l_nocap = k.label("attn_nocap");
    k.bra_if_not(p_cap, &l_nocap);
    {
        let sn = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {sn}, {sc0}, {inv_cap};"));
        let th = k.tanh_f32(sn);
        k.emit(format!("mul.f32 {score}, {th}, {softcap};"));
    }
    k.emit_label(&l_nocap);

    let m_new = k.reg(PtxType::F32);
    let dm_old = k.reg(PtxType::F32);
    let dm_new = k.reg(PtxType::F32);
    let p_has_m = k.reg(PtxType::Pred);
    k.emit(format!("max.f32 {m_new}, {m_i}, {score};"));
    k.emit(format!("setp.gt.f32 {p_has_m}, {l_i}, 0f00000000;"));
    k.emit(format!("sub.f32 {dm_old}, {m_i}, {m_new};"));
    k.emit(format!("sub.f32 {dm_new}, {score}, {m_new};"));
    let alpha_raw = k.exp_f32(dm_old);
    let alpha = k.reg(PtxType::F32);
    k.emit(format!("selp.f32 {alpha}, {alpha_raw}, 0f00000000, {p_has_m};"));
    let p_wt = k.exp_f32(dm_new);

    let l_next = k.reg(PtxType::F32);
    k.emit(format!("fma.rn.f32 {l_next}, {l_i}, {alpha}, {p_wt};"));
    k.emit(format!("mov.f32 {l_i}, {l_next};"));
    k.emit(format!("mov.f32 {m_i}, {m_new};"));

    for c in 0..16usize {
        let vp = k.addr_add_u32_elem(vt_base, d_lane[c], 2);
        let v_raw = k.reg(PtxType::U16);
        k.emit(format!("mov.u16 {v_raw}, 0;"));
        k.emit(format!("@{} ld.global.nc.u16 {v_raw}, [{vp}];", p_d_lane[c]));
        let vf = k.bf16_to_f32(v_raw);
        let scaled_o = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {scaled_o}, {}, {alpha};", o_acc[c]));
        k.emit(format!("fma.rn.f32 {}, {p_wt}, {vf}, {scaled_o};", o_acc[c]));
    }

    k.emit(format!("add.u32 {t}, {t}, 4;"));
    k.bra(&l_kv);
    k.emit_label(&l_kve);

    // Flush 4 warps' accumulators and (m_i, l_i) to SMEM and combine cleanly across head_dim.
    let w_o_base = k.reg(PtxType::U32);
    let w_o_el = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_o_el}, {wid}, 9;"));
    k.emit(format!("mad.lo.u32 {w_o_base}, {w_o_el}, 4, {o_smem};"));
    for c in 0..16usize {
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {}, 4, {w_o_base};", d_lane[c]));
        k.emit(format!("@{} st.shared.f32 [{sp}], {};", p_d_lane[c], o_acc[c]));
    }
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let mp = k.reg(PtxType::U32);
    let lp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {mp}, {wid}, 4, {m_smem};"));
    k.emit(format!("mad.lo.u32 {lp}, {wid}, 4, {l_smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{mp}], {m_i};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{lp}], {l_i};"));
    k.bar_sync();

    let mut wm = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut wl = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut p_wl = [PtxReg { id: 0, ty: PtxType::Pred }; 4];
    let mut wm_eff = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for w in 0..4u32 {
        let wi = w as usize;
        wm[wi] = k.reg(PtxType::F32);
        wl[wi] = k.reg(PtxType::F32);
        p_wl[wi] = k.reg(PtxType::Pred);
        wm_eff[wi] = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {}, [{m_smem}+{}];", wm[wi], w * 4));
        k.emit(format!("ld.shared.f32 {}, [{l_smem}+{}];", wl[wi], w * 4));
        k.emit(format!("setp.gt.f32 {}, {}, 0f00000000;", p_wl[wi], wl[wi]));
        k.emit(format!(
            "selp.f32 {}, {}, 0fff800000, {};",
            wm_eff[wi], wm[wi], p_wl[wi]
        ));
    }
    let m01 = k.reg(PtxType::F32);
    let m23 = k.reg(PtxType::F32);
    let m_glob = k.reg(PtxType::F32);
    k.emit(format!("max.f32 {m01}, {}, {};", wm_eff[0], wm_eff[1]));
    k.emit(format!("max.f32 {m23}, {}, {};", wm_eff[2], wm_eff[3]));
    k.emit(format!("max.f32 {m_glob}, {m01}, {m23};"));

    let mut ew = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for w in 0..4usize {
        let diff = k.reg(PtxType::F32);
        k.emit(format!("sub.f32 {diff}, {}, {m_glob};", wm_eff[w]));
        let ex = k.exp_f32(diff);
        ew[w] = k.reg(PtxType::F32);
        k.emit(format!("selp.f32 {}, {ex}, 0f00000000, {};", ew[w], p_wl[w]));
    }
    let l_tot = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {l_tot}, 0f00000000;"));
    for w in 0..4usize {
        k.emit(format!("fma.rn.f32 {l_tot}, {}, {}, {l_tot};", ew[w], wl[w]));
    }

    let p_nz_l = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.f32 {p_nz_l}, {l_tot}, 0f00000000;"));

    if mode == GqaMode::DecodeSplitK {
        let split_slot = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {split_slot}, {cid_y}, {num_heads}, {qh};"));
        let p_t0 = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
        let mp_g = k.addr_add_u32_elem(partial_m_p.expect("partial_m"), split_slot, 4);
        let lp_g = k.addr_add_u32_elem(partial_l_p.expect("partial_l"), split_slot, 4);
        let m_store = k.reg(PtxType::F32);
        k.emit(format!("selp.f32 {m_store}, {m_glob}, 0fff800000, {p_nz_l};"));
        k.emit(format!("@{p_t0} st.global.f32 [{mp_g}], {m_store};"));
        k.emit(format!("@{p_t0} st.global.f32 [{lp_g}], {l_tot};"));

        let po_off = k.reg(PtxType::U64);
        let po_base = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {po_off}, {split_slot}, {head_dim};"));
        k.emit(format!("shl.b64 {po_off}, {po_off}, 2;"));
        k.emit(format!("add.u64 {po_base}, {out_or_partial}, {po_off};"));

        let d = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {d}, {tid};"));
        let l_wr = k.label("attn_sp_wr");
        let l_wre = k.label("attn_sp_wre");
        let p_wr = k.reg(PtxType::Pred);
        k.emit_label(&l_wr);
        k.emit(format!("setp.ge.u32 {p_wr}, {d}, {head_dim};"));
        k.bra_if(p_wr, &l_wre);
        let sum_o = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {sum_o}, 0f00000000;"));
        for w in 0..4u32 {
            let so_el = k.reg(PtxType::U32);
            let sp_w = k.reg(PtxType::U32);
            let ov = k.reg(PtxType::F32);
            k.emit(format!("add.u32 {so_el}, {d}, {};", w * 512));
            k.emit(format!("mad.lo.u32 {sp_w}, {so_el}, 4, {o_smem};"));
            k.emit(format!("ld.shared.f32 {ov}, [{sp_w}];"));
            k.emit(format!("fma.rn.f32 {sum_o}, {}, {ov}, {sum_o};", ew[w as usize]));
        }
        let op = k.addr_add_u32_elem(po_base, d, 4);
        k.emit(format!("st.global.f32 [{op}], {sum_o};"));
        k.emit(format!("add.u32 {d}, {d}, 128;"));
        k.bra(&l_wr);
        k.emit_label(&l_wre);
    } else {
        let inv_l_raw = k.reg(PtxType::F32);
        let inv_l = k.reg(PtxType::F32);
        k.emit(format!("div.rn.f32 {inv_l_raw}, 0f3f800000, {l_tot};"));
        k.emit(format!("selp.f32 {inv_l}, {inv_l_raw}, 0f00000000, {p_nz_l};"));

        let out_off = k.reg(PtxType::U64);
        let out_base = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {out_off}, {q_head_slot}, {head_dim};"));
        k.emit(format!("shl.b64 {out_off}, {out_off}, 1;"));
        k.emit(format!("add.u64 {out_base}, {out_or_partial}, {out_off};"));

        let d = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {d}, {tid};"));
        let l_wr = k.label("attn_wr");
        let l_wre = k.label("attn_wre");
        let p_wr = k.reg(PtxType::Pred);
        k.emit_label(&l_wr);
        k.emit(format!("setp.ge.u32 {p_wr}, {d}, {head_dim};"));
        k.bra_if(p_wr, &l_wre);
        let sum_o = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {sum_o}, 0f00000000;"));
        for w in 0..4u32 {
            let so_el = k.reg(PtxType::U32);
            let sp_w = k.reg(PtxType::U32);
            let ov = k.reg(PtxType::F32);
            k.emit(format!("add.u32 {so_el}, {d}, {};", w * 512));
            k.emit(format!("mad.lo.u32 {sp_w}, {so_el}, 4, {o_smem};"));
            k.emit(format!("ld.shared.f32 {ov}, [{sp_w}];"));
            k.emit(format!("fma.rn.f32 {sum_o}, {}, {ov}, {sum_o};", ew[w as usize]));
        }
        let norm_o = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {norm_o}, {sum_o}, {inv_l};"));
        let bf_o = k.f32_to_bf16(norm_o);
        let op = k.addr_add_u32_elem(out_base, d, 2);
        k.emit(format!("st.global.b16 [{op}], {bf_o};"));
        k.emit(format!("add.u32 {d}, {d}, 128;"));
        k.bra(&l_wr);
        k.emit_label(&l_wre);
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Merges `partial_o[s, qh, d]`, `partial_m[s, qh]`, `partial_l[s, qh]` into BF16 `out[qh, d]`.
/// Grid: `(num_heads, 1, 1)`, Block: `128`.
fn emit_paged_gqa_flash_decode_merge(k: &mut PtxKernel) {
    let partial_o = k.param_u64("partial_o");
    let partial_m = k.param_u64("partial_m");
    let partial_l = k.param_u64("partial_l");
    let out = k.param_u64("out");
    let num_heads = k.param_u32("num_heads");
    let head_dim = k.param_u32("head_dim");
    let num_splits = k.param_u32("num_splits");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let qh = k.ctaid_x();

    let l_done = k.label("merge_done");
    let p_qh = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_qh}, {qh}, {num_heads};"));
    k.bra_if(p_qh, &l_done);
    k.pdl_wait();

    let m_max = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {m_max}, 0fff800000;"));
    let s = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {s}, 0;"));
    let l_m1 = k.label("merge_m1");
    let l_m1e = k.label("merge_m1e");
    let p_m1 = k.reg(PtxType::Pred);
    k.emit_label(&l_m1);
    k.emit(format!("setp.ge.u32 {p_m1}, {s}, {num_splits};"));
    k.bra_if(p_m1, &l_m1e);

    let slot = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {slot}, {s}, {num_heads}, {qh};"));
    let mp = k.addr_add_u32_elem(partial_m, slot, 4);
    let lp = k.addr_add_u32_elem(partial_l, slot, 4);
    let mv = k.reg(PtxType::F32);
    let lv = k.reg(PtxType::F32);
    let p_lv = k.reg(PtxType::Pred);
    k.emit(format!("ld.global.nc.f32 {mv}, [{mp}];"));
    k.emit(format!("ld.global.nc.f32 {lv}, [{lp}];"));
    k.emit(format!("setp.gt.f32 {p_lv}, {lv}, 0f00000000;"));
    let mv_eff = k.reg(PtxType::F32);
    k.emit(format!("selp.f32 {mv_eff}, {mv}, 0fff800000, {p_lv};"));
    k.emit(format!("max.f32 {m_max}, {m_max}, {mv_eff};"));
    k.emit(format!("add.u32 {s}, {s}, 1;"));
    k.bra(&l_m1);
    k.emit_label(&l_m1e);

    let out_off = k.reg(PtxType::U64);
    let out_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {out_off}, {qh}, {head_dim};"));
    k.emit(format!("shl.b64 {out_off}, {out_off}, 1;"));
    k.emit(format!("add.u64 {out_base}, {out}, {out_off};"));

    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_d = k.label("merge_d");
    let l_de = k.label("merge_de");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_d);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {head_dim};"));
    k.bra_if(p_d, &l_de);

    let o_sum = k.reg(PtxType::F32);
    let l_sum = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {o_sum}, 0f00000000;"));
    k.emit(format!("mov.f32 {l_sum}, 0f00000000;"));

    k.emit(format!("mov.u32 {s}, 0;"));
    let l_s = k.label("merge_s");
    let l_se = k.label("merge_se");
    let p_s = k.reg(PtxType::Pred);
    k.emit_label(&l_s);
    k.emit(format!("setp.ge.u32 {p_s}, {s}, {num_splits};"));
    k.bra_if(p_s, &l_se);

    let slot2 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {slot2}, {s}, {num_heads}, {qh};"));
    let mp2 = k.addr_add_u32_elem(partial_m, slot2, 4);
    let lp2 = k.addr_add_u32_elem(partial_l, slot2, 4);
    let mv2 = k.reg(PtxType::F32);
    let lv2 = k.reg(PtxType::F32);
    let p_lv2 = k.reg(PtxType::Pred);
    k.emit(format!("ld.global.nc.f32 {mv2}, [{mp2}];"));
    k.emit(format!("ld.global.nc.f32 {lv2}, [{lp2}];"));
    k.emit(format!("setp.gt.f32 {p_lv2}, {lv2}, 0f00000000;"));

    let l_sk = k.label("merge_sks");
    k.bra_if_not(p_lv2, &l_sk);
    {
        let diff = k.reg(PtxType::F32);
        k.emit(format!("sub.f32 {diff}, {mv2}, {m_max};"));
        let w = k.exp_f32(diff);
        let po_el = k.reg(PtxType::U64);
        let d64 = k.reg(PtxType::U64);
        let po_el_d = k.reg(PtxType::U64);
        let po_b = k.reg(PtxType::U64);
        let po_p = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {po_el}, {slot2}, {head_dim};"));
        k.emit(format!("cvt.u64.u32 {d64}, {d};"));
        k.emit(format!("add.u64 {po_el_d}, {po_el}, {d64};"));
        k.emit(format!("shl.b64 {po_b}, {po_el_d}, 2;"));
        k.emit(format!("add.u64 {po_p}, {partial_o}, {po_b};"));
        let ov = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {ov}, [{po_p}];"));
        k.emit(format!("fma.rn.f32 {o_sum}, {w}, {ov}, {o_sum};"));
        k.emit(format!("fma.rn.f32 {l_sum}, {w}, {lv2}, {l_sum};"));
    }
    k.emit_label(&l_sk);

    k.emit(format!("add.u32 {s}, {s}, 1;"));
    k.bra(&l_s);
    k.emit_label(&l_se);

    let p_nz = k.reg(PtxType::Pred);
    let q_norm = k.reg(PtxType::F32);
    let o_fin = k.reg(PtxType::F32);
    k.emit(format!("setp.gt.f32 {p_nz}, {l_sum}, 0f00000000;"));
    k.emit(format!("div.rn.f32 {q_norm}, {o_sum}, {l_sum};"));
    k.emit(format!("selp.f32 {o_fin}, {q_norm}, 0f00000000, {p_nz};"));
    let obf = k.f32_to_bf16(o_fin);
    let op = k.addr_add_u32_elem(out_base, d, 2);
    k.emit(format!("st.global.b16 [{op}], {obf};"));

    k.emit(format!("add.u32 {d}, {d}, 128;"));
    k.bra(&l_d);
    k.emit_label(&l_de);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Applies in-place softcapping `logits[i] = softcap * tanh(logits[i] / softcap)` when `softcap > 0.0`.
/// Grid: `(ceil(n / 256), 1, 1)`, Block: `256`.
fn emit_logit_softcap_f32(k: &mut PtxKernel) {
    let logits = k.param_u64("logits");
    let n = k.param_u32("n");
    let softcap = k.param_f32("softcap");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {idx}, {cid}, 256, {tid};"));

    let l_done = k.label("sc_done");
    let p_n = k.reg(PtxType::Pred);
    let p_pos = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_n}, {idx}, {n};"));
    k.bra_if(p_n, &l_done);
    k.emit(format!("setp.le.f32 {p_pos}, {softcap}, 0f00000000;"));
    k.bra_if(p_pos, &l_done);
    k.pdl_wait();

    let inv_cap = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {inv_cap}, 0f3f800000, {softcap};"));
    let lp = k.addr_add_u32_elem(logits, idx, 4);
    let v = k.reg(PtxType::F32);
    let norm = k.reg(PtxType::F32);
    k.emit(format!("ld.global.f32 {v}, [{lp}];"));
    k.emit(format!("mul.f32 {norm}, {v}, {inv_cap};"));
    let th = k.tanh_f32(norm);
    let out = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {out}, {th}, {softcap};"));
    k.emit(format!("st.global.f32 [{lp}], {out};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}
