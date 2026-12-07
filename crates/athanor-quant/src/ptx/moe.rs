use super::builder::{PtxKernel, PtxModule, PtxReg, PtxTarget, PtxType};

pub fn build_moe_module(target: PtxTarget) -> String {
    let mut m = PtxModule::new(target);

    m.add_kernel("moe_route_and_shared_gate", emit_moe_route_and_shared_gate);
    m.add_kernel("moe_compact_unique", emit_moe_compact_unique);
    m.add_kernel("moe_reduce_route_compact_t8", emit_moe_reduce_route_compact_t8);
    m.add_kernel("moe_up_swiglu_nvfp4_t1", |k| emit_moe_up_nvfp4_t1_body(k, false));
    m.add_kernel("moe_up_swiglu_nvfp4_dedup", |k| emit_moe_up_nvfp4_mma_body(k, true, false));
    m.add_kernel("moe_up_act_nvfp4_t1", |k| emit_moe_up_nvfp4_t1_body(k, true));
    m.add_kernel("moe_up_act_nvfp4_dedup", |k| emit_moe_up_nvfp4_mma_body(k, true, true));
    m.add_kernel("moe_up_act_bf16_t1", |k| emit_moe_up_act_t1_dense(k, false));
    m.add_kernel("moe_up_act_bf16_dedup", |k| emit_moe_up_act_dedup_dense(k, false));
    m.add_kernel("moe_up_act_fp8_t1", |k| emit_moe_up_act_t1_dense(k, true));
    m.add_kernel("moe_up_act_fp8_dedup", |k| emit_moe_up_act_dedup_dense(k, true));
    m.add_kernel("moe_down_combine_nvfp4_t1", emit_moe_down_combine_nvfp4_t1);
    m.add_kernel("moe_down_combine_nvfp4_dedup", |k| emit_moe_down_nvfp4_mma_body(k, true));
    m.add_kernel("moe_down_combine_bf16_t1", |k| emit_moe_down_combine_t1_dense(k, false));
    m.add_kernel("moe_down_combine_bf16_dedup", |k| emit_moe_down_combine_dedup_dense(k, false));
    m.add_kernel("moe_down_combine_fp8_t1", |k| emit_moe_down_combine_t1_dense(k, true));
    m.add_kernel("moe_down_combine_fp8_dedup", |k| emit_moe_down_combine_dedup_dense(k, true));
    m.add_kernel("moe_shared_and_gr_finalize", emit_moe_shared_and_gr_finalize);
    m.add_kernel("moe_shared_gr_finalize_norm", emit_moe_shared_gr_finalize_norm);
    m.add_kernel("moe_reduce_bf16", emit_moe_reduce_bf16);

    m.finish()
}

/// Computes softmax over `num_experts` router logits (`<= 256`), selects `top_k` largest
/// experts (lower index breaks exact ties), optionally renormalizes selected weights, and
/// computes `shared_scale[t] = sigmoid(dot(x[t], shared_gate_w))`.
/// Grid: `(t_count, 1, 1)`, Block: `256`.
fn emit_moe_route_and_shared_gate(k: &mut PtxKernel) {
    let logits = k.param_u64("logits");
    let x = k.param_u64("x");
    let shared_gate_w = k.param_u64("shared_gate_w");
    let out_ids = k.param_u64("out_ids");
    let out_weights = k.param_u64("out_weights");
    let out_shared_scale = k.param_u64("out_shared_scale");
    let t_count = k.param_u32("t_count");
    let num_experts = k.param_u32("num_experts");
    let top_k = k.param_u32("top_k");
    let h_dim = k.param_u32("h_dim");
    let norm_topk_prob = k.param_u32("norm_topk_prob");

    k.set_maxntid(256);
    // SMEM: logits/probs[256] (1024 B) + 8 warp u64 keys (64 B) + win_key (8 B) = 1152 B.
    let smem = k.static_smem_u32(1152);
    let red_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {red_smem}, {smem}, 1024;"));

    let tid = k.tid_x();
    let t_idx = k.ctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

    let p_e = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_e}, {tid}, {num_experts};"));
    let l_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {l_idx}, {t_idx}, {num_experts}, {tid};"));
    let lp = k.addr_add_u32_elem(logits, l_idx, 4);
    let lf = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {lf}, 0fff800000;"));
    k.emit(format!("@{p_e} ld.global.nc.f32 {lf}, [{lp}];"));

    let p_l0 = k.reg(PtxType::Pred);
    let p_t0 = k.reg(PtxType::Pred);
    let p_w0 = k.reg(PtxType::Pred);
    let p_l8 = k.reg(PtxType::Pred);
    let p_act8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.emit(format!("setp.lt.u32 {p_l8}, {lane}, 8;"));
    k.emit(format!("and.pred {p_act8}, {p_w0}, {p_l8};"));

    let wmax = k.warp_reduce_max_f32(lf);
    let wp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {red_smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {wmax};"));
    k.bar_sync();

    let bval = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {bval}, 0fff800000;"));
    let lp_s = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {lp_s}, {lane}, 4, {red_smem};"));
    k.emit(format!("@{p_act8} ld.shared.f32 {bval}, [{lp_s}];"));
    let gmax = k.warp_reduce_max_f32(bval);
    k.emit(format!("@{p_t0} st.shared.f32 [{red_smem}+32], {gmax};"));
    k.bar_sync();

    let max_b = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {max_b}, [{red_smem}+32];"));
    let diff = k.reg(PtxType::F32);
    k.emit(format!("sub.f32 {diff}, {lf}, {max_b};"));
    let ex = k.exp_f32(diff);
    k.emit(format!("@!{p_e} mov.f32 {ex}, 0f00000000;"));
    let wsum = k.warp_reduce_sum_f32(ex);
    k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {wsum};"));
    k.bar_sync();

    let sval = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sval}, 0f00000000;"));
    k.emit(format!("@{p_act8} ld.shared.f32 {sval}, [{lp_s}];"));
    let gsum = k.warp_reduce_sum_f32(sval);
    k.emit(format!("@{p_t0} st.shared.f32 [{red_smem}+32], {gsum};"));
    k.bar_sync();

    let sum_b = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {sum_b}, [{red_smem}+32];"));
    let prob = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {prob}, {ex}, {sum_b};"));

    // Compute shared_gate = sigmoid(dot(x[t], shared_gate_w)) when shared_gate_w != 0.
    let p_has_sgw = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_has_sgw}, {shared_gate_w}, 0;"));
    let l_sg_skip = k.label("sg_skip");
    let l_sg_after = k.label("sg_after");
    k.bra_if_not(p_has_sgw, &l_sg_skip);

    let d_dot = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {d_dot}, 0f00000000;"));
    let h_rem7 = k.reg(PtxType::U32);
    let p_h8 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {h_rem7}, {h_dim}, 7;"));
    k.emit(format!("setp.eq.u32 {p_h8}, {h_rem7}, 0;"));
    let l_scalar_dot = k.label("sdot");
    let l_d_end = k.label("dot_end");
    k.bra_if_not(p_h8, &l_scalar_dot);

    let dv = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {dv}, {tid}, 3;"));
    let l_dv = k.label("dotv");
    let p_dv = k.reg(PtxType::Pred);
    k.emit_label(&l_dv);
    k.emit(format!("setp.ge.u32 {p_dv}, {dv}, {h_dim};"));
    k.bra_if(p_dv, &l_d_end);
    let xv_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {xv_idx}, {t_idx}, {h_dim}, {dv};"));
    let xvp = k.addr_add_u32_elem(x, xv_idx, 2);
    let gwvp = k.addr_add_u32_elem(shared_gate_w, dv, 2);
    let x_vec = k.ld_global_nc_v4_b32(xvp);
    let g_vec = k.ld_global_nc_v4_b32(gwvp);
    for i in 0..4 {
        let (xf0, xf1) = k.bf16x2_to_f32_pair(x_vec[i]);
        let (gf0, gf1) = k.bf16x2_to_f32_pair(g_vec[i]);
        k.emit(format!("fma.rn.f32 {d_dot}, {xf0}, {gf0}, {d_dot};"));
        k.emit(format!("fma.rn.f32 {d_dot}, {xf1}, {gf1}, {d_dot};"));
    }
    k.emit(format!("add.u32 {dv}, {dv}, 2048;"));
    k.bra(&l_dv);

    k.emit_label(&l_scalar_dot);
    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_d = k.label("dot");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_d);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
    k.bra_if(p_d, &l_d_end);
    let x_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {x_idx}, {t_idx}, {h_dim}, {d};"));
    let xp = k.addr_add_u32_elem(x, x_idx, 2);
    let gwp = k.addr_add_u32_elem(shared_gate_w, d, 2);
    let xr = k.reg(PtxType::U16);
    let gr = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xr}, [{xp}];"));
    k.emit(format!("ld.global.nc.u16 {gr}, [{gwp}];"));
    let xf = k.bf16_to_f32(xr);
    let gf = k.bf16_to_f32(gr);
    k.emit(format!("fma.rn.f32 {d_dot}, {xf}, {gf}, {d_dot};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_d);
    k.emit_label(&l_d_end);

    let wg_dot = k.warp_reduce_sum_f32(d_dot);
    k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {wg_dot};"));
    k.bar_sync();

    let sgval = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sgval}, 0f00000000;"));
    k.emit(format!("@{p_act8} ld.shared.f32 {sgval}, [{lp_s}];"));
    let tot_sg = k.warp_reduce_sum_f32(sgval);
    let sig_sg = k.sigmoid_f32(tot_sg);
    let p_has_out_sg = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_has_out_sg}, {out_shared_scale}, 0;"));
    let p_wr_sg = k.reg(PtxType::Pred);
    k.emit(format!("and.pred {p_wr_sg}, {p_t0}, {p_has_out_sg};"));
    let sgp = k.addr_add_u32_elem(out_shared_scale, t_idx, 4);
    k.emit(format!("@{p_wr_sg} st.global.f32 [{sgp}], {sig_sg};"));
    k.bra(&l_sg_after);

    k.emit_label(&l_sg_skip);
    let p_has_out_sg0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_has_out_sg0}, {out_shared_scale}, 0;"));
    let p_wr_sg0 = k.reg(PtxType::Pred);
    k.emit(format!("and.pred {p_wr_sg0}, {p_t0}, {p_has_out_sg0};"));
    let sgp0 = k.addr_add_u32_elem(out_shared_scale, t_idx, 4);
    k.emit(format!("@{p_wr_sg0} st.global.f32 [{sgp0}], 0f3f800000;"));

    k.emit_label(&l_sg_after);
    k.bar_sync();

    // All 256 threads pick top_k largest probs in lockstep via warp_reduce_max_u64.
    let raw_key = k.pack_score_id_u64(prob, tid);
    let my_key = k.reg(PtxType::U64);
    k.emit(format!("mov.u64 {my_key}, 0;"));
    k.emit(format!("@{p_e} mov.u64 {my_key}, {raw_key};"));
    let wp8 = k.reg(PtxType::U32);
    let lp_s8 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp8}, {wid}, 8, {red_smem};"));
    k.emit(format!("mad.lo.u32 {lp_s8}, {lane}, 8, {red_smem};"));

    let k_i = k.reg(PtxType::U32);
    let sel_sum = k.reg(PtxType::F32);
    k.emit(format!("mov.u32 {k_i}, 0;"));
    k.emit(format!("mov.f32 {sel_sum}, 0f00000000;"));
    let l_k = k.label("tk");
    let l_k_end = k.label("tk_end");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_k);
    k.emit(format!("setp.ge.u32 {p_k}, {k_i}, {top_k};"));
    k.bra_if(p_k, &l_k_end);

    let w_key = k.warp_reduce_max_u64(my_key);
    k.emit(format!("@{p_l0} st.shared.u64 [{wp8}], {w_key};"));
    k.bar_sync();

    let bk = k.reg(PtxType::U64);
    k.emit(format!("mov.u64 {bk}, 0;"));
    k.emit(format!("@{p_act8} ld.shared.u64 {bk}, [{lp_s8}];"));
    let g_key = k.warp_reduce_max_u64(bk);
    k.emit(format!("@{p_t0} st.shared.u64 [{red_smem}+64], {g_key};"));
    k.bar_sync();

    let win_key = k.reg(PtxType::U64);
    k.emit(format!("ld.shared.u64 {win_key}, [{red_smem}+64];"));
    let p_match = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u64 {p_match}, {my_key}, {win_key};"));
    k.emit(format!("@{p_match} mov.u64 {my_key}, 0;"));

    let (best_v, best_e) = k.unpack_score_id_u64(win_key);
    let out_slot = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {out_slot}, {t_idx}, {top_k}, {k_i};"));
    let id_p = k.addr_add_u32_elem(out_ids, out_slot, 4);
    let w_p = k.addr_add_u32_elem(out_weights, out_slot, 4);
    k.emit(format!("@{p_t0} st.global.u32 [{id_p}], {best_e};"));
    k.emit(format!("@{p_t0} st.global.f32 [{w_p}], {best_v};"));
    k.emit(format!("@{p_t0} add.f32 {sel_sum}, {sel_sum}, {best_v};"));
    k.emit(format!("add.u32 {k_i}, {k_i}, 1;"));
    k.bra(&l_k);
    k.emit_label(&l_k_end);

    k.bra_if_not(p_t0, &l_done);
    let p_norm = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_norm}, {norm_topk_prob}, 0;"));
    k.bra_if(p_norm, &l_done);
    let safe_sum = k.reg(PtxType::F32);
    k.emit(format!("max.f32 {safe_sum}, {sel_sum}, 0f2b8cbccc;"));
    k.emit(format!("mov.u32 {k_i}, 0;"));
    let l_rn = k.label("rn");
    let l_rn_end = k.label("rn_end");
    let p_rn = k.reg(PtxType::Pred);
    k.emit_label(&l_rn);
    k.emit(format!("setp.ge.u32 {p_rn}, {k_i}, {top_k};"));
    k.bra_if(p_rn, &l_rn_end);
    let out_slot = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {out_slot}, {t_idx}, {top_k}, {k_i};"));
    let w_p = k.addr_add_u32_elem(out_weights, out_slot, 4);
    let wv = k.reg(PtxType::F32);
    k.emit(format!("ld.global.f32 {wv}, [{w_p}];"));
    k.emit(format!("div.rn.f32 {wv}, {wv}, {safe_sum};"));
    k.emit(format!("st.global.f32 [{w_p}], {wv};"));
    k.emit(format!("add.u32 {k_i}, {k_i}, 1;"));
    k.bra(&l_rn);
    k.emit_label(&l_rn_end);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// GPU expert deduplication (`moe_compact_unique`) for T <= 16 speculative tokens:
/// Collapses `[T, top_k]` routes into sorted-free unique active experts `out_uniq_ids [0..uniq_count]`,
/// per-expert token bitmask `out_tok_mask [0..uniq_count]` (bit t set iff token t routed to expert),
/// and `out_tok_weights [0..uniq_count, T]`.
/// Grid: `(1, 1, 1)`, Block: `256`.
fn emit_moe_compact_unique(k: &mut PtxKernel) {
    let topk_ids = k.param_u64("topk_ids");
    let topk_weights = k.param_u64("topk_weights");
    let out_uniq_ids = k.param_u64("out_uniq_ids");
    let out_tok_mask = k.param_u64("out_tok_mask");
    let out_tok_weights = k.param_u64("out_tok_weights");
    let out_tok_kslots = k.param_u64("out_tok_kslots");
    let out_uniq_count = k.param_u64("out_uniq_count");
    let t_count = k.param_u32("t_count");
    let top_k = k.param_u32("top_k");
    let num_experts = k.param_u32("num_experts");

    k.set_maxntid(256);
    // SMEM: mask[256] (1024 B) + weights[256 * 16] (16384 B) + kslots[256 * 16] (16384 B) + uniq_cnt (4 B) = 33808 B.
    let smem = k.static_smem_u32(33808);
    let w_smem = k.reg(PtxType::U32);
    let ks_smem = k.reg(PtxType::U32);
    let cnt_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {w_smem}, {smem}, 1024;"));
    k.emit(format!("add.u32 {ks_smem}, {w_smem}, 16384;"));
    k.emit(format!("add.u32 {cnt_smem}, {ks_smem}, 16384;"));

    let tid = k.tid_x();
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    k.emit(format!("@{p_t0} st.shared.u32 [{cnt_smem}], 0;"));

    let p_e = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_e}, {tid}, {num_experts};"));
    let mp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {mp}, {tid}, 4, {smem};"));
    k.emit(format!("@{p_e} st.shared.u32 [{mp}], 0;"));
    for t in 0..16u32 {
        let off = k.reg(PtxType::U32);
        let wp = k.reg(PtxType::U32);
        let kp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {off}, {tid}, 16, {t};"));
        k.emit(format!("mad.lo.u32 {wp}, {off}, 4, {w_smem};"));
        k.emit(format!("mad.lo.u32 {kp}, {off}, 4, {ks_smem};"));
        k.emit(format!("@{p_e} st.shared.f32 [{wp}], 0f00000000;"));
        k.emit(format!("@{p_e} st.shared.u32 [{kp}], 0;"));
    }
    k.bar_sync();

    k.pdl_wait();
    let tot_routes = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {tot_routes}, {t_count}, {top_k};"));
    let p_r = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_r}, {tid}, {tot_routes};"));
    let l_after_rec = k.label("arec");
    k.bra_if_not(p_r, &l_after_rec);
    {
        let ip = k.addr_add_u32_elem(topk_ids, tid, 4);
        let wp_g = k.addr_add_u32_elem(topk_weights, tid, 4);
        let eid = k.reg(PtxType::U32);
        let ew = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.u32 {eid}, [{ip}];"));
        k.emit(format!("ld.global.nc.f32 {ew}, [{wp_g}];"));
        let t_idx = k.reg(PtxType::U32);
        let k_slot = k.reg(PtxType::U32);
        k.emit(format!("div.u32 {t_idx}, {tid}, {top_k};"));
        k.emit(format!("rem.u32 {k_slot}, {tid}, {top_k};"));
        let bit = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {bit}, 1;"));
        k.emit(format!("shl.b32 {bit}, {bit}, {t_idx};"));
        let e_mp = k.reg(PtxType::U32);
        let or_sink = k.reg(PtxType::B32);
        k.emit(format!("mad.lo.u32 {e_mp}, {eid}, 4, {smem};"));
        k.emit(format!("atom.shared.or.b32 {or_sink}, [{e_mp}], {bit};"));
        let e_off = k.reg(PtxType::U32);
        let e_wp = k.reg(PtxType::U32);
        let e_kp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {e_off}, {eid}, 16, {t_idx};"));
        k.emit(format!("mad.lo.u32 {e_wp}, {e_off}, 4, {w_smem};"));
        k.emit(format!("mad.lo.u32 {e_kp}, {e_off}, 4, {ks_smem};"));
        k.emit(format!("st.shared.f32 [{e_wp}], {ew};"));
        k.emit(format!("st.shared.u32 [{e_kp}], {k_slot};"));
    }
    k.emit_label(&l_after_rec);
    k.bar_sync();

    let mask = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {mask}, 0;"));
    k.emit(format!("@{p_e} ld.shared.u32 {mask}, [{mp}];"));
    let p_act = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_act}, {mask}, 0;"));
    let l_after_emit = k.label("aemit");
    k.bra_if_not(p_act, &l_after_emit);
    {
        let u = k.reg(PtxType::U32);
        k.emit(format!("atom.shared.add.u32 {u}, [{cnt_smem}], 1;"));
        let up = k.addr_add_u32_elem(out_uniq_ids, u, 4);
        let omp = k.addr_add_u32_elem(out_tok_mask, u, 4);
        k.emit(format!("st.global.u32 [{up}], {tid};"));
        k.emit(format!("st.global.u32 [{omp}], {mask};"));
        for t in 0..16u32 {
            let p_t = k.reg(PtxType::Pred);
            let l_tw = k.label("tw");
            k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_count};"));
            k.bra_if(p_t, &l_tw);
            let s_off = k.reg(PtxType::U32);
            let swp = k.reg(PtxType::U32);
            let skp = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {s_off}, {tid}, 16, {t};"));
            k.emit(format!("mad.lo.u32 {swp}, {s_off}, 4, {w_smem};"));
            k.emit(format!("mad.lo.u32 {skp}, {s_off}, 4, {ks_smem};"));
            let wv = k.reg(PtxType::F32);
            let kv = k.reg(PtxType::U32);
            k.emit(format!("ld.shared.f32 {wv}, [{swp}];"));
            k.emit(format!("ld.shared.u32 {kv}, [{skp}];"));
            let g_idx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {g_idx}, {u}, {t_count}, {t};"));
            let gwp = k.addr_add_u32_elem(out_tok_weights, g_idx, 4);
            let gkp = k.addr_add_u32_elem(out_tok_kslots, g_idx, 4);
            k.emit(format!("st.global.f32 [{gwp}], {wv};"));
            k.emit(format!("st.global.u32 [{gkp}], {kv};"));
            k.emit_label(&l_tw);
        }
    }
    k.emit_label(&l_after_emit);
    k.bar_sync();

    let final_cnt = k.reg(PtxType::U32);
    k.emit(format!("@{p_t0} ld.shared.u32 {final_cnt}, [{cnt_smem}];"));
    k.emit(format!("@{p_t0} st.global.u32 [{out_uniq_count}], {final_cnt};"));
    k.pdl_launch_dependents();
    k.ret();
}

/// Fused Split-K router reduction + softmax top-k routing + shared gate + warp ballot compaction for T <= 8.
/// Runs 1 warp per token (`wid = 0..t_count-1`) in parallel for 0-ULP T=1 vs T<=8 parity:
/// 0 CTA barriers when `t_count <= 1`, and 3 CTA barriers total when `t_count > 1`.
/// Grid: `(1, 1, 1)`, Block: `256`, Static SMEM: `18976 B`.
fn emit_moe_reduce_route_compact_t8(k: &mut PtxKernel) {
    let part_logits = k.param_u64("part_logits");
    let x = k.param_u64("x");
    let shared_gate_w = k.param_u64("shared_gate_w");
    let out_ids = k.param_u64("out_ids");
    let out_weights = k.param_u64("out_weights");
    let out_shared_scale = k.param_u64("out_shared_scale");
    let out_uniq_ids = k.param_u64("out_uniq_ids");
    let out_tok_mask = k.param_u64("out_tok_mask");
    let out_tok_weights = k.param_u64("out_tok_weights");
    let out_tok_kslots = k.param_u64("out_tok_kslots");
    let out_uniq_count = k.param_u64("out_uniq_count");
    let t_count = k.param_u32("t_count");
    let num_experts = k.param_u32("num_experts");
    let top_k = k.param_u32("top_k");
    let h_dim = k.param_u32("h_dim");
    let k_splits = k.param_u32("k_splits");
    let norm_topk_prob = k.param_u32("norm_topk_prob");

    k.set_maxntid(256);
    // SMEM layout (18976 B, 16-byte aligned sections):
    //   win_e_smem[0..256)     : 8 * 8 * u32
    //   win_v_smem[256..512)   : 8 * 8 * f32
    //   warp_cnts[512..544)    : 8 * u32
    //   hit_smem[544..2592)    : 256 * 8 * u8
    //   w_smem[2592..10784)    : 256 * 8 * f32
    //   ks_smem[10784..18976)  : 256 * 8 * u32
    let win_e_smem = k.static_smem_u32(18976);
    let win_v_smem = k.reg(PtxType::U32);
    let warp_cnts = k.reg(PtxType::U32);
    let hit_smem = k.reg(PtxType::U32);
    let w_smem = k.reg(PtxType::U32);
    let ks_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {win_v_smem}, {win_e_smem}, 256;"));
    k.emit(format!("add.u32 {warp_cnts}, {win_e_smem}, 512;"));
    k.emit(format!("add.u32 {hit_smem}, {win_e_smem}, 544;"));
    k.emit(format!("add.u32 {w_smem}, {win_e_smem}, 2592;"));
    k.emit(format!("add.u32 {ks_smem}, {win_e_smem}, 10784;"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("rc_done");
    let p_zero = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_zero}, {t_count}, 0;"));
    k.bra_if(p_zero, &l_done);
    k.pdl_wait();

    let p_gt1 = k.reg(PtxType::Pred);
    let p_e = k.reg(PtxType::Pred);
    let p_l0 = k.reg(PtxType::Pred);
    let p_t0 = k.reg(PtxType::Pred);
    let p_norm = k.reg(PtxType::Pred);
    let p_h8 = k.reg(PtxType::Pred);
    let h_rem7 = k.reg(PtxType::U32);
    k.emit(format!("setp.gt.u32 {p_gt1}, {t_count}, 1;"));
    k.emit(format!("setp.lt.u32 {p_e}, {tid}, {num_experts};"));
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    k.emit(format!("setp.ne.u32 {p_norm}, {norm_topk_prob}, 0;"));
    k.emit(format!("and.b32 {h_rem7}, {h_dim}, 7;"));
    k.emit(format!("setp.eq.u32 {p_h8}, {h_rem7}, 0;"));

    let tn_stride = k.reg(PtxType::U32);
    let one_u = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {tn_stride}, {t_count}, {num_experts};"));
    k.emit(format!("mov.u32 {one_u}, 1;"));

    // Clear 2048-byte hit table in SMEM only when t_count > 1 (CTA Barrier 1 of 3; skipped at T=1).
    let l_after_zero = k.label("rc_az");
    k.bra_if_not(p_gt1, &l_after_zero);
    {
        let hit_zp = k.reg(PtxType::U32);
        let z0 = k.reg(PtxType::B32);
        k.emit(format!("mad.lo.u32 {hit_zp}, {tid}, 8, {hit_smem};"));
        k.emit(format!("mov.b32 {z0}, 0;"));
        k.emit(format!("st.shared.v2.b32 [{hit_zp}], {{{z0}, {z0}}};"));
        k.bar_sync();
    }
    k.emit_label(&l_after_zero);

    // Parallel per-token warp execution (warp wid handles token t = wid; zero CTA barriers inside).
    let l_after_route = k.label("rc_ar");
    let p_aw = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_aw}, {wid}, {t_count};"));
    k.bra_if_not(p_aw, &l_after_route);
    {
        // 1. Shared expert gate dot product first (live range disjoint from 8-expert logit/key arrays).
        let p_has_sgw = k.reg(PtxType::Pred);
        let p_has_osg = k.reg(PtxType::Pred);
        k.emit(format!("setp.ne.u64 {p_has_sgw}, {shared_gate_w}, 0;"));
        k.emit(format!("setp.ne.u64 {p_has_osg}, {out_shared_scale}, 0;"));
        let l_sg_skip = k.label("rc_sg_skip");
        let l_sg_after = k.label("rc_sg_after");
        k.bra_if_not(p_has_sgw, &l_sg_skip);
        {
            let d_dot = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {d_dot}, 0f00000000;"));
            let l_scalar_dot = k.label("rc_sdot");
            let l_d_end = k.label("rc_dot_end");
            k.bra_if_not(p_h8, &l_scalar_dot);
            {
                let dv = k.reg(PtxType::U32);
                k.emit(format!("shl.b32 {dv}, {lane}, 3;"));
                let l_dv = k.label("rc_dotv");
                let p_dv = k.reg(PtxType::Pred);
                k.emit_label(&l_dv);
                k.emit(format!("setp.ge.u32 {p_dv}, {dv}, {h_dim};"));
                k.bra_if(p_dv, &l_d_end);
                let xv_idx = k.reg(PtxType::U32);
                k.emit(format!("mad.lo.u32 {xv_idx}, {wid}, {h_dim}, {dv};"));
                let xvp = k.addr_add_u32_elem(x, xv_idx, 2);
                let gwvp = k.addr_add_u32_elem(shared_gate_w, dv, 2);
                let x_vec = k.ld_global_nc_v4_b32(xvp);
                let g_vec = k.ld_global_nc_v4_b32(gwvp);
                for i in 0..4 {
                    let (xf0, xf1) = k.bf16x2_to_f32_pair(x_vec[i]);
                    let (gf0, gf1) = k.bf16x2_to_f32_pair(g_vec[i]);
                    k.emit(format!("fma.rn.f32 {d_dot}, {xf0}, {gf0}, {d_dot};"));
                    k.emit(format!("fma.rn.f32 {d_dot}, {xf1}, {gf1}, {d_dot};"));
                }
                k.emit(format!("add.u32 {dv}, {dv}, 256;"));
                k.bra(&l_dv);
            }
            k.emit_label(&l_scalar_dot);
            {
                let d = k.reg(PtxType::U32);
                k.emit(format!("mov.u32 {d}, {lane};"));
                let l_d = k.label("rc_dot");
                let p_d = k.reg(PtxType::Pred);
                k.emit_label(&l_d);
                k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
                k.bra_if(p_d, &l_d_end);
                let x_idx = k.reg(PtxType::U32);
                k.emit(format!("mad.lo.u32 {x_idx}, {wid}, {h_dim}, {d};"));
                let xp = k.addr_add_u32_elem(x, x_idx, 2);
                let gwp = k.addr_add_u32_elem(shared_gate_w, d, 2);
                let xr = k.reg(PtxType::U16);
                let gr = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {xr}, [{xp}];"));
                k.emit(format!("ld.global.nc.u16 {gr}, [{gwp}];"));
                let xf = k.bf16_to_f32(xr);
                let gf = k.bf16_to_f32(gr);
                k.emit(format!("fma.rn.f32 {d_dot}, {xf}, {gf}, {d_dot};"));
                k.emit(format!("add.u32 {d}, {d}, 32;"));
                k.bra(&l_d);
            }
            k.emit_label(&l_d_end);

            let tot_sg = k.warp_reduce_sum_f32(d_dot);
            let sig_sg = k.sigmoid_f32(tot_sg);
            let p_wr_sg = k.reg(PtxType::Pred);
            k.emit(format!("and.pred {p_wr_sg}, {p_l0}, {p_has_osg};"));
            let sgp = k.addr_add_u32_elem(out_shared_scale, wid, 4);
            k.emit(format!("@{p_wr_sg} st.global.f32 [{sgp}], {sig_sg};"));
            k.bra(&l_sg_after);
        }
        k.emit_label(&l_sg_skip);
        {
            let p_wr_sg0 = k.reg(PtxType::Pred);
            k.emit(format!("and.pred {p_wr_sg0}, {p_l0}, {p_has_osg};"));
            let sgp0 = k.addr_add_u32_elem(out_shared_scale, wid, 4);
            k.emit(format!("@{p_wr_sg0} st.global.f32 [{sgp0}], 0f3f800000;"));
        }
        k.emit_label(&l_sg_after);

        // 2. Reduce Split-K partials across 8 experts per lane (32 lanes * 8 = 256 experts).
        let lf = k.reg_array(PtxType::F32, 8);
        let p_ej = k.reg_array(PtxType::Pred, 8);
        let e_ids = k.reg_array(PtxType::U32, 8);
        for j in 0..8usize {
            k.emit(format!("add.u32 {}, {lane}, {};", e_ids[j], (j as u32) * 32));
            k.emit(format!("setp.lt.u32 {}, {}, {num_experts};", p_ej[j], e_ids[j]));
            k.emit(format!(
                "selp.f32 {}, 0f00000000, 0fff800000, {};",
                lf[j], p_ej[j]
            ));
        }

        let te_base = k.reg(PtxType::U32);
        let ks = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {te_base}, {wid}, {num_experts}, {lane};"));
        k.emit(format!("mov.u32 {ks}, 0;"));
        let l_ks = k.label("rc_ks");
        let l_kse = k.label("rc_kse");
        let p_ks = k.reg(PtxType::Pred);
        k.emit_label(&l_ks);
        k.emit(format!("setp.ge.u32 {p_ks}, {ks}, {k_splits};"));
        k.bra_if(p_ks, &l_kse);
        let p_base = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {p_base}, {ks}, {tn_stride}, {te_base};"));
        for j in 0..8usize {
            let p_idx = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {p_idx}, {p_base}, {};", (j as u32) * 32));
            let pp = k.addr_add_u32_elem(part_logits, p_idx, 4);
            let pv = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {pv}, 0f00000000;"));
            k.emit(format!("@{} ld.global.nc.f32 {pv}, [{pp}];", p_ej[j]));
            k.emit(format!("@{} add.f32 {}, {}, {pv};", p_ej[j], lf[j], lf[j]));
        }
        k.emit(format!("add.u32 {ks}, {ks}, 1;"));
        k.bra(&l_ks);
        k.emit_label(&l_kse);

        // 3. Warp-only softmax over <= 256 experts (zero bar.sync).
        let max_pair = |k: &mut PtxKernel, a: PtxReg, b: PtxReg| -> PtxReg {
            let m = k.reg(PtxType::F32);
            k.emit(format!("max.f32 {m}, {a}, {b};"));
            m
        };
        let m01 = max_pair(k, lf[0], lf[1]);
        let m23 = max_pair(k, lf[2], lf[3]);
        let m45 = max_pair(k, lf[4], lf[5]);
        let m67 = max_pair(k, lf[6], lf[7]);
        let m03 = max_pair(k, m01, m23);
        let m47 = max_pair(k, m45, m67);
        let lmax = max_pair(k, m03, m47);
        let gmax = k.warp_reduce_max_f32(lmax);

        for j in 0..8usize {
            let diff = k.reg(PtxType::F32);
            k.emit(format!("sub.f32 {diff}, {}, {gmax};", lf[j]));
            let ex = k.exp_f32(diff);
            k.emit(format!("@!{} mov.f32 {ex}, 0f00000000;", p_ej[j]));
            k.emit(format!("mov.f32 {}, {ex};", lf[j]));
        }

        let sum_pair = |k: &mut PtxKernel, a: PtxReg, b: PtxReg| -> PtxReg {
            let s = k.reg(PtxType::F32);
            k.emit(format!("add.f32 {s}, {a}, {b};"));
            s
        };
        let s01 = sum_pair(k, lf[0], lf[1]);
        let s23 = sum_pair(k, lf[2], lf[3]);
        let s45 = sum_pair(k, lf[4], lf[5]);
        let s67 = sum_pair(k, lf[6], lf[7]);
        let s03 = sum_pair(k, s01, s23);
        let s47 = sum_pair(k, s45, s67);
        let lsum = sum_pair(k, s03, s47);
        let gsum = k.warp_reduce_sum_f32(lsum);

        for j in 0..8usize {
            k.emit(format!("div.rn.f32 {}, {}, {gsum};", lf[j], lf[j]));
        }

        // 4. Warp-only Top-K selection across 8 (score, id) keys per lane (zero bar.sync).
        let keys = k.reg_array(PtxType::U64, 8);
        for j in 0..8usize {
            let rk = k.pack_score_id_u64(lf[j], e_ids[j]);
            k.emit(format!("mov.u64 {}, 0;", keys[j]));
            k.emit(format!("@{} mov.u64 {}, {rk};", p_ej[j], keys[j]));
        }

        let k_i = k.reg(PtxType::U32);
        let sel_sum = k.reg(PtxType::F32);
        k.emit(format!("mov.u32 {k_i}, 0;"));
        k.emit(format!("mov.f32 {sel_sum}, 0f00000000;"));
        let l_k = k.label("rc_tk");
        let l_k_end = k.label("rc_tk_end");
        let p_k = k.reg(PtxType::Pred);
        k.emit_label(&l_k);
        k.emit(format!("setp.ge.u32 {p_k}, {k_i}, {top_k};"));
        k.bra_if(p_k, &l_k_end);

        let max_key_pair = |k: &mut PtxKernel, a: PtxReg, b: PtxReg| -> PtxReg {
            let m = k.reg(PtxType::U64);
            k.emit(format!("max.u64 {m}, {a}, {b};"));
            m
        };
        let k01 = max_key_pair(k, keys[0], keys[1]);
        let k23 = max_key_pair(k, keys[2], keys[3]);
        let k45 = max_key_pair(k, keys[4], keys[5]);
        let k67 = max_key_pair(k, keys[6], keys[7]);
        let k03 = max_key_pair(k, k01, k23);
        let k47 = max_key_pair(k, k45, k67);
        let loc_key = max_key_pair(k, k03, k47);
        let win_key = k.warp_reduce_max_u64(loc_key);

        for j in 0..8usize {
            let p_match = k.reg(PtxType::Pred);
            k.emit(format!("setp.eq.u64 {p_match}, {}, {win_key};", keys[j]));
            k.emit(format!("@{p_match} mov.u64 {}, 0;", keys[j]));
        }

        let (best_v, best_e) = k.unpack_score_id_u64(win_key);
        k.emit(format!("add.f32 {sel_sum}, {sel_sum}, {best_v};"));

        let out_slot = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {out_slot}, {wid}, {top_k}, {k_i};"));
        let id_p = k.addr_add_u32_elem(out_ids, out_slot, 4);
        k.emit(format!("@{p_l0} st.global.u32 [{id_p}], {best_e};"));

        let w_slot = k.reg(PtxType::U32);
        let we_p = k.reg(PtxType::U32);
        let wv_p = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {w_slot}, {wid}, 8, {k_i};"));
        k.emit(format!("mad.lo.u32 {we_p}, {w_slot}, 4, {win_e_smem};"));
        k.emit(format!("mad.lo.u32 {wv_p}, {w_slot}, 4, {win_v_smem};"));
        k.emit(format!("@{p_l0} st.shared.u32 [{we_p}], {best_e};"));
        k.emit(format!("@{p_l0} st.shared.f32 [{wv_p}], {best_v};"));

        k.emit(format!("add.u32 {k_i}, {k_i}, 1;"));
        k.bra(&l_k);
        k.emit_label(&l_k_end);

        // 5. Warp-parallel weight normalize + store + SMEM scatter (lanes 0..top_k-1).
        k.emit("bar.warp.sync -1;");
        let safe_sum = k.reg(PtxType::F32);
        let p_kl = k.reg(PtxType::Pred);
        k.emit(format!("max.f32 {safe_sum}, {sel_sum}, 0f2b8cbccc;"));
        k.emit(format!("setp.lt.u32 {p_kl}, {lane}, {top_k};"));
        k.bra_if_not(p_kl, &l_after_route);

        let kl_slot = k.reg(PtxType::U32);
        let rwe_p = k.reg(PtxType::U32);
        let rwv_p = k.reg(PtxType::U32);
        let e_k = k.reg(PtxType::U32);
        let v_k = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {kl_slot}, {wid}, 8, {lane};"));
        k.emit(format!("mad.lo.u32 {rwe_p}, {kl_slot}, 4, {win_e_smem};"));
        k.emit(format!("mad.lo.u32 {rwv_p}, {kl_slot}, 4, {win_v_smem};"));
        k.emit(format!("ld.shared.u32 {e_k}, [{rwe_p}];"));
        k.emit(format!("ld.shared.f32 {v_k}, [{rwv_p}];"));
        k.emit(format!("@{p_norm} div.rn.f32 {v_k}, {v_k}, {safe_sum};"));

        let gw_slot = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {gw_slot}, {wid}, {top_k}, {lane};"));
        let ow_p = k.addr_add_u32_elem(out_weights, gw_slot, 4);
        k.emit(format!("st.global.f32 [{ow_p}], {v_k};"));

        k.bra_if_not(p_gt1, &l_after_route);
        let e_off = k.reg(PtxType::U32);
        let eh_p = k.reg(PtxType::U32);
        let ew_p = k.reg(PtxType::U32);
        let ek_p = k.reg(PtxType::U32);
        let one_u16 = k.reg(PtxType::U16);
        k.emit(format!("mov.u16 {one_u16}, 1;"));
        k.emit(format!("mad.lo.u32 {e_off}, {e_k}, 8, {wid};"));
        k.emit(format!("add.u32 {eh_p}, {hit_smem}, {e_off};"));
        k.emit(format!("mad.lo.u32 {ew_p}, {e_off}, 4, {w_smem};"));
        k.emit(format!("mad.lo.u32 {ek_p}, {e_off}, 4, {ks_smem};"));
        k.emit(format!("st.shared.u8 [{eh_p}], {one_u16};"));
        k.emit(format!("st.shared.f32 [{ew_p}], {v_k};"));
        k.emit(format!("st.shared.u32 [{ek_p}], {lane};"));
    }
    k.emit_label(&l_after_route);

    // Zero compaction barriers / compaction stores when t_count <= 1.
    k.bra_if_not(p_gt1, &l_done);

    // CTA Barrier 2 of 3: make all token hit/weight/kslot scatters visible before compaction.
    k.bar_sync();

    // 6. Warp-ballot compaction across 256 threads in ascending expert-ID order (CTA Barrier 3 of 3).
    let hit_rp = k.reg(PtxType::U32);
    let h_lo_b = k.reg(PtxType::B32);
    let h_hi_b = k.reg(PtxType::B32);
    let h_lo = k.reg(PtxType::U32);
    let h_hi = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {hit_rp}, {tid}, 8, {hit_smem};"));
    k.emit(format!("ld.shared.v2.b32 {{{h_lo_b}, {h_hi_b}}}, [{hit_rp}];"));
    k.emit(format!("mov.b32 {h_lo}, {h_lo_b};"));
    k.emit(format!("mov.b32 {h_hi}, {h_hi_b};"));

    let my_mask = k.reg(PtxType::U32);
    let m_tmp = k.reg(PtxType::U32);
    let m_bit = k.reg(PtxType::U32);
    k.emit(format!("and.b32 {my_mask}, {h_lo}, 1;"));
    for (src, shift, is_shl, bit_mask) in [
        (h_lo, 7u32, false, 2u32),
        (h_lo, 14u32, false, 4u32),
        (h_lo, 21u32, false, 8u32),
        (h_hi, 4u32, true, 16u32),
        (h_hi, 3u32, false, 32u32),
        (h_hi, 10u32, false, 64u32),
        (h_hi, 17u32, false, 128u32),
    ] {
        if is_shl {
            k.emit(format!("shl.b32 {m_tmp}, {src}, {shift};"));
        } else {
            k.emit(format!("shr.u32 {m_tmp}, {src}, {shift};"));
        }
        k.emit(format!("and.b32 {m_bit}, {m_tmp}, {bit_mask};"));
        k.emit(format!("or.b32 {my_mask}, {my_mask}, {m_bit};"));
    }

    let p_nonz = k.reg(PtxType::Pred);
    let p_act = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_nonz}, {my_mask}, 0;"));
    k.emit(format!("and.pred {p_act}, {p_e}, {p_nonz};"));
    let ballot = k.reg(PtxType::B32);
    k.emit(format!("vote.sync.ballot.b32 {ballot}, {p_act}, -1;"));
    let lt_mask = k.reg(PtxType::U32);
    let prec = k.reg(PtxType::B32);
    let local_off = k.reg(PtxType::U32);
    let warp_pop = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lt_mask}, {one_u}, {lane};"));
    k.emit(format!("sub.u32 {lt_mask}, {lt_mask}, 1;"));
    k.emit(format!("and.b32 {prec}, {ballot}, {lt_mask};"));
    k.emit(format!("popc.b32 {local_off}, {prec};"));
    k.emit(format!("popc.b32 {warp_pop}, {ballot};"));
    let wcp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wcp}, {wid}, 4, {warp_cnts};"));
    k.emit(format!("@{p_l0} st.shared.u32 [{wcp}], {warp_pop};"));
    k.bar_sync();

    let warp_base = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {warp_base}, 0;"));
    for w in 0..7u32 {
        let p_gw = k.reg(PtxType::Pred);
        let wc = k.reg(PtxType::U32);
        k.emit(format!("setp.gt.u32 {p_gw}, {wid}, {w};"));
        k.emit(format!("ld.shared.u32 {wc}, [{warp_cnts}+{}];", w * 4));
        k.emit(format!("@{p_gw} add.u32 {warp_base}, {warp_base}, {wc};"));
    }

    let l_after_uc = k.label("rc_after_uc");
    k.bra_if_not(p_t0, &l_after_uc);
    {
        let tot_u = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {tot_u}, 0;"));
        for w in 0..8u32 {
            let wc = k.reg(PtxType::U32);
            k.emit(format!("ld.shared.u32 {wc}, [{warp_cnts}+{}];", w * 4));
            k.emit(format!("add.u32 {tot_u}, {tot_u}, {wc};"));
        }
        k.emit(format!("st.global.u32 [{out_uniq_count}], {tot_u};"));
    }
    k.emit_label(&l_after_uc);

    k.bra_if_not(p_act, &l_done);
    let u = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {u}, {warp_base}, {local_off};"));
    let up = k.addr_add_u32_elem(out_uniq_ids, u, 4);
    let omp = k.addr_add_u32_elem(out_tok_mask, u, 4);
    k.emit(format!("st.global.u32 [{up}], {tid};"));
    k.emit(format!("st.global.u32 [{omp}], {my_mask};"));

    let t_idx = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t_idx}, 0;"));
    let l_tw = k.label("rc_tw");
    let l_twe = k.label("rc_twe");
    let p_tw = k.reg(PtxType::Pred);
    k.emit_label(&l_tw);
    k.emit(format!("setp.ge.u32 {p_tw}, {t_idx}, {t_count};"));
    k.bra_if(p_tw, &l_twe);
    let m_shr = k.reg(PtxType::U32);
    let m_bt = k.reg(PtxType::U32);
    let p_bt = k.reg(PtxType::Pred);
    k.emit(format!("shr.u32 {m_shr}, {my_mask}, {t_idx};"));
    k.emit(format!("and.b32 {m_bt}, {m_shr}, 1;"));
    k.emit(format!("setp.ne.u32 {p_bt}, {m_bt}, 0;"));
    let s_off = k.reg(PtxType::U32);
    let swp = k.reg(PtxType::U32);
    let skp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {s_off}, {tid}, 8, {t_idx};"));
    k.emit(format!("mad.lo.u32 {swp}, {s_off}, 4, {w_smem};"));
    k.emit(format!("mad.lo.u32 {skp}, {s_off}, 4, {ks_smem};"));
    let wv = k.reg(PtxType::F32);
    let kv = k.reg(PtxType::U32);
    k.emit(format!("mov.f32 {wv}, 0f00000000;"));
    k.emit(format!("mov.u32 {kv}, 0;"));
    k.emit(format!("@{p_bt} ld.shared.f32 {wv}, [{swp}];"));
    k.emit(format!("@{p_bt} ld.shared.u32 {kv}, [{skp}];"));
    let g_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {g_idx}, {u}, {t_count}, {t_idx};"));
    let gwp = k.addr_add_u32_elem(out_tok_weights, g_idx, 4);
    let gkp = k.addr_add_u32_elem(out_tok_kslots, g_idx, 4);
    k.emit(format!("st.global.f32 [{gwp}], {wv};"));
    k.emit(format!("st.global.u32 [{gkp}], {kv};"));
    k.emit(format!("add.u32 {t_idx}, {t_idx}, 1;"));
    k.bra(&l_tw);
    k.emit_label(&l_twe);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

#[allow(clippy::too_many_arguments)]
fn emit_moe_nvfp4_128k_pass(
    k: &mut PtxKernel,
    pol: PtxReg,
    cols: PtxReg,
    half_cols: PtxReg,
    k_warp: PtxReg,
    kb: PtxReg,
    kb8: PtxReg,
    kblk: PtxReg,
    tig5: PtxReg,
    tig8: PtxReg,
    quad_base: PtxReg,
    p_lo: PtxReg,
    p_hi: PtxReg,
    p_gid_t: PtxReg,
    p_kb0: PtxReg,
    p_kb8: PtxReg,
    p_fast: PtxReg,
    smem_b_base: PtxReg,
    x_sc0: PtxReg,
    x_sc1: PtxReg,
    zeros: [PtxReg; 4],
    wb_lo: PtxReg,
    sb_lo: PtxReg,
    wb_hi: PtxReg,
    sb_hi: PtxReg,
    acc: &mut [PtxReg; 4],
    tag: &str,
) {
    let load_nvfp4_row = |k: &mut PtxKernel, p_row: PtxReg, wb: PtxReg, sb: PtxReg, rtag: &str|
     -> ([PtxReg; 4], PtxReg, PtxReg) {
        let raw = [
            k.reg(PtxType::B32),
            k.reg(PtxType::B32),
            k.reg(PtxType::B32),
            k.reg(PtxType::B32),
        ];
        for r in &raw {
            k.emit(format!("mov.b32 {r}, 0;"));
        }
        let sc16 = k.reg(PtxType::U16);
        k.emit(format!("mov.u16 {sc16}, 0;"));

        let l_tail = k.label(&format!("{rtag}_tl"));
        let l_done = k.label(&format!("{rtag}_dn"));
        let p_f = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_f}, {p_row}, {p_fast};"));
        k.bra_if_not(p_f, &l_tail);
        {
            let wp = k.addr_add_u32_elem(wb, kb, 1);
            let sp = k.addr_add_u32_elem(sb, kblk, 1);
            let fetched = k.ld_global_nc_v4_stream(wp, pol);
            for (dst, src) in raw.iter().zip(fetched.iter()) {
                k.emit(format!("mov.b32 {dst}, {src};"));
            }
            k.emit(format!("ld.global.nc.u16 {sc16}, [{sp}];"));
            k.bra(&l_done);
        }
        k.emit_label(&l_tail);
        {
            let p_h0 = k.reg(PtxType::Pred);
            let p_h1 = k.reg(PtxType::Pred);
            k.emit(format!("and.pred {p_h0}, {p_row}, {p_kb0};"));
            k.emit(format!("and.pred {p_h1}, {p_row}, {p_kb8};"));
            let sc0 = k.reg(PtxType::U32);
            let sc1 = k.reg(PtxType::U32);
            k.emit(format!("mov.u32 {sc0}, 0;"));
            k.emit(format!("mov.u32 {sc1}, 0;"));
            let l_sk0 = k.label(&format!("{rtag}_sk0"));
            let l_sk1 = k.label(&format!("{rtag}_sk1"));
            k.bra_if_not(p_h0, &l_sk0);
            let wp0 = k.addr_add_u32_elem(wb, kb, 1);
            let sp0 = k.addr_add_u32_elem(sb, kblk, 1);
            let f0 = k.ld_global_nc_v2_stream(wp0, pol);
            k.emit(format!("mov.b32 {}, {};", raw[0], f0[0]));
            k.emit(format!("mov.b32 {}, {};", raw[1], f0[1]));
            k.emit(format!("ld.global.nc.u8 {sc0}, [{sp0}];"));
            k.emit_label(&l_sk0);
            k.bra_if_not(p_h1, &l_sk1);
            let wp1 = k.addr_add_u32_elem(wb, kb8, 1);
            let sp1 = k.addr_add_u32_elem(sb, kblk, 1);
            let f1 = k.ld_global_nc_v2_stream(wp1, pol);
            k.emit(format!("mov.b32 {}, {};", raw[2], f1[0]));
            k.emit(format!("mov.b32 {}, {};", raw[3], f1[1]));
            k.emit(format!("ld.global.nc.u8 {sc1}, [{sp1}+1];"));
            k.emit_label(&l_sk1);
            let sc1s = k.reg(PtxType::U32);
            let sc_pk = k.reg(PtxType::U32);
            k.emit(format!("shl.b32 {sc1s}, {sc1}, 8;"));
            k.emit(format!("or.b32 {sc_pk}, {sc0}, {sc1s};"));
            k.emit(format!("cvt.u16.u32 {sc16}, {sc_pk};"));
        }
        k.emit_label(&l_done);
        let (fs0, fs1) = k.e4m3x2_u16_to_f32_pair(sc16);
        (raw, fs0, fs1)
    };

    let (raw_lo, fs_lo0, fs_lo1) = load_nvfp4_row(k, p_lo, wb_lo, sb_lo, &format!("{tag}_lo"));
    let (raw_hi, fs_hi0, fs_hi1) = load_nvfp4_row(k, p_hi, wb_hi, sb_hi, &format!("{tag}_hi"));
    let fs_lo0_b = k.reg(PtxType::B32);
    let fs_lo1_b = k.reg(PtxType::B32);
    let fs_hi0_b = k.reg(PtxType::B32);
    let fs_hi1_b = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {fs_lo0_b}, {fs_lo0};"));
    k.emit(format!("mov.b32 {fs_lo1_b}, {fs_lo1};"));
    k.emit(format!("mov.b32 {fs_hi0_b}, {fs_hi0};"));
    k.emit(format!("mov.b32 {fs_hi1_b}, {fs_hi1};"));
    let _ = (half_cols, tig5);

    let mut slice_c = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for r in &mut slice_c {
        *r = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {r}, 0f00000000;"));
    }

    let l_sub_end = k.label(&format!("{tag}_sub_end"));
    for sub_blk in 0..8usize {
        let src_tig = (sub_blk >> 1) as u32;
        let half32 = sub_blk & 1;
        let k_sub = k.reg(PtxType::U32);
        let p_ksub = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {k_sub}, {k_warp}, {};", (sub_blk as u32) * 16));
        k.emit(format!("setp.ge.u32 {p_ksub}, {k_sub}, {cols};"));
        k.bra_if(p_ksub, &l_sub_end);

        let src_lane = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {src_lane}, {quad_base}, {src_tig};"));

        let w0_lo = k.reg(PtxType::B32);
        let w1_lo = k.reg(PtxType::B32);
        let w0_hi = k.reg(PtxType::B32);
        let w1_hi = k.reg(PtxType::B32);
        k.emit(format!(
            "shfl.sync.idx.b32 {w0_lo}, {}, {src_lane}, 31, -1;",
            raw_lo[half32 * 2]
        ));
        k.emit(format!(
            "shfl.sync.idx.b32 {w1_lo}, {}, {src_lane}, 31, -1;",
            raw_lo[half32 * 2 + 1]
        ));
        k.emit(format!(
            "shfl.sync.idx.b32 {w0_hi}, {}, {src_lane}, 31, -1;",
            raw_hi[half32 * 2]
        ));
        k.emit(format!(
            "shfl.sync.idx.b32 {w1_hi}, {}, {src_lane}, 31, -1;",
            raw_hi[half32 * 2 + 1]
        ));

        let fs_lo_src = if half32 == 0 { fs_lo0_b } else { fs_lo1_b };
        let fs_hi_src = if half32 == 0 { fs_hi0_b } else { fs_hi1_b };
        let fs_lo_b = k.reg(PtxType::B32);
        let fs_hi_b = k.reg(PtxType::B32);
        let fs_lo = k.reg(PtxType::F32);
        let fs_hi = k.reg(PtxType::F32);
        k.emit(format!("shfl.sync.idx.b32 {fs_lo_b}, {fs_lo_src}, {src_lane}, 31, -1;"));
        k.emit(format!("shfl.sync.idx.b32 {fs_hi_b}, {fs_hi_src}, {src_lane}, 31, -1;"));
        k.emit(format!("mov.b32 {fs_lo}, {fs_lo_b};"));
        k.emit(format!("mov.b32 {fs_hi}, {fs_hi_b};"));

        let b_lo0 = k.reg(PtxType::U32);
        let b_lo1 = k.reg(PtxType::U32);
        let b_hi0 = k.reg(PtxType::U32);
        let b_hi1 = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {b_lo0}, {w0_lo}, {tig8};"));
        k.emit(format!("shr.u32 {b_lo1}, {w1_lo}, {tig8};"));
        k.emit(format!("shr.u32 {b_hi0}, {w0_hi}, {tig8};"));
        k.emit(format!("shr.u32 {b_hi1}, {w1_hi}, {tig8};"));
        let a0 = k.e2m1x2_lo_byte_u32_to_f16x2(b_lo0);
        let a2 = k.e2m1x2_lo_byte_u32_to_f16x2(b_lo1);
        let a1 = k.e2m1x2_lo_byte_u32_to_f16x2(b_hi0);
        let a3 = k.e2m1x2_lo_byte_u32_to_f16x2(b_hi1);

        let b0 = k.reg(PtxType::B32);
        let b1 = k.reg(PtxType::B32);
        k.emit(format!("mov.b32 {b0}, 0;"));
        k.emit(format!("mov.b32 {b1}, 0;"));
        let off0 = sub_blk * 32;
        let off1 = off0 + 16;
        k.emit(format!("@{p_gid_t} ld.shared.b32 {b0}, [{smem_b_base}+{off0}];"));
        k.emit(format!("@{p_gid_t} ld.shared.b32 {b1}, [{smem_b_base}+{off1}];"));

        let d_out = [
            k.reg(PtxType::F32),
            k.reg(PtxType::F32),
            k.reg(PtxType::F32),
            k.reg(PtxType::F32),
        ];
        k.mma_m16n8k16_f16_f32([a0, a1, a2, a3], [b0, b1], zeros, d_out);
        k.emit(format!("fma.rn.f32 {}, {}, {fs_lo}, {};", slice_c[0], d_out[0], slice_c[0]));
        k.emit(format!("fma.rn.f32 {}, {}, {fs_lo}, {};", slice_c[1], d_out[1], slice_c[1]));
        k.emit(format!("fma.rn.f32 {}, {}, {fs_hi}, {};", slice_c[2], d_out[2], slice_c[2]));
        k.emit(format!("fma.rn.f32 {}, {}, {fs_hi}, {};", slice_c[3], d_out[3], slice_c[3]));
    }
    k.emit_label(&l_sub_end);

    k.emit(format!("fma.rn.f32 {}, {}, {x_sc0}, {};", acc[0], slice_c[0], acc[0]));
    k.emit(format!("fma.rn.f32 {}, {}, {x_sc1}, {};", acc[1], slice_c[1], acc[1]));
    k.emit(format!("fma.rn.f32 {}, {}, {x_sc0}, {};", acc[2], slice_c[2], acc[2]));
    k.emit(format!("fma.rn.f32 {}, {}, {x_sc1}, {};", acc[3], slice_c[3], acc[3]));
}

/// Deduplicated Tensor Core MMA (`m16n8k16_f16_f32`) MoE gate_up + activation in NVFP4.
/// Grid: `(ceil(inter_dim / 16), max_unique, 1)`, Block: `256`, Static SMEM: `16576 B`.
fn emit_moe_up_nvfp4_mma_body(k: &mut PtxKernel, dedup: bool, with_act_kind: bool) {
    const T_STRIDE: u32 = 16;
    const T_CHUNK: usize = 8;
    const K_SLICE: usize = 1024;
    const K_SMEM_STRIDE: usize = 1032;

    let x = k.param_u64("x");
    let ids_ptr = k.param_u64(if dedup { "uniq_ids" } else { "topk_ids" });
    let tok_mask_p = if dedup { Some(k.param_u64("tok_mask")) } else { None };
    let uniq_count_p = if dedup { Some(k.param_u64("uniq_count_ptr")) } else { None };
    let gate_up_packed = k.param_u64("gate_up_packed");
    let gate_up_scales = k.param_u64("gate_up_scales");
    let gate_scale2 = k.param_u64("gate_scale2");
    let up_scale2 = k.param_u64("up_scale2");
    let out_h = k.param_u64("out_h");
    let t_count_p = if dedup { Some(k.param_u32("t_count")) } else { None };
    let h_dim = k.param_u32("h_dim");
    let inter_dim = k.param_u32("inter_dim");
    let act_kind = with_act_kind.then(|| k.param_u32("act_kind"));

    k.set_maxntid(256);
    // SMEM: 32 B act_gt[0..8] + 64 B x_scale[8][2] + 8 * 1032 * 2 = 16,512 B X_f16[8][1032].
    let smem = k.static_smem_u32(96 + T_CHUNK * K_SMEM_STRIDE * 2);
    let scale_smem = k.reg(PtxType::U32);
    let act_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {scale_smem}, {smem}, 32;"));
    k.emit(format!("add.u32 {act_smem}, {smem}, 96;"));

    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();

    let l_done = k.label("done");
    k.pdl_wait();

    let eid = k.reg(PtxType::U32);
    let rem_mask = k.reg(PtxType::U32);
    if dedup {
        let ucnt_ptr = uniq_count_p.expect("uniq_count_ptr required");
        let mask_ptr = tok_mask_p.expect("tok_mask required");
        let t_count = t_count_p.expect("t_count required");
        let uniq_cnt = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {uniq_cnt}, [{ucnt_ptr}];"));
        let p_u = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_u}, {cid_y}, {uniq_cnt};"));
        k.bra_if(p_u, &l_done);

        let ep = k.addr_add_u32_elem(ids_ptr, cid_y, 4);
        let mp = k.addr_add_u32_elem(mask_ptr, cid_y, 4);
        let raw_mask = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
        k.emit(format!("ld.global.nc.u32 {raw_mask}, [{mp}];"));

        let p_tc_lt32 = k.reg(PtxType::Pred);
        let tc_one = k.reg(PtxType::U32);
        let tc_shl = k.reg(PtxType::U32);
        let tc_valid = k.reg(PtxType::U32);
        let m_masked = k.reg(PtxType::U32);
        k.emit(format!("setp.lt.u32 {p_tc_lt32}, {t_count}, 32;"));
        k.emit(format!("mov.u32 {tc_one}, 1;"));
        k.emit(format!("shl.b32 {tc_shl}, {tc_one}, {t_count};"));
        k.emit(format!("sub.u32 {tc_valid}, {tc_shl}, 1;"));
        k.emit(format!("and.b32 {m_masked}, {raw_mask}, {tc_valid};"));
        k.emit(format!("selp.u32 {rem_mask}, {m_masked}, {raw_mask}, {p_tc_lt32};"));

        let p_rem0 = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_rem0}, {rem_mask}, 0;"));
        k.bra_if(p_rem0, &l_done);
    } else {
        let ep = k.addr_add_u32_elem(ids_ptr, cid_y, 4);
        k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
        k.emit(format!("mov.u32 {rem_mask}, 0;"));
    }

    let two_inter = k.reg(PtxType::U32);
    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    let h_rem31 = k.reg(PtxType::U32);
    let p_cols32 = k.reg(PtxType::Pred);
    k.emit(format!("shl.b32 {two_inter}, {inter_dim}, 1;"));
    k.emit(format!("shr.u32 {half_cols}, {h_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {h_dim}, 4;"));
    k.emit(format!("and.b32 {h_rem31}, {h_dim}, 31;"));
    k.emit(format!("setp.eq.u32 {p_cols32}, {h_rem31}, 0;"));

    let gs2_p = k.addr_add_u32_elem(gate_scale2, eid, 4);
    let us2_p = k.addr_add_u32_elem(up_scale2, eid, 4);
    let g_sc2 = k.reg(PtxType::F32);
    let u_sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {g_sc2}, [{gs2_p}];"));
    k.emit(format!("ld.global.nc.f32 {u_sc2}, [{us2_p}];"));

    let gid = k.reg(PtxType::U32);
    let tig = k.reg(PtxType::U32);
    let quad_base = k.reg(PtxType::U32);
    let tig2 = k.reg(PtxType::U32);
    let tig5 = k.reg(PtxType::U32);
    let tig8 = k.reg(PtxType::U32);
    let col0 = k.reg(PtxType::U32);
    let col1 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {gid}, {lane}, 2;"));
    k.emit(format!("and.b32 {tig}, {lane}, 3;"));
    k.emit(format!("and.b32 {quad_base}, {lane}, 28;"));
    k.emit(format!("shl.b32 {tig2}, {tig}, 1;"));
    k.emit(format!("shl.b32 {tig5}, {tig}, 5;"));
    k.emit(format!("shl.b32 {tig8}, {tig}, 3;"));
    k.emit(format!("mov.u32 {col0}, {tig2};"));
    k.emit(format!("add.u32 {col1}, {col0}, 1;"));

    let row_base = k.reg(PtxType::U32);
    let row_lo = k.reg(PtxType::U32);
    let row_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_base}, {cid_x}, 4;"));
    k.emit(format!("add.u32 {row_lo}, {row_base}, {gid};"));
    k.emit(format!("add.u32 {row_hi}, {row_lo}, 8;"));
    let p_lo = k.reg(PtxType::Pred);
    let p_hi = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_lo}, {row_lo}, {inter_dim};"));
    k.emit(format!("setp.lt.u32 {p_hi}, {row_hi}, {inter_dim};"));

    let make_gu_ptrs = |k: &mut PtxKernel, r_loc: PtxReg| -> (PtxReg, PtxReg, PtxReg, PtxReg) {
        let gr = k.reg(PtxType::U32);
        let ur = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {gr}, {eid}, {two_inter}, {r_loc};"));
        k.emit(format!("add.u32 {ur}, {gr}, {inter_dim};"));
        let ptr_pair = |k: &mut PtxKernel, rr: PtxReg| -> (PtxReg, PtxReg) {
            let wo = k.reg(PtxType::U64);
            let so = k.reg(PtxType::U64);
            let wp = k.reg(PtxType::U64);
            let sp = k.reg(PtxType::U64);
            k.emit(format!("mul.wide.u32 {wo}, {rr}, {half_cols};"));
            k.emit(format!("add.u64 {wp}, {gate_up_packed}, {wo};"));
            k.emit(format!("mul.wide.u32 {so}, {rr}, {blk_cols};"));
            k.emit(format!("add.u64 {sp}, {gate_up_scales}, {so};"));
            (wp, sp)
        };
        let (gw, gs) = ptr_pair(k, gr);
        let (uw, us) = ptr_pair(k, ur);
        (gw, gs, uw, us)
    };
    let (gw_lo, gs_lo, uw_lo, us_lo) = make_gu_ptrs(k, row_lo);
    let (gw_hi, gs_hi, uw_hi, us_hi) = make_gu_ptrs(k, row_hi);

    let smem_b_base = k.reg(PtxType::U32);
    let b_k_start = k.reg(PtxType::U32);
    let b_el = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {b_k_start}, {wid}, 7;"));
    k.emit(format!("add.u32 {b_k_start}, {b_k_start}, {tig2};"));
    k.emit(format!("mad.lo.u32 {b_el}, {gid}, {K_SMEM_STRIDE}, {b_k_start};"));
    k.emit(format!("mad.lo.u32 {smem_b_base}, {b_el}, 2, {act_smem};"));

    let p_tid0 = k.reg(PtxType::Pred);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_tid0}, {tid}, 0;"));
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let c8 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {c8}, 8;"));
    let lk_lane = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lk_lane}, {lane}, 4;"));

    let mut zeros = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for r in &mut zeros {
        *r = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {r}, 0f00000000;"));
    }
    let mut c_gate = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut c_up = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for i in 0..4 {
        c_gate[i] = k.reg(PtxType::F32);
        c_up[i] = k.reg(PtxType::F32);
    }

    let l_pass = k.label("pass");
    k.emit_label(&l_pass);

    let n_act = k.reg(PtxType::U32);
    if dedup {
        let p_rem_end = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_rem_end}, {rem_mask}, 0;"));
        k.bra_if(p_rem_end, &l_done);
        let pass_pop = k.reg(PtxType::U32);
        k.emit(format!("popc.b32 {pass_pop}, {rem_mask};"));
        k.emit(format!("min.u32 {n_act}, {pass_pop}, {T_CHUNK};"));
        for lt in 0..T_CHUNK as u32 {
            let p_has = k.reg(PtxType::Pred);
            k.emit(format!("setp.ne.u32 {p_has}, {rem_mask}, 0;"));
            let rev = k.reg(PtxType::U32);
            let bit_i = k.reg(PtxType::U32);
            k.emit(format!("brev.b32 {rev}, {rem_mask};"));
            k.emit(format!("clz.b32 {bit_i}, {rev};"));
            let p_wgt = k.reg(PtxType::Pred);
            k.emit(format!("and.pred {p_wgt}, {p_tid0}, {p_has};"));
            let ap = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {ap}, {smem}, {};", lt * 4));
            k.emit(format!("@{p_wgt} st.shared.u32 [{ap}], {bit_i};"));
            let rm1 = k.reg(PtxType::U32);
            let cleared = k.reg(PtxType::U32);
            k.emit(format!("sub.u32 {rm1}, {rem_mask}, 1;"));
            k.emit(format!("and.b32 {cleared}, {rem_mask}, {rm1};"));
            k.emit(format!("selp.u32 {rem_mask}, {cleared}, {rem_mask}, {p_has};"));
        }
        k.bar_sync();
    } else {
        k.emit(format!("mov.u32 {n_act}, 1;"));
    }

    let p_gid_t = k.reg(PtxType::Pred);
    let p_col0 = k.reg(PtxType::Pred);
    let p_col1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_gid_t}, {gid}, {n_act};"));
    k.emit(format!("setp.lt.u32 {p_col0}, {col0}, {n_act};"));
    k.emit(format!("setp.lt.u32 {p_col1}, {col1}, {n_act};"));

    for i in 0..4 {
        k.emit(format!("mov.f32 {}, 0f00000000;", c_gate[i]));
        k.emit(format!("mov.f32 {}, 0f00000000;", c_up[i]));
    }

    let k0 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k0}, 0;"));
    let l_ks = k.label("ks_up");
    let l_ks_end = k.label("ks_up_end");
    let p_ks = k.reg(PtxType::Pred);
    k.emit_label(&l_ks);
    k.emit(format!("setp.ge.u32 {p_ks}, {k0}, {h_dim};"));
    k.bra_if(p_ks, &l_ks_end);

    // Parallel staging: warp `wid` (< n_act) stages X[wid, k0..k0+1024] in 2 x 512 subpasses.
    let p_stage = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_stage}, {wid}, {n_act};"));
    let l_lt_end = k.label("lt_up_end");
    k.bra_if_not(p_stage, &l_lt_end);
    {
        let gt = k.reg(PtxType::U32);
        if dedup {
            let gtp = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {gtp}, {wid}, 4, {smem};"));
            k.emit(format!("ld.shared.u32 {gt}, [{gtp}];"));
        } else {
            k.emit(format!("mov.u32 {gt}, 0;"));
        }

        for sub in 0..2u32 {
            let k_sub_base = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {k_sub_base}, {k0}, {};", sub * 512));
            let l_sub_skip = k.label(&format!("moe_up_sub_sk_{sub}"));
            if sub == 1 {
                let p_sub = k.reg(PtxType::Pred);
                k.emit(format!("setp.ge.u32 {p_sub}, {k_sub_base}, {h_dim};"));
                k.bra_if(p_sub, &l_sub_skip);
            }

            let gk = k.reg(PtxType::U32);
            let gk_end = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gk}, {k_sub_base}, {lk_lane};"));
            k.emit(format!("add.u32 {gk_end}, {gk}, 16;"));

            let xvals = k.reg_array(PtxType::F32, 16);
            for &xv in &xvals {
                k.emit(format!("mov.f32 {xv}, 0f00000000;"));
            }
            let p_full16 = k.reg(PtxType::Pred);
            k.emit(format!("setp.le.u32 {p_full16}, {gk_end}, {h_dim};"));
            let l_nf = k.label(&format!("nf_up_{sub}"));
            let l_ld_dn = k.label(&format!("ld_up_dn_{sub}"));
            k.bra_if_not(p_full16, &l_nf);
            {
                let g_off = k.reg(PtxType::U32);
                k.emit(format!("mad.lo.u32 {g_off}, {gt}, {h_dim}, {gk};"));
                let xp0 = k.addr_add_u32_elem(x, g_off, 2);
                let xp1 = k.addr_add_u32_elem(xp0, c8, 2);
                let r_lo = k.ld_global_nc_v4_b32(xp0);
                let r_hi = k.ld_global_nc_v4_b32(xp1);
                for i in 0..4 {
                    let (a, b) = k.bf16x2_to_f32_pair(r_lo[i]);
                    k.emit(format!("mov.f32 {}, {a};", xvals[i * 2]));
                    k.emit(format!("mov.f32 {}, {b};", xvals[i * 2 + 1]));
                    let (cc, dd) = k.bf16x2_to_f32_pair(r_hi[i]);
                    k.emit(format!("mov.f32 {}, {cc};", xvals[8 + i * 2]));
                    k.emit(format!("mov.f32 {}, {dd};", xvals[8 + i * 2 + 1]));
                }
                k.bra(&l_ld_dn);
            }
            k.emit_label(&l_nf);
            for j in 0..16u32 {
                let gk_j = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {gk_j}, {gk}, {j};"));
                let p_in = k.reg(PtxType::Pred);
                k.emit(format!("setp.lt.u32 {p_in}, {gk_j}, {h_dim};"));
                let l_skj = k.label(&format!("skj_up_{sub}_{j}"));
                k.bra_if_not(p_in, &l_skj);
                let ge_j = k.reg(PtxType::U32);
                k.emit(format!("mad.lo.u32 {ge_j}, {gt}, {h_dim}, {gk_j};"));
                let xpj = k.addr_add_u32_elem(x, ge_j, 2);
                let raw_j = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {raw_j}, [{xpj}];"));
                let fv_j = k.bf16_to_f32(raw_j);
                k.emit(format!("mov.f32 {}, {fv_j};", xvals[j as usize]));
                k.emit_label(&l_skj);
            }
            k.emit_label(&l_ld_dn);

            let lmax = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {lmax}, 0f00000000;"));
            for &xv in &xvals {
                let av = k.reg(PtxType::F32);
                k.emit(format!("abs.f32 {av}, {xv};"));
                k.emit(format!("max.f32 {lmax}, {lmax}, {av};"));
            }
            let slice_max = k.warp_reduce_max_f32(lmax);
            let p_sc = k.reg(PtxType::Pred);
            let sc_t = k.reg(PtxType::F32);
            let inv_t = k.reg(PtxType::F32);
            let sr = k.reg(PtxType::F32);
            k.emit(format!("setp.gt.f32 {p_sc}, {slice_max}, 0f44000000;"));
            k.emit(format!("div.rn.f32 {sr}, {slice_max}, 0f44000000;"));
            k.emit(format!("selp.f32 {sc_t}, {sr}, 0f3f800000, {p_sc};"));
            k.emit(format!("div.rn.f32 {inv_t}, 0f3f800000, {sc_t};"));

            let sc_slot = k.reg(PtxType::U32);
            let tsc_ptr = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {sc_slot}, {wid}, 2, {sub};"));
            k.emit(format!("mad.lo.u32 {tsc_ptr}, {sc_slot}, 4, {scale_smem};"));
            k.emit(format!("@{p_l0} st.shared.f32 [{tsc_ptr}], {sc_t};"));

            let mut h2_arr = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
            for i in 0..8 {
                let a = k.reg(PtxType::F32);
                let b = k.reg(PtxType::F32);
                k.emit(format!("mul.f32 {a}, {}, {inv_t};", xvals[i * 2]));
                k.emit(format!("mul.f32 {b}, {}, {inv_t};", xvals[i * 2 + 1]));
                h2_arr[i] = k.f32_pair_to_f16x2(a, b);
            }
            let sx_k = k.reg(PtxType::U32);
            let sx_off = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {sx_k}, {lk_lane}, {};", sub * 512));
            k.emit(format!("mad.lo.u32 {sx_off}, {wid}, {K_SMEM_STRIDE}, {sx_k};"));
            k.emit(format!("mad.lo.u32 {sx_off}, {sx_off}, 2, {act_smem};"));
            k.emit(format!(
                "st.shared.v4.b32 [{sx_off}], {{{}, {}, {}, {}}};",
                h2_arr[0], h2_arr[1], h2_arr[2], h2_arr[3]
            ));
            k.emit(format!(
                "st.shared.v4.b32 [{sx_off}+16], {{{}, {}, {}, {}}};",
                h2_arr[4], h2_arr[5], h2_arr[6], h2_arr[7]
            ));

            if sub == 1 {
                k.emit_label(&l_sub_skip);
            }
        }
    }
    k.emit_label(&l_lt_end);
    k.bar_sync();

    let w_k_off = k.reg(PtxType::U32);
    let k_warp = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_k_off}, {wid}, 7;"));
    k.emit(format!("add.u32 {k_warp}, {k0}, {w_k_off};"));
    let p_kwarp = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_kwarp}, {k_warp}, {h_dim};"));
    let l_after_mma = k.label("after_up_mma");
    k.bra_if(p_kwarp, &l_after_mma);

    let half_id = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half_id}, {wid}, 2;"));
    let x_sc0 = k.reg(PtxType::F32);
    let x_sc1 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {x_sc0}, 0f3f800000;"));
    k.emit(format!("mov.f32 {x_sc1}, 0f3f800000;"));
    let sc_idx0 = k.reg(PtxType::U32);
    let sc_idx1 = k.reg(PtxType::U32);
    let p_xsc0 = k.reg(PtxType::U32);
    let p_xsc1 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sc_idx0}, {col0}, 2, {half_id};"));
    k.emit(format!("mad.lo.u32 {sc_idx1}, {col1}, 2, {half_id};"));
    k.emit(format!("mad.lo.u32 {p_xsc0}, {sc_idx0}, 4, {scale_smem};"));
    k.emit(format!("mad.lo.u32 {p_xsc1}, {sc_idx1}, 4, {scale_smem};"));
    k.emit(format!("@{p_col0} ld.shared.f32 {x_sc0}, [{p_xsc0}];"));
    k.emit(format!("@{p_col1} ld.shared.f32 {x_sc1}, [{p_xsc1}];"));

    let k_lane = k.reg(PtxType::U32);
    let kb = k.reg(PtxType::U32);
    let kb8 = k.reg(PtxType::U32);
    let kblk = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {k_lane}, {k_warp}, {tig5};"));
    k.emit(format!("shr.u32 {kb}, {k_lane}, 1;"));
    k.emit(format!("add.u32 {kb8}, {kb}, 8;"));
    k.emit(format!("shr.u32 {kblk}, {k_lane}, 4;"));

    let p_kb0 = k.reg(PtxType::Pred);
    let p_kb8 = k.reg(PtxType::Pred);
    let kb16 = k.reg(PtxType::U32);
    let p_kb16 = k.reg(PtxType::Pred);
    let p_fast = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_kb0}, {kb}, {half_cols};"));
    k.emit(format!("setp.lt.u32 {p_kb8}, {kb8}, {half_cols};"));
    k.emit(format!("add.u32 {kb16}, {kb}, 16;"));
    k.emit(format!("setp.le.u32 {p_kb16}, {kb16}, {half_cols};"));
    k.emit(format!("and.pred {p_fast}, {p_cols32}, {p_kb16};"));

    emit_moe_nvfp4_128k_pass(
        k, pol, h_dim, half_cols, k_warp, kb, kb8, kblk, tig5, tig8, quad_base, p_lo, p_hi,
        p_gid_t, p_kb0, p_kb8, p_fast, smem_b_base, x_sc0, x_sc1, zeros, gw_lo, gs_lo, gw_hi,
        gs_hi, &mut c_gate, "gate",
    );
    emit_moe_nvfp4_128k_pass(
        k, pol, h_dim, half_cols, k_warp, kb, kb8, kblk, tig5, tig8, quad_base, p_lo, p_hi,
        p_gid_t, p_kb0, p_kb8, p_fast, smem_b_base, x_sc0, x_sc1, zeros, uw_lo, us_lo, uw_hi,
        us_hi, &mut c_up, "up",
    );

    k.emit_label(&l_after_mma);
    k.bar_sync();

    k.emit(format!("add.u32 {k0}, {k0}, {K_SLICE};"));
    k.bra(&l_ks);
    k.emit_label(&l_ks_end);

    // 8-warp Split-K reduction in act_smem (`[0..4096)` gate, `[4096..8192)` up), coalesced BF16 store.
    let st_lo = k.reg(PtxType::U32);
    let w_off = k.reg(PtxType::U32);
    let g_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_off}, {wid}, 9;"));
    k.emit(format!("shl.b32 {g_off}, {gid}, 5;"));
    k.emit(format!("add.u32 {st_lo}, {act_smem}, {w_off};"));
    k.emit(format!("add.u32 {st_lo}, {st_lo}, {g_off};"));
    k.emit(format!("mad.lo.u32 {st_lo}, {col0}, 4, {st_lo};"));
    k.emit(format!("st.shared.v2.f32 [{st_lo}], {{{}, {}}};", c_gate[0], c_gate[1]));
    k.emit(format!("st.shared.v2.f32 [{st_lo}+256], {{{}, {}}};", c_gate[2], c_gate[3]));
    k.emit(format!("st.shared.v2.f32 [{st_lo}+4096], {{{}, {}}};", c_up[0], c_up[1]));
    k.emit(format!("st.shared.v2.f32 [{st_lo}+4352], {{{}, {}}};", c_up[2], c_up[3]));
    k.bar_sync();

    let r_loc = k.reg(PtxType::U32);
    let t_loc = k.reg(PtxType::U32);
    let row_out = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {t_loc}, {tid}, 4;"));
    k.emit(format!("and.b32 {r_loc}, {tid}, 15;"));
    k.emit(format!("add.u32 {row_out}, {row_base}, {r_loc};"));
    let p_row_out = k.reg(PtxType::Pred);
    let p_t_out = k.reg(PtxType::Pred);
    let p_w = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row_out}, {row_out}, {inter_dim};"));
    k.emit(format!("setp.lt.u32 {p_t_out}, {t_loc}, {n_act};"));
    k.emit(format!("and.pred {p_w}, {p_row_out}, {p_t_out};"));

    let l_skip_ep = k.label("sk_up_ep");
    k.bra_if_not(p_w, &l_skip_ep);
    {
        let smem_idx = k.reg(PtxType::U32);
        let base_red = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {smem_idx}, {r_loc}, 8, {t_loc};"));
        k.emit(format!("mad.lo.u32 {base_red}, {smem_idx}, 4, {act_smem};"));
        let sum8 = |k: &mut PtxKernel, off: u32| -> PtxReg {
            let mut vs = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
            for w in 0..8 {
                vs[w] = k.reg(PtxType::F32);
                k.emit(format!(
                    "ld.shared.f32 {}, [{base_red}+{}];",
                    vs[w],
                    off + (w as u32) * 512
                ));
            }
            let s01 = k.reg(PtxType::F32);
            let s23 = k.reg(PtxType::F32);
            let s45 = k.reg(PtxType::F32);
            let s67 = k.reg(PtxType::F32);
            let s03 = k.reg(PtxType::F32);
            let s47 = k.reg(PtxType::F32);
            let d = k.reg(PtxType::F32);
            k.emit(format!("add.f32 {s01}, {}, {};", vs[0], vs[1]));
            k.emit(format!("add.f32 {s23}, {}, {};", vs[2], vs[3]));
            k.emit(format!("add.f32 {s45}, {}, {};", vs[4], vs[5]));
            k.emit(format!("add.f32 {s67}, {}, {};", vs[6], vs[7]));
            k.emit(format!("add.f32 {s03}, {s01}, {s23};"));
            k.emit(format!("add.f32 {s47}, {s45}, {s67};"));
            k.emit(format!("add.f32 {d}, {s03}, {s47};"));
            d
        };
        let dot_g = sum8(k, 0);
        let dot_u = sum8(k, 4096);
        let gs_v = k.reg(PtxType::F32);
        let us_v = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {gs_v}, {dot_g}, {g_sc2};"));
        k.emit(format!("mul.f32 {us_v}, {dot_u}, {u_sc2};"));
        let sg_act = if let Some(ak) = act_kind {
            emit_moe_act_select(k, gs_v, ak)
        } else {
            k.silu_f32(gs_v)
        };
        let sw = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {sw}, {sg_act}, {us_v};"));
        let bf = k.f32_to_bf16(sw);

        let o_el = k.reg(PtxType::U32);
        if dedup {
            let gt_out = k.reg(PtxType::U32);
            let gt_ap = k.reg(PtxType::U32);
            let o_row = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {gt_ap}, {t_loc}, 4, {smem};"));
            k.emit(format!("ld.shared.u32 {gt_out}, [{gt_ap}];"));
            k.emit(format!("mad.lo.u32 {o_row}, {cid_y}, {T_STRIDE}, {gt_out};"));
            k.emit(format!("mad.lo.u32 {o_el}, {o_row}, {inter_dim}, {row_out};"));
        } else {
            k.emit(format!("mad.lo.u32 {o_el}, {cid_y}, {inter_dim}, {row_out};"));
        }
        let op = k.addr_add_u32_elem(out_h, o_el, 2);
        k.emit(format!("st.global.b16 [{op}], {bf};"));
    }
    k.emit_label(&l_skip_ep);

    if dedup {
        let p_more = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_more}, {rem_mask}, 0;"));
        k.bra_if(p_more, &l_done);
        k.bar_sync();
        k.bra(&l_pass);
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Dedicated zero-shuffle T=1 streaming GEMV MoE gate_up + activation in NVFP4.
/// Grid: `(ceil(inter_dim / 8), top_k, 1)`, Block: `256` (8 warps, 1 row/warp), Static SMEM: `8192 B`.
fn emit_moe_up_nvfp4_t1_body(k: &mut PtxKernel, with_act_kind: bool) {
    const K_TILE: u32 = 2048;
    const BLK_STRIDE_B: u32 = 80;

    let x = k.param_u64("x");
    let topk_ids = k.param_u64("topk_ids");
    let gate_up_packed = k.param_u64("gate_up_packed");
    let gate_up_scales = k.param_u64("gate_up_scales");
    let gate_scale2 = k.param_u64("gate_scale2");
    let up_scale2 = k.param_u64("up_scale2");
    let out_h = k.param_u64("out_h");
    let h_dim = k.param_u32("h_dim");
    let inter_dim = k.param_u32("inter_dim");
    let act_kind = with_act_kind.then(|| k.param_u32("act_kind"));

    k.set_maxntid(256);
    // SMEM holds up to 2048 bf16 activations padded at 80 B per 32-element block (zero bank conflicts).
    let smem = k.static_smem_u32(8192);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();

    k.pdl_wait();

    let ep = k.addr_add_u32_elem(topk_ids, cid_y, 4);
    let eid = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
    let gs2_p = k.addr_add_u32_elem(gate_scale2, eid, 4);
    let us2_p = k.addr_add_u32_elem(up_scale2, eid, 4);
    let g_sc2 = k.reg(PtxType::F32);
    let u_sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {g_sc2}, [{gs2_p}];"));
    k.emit(format!("ld.global.nc.f32 {u_sc2}, [{us2_p}];"));

    let two_inter = k.reg(PtxType::U32);
    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    let h_rem31 = k.reg(PtxType::U32);
    let p_cols32 = k.reg(PtxType::Pred);
    k.emit(format!("shl.b32 {two_inter}, {inter_dim}, 1;"));
    k.emit(format!("shr.u32 {half_cols}, {h_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {h_dim}, 4;"));
    k.emit(format!("and.b32 {h_rem31}, {h_dim}, 31;"));
    k.emit(format!("setp.eq.u32 {p_cols32}, {h_rem31}, 0;"));

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid_x}, 8, {wid};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row}, {row}, {inter_dim};"));

    let gr = k.reg(PtxType::U32);
    let ur = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {gr}, {eid}, {two_inter}, {row};"));
    k.emit(format!("add.u32 {ur}, {gr}, {inter_dim};"));
    let ptr_pair = |k: &mut PtxKernel, rr: PtxReg| -> (PtxReg, PtxReg) {
        let wo = k.reg(PtxType::U64);
        let so = k.reg(PtxType::U64);
        let wp = k.reg(PtxType::U64);
        let sp = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {wo}, {rr}, {half_cols};"));
        k.emit(format!("add.u64 {wp}, {gate_up_packed}, {wo};"));
        k.emit(format!("mul.wide.u32 {so}, {rr}, {blk_cols};"));
        k.emit(format!("add.u64 {sp}, {gate_up_scales}, {so};"));
        (wp, sp)
    };
    let (gw_base, gs_base) = ptr_pair(k, gr);
    let (uw_base, us_base) = ptr_pair(k, ur);

    let k_st = k.reg(PtxType::U32);
    let b_st = k.reg(PtxType::U32);
    let h_st = k.reg(PtxType::U32);
    let st_smem = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {k_st}, {tid}, 3;"));
    k.emit(format!("shr.u32 {b_st}, {tid}, 2;"));
    k.emit(format!("and.b32 {h_st}, {tid}, 3;"));
    k.emit(format!("mad.lo.u32 {st_smem}, {b_st}, {BLK_STRIDE_B}, {smem};"));
    k.emit(format!("mad.lo.u32 {st_smem}, {h_st}, 16, {st_smem};"));

    let lane32 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lane32}, {lane}, 5;"));

    let c_gate = k.reg(PtxType::F32);
    let c_up = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {c_gate}, 0f00000000;"));
    k.emit(format!("mov.f32 {c_up}, 0f00000000;"));

    let accum_block16 = |k: &mut PtxKernel,
                         gw0: PtxReg,
                         gw1: PtxReg,
                         uw0: PtxReg,
                         uw1: PtxReg,
                         gs: PtxReg,
                         us: PtxReg,
                         x_sp: PtxReg,
                         smem_off: u32| {
        let blk_g = k.reg(PtxType::F32);
        let blk_u = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {blk_g}, 0f00000000;"));
        k.emit(format!("mov.f32 {blk_u}, 0f00000000;"));
        for (h_i, (g_w, u_w)) in [(gw0, uw0), (gw1, uw1)].into_iter().enumerate() {
            let x_off = smem_off + (h_i as u32) * 16;
            let xv = [
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
            ];
            k.emit(format!(
                "ld.shared.v4.b32 {{{}, {}, {}, {}}}, [{x_sp}+{x_off}];",
                xv[0], xv[1], xv[2], xv[3]
            ));
            let mut xf0 = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
            let mut xf1 = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
            for p in 0..4 {
                let (a, b) = k.bf16x2_to_f32_pair(xv[p]);
                xf0[p] = a;
                xf1[p] = b;
            }
            let gp = k.e2m1x8_to_f16x2x4(g_w);
            for p in 0..4 {
                let (g0, g1) = k.f16x2_to_f32_pair(gp[p]);
                k.emit(format!("fma.rn.f32 {blk_g}, {g0}, {}, {blk_g};", xf0[p]));
                k.emit(format!("fma.rn.f32 {blk_g}, {g1}, {}, {blk_g};", xf1[p]));
            }
            let up_ = k.e2m1x8_to_f16x2x4(u_w);
            for p in 0..4 {
                let (u0, u1) = k.f16x2_to_f32_pair(up_[p]);
                k.emit(format!("fma.rn.f32 {blk_u}, {u0}, {}, {blk_u};", xf0[p]));
                k.emit(format!("fma.rn.f32 {blk_u}, {u1}, {}, {blk_u};", xf1[p]));
            }
        }
        k.emit(format!("fma.rn.f32 {c_gate}, {blk_g}, {gs}, {c_gate};"));
        k.emit(format!("fma.rn.f32 {c_up}, {blk_u}, {us}, {c_up};"));
    };

    let k0 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k0}, 0;"));
    let l_kt = k.label("t1_up_kt");
    let l_kt_end = k.label("t1_up_kt_end");
    let p_kt = k.reg(PtxType::Pred);
    k.emit_label(&l_kt);
    k.emit(format!("setp.ge.u32 {p_kt}, {k0}, {h_dim};"));
    k.bra_if(p_kt, &l_kt_end);

    let rem_k = k.reg(PtxType::U32);
    let tile_len = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {rem_k}, {h_dim}, {k0};"));
    k.emit(format!("min.u32 {tile_len}, {rem_k}, {K_TILE};"));

    let p_st = k.reg(PtxType::Pred);
    let l_st_skip = k.label("t1_up_st_sk");
    k.emit(format!("setp.lt.u32 {p_st}, {k_st}, {tile_len};"));
    k.bra_if_not(p_st, &l_st_skip);
    {
        let gk_st = k.reg(PtxType::U32);
        let ks_end = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gk_st}, {k0}, {k_st};"));
        k.emit(format!("add.u32 {ks_end}, {k_st}, 8;"));
        let p_f8 = k.reg(PtxType::Pred);
        k.emit(format!("setp.le.u32 {p_f8}, {ks_end}, {tile_len};"));
        let l_st_tail = k.label("t1_up_st_tl");
        let l_st_dn = k.label("t1_up_st_dn");
        k.bra_if_not(p_f8, &l_st_tail);
        {
            let xp = k.addr_add_u32_elem(x, gk_st, 2);
            let xv = k.ld_global_nc_v4_b32(xp);
            k.emit(format!(
                "st.shared.v4.b32 [{st_smem}], {{{}, {}, {}, {}}};",
                xv[0], xv[1], xv[2], xv[3]
            ));
            k.bra(&l_st_dn);
        }
        k.emit_label(&l_st_tail);
        for j in 0..8u32 {
            let kj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {kj}, {k_st}, {j};"));
            let p_j = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_j}, {kj}, {tile_len};"));
            let l_skj = k.label(&format!("t1_up_st_j_{j}"));
            k.bra_if_not(p_j, &l_skj);
            let gkj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gkj}, {k0}, {kj};"));
            let xpj = k.addr_add_u32_elem(x, gkj, 2);
            let raw = k.reg(PtxType::U16);
            let spj = k.reg(PtxType::U32);
            k.emit(format!("ld.global.nc.u16 {raw}, [{xpj}];"));
            k.emit(format!("add.u32 {spj}, {st_smem}, {};", j * 2));
            k.emit(format!("st.shared.u16 [{spj}], {raw};"));
            k.emit_label(&l_skj);
        }
        k.emit_label(&l_st_dn);
    }
    k.emit_label(&l_st_skip);
    k.bar_sync();

    let l_skip_comp = k.label("t1_up_sk_comp");
    k.bra_if_not(p_row, &l_skip_comp);
    for sub in 0..2u32 {
        let sub_off = sub * 1024;
        if sub == 1 {
            let p_sub = k.reg(PtxType::Pred);
            k.emit(format!("setp.le.u32 {p_sub}, {tile_len}, {sub_off};"));
            k.bra_if(p_sub, &l_skip_comp);
        }
        let k_loc = k.reg(PtxType::U32);
        let k_loc32 = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {k_loc}, {lane32}, {sub_off};"));
        k.emit(format!("add.u32 {k_loc32}, {k_loc}, 32;"));
        let p_in32 = k.reg(PtxType::Pred);
        let p_fast32 = k.reg(PtxType::Pred);
        k.emit(format!("setp.le.u32 {p_in32}, {k_loc32}, {tile_len};"));
        k.emit(format!("and.pred {p_fast32}, {p_cols32}, {p_in32};"));

        let gk = k.reg(PtxType::U32);
        let kb = k.reg(PtxType::U32);
        let kblk = k.reg(PtxType::U32);
        let blk_idx = k.reg(PtxType::U32);
        let x_sp = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gk}, {k0}, {k_loc};"));
        k.emit(format!("shr.u32 {kb}, {gk}, 1;"));
        k.emit(format!("shr.u32 {kblk}, {gk}, 4;"));
        k.emit(format!("add.u32 {blk_idx}, {lane}, {};", sub * 32));
        k.emit(format!("mad.lo.u32 {x_sp}, {blk_idx}, {BLK_STRIDE_B}, {smem};"));

        let l_slow = k.label(&format!("t1_up_sl_{sub}"));
        let l_sub_dn = k.label(&format!("t1_up_sdn_{sub}"));
        k.bra_if_not(p_fast32, &l_slow);
        {
            let gwp = k.addr_add_u32_elem(gw_base, kb, 1);
            let gsp = k.addr_add_u32_elem(gs_base, kblk, 1);
            let uwp = k.addr_add_u32_elem(uw_base, kb, 1);
            let usp = k.addr_add_u32_elem(us_base, kblk, 1);
            let gw = k.ld_global_nc_v4_stream(gwp, pol);
            let gs16 = k.reg(PtxType::U16);
            k.emit(format!("ld.global.nc.u16 {gs16}, [{gsp}];"));
            let uw = k.ld_global_nc_v4_stream(uwp, pol);
            let us16 = k.reg(PtxType::U16);
            k.emit(format!("ld.global.nc.u16 {us16}, [{usp}];"));
            let (gs0, gs1) = k.e4m3x2_u16_to_f32_pair(gs16);
            let (us0, us1) = k.e4m3x2_u16_to_f32_pair(us16);
            accum_block16(k, gw[0], gw[1], uw[0], uw[1], gs0, us0, x_sp, 0);
            accum_block16(k, gw[2], gw[3], uw[2], uw[3], gs1, us1, x_sp, 32);
            k.bra(&l_sub_dn);
        }
        k.emit_label(&l_slow);
        for b16 in 0..2u32 {
            let k_b = k.reg(PtxType::U32);
            let k_b16 = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {k_b}, {k_loc}, {};", b16 * 16));
            k.emit(format!("add.u32 {k_b16}, {k_b}, 16;"));
            let p_b = k.reg(PtxType::Pred);
            k.emit(format!("setp.le.u32 {p_b}, {k_b16}, {tile_len};"));
            let l_skb = k.label(&format!("t1_up_skb_{sub}_{b16}"));
            k.bra_if_not(p_b, &l_skb);
            let kb_b = k.reg(PtxType::U32);
            let kblk_b = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {kb_b}, {kb}, {};", b16 * 8));
            k.emit(format!("add.u32 {kblk_b}, {kblk}, {b16};"));
            let gwp = k.addr_add_u32_elem(gw_base, kb_b, 1);
            let gsp = k.addr_add_u32_elem(gs_base, kblk_b, 1);
            let uwp = k.addr_add_u32_elem(uw_base, kb_b, 1);
            let usp = k.addr_add_u32_elem(us_base, kblk_b, 1);
            let gw = k.ld_global_nc_v2_stream(gwp, pol);
            let gs_u = k.reg(PtxType::U32);
            let gs16 = k.reg(PtxType::U16);
            k.emit(format!("ld.global.nc.u8 {gs_u}, [{gsp}];"));
            k.emit(format!("cvt.u16.u32 {gs16}, {gs_u};"));
            let uw = k.ld_global_nc_v2_stream(uwp, pol);
            let us_u = k.reg(PtxType::U32);
            let us16 = k.reg(PtxType::U16);
            k.emit(format!("ld.global.nc.u8 {us_u}, [{usp}];"));
            k.emit(format!("cvt.u16.u32 {us16}, {us_u};"));
            let (gs0, _) = k.e4m3x2_u16_to_f32_pair(gs16);
            let (us0, _) = k.e4m3x2_u16_to_f32_pair(us16);
            accum_block16(k, gw[0], gw[1], uw[0], uw[1], gs0, us0, x_sp, b16 * 32);
            k.emit_label(&l_skb);
        }
        k.emit_label(&l_sub_dn);
    }
    k.emit_label(&l_skip_comp);
    k.bar_sync();

    k.emit(format!("add.u32 {k0}, {k0}, {K_TILE};"));
    k.bra(&l_kt);
    k.emit_label(&l_kt_end);

    let sum_g = k.warp_reduce_sum_f32(c_gate);
    let sum_u = k.warp_reduce_sum_f32(c_up);
    let p_l0 = k.reg(PtxType::Pred);
    let p_wr = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    k.emit(format!("and.pred {p_wr}, {p_row}, {p_l0};"));
    let l_done = k.label("t1_up_done");
    k.bra_if_not(p_wr, &l_done);
    {
        let gs_v = k.reg(PtxType::F32);
        let us_v = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {gs_v}, {sum_g}, {g_sc2};"));
        k.emit(format!("mul.f32 {us_v}, {sum_u}, {u_sc2};"));
        let sg_act = if let Some(ak) = act_kind {
            emit_moe_act_select(k, gs_v, ak)
        } else {
            k.silu_f32(gs_v)
        };
        let sw = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {sw}, {sg_act}, {us_v};"));
        let bf = k.f32_to_bf16(sw);
        let o_el = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {o_el}, {cid_y}, {inter_dim}, {row};"));
        let op = k.addr_add_u32_elem(out_h, o_el, 2);
        k.emit(format!("st.global.b16 [{op}], {bf};"));
    }
    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Unified Tensor Core MMA (`m16n8k16_f16_f32`) MoE `down_proj` + route scale in NVFP4.
/// Grid: `(ceil(h_dim / 32), top_k or max_unique, 1)`, Block: `256` (2 row-groups x 4 Split-K warps), Static SMEM: `8384 B`.
fn emit_moe_down_nvfp4_mma_body(k: &mut PtxKernel, dedup: bool) {
    const T_STRIDE: u32 = 16;
    const T_CHUNK: usize = 8;
    const K_SLICE: usize = 512;
    const K_SMEM_STRIDE: usize = 520;

    let moe_h = k.param_u64("moe_h");
    let ids_ptr = k.param_u64(if dedup { "uniq_ids" } else { "topk_ids" });
    let tok_mask_p = if dedup { Some(k.param_u64("tok_mask")) } else { None };
    let weights_ptr = k.param_u64(if dedup { "tok_weights" } else { "topk_weights" });
    let tok_kslots_p = if dedup { Some(k.param_u64("tok_kslots")) } else { None };
    let uniq_count_p = if dedup { Some(k.param_u64("uniq_count_ptr")) } else { None };
    let down_packed = k.param_u64("down_packed");
    let down_scales = k.param_u64("down_scales");
    let down_scale2 = k.param_u64("down_scale2");
    let y_accum = k.param_u64("y_accum");
    let t_count_p = if dedup { Some(k.param_u32("t_count")) } else { None };
    let h_dim = k.param_u32("h_dim");
    let inter_dim = k.param_u32("inter_dim");
    let top_k_p = if dedup { Some(k.param_u32("top_k")) } else { None };

    k.set_maxntid(256);
    // SMEM: 32 B act_gt[0..8] + 32 B x_scale[0..8] + 8 * 520 * 2 = 8,320 B X_f16[8][520].
    let smem = k.static_smem_u32(64 + T_CHUNK * K_SMEM_STRIDE * 2);
    let scale_smem = k.reg(PtxType::U32);
    let act_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {scale_smem}, {smem}, 32;"));
    k.emit(format!("add.u32 {act_smem}, {smem}, 64;"));

    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let half_id = k.reg(PtxType::U32);
    let kw = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half_id}, {wid}, 2;"));
    k.emit(format!("and.b32 {kw}, {wid}, 3;"));

    let l_done = k.label("dn_done");
    k.pdl_wait();

    let eid = k.reg(PtxType::U32);
    let rem_mask = k.reg(PtxType::U32);
    let route_w_t1 = if dedup {
        None
    } else {
        Some(k.reg(PtxType::F32))
    };

    if dedup {
        let ucnt_ptr = uniq_count_p.expect("uniq_count_ptr required");
        let mask_ptr = tok_mask_p.expect("tok_mask required");
        let t_count = t_count_p.expect("t_count required");
        let uniq_cnt = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {uniq_cnt}, [{ucnt_ptr}];"));
        let p_u = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_u}, {cid_y}, {uniq_cnt};"));
        k.bra_if(p_u, &l_done);

        let ep = k.addr_add_u32_elem(ids_ptr, cid_y, 4);
        let mp = k.addr_add_u32_elem(mask_ptr, cid_y, 4);
        let raw_mask = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
        k.emit(format!("ld.global.nc.u32 {raw_mask}, [{mp}];"));

        let p_tc_lt32 = k.reg(PtxType::Pred);
        let tc_one = k.reg(PtxType::U32);
        let tc_shl = k.reg(PtxType::U32);
        let tc_valid = k.reg(PtxType::U32);
        let m_masked = k.reg(PtxType::U32);
        k.emit(format!("setp.lt.u32 {p_tc_lt32}, {t_count}, 32;"));
        k.emit(format!("mov.u32 {tc_one}, 1;"));
        k.emit(format!("shl.b32 {tc_shl}, {tc_one}, {t_count};"));
        k.emit(format!("sub.u32 {tc_valid}, {tc_shl}, 1;"));
        k.emit(format!("and.b32 {m_masked}, {raw_mask}, {tc_valid};"));
        k.emit(format!("selp.u32 {rem_mask}, {m_masked}, {raw_mask}, {p_tc_lt32};"));

        let p_rem0 = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_rem0}, {rem_mask}, 0;"));
        k.bra_if(p_rem0, &l_done);
    } else {
        let ep = k.addr_add_u32_elem(ids_ptr, cid_y, 4);
        let wp_g = k.addr_add_u32_elem(weights_ptr, cid_y, 4);
        let rw = route_w_t1.expect("route_w_t1 required");
        k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
        k.emit(format!("ld.global.nc.f32 {rw}, [{wp_g}];"));
        k.emit(format!("mov.u32 {rem_mask}, 0;"));
    }

    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    let i_rem31 = k.reg(PtxType::U32);
    let p_cols32 = k.reg(PtxType::Pred);
    k.emit(format!("shr.u32 {half_cols}, {inter_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {inter_dim}, 4;"));
    k.emit(format!("and.b32 {i_rem31}, {inter_dim}, 31;"));
    k.emit(format!("setp.eq.u32 {p_cols32}, {i_rem31}, 0;"));

    let s2_p = k.addr_add_u32_elem(down_scale2, eid, 4);
    let sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc2}, [{s2_p}];"));

    let gid = k.reg(PtxType::U32);
    let tig = k.reg(PtxType::U32);
    let quad_base = k.reg(PtxType::U32);
    let tig2 = k.reg(PtxType::U32);
    let tig5 = k.reg(PtxType::U32);
    let tig8 = k.reg(PtxType::U32);
    let col0 = k.reg(PtxType::U32);
    let col1 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {gid}, {lane}, 2;"));
    k.emit(format!("and.b32 {tig}, {lane}, 3;"));
    k.emit(format!("and.b32 {quad_base}, {lane}, 28;"));
    k.emit(format!("shl.b32 {tig2}, {tig}, 1;"));
    k.emit(format!("shl.b32 {tig5}, {tig}, 5;"));
    k.emit(format!("shl.b32 {tig8}, {tig}, 3;"));
    k.emit(format!("mov.u32 {col0}, {tig2};"));
    k.emit(format!("add.u32 {col1}, {col0}, 1;"));

    let row_base = k.reg(PtxType::U32);
    let row_grp_off = k.reg(PtxType::U32);
    let row_grp = k.reg(PtxType::U32);
    let row_lo = k.reg(PtxType::U32);
    let row_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_base}, {cid_x}, 5;"));
    k.emit(format!("shl.b32 {row_grp_off}, {half_id}, 4;"));
    k.emit(format!("add.u32 {row_grp}, {row_base}, {row_grp_off};"));
    k.emit(format!("add.u32 {row_lo}, {row_grp}, {gid};"));
    k.emit(format!("add.u32 {row_hi}, {row_lo}, 8;"));
    let p_lo = k.reg(PtxType::Pred);
    let p_hi = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_lo}, {row_lo}, {h_dim};"));
    k.emit(format!("setp.lt.u32 {p_hi}, {row_hi}, {h_dim};"));

    let make_dn_ptrs = |k: &mut PtxKernel, r_loc: PtxReg| -> (PtxReg, PtxReg) {
        let gr = k.reg(PtxType::U32);
        let wo = k.reg(PtxType::U64);
        let so = k.reg(PtxType::U64);
        let wp = k.reg(PtxType::U64);
        let sp = k.reg(PtxType::U64);
        k.emit(format!("mad.lo.u32 {gr}, {eid}, {h_dim}, {r_loc};"));
        k.emit(format!("mul.wide.u32 {wo}, {gr}, {half_cols};"));
        k.emit(format!("add.u64 {wp}, {down_packed}, {wo};"));
        k.emit(format!("mul.wide.u32 {so}, {gr}, {blk_cols};"));
        k.emit(format!("add.u64 {sp}, {down_scales}, {so};"));
        (wp, sp)
    };
    let (dw_lo, ds_lo) = make_dn_ptrs(k, row_lo);
    let (dw_hi, ds_hi) = make_dn_ptrs(k, row_hi);

    let smem_b_base = k.reg(PtxType::U32);
    let b_k_start = k.reg(PtxType::U32);
    let b_el = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {b_k_start}, {kw}, 7;"));
    k.emit(format!("add.u32 {b_k_start}, {b_k_start}, {tig2};"));
    k.emit(format!("mad.lo.u32 {b_el}, {gid}, {K_SMEM_STRIDE}, {b_k_start};"));
    k.emit(format!("mad.lo.u32 {smem_b_base}, {b_el}, 2, {act_smem};"));

    let p_tid0 = k.reg(PtxType::Pred);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_tid0}, {tid}, 0;"));
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let c8 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {c8}, 8;"));
    let lk_lane = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lk_lane}, {lane}, 4;"));

    let mut zeros = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for r in &mut zeros {
        *r = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {r}, 0f00000000;"));
    }
    let mut c_down = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for r in &mut c_down {
        *r = k.reg(PtxType::F32);
    }

    let l_pass = k.label("dn_pass");
    k.emit_label(&l_pass);

    let n_act = k.reg(PtxType::U32);
    if dedup {
        let p_rem_end = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_rem_end}, {rem_mask}, 0;"));
        k.bra_if(p_rem_end, &l_done);
        let pass_pop = k.reg(PtxType::U32);
        k.emit(format!("popc.b32 {pass_pop}, {rem_mask};"));
        k.emit(format!("min.u32 {n_act}, {pass_pop}, {T_CHUNK};"));
        for lt in 0..T_CHUNK as u32 {
            let p_has = k.reg(PtxType::Pred);
            k.emit(format!("setp.ne.u32 {p_has}, {rem_mask}, 0;"));
            let rev = k.reg(PtxType::U32);
            let bit_i = k.reg(PtxType::U32);
            k.emit(format!("brev.b32 {rev}, {rem_mask};"));
            k.emit(format!("clz.b32 {bit_i}, {rev};"));
            let p_wgt = k.reg(PtxType::Pred);
            k.emit(format!("and.pred {p_wgt}, {p_tid0}, {p_has};"));
            let ap = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {ap}, {smem}, {};", lt * 4));
            k.emit(format!("@{p_wgt} st.shared.u32 [{ap}], {bit_i};"));
            let rm1 = k.reg(PtxType::U32);
            let cleared = k.reg(PtxType::U32);
            k.emit(format!("sub.u32 {rm1}, {rem_mask}, 1;"));
            k.emit(format!("and.b32 {cleared}, {rem_mask}, {rm1};"));
            k.emit(format!("selp.u32 {rem_mask}, {cleared}, {rem_mask}, {p_has};"));
        }
        k.bar_sync();
    } else {
        k.emit(format!("mov.u32 {n_act}, 1;"));
    }

    let p_gid_t = k.reg(PtxType::Pred);
    let p_col0 = k.reg(PtxType::Pred);
    let p_col1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_gid_t}, {gid}, {n_act};"));
    k.emit(format!("setp.lt.u32 {p_col0}, {col0}, {n_act};"));
    k.emit(format!("setp.lt.u32 {p_col1}, {col1}, {n_act};"));

    for r in &c_down {
        k.emit(format!("mov.f32 {r}, 0f00000000;"));
    }

    let k0 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k0}, 0;"));
    let l_ks = k.label("ks_dn");
    let l_ks_end = k.label("ks_dn_end");
    let p_ks = k.reg(PtxType::Pred);
    k.emit_label(&l_ks);
    k.emit(format!("setp.ge.u32 {p_ks}, {k0}, {inter_dim};"));
    k.bra_if(p_ks, &l_ks_end);

    let p_stage = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_stage}, {wid}, {n_act};"));
    let l_lt_end = k.label("lt_dn_end");
    k.bra_if_not(p_stage, &l_lt_end);
    {
        let h_row = k.reg(PtxType::U32);
        if dedup {
            let gtp = k.reg(PtxType::U32);
            let gt = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {gtp}, {wid}, 4, {smem};"));
            k.emit(format!("ld.shared.u32 {gt}, [{gtp}];"));
            k.emit(format!("mad.lo.u32 {h_row}, {cid_y}, {T_STRIDE}, {gt};"));
        } else {
            k.emit(format!("mov.u32 {h_row}, {cid_y};"));
        }
        let gk = k.reg(PtxType::U32);
        let gk_end = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gk}, {k0}, {lk_lane};"));
        k.emit(format!("add.u32 {gk_end}, {gk}, 16;"));

        let xvals = k.reg_array(PtxType::F32, 16);
        for &xv in &xvals {
            k.emit(format!("mov.f32 {xv}, 0f00000000;"));
        }
        let p_full16 = k.reg(PtxType::Pred);
        k.emit(format!("setp.le.u32 {p_full16}, {gk_end}, {inter_dim};"));
        let l_nf = k.label("nf_dn");
        let l_ld_dn = k.label("ld_dn_done");
        k.bra_if_not(p_full16, &l_nf);
        {
            let g_off = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {g_off}, {h_row}, {inter_dim}, {gk};"));
            let xp0 = k.addr_add_u32_elem(moe_h, g_off, 2);
            let xp1 = k.addr_add_u32_elem(xp0, c8, 2);
            let r_lo = k.ld_global_nc_v4_b32(xp0);
            let r_hi = k.ld_global_nc_v4_b32(xp1);
            for i in 0..4 {
                let (a, b) = k.bf16x2_to_f32_pair(r_lo[i]);
                k.emit(format!("mov.f32 {}, {a};", xvals[i * 2]));
                k.emit(format!("mov.f32 {}, {b};", xvals[i * 2 + 1]));
                let (cc, dd) = k.bf16x2_to_f32_pair(r_hi[i]);
                k.emit(format!("mov.f32 {}, {cc};", xvals[8 + i * 2]));
                k.emit(format!("mov.f32 {}, {dd};", xvals[8 + i * 2 + 1]));
            }
            k.bra(&l_ld_dn);
        }
        k.emit_label(&l_nf);
        for j in 0..16u32 {
            let gk_j = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gk_j}, {gk}, {j};"));
            let p_in = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_in}, {gk_j}, {inter_dim};"));
            let l_skj = k.label("skj_dn");
            k.bra_if_not(p_in, &l_skj);
            let ge_j = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {ge_j}, {h_row}, {inter_dim}, {gk_j};"));
            let xpj = k.addr_add_u32_elem(moe_h, ge_j, 2);
            let raw_j = k.reg(PtxType::U16);
            k.emit(format!("ld.global.nc.u16 {raw_j}, [{xpj}];"));
            let fv_j = k.bf16_to_f32(raw_j);
            k.emit(format!("mov.f32 {}, {fv_j};", xvals[j as usize]));
            k.emit_label(&l_skj);
        }
        k.emit_label(&l_ld_dn);

        let lmax = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {lmax}, 0f00000000;"));
        for &xv in &xvals {
            let av = k.reg(PtxType::F32);
            k.emit(format!("abs.f32 {av}, {xv};"));
            k.emit(format!("max.f32 {lmax}, {lmax}, {av};"));
        }
        let slice_max = k.warp_reduce_max_f32(lmax);
        let p_sc = k.reg(PtxType::Pred);
        let sc_t = k.reg(PtxType::F32);
        let inv_t = k.reg(PtxType::F32);
        let sr = k.reg(PtxType::F32);
        k.emit(format!("setp.gt.f32 {p_sc}, {slice_max}, 0f44000000;"));
        k.emit(format!("div.rn.f32 {sr}, {slice_max}, 0f44000000;"));
        k.emit(format!("selp.f32 {sc_t}, {sr}, 0f3f800000, {p_sc};"));
        k.emit(format!("div.rn.f32 {inv_t}, 0f3f800000, {sc_t};"));

        let tsc_ptr = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {tsc_ptr}, {wid}, 4, {scale_smem};"));
        k.emit(format!("@{p_l0} st.shared.f32 [{tsc_ptr}], {sc_t};"));

        let mut h2_arr = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
        for i in 0..8 {
            let a = k.reg(PtxType::F32);
            let b = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {a}, {}, {inv_t};", xvals[i * 2]));
            k.emit(format!("mul.f32 {b}, {}, {inv_t};", xvals[i * 2 + 1]));
            h2_arr[i] = k.f32_pair_to_f16x2(a, b);
        }
        let sx_off = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sx_off}, {wid}, {K_SMEM_STRIDE}, {lk_lane};"));
        k.emit(format!("mad.lo.u32 {sx_off}, {sx_off}, 2, {act_smem};"));
        k.emit(format!(
            "st.shared.v4.b32 [{sx_off}], {{{}, {}, {}, {}}};",
            h2_arr[0], h2_arr[1], h2_arr[2], h2_arr[3]
        ));
        k.emit(format!(
            "st.shared.v4.b32 [{sx_off}+16], {{{}, {}, {}, {}}};",
            h2_arr[4], h2_arr[5], h2_arr[6], h2_arr[7]
        ));
    }
    k.emit_label(&l_lt_end);
    k.bar_sync();

    let w_k_off = k.reg(PtxType::U32);
    let k_warp = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_k_off}, {kw}, 7;"));
    k.emit(format!("add.u32 {k_warp}, {k0}, {w_k_off};"));
    let p_kwarp = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_kwarp}, {k_warp}, {inter_dim};"));
    let l_after_mma = k.label("after_dn_mma");
    k.bra_if(p_kwarp, &l_after_mma);

    let x_sc0 = k.reg(PtxType::F32);
    let x_sc1 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {x_sc0}, 0f3f800000;"));
    k.emit(format!("mov.f32 {x_sc1}, 0f3f800000;"));
    let p_xsc0 = k.reg(PtxType::U32);
    let p_xsc1 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {p_xsc0}, {col0}, 4, {scale_smem};"));
    k.emit(format!("mad.lo.u32 {p_xsc1}, {col1}, 4, {scale_smem};"));
    k.emit(format!("@{p_col0} ld.shared.f32 {x_sc0}, [{p_xsc0}];"));
    k.emit(format!("@{p_col1} ld.shared.f32 {x_sc1}, [{p_xsc1}];"));

    let k_lane = k.reg(PtxType::U32);
    let kb = k.reg(PtxType::U32);
    let kb8 = k.reg(PtxType::U32);
    let kblk = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {k_lane}, {k_warp}, {tig5};"));
    k.emit(format!("shr.u32 {kb}, {k_lane}, 1;"));
    k.emit(format!("add.u32 {kb8}, {kb}, 8;"));
    k.emit(format!("shr.u32 {kblk}, {k_lane}, 4;"));

    let p_kb0 = k.reg(PtxType::Pred);
    let p_kb8 = k.reg(PtxType::Pred);
    let kb16 = k.reg(PtxType::U32);
    let p_kb16 = k.reg(PtxType::Pred);
    let p_fast = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_kb0}, {kb}, {half_cols};"));
    k.emit(format!("setp.lt.u32 {p_kb8}, {kb8}, {half_cols};"));
    k.emit(format!("add.u32 {kb16}, {kb}, 16;"));
    k.emit(format!("setp.le.u32 {p_kb16}, {kb16}, {half_cols};"));
    k.emit(format!("and.pred {p_fast}, {p_cols32}, {p_kb16};"));

    emit_moe_nvfp4_128k_pass(
        k, pol, inter_dim, half_cols, k_warp, kb, kb8, kblk, tig5, tig8, quad_base, p_lo, p_hi,
        p_gid_t, p_kb0, p_kb8, p_fast, smem_b_base, x_sc0, x_sc1, zeros, dw_lo, ds_lo, dw_hi,
        ds_hi, &mut c_down, "down",
    );

    k.emit_label(&l_after_mma);
    k.bar_sync();

    k.emit(format!("add.u32 {k0}, {k0}, {K_SLICE};"));
    k.bra(&l_ks);
    k.emit_label(&l_ks_end);

    // 2 row-groups x 4-warp Split-K reduction in act_smem ([0..4096)), coalesced 32-row f32 store to y_accum.
    let st_lo = k.reg(PtxType::U32);
    let w_off = k.reg(PtxType::U32);
    let g_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_off}, {wid}, 9;"));
    k.emit(format!("shl.b32 {g_off}, {gid}, 5;"));
    k.emit(format!("add.u32 {st_lo}, {act_smem}, {w_off};"));
    k.emit(format!("add.u32 {st_lo}, {st_lo}, {g_off};"));
    k.emit(format!("mad.lo.u32 {st_lo}, {col0}, 4, {st_lo};"));
    k.emit(format!("st.shared.v2.f32 [{st_lo}], {{{}, {}}};", c_down[0], c_down[1]));
    k.emit(format!("st.shared.v2.f32 [{st_lo}+256], {{{}, {}}};", c_down[2], c_down[3]));
    k.bar_sync();

    let r_loc = k.reg(PtxType::U32);
    let t_loc = k.reg(PtxType::U32);
    let row_out = k.reg(PtxType::U32);
    let r_half = k.reg(PtxType::U32);
    let r16 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {t_loc}, {tid}, 5;"));
    k.emit(format!("and.b32 {r_loc}, {tid}, 31;"));
    k.emit(format!("add.u32 {row_out}, {row_base}, {r_loc};"));
    k.emit(format!("shr.u32 {r_half}, {r_loc}, 4;"));
    k.emit(format!("and.b32 {r16}, {r_loc}, 15;"));
    let p_row_out = k.reg(PtxType::Pred);
    let p_t_out = k.reg(PtxType::Pred);
    let p_w = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row_out}, {row_out}, {h_dim};"));
    k.emit(format!("setp.lt.u32 {p_t_out}, {t_loc}, {n_act};"));
    k.emit(format!("and.pred {p_w}, {p_row_out}, {p_t_out};"));

    let l_skip_st = k.label("sk_dn_st");
    k.bra_if_not(p_w, &l_skip_st);
    {
        let smem_idx = k.reg(PtxType::U32);
        let r_half_off = k.reg(PtxType::U32);
        let base_red = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {smem_idx}, {r16}, 8, {t_loc};"));
        k.emit(format!("shl.b32 {r_half_off}, {r_half}, 11;"));
        k.emit(format!("mad.lo.u32 {base_red}, {smem_idx}, 4, {act_smem};"));
        k.emit(format!("add.u32 {base_red}, {base_red}, {r_half_off};"));
        let mut vs = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
        for w in 0..4 {
            vs[w] = k.reg(PtxType::F32);
            k.emit(format!("ld.shared.f32 {}, [{base_red}+{}];", vs[w], (w as u32) * 512));
        }
        let s01 = k.reg(PtxType::F32);
        let s23 = k.reg(PtxType::F32);
        let dot_d = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {s01}, {}, {};", vs[0], vs[1]));
        k.emit(format!("add.f32 {s23}, {}, {};", vs[2], vs[3]));
        k.emit(format!("add.f32 {dot_d}, {s01}, {s23};"));

        if dedup {
            let t_count = t_count_p.expect("t_count required");
            let top_k = top_k_p.expect("top_k required");
            let kslots_ptr = tok_kslots_p.expect("tok_kslots required");
            let gt_ap = k.reg(PtxType::U32);
            let gt_out = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {gt_ap}, {t_loc}, 4, {smem};"));
            k.emit(format!("ld.shared.u32 {gt_out}, [{gt_ap}];"));
            let w_idx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {w_idx}, {cid_y}, {t_count}, {gt_out};"));
            let wp = k.addr_add_u32_elem(weights_ptr, w_idx, 4);
            let kp = k.addr_add_u32_elem(kslots_ptr, w_idx, 4);
            let rw = k.reg(PtxType::F32);
            let k_sl = k.reg(PtxType::U32);
            k.emit(format!("ld.global.nc.f32 {rw}, [{wp}];"));
            k.emit(format!("ld.global.nc.u32 {k_sl}, [{kp}];"));
            let tot_mul = k.reg(PtxType::F32);
            let tot = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {tot_mul}, {sc2}, {rw};"));
            k.emit(format!("mul.f32 {tot}, {dot_d}, {tot_mul};"));
            let y_slot = k.reg(PtxType::U32);
            let y_idx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {y_slot}, {gt_out}, {top_k}, {k_sl};"));
            k.emit(format!("mad.lo.u32 {y_idx}, {y_slot}, {h_dim}, {row_out};"));
            let yp = k.addr_add_u32_elem(y_accum, y_idx, 4);
            k.emit(format!("st.global.f32 [{yp}], {tot};"));
        } else {
            let rw = route_w_t1.expect("route_w_t1 required");
            let tot_mul = k.reg(PtxType::F32);
            let tot = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {tot_mul}, {sc2}, {rw};"));
            k.emit(format!("mul.f32 {tot}, {dot_d}, {tot_mul};"));
            let y_idx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {y_idx}, {cid_y}, {h_dim}, {row_out};"));
            let yp = k.addr_add_u32_elem(y_accum, y_idx, 4);
            k.emit(format!("st.global.f32 [{yp}], {tot};"));
        }
    }
    k.emit_label(&l_skip_st);

    if dedup {
        let p_more = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_more}, {rem_mask}, 0;"));
        k.bra_if(p_more, &l_done);
        k.bar_sync();
        k.bra(&l_pass);
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Dedicated zero-shuffle T=1 half-warp streaming GEMV MoE `down_proj` + route scale in NVFP4.
/// Grid: `(ceil(h_dim / 16), top_k, 1)`, Block: `256` (16 half-warps of 16 lanes, 16 rows/CTA), Static SMEM: `2048 B`.
fn emit_moe_down_combine_nvfp4_t1(k: &mut PtxKernel) {
    const K_TILE: u32 = 512;
    const BLK_STRIDE_B: u32 = 80;

    let moe_h = k.param_u64("moe_h");
    let topk_ids = k.param_u64("topk_ids");
    let topk_weights = k.param_u64("topk_weights");
    let down_packed = k.param_u64("down_packed");
    let down_scales = k.param_u64("down_scales");
    let down_scale2 = k.param_u64("down_scale2");
    let y_accum = k.param_u64("y_accum");
    let h_dim = k.param_u32("h_dim");
    let inter_dim = k.param_u32("inter_dim");

    k.set_maxntid(256);
    // SMEM holds up to 512 bf16 activations (16 * 80 B = 1280 B <= 2048 B, zero bank conflicts).
    let smem = k.static_smem_u32(2048);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let hw = k.reg(PtxType::U32);
    let hlane = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {hw}, {tid}, 4;"));
    k.emit(format!("and.b32 {hlane}, {tid}, 15;"));
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();

    k.pdl_wait();

    let ep = k.addr_add_u32_elem(topk_ids, cid_y, 4);
    let wp_g = k.addr_add_u32_elem(topk_weights, cid_y, 4);
    let eid = k.reg(PtxType::U32);
    let rw = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
    k.emit(format!("ld.global.nc.f32 {rw}, [{wp_g}];"));
    let s2_p = k.addr_add_u32_elem(down_scale2, eid, 4);
    let sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc2}, [{s2_p}];"));
    let tot_mul = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {tot_mul}, {sc2}, {rw};"));

    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    let i_rem31 = k.reg(PtxType::U32);
    let p_cols32 = k.reg(PtxType::Pred);
    k.emit(format!("shr.u32 {half_cols}, {inter_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {inter_dim}, 4;"));
    k.emit(format!("and.b32 {i_rem31}, {inter_dim}, 31;"));
    k.emit(format!("setp.eq.u32 {p_cols32}, {i_rem31}, 0;"));

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid_x}, 16, {hw};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row}, {row}, {h_dim};"));

    let gr = k.reg(PtxType::U32);
    let wo = k.reg(PtxType::U64);
    let so = k.reg(PtxType::U64);
    let dw_base = k.reg(PtxType::U64);
    let ds_base = k.reg(PtxType::U64);
    k.emit(format!("mad.lo.u32 {gr}, {eid}, {h_dim}, {row};"));
    k.emit(format!("mul.wide.u32 {wo}, {gr}, {half_cols};"));
    k.emit(format!("add.u64 {dw_base}, {down_packed}, {wo};"));
    k.emit(format!("mul.wide.u32 {so}, {gr}, {blk_cols};"));
    k.emit(format!("add.u64 {ds_base}, {down_scales}, {so};"));

    let k_st = k.reg(PtxType::U32);
    let b_st = k.reg(PtxType::U32);
    let h_st = k.reg(PtxType::U32);
    let st_smem = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {k_st}, {tid}, 3;"));
    k.emit(format!("shr.u32 {b_st}, {tid}, 2;"));
    k.emit(format!("and.b32 {h_st}, {tid}, 3;"));
    k.emit(format!("mad.lo.u32 {st_smem}, {b_st}, {BLK_STRIDE_B}, {smem};"));
    k.emit(format!("mad.lo.u32 {st_smem}, {h_st}, 16, {st_smem};"));

    let h_base_off = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {h_base_off}, {cid_y}, {inter_dim};"));

    let hlane32 = k.reg(PtxType::U32);
    let x_sp = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {hlane32}, {hlane}, 5;"));
    k.emit(format!("mad.lo.u32 {x_sp}, {hlane}, {BLK_STRIDE_B}, {smem};"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    let accum_dn_blk16 =
        |k: &mut PtxKernel, w0: PtxReg, w1: PtxReg, fs: PtxReg, smem_off: u32| {
            let blk = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {blk}, 0f00000000;"));
            for (h_i, ww) in [w0, w1].into_iter().enumerate() {
                let x_off = smem_off + (h_i as u32) * 16;
                let xv = [
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                ];
                k.emit(format!(
                    "ld.shared.v4.b32 {{{}, {}, {}, {}}}, [{x_sp}+{x_off}];",
                    xv[0], xv[1], xv[2], xv[3]
                ));
                let wp_u = k.e2m1x8_to_f16x2x4(ww);
                for p in 0..4 {
                    let (x0, x1) = k.bf16x2_to_f32_pair(xv[p]);
                    let (w_a, w_b) = k.f16x2_to_f32_pair(wp_u[p]);
                    k.emit(format!("fma.rn.f32 {blk}, {w_a}, {x0}, {blk};"));
                    k.emit(format!("fma.rn.f32 {blk}, {w_b}, {x1}, {blk};"));
                }
            }
            k.emit(format!("fma.rn.f32 {acc}, {blk}, {fs}, {acc};"));
        };

    let k0 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k0}, 0;"));
    let l_kt = k.label("t1_dn_kt");
    let l_kt_end = k.label("t1_dn_kt_end");
    let p_kt = k.reg(PtxType::Pred);
    k.emit_label(&l_kt);
    k.emit(format!("setp.ge.u32 {p_kt}, {k0}, {inter_dim};"));
    k.bra_if(p_kt, &l_kt_end);

    let rem_k = k.reg(PtxType::U32);
    let tile_len = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {rem_k}, {inter_dim}, {k0};"));
    k.emit(format!("min.u32 {tile_len}, {rem_k}, {K_TILE};"));

    let p_st = k.reg(PtxType::Pred);
    let l_st_skip = k.label("t1_dn_st_sk");
    k.emit(format!("setp.lt.u32 {p_st}, {k_st}, {tile_len};"));
    k.bra_if_not(p_st, &l_st_skip);
    {
        let gk_st = k.reg(PtxType::U32);
        let ks_end = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gk_st}, {k0}, {k_st};"));
        k.emit(format!("add.u32 {ks_end}, {k_st}, 8;"));
        let p_f8 = k.reg(PtxType::Pred);
        k.emit(format!("setp.le.u32 {p_f8}, {ks_end}, {tile_len};"));
        let l_st_tail = k.label("t1_dn_st_tl");
        let l_st_dn = k.label("t1_dn_st_dn");
        k.bra_if_not(p_f8, &l_st_tail);
        {
            let h_el = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {h_el}, {h_base_off}, {gk_st};"));
            let xp = k.addr_add_u32_elem(moe_h, h_el, 2);
            let xv = k.ld_global_nc_v4_b32(xp);
            k.emit(format!(
                "st.shared.v4.b32 [{st_smem}], {{{}, {}, {}, {}}};",
                xv[0], xv[1], xv[2], xv[3]
            ));
            k.bra(&l_st_dn);
        }
        k.emit_label(&l_st_tail);
        for j in 0..8u32 {
            let kj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {kj}, {k_st}, {j};"));
            let p_j = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_j}, {kj}, {tile_len};"));
            let l_skj = k.label(&format!("t1_dn_st_j_{j}"));
            k.bra_if_not(p_j, &l_skj);
            let h_el = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {h_el}, {h_base_off}, {k0};"));
            k.emit(format!("add.u32 {h_el}, {h_el}, {kj};"));
            let xpj = k.addr_add_u32_elem(moe_h, h_el, 2);
            let raw = k.reg(PtxType::U16);
            let spj = k.reg(PtxType::U32);
            k.emit(format!("ld.global.nc.u16 {raw}, [{xpj}];"));
            k.emit(format!("add.u32 {spj}, {st_smem}, {};", j * 2));
            k.emit(format!("st.shared.u16 [{spj}], {raw};"));
            k.emit_label(&l_skj);
        }
        k.emit_label(&l_st_dn);
    }
    k.emit_label(&l_st_skip);
    k.bar_sync();

    let hlane32_e = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {hlane32_e}, {hlane32}, 32;"));
    let p_in32 = k.reg(PtxType::Pred);
    let p_f32_tmp = k.reg(PtxType::Pred);
    let p_fast32 = k.reg(PtxType::Pred);
    k.emit(format!("setp.le.u32 {p_in32}, {hlane32_e}, {tile_len};"));
    k.emit(format!("and.pred {p_f32_tmp}, {p_cols32}, {p_in32};"));
    k.emit(format!("and.pred {p_fast32}, {p_row}, {p_f32_tmp};"));

    let gk = k.reg(PtxType::U32);
    let kb = k.reg(PtxType::U32);
    let kblk = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {gk}, {k0}, {hlane32};"));
    k.emit(format!("shr.u32 {kb}, {gk}, 1;"));
    k.emit(format!("shr.u32 {kblk}, {gk}, 4;"));

    let l_slow = k.label("t1_dn_slow");
    let l_comp_dn = k.label("t1_dn_comp_dn");
    k.bra_if_not(p_fast32, &l_slow);
    {
        let dwp = k.addr_add_u32_elem(dw_base, kb, 1);
        let dsp = k.addr_add_u32_elem(ds_base, kblk, 1);
        let dw = k.ld_global_nc_v4_stream(dwp, pol);
        let ds16 = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {ds16}, [{dsp}];"));
        let (fs0, fs1) = k.e4m3x2_u16_to_f32_pair(ds16);
        accum_dn_blk16(k, dw[0], dw[1], fs0, 0);
        accum_dn_blk16(k, dw[2], dw[3], fs1, 32);
        k.bra(&l_comp_dn);
    }
    k.emit_label(&l_slow);
    for b16 in 0..2u32 {
        let kb_loc = k.reg(PtxType::U32);
        let kb_end = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {kb_loc}, {hlane32}, {};", b16 * 16));
        k.emit(format!("add.u32 {kb_end}, {kb_loc}, 16;"));
        let p_in16 = k.reg(PtxType::Pred);
        let p_b = k.reg(PtxType::Pred);
        k.emit(format!("setp.le.u32 {p_in16}, {kb_end}, {tile_len};"));
        k.emit(format!("and.pred {p_b}, {p_row}, {p_in16};"));
        let l_skb = k.label(&format!("t1_dn_skb_{b16}"));
        k.bra_if_not(p_b, &l_skb);
        let kb_b = k.reg(PtxType::U32);
        let kblk_b = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {kb_b}, {kb}, {};", b16 * 8));
        k.emit(format!("add.u32 {kblk_b}, {kblk}, {b16};"));
        let dwp = k.addr_add_u32_elem(dw_base, kb_b, 1);
        let dsp = k.addr_add_u32_elem(ds_base, kblk_b, 1);
        let dw = k.ld_global_nc_v2_stream(dwp, pol);
        let ds_u = k.reg(PtxType::U32);
        let ds16 = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u8 {ds_u}, [{dsp}];"));
        k.emit(format!("cvt.u16.u32 {ds16}, {ds_u};"));
        let (fs0, _) = k.e4m3x2_u16_to_f32_pair(ds16);
        accum_dn_blk16(k, dw[0], dw[1], fs0, b16 * 32);
        k.emit_label(&l_skb);
    }
    k.emit_label(&l_comp_dn);
    k.bar_sync();

    k.emit(format!("add.u32 {k0}, {k0}, {K_TILE};"));
    k.bra(&l_kt);
    k.emit_label(&l_kt_end);

    let dot_d = k.halfwarp_reduce_sum_f32(acc);
    let p_hl0 = k.reg(PtxType::Pred);
    let p_wr = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_hl0}, {hlane}, 0;"));
    k.emit(format!("and.pred {p_wr}, {p_row}, {p_hl0};"));
    let l_done = k.label("t1_dn_done");
    k.bra_if_not(p_wr, &l_done);
    {
        let tot = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {tot}, {dot_d}, {tot_mul};"));
        let y_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {y_idx}, {cid_y}, {h_dim}, {row};"));
        let yp = k.addr_add_u32_elem(y_accum, y_idx, 4);
        k.emit(format!("st.global.f32 [{yp}], {tot};"));
    }
    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Fuses deterministic `sum_{k=0..top_k} y_accum[(t, k, d)]` + `shared_scale * shared_y_bf16`
/// and injects into `R[t, s, d] += inj[t, s] * y_total` without floating-point atomics!
/// Grid: `(ceil(h_dim / 256), t_count, 1)`, Block: `256`.
fn emit_moe_shared_and_gr_finalize(k: &mut PtxKernel) {
    let r = k.param_u64("r");
    let y_accum = k.param_u64("y_accum");
    let shared_y = k.param_u64("shared_y");
    let shared_scale = k.param_u64("shared_scale");
    let inj = k.param_u64("inj");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let s_streams = k.param_u32("s_streams");
    let top_k = k.param_u32("top_k");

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

    let yr = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {yr}, 0f00000000;"));
    let y_base_t = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {y_base_t}, {t_idx}, {top_k};"));
    let p_tk8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_tk8}, {top_k}, 8;"));
    let l_kk_gen = k.label("kk_gen");
    let l_kk_end = k.label("kk_end");
    k.bra_if_not(p_tk8, &l_kk_gen);
    {
        let mut yv = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
        for kk in 0..8u32 {
            let yslot = k.reg(PtxType::U32);
            let yidx = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {yslot}, {y_base_t}, {kk};"));
            k.emit(format!("mad.lo.u32 {yidx}, {yslot}, {h_dim}, {d};"));
            let yp = k.addr_add_u32_elem(y_accum, yidx, 4);
            yv[kk as usize] = k.reg(PtxType::F32);
            k.emit(format!("ld.global.nc.f32 {}, [{yp}];", yv[kk as usize]));
        }
        let s01 = k.reg(PtxType::F32);
        let s23 = k.reg(PtxType::F32);
        let s45 = k.reg(PtxType::F32);
        let s67 = k.reg(PtxType::F32);
        let s03 = k.reg(PtxType::F32);
        let s47 = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {s01}, {}, {};", yv[0], yv[1]));
        k.emit(format!("add.f32 {s23}, {}, {};", yv[2], yv[3]));
        k.emit(format!("add.f32 {s45}, {}, {};", yv[4], yv[5]));
        k.emit(format!("add.f32 {s67}, {}, {};", yv[6], yv[7]));
        k.emit(format!("add.f32 {s03}, {s01}, {s23};"));
        k.emit(format!("add.f32 {s47}, {s45}, {s67};"));
        k.emit(format!("add.f32 {yr}, {s03}, {s47};"));
        k.bra(&l_kk_end);
    }
    k.emit_label(&l_kk_gen);
    let kk = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {kk}, 0;"));
    let l_kk = k.label("kk");
    let p_kk = k.reg(PtxType::Pred);
    k.emit_label(&l_kk);
    k.emit(format!("setp.ge.u32 {p_kk}, {kk}, {top_k};"));
    k.bra_if(p_kk, &l_kk_end);
    let yslot = k.reg(PtxType::U32);
    let yidx = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {yslot}, {y_base_t}, {kk};"));
    k.emit(format!("mad.lo.u32 {yidx}, {yslot}, {h_dim}, {d};"));
    let yp = k.addr_add_u32_elem(y_accum, yidx, 4);
    let yv = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {yv}, [{yp}];"));
    k.emit(format!("add.f32 {yr}, {yr}, {yv};"));
    k.emit(format!("add.u32 {kk}, {kk}, 1;"));
    k.bra(&l_kk);
    k.emit_label(&l_kk_end);

    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {idx}, {t_idx}, {h_dim}, {d};"));
    let sp = k.addr_add_u32_elem(shared_y, idx, 2);
    let sgp = k.addr_add_u32_elem(shared_scale, t_idx, 4);

    let sr = k.reg(PtxType::U16);
    let sg = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.u16 {sr}, [{sp}];"));
    k.emit(format!("ld.global.nc.f32 {sg}, [{sgp}];"));
    let sf = k.bf16_to_f32(sr);
    let total = k.reg(PtxType::F32);
    k.emit(format!("fma.rn.f32 {total}, {sg}, {sf}, {yr};"));

    let s = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {s}, 0;"));
    let l_s = k.label("s");
    let l_s_end = k.label("s_end");
    let p_s = k.reg(PtxType::Pred);
    k.emit_label(&l_s);
    k.emit(format!("setp.ge.u32 {p_s}, {s}, {s_streams};"));
    k.bra_if(p_s, &l_s_end);
    let i_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {i_idx}, {t_idx}, {s_streams}, {s};"));
    let ip = k.addr_add_u32_elem(inj, i_idx, 4);
    let g = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {g}, [{ip}];"));
    let r_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {r_idx}, {i_idx}, {h_dim}, {d};"));
    let rp = k.addr_add_u32_elem(r, r_idx, 2);
    let r_raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.u16 {r_raw}, [{rp}];"));
    let r_f = k.bf16_to_f32(r_raw);
    let r_nxt = k.reg(PtxType::F32);
    k.emit(format!("fma.rn.f32 {r_nxt}, {g}, {total}, {r_f};"));
    let bf = k.f32_to_bf16(r_nxt);
    k.emit(format!("st.global.b16 [{rp}], {bf};"));
    k.emit(format!("add.u32 {s}, {s}, 1;"));
    k.bra(&l_s);
    k.emit_label(&l_s_end);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Fuses `moe_shared_and_gr_finalize` and `gr_norm_grouped`:
/// accumulates `y_accum[t_idx, 0..top_k, d]` + `shared_scale[t_idx] * shared_y[t_idx, d]`,
/// updates `r[cid, d] = fma(inj[cid], total, r[cid, d])`, reduces `sq` in 32 B SMEM,
/// and normalizes in-register to BF16 `xn[cid, d]`.
/// Grid: `(t_count * s_streams, 1, 1)`, Block: `256`.
fn emit_moe_shared_gr_finalize_norm(k: &mut PtxKernel) {
    let r = k.param_u64("r");
    let y_accum = k.param_u64("y_accum");
    let shared_y = k.param_u64("shared_y");
    let shared_scale = k.param_u64("shared_scale");
    let inj = k.param_u64("inj");
    let hc_norm = k.param_u64("hc_norm");
    let xn = k.param_u64("xn");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let s_streams = k.param_u32("s_streams");
    let top_k = k.param_u32("top_k");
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
    k.pdl_wait();

    let t_idx = k.reg(PtxType::U32);
    let s_idx = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {t_idx}, {cid}, {s_streams};"));
    k.emit(format!("rem.u32 {s_idx}, {cid}, {s_streams};"));

    let row_off = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {cid}, {h_dim};"));
    k.emit(format!("shl.b64 {row_off}, {row_off}, 1;"));
    let r_row = k.reg(PtxType::U64);
    let xn_row = k.reg(PtxType::U64);
    k.emit(format!("add.u64 {r_row}, {r}, {row_off};"));
    k.emit(format!("add.u64 {xn_row}, {xn}, {row_off};"));

    let w_off = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off}, {s_idx}, {w_stride};"));
    k.emit(format!("shl.b64 {w_off}, {w_off}, 2;"));
    let w_row = k.reg(PtxType::U64);
    k.emit(format!("add.u64 {w_row}, {hc_norm}, {w_off};"));

    let sgp = k.addr_add_u32_elem(shared_scale, t_idx, 4);
    let sg = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sg}, [{sgp}];"));

    // cid == t_idx * s_streams + s_idx, so inj[t_idx, s_idx] sits at inj[cid].
    let ip = k.addr_add_u32_elem(inj, cid, 4);
    let g = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {g}, [{ip}];"));

    let emit_rms_inv = |k: &mut PtxKernel, sq_val: PtxReg| -> PtxReg {
        let wsum = k.warp_reduce_sum_f32(sq_val);
        let p_l0 = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {wid}, 4, {smem};"));
        k.emit(format!("@{p_l0} st.shared.f32 [{sp}], {wsum};"));
        k.bar_sync();

        let p_w0 = k.reg(PtxType::Pred);
        let p_l8 = k.reg(PtxType::Pred);
        let p_w0_l8 = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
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
        rms_inv
    };

    let sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq}, 0f00000000;"));

    let l_slow = k.label("moe_norm_slow");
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
        let r_nxt = k.reg_array(PtxType::F32, 8);
        for &xr in &r_nxt {
            k.emit(format!("mov.f32 {xr}, 0f00000000;"));
        }

        let l_sk_ld = k.label("f_sk_ld");
        k.bra_if_not(p_in, &l_sk_ld);
        {
            let yr = k.reg_array(PtxType::F32, 8);
            for &vr in &yr {
                k.emit(format!("mov.f32 {vr}, 0f00000000;"));
            }

            let y_base_t = k.reg(PtxType::U32);
            let y_el0 = k.reg(PtxType::U64);
            let d64 = k.reg(PtxType::U64);
            let y_el = k.reg(PtxType::U64);
            let y_b = k.reg(PtxType::U64);
            let y_ptr = k.reg(PtxType::U64);
            let y_step = k.reg(PtxType::U64);
            k.emit(format!("mul.lo.u32 {y_base_t}, {t_idx}, {top_k};"));
            k.emit(format!("mul.wide.u32 {y_el0}, {y_base_t}, {h_dim};"));
            k.emit(format!("cvt.u64.u32 {d64}, {d_fast};"));
            k.emit(format!("add.u64 {y_el}, {y_el0}, {d64};"));
            k.emit(format!("shl.b64 {y_b}, {y_el}, 2;"));
            k.emit(format!("add.u64 {y_ptr}, {y_accum}, {y_b};"));
            k.emit(format!("mul.wide.u32 {y_step}, {h_dim}, 4;"));

            let p_tk8 = k.reg(PtxType::Pred);
            k.emit(format!("setp.eq.u32 {p_tk8}, {top_k}, 8;"));
            let l_kk_gen = k.label("f_kk_gen");
            let l_kk_end = k.label("f_kk_end");
            k.bra_if_not(p_tk8, &l_kk_gen);
            {
                let load_y8 = |k: &mut PtxKernel, ptr: PtxReg| -> Vec<PtxReg> {
                    let v = k.reg_array(PtxType::F32, 8);
                    k.emit(format!(
                        "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{ptr}];",
                        v[0], v[1], v[2], v[3]
                    ));
                    k.emit(format!(
                        "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{ptr}+16];",
                        v[4], v[5], v[6], v[7]
                    ));
                    v
                };
                let sum_pair = |k: &mut PtxKernel, a: &[PtxReg], b: &[PtxReg]| -> Vec<PtxReg> {
                    let out = k.reg_array(PtxType::F32, 8);
                    for i in 0..8usize {
                        k.emit(format!("add.f32 {}, {}, {};", out[i], a[i], b[i]));
                    }
                    out
                };
                // Pairwise tree over top_k=8 caps live F32 vectors while matching binary tree order.
                let y0 = load_y8(k, y_ptr);
                k.emit(format!("add.u64 {y_ptr}, {y_ptr}, {y_step};"));
                let y1 = load_y8(k, y_ptr);
                let s01 = sum_pair(k, &y0, &y1);
                k.emit(format!("add.u64 {y_ptr}, {y_ptr}, {y_step};"));
                let y2 = load_y8(k, y_ptr);
                k.emit(format!("add.u64 {y_ptr}, {y_ptr}, {y_step};"));
                let y3 = load_y8(k, y_ptr);
                let s23 = sum_pair(k, &y2, &y3);
                let s03 = sum_pair(k, &s01, &s23);

                k.emit(format!("add.u64 {y_ptr}, {y_ptr}, {y_step};"));
                let y4 = load_y8(k, y_ptr);
                k.emit(format!("add.u64 {y_ptr}, {y_ptr}, {y_step};"));
                let y5 = load_y8(k, y_ptr);
                let s45 = sum_pair(k, &y4, &y5);
                k.emit(format!("add.u64 {y_ptr}, {y_ptr}, {y_step};"));
                let y6 = load_y8(k, y_ptr);
                k.emit(format!("add.u64 {y_ptr}, {y_ptr}, {y_step};"));
                let y7 = load_y8(k, y_ptr);
                let s67 = sum_pair(k, &y6, &y7);
                let s47 = sum_pair(k, &s45, &s67);

                for i in 0..8usize {
                    k.emit(format!("add.f32 {}, {}, {};", yr[i], s03[i], s47[i]));
                }
                k.bra(&l_kk_end);
            }

            k.emit_label(&l_kk_gen);
            let kk = k.reg(PtxType::U32);
            k.emit(format!("mov.u32 {kk}, 0;"));
            let l_kk = k.label("f_kk");
            let p_kk = k.reg(PtxType::Pred);
            k.emit_label(&l_kk);
            k.emit(format!("setp.ge.u32 {p_kk}, {kk}, {top_k};"));
            k.bra_if(p_kk, &l_kk_end);
            let yv = k.reg_array(PtxType::F32, 8);
            k.emit(format!(
                "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{y_ptr}];",
                yv[0], yv[1], yv[2], yv[3]
            ));
            k.emit(format!(
                "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{y_ptr}+16];",
                yv[4], yv[5], yv[6], yv[7]
            ));
            for i in 0..8usize {
                k.emit(format!("add.f32 {}, {}, {};", yr[i], yr[i], yv[i]));
            }
            k.emit(format!("add.u64 {y_ptr}, {y_ptr}, {y_step};"));
            k.emit(format!("add.u32 {kk}, {kk}, 1;"));
            k.bra(&l_kk);
            k.emit_label(&l_kk_end);

            let sy_el0 = k.reg(PtxType::U64);
            let sy_el = k.reg(PtxType::U64);
            let sy_b = k.reg(PtxType::U64);
            let sy_ptr = k.reg(PtxType::U64);
            k.emit(format!("mul.wide.u32 {sy_el0}, {t_idx}, {h_dim};"));
            k.emit(format!("add.u64 {sy_el}, {sy_el0}, {d64};"));
            k.emit(format!("shl.b64 {sy_b}, {sy_el}, 1;"));
            k.emit(format!("add.u64 {sy_ptr}, {shared_y}, {sy_b};"));
            let sy_v = k.ld_global_nc_v4_b32(sy_ptr);

            let rp = k.addr_add_u32_elem(r_row, d_fast, 2);
            let rv = k.ld_global_v4_b32(rp);
            let mut r_pk = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
            for i in 0..4usize {
                let (sf0, sf1) = k.bf16x2_to_f32_pair(sy_v[i]);
                let (ro0, ro1) = k.bf16x2_to_f32_pair(rv[i]);
                let tot0 = k.reg(PtxType::F32);
                let tot1 = k.reg(PtxType::F32);
                k.emit(format!("fma.rn.f32 {tot0}, {sg}, {sf0}, {};", yr[i * 2]));
                k.emit(format!("fma.rn.f32 {tot1}, {sg}, {sf1}, {};", yr[i * 2 + 1]));
                let rn0 = r_nxt[i * 2];
                let rn1 = r_nxt[i * 2 + 1];
                k.emit(format!("fma.rn.f32 {rn0}, {g}, {tot0}, {ro0};"));
                k.emit(format!("fma.rn.f32 {rn1}, {g}, {tot1}, {ro1};"));
                r_pk[i] = k.f32_pair_to_bf16x2(rn0, rn1);
                k.emit(format!("fma.rn.f32 {sq}, {rn0}, {rn0}, {sq};"));
                k.emit(format!("fma.rn.f32 {sq}, {rn1}, {rn1}, {sq};"));
            }
            k.st_global_v4_b32(rp, r_pk);
        }
        k.emit_label(&l_sk_ld);

        let rms_inv = emit_rms_inv(k, sq);
        k.bra_if_not(p_in, &l_done);

        let wp_lo = k.addr_add_u32_elem(w_row, d_fast, 4);
        let w_regs = k.reg_array(PtxType::F32, 8);
        k.emit(format!(
            "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{wp_lo}];",
            w_regs[0], w_regs[1], w_regs[2], w_regs[3]
        ));
        k.emit(format!(
            "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{wp_lo}+16];",
            w_regs[4], w_regs[5], w_regs[6], w_regs[7]
        ));
        let mut xn_pk = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        for i in 0..4usize {
            let s0 = k.reg(PtxType::F32);
            let s1 = k.reg(PtxType::F32);
            let y0 = k.reg(PtxType::F32);
            let y1 = k.reg(PtxType::F32);
            k.emit(format!("add.f32 {s0}, {}, {add_one};", w_regs[i * 2]));
            k.emit(format!("add.f32 {s1}, {}, {add_one};", w_regs[i * 2 + 1]));
            k.emit(format!("mul.f32 {y0}, {}, {rms_inv};", r_nxt[i * 2]));
            k.emit(format!("mul.f32 {y0}, {y0}, {s0};"));
            k.emit(format!("mul.f32 {y1}, {}, {rms_inv};", r_nxt[i * 2 + 1]));
            k.emit(format!("mul.f32 {y1}, {y1}, {s1};"));
            xn_pk[i] = k.f32_pair_to_bf16x2(y0, y1);
        }
        let xp = k.addr_add_u32_elem(xn_row, d_fast, 2);
        k.st_global_v4_b32(xp, xn_pk);
        k.bra(&l_done);
    }

    k.emit_label(&l_slow);
    {
        let y_base_t = k.reg(PtxType::U32);
        let y_t_off = k.reg(PtxType::U64);
        let y_step = k.reg(PtxType::U64);
        let sy_t_off = k.reg(PtxType::U64);
        k.emit(format!("mul.lo.u32 {y_base_t}, {t_idx}, {top_k};"));
        k.emit(format!("mul.wide.u32 {y_t_off}, {y_base_t}, {h_dim};"));
        k.emit(format!("mul.wide.u32 {y_step}, {h_dim}, 4;"));
        k.emit(format!("mul.wide.u32 {sy_t_off}, {t_idx}, {h_dim};"));

        let d = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {d}, {tid};"));
        let l_p1 = k.label("s_p1");
        let l_p1_end = k.label("s_p1_end");
        let p1 = k.reg(PtxType::Pred);
        k.emit_label(&l_p1);
        k.emit(format!("setp.ge.u32 {p1}, {d}, {h_dim};"));
        k.bra_if(p1, &l_p1_end);

        let d64 = k.reg(PtxType::U64);
        let y_el = k.reg(PtxType::U64);
        let y_b = k.reg(PtxType::U64);
        let y_ptr = k.reg(PtxType::U64);
        k.emit(format!("cvt.u64.u32 {d64}, {d};"));
        k.emit(format!("add.u64 {y_el}, {y_t_off}, {d64};"));
        k.emit(format!("shl.b64 {y_b}, {y_el}, 2;"));
        k.emit(format!("add.u64 {y_ptr}, {y_accum}, {y_b};"));

        let yr = k.reg(PtxType::F32);
        let kk = k.reg(PtxType::U32);
        k.emit(format!("mov.f32 {yr}, 0f00000000;"));
        k.emit(format!("mov.u32 {kk}, 0;"));
        let l_skk = k.label("s_kk");
        let l_skke = k.label("s_kke");
        let p_skk = k.reg(PtxType::Pred);
        k.emit_label(&l_skk);
        k.emit(format!("setp.ge.u32 {p_skk}, {kk}, {top_k};"));
        k.bra_if(p_skk, &l_skke);
        let yv = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {yv}, [{y_ptr}];"));
        k.emit(format!("add.f32 {yr}, {yr}, {yv};"));
        k.emit(format!("add.u64 {y_ptr}, {y_ptr}, {y_step};"));
        k.emit(format!("add.u32 {kk}, {kk}, 1;"));
        k.bra(&l_skk);
        k.emit_label(&l_skke);

        let sy_el = k.reg(PtxType::U64);
        let sy_b = k.reg(PtxType::U64);
        let sy_ptr = k.reg(PtxType::U64);
        k.emit(format!("add.u64 {sy_el}, {sy_t_off}, {d64};"));
        k.emit(format!("shl.b64 {sy_b}, {sy_el}, 1;"));
        k.emit(format!("add.u64 {sy_ptr}, {shared_y}, {sy_b};"));
        let sr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {sr}, [{sy_ptr}];"));
        let sf = k.bf16_to_f32(sr);
        let total = k.reg(PtxType::F32);
        k.emit(format!("fma.rn.f32 {total}, {sg}, {sf}, {yr};"));

        let rp = k.addr_add_u32_elem(r_row, d, 2);
        let r_raw = k.reg(PtxType::U16);
        k.emit(format!("ld.global.u16 {r_raw}, [{rp}];"));
        let r_old = k.bf16_to_f32(r_raw);
        let r_val = k.reg(PtxType::F32);
        k.emit(format!("fma.rn.f32 {r_val}, {g}, {total}, {r_old};"));
        let r_bf = k.f32_to_bf16(r_val);
        k.emit(format!("st.global.b16 [{rp}], {r_bf};"));
        k.emit(format!("fma.rn.f32 {sq}, {r_val}, {r_val}, {sq};"));
        k.emit(format!("add.u32 {d}, {d}, 256;"));
        k.bra(&l_p1);
        k.emit_label(&l_p1_end);

        let rms_inv = emit_rms_inv(k, sq);

        k.emit(format!("mov.u32 {d}, {tid};"));
        let l_p2 = k.label("s_p2");
        let l_p2_end = k.label("s_p2_end");
        let p2 = k.reg(PtxType::Pred);
        k.emit_label(&l_p2);
        k.emit(format!("setp.ge.u32 {p2}, {d}, {h_dim};"));
        k.bra_if(p2, &l_p2_end);

        let rp2 = k.addr_add_u32_elem(r_row, d, 2);
        let wp2 = k.addr_add_u32_elem(w_row, d, 4);
        let xp2 = k.addr_add_u32_elem(xn_row, d, 2);
        let r_raw2 = k.reg(PtxType::U16);
        let w_val = k.reg(PtxType::F32);
        k.emit(format!("ld.global.u16 {r_raw2}, [{rp2}];"));
        k.emit(format!("ld.global.nc.f32 {w_val}, [{wp2}];"));
        let r_f2 = k.bf16_to_f32(r_raw2);
        let s_val = k.reg(PtxType::F32);
        let y_val = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {s_val}, {w_val}, {add_one};"));
        k.emit(format!("mul.f32 {y_val}, {r_f2}, {rms_inv};"));
        k.emit(format!("mul.f32 {y_val}, {y_val}, {s_val};"));
        let y_bf = k.f32_to_bf16(y_val);
        k.emit(format!("st.global.b16 [{xp2}], {y_bf};"));
        k.emit(format!("add.u32 {d}, {d}, 256;"));
        k.bra(&l_p2);
        k.emit_label(&l_p2_end);
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

fn emit_moe_act_select(k: &mut PtxKernel, x: PtxReg, act_kind: PtxReg) -> PtxReg {
    let res = k.reg(PtxType::F32);
    let p_silu = k.reg(PtxType::Pred);
    let p_gtanh = k.reg(PtxType::Pred);
    let l_gtanh = k.label("moe_act_gtanh");
    let l_gexact = k.label("moe_act_gexact");
    let l_done = k.label("moe_act_done");

    k.emit(format!("setp.eq.u32 {p_silu}, {act_kind}, 0;"));
    k.bra_if_not(p_silu, &l_gtanh);
    {
        let v = k.silu_f32(x);
        k.emit(format!("mov.f32 {res}, {v};"));
        k.bra(&l_done);
    }
    k.emit_label(&l_gtanh);
    k.emit(format!("setp.eq.u32 {p_gtanh}, {act_kind}, 1;"));
    k.bra_if_not(p_gtanh, &l_gexact);
    {
        let v = k.gelu_tanh_f32(x);
        k.emit(format!("mov.f32 {res}, {v};"));
        k.bra(&l_done);
    }
    k.emit_label(&l_gexact);
    {
        let v = k.gelu_exact_f32(x);
        k.emit(format!("mov.f32 {res}, {v};"));
    }
    k.emit_label(&l_done);
    res
}

fn emit_moe_up_act_t1_dense(k: &mut PtxKernel, is_fp8: bool) {
    const K_TILE: u32 = 2048;

    let x = k.param_u64("x");
    let topk_ids = k.param_u64("topk_ids");
    let gate_up_w = k.param_u64("gate_up_w");
    let gate_up_scales = is_fp8.then(|| k.param_u64("gate_up_scales"));
    let out_h = k.param_u64("out_h");
    let h_dim = k.param_u32("h_dim");
    let inter_dim = k.param_u32("inter_dim");
    let act_kind = k.param_u32("act_kind");

    k.set_maxntid(256);
    let smem = k.static_smem_u32((K_TILE * 2) as usize);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();

    k.pdl_wait();

    let ep = k.addr_add_u32_elem(topk_ids, cid_y, 4);
    let eid = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));

    let two_inter = k.reg(PtxType::U32);
    let row = k.reg(PtxType::U32);
    let gr = k.reg(PtxType::U32);
    let ur = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {two_inter}, {inter_dim}, 1;"));
    k.emit(format!("mad.lo.u32 {row}, {cid_x}, 8, {wid};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row}, {row}, {inter_dim};"));
    k.emit(format!("mad.lo.u32 {gr}, {eid}, {two_inter}, {row};"));
    k.emit(format!("add.u32 {ur}, {gr}, {inter_dim};"));

    let elem_bytes_shift = if is_fp8 { 0u32 } else { 1u32 };
    let ptr_row = |k: &mut PtxKernel, rr: PtxReg| -> PtxReg {
        let off = k.reg(PtxType::U64);
        let p = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {off}, {rr}, {h_dim};"));
        if elem_bytes_shift > 0 {
            k.emit(format!("shl.b64 {off}, {off}, {elem_bytes_shift};"));
        }
        k.emit(format!("add.u64 {p}, {gate_up_w}, {off};"));
        p
    };
    let gw_base = ptr_row(k, gr);
    let uw_base = ptr_row(k, ur);

    let (g_sc, u_sc) = if let Some(scales) = gate_up_scales {
        let gs = k.reg(PtxType::F32);
        let us = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {gs}, 0f3f800000;"));
        k.emit(format!("mov.f32 {us}, 0f3f800000;"));
        let gsp = k.addr_add_u32_elem(scales, gr, 4);
        let usp = k.addr_add_u32_elem(scales, ur, 4);
        k.emit(format!("@{p_row} ld.global.nc.f32 {gs}, [{gsp}];"));
        k.emit(format!("@{p_row} ld.global.nc.f32 {us}, [{usp}];"));
        (Some(gs), Some(us))
    } else {
        (None, None)
    };

    let vec_elems = if is_fp8 { 16u32 } else { 8u32 };
    let rem_mask_v = vec_elems - 1;
    let h_rem = k.reg(PtxType::U32);
    let p_aligned = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {h_rem}, {h_dim}, {rem_mask_v};"));
    k.emit(format!("setp.eq.u32 {p_aligned}, {h_rem}, 0;"));

    let c_gate = k.reg(PtxType::F32);
    let c_up = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {c_gate}, 0f00000000;"));
    k.emit(format!("mov.f32 {c_up}, 0f00000000;"));

    let k0 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k0}, 0;"));
    let l_kt = k.label("t1_dense_kt");
    let l_kt_end = k.label("t1_dense_kt_end");
    let p_kt = k.reg(PtxType::Pred);
    k.emit_label(&l_kt);
    k.emit(format!("setp.ge.u32 {p_kt}, {k0}, {h_dim};"));
    k.bra_if(p_kt, &l_kt_end);

    let rem_k = k.reg(PtxType::U32);
    let tile_len = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {rem_k}, {h_dim}, {k0};"));
    k.emit(format!("min.u32 {tile_len}, {rem_k}, {K_TILE};"));

    let c_st = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {c_st}, {tid};"));
    let l_st = k.label("t1_dense_st");
    let l_ste = k.label("t1_dense_ste");
    let p_st = k.reg(PtxType::Pred);
    k.emit_label(&l_st);
    k.emit(format!("setp.ge.u32 {p_st}, {c_st}, {tile_len};"));
    k.bra_if(p_st, &l_ste);
    let gk_st = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {gk_st}, {k0}, {c_st};"));
    let xp = k.addr_add_u32_elem(x, gk_st, 2);
    let xraw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xraw}, [{xp}];"));
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {c_st}, 2, {smem};"));
    k.emit(format!("st.shared.u16 [{sp}], {xraw};"));
    k.emit(format!("add.u32 {c_st}, {c_st}, 256;"));
    k.bra(&l_st);
    k.emit_label(&l_ste);
    k.bar_sync();

    let l_skip_comp = k.label("t1_dense_skc");
    k.bra_if_not(p_row, &l_skip_comp);
    {
        let k_loc = k.reg(PtxType::U32);
        k.emit(format!("mul.lo.u32 {k_loc}, {lane}, {vec_elems};"));
        let l_kl = k.label("t1_dense_kl");
        let l_kle = k.label("t1_dense_kle");
        let p_kl = k.reg(PtxType::Pred);
        k.emit_label(&l_kl);
        k.emit(format!("setp.ge.u32 {p_kl}, {k_loc}, {tile_len};"));
        k.bra_if(p_kl, &l_kle);

        let k_end = k.reg(PtxType::U32);
        let p_end = k.reg(PtxType::Pred);
        let p_fast = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {k_end}, {k_loc}, {vec_elems};"));
        k.emit(format!("setp.le.u32 {p_end}, {k_end}, {tile_len};"));
        k.emit(format!("and.pred {p_fast}, {p_aligned}, {p_end};"));

        let gk = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gk}, {k0}, {k_loc};"));
        let sx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sx}, {k_loc}, 2, {smem};"));

        let l_slow = k.label("t1_dense_sl");
        let l_next = k.label("t1_dense_nx");
        k.bra_if_not(p_fast, &l_slow);
        if is_fp8 {
            let gwp = k.addr_add_u32_elem(gw_base, gk, 1);
            let uwp = k.addr_add_u32_elem(uw_base, gk, 1);
            let gw = k.ld_global_nc_v4_stream(gwp, pol);
            let uw = k.ld_global_nc_v4_stream(uwp, pol);
            for ch in 0..2usize {
                let x_off = ch * 16;
                let xv = [
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                ];
                k.emit(format!(
                    "ld.shared.v4.b32 {{{}, {}, {}, {}}}, [{sx}+{x_off}];",
                    xv[0], xv[1], xv[2], xv[3]
                ));
                for w_i in 0..2usize {
                    let g4 = k.e4m3x4_to_f32x4(gw[ch * 2 + w_i]);
                    let u4 = k.e4m3x4_to_f32x4(uw[ch * 2 + w_i]);
                    let (x0, x1) = k.bf16x2_to_f32_pair(xv[w_i * 2]);
                    let (x2, x3) = k.bf16x2_to_f32_pair(xv[w_i * 2 + 1]);
                    let xs = [x0, x1, x2, x3];
                    for s in 0..4usize {
                        k.emit(format!("fma.rn.f32 {c_gate}, {}, {}, {c_gate};", g4[s], xs[s]));
                        k.emit(format!("fma.rn.f32 {c_up}, {}, {}, {c_up};", u4[s], xs[s]));
                    }
                }
            }
        } else {
            let xv = [
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
            ];
            k.emit(format!(
                "ld.shared.v4.b32 {{{}, {}, {}, {}}}, [{sx}];",
                xv[0], xv[1], xv[2], xv[3]
            ));
            let gwp = k.addr_add_u32_elem(gw_base, gk, 2);
            let uwp = k.addr_add_u32_elem(uw_base, gk, 2);
            let gw = k.ld_global_nc_v4_stream(gwp, pol);
            let uw = k.ld_global_nc_v4_stream(uwp, pol);
            for p in 0..4usize {
                let (x0, x1) = k.bf16x2_to_f32_pair(xv[p]);
                let (g0, g1) = k.bf16x2_to_f32_pair(gw[p]);
                let (u0, u1) = k.bf16x2_to_f32_pair(uw[p]);
                k.emit(format!("fma.rn.f32 {c_gate}, {g0}, {x0}, {c_gate};"));
                k.emit(format!("fma.rn.f32 {c_gate}, {g1}, {x1}, {c_gate};"));
                k.emit(format!("fma.rn.f32 {c_up}, {u0}, {x0}, {c_up};"));
                k.emit(format!("fma.rn.f32 {c_up}, {u1}, {x1}, {c_up};"));
            }
        }
        k.bra(&l_next);

        k.emit_label(&l_slow);
        for j in 0..vec_elems {
            let kj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {kj}, {k_loc}, {j};"));
            let p_j = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_j}, {kj}, {tile_len};"));
            k.bra_if_not(p_j, &l_next);
            let gkj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gkj}, {k0}, {kj};"));
            let x_raw = k.reg(PtxType::U16);
            k.emit(format!("ld.shared.u16 {x_raw}, [{sx}+{}];", j * 2));
            let xf = k.bf16_to_f32(x_raw);
            let (gf, uf) = if is_fp8 {
                let gp = k.addr_add_u32_elem(gw_base, gkj, 1);
                let up = k.addr_add_u32_elem(uw_base, gkj, 1);
                let gb = k.reg(PtxType::U32);
                let ub = k.reg(PtxType::U32);
                k.emit(format!("ld.global.nc.u8 {gb}, [{gp}];"));
                k.emit(format!("ld.global.nc.u8 {ub}, [{up}];"));
                (k.e4m3_to_f32_exact(gb), k.e4m3_to_f32_exact(ub))
            } else {
                let gp = k.addr_add_u32_elem(gw_base, gkj, 2);
                let up = k.addr_add_u32_elem(uw_base, gkj, 2);
                let gr_u = k.reg(PtxType::U16);
                let ur_u = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {gr_u}, [{gp}];"));
                k.emit(format!("ld.global.nc.u16 {ur_u}, [{up}];"));
                (k.bf16_to_f32(gr_u), k.bf16_to_f32(ur_u))
            };
            k.emit(format!("fma.rn.f32 {c_gate}, {gf}, {xf}, {c_gate};"));
            k.emit(format!("fma.rn.f32 {c_up}, {uf}, {xf}, {c_up};"));
        }

        k.emit_label(&l_next);
        k.emit(format!("add.u32 {k_loc}, {k_loc}, {};", vec_elems * 32));
        k.bra(&l_kl);
        k.emit_label(&l_kle);
    }
    k.emit_label(&l_skip_comp);
    k.bar_sync();

    k.emit(format!("add.u32 {k0}, {k0}, {K_TILE};"));
    k.bra(&l_kt);
    k.emit_label(&l_kt_end);

    let sum_g = k.warp_reduce_sum_f32(c_gate);
    let sum_u = k.warp_reduce_sum_f32(c_up);
    let p_l0 = k.reg(PtxType::Pred);
    let p_wr = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    k.emit(format!("and.pred {p_wr}, {p_row}, {p_l0};"));
    let l_done = k.label("t1_dense_done");
    k.bra_if_not(p_wr, &l_done);
    {
        let (gs_v, us_v) = if let (Some(gs), Some(us)) = (g_sc, u_sc) {
            let gv = k.reg(PtxType::F32);
            let uv = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {gv}, {sum_g}, {gs};"));
            k.emit(format!("mul.f32 {uv}, {sum_u}, {us};"));
            (gv, uv)
        } else {
            (sum_g, sum_u)
        };
        let act_v = emit_moe_act_select(k, gs_v, act_kind);
        let sw = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {sw}, {act_v}, {us_v};"));
        let bf = k.f32_to_bf16(sw);
        let o_el = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {o_el}, {cid_y}, {inter_dim}, {row};"));
        let op = k.addr_add_u32_elem(out_h, o_el, 2);
        k.emit(format!("st.global.b16 [{op}], {bf};"));
    }
    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

fn emit_moe_up_act_dedup_dense(k: &mut PtxKernel, is_fp8: bool) {
    const T_STRIDE: u32 = 16;
    const T_CHUNK: usize = 8;
    const K_SLICE: u32 = 512;
    const K_SMEM_STRIDE: u32 = 520;

    let x = k.param_u64("x");
    let uniq_ids = k.param_u64("uniq_ids");
    let tok_mask = k.param_u64("tok_mask");
    let uniq_count_ptr = k.param_u64("uniq_count_ptr");
    let gate_up_w = k.param_u64("gate_up_w");
    let gate_up_scales = is_fp8.then(|| k.param_u64("gate_up_scales"));
    let out_h = k.param_u64("out_h");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let inter_dim = k.param_u32("inter_dim");
    let act_kind = k.param_u32("act_kind");

    k.set_maxntid(256);
    // SMEM: 32 B gt_out[0..8] + 8 * 520 * 2 = 8,320 B -> 8,352 B total.
    let smem = k.static_smem_u32(32 + T_CHUNK * (K_SMEM_STRIDE as usize) * 2);
    let act_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {act_smem}, {smem}, 32;"));

    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();

    let l_done = k.label("ded_up_done");
    k.pdl_wait();

    let uniq_cnt = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {uniq_cnt}, [{uniq_count_ptr}];"));
    let p_u = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_u}, {cid_y}, {uniq_cnt};"));
    k.bra_if(p_u, &l_done);

    let ep = k.addr_add_u32_elem(uniq_ids, cid_y, 4);
    let mp = k.addr_add_u32_elem(tok_mask, cid_y, 4);
    let eid = k.reg(PtxType::U32);
    let raw_mask = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
    k.emit(format!("ld.global.nc.u32 {raw_mask}, [{mp}];"));

    let p_tc_lt32 = k.reg(PtxType::Pred);
    let tc_one = k.reg(PtxType::U32);
    let tc_shl = k.reg(PtxType::U32);
    let tc_valid = k.reg(PtxType::U32);
    let m_masked = k.reg(PtxType::U32);
    let rem_mask = k.reg(PtxType::U32);
    k.emit(format!("setp.lt.u32 {p_tc_lt32}, {t_count}, 32;"));
    k.emit(format!("mov.u32 {tc_one}, 1;"));
    k.emit(format!("shl.b32 {tc_shl}, {tc_one}, {t_count};"));
    k.emit(format!("sub.u32 {tc_valid}, {tc_shl}, 1;"));
    k.emit(format!("and.b32 {m_masked}, {raw_mask}, {tc_valid};"));
    k.emit(format!("selp.u32 {rem_mask}, {m_masked}, {raw_mask}, {p_tc_lt32};"));
    let p_rem0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_rem0}, {rem_mask}, 0;"));
    k.bra_if(p_rem0, &l_done);

    let two_inter = k.reg(PtxType::U32);
    let row = k.reg(PtxType::U32);
    let gr = k.reg(PtxType::U32);
    let ur = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {two_inter}, {inter_dim}, 1;"));
    k.emit(format!("mad.lo.u32 {row}, {cid_x}, 8, {wid};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row}, {row}, {inter_dim};"));
    k.emit(format!("mad.lo.u32 {gr}, {eid}, {two_inter}, {row};"));
    k.emit(format!("add.u32 {ur}, {gr}, {inter_dim};"));

    let elem_bytes_shift = if is_fp8 { 0u32 } else { 1u32 };
    let ptr_row = |k: &mut PtxKernel, rr: PtxReg| -> PtxReg {
        let off = k.reg(PtxType::U64);
        let p = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {off}, {rr}, {h_dim};"));
        if elem_bytes_shift > 0 {
            k.emit(format!("shl.b64 {off}, {off}, {elem_bytes_shift};"));
        }
        k.emit(format!("add.u64 {p}, {gate_up_w}, {off};"));
        p
    };
    let gw_base = ptr_row(k, gr);
    let uw_base = ptr_row(k, ur);

    let (g_sc, u_sc) = if let Some(scales) = gate_up_scales {
        let gs = k.reg(PtxType::F32);
        let us = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {gs}, 0f3f800000;"));
        k.emit(format!("mov.f32 {us}, 0f3f800000;"));
        let gsp = k.addr_add_u32_elem(scales, gr, 4);
        let usp = k.addr_add_u32_elem(scales, ur, 4);
        k.emit(format!("@{p_row} ld.global.nc.f32 {gs}, [{gsp}];"));
        k.emit(format!("@{p_row} ld.global.nc.f32 {us}, [{usp}];"));
        (Some(gs), Some(us))
    } else {
        (None, None)
    };

    let p_tid0 = k.reg(PtxType::Pred);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_tid0}, {tid}, 0;"));
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));

    let h_rem7 = k.reg(PtxType::U32);
    let p_h8 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {h_rem7}, {h_dim}, 7;"));
    k.emit(format!("setp.eq.u32 {p_h8}, {h_rem7}, 0;"));
    let vec_elems = if is_fp8 { 16u32 } else { 8u32 };
    let h_rem_v = k.reg(PtxType::U32);
    let p_w_aligned = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {h_rem_v}, {h_dim}, {};", vec_elems - 1));
    k.emit(format!("setp.eq.u32 {p_w_aligned}, {h_rem_v}, 0;"));

    let lane16 = k.reg(PtxType::U32);
    let c8 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lane16}, {lane}, 4;"));
    k.emit(format!("mov.u32 {c8}, 8;"));

    let mut c_gate = [PtxReg { id: 0, ty: PtxType::F32 }; T_CHUNK];
    let mut c_up = [PtxReg { id: 0, ty: PtxType::F32 }; T_CHUNK];
    for t in 0..T_CHUNK {
        c_gate[t] = k.reg(PtxType::F32);
        c_up[t] = k.reg(PtxType::F32);
    }

    let l_pass = k.label("ded_up_pass");
    k.emit_label(&l_pass);

    let p_rem_end = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_rem_end}, {rem_mask}, 0;"));
    k.bra_if(p_rem_end, &l_done);

    let pass_pop = k.reg(PtxType::U32);
    let n_act = k.reg(PtxType::U32);
    k.emit(format!("popc.b32 {pass_pop}, {rem_mask};"));
    k.emit(format!("min.u32 {n_act}, {pass_pop}, {};", T_CHUNK as u32));
    for lt in 0..T_CHUNK as u32 {
        let p_has = k.reg(PtxType::Pred);
        k.emit(format!("setp.ne.u32 {p_has}, {rem_mask}, 0;"));
        let rev = k.reg(PtxType::U32);
        let bit_i = k.reg(PtxType::U32);
        k.emit(format!("brev.b32 {rev}, {rem_mask};"));
        k.emit(format!("clz.b32 {bit_i}, {rev};"));
        let p_wgt = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_wgt}, {p_tid0}, {p_has};"));
        let ap = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {ap}, {smem}, {};", lt * 4));
        k.emit(format!("@{p_wgt} st.shared.u32 [{ap}], {bit_i};"));
        let rm1 = k.reg(PtxType::U32);
        let cleared = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {rm1}, {rem_mask}, 1;"));
        k.emit(format!("and.b32 {cleared}, {rem_mask}, {rm1};"));
        k.emit(format!("selp.u32 {rem_mask}, {cleared}, {rem_mask}, {p_has};"));
    }
    k.bar_sync();

    for t in 0..T_CHUNK {
        k.emit(format!("mov.f32 {}, 0f00000000;", c_gate[t]));
        k.emit(format!("mov.f32 {}, 0f00000000;", c_up[t]));
    }

    let k0 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k0}, 0;"));
    let l_ks = k.label("ded_up_ks");
    let l_ks_end = k.label("ded_up_kse");
    let p_ks = k.reg(PtxType::Pred);
    k.emit_label(&l_ks);
    k.emit(format!("setp.ge.u32 {p_ks}, {k0}, {h_dim};"));
    k.bra_if(p_ks, &l_ks_end);

    // Stage 512 BF16 activations for wid < n_act; zero inactive slots so compute has zero per-t branches.
    let sx_st = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sx_st}, {wid}, {K_SMEM_STRIDE}, {lane16};"));
    k.emit(format!("mad.lo.u32 {sx_st}, {sx_st}, 2, {act_smem};"));

    let p_stage = k.reg(PtxType::Pred);
    let l_st_zero = k.label("ded_up_stz");
    let l_st_done = k.label("ded_up_stdn");
    k.emit(format!("setp.lt.u32 {p_stage}, {wid}, {n_act};"));
    k.bra_if_not(p_stage, &l_st_zero);
    {
        let gtp = k.reg(PtxType::U32);
        let gt = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {gtp}, {wid}, 4, {smem};"));
        k.emit(format!("ld.shared.u32 {gt}, [{gtp}];"));

        let gk = k.reg(PtxType::U32);
        let gk_end = k.reg(PtxType::U32);
        let p_in16 = k.reg(PtxType::Pred);
        let p_fx = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {gk}, {k0}, {lane16};"));
        k.emit(format!("add.u32 {gk_end}, {gk}, 16;"));
        k.emit(format!("setp.le.u32 {p_in16}, {gk_end}, {h_dim};"));
        k.emit(format!("and.pred {p_fx}, {p_h8}, {p_in16};"));
        let l_st_tail = k.label("ded_up_sttl");
        k.bra_if_not(p_fx, &l_st_tail);
        {
            let g_off = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {g_off}, {gt}, {h_dim}, {gk};"));
            let xp0 = k.addr_add_u32_elem(x, g_off, 2);
            let xp1 = k.addr_add_u32_elem(xp0, c8, 2);
            let r0 = k.ld_global_nc_v4_b32(xp0);
            let r1 = k.ld_global_nc_v4_b32(xp1);
            k.emit(format!(
                "st.shared.v4.b32 [{sx_st}], {{{}, {}, {}, {}}};",
                r0[0], r0[1], r0[2], r0[3]
            ));
            k.emit(format!(
                "st.shared.v4.b32 [{sx_st}+16], {{{}, {}, {}, {}}};",
                r1[0], r1[1], r1[2], r1[3]
            ));
            k.bra(&l_st_done);
        }
        k.emit_label(&l_st_tail);
        for j in 0..16u32 {
            let gkj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gkj}, {gk}, {j};"));
            let p_j = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_j}, {gkj}, {h_dim};"));
            let raw_j = k.reg(PtxType::U16);
            k.emit(format!("mov.u16 {raw_j}, 0;"));
            let l_skj = k.label("ded_up_stskj");
            k.bra_if_not(p_j, &l_skj);
            let ge_j = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {ge_j}, {gt}, {h_dim}, {gkj};"));
            let xpj = k.addr_add_u32_elem(x, ge_j, 2);
            k.emit(format!("ld.global.nc.u16 {raw_j}, [{xpj}];"));
            k.emit_label(&l_skj);
            k.emit(format!("st.shared.u16 [{sx_st}+{}], {raw_j};", j * 2));
        }
        k.bra(&l_st_done);
    }
    k.emit_label(&l_st_zero);
    {
        let z0 = k.reg(PtxType::B32);
        k.emit(format!("mov.b32 {z0}, 0;"));
        k.emit(format!("st.shared.v4.b32 [{sx_st}], {{{z0}, {z0}, {z0}, {z0}}};"));
        k.emit(format!("st.shared.v4.b32 [{sx_st}+16], {{{z0}, {z0}, {z0}, {z0}}};"));
    }
    k.emit_label(&l_st_done);
    k.bar_sync();

    let l_skip_comp = k.label("ded_up_skc");
    k.bra_if_not(p_row, &l_skip_comp);
    {
        let rem_slice = k.reg(PtxType::U32);
        let tile_len = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {rem_slice}, {h_dim}, {k0};"));
        k.emit(format!("min.u32 {tile_len}, {rem_slice}, {K_SLICE};"));

        let k_loc = k.reg(PtxType::U32);
        k.emit(format!("mul.lo.u32 {k_loc}, {lane}, {vec_elems};"));
        let l_kl = k.label("ded_up_kl");
        let l_kle = k.label("ded_up_kle");
        let p_kl = k.reg(PtxType::Pred);
        k.emit_label(&l_kl);
        k.emit(format!("setp.ge.u32 {p_kl}, {k_loc}, {tile_len};"));
        k.bra_if(p_kl, &l_kle);

        let k_end = k.reg(PtxType::U32);
        let p_end = k.reg(PtxType::Pred);
        let p_fast = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {k_end}, {k_loc}, {vec_elems};"));
        k.emit(format!("setp.le.u32 {p_end}, {k_end}, {tile_len};"));
        k.emit(format!("and.pred {p_fast}, {p_w_aligned}, {p_end};"));

        let gk = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gk}, {k0}, {k_loc};"));
        let sx_base = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sx_base}, {k_loc}, 2, {act_smem};"));

        let l_slow = k.label("ded_up_sl");
        let l_next = k.label("ded_up_nx");
        k.bra_if_not(p_fast, &l_slow);
        if is_fp8 {
            let gwp = k.addr_add_u32_elem(gw_base, gk, 1);
            let uwp = k.addr_add_u32_elem(uw_base, gk, 1);
            let gw = k.ld_global_nc_v4_stream(gwp, pol);
            let uw = k.ld_global_nc_v4_stream(uwp, pol);
            let mut g_f = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
            let mut u_f = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
            for wi in 0..4usize {
                let gf = k.e4m3x4_to_f32x4(gw[wi]);
                let uf = k.e4m3x4_to_f32x4(uw[wi]);
                for s in 0..4usize {
                    g_f[wi * 4 + s] = gf[s];
                    u_f[wi * 4 + s] = uf[s];
                }
            }
            for t in 0..T_CHUNK {
                let t_off = (t as u32) * K_SMEM_STRIDE * 2;
                for ch in 0..2usize {
                    let xv = [
                        k.reg(PtxType::B32),
                        k.reg(PtxType::B32),
                        k.reg(PtxType::B32),
                        k.reg(PtxType::B32),
                    ];
                    k.emit(format!(
                        "ld.shared.v4.b32 {{{}, {}, {}, {}}}, [{sx_base}+{}];",
                        xv[0],
                        xv[1],
                        xv[2],
                        xv[3],
                        t_off + (ch as u32) * 16
                    ));
                    for p in 0..4usize {
                        let (x0, x1) = k.bf16x2_to_f32_pair(xv[p]);
                        let idx0 = ch * 8 + p * 2;
                        let idx1 = idx0 + 1;
                        k.emit(format!("fma.rn.f32 {}, {}, {x0}, {};", c_gate[t], g_f[idx0], c_gate[t]));
                        k.emit(format!("fma.rn.f32 {}, {}, {x1}, {};", c_gate[t], g_f[idx1], c_gate[t]));
                        k.emit(format!("fma.rn.f32 {}, {}, {x0}, {};", c_up[t], u_f[idx0], c_up[t]));
                        k.emit(format!("fma.rn.f32 {}, {}, {x1}, {};", c_up[t], u_f[idx1], c_up[t]));
                    }
                }
            }
        } else {
            let gwp = k.addr_add_u32_elem(gw_base, gk, 2);
            let uwp = k.addr_add_u32_elem(uw_base, gk, 2);
            let gw = k.ld_global_nc_v4_stream(gwp, pol);
            let uw = k.ld_global_nc_v4_stream(uwp, pol);
            let mut g_f = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
            let mut u_f = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
            for p in 0..4usize {
                let (g0, g1) = k.bf16x2_to_f32_pair(gw[p]);
                let (u0, u1) = k.bf16x2_to_f32_pair(uw[p]);
                g_f[p * 2] = g0;
                g_f[p * 2 + 1] = g1;
                u_f[p * 2] = u0;
                u_f[p * 2 + 1] = u1;
            }
            for t in 0..T_CHUNK {
                let t_off = (t as u32) * K_SMEM_STRIDE * 2;
                let xv = [
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                ];
                k.emit(format!(
                    "ld.shared.v4.b32 {{{}, {}, {}, {}}}, [{sx_base}+{t_off}];",
                    xv[0], xv[1], xv[2], xv[3]
                ));
                for p in 0..4usize {
                    let (x0, x1) = k.bf16x2_to_f32_pair(xv[p]);
                    k.emit(format!("fma.rn.f32 {}, {}, {x0}, {};", c_gate[t], g_f[p * 2], c_gate[t]));
                    k.emit(format!("fma.rn.f32 {}, {}, {x1}, {};", c_gate[t], g_f[p * 2 + 1], c_gate[t]));
                    k.emit(format!("fma.rn.f32 {}, {}, {x0}, {};", c_up[t], u_f[p * 2], c_up[t]));
                    k.emit(format!("fma.rn.f32 {}, {}, {x1}, {};", c_up[t], u_f[p * 2 + 1], c_up[t]));
                }
            }
        }
        k.bra(&l_next);

        k.emit_label(&l_slow);
        for j in 0..vec_elems {
            let kj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {kj}, {k_loc}, {j};"));
            let p_j = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_j}, {kj}, {tile_len};"));
            k.bra_if_not(p_j, &l_next);
            let gkj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gkj}, {k0}, {kj};"));
            let (gf, uf) = if is_fp8 {
                let gp = k.addr_add_u32_elem(gw_base, gkj, 1);
                let up = k.addr_add_u32_elem(uw_base, gkj, 1);
                let gb = k.reg(PtxType::U32);
                let ub = k.reg(PtxType::U32);
                k.emit(format!("ld.global.nc.u8 {gb}, [{gp}];"));
                k.emit(format!("ld.global.nc.u8 {ub}, [{up}];"));
                (k.e4m3_to_f32_exact(gb), k.e4m3_to_f32_exact(ub))
            } else {
                let gp = k.addr_add_u32_elem(gw_base, gkj, 2);
                let up = k.addr_add_u32_elem(uw_base, gkj, 2);
                let gr_u = k.reg(PtxType::U16);
                let ur_u = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {gr_u}, [{gp}];"));
                k.emit(format!("ld.global.nc.u16 {ur_u}, [{up}];"));
                (k.bf16_to_f32(gr_u), k.bf16_to_f32(ur_u))
            };
            for t in 0..T_CHUNK {
                let s_off = (t as u32) * K_SMEM_STRIDE * 2 + j * 2;
                let x_raw = k.reg(PtxType::U16);
                k.emit(format!("ld.shared.u16 {x_raw}, [{sx_base}+{s_off}];"));
                let xf = k.bf16_to_f32(x_raw);
                k.emit(format!("fma.rn.f32 {}, {gf}, {xf}, {};", c_gate[t], c_gate[t]));
                k.emit(format!("fma.rn.f32 {}, {uf}, {xf}, {};", c_up[t], c_up[t]));
            }
        }

        k.emit_label(&l_next);
        k.emit(format!("add.u32 {k_loc}, {k_loc}, {};", vec_elems * 32));
        k.bra(&l_kl);
        k.emit_label(&l_kle);
    }
    k.emit_label(&l_skip_comp);
    k.bar_sync();

    k.emit(format!("add.u32 {k0}, {k0}, {K_SLICE};"));
    k.bra(&l_ks);
    k.emit_label(&l_ks_end);

    for t in 0..T_CHUNK as u32 {
        let sum_g = k.warp_reduce_sum_f32(c_gate[t as usize]);
        let sum_u = k.warp_reduce_sum_f32(c_up[t as usize]);
        let p_t = k.reg(PtxType::Pred);
        let p_tl = k.reg(PtxType::Pred);
        let p_wr = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_t}, {t}, {n_act};"));
        k.emit(format!("and.pred {p_tl}, {p_row}, {p_l0};"));
        k.emit(format!("and.pred {p_wr}, {p_tl}, {p_t};"));
        let l_skt = k.label(&format!("ded_up_skt_{t}"));
        k.bra_if_not(p_wr, &l_skt);
        {
            let (gs_v, us_v) = if let (Some(gs), Some(us)) = (g_sc, u_sc) {
                let gv = k.reg(PtxType::F32);
                let uv = k.reg(PtxType::F32);
                k.emit(format!("mul.f32 {gv}, {sum_g}, {gs};"));
                k.emit(format!("mul.f32 {uv}, {sum_u}, {us};"));
                (gv, uv)
            } else {
                (sum_g, sum_u)
            };
            let act_v = emit_moe_act_select(k, gs_v, act_kind);
            let sw = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {sw}, {act_v}, {us_v};"));
            let bf = k.f32_to_bf16(sw);
            let gt_ap = k.reg(PtxType::U32);
            let gt_out = k.reg(PtxType::U32);
            let o_row = k.reg(PtxType::U32);
            let o_el = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gt_ap}, {smem}, {};", t * 4));
            k.emit(format!("ld.shared.u32 {gt_out}, [{gt_ap}];"));
            k.emit(format!("mad.lo.u32 {o_row}, {cid_y}, {T_STRIDE}, {gt_out};"));
            k.emit(format!("mad.lo.u32 {o_el}, {o_row}, {inter_dim}, {row};"));
            let op = k.addr_add_u32_elem(out_h, o_el, 2);
            k.emit(format!("st.global.b16 [{op}], {bf};"));
        }
        k.emit_label(&l_skt);
    }

    let p_more = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_more}, {rem_mask}, 0;"));
    k.bra_if(p_more, &l_done);
    k.bar_sync();
    k.bra(&l_pass);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

fn emit_moe_down_combine_t1_dense(k: &mut PtxKernel, is_fp8: bool) {
    const K_TILE: u32 = 2048;

    let moe_h = k.param_u64("moe_h");
    let topk_ids = k.param_u64("topk_ids");
    let topk_weights = k.param_u64("topk_weights");
    let down_w = k.param_u64("down_w");
    let down_scales = is_fp8.then(|| k.param_u64("down_scales"));
    let y_accum = k.param_u64("y_accum");
    let h_dim = k.param_u32("h_dim");
    let inter_dim = k.param_u32("inter_dim");

    k.set_maxntid(256);
    let smem = k.static_smem_u32((K_TILE * 2) as usize);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();

    k.pdl_wait();

    let ep = k.addr_add_u32_elem(topk_ids, cid_y, 4);
    let wp_g = k.addr_add_u32_elem(topk_weights, cid_y, 4);
    let eid = k.reg(PtxType::U32);
    let rw = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
    k.emit(format!("ld.global.nc.f32 {rw}, [{wp_g}];"));

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid_x}, 8, {wid};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row}, {row}, {h_dim};"));

    let gr = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {gr}, {eid}, {h_dim}, {row};"));
    let elem_bytes_shift = if is_fp8 { 0u32 } else { 1u32 };
    let wo = k.reg(PtxType::U64);
    let dw_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {wo}, {gr}, {inter_dim};"));
    if elem_bytes_shift > 0 {
        k.emit(format!("shl.b64 {wo}, {wo}, {elem_bytes_shift};"));
    }
    k.emit(format!("add.u64 {dw_base}, {down_w}, {wo};"));

    let tot_mul = if let Some(scales) = down_scales {
        let sc = k.reg(PtxType::F32);
        let tm = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {sc}, 0f3f800000;"));
        let sp = k.addr_add_u32_elem(scales, gr, 4);
        k.emit(format!("@{p_row} ld.global.nc.f32 {sc}, [{sp}];"));
        k.emit(format!("mul.f32 {tm}, {sc}, {rw};"));
        tm
    } else {
        rw
    };

    let vec_elems = if is_fp8 { 16u32 } else { 8u32 };
    let i_rem = k.reg(PtxType::U32);
    let p_aligned = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {i_rem}, {inter_dim}, {};", vec_elems - 1));
    k.emit(format!("setp.eq.u32 {p_aligned}, {i_rem}, 0;"));

    let h_base_off = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {h_base_off}, {cid_y}, {inter_dim};"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    let k0 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k0}, 0;"));
    let l_kt = k.label("t1_dn_d_kt");
    let l_kt_end = k.label("t1_dn_d_kte");
    let p_kt = k.reg(PtxType::Pred);
    k.emit_label(&l_kt);
    k.emit(format!("setp.ge.u32 {p_kt}, {k0}, {inter_dim};"));
    k.bra_if(p_kt, &l_kt_end);

    let rem_k = k.reg(PtxType::U32);
    let tile_len = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {rem_k}, {inter_dim}, {k0};"));
    k.emit(format!("min.u32 {tile_len}, {rem_k}, {K_TILE};"));

    let c_st = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {c_st}, {tid};"));
    let l_st = k.label("t1_dn_d_st");
    let l_ste = k.label("t1_dn_d_ste");
    let p_st = k.reg(PtxType::Pred);
    k.emit_label(&l_st);
    k.emit(format!("setp.ge.u32 {p_st}, {c_st}, {tile_len};"));
    k.bra_if(p_st, &l_ste);
    let h_el = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {h_el}, {h_base_off}, {k0};"));
    k.emit(format!("add.u32 {h_el}, {h_el}, {c_st};"));
    let xp = k.addr_add_u32_elem(moe_h, h_el, 2);
    let xraw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xraw}, [{xp}];"));
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {c_st}, 2, {smem};"));
    k.emit(format!("st.shared.u16 [{sp}], {xraw};"));
    k.emit(format!("add.u32 {c_st}, {c_st}, 256;"));
    k.bra(&l_st);
    k.emit_label(&l_ste);
    k.bar_sync();

    let l_skip_comp = k.label("t1_dn_d_skc");
    k.bra_if_not(p_row, &l_skip_comp);
    {
        let k_loc = k.reg(PtxType::U32);
        k.emit(format!("mul.lo.u32 {k_loc}, {lane}, {vec_elems};"));
        let l_kl = k.label("t1_dn_d_kl");
        let l_kle = k.label("t1_dn_d_kle");
        let p_kl = k.reg(PtxType::Pred);
        k.emit_label(&l_kl);
        k.emit(format!("setp.ge.u32 {p_kl}, {k_loc}, {tile_len};"));
        k.bra_if(p_kl, &l_kle);

        let k_end = k.reg(PtxType::U32);
        let p_end = k.reg(PtxType::Pred);
        let p_fast = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {k_end}, {k_loc}, {vec_elems};"));
        k.emit(format!("setp.le.u32 {p_end}, {k_end}, {tile_len};"));
        k.emit(format!("and.pred {p_fast}, {p_aligned}, {p_end};"));

        let gk = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gk}, {k0}, {k_loc};"));
        let sx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sx}, {k_loc}, 2, {smem};"));

        let l_slow = k.label("t1_dn_d_sl");
        let l_next = k.label("t1_dn_d_nx");
        k.bra_if_not(p_fast, &l_slow);
        if is_fp8 {
            let dwp = k.addr_add_u32_elem(dw_base, gk, 1);
            let dw = k.ld_global_nc_v4_stream(dwp, pol);
            for ch in 0..2usize {
                let x_off = ch * 16;
                let xv = [
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                ];
                k.emit(format!(
                    "ld.shared.v4.b32 {{{}, {}, {}, {}}}, [{sx}+{x_off}];",
                    xv[0], xv[1], xv[2], xv[3]
                ));
                for w_i in 0..2usize {
                    let w4 = k.e4m3x4_to_f32x4(dw[ch * 2 + w_i]);
                    let (x0, x1) = k.bf16x2_to_f32_pair(xv[w_i * 2]);
                    let (x2, x3) = k.bf16x2_to_f32_pair(xv[w_i * 2 + 1]);
                    let xs = [x0, x1, x2, x3];
                    for s in 0..4usize {
                        k.emit(format!("fma.rn.f32 {acc}, {}, {}, {acc};", w4[s], xs[s]));
                    }
                }
            }
        } else {
            let xv = [
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
            ];
            k.emit(format!(
                "ld.shared.v4.b32 {{{}, {}, {}, {}}}, [{sx}];",
                xv[0], xv[1], xv[2], xv[3]
            ));
            let dwp = k.addr_add_u32_elem(dw_base, gk, 2);
            let dw = k.ld_global_nc_v4_stream(dwp, pol);
            for p in 0..4usize {
                let (x0, x1) = k.bf16x2_to_f32_pair(xv[p]);
                let (w0, w1) = k.bf16x2_to_f32_pair(dw[p]);
                k.emit(format!("fma.rn.f32 {acc}, {w0}, {x0}, {acc};"));
                k.emit(format!("fma.rn.f32 {acc}, {w1}, {x1}, {acc};"));
            }
        }
        k.bra(&l_next);

        k.emit_label(&l_slow);
        for j in 0..vec_elems {
            let kj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {kj}, {k_loc}, {j};"));
            let p_j = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_j}, {kj}, {tile_len};"));
            k.bra_if_not(p_j, &l_next);
            let gkj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gkj}, {k0}, {kj};"));
            let x_raw = k.reg(PtxType::U16);
            k.emit(format!("ld.shared.u16 {x_raw}, [{sx}+{}];", j * 2));
            let xf = k.bf16_to_f32(x_raw);
            let wf = if is_fp8 {
                let dp = k.addr_add_u32_elem(dw_base, gkj, 1);
                let db = k.reg(PtxType::U32);
                k.emit(format!("ld.global.nc.u8 {db}, [{dp}];"));
                k.e4m3_to_f32_exact(db)
            } else {
                let dp = k.addr_add_u32_elem(dw_base, gkj, 2);
                let dr_u = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {dr_u}, [{dp}];"));
                k.bf16_to_f32(dr_u)
            };
            k.emit(format!("fma.rn.f32 {acc}, {wf}, {xf}, {acc};"));
        }

        k.emit_label(&l_next);
        k.emit(format!("add.u32 {k_loc}, {k_loc}, {};", vec_elems * 32));
        k.bra(&l_kl);
        k.emit_label(&l_kle);
    }
    k.emit_label(&l_skip_comp);
    k.bar_sync();

    k.emit(format!("add.u32 {k0}, {k0}, {K_TILE};"));
    k.bra(&l_kt);
    k.emit_label(&l_kt_end);

    let dot_d = k.warp_reduce_sum_f32(acc);
    let p_l0 = k.reg(PtxType::Pred);
    let p_wr = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    k.emit(format!("and.pred {p_wr}, {p_row}, {p_l0};"));
    let l_done = k.label("t1_dn_d_done");
    k.bra_if_not(p_wr, &l_done);
    {
        let tot = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {tot}, {dot_d}, {tot_mul};"));
        let y_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {y_idx}, {cid_y}, {h_dim}, {row};"));
        let yp = k.addr_add_u32_elem(y_accum, y_idx, 4);
        k.emit(format!("st.global.f32 [{yp}], {tot};"));
    }
    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

fn emit_moe_down_combine_dedup_dense(k: &mut PtxKernel, is_fp8: bool) {
    const T_STRIDE: u32 = 16;
    const T_CHUNK: usize = 8;
    const K_SLICE: u32 = 512;
    const K_SMEM_STRIDE: u32 = 520;

    let moe_h = k.param_u64("moe_h");
    let uniq_ids = k.param_u64("uniq_ids");
    let tok_mask = k.param_u64("tok_mask");
    let tok_weights = k.param_u64("tok_weights");
    let tok_kslots = k.param_u64("tok_kslots");
    let uniq_count_ptr = k.param_u64("uniq_count_ptr");
    let down_w = k.param_u64("down_w");
    let down_scales = is_fp8.then(|| k.param_u64("down_scales"));
    let y_accum = k.param_u64("y_accum");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let inter_dim = k.param_u32("inter_dim");
    let top_k = k.param_u32("top_k");

    k.set_maxntid(256);
    // SMEM: 32 B gt_out[0..8] + 8 * 520 * 2 = 8,320 B -> 8,352 B total.
    let smem = k.static_smem_u32(32 + T_CHUNK * (K_SMEM_STRIDE as usize) * 2);
    let act_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {act_smem}, {smem}, 32;"));

    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();

    let l_done = k.label("ded_dn_done");
    k.pdl_wait();

    let uniq_cnt = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {uniq_cnt}, [{uniq_count_ptr}];"));
    let p_u = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_u}, {cid_y}, {uniq_cnt};"));
    k.bra_if(p_u, &l_done);

    let ep = k.addr_add_u32_elem(uniq_ids, cid_y, 4);
    let mp = k.addr_add_u32_elem(tok_mask, cid_y, 4);
    let eid = k.reg(PtxType::U32);
    let raw_mask = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
    k.emit(format!("ld.global.nc.u32 {raw_mask}, [{mp}];"));

    let p_tc_lt32 = k.reg(PtxType::Pred);
    let tc_one = k.reg(PtxType::U32);
    let tc_shl = k.reg(PtxType::U32);
    let tc_valid = k.reg(PtxType::U32);
    let m_masked = k.reg(PtxType::U32);
    let rem_mask = k.reg(PtxType::U32);
    k.emit(format!("setp.lt.u32 {p_tc_lt32}, {t_count}, 32;"));
    k.emit(format!("mov.u32 {tc_one}, 1;"));
    k.emit(format!("shl.b32 {tc_shl}, {tc_one}, {t_count};"));
    k.emit(format!("sub.u32 {tc_valid}, {tc_shl}, 1;"));
    k.emit(format!("and.b32 {m_masked}, {raw_mask}, {tc_valid};"));
    k.emit(format!("selp.u32 {rem_mask}, {m_masked}, {raw_mask}, {p_tc_lt32};"));
    let p_rem0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_rem0}, {rem_mask}, 0;"));
    k.bra_if(p_rem0, &l_done);

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid_x}, 8, {wid};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row}, {row}, {h_dim};"));

    let gr = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {gr}, {eid}, {h_dim}, {row};"));
    let elem_bytes_shift = if is_fp8 { 0u32 } else { 1u32 };
    let wo = k.reg(PtxType::U64);
    let dw_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {wo}, {gr}, {inter_dim};"));
    if elem_bytes_shift > 0 {
        k.emit(format!("shl.b64 {wo}, {wo}, {elem_bytes_shift};"));
    }
    k.emit(format!("add.u64 {dw_base}, {down_w}, {wo};"));

    let d_sc = down_scales.map(|scales| {
        let sc = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {sc}, 0f3f800000;"));
        let sp = k.addr_add_u32_elem(scales, gr, 4);
        k.emit(format!("@{p_row} ld.global.nc.f32 {sc}, [{sp}];"));
        sc
    });

    let p_tid0 = k.reg(PtxType::Pred);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_tid0}, {tid}, 0;"));
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));

    let i_rem7 = k.reg(PtxType::U32);
    let p_h8 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {i_rem7}, {inter_dim}, 7;"));
    k.emit(format!("setp.eq.u32 {p_h8}, {i_rem7}, 0;"));
    let vec_elems = if is_fp8 { 16u32 } else { 8u32 };
    let i_rem_v = k.reg(PtxType::U32);
    let p_w_aligned = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {i_rem_v}, {inter_dim}, {};", vec_elems - 1));
    k.emit(format!("setp.eq.u32 {p_w_aligned}, {i_rem_v}, 0;"));

    let lane16 = k.reg(PtxType::U32);
    let c8 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lane16}, {lane}, 4;"));
    k.emit(format!("mov.u32 {c8}, 8;"));

    let mut c_acc = [PtxReg { id: 0, ty: PtxType::F32 }; T_CHUNK];
    for slot in &mut c_acc {
        *slot = k.reg(PtxType::F32);
    }

    let l_pass = k.label("ded_dn_pass");
    k.emit_label(&l_pass);

    let p_rem_end = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_rem_end}, {rem_mask}, 0;"));
    k.bra_if(p_rem_end, &l_done);

    let pass_pop = k.reg(PtxType::U32);
    let n_act = k.reg(PtxType::U32);
    k.emit(format!("popc.b32 {pass_pop}, {rem_mask};"));
    k.emit(format!("min.u32 {n_act}, {pass_pop}, {};", T_CHUNK as u32));
    for lt in 0..T_CHUNK as u32 {
        let p_has = k.reg(PtxType::Pred);
        k.emit(format!("setp.ne.u32 {p_has}, {rem_mask}, 0;"));
        let rev = k.reg(PtxType::U32);
        let bit_i = k.reg(PtxType::U32);
        k.emit(format!("brev.b32 {rev}, {rem_mask};"));
        k.emit(format!("clz.b32 {bit_i}, {rev};"));
        let p_wgt = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_wgt}, {p_tid0}, {p_has};"));
        let ap = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {ap}, {smem}, {};", lt * 4));
        k.emit(format!("@{p_wgt} st.shared.u32 [{ap}], {bit_i};"));
        let rm1 = k.reg(PtxType::U32);
        let cleared = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {rm1}, {rem_mask}, 1;"));
        k.emit(format!("and.b32 {cleared}, {rem_mask}, {rm1};"));
        k.emit(format!("selp.u32 {rem_mask}, {cleared}, {rem_mask}, {p_has};"));
    }
    k.bar_sync();

    for &slot in &c_acc {
        k.emit(format!("mov.f32 {slot}, 0f00000000;"));
    }

    let k0 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k0}, 0;"));
    let l_ks = k.label("ded_dn_ks");
    let l_ks_end = k.label("ded_dn_kse");
    let p_ks = k.reg(PtxType::Pred);
    k.emit_label(&l_ks);
    k.emit(format!("setp.ge.u32 {p_ks}, {k0}, {inter_dim};"));
    k.bra_if(p_ks, &l_ks_end);

    let sx_st = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sx_st}, {wid}, {K_SMEM_STRIDE}, {lane16};"));
    k.emit(format!("mad.lo.u32 {sx_st}, {sx_st}, 2, {act_smem};"));

    let p_stage = k.reg(PtxType::Pred);
    let l_st_zero = k.label("ded_dn_stz");
    let l_st_done = k.label("ded_dn_stdn");
    k.emit(format!("setp.lt.u32 {p_stage}, {wid}, {n_act};"));
    k.bra_if_not(p_stage, &l_st_zero);
    {
        let gtp = k.reg(PtxType::U32);
        let gt = k.reg(PtxType::U32);
        let h_row = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {gtp}, {wid}, 4, {smem};"));
        k.emit(format!("ld.shared.u32 {gt}, [{gtp}];"));
        k.emit(format!("mad.lo.u32 {h_row}, {cid_y}, {T_STRIDE}, {gt};"));

        let gk = k.reg(PtxType::U32);
        let gk_end = k.reg(PtxType::U32);
        let p_in16 = k.reg(PtxType::Pred);
        let p_fx = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {gk}, {k0}, {lane16};"));
        k.emit(format!("add.u32 {gk_end}, {gk}, 16;"));
        k.emit(format!("setp.le.u32 {p_in16}, {gk_end}, {inter_dim};"));
        k.emit(format!("and.pred {p_fx}, {p_h8}, {p_in16};"));
        let l_st_tail = k.label("ded_dn_sttl");
        k.bra_if_not(p_fx, &l_st_tail);
        {
            let h_off = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {h_off}, {h_row}, {inter_dim}, {gk};"));
            let xp0 = k.addr_add_u32_elem(moe_h, h_off, 2);
            let xp1 = k.addr_add_u32_elem(xp0, c8, 2);
            let r0 = k.ld_global_nc_v4_b32(xp0);
            let r1 = k.ld_global_nc_v4_b32(xp1);
            k.emit(format!(
                "st.shared.v4.b32 [{sx_st}], {{{}, {}, {}, {}}};",
                r0[0], r0[1], r0[2], r0[3]
            ));
            k.emit(format!(
                "st.shared.v4.b32 [{sx_st}+16], {{{}, {}, {}, {}}};",
                r1[0], r1[1], r1[2], r1[3]
            ));
            k.bra(&l_st_done);
        }
        k.emit_label(&l_st_tail);
        for j in 0..16u32 {
            let gkj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gkj}, {gk}, {j};"));
            let p_j = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_j}, {gkj}, {inter_dim};"));
            let raw_j = k.reg(PtxType::U16);
            k.emit(format!("mov.u16 {raw_j}, 0;"));
            let l_skj = k.label("ded_dn_stskj");
            k.bra_if_not(p_j, &l_skj);
            let he_j = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {he_j}, {h_row}, {inter_dim}, {gkj};"));
            let xpj = k.addr_add_u32_elem(moe_h, he_j, 2);
            k.emit(format!("ld.global.nc.u16 {raw_j}, [{xpj}];"));
            k.emit_label(&l_skj);
            k.emit(format!("st.shared.u16 [{sx_st}+{}], {raw_j};", j * 2));
        }
        k.bra(&l_st_done);
    }
    k.emit_label(&l_st_zero);
    {
        let z0 = k.reg(PtxType::B32);
        k.emit(format!("mov.b32 {z0}, 0;"));
        k.emit(format!("st.shared.v4.b32 [{sx_st}], {{{z0}, {z0}, {z0}, {z0}}};"));
        k.emit(format!("st.shared.v4.b32 [{sx_st}+16], {{{z0}, {z0}, {z0}, {z0}}};"));
    }
    k.emit_label(&l_st_done);
    k.bar_sync();

    let l_skip_comp = k.label("ded_dn_skc");
    k.bra_if_not(p_row, &l_skip_comp);
    {
        let rem_slice = k.reg(PtxType::U32);
        let tile_len = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {rem_slice}, {inter_dim}, {k0};"));
        k.emit(format!("min.u32 {tile_len}, {rem_slice}, {K_SLICE};"));

        let k_loc = k.reg(PtxType::U32);
        k.emit(format!("mul.lo.u32 {k_loc}, {lane}, {vec_elems};"));
        let l_kl = k.label("ded_dn_kl");
        let l_kle = k.label("ded_dn_kle");
        let p_kl = k.reg(PtxType::Pred);
        k.emit_label(&l_kl);
        k.emit(format!("setp.ge.u32 {p_kl}, {k_loc}, {tile_len};"));
        k.bra_if(p_kl, &l_kle);

        let k_end = k.reg(PtxType::U32);
        let p_end = k.reg(PtxType::Pred);
        let p_fast = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {k_end}, {k_loc}, {vec_elems};"));
        k.emit(format!("setp.le.u32 {p_end}, {k_end}, {tile_len};"));
        k.emit(format!("and.pred {p_fast}, {p_w_aligned}, {p_end};"));

        let gk = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gk}, {k0}, {k_loc};"));
        let sx_base = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sx_base}, {k_loc}, 2, {act_smem};"));

        let l_slow = k.label("ded_dn_sl");
        let l_next = k.label("ded_dn_nx");
        k.bra_if_not(p_fast, &l_slow);
        if is_fp8 {
            let dwp = k.addr_add_u32_elem(dw_base, gk, 1);
            let dw = k.ld_global_nc_v4_stream(dwp, pol);
            let mut w_f = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
            for wi in 0..4usize {
                let wf = k.e4m3x4_to_f32x4(dw[wi]);
                for s in 0..4usize {
                    w_f[wi * 4 + s] = wf[s];
                }
            }
            for t in 0..T_CHUNK {
                let t_off = (t as u32) * K_SMEM_STRIDE * 2;
                for ch in 0..2usize {
                    let xv = [
                        k.reg(PtxType::B32),
                        k.reg(PtxType::B32),
                        k.reg(PtxType::B32),
                        k.reg(PtxType::B32),
                    ];
                    k.emit(format!(
                        "ld.shared.v4.b32 {{{}, {}, {}, {}}}, [{sx_base}+{}];",
                        xv[0],
                        xv[1],
                        xv[2],
                        xv[3],
                        t_off + (ch as u32) * 16
                    ));
                    for p in 0..4usize {
                        let (x0, x1) = k.bf16x2_to_f32_pair(xv[p]);
                        let idx0 = ch * 8 + p * 2;
                        let idx1 = idx0 + 1;
                        k.emit(format!("fma.rn.f32 {}, {}, {x0}, {};", c_acc[t], w_f[idx0], c_acc[t]));
                        k.emit(format!("fma.rn.f32 {}, {}, {x1}, {};", c_acc[t], w_f[idx1], c_acc[t]));
                    }
                }
            }
        } else {
            let dwp = k.addr_add_u32_elem(dw_base, gk, 2);
            let dw = k.ld_global_nc_v4_stream(dwp, pol);
            let mut w_f = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
            for p in 0..4usize {
                let (w0, w1) = k.bf16x2_to_f32_pair(dw[p]);
                w_f[p * 2] = w0;
                w_f[p * 2 + 1] = w1;
            }
            for t in 0..T_CHUNK {
                let t_off = (t as u32) * K_SMEM_STRIDE * 2;
                let xv = [
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                ];
                k.emit(format!(
                    "ld.shared.v4.b32 {{{}, {}, {}, {}}}, [{sx_base}+{t_off}];",
                    xv[0], xv[1], xv[2], xv[3]
                ));
                for p in 0..4usize {
                    let (x0, x1) = k.bf16x2_to_f32_pair(xv[p]);
                    k.emit(format!("fma.rn.f32 {}, {}, {x0}, {};", c_acc[t], w_f[p * 2], c_acc[t]));
                    k.emit(format!("fma.rn.f32 {}, {}, {x1}, {};", c_acc[t], w_f[p * 2 + 1], c_acc[t]));
                }
            }
        }
        k.bra(&l_next);

        k.emit_label(&l_slow);
        for j in 0..vec_elems {
            let kj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {kj}, {k_loc}, {j};"));
            let p_j = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_j}, {kj}, {tile_len};"));
            k.bra_if_not(p_j, &l_next);
            let gkj = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gkj}, {k0}, {kj};"));
            let wf = if is_fp8 {
                let dp = k.addr_add_u32_elem(dw_base, gkj, 1);
                let db = k.reg(PtxType::U32);
                k.emit(format!("ld.global.nc.u8 {db}, [{dp}];"));
                k.e4m3_to_f32_exact(db)
            } else {
                let dp = k.addr_add_u32_elem(dw_base, gkj, 2);
                let dr_u = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {dr_u}, [{dp}];"));
                k.bf16_to_f32(dr_u)
            };
            for t in 0..T_CHUNK {
                let s_off = (t as u32) * K_SMEM_STRIDE * 2 + j * 2;
                let x_raw = k.reg(PtxType::U16);
                k.emit(format!("ld.shared.u16 {x_raw}, [{sx_base}+{s_off}];"));
                let xf = k.bf16_to_f32(x_raw);
                k.emit(format!("fma.rn.f32 {}, {wf}, {xf}, {};", c_acc[t], c_acc[t]));
            }
        }

        k.emit_label(&l_next);
        k.emit(format!("add.u32 {k_loc}, {k_loc}, {};", vec_elems * 32));
        k.bra(&l_kl);
        k.emit_label(&l_kle);
    }
    k.emit_label(&l_skip_comp);
    k.bar_sync();

    k.emit(format!("add.u32 {k0}, {k0}, {K_SLICE};"));
    k.bra(&l_ks);
    k.emit_label(&l_ks_end);

    for t in 0..T_CHUNK as u32 {
        let dot_d = k.warp_reduce_sum_f32(c_acc[t as usize]);
        let p_t = k.reg(PtxType::Pred);
        let p_tl = k.reg(PtxType::Pred);
        let p_wr = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_t}, {t}, {n_act};"));
        k.emit(format!("and.pred {p_tl}, {p_row}, {p_l0};"));
        k.emit(format!("and.pred {p_wr}, {p_tl}, {p_t};"));
        let l_skt = k.label(&format!("ded_dn_skt_{t}"));
        k.bra_if_not(p_wr, &l_skt);
        {
            let gt_ap = k.reg(PtxType::U32);
            let gt_out = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gt_ap}, {smem}, {};", t * 4));
            k.emit(format!("ld.shared.u32 {gt_out}, [{gt_ap}];"));
            let w_idx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {w_idx}, {cid_y}, {t_count}, {gt_out};"));
            let wp = k.addr_add_u32_elem(tok_weights, w_idx, 4);
            let kp = k.addr_add_u32_elem(tok_kslots, w_idx, 4);
            let rw = k.reg(PtxType::F32);
            let k_sl = k.reg(PtxType::U32);
            k.emit(format!("ld.global.nc.f32 {rw}, [{wp}];"));
            k.emit(format!("ld.global.nc.u32 {k_sl}, [{kp}];"));
            let scaled = if let Some(sc) = d_sc {
                let tm = k.reg(PtxType::F32);
                let res = k.reg(PtxType::F32);
                k.emit(format!("mul.f32 {tm}, {sc}, {rw};"));
                k.emit(format!("mul.f32 {res}, {dot_d}, {tm};"));
                res
            } else {
                let res = k.reg(PtxType::F32);
                k.emit(format!("mul.f32 {res}, {dot_d}, {rw};"));
                res
            };
            let y_slot = k.reg(PtxType::U32);
            let y_idx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {y_slot}, {gt_out}, {top_k}, {k_sl};"));
            k.emit(format!("mad.lo.u32 {y_idx}, {y_slot}, {h_dim}, {row};"));
            let yp = k.addr_add_u32_elem(y_accum, y_idx, 4);
            k.emit(format!("st.global.f32 [{yp}], {scaled};"));
        }
        k.emit_label(&l_skt);
    }

    let p_more = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_more}, {rem_mask}, 0;"));
    k.bra_if(p_more, &l_done);
    k.bar_sync();
    k.bra(&l_pass);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Deterministically reduces `y_accum[t, k, d]` over `k in 0..top_k` with optional shared expert
/// output `shared_y[t, d] * (shared_scale ? shared_scale[t] : 1.0)` and stores BF16 `out_bf16[t, d]`.
/// Grid: `(ceil(h_dim / 256), t_count, 1)`, Block: `256`.
fn emit_moe_reduce_bf16(k: &mut PtxKernel) {
    let y_accum = k.param_u64("y_accum");
    let shared_y = k.param_u64("shared_y");
    let shared_scale = k.param_u64("shared_scale");
    let out_bf16 = k.param_u64("out_bf16");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let top_k = k.param_u32("top_k");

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

    let yr = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {yr}, 0f00000000;"));
    let y_base_t = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {y_base_t}, {t_idx}, {top_k};"));
    let p_tk8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_tk8}, {top_k}, 8;"));
    let l_kk_gen = k.label("kk_gen");
    let l_kk_end = k.label("kk_end");
    k.bra_if_not(p_tk8, &l_kk_gen);
    {
        let mut yv = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
        for kk in 0..8u32 {
            let yslot = k.reg(PtxType::U32);
            let yidx = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {yslot}, {y_base_t}, {kk};"));
            k.emit(format!("mad.lo.u32 {yidx}, {yslot}, {h_dim}, {d};"));
            let yp = k.addr_add_u32_elem(y_accum, yidx, 4);
            yv[kk as usize] = k.reg(PtxType::F32);
            k.emit(format!("ld.global.nc.f32 {}, [{yp}];", yv[kk as usize]));
        }
        let s01 = k.reg(PtxType::F32);
        let s23 = k.reg(PtxType::F32);
        let s45 = k.reg(PtxType::F32);
        let s67 = k.reg(PtxType::F32);
        let s03 = k.reg(PtxType::F32);
        let s47 = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {s01}, {}, {};", yv[0], yv[1]));
        k.emit(format!("add.f32 {s23}, {}, {};", yv[2], yv[3]));
        k.emit(format!("add.f32 {s45}, {}, {};", yv[4], yv[5]));
        k.emit(format!("add.f32 {s67}, {}, {};", yv[6], yv[7]));
        k.emit(format!("add.f32 {s03}, {s01}, {s23};"));
        k.emit(format!("add.f32 {s47}, {s45}, {s67};"));
        k.emit(format!("add.f32 {yr}, {s03}, {s47};"));
        k.bra(&l_kk_end);
    }
    k.emit_label(&l_kk_gen);
    let kk = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {kk}, 0;"));
    let l_kk = k.label("kk");
    let p_kk = k.reg(PtxType::Pred);
    k.emit_label(&l_kk);
    k.emit(format!("setp.ge.u32 {p_kk}, {kk}, {top_k};"));
    k.bra_if(p_kk, &l_kk_end);
    let yslot = k.reg(PtxType::U32);
    let yidx = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {yslot}, {y_base_t}, {kk};"));
    k.emit(format!("mad.lo.u32 {yidx}, {yslot}, {h_dim}, {d};"));
    let yp = k.addr_add_u32_elem(y_accum, yidx, 4);
    let yv = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {yv}, [{yp}];"));
    k.emit(format!("add.f32 {yr}, {yr}, {yv};"));
    k.emit(format!("add.u32 {kk}, {kk}, 1;"));
    k.bra(&l_kk);
    k.emit_label(&l_kk_end);

    let p_has_sy = k.reg(PtxType::Pred);
    let l_skip_sy = k.label("sk_sy");
    k.emit(format!("setp.ne.u64 {p_has_sy}, {shared_y}, 0;"));
    k.bra_if_not(p_has_sy, &l_skip_sy);
    {
        let sg = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {sg}, 0f3f800000;"));
        let p_has_ss = k.reg(PtxType::Pred);
        k.emit(format!("setp.ne.u64 {p_has_ss}, {shared_scale}, 0;"));
        let sgp = k.addr_add_u32_elem(shared_scale, t_idx, 4);
        k.emit(format!("@{p_has_ss} ld.global.nc.f32 {sg}, [{sgp}];"));

        let sy_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sy_idx}, {t_idx}, {h_dim}, {d};"));
        let syp = k.addr_add_u32_elem(shared_y, sy_idx, 2);
        let sr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {sr}, [{syp}];"));
        let sf = k.bf16_to_f32(sr);
        k.emit(format!("fma.rn.f32 {yr}, {sg}, {sf}, {yr};"));
    }
    k.emit_label(&l_skip_sy);

    let out_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {out_idx}, {t_idx}, {h_dim}, {d};"));
    let op = k.addr_add_u32_elem(out_bf16, out_idx, 2);
    let obf = k.f32_to_bf16(yr);
    k.emit(format!("st.global.b16 [{op}], {obf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

