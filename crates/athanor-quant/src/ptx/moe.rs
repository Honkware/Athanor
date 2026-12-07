use super::builder::{PtxKernel, PtxModule, PtxReg, PtxTarget, PtxType};

pub fn build_moe_module(target: PtxTarget) -> String {
    let mut m = PtxModule::new(target);

    m.add_kernel("moe_route_and_shared_gate", emit_moe_route_and_shared_gate);
    m.add_kernel("moe_compact_unique", emit_moe_compact_unique);
    m.add_kernel("moe_up_swiglu_nvfp4_t1", emit_moe_up_swiglu_nvfp4_t1);
    m.add_kernel("moe_up_swiglu_nvfp4_dedup", emit_moe_up_swiglu_nvfp4_dedup);
    m.add_kernel("moe_down_combine_nvfp4_t1", emit_moe_down_combine_nvfp4_t1);
    m.add_kernel("moe_down_combine_nvfp4_dedup", emit_moe_down_combine_nvfp4_dedup);
    m.add_kernel("moe_shared_and_gr_finalize", emit_moe_shared_and_gr_finalize);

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

    // Compute shared_gate = sigmoid(dot(x[t], shared_gate_w)) using vectorized v4.b32 when h_dim % 8 == 0.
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
    let sgp = k.addr_add_u32_elem(out_shared_scale, t_idx, 4);
    k.emit(format!("@{p_t0} st.global.f32 [{sgp}], {sig_sg};"));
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

/// Fused T=1 1-row-per-warp MoE gate_up + SwiGLU in NVFP4 (`E2M1 * E4M3 * scale2`).
/// Each warp computes 1 output row (`4` rows/CTA = 1024 CTAs) with dual-issued gate+up global loads.
/// Grid: `(ceil(inter_dim / 4), top_k, 1)`, Block: `128`.
fn emit_moe_up_swiglu_nvfp4_t1(k: &mut PtxKernel) {
    let x = k.param_u64("x");
    let topk_ids = k.param_u64("topk_ids");
    let gate_up_packed = k.param_u64("gate_up_packed");
    let gate_up_scales = k.param_u64("gate_up_scales");
    let gate_scale2 = k.param_u64("gate_scale2");
    let up_scale2 = k.param_u64("up_scale2");
    let out_h = k.param_u64("out_h");
    let h_dim = k.param_u32("h_dim");
    let inter_dim = k.param_u32("inter_dim");

    k.set_maxntid(128);
    let act_smem = k.dyn_smem_u32(); // h_dim * 2 bytes f16
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let k_slot = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    k.pdl_wait();
    let eid_p = k.addr_add_u32_elem(topk_ids, k_slot, 4);
    let eid = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {eid}, [{eid_p}];"));

    // Cooperatively load BF16 `x` via 16B v4.b32 and pack as `f16x2` pairs in SMEM.
    let c = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {c}, {tid}, 3;"));
    let l_x = k.label("lx");
    let l_x_end = k.label("lx_end");
    let p_x = k.reg(PtxType::Pred);
    k.emit_label(&l_x);
    k.emit(format!("setp.ge.u32 {p_x}, {c}, {h_dim};"));
    k.bra_if(p_x, &l_x_end);
    let xp = k.addr_add_u32_elem(x, c, 2);
    let xv = k.ld_global_nc_v4_b32(xp);
    let mut h2 = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
    for i in 0..4 {
        let (a, b) = k.bf16x2_to_f32_pair(xv[i]);
        h2[i] = k.f32_pair_to_f16x2(a, b);
    }
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {c}, 2, {act_smem};"));
    k.emit(format!(
        "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
        h2[0], h2[1], h2[2], h2[3]
    ));
    k.emit(format!("add.u32 {c}, {c}, 1024;"));
    k.bra(&l_x);
    k.emit_label(&l_x_end);
    k.bar_sync();

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid}, 4, {wid};"));
    let p_r0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_r0}, {row}, {inter_dim};"));
    let l_done = k.label("done");
    k.bra_if_not(p_r0, &l_done);

    let two_inter = k.reg(PtxType::U32);
    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {two_inter}, {inter_dim}, 1;"));
    k.emit(format!("shr.u32 {half_cols}, {h_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {h_dim}, 4;"));

    let gs2_p = k.addr_add_u32_elem(gate_scale2, eid, 4);
    let us2_p = k.addr_add_u32_elem(up_scale2, eid, 4);
    let g_sc2 = k.reg(PtxType::F32);
    let u_sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {g_sc2}, [{gs2_p}];"));
    k.emit(format!("ld.global.nc.f32 {u_sc2}, [{us2_p}];"));

    let g_r = k.reg(PtxType::U32);
    let u_r = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {g_r}, {eid}, {two_inter}, {row};"));
    k.emit(format!("add.u32 {u_r}, {g_r}, {inter_dim};"));
    let ptr_off = |k: &mut PtxKernel, rr: PtxReg, width: PtxReg, base: PtxReg| -> PtxReg {
        let off = k.reg(PtxType::U64);
        let out_p = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {off}, {rr}, {width};"));
        k.emit(format!("add.u64 {out_p}, {base}, {off};"));
        out_p
    };
    let gw_base = ptr_off(k, g_r, half_cols, gate_up_packed);
    let uw_base = ptr_off(k, u_r, half_cols, gate_up_packed);
    let gs_base = ptr_off(k, g_r, blk_cols, gate_up_scales);
    let us_base = ptr_off(k, u_r, blk_cols, gate_up_scales);

    let acc_g = k.reg(PtxType::F32);
    let acc_u = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc_g}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc_u}, 0f00000000;"));

    let k_idx = k.reg(PtxType::U32);
    let h_rem31 = k.reg(PtxType::U32);
    let p_v4 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {h_rem31}, {h_dim}, 31;"));
    k.emit(format!("setp.eq.u32 {p_v4}, {h_rem31}, 0;"));
    let l_k_end = k.label("k_end");
    let l_k2_entry = k.label("k2_entry");
    k.bra_if_not(p_v4, &l_k2_entry);

    // Fast path (h_dim % 32 == 0): 32 elems (2 blocks) / lane / step -> 1024 elems / step.
    k.emit(format!("shl.b32 {k_idx}, {lane}, 5;"));
    let l_k4 = k.label("k4");
    let p_k4 = k.reg(PtxType::Pred);
    k.emit_label(&l_k4);
    k.emit(format!("setp.ge.u32 {p_k4}, {k_idx}, {h_dim};"));
    k.bra_if(p_k4, &l_k_end);

    let sx4 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sx4}, {k_idx}, 2, {act_smem};"));
    let mut xh2_32 = [PtxReg { id: 0, ty: PtxType::B32 }; 16];
    for ch in 0..4usize {
        let a = k.reg(PtxType::B32);
        let b = k.reg(PtxType::B32);
        let cc = k.reg(PtxType::B32);
        let d = k.reg(PtxType::B32);
        k.emit(format!("ld.shared.v4.b32 {{{a}, {b}, {cc}, {d}}}, [{sx4}+{}];", ch * 16));
        xh2_32[ch * 4] = a;
        xh2_32[ch * 4 + 1] = b;
        xh2_32[ch * 4 + 2] = cc;
        xh2_32[ch * 4 + 3] = d;
    }

    let kb4 = k.reg(PtxType::U32);
    let kblk4 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {kb4}, {k_idx}, 1;"));
    k.emit(format!("shr.u32 {kblk4}, {k_idx}, 4;"));

    let gwp4 = k.addr_add_u32_elem(gw_base, kb4, 1);
    let uwp4 = k.addr_add_u32_elem(uw_base, kb4, 1);
    let gsp4 = k.addr_add_u32_elem(gs_base, kblk4, 1);
    let usp4 = k.addr_add_u32_elem(us_base, kblk4, 1);

    let raw_g4 = k.ld_global_nc_v4_stream(gwp4, pol);
    let raw_u4 = k.ld_global_nc_v4_stream(uwp4, pol);
    let load_scale_pair = |k: &mut PtxKernel, sp: PtxReg| -> (PtxReg, PtxReg) {
        let su16 = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {su16}, [{sp}];"));
        k.e4m3x2_u16_to_f32_pair(su16)
    };
    let (sg0, sg1) = load_scale_pair(k, gsp4);
    let (su0, su1) = load_scale_pair(k, usp4);

    let accum_raw_v4 = |k: &mut PtxKernel, raw: [PtxReg; 4], fs0: PtxReg, fs1: PtxReg, acc: PtxReg| {
        for (fs, w0, w1, x_off) in [(fs0, raw[0], raw[1], 0usize), (fs1, raw[2], raw[3], 8usize)] {
            let p0 = k.e2m1x8_to_f16x2x4(w0);
            let p1 = k.e2m1x8_to_f16x2x4(w1);
            let pa = k.reg(PtxType::B32);
            k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", p0[0], xh2_32[x_off]));
            for m in 1..4 {
                k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p0[m], xh2_32[x_off + m]));
            }
            for m in 0..4 {
                k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p1[m], xh2_32[x_off + 4 + m]));
            }
            let (s0, s1) = k.f16x2_to_f32_pair(pa);
            let sum16 = k.reg(PtxType::F32);
            k.emit(format!("add.f32 {sum16}, {s0}, {s1};"));
            k.emit(format!("fma.rn.f32 {acc}, {sum16}, {fs}, {acc};"));
        }
    };
    accum_raw_v4(k, raw_g4, sg0, sg1, acc_g);
    accum_raw_v4(k, raw_u4, su0, su1, acc_u);

    k.emit(format!("add.u32 {k_idx}, {k_idx}, 1024;"));
    k.bra(&l_k4);

    // Fallback when h_dim % 32 == 16.
    k.emit_label(&l_k2_entry);
    k.emit(format!("shl.b32 {k_idx}, {lane}, 4;"));
    let l_k = k.label("k");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_k);
    k.emit(format!("setp.ge.u32 {p_k}, {k_idx}, {h_dim};"));
    k.bra_if(p_k, &l_k_end);

    let sx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sx}, {k_idx}, 2, {act_smem};"));
    let mut xh2 = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
    for ch in 0..2usize {
        let a = k.reg(PtxType::B32);
        let b = k.reg(PtxType::B32);
        let cc = k.reg(PtxType::B32);
        let d = k.reg(PtxType::B32);
        k.emit(format!("ld.shared.v4.b32 {{{a}, {b}, {cc}, {d}}}, [{sx}+{}];", ch * 16));
        xh2[ch * 4] = a;
        xh2[ch * 4 + 1] = b;
        xh2[ch * 4 + 2] = cc;
        xh2[ch * 4 + 3] = d;
    }

    let kb = k.reg(PtxType::U32);
    let kblk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {kb}, {k_idx}, 1;"));
    k.emit(format!("shr.u32 {kblk}, {k_idx}, 4;"));

    let gwp = k.addr_add_u32_elem(gw_base, kb, 1);
    let uwp = k.addr_add_u32_elem(uw_base, kb, 1);
    let gsp = k.addr_add_u32_elem(gs_base, kblk, 1);
    let usp = k.addr_add_u32_elem(us_base, kblk, 1);

    let raw_g = k.ld_global_nc_v2_stream(gwp, pol);
    let raw_u = k.ld_global_nc_v2_stream(uwp, pol);
    let sg_u32 = k.reg(PtxType::U32);
    let su_u32 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u8 {sg_u32}, [{gsp}];"));
    k.emit(format!("ld.global.nc.u8 {su_u32}, [{usp}];"));

    let accum_raw = |k: &mut PtxKernel, raw: [PtxReg; 2], sc_u32: PtxReg, acc: PtxReg| {
        let fs = k.e4m3_to_f32_exact(sc_u32);
        let p0 = k.e2m1x8_to_f16x2x4(raw[0]);
        let p1 = k.e2m1x8_to_f16x2x4(raw[1]);
        let pa = k.reg(PtxType::B32);
        k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", p0[0], xh2[0]));
        for m in 1..4 {
            k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p0[m], xh2[m]));
        }
        for m in 0..4 {
            k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p1[m], xh2[4 + m]));
        }
        let (s0, s1) = k.f16x2_to_f32_pair(pa);
        let sum16 = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {sum16}, {s0}, {s1};"));
        k.emit(format!("fma.rn.f32 {acc}, {sum16}, {fs}, {acc};"));
    };
    accum_raw(k, raw_g, sg_u32, acc_g);
    accum_raw(k, raw_u, su_u32, acc_u);

    k.emit(format!("add.u32 {k_idx}, {k_idx}, 512;"));
    k.bra(&l_k);
    k.emit_label(&l_k_end);

    let gs = k.warp_reduce_sum_f32(acc_g);
    let us = k.warp_reduce_sum_f32(acc_u);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    k.bra_if_not(p_l0, &l_done);

    k.emit(format!("mul.f32 {gs}, {gs}, {g_sc2};"));
    k.emit(format!("mul.f32 {us}, {us}, {u_sc2};"));
    let sg = k.silu_f32(gs);
    let res = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {res}, {sg}, {us};"));
    let bf = k.f32_to_bf16(res);
    let o_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {o_idx}, {k_slot}, {inter_dim}, {row};"));
    let op = k.addr_add_u32_elem(out_h, o_idx, 2);
    k.emit(format!("st.global.b16 [{op}], {bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Deduplicated batched MoE gate_up + SwiGLU in NVFP4 (`4` rows/CTA = `1` row/warp):
/// - MonoSlot (`popc(mask) == 1`): streams `v4.b32` weights once across single token with `u16` scale pair.
/// - MultiSlot (`popc(mask) > 1`): compacts active tokens (`<= 8` per pass), stages `K_SLICE = 1024` (`v4.b32`, `16 KiB` SMEM),
///   and accumulates exact `fma.rn.f16x2` per-16-block dots sharing SMEM activations between gate and up.
/// Grid: `(ceil(inter_dim / 4), max_unique, 1)`, Block: `128`, Dynamic SMEM: `max(16384, h_dim * 2)` B.
fn emit_moe_up_swiglu_nvfp4_dedup(k: &mut PtxKernel) {
    const T_STRIDE: u32 = 16;
    const T_CHUNK: usize = 8;
    let x = k.param_u64("x");
    let uniq_ids = k.param_u64("uniq_ids");
    let tok_mask = k.param_u64("tok_mask");
    let uniq_count_ptr = k.param_u64("uniq_count_ptr");
    let gate_up_packed = k.param_u64("gate_up_packed");
    let gate_up_scales = k.param_u64("gate_up_scales");
    let gate_scale2 = k.param_u64("gate_scale2");
    let up_scale2 = k.param_u64("up_scale2");
    let out_h = k.param_u64("out_h");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let inter_dim = k.param_u32("inter_dim");

    k.set_maxntid(128);
    let act_gt_smem = k.static_smem_u32(64);
    let act_smem = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let u_idx = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    k.pdl_wait();
    let uniq_cnt = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {uniq_cnt}, [{uniq_count_ptr}];"));
    let p_u = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_u}, {u_idx}, {uniq_cnt};"));
    k.bra_if(p_u, &l_done);

    let eid = k.reg(PtxType::U32);
    let mask = k.reg(PtxType::U32);
    let ep = k.addr_add_u32_elem(uniq_ids, u_idx, 4);
    let mp = k.addr_add_u32_elem(tok_mask, u_idx, 4);
    k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
    k.emit(format!("ld.global.nc.u32 {mask}, [{mp}];"));

    let p_nomask = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_nomask}, {mask}, 0;"));
    k.bra_if(p_nomask, &l_done);

    let two_inter = k.reg(PtxType::U32);
    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {two_inter}, {inter_dim}, 1;"));
    k.emit(format!("shr.u32 {half_cols}, {h_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {h_dim}, 4;"));

    let gs2_p = k.addr_add_u32_elem(gate_scale2, eid, 4);
    let us2_p = k.addr_add_u32_elem(up_scale2, eid, 4);
    let g_sc2 = k.reg(PtxType::F32);
    let u_sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {g_sc2}, [{gs2_p}];"));
    k.emit(format!("ld.global.nc.f32 {u_sc2}, [{us2_p}];"));

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid}, 4, {wid};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row}, {row}, {inter_dim};"));

    let g_r = k.reg(PtxType::U32);
    let u_r = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {g_r}, {eid}, {two_inter}, {row};"));
    k.emit(format!("add.u32 {u_r}, {g_r}, {inter_dim};"));
    let ptr_off = |k: &mut PtxKernel, rr: PtxReg, width: PtxReg, base: PtxReg| -> PtxReg {
        let off = k.reg(PtxType::U64);
        let out_p = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {off}, {rr}, {width};"));
        k.emit(format!("add.u64 {out_p}, {base}, {off};"));
        out_p
    };
    let gw_base = ptr_off(k, g_r, half_cols, gate_up_packed);
    let uw_base = ptr_off(k, u_r, half_cols, gate_up_packed);
    let gs_base = ptr_off(k, g_r, blk_cols, gate_up_scales);
    let us_base = ptr_off(k, u_r, blk_cols, gate_up_scales);

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let h_rem31 = k.reg(PtxType::U32);
    let p_h32 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {h_rem31}, {h_dim}, 31;"));
    k.emit(format!("setp.eq.u32 {p_h32}, {h_rem31}, 0;"));

    // MonoSlot fast path: stage single token into act_smem, stream 1 row/warp with v4.b32 (or v2 fallback).
    let pop_cnt = k.reg(PtxType::U32);
    let p_fit = k.reg(PtxType::Pred);
    let p_mono_pop = k.reg(PtxType::Pred);
    let p_mono = k.reg(PtxType::Pred);
    k.emit(format!("popc.b32 {pop_cnt}, {mask};"));
    k.emit(format!("setp.eq.u32 {p_mono_pop}, {pop_cnt}, 1;"));
    k.emit(format!("setp.le.u32 {p_fit}, {h_dim}, 8192;"));
    k.emit(format!("and.pred {p_mono}, {p_mono_pop}, {p_fit};"));
    let l_multi = k.label("multi");
    k.bra_if_not(p_mono, &l_multi);
    {
        let rev_m = k.reg(PtxType::U32);
        let t_only = k.reg(PtxType::U32);
        k.emit(format!("brev.b32 {rev_m}, {mask};"));
        k.emit(format!("clz.b32 {t_only}, {rev_m};"));

        let c = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {c}, {tid}, 3;"));
        let l_mx = k.label("mlx");
        let l_mx_end = k.label("mlx_end");
        let p_mx = k.reg(PtxType::Pred);
        k.emit_label(&l_mx);
        k.emit(format!("setp.ge.u32 {p_mx}, {c}, {h_dim};"));
        k.bra_if(p_mx, &l_mx_end);
        let xi = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {xi}, {t_only}, {h_dim}, {c};"));
        let xp = k.addr_add_u32_elem(x, xi, 2);
        let xv = k.ld_global_nc_v4_b32(xp);
        let mut h2 = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        for i in 0..4 {
            let (a, b) = k.bf16x2_to_f32_pair(xv[i]);
            h2[i] = k.f32_pair_to_f16x2(a, b);
        }
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {c}, 2, {act_smem};"));
        k.emit(format!(
            "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
            h2[0], h2[1], h2[2], h2[3]
        ));
        k.emit(format!("add.u32 {c}, {c}, 1024;"));
        k.bra(&l_mx);
        k.emit_label(&l_mx_end);
        k.bar_sync();

        k.bra_if_not(p_row, &l_done);

        let acc_g = k.reg(PtxType::F32);
        let acc_u = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {acc_g}, 0f00000000;"));
        k.emit(format!("mov.f32 {acc_u}, 0f00000000;"));

        let k_idx = k.reg(PtxType::U32);
        let l_mk_end = k.label("mlk_end");
        let l_mk2_entry = k.label("mlk2_entry");
        k.bra_if_not(p_h32, &l_mk2_entry);

        // MonoSlot v4 path: 32 elems/lane -> 1024 elems/step.
        k.emit(format!("shl.b32 {k_idx}, {lane}, 5;"));
        let l_mk4 = k.label("mlk4");
        let p_mk4 = k.reg(PtxType::Pred);
        k.emit_label(&l_mk4);
        k.emit(format!("setp.ge.u32 {p_mk4}, {k_idx}, {h_dim};"));
        k.bra_if(p_mk4, &l_mk_end);

        let sx4 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sx4}, {k_idx}, 2, {act_smem};"));
        let mut xh2_32 = [PtxReg { id: 0, ty: PtxType::B32 }; 16];
        for ch in 0..4usize {
            let a = k.reg(PtxType::B32);
            let b = k.reg(PtxType::B32);
            let cc = k.reg(PtxType::B32);
            let dd = k.reg(PtxType::B32);
            k.emit(format!("ld.shared.v4.b32 {{{a}, {b}, {cc}, {dd}}}, [{sx4}+{}];", ch * 16));
            xh2_32[ch * 4] = a;
            xh2_32[ch * 4 + 1] = b;
            xh2_32[ch * 4 + 2] = cc;
            xh2_32[ch * 4 + 3] = dd;
        }
        let kb4 = k.reg(PtxType::U32);
        let kblk4 = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {kb4}, {k_idx}, 1;"));
        k.emit(format!("shr.u32 {kblk4}, {k_idx}, 4;"));
        let gwp4 = k.addr_add_u32_elem(gw_base, kb4, 1);
        let uwp4 = k.addr_add_u32_elem(uw_base, kb4, 1);
        let gsp4 = k.addr_add_u32_elem(gs_base, kblk4, 1);
        let usp4 = k.addr_add_u32_elem(us_base, kblk4, 1);
        let raw_g4 = k.ld_global_nc_v4_stream(gwp4, pol);
        let raw_u4 = k.ld_global_nc_v4_stream(uwp4, pol);
        let gs16 = k.reg(PtxType::U16);
        let us16 = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {gs16}, [{gsp4}];"));
        k.emit(format!("ld.global.nc.u16 {us16}, [{usp4}];"));
        let (sg0, sg1) = k.e4m3x2_u16_to_f32_pair(gs16);
        let (su0, su1) = k.e4m3x2_u16_to_f32_pair(us16);
        for (raw, fs0, fs1, acc) in [(raw_g4, sg0, sg1, acc_g), (raw_u4, su0, su1, acc_u)] {
            for (fs, w0, w1, x_off) in [(fs0, raw[0], raw[1], 0usize), (fs1, raw[2], raw[3], 8usize)] {
                let p0 = k.e2m1x8_to_f16x2x4(w0);
                let p1 = k.e2m1x8_to_f16x2x4(w1);
                let pa = k.reg(PtxType::B32);
                k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", p0[0], xh2_32[x_off]));
                for m in 1..4 {
                    k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p0[m], xh2_32[x_off + m]));
                }
                for m in 0..4 {
                    k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p1[m], xh2_32[x_off + 4 + m]));
                }
                let (s0, s1) = k.f16x2_to_f32_pair(pa);
                let sum16 = k.reg(PtxType::F32);
                k.emit(format!("add.f32 {sum16}, {s0}, {s1};"));
                k.emit(format!("fma.rn.f32 {acc}, {sum16}, {fs}, {acc};"));
            }
        }
        k.emit(format!("add.u32 {k_idx}, {k_idx}, 1024;"));
        k.bra(&l_mk4);

        // MonoSlot v2 fallback (`h_dim % 32 != 0`): 16 elems/lane -> 512 elems/step.
        k.emit_label(&l_mk2_entry);
        k.emit(format!("shl.b32 {k_idx}, {lane}, 4;"));
        let l_mk2 = k.label("mlk2");
        let p_mk2 = k.reg(PtxType::Pred);
        k.emit_label(&l_mk2);
        k.emit(format!("setp.ge.u32 {p_mk2}, {k_idx}, {h_dim};"));
        k.bra_if(p_mk2, &l_mk_end);

        let sx2 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sx2}, {k_idx}, 2, {act_smem};"));
        let mut xh2_16 = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
        for ch in 0..2usize {
            let a = k.reg(PtxType::B32);
            let b = k.reg(PtxType::B32);
            let cc = k.reg(PtxType::B32);
            let dd = k.reg(PtxType::B32);
            k.emit(format!("ld.shared.v4.b32 {{{a}, {b}, {cc}, {dd}}}, [{sx2}+{}];", ch * 16));
            xh2_16[ch * 4] = a;
            xh2_16[ch * 4 + 1] = b;
            xh2_16[ch * 4 + 2] = cc;
            xh2_16[ch * 4 + 3] = dd;
        }
        let kb2 = k.reg(PtxType::U32);
        let kblk2 = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {kb2}, {k_idx}, 1;"));
        k.emit(format!("shr.u32 {kblk2}, {k_idx}, 4;"));
        let gwp2 = k.addr_add_u32_elem(gw_base, kb2, 1);
        let uwp2 = k.addr_add_u32_elem(uw_base, kb2, 1);
        let gsp2 = k.addr_add_u32_elem(gs_base, kblk2, 1);
        let usp2 = k.addr_add_u32_elem(us_base, kblk2, 1);
        let raw_g2 = k.ld_global_nc_v2_stream(gwp2, pol);
        let raw_u2 = k.ld_global_nc_v2_stream(uwp2, pol);
        let sg_u32 = k.reg(PtxType::U32);
        let su_u32 = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u8 {sg_u32}, [{gsp2}];"));
        k.emit(format!("ld.global.nc.u8 {su_u32}, [{usp2}];"));
        let sg = k.e4m3_to_f32_exact(sg_u32);
        let su = k.e4m3_to_f32_exact(su_u32);
        for (raw, fs, acc) in [(raw_g2, sg, acc_g), (raw_u2, su, acc_u)] {
            let p0 = k.e2m1x8_to_f16x2x4(raw[0]);
            let p1 = k.e2m1x8_to_f16x2x4(raw[1]);
            let pa = k.reg(PtxType::B32);
            k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", p0[0], xh2_16[0]));
            for m in 1..4 {
                k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p0[m], xh2_16[m]));
            }
            for m in 0..4 {
                k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p1[m], xh2_16[4 + m]));
            }
            let (s0, s1) = k.f16x2_to_f32_pair(pa);
            let sum16 = k.reg(PtxType::F32);
            k.emit(format!("add.f32 {sum16}, {s0}, {s1};"));
            k.emit(format!("fma.rn.f32 {acc}, {sum16}, {fs}, {acc};"));
        }
        k.emit(format!("add.u32 {k_idx}, {k_idx}, 512;"));
        k.bra(&l_mk2);

        k.emit_label(&l_mk_end);

        let gs_tot = k.warp_reduce_sum_f32(acc_g);
        let us_tot = k.warp_reduce_sum_f32(acc_u);
        k.bra_if_not(p_l0, &l_done);
        k.emit(format!("mul.f32 {gs_tot}, {gs_tot}, {g_sc2};"));
        k.emit(format!("mul.f32 {us_tot}, {us_tot}, {u_sc2};"));
        let sg_act = k.silu_f32(gs_tot);
        let res = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {res}, {sg_act}, {us_tot};"));
        let bf = k.f32_to_bf16(res);
        let o_row = k.reg(PtxType::U32);
        let o_el = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {o_row}, {u_idx}, {T_STRIDE}, {t_only};"));
        k.emit(format!("mad.lo.u32 {o_el}, {o_row}, {inter_dim}, {row};"));
        let op = k.addr_add_u32_elem(out_h, o_el, 2);
        k.emit(format!("st.global.b16 [{op}], {bf};"));
        k.bra(&l_done);
    }
    k.emit_label(&l_multi);

    // MultiSlot: compact active tokens into <= 8 per pass with K_SLICE=1024 v4 (or K_SLICE=512 v2 fallback).
    let p_tid0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_tid0}, {tid}, 0;"));
    let rem_mask = k.reg(PtxType::U32);
    let p_tc_lt32 = k.reg(PtxType::Pred);
    let tc_one = k.reg(PtxType::U32);
    let tc_shl = k.reg(PtxType::U32);
    let tc_valid = k.reg(PtxType::U32);
    let m_masked = k.reg(PtxType::U32);
    k.emit(format!("setp.lt.u32 {p_tc_lt32}, {t_count}, 32;"));
    k.emit(format!("mov.u32 {tc_one}, 1;"));
    k.emit(format!("shl.b32 {tc_shl}, {tc_one}, {t_count};"));
    k.emit(format!("sub.u32 {tc_valid}, {tc_shl}, 1;"));
    k.emit(format!("and.b32 {m_masked}, {mask}, {tc_valid};"));
    k.emit(format!("selp.u32 {rem_mask}, {m_masked}, {mask}, {p_tc_lt32};"));

    let l_pass = k.label("pass");
    k.emit_label(&l_pass);
    let p_rem0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_rem0}, {rem_mask}, 0;"));
    k.bra_if(p_rem0, &l_done);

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
        k.emit(format!("add.u32 {ap}, {act_gt_smem}, {};", lt * 4));
        k.emit(format!("@{p_wgt} st.shared.u32 [{ap}], {bit_i};"));
        let rm1 = k.reg(PtxType::U32);
        let cleared = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {rm1}, {rem_mask}, 1;"));
        k.emit(format!("and.b32 {cleared}, {rem_mask}, {rm1};"));
        k.emit(format!("selp.u32 {rem_mask}, {cleared}, {rem_mask}, {p_has};"));
    }
    k.bar_sync();

    let acc_g = k.reg_array(PtxType::F32, T_CHUNK);
    let acc_u = k.reg_array(PtxType::F32, T_CHUNK);
    for lt in 0..T_CHUNK {
        k.emit(format!("mov.f32 {}, 0f00000000;", acc_g[lt]));
        k.emit(format!("mov.f32 {}, 0f00000000;", acc_u[lt]));
    }

    let l_kb_end = k.label("kb_end");
    let l_mv2_entry = k.label("mv2_entry");
    k.bra_if_not(p_h32, &l_mv2_entry);

    let emit_multi_up = |k: &mut PtxKernel, use_v4: bool, tag: &str| {
        let k_slice = if use_v4 { 1024u32 } else { 512u32 };
        let k_base = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {k_base}, 0;"));
        let l_kb = k.label(&format!("kb_{tag}"));
        let p_kb = k.reg(PtxType::Pred);
        k.emit_label(&l_kb);
        k.emit(format!("setp.ge.u32 {p_kb}, {k_base}, {h_dim};"));
        k.bra_if(p_kb, &l_kb_end);

        let d_in = k.reg(PtxType::U32);
        let gk_in = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {d_in}, {tid}, 3;"));
        k.emit(format!("add.u32 {gk_in}, {k_base}, {d_in};"));
        let p_dslice = k.reg(PtxType::Pred);
        let p_dkin = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_dslice}, {d_in}, {k_slice};"));
        k.emit(format!("setp.lt.u32 {p_dkin}, {gk_in}, {h_dim};"));
        let l_st_skip = k.label(&format!("sts_{tag}"));
        k.bra_if_not(p_dslice, &l_st_skip);
        let p_ld_ok = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_ld_ok}, {gk_in}, {h_dim};"));
        for lt in 0..T_CHUNK as u32 {
            let p_lt = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_lt}, {lt}, {n_act};"));
            k.bra_if_not(p_lt, &l_st_skip);
            let mut h2 = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
            for r in &mut h2 {
                *r = k.reg(PtxType::B32);
                k.emit(format!("mov.b32 {r}, 0;"));
            }
            let l_skld = k.label(&format!("skld_{tag}_{lt}"));
            k.bra_if_not(p_ld_ok, &l_skld);
            let gt_ap = k.reg(PtxType::U32);
            let gt = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gt_ap}, {act_gt_smem}, {};", lt * 4));
            k.emit(format!("ld.shared.u32 {gt}, [{gt_ap}];"));
            let x_idx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {x_idx}, {gt}, {h_dim}, {gk_in};"));
            let xp = k.addr_add_u32_elem(x, x_idx, 2);
            let xv = k.ld_global_nc_v4_b32(xp);
            for i in 0..4 {
                let (a, b) = k.bf16x2_to_f32_pair(xv[i]);
                let hp = k.f32_pair_to_f16x2(a, b);
                k.emit(format!("mov.b32 {}, {hp};", h2[i]));
            }
            k.emit_label(&l_skld);
            let sx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {sx}, {lt}, {k_slice}, {d_in};"));
            k.emit(format!("mad.lo.u32 {sx}, {sx}, 2, {act_smem};"));
            k.emit(format!(
                "st.shared.v4.b32 [{sx}], {{{}, {}, {}, {}}};",
                h2[0], h2[1], h2[2], h2[3]
            ));
        }
        k.emit_label(&l_st_skip);
        k.bar_sync();

        let k_loc = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {k_loc}, {lane}, {};", if use_v4 { 5 } else { 4 }));
        let gk = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gk}, {k_base}, {k_loc};"));
        let p_kin = k.reg(PtxType::Pred);
        let p_work = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_kin}, {gk}, {h_dim};"));
        k.emit(format!("and.pred {p_work}, {p_row}, {p_kin};"));
        let l_ab = k.label(&format!("ab_{tag}"));
        k.bra_if_not(p_work, &l_ab);
        {
            let kb = k.reg(PtxType::U32);
            let kblk = k.reg(PtxType::U32);
            k.emit(format!("shr.u32 {kb}, {gk}, 1;"));
            k.emit(format!("shr.u32 {kblk}, {gk}, 4;"));
            let gwp = k.addr_add_u32_elem(gw_base, kb, 1);
            let uwp = k.addr_add_u32_elem(uw_base, kb, 1);
            let gsp = k.addr_add_u32_elem(gs_base, kblk, 1);
            let usp = k.addr_add_u32_elem(us_base, kblk, 1);

            if use_v4 {
                let raw_g = k.ld_global_nc_v4_stream(gwp, pol);
                let raw_u = k.ld_global_nc_v4_stream(uwp, pol);
                let gs16 = k.reg(PtxType::U16);
                let us16 = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {gs16}, [{gsp}];"));
                k.emit(format!("ld.global.nc.u16 {us16}, [{usp}];"));
                let (sg0, sg1) = k.e4m3x2_u16_to_f32_pair(gs16);
                let (su0, su1) = k.e4m3x2_u16_to_f32_pair(us16);

                for (bhalf, fs_g, fs_u) in [(0usize, sg0, su0), (1usize, sg1, su1)] {
                    let pg0 = k.e2m1x8_to_f16x2x4(raw_g[bhalf * 2]);
                    let pg1 = k.e2m1x8_to_f16x2x4(raw_g[bhalf * 2 + 1]);
                    let pu0 = k.e2m1x8_to_f16x2x4(raw_u[bhalf * 2]);
                    let pu1 = k.e2m1x8_to_f16x2x4(raw_u[bhalf * 2 + 1]);
                    let wg8 = [pg0[0], pg0[1], pg0[2], pg0[3], pg1[0], pg1[1], pg1[2], pg1[3]];
                    let wu8 = [pu0[0], pu0[1], pu0[2], pu0[3], pu1[0], pu1[1], pu1[2], pu1[3]];

                    let l_td = k.label(&format!("td_{tag}_{bhalf}"));
                    for lt in 0..T_CHUNK {
                        let p_lt = k.reg(PtxType::Pred);
                        k.emit(format!("setp.ge.u32 {p_lt}, {lt}, {n_act};"));
                        k.bra_if(p_lt, &l_td);
                        let sx = k.reg(PtxType::U32);
                        k.emit(format!("mad.lo.u32 {sx}, {lt}, {k_slice}, {k_loc};"));
                        k.emit(format!("mad.lo.u32 {sx}, {sx}, 2, {act_smem};"));
                        let mut xs = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
                        for ch in 0..2usize {
                            let a = k.reg(PtxType::B32);
                            let b = k.reg(PtxType::B32);
                            let cc = k.reg(PtxType::B32);
                            let dd = k.reg(PtxType::B32);
                            let off = bhalf * 32 + ch * 16;
                            k.emit(format!(
                                "ld.shared.v4.b32 {{{a}, {b}, {cc}, {dd}}}, [{sx}+{off}];"
                            ));
                            xs[ch * 4] = a;
                            xs[ch * 4 + 1] = b;
                            xs[ch * 4 + 2] = cc;
                            xs[ch * 4 + 3] = dd;
                        }
                        for (w8, fs, acc) in [(&wg8, fs_g, acc_g[lt]), (&wu8, fs_u, acc_u[lt])] {
                            let pa = k.reg(PtxType::B32);
                            k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", w8[0], xs[0]));
                            for m in 1..8 {
                                k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", w8[m], xs[m]));
                            }
                            let (s0, s1) = k.f16x2_to_f32_pair(pa);
                            let s16 = k.reg(PtxType::F32);
                            k.emit(format!("add.f32 {s16}, {s0}, {s1};"));
                            k.emit(format!("fma.rn.f32 {acc}, {s16}, {fs}, {acc};"));
                        }
                    }
                    k.emit_label(&l_td);
                }
            } else {
                let raw_g = k.ld_global_nc_v2_stream(gwp, pol);
                let raw_u = k.ld_global_nc_v2_stream(uwp, pol);
                let gs_u32 = k.reg(PtxType::U32);
                let us_u32 = k.reg(PtxType::U32);
                k.emit(format!("ld.global.nc.u8 {gs_u32}, [{gsp}];"));
                k.emit(format!("ld.global.nc.u8 {us_u32}, [{usp}];"));
                let fs_g = k.e4m3_to_f32_exact(gs_u32);
                let fs_u = k.e4m3_to_f32_exact(us_u32);
                let pg0 = k.e2m1x8_to_f16x2x4(raw_g[0]);
                let pg1 = k.e2m1x8_to_f16x2x4(raw_g[1]);
                let pu0 = k.e2m1x8_to_f16x2x4(raw_u[0]);
                let pu1 = k.e2m1x8_to_f16x2x4(raw_u[1]);
                let wg8 = [pg0[0], pg0[1], pg0[2], pg0[3], pg1[0], pg1[1], pg1[2], pg1[3]];
                let wu8 = [pu0[0], pu0[1], pu0[2], pu0[3], pu1[0], pu1[1], pu1[2], pu1[3]];

                let l_td = k.label(&format!("td_{tag}"));
                for lt in 0..T_CHUNK {
                    let p_lt = k.reg(PtxType::Pred);
                    k.emit(format!("setp.ge.u32 {p_lt}, {lt}, {n_act};"));
                    k.bra_if(p_lt, &l_td);
                    let sx = k.reg(PtxType::U32);
                    k.emit(format!("mad.lo.u32 {sx}, {lt}, {k_slice}, {k_loc};"));
                    k.emit(format!("mad.lo.u32 {sx}, {sx}, 2, {act_smem};"));
                    let mut xs = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
                    for ch in 0..2usize {
                        let a = k.reg(PtxType::B32);
                        let b = k.reg(PtxType::B32);
                        let cc = k.reg(PtxType::B32);
                        let dd = k.reg(PtxType::B32);
                        let off = ch * 16;
                        k.emit(format!(
                            "ld.shared.v4.b32 {{{a}, {b}, {cc}, {dd}}}, [{sx}+{off}];"
                        ));
                        xs[ch * 4] = a;
                        xs[ch * 4 + 1] = b;
                        xs[ch * 4 + 2] = cc;
                        xs[ch * 4 + 3] = dd;
                    }
                    for (w8, fs, acc) in [(&wg8, fs_g, acc_g[lt]), (&wu8, fs_u, acc_u[lt])] {
                        let pa = k.reg(PtxType::B32);
                        k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", w8[0], xs[0]));
                        for m in 1..8 {
                            k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", w8[m], xs[m]));
                        }
                        let (s0, s1) = k.f16x2_to_f32_pair(pa);
                        let s16 = k.reg(PtxType::F32);
                        k.emit(format!("add.f32 {s16}, {s0}, {s1};"));
                        k.emit(format!("fma.rn.f32 {acc}, {s16}, {fs}, {acc};"));
                    }
                }
                k.emit_label(&l_td);
            }
        }
        k.emit_label(&l_ab);
        k.bar_sync();

        k.emit(format!("add.u32 {k_base}, {k_base}, {k_slice};"));
        k.bra(&l_kb);
    };

    emit_multi_up(k, true, "v4");
    k.emit_label(&l_mv2_entry);
    emit_multi_up(k, false, "v2");
    k.emit_label(&l_kb_end);

    let l_pass_next = k.label("pnext");
    let p_wr = k.reg(PtxType::Pred);
    k.emit(format!("and.pred {p_wr}, {p_l0}, {p_row};"));
    for lt in 0..T_CHUNK {
        let p_lt = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_lt}, {lt}, {n_act};"));
        k.bra_if(p_lt, &l_pass_next);

        let g_sum = k.warp_reduce_sum_f32(acc_g[lt]);
        let u_sum = k.warp_reduce_sum_f32(acc_u[lt]);
        let l_skwt = k.label("skwt");
        k.bra_if_not(p_wr, &l_skwt);
        k.emit(format!("mul.f32 {g_sum}, {g_sum}, {g_sc2};"));
        k.emit(format!("mul.f32 {u_sum}, {u_sum}, {u_sc2};"));
        let sg = k.silu_f32(g_sum);
        let res = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {res}, {sg}, {u_sum};"));
        let bf = k.f32_to_bf16(res);
        let gt_ap = k.reg(PtxType::U32);
        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt_ap}, {act_gt_smem}, {};", lt * 4));
        k.emit(format!("ld.shared.u32 {gt}, [{gt_ap}];"));
        let o_row = k.reg(PtxType::U32);
        let o_el = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {o_row}, {u_idx}, {T_STRIDE}, {gt};"));
        k.emit(format!("mad.lo.u32 {o_el}, {o_row}, {inter_dim}, {row};"));
        let op = k.addr_add_u32_elem(out_h, o_el, 2);
        k.emit(format!("st.global.b16 [{op}], {bf};"));
        k.emit_label(&l_skwt);
    }

    k.emit_label(&l_pass_next);
    let p_more = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_more}, {rem_mask}, 0;"));
    k.bra_if(p_more, &l_done);
    k.bar_sync();
    k.bra(&l_pass);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// 1-row-per-half-warp (`8` rows per CTA = 2048 CTAs) MoE `down_proj` for T=1.
/// Stages `moe_h` BF16 activations once into SMEM via `v4.b32` for high-occupancy streaming reads.
/// Grid: `(ceil(h_dim / 8), top_k, 1)`, Block: `128`.
fn emit_moe_down_combine_nvfp4_t1(k: &mut PtxKernel) {
    let moe_h = k.param_u64("moe_h");
    let topk_ids = k.param_u64("topk_ids");
    let topk_weights = k.param_u64("topk_weights");
    let down_packed = k.param_u64("down_packed");
    let down_scales = k.param_u64("down_scales");
    let down_scale2 = k.param_u64("down_scale2");
    let y_accum = k.param_u64("y_accum");
    let h_dim = k.param_u32("h_dim");
    let inter_dim = k.param_u32("inter_dim");

    k.set_maxntid(128);
    let act_smem = k.dyn_smem_u32(); // inter_dim * 2 bytes f16
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let k_slot = k.ctaid_y();
    let hw_id = k.reg(PtxType::U32);
    let hw_lane = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {hw_id}, {tid}, 4;"));
    k.emit(format!("and.b32 {hw_lane}, {tid}, 15;"));

    k.pdl_wait();
    let ep = k.addr_add_u32_elem(topk_ids, k_slot, 4);
    let wp_g = k.addr_add_u32_elem(topk_weights, k_slot, 4);
    let eid = k.reg(PtxType::U32);
    let route_w = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
    k.emit(format!("ld.global.nc.f32 {route_w}, [{wp_g}];"));

    let s2_p = k.addr_add_u32_elem(down_scale2, eid, 4);
    let sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc2}, [{s2_p}];"));
    let total_mul = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {total_mul}, {sc2}, {route_w};"));

    let h_off = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {h_off}, {k_slot}, {inter_dim};"));
    let c = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {c}, {tid}, 3;"));
    let l_c = k.label("lc");
    let l_c_end = k.label("lc_end");
    let p_c = k.reg(PtxType::Pred);
    k.emit_label(&l_c);
    k.emit(format!("setp.ge.u32 {p_c}, {c}, {inter_dim};"));
    k.bra_if(p_c, &l_c_end);
    let gi = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {gi}, {h_off}, {c};"));
    let gp = k.addr_add_u32_elem(moe_h, gi, 2);
    let gv = k.ld_global_nc_v4_b32(gp);
    let mut h2 = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
    for i in 0..4 {
        let (a, b) = k.bf16x2_to_f32_pair(gv[i]);
        h2[i] = k.f32_pair_to_f16x2(a, b);
    }
    let sp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp}, {c}, 2, {act_smem};"));
    k.emit(format!(
        "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
        h2[0], h2[1], h2[2], h2[3]
    ));
    k.emit(format!("add.u32 {c}, {c}, 1024;"));
    k.bra(&l_c);
    k.emit_label(&l_c_end);
    k.bar_sync();

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid}, 8, {hw_id};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row}, {row}, {h_dim};"));
    let l_done = k.label("done");
    k.bra_if_not(p_row, &l_done);

    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half_cols}, {inter_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {inter_dim}, 4;"));
    let g_row = k.reg(PtxType::U32);
    let w_off = k.reg(PtxType::U64);
    let s_off = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    let s_base = k.reg(PtxType::U64);
    k.emit(format!("mad.lo.u32 {g_row}, {eid}, {h_dim}, {row};"));
    k.emit(format!("mul.wide.u32 {w_off}, {g_row}, {half_cols};"));
    k.emit(format!("mul.wide.u32 {s_off}, {g_row}, {blk_cols};"));
    k.emit(format!("add.u64 {w_base}, {down_packed}, {w_off};"));
    k.emit(format!("add.u64 {s_base}, {down_scales}, {s_off};"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    let k_idx = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {k_idx}, {hw_lane}, 5;"));
    let l_k = k.label("k");
    let l_k_end = k.label("k_end");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_k);
    k.emit(format!("setp.ge.u32 {p_k}, {k_idx}, {inter_dim};"));
    k.bra_if(p_k, &l_k_end);

    let sx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sx}, {k_idx}, 2, {act_smem};"));
    let mut xh2 = [PtxReg { id: 0, ty: PtxType::B32 }; 16];
    for ch in 0..4usize {
        let a = k.reg(PtxType::B32);
        let b = k.reg(PtxType::B32);
        let cc = k.reg(PtxType::B32);
        let d = k.reg(PtxType::B32);
        k.emit(format!("ld.shared.v4.b32 {{{a}, {b}, {cc}, {d}}}, [{sx}+{}];", ch * 16));
        xh2[ch * 4] = a;
        xh2[ch * 4 + 1] = b;
        xh2[ch * 4 + 2] = cc;
        xh2[ch * 4 + 3] = d;
    }

    let kb = k.reg(PtxType::U32);
    let kblk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {kb}, {k_idx}, 1;"));
    k.emit(format!("shr.u32 {kblk}, {k_idx}, 4;"));
    let wp = k.addr_add_u32_elem(w_base, kb, 1);
    let sp = k.addr_add_u32_elem(s_base, kblk, 1);
    let raw = k.ld_global_nc_v4_stream(wp, pol);
    let scu16 = k.reg(PtxType::U16);
    let scu32 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u16 {scu16}, [{sp}];"));
    k.emit(format!("cvt.u32.u16 {scu32}, {scu16};"));
    let sc_hi = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {sc_hi}, {scu32}, 8;"));
    let fs0 = k.e4m3_to_f32_exact(scu32);
    let fs1 = k.e4m3_to_f32_exact(sc_hi);
    for bhalf in 0..2 {
        let p0 = k.e2m1x8_to_f16x2x4(raw[bhalf * 2]);
        let p1 = k.e2m1x8_to_f16x2x4(raw[bhalf * 2 + 1]);
        let pa = k.reg(PtxType::B32);
        k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", p0[0], xh2[bhalf * 8]));
        for m in 1..4 {
            k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p0[m], xh2[bhalf * 8 + m]));
        }
        for m in 0..4 {
            k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p1[m], xh2[bhalf * 8 + 4 + m]));
        }
        let (s0, s1) = k.f16x2_to_f32_pair(pa);
        let sum16 = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {sum16}, {s0}, {s1};"));
        let bs = if bhalf == 0 { fs0 } else { fs1 };
        k.emit(format!("fma.rn.f32 {acc}, {sum16}, {bs}, {acc};"));
    }

    k.emit(format!("add.u32 {k_idx}, {k_idx}, 512;"));
    k.bra(&l_k);
    k.emit_label(&l_k_end);

    let rsum = k.halfwarp_reduce_sum_f32(acc);
    let p_hl0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_hl0}, {hw_lane}, 0;"));
    k.bra_if_not(p_hl0, &l_done);

    let scaled = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {scaled}, {rsum}, {total_mul};"));
    let y_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {y_idx}, {k_slot}, {h_dim}, {row};"));
    let yp = k.addr_add_u32_elem(y_accum, y_idx, 4);
    k.emit(format!("st.global.f32 [{yp}], {scaled};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Deduplicated batched MoE down_proj (`8` rows/CTA = `1` row/half-warp):
/// - MonoSlot (`popc(mask) == 1`): stages single token and streams `v4.b32` weights (`512` elems/step).
/// - MultiSlot (`popc(mask) > 1`): compacts active tokens (`<= 8` per pass), stages `K_SLICE = 512` (`8 KiB` SMEM),
///   and accumulates exact `fma.rn.f16x2` per-16-block dots without half-warp divergence.
/// Grid: `(ceil(h_dim / 8), max_unique, 1)`, Block: `128`, Dynamic SMEM: `max(8192, inter_dim * 2)` B.
fn emit_moe_down_combine_nvfp4_dedup(k: &mut PtxKernel) {
    const T_STRIDE: u32 = 16;
    const T_CHUNK: usize = 8;
    let moe_h = k.param_u64("moe_h");
    let uniq_ids = k.param_u64("uniq_ids");
    let tok_mask = k.param_u64("tok_mask");
    let tok_weights = k.param_u64("tok_weights");
    let tok_kslots = k.param_u64("tok_kslots");
    let uniq_count_ptr = k.param_u64("uniq_count_ptr");
    let down_packed = k.param_u64("down_packed");
    let down_scales = k.param_u64("down_scales");
    let down_scale2 = k.param_u64("down_scale2");
    let y_accum = k.param_u64("y_accum");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let inter_dim = k.param_u32("inter_dim");
    let top_k = k.param_u32("top_k");

    k.set_maxntid(128);
    let act_gt_smem = k.static_smem_u32(64);
    let act_smem = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let u_idx = k.ctaid_y();
    let hw_id = k.reg(PtxType::U32);
    let hw_lane = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {hw_id}, {tid}, 4;"));
    k.emit(format!("and.b32 {hw_lane}, {tid}, 15;"));

    let l_done = k.label("done");
    k.pdl_wait();
    let uniq_cnt = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {uniq_cnt}, [{uniq_count_ptr}];"));
    let p_u = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_u}, {u_idx}, {uniq_cnt};"));
    k.bra_if(p_u, &l_done);

    let eid = k.reg(PtxType::U32);
    let mask = k.reg(PtxType::U32);
    let ep = k.addr_add_u32_elem(uniq_ids, u_idx, 4);
    let mp = k.addr_add_u32_elem(tok_mask, u_idx, 4);
    k.emit(format!("ld.global.nc.u32 {eid}, [{ep}];"));
    k.emit(format!("ld.global.nc.u32 {mask}, [{mp}];"));

    let p_nomask = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_nomask}, {mask}, 0;"));
    k.bra_if(p_nomask, &l_done);

    let s2_p = k.addr_add_u32_elem(down_scale2, eid, 4);
    let sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc2}, [{s2_p}];"));

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid}, 8, {hw_id};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row}, {row}, {h_dim};"));

    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half_cols}, {inter_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {inter_dim}, 4;"));

    let g_row = k.reg(PtxType::U32);
    let w_off = k.reg(PtxType::U64);
    let s_off = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    let s_base = k.reg(PtxType::U64);
    k.emit(format!("mad.lo.u32 {g_row}, {eid}, {h_dim}, {row};"));
    k.emit(format!("mul.wide.u32 {w_off}, {g_row}, {half_cols};"));
    k.emit(format!("mul.wide.u32 {s_off}, {g_row}, {blk_cols};"));
    k.emit(format!("add.u64 {w_base}, {down_packed}, {w_off};"));
    k.emit(format!("add.u64 {s_base}, {down_scales}, {s_off};"));

    let p_hl0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_hl0}, {hw_lane}, 0;"));
    let i_rem31 = k.reg(PtxType::U32);
    let p_i32 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {i_rem31}, {inter_dim}, 31;"));
    k.emit(format!("setp.eq.u32 {p_i32}, {i_rem31}, 0;"));

    // MonoSlot fast path: stage single token and run 8 half-warps/CTA without half-warp divergence.
    let pop_cnt = k.reg(PtxType::U32);
    let p_fit = k.reg(PtxType::Pred);
    let p_mono_pop = k.reg(PtxType::Pred);
    let p_mono = k.reg(PtxType::Pred);
    k.emit(format!("popc.b32 {pop_cnt}, {mask};"));
    k.emit(format!("setp.eq.u32 {p_mono_pop}, {pop_cnt}, 1;"));
    k.emit(format!("setp.le.u32 {p_fit}, {inter_dim}, 4096;"));
    k.emit(format!("and.pred {p_mono}, {p_mono_pop}, {p_fit};"));
    let l_multi = k.label("multi");
    k.bra_if_not(p_mono, &l_multi);
    {
        let rev_m = k.reg(PtxType::U32);
        let t_only = k.reg(PtxType::U32);
        k.emit(format!("brev.b32 {rev_m}, {mask};"));
        k.emit(format!("clz.b32 {t_only}, {rev_m};"));

        let h_row = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {h_row}, {u_idx}, {T_STRIDE}, {t_only};"));
        let c = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {c}, {tid}, 3;"));
        let l_mc = k.label("mlc");
        let l_mc_end = k.label("mlc_end");
        let p_mc = k.reg(PtxType::Pred);
        k.emit_label(&l_mc);
        k.emit(format!("setp.ge.u32 {p_mc}, {c}, {inter_dim};"));
        k.bra_if(p_mc, &l_mc_end);
        let gi = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {gi}, {h_row}, {inter_dim}, {c};"));
        let gp = k.addr_add_u32_elem(moe_h, gi, 2);
        let gv = k.ld_global_nc_v4_b32(gp);
        let mut h2 = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        for i in 0..4 {
            let (a, b) = k.bf16x2_to_f32_pair(gv[i]);
            h2[i] = k.f32_pair_to_f16x2(a, b);
        }
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {c}, 2, {act_smem};"));
        k.emit(format!(
            "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
            h2[0], h2[1], h2[2], h2[3]
        ));
        k.emit(format!("add.u32 {c}, {c}, 1024;"));
        k.bra(&l_mc);
        k.emit_label(&l_mc_end);
        k.bar_sync();

        let acc = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {acc}, 0f00000000;"));
        let k_idx = k.reg(PtxType::U32);
        let l_mk_end = k.label("mk_end");
        let l_mk2_entry = k.label("mk2_entry");
        k.bra_if_not(p_i32, &l_mk2_entry);

        k.emit(format!("shl.b32 {k_idx}, {hw_lane}, 5;"));
        let l_mk4 = k.label("mk4");
        let p_mk4 = k.reg(PtxType::Pred);
        k.emit_label(&l_mk4);
        k.emit(format!("setp.ge.u32 {p_mk4}, {k_idx}, {inter_dim};"));
        k.bra_if(p_mk4, &l_mk_end);

        let l_skip_r4 = k.label("mkr4");
        k.bra_if_not(p_row, &l_skip_r4);
        let sx4 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sx4}, {k_idx}, 2, {act_smem};"));
        let mut xh2_32 = [PtxReg { id: 0, ty: PtxType::B32 }; 16];
        for ch in 0..4usize {
            let a = k.reg(PtxType::B32);
            let b = k.reg(PtxType::B32);
            let cc = k.reg(PtxType::B32);
            let dd = k.reg(PtxType::B32);
            k.emit(format!("ld.shared.v4.b32 {{{a}, {b}, {cc}, {dd}}}, [{sx4}+{}];", ch * 16));
            xh2_32[ch * 4] = a;
            xh2_32[ch * 4 + 1] = b;
            xh2_32[ch * 4 + 2] = cc;
            xh2_32[ch * 4 + 3] = dd;
        }
        let kb4 = k.reg(PtxType::U32);
        let kblk4 = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {kb4}, {k_idx}, 1;"));
        k.emit(format!("shr.u32 {kblk4}, {k_idx}, 4;"));
        let wp4 = k.addr_add_u32_elem(w_base, kb4, 1);
        let sp4 = k.addr_add_u32_elem(s_base, kblk4, 1);
        let raw4 = k.ld_global_nc_v4_stream(wp4, pol);
        let sc16 = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {sc16}, [{sp4}];"));
        let (fs0, fs1) = k.e4m3x2_u16_to_f32_pair(sc16);
        for (fs, w0, w1, x_off) in [(fs0, raw4[0], raw4[1], 0usize), (fs1, raw4[2], raw4[3], 8usize)] {
            let p0 = k.e2m1x8_to_f16x2x4(w0);
            let p1 = k.e2m1x8_to_f16x2x4(w1);
            let pa = k.reg(PtxType::B32);
            k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", p0[0], xh2_32[x_off]));
            for m in 1..4 {
                k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p0[m], xh2_32[x_off + m]));
            }
            for m in 0..4 {
                k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p1[m], xh2_32[x_off + 4 + m]));
            }
            let (s0, s1) = k.f16x2_to_f32_pair(pa);
            let sum16 = k.reg(PtxType::F32);
            k.emit(format!("add.f32 {sum16}, {s0}, {s1};"));
            k.emit(format!("fma.rn.f32 {acc}, {sum16}, {fs}, {acc};"));
        }
        k.emit_label(&l_skip_r4);
        k.emit(format!("add.u32 {k_idx}, {k_idx}, 512;"));
        k.bra(&l_mk4);

        k.emit_label(&l_mk2_entry);
        k.emit(format!("shl.b32 {k_idx}, {hw_lane}, 4;"));
        let l_mk2 = k.label("mk2");
        let p_mk2 = k.reg(PtxType::Pred);
        k.emit_label(&l_mk2);
        k.emit(format!("setp.ge.u32 {p_mk2}, {k_idx}, {inter_dim};"));
        k.bra_if(p_mk2, &l_mk_end);

        let l_skip_r2 = k.label("mkr2");
        k.bra_if_not(p_row, &l_skip_r2);
        let sx2 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sx2}, {k_idx}, 2, {act_smem};"));
        let mut xh2_16 = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
        for ch in 0..2usize {
            let a = k.reg(PtxType::B32);
            let b = k.reg(PtxType::B32);
            let cc = k.reg(PtxType::B32);
            let dd = k.reg(PtxType::B32);
            k.emit(format!("ld.shared.v4.b32 {{{a}, {b}, {cc}, {dd}}}, [{sx2}+{}];", ch * 16));
            xh2_16[ch * 4] = a;
            xh2_16[ch * 4 + 1] = b;
            xh2_16[ch * 4 + 2] = cc;
            xh2_16[ch * 4 + 3] = dd;
        }
        let kb2 = k.reg(PtxType::U32);
        let kblk2 = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {kb2}, {k_idx}, 1;"));
        k.emit(format!("shr.u32 {kblk2}, {k_idx}, 4;"));
        let wp2 = k.addr_add_u32_elem(w_base, kb2, 1);
        let sp2 = k.addr_add_u32_elem(s_base, kblk2, 1);
        let raw2 = k.ld_global_nc_v2_stream(wp2, pol);
        let sc_u32 = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u8 {sc_u32}, [{sp2}];"));
        let fs = k.e4m3_to_f32_exact(sc_u32);
        let p0 = k.e2m1x8_to_f16x2x4(raw2[0]);
        let p1 = k.e2m1x8_to_f16x2x4(raw2[1]);
        let pa = k.reg(PtxType::B32);
        k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", p0[0], xh2_16[0]));
        for m in 1..4 {
            k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p0[m], xh2_16[m]));
        }
        for m in 0..4 {
            k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p1[m], xh2_16[4 + m]));
        }
        let (s0, s1) = k.f16x2_to_f32_pair(pa);
        let sum16 = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {sum16}, {s0}, {s1};"));
        k.emit(format!("fma.rn.f32 {acc}, {sum16}, {fs}, {acc};"));
        k.emit_label(&l_skip_r2);
        k.emit(format!("add.u32 {k_idx}, {k_idx}, 256;"));
        k.bra(&l_mk2);

        k.emit_label(&l_mk_end);

        let rsum = k.halfwarp_reduce_sum_f32(acc);
        let p_wr = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_wr}, {p_hl0}, {p_row};"));
        k.bra_if_not(p_wr, &l_done);

        let w_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {w_idx}, {u_idx}, {t_count}, {t_only};"));
        let w_ptr = k.addr_add_u32_elem(tok_weights, w_idx, 4);
        let k_ptr = k.addr_add_u32_elem(tok_kslots, w_idx, 4);
        let rw = k.reg(PtxType::F32);
        let k_sl = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.f32 {rw}, [{w_ptr}];"));
        k.emit(format!("ld.global.nc.u32 {k_sl}, [{k_ptr}];"));
        let tot_mul = k.reg(PtxType::F32);
        let tot = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {tot_mul}, {sc2}, {rw};"));
        k.emit(format!("mul.f32 {tot}, {rsum}, {tot_mul};"));
        let y_slot = k.reg(PtxType::U32);
        let y_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {y_slot}, {t_only}, {top_k}, {k_sl};"));
        k.emit(format!("mad.lo.u32 {y_idx}, {y_slot}, {h_dim}, {row};"));
        let yp = k.addr_add_u32_elem(y_accum, y_idx, 4);
        k.emit(format!("st.global.f32 [{yp}], {tot};"));
        k.bra(&l_done);
    }
    k.emit_label(&l_multi);

    // MultiSlot: compact active tokens into <= 8 per pass and accumulate 8 rows/CTA cleanly.
    let p_tid0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_tid0}, {tid}, 0;"));
    let rem_mask = k.reg(PtxType::U32);
    let p_tc_lt32 = k.reg(PtxType::Pred);
    let tc_one = k.reg(PtxType::U32);
    let tc_shl = k.reg(PtxType::U32);
    let tc_valid = k.reg(PtxType::U32);
    let m_masked = k.reg(PtxType::U32);
    k.emit(format!("setp.lt.u32 {p_tc_lt32}, {t_count}, 32;"));
    k.emit(format!("mov.u32 {tc_one}, 1;"));
    k.emit(format!("shl.b32 {tc_shl}, {tc_one}, {t_count};"));
    k.emit(format!("sub.u32 {tc_valid}, {tc_shl}, 1;"));
    k.emit(format!("and.b32 {m_masked}, {mask}, {tc_valid};"));
    k.emit(format!("selp.u32 {rem_mask}, {m_masked}, {mask}, {p_tc_lt32};"));

    let l_pass = k.label("pass");
    k.emit_label(&l_pass);
    let p_rem0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_rem0}, {rem_mask}, 0;"));
    k.bra_if(p_rem0, &l_done);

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
        k.emit(format!("add.u32 {ap}, {act_gt_smem}, {};", lt * 4));
        k.emit(format!("@{p_wgt} st.shared.u32 [{ap}], {bit_i};"));
        let rm1 = k.reg(PtxType::U32);
        let cleared = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {rm1}, {rem_mask}, 1;"));
        k.emit(format!("and.b32 {cleared}, {rem_mask}, {rm1};"));
        k.emit(format!("selp.u32 {rem_mask}, {cleared}, {rem_mask}, {p_has};"));
    }
    k.bar_sync();

    let acc = k.reg_array(PtxType::F32, T_CHUNK);
    for lt in 0..T_CHUNK {
        k.emit(format!("mov.f32 {}, 0f00000000;", acc[lt]));
    }

    let l_kb_end = k.label("kb_end");
    let l_mv2_entry = k.label("mv2_entry");
    k.bra_if_not(p_i32, &l_mv2_entry);

    let emit_multi_dn = |k: &mut PtxKernel, use_v4: bool, tag: &str| {
        let k_slice = if use_v4 { 512u32 } else { 256u32 };
        let k_base = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {k_base}, 0;"));
        let l_kb = k.label(&format!("kb_{tag}"));
        let p_kb = k.reg(PtxType::Pred);
        k.emit_label(&l_kb);
        k.emit(format!("setp.ge.u32 {p_kb}, {k_base}, {inter_dim};"));
        k.bra_if(p_kb, &l_kb_end);

        let d_in = k.reg(PtxType::U32);
        let gk_in = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {d_in}, {tid}, 3;"));
        k.emit(format!("add.u32 {gk_in}, {k_base}, {d_in};"));
        let p_dslice = k.reg(PtxType::Pred);
        let p_dkin = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_dslice}, {d_in}, {k_slice};"));
        k.emit(format!("setp.lt.u32 {p_dkin}, {gk_in}, {inter_dim};"));
        let l_st_skip = k.label(&format!("sts_{tag}"));
        k.bra_if_not(p_dslice, &l_st_skip);
        for lt in 0..T_CHUNK as u32 {
            let p_lt = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_lt}, {lt}, {n_act};"));
            k.bra_if_not(p_lt, &l_st_skip);
            let mut h2 = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
            for r in &mut h2 {
                *r = k.reg(PtxType::B32);
                k.emit(format!("mov.b32 {r}, 0;"));
            }
            let l_skld = k.label(&format!("skld_{tag}_{lt}"));
            k.bra_if_not(p_dkin, &l_skld);
            let gt_ap = k.reg(PtxType::U32);
            let gt = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gt_ap}, {act_gt_smem}, {};", lt * 4));
            k.emit(format!("ld.shared.u32 {gt}, [{gt_ap}];"));
            let h_row = k.reg(PtxType::U32);
            let h_el = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {h_row}, {u_idx}, {T_STRIDE}, {gt};"));
            k.emit(format!("mad.lo.u32 {h_el}, {h_row}, {inter_dim}, {gk_in};"));
            let hp = k.addr_add_u32_elem(moe_h, h_el, 2);
            let hv = k.ld_global_nc_v4_b32(hp);
            for i in 0..4 {
                let (a, b) = k.bf16x2_to_f32_pair(hv[i]);
                let hp2 = k.f32_pair_to_f16x2(a, b);
                k.emit(format!("mov.b32 {}, {hp2};", h2[i]));
            }
            k.emit_label(&l_skld);
            let sx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {sx}, {lt}, {k_slice}, {d_in};"));
            k.emit(format!("mad.lo.u32 {sx}, {sx}, 2, {act_smem};"));
            k.emit(format!(
                "st.shared.v4.b32 [{sx}], {{{}, {}, {}, {}}};",
                h2[0], h2[1], h2[2], h2[3]
            ));
        }
        k.emit_label(&l_st_skip);
        k.bar_sync();

        let k_loc = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {k_loc}, {hw_lane}, {};", if use_v4 { 5 } else { 4 }));
        let gk = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gk}, {k_base}, {k_loc};"));
        let p_kin = k.reg(PtxType::Pred);
        let p_work = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_kin}, {gk}, {inter_dim};"));
        k.emit(format!("and.pred {p_work}, {p_row}, {p_kin};"));
        let l_ab = k.label(&format!("ab_{tag}"));
        k.bra_if_not(p_work, &l_ab);
        {
            let kb = k.reg(PtxType::U32);
            let kblk = k.reg(PtxType::U32);
            k.emit(format!("shr.u32 {kb}, {gk}, 1;"));
            k.emit(format!("shr.u32 {kblk}, {gk}, 4;"));
            let wp = k.addr_add_u32_elem(w_base, kb, 1);
            let sp = k.addr_add_u32_elem(s_base, kblk, 1);

            if use_v4 {
                let raw = k.ld_global_nc_v4_stream(wp, pol);
                let sc16 = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {sc16}, [{sp}];"));
                let (fs0, fs1) = k.e4m3x2_u16_to_f32_pair(sc16);
                for (bhalf, bs) in [(0usize, fs0), (1usize, fs1)] {
                    let p0 = k.e2m1x8_to_f16x2x4(raw[bhalf * 2]);
                    let p1 = k.e2m1x8_to_f16x2x4(raw[bhalf * 2 + 1]);
                    let w8 = [p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3]];
                    let l_td = k.label(&format!("td_{tag}_{bhalf}"));
                    for lt in 0..T_CHUNK {
                        let p_lt = k.reg(PtxType::Pred);
                        k.emit(format!("setp.ge.u32 {p_lt}, {lt}, {n_act};"));
                        k.bra_if(p_lt, &l_td);
                        let sx = k.reg(PtxType::U32);
                        k.emit(format!("mad.lo.u32 {sx}, {lt}, {k_slice}, {k_loc};"));
                        k.emit(format!("mad.lo.u32 {sx}, {sx}, 2, {act_smem};"));
                        let mut xs = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
                        for ch in 0..2usize {
                            let a = k.reg(PtxType::B32);
                            let b = k.reg(PtxType::B32);
                            let cc = k.reg(PtxType::B32);
                            let dd = k.reg(PtxType::B32);
                            let off = bhalf * 32 + ch * 16;
                            k.emit(format!(
                                "ld.shared.v4.b32 {{{a}, {b}, {cc}, {dd}}}, [{sx}+{off}];"
                            ));
                            xs[ch * 4] = a;
                            xs[ch * 4 + 1] = b;
                            xs[ch * 4 + 2] = cc;
                            xs[ch * 4 + 3] = dd;
                        }
                        let pa = k.reg(PtxType::B32);
                        k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", w8[0], xs[0]));
                        for m in 1..8 {
                            k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", w8[m], xs[m]));
                        }
                        let (s0, s1) = k.f16x2_to_f32_pair(pa);
                        let sum16 = k.reg(PtxType::F32);
                        k.emit(format!("add.f32 {sum16}, {s0}, {s1};"));
                        k.emit(format!("fma.rn.f32 {}, {sum16}, {bs}, {};", acc[lt], acc[lt]));
                    }
                    k.emit_label(&l_td);
                }
            } else {
                let raw = k.ld_global_nc_v2_stream(wp, pol);
                let sc_u32 = k.reg(PtxType::U32);
                k.emit(format!("ld.global.nc.u8 {sc_u32}, [{sp}];"));
                let bs = k.e4m3_to_f32_exact(sc_u32);
                let p0 = k.e2m1x8_to_f16x2x4(raw[0]);
                let p1 = k.e2m1x8_to_f16x2x4(raw[1]);
                let w8 = [p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3]];
                let l_td = k.label(&format!("td_{tag}"));
                for lt in 0..T_CHUNK {
                    let p_lt = k.reg(PtxType::Pred);
                    k.emit(format!("setp.ge.u32 {p_lt}, {lt}, {n_act};"));
                    k.bra_if(p_lt, &l_td);
                    let sx = k.reg(PtxType::U32);
                    k.emit(format!("mad.lo.u32 {sx}, {lt}, {k_slice}, {k_loc};"));
                    k.emit(format!("mad.lo.u32 {sx}, {sx}, 2, {act_smem};"));
                    let mut xs = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
                    for ch in 0..2usize {
                        let a = k.reg(PtxType::B32);
                        let b = k.reg(PtxType::B32);
                        let cc = k.reg(PtxType::B32);
                        let dd = k.reg(PtxType::B32);
                        let off = ch * 16;
                        k.emit(format!(
                            "ld.shared.v4.b32 {{{a}, {b}, {cc}, {dd}}}, [{sx}+{off}];"
                        ));
                        xs[ch * 4] = a;
                        xs[ch * 4 + 1] = b;
                        xs[ch * 4 + 2] = cc;
                        xs[ch * 4 + 3] = dd;
                    }
                    let pa = k.reg(PtxType::B32);
                    k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", w8[0], xs[0]));
                    for m in 1..8 {
                        k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", w8[m], xs[m]));
                    }
                    let (s0, s1) = k.f16x2_to_f32_pair(pa);
                    let sum16 = k.reg(PtxType::F32);
                    k.emit(format!("add.f32 {sum16}, {s0}, {s1};"));
                    k.emit(format!("fma.rn.f32 {}, {sum16}, {bs}, {};", acc[lt], acc[lt]));
                }
                k.emit_label(&l_td);
            }
        }
        k.emit_label(&l_ab);
        k.bar_sync();

        k.emit(format!("add.u32 {k_base}, {k_base}, {k_slice};"));
        k.bra(&l_kb);
    };

    emit_multi_dn(k, true, "v4");
    k.emit_label(&l_mv2_entry);
    emit_multi_dn(k, false, "v2");
    k.emit_label(&l_kb_end);

    let l_pass_next = k.label("pnext");
    let p_wr = k.reg(PtxType::Pred);
    k.emit(format!("and.pred {p_wr}, {p_hl0}, {p_row};"));
    for lt in 0..T_CHUNK {
        let p_lt = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_lt}, {lt}, {n_act};"));
        k.bra_if(p_lt, &l_pass_next);

        let rsum = k.halfwarp_reduce_sum_f32(acc[lt]);
        let l_skst = k.label("skst");
        k.bra_if_not(p_wr, &l_skst);

        let gt_ap = k.reg(PtxType::U32);
        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt_ap}, {act_gt_smem}, {};", lt * 4));
        k.emit(format!("ld.shared.u32 {gt}, [{gt_ap}];"));
        let w_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {w_idx}, {u_idx}, {t_count}, {gt};"));
        let wp = k.addr_add_u32_elem(tok_weights, w_idx, 4);
        let kp = k.addr_add_u32_elem(tok_kslots, w_idx, 4);
        let rw = k.reg(PtxType::F32);
        let k_sl = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.f32 {rw}, [{wp}];"));
        k.emit(format!("ld.global.nc.u32 {k_sl}, [{kp}];"));
        let tot_mul = k.reg(PtxType::F32);
        let tot = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {tot_mul}, {sc2}, {rw};"));
        k.emit(format!("mul.f32 {tot}, {rsum}, {tot_mul};"));
        let y_slot = k.reg(PtxType::U32);
        let y_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {y_slot}, {gt}, {top_k}, {k_sl};"));
        k.emit(format!("mad.lo.u32 {y_idx}, {y_slot}, {h_dim}, {row};"));
        let yp = k.addr_add_u32_elem(y_accum, y_idx, 4);
        k.emit(format!("st.global.f32 [{yp}], {tot};"));
        k.emit_label(&l_skst);
    }

    k.emit_label(&l_pass_next);
    let p_more = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_more}, {rem_mask}, 0;"));
    k.bra_if(p_more, &l_done);
    k.bar_sync();
    k.bra(&l_pass);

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
