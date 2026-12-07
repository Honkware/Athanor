use super::builder::{PtxKernel, PtxModule, PtxReg, PtxTarget, PtxType};

pub fn build_lm_head_dflash_module(target: PtxTarget) -> String {
    let mut m = PtxModule::new(target);

    m.add_kernel("hypercone_sketch_and_norm", emit_hypercone_sketch_and_norm);
    m.add_kernel("hypercone_init_best", emit_hypercone_init_best);
    m.add_kernel("hypercone_hot_bf16", emit_hypercone_hot_bf16);
    m.add_kernel("hypercone_hot_nvfp4", emit_hypercone_hot_nvfp4);
    m.add_kernel("hypercone_screen_cones", emit_hypercone_screen_cones);
    m.add_kernel("hypercone_eval_surviving_bf16", emit_hypercone_eval_surviving_bf16);
    m.add_kernel("hypercone_eval_surviving_nvfp4", emit_hypercone_eval_surviving_nvfp4);
    m.add_kernel("lm_head_full_argmax_bf16", emit_lm_head_full_argmax_bf16);
    m.add_kernel("lm_head_full_argmax_fp8", emit_lm_head_full_argmax_fp8);
    m.add_kernel("lm_head_full_argmax_nvfp4", emit_lm_head_full_argmax_nvfp4);
    m.add_kernel("lm_head_residual_l2_nvfp4", emit_lm_head_residual_l2_nvfp4);
    m.add_kernel("lm_head_norm_and_hot_bf16", emit_lm_head_norm_and_hot_bf16);
    m.add_kernel("lm_head_screen_nvfp4_exact", emit_lm_head_screen_nvfp4_exact);
    m.add_kernel("lm_head_screen_nvfp4_exact_t1", emit_lm_head_screen_nvfp4_exact_t1);
    m.add_kernel("lm_head_verify_surviving_bf16", emit_lm_head_verify_surviving_bf16);
    m.add_kernel("lm_head_unpack_argmax", emit_lm_head_unpack_argmax);
    m.add_kernel("lm_head_logits_bf16", emit_lm_head_logits_bf16);
    m.add_kernel("lm_head_logits_fp8", emit_lm_head_logits_fp8);
    m.add_kernel("lm_head_logits_nvfp4", emit_lm_head_logits_nvfp4);
    m.add_kernel("lm_head_topk_bf16", emit_lm_head_topk_bf16);
    m.add_kernel("lm_head_topk_fp8", emit_lm_head_topk_fp8);
    m.add_kernel("lm_head_topk_nvfp4", emit_lm_head_topk_nvfp4);
    m.add_kernel("lm_head_topk_reduce", emit_lm_head_topk_reduce);
    m.add_kernel("verify_greedy_and_roll", emit_verify_greedy_and_roll);

    m.add_kernel("dflash_capture_tap", emit_dflash_capture_tap);
    m.add_kernel("dflash_rmsnorm", emit_dflash_rmsnorm);
    m.add_kernel("dflash_grouped_dyn_conv", emit_dflash_grouped_dyn_conv);
    m.add_kernel("dflash_kv_norm_rope_append", emit_dflash_kv_norm_rope_append);
    m.add_kernel("dflash_rope_swa_attn", emit_dflash_rope_swa_attn);
    m.add_kernel("dflash_add_bf16", emit_dflash_add_bf16);
    m.add_kernel("dflash_top16_stage1_bf16", emit_dflash_top16_stage1_bf16);
    m.add_kernel("dflash_top16_stage1_nvfp4", emit_dflash_top16_stage1_nvfp4);
    m.add_kernel("dflash_top16_reduce", emit_dflash_top16_reduce);
    m.add_kernel("dflash_candidate_selector", emit_dflash_candidate_selector);

    m.finish()
}

/// Computes `h_norm[t] = ||h[t]||_2` and normalized 16-D Rademacher sketch `h_sketch[t, 0..16]`.
/// `rademacher_signs` `[16, h_dim]` stores `i8` signs `{-1, +1}`.
/// Grid: `(t_count, 1, 1)`, Block: `256`.
fn emit_hypercone_sketch_and_norm(k: &mut PtxKernel) {
    let h = k.param_u64("h");
    let rademacher_signs = k.param_u64("rademacher_signs");
    let out_norm = k.param_u64("out_norm");
    let out_sketch = k.param_u64("out_sketch");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(256);
    // SMEM: 17 * 8 warps * 4 B = 544 B + 16 sketch floats (64 B) = 640 B.
    let smem = k.static_smem_u32(640);
    let tid = k.tid_x();
    let t_idx = k.ctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);

    let mut acc = [PtxReg { id: 0, ty: PtxType::F32 }; 17];
    for i in 0..17 {
        acc[i] = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {}, 0f00000000;", acc[i]));
    }

    let d = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d}, {tid};"));
    let l_d = k.label("d");
    let l_d_end = k.label("d_end");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_d);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
    k.bra_if(p_d, &l_d_end);

    let hi = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {hi}, {t_idx}, {h_dim}, {d};"));
    let hp = k.addr_add_u32_elem(h, hi, 2);
    let hr = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {hr}, [{hp}];"));
    let hf = k.bf16_to_f32(hr);
    k.emit(format!("fma.rn.f32 {}, {hf}, {hf}, {};", acc[16], acc[16]));

    for s in 0..16u32 {
        let s_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {s_idx}, {s}, {h_dim}, {d};"));
        let sp = k.addr_add_u32_elem(rademacher_signs, s_idx, 1);
        let sv = k.reg(PtxType::S32);
        let sf = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.s8 {sv}, [{sp}];"));
        k.emit(format!("cvt.rn.f32.s32 {sf}, {sv};"));
        k.emit(format!("fma.rn.f32 {}, {hf}, {sf}, {};", acc[s as usize], acc[s as usize]));
    }

    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_d);
    k.emit_label(&l_d_end);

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

    for i in 0..17u32 {
        let ws = k.warp_reduce_sum_f32(acc[i as usize]);
        let wp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {wp}, {i}, 8, {wid};"));
        k.emit(format!("mad.lo.u32 {wp}, {wp}, 4, {smem};"));
        k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {ws};"));
    }
    k.bar_sync();

    let sketch_sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sketch_sq}, 0f00000000;"));
    let mut tot = [PtxReg { id: 0, ty: PtxType::F32 }; 17];
    for i in 0..17u32 {
        let v = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {v}, 0f00000000;"));
        let lp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {lp}, {i}, 8, {lane};"));
        k.emit(format!("mad.lo.u32 {lp}, {lp}, 4, {smem};"));
        k.emit(format!("@{p_act8} ld.shared.f32 {v}, [{lp}];"));
        tot[i as usize] = k.warp_reduce_sum_f32(v);
        if i < 16 {
            k.emit(format!("fma.rn.f32 {sketch_sq}, {}, {}, {sketch_sq};", tot[i as usize], tot[i as usize]));
        }
    }

    let hnorm = k.reg(PtxType::F32);
    k.emit(format!("sqrt.approx.ftz.f32 {hnorm}, {};", tot[16]));
    let onp = k.addr_add_u32_elem(out_norm, t_idx, 4);
    k.emit(format!("@{p_t0} st.global.f32 [{onp}], {hnorm};"));

    // Normalize 16-D sketch by 0.25 (= 1/sqrt(16) Rademacher scale) and divide by ||sketch|| or ||h||:
    // keep raw orthogonal unit direction `u_sketch = sketch / max(||sketch||, 1e-6)` plus scaled norm.
    k.emit(format!("max.f32 {sketch_sq}, {sketch_sq}, 0f2b8cbccc;"));
    let sinv = k.reg(PtxType::F32);
    k.emit(format!("rsqrt.approx.ftz.f32 {sinv}, {sketch_sq};"));
    for s in 0..16u32 {
        let val = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {val}, {}, {sinv};", tot[s as usize]));
        let s_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {s_idx}, {t_idx}, 16, {s};"));
        let sp = k.addr_add_u32_elem(out_sketch, s_idx, 4);
        k.emit(format!("@{p_t0} st.global.f32 [{sp}], {val};"));
    }

    k.emit_label(&l_done);
    k.ret();
}

/// Initializes `best_packed_u64[t]` to `-inf` packed score, plus zeros `surv_counts[t]`.
fn emit_hypercone_init_best(k: &mut PtxKernel) {
    let best_packed = k.param_u64("best_packed");
    let surv_counts = k.param_u64("surv_counts");
    let t_count = k.param_u32("t_count");

    k.set_maxntid(64);
    let idx = k.tid_x();
    let p = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p}, {idx}, {t_count};"));
    let l_done = k.label("done");
    k.bra_if(p, &l_done);
    k.pdl_wait();
    let neg_inf = k.reg(PtxType::F32);
    let id0 = k.reg(PtxType::U32);
    k.emit(format!("mov.f32 {neg_inf}, 0fff800000;"));
    k.emit(format!("mov.u32 {id0}, 0xffffffff;"));
    let pk = k.pack_score_id_u64(neg_inf, id0);
    let bp = k.addr_add_u32_elem(best_packed, idx, 8);
    let sp = k.addr_add_u32_elem(surv_counts, idx, 4);
    k.emit(format!("st.global.u64 [{bp}], {pk};"));
    k.emit(format!("st.global.u32 [{sp}], 0;"));
    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

fn emit_hypercone_hot_bf16(k: &mut PtxKernel) {
    let h = k.param_u64("h");
    let lm_w = k.param_u64("lm_w");
    let hot_ids = k.param_u64("hot_ids");
    let best_packed = k.param_u64("best_packed");
    let t_count = k.param_u32("t_count");
    let n_hot = k.param_u32("n_hot");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);

    let hi_pos = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {hi_pos}, {cid}, 4, {wid};"));
    let p_h = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_h}, {hi_pos}, {n_hot};"));
    k.bra_if(p_h, &l_done);

    let hp_id = k.addr_add_u32_elem(hot_ids, hi_pos, 4);
    let tok_id = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {tok_id}, [{hp_id}];"));

    emit_vocab_row_dot_bf16(k, h, lm_w, best_packed, t_idx, tok_id, h_dim, lane);

    k.emit_label(&l_done);
    k.ret();
}

fn emit_hypercone_hot_nvfp4(k: &mut PtxKernel) {
    let h = k.param_u64("h");
    let lm_packed = k.param_u64("lm_packed");
    let lm_scales = k.param_u64("lm_scales");
    let lm_scale2 = k.param_u64("lm_scale2");
    let hot_ids = k.param_u64("hot_ids");
    let best_packed = k.param_u64("best_packed");
    let t_count = k.param_u32("t_count");
    let n_hot = k.param_u32("n_hot");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(128);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);

    let hi_pos = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {hi_pos}, {cid}, 4, {wid};"));
    let p_h = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_h}, {hi_pos}, {n_hot};"));
    k.bra_if(p_h, &l_done);

    let hp_id = k.addr_add_u32_elem(hot_ids, hi_pos, 4);
    let tok_id = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {tok_id}, [{hp_id}];"));

    emit_vocab_row_dot_nvfp4(
        k, h, lm_packed, lm_scales, lm_scale2, best_packed, t_idx, tok_id, h_dim, lane, pol,
    );

    k.emit_label(&l_done);
    k.ret();
}

/// Screens `n_clusters` cones via exact full-dim dual spherical + orthogonal cone upper bound:
/// `alpha = c_dot * inv_mu_norm[c]`, `h_perp = sqrt(max(hn^2 - alpha^2, 0))`,
/// `dual_ub = min(c_dot + r_ball * hn, max(c_max*alpha, c_min*alpha) + r_perp_max * h_perp) + 1e-3 * hn`.
/// If `dual_ub >= tau_t`, appends `c_idx` to `surv_clusters[t]`.
/// Grid: `(n_clusters, t_count, 1)`, Block: `128`.
fn emit_hypercone_screen_cones(k: &mut PtxKernel) {
    let h = k.param_u64("h");
    let h_norm = k.param_u64("h_norm");
    let centroids = k.param_u64("centroids");
    let rad = k.param_u64("rad");
    let inv_mu_norm = k.param_u64("inv_mu_norm");
    let c_min = k.param_u64("c_min");
    let c_max = k.param_u64("c_max");
    let r_perp_max = k.param_u64("r_perp_max");
    let best_packed = k.param_u64("best_packed");
    let surv_clusters = k.param_u64("surv_clusters");
    let surv_counts = k.param_u64("surv_counts");
    let t_count = k.param_u32("t_count");
    let n_clusters = k.param_u32("n_clusters");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(32);
    let tid = k.tid_x();
    let c_idx = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    let p_c = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.emit(format!("setp.ge.u32 {p_c}, {c_idx}, {n_clusters};"));
    k.bra_if(p_t, &l_done);
    k.bra_if(p_c, &l_done);

    // Dot product <h[t], centroid[c]> across 128 threads.
    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d}, {tid}, 1;"));
    let l_d = k.label("d");
    let l_d_end = k.label("d_end");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_d);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
    k.bra_if(p_d, &l_d_end);
    let hi = k.reg(PtxType::U32);
    let ci = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {hi}, {t_idx}, {h_dim}, {d};"));
    k.emit(format!("mad.lo.u32 {ci}, {c_idx}, {h_dim}, {d};"));
    let hp = k.addr_add_u32_elem(h, hi, 2);
    let cp = k.addr_add_u32_elem(centroids, ci, 2);
    let hr = k.reg(PtxType::B32);
    let cr = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {hr}, [{hp}];"));
    k.emit(format!("ld.global.nc.b32 {cr}, [{cp}];"));
    let (h0, h1) = k.bf16x2_to_f32_pair(hr);
    let (c0, c1) = k.bf16x2_to_f32_pair(cr);
    k.emit(format!("fma.rn.f32 {acc}, {h0}, {c0}, {acc};"));
    k.emit(format!("fma.rn.f32 {acc}, {h1}, {c1}, {acc};"));
    k.emit(format!("add.u32 {d}, {d}, 256;"));
    k.bra(&l_d);
    k.emit_label(&l_d_end);

    let ws = k.warp_reduce_sum_f32(acc);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let wp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {ws};"));
    k.bar_sync();

    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    k.bra_if_not(p_t0, &l_done);

    let c_dot = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {c_dot}, 0f00000000;"));
    for w in 0..4u32 {
        let v = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {v}, [{smem}+{}];", w * 4));
        k.emit(format!("add.f32 {c_dot}, {c_dot}, {v};"));
    }

    let hnp = k.addr_add_u32_elem(h_norm, t_idx, 4);
    let rp = k.addr_add_u32_elem(rad, c_idx, 4);
    let imnp = k.addr_add_u32_elem(inv_mu_norm, c_idx, 4);
    let cminp = k.addr_add_u32_elem(c_min, c_idx, 4);
    let cmaxp = k.addr_add_u32_elem(c_max, c_idx, 4);
    let rpp = k.addr_add_u32_elem(r_perp_max, c_idx, 4);
    let hn = k.reg(PtxType::F32);
    let rv = k.reg(PtxType::F32);
    let imnv = k.reg(PtxType::F32);
    let cminv = k.reg(PtxType::F32);
    let cmaxv = k.reg(PtxType::F32);
    let rpv = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {hn}, [{hnp}];"));
    k.emit(format!("ld.global.nc.f32 {rv}, [{rp}];"));
    k.emit(format!("ld.global.nc.f32 {imnv}, [{imnp}];"));
    k.emit(format!("ld.global.nc.f32 {cminv}, [{cminp}];"));
    k.emit(format!("ld.global.nc.f32 {cmaxv}, [{cmaxp}];"));
    k.emit(format!("ld.global.nc.f32 {rpv}, [{rpp}];"));

    let ball_ub = k.reg(PtxType::F32);
    k.emit(format!("fma.rn.f32 {ball_ub}, {rv}, {hn}, {c_dot};"));

    let alpha = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {alpha}, {c_dot}, {imnv};"));
    let hn2 = k.reg(PtxType::F32);
    let a2 = k.reg(PtxType::F32);
    let perp_sq = k.reg(PtxType::F32);
    let h_perp = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {hn2}, {hn}, {hn};"));
    k.emit(format!("mul.f32 {a2}, {alpha}, {alpha};"));
    k.emit(format!("sub.f32 {perp_sq}, {hn2}, {a2};"));
    k.emit(format!("max.f32 {perp_sq}, {perp_sq}, 0f00000000;"));
    k.emit(format!("sqrt.approx.ftz.f32 {h_perp}, {perp_sq};"));

    let pr_max = k.reg(PtxType::F32);
    let pr_min = k.reg(PtxType::F32);
    let cone_proj = k.reg(PtxType::F32);
    let cone_ub = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {pr_max}, {cmaxv}, {alpha};"));
    k.emit(format!("mul.f32 {pr_min}, {cminv}, {alpha};"));
    k.emit(format!("max.f32 {cone_proj}, {pr_max}, {pr_min};"));
    k.emit(format!("fma.rn.f32 {cone_ub}, {rpv}, {h_perp}, {cone_proj};"));

    let dual_ub = k.reg(PtxType::F32);
    k.emit(format!("min.f32 {dual_ub}, {ball_ub}, {cone_ub};"));
    k.emit(format!("fma.rn.f32 {dual_ub}, {hn}, 0f3a83126f, {dual_ub};")); // + 1e-3 * hn

    // Unpack current threshold tau_t from best_packed[t].
    let bp = k.addr_add_u32_elem(best_packed, t_idx, 8);
    let packed = k.reg(PtxType::U64);
    k.emit(format!("ld.global.u64 {packed}, [{bp}];"));
    let pk_hi = k.reg(PtxType::U64);
    let key32 = k.reg(PtxType::U32);
    k.emit(format!("shr.u64 {pk_hi}, {packed}, 32;"));
    k.emit(format!("cvt.u32.u64 {key32}, {pk_hi};"));
    let sgn = k.reg(PtxType::U32);
    let p_pos = k.reg(PtxType::Pred);
    let dec_pos = k.reg(PtxType::U32);
    let dec_neg = k.reg(PtxType::U32);
    let fb = k.reg(PtxType::U32);
    let tau = k.reg(PtxType::F32);
    k.emit(format!("and.b32 {sgn}, {key32}, 0x80000000;"));
    k.emit(format!("setp.ne.u32 {p_pos}, {sgn}, 0;"));
    k.emit(format!("and.b32 {dec_pos}, {key32}, 0x7fffffff;"));
    k.emit(format!("not.b32 {dec_neg}, {key32};"));
    k.emit(format!("selp.u32 {fb}, {dec_pos}, {dec_neg}, {p_pos};"));
    k.emit(format!("mov.b32 {tau}, {fb};"));

    let p_keep = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.f32 {p_keep}, {dual_ub}, {tau};"));
    k.bra_if_not(p_keep, &l_done);

    let scp = k.addr_add_u32_elem(surv_counts, t_idx, 4);
    let slot = k.reg(PtxType::U32);
    k.emit(format!("atom.global.add.u32 {slot}, [{scp}], 1;"));
    let out_slot = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {out_slot}, {t_idx}, {n_clusters}, {slot};"));
    let op = k.addr_add_u32_elem(surv_clusters, out_slot, 4);
    k.emit(format!("st.global.u32 [{op}], {c_idx};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Evaluates surviving cluster members (up to `cluster_size` rows per cluster) in BF16.
/// Grid: `(n_clusters * cluster_size / 4, t_count, 1)`, Block: `128`.
fn emit_hypercone_eval_surviving_bf16(k: &mut PtxKernel) {
    let h = k.param_u64("h");
    let lm_w = k.param_u64("lm_w");
    let surv_clusters = k.param_u64("surv_clusters");
    let surv_counts = k.param_u64("surv_counts");
    let cluster_starts = k.param_u64("cluster_starts");
    let cluster_lens = k.param_u64("cluster_lens");
    let sorted_ids = k.param_u64("sorted_ids");
    let best_packed = k.param_u64("best_packed");
    let t_count = k.param_u32("t_count");
    let n_clusters = k.param_u32("n_clusters");
    let cluster_size = k.param_u32("cluster_size");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);

    let row_in_grid = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row_in_grid}, {cid}, 4, {wid};"));
    let s_slot = k.reg(PtxType::U32);
    let sub_r = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {s_slot}, {row_in_grid}, {cluster_size};"));
    k.emit(format!("rem.u32 {sub_r}, {row_in_grid}, {cluster_size};"));

    let scp = k.addr_add_u32_elem(surv_counts, t_idx, 4);
    let scnt = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {scnt}, [{scp}];"));
    let p_s = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_s}, {s_slot}, {scnt};"));
    k.bra_if(p_s, &l_done);

    let sc_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sc_idx}, {t_idx}, {n_clusters}, {s_slot};"));
    let cid_p = k.addr_add_u32_elem(surv_clusters, sc_idx, 4);
    let cl_id = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {cl_id}, [{cid_p}];"));

    let clp_len = k.addr_add_u32_elem(cluster_lens, cl_id, 4);
    let cl_len = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {cl_len}, [{clp_len}];"));
    let p_sub = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_sub}, {sub_r}, {cl_len};"));
    k.bra_if(p_sub, &l_done);

    let clp_st = k.addr_add_u32_elem(cluster_starts, cl_id, 4);
    let cl_start = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {cl_start}, [{clp_st}];"));
    let ord = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {ord}, {cl_start}, {sub_r};"));
    let tp = k.addr_add_u32_elem(sorted_ids, ord, 4);
    let tok_id = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {tok_id}, [{tp}];"));

    emit_vocab_row_dot_bf16(k, h, lm_w, best_packed, t_idx, tok_id, h_dim, lane);

    k.emit_label(&l_done);
    k.ret();
}

fn emit_hypercone_eval_surviving_nvfp4(k: &mut PtxKernel) {
    let h = k.param_u64("h");
    let lm_packed = k.param_u64("lm_packed");
    let lm_scales = k.param_u64("lm_scales");
    let lm_scale2 = k.param_u64("lm_scale2");
    let surv_clusters = k.param_u64("surv_clusters");
    let surv_counts = k.param_u64("surv_counts");
    let cluster_starts = k.param_u64("cluster_starts");
    let cluster_lens = k.param_u64("cluster_lens");
    let sorted_ids = k.param_u64("sorted_ids");
    let best_packed = k.param_u64("best_packed");
    let t_count = k.param_u32("t_count");
    let n_clusters = k.param_u32("n_clusters");
    let cluster_size = k.param_u32("cluster_size");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(128);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);

    let row_in_grid = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row_in_grid}, {cid}, 4, {wid};"));
    let s_slot = k.reg(PtxType::U32);
    let sub_r = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {s_slot}, {row_in_grid}, {cluster_size};"));
    k.emit(format!("rem.u32 {sub_r}, {row_in_grid}, {cluster_size};"));

    let scp = k.addr_add_u32_elem(surv_counts, t_idx, 4);
    let scnt = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {scnt}, [{scp}];"));
    let p_s = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_s}, {s_slot}, {scnt};"));
    k.bra_if(p_s, &l_done);

    let sc_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sc_idx}, {t_idx}, {n_clusters}, {s_slot};"));
    let cid_p = k.addr_add_u32_elem(surv_clusters, sc_idx, 4);
    let cl_id = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {cl_id}, [{cid_p}];"));

    let clp_len = k.addr_add_u32_elem(cluster_lens, cl_id, 4);
    let cl_len = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {cl_len}, [{clp_len}];"));
    let p_sub = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_sub}, {sub_r}, {cl_len};"));
    k.bra_if(p_sub, &l_done);

    let clp_st = k.addr_add_u32_elem(cluster_starts, cl_id, 4);
    let cl_start = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {cl_start}, [{clp_st}];"));
    let ord = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {ord}, {cl_start}, {sub_r};"));
    let tp = k.addr_add_u32_elem(sorted_ids, ord, 4);
    let tok_id = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {tok_id}, [{tp}];"));

    emit_vocab_row_dot_nvfp4(
        k, h, lm_packed, lm_scales, lm_scale2, best_packed, t_idx, tok_id, h_dim, lane, pol,
    );

    k.emit_label(&l_done);
    k.ret();
}

fn emit_lm_head_full_argmax_bf16(k: &mut PtxKernel) {
    const CHUNK_T: usize = 8;
    let h = k.param_u64("h");
    let lm_w = k.param_u64("lm_w");
    let best_packed = k.param_u64("best_packed");
    let t_count = k.param_u32("t_count");
    let vocab_size = k.param_u32("vocab_size");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(128);
    let h_smem = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let n_parts = k.nctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let t0 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", CHUNK_T as u32));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_count};"));
    k.bra_if(p_t0, &l_done);

    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_count}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", CHUNK_T as u32));

    // Cooperatively stage h[t0..t0+8, 0..h_dim] into dynamic SMEM (zero-padded for t >= t_cnt).
    let d_st = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d_st}, {tid}, 3;"));
    let l_hs = k.label("hs");
    let l_hse = k.label("hse");
    let p_hs = k.reg(PtxType::Pred);
    k.emit_label(&l_hs);
    k.emit(format!("setp.ge.u32 {p_hs}, {d_st}, {h_dim};"));
    k.bra_if(p_hs, &l_hse);
    for t in 0..CHUNK_T {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_t}, {t}, {t_cnt};"));
        let mut hv = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        for r in &mut hv {
            *r = k.reg(PtxType::B32);
            k.emit(format!("mov.b32 {r}, 0;"));
        }
        let l_skip_h = k.label("hsk");
        k.bra_if_not(p_t, &l_skip_h);
        let gt = k.reg(PtxType::U32);
        let hi = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t};"));
        k.emit(format!("mad.lo.u32 {hi}, {gt}, {h_dim}, {d_st};"));
        let hp = k.addr_add_u32_elem(h, hi, 2);
        let loaded = k.ld_global_nc_v4_b32(hp);
        for (dst, src) in hv.iter().zip(loaded.iter()) {
            k.emit(format!("mov.b32 {dst}, {src};"));
        }
        k.emit_label(&l_skip_h);
        let si = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {si}, {t}, {h_dim}, {d_st};"));
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {si}, 2, {h_smem};"));
        k.emit(format!(
            "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
            hv[0], hv[1], hv[2], hv[3]
        ));
    }
    k.emit(format!("add.u32 {d_st}, {d_st}, 1024;"));
    k.bra(&l_hs);
    k.emit_label(&l_hse);
    k.bar_sync();

    let gid = k.reg(PtxType::U32);
    let tig = k.reg(PtxType::U32);
    let quad_base = k.reg(PtxType::U32);
    let tig_half = k.reg(PtxType::U32);
    let src_lane_lo = k.reg(PtxType::U32);
    let src_lane_hi = k.reg(PtxType::U32);
    let tig_lsb = k.reg(PtxType::U32);
    let p_odd_tig = k.reg(PtxType::Pred);
    k.emit(format!("shr.u32 {gid}, {lane}, 2;"));
    k.emit(format!("and.b32 {tig}, {lane}, 3;"));
    k.emit(format!("and.b32 {quad_base}, {lane}, 28;"));
    k.emit(format!("shr.u32 {tig_half}, {tig}, 1;"));
    k.emit(format!("or.b32 {src_lane_lo}, {quad_base}, {tig_half};"));
    k.emit(format!("or.b32 {src_lane_hi}, {src_lane_lo}, 2;"));
    k.emit(format!("and.b32 {tig_lsb}, {tig}, 1;"));
    k.emit(format!("setp.ne.u32 {p_odd_tig}, {tig_lsb}, 0;"));

    let tig2 = k.reg(PtxType::U32);
    let tig4 = k.reg(PtxType::U32);
    let gid_h = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {tig2}, {tig}, 1;"));
    k.emit(format!("shl.b32 {tig4}, {tig}, 2;"));
    k.emit(format!("mul.lo.u32 {gid_h}, {gid}, {h_dim};"));

    let mut best_s = [PtxReg { id: 0, ty: PtxType::F32 }; 2];
    let mut best_id = [PtxReg { id: 0, ty: PtxType::U32 }; 2];
    for p in 0..2 {
        best_s[p] = k.reg(PtxType::F32);
        best_id[p] = k.reg(PtxType::U32);
        k.emit(format!("mov.f32 {}, 0fff800000;", best_s[p]));
        k.emit(format!("mov.u32 {}, 0xffffffff;", best_id[p]));
    }

    // 4 warps * 16 rows/warp = 64 rows/CTA/iter.
    let row_step = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_step}, {n_parts}, 6;"));
    let row_base = k.reg(PtxType::U32);
    let cta_warp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {cta_warp}, {cid}, 4, {wid};"));
    k.emit(format!("shl.b32 {row_base}, {cta_warp}, 4;"));

    let l_row = k.label("row");
    let l_row_end = k.label("row_end");
    let p_row = k.reg(PtxType::Pred);
    k.emit_label(&l_row);
    k.emit(format!("setp.ge.u32 {p_row}, {row_base}, {vocab_size};"));
    k.bra_if(p_row, &l_row_end);

    let row_lo = k.reg(PtxType::U32);
    let row_hi = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {row_lo}, {row_base}, {gid};"));
    k.emit(format!("add.u32 {row_hi}, {row_lo}, 8;"));
    let p_lo = k.reg(PtxType::Pred);
    let p_hi = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_lo}, {row_lo}, {vocab_size};"));
    k.emit(format!("setp.lt.u32 {p_hi}, {row_hi}, {vocab_size};"));

    let w_off_lo = k.reg(PtxType::U64);
    let w_off_hi = k.reg(PtxType::U64);
    let w_base_lo = k.reg(PtxType::U64);
    let w_base_hi = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off_lo}, {row_lo}, {h_dim};"));
    k.emit(format!("shl.b64 {w_off_lo}, {w_off_lo}, 1;"));
    k.emit(format!("add.u64 {w_base_lo}, {lm_w}, {w_off_lo};"));
    k.emit(format!("mul.wide.u32 {w_off_hi}, {row_hi}, {h_dim};"));
    k.emit(format!("shl.b64 {w_off_hi}, {w_off_hi}, 1;"));
    k.emit(format!("add.u64 {w_base_hi}, {lm_w}, {w_off_hi};"));

    let mut c = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for r in &mut c {
        *r = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {r}, 0f00000000;"));
    }

    let k_idx = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k_idx}, 0;"));
    let l_d = k.label("d");
    let l_de = k.label("de");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_d);
    k.emit(format!("setp.ge.u32 {p_d}, {k_idx}, {h_dim};"));
    k.bra_if(p_d, &l_de);

    let k_g = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {k_g}, {k_idx}, {tig4};"));
    let p_k_in = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_k_in}, {k_g}, {h_dim};"));
    let p_ld_lo = k.reg(PtxType::Pred);
    let p_ld_hi = k.reg(PtxType::Pred);
    k.emit(format!("and.pred {p_ld_lo}, {p_lo}, {p_k_in};"));
    k.emit(format!("and.pred {p_ld_hi}, {p_hi}, {p_k_in};"));

    let w_lo = [k.reg(PtxType::B32), k.reg(PtxType::B32)];
    k.emit(format!("mov.b32 {}, 0;", w_lo[0]));
    k.emit(format!("mov.b32 {}, 0;", w_lo[1]));
    let l_sk_lo = k.label("sklo");
    k.bra_if_not(p_ld_lo, &l_sk_lo);
    let wp_lo = k.addr_add_u32_elem(w_base_lo, k_g, 2);
    let lv_lo = k.ld_global_nc_v2_stream(wp_lo, pol);
    k.emit(format!("mov.b32 {}, {};", w_lo[0], lv_lo[0]));
    k.emit(format!("mov.b32 {}, {};", w_lo[1], lv_lo[1]));
    k.emit_label(&l_sk_lo);

    let w_hi = [k.reg(PtxType::B32), k.reg(PtxType::B32)];
    k.emit(format!("mov.b32 {}, 0;", w_hi[0]));
    k.emit(format!("mov.b32 {}, 0;", w_hi[1]));
    let l_sk_hi = k.label("skhi");
    k.bra_if_not(p_ld_hi, &l_sk_hi);
    let wp_hi = k.addr_add_u32_elem(w_base_hi, k_g, 2);
    let lv_hi = k.ld_global_nc_v2_stream(wp_hi, pol);
    k.emit(format!("mov.b32 {}, {};", w_hi[0], lv_hi[0]));
    k.emit(format!("mov.b32 {}, {};", w_hi[1], lv_hi[1]));
    k.emit_label(&l_sk_hi);

    // Transpose [row][k_tig*4 .. +4] into m16n8k16 fragments a0,a1,a2,a3 via quad shfl.
    let s0 = k.reg(PtxType::B32);
    let s1 = k.reg(PtxType::B32);
    let a0 = k.reg(PtxType::B32);
    let a1 = k.reg(PtxType::B32);
    let a2 = k.reg(PtxType::B32);
    let a3 = k.reg(PtxType::B32);
    k.emit(format!("shfl.sync.idx.b32 {s0}, {}, {src_lane_lo}, 31, -1;", w_lo[0]));
    k.emit(format!("shfl.sync.idx.b32 {s1}, {}, {src_lane_lo}, 31, -1;", w_lo[1]));
    k.emit(format!("selp.b32 {a0}, {s1}, {s0}, {p_odd_tig};"));
    k.emit(format!("shfl.sync.idx.b32 {s0}, {}, {src_lane_hi}, 31, -1;", w_lo[0]));
    k.emit(format!("shfl.sync.idx.b32 {s1}, {}, {src_lane_hi}, 31, -1;", w_lo[1]));
    k.emit(format!("selp.b32 {a2}, {s1}, {s0}, {p_odd_tig};"));

    k.emit(format!("shfl.sync.idx.b32 {s0}, {}, {src_lane_lo}, 31, -1;", w_hi[0]));
    k.emit(format!("shfl.sync.idx.b32 {s1}, {}, {src_lane_lo}, 31, -1;", w_hi[1]));
    k.emit(format!("selp.b32 {a1}, {s1}, {s0}, {p_odd_tig};"));
    k.emit(format!("shfl.sync.idx.b32 {s0}, {}, {src_lane_hi}, 31, -1;", w_hi[0]));
    k.emit(format!("shfl.sync.idx.b32 {s1}, {}, {src_lane_hi}, 31, -1;", w_hi[1]));
    k.emit(format!("selp.b32 {a3}, {s1}, {s0}, {p_odd_tig};"));

    let b_k0 = k.reg(PtxType::U32);
    let b_k1 = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {b_k0}, {k_idx}, {tig2};"));
    k.emit(format!("add.u32 {b_k1}, {b_k0}, 8;"));
    let p_b0 = k.reg(PtxType::Pred);
    let p_b1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_b0}, {b_k0}, {h_dim};"));
    k.emit(format!("setp.lt.u32 {p_b1}, {b_k1}, {h_dim};"));

    let b_e0 = k.reg(PtxType::U32);
    let sp0 = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {b_e0}, {gid_h}, {b_k0};"));
    k.emit(format!("mad.lo.u32 {sp0}, {b_e0}, 2, {h_smem};"));
    let b0 = k.reg(PtxType::B32);
    let b1 = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {b0}, 0;"));
    k.emit(format!("mov.b32 {b1}, 0;"));
    k.emit(format!("@{p_b0} ld.shared.b32 {b0}, [{sp0}];"));
    k.emit(format!("@{p_b1} ld.shared.b32 {b1}, [{sp0}+16];"));

    k.mma_m16n8k16_bf16_f32([a0, a1, a2, a3], [b0, b1], c);

    k.emit(format!("add.u32 {k_idx}, {k_idx}, 16;"));
    k.bra(&l_d);
    k.emit_label(&l_de);

    // Combine row_lo and row_hi into thread-local running (best_s[2], best_id[2]).
    for p in 0..2 {
        let s_lo = k.reg(PtxType::F32);
        let id_lo = k.reg(PtxType::U32);
        let s_hi = k.reg(PtxType::F32);
        let id_hi = k.reg(PtxType::U32);
        k.emit(format!("selp.f32 {s_lo}, {}, 0fff800000, {p_lo};", c[p]));
        k.emit(format!("selp.u32 {id_lo}, {row_lo}, 0xffffffff, {p_lo};"));
        k.emit(format!("selp.f32 {s_hi}, {}, 0fff800000, {p_hi};", c[p + 2]));
        k.emit(format!("selp.u32 {id_hi}, {row_hi}, 0xffffffff, {p_hi};"));

        for (cand_s, cand_id) in [(s_lo, id_lo), (s_hi, id_hi)] {
            let p_gt = k.reg(PtxType::Pred);
            let p_eq = k.reg(PtxType::Pred);
            let p_lt = k.reg(PtxType::Pred);
            let p_tie = k.reg(PtxType::Pred);
            let p_bet = k.reg(PtxType::Pred);
            k.emit(format!("setp.gt.f32 {p_gt}, {cand_s}, {};", best_s[p]));
            k.emit(format!("setp.eq.f32 {p_eq}, {cand_s}, {};", best_s[p]));
            k.emit(format!("setp.lt.u32 {p_lt}, {cand_id}, {};", best_id[p]));
            k.emit(format!("and.pred {p_tie}, {p_eq}, {p_lt};"));
            k.emit(format!("or.pred {p_bet}, {p_gt}, {p_tie};"));
            k.emit(format!("selp.f32 {}, {cand_s}, {}, {p_bet};", best_s[p], best_s[p]));
            k.emit(format!("selp.u32 {}, {cand_id}, {}, {p_bet};", best_id[p], best_id[p]));
        }
    }

    k.emit(format!("add.u32 {row_base}, {row_base}, {row_step};"));
    k.bra(&l_row);
    k.emit_label(&l_row_end);

    // Reduce once across the 8 row-groups (gid 0..7 => shfl.bfly 16, 8, 4).
    let sh_a = k.reg(PtxType::B32);
    let sh_b = k.reg(PtxType::B32);
    for p in 0..2 {
        for off in [16u32, 8, 4] {
            let os = k.reg(PtxType::F32);
            let oid = k.reg(PtxType::U32);
            k.emit(format!("mov.b32 {sh_a}, {};", best_s[p]));
            k.emit(format!("shfl.sync.bfly.b32 {sh_b}, {sh_a}, {off}, 31, -1;"));
            k.emit(format!("mov.b32 {os}, {sh_b};"));
            k.emit(format!("mov.b32 {sh_a}, {};", best_id[p]));
            k.emit(format!("shfl.sync.bfly.b32 {sh_b}, {sh_a}, {off}, 31, -1;"));
            k.emit(format!("mov.b32 {oid}, {sh_b};"));
            let p_gt = k.reg(PtxType::Pred);
            let p_eq = k.reg(PtxType::Pred);
            let p_lt = k.reg(PtxType::Pred);
            let p_tie = k.reg(PtxType::Pred);
            let p_bet = k.reg(PtxType::Pred);
            k.emit(format!("setp.gt.f32 {p_gt}, {os}, {};", best_s[p]));
            k.emit(format!("setp.eq.f32 {p_eq}, {os}, {};", best_s[p]));
            k.emit(format!("setp.lt.u32 {p_lt}, {oid}, {};", best_id[p]));
            k.emit(format!("and.pred {p_tie}, {p_eq}, {p_lt};"));
            k.emit(format!("or.pred {p_bet}, {p_gt}, {p_tie};"));
            k.emit(format!("selp.f32 {}, {os}, {}, {p_bet};", best_s[p], best_s[p]));
            k.emit(format!("selp.u32 {}, {oid}, {}, {p_bet};", best_id[p], best_id[p]));
        }
    }

    // Only gid == 0 (lanes 0..3 => tig 0..3) write the 8 token slots via parallel 64-bit max atomics.
    let p_g0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_g0}, {gid}, 0;"));
    k.bra_if_not(p_g0, &l_done);
    for p in 0..2u32 {
        let t_slot = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {t_slot}, {tig2}, {p};"));
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_t}, {t_slot}, {t_cnt};"));
        let p_has = k.reg(PtxType::Pred);
        k.emit(format!("setp.ne.u32 {p_has}, {}, 0xffffffff;", best_id[p as usize]));
        let p_emit = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_emit}, {p_t}, {p_has};"));
        let l_sk = k.label("fsk");
        k.bra_if_not(p_emit, &l_sk);
        let pk = k.pack_score_id_u64(best_s[p as usize], best_id[p as usize]);
        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t_slot};"));
        let bp = k.addr_add_u32_elem(best_packed, gt, 8);
        let sink = k.reg(PtxType::U64);
        k.emit(format!("atom.global.max.u64 {sink}, [{bp}], {pk};"));
        k.emit_label(&l_sk);
    }

    k.emit_label(&l_done);
    k.ret();
}

fn emit_lm_head_full_argmax_nvfp4(k: &mut PtxKernel) {
    const CHUNK_T: usize = 8;
    let h = k.param_u64("h");
    let lm_packed = k.param_u64("lm_packed");
    let lm_scales = k.param_u64("lm_scales");
    let lm_scale2 = k.param_u64("lm_scale2");
    let best_packed = k.param_u64("best_packed");
    let t_count = k.param_u32("t_count");
    let vocab_size = k.param_u32("vocab_size");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(128);
    let h_smem = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let n_parts = k.nctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let t0 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", CHUNK_T as u32));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_count};"));
    k.bra_if(p_t0, &l_done);

    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_count}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", CHUNK_T as u32));

    let d_st = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d_st}, {tid}, 3;"));
    let l_hs = k.label("hs");
    let l_hse = k.label("hse");
    let p_hs = k.reg(PtxType::Pred);
    k.emit_label(&l_hs);
    k.emit(format!("setp.ge.u32 {p_hs}, {d_st}, {h_dim};"));
    k.bra_if(p_hs, &l_hse);
    let l_hs_td = k.label("hstd");
    for t in 0..CHUNK_T {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_hs_td);
        let gt = k.reg(PtxType::U32);
        let hi = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t};"));
        k.emit(format!("mad.lo.u32 {hi}, {gt}, {h_dim}, {d_st};"));
        let hp = k.addr_add_u32_elem(h, hi, 2);
        let hv = k.ld_global_nc_v4_b32(hp);
        let mut h2 = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        for i in 0..4 {
            let (a, b) = k.bf16x2_to_f32_pair(hv[i]);
            h2[i] = k.f32_pair_to_f16x2(a, b);
        }
        let si = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {si}, {t}, {h_dim}, {d_st};"));
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {si}, 2, {h_smem};"));
        k.emit(format!(
            "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
            h2[0], h2[1], h2[2], h2[3]
        ));
    }
    k.emit_label(&l_hs_td);
    k.emit(format!("add.u32 {d_st}, {d_st}, 1024;"));
    k.bra(&l_hs);
    k.emit_label(&l_hse);
    k.bar_sync();

    let sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc2}, [{lm_scale2}];"));
    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half_cols}, {h_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {h_dim}, 4;"));

    let mut best_s = [PtxReg { id: 0, ty: PtxType::F32 }; CHUNK_T];
    let mut best_id = [PtxReg { id: 0, ty: PtxType::U32 }; CHUNK_T];
    for t in 0..CHUNK_T {
        best_s[t] = k.reg(PtxType::F32);
        best_id[t] = k.reg(PtxType::U32);
        k.emit(format!("mov.f32 {}, 0fff800000;", best_s[t]));
        k.emit(format!("mov.u32 {}, 0xffffffff;", best_id[t]));
    }

    let row_step = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_step}, {n_parts}, 2;"));
    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid}, 4, {wid};"));
    let l_row = k.label("row");
    let l_row_end = k.label("row_end");
    let p_row = k.reg(PtxType::Pred);
    k.emit_label(&l_row);
    k.emit(format!("setp.ge.u32 {p_row}, {row}, {vocab_size};"));
    k.bra_if(p_row, &l_row_end);

    let w_off = k.reg(PtxType::U64);
    let s_off = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    let s_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off}, {row}, {half_cols};"));
    k.emit(format!("mul.wide.u32 {s_off}, {row}, {blk_cols};"));
    k.emit(format!("add.u64 {w_base}, {lm_packed}, {w_off};"));
    k.emit(format!("add.u64 {s_base}, {lm_scales}, {s_off};"));

    let mut acc = [PtxReg { id: 0, ty: PtxType::F32 }; CHUNK_T];
    for t in 0..CHUNK_T {
        acc[t] = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {}, 0f00000000;", acc[t]));
    }

    let d = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d}, {lane}, 5;"));
    let l_d = k.label("d");
    let l_de = k.label("de");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_d);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
    k.bra_if(p_d, &l_de);

    let kb = k.reg(PtxType::U32);
    let kblk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {kb}, {d}, 1;"));
    k.emit(format!("shr.u32 {kblk}, {d}, 4;"));
    let wp = k.addr_add_u32_elem(w_base, kb, 1);
    let sp = k.addr_add_u32_elem(s_base, kblk, 1);
    let raw = k.ld_global_nc_v4_stream(wp, pol);
    let scu16 = k.reg(PtxType::U16);
    let scu32 = k.reg(PtxType::U32);
    let sc_hi = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u16 {scu16}, [{sp}];"));
    k.emit(format!("cvt.u32.u16 {scu32}, {scu16};"));
    k.emit(format!("shr.u32 {sc_hi}, {scu32}, 8;"));
    let fs0 = k.e4m3_to_f32_exact(scu32);
    let fs1 = k.e4m3_to_f32_exact(sc_hi);
    let mut w0 = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
    let mut w1 = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
    let p0 = k.e2m1x8_to_f16x2x4(raw[0]);
    let p1 = k.e2m1x8_to_f16x2x4(raw[1]);
    let p2 = k.e2m1x8_to_f16x2x4(raw[2]);
    let p3 = k.e2m1x8_to_f16x2x4(raw[3]);
    for m in 0..4 {
        w0[m] = p0[m];
        w0[4 + m] = p1[m];
        w1[m] = p2[m];
        w1[4 + m] = p3[m];
    }

    let l_td = k.label("td");
    for t in 0..CHUNK_T {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_td);
        let si = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {si}, {t}, {h_dim}, {d};"));
        let hsp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {hsp}, {si}, 2, {h_smem};"));
        for (bhalf, fs, warr) in [(0usize, fs0, &w0), (1usize, fs1, &w1)] {
            let mut xs = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
            for ch in 0..2 {
                let a = k.reg(PtxType::B32);
                let b = k.reg(PtxType::B32);
                let c = k.reg(PtxType::B32);
                let dd = k.reg(PtxType::B32);
                let off = bhalf * 32 + ch * 16;
                k.emit(format!("ld.shared.v4.b32 {{{a}, {b}, {c}, {dd}}}, [{hsp}+{off}];"));
                xs[ch * 4] = a;
                xs[ch * 4 + 1] = b;
                xs[ch * 4 + 2] = c;
                xs[ch * 4 + 3] = dd;
            }
            let pa = k.reg(PtxType::B32);
            k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", warr[0], xs[0]));
            for m in 1..8 {
                k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", warr[m], xs[m]));
            }
            let (s0, s1) = k.f16x2_to_f32_pair(pa);
            let sum16 = k.reg(PtxType::F32);
            k.emit(format!("add.f32 {sum16}, {s0}, {s1};"));
            k.emit(format!("fma.rn.f32 {}, {sum16}, {fs}, {};", acc[t], acc[t]));
        }
    }
    k.emit_label(&l_td);

    k.emit(format!("add.u32 {d}, {d}, 1024;"));
    k.bra(&l_d);
    k.emit_label(&l_de);

    let l_rd_done = k.label("rdd");
    for t in 0..CHUNK_T {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_rd_done);
        let sum = k.warp_reduce_sum_f32(acc[t]);
        k.emit(format!("mul.f32 {sum}, {sum}, {sc2};"));
        let p_gt = k.reg(PtxType::Pred);
        let p_eq = k.reg(PtxType::Pred);
        let p_lt = k.reg(PtxType::Pred);
        let p_tie = k.reg(PtxType::Pred);
        let p_bet = k.reg(PtxType::Pred);
        k.emit(format!("setp.gt.f32 {p_gt}, {sum}, {};", best_s[t]));
        k.emit(format!("setp.eq.f32 {p_eq}, {sum}, {};", best_s[t]));
        k.emit(format!("setp.lt.u32 {p_lt}, {row}, {};", best_id[t]));
        k.emit(format!("and.pred {p_tie}, {p_eq}, {p_lt};"));
        k.emit(format!("or.pred {p_bet}, {p_gt}, {p_tie};"));
        k.emit(format!("selp.f32 {}, {sum}, {}, {p_bet};", best_s[t], best_s[t]));
        k.emit(format!("selp.u32 {}, {row}, {}, {p_bet};", best_id[t], best_id[t]));
    }
    k.emit_label(&l_rd_done);

    k.emit(format!("add.u32 {row}, {row}, {row_step};"));
    k.bra(&l_row);
    k.emit_label(&l_row_end);

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    k.bra_if_not(p_l0, &l_done);
    for t in 0..CHUNK_T {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_done);
        let p_has = k.reg(PtxType::Pred);
        let l_sk = k.label("fsk");
        k.emit(format!("setp.ne.u32 {p_has}, {}, 0xffffffff;", best_id[t]));
        k.bra_if_not(p_has, &l_sk);
        let pk = k.pack_score_id_u64(best_s[t], best_id[t]);
        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t};"));
        let bp = k.addr_add_u32_elem(best_packed, gt, 8);
        let sink = k.reg(PtxType::U64);
        k.emit(format!("atom.global.max.u64 {sink}, [{bp}], {pk};"));
        k.emit_label(&l_sk);
    }

    k.emit_label(&l_done);
    k.ret();
}

#[allow(clippy::too_many_arguments)]
fn emit_vocab_row_dot_bf16(
    k: &mut PtxKernel,
    h: PtxReg,
    lm_w: PtxReg,
    best_packed: PtxReg,
    t_idx: PtxReg,
    tok_id: PtxReg,
    h_dim: PtxReg,
    lane: PtxReg,
) {
    let w_off = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off}, {tok_id}, {h_dim};"));
    k.emit(format!("shl.b64 {w_off}, {w_off}, 1;"));
    k.emit(format!("add.u64 {w_base}, {lm_w}, {w_off};"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d}, {lane}, 2;"));
    let l_d = k.label("d");
    let l_d_end = k.label("d_end");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_d);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
    k.bra_if(p_d, &l_d_end);

    let hi = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {hi}, {t_idx}, {h_dim}, {d};"));
    let hp = k.addr_add_u32_elem(h, hi, 2);
    let wp = k.addr_add_u32_elem(w_base, d, 2);
    let h0 = k.reg(PtxType::B32);
    let h1 = k.reg(PtxType::B32);
    let w0 = k.reg(PtxType::B32);
    let w1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{h0}, {h1}}}, [{hp}];"));
    k.emit(format!("ld.global.nc.v2.b32 {{{w0}, {w1}}}, [{wp}];"));
    let (hf0, hf1) = k.bf16x2_to_f32_pair(h0);
    let (hf2, hf3) = k.bf16x2_to_f32_pair(h1);
    let (wf0, wf1) = k.bf16x2_to_f32_pair(w0);
    let (wf2, wf3) = k.bf16x2_to_f32_pair(w1);
    k.emit(format!("fma.rn.f32 {acc}, {hf0}, {wf0}, {acc};"));
    k.emit(format!("fma.rn.f32 {acc}, {hf1}, {wf1}, {acc};"));
    k.emit(format!("fma.rn.f32 {acc}, {hf2}, {wf2}, {acc};"));
    k.emit(format!("fma.rn.f32 {acc}, {hf3}, {wf3}, {acc};"));

    k.emit(format!("add.u32 {d}, {d}, 128;"));
    k.bra(&l_d);
    k.emit_label(&l_d_end);

    let sum = k.warp_reduce_sum_f32(acc);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let pk = k.pack_score_id_u64(sum, tok_id);
    let bp = k.addr_add_u32_elem(best_packed, t_idx, 8);
    let sink = k.reg(PtxType::U64);
    k.emit(format!("@{p_l0} atom.global.max.u64 {sink}, [{bp}], {pk};"));
}

#[allow(clippy::too_many_arguments)]
fn emit_vocab_row_dot_nvfp4(
    k: &mut PtxKernel,
    h: PtxReg,
    lm_packed: PtxReg,
    lm_scales: PtxReg,
    lm_scale2: PtxReg,
    best_packed: PtxReg,
    t_idx: PtxReg,
    tok_id: PtxReg,
    h_dim: PtxReg,
    lane: PtxReg,
    pol: PtxReg,
) {
    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half_cols}, {h_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {h_dim}, 4;"));
    let w_off = k.reg(PtxType::U64);
    let s_off = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    let s_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off}, {tok_id}, {half_cols};"));
    k.emit(format!("mul.wide.u32 {s_off}, {tok_id}, {blk_cols};"));
    k.emit(format!("add.u64 {w_base}, {lm_packed}, {w_off};"));
    k.emit(format!("add.u64 {s_base}, {lm_scales}, {s_off};"));

    let sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc2}, [{lm_scale2}];"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d}, {lane}, 4;")); // 16 elements / lane -> 512 / step!
    let l_d = k.label("d");
    let l_d_end = k.label("d_end");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_d);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
    k.bra_if(p_d, &l_d_end);

    let hi = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {hi}, {t_idx}, {h_dim}, {d};"));
    let hp = k.addr_add_u32_elem(h, hi, 2);
    let mut hx2 = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
    for ch in 0..4usize {
        let r0 = k.reg(PtxType::B32);
        let r1 = k.reg(PtxType::B32);
        k.emit(format!("ld.global.nc.v2.b32 {{{r0}, {r1}}}, [{hp}+{}];", ch * 8));
        let (a0, a1) = k.bf16x2_to_f32_pair(r0);
        let (a2, a3) = k.bf16x2_to_f32_pair(r1);
        hx2[ch * 2] = k.f32_pair_to_f16x2(a0, a1);
        hx2[ch * 2 + 1] = k.f32_pair_to_f16x2(a2, a3);
    }

    let kb = k.reg(PtxType::U32);
    let kblk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {kb}, {d}, 1;"));
    k.emit(format!("shr.u32 {kblk}, {d}, 4;"));
    let wp = k.addr_add_u32_elem(w_base, kb, 1);
    let sp = k.addr_add_u32_elem(s_base, kblk, 1);
    let w0 = k.reg(PtxType::B32);
    let w1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.L2::cache_hint.v2.b32 {{{w0}, {w1}}}, [{wp}], {pol};"));
    let scu16 = k.reg(PtxType::U16);
    let scu32 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u8 {scu16}, [{sp}];"));
    k.emit(format!("cvt.u32.u16 {scu32}, {scu16};"));
    let fs = k.e4m3_to_f32_exact(scu32);
    let p0 = k.e2m1x8_to_f16x2x4(w0);
    let p1 = k.e2m1x8_to_f16x2x4(w1);

    let pa = k.reg(PtxType::B32);
    k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", p0[0], hx2[0]));
    for m in 1..4 {
        k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p0[m], hx2[m]));
    }
    for m in 0..4 {
        k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", p1[m], hx2[4 + m]));
    }
    let (s0, s1) = k.f16x2_to_f32_pair(pa);
    let sum16 = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {sum16}, {s0}, {s1};"));
    k.emit(format!("fma.rn.f32 {acc}, {sum16}, {fs}, {acc};"));

    k.emit(format!("add.u32 {d}, {d}, 512;"));
    k.bra(&l_d);
    k.emit_label(&l_d_end);

    let sum = k.warp_reduce_sum_f32(acc);
    k.emit(format!("mul.f32 {sum}, {sum}, {sc2};"));
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let pk = k.pack_score_id_u64(sum, tok_id);
    let bp = k.addr_add_u32_elem(best_packed, t_idx, 8);
    let sink = k.reg(PtxType::U64);
    k.emit(format!("@{p_l0} atom.global.max.u64 {sink}, [{bp}], {pk};"));
}

fn emit_lm_head_unpack_argmax(k: &mut PtxKernel) {
    let best_packed = k.param_u64("best_packed");
    let out_tokens = k.param_u64("out_tokens");
    let t_count = k.param_u32("t_count");

    k.set_maxntid(64);
    let t = k.tid_x();
    let l_done = k.label("done");
    let p = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p}, {t}, {t_count};"));
    k.bra_if(p, &l_done);
    k.pdl_wait();

    let bp = k.addr_add_u32_elem(best_packed, t, 8);
    let pk = k.reg(PtxType::U64);
    k.emit(format!("ld.global.u64 {pk}, [{bp}];"));
    let inv_id = k.reg(PtxType::U32);
    let tok = k.reg(PtxType::U32);
    k.emit(format!("cvt.u32.u64 {inv_id}, {pk};"));
    k.emit(format!("not.b32 {tok}, {inv_id};"));
    let op = k.addr_add_u32_elem(out_tokens, t, 4);
    k.emit(format!("st.global.u32 [{op}], {tok};"));
    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Compares `target_argmax[0..t_count]` vs `draft_tokens[1..t_count]` and writes
/// `StepControlBlock` (`scb_accept_ptr`, `scb_next_tok_ptr`, `scb_pos_ptr`, `emitted_tokens`).
/// Single-thread kernel (1 CTA, 32 threads; thread 0 runs sequentially in < 0.2 us).
fn emit_verify_greedy_and_roll(k: &mut PtxKernel) {
    let target_argmax = k.param_u64("target_argmax");
    let draft_tokens = k.param_u64("draft_tokens");
    let emitted_tokens = k.param_u64("emitted_tokens");
    let scb_accept_ptr = k.param_u64("scb_accept_ptr");
    let scb_next_tok_ptr = k.param_u64("scb_next_tok_ptr");
    let scb_pos_ptr = k.param_u64("scb_pos_ptr");
    let t_count = k.param_u32("t_count");

    k.set_maxntid(32);
    let tid = k.tid_x();
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    let l_done = k.label("done");
    k.bra_if_not(p_t0, &l_done);

    let acc = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {acc}, 0;"));
    let last_tok = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {last_tok}, 0;"));

    let l_loop = k.label("v");
    let l_end = k.label("v_end");
    let p_c = k.reg(PtxType::Pred);
    k.emit_label(&l_loop);
    k.emit(format!("setp.ge.u32 {p_c}, {acc}, {t_count};"));
    k.bra_if(p_c, &l_end);

    let tp = k.addr_add_u32_elem(target_argmax, acc, 4);
    let t_tok = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {t_tok}, [{tp}];"));
    let ep = k.addr_add_u32_elem(emitted_tokens, acc, 4);
    k.emit(format!("st.global.u32 [{ep}], {t_tok};"));
    k.emit(format!("mov.u32 {last_tok}, {t_tok};"));

    let nxt = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {nxt}, {acc}, 1;"));
    k.emit(format!("mov.u32 {acc}, {nxt};"));
    let p_last = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_last}, {nxt}, {t_count};"));
    k.bra_if(p_last, &l_end);

    let dp = k.addr_add_u32_elem(draft_tokens, nxt, 4);
    let d_tok = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {d_tok}, [{dp}];"));
    let p_match = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_match}, {t_tok}, {d_tok};"));
    k.bra_if(p_match, &l_loop);

    k.emit_label(&l_end);
    k.emit(format!("st.global.u32 [{scb_accept_ptr}], {acc};"));
    k.emit(format!("st.global.u32 [{scb_next_tok_ptr}], {last_tok};"));
    let p_pos = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_pos}, {scb_pos_ptr}, 0;"));
    let cur_pos = k.reg(PtxType::U32);
    k.emit(format!("@{p_pos} ld.global.u32 {cur_pos}, [{scb_pos_ptr}];"));
    k.emit(format!("@{p_pos} add.u32 {cur_pos}, {cur_pos}, {acc};"));
    k.emit(format!("@{p_pos} st.global.u32 [{scb_pos_ptr}], {cur_pos};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Captures layer taps `(20, 24, 28, 32, 36)` collapsed from `[T, h_dim]` into `[T, 5, h_dim]`
/// or weighted-sum target buffer with learned normalized weights.
fn emit_dflash_capture_tap(k: &mut PtxKernel) {
    let src_x = k.param_u64("src_x");
    let dst_tap = k.param_u64("dst_tap");
    let t_count = k.param_u32("t_count");
    let tap_idx = k.param_u32("tap_idx");
    let n_taps = k.param_u32("n_taps");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let p_t = k.reg(PtxType::Pred);
    let l_done = k.label("done");
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);

    let d = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d}, {cid}, 256, {tid};"));
    k.emit(format!("shl.b32 {d}, {d}, 1;"));
    let p_d = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
    k.bra_if(p_d, &l_done);
    k.pdl_wait();

    let s_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {s_idx}, {t_idx}, {h_dim}, {d};"));
    let d_row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d_row}, {t_idx}, {n_taps}, {tap_idx};"));
    let d_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d_idx}, {d_row}, {h_dim}, {d};"));
    let sp = k.addr_add_u32_elem(src_x, s_idx, 2);
    let dp = k.addr_add_u32_elem(dst_tap, d_idx, 2);
    let v = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {v}, [{sp}];"));
    k.emit(format!("st.global.b32 [{dp}], {v};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Standard plain RMSNorm for DFlash2 (NEVER adds +1.0f to weight!).
/// Grid: `(t_count, 1, 1)`, Block: `256`.
fn emit_dflash_rmsnorm(k: &mut PtxKernel) {
    let x = k.param_u64("x");
    let w = k.param_u64("w");
    let out = k.param_u64("out");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let eps_bits = k.param_u32("eps_bits");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(32);
    let eps = k.reg(PtxType::F32);
    k.emit(format!("mov.b32 {eps}, {eps_bits};"));

    let tid = k.tid_x();
    let t_idx = k.ctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

    let row_off = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {t_idx}, {h_dim};"));
    k.emit(format!("shl.b64 {row_off}, {row_off}, 1;"));
    let row_in = k.reg(PtxType::U64);
    let row_out = k.reg(PtxType::U64);
    k.emit(format!("add.u64 {row_in}, {x}, {row_off};"));
    k.emit(format!("add.u64 {row_out}, {out}, {row_off};"));

    let sq = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {sq}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d}, {tid}, 1;"));
    let l_p1 = k.label("p1");
    let l_p1_end = k.label("p1_end");
    let p1 = k.reg(PtxType::Pred);
    k.emit_label(&l_p1);
    k.emit(format!("setp.ge.u32 {p1}, {d}, {h_dim};"));
    k.bra_if(p1, &l_p1_end);
    let xp = k.addr_add_u32_elem(row_in, d, 2);
    let raw = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {raw}, [{xp}];"));
    let (x0, x1) = k.bf16x2_to_f32_pair(raw);
    k.emit(format!("fma.rn.f32 {sq}, {x0}, {x0}, {sq};"));
    k.emit(format!("fma.rn.f32 {sq}, {x1}, {x1}, {sq};"));
    k.emit(format!("add.u32 {d}, {d}, 512;"));
    k.bra(&l_p1);
    k.emit_label(&l_p1_end);

    let ws = k.warp_reduce_sum_f32(sq);
    let p_l0 = k.reg(PtxType::Pred);
    let p_w0 = k.reg(PtxType::Pred);
    let p_l8 = k.reg(PtxType::Pred);
    let p_act8 = k.reg(PtxType::Pred);
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.emit(format!("setp.lt.u32 {p_l8}, {lane}, 8;"));
    k.emit(format!("and.pred {p_act8}, {p_w0}, {p_l8};"));
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));

    let wp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {ws};"));
    k.bar_sync();

    let bv = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {bv}, 0f00000000;"));
    let lp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {smem};"));
    k.emit(format!("@{p_act8} ld.shared.f32 {bv}, [{lp}];"));
    let tot = k.warp_reduce_sum_f32(bv);
    let hf = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {hf}, {h_dim};"));
    let mean = k.reg(PtxType::F32);
    let var = k.reg(PtxType::F32);
    let inv = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {mean}, {tot}, {hf};"));
    k.emit(format!("add.f32 {var}, {mean}, {eps};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {inv}, {var};"));
    k.emit(format!("@{p_t0} st.shared.f32 [{smem}], {inv};"));
    k.bar_sync();
    let inv_b = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {inv_b}, [{smem}];"));

    k.emit(format!("shl.b32 {d}, {tid}, 1;"));
    let l_p2 = k.label("p2");
    let l_p2_end = k.label("p2_end");
    let p2 = k.reg(PtxType::Pred);
    k.emit_label(&l_p2);
    k.emit(format!("setp.ge.u32 {p2}, {d}, {h_dim};"));
    k.bra_if(p2, &l_p2_end);
    let xp2 = k.addr_add_u32_elem(row_in, d, 2);
    let wp2 = k.addr_add_u32_elem(w, d, 4);
    let op2 = k.addr_add_u32_elem(row_out, d, 2);
    let raw2 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {raw2}, [{xp2}];"));
    let (x0, x1) = k.bf16x2_to_f32_pair(raw2);
    let w0 = k.reg(PtxType::F32);
    let w1 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.v2.f32 {{{w0}, {w1}}}, [{wp2}];"));
    let y0 = k.reg(PtxType::F32);
    let y1 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {y0}, {x0}, {inv_b};"));
    k.emit(format!("mul.f32 {y0}, {y0}, {w0};"));
    k.emit(format!("mul.f32 {y1}, {x1}, {inv_b};"));
    k.emit(format!("mul.f32 {y1}, {y1}, {w1};"));
    let packed = k.f32_pair_to_bf16x2(y0, y1);
    k.emit(format!("st.global.b32 [{op2}], {packed};"));
    k.emit(format!("add.u32 {d}, {d}, 512;"));
    k.bra(&l_p2);
    k.emit_label(&l_p2_end);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// DFlash2 `GroupedDynamicCausalConv`:
/// `delta_kernels` `[block_size, 2 (side), 2 (tap), num_groups]` BF16,
/// `base_kernel` `[2 (side), 2 (tap), h_dim]` BF16, `side in {0, 1}`.
/// Computes `c0 = base[side, 0, d] + delta[t, side, 0, g]`, `c1 = base[side, 1, d] + delta[t, side, 1, g]`,
/// and `out[t, d] = bf16(c0 * x[t, d] + (t > 0 ? c1 * x[t - 1, d] : 0.0))`.
/// Grid: `(ceil(h_dim / 256), block_size, 1)`, Block: `256`.
fn emit_dflash_grouped_dyn_conv(k: &mut PtxKernel) {
    let x = k.param_u64("x");
    let delta_kernels = k.param_u64("delta_kernels");
    let base_kernel = k.param_u64("base_kernel");
    let out_y = k.param_u64("out_y");
    let block_size = k.param_u32("block_size");
    let h_dim = k.param_u32("h_dim");
    let group_size = k.param_u32("group_size");
    let side = k.param_u32("side");
    let add_to_out = k.param_u32("add_to_out");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let t_idx = k.ctaid_y();

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {block_size};"));
    k.bra_if(p_t, &l_done);

    let d = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d}, {cid}, 256, {tid};"));
    let p_d = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
    k.bra_if(p_d, &l_done);
    k.pdl_wait();

    let num_groups = k.reg(PtxType::U32);
    let g = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {num_groups}, {h_dim}, {group_size};"));
    k.emit(format!("div.u32 {g}, {d}, {group_size};"));

    let two_g = k.reg(PtxType::U32);
    let four_g = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {two_g}, {num_groups}, 1;"));
    k.emit(format!("shl.b32 {four_g}, {num_groups}, 2;"));
    let d_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {d_off}, {t_idx}, {four_g}, {g};"));
    k.emit(format!("mad.lo.u32 {d_off}, {side}, {two_g}, {d_off};"));
    let d_off1 = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {d_off1}, {d_off}, {num_groups};"));
    let dp0 = k.addr_add_u32_elem(delta_kernels, d_off, 2);
    let dp1 = k.addr_add_u32_elem(delta_kernels, d_off1, 2);
    let dr0 = k.reg(PtxType::U16);
    let dr1 = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {dr0}, [{dp0}];"));
    k.emit(format!("ld.global.nc.u16 {dr1}, [{dp1}];"));
    let df0 = k.bf16_to_f32(dr0);
    let df1 = k.bf16_to_f32(dr1);

    let side2 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {side2}, {side}, 1;"));
    let b_off0 = k.reg(PtxType::U32);
    let b_off1 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {b_off0}, {side2}, {h_dim}, {d};"));
    k.emit(format!("add.u32 {b_off1}, {b_off0}, {h_dim};"));
    let bp0 = k.addr_add_u32_elem(base_kernel, b_off0, 2);
    let bp1 = k.addr_add_u32_elem(base_kernel, b_off1, 2);
    let br0 = k.reg(PtxType::U16);
    let br1 = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {br0}, [{bp0}];"));
    k.emit(format!("ld.global.nc.u16 {br1}, [{bp1}];"));
    let bf0 = k.bf16_to_f32(br0);
    let bf1 = k.bf16_to_f32(br1);

    let c0 = k.reg(PtxType::F32);
    let c1 = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {c0}, {bf0}, {df0};"));
    k.emit(format!("add.f32 {c1}, {bf1}, {df1};"));

    let x_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {x_idx}, {t_idx}, {h_dim}, {d};"));
    let xp = k.addr_add_u32_elem(x, x_idx, 2);
    let xr = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xr}, [{xp}];"));
    let xf = k.bf16_to_f32(xr);

    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.u32 {p_t0}, {t_idx}, 0;"));
    let t_prev = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_prev}, {t_idx}, 1;"));
    let xp_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {xp_idx}, {t_prev}, {h_dim}, {d};"));
    let xpp = k.addr_add_u32_elem(x, xp_idx, 2);
    let xpr = k.reg(PtxType::U16);
    k.emit(format!("mov.u16 {xpr}, 0;"));
    k.emit(format!("@{p_t0} ld.global.nc.u16 {xpr}, [{xpp}];"));
    let xpf = k.bf16_to_f32(xpr);

    let y = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {y}, {c0}, {xf};"));
    k.emit(format!("fma.rn.f32 {y}, {c1}, {xpf}, {y};"));
    let op = k.addr_add_u32_elem(out_y, x_idx, 2);
    let p_add = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_add}, {add_to_out}, 0;"));
    let prev_raw = k.reg(PtxType::U16);
    k.emit(format!("mov.u16 {prev_raw}, 0;"));
    k.emit(format!("@{p_add} ld.global.u16 {prev_raw}, [{op}];"));
    let prev_f = k.bf16_to_f32(prev_raw);
    k.emit(format!("@{p_add} add.f32 {y}, {y}, {prev_f};"));
    let bf = k.f32_to_bf16(y);
    k.emit(format!("st.global.b16 [{op}], {bf};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// DFlash2 plain K RMSNorm (NO +1.0f) + full NeoX RoPE (dim=128) + write into `kv_k` / `kv_v`.
/// When `write_at_t_only == 0`: writes `(k_rot, v_in)` at `(base_pos + t_idx) % kv_cap` (or `base_pos + t_idx` if `kv_cap == 0`).
/// When `write_at_t_only != 0`: applies RoPE at `base_pos + t_idx` and writes `k_rot` at slot `t_idx` in `kv_k` (leaves `kv_v` untouched).
/// Grid: `(n_kv, t_count, 1)`, Block: `128`.
fn emit_dflash_kv_norm_rope_append(k: &mut PtxKernel) {
    let k_in = k.param_u64("k_in");
    let v_in = k.param_u64("v_in");
    let k_norm = k.param_u64("k_norm");
    let rope_inv_freq = k.param_u64("rope_inv_freq");
    let kv_k = k.param_u64("kv_k");
    let kv_v = k.param_u64("kv_v");
    let scb_pos_ptr = k.param_u64("scb_pos_ptr");
    let t_count = k.param_u32("t_count");
    let start_pos = k.param_u32("start_pos");
    let n_kv = k.param_u32("n_kv");
    let kv_cap = k.param_u32("kv_cap");
    let write_at_t_only = k.param_u32("write_at_t_only");
    let eps_bits = k.param_u32("eps_bits");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(640); // 128 f32 + 32 B reduction
    let red_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {red_smem}, {smem}, 512;"));
    let eps = k.reg(PtxType::F32);
    k.emit(format!("mov.b32 {eps}, {eps_bits};"));

    let tid = k.tid_x();
    let kh = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

    let p_scb = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_scb}, {scb_pos_ptr}, 0;"));
    let base_pos = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {base_pos}, {start_pos};"));
    k.emit(format!("@{p_scb} ld.global.nc.u32 {base_pos}, [{scb_pos_ptr}];"));
    let pos_k = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {pos_k}, {base_pos}, {t_idx};"));

    let in_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {in_off}, {t_idx}, {n_kv}, {kh};"));
    k.emit(format!("mad.lo.u32 {in_off}, {in_off}, 128, {tid};"));
    let kp = k.addr_add_u32_elem(k_in, in_off, 2);
    let kr = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {kr}, [{kp}];"));
    let kf = k.bf16_to_f32(kr);

    let nkp = k.addr_add_u32_elem(k_norm, tid, 4);
    let nkw = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {nkw}, [{nkp}];"));

    let k2 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {k2}, {kf}, {kf};"));
    let wk = k.warp_reduce_sum_f32(k2);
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

    let wp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp}, {wid}, 4, {red_smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{wp}], {wk};"));
    k.bar_sync();

    let bv = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {bv}, 0f00000000;"));
    let lp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {lp}, {lane}, 4, {red_smem};"));
    k.emit(format!("@{p_act4} ld.shared.f32 {bv}, [{lp}];"));
    let tot_k = k.warp_reduce_sum_f32(bv);
    let km = k.reg(PtxType::F32);
    let kv = k.reg(PtxType::F32);
    let kinv = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {km}, {tot_k}, 0f43000000;"));
    k.emit(format!("add.f32 {kv}, {km}, {eps};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {kinv}, {kv};"));
    k.emit(format!("@{p_t0} st.shared.f32 [{red_smem}+16], {kinv};"));
    k.bar_sync();

    let ki = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {ki}, [{red_smem}+16];"));
    let kn = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {kn}, {kf}, {ki};"));
    k.emit(format!("mul.f32 {kn}, {kn}, {nkw};"));
    let sp_k = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp_k}, {tid}, 4, {smem};"));
    k.emit(format!("st.shared.f32 [{sp_k}], {kn};"));
    k.bar_sync();

    let p_rot = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_rot}, {tid}, 64;"));
    let l_ar = k.label("ar");
    k.bra_if_not(p_rot, &l_ar);
    let hi_t = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {hi_t}, {tid}, 64;"));
    let sp_hi = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sp_hi}, {hi_t}, 4, {smem};"));
    let x0 = k.reg(PtxType::F32);
    let x1 = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {x0}, [{sp_k}];"));
    k.emit(format!("ld.shared.f32 {x1}, [{sp_hi}];"));
    let fp = k.addr_add_u32_elem(rope_inv_freq, tid, 4);
    let invf = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {invf}, [{fp}];"));
    let pf = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {pf}, {pos_k};"));
    let ang = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {ang}, {pf}, {invf};"));
    let cs = k.reg(PtxType::F32);
    let sn = k.reg(PtxType::F32);
    k.emit(format!("cos.approx.ftz.f32 {cs}, {ang};"));
    k.emit(format!("sin.approx.ftz.f32 {sn}, {ang};"));
    let y0 = k.reg(PtxType::F32);
    let y1 = k.reg(PtxType::F32);
    let nx1 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {nx1}, {x1}, {sn};"));
    k.emit(format!("mul.f32 {y0}, {x0}, {cs};"));
    k.emit(format!("sub.f32 {y0}, {y0}, {nx1};"));
    k.emit(format!("mul.f32 {y1}, {x1}, {cs};"));
    k.emit(format!("fma.rn.f32 {y1}, {x0}, {sn}, {y1};"));
    k.emit(format!("st.shared.f32 [{sp_k}], {y0};"));
    k.emit(format!("st.shared.f32 [{sp_hi}], {y1};"));
    k.emit_label(&l_ar);
    k.bar_sync();

    let k_rot = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {k_rot}, [{sp_k}];"));
    let k_bf = k.f32_to_bf16(k_rot);

    let p_cap = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.u32 {p_cap}, {kv_cap}, 0;"));
    let mod_pos = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {mod_pos}, {pos_k};"));
    k.emit(format!("@{p_cap} rem.u32 {mod_pos}, {pos_k}, {kv_cap};"));
    let p_blk = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_blk}, {write_at_t_only}, 0;"));
    let dst_slot = k.reg(PtxType::U32);
    k.emit(format!("selp.u32 {dst_slot}, {t_idx}, {mod_pos}, {p_blk};"));

    let dst_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {dst_off}, {dst_slot}, {n_kv}, {kh};"));
    k.emit(format!("mad.lo.u32 {dst_off}, {dst_off}, 128, {tid};"));
    let dkp = k.addr_add_u32_elem(kv_k, dst_off, 2);
    k.emit(format!("st.global.b16 [{dkp}], {k_bf};"));

    let p_kv_v = k.reg(PtxType::Pred);
    let p_not_blk = k.reg(PtxType::Pred);
    k.emit(format!("not.pred {p_not_blk}, {p_blk};"));
    let p_has_v = k.reg(PtxType::Pred);
    let p_has_v2 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_has_v}, {kv_v}, 0;"));
    k.emit(format!("setp.ne.u64 {p_has_v2}, {v_in}, 0;"));
    k.emit(format!("and.pred {p_kv_v}, {p_not_blk}, {p_has_v};"));
    k.emit(format!("and.pred {p_kv_v}, {p_kv_v}, {p_has_v2};"));
    k.bra_if_not(p_kv_v, &l_done);

    let vp = k.addr_add_u32_elem(v_in, in_off, 2);
    let vr = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {vr}, [{vp}];"));
    let dvp = k.addr_add_u32_elem(kv_v, dst_off, 2);
    k.emit(format!("st.global.u16 [{dvp}], {vr};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// DFlash2 full NeoX RoPE (`dim=128`) + sliding-window attention over
/// context KV `[max(0, ctx_len - window) .. ctx_len)` in `(kv_k, kv_v)` AND current block in `(blk_k, blk_v)`.
/// Grid: `(n_q, block_size, 1)`, Block: `256`.
fn emit_dflash_rope_swa_attn(k: &mut PtxKernel) {
    let q = k.param_u64("q");
    let kv_k = k.param_u64("kv_k");
    let kv_v = k.param_u64("kv_v");
    let blk_k = k.param_u64("blk_k");
    let blk_v = k.param_u64("blk_v");
    let q_norm = k.param_u64("q_norm");
    let rope_inv_freq = k.param_u64("rope_inv_freq");
    let out_y = k.param_u64("out_y");
    let scb_pos_ptr = k.param_u64("scb_pos_ptr");
    let block_size = k.param_u32("block_size");
    let ctx_len = k.param_u32("ctx_len");
    let kv_cap = k.param_u32("kv_cap");
    let n_q = k.param_u32("n_q");
    let n_kv = k.param_u32("n_kv");
    let window = k.param_u32("window");
    let is_causal = k.param_u32("is_causal");
    let eps_bits = k.param_u32("eps_bits");
    let attn_scale = k.param_f32("attn_scale");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(4160);

    let eps = k.reg(PtxType::F32);
    k.emit(format!("mov.b32 {eps}, {eps_bits};"));

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let qh = k.ctaid_x();
    let t_idx = k.ctaid_y();

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {block_size};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

    let p_scb = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_scb}, {scb_pos_ptr}, 0;"));
    let base_ctx = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {base_ctx}, {ctx_len};"));
    k.emit(format!("@{p_scb} ld.global.nc.u32 {base_ctx}, [{scb_pos_ptr}];"));
    let pos_q = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {pos_q}, {base_ctx}, {t_idx};"));

    // Each lane owns 4 dims of head_dim=128: d_lo = lane*2 (pair 0,1) and d_hi = d_lo+64 (pair 64,65).
    let d_lo = k.reg(PtxType::U32);
    let d_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d_lo}, {lane}, 1;"));
    k.emit(format!("add.u32 {d_hi}, {d_lo}, 64;"));

    let q_head_base = k.reg(PtxType::U32);
    let q_lo_off = k.reg(PtxType::U32);
    let q_hi_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {q_head_base}, {t_idx}, {n_q}, {qh};"));
    k.emit(format!("shl.b32 {q_head_base}, {q_head_base}, 7;"));
    k.emit(format!("add.u32 {q_lo_off}, {q_head_base}, {d_lo};"));
    k.emit(format!("add.u32 {q_hi_off}, {q_head_base}, {d_hi};"));

    let qp_lo = k.addr_add_u32_elem(q, q_lo_off, 2);
    let qp_hi = k.addr_add_u32_elem(q, q_hi_off, 2);
    let q_lo_b = k.reg(PtxType::B32);
    let q_hi_b = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {q_lo_b}, [{qp_lo}];"));
    k.emit(format!("ld.global.nc.b32 {q_hi_b}, [{qp_hi}];"));
    let (qf0, qf1) = k.bf16x2_to_f32_pair(q_lo_b);
    let (qf2, qf3) = k.bf16x2_to_f32_pair(q_hi_b);

    let nqp_lo = k.addr_add_u32_elem(q_norm, d_lo, 4);
    let nqp_hi = k.addr_add_u32_elem(q_norm, d_hi, 4);
    let nqw0 = k.reg(PtxType::F32);
    let nqw1 = k.reg(PtxType::F32);
    let nqw2 = k.reg(PtxType::F32);
    let nqw3 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.v2.f32 {{{nqw0}, {nqw1}}}, [{nqp_lo}];"));
    k.emit(format!("ld.global.nc.v2.f32 {{{nqw2}, {nqw3}}}, [{nqp_hi}];"));

    let sum_q2 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {sum_q2}, {qf0}, {qf0};"));
    k.emit(format!("fma.rn.f32 {sum_q2}, {qf1}, {qf1}, {sum_q2};"));
    k.emit(format!("fma.rn.f32 {sum_q2}, {qf2}, {qf2}, {sum_q2};"));
    k.emit(format!("fma.rn.f32 {sum_q2}, {qf3}, {qf3}, {sum_q2};"));
    let tot_q = k.warp_reduce_sum_f32(sum_q2);
    let qm = k.reg(PtxType::F32);
    let qv = k.reg(PtxType::F32);
    let qinv = k.reg(PtxType::F32);
    k.emit(format!("div.rn.f32 {qm}, {tot_q}, 0f43000000;"));
    k.emit(format!("add.f32 {qv}, {qm}, {eps};"));
    k.emit(format!("rsqrt.approx.ftz.f32 {qinv}, {qv};"));

    let qn0 = k.reg(PtxType::F32);
    let qn1 = k.reg(PtxType::F32);
    let qn2 = k.reg(PtxType::F32);
    let qn3 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {qn0}, {qf0}, {qinv};"));
    k.emit(format!("mul.f32 {qn0}, {qn0}, {nqw0};"));
    k.emit(format!("mul.f32 {qn1}, {qf1}, {qinv};"));
    k.emit(format!("mul.f32 {qn1}, {qn1}, {nqw1};"));
    k.emit(format!("mul.f32 {qn2}, {qf2}, {qinv};"));
    k.emit(format!("mul.f32 {qn2}, {qn2}, {nqw2};"));
    k.emit(format!("mul.f32 {qn3}, {qf3}, {qinv};"));
    k.emit(format!("mul.f32 {qn3}, {qn3}, {nqw3};"));

    let fp = k.addr_add_u32_elem(rope_inv_freq, d_lo, 4);
    let invf0 = k.reg(PtxType::F32);
    let invf1 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.v2.f32 {{{invf0}, {invf1}}}, [{fp}];"));
    let pf = k.reg(PtxType::F32);
    k.emit(format!("cvt.rn.f32.u32 {pf}, {pos_q};"));

    let rope_pair = |k: &mut PtxKernel, a: PtxReg, b: PtxReg, invf: PtxReg| -> (PtxReg, PtxReg) {
        let ang = k.reg(PtxType::F32);
        let cs = k.reg(PtxType::F32);
        let sn = k.reg(PtxType::F32);
        let b_sn = k.reg(PtxType::F32);
        let y0 = k.reg(PtxType::F32);
        let y1 = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {ang}, {pf}, {invf};"));
        k.emit(format!("cos.approx.ftz.f32 {cs}, {ang};"));
        k.emit(format!("sin.approx.ftz.f32 {sn}, {ang};"));
        k.emit(format!("mul.f32 {b_sn}, {b}, {sn};"));
        k.emit(format!("mul.f32 {y0}, {a}, {cs};"));
        k.emit(format!("sub.f32 {y0}, {y0}, {b_sn};"));
        k.emit(format!("mul.f32 {y1}, {b}, {cs};"));
        k.emit(format!("fma.rn.f32 {y1}, {a}, {sn}, {y1};"));
        (y0, y1)
    };
    let (qr0, qr2) = rope_pair(k, qn0, qn2, invf0);
    let (qr1, qr3) = rope_pair(k, qn1, qn3, invf1);

    let q_per_kv = k.reg(PtxType::U32);
    let kvh = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {q_per_kv}, {n_q}, {n_kv};"));
    k.emit(format!("div.u32 {kvh}, {qh}, {q_per_kv};"));

    let pos_q_p1 = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {pos_q_p1}, {pos_q}, 1;"));
    let p_win = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.u32 {p_win}, {pos_q_p1}, {window};"));
    let diff_w = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {diff_w}, {pos_q_p1}, {window};"));
    let raw_start = k.reg(PtxType::U32);
    k.emit(format!("selp.u32 {raw_start}, {diff_w}, 0, {p_win};"));
    let k_start = k.reg(PtxType::U32);
    k.emit(format!("min.u32 {k_start}, {raw_start}, {base_ctx};"));

    let p_cap = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.u32 {p_cap}, {kv_cap}, 0;"));

    let m_cur = k.reg(PtxType::F32);
    let l_cur = k.reg(PtxType::F32);
    let o0 = k.reg(PtxType::F32);
    let o1 = k.reg(PtxType::F32);
    let o2 = k.reg(PtxType::F32);
    let o3 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {m_cur}, 0fff800000;"));
    k.emit(format!("mov.f32 {l_cur}, 0f00000000;"));
    k.emit(format!("mov.f32 {o0}, 0f00000000;"));
    k.emit(format!("mov.f32 {o1}, 0f00000000;"));
    k.emit(format!("mov.f32 {o2}, 0f00000000;"));
    k.emit(format!("mov.f32 {o3}, 0f00000000;"));

    let emit_kv_step_warp = |k: &mut PtxKernel,
                             k_lo_b: PtxReg,
                             k_hi_b: PtxReg,
                             v_lo_b: PtxReg,
                             v_hi_b: PtxReg| {
        let (kf0, kf1) = k.bf16x2_to_f32_pair(k_lo_b);
        let (kf2, kf3) = k.bf16x2_to_f32_pair(k_hi_b);
        let (vf0, vf1) = k.bf16x2_to_f32_pair(v_lo_b);
        let (vf2, vf3) = k.bf16x2_to_f32_pair(v_hi_b);
        let qk = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {qk}, {qr0}, {kf0};"));
        k.emit(format!("fma.rn.f32 {qk}, {qr1}, {kf1}, {qk};"));
        k.emit(format!("fma.rn.f32 {qk}, {qr2}, {kf2}, {qk};"));
        k.emit(format!("fma.rn.f32 {qk}, {qr3}, {kf3}, {qk};"));
        let dot = k.warp_reduce_sum_f32(qk);
        let s = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {s}, {dot}, {attn_scale};"));

        let m_nxt = k.reg(PtxType::F32);
        k.emit(format!("max.f32 {m_nxt}, {m_cur}, {s};"));
        let dm = k.reg(PtxType::F32);
        let ds = k.reg(PtxType::F32);
        k.emit(format!("sub.f32 {dm}, {m_cur}, {m_nxt};"));
        k.emit(format!("sub.f32 {ds}, {s}, {m_nxt};"));
        let alpha = k.exp_f32(dm);
        let beta = k.exp_f32(ds);
        let p_emp = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.f32 {p_emp}, {l_cur}, 0f00000000;"));
        k.emit(format!("selp.f32 {alpha}, 0f00000000, {alpha}, {p_emp};"));
        let l_sc = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {l_sc}, {l_cur}, {alpha};"));
        k.emit(format!("add.f32 {l_cur}, {l_sc}, {beta};"));
        for (o_reg, vf_reg) in [(o0, vf0), (o1, vf1), (o2, vf2), (o3, vf3)] {
            k.emit(format!("mul.f32 {o_reg}, {o_reg}, {alpha};"));
            k.emit(format!("fma.rn.f32 {o_reg}, {beta}, {vf_reg}, {o_reg};"));
        }
        k.emit(format!("mov.f32 {m_cur}, {m_nxt};"));
    };

    // Pass 1: Context window [k_start .. base_ctx) from kv_k / kv_v strided across 8 warps.
    let kp_pos = k.reg(PtxType::U32);
    let phys_pos = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {kp_pos}, {k_start}, {wid};"));
    k.emit(format!("mov.u32 {phys_pos}, {kp_pos};"));
    k.emit(format!("@{p_cap} rem.u32 {phys_pos}, {kp_pos}, {kv_cap};"));
    let l_kv = k.label("kv");
    let l_kv_end = k.label("kv_end");
    let p_kv = k.reg(PtxType::Pred);
    k.emit_label(&l_kv);
    k.emit(format!("setp.ge.u32 {p_kv}, {kp_pos}, {base_ctx};"));
    k.bra_if(p_kv, &l_kv_end);

    let kv_base = k.reg(PtxType::U32);
    let kv_lo_el = k.reg(PtxType::U32);
    let kv_hi_el = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {kv_base}, {phys_pos}, {n_kv}, {kvh};"));
    k.emit(format!("shl.b32 {kv_base}, {kv_base}, 7;"));
    k.emit(format!("add.u32 {kv_lo_el}, {kv_base}, {d_lo};"));
    k.emit(format!("add.u32 {kv_hi_el}, {kv_base}, {d_hi};"));
    let kp_lo = k.addr_add_u32_elem(kv_k, kv_lo_el, 2);
    let kp_hi = k.addr_add_u32_elem(kv_k, kv_hi_el, 2);
    let vp_lo = k.addr_add_u32_elem(kv_v, kv_lo_el, 2);
    let vp_hi = k.addr_add_u32_elem(kv_v, kv_hi_el, 2);
    let k_lo_b = k.reg(PtxType::B32);
    let k_hi_b = k.reg(PtxType::B32);
    let v_lo_b = k.reg(PtxType::B32);
    let v_hi_b = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {k_lo_b}, [{kp_lo}];"));
    k.emit(format!("ld.global.nc.b32 {k_hi_b}, [{kp_hi}];"));
    k.emit(format!("ld.global.nc.b32 {v_lo_b}, [{vp_lo}];"));
    k.emit(format!("ld.global.nc.b32 {v_hi_b}, [{vp_hi}];"));
    emit_kv_step_warp(k, k_lo_b, k_hi_b, v_lo_b, v_hi_b);

    k.emit(format!("add.u32 {kp_pos}, {kp_pos}, 8;"));
    k.emit(format!("add.u32 {phys_pos}, {phys_pos}, 8;"));
    let p_ge_cap = k.reg(PtxType::Pred);
    let p_wrap = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_ge_cap}, {phys_pos}, {kv_cap};"));
    k.emit(format!("and.pred {p_wrap}, {p_cap}, {p_ge_cap};"));
    k.emit(format!("@{p_wrap} sub.u32 {phys_pos}, {phys_pos}, {kv_cap};"));
    let p_ge_cap2 = k.reg(PtxType::Pred);
    let p_wrap2 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_ge_cap2}, {phys_pos}, {kv_cap};"));
    k.emit(format!("and.pred {p_wrap2}, {p_cap}, {p_ge_cap2};"));
    k.emit(format!("@{p_wrap2} rem.u32 {phys_pos}, {phys_pos}, {kv_cap};"));
    k.bra(&l_kv);
    k.emit_label(&l_kv_end);

    // Pass 2: Current block [0 .. bk_limit) from blk_k / blk_v strided across 8 warps.
    let t_p1 = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {t_p1}, {t_idx}, 1;"));
    let p_caus = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_caus}, {is_causal}, 0;"));
    let bk_limit = k.reg(PtxType::U32);
    k.emit(format!("selp.u32 {bk_limit}, {t_p1}, {block_size}, {p_caus};"));

    let bk_pos = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {bk_pos}, {wid};"));
    let l_bk = k.label("bk");
    let l_bk_end = k.label("bk_end");
    let p_bk = k.reg(PtxType::Pred);
    k.emit_label(&l_bk);
    k.emit(format!("setp.ge.u32 {p_bk}, {bk_pos}, {bk_limit};"));
    k.bra_if(p_bk, &l_bk_end);

    let bk_base = k.reg(PtxType::U32);
    let bk_lo_el = k.reg(PtxType::U32);
    let bk_hi_el = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {bk_base}, {bk_pos}, {n_kv}, {kvh};"));
    k.emit(format!("shl.b32 {bk_base}, {bk_base}, 7;"));
    k.emit(format!("add.u32 {bk_lo_el}, {bk_base}, {d_lo};"));
    k.emit(format!("add.u32 {bk_hi_el}, {bk_base}, {d_hi};"));
    let bkp_lo = k.addr_add_u32_elem(blk_k, bk_lo_el, 2);
    let bkp_hi = k.addr_add_u32_elem(blk_k, bk_hi_el, 2);
    let bvp_lo = k.addr_add_u32_elem(blk_v, bk_lo_el, 2);
    let bvp_hi = k.addr_add_u32_elem(blk_v, bk_hi_el, 2);
    let bk_lo_b = k.reg(PtxType::B32);
    let bk_hi_b = k.reg(PtxType::B32);
    let bv_lo_b = k.reg(PtxType::B32);
    let bv_hi_b = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {bk_lo_b}, [{bkp_lo}];"));
    k.emit(format!("ld.global.nc.b32 {bk_hi_b}, [{bkp_hi}];"));
    k.emit(format!("ld.global.nc.b32 {bv_lo_b}, [{bvp_lo}];"));
    k.emit(format!("ld.global.nc.b32 {bv_hi_b}, [{bvp_hi}];"));
    emit_kv_step_warp(k, bk_lo_b, bk_hi_b, bv_lo_b, bv_hi_b);

    k.emit(format!("add.u32 {bk_pos}, {bk_pos}, 8;"));
    k.bra(&l_bk);
    k.emit_label(&l_bk_end);

    // 8-warp online-softmax merge via static SMEM (4160 B: m[8], l[8], o[8][128]).
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let sm_w_m = k.reg(PtxType::U32);
    let sm_w_l = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sm_w_m}, {wid}, 4, {smem};"));
    k.emit(format!("add.u32 {sm_w_l}, {sm_w_m}, 32;"));
    k.emit(format!("@{p_l0} st.shared.f32 [{sm_w_m}], {m_cur};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{sm_w_l}], {l_cur};"));

    let sm_o_base = k.reg(PtxType::U32);
    let sm_o_lo = k.reg(PtxType::U32);
    let sm_o_hi = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {sm_o_base}, {smem}, 64;"));
    k.emit(format!("mad.lo.u32 {sm_o_base}, {wid}, 512, {sm_o_base};"));
    k.emit(format!("mad.lo.u32 {sm_o_lo}, {d_lo}, 4, {sm_o_base};"));
    k.emit(format!("add.u32 {sm_o_hi}, {sm_o_lo}, 256;"));
    k.emit(format!("st.shared.v2.f32 [{sm_o_lo}], {{{o0}, {o1}}};"));
    k.emit(format!("st.shared.v2.f32 [{sm_o_hi}], {{{o2}, {o3}}};"));
    k.bar_sync();

    let p_nw0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_nw0}, {wid}, 0;"));
    k.bra_if(p_nw0, &l_done);

    let mut m_vals = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
    let mut l_vals = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
    let m_glob = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {m_glob}, 0fff800000;"));
    for w in 0..8usize {
        m_vals[w] = k.reg(PtxType::F32);
        l_vals[w] = k.reg(PtxType::F32);
        let pm = k.reg(PtxType::U32);
        let pl = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {pm}, {smem}, {};", w * 4));
        k.emit(format!("add.u32 {pl}, {smem}, {};", 32 + w * 4));
        k.emit(format!("ld.shared.f32 {}, [{pm}];", m_vals[w]));
        k.emit(format!("ld.shared.f32 {}, [{pl}];", l_vals[w]));
        let p_pos = k.reg(PtxType::Pred);
        let m_cand = k.reg(PtxType::F32);
        k.emit(format!("setp.gt.f32 {p_pos}, {}, 0f00000000;", l_vals[w]));
        k.emit(format!("max.f32 {m_cand}, {m_glob}, {};", m_vals[w]));
        k.emit(format!("selp.f32 {m_glob}, {m_cand}, {m_glob}, {p_pos};"));
    }

    let l_tot = k.reg(PtxType::F32);
    let t0 = k.reg(PtxType::F32);
    let t1 = k.reg(PtxType::F32);
    let t2 = k.reg(PtxType::F32);
    let t3 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {l_tot}, 0f00000000;"));
    k.emit(format!("mov.f32 {t0}, 0f00000000;"));
    k.emit(format!("mov.f32 {t1}, 0f00000000;"));
    k.emit(format!("mov.f32 {t2}, 0f00000000;"));
    k.emit(format!("mov.f32 {t3}, 0f00000000;"));
    let sm_r_base = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {sm_r_base}, {smem}, 64;"));
    k.emit(format!("mad.lo.u32 {sm_r_base}, {d_lo}, 4, {sm_r_base};"));
    for w in 0..8usize {
        let p_pos = k.reg(PtxType::Pred);
        k.emit(format!("setp.gt.f32 {p_pos}, {}, 0f00000000;", l_vals[w]));
        let diff_w = k.reg(PtxType::F32);
        k.emit(format!("sub.f32 {diff_w}, {}, {m_glob};", m_vals[w]));
        k.emit(format!("selp.f32 {diff_w}, {diff_w}, 0fc2b00000, {p_pos};"));
        let sc_raw = k.exp_f32(diff_w);
        let sc = k.reg(PtxType::F32);
        k.emit(format!("selp.f32 {sc}, {sc_raw}, 0f00000000, {p_pos};"));
        k.emit(format!("fma.rn.f32 {l_tot}, {sc}, {}, {l_tot};", l_vals[w]));

        let rp_lo = k.reg(PtxType::U32);
        let rp_hi = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {rp_lo}, {sm_r_base}, {};", w * 512));
        k.emit(format!("add.u32 {rp_hi}, {rp_lo}, 256;"));
        let ov0 = k.reg(PtxType::F32);
        let ov1 = k.reg(PtxType::F32);
        let ov2 = k.reg(PtxType::F32);
        let ov3 = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.v2.f32 {{{ov0}, {ov1}}}, [{rp_lo}];"));
        k.emit(format!("ld.shared.v2.f32 {{{ov2}, {ov3}}}, [{rp_hi}];"));
        k.emit(format!("fma.rn.f32 {t0}, {sc}, {ov0}, {t0};"));
        k.emit(format!("fma.rn.f32 {t1}, {sc}, {ov1}, {t1};"));
        k.emit(format!("fma.rn.f32 {t2}, {sc}, {ov2}, {t2};"));
        k.emit(format!("fma.rn.f32 {t3}, {sc}, {ov3}, {t3};"));
    }

    let safe_l = k.reg(PtxType::F32);
    let inv_l = k.reg(PtxType::F32);
    k.emit(format!("max.f32 {safe_l}, {l_tot}, 0f2b8cbccc;"));
    k.emit(format!("div.rn.f32 {inv_l}, 0f3f800000, {safe_l};"));
    let res0 = k.reg(PtxType::F32);
    let res1 = k.reg(PtxType::F32);
    let res2 = k.reg(PtxType::F32);
    let res3 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {res0}, {t0}, {inv_l};"));
    k.emit(format!("mul.f32 {res1}, {t1}, {inv_l};"));
    k.emit(format!("mul.f32 {res2}, {t2}, {inv_l};"));
    k.emit(format!("mul.f32 {res3}, {t3}, {inv_l};"));
    let y_lo_b = k.f32_pair_to_bf16x2(res0, res1);
    let y_hi_b = k.f32_pair_to_bf16x2(res2, res3);
    let yp_lo = k.addr_add_u32_elem(out_y, q_lo_off, 2);
    let yp_hi = k.addr_add_u32_elem(out_y, q_hi_off, 2);
    k.emit(format!("st.global.b32 [{yp_lo}], {y_lo_b};"));
    k.emit(format!("st.global.b32 [{yp_hi}], {y_hi_b};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Elementwise BF16 residual add: `dst[i] = bf16(dst[i] + src[i])`.
/// Grid: `(ceil(n / 256), 1, 1)`, Block: `256`.
fn emit_dflash_add_bf16(k: &mut PtxKernel) {
    let dst = k.param_u64("dst");
    let src = k.param_u64("src");
    let n = k.param_u32("n");

    k.set_maxntid(256);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {idx}, {cid}, 256, {tid};"));
    let p_end = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_end}, {idx}, {n};"));
    let l_done = k.label("done");
    k.bra_if(p_end, &l_done);

    let dp = k.addr_add_u32_elem(dst, idx, 2);
    let sp = k.addr_add_u32_elem(src, idx, 2);
    let dr = k.reg(PtxType::U16);
    let sr = k.reg(PtxType::U16);
    k.emit(format!("ld.global.u16 {dr}, [{dp}];"));
    k.emit(format!("ld.global.nc.u16 {sr}, [{sp}];"));
    let df = k.bf16_to_f32(dr);
    let sf = k.bf16_to_f32(sr);
    let sum = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {sum}, {df}, {sf};"));
    let bf = k.f32_to_bf16(sum);
    k.emit(format!("st.global.b16 [{dp}], {bf};"));

    k.emit_label(&l_done);
    k.ret();
}

fn emit_dflash_top16_smem_init(k: &mut PtxKernel, smem: PtxReg, tid: PtxReg, num_warps: u32) {
    // num_warps * 8 slots * 16: [0..id_off) f32 scores, [id_off..2*id_off) u32 ids.
    let entries = num_warps * 128;
    let id_off = entries * 4;
    let stride = num_warps * 32;
    let i = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {i}, {tid};"));
    let l_i = k.label("tinit");
    let l_ie = k.label("tinit_end");
    let p_i = k.reg(PtxType::Pred);
    k.emit_label(&l_i);
    k.emit(format!("setp.ge.u32 {p_i}, {i}, {entries};"));
    k.bra_if(p_i, &l_ie);
    let ps = k.reg(PtxType::U32);
    let pi = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ps}, {i}, 4, {smem};"));
    k.emit(format!("add.u32 {pi}, {ps}, {id_off};"));
    k.emit(format!("st.shared.f32 [{ps}], 0fff800000;"));
    k.emit(format!("st.shared.u32 [{pi}], 0xffffffff;"));
    k.emit(format!("add.u32 {i}, {i}, {stride};"));
    k.bra(&l_i);
    k.emit_label(&l_ie);
}

fn emit_dflash_top16_cta_flush(
    k: &mut PtxKernel,
    smem: PtxReg,
    wid: PtxReg,
    lane: PtxReg,
    cid_x: PtxReg,
    t0: PtxReg,
    t_cnt: PtxReg,
    n_parts: PtxReg,
    part_scores: PtxReg,
    part_ids: PtxReg,
    num_warps: u32,
) {
    // Each of the num_warps warps merges up to 8 / num_warps slots on lane 0!
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let l_flush_done = k.label("fl_done");
    k.bra_if_not(p_l0, &l_flush_done);

    let passes = 8 / num_warps;
    let id_off = num_warps * 512;
    for pass in 0..passes {
        let s = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {s}, {wid}, {};", pass * num_warps));
        let p_s = k.reg(PtxType::Pred);
        let l_skip_s = k.label("fl_sk");
        k.emit(format!("setp.ge.u32 {p_s}, {s}, {t_cnt};"));
        k.bra_if(p_s, &l_skip_s);

        let mut bs = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
        let mut bi = [PtxReg { id: 0, ty: PtxType::U32 }; 16];
        for j in 0..16 {
            bs[j] = k.reg(PtxType::F32);
            bi[j] = k.reg(PtxType::U32);
            k.emit(format!("mov.f32 {}, 0fff800000;", bs[j]));
            k.emit(format!("mov.u32 {}, 0xffffffff;", bi[j]));
        }

        let w = k.reg(PtxType::U32);
        let j = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {w}, 0;"));
        let l_w = k.label("fl_w");
        let l_we = k.label("fl_we");
        let p_w = k.reg(PtxType::Pred);
        k.emit_label(&l_w);
        k.emit(format!("setp.ge.u32 {p_w}, {w}, {num_warps};"));
        k.bra_if(p_w, &l_we);
        k.emit(format!("mov.u32 {j}, 0;"));
        let l_j = k.label("fl_j");
        let l_je = k.label("fl_je");
        let p_j = k.reg(PtxType::Pred);
        k.emit_label(&l_j);
        k.emit(format!("setp.ge.u32 {p_j}, {j}, 16;"));
        k.bra_if(p_j, &l_je);

        let idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {idx}, {w}, 128, {j};"));
        let s16 = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {s16}, {s}, 4;"));
        k.emit(format!("add.u32 {idx}, {idx}, {s16};"));
        let sp = k.reg(PtxType::U32);
        let ip = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {idx}, 4, {smem};"));
        k.emit(format!("add.u32 {ip}, {sp}, {id_off};"));
        let cs = k.reg(PtxType::F32);
        let ci = k.reg(PtxType::U32);
        k.emit(format!("ld.shared.f32 {cs}, [{sp}];"));
        k.emit(format!("ld.shared.u32 {ci}, [{ip}];"));

        for m in 0..16 {
            let p_gt = k.reg(PtxType::Pred);
            let p_eq = k.reg(PtxType::Pred);
            let p_lt = k.reg(PtxType::Pred);
            let p_tie = k.reg(PtxType::Pred);
            let p_swp = k.reg(PtxType::Pred);
            k.emit(format!("setp.gt.f32 {p_gt}, {cs}, {};", bs[m]));
            k.emit(format!("setp.eq.f32 {p_eq}, {cs}, {};", bs[m]));
            k.emit(format!("setp.lt.u32 {p_lt}, {ci}, {};", bi[m]));
            k.emit(format!("and.pred {p_tie}, {p_eq}, {p_lt};"));
            k.emit(format!("or.pred {p_swp}, {p_gt}, {p_tie};"));
            let ns = k.reg(PtxType::F32);
            let ni = k.reg(PtxType::U32);
            k.emit(format!("selp.f32 {ns}, {}, {cs}, {p_swp};", bs[m]));
            k.emit(format!("selp.u32 {ni}, {}, {ci}, {p_swp};", bi[m]));
            k.emit(format!("selp.f32 {}, {cs}, {}, {p_swp};", bs[m], bs[m]));
            k.emit(format!("selp.u32 {}, {ci}, {}, {p_swp};", bi[m], bi[m]));
            k.emit(format!("mov.f32 {cs}, {ns};"));
            k.emit(format!("mov.u32 {ci}, {ni};"));
        }

        k.emit(format!("add.u32 {j}, {j}, 1;"));
        k.bra(&l_j);
        k.emit_label(&l_je);
        k.emit(format!("add.u32 {w}, {w}, 1;"));
        k.bra(&l_w);
        k.emit_label(&l_we);

        let gt = k.reg(PtxType::U32);
        let row_o = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {s};"));
        k.emit(format!("mad.lo.u32 {row_o}, {gt}, {n_parts}, {cid_x};"));
        k.emit(format!("shl.b32 {row_o}, {row_o}, 4;"));
        for m in 0..16u32 {
            let el = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {el}, {row_o}, {m};"));
            let osp = k.addr_add_u32_elem(part_scores, el, 4);
            let oip = k.addr_add_u32_elem(part_ids, el, 4);
            k.emit(format!("st.global.f32 [{osp}], {};", bs[m as usize]));
            k.emit(format!("st.global.u32 [{oip}], {};", bi[m as usize]));
        }
        k.emit_label(&l_skip_s);
    }

    k.emit_label(&l_flush_done);
}

fn emit_dflash_top16_warp_insert_dyn(
    k: &mut PtxKernel,
    smem: PtxReg,
    base_j: PtxReg,
    score: PtxReg,
    tok_id: PtxReg,
    cur_min_s: PtxReg,
    cur_min_id: PtxReg,
    id_off: u32,
) {
    let min_v = k.reg(PtxType::F32);
    let min_id = k.reg(PtxType::U32);
    let min_j = k.reg(PtxType::U32);
    let p_init = k.reg(PtxType::U32);
    let i_init = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {p_init}, {base_j}, 4, {smem};"));
    k.emit(format!("add.u32 {i_init}, {p_init}, {id_off};"));
    k.emit(format!("ld.shared.f32 {min_v}, [{p_init}];"));
    k.emit(format!("ld.shared.u32 {min_id}, [{i_init}];"));
    k.emit(format!("mov.u32 {min_j}, 0;"));

    for j in 1..16u32 {
        let pj = k.reg(PtxType::U32);
        let ij = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {pj}, {p_init}, {};", j * 4));
        k.emit(format!("add.u32 {ij}, {i_init}, {};", j * 4));
        let v = k.reg(PtxType::F32);
        let idv = k.reg(PtxType::U32);
        k.emit(format!("ld.shared.f32 {v}, [{pj}];"));
        k.emit(format!("ld.shared.u32 {idv}, [{ij}];"));
        let p_lt = k.reg(PtxType::Pred);
        let p_eq = k.reg(PtxType::Pred);
        let p_gtid = k.reg(PtxType::Pred);
        let p_tie = k.reg(PtxType::Pred);
        let p_worse = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.f32 {p_lt}, {v}, {min_v};"));
        k.emit(format!("setp.eq.f32 {p_eq}, {v}, {min_v};"));
        k.emit(format!("setp.gt.u32 {p_gtid}, {idv}, {min_id};"));
        k.emit(format!("and.pred {p_tie}, {p_eq}, {p_gtid};"));
        k.emit(format!("or.pred {p_worse}, {p_lt}, {p_tie};"));
        k.emit(format!("selp.f32 {min_v}, {v}, {min_v}, {p_worse};"));
        k.emit(format!("selp.u32 {min_id}, {idv}, {min_id}, {p_worse};"));
        k.emit(format!("selp.u32 {min_j}, {j}, {min_j}, {p_worse};"));
    }

    let p_ins_s = k.reg(PtxType::U32);
    let p_ins_i = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {p_ins_s}, {min_j}, 4, {p_init};"));
    k.emit(format!("add.u32 {p_ins_i}, {p_ins_s}, {id_off};"));
    k.emit(format!("st.shared.f32 [{p_ins_s}], {score};"));
    k.emit(format!("st.shared.u32 [{p_ins_i}], {tok_id};"));

    k.emit(format!("ld.shared.f32 {cur_min_s}, [{p_init}];"));
    k.emit(format!("ld.shared.u32 {cur_min_id}, [{i_init}];"));
    for j in 1..16u32 {
        let pj = k.reg(PtxType::U32);
        let ij = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {pj}, {p_init}, {};", j * 4));
        k.emit(format!("add.u32 {ij}, {i_init}, {};", j * 4));
        let v = k.reg(PtxType::F32);
        let idv = k.reg(PtxType::U32);
        k.emit(format!("ld.shared.f32 {v}, [{pj}];"));
        k.emit(format!("ld.shared.u32 {idv}, [{ij}];"));
        let p_lt2 = k.reg(PtxType::Pred);
        let p_eq2 = k.reg(PtxType::Pred);
        let p_gtid2 = k.reg(PtxType::Pred);
        let p_tie2 = k.reg(PtxType::Pred);
        let p_worse2 = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.f32 {p_lt2}, {v}, {cur_min_s};"));
        k.emit(format!("setp.eq.f32 {p_eq2}, {v}, {cur_min_s};"));
        k.emit(format!("setp.gt.u32 {p_gtid2}, {idv}, {cur_min_id};"));
        k.emit(format!("and.pred {p_tie2}, {p_eq2}, {p_gtid2};"));
        k.emit(format!("or.pred {p_worse2}, {p_lt2}, {p_tie2};"));
        k.emit(format!("selp.f32 {cur_min_s}, {v}, {cur_min_s}, {p_worse2};"));
        k.emit(format!("selp.u32 {cur_min_id}, {idv}, {cur_min_id}, {p_worse2};"));
    }
}

/// TensorCone-MMA single-read LM head unary top-16 (Stage 1, BF16):
/// Reads `lm_w` rows ONCE across zero-padded `CHUNK_T = 8` slots in dynamic SMEM (`4096 + 8*h_dim*2`)
/// using `mma.sync.aligned.m16n8k16`, skips ~99% of tiles via `vote.sync.any.pred`, and stages
/// warp hits through `2048 B` static SMEM for parallel 8-lane top-16 insertion.
/// Grid: `(n_parts, ceil(n_slots / 8), 1)`, Block: `128`.
fn emit_dflash_top16_stage1_bf16(k: &mut PtxKernel) {
    const CHUNK_T: usize = 8;
    let h = k.param_u64("h");
    let lm_w = k.param_u64("lm_w");
    let part_scores = k.param_u64("part_scores");
    let part_ids = k.param_u64("part_ids");
    let n_slots = k.param_u32("n_slots");
    let vocab_size = k.param_u32("vocab_size");
    let h_dim = k.param_u32("h_dim");
    let n_parts = k.param_u32("n_parts");

    k.set_maxntid(128);
    let hit_smem = k.static_smem_u32(4 * 128 * 4);
    let smem = k.dyn_smem_u32();
    let h_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {h_smem}, {smem}, 4096;"));

    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();

    emit_dflash_top16_smem_init(k, smem, tid, 4);

    let l_done = k.label("done");
    let t0 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", CHUNK_T as u32));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {n_slots};"));
    k.bra_if(p_t0, &l_done);

    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {n_slots}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", CHUNK_T as u32));

    // Stage zero-padded h[t0..t0+8, 0..h_dim] into h_smem in BF16 via coalesced 16B v4.b32 transfers.
    let d_st = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d_st}, {tid}, 3;"));
    let l_hs = k.label("hs");
    let l_hse = k.label("hse");
    let p_hs = k.reg(PtxType::Pred);
    k.emit_label(&l_hs);
    k.emit(format!("setp.ge.u32 {p_hs}, {d_st}, {h_dim};"));
    k.bra_if(p_hs, &l_hse);
    for t in 0..CHUNK_T {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_t}, {t}, {t_cnt};"));
        let mut hv = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        for r in &mut hv {
            *r = k.reg(PtxType::B32);
            k.emit(format!("mov.b32 {r}, 0;"));
        }
        let l_skip_h = k.label("hsk");
        k.bra_if_not(p_t, &l_skip_h);
        let gt = k.reg(PtxType::U32);
        let hi = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t};"));
        k.emit(format!("mad.lo.u32 {hi}, {gt}, {h_dim}, {d_st};"));
        let hp = k.addr_add_u32_elem(h, hi, 2);
        let loaded = k.ld_global_nc_v4_b32(hp);
        for (dst, src) in hv.iter().zip(loaded.iter()) {
            k.emit(format!("mov.b32 {dst}, {src};"));
        }
        k.emit_label(&l_skip_h);
        let si = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {si}, {t}, {h_dim}, {d_st};"));
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp}, {si}, 2, {h_smem};"));
        k.emit(format!(
            "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
            hv[0], hv[1], hv[2], hv[3]
        ));
    }
    k.emit(format!("add.u32 {d_st}, {d_st}, 1024;"));
    k.bra(&l_hs);
    k.emit_label(&l_hse);
    k.bar_sync();

    let gid = k.reg(PtxType::U32);
    let tig = k.reg(PtxType::U32);
    let quad_base = k.reg(PtxType::U32);
    let tig_half = k.reg(PtxType::U32);
    let src_lane_lo = k.reg(PtxType::U32);
    let src_lane_hi = k.reg(PtxType::U32);
    let tig_lsb = k.reg(PtxType::U32);
    let p_odd_tig = k.reg(PtxType::Pred);
    k.emit(format!("shr.u32 {gid}, {lane}, 2;"));
    k.emit(format!("and.b32 {tig}, {lane}, 3;"));
    k.emit(format!("and.b32 {quad_base}, {lane}, 28;"));
    k.emit(format!("shr.u32 {tig_half}, {tig}, 1;"));
    k.emit(format!("or.b32 {src_lane_lo}, {quad_base}, {tig_half};"));
    k.emit(format!("or.b32 {src_lane_hi}, {src_lane_lo}, 2;"));
    k.emit(format!("and.b32 {tig_lsb}, {tig}, 1;"));
    k.emit(format!("setp.ne.u32 {p_odd_tig}, {tig_lsb}, 0;"));

    let tig2 = k.reg(PtxType::U32);
    let tig2_p1 = k.reg(PtxType::U32);
    let tig4 = k.reg(PtxType::U32);
    let gid_h = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {tig2}, {tig}, 1;"));
    k.emit(format!("add.u32 {tig2_p1}, {tig2}, 1;"));
    k.emit(format!("shl.b32 {tig4}, {tig}, 2;"));
    k.emit(format!("mul.lo.u32 {gid_h}, {gid}, {h_dim};"));

    let p_col0 = k.reg(PtxType::Pred);
    let p_col1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_col0}, {tig2}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col1}, {tig2_p1}, {t_cnt};"));

    let warp_hit = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {warp_hit}, {wid}, 512, {hit_smem};"));
    let hit_rc = k.reg(PtxType::U32);
    let st_hit_lo = k.reg(PtxType::U32);
    let st_hit_hi = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {hit_rc}, {gid}, 8, {tig2};"));
    k.emit(format!("mad.lo.u32 {st_hit_lo}, {hit_rc}, 4, {warp_hit};"));
    k.emit(format!("add.u32 {st_hit_hi}, {st_hit_lo}, 256;"));

    let p_slot_active = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_slot_active}, {lane}, {t_cnt};"));
    let lane16 = k.reg(PtxType::U32);
    let base_slot = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lane16}, {lane}, 4;"));
    k.emit(format!("mad.lo.u32 {base_slot}, {wid}, 128, {lane16};"));

    let mut min_s = [PtxReg { id: 0, ty: PtxType::F32 }; 2];
    let mut min_id = [PtxReg { id: 0, ty: PtxType::U32 }; 2];
    for p in 0..2 {
        min_s[p] = k.reg(PtxType::F32);
        min_id[p] = k.reg(PtxType::U32);
        k.emit(format!("mov.f32 {}, 0fff800000;", min_s[p]));
        k.emit(format!("mov.u32 {}, 0xffffffff;", min_id[p]));
    }
    let slot_min_s = k.reg(PtxType::F32);
    let slot_min_id = k.reg(PtxType::U32);
    k.emit(format!("mov.f32 {slot_min_s}, 0fff800000;"));
    k.emit(format!("mov.u32 {slot_min_id}, 0xffffffff;"));

    let row_step = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_step}, {n_parts}, 6;"));
    let row_base = k.reg(PtxType::U32);
    let cta_warp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {cta_warp}, {cid_x}, 4, {wid};"));
    k.emit(format!("shl.b32 {row_base}, {cta_warp}, 4;"));

    let l_row = k.label("row");
    let l_row_end = k.label("row_end");
    let p_row = k.reg(PtxType::Pred);
    k.emit_label(&l_row);
    k.emit(format!("setp.ge.u32 {p_row}, {row_base}, {vocab_size};"));
    k.bra_if(p_row, &l_row_end);

    let row_lo = k.reg(PtxType::U32);
    let row_hi = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {row_lo}, {row_base}, {gid};"));
    k.emit(format!("add.u32 {row_hi}, {row_lo}, 8;"));
    let p_lo = k.reg(PtxType::Pred);
    let p_hi = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_lo}, {row_lo}, {vocab_size};"));
    k.emit(format!("setp.lt.u32 {p_hi}, {row_hi}, {vocab_size};"));

    let w_off_lo = k.reg(PtxType::U64);
    let w_off_hi = k.reg(PtxType::U64);
    let w_base_lo = k.reg(PtxType::U64);
    let w_base_hi = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off_lo}, {row_lo}, {h_dim};"));
    k.emit(format!("shl.b64 {w_off_lo}, {w_off_lo}, 1;"));
    k.emit(format!("add.u64 {w_base_lo}, {lm_w}, {w_off_lo};"));
    k.emit(format!("mul.wide.u32 {w_off_hi}, {row_hi}, {h_dim};"));
    k.emit(format!("shl.b64 {w_off_hi}, {w_off_hi}, 1;"));
    k.emit(format!("add.u64 {w_base_hi}, {lm_w}, {w_off_hi};"));

    let mut c = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for r in &mut c {
        *r = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {r}, 0f00000000;"));
    }

    let k_idx = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k_idx}, 0;"));
    let l_d = k.label("d");
    let l_de = k.label("de");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_d);
    k.emit(format!("setp.ge.u32 {p_d}, {k_idx}, {h_dim};"));
    k.bra_if(p_d, &l_de);

    let k_g = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {k_g}, {k_idx}, {tig4};"));
    let p_k_in = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_k_in}, {k_g}, {h_dim};"));
    let p_ld_lo = k.reg(PtxType::Pred);
    let p_ld_hi = k.reg(PtxType::Pred);
    k.emit(format!("and.pred {p_ld_lo}, {p_lo}, {p_k_in};"));
    k.emit(format!("and.pred {p_ld_hi}, {p_hi}, {p_k_in};"));

    let w_lo = [k.reg(PtxType::B32), k.reg(PtxType::B32)];
    k.emit(format!("mov.b32 {}, 0;", w_lo[0]));
    k.emit(format!("mov.b32 {}, 0;", w_lo[1]));
    let l_sk_lo = k.label("sklo");
    k.bra_if_not(p_ld_lo, &l_sk_lo);
    let wp_lo = k.addr_add_u32_elem(w_base_lo, k_g, 2);
    let lv_lo = k.ld_global_nc_v2_stream(wp_lo, pol);
    k.emit(format!("mov.b32 {}, {};", w_lo[0], lv_lo[0]));
    k.emit(format!("mov.b32 {}, {};", w_lo[1], lv_lo[1]));
    k.emit_label(&l_sk_lo);

    let w_hi = [k.reg(PtxType::B32), k.reg(PtxType::B32)];
    k.emit(format!("mov.b32 {}, 0;", w_hi[0]));
    k.emit(format!("mov.b32 {}, 0;", w_hi[1]));
    let l_sk_hi = k.label("skhi");
    k.bra_if_not(p_ld_hi, &l_sk_hi);
    let wp_hi = k.addr_add_u32_elem(w_base_hi, k_g, 2);
    let lv_hi = k.ld_global_nc_v2_stream(wp_hi, pol);
    k.emit(format!("mov.b32 {}, {};", w_hi[0], lv_hi[0]));
    k.emit(format!("mov.b32 {}, {};", w_hi[1], lv_hi[1]));
    k.emit_label(&l_sk_hi);

    let s0 = k.reg(PtxType::B32);
    let s1 = k.reg(PtxType::B32);
    let a0 = k.reg(PtxType::B32);
    let a1 = k.reg(PtxType::B32);
    let a2 = k.reg(PtxType::B32);
    let a3 = k.reg(PtxType::B32);
    k.emit(format!("shfl.sync.idx.b32 {s0}, {}, {src_lane_lo}, 31, -1;", w_lo[0]));
    k.emit(format!("shfl.sync.idx.b32 {s1}, {}, {src_lane_lo}, 31, -1;", w_lo[1]));
    k.emit(format!("selp.b32 {a0}, {s1}, {s0}, {p_odd_tig};"));
    k.emit(format!("shfl.sync.idx.b32 {s0}, {}, {src_lane_hi}, 31, -1;", w_lo[0]));
    k.emit(format!("shfl.sync.idx.b32 {s1}, {}, {src_lane_hi}, 31, -1;", w_lo[1]));
    k.emit(format!("selp.b32 {a2}, {s1}, {s0}, {p_odd_tig};"));

    k.emit(format!("shfl.sync.idx.b32 {s0}, {}, {src_lane_lo}, 31, -1;", w_hi[0]));
    k.emit(format!("shfl.sync.idx.b32 {s1}, {}, {src_lane_lo}, 31, -1;", w_hi[1]));
    k.emit(format!("selp.b32 {a1}, {s1}, {s0}, {p_odd_tig};"));
    k.emit(format!("shfl.sync.idx.b32 {s0}, {}, {src_lane_hi}, 31, -1;", w_hi[0]));
    k.emit(format!("shfl.sync.idx.b32 {s1}, {}, {src_lane_hi}, 31, -1;", w_hi[1]));
    k.emit(format!("selp.b32 {a3}, {s1}, {s0}, {p_odd_tig};"));

    let b_k0 = k.reg(PtxType::U32);
    let b_k1 = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {b_k0}, {k_idx}, {tig2};"));
    k.emit(format!("add.u32 {b_k1}, {b_k0}, 8;"));
    let p_b0 = k.reg(PtxType::Pred);
    let p_b1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_b0}, {b_k0}, {h_dim};"));
    k.emit(format!("setp.lt.u32 {p_b1}, {b_k1}, {h_dim};"));

    let b_e0 = k.reg(PtxType::U32);
    let sp0 = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {b_e0}, {gid_h}, {b_k0};"));
    k.emit(format!("mad.lo.u32 {sp0}, {b_e0}, 2, {h_smem};"));
    let b0 = k.reg(PtxType::B32);
    let b1 = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {b0}, 0;"));
    k.emit(format!("mov.b32 {b1}, 0;"));
    k.emit(format!("@{p_b0} ld.shared.b32 {b0}, [{sp0}];"));
    k.emit(format!("@{p_b1} ld.shared.b32 {b1}, [{sp0}+16];"));

    k.mma_m16n8k16_bf16_f32([a0, a1, a2, a3], [b0, b1], c);

    k.emit(format!("add.u32 {k_idx}, {k_idx}, 16;"));
    k.bra(&l_d);
    k.emit_label(&l_de);

    let p_hit = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_hit}, {tid}, {tid};")); // false init
    for (is_hi, r_val, p_row_v) in [(false, row_lo, p_lo), (true, row_hi, p_hi)] {
        for (p, p_col_v) in [(0usize, p_col0), (1usize, p_col1)] {
            let sc = c[if is_hi { p + 2 } else { p }];
            let p_cell = k.reg(PtxType::Pred);
            let p_gt = k.reg(PtxType::Pred);
            let p_eq = k.reg(PtxType::Pred);
            let p_lt = k.reg(PtxType::Pred);
            let p_tie = k.reg(PtxType::Pred);
            let p_bet = k.reg(PtxType::Pred);
            let p_w = k.reg(PtxType::Pred);
            k.emit(format!("and.pred {p_cell}, {p_row_v}, {p_col_v};"));
            k.emit(format!("setp.gt.f32 {p_gt}, {sc}, {};", min_s[p]));
            k.emit(format!("setp.eq.f32 {p_eq}, {sc}, {};", min_s[p]));
            k.emit(format!("setp.lt.u32 {p_lt}, {r_val}, {};", min_id[p]));
            k.emit(format!("and.pred {p_tie}, {p_eq}, {p_lt};"));
            k.emit(format!("or.pred {p_bet}, {p_gt}, {p_tie};"));
            k.emit(format!("and.pred {p_w}, {p_cell}, {p_bet};"));
            k.emit(format!("or.pred {p_hit}, {p_hit}, {p_w};"));
        }
    }

    let p_any = k.reg(PtxType::Pred);
    k.emit(format!("vote.sync.any.pred {p_any}, {p_hit}, -1;"));
    let l_skip_ins = k.label("skins");
    k.bra_if_not(p_any, &l_skip_ins);

    k.emit(format!("st.shared.f32 [{st_hit_lo}], {};", c[0]));
    k.emit(format!("st.shared.f32 [{st_hit_lo}+4], {};", c[1]));
    k.emit(format!("st.shared.f32 [{st_hit_hi}], {};", c[2]));
    k.emit(format!("st.shared.f32 [{st_hit_hi}+4], {};", c[3]));
    k.emit("bar.warp.sync -1;");

    let l_ins_join = k.label("insjn");
    k.bra_if_not(p_slot_active, &l_ins_join);
    let r_i = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {r_i}, 0;"));
    let l_ri = k.label("ri");
    let l_rie = k.label("rie");
    k.emit_label(&l_ri);
    let p_ri = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_ri}, {r_i}, 16;"));
    k.bra_if(p_ri, &l_rie);
    let cur_row = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {cur_row}, {row_base}, {r_i};"));
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {cur_row}, {vocab_size};"));
    k.bra_if(p_oob, &l_rie);

    let r8 = k.reg(PtxType::U32);
    let h_idx = k.reg(PtxType::U32);
    let h_ptr = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r8}, {r_i}, 3;"));
    k.emit(format!("add.u32 {h_idx}, {r8}, {lane};"));
    k.emit(format!("mad.lo.u32 {h_ptr}, {h_idx}, 4, {warp_hit};"));
    let sc = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {sc}, [{h_ptr}];"));

    let p_gt = k.reg(PtxType::Pred);
    let p_eq = k.reg(PtxType::Pred);
    let p_lt = k.reg(PtxType::Pred);
    let p_tie = k.reg(PtxType::Pred);
    let p_ins = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.f32 {p_gt}, {sc}, {slot_min_s};"));
    k.emit(format!("setp.eq.f32 {p_eq}, {sc}, {slot_min_s};"));
    k.emit(format!("setp.lt.u32 {p_lt}, {cur_row}, {slot_min_id};"));
    k.emit(format!("and.pred {p_tie}, {p_eq}, {p_lt};"));
    k.emit(format!("or.pred {p_ins}, {p_gt}, {p_tie};"));
    let l_rnext = k.label("rnxt");
    k.bra_if_not(p_ins, &l_rnext);
    emit_dflash_top16_warp_insert_dyn(k, smem, base_slot, sc, cur_row, slot_min_s, slot_min_id, 2048);
    k.emit_label(&l_rnext);
    k.emit(format!("add.u32 {r_i}, {r_i}, 1;"));
    k.bra(&l_ri);
    k.emit_label(&l_rie);

    k.emit_label(&l_ins_join);
    k.emit("bar.warp.sync -1;");
    let sh_a = k.reg(PtxType::B32);
    let sh_b = k.reg(PtxType::B32);
    for (p, src_col) in [(0usize, tig2), (1usize, tig2_p1)] {
        k.emit(format!("mov.b32 {sh_a}, {slot_min_s};"));
        k.emit(format!("shfl.sync.idx.b32 {sh_b}, {sh_a}, {src_col}, 31, -1;"));
        k.emit(format!("mov.b32 {}, {sh_b};", min_s[p]));
        k.emit(format!("mov.b32 {sh_a}, {slot_min_id};"));
        k.emit(format!("shfl.sync.idx.b32 {sh_b}, {sh_a}, {src_col}, 31, -1;"));
        k.emit(format!("mov.b32 {}, {sh_b};", min_id[p]));
    }
    k.emit_label(&l_skip_ins);

    k.emit(format!("add.u32 {row_base}, {row_base}, {row_step};"));
    k.bra(&l_row);
    k.emit_label(&l_row_end);
    k.bar_sync();

    emit_dflash_top16_cta_flush(k, smem, wid, lane, cid_x, t0, t_cnt, n_parts, part_scores, part_ids, 4);
    k.emit_label(&l_done);
    k.ret();
}

#[allow(clippy::too_many_arguments)]
fn emit_nvfp4_128k_vocab_step(
    k: &mut PtxKernel,
    pol: PtxReg,
    h_dim: PtxReg,
    half_cols: PtxReg,
    p_h32: PtxReg,
    k_idx: PtxReg,
    tig5: PtxReg,
    tig2: PtxReg,
    tig8: PtxReg,
    quad_base: PtxReg,
    gid_h: PtxReg,
    p_gid_t: PtxReg,
    h_smem: PtxReg,
    p_lo: PtxReg,
    p_hi: PtxReg,
    w_base_lo: PtxReg,
    s_base_lo: PtxReg,
    w_base_hi: PtxReg,
    s_base_hi: PtxReg,
    zeros: [PtxReg; 4],
    acc: &mut [PtxReg; 4],
    tag: &str,
) {
    let k_lane = k.reg(PtxType::U32);
    let kb = k.reg(PtxType::U32);
    let kb8 = k.reg(PtxType::U32);
    let kblk = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {k_lane}, {k_idx}, {tig5};"));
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
    k.emit(format!("and.pred {p_fast}, {p_h32}, {p_kb16};"));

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

    let (raw_lo, fs_lo0, fs_lo1) = load_nvfp4_row(k, p_lo, w_base_lo, s_base_lo, &format!("{tag}_lo"));
    let (raw_hi, fs_hi0, fs_hi1) = load_nvfp4_row(k, p_hi, w_base_hi, s_base_hi, &format!("{tag}_hi"));
    let fs_lo0_b = k.reg(PtxType::B32);
    let fs_lo1_b = k.reg(PtxType::B32);
    let fs_hi0_b = k.reg(PtxType::B32);
    let fs_hi1_b = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {fs_lo0_b}, {fs_lo0};"));
    k.emit(format!("mov.b32 {fs_lo1_b}, {fs_lo1};"));
    k.emit(format!("mov.b32 {fs_hi0_b}, {fs_hi0};"));
    k.emit(format!("mov.b32 {fs_hi1_b}, {fs_hi1};"));

    let l_sub_end = k.label(&format!("{tag}_sub_end"));
    for sub_blk in 0..8usize {
        let src_tig = (sub_blk >> 1) as u32;
        let half32 = sub_blk & 1;
        let k_sub = k.reg(PtxType::U32);
        let p_ksub = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {k_sub}, {k_idx}, {};", (sub_blk as u32) * 16));
        k.emit(format!("setp.ge.u32 {p_ksub}, {k_sub}, {h_dim};"));
        k.bra_if(p_ksub, &l_sub_end);

        let src_lane = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {src_lane}, {quad_base}, {src_tig};"));

        let w0_lo = k.reg(PtxType::B32);
        let w1_lo = k.reg(PtxType::B32);
        let w0_hi = k.reg(PtxType::B32);
        let w1_hi = k.reg(PtxType::B32);
        k.emit(format!("shfl.sync.idx.b32 {w0_lo}, {}, {src_lane}, 31, -1;", raw_lo[half32 * 2]));
        k.emit(format!("shfl.sync.idx.b32 {w1_lo}, {}, {src_lane}, 31, -1;", raw_lo[half32 * 2 + 1]));
        k.emit(format!("shfl.sync.idx.b32 {w0_hi}, {}, {src_lane}, 31, -1;", raw_hi[half32 * 2]));
        k.emit(format!("shfl.sync.idx.b32 {w1_hi}, {}, {src_lane}, 31, -1;", raw_hi[half32 * 2 + 1]));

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

        let b_k0 = k.reg(PtxType::U32);
        let b_k1 = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {b_k0}, {k_sub}, {tig2};"));
        k.emit(format!("add.u32 {b_k1}, {b_k0}, 8;"));
        let p_bk0 = k.reg(PtxType::Pred);
        let p_bk1 = k.reg(PtxType::Pred);
        let p_lb0 = k.reg(PtxType::Pred);
        let p_lb1 = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_bk0}, {b_k0}, {h_dim};"));
        k.emit(format!("setp.lt.u32 {p_bk1}, {b_k1}, {h_dim};"));
        k.emit(format!("and.pred {p_lb0}, {p_gid_t}, {p_bk0};"));
        k.emit(format!("and.pred {p_lb1}, {p_gid_t}, {p_bk1};"));
        let b_e0 = k.reg(PtxType::U32);
        let sp0 = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {b_e0}, {gid_h}, {b_k0};"));
        k.emit(format!("mad.lo.u32 {sp0}, {b_e0}, 2, {h_smem};"));
        let b0 = k.reg(PtxType::B32);
        let b1 = k.reg(PtxType::B32);
        k.emit(format!("mov.b32 {b0}, 0;"));
        k.emit(format!("mov.b32 {b1}, 0;"));
        k.emit(format!("@{p_lb0} ld.shared.b32 {b0}, [{sp0}];"));
        k.emit(format!("@{p_lb1} ld.shared.b32 {b1}, [{sp0}+16];"));

        let d_out = [
            k.reg(PtxType::F32),
            k.reg(PtxType::F32),
            k.reg(PtxType::F32),
            k.reg(PtxType::F32),
        ];
        k.mma_m16n8k16_f16_f32([a0, a1, a2, a3], [b0, b1], zeros, d_out);
        k.emit(format!("fma.rn.f32 {}, {}, {fs_lo}, {};", acc[0], d_out[0], acc[0]));
        k.emit(format!("fma.rn.f32 {}, {}, {fs_lo}, {};", acc[1], d_out[1], acc[1]));
        k.emit(format!("fma.rn.f32 {}, {}, {fs_hi}, {};", acc[2], d_out[2], acc[2]));
        k.emit(format!("fma.rn.f32 {}, {}, {fs_hi}, {};", acc[3], d_out[3], acc[3]));
    }
    k.emit_label(&l_sub_end);
}

/// Batched single-read LM head unary top-16 (Stage 1, Vitrified-NVFP4):
/// Reads `lm_packed`/`lm_scales` rows ONCE across up to `CHUNK_T = 8` slots staged in SMEM (`f16x2`).
/// Grid: `(n_parts, ceil(n_slots / 8), 1)`, Block: `256`.
fn emit_dflash_top16_stage1_nvfp4(k: &mut PtxKernel) {
    const CHUNK_T: usize = 8;
    let h = k.param_u64("h");
    let lm_packed = k.param_u64("lm_packed");
    let lm_scales = k.param_u64("lm_scales");
    let lm_scale2 = k.param_u64("lm_scale2");
    let part_scores = k.param_u64("part_scores");
    let part_ids = k.param_u64("part_ids");
    let n_slots = k.param_u32("n_slots");
    let vocab_size = k.param_u32("vocab_size");
    let h_dim = k.param_u32("h_dim");
    let n_parts = k.param_u32("n_parts");

    k.set_maxntid(256);
    let hit_smem = k.static_smem_u32(8 * 128 * 4);
    let smem = k.dyn_smem_u32();
    let h_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {h_smem}, {smem}, 8192;"));

    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();

    emit_dflash_top16_smem_init(k, smem, tid, 8);

    let l_done = k.label("done");
    let t0 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", CHUNK_T as u32));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {n_slots};"));
    k.bra_if(p_t0, &l_done);
    k.pdl_wait();

    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {n_slots}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", CHUNK_T as u32));

    let h_stride = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {h_stride}, {h_dim}, 8;"));

    // Stage zero-padded h[t0..t0+8, 0..h_dim] into h_smem (+8 f16 stride) as F16 via coalesced 16B v4.b32 loads.
    let d_st = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d_st}, {tid}, 3;"));
    let l_hs = k.label("hs");
    let l_hse = k.label("hse");
    let p_hs = k.reg(PtxType::Pred);
    k.emit_label(&l_hs);
    k.emit(format!("setp.ge.u32 {p_hs}, {d_st}, {h_dim};"));
    k.bra_if(p_hs, &l_hse);
    let l_hse_t = k.label("hset");
    for t in 0..CHUNK_T {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_hse_t);
        let gt = k.reg(PtxType::U32);
        let hi = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t};"));
        k.emit(format!("mad.lo.u32 {hi}, {gt}, {h_dim}, {d_st};"));
        let hp = k.addr_add_u32_elem(h, hi, 2);
        let hv = k.ld_global_nc_v4_b32(hp);
        let mut h2 = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        for i in 0..4 {
            let (a, b) = k.bf16x2_to_f32_pair(hv[i]);
            h2[i] = k.f32_pair_to_f16x2(a, b);
        }
        let si = k.reg(PtxType::U32);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {si}, {t}, {h_stride}, {d_st};"));
        k.emit(format!("mad.lo.u32 {sp}, {si}, 2, {h_smem};"));
        k.emit(format!(
            "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
            h2[0], h2[1], h2[2], h2[3]
        ));
    }
    k.emit_label(&l_hse_t);
    k.emit(format!("add.u32 {d_st}, {d_st}, 2048;"));
    k.bra(&l_hs);
    k.emit_label(&l_hse);
    k.bar_sync();

    let sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc2}, [{lm_scale2}];"));
    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half_cols}, {h_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {h_dim}, 4;"));

    let gid = k.reg(PtxType::U32);
    let tig = k.reg(PtxType::U32);
    let quad_base = k.reg(PtxType::U32);
    let tig2 = k.reg(PtxType::U32);
    let tig2_p1 = k.reg(PtxType::U32);
    let tig5 = k.reg(PtxType::U32);
    let tig8 = k.reg(PtxType::U32);
    let gid_h = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {gid}, {lane}, 2;"));
    k.emit(format!("and.b32 {tig}, {lane}, 3;"));
    k.emit(format!("and.b32 {quad_base}, {lane}, 28;"));
    k.emit(format!("shl.b32 {tig2}, {tig}, 1;"));
    k.emit(format!("add.u32 {tig2_p1}, {tig2}, 1;"));
    k.emit(format!("shl.b32 {tig5}, {tig}, 5;"));
    k.emit(format!("shl.b32 {tig8}, {tig}, 3;"));
    k.emit(format!("mul.lo.u32 {gid_h}, {gid}, {h_stride};"));

    let p_gid_t = k.reg(PtxType::Pred);
    let p_col0 = k.reg(PtxType::Pred);
    let p_col1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_gid_t}, {gid}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col0}, {tig2}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col1}, {tig2_p1}, {t_cnt};"));

    let warp_hit = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {warp_hit}, {wid}, 512, {hit_smem};"));
    let hit_rc = k.reg(PtxType::U32);
    let st_hit_lo = k.reg(PtxType::U32);
    let st_hit_hi = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {hit_rc}, {gid}, 8, {tig2};"));
    k.emit(format!("mad.lo.u32 {st_hit_lo}, {hit_rc}, 4, {warp_hit};"));
    k.emit(format!("add.u32 {st_hit_hi}, {st_hit_lo}, 256;"));

    let p_slot_active = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_slot_active}, {lane}, {t_cnt};"));
    let lane16 = k.reg(PtxType::U32);
    let base_slot = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lane16}, {lane}, 4;"));
    k.emit(format!("mad.lo.u32 {base_slot}, {wid}, 128, {lane16};"));

    let mut min_s = [PtxReg { id: 0, ty: PtxType::F32 }; 2];
    let mut min_id = [PtxReg { id: 0, ty: PtxType::U32 }; 2];
    for p in 0..2 {
        min_s[p] = k.reg(PtxType::F32);
        min_id[p] = k.reg(PtxType::U32);
        k.emit(format!("mov.f32 {}, 0fff800000;", min_s[p]));
        k.emit(format!("mov.u32 {}, 0xffffffff;", min_id[p]));
    }
    let slot_min_s = k.reg(PtxType::F32);
    let slot_min_id = k.reg(PtxType::U32);
    k.emit(format!("mov.f32 {slot_min_s}, 0fff800000;"));
    k.emit(format!("mov.u32 {slot_min_id}, 0xffffffff;"));

    let mut zeros = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for z in &mut zeros {
        *z = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {z}, 0f00000000;"));
    }

    let row_step = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_step}, {n_parts}, 7;"));
    let h_rem31 = k.reg(PtxType::U32);
    let p_h32 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {h_rem31}, {h_dim}, 31;"));
    k.emit(format!("setp.eq.u32 {p_h32}, {h_rem31}, 0;"));
    let row_base = k.reg(PtxType::U32);
    let cta_warp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {cta_warp}, {cid_x}, 8, {wid};"));
    k.emit(format!("shl.b32 {row_base}, {cta_warp}, 4;"));

    let l_row = k.label("row");
    let l_row_end = k.label("row_end");
    let p_row = k.reg(PtxType::Pred);
    k.emit_label(&l_row);
    k.emit(format!("setp.ge.u32 {p_row}, {row_base}, {vocab_size};"));
    k.bra_if(p_row, &l_row_end);

    let row_lo = k.reg(PtxType::U32);
    let row_hi = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {row_lo}, {row_base}, {gid};"));
    k.emit(format!("add.u32 {row_hi}, {row_lo}, 8;"));
    let p_lo = k.reg(PtxType::Pred);
    let p_hi = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_lo}, {row_lo}, {vocab_size};"));
    k.emit(format!("setp.lt.u32 {p_hi}, {row_hi}, {vocab_size};"));

    let w_off_lo = k.reg(PtxType::U64);
    let w_off_hi = k.reg(PtxType::U64);
    let s_off_lo = k.reg(PtxType::U64);
    let s_off_hi = k.reg(PtxType::U64);
    let w_base_lo = k.reg(PtxType::U64);
    let w_base_hi = k.reg(PtxType::U64);
    let s_base_lo = k.reg(PtxType::U64);
    let s_base_hi = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off_lo}, {row_lo}, {half_cols};"));
    k.emit(format!("mul.wide.u32 {w_off_hi}, {row_hi}, {half_cols};"));
    k.emit(format!("mul.wide.u32 {s_off_lo}, {row_lo}, {blk_cols};"));
    k.emit(format!("mul.wide.u32 {s_off_hi}, {row_hi}, {blk_cols};"));
    k.emit(format!("add.u64 {w_base_lo}, {lm_packed}, {w_off_lo};"));
    k.emit(format!("add.u64 {w_base_hi}, {lm_packed}, {w_off_hi};"));
    k.emit(format!("add.u64 {s_base_lo}, {lm_scales}, {s_off_lo};"));
    k.emit(format!("add.u64 {s_base_hi}, {lm_scales}, {s_off_hi};"));

    let mut c = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for acc in &mut c {
        *acc = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    }

    let k_idx = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k_idx}, 0;"));
    let l_d = k.label("d");
    let l_de = k.label("de");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_d);
    k.emit(format!("setp.ge.u32 {p_d}, {k_idx}, {h_dim};"));
    k.bra_if(p_d, &l_de);

    emit_nvfp4_128k_vocab_step(
        k, pol, h_dim, half_cols, p_h32, k_idx, tig5, tig2, tig8, quad_base, gid_h, p_gid_t,
        h_smem, p_lo, p_hi, w_base_lo, s_base_lo, w_base_hi, s_base_hi, zeros, &mut c, "df_s1",
    );

    k.emit(format!("add.u32 {k_idx}, {k_idx}, 128;"));
    k.bra(&l_d);
    k.emit_label(&l_de);

    for acc in &mut c {
        k.emit(format!("mul.f32 {acc}, {acc}, {sc2};"));
    }

    let p_hit = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_hit}, {tid}, {tid};"));
    for (is_hi, r_val, p_row_v) in [(false, row_lo, p_lo), (true, row_hi, p_hi)] {
        for (p, p_col_v) in [(0usize, p_col0), (1usize, p_col1)] {
            let sc = c[if is_hi { p + 2 } else { p }];
            let p_cell = k.reg(PtxType::Pred);
            let p_gt = k.reg(PtxType::Pred);
            let p_eq = k.reg(PtxType::Pred);
            let p_lt = k.reg(PtxType::Pred);
            let p_tie = k.reg(PtxType::Pred);
            let p_bet = k.reg(PtxType::Pred);
            let p_w = k.reg(PtxType::Pred);
            k.emit(format!("and.pred {p_cell}, {p_row_v}, {p_col_v};"));
            k.emit(format!("setp.gt.f32 {p_gt}, {sc}, {};", min_s[p]));
            k.emit(format!("setp.eq.f32 {p_eq}, {sc}, {};", min_s[p]));
            k.emit(format!("setp.lt.u32 {p_lt}, {r_val}, {};", min_id[p]));
            k.emit(format!("and.pred {p_tie}, {p_eq}, {p_lt};"));
            k.emit(format!("or.pred {p_bet}, {p_gt}, {p_tie};"));
            k.emit(format!("and.pred {p_w}, {p_cell}, {p_bet};"));
            k.emit(format!("or.pred {p_hit}, {p_hit}, {p_w};"));
        }
    }

    let p_any = k.reg(PtxType::Pred);
    k.emit(format!("vote.sync.any.pred {p_any}, {p_hit}, -1;"));
    let l_skip_ins = k.label("skins");
    k.bra_if_not(p_any, &l_skip_ins);

    k.emit(format!("st.shared.f32 [{st_hit_lo}], {};", c[0]));
    k.emit(format!("st.shared.f32 [{st_hit_lo}+4], {};", c[1]));
    k.emit(format!("st.shared.f32 [{st_hit_hi}], {};", c[2]));
    k.emit(format!("st.shared.f32 [{st_hit_hi}+4], {};", c[3]));
    k.emit("bar.warp.sync -1;");

    let l_ins_join = k.label("insjn");
    k.bra_if_not(p_slot_active, &l_ins_join);
    let r_i = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {r_i}, 0;"));
    let l_ri = k.label("ri");
    let l_rie = k.label("rie");
    k.emit_label(&l_ri);
    let p_ri = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_ri}, {r_i}, 16;"));
    k.bra_if(p_ri, &l_rie);
    let cur_row = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {cur_row}, {row_base}, {r_i};"));
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {cur_row}, {vocab_size};"));
    k.bra_if(p_oob, &l_rie);

    let r8 = k.reg(PtxType::U32);
    let h_idx = k.reg(PtxType::U32);
    let h_ptr = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {r8}, {r_i}, 3;"));
    k.emit(format!("add.u32 {h_idx}, {r8}, {lane};"));
    k.emit(format!("mad.lo.u32 {h_ptr}, {h_idx}, 4, {warp_hit};"));
    let sc = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.f32 {sc}, [{h_ptr}];"));

    let p_gt = k.reg(PtxType::Pred);
    let p_eq = k.reg(PtxType::Pred);
    let p_lt = k.reg(PtxType::Pred);
    let p_tie = k.reg(PtxType::Pred);
    let p_ins = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.f32 {p_gt}, {sc}, {slot_min_s};"));
    k.emit(format!("setp.eq.f32 {p_eq}, {sc}, {slot_min_s};"));
    k.emit(format!("setp.lt.u32 {p_lt}, {cur_row}, {slot_min_id};"));
    k.emit(format!("and.pred {p_tie}, {p_eq}, {p_lt};"));
    k.emit(format!("or.pred {p_ins}, {p_gt}, {p_tie};"));
    let l_rnext = k.label("rnxt");
    k.bra_if_not(p_ins, &l_rnext);
    emit_dflash_top16_warp_insert_dyn(
        k, smem, base_slot, sc, cur_row, slot_min_s, slot_min_id, 4096,
    );
    k.emit_label(&l_rnext);
    k.emit(format!("add.u32 {r_i}, {r_i}, 1;"));
    k.bra(&l_ri);
    k.emit_label(&l_rie);

    k.emit_label(&l_ins_join);
    k.emit("bar.warp.sync -1;");
    let sh_a = k.reg(PtxType::B32);
    let sh_b = k.reg(PtxType::B32);
    for (p, src_col) in [(0usize, tig2), (1usize, tig2_p1)] {
        k.emit(format!("mov.b32 {sh_a}, {slot_min_s};"));
        k.emit(format!("shfl.sync.idx.b32 {sh_b}, {sh_a}, {src_col}, 31, -1;"));
        k.emit(format!("mov.b32 {}, {sh_b};", min_s[p]));
        k.emit(format!("mov.b32 {sh_a}, {slot_min_id};"));
        k.emit(format!("shfl.sync.idx.b32 {sh_b}, {sh_a}, {src_col}, 31, -1;"));
        k.emit(format!("mov.b32 {}, {sh_b};", min_id[p]));
    }
    k.emit_label(&l_skip_ins);

    k.emit(format!("add.u32 {row_base}, {row_base}, {row_step};"));
    k.bra(&l_row);
    k.emit_label(&l_row_end);
    k.bar_sync();

    emit_dflash_top16_cta_flush(k, smem, wid, lane, cid_x, t0, t_cnt, n_parts, part_scores, part_ids, 8);
    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Multi-block top-K reduction across `n_parts * 16` candidates using 256 threads with
/// early-reject insertion and lockstep 16-step multi-way warp merge.
/// Grid: `(n_slots, 1, 1)`, Block: `256`.
fn emit_dflash_top16_reduce(k: &mut PtxKernel) {
    let part_scores = k.param_u64("part_scores");
    let part_ids = k.param_u64("part_ids");
    let out_scores = k.param_u64("out_scores");
    let out_ids = k.param_u64("out_ids");
    let n_slots = k.param_u32("n_slots");
    let n_parts = k.param_u32("n_parts");
    let k_top = k.param_u32("k_top");

    k.set_maxntid(256);
    // SMEM: transposed 16 * 256 u64 keys (32768 B) + 8 warp u64 (64 B) + win_key (8 B) + win_tid (4 B) = 32896 B.
    let smem = k.static_smem_u32(32896);
    let red_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {red_smem}, {smem}, 32768;"));

    let tid = k.tid_x();
    let t_idx = k.ctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {n_slots};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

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

    let _ = k_top;
    let mut bs = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
    let mut bi = [PtxReg { id: 0, ty: PtxType::U32 }; 16];
    for m in 0..16 {
        bs[m] = k.reg(PtxType::F32);
        bi[m] = k.reg(PtxType::U32);
        k.emit(format!("mov.f32 {}, 0fff800000;", bs[m]));
        k.emit(format!("mov.u32 {}, 0xffffffff;", bi[m]));
    }

    let total = k.reg(PtxType::U32);
    let base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {total}, {n_parts}, 4;"));
    k.emit(format!("mul.lo.u32 {base}, {t_idx}, {total};"));

    let i = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {i}, {tid};"));
    let l_i = k.label("red_i");
    let l_ie = k.label("red_ie");
    let l_next_i = k.label("red_nx");
    let p_i = k.reg(PtxType::Pred);
    k.emit_label(&l_i);
    k.emit(format!("setp.ge.u32 {p_i}, {i}, {total};"));
    k.bra_if(p_i, &l_ie);

    let el = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {el}, {base}, {i};"));
    let sp = k.addr_add_u32_elem(part_scores, el, 4);
    let ip = k.addr_add_u32_elem(part_ids, el, 4);
    let cs = k.reg(PtxType::F32);
    let ci = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.f32 {cs}, [{sp}];"));
    k.emit(format!("ld.global.nc.u32 {ci}, [{ip}];"));

    let p_gt15 = k.reg(PtxType::Pred);
    let p_eq15 = k.reg(PtxType::Pred);
    let p_lt15 = k.reg(PtxType::Pred);
    let p_tie15 = k.reg(PtxType::Pred);
    let p_keep = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.f32 {p_gt15}, {cs}, {};", bs[15]));
    k.emit(format!("setp.eq.f32 {p_eq15}, {cs}, {};", bs[15]));
    k.emit(format!("setp.lt.u32 {p_lt15}, {ci}, {};", bi[15]));
    k.emit(format!("and.pred {p_tie15}, {p_eq15}, {p_lt15};"));
    k.emit(format!("or.pred {p_keep}, {p_gt15}, {p_tie15};"));
    k.bra_if_not(p_keep, &l_next_i);

    for m in 0..16 {
        let p_gt = k.reg(PtxType::Pred);
        let p_eq = k.reg(PtxType::Pred);
        let p_lt = k.reg(PtxType::Pred);
        let p_tie = k.reg(PtxType::Pred);
        let p_swp = k.reg(PtxType::Pred);
        k.emit(format!("setp.gt.f32 {p_gt}, {cs}, {};", bs[m]));
        k.emit(format!("setp.eq.f32 {p_eq}, {cs}, {};", bs[m]));
        k.emit(format!("setp.lt.u32 {p_lt}, {ci}, {};", bi[m]));
        k.emit(format!("and.pred {p_tie}, {p_eq}, {p_lt};"));
        k.emit(format!("or.pred {p_swp}, {p_gt}, {p_tie};"));
        let ns = k.reg(PtxType::F32);
        let ni = k.reg(PtxType::U32);
        k.emit(format!("selp.f32 {ns}, {}, {cs}, {p_swp};", bs[m]));
        k.emit(format!("selp.u32 {ni}, {}, {ci}, {p_swp};", bi[m]));
        k.emit(format!("selp.f32 {}, {cs}, {}, {p_swp};", bs[m], bs[m]));
        k.emit(format!("selp.u32 {}, {ci}, {}, {p_swp};", bi[m], bi[m]));
        k.emit(format!("mov.f32 {cs}, {ns};"));
        k.emit(format!("mov.u32 {ci}, {ni};"));
    }

    k.emit_label(&l_next_i);
    k.emit(format!("add.u32 {i}, {i}, 256;"));
    k.bra(&l_i);
    k.emit_label(&l_ie);

    let cur_key = k.reg(PtxType::U64);
    for m in 0..16usize {
        let pk = k.pack_score_id_u64(bs[m], bi[m]);
        if m == 0 {
            k.emit(format!("mov.u64 {cur_key}, {pk};"));
        } else {
            let sidx = k.reg(PtxType::U32);
            let spp = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {sidx}, {tid}, {};", (m as u32) * 256));
            k.emit(format!("mad.lo.u32 {spp}, {sidx}, 8, {smem};"));
            k.emit(format!("st.shared.u64 [{spp}], {pk};"));
        }
    }

    let ptr_r = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {ptr_r}, 0;"));
    let wp8 = k.reg(PtxType::U32);
    let lp_s8 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp8}, {wid}, 8, {red_smem};"));
    k.emit(format!("mad.lo.u32 {lp_s8}, {lane}, 8, {red_smem};"));
    let out_base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {out_base}, {t_idx}, 4;"));

    for out_m in 0..16u32 {
        let w_key = k.warp_reduce_max_u64(cur_key);
        k.emit(format!("@{p_l0} st.shared.u64 [{wp8}], {w_key};"));
        k.bar_sync();

        let bk = k.reg(PtxType::U64);
        k.emit(format!("mov.u64 {bk}, 0;"));
        k.emit(format!("@{p_act8} ld.shared.u64 {bk}, [{lp_s8}];"));
        let g_key = k.warp_reduce_max_u64(bk);
        k.emit(format!("@{p_t0} st.shared.u64 [{red_smem}+64], {g_key};"));
        k.emit(format!("@{p_t0} st.shared.u32 [{red_smem}+72], 256;"));
        k.bar_sync();

        let win_key = k.reg(PtxType::U64);
        k.emit(format!("ld.shared.u64 {win_key}, [{red_smem}+64];"));
        let p_hit = k.reg(PtxType::Pred);
        let min_sink = k.reg(PtxType::U32);
        k.emit(format!("setp.eq.u64 {p_hit}, {cur_key}, {win_key};"));
        k.emit(format!("@{p_hit} atom.shared.min.u32 {min_sink}, [{red_smem}+72], {tid};"));
        k.bar_sync();

        let win_tid = k.reg(PtxType::U32);
        k.emit(format!("ld.shared.u32 {win_tid}, [{red_smem}+72];"));
        let p_wtid = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_wtid}, {tid}, {win_tid};"));
        let l_skip_pop = k.label("skpop");
        k.bra_if_not(p_wtid, &l_skip_pop);
        k.emit(format!("add.u32 {ptr_r}, {ptr_r}, 1;"));
        let p_has_nxt = k.reg(PtxType::Pred);
        let l_empty = k.label("emppop");
        k.emit(format!("setp.lt.u32 {p_has_nxt}, {ptr_r}, 16;"));
        k.bra_if_not(p_has_nxt, &l_empty);
        let nxt_idx = k.reg(PtxType::U32);
        let nxt_sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {nxt_idx}, {ptr_r}, 256, {tid};"));
        k.emit(format!("mad.lo.u32 {nxt_sp}, {nxt_idx}, 8, {smem};"));
        k.emit(format!("ld.shared.u64 {cur_key}, [{nxt_sp}];"));
        k.bra(&l_skip_pop);
        k.emit_label(&l_empty);
        k.emit(format!("mov.u64 {cur_key}, 0;"));
        k.emit_label(&l_skip_pop);

        let (win_s, win_i) = k.unpack_score_id_u64(win_key);
        let oel = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {oel}, {out_base}, {out_m};"));
        let osp = k.addr_add_u32_elem(out_scores, oel, 4);
        let oip = k.addr_add_u32_elem(out_ids, oel, 4);
        k.emit(format!("@{p_t0} st.global.f32 [{osp}], {win_s};"));
        k.emit(format!("@{p_t0} st.global.u32 [{oip}], {win_i};"));
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Exact DFlash2 `CandidateSelector`:
/// `S_t(prev_tok, cand_b) = unary_scores[t, b] + sum_r (pred_codebook[prev_tok, r] * proj_h[t, r]) * succ_codebook[cand_ids[t, b], r]`
/// Self-conditioned greedy walk starting from `*anchor_tok_ptr`, writing `out_draft_tokens[0] = anchor`,
/// `out_draft_tokens[t + 1] = cand_ids[t, b*]`, and `out_slot_probs[t] = softmax(S_t)[b*]`.
/// Grid: `(1, 1, 1)`, Block: `256`.
fn emit_dflash_candidate_selector(k: &mut PtxKernel) {
    let unary_scores = k.param_u64("unary_scores");
    let cand_ids = k.param_u64("cand_ids");
    let proj_h = k.param_u64("proj_h");
    let pred_codebook = k.param_u64("pred_codebook");
    let succ_codebook = k.param_u64("succ_codebook");
    let anchor_tok_ptr = k.param_u64("anchor_tok_ptr");
    let out_draft_tokens = k.param_u64("out_draft_tokens");
    let out_slot_probs = k.param_u64("out_slot_probs");
    let n_slots = k.param_u32("n_slots");
    let n_cand = k.param_u32("n_cand");
    let rank = k.param_u32("rank");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(256); // scores[0..32] + [128]=prev_tok
    let tid = k.tid_x();
    let p_t0 = k.reg(PtxType::Pred);
    let p_r8 = k.reg(PtxType::Pred);
    let r_rem7 = k.reg(PtxType::U32);
    let cand0 = k.reg(PtxType::U32);
    let sub = k.reg(PtxType::U32);
    let p_sub0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {tid}, 0;"));
    k.emit(format!("and.b32 {r_rem7}, {rank}, 7;"));
    k.emit(format!("setp.eq.u32 {p_r8}, {r_rem7}, 0;"));
    k.emit(format!("shr.u32 {cand0}, {tid}, 4;"));
    k.emit(format!("and.b32 {sub}, {tid}, 15;"));
    k.emit(format!("setp.eq.u32 {p_sub0}, {sub}, 0;"));

    k.pdl_wait();
    let anchor_tok = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {anchor_tok}, [{anchor_tok_ptr}];"));
    k.emit(format!("@{p_t0} st.global.u32 [{out_draft_tokens}], {anchor_tok};"));
    let prev_tok = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {prev_tok}, {anchor_tok};"));

    let t = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t}, 0;"));
    let l_t = k.label("t");
    let l_te = k.label("te");
    let p_t = k.reg(PtxType::Pred);
    k.emit_label(&l_t);
    k.emit(format!("setp.ge.u32 {p_t}, {t}, {n_slots};"));
    k.bra_if(p_t, &l_te);

    let step = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {step}, 0;"));
    let l_step = k.label("cstep");
    let l_step_e = k.label("cstepe");
    let p_step = k.reg(PtxType::Pred);
    k.emit_label(&l_step);
    k.emit(format!("setp.ge.u32 {p_step}, {step}, {n_cand};"));
    k.bra_if(p_step, &l_step_e);

    let cand_c = k.reg(PtxType::U32);
    let p_c = k.reg(PtxType::Pred);
    k.emit(format!("add.u32 {cand_c}, {step}, {cand0};"));
    k.emit(format!("setp.lt.u32 {p_c}, {cand_c}, {n_cand};"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    let l_skip_dot = k.label("sdot");
    k.bra_if_not(p_c, &l_skip_dot);
    {
        let u_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {u_idx}, {t}, {n_cand}, {cand_c};"));
        let cp = k.addr_add_u32_elem(cand_ids, u_idx, 4);
        let succ_tok = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {succ_tok}, [{cp}];"));

        let pr_off = k.reg(PtxType::U64);
        let su_off = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {pr_off}, {prev_tok}, {rank};"));
        k.emit(format!("mul.wide.u32 {su_off}, {succ_tok}, {rank};"));
        k.emit(format!("shl.b64 {pr_off}, {pr_off}, 1;"));
        k.emit(format!("shl.b64 {su_off}, {su_off}, 1;"));
        let pr_base = k.reg(PtxType::U64);
        let su_base = k.reg(PtxType::U64);
        k.emit(format!("add.u64 {pr_base}, {pred_codebook}, {pr_off};"));
        k.emit(format!("add.u64 {su_base}, {succ_codebook}, {su_off};"));

        let h_off = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {h_off}, {t}, {rank};"));
        k.emit(format!("shl.b64 {h_off}, {h_off}, 1;"));
        let h_base = k.reg(PtxType::U64);
        k.emit(format!("add.u64 {h_base}, {proj_h}, {h_off};"));

        let l_sc_r = k.label("scr");
        let l_r_end = k.label("re");
        k.bra_if_not(p_r8, &l_sc_r);
        {
            let rv = k.reg(PtxType::U32);
            k.emit(format!("shl.b32 {rv}, {sub}, 3;"));
            let l_rv = k.label("rv");
            let p_rv = k.reg(PtxType::Pred);
            k.emit_label(&l_rv);
            k.emit(format!("setp.ge.u32 {p_rv}, {rv}, {rank};"));
            k.bra_if(p_rv, &l_r_end);

            let prp = k.addr_add_u32_elem(pr_base, rv, 2);
            let hp = k.addr_add_u32_elem(h_base, rv, 2);
            let sup = k.addr_add_u32_elem(su_base, rv, 2);
            let pr_v = k.ld_global_nc_v4_b32(prp);
            let h_v = k.ld_global_nc_v4_b32(hp);
            let su_v = k.ld_global_nc_v4_b32(sup);
            for i in 0..4 {
                let (p0, p1) = k.bf16x2_to_f32_pair(pr_v[i]);
                let (h0, h1) = k.bf16x2_to_f32_pair(h_v[i]);
                let (s0, s1) = k.bf16x2_to_f32_pair(su_v[i]);
                let ph0 = k.reg(PtxType::F32);
                let ph1 = k.reg(PtxType::F32);
                k.emit(format!("mul.f32 {ph0}, {p0}, {h0};"));
                k.emit(format!("mul.f32 {ph1}, {p1}, {h1};"));
                k.emit(format!("fma.rn.f32 {acc}, {ph0}, {s0}, {acc};"));
                k.emit(format!("fma.rn.f32 {acc}, {ph1}, {s1}, {acc};"));
            }
            k.emit(format!("add.u32 {rv}, {rv}, 128;"));
            k.bra(&l_rv);
        }
        k.emit_label(&l_sc_r);
        {
            let r = k.reg(PtxType::U32);
            k.emit(format!("shl.b32 {r}, {sub}, 1;"));
            let l_r = k.label("r");
            let p_r = k.reg(PtxType::Pred);
            k.emit_label(&l_r);
            k.emit(format!("setp.ge.u32 {p_r}, {r}, {rank};"));
            k.bra_if(p_r, &l_r_end);

            let prp = k.addr_add_u32_elem(pr_base, r, 2);
            let hp = k.addr_add_u32_elem(h_base, r, 2);
            let sup = k.addr_add_u32_elem(su_base, r, 2);
            let pr_r = k.reg(PtxType::B32);
            let h_r = k.reg(PtxType::B32);
            let su_r = k.reg(PtxType::B32);
            k.emit(format!("ld.global.nc.b32 {pr_r}, [{prp}];"));
            k.emit(format!("ld.global.nc.b32 {h_r}, [{hp}];"));
            k.emit(format!("ld.global.nc.b32 {su_r}, [{sup}];"));
            let (p0, p1) = k.bf16x2_to_f32_pair(pr_r);
            let (h0, h1) = k.bf16x2_to_f32_pair(h_r);
            let (s0, s1) = k.bf16x2_to_f32_pair(su_r);
            let ph0 = k.reg(PtxType::F32);
            let ph1 = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {ph0}, {p0}, {h0};"));
            k.emit(format!("mul.f32 {ph1}, {p1}, {h1};"));
            k.emit(format!("fma.rn.f32 {acc}, {ph0}, {s0}, {acc};"));
            k.emit(format!("fma.rn.f32 {acc}, {ph1}, {s1}, {acc};"));

            k.emit(format!("add.u32 {r}, {r}, 32;"));
            k.bra(&l_r);
        }
        k.emit_label(&l_r_end);
    }
    k.emit_label(&l_skip_dot);

    // Unconditional halfwarp reduction across all converged threads, then store on sub == 0.
    let dot = k.halfwarp_reduce_sum_f32(acc);
    let p_32 = k.reg(PtxType::Pred);
    let p_cs = k.reg(PtxType::Pred);
    let p_wr = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_32}, {cand_c}, 32;"));
    k.emit(format!("and.pred {p_cs}, {p_c}, {p_sub0};"));
    k.emit(format!("and.pred {p_wr}, {p_cs}, {p_32};"));
    let l_after_wr = k.label("awr");
    k.bra_if_not(p_wr, &l_after_wr);
    {
        let u_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {u_idx}, {t}, {n_cand}, {cand_c};"));
        let up = k.addr_add_u32_elem(unary_scores, u_idx, 4);
        let u_sc = k.reg(PtxType::F32);
        let tot = k.reg(PtxType::F32);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.f32 {u_sc}, [{up}];"));
        k.emit(format!("add.f32 {tot}, {u_sc}, {dot};"));
        k.emit(format!("mad.lo.u32 {sp}, {cand_c}, 4, {smem};"));
        k.emit(format!("st.shared.f32 [{sp}], {tot};"));
    }
    k.emit_label(&l_after_wr);

    k.emit(format!("add.u32 {step}, {step}, 16;"));
    k.bra(&l_step);
    k.emit_label(&l_step_e);
    k.bar_sync();

    let l_after_pick = k.label("apick");
    k.bra_if_not(p_t0, &l_after_pick);
    {
        let top1 = k.reg(PtxType::F32);
        let best_b = k.reg(PtxType::U32);
        k.emit(format!("mov.f32 {top1}, 0fff800000;"));
        k.emit(format!("mov.u32 {best_b}, 0;"));
        let bi = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {bi}, 0;"));
        let l_b = k.label("b");
        let l_be = k.label("be");
        let p_bi = k.reg(PtxType::Pred);
        k.emit_label(&l_b);
        k.emit(format!("setp.ge.u32 {p_bi}, {bi}, {n_cand};"));
        k.bra_if(p_bi, &l_be);
        let bps = k.reg(PtxType::U32);
        let sv = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {bps}, {bi}, 4, {smem};"));
        k.emit(format!("ld.shared.f32 {sv}, [{bps}];"));
        let p_gt = k.reg(PtxType::Pred);
        k.emit(format!("setp.gt.f32 {p_gt}, {sv}, {top1};"));
        k.emit(format!("selp.f32 {top1}, {sv}, {top1}, {p_gt};"));
        k.emit(format!("selp.u32 {best_b}, {bi}, {best_b}, {p_gt};"));
        k.emit(format!("add.u32 {bi}, {bi}, 1;"));
        k.bra(&l_b);
        k.emit_label(&l_be);

        let sum_e = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {sum_e}, 0f00000000;"));
        k.emit(format!("mov.u32 {bi}, 0;"));
        let l_s = k.label("sm");
        let l_se = k.label("sme");
        k.emit_label(&l_s);
        k.emit(format!("setp.ge.u32 {p_bi}, {bi}, {n_cand};"));
        k.bra_if(p_bi, &l_se);
        let bps = k.reg(PtxType::U32);
        let sv = k.reg(PtxType::F32);
        let df = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {bps}, {bi}, 4, {smem};"));
        k.emit(format!("ld.shared.f32 {sv}, [{bps}];"));
        k.emit(format!("sub.f32 {df}, {sv}, {top1};"));
        let ex = k.exp_f32(df);
        k.emit(format!("add.f32 {sum_e}, {sum_e}, {ex};"));
        k.emit(format!("add.u32 {bi}, {bi}, 1;"));
        k.bra(&l_s);
        k.emit_label(&l_se);

        let prob = k.reg(PtxType::F32);
        k.emit(format!("div.rn.f32 {prob}, 0f3f800000, {sum_e};"));
        let pp = k.addr_add_u32_elem(out_slot_probs, t, 4);
        k.emit(format!("st.global.f32 [{pp}], {prob};"));

        let c_idx = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {c_idx}, {t}, {n_cand}, {best_b};"));
        let cp = k.addr_add_u32_elem(cand_ids, c_idx, 4);
        let next_tok = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u32 {next_tok}, [{cp}];"));
        k.emit(format!("st.shared.u32 [{smem}+128], {next_tok};"));
        let t_p1 = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {t_p1}, {t}, 1;"));
        let op = k.addr_add_u32_elem(out_draft_tokens, t_p1, 4);
        k.emit(format!("st.global.u32 [{op}], {next_tok};"));
    }
    k.emit_label(&l_after_pick);
    k.bar_sync();

    k.emit(format!("ld.shared.u32 {prev_tok}, [{smem}+128];"));
    k.emit(format!("add.u32 {t}, {t}, 1;"));
    k.bra(&l_t);
    k.emit_label(&l_te);
    k.pdl_launch_dependents();
    k.ret();
}

/// Computes exact per-row L2 residual norm `||W_bf16[row] - W_nvfp4[row]||_2` once at startup.
/// Grid: `(ceil(vocab_size / 4), 1, 1)`, Block: `128`.
fn emit_lm_head_residual_l2_nvfp4(k: &mut PtxKernel) {
    let lm_w = k.param_u64("lm_w");
    let lm_packed = k.param_u64("lm_packed");
    let lm_scales = k.param_u64("lm_scales");
    let lm_scale2 = k.param_u64("lm_scale2");
    let out_r = k.param_u64("out_r");
    let vocab_size = k.param_u32("vocab_size");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid}, 4, {wid};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_row}, {row}, {vocab_size};"));
    k.bra_if(p_row, &l_done);

    let sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc2}, [{lm_scale2}];"));

    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half_cols}, {h_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {h_dim}, 4;"));

    let b_off = k.reg(PtxType::U64);
    let w_off = k.reg(PtxType::U64);
    let s_off = k.reg(PtxType::U64);
    let b_base = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    let s_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {b_off}, {row}, {h_dim};"));
    k.emit(format!("shl.b64 {b_off}, {b_off}, 1;"));
    k.emit(format!("mul.wide.u32 {w_off}, {row}, {half_cols};"));
    k.emit(format!("mul.wide.u32 {s_off}, {row}, {blk_cols};"));
    k.emit(format!("add.u64 {b_base}, {lm_w}, {b_off};"));
    k.emit(format!("add.u64 {w_base}, {lm_packed}, {w_off};"));
    k.emit(format!("add.u64 {s_base}, {lm_scales}, {s_off};"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    let d = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d}, {lane}, 4;"));
    let l_d = k.label("d");
    let l_de = k.label("de");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_d);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
    k.bra_if(p_d, &l_de);

    let kb = k.reg(PtxType::U32);
    let kblk = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {kb}, {d}, 1;"));
    k.emit(format!("shr.u32 {kblk}, {d}, 4;"));
    let wp = k.addr_add_u32_elem(w_base, kb, 1);
    let sp = k.addr_add_u32_elem(s_base, kblk, 1);
    let bp = k.addr_add_u32_elem(b_base, d, 2);

    let w0 = k.reg(PtxType::B32);
    let w1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{w0}, {w1}}}, [{wp}];"));
    let scu16 = k.reg(PtxType::U16);
    let scu32 = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u8 {scu16}, [{sp}];"));
    k.emit(format!("cvt.u32.u16 {scu32}, {scu16};"));
    let fs = k.e4m3_to_f32_exact(scu32);
    let tot_sc = k.reg(PtxType::F32);
    let neg_sc = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {tot_sc}, {fs}, {sc2};"));
    k.emit(format!("neg.f32 {neg_sc}, {tot_sc};"));

    let b_lo = k.ld_global_nc_v4_b32(bp);
    let b_hi = [
        k.reg(PtxType::B32),
        k.reg(PtxType::B32),
        k.reg(PtxType::B32),
        k.reg(PtxType::B32),
    ];
    k.emit(format!(
        "ld.global.nc.v4.b32 {{{}, {}, {}, {}}}, [{bp}+16];",
        b_hi[0], b_hi[1], b_hi[2], b_hi[3]
    ));

    let p0 = k.e2m1x8_to_f16x2x4(w0);
    let p1 = k.e2m1x8_to_f16x2x4(w1);
    for m in 0..8usize {
        let br = if m < 4 { b_lo[m] } else { b_hi[m - 4] };
        let qr = if m < 4 { p0[m] } else { p1[m - 4] };
        let (bf0, bf1) = k.bf16x2_to_f32_pair(br);
        let (qf0, qf1) = k.f16x2_to_f32_pair(qr);
        let d0 = k.reg(PtxType::F32);
        let d1 = k.reg(PtxType::F32);
        k.emit(format!("fma.rn.f32 {d0}, {qf0}, {neg_sc}, {bf0};"));
        k.emit(format!("fma.rn.f32 {d1}, {qf1}, {neg_sc}, {bf1};"));
        k.emit(format!("fma.rn.f32 {acc}, {d0}, {d0}, {acc};"));
        k.emit(format!("fma.rn.f32 {acc}, {d1}, {d1}, {acc};"));
    }

    k.emit(format!("add.u32 {d}, {d}, 512;"));
    k.bra(&l_d);
    k.emit_label(&l_de);

    let sum_sq = k.warp_reduce_sum_f32(acc);
    let res = k.reg(PtxType::F32);
    k.emit(format!("sqrt.approx.ftz.f32 {res}, {sum_sq};"));
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let op = k.addr_add_u32_elem(out_r, row, 4);
    k.emit(format!("@{p_l0} st.global.f32 [{op}], {res};"));

    k.emit_label(&l_done);
    k.ret();
}

/// Computes exact `h_norm[t]` and evaluates `hot_ids` once per chunk (`CHUNK_T = 8`) in BF16.
/// Grid: `(64, ceil(t_count / 8), 1)`, Block: `128`, Dynamic SMEM: `min(t_count, 8) * h_dim * 2`.
fn emit_lm_head_norm_and_hot_bf16(k: &mut PtxKernel) {
    const CHUNK_T: usize = 8;
    let h = k.param_u64("h");
    let lm_w = k.param_u64("lm_w");
    let hot_ids = k.param_u64("hot_ids");
    let h_norm = k.param_u64("h_norm");
    let best_packed = k.param_u64("best_packed");
    let t_count = k.param_u32("t_count");
    let n_hot = k.param_u32("n_hot");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(128);
    let h_smem = k.dyn_smem_u32();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let n_parts = k.nctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let t0 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", CHUNK_T as u32));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_count};"));
    k.bra_if(p_t0, &l_done);
    k.pdl_wait();

    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_count}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", CHUNK_T as u32));

    let d_st = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d_st}, {tid}, 3;"));
    let l_hs = k.label("hs");
    let l_hse = k.label("hse");
    let p_hs = k.reg(PtxType::Pred);
    k.emit_label(&l_hs);
    k.emit(format!("setp.ge.u32 {p_hs}, {d_st}, {h_dim};"));
    k.bra_if(p_hs, &l_hse);
    let l_hstd = k.label("hstd");
    for t in 0..CHUNK_T {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_hstd);
        let gt = k.reg(PtxType::U32);
        let hi = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t};"));
        k.emit(format!("mad.lo.u32 {hi}, {gt}, {h_dim}, {d_st};"));
        let hp = k.addr_add_u32_elem(h, hi, 2);
        let loaded = k.ld_global_nc_v4_b32(hp);
        let si = k.reg(PtxType::U32);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {si}, {t}, {h_dim}, {d_st};"));
        k.emit(format!("mad.lo.u32 {sp}, {si}, 2, {h_smem};"));
        k.emit(format!(
            "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
            loaded[0], loaded[1], loaded[2], loaded[3]
        ));
    }
    k.emit_label(&l_hstd);
    k.emit(format!("add.u32 {d_st}, {d_st}, 1024;"));
    k.bra(&l_hs);
    k.emit_label(&l_hse);
    k.bar_sync();

    let p_c0 = k.reg(PtxType::Pred);
    let l_after_norm = k.label("afn");
    k.emit(format!("setp.eq.u32 {p_c0}, {cid}, 0;"));
    k.bra_if_not(p_c0, &l_after_norm);
    for tw in [0u32, 4u32] {
        let t_w = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {t_w}, {wid}, {tw};"));
        let p_tw = k.reg(PtxType::Pred);
        let l_nw_skip = k.label("nws");
        k.emit(format!("setp.lt.u32 {p_tw}, {t_w}, {t_cnt};"));
        k.bra_if_not(p_tw, &l_nw_skip);

        let n_acc = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {n_acc}, 0f00000000;"));
        let dn = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {dn}, {lane}, 2;"));
        let l_nd = k.label("nd");
        let l_nde = k.label("nde");
        let p_nd = k.reg(PtxType::Pred);
        k.emit_label(&l_nd);
        k.emit(format!("setp.ge.u32 {p_nd}, {dn}, {h_dim};"));
        k.bra_if(p_nd, &l_nde);
        let si = k.reg(PtxType::U32);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {si}, {t_w}, {h_dim}, {dn};"));
        k.emit(format!("mad.lo.u32 {sp}, {si}, 2, {h_smem};"));
        let hv0 = k.reg(PtxType::B32);
        let hv1 = k.reg(PtxType::B32);
        k.emit(format!("ld.shared.v2.b32 {{{hv0}, {hv1}}}, [{sp}];"));
        let (f0, f1) = k.bf16x2_to_f32_pair(hv0);
        let (f2, f3) = k.bf16x2_to_f32_pair(hv1);
        k.emit(format!("fma.rn.f32 {n_acc}, {f0}, {f0}, {n_acc};"));
        k.emit(format!("fma.rn.f32 {n_acc}, {f1}, {f1}, {n_acc};"));
        k.emit(format!("fma.rn.f32 {n_acc}, {f2}, {f2}, {n_acc};"));
        k.emit(format!("fma.rn.f32 {n_acc}, {f3}, {f3}, {n_acc};"));
        k.emit(format!("add.u32 {dn}, {dn}, 128;"));
        k.bra(&l_nd);
        k.emit_label(&l_nde);

        let n_sq = k.warp_reduce_sum_f32(n_acc);
        let hn_val = k.reg(PtxType::F32);
        k.emit(format!("sqrt.approx.ftz.f32 {hn_val}, {n_sq};"));
        let p_l0 = k.reg(PtxType::Pred);
        k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t_w};"));
        let np = k.addr_add_u32_elem(h_norm, gt, 4);
        k.emit(format!("@{p_l0} st.global.f32 [{np}], {hn_val};"));
        k.emit_label(&l_nw_skip);
    }
    k.emit_label(&l_after_norm);

    let row_step = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_step}, {n_parts}, 2;"));
    let hi_pos = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {hi_pos}, {cid}, 4, {wid};"));
    let l_hi = k.label("hi");
    let l_hi_end = k.label("hie");
    let p_hi = k.reg(PtxType::Pred);
    k.emit_label(&l_hi);
    k.emit(format!("setp.ge.u32 {p_hi}, {hi_pos}, {n_hot};"));
    k.bra_if(p_hi, &l_hi_end);

    let hp_id = k.addr_add_u32_elem(hot_ids, hi_pos, 4);
    let tok_id = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {tok_id}, [{hp_id}];"));
    let w_off = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off}, {tok_id}, {h_dim};"));
    k.emit(format!("shl.b64 {w_off}, {w_off}, 1;"));
    k.emit(format!("add.u64 {w_base}, {lm_w}, {w_off};"));

    let mut acc = [PtxReg { id: 0, ty: PtxType::F32 }; CHUNK_T];
    for t in 0..CHUNK_T {
        acc[t] = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {}, 0f00000000;", acc[t]));
    }

    let d = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d}, {lane}, 2;"));
    let l_d = k.label("d");
    let l_de = k.label("de");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_d);
    k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
    k.bra_if(p_d, &l_de);

    let wp = k.addr_add_u32_elem(w_base, d, 2);
    let w0 = k.reg(PtxType::B32);
    let w1 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.v2.b32 {{{w0}, {w1}}}, [{wp}];"));
    let (wf0, wf1) = k.bf16x2_to_f32_pair(w0);
    let (wf2, wf3) = k.bf16x2_to_f32_pair(w1);

    let l_td = k.label("td");
    for t in 0..CHUNK_T {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_td);
        let si = k.reg(PtxType::U32);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {si}, {t}, {h_dim}, {d};"));
        k.emit(format!("mad.lo.u32 {sp}, {si}, 2, {h_smem};"));
        let h0 = k.reg(PtxType::B32);
        let h1 = k.reg(PtxType::B32);
        k.emit(format!("ld.shared.v2.b32 {{{h0}, {h1}}}, [{sp}];"));
        let (hf0, hf1) = k.bf16x2_to_f32_pair(h0);
        let (hf2, hf3) = k.bf16x2_to_f32_pair(h1);
        k.emit(format!("fma.rn.f32 {}, {hf0}, {wf0}, {};", acc[t], acc[t]));
        k.emit(format!("fma.rn.f32 {}, {hf1}, {wf1}, {};", acc[t], acc[t]));
        k.emit(format!("fma.rn.f32 {}, {hf2}, {wf2}, {};", acc[t], acc[t]));
        k.emit(format!("fma.rn.f32 {}, {hf3}, {wf3}, {};", acc[t], acc[t]));
    }
    k.emit_label(&l_td);

    k.emit(format!("add.u32 {d}, {d}, 128;"));
    k.bra(&l_d);
    k.emit_label(&l_de);

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let l_ht_done = k.label("htd");
    for t in 0..CHUNK_T {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_ht_done);
        let sum = k.warp_reduce_sum_f32(acc[t]);
        let pk = k.pack_score_id_u64(sum, tok_id);
        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t};"));
        let bp = k.addr_add_u32_elem(best_packed, gt, 8);
        let sink = k.reg(PtxType::U64);
        k.emit(format!("@{p_l0} atom.global.max.u64 {sink}, [{bp}], {pk};"));
    }
    k.emit_label(&l_ht_done);

    k.emit(format!("add.u32 {hi_pos}, {hi_pos}, {row_step};"));
    k.bra(&l_hi);
    k.emit_label(&l_hi_end);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Batched Tensor Core NVFP4 Cauchy-Schwarz vocabulary screener across `CHUNK_T = 8` tokens.
/// Streams `lm_packed`, `lm_scales`, and `residual_l2` once using `mma.m16n8k16.f16` (K=16 block-aligned).
/// Grid: `(216, ceil(t_count / 8), 1)`, Block: `256`, Dynamic SMEM: `8 * (h_dim + 8) * 2`.
fn emit_lm_head_screen_nvfp4_exact(k: &mut PtxKernel) {
    const CHUNK_T: usize = 8;
    let h = k.param_u64("h");
    let h_norm = k.param_u64("h_norm");
    let lm_packed = k.param_u64("lm_packed");
    let lm_scales = k.param_u64("lm_scales");
    let lm_scale2 = k.param_u64("lm_scale2");
    let residual_l2 = k.param_u64("residual_l2");
    let best_packed = k.param_u64("best_packed");
    let surv_ids = k.param_u64("surv_ids");
    let surv_counts = k.param_u64("surv_counts");
    let t_count = k.param_u32("t_count");
    let vocab_size = k.param_u32("vocab_size");
    let h_dim = k.param_u32("h_dim");
    let max_surv = k.param_u32("max_surv");

    k.set_maxntid(256);
    let h_smem = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let n_parts = k.nctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let t0 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", CHUNK_T as u32));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_count};"));
    k.bra_if(p_t0, &l_done);
    k.pdl_wait();

    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_count}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", CHUNK_T as u32));

    let h_stride = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {h_stride}, {h_dim}, 8;"));

    // Stage zero-padded h[t0..t0+8, 0..h_dim] as f16x2 into h_smem (`8 * (h_dim + 8) * 2` B).
    let d_st = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {d_st}, {tid}, 3;"));
    let l_hs = k.label("hs");
    let l_hse = k.label("hse");
    let p_hs = k.reg(PtxType::Pred);
    k.emit_label(&l_hs);
    k.emit(format!("setp.ge.u32 {p_hs}, {d_st}, {h_dim};"));
    k.bra_if(p_hs, &l_hse);
    let l_hse_t = k.label("hset");
    for t in 0..CHUNK_T {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_hse_t);
        let gt = k.reg(PtxType::U32);
        let hi = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t};"));
        k.emit(format!("mad.lo.u32 {hi}, {gt}, {h_dim}, {d_st};"));
        let hp = k.addr_add_u32_elem(h, hi, 2);
        let hv = k.ld_global_nc_v4_b32(hp);
        let mut h2 = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        for i in 0..4 {
            let (a, b) = k.bf16x2_to_f32_pair(hv[i]);
            h2[i] = k.f32_pair_to_f16x2(a, b);
        }
        let si = k.reg(PtxType::U32);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {si}, {t}, {h_stride}, {d_st};"));
        k.emit(format!("mad.lo.u32 {sp}, {si}, 2, {h_smem};"));
        k.emit(format!(
            "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
            h2[0], h2[1], h2[2], h2[3]
        ));
    }
    k.emit_label(&l_hse_t);
    k.emit(format!("add.u32 {d_st}, {d_st}, 2048;"));
    k.bra(&l_hs);
    k.emit_label(&l_hse);
    k.bar_sync();

    let sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc2}, [{lm_scale2}];"));
    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half_cols}, {h_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {h_dim}, 4;"));

    let gid = k.reg(PtxType::U32);
    let tig = k.reg(PtxType::U32);
    let quad_base = k.reg(PtxType::U32);
    let tig2 = k.reg(PtxType::U32);
    let tig5 = k.reg(PtxType::U32);
    let tig8 = k.reg(PtxType::U32);
    let gid_h = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {gid}, {lane}, 2;"));
    k.emit(format!("and.b32 {tig}, {lane}, 3;"));
    k.emit(format!("and.b32 {quad_base}, {lane}, 28;"));
    k.emit(format!("shl.b32 {tig2}, {tig}, 1;"));
    k.emit(format!("shl.b32 {tig5}, {tig}, 5;"));
    k.emit(format!("shl.b32 {tig8}, {tig}, 3;"));
    k.emit(format!("mul.lo.u32 {gid_h}, {gid}, {h_stride};"));

    let col0 = tig2;
    let col1 = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {col1}, {col0}, 1;"));
    let p_gid_t = k.reg(PtxType::Pred);
    let p_col0 = k.reg(PtxType::Pred);
    let p_col1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_gid_t}, {gid}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col0}, {col0}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col1}, {col1}, {t_cnt};"));

    let hex_margin = format!("0f{:08x}", 1.002f32.to_bits());
    let hex_eps = format!("0f{:08x}", 0.02f32.to_bits());
    let mut hn_safe = [PtxReg { id: 0, ty: PtxType::F32 }; 2];
    let mut tau = [PtxReg { id: 0, ty: PtxType::F32 }; 2];
    let mut gt_col = [PtxReg { id: 0, ty: PtxType::U32 }; 2];
    for (p, (col_r, p_c)) in [(col0, p_col0), (col1, p_col1)].into_iter().enumerate() {
        hn_safe[p] = k.reg(PtxType::F32);
        tau[p] = k.reg(PtxType::F32);
        gt_col[p] = k.reg(PtxType::U32);
        k.emit(format!("mov.f32 {}, 0f00000000;", hn_safe[p]));
        k.emit(format!("mov.f32 {}, 0fff800000;", tau[p]));
        k.emit(format!("add.u32 {}, {t0}, {col_r};", gt_col[p]));
        let l_mc = k.label("mc");
        k.bra_if_not(p_c, &l_mc);
        let hnp = k.addr_add_u32_elem(h_norm, gt_col[p], 4);
        let hnv = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {hnv}, [{hnp}];"));
        k.emit(format!("mul.f32 {}, {hnv}, {hex_margin};", hn_safe[p]));
        let bp = k.addr_add_u32_elem(best_packed, gt_col[p], 8);
        let packed = k.reg(PtxType::U64);
        k.emit(format!("ld.global.nc.u64 {packed}, [{bp}];"));
        let pk_hi = k.reg(PtxType::U64);
        let key32 = k.reg(PtxType::U32);
        let sgn = k.reg(PtxType::U32);
        let p_pos = k.reg(PtxType::Pred);
        let dec_pos = k.reg(PtxType::U32);
        let dec_neg = k.reg(PtxType::U32);
        let fb = k.reg(PtxType::U32);
        k.emit(format!("shr.u64 {pk_hi}, {packed}, 32;"));
        k.emit(format!("cvt.u32.u64 {key32}, {pk_hi};"));
        k.emit(format!("and.b32 {sgn}, {key32}, 0x80000000;"));
        k.emit(format!("setp.ne.u32 {p_pos}, {sgn}, 0;"));
        k.emit(format!("and.b32 {dec_pos}, {key32}, 0x7fffffff;"));
        k.emit(format!("not.b32 {dec_neg}, {key32};"));
        k.emit(format!("selp.u32 {fb}, {dec_pos}, {dec_neg}, {p_pos};"));
        k.emit(format!("mov.b32 {}, {fb};", tau[p]));
        k.emit_label(&l_mc);
    }

    let mut zeros = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for z in &mut zeros {
        *z = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {z}, 0f00000000;"));
    }

    let row_step = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_step}, {n_parts}, 7;"));
    let h_rem31 = k.reg(PtxType::U32);
    let p_h32 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {h_rem31}, {h_dim}, 31;"));
    k.emit(format!("setp.eq.u32 {p_h32}, {h_rem31}, 0;"));
    let row_base = k.reg(PtxType::U32);
    let cta_warp = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {cta_warp}, {cid}, 8, {wid};"));
    k.emit(format!("shl.b32 {row_base}, {cta_warp}, 4;"));

    let l_row = k.label("row");
    let l_row_end = k.label("row_end");
    let p_row = k.reg(PtxType::Pred);
    k.emit_label(&l_row);
    k.emit(format!("setp.ge.u32 {p_row}, {row_base}, {vocab_size};"));
    k.bra_if(p_row, &l_row_end);

    let row_lo = k.reg(PtxType::U32);
    let row_hi = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {row_lo}, {row_base}, {gid};"));
    k.emit(format!("add.u32 {row_hi}, {row_lo}, 8;"));
    let p_lo = k.reg(PtxType::Pred);
    let p_hi = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_lo}, {row_lo}, {vocab_size};"));
    k.emit(format!("setp.lt.u32 {p_hi}, {row_hi}, {vocab_size};"));

    let r_lo = k.reg(PtxType::F32);
    let r_hi = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {r_lo}, 0f00000000;"));
    k.emit(format!("mov.f32 {r_hi}, 0f00000000;"));
    let rp_lo = k.addr_add_u32_elem(residual_l2, row_lo, 4);
    let rp_hi = k.addr_add_u32_elem(residual_l2, row_hi, 4);
    k.emit(format!("@{p_lo} ld.global.nc.f32 {r_lo}, [{rp_lo}];"));
    k.emit(format!("@{p_hi} ld.global.nc.f32 {r_hi}, [{rp_hi}];"));

    let w_off_lo = k.reg(PtxType::U64);
    let w_off_hi = k.reg(PtxType::U64);
    let s_off_lo = k.reg(PtxType::U64);
    let s_off_hi = k.reg(PtxType::U64);
    let w_base_lo = k.reg(PtxType::U64);
    let w_base_hi = k.reg(PtxType::U64);
    let s_base_lo = k.reg(PtxType::U64);
    let s_base_hi = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off_lo}, {row_lo}, {half_cols};"));
    k.emit(format!("mul.wide.u32 {w_off_hi}, {row_hi}, {half_cols};"));
    k.emit(format!("mul.wide.u32 {s_off_lo}, {row_lo}, {blk_cols};"));
    k.emit(format!("mul.wide.u32 {s_off_hi}, {row_hi}, {blk_cols};"));
    k.emit(format!("add.u64 {w_base_lo}, {lm_packed}, {w_off_lo};"));
    k.emit(format!("add.u64 {w_base_hi}, {lm_packed}, {w_off_hi};"));
    k.emit(format!("add.u64 {s_base_lo}, {lm_scales}, {s_off_lo};"));
    k.emit(format!("add.u64 {s_base_hi}, {lm_scales}, {s_off_hi};"));

    let mut c = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for acc in &mut c {
        *acc = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {acc}, 0f00000000;"));
    }

    let k_idx = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k_idx}, 0;"));
    let l_d = k.label("d");
    let l_de = k.label("de");
    let p_d = k.reg(PtxType::Pred);
    k.emit_label(&l_d);
    k.emit(format!("setp.ge.u32 {p_d}, {k_idx}, {h_dim};"));
    k.bra_if(p_d, &l_de);

    emit_nvfp4_128k_vocab_step(
        k, pol, h_dim, half_cols, p_h32, k_idx, tig5, tig2, tig8, quad_base, gid_h, p_gid_t,
        h_smem, p_lo, p_hi, w_base_lo, s_base_lo, w_base_hi, s_base_hi, zeros, &mut c, "lm_scr",
    );

    k.emit(format!("add.u32 {k_idx}, {k_idx}, 128;"));
    k.bra(&l_d);
    k.emit_label(&l_de);

    for (cell_row, p_row_v, r_val, col_base) in [
        (row_lo, p_lo, r_lo, 0usize),
        (row_hi, p_hi, r_hi, 2usize),
    ] {
        for (p, p_col_v) in [(0usize, p_col0), (1usize, p_col1)] {
            let sum = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {sum}, {}, {sc2};", c[col_base + p]));
            let slack = k.reg(PtxType::F32);
            let ub = k.reg(PtxType::F32);
            k.emit(format!("fma.rn.f32 {slack}, {r_val}, {}, {hex_eps};", hn_safe[p]));
            k.emit(format!("add.f32 {ub}, {sum}, {slack};"));
            let p_val = k.reg(PtxType::Pred);
            let p_geq = k.reg(PtxType::Pred);
            let p_keep = k.reg(PtxType::Pred);
            k.emit(format!("and.pred {p_val}, {p_row_v}, {p_col_v};"));
            k.emit(format!("setp.ge.f32 {p_geq}, {ub}, {};", tau[p]));
            k.emit(format!("and.pred {p_keep}, {p_val}, {p_geq};"));
            let l_nxt = k.label("chn");
            k.bra_if_not(p_keep, &l_nxt);

            let scp = k.addr_add_u32_elem(surv_counts, gt_col[p], 4);
            let cur_cnt = k.reg(PtxType::U32);
            k.emit(format!("ld.global.cg.u32 {cur_cnt}, [{scp}];"));
            let p_room = k.reg(PtxType::Pred);
            k.emit(format!("setp.le.u32 {p_room}, {cur_cnt}, {max_surv};"));
            k.bra_if_not(p_room, &l_nxt);

            let slot = k.reg(PtxType::U32);
            k.emit(format!("atom.global.add.u32 {slot}, [{scp}], 1;"));
            let p_wr = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_wr}, {slot}, {max_surv};"));
            let dst_idx = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {dst_idx}, {}, {max_surv}, {slot};", gt_col[p]));
            let dp = k.addr_add_u32_elem(surv_ids, dst_idx, 4);
            k.emit(format!("@{p_wr} st.global.u32 [{dp}], {cell_row};"));
            k.emit_label(&l_nxt);
        }
    }

    k.emit(format!("add.u32 {row_base}, {row_base}, {row_step};"));
    k.bra(&l_row);
    k.emit_label(&l_row_end);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Zero-shuffle streaming T=1 NVFP4 Cauchy-Schwarz vocabulary screener.
/// Stages `h[0]` once into dynamic SMEM (`80 B` per 32-element block, bank-conflict-free) and
/// streams `lm_packed` / `lm_scales` / `residual_l2` with 1 warp per vocab row.
/// Grid: `(n_parts, 1, 1)`, Block: `256` (8 warps), Dynamic SMEM: `ceil(h_dim / 32) * 80` B.
fn emit_lm_head_screen_nvfp4_exact_t1(k: &mut PtxKernel) {
    const BLK_STRIDE_B: u32 = 80;

    let h = k.param_u64("h");
    let h_norm = k.param_u64("h_norm");
    let lm_packed = k.param_u64("lm_packed");
    let lm_scales = k.param_u64("lm_scales");
    let lm_scale2 = k.param_u64("lm_scale2");
    let residual_l2 = k.param_u64("residual_l2");
    let best_packed = k.param_u64("best_packed");
    let surv_ids = k.param_u64("surv_ids");
    let surv_counts = k.param_u64("surv_counts");
    let t_count = k.param_u32("t_count");
    let vocab_size = k.param_u32("vocab_size");
    let h_dim = k.param_u32("h_dim");
    let max_surv = k.param_u32("max_surv");

    k.set_maxntid(256);
    let h_smem = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let n_parts = k.nctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("scr_t1_done");
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_t0}, {t_count}, 0;"));
    k.bra_if(p_t0, &l_done);
    k.pdl_wait();

    // Stage BF16 h[0, 0..h_dim] once into SMEM at 80 B per 32-element block.
    let k_st = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {k_st}, {tid}, 3;"));
    let l_st = k.label("scr_t1_st");
    let l_ste = k.label("scr_t1_ste");
    let p_st = k.reg(PtxType::Pred);
    k.emit_label(&l_st);
    k.emit(format!("setp.ge.u32 {p_st}, {k_st}, {h_dim};"));
    k.bra_if(p_st, &l_ste);
    {
        let b_st = k.reg(PtxType::U32);
        let inb = k.reg(PtxType::U32);
        let sp_row = k.reg(PtxType::U32);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {b_st}, {k_st}, 5;"));
        k.emit(format!("and.b32 {inb}, {k_st}, 31;"));
        k.emit(format!("mad.lo.u32 {sp_row}, {b_st}, {BLK_STRIDE_B}, {h_smem};"));
        k.emit(format!("mad.lo.u32 {sp}, {inb}, 2, {sp_row};"));

        let k_end = k.reg(PtxType::U32);
        let p_f8 = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {k_end}, {k_st}, 8;"));
        k.emit(format!("setp.le.u32 {p_f8}, {k_end}, {h_dim};"));
        let l_st_tail = k.label("scr_t1_st_tl");
        let l_st_nxt = k.label("scr_t1_st_nx");
        k.bra_if_not(p_f8, &l_st_tail);
        {
            let hp = k.addr_add_u32_elem(h, k_st, 2);
            let hv = k.ld_global_nc_v4_b32(hp);
            k.emit(format!(
                "st.shared.v4.b32 [{sp}], {{{}, {}, {}, {}}};",
                hv[0], hv[1], hv[2], hv[3]
            ));
            k.bra(&l_st_nxt);
        }
        k.emit_label(&l_st_tail);
        for j in 0..8u32 {
            let kj = k.reg(PtxType::U32);
            let p_j = k.reg(PtxType::Pred);
            k.emit(format!("add.u32 {kj}, {k_st}, {j};"));
            k.emit(format!("setp.lt.u32 {p_j}, {kj}, {h_dim};"));
            let l_skj = k.label(&format!("scr_t1_st_j_{j}"));
            k.bra_if_not(p_j, &l_skj);
            let hpj = k.addr_add_u32_elem(h, kj, 2);
            let raw = k.reg(PtxType::U16);
            k.emit(format!("ld.global.nc.u16 {raw}, [{hpj}];"));
            k.emit(format!("st.shared.u16 [{sp}+{}], {raw};", j * 2));
            k.emit_label(&l_skj);
        }
        k.emit_label(&l_st_nxt);
        k.emit(format!("add.u32 {k_st}, {k_st}, 2048;"));
        k.bra(&l_st);
    }
    k.emit_label(&l_ste);
    k.bar_sync();

    let sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc2}, [{lm_scale2}];"));
    let hex_margin = format!("0f{:08x}", 1.002f32.to_bits());
    let hex_eps = format!("0f{:08x}", 0.02f32.to_bits());
    let hnv = k.reg(PtxType::F32);
    let hn_safe = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {hnv}, [{h_norm}];"));
    k.emit(format!("mul.f32 {hn_safe}, {hnv}, {hex_margin};"));

    let packed = k.reg(PtxType::U64);
    let pk_hi = k.reg(PtxType::U64);
    let key32 = k.reg(PtxType::U32);
    let sgn = k.reg(PtxType::U32);
    let p_pos = k.reg(PtxType::Pred);
    let dec_pos = k.reg(PtxType::U32);
    let dec_neg = k.reg(PtxType::U32);
    let fb = k.reg(PtxType::U32);
    let tau = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.u64 {packed}, [{best_packed}];"));
    k.emit(format!("shr.u64 {pk_hi}, {packed}, 32;"));
    k.emit(format!("cvt.u32.u64 {key32}, {pk_hi};"));
    k.emit(format!("and.b32 {sgn}, {key32}, 0x80000000;"));
    k.emit(format!("setp.ne.u32 {p_pos}, {sgn}, 0;"));
    k.emit(format!("and.b32 {dec_pos}, {key32}, 0x7fffffff;"));
    k.emit(format!("not.b32 {dec_neg}, {key32};"));
    k.emit(format!("selp.u32 {fb}, {dec_pos}, {dec_neg}, {p_pos};"));
    k.emit(format!("mov.b32 {tau}, {fb};"));

    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    let h_rem31 = k.reg(PtxType::U32);
    let p_h32 = k.reg(PtxType::Pred);
    k.emit(format!("shr.u32 {half_cols}, {h_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {h_dim}, 4;"));
    k.emit(format!("and.b32 {h_rem31}, {h_dim}, 31;"));
    k.emit(format!("setp.eq.u32 {p_h32}, {h_rem31}, 0;"));

    let gk0 = k.reg(PtxType::U32);
    let x_sp0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {gk0}, {lane}, 5;"));
    k.emit(format!("mad.lo.u32 {x_sp0}, {lane}, {BLK_STRIDE_B}, {h_smem};"));

    let row_step = k.reg(PtxType::U32);
    let row = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_step}, {n_parts}, 3;"));
    k.emit(format!("mad.lo.u32 {row}, {cid}, 8, {wid};"));
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));

    let l_row = k.label("scr_t1_row");
    let l_row_end = k.label("scr_t1_row_end");
    let p_row = k.reg(PtxType::Pred);
    k.emit_label(&l_row);
    k.emit(format!("setp.ge.u32 {p_row}, {row}, {vocab_size};"));
    k.bra_if(p_row, &l_row_end);

    let wo = k.reg(PtxType::U64);
    let so = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    let s_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {wo}, {row}, {half_cols};"));
    k.emit(format!("add.u64 {w_base}, {lm_packed}, {wo};"));
    k.emit(format!("mul.wide.u32 {so}, {row}, {blk_cols};"));
    k.emit(format!("add.u64 {s_base}, {lm_scales}, {so};"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    let accum_blk16 =
        |k: &mut PtxKernel, w0: PtxReg, w1: PtxReg, fs: PtxReg, x_sp: PtxReg, smem_off: u32| {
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

    let gk = k.reg(PtxType::U32);
    let x_sp = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {gk}, {gk0};"));
    k.emit(format!("mov.u32 {x_sp}, {x_sp0};"));
    let l_k = k.label("scr_t1_k");
    let l_ke = k.label("scr_t1_ke");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_k);
    k.emit(format!("setp.ge.u32 {p_k}, {gk}, {h_dim};"));
    k.bra_if(p_k, &l_ke);

    let gk_end = k.reg(PtxType::U32);
    let p_in32 = k.reg(PtxType::Pred);
    let p_fast = k.reg(PtxType::Pred);
    k.emit(format!("add.u32 {gk_end}, {gk}, 32;"));
    k.emit(format!("setp.le.u32 {p_in32}, {gk_end}, {h_dim};"));
    k.emit(format!("and.pred {p_fast}, {p_h32}, {p_in32};"));

    let l_slow = k.label("scr_t1_slow");
    let l_knxt = k.label("scr_t1_knxt");
    k.bra_if_not(p_fast, &l_slow);
    {
        let kb = k.reg(PtxType::U32);
        let kblk = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {kb}, {gk}, 1;"));
        k.emit(format!("shr.u32 {kblk}, {gk}, 4;"));
        let wp = k.addr_add_u32_elem(w_base, kb, 1);
        let sp = k.addr_add_u32_elem(s_base, kblk, 1);
        let dw = k.ld_global_nc_v4_stream(wp, pol);
        let ds16 = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {ds16}, [{sp}];"));
        let (fs0, fs1) = k.e4m3x2_u16_to_f32_pair(ds16);
        accum_blk16(k, dw[0], dw[1], fs0, x_sp, 0);
        accum_blk16(k, dw[2], dw[3], fs1, x_sp, 32);
        k.bra(&l_knxt);
    }
    k.emit_label(&l_slow);
    for b_i in 0..2u32 {
        let gk_b = k.reg(PtxType::U32);
        let gk_b_end = k.reg(PtxType::U32);
        let p_b = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {gk_b}, {gk}, {};", b_i * 16));
        k.emit(format!("add.u32 {gk_b_end}, {gk_b}, 16;"));
        k.emit(format!("setp.le.u32 {p_b}, {gk_b_end}, {h_dim};"));
        let l_bsk = k.label(&format!("scr_t1_bsk_{b_i}"));
        k.bra_if_not(p_b, &l_bsk);
        let kb_b = k.reg(PtxType::U32);
        let kblk_b = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {kb_b}, {gk_b}, 1;"));
        k.emit(format!("shr.u32 {kblk_b}, {gk_b}, 4;"));
        let wp_b = k.addr_add_u32_elem(w_base, kb_b, 1);
        let sp_b = k.addr_add_u32_elem(s_base, kblk_b, 1);
        let dw_b = k.ld_global_nc_v2_stream(wp_b, pol);
        let sc16 = k.reg(PtxType::U16);
        let sc32 = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u8 {sc16}, [{sp_b}];"));
        k.emit(format!("cvt.u32.u16 {sc32}, {sc16};"));
        let fs_b = k.e4m3_to_f32_exact(sc32);
        accum_blk16(k, dw_b[0], dw_b[1], fs_b, x_sp, b_i * 32);
        k.emit_label(&l_bsk);
    }
    k.emit_label(&l_knxt);
    k.emit(format!("add.u32 {gk}, {gk}, 1024;"));
    k.emit(format!("add.u32 {x_sp}, {x_sp}, 2560;"));
    k.bra(&l_k);
    k.emit_label(&l_ke);

    let dot = k.warp_reduce_sum_f32(acc);
    let l_after_l0 = k.label("scr_t1_al0");
    k.bra_if_not(p_l0, &l_after_l0);
    {
        let rp = k.addr_add_u32_elem(residual_l2, row, 4);
        let r_val = k.reg(PtxType::F32);
        let sum = k.reg(PtxType::F32);
        let slack = k.reg(PtxType::F32);
        let ub = k.reg(PtxType::F32);
        let p_keep = k.reg(PtxType::Pred);
        k.emit(format!("ld.global.nc.f32 {r_val}, [{rp}];"));
        k.emit(format!("mul.f32 {sum}, {dot}, {sc2};"));
        k.emit(format!("fma.rn.f32 {slack}, {r_val}, {hn_safe}, {hex_eps};"));
        k.emit(format!("add.f32 {ub}, {sum}, {slack};"));
        k.emit(format!("setp.ge.f32 {p_keep}, {ub}, {tau};"));
        k.bra_if_not(p_keep, &l_after_l0);

        let cur_cnt = k.reg(PtxType::U32);
        let p_room = k.reg(PtxType::Pred);
        k.emit(format!("ld.global.cg.u32 {cur_cnt}, [{surv_counts}];"));
        k.emit(format!("setp.le.u32 {p_room}, {cur_cnt}, {max_surv};"));
        k.bra_if_not(p_room, &l_after_l0);

        let slot = k.reg(PtxType::U32);
        k.emit(format!("atom.global.add.u32 {slot}, [{surv_counts}], 1;"));
        let p_wr = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_wr}, {slot}, {max_surv};"));
        let dp = k.addr_add_u32_elem(surv_ids, slot, 4);
        k.emit(format!("@{p_wr} st.global.u32 [{dp}], {row};"));
    }
    k.emit_label(&l_after_l0);

    k.emit(format!("add.u32 {row}, {row}, {row_step};"));
    k.bra(&l_row);
    k.emit_label(&l_row_end);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Evaluates surviving screened rows in exact BF16, falling back to full-vocab exact BF16 if `surv_counts[t] > max_surv`.
/// Grid: `(256, t_count, 1)`, Block: `128`.
fn emit_lm_head_verify_surviving_bf16(k: &mut PtxKernel) {
    let h = k.param_u64("h");
    let lm_w = k.param_u64("lm_w");
    let surv_ids = k.param_u64("surv_ids");
    let surv_counts = k.param_u64("surv_counts");
    let best_packed = k.param_u64("best_packed");
    let t_count = k.param_u32("t_count");
    let vocab_size = k.param_u32("vocab_size");
    let h_dim = k.param_u32("h_dim");
    let max_surv = k.param_u32("max_surv");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let n_ctas = k.nctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

    let scp = k.addr_add_u32_elem(surv_counts, t_idx, 4);
    let cnt = k.reg(PtxType::U32);
    k.emit(format!("ld.global.cg.u32 {cnt}, [{scp}];"));

    let step = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {step}, {n_ctas}, 2;"));

    let l_full = k.label("full");
    let p_ovr = k.reg(PtxType::Pred);
    k.emit(format!("setp.gt.u32 {p_ovr}, {cnt}, {max_surv};"));
    k.bra_if(p_ovr, &l_full);

    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {idx}, {cid}, 4, {wid};"));
    let l_sv = k.label("sv");
    let p_sv = k.reg(PtxType::Pred);
    k.emit_label(&l_sv);
    k.emit(format!("setp.ge.u32 {p_sv}, {idx}, {cnt};"));
    k.bra_if(p_sv, &l_done);

    let s_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {s_off}, {t_idx}, {max_surv}, {idx};"));
    let sp = k.addr_add_u32_elem(surv_ids, s_off, 4);
    let tok_id = k.reg(PtxType::U32);
    k.emit(format!("ld.global.nc.u32 {tok_id}, [{sp}];"));
    emit_vocab_row_dot_bf16(k, h, lm_w, best_packed, t_idx, tok_id, h_dim, lane);
    k.emit(format!("add.u32 {idx}, {idx}, {step};"));
    k.bra(&l_sv);

    k.emit_label(&l_full);
    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid}, 4, {wid};"));
    let l_fl = k.label("fl");
    let p_fl = k.reg(PtxType::Pred);
    k.emit_label(&l_fl);
    k.emit(format!("setp.ge.u32 {p_fl}, {row}, {vocab_size};"));
    k.bra_if(p_fl, &l_done);
    emit_vocab_row_dot_bf16(k, h, lm_w, best_packed, t_idx, row, h_dim, lane);
    k.emit(format!("add.u32 {row}, {row}, {step};"));
    k.bra(&l_fl);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Computes full FP32 logits `out_logits[t, v] = dot(h[t], w[v])` for BF16 LM head weights.
/// Grid: `(ceil(vocab / 4), t_count, 1)`, Block: `128` (1 warp per vocab row).
fn emit_lm_head_logits_bf16(k: &mut PtxKernel) {
    let h = k.param_u64("h");
    let w = k.param_u64("w");
    let out_logits = k.param_u64("out_logits");
    let t_count = k.param_u32("t_count");
    let vocab = k.param_u32("vocab");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);

    let v = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {v}, {cid}, 4, {wid};"));
    let p_v = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_v}, {v}, {vocab};"));
    k.bra_if(p_v, &l_done);
    k.pdl_wait();

    let h_off = k.reg(PtxType::U64);
    let w_off = k.reg(PtxType::U64);
    let h_base = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {h_off}, {t_idx}, {h_dim};"));
    k.emit(format!("shl.b64 {h_off}, {h_off}, 1;"));
    k.emit(format!("add.u64 {h_base}, {h}, {h_off};"));
    k.emit(format!("mul.wide.u32 {w_off}, {v}, {h_dim};"));
    k.emit(format!("shl.b64 {w_off}, {w_off}, 1;"));
    k.emit(format!("add.u64 {w_base}, {w}, {w_off};"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    let h_rem7 = k.reg(PtxType::U32);
    let p_h8 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {h_rem7}, {h_dim}, 7;"));
    k.emit(format!("setp.eq.u32 {p_h8}, {h_rem7}, 0;"));
    let l_slow = k.label("bf16_slow");
    let l_reduce = k.label("bf16_red");
    k.bra_if_not(p_h8, &l_slow);
    {
        let d = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {d}, {lane}, 3;"));
        let l_d = k.label("d8");
        let p_d = k.reg(PtxType::Pred);
        k.emit_label(&l_d);
        k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
        k.bra_if(p_d, &l_reduce);

        let hp = k.addr_add_u32_elem(h_base, d, 2);
        let wp = k.addr_add_u32_elem(w_base, d, 2);
        let hv = k.ld_global_nc_v4_b32(hp);
        let wv = k.ld_global_nc_v4_b32(wp);
        for i in 0..4usize {
            let (hf0, hf1) = k.bf16x2_to_f32_pair(hv[i]);
            let (wf0, wf1) = k.bf16x2_to_f32_pair(wv[i]);
            k.emit(format!("fma.rn.f32 {acc}, {hf0}, {wf0}, {acc};"));
            k.emit(format!("fma.rn.f32 {acc}, {hf1}, {wf1}, {acc};"));
        }
        k.emit(format!("add.u32 {d}, {d}, 256;"));
        k.bra(&l_d);
    }

    k.emit_label(&l_slow);
    {
        let d = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {d}, {lane};"));
        let l_ds = k.label("d1");
        let p_ds = k.reg(PtxType::Pred);
        k.emit_label(&l_ds);
        k.emit(format!("setp.ge.u32 {p_ds}, {d}, {h_dim};"));
        k.bra_if(p_ds, &l_reduce);

        let hp = k.addr_add_u32_elem(h_base, d, 2);
        let wp = k.addr_add_u32_elem(w_base, d, 2);
        let hr = k.reg(PtxType::U16);
        let wr = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {hr}, [{hp}];"));
        k.emit(format!("ld.global.nc.u16 {wr}, [{wp}];"));
        let hf = k.bf16_to_f32(hr);
        let wf = k.bf16_to_f32(wr);
        k.emit(format!("fma.rn.f32 {acc}, {hf}, {wf}, {acc};"));
        k.emit(format!("add.u32 {d}, {d}, 32;"));
        k.bra(&l_ds);
    }

    k.emit_label(&l_reduce);
    let sum = k.warp_reduce_sum_f32(acc);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let out_el0 = k.reg(PtxType::U64);
    let v64 = k.reg(PtxType::U64);
    let out_el = k.reg(PtxType::U64);
    let out_b = k.reg(PtxType::U64);
    let out_p = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {out_el0}, {t_idx}, {vocab};"));
    k.emit(format!("cvt.u64.u32 {v64}, {v};"));
    k.emit(format!("add.u64 {out_el}, {out_el0}, {v64};"));
    k.emit(format!("shl.b64 {out_b}, {out_el}, 2;"));
    k.emit(format!("add.u64 {out_p}, {out_logits}, {out_b};"));
    k.emit(format!("@{p_l0} st.global.f32 [{out_p}], {sum};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Computes full FP32 logits `out_logits[t, v] = dot(h[t], w_nvfp4[v]) * tensor_scale`.
/// Grid: `(ceil(vocab / 4), t_count, 1)`, Block: `128` (1 warp per vocab row).
fn emit_lm_head_logits_nvfp4(k: &mut PtxKernel) {
    let h = k.param_u64("h");
    let w_packed = k.param_u64("w_packed");
    let w_scales = k.param_u64("w_scales");
    let tensor_scale = k.param_f32("tensor_scale");
    let out_logits = k.param_u64("out_logits");
    let t_count = k.param_u32("t_count");
    let vocab = k.param_u32("vocab");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(128);
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);

    let v = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {v}, {cid}, 4, {wid};"));
    let p_v = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_v}, {v}, {vocab};"));
    k.bra_if(p_v, &l_done);
    k.pdl_wait();

    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half_cols}, {h_dim}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {h_dim}, 4;"));

    let h_off = k.reg(PtxType::U64);
    let w_off = k.reg(PtxType::U64);
    let s_off = k.reg(PtxType::U64);
    let h_base = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    let s_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {h_off}, {t_idx}, {h_dim};"));
    k.emit(format!("shl.b64 {h_off}, {h_off}, 1;"));
    k.emit(format!("add.u64 {h_base}, {h}, {h_off};"));
    k.emit(format!("mul.wide.u32 {w_off}, {v}, {half_cols};"));
    k.emit(format!("mul.wide.u32 {s_off}, {v}, {blk_cols};"));
    k.emit(format!("add.u64 {w_base}, {w_packed}, {w_off};"));
    k.emit(format!("add.u64 {s_base}, {w_scales}, {s_off};"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    let accum_blk16 = |k: &mut PtxKernel, w0: PtxReg, w1: PtxReg, fs: PtxReg, hp_base: PtxReg, h_byte_off: u32| {
        let blk = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {blk}, 0f00000000;"));
        for (half_i, ww) in [w0, w1].into_iter().enumerate() {
            let off = h_byte_off + (half_i as u32) * 16;
            let hv = [
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
                k.reg(PtxType::B32),
            ];
            k.emit(format!(
                "ld.global.nc.v4.b32 {{{}, {}, {}, {}}}, [{hp_base}+{off}];",
                hv[0], hv[1], hv[2], hv[3]
            ));
            let wp_u = k.e2m1x8_to_f16x2x4(ww);
            for p in 0..4usize {
                let (x0, x1) = k.bf16x2_to_f32_pair(hv[p]);
                let (w_a, w_b) = k.f16x2_to_f32_pair(wp_u[p]);
                k.emit(format!("fma.rn.f32 {blk}, {w_a}, {x0}, {blk};"));
                k.emit(format!("fma.rn.f32 {blk}, {w_b}, {x1}, {blk};"));
            }
        }
        k.emit(format!("fma.rn.f32 {acc}, {blk}, {fs}, {acc};"));
    };

    let h_rem31 = k.reg(PtxType::U32);
    let p_h32 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {h_rem31}, {h_dim}, 31;"));
    k.emit(format!("setp.eq.u32 {p_h32}, {h_rem31}, 0;"));
    let l_slow = k.label("nvfp4_slow");
    let l_reduce = k.label("nvfp4_red");
    k.bra_if_not(p_h32, &l_slow);
    {
        let d = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {d}, {lane}, 5;"));
        let l_d32 = k.label("d32");
        let p_d32 = k.reg(PtxType::Pred);
        k.emit_label(&l_d32);
        k.emit(format!("setp.ge.u32 {p_d32}, {d}, {h_dim};"));
        k.bra_if(p_d32, &l_reduce);

        let kb = k.reg(PtxType::U32);
        let kblk = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {kb}, {d}, 1;"));
        k.emit(format!("shr.u32 {kblk}, {d}, 4;"));
        let wp = k.addr_add_u32_elem(w_base, kb, 1);
        let sp = k.addr_add_u32_elem(s_base, kblk, 1);
        let hp = k.addr_add_u32_elem(h_base, d, 2);

        let w_raw = k.ld_global_nc_v4_b32(wp);
        let sc16 = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {sc16}, [{sp}];"));
        let (fs0, fs1) = k.e4m3x2_u16_to_f32_pair(sc16);
        accum_blk16(k, w_raw[0], w_raw[1], fs0, hp, 0);
        accum_blk16(k, w_raw[2], w_raw[3], fs1, hp, 32);

        k.emit(format!("add.u32 {d}, {d}, 1024;"));
        k.bra(&l_d32);
    }

    k.emit_label(&l_slow);
    {
        let d = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {d}, {lane}, 4;"));
        let l_d16 = k.label("d16");
        let p_d16 = k.reg(PtxType::Pred);
        k.emit_label(&l_d16);
        let d_end = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {d_end}, {d}, 16;"));
        k.emit(format!("setp.gt.u32 {p_d16}, {d_end}, {h_dim};"));
        k.bra_if(p_d16, &l_reduce);

        let kb = k.reg(PtxType::U32);
        let kblk = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {kb}, {d}, 1;"));
        k.emit(format!("shr.u32 {kblk}, {d}, 4;"));
        let wp = k.addr_add_u32_elem(w_base, kb, 1);
        let sp = k.addr_add_u32_elem(s_base, kblk, 1);
        let hp = k.addr_add_u32_elem(h_base, d, 2);

        let w0 = k.reg(PtxType::B32);
        let w1 = k.reg(PtxType::B32);
        k.emit(format!("ld.global.nc.v2.b32 {{{w0}, {w1}}}, [{wp}];"));
        let scu16 = k.reg(PtxType::U16);
        let scu32 = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u8 {scu16}, [{sp}];"));
        k.emit(format!("cvt.u32.u16 {scu32}, {scu16};"));
        let fs = k.e4m3_to_f32_exact(scu32);
        accum_blk16(k, w0, w1, fs, hp, 0);

        k.emit(format!("add.u32 {d}, {d}, 512;"));
        k.bra(&l_d16);
    }

    k.emit_label(&l_reduce);
    let sum = k.warp_reduce_sum_f32(acc);
    let scaled = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {scaled}, {sum}, {tensor_scale};"));
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let out_el0 = k.reg(PtxType::U64);
    let v64 = k.reg(PtxType::U64);
    let out_el = k.reg(PtxType::U64);
    let out_b = k.reg(PtxType::U64);
    let out_p = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {out_el0}, {t_idx}, {vocab};"));
    k.emit(format!("cvt.u64.u32 {v64}, {v};"));
    k.emit(format!("add.u64 {out_el}, {out_el0}, {v64};"));
    k.emit(format!("shl.b64 {out_b}, {out_el}, 2;"));
    k.emit(format!("add.u64 {out_p}, {out_logits}, {out_b};"));
    k.emit(format!("@{p_l0} st.global.f32 [{out_p}], {scaled};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

fn emit_lm_head_full_argmax_fp8(k: &mut PtxKernel) {
    const CHUNK_T: usize = 8;
    let h = k.param_u64("h");
    let w_fp8 = k.param_u64("w_fp8");
    let w_scales = k.param_u64("w_scales");
    let out_packed = k.param_u64("out_packed");
    let t_count = k.param_u32("t_count");
    let vocab = k.param_u32("vocab");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(128);
    let h_smem = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let n_parts = k.nctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("argmax_fp8_done");
    let t0 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", CHUNK_T as u32));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_count};"));
    k.bra_if(p_t0, &l_done);
    k.pdl_wait();

    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_count}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", CHUNK_T as u32));

    // Cooperatively stage h[t0..t0+8, 0..h_dim] into dynamic SMEM (zero-padded for t >= t_cnt).
    let d_st = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {d_st}, {tid};"));
    let l_hs = k.label("fp8_hs");
    let l_hse = k.label("fp8_hse");
    let p_hs = k.reg(PtxType::Pred);
    k.emit_label(&l_hs);
    k.emit(format!("setp.ge.u32 {p_hs}, {d_st}, {h_dim};"));
    k.bra_if(p_hs, &l_hse);
    for t in 0..CHUNK_T {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_t}, {t}, {t_cnt};"));
        let hv = k.reg(PtxType::U16);
        k.emit(format!("mov.u16 {hv}, 0;"));
        let l_sk = k.label("fp8_hsk");
        k.bra_if_not(p_t, &l_sk);
        let gt = k.reg(PtxType::U32);
        let hi = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t};"));
        k.emit(format!("mad.lo.u32 {hi}, {gt}, {h_dim}, {d_st};"));
        let hp = k.addr_add_u32_elem(h, hi, 2);
        k.emit(format!("ld.global.nc.u16 {hv}, [{hp}];"));
        k.emit_label(&l_sk);
        let si = k.reg(PtxType::U32);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {si}, {t}, {h_dim}, {d_st};"));
        k.emit(format!("mad.lo.u32 {sp}, {si}, 2, {h_smem};"));
        k.emit(format!("st.shared.u16 [{sp}], {hv};"));
    }
    k.emit(format!("add.u32 {d_st}, {d_st}, 128;"));
    k.bra(&l_hs);
    k.emit_label(&l_hse);
    k.bar_sync();

    let h_rem15 = k.reg(PtxType::U32);
    let p_h16 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {h_rem15}, {h_dim}, 15;"));
    k.emit(format!("setp.eq.u32 {p_h16}, {h_rem15}, 0;"));

    let mut best_s = [PtxReg { id: 0, ty: PtxType::F32 }; CHUNK_T];
    let mut best_id = [PtxReg { id: 0, ty: PtxType::U32 }; CHUNK_T];
    for t in 0..CHUNK_T {
        best_s[t] = k.reg(PtxType::F32);
        best_id[t] = k.reg(PtxType::U32);
        k.emit(format!("mov.f32 {}, 0fff800000;", best_s[t]));
        k.emit(format!("mov.u32 {}, 0xffffffff;", best_id[t]));
    }

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let row_step = k.reg(PtxType::U32);
    let row = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_step}, {n_parts}, 2;"));
    k.emit(format!("mad.lo.u32 {row}, {cid}, 4, {wid};"));
    let l_row = k.label("fp8_row");
    let l_row_end = k.label("fp8_row_end");
    let p_row = k.reg(PtxType::Pred);
    k.emit_label(&l_row);
    k.emit(format!("setp.ge.u32 {p_row}, {row}, {vocab};"));
    k.bra_if(p_row, &l_row_end);

    let w_off = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off}, {row}, {h_dim};"));
    k.emit(format!("add.u64 {w_base}, {w_fp8}, {w_off};"));

    let mut acc = [PtxReg { id: 0, ty: PtxType::F32 }; CHUNK_T];
    for t in 0..CHUNK_T {
        acc[t] = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {}, 0f00000000;", acc[t]));
    }

    let l_slow = k.label("fp8_d_slow");
    let l_red = k.label("fp8_d_red");
    k.bra_if_not(p_h16, &l_slow);
    {
        let d = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {d}, {lane}, 4;"));
        let l_d16 = k.label("fp8_d16");
        let p_d16 = k.reg(PtxType::Pred);
        k.emit_label(&l_d16);
        k.emit(format!("setp.ge.u32 {p_d16}, {d}, {h_dim};"));
        k.bra_if(p_d16, &l_red);

        let wp = k.addr_add_u32_elem(w_base, d, 1);
        let wv = k.ld_global_nc_v4_stream(wp, pol);
        let mut w_f = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
        for wi in 0..4usize {
            let wf = k.e4m3x4_to_f32x4(wv[wi]);
            for s in 0..4usize {
                w_f[wi * 4 + s] = wf[s];
            }
        }
        for t in 0..CHUNK_T {
            let si = k.reg(PtxType::U32);
            let sp = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {si}, {t}, {h_dim}, {d};"));
            k.emit(format!("mad.lo.u32 {sp}, {si}, 2, {h_smem};"));
            for ch in 0..2usize {
                let x_off = ch * 16;
                let xv = [
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                ];
                k.emit(format!(
                    "ld.shared.v4.b32 {{{}, {}, {}, {}}}, [{sp}+{x_off}];",
                    xv[0], xv[1], xv[2], xv[3]
                ));
                for p in 0..4usize {
                    let (x0, x1) = k.bf16x2_to_f32_pair(xv[p]);
                    let idx0 = ch * 8 + p * 2;
                    let idx1 = idx0 + 1;
                    k.emit(format!("fma.rn.f32 {}, {}, {x0}, {};", acc[t], w_f[idx0], acc[t]));
                    k.emit(format!("fma.rn.f32 {}, {}, {x1}, {};", acc[t], w_f[idx1], acc[t]));
                }
            }
        }
        k.emit(format!("add.u32 {d}, {d}, 512;"));
        k.bra(&l_d16);
    }

    k.emit_label(&l_slow);
    {
        let d = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {d}, {lane};"));
        let l_d1 = k.label("fp8_d1");
        let p_d1 = k.reg(PtxType::Pred);
        k.emit_label(&l_d1);
        k.emit(format!("setp.ge.u32 {p_d1}, {d}, {h_dim};"));
        k.bra_if(p_d1, &l_red);
        let wp = k.addr_add_u32_elem(w_base, d, 1);
        let wb = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u8 {wb}, [{wp}];"));
        let wf = k.e4m3_to_f32_exact(wb);
        for t in 0..CHUNK_T {
            let si = k.reg(PtxType::U32);
            let sp = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {si}, {t}, {h_dim}, {d};"));
            k.emit(format!("mad.lo.u32 {sp}, {si}, 2, {h_smem};"));
            let xr = k.reg(PtxType::U16);
            k.emit(format!("ld.shared.u16 {xr}, [{sp}];"));
            let xf = k.bf16_to_f32(xr);
            k.emit(format!("fma.rn.f32 {}, {wf}, {xf}, {};", acc[t], acc[t]));
        }
        k.emit(format!("add.u32 {d}, {d}, 32;"));
        k.bra(&l_d1);
    }

    k.emit_label(&l_red);
    let scp = k.addr_add_u32_elem(w_scales, row, 4);
    let sc = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc}, [{scp}];"));
    for t in 0..CHUNK_T {
        let sum = k.warp_reduce_sum_f32(acc[t]);
        let score = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {score}, {sum}, {sc};"));
        let p_gt = k.reg(PtxType::Pred);
        let p_eq = k.reg(PtxType::Pred);
        let p_lt = k.reg(PtxType::Pred);
        let p_tie = k.reg(PtxType::Pred);
        let p_bet = k.reg(PtxType::Pred);
        k.emit(format!("setp.gt.f32 {p_gt}, {score}, {};", best_s[t]));
        k.emit(format!("setp.eq.f32 {p_eq}, {score}, {};", best_s[t]));
        k.emit(format!("setp.lt.u32 {p_lt}, {row}, {};", best_id[t]));
        k.emit(format!("and.pred {p_tie}, {p_eq}, {p_lt};"));
        k.emit(format!("or.pred {p_bet}, {p_gt}, {p_tie};"));
        k.emit(format!("selp.f32 {}, {score}, {}, {p_bet};", best_s[t], best_s[t]));
        k.emit(format!("selp.u32 {}, {row}, {}, {p_bet};", best_id[t], best_id[t]));
    }

    k.emit(format!("add.u32 {row}, {row}, {row_step};"));
    k.bra(&l_row);
    k.emit_label(&l_row_end);

    k.bra_if_not(p_l0, &l_done);
    for t in 0..CHUNK_T as u32 {
        let p_t = k.reg(PtxType::Pred);
        let p_has = k.reg(PtxType::Pred);
        let p_emit = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_t}, {t}, {t_cnt};"));
        k.emit(format!("setp.ne.u32 {p_has}, {}, 0xffffffff;", best_id[t as usize]));
        k.emit(format!("and.pred {p_emit}, {p_t}, {p_has};"));
        let l_sk = k.label(&format!("fp8_fsk_{t}"));
        k.bra_if_not(p_emit, &l_sk);
        let pk = k.pack_score_id_u64(best_s[t as usize], best_id[t as usize]);
        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t};"));
        let bp = k.addr_add_u32_elem(out_packed, gt, 8);
        let sink = k.reg(PtxType::U64);
        k.emit(format!("atom.global.max.u64 {sink}, [{bp}], {pk};"));
        k.emit_label(&l_sk);
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Computes full FP32 logits `out_logits[t, v] = dot(h[t], w_fp8[v]) * w_scales[v]`.
/// Grid: `(ceil(vocab / 4), t_count, 1)`, Block: `128` (1 warp per vocab row).
fn emit_lm_head_logits_fp8(k: &mut PtxKernel) {
    let h = k.param_u64("h");
    let w_fp8 = k.param_u64("w_fp8");
    let w_scales = k.param_u64("w_scales");
    let out_logits = k.param_u64("out_logits");
    let t_count = k.param_u32("t_count");
    let vocab = k.param_u32("vocab");
    let h_dim = k.param_u32("h_dim");

    k.set_maxntid(128);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let t_idx = k.ctaid_y();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);

    let v = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {v}, {cid}, 4, {wid};"));
    let p_v = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_v}, {v}, {vocab};"));
    k.bra_if(p_v, &l_done);
    k.pdl_wait();

    let h_off = k.reg(PtxType::U64);
    let w_off = k.reg(PtxType::U64);
    let h_base = k.reg(PtxType::U64);
    let w_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {h_off}, {t_idx}, {h_dim};"));
    k.emit(format!("shl.b64 {h_off}, {h_off}, 1;"));
    k.emit(format!("add.u64 {h_base}, {h}, {h_off};"));
    k.emit(format!("mul.wide.u32 {w_off}, {v}, {h_dim};"));
    k.emit(format!("add.u64 {w_base}, {w_fp8}, {w_off};"));

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    let h_rem15 = k.reg(PtxType::U32);
    let p_h16 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {h_rem15}, {h_dim}, 15;"));
    k.emit(format!("setp.eq.u32 {p_h16}, {h_rem15}, 0;"));
    let l_slow = k.label("fp8_slow");
    let l_reduce = k.label("fp8_red");
    k.bra_if_not(p_h16, &l_slow);
    {
        let d = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {d}, {lane}, 4;"));
        let c8 = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {c8}, 8;"));
        let l_d16 = k.label("d16");
        let p_d16 = k.reg(PtxType::Pred);
        k.emit_label(&l_d16);
        k.emit(format!("setp.ge.u32 {p_d16}, {d}, {h_dim};"));
        k.bra_if(p_d16, &l_reduce);

        let hp0 = k.addr_add_u32_elem(h_base, d, 2);
        let hp1 = k.addr_add_u32_elem(hp0, c8, 2);
        let wp = k.addr_add_u32_elem(w_base, d, 1);
        let hv0 = k.ld_global_nc_v4_b32(hp0);
        let hv1 = k.ld_global_nc_v4_b32(hp1);
        let wv = k.ld_global_nc_v4_stream(wp, pol);
        for (ch, hv) in [hv0, hv1].into_iter().enumerate() {
            for wi in 0..2usize {
                let w4 = k.e4m3x4_to_f32x4(wv[ch * 2 + wi]);
                let (h0, h1) = k.bf16x2_to_f32_pair(hv[wi * 2]);
                let (h2, h3) = k.bf16x2_to_f32_pair(hv[wi * 2 + 1]);
                let hs = [h0, h1, h2, h3];
                for s in 0..4usize {
                    k.emit(format!("fma.rn.f32 {acc}, {}, {}, {acc};", hs[s], w4[s]));
                }
            }
        }
        k.emit(format!("add.u32 {d}, {d}, 512;"));
        k.bra(&l_d16);
    }

    k.emit_label(&l_slow);
    {
        let d = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {d}, {lane};"));
        let l_ds = k.label("d1");
        let p_ds = k.reg(PtxType::Pred);
        k.emit_label(&l_ds);
        k.emit(format!("setp.ge.u32 {p_ds}, {d}, {h_dim};"));
        k.bra_if(p_ds, &l_reduce);

        let hp = k.addr_add_u32_elem(h_base, d, 2);
        let wp = k.addr_add_u32_elem(w_base, d, 1);
        let hr = k.reg(PtxType::U16);
        let wb = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u16 {hr}, [{hp}];"));
        k.emit(format!("ld.global.nc.u8 {wb}, [{wp}];"));
        let hf = k.bf16_to_f32(hr);
        let wf = k.e4m3_to_f32_exact(wb);
        k.emit(format!("fma.rn.f32 {acc}, {hf}, {wf}, {acc};"));
        k.emit(format!("add.u32 {d}, {d}, 32;"));
        k.bra(&l_ds);
    }

    k.emit_label(&l_reduce);
    let sum = k.warp_reduce_sum_f32(acc);
    let scp = k.addr_add_u32_elem(w_scales, v, 4);
    let sc = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc}, [{scp}];"));
    let scaled = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {scaled}, {sum}, {sc};"));
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let out_el0 = k.reg(PtxType::U64);
    let v64 = k.reg(PtxType::U64);
    let out_el = k.reg(PtxType::U64);
    let out_b = k.reg(PtxType::U64);
    let out_p = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {out_el0}, {t_idx}, {vocab};"));
    k.emit(format!("cvt.u64.u32 {v64}, {v};"));
    k.emit(format!("add.u64 {out_el}, {out_el0}, {v64};"));
    k.emit(format!("shl.b64 {out_b}, {out_el}, 2;"));
    k.emit(format!("add.u64 {out_p}, {out_logits}, {out_b};"));
    k.emit(format!("@{p_l0} st.global.f32 [{out_p}], {scaled};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LmHeadFormat {
    Bf16,
    Fp8,
    Nvfp4,
}

fn emit_lm_head_topk_bf16(k: &mut PtxKernel) {
    emit_lm_head_topk_stage1(k, LmHeadFormat::Bf16);
}

fn emit_lm_head_topk_fp8(k: &mut PtxKernel) {
    emit_lm_head_topk_stage1(k, LmHeadFormat::Fp8);
}

fn emit_lm_head_topk_nvfp4(k: &mut PtxKernel) {
    emit_lm_head_topk_stage1(k, LmHeadFormat::Nvfp4);
}

/// Stage-1 per-CTA top-16 LM-head extractor.
/// Grid: `(n_parts, t_count, 1)`, Block: `128`, Static SMEM: `512 B` (zero dynamic SMEM).
fn emit_lm_head_topk_stage1(k: &mut PtxKernel, fmt: LmHeadFormat) {
    let h = k.param_u64("h");
    let w = k.param_u64("w");
    let w_scales = match fmt {
        LmHeadFormat::Bf16 => None,
        LmHeadFormat::Fp8 | LmHeadFormat::Nvfp4 => Some(k.param_u64("w_scales")),
    };
    let tensor_scale = if fmt == LmHeadFormat::Nvfp4 {
        Some(k.param_f32("tensor_scale"))
    } else {
        None
    };
    let part_scores = k.param_u64("part_scores");
    let part_ids = k.param_u64("part_ids");
    let t_count = k.param_u32("t_count");
    let vocab = k.param_u32("vocab");
    let h_dim = k.param_u32("h_dim");
    let n_parts = k.param_u32("n_parts");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(4 * 16 * 8);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let t_idx = k.ctaid_y();

    let l_done = k.label("tk1_done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

    let h_off = k.reg(PtxType::U64);
    let h_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {h_off}, {t_idx}, {h_dim};"));
    k.emit(format!("shl.b64 {h_off}, {h_off}, 1;"));
    k.emit(format!("add.u64 {h_base}, {h}, {h_off};"));

    let mut bs = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
    let mut bi = [PtxReg { id: 0, ty: PtxType::U32 }; 16];
    for m in 0..16usize {
        bs[m] = k.reg(PtxType::F32);
        bi[m] = k.reg(PtxType::U32);
        k.emit(format!("mov.f32 {}, 0fff800000;", bs[m]));
        k.emit(format!("mov.u32 {}, 0xffffffff;", bi[m]));
    }

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let row_step = k.reg(PtxType::U32);
    let row = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_step}, {n_parts}, 2;"));
    k.emit(format!("mad.lo.u32 {row}, {cid_x}, 4, {wid};"));

    let l_row = k.label("tk1_row");
    let l_row_end = k.label("tk1_row_end");
    let p_row = k.reg(PtxType::Pred);
    k.emit_label(&l_row);
    k.emit(format!("setp.ge.u32 {p_row}, {row}, {vocab};"));
    k.bra_if(p_row, &l_row_end);

    let acc = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc}, 0f00000000;"));

    match fmt {
        LmHeadFormat::Bf16 => {
            let w_off = k.reg(PtxType::U64);
            let w_base = k.reg(PtxType::U64);
            k.emit(format!("mul.wide.u32 {w_off}, {row}, {h_dim};"));
            k.emit(format!("shl.b64 {w_off}, {w_off}, 1;"));
            k.emit(format!("add.u64 {w_base}, {w}, {w_off};"));

            let h_rem7 = k.reg(PtxType::U32);
            let p_h8 = k.reg(PtxType::Pred);
            k.emit(format!("and.b32 {h_rem7}, {h_dim}, 7;"));
            k.emit(format!("setp.eq.u32 {p_h8}, {h_rem7}, 0;"));
            let l_slow = k.label("tk1_bf_sl");
            let l_red = k.label("tk1_bf_red");
            k.bra_if_not(p_h8, &l_slow);
            {
                let d = k.reg(PtxType::U32);
                k.emit(format!("shl.b32 {d}, {lane}, 3;"));
                let l_d = k.label("tk1_bf_d");
                let p_d = k.reg(PtxType::Pred);
                k.emit_label(&l_d);
                k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
                k.bra_if(p_d, &l_red);
                let hp = k.addr_add_u32_elem(h_base, d, 2);
                let wp = k.addr_add_u32_elem(w_base, d, 2);
                let hv = k.ld_global_nc_v4_b32(hp);
                let wv = k.ld_global_nc_v4_stream(wp, pol);
                for i in 0..4usize {
                    let (hf0, hf1) = k.bf16x2_to_f32_pair(hv[i]);
                    let (wf0, wf1) = k.bf16x2_to_f32_pair(wv[i]);
                    k.emit(format!("fma.rn.f32 {acc}, {hf0}, {wf0}, {acc};"));
                    k.emit(format!("fma.rn.f32 {acc}, {hf1}, {wf1}, {acc};"));
                }
                k.emit(format!("add.u32 {d}, {d}, 256;"));
                k.bra(&l_d);
            }
            k.emit_label(&l_slow);
            {
                let d = k.reg(PtxType::U32);
                k.emit(format!("mov.u32 {d}, {lane};"));
                let l_d1 = k.label("tk1_bf_d1");
                let p_d1 = k.reg(PtxType::Pred);
                k.emit_label(&l_d1);
                k.emit(format!("setp.ge.u32 {p_d1}, {d}, {h_dim};"));
                k.bra_if(p_d1, &l_red);
                let hp = k.addr_add_u32_elem(h_base, d, 2);
                let wp = k.addr_add_u32_elem(w_base, d, 2);
                let hr = k.reg(PtxType::U16);
                let wr = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {hr}, [{hp}];"));
                k.emit(format!("ld.global.nc.u16 {wr}, [{wp}];"));
                let hf = k.bf16_to_f32(hr);
                let wf = k.bf16_to_f32(wr);
                k.emit(format!("fma.rn.f32 {acc}, {hf}, {wf}, {acc};"));
                k.emit(format!("add.u32 {d}, {d}, 32;"));
                k.bra(&l_d1);
            }
            k.emit_label(&l_red);
        }
        LmHeadFormat::Fp8 => {
            let w_off = k.reg(PtxType::U64);
            let w_base = k.reg(PtxType::U64);
            k.emit(format!("mul.wide.u32 {w_off}, {row}, {h_dim};"));
            k.emit(format!("add.u64 {w_base}, {w}, {w_off};"));

            let h_rem15 = k.reg(PtxType::U32);
            let p_h16 = k.reg(PtxType::Pred);
            k.emit(format!("and.b32 {h_rem15}, {h_dim}, 15;"));
            k.emit(format!("setp.eq.u32 {p_h16}, {h_rem15}, 0;"));
            let l_slow = k.label("tk1_fp8_sl");
            let l_red = k.label("tk1_fp8_red");
            k.bra_if_not(p_h16, &l_slow);
            {
                let d = k.reg(PtxType::U32);
                let c8 = k.reg(PtxType::U32);
                k.emit(format!("shl.b32 {d}, {lane}, 4;"));
                k.emit(format!("mov.u32 {c8}, 8;"));
                let l_d = k.label("tk1_fp8_d16");
                let p_d = k.reg(PtxType::Pred);
                k.emit_label(&l_d);
                k.emit(format!("setp.ge.u32 {p_d}, {d}, {h_dim};"));
                k.bra_if(p_d, &l_red);
                let hp0 = k.addr_add_u32_elem(h_base, d, 2);
                let hp1 = k.addr_add_u32_elem(hp0, c8, 2);
                let wp = k.addr_add_u32_elem(w_base, d, 1);
                let hv0 = k.ld_global_nc_v4_b32(hp0);
                let hv1 = k.ld_global_nc_v4_b32(hp1);
                let wv = k.ld_global_nc_v4_stream(wp, pol);
                for (ch, hv) in [hv0, hv1].into_iter().enumerate() {
                    for wi in 0..2usize {
                        let w4 = k.e4m3x4_to_f32x4(wv[ch * 2 + wi]);
                        let (h0, h1) = k.bf16x2_to_f32_pair(hv[wi * 2]);
                        let (h2, h3) = k.bf16x2_to_f32_pair(hv[wi * 2 + 1]);
                        let hs = [h0, h1, h2, h3];
                        for s in 0..4usize {
                            k.emit(format!("fma.rn.f32 {acc}, {}, {}, {acc};", hs[s], w4[s]));
                        }
                    }
                }
                k.emit(format!("add.u32 {d}, {d}, 512;"));
                k.bra(&l_d);
            }
            k.emit_label(&l_slow);
            {
                let d = k.reg(PtxType::U32);
                k.emit(format!("mov.u32 {d}, {lane};"));
                let l_d1 = k.label("tk1_fp8_d1");
                let p_d1 = k.reg(PtxType::Pred);
                k.emit_label(&l_d1);
                k.emit(format!("setp.ge.u32 {p_d1}, {d}, {h_dim};"));
                k.bra_if(p_d1, &l_red);
                let hp = k.addr_add_u32_elem(h_base, d, 2);
                let wp = k.addr_add_u32_elem(w_base, d, 1);
                let hr = k.reg(PtxType::U16);
                let wb = k.reg(PtxType::U32);
                k.emit(format!("ld.global.nc.u16 {hr}, [{hp}];"));
                k.emit(format!("ld.global.nc.u8 {wb}, [{wp}];"));
                let hf = k.bf16_to_f32(hr);
                let wf = k.e4m3_to_f32_exact(wb);
                k.emit(format!("fma.rn.f32 {acc}, {hf}, {wf}, {acc};"));
                k.emit(format!("add.u32 {d}, {d}, 32;"));
                k.bra(&l_d1);
            }
            k.emit_label(&l_red);
        }
        LmHeadFormat::Nvfp4 => {
            let half_cols = k.reg(PtxType::U32);
            let blk_cols = k.reg(PtxType::U32);
            k.emit(format!("shr.u32 {half_cols}, {h_dim}, 1;"));
            k.emit(format!("shr.u32 {blk_cols}, {h_dim}, 4;"));
            let w_off = k.reg(PtxType::U64);
            let s_off = k.reg(PtxType::U64);
            let w_base = k.reg(PtxType::U64);
            let s_base = k.reg(PtxType::U64);
            k.emit(format!("mul.wide.u32 {w_off}, {row}, {half_cols};"));
            k.emit(format!("mul.wide.u32 {s_off}, {row}, {blk_cols};"));
            k.emit(format!("add.u64 {w_base}, {w}, {w_off};"));
            k.emit(format!("add.u64 {s_base}, {}, {s_off};", w_scales.expect("nvfp4 scales")));

            let accum_blk16 =
                |k: &mut PtxKernel, w0: PtxReg, w1: PtxReg, fs: PtxReg, hp_base: PtxReg, h_byte_off: u32| {
                    let blk = k.reg(PtxType::F32);
                    k.emit(format!("mov.f32 {blk}, 0f00000000;"));
                    for (half_i, ww) in [w0, w1].into_iter().enumerate() {
                        let off = h_byte_off + (half_i as u32) * 16;
                        let hv = [
                            k.reg(PtxType::B32),
                            k.reg(PtxType::B32),
                            k.reg(PtxType::B32),
                            k.reg(PtxType::B32),
                        ];
                        k.emit(format!(
                            "ld.global.nc.v4.b32 {{{}, {}, {}, {}}}, [{hp_base}+{off}];",
                            hv[0], hv[1], hv[2], hv[3]
                        ));
                        let wp_u = k.e2m1x8_to_f16x2x4(ww);
                        for p in 0..4usize {
                            let (x0, x1) = k.bf16x2_to_f32_pair(hv[p]);
                            let (w_a, w_b) = k.f16x2_to_f32_pair(wp_u[p]);
                            k.emit(format!("fma.rn.f32 {blk}, {w_a}, {x0}, {blk};"));
                            k.emit(format!("fma.rn.f32 {blk}, {w_b}, {x1}, {blk};"));
                        }
                    }
                    k.emit(format!("fma.rn.f32 {acc}, {blk}, {fs}, {acc};"));
                };

            let h_rem31 = k.reg(PtxType::U32);
            let p_h32 = k.reg(PtxType::Pred);
            k.emit(format!("and.b32 {h_rem31}, {h_dim}, 31;"));
            k.emit(format!("setp.eq.u32 {p_h32}, {h_rem31}, 0;"));
            let l_slow = k.label("tk1_nv4_sl");
            let l_red = k.label("tk1_nv4_red");
            k.bra_if_not(p_h32, &l_slow);
            {
                let d = k.reg(PtxType::U32);
                k.emit(format!("shl.b32 {d}, {lane}, 5;"));
                let l_d32 = k.label("tk1_nv4_d32");
                let p_d32 = k.reg(PtxType::Pred);
                k.emit_label(&l_d32);
                k.emit(format!("setp.ge.u32 {p_d32}, {d}, {h_dim};"));
                k.bra_if(p_d32, &l_red);
                let kb = k.reg(PtxType::U32);
                let kblk = k.reg(PtxType::U32);
                k.emit(format!("shr.u32 {kb}, {d}, 1;"));
                k.emit(format!("shr.u32 {kblk}, {d}, 4;"));
                let wp = k.addr_add_u32_elem(w_base, kb, 1);
                let sp = k.addr_add_u32_elem(s_base, kblk, 1);
                let hp = k.addr_add_u32_elem(h_base, d, 2);
                let w_raw = k.ld_global_nc_v4_stream(wp, pol);
                let sc16 = k.reg(PtxType::U16);
                k.emit(format!("ld.global.nc.u16 {sc16}, [{sp}];"));
                let (fs0, fs1) = k.e4m3x2_u16_to_f32_pair(sc16);
                accum_blk16(k, w_raw[0], w_raw[1], fs0, hp, 0);
                accum_blk16(k, w_raw[2], w_raw[3], fs1, hp, 32);
                k.emit(format!("add.u32 {d}, {d}, 1024;"));
                k.bra(&l_d32);
            }
            k.emit_label(&l_slow);
            {
                let d = k.reg(PtxType::U32);
                k.emit(format!("shl.b32 {d}, {lane}, 4;"));
                let l_d16 = k.label("tk1_nv4_d16");
                let p_d16 = k.reg(PtxType::Pred);
                k.emit_label(&l_d16);
                let d_end = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {d_end}, {d}, 16;"));
                k.emit(format!("setp.gt.u32 {p_d16}, {d_end}, {h_dim};"));
                k.bra_if(p_d16, &l_red);
                let kb = k.reg(PtxType::U32);
                let kblk = k.reg(PtxType::U32);
                k.emit(format!("shr.u32 {kb}, {d}, 1;"));
                k.emit(format!("shr.u32 {kblk}, {d}, 4;"));
                let wp = k.addr_add_u32_elem(w_base, kb, 1);
                let sp = k.addr_add_u32_elem(s_base, kblk, 1);
                let hp = k.addr_add_u32_elem(h_base, d, 2);
                let w0 = k.reg(PtxType::B32);
                let w1 = k.reg(PtxType::B32);
                k.emit(format!("ld.global.nc.v2.b32 {{{w0}, {w1}}}, [{wp}];"));
                let scu16 = k.reg(PtxType::U16);
                let scu32 = k.reg(PtxType::U32);
                k.emit(format!("ld.global.nc.u8 {scu16}, [{sp}];"));
                k.emit(format!("cvt.u32.u16 {scu32}, {scu16};"));
                let fs = k.e4m3_to_f32_exact(scu32);
                accum_blk16(k, w0, w1, fs, hp, 0);
                k.emit(format!("add.u32 {d}, {d}, 512;"));
                k.bra(&l_d16);
            }
            k.emit_label(&l_red);
        }
    }

    let dot = k.warp_reduce_sum_f32(acc);
    let score = match fmt {
        LmHeadFormat::Bf16 => dot,
        LmHeadFormat::Fp8 => {
            let scp = k.addr_add_u32_elem(w_scales.expect("fp8 scales"), row, 4);
            let sc = k.reg(PtxType::F32);
            let res = k.reg(PtxType::F32);
            k.emit(format!("ld.global.nc.f32 {sc}, [{scp}];"));
            k.emit(format!("mul.f32 {res}, {dot}, {sc};"));
            res
        }
        LmHeadFormat::Nvfp4 => {
            let res = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {res}, {dot}, {};", tensor_scale.expect("nvfp4 tensor_scale")));
            res
        }
    };

    // Lane 0 inserts `(score, row)` into warp's descending top-16 register array.
    let l_skip_ins = k.label("tk1_sk_ins");
    k.bra_if_not(p_l0, &l_skip_ins);
    {
        let p_gt = k.reg(PtxType::Pred);
        let p_eq = k.reg(PtxType::Pred);
        let p_lt = k.reg(PtxType::Pred);
        let p_tie = k.reg(PtxType::Pred);
        let p_acc = k.reg(PtxType::Pred);
        k.emit(format!("setp.gt.f32 {p_gt}, {score}, {};", bs[15]));
        k.emit(format!("setp.eq.f32 {p_eq}, {score}, {};", bs[15]));
        k.emit(format!("setp.lt.u32 {p_lt}, {row}, {};", bi[15]));
        k.emit(format!("and.pred {p_tie}, {p_eq}, {p_lt};"));
        k.emit(format!("or.pred {p_acc}, {p_gt}, {p_tie};"));
        k.bra_if_not(p_acc, &l_skip_ins);

        let cs = k.reg(PtxType::F32);
        let ci = k.reg(PtxType::U32);
        k.emit(format!("mov.f32 {cs}, {score};"));
        k.emit(format!("mov.u32 {ci}, {row};"));
        for m in 0..16usize {
            let p_g = k.reg(PtxType::Pred);
            let p_e = k.reg(PtxType::Pred);
            let p_l = k.reg(PtxType::Pred);
            let p_ti = k.reg(PtxType::Pred);
            let p_sw = k.reg(PtxType::Pred);
            k.emit(format!("setp.gt.f32 {p_g}, {cs}, {};", bs[m]));
            k.emit(format!("setp.eq.f32 {p_e}, {cs}, {};", bs[m]));
            k.emit(format!("setp.lt.u32 {p_l}, {ci}, {};", bi[m]));
            k.emit(format!("and.pred {p_ti}, {p_e}, {p_l};"));
            k.emit(format!("or.pred {p_sw}, {p_g}, {p_ti};"));
            let ns = k.reg(PtxType::F32);
            let ni = k.reg(PtxType::U32);
            k.emit(format!("selp.f32 {ns}, {}, {cs}, {p_sw};", bs[m]));
            k.emit(format!("selp.u32 {ni}, {}, {ci}, {p_sw};", bi[m]));
            k.emit(format!("selp.f32 {}, {cs}, {}, {p_sw};", bs[m], bs[m]));
            k.emit(format!("selp.u32 {}, {ci}, {}, {p_sw};", bi[m], bi[m]));
            k.emit(format!("mov.f32 {cs}, {ns};"));
            k.emit(format!("mov.u32 {ci}, {ni};"));
        }
    }
    k.emit_label(&l_skip_ins);

    k.emit(format!("add.u32 {row}, {row}, {row_step};"));
    k.bra(&l_row);
    k.emit_label(&l_row_end);

    let l_skip_st = k.label("tk1_sk_st");
    k.bra_if_not(p_l0, &l_skip_st);
    for m in 0..16u32 {
        let p_valid = k.reg(PtxType::Pred);
        k.emit(format!("setp.ne.u32 {p_valid}, {}, 0xffffffff;", bi[m as usize]));
        let pk = k.pack_score_id_u64(bs[m as usize], bi[m as usize]);
        let key_out = k.reg(PtxType::U64);
        k.emit(format!("selp.u64 {key_out}, {pk}, 0, {p_valid};"));
        let w_slot = k.reg(PtxType::U32);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {w_slot}, {wid}, 16, {m};"));
        k.emit(format!("mad.lo.u32 {sp}, {w_slot}, 8, {smem};"));
        k.emit(format!("st.shared.u64 [{sp}], {key_out};"));
    }
    k.emit_label(&l_skip_st);
    k.bar_sync();

    // Warp 0 reduces the 4 warps' 64 keys in SMEM to top-16.
    let p_w0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_w0}, {wid}, 0;"));
    k.bra_if_not(p_w0, &l_done);
    {
        let k0 = k.reg(PtxType::U64);
        let k1 = k.reg(PtxType::U64);
        let sp0 = k.reg(PtxType::U32);
        let sp1 = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sp0}, {lane}, 8, {smem};"));
        k.emit(format!("add.u32 {sp1}, {sp0}, 256;"));
        k.emit(format!("ld.shared.u64 {k0}, [{sp0}];"));
        k.emit(format!("ld.shared.u64 {k1}, [{sp1}];"));

        let out_base = k.reg(PtxType::U32);
        let p_slot = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {p_slot}, {t_idx}, {n_parts}, {cid_x};"));
        k.emit(format!("shl.b32 {out_base}, {p_slot}, 4;"));

        for m in 0..16u32 {
            let p_k0_gt = k.reg(PtxType::Pred);
            let cand = k.reg(PtxType::U64);
            k.emit(format!("setp.gt.u64 {p_k0_gt}, {k0}, {k1};"));
            k.emit(format!("selp.u64 {cand}, {k0}, {k1}, {p_k0_gt};"));
            let win = k.warp_reduce_max_u64(cand);

            let p_win_nz = k.reg(PtxType::Pred);
            let p_eq0 = k.reg(PtxType::Pred);
            let p_eq1 = k.reg(PtxType::Pred);
            let p_z0 = k.reg(PtxType::Pred);
            let p_z1 = k.reg(PtxType::Pred);
            k.emit(format!("setp.ne.u64 {p_win_nz}, {win}, 0;"));
            k.emit(format!("setp.eq.u64 {p_eq0}, {k0}, {win};"));
            k.emit(format!("setp.eq.u64 {p_eq1}, {k1}, {win};"));
            k.emit(format!("and.pred {p_z0}, {p_win_nz}, {p_eq0};"));
            k.emit(format!("and.pred {p_z1}, {p_win_nz}, {p_eq1};"));
            k.emit(format!("selp.u64 {k0}, 0, {k0}, {p_z0};"));
            k.emit(format!("selp.u64 {k1}, 0, {k1}, {p_z1};"));

            let (ws, wi) = k.unpack_score_id_u64(win);
            let ws_out = k.reg(PtxType::F32);
            let wi_out = k.reg(PtxType::U32);
            k.emit(format!("selp.f32 {ws_out}, {ws}, 0fff800000, {p_win_nz};"));
            k.emit(format!("selp.u32 {wi_out}, {wi}, 0xffffffff, {p_win_nz};"));
            let oel = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {oel}, {out_base}, {m};"));
            let osp = k.addr_add_u32_elem(part_scores, oel, 4);
            let oip = k.addr_add_u32_elem(part_ids, oel, 4);
            k.emit(format!("@{p_l0} st.global.f32 [{osp}], {ws_out};"));
            k.emit(format!("@{p_l0} st.global.u32 [{oip}], {wi_out};"));
        }
    }

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Stage-2 single-CTA top-K reduction (`k_top <= 128`) over up to `4096` packed `(score, id)` candidates
/// with optional logit softcapping (`softcap * tanh(score / softcap)` when `softcap > 0.0`).
/// Grid: `(t_count, 1, 1)`, Block: `256`, Static SMEM: `32896 B`.
fn emit_lm_head_topk_reduce(k: &mut PtxKernel) {
    let part_scores = k.param_u64("part_scores");
    let part_ids = k.param_u64("part_ids");
    let out_scores = k.param_u64("out_scores");
    let out_ids = k.param_u64("out_ids");
    let t_count = k.param_u32("t_count");
    let n_parts = k.param_u32("n_parts");
    let k_top = k.param_u32("k_top");
    let softcap = k.param_f32("softcap");

    k.set_maxntid(256);
    let smem = k.static_smem_u32(32896);
    let red_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {red_smem}, {smem}, 32768;"));

    let tid = k.tid_x();
    let t_idx = k.ctaid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    let l_done = k.label("tkr_done");
    let p_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {t_idx}, {t_count};"));
    k.bra_if(p_t, &l_done);
    k.pdl_wait();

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

    let p_cap = k.reg(PtxType::Pred);
    let inv_cap = k.reg(PtxType::F32);
    k.emit(format!("setp.gt.f32 {p_cap}, {softcap}, 0f00000000;"));
    k.emit(format!("div.rn.f32 {inv_cap}, 0f3f800000, {softcap};"));

    let total_raw = k.reg(PtxType::U32);
    let total = k.reg(PtxType::U32);
    let base = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {total_raw}, {n_parts}, 4;"));
    k.emit(format!("min.u32 {total}, {total_raw}, 4096;"));
    k.emit(format!("mul.lo.u32 {base}, {t_idx}, {total_raw};"));

    // Stage up to 4096 packed u64 keys into SMEM (0 sentinel for invalid/empty entries).
    for s in 0..16u32 {
        let slot = k.reg(PtxType::U32);
        let p_in = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {slot}, {tid}, {};", s * 256));
        k.emit(format!("setp.lt.u32 {p_in}, {slot}, {total};"));

        let key = k.reg(PtxType::U64);
        k.emit(format!("mov.u64 {key}, 0;"));
        let l_sk = k.label(&format!("tkr_ldsk_{s}"));
        k.bra_if_not(p_in, &l_sk);
        {
            let el = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {el}, {base}, {slot};"));
            let sp = k.addr_add_u32_elem(part_scores, el, 4);
            let ip = k.addr_add_u32_elem(part_ids, el, 4);
            let sc = k.reg(PtxType::F32);
            let id = k.reg(PtxType::U32);
            k.emit(format!("ld.global.nc.f32 {sc}, [{sp}];"));
            k.emit(format!("ld.global.nc.u32 {id}, [{ip}];"));
            let p_id = k.reg(PtxType::Pred);
            k.emit(format!("setp.ne.u32 {p_id}, {id}, 0xffffffff;"));
            let pk = k.pack_score_id_u64(sc, id);
            k.emit(format!("selp.u64 {key}, {pk}, 0, {p_id};"));
        }
        k.emit_label(&l_sk);
        let smp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {smp}, {slot}, 8, {smem};"));
        k.emit(format!("st.shared.u64 [{smp}], {key};"));
    }
    k.bar_sync();

    let wp8 = k.reg(PtxType::U32);
    let lp_s8 = k.reg(PtxType::U32);
    let out_base = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wp8}, {wid}, 8, {red_smem};"));
    k.emit(format!("mad.lo.u32 {lp_s8}, {lane}, 8, {red_smem};"));
    k.emit(format!("mul.lo.u32 {out_base}, {t_idx}, {k_top};"));

    let m = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {m}, 0;"));
    let l_m = k.label("tkr_m");
    let l_me = k.label("tkr_me");
    let p_m = k.reg(PtxType::Pred);
    k.emit_label(&l_m);
    k.emit(format!("setp.ge.u32 {p_m}, {m}, {k_top};"));
    k.bra_if(p_m, &l_me);

    let local_best = k.reg(PtxType::U64);
    let local_slot = k.reg(PtxType::U32);
    k.emit(format!("mov.u64 {local_best}, 0;"));
    k.emit(format!("mov.u32 {local_slot}, 4096;"));
    for s in 0..16u32 {
        let slot = k.reg(PtxType::U32);
        let smp = k.reg(PtxType::U32);
        let kv = k.reg(PtxType::U64);
        k.emit(format!("add.u32 {slot}, {tid}, {};", s * 256));
        k.emit(format!("mad.lo.u32 {smp}, {slot}, 8, {smem};"));
        k.emit(format!("ld.shared.u64 {kv}, [{smp}];"));
        let p_gt = k.reg(PtxType::Pred);
        k.emit(format!("setp.gt.u64 {p_gt}, {kv}, {local_best};"));
        k.emit(format!("selp.u64 {local_best}, {kv}, {local_best}, {p_gt};"));
        k.emit(format!("selp.u32 {local_slot}, {slot}, {local_slot}, {p_gt};"));
    }

    let w_key = k.warp_reduce_max_u64(local_best);
    k.emit(format!("@{p_l0} st.shared.u64 [{wp8}], {w_key};"));
    k.bar_sync();

    let bk = k.reg(PtxType::U64);
    k.emit(format!("mov.u64 {bk}, 0;"));
    k.emit(format!("@{p_act8} ld.shared.u64 {bk}, [{lp_s8}];"));
    let g_key = k.warp_reduce_max_u64(bk);
    k.emit(format!("@{p_t0} st.shared.u64 [{red_smem}+64], {g_key};"));
    k.emit(format!("@{p_t0} st.shared.u32 [{red_smem}+72], 4096;"));
    k.bar_sync();

    let win_key = k.reg(PtxType::U64);
    k.emit(format!("ld.shared.u64 {win_key}, [{red_smem}+64];"));
    let p_win_nz = k.reg(PtxType::Pred);
    let p_hit = k.reg(PtxType::Pred);
    let p_mark = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u64 {p_win_nz}, {win_key}, 0;"));
    k.emit(format!("setp.eq.u64 {p_hit}, {local_best}, {win_key};"));
    k.emit(format!("and.pred {p_mark}, {p_win_nz}, {p_hit};"));
    let min_sink = k.reg(PtxType::U32);
    k.emit(format!("@{p_mark} atom.shared.min.u32 {min_sink}, [{red_smem}+72], {local_slot};"));
    k.bar_sync();

    let l_skip_t0 = k.label("tkr_sk_t0");
    k.bra_if_not(p_t0, &l_skip_t0);
    {
        let win_slot = k.reg(PtxType::U32);
        k.emit(format!("ld.shared.u32 {win_slot}, [{red_smem}+72];"));
        let p_clr = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_clr}, {win_slot}, 4096;"));
        let l_sk_clr = k.label("tkr_sk_clr");
        k.bra_if_not(p_clr, &l_sk_clr);
        let z0 = k.reg(PtxType::U64);
        let clr_p = k.reg(PtxType::U32);
        k.emit(format!("mov.u64 {z0}, 0;"));
        k.emit(format!("mad.lo.u32 {clr_p}, {win_slot}, 8, {smem};"));
        k.emit(format!("st.shared.u64 [{clr_p}], {z0};"));
        k.emit_label(&l_sk_clr);

        let (raw_s, raw_id) = k.unpack_score_id_u64(win_key);
        let adj_s = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {adj_s}, {raw_s};"));
        let l_no_cap = k.label("tkr_nocap");
        let p_do_cap = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_do_cap}, {p_win_nz}, {p_cap};"));
        k.bra_if_not(p_do_cap, &l_no_cap);
        {
            let norm_s = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {norm_s}, {raw_s}, {inv_cap};"));
            let th = k.tanh_f32(norm_s);
            k.emit(format!("mul.f32 {adj_s}, {th}, {softcap};"));
        }
        k.emit_label(&l_no_cap);

        let out_s = k.reg(PtxType::F32);
        let out_id = k.reg(PtxType::U32);
        k.emit(format!("selp.f32 {out_s}, {adj_s}, 0fff800000, {p_win_nz};"));
        k.emit(format!("selp.u32 {out_id}, {raw_id}, 0xffffffff, {p_win_nz};"));
        let oel = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {oel}, {out_base}, {m};"));
        let osp = k.addr_add_u32_elem(out_scores, oel, 4);
        let oip = k.addr_add_u32_elem(out_ids, oel, 4);
        k.emit(format!("st.global.f32 [{osp}], {out_s};"));
        k.emit(format!("st.global.u32 [{oip}], {out_id};"));
    }
    k.emit_label(&l_skip_t0);
    k.bar_sync();

    k.emit(format!("add.u32 {m}, {m}, 1;"));
    k.bra(&l_m);
    k.emit_label(&l_me);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}
