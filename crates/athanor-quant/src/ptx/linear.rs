use super::builder::{PtxKernel, PtxModule, PtxReg, PtxTarget, PtxType};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearEpilogue {
    StoreBf16,
    StoreF32,
    GrScatterAdd,
    SharedScaleAdd,
    SwiGluPair,
}

impl LinearEpilogue {
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::StoreBf16 => "bf16",
            Self::StoreF32 => "f32",
            Self::GrScatterAdd => "gr_scatter",
            Self::SharedScaleAdd => "shared_add",
            Self::SwiGluPair => "swiglu",
        }
    }
}

pub fn build_linear_module(target: PtxTarget) -> String {
    let mut m = PtxModule::new(target);

    m.add_kernel("reduce_absmax_bf16", emit_reduce_absmax_bf16);
    m.add_kernel("quantize_bf16_to_fp8", emit_quantize_bf16_to_fp8);
    m.add_kernel("quantize_bf16_to_nvfp4", emit_quantize_bf16_to_nvfp4);
    m.add_kernel("gemv_bf16_t1_bf16", emit_gemv_bf16_t1_bf16);

    for epi in [
        LinearEpilogue::StoreBf16,
        LinearEpilogue::StoreF32,
        LinearEpilogue::GrScatterAdd,
        LinearEpilogue::SharedScaleAdd,
        LinearEpilogue::SwiGluPair,
    ] {
        m.add_kernel(&format!("gemv_fp8_t1_{}", epi.suffix()), |k| emit_gemv_fp8_t1(k, epi));
        m.add_kernel(&format!("linear_fp8_{}", epi.suffix()), |k| emit_linear_fp8(k, epi));
        m.add_kernel(&format!("gemv_nvfp4_t1_{}", epi.suffix()), |k| emit_gemv_nvfp4_t1(k, epi));
        m.add_kernel(&format!("linear_nvfp4_{}", epi.suffix()), |k| emit_linear_nvfp4(k, epi));
    }
    m.add_kernel("linear_nvfp4_4way_t1", emit_linear_nvfp4_4way_t1);
    m.add_kernel("linear_nvfp4_4way_t8", emit_linear_nvfp4_4way_t8);

    m.finish()
}

fn emit_reduce_absmax_bf16(k: &mut PtxKernel) {
    let src = k.param_u64("src");
    let out = k.param_u64("out");
    let n = k.param_u32("n");

    let tid = k.tid_x();
    let cid = k.ctaid_x();
    let ntid = k.ntid_x();
    let stride = k.reg(PtxType::U32);
    let idx = k.reg(PtxType::U32);
    let best = k.reg(PtxType::F32);
    let l_loop = k.label("loop");
    let l_done = k.label("done");
    let p_end = k.reg(PtxType::Pred);

    let ncta = k.nctaid_x();
    k.emit(format!("mul.lo.u32 {stride}, {ntid}, {ncta};"));
    k.emit(format!("mad.lo.u32 {idx}, {cid}, {ntid}, {tid};"));
    k.emit(format!("mov.f32 {best}, 0f00000000;"));

    k.emit_label(&l_loop);
    k.emit(format!("setp.ge.u32 {p_end}, {idx}, {n};"));
    k.bra_if(p_end, &l_done);
    let ptr = k.addr_add_u32_elem(src, idx, 2);
    let raw = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {raw}, [{ptr}];"));
    let f = k.bf16_to_f32(raw);
    let af = k.reg(PtxType::F32);
    k.emit(format!("abs.f32 {af}, {f};"));
    k.emit(format!("max.f32 {best}, {best}, {af};"));
    k.emit(format!("add.u32 {idx}, {idx}, {stride};"));
    k.bra(&l_loop);

    k.emit_label(&l_done);
    let wmax = k.warp_reduce_max_f32(best);
    let lane = k.lane_id(tid);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let bits = k.reg(PtxType::U32);
    let dummy = k.reg(PtxType::U32);
    k.emit(format!("mov.b32 {bits}, {wmax};"));
    k.emit(format!("@{p_l0} atom.global.max.u32 {dummy}, [{out}], {bits};"));
    k.ret();
}

fn emit_quantize_bf16_to_fp8(k: &mut PtxKernel) {
    // One warp per output row (32 threads/warp, block=(128,1,1) -> 4 rows/CTA).
    let src = k.param_u64("src");
    let dst = k.param_u64("dst");
    let scales = k.param_u64("scales");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");
    let permute_hc4 = k.param_u32("permute_hc4");

    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();
    let dst_row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {dst_row}, {cid}, 4, {wid};"));
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {dst_row}, {rows};"));
    let l_exit = k.label("exit");
    k.bra_if(p_oob, &l_exit);

    // Source row mapping: if permute_hc4 != 0, dst_row = d * 4 + s => src_row = s * (rows/4) + d.
    let src_row = k.reg(PtxType::U32);
    let p_perm = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_perm}, {permute_hc4}, 0;"));
    let s_lane = k.reg(PtxType::U32);
    let d_idx = k.reg(PtxType::U32);
    let h_dim = k.reg(PtxType::U32);
    let p_src_perm = k.reg(PtxType::U32);
    k.emit(format!("and.b32 {s_lane}, {dst_row}, 3;"));
    k.emit(format!("shr.u32 {d_idx}, {dst_row}, 2;"));
    k.emit(format!("shr.u32 {h_dim}, {rows}, 2;"));
    k.emit(format!("mad.lo.u32 {p_src_perm}, {s_lane}, {h_dim}, {d_idx};"));
    k.emit(format!("selp.u32 {src_row}, {p_src_perm}, {dst_row}, {p_perm};"));

    let row_elems = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_elems}, {src_row}, {cols};"));
    let src_base = k.reg(PtxType::U64);
    k.emit(format!("shl.b64 {row_elems}, {row_elems}, 1;"));
    k.emit(format!("add.u64 {src_base}, {src}, {row_elems};"));

    // Pass 1: row amax.
    let c = k.reg(PtxType::U32);
    let amax = k.reg(PtxType::F32);
    let l_max = k.label("max");
    let l_max_end = k.label("max_end");
    let p_c = k.reg(PtxType::Pred);
    k.emit(format!("shl.b32 {c}, {lane}, 1;"));
    k.emit(format!("mov.f32 {amax}, 0f00000000;"));
    k.emit_label(&l_max);
    k.emit(format!("setp.ge.u32 {p_c}, {c}, {cols};"));
    k.bra_if(p_c, &l_max_end);
    let ptr = k.addr_add_u32_elem(src_base, c, 2);
    let pair = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {pair}, [{ptr}];"));
    let (f0, f1) = k.bf16x2_to_f32_pair(pair);
    let af0 = k.reg(PtxType::F32);
    let af1 = k.reg(PtxType::F32);
    k.emit(format!("abs.f32 {af0}, {f0};"));
    k.emit(format!("abs.f32 {af1}, {f1};"));
    k.emit(format!("max.f32 {amax}, {amax}, {af0};"));
    k.emit(format!("max.f32 {amax}, {amax}, {af1};"));
    k.emit(format!("add.u32 {c}, {c}, 64;"));
    k.bra(&l_max);
    k.emit_label(&l_max_end);

    let rmax = k.warp_reduce_max_f32(amax);
    let scale = k.reg(PtxType::F32);
    let inv_scale = k.reg(PtxType::F32);
    let p_zero = k.reg(PtxType::Pred);
    k.emit(format!("max.f32 {rmax}, {rmax}, 0f358637bd;")); // 1e-6 floor
    k.emit(format!("div.rn.f32 {scale}, {rmax}, 0f43e00000;")); // / 448.0
    k.emit(format!("div.rn.f32 {inv_scale}, 0f43e00000, {rmax};"));
    let _ = p_zero;

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let sc_ptr = k.addr_add_u32_elem(scales, dst_row, 4);
    k.emit(format!("@{p_l0} st.global.f32 [{sc_ptr}], {scale};"));

    // Pass 2: quantize and store packed FP8 pairs.
    let dst_row_off = k.reg(PtxType::U64);
    let dst_base = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {dst_row_off}, {dst_row}, {cols};"));
    k.emit(format!("add.u64 {dst_base}, {dst}, {dst_row_off};"));

    let l_q = k.label("q");
    let l_q_end = k.label("q_end");
    k.emit(format!("shl.b32 {c}, {lane}, 1;"));
    k.emit_label(&l_q);
    k.emit(format!("setp.ge.u32 {p_c}, {c}, {cols};"));
    k.bra_if(p_c, &l_q_end);
    let sp = k.addr_add_u32_elem(src_base, c, 2);
    let dp = k.addr_add_u32_elem(dst_base, c, 1);
    let raw32 = k.reg(PtxType::B32);
    k.emit(format!("ld.global.nc.b32 {raw32}, [{sp}];"));
    let (v0, v1) = k.bf16x2_to_f32_pair(raw32);
    let sv0 = k.reg(PtxType::F32);
    let sv1 = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {sv0}, {v0}, {inv_scale};"));
    k.emit(format!("mul.f32 {sv1}, {v1}, {inv_scale};"));
    let fp8x2 = k.f32_pair_to_e4m3_b16(sv0, sv1);
    k.emit(format!("st.global.b16 [{dp}], {fp8x2};"));
    k.emit(format!("add.u32 {c}, {c}, 64;"));
    k.bra(&l_q);
    k.emit_label(&l_q_end);

    k.emit_label(&l_exit);
    k.ret();
}

fn emit_quantize_bf16_to_nvfp4(k: &mut PtxKernel) {
    // 1 thread per 16-element NVFP4 block, with optional online H_16 Hadamard + MSE scale search.
    let src = k.param_u64("src");
    let dst_packed = k.param_u64("dst_packed");
    let dst_scales = k.param_u64("dst_scales");
    let scale2_ptr = k.param_u64("scale2_ptr");
    let rows = k.param_u32("rows");
    let cols = k.param_u32("cols");
    let use_hadamard = k.param_u32("use_hadamard");
    let permute_hc4 = k.param_u32("permute_hc4");

    let tid = k.tid_x();
    let ntid = k.ntid_x();
    let cid = k.ctaid_x();
    let blk_global = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {blk_global}, {cid}, {ntid}, {tid};"));

    let blocks_per_row = k.reg(PtxType::U32);
    let total_blocks = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {blocks_per_row}, {cols}, 4;"));
    k.emit(format!("mul.lo.u32 {total_blocks}, {rows}, {blocks_per_row};"));
    let p_oob = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_oob}, {blk_global}, {total_blocks};"));
    let l_exit = k.label("exit");
    k.bra_if(p_oob, &l_exit);

    let dst_row = k.reg(PtxType::U32);
    let blk_in_row = k.reg(PtxType::U32);
    k.emit(format!("div.u32 {dst_row}, {blk_global}, {blocks_per_row};"));
    k.emit(format!("rem.u32 {blk_in_row}, {blk_global}, {blocks_per_row};"));

    // Handle optional HC 4-stream row permute.
    let src_row = k.reg(PtxType::U32);
    let p_perm = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_perm}, {permute_hc4}, 0;"));
    let s_lane = k.reg(PtxType::U32);
    let d_idx = k.reg(PtxType::U32);
    let h_dim = k.reg(PtxType::U32);
    let p_src_perm = k.reg(PtxType::U32);
    k.emit(format!("and.b32 {s_lane}, {dst_row}, 3;"));
    k.emit(format!("shr.u32 {d_idx}, {dst_row}, 2;"));
    k.emit(format!("shr.u32 {h_dim}, {rows}, 2;"));
    k.emit(format!("mad.lo.u32 {p_src_perm}, {s_lane}, {h_dim}, {d_idx};"));
    k.emit(format!("selp.u32 {src_row}, {p_src_perm}, {dst_row}, {p_perm};"));

    let src_off_elems = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {src_off_elems}, {src_row}, {cols}, 0;"));
    let col_start = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {col_start}, {blk_in_row}, 4;"));
    k.emit(format!("add.u32 {src_off_elems}, {src_off_elems}, {col_start};"));
    let sptr0 = k.addr_add_u32_elem(src, src_off_elems, 2);
    let k16 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k16}, 8;"));
    let sptr1 = k.addr_add_u32_elem(sptr0, k16, 2);
    let w_lo = k.ld_global_nc_v4_b32(sptr0);
    let w_hi = k.ld_global_nc_v4_b32(sptr1);

    let mut vals = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
    for i in 0..4 {
        let (a, b) = k.bf16x2_to_f32_pair(w_lo[i]);
        vals[i * 2] = a;
        vals[i * 2 + 1] = b;
        let (c, d) = k.bf16x2_to_f32_pair(w_hi[i]);
        vals[8 + i * 2] = c;
        vals[8 + i * 2 + 1] = d;
    }

    let p_had = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_had}, {use_hadamard}, 0;"));
    let l_skip_had = k.label("no_had");
    k.bra_if_not(p_had, &l_skip_had);
    let mut had_vals = vals;
    k.hadamard16_f32(&mut had_vals);
    for (dst_r, &src_r) in vals.iter_mut().zip(had_vals.iter()) {
        k.emit(format!("mov.f32 {dst_r}, {src_r};"));
    }
    k.emit_label(&l_skip_had);

    let sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc2}, [{scale2_ptr}];"));
    let blk_amax = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {blk_amax}, 0f00000000;"));
    for &v in &vals {
        let av = k.reg(PtxType::F32);
        k.emit(format!("abs.f32 {av}, {v};"));
        k.emit(format!("max.f32 {blk_amax}, {blk_amax}, {av};"));
    }
    let denom = k.reg(PtxType::F32);
    let raw_bs = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {denom}, {sc2}, 0f40c00000;")); // 6.0 * scale2
    k.emit(format!("div.rn.f32 {raw_bs}, {blk_amax}, {denom};"));
    k.emit(format!("max.f32 {raw_bs}, {raw_bs}, 0f3b000000;")); // >= min positive E4M3 subnormal

    // Quantize candidate scale to positive E4M3 and search {-1, 0, +1} ULPs for minimum block MSE.
    let zero_f = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {zero_f}, 0f00000000;"));
    let bs_b16 = k.f32_pair_to_e4m3_b16(raw_bs, zero_f);
    let z16 = k.reg(PtxType::B16);
    let b32_pk = k.reg(PtxType::B32);
    let base_code = k.reg(PtxType::U32);
    k.emit(format!("mov.b16 {z16}, 0;"));
    k.emit(format!("mov.b32 {b32_pk}, {{{bs_b16}, {z16}}};"));
    k.emit(format!("mov.b32 {base_code}, {b32_pk};"));
    k.emit(format!("and.b32 {base_code}, {base_code}, 0x7e;"));
    k.emit(format!("max.u32 {base_code}, {base_code}, 1;"));

    let best_err = k.reg(PtxType::F32);
    let best_code = k.reg(PtxType::U32);
    k.emit(format!("mov.f32 {best_err}, 0f7f7fffff;"));
    k.emit(format!("mov.u32 {best_code}, {base_code};"));

    for delta in [-1i32, 0i32, 1i32] {
        let cand = k.reg(PtxType::U32);
        match delta {
            -1 => {
                let p_gt1 = k.reg(PtxType::Pred);
                let sub = k.reg(PtxType::U32);
                k.emit(format!("setp.gt.u32 {p_gt1}, {base_code}, 1;"));
                k.emit(format!("sub.u32 {sub}, {base_code}, 1;"));
                k.emit(format!("selp.u32 {cand}, {sub}, 1, {p_gt1};"));
            }
            0 => k.emit(format!("mov.u32 {cand}, {base_code};")),
            _ => {
                let add = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {add}, {base_code}, 1;"));
                k.emit(format!("min.u32 {cand}, {add}, 0x7e;"));
            }
        }
        let s_f = k.e4m3_to_f32_exact(cand);
        let eff_s = k.reg(PtxType::F32);
        let inv_s = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {eff_s}, {s_f}, {sc2};"));
        k.emit(format!("div.rn.f32 {inv_s}, 0f3f800000, {eff_s};"));
        let err = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {err}, 0f00000000;"));
        for pair_idx in 0..8 {
            let v0 = vals[pair_idx * 2];
            let v1 = vals[pair_idx * 2 + 1];
            let q0 = k.reg(PtxType::F32);
            let q1 = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {q0}, {v0}, {inv_s};"));
            k.emit(format!("mul.f32 {q1}, {v1}, {inv_s};"));
            let qb = k.f32_pair_to_e2m1_b8(q0, q1);
            let pair_h2 = k.e2m1x2_b8_to_f16x2(qb);
            let (dq0, dq1) = k.f16x2_to_f32_pair(pair_h2);
            let r0 = k.reg(PtxType::F32);
            let r1 = k.reg(PtxType::F32);
            let d0 = k.reg(PtxType::F32);
            let d1 = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {r0}, {dq0}, {eff_s};"));
            k.emit(format!("mul.f32 {r1}, {dq1}, {eff_s};"));
            k.emit(format!("sub.f32 {d0}, {r0}, {v0};"));
            k.emit(format!("sub.f32 {d1}, {r1}, {v1};"));
            k.emit(format!("fma.rn.f32 {err}, {d0}, {d0}, {err};"));
            k.emit(format!("fma.rn.f32 {err}, {d1}, {d1}, {err};"));
        }
        let p_bet = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.f32 {p_bet}, {err}, {best_err};"));
        k.emit(format!("selp.f32 {best_err}, {err}, {best_err}, {p_bet};"));
        k.emit(format!("selp.u32 {best_code}, {cand}, {best_code}, {p_bet};"));
    }

    // Store final best_code scale and pack all 16 E2M1 nibbles into 8 bytes (u64).
    let final_s = k.e4m3_to_f32_exact(best_code);
    let final_eff = k.reg(PtxType::F32);
    let final_inv = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {final_eff}, {final_s}, {sc2};"));
    k.emit(format!("div.rn.f32 {final_inv}, 0f3f800000, {final_eff};"));

    let mut b_regs = [PtxReg { id: 0, ty: PtxType::B8 }; 8];
    for i in 0..8 {
        let q0 = k.reg(PtxType::F32);
        let q1 = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {q0}, {}, {final_inv};", vals[i * 2]));
        k.emit(format!("mul.f32 {q1}, {}, {final_inv};", vals[i * 2 + 1]));
        b_regs[i] = k.f32_pair_to_e2m1_b8(q0, q1);
    }
    let w0 = k.reg(PtxType::B32);
    let w1 = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {w0}, {{{}, {}, {}, {}}};", b_regs[0], b_regs[1], b_regs[2], b_regs[3]));
    k.emit(format!("mov.b32 {w1}, {{{}, {}, {}, {}}};", b_regs[4], b_regs[5], b_regs[6], b_regs[7]));

    let dst_blk = k.addr_add_u32_elem(dst_packed, blk_global, 8);
    k.emit(format!("st.global.v2.b32 [{dst_blk}], {{{w0}, {w1}}};"));

    let sc_ptr = k.addr_add_u32_elem(dst_scales, blk_global, 1);
    let sc_b8 = k.reg(PtxType::U16);
    k.emit(format!("cvt.u16.u32 {sc_b8}, {best_code};"));
    k.emit(format!("st.global.u8 [{sc_ptr}], {sc_b8};"));

    k.emit_label(&l_exit);
    k.ret();
}

fn emit_gemv_bf16_t1_bf16(k: &mut PtxKernel) {
    // BF16 T=1 streaming GEMV reference kernel (4 warps/CTA, 2 rows/warp = 8 rows/CTA).
    let x = k.param_u64("x");
    let w = k.param_u64("w");
    let y = k.param_u64("y");
    let n = k.param_u32("n");
    let cols = k.param_u32("cols");

    let smem = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    // Load X into dynamic shared memory as f32.
    let c = k.reg(PtxType::U32);
    let l_lx = k.label("lx");
    let l_lx_end = k.label("lx_end");
    let p_lx = k.reg(PtxType::Pred);
    k.emit(format!("mov.u32 {c}, {tid};"));
    k.emit_label(&l_lx);
    k.emit(format!("setp.ge.u32 {p_lx}, {c}, {cols};"));
    k.bra_if(p_lx, &l_lx_end);
    let xp = k.addr_add_u32_elem(x, c, 2);
    let xr = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xr}, [{xp}];"));
    let xf = k.bf16_to_f32(xr);
    let s_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {s_off}, {c}, 4, {smem};"));
    k.emit(format!("st.shared.f32 [{s_off}], {xf};"));
    k.emit(format!("add.u32 {c}, {c}, 128;"));
    k.bra(&l_lx);
    k.emit_label(&l_lx_end);
    k.bar_sync();

    let base_row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {base_row}, {cid}, 8, 0;"));
    let w2 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w2}, {wid}, 1;"));
    k.emit(format!("add.u32 {base_row}, {base_row}, {w2};"));
    let r0 = base_row;
    let r1 = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {r1}, {r0}, 1;"));
    let p_r0 = k.reg(PtxType::Pred);
    let p_r1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_r0}, {r0}, {n};"));
    k.emit(format!("setp.lt.u32 {p_r1}, {r1}, {n};"));

    let off0 = k.reg(PtxType::U64);
    let off1 = k.reg(PtxType::U64);
    let ptr0 = k.reg(PtxType::U64);
    let ptr1 = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {off0}, {r0}, {cols};"));
    k.emit(format!("shl.b64 {off0}, {off0}, 1;"));
    k.emit(format!("add.u64 {ptr0}, {w}, {off0};"));
    k.emit(format!("mul.wide.u32 {off1}, {r1}, {cols};"));
    k.emit(format!("shl.b64 {off1}, {off1}, 1;"));
    k.emit(format!("add.u64 {ptr1}, {w}, {off1};"));

    let acc0 = k.reg(PtxType::F32);
    let acc1 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc0}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc1}, 0f00000000;"));

    let k_idx = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {k_idx}, {lane}, 3;"));
    let l_k = k.label("k");
    let l_k_end = k.label("k_end");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_k);
    k.emit(format!("setp.ge.u32 {p_k}, {k_idx}, {cols};"));
    k.bra_if(p_k, &l_k_end);

    let sx_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sx_off}, {k_idx}, 4, {smem};"));
    let x_vec0 = k.reg(PtxType::F32);
    let x_vec1 = k.reg(PtxType::F32);
    let x_vec2 = k.reg(PtxType::F32);
    let x_vec3 = k.reg(PtxType::F32);
    let x_vec4 = k.reg(PtxType::F32);
    let x_vec5 = k.reg(PtxType::F32);
    let x_vec6 = k.reg(PtxType::F32);
    let x_vec7 = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.v4.f32 {{{x_vec0}, {x_vec1}, {x_vec2}, {x_vec3}}}, [{sx_off}];"));
    k.emit(format!("ld.shared.v4.f32 {{{x_vec4}, {x_vec5}, {x_vec6}, {x_vec7}}}, [{sx_off}+16];"));
    let xs = [x_vec0, x_vec1, x_vec2, x_vec3, x_vec4, x_vec5, x_vec6, x_vec7];

    let wp0 = k.addr_add_u32_elem(ptr0, k_idx, 2);
    let wp1 = k.addr_add_u32_elem(ptr1, k_idx, 2);
    let l_skip0 = k.label("skip0");
    k.bra_if_not(p_r0, &l_skip0);
    let v0 = k.ld_global_nc_v4_stream(wp0, pol);
    for (j, xv) in xs.chunks(2).enumerate() {
        let (f0, f1) = k.bf16x2_to_f32_pair(v0[j]);
        k.emit(format!("fma.rn.f32 {acc0}, {f0}, {}, {acc0};", xv[0]));
        k.emit(format!("fma.rn.f32 {acc0}, {f1}, {}, {acc0};", xv[1]));
    }
    k.emit_label(&l_skip0);

    let l_skip1 = k.label("skip1");
    k.bra_if_not(p_r1, &l_skip1);
    let v1 = k.ld_global_nc_v4_stream(wp1, pol);
    for (j, xv) in xs.chunks(2).enumerate() {
        let (f0, f1) = k.bf16x2_to_f32_pair(v1[j]);
        k.emit(format!("fma.rn.f32 {acc1}, {f0}, {}, {acc1};", xv[0]));
        k.emit(format!("fma.rn.f32 {acc1}, {f1}, {}, {acc1};", xv[1]));
    }
    k.emit_label(&l_skip1);

    k.emit(format!("add.u32 {k_idx}, {k_idx}, 256;"));
    k.bra(&l_k);
    k.emit_label(&l_k_end);

    let sum0 = k.warp_reduce_sum_f32(acc0);
    let sum1 = k.warp_reduce_sum_f32(acc1);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let p_w0 = k.reg(PtxType::Pred);
    let p_w1 = k.reg(PtxType::Pred);
    k.emit(format!("and.pred {p_w0}, {p_r0}, {p_l0};"));
    k.emit(format!("and.pred {p_w1}, {p_r1}, {p_l0};"));
    let bf0 = k.f32_to_bf16(sum0);
    let bf1 = k.f32_to_bf16(sum1);
    let yp0 = k.addr_add_u32_elem(y, r0, 2);
    let yp1 = k.addr_add_u32_elem(y, r1, 2);
    k.emit(format!("@{p_w0} st.global.b16 [{yp0}], {bf0};"));
    k.emit(format!("@{p_w1} st.global.b16 [{yp1}], {bf1};"));
    k.ret();
}

fn emit_linear_epilogue_store(
    k: &mut PtxKernel,
    epi: LinearEpilogue,
    p_write: PtxReg,
    t_idx: PtxReg,
    row: PtxReg,
    rows_total: PtxReg,
    val_f32: PtxReg,
    out_ptr: PtxReg,
    aux_ptr: PtxReg,
    x_streams_ptr: PtxReg,
) {
    let l_skip = k.label("ep_skip");
    k.bra_if_not(p_write, &l_skip);
    match epi {
        LinearEpilogue::StoreBf16 => {
            let elem = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {elem}, {t_idx}, {rows_total}, {row};"));
            let dst = k.addr_add_u32_elem(out_ptr, elem, 2);
            let bf = k.f32_to_bf16(val_f32);
            k.emit(format!("st.global.b16 [{dst}], {bf};"));
        }
        LinearEpilogue::StoreF32 => {
            let elem = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {elem}, {t_idx}, {rows_total}, {row};"));
            let dst = k.addr_add_u32_elem(out_ptr, elem, 4);
            k.emit(format!("st.global.f32 [{dst}], {val_f32};"));
        }
        LinearEpilogue::GrScatterAdd => {
            // aux_ptr = inj[T, 4] f32; x_streams_ptr = R[T, 4, N] bf16.
            let inj_base = k.addr_add_u32_elem(aux_ptr, t_idx, 16);
            let i0 = k.reg(PtxType::F32);
            let i1 = k.reg(PtxType::F32);
            let i2 = k.reg(PtxType::F32);
            let i3 = k.reg(PtxType::F32);
            k.emit(format!("ld.global.nc.v4.f32 {{{i0}, {i1}, {i2}, {i3}}}, [{inj_base}];"));
            let t4 = k.reg(PtxType::U32);
            k.emit(format!("shl.b32 {t4}, {t_idx}, 2;"));
            for (s, &inj_s) in [i0, i1, i2, i3].iter().enumerate() {
                let s_idx = k.reg(PtxType::U32);
                let elem = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {s_idx}, {t4}, {s};"));
                k.emit(format!("mad.lo.u32 {elem}, {s_idx}, {rows_total}, {row};"));
                let xp = k.addr_add_u32_elem(x_streams_ptr, elem, 2);
                let cur_raw = k.reg(PtxType::U16);
                k.emit(format!("ld.global.u16 {cur_raw}, [{xp}];"));
                let cur = k.bf16_to_f32(cur_raw);
                let next = k.reg(PtxType::F32);
                k.emit(format!("fma.rn.f32 {next}, {inj_s}, {val_f32}, {cur};"));
                let bf = k.f32_to_bf16(next);
                k.emit(format!("st.global.b16 [{xp}], {bf};"));
            }
        }
        LinearEpilogue::SharedScaleAdd => {
            // aux_ptr = sig[T] f32; out_ptr = y_total[T, N] bf16 (accumulates in-place).
            let sp = k.addr_add_u32_elem(aux_ptr, t_idx, 4);
            let sig = k.reg(PtxType::F32);
            k.emit(format!("ld.global.nc.f32 {sig}, [{sp}];"));
            let elem = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {elem}, {t_idx}, {rows_total}, {row};"));
            let dp = k.addr_add_u32_elem(out_ptr, elem, 2);
            let cur_u16 = k.reg(PtxType::U16);
            k.emit(format!("ld.global.u16 {cur_u16}, [{dp}];"));
            let cur_f = k.bf16_to_f32(cur_u16);
            let next = k.reg(PtxType::F32);
            k.emit(format!("fma.rn.f32 {next}, {sig}, {val_f32}, {cur_f};"));
            let bf = k.f32_to_bf16(next);
            k.emit(format!("st.global.b16 [{dp}], {bf};"));
        }
        LinearEpilogue::SwiGluPair => {
            // Overridden inline where gate and up are paired cleanly.
        }
    }
    k.emit_label(&l_skip);
}

fn emit_gemv_fp8_t1(k: &mut PtxKernel, epi: LinearEpilogue) {
    // Dynamic SMEM: K * 4 bytes holding X as F32. 4 warps/CTA, 2 rows/warp (or gate+up for SwiGlu).
    let x = k.param_u64("x");
    let w = k.param_u64("w");
    let scales = k.param_u64("scales");
    let out = k.param_u64("out");
    let aux = k.param_u64("aux");
    let x_streams = k.param_u64("x_streams");
    let n = k.param_u32("n");
    let cols = k.param_u32("cols");

    let smem = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    let c = k.reg(PtxType::U32);
    k.pdl_wait();
    let l_lx = k.label("lx");
    let l_lx_end = k.label("lx_end");
    let p_lx = k.reg(PtxType::Pred);
    k.emit(format!("mov.u32 {c}, {tid};"));
    k.emit_label(&l_lx);
    k.emit(format!("setp.ge.u32 {p_lx}, {c}, {cols};"));
    k.bra_if(p_lx, &l_lx_end);
    let xp = k.addr_add_u32_elem(x, c, 2);
    let xr = k.reg(PtxType::U16);
    k.emit(format!("ld.global.nc.u16 {xr}, [{xp}];"));
    let xf = k.bf16_to_f32(xr);
    let s_off = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {s_off}, {c}, 4, {smem};"));
    k.emit(format!("st.shared.f32 [{s_off}], {xf};"));
    k.emit(format!("add.u32 {c}, {c}, 128;"));
    k.bra(&l_lx);
    k.emit_label(&l_lx_end);
    k.bar_sync();

    let r0 = k.reg(PtxType::U32);
    let r1 = k.reg(PtxType::U32);
    if epi == LinearEpilogue::SwiGluPair {
        // Each warp handles row `d` (gate at row `d`, up at row `d + n`).
        k.emit(format!("mad.lo.u32 {r0}, {cid}, 4, {wid};"));
        k.emit(format!("add.u32 {r1}, {r0}, {n};"));
    } else {
        let w2 = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {w2}, {wid}, 1;"));
        k.emit(format!("mad.lo.u32 {r0}, {cid}, 8, {w2};"));
        k.emit(format!("add.u32 {r1}, {r0}, 1;"));
    }

    let limit = if epi == LinearEpilogue::SwiGluPair {
        let two_n = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {two_n}, {n}, 1;"));
        two_n
    } else {
        n
    };
    let p_r0 = k.reg(PtxType::Pred);
    let p_r1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_r0}, {r0}, {n};"));
    k.emit(format!("setp.lt.u32 {p_r1}, {r1}, {limit};"));

    let off0 = k.reg(PtxType::U64);
    let off1 = k.reg(PtxType::U64);
    let base0 = k.reg(PtxType::U64);
    let base1 = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {off0}, {r0}, {cols};"));
    k.emit(format!("add.u64 {base0}, {w}, {off0};"));
    k.emit(format!("mul.wide.u32 {off1}, {r1}, {cols};"));
    k.emit(format!("add.u64 {base1}, {w}, {off1};"));

    let acc0 = k.reg(PtxType::F32);
    let acc1 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc0}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc1}, 0f00000000;"));

    let k_idx = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {k_idx}, {lane}, 4;"));
    let l_k = k.label("k");
    let l_k_end = k.label("k_end");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_k);
    k.emit(format!("setp.ge.u32 {p_k}, {k_idx}, {cols};"));
    k.bra_if(p_k, &l_k_end);

    let sx_base = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sx_base}, {k_idx}, 4, {smem};"));
    let mut xs = Vec::with_capacity(16);
    for blk in 0..4 {
        let a = k.reg(PtxType::F32);
        let b = k.reg(PtxType::F32);
        let cc = k.reg(PtxType::F32);
        let d = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.v4.f32 {{{a}, {b}, {cc}, {d}}}, [{sx_base}+{}];", blk * 16));
        xs.extend_from_slice(&[a, b, cc, d]);
    }

    let wp0 = k.addr_add_u32_elem(base0, k_idx, 1);
    let wp1 = k.addr_add_u32_elem(base1, k_idx, 1);
    let l_s0 = k.label("s0");
    k.bra_if_not(p_r0, &l_s0);
    let v0 = k.ld_global_nc_v4_stream(wp0, pol);
    for (j, word) in v0.iter().enumerate() {
        let fs = k.e4m3x4_to_f32x4(*word);
        for sub in 0..4 {
            k.emit(format!("fma.rn.f32 {acc0}, {}, {}, {acc0};", fs[sub], xs[j * 4 + sub]));
        }
    }
    k.emit_label(&l_s0);

    let l_s1 = k.label("s1");
    k.bra_if_not(p_r1, &l_s1);
    let v1 = k.ld_global_nc_v4_stream(wp1, pol);
    for (j, word) in v1.iter().enumerate() {
        let fs = k.e4m3x4_to_f32x4(*word);
        for sub in 0..4 {
            k.emit(format!("fma.rn.f32 {acc1}, {}, {}, {acc1};", fs[sub], xs[j * 4 + sub]));
        }
    }
    k.emit_label(&l_s1);

    k.emit(format!("add.u32 {k_idx}, {k_idx}, 512;"));
    k.bra(&l_k);
    k.emit_label(&l_k_end);

    let red0 = k.warp_reduce_sum_f32(acc0);
    let red1 = k.warp_reduce_sum_f32(acc1);
    let sc0 = k.reg(PtxType::F32);
    let sc1 = k.reg(PtxType::F32);
    let sp0 = k.addr_add_u32_elem(scales, r0, 4);
    let sp1 = k.addr_add_u32_elem(scales, r1, 4);
    k.emit(format!("@{p_r0} ld.global.nc.f32 {sc0}, [{sp0}];"));
    k.emit(format!("@{p_r1} ld.global.nc.f32 {sc1}, [{sp1}];"));
    k.emit(format!("mul.f32 {red0}, {red0}, {sc0};"));
    k.emit(format!("mul.f32 {red1}, {red1}, {sc1};"));

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let t_zero = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t_zero}, 0;"));

    if epi == LinearEpilogue::SwiGluPair {
        let p_w = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_w}, {p_r0}, {p_l0};"));
        let g_silu = k.silu_f32(red0);
        let sw = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {sw}, {g_silu}, {red1};"));
        let bf = k.f32_to_bf16(sw);
        let dp = k.addr_add_u32_elem(out, r0, 2);
        k.emit(format!("@{p_w} st.global.b16 [{dp}], {bf};"));
    } else {
        let p_w0 = k.reg(PtxType::Pred);
        let p_w1 = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_w0}, {p_r0}, {p_l0};"));
        k.emit(format!("and.pred {p_w1}, {p_r1}, {p_l0};"));
        emit_linear_epilogue_store(k, epi, p_w0, t_zero, r0, n, red0, out, aux, x_streams);
        emit_linear_epilogue_store(k, epi, p_w1, t_zero, r1, n, red1, out, aux, x_streams);
    }
    k.pdl_launch_dependents();
    k.ret();
}

fn emit_linear_fp8(k: &mut PtxKernel, epi: LinearEpilogue) {
    // K_SLICE = 512, T_CHUNK = 8 (`16384 B` static SMEM storing F32 [T_CHUNK][512]).
    const T_CHUNK: usize = 8;
    const K_SLICE: usize = 512;

    let x = k.param_u64("x");
    let w = k.param_u64("w");
    let scales = k.param_u64("scales");
    let out = k.param_u64("out");
    let aux = k.param_u64("aux");
    let x_streams = k.param_u64("x_streams");
    let t_total = k.param_u32("t_total");
    let n = k.param_u32("n");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(T_CHUNK * K_SLICE * 4);
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();

    let t0 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {T_CHUNK};"));
    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_total}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {T_CHUNK};"));

    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid_x}, 4, {wid};"));
    let p_row = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row}, {row}, {n};"));

    let row_off = k.reg(PtxType::U64);
    let w_row = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {row_off}, {row}, {cols};"));
    k.emit(format!("add.u64 {w_row}, {w}, {row_off};"));

    let row_up = k.reg(PtxType::U32);
    let w_up_row = k.reg(PtxType::U64);
    if epi == LinearEpilogue::SwiGluPair {
        k.emit(format!("add.u32 {row_up}, {row}, {n};"));
        let up_off = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {up_off}, {row_up}, {cols};"));
        k.emit(format!("add.u64 {w_up_row}, {w}, {up_off};"));
    }

    let acc = k.reg_array(PtxType::F32, T_CHUNK);
    for &a in &acc {
        k.emit(format!("mov.f32 {a}, 0f00000000;"));
    }
    let acc_up = if epi == LinearEpilogue::SwiGluPair {
        let arr = k.reg_array(PtxType::F32, T_CHUNK);
        for &a in &arr {
            k.emit(format!("mov.f32 {a}, 0f00000000;"));
        }
        arr
    } else {
        Vec::new()
    };

    k.pdl_wait();
    let k0 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k0}, 0;"));
    let l_ks = k.label("ks");
    let l_ks_end = k.label("ks_end");
    let p_ks = k.reg(PtxType::Pred);
    k.emit_label(&l_ks);
    k.emit(format!("setp.ge.u32 {p_ks}, {k0}, {cols};"));
    k.bra_if(p_ks, &l_ks_end);

    // Cooperative v4.b32 load of X[t0..t0+t_cnt, k0..k0+512] into smem[0..t_cnt, 0..512] as f32.
    let vec_idx = k.reg(PtxType::U32);
    let total_vecs = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {total_vecs}, {t_cnt}, 6;"));
    k.emit(format!("mov.u32 {vec_idx}, {tid};"));
    let l_load = k.label("ldx");
    let l_load_end = k.label("ldx_end");
    let p_ld = k.reg(PtxType::Pred);
    k.emit_label(&l_load);
    k.emit(format!("setp.ge.u32 {p_ld}, {vec_idx}, {total_vecs};"));
    k.bra_if(p_ld, &l_load_end);

    let lt = k.reg(PtxType::U32);
    let lk6 = k.reg(PtxType::U32);
    let lk = k.reg(PtxType::U32);
    let gk = k.reg(PtxType::U32);
    let gk_end = k.reg(PtxType::U32);
    let gt = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {lt}, {vec_idx}, 6;"));
    k.emit(format!("and.b32 {lk6}, {vec_idx}, 63;"));
    k.emit(format!("shl.b32 {lk}, {lk6}, 3;"));
    k.emit(format!("add.u32 {gk}, {k0}, {lk};"));
    k.emit(format!("add.u32 {gk_end}, {gk}, 8;"));
    k.emit(format!("add.u32 {gt}, {t0}, {lt};"));

    let mut f_vals = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
    for fv in &mut f_vals {
        *fv = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {fv}, 0f00000000;"));
    }

    let p_full8 = k.reg(PtxType::Pred);
    k.emit(format!("setp.le.u32 {p_full8}, {gk_end}, {cols};"));
    let l_not_full = k.label("nf");
    let l_loaded = k.label("lddone");
    k.bra_if_not(p_full8, &l_not_full);
    let g_elem = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {g_elem}, {gt}, {cols}, {gk};"));
    let xp = k.addr_add_u32_elem(x, g_elem, 2);
    let x_vec = k.ld_global_nc_v4_b32(xp);
    for (i, w_b32) in x_vec.into_iter().enumerate() {
        let (fa, fb) = k.bf16x2_to_f32_pair(w_b32);
        k.emit(format!("mov.f32 {}, {fa};", f_vals[i * 2]));
        k.emit(format!("mov.f32 {}, {fb};", f_vals[i * 2 + 1]));
    }
    k.bra(&l_loaded);

    k.emit_label(&l_not_full);
    for j in 0..8u32 {
        let gk_j = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gk_j}, {gk}, {j};"));
        let p_in = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_in}, {gk_j}, {cols};"));
        let l_sk_j = k.label("skj");
        k.bra_if_not(p_in, &l_sk_j);
        let ge_j = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {ge_j}, {gt}, {cols}, {gk_j};"));
        let xp_j = k.addr_add_u32_elem(x, ge_j, 2);
        let raw_j = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {raw_j}, [{xp_j}];"));
        let fv_j = k.bf16_to_f32(raw_j);
        k.emit(format!("mov.f32 {}, {fv_j};", f_vals[j as usize]));
        k.emit_label(&l_sk_j);
    }

    k.emit_label(&l_loaded);
    let soff = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {soff}, {vec_idx}, 5;"));
    k.emit(format!("add.u32 {soff}, {soff}, {smem};"));
    k.emit(format!(
        "st.shared.v4.f32 [{soff}], {{{}, {}, {}, {}}};",
        f_vals[0], f_vals[1], f_vals[2], f_vals[3]
    ));
    k.emit(format!(
        "st.shared.v4.f32 [{soff}+16], {{{}, {}, {}, {}}};",
        f_vals[4], f_vals[5], f_vals[6], f_vals[7]
    ));

    k.emit(format!("add.u32 {vec_idx}, {vec_idx}, 128;"));
    k.bra(&l_load);
    k.emit_label(&l_load_end);
    k.bar_sync();

    let gk_lane = k.reg(PtxType::U32);
    let lk_lane = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lk_lane}, {lane}, 4;"));
    k.emit(format!("add.u32 {gk_lane}, {k0}, {lk_lane};"));
    let p_k_valid = k.reg(PtxType::Pred);
    let p_active = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_k_valid}, {gk_lane}, {cols};"));
    k.emit(format!("and.pred {p_active}, {p_row}, {p_k_valid};"));

    let l_skip_w = k.label("skipw");
    k.bra_if_not(p_active, &l_skip_w);
    {
        let wp = k.addr_add_u32_elem(w_row, gk_lane, 1);
        let w_words = k.ld_global_nc_v4_stream(wp, pol);
        let mut w_f = Vec::with_capacity(16);
        for word in w_words {
            w_f.extend_from_slice(&k.e4m3x4_to_f32x4(word));
        }

        let l_tdone = k.label("tdone");
        for t in 0..T_CHUNK {
            let p_t = k.reg(PtxType::Pred);
            k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
            k.bra_if(p_t, &l_tdone);
            let srow = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {srow}, {t}, {K_SLICE}, {lk_lane};"));
            k.emit(format!("mad.lo.u32 {srow}, {srow}, 4, {smem};"));
            for blk in 0..4 {
                let x0 = k.reg(PtxType::F32);
                let x1 = k.reg(PtxType::F32);
                let x2 = k.reg(PtxType::F32);
                let x3 = k.reg(PtxType::F32);
                k.emit(format!(
                    "ld.shared.v4.f32 {{{x0}, {x1}, {x2}, {x3}}}, [{srow}+{}];",
                    blk * 16
                ));
                let xs = [x0, x1, x2, x3];
                for (s, &xv) in xs.iter().enumerate() {
                    k.emit(format!("fma.rn.f32 {}, {}, {xv}, {};", acc[t], w_f[blk * 4 + s], acc[t]));
                }
            }
        }
        k.emit_label(&l_tdone);
    }

    if epi == LinearEpilogue::SwiGluPair {
        let wp_u = k.addr_add_u32_elem(w_up_row, gk_lane, 1);
        let u_words = k.ld_global_nc_v4_stream(wp_u, pol);
        let mut w_up_f = Vec::with_capacity(16);
        for word in u_words {
            w_up_f.extend_from_slice(&k.e4m3x4_to_f32x4(word));
        }

        let l_tudone = k.label("tudone");
        for t in 0..T_CHUNK {
            let p_t = k.reg(PtxType::Pred);
            k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
            k.bra_if(p_t, &l_tudone);
            let srow = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {srow}, {t}, {K_SLICE}, {lk_lane};"));
            k.emit(format!("mad.lo.u32 {srow}, {srow}, 4, {smem};"));
            for blk in 0..4 {
                let x0 = k.reg(PtxType::F32);
                let x1 = k.reg(PtxType::F32);
                let x2 = k.reg(PtxType::F32);
                let x3 = k.reg(PtxType::F32);
                k.emit(format!(
                    "ld.shared.v4.f32 {{{x0}, {x1}, {x2}, {x3}}}, [{srow}+{}];",
                    blk * 16
                ));
                let xs = [x0, x1, x2, x3];
                for (s, &xv) in xs.iter().enumerate() {
                    k.emit(format!(
                        "fma.rn.f32 {}, {}, {xv}, {};",
                        acc_up[t],
                        w_up_f[blk * 4 + s],
                        acc_up[t]
                    ));
                }
            }
        }
        k.emit_label(&l_tudone);
    }
    k.emit_label(&l_skip_w);
    k.bar_sync();

    k.emit(format!("add.u32 {k0}, {k0}, {K_SLICE};"));
    k.bra(&l_ks);
    k.emit_label(&l_ks_end);

    let sc = k.reg(PtxType::F32);
    let sp = k.addr_add_u32_elem(scales, row, 4);
    k.emit(format!("@{p_row} ld.global.nc.f32 {sc}, [{sp}];"));
    let sc_up = k.reg(PtxType::F32);
    if epi == LinearEpilogue::SwiGluPair {
        let sp_u = k.addr_add_u32_elem(scales, row_up, 4);
        k.emit(format!("@{p_row} ld.global.nc.f32 {sc_up}, [{sp_u}];"));
    }

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));

    for t in 0..T_CHUNK {
        let p_t = k.reg(PtxType::Pred);
        let l_tdone = k.label("ep_t");
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_tdone);
        let r_sum = k.warp_reduce_sum_f32(acc[t]);
        k.emit(format!("mul.f32 {r_sum}, {r_sum}, {sc};"));
        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t};"));
        let p_w = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_w}, {p_row}, {p_l0};"));
        if epi == LinearEpilogue::SwiGluPair {
            let r_up = k.warp_reduce_sum_f32(acc_up[t]);
            k.emit(format!("mul.f32 {r_up}, {r_up}, {sc_up};"));
            let gs = k.silu_f32(r_sum);
            let sw = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {sw}, {gs}, {r_up};"));
            let l_sk = k.label("sw_sk");
            k.bra_if_not(p_w, &l_sk);
            let elem = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {elem}, {gt}, {n}, {row};"));
            let dp = k.addr_add_u32_elem(out, elem, 2);
            let bf = k.f32_to_bf16(sw);
            k.emit(format!("st.global.b16 [{dp}], {bf};"));
            k.emit_label(&l_sk);
        } else {
            emit_linear_epilogue_store(k, epi, p_w, gt, row, n, r_sum, out, aux, x_streams);
        }
        k.emit_label(&l_tdone);
    }
    k.pdl_launch_dependents();
    k.ret();
}

fn emit_nvfp4_scale_x_block16(
    k: &mut PtxKernel,
    mut vals: [PtxReg; 16],
    use_hadamard: PtxReg,
) -> [PtxReg; 16] {
    let p_had = k.reg(PtxType::Pred);
    k.emit(format!("setp.ne.u32 {p_had}, {use_hadamard}, 0;"));
    let l_skip = k.label("nh");
    k.bra_if_not(p_had, &l_skip);
    let mut hv = vals;
    k.hadamard16_f32(&mut hv);
    for (dst, &src) in vals.iter_mut().zip(hv.iter()) {
        k.emit(format!("mov.f32 {dst}, {src};"));
    }
    k.emit_label(&l_skip);
    vals
}

fn emit_gemv_nvfp4_t1(k: &mut PtxKernel, epi: LinearEpilogue) {
    let x = k.param_u64("x");
    let w_packed = k.param_u64("w_packed");
    let w_scales = k.param_u64("w_scales");
    let scale2_ptr = k.param_u64("scale2_ptr");
    let out = k.param_u64("out");
    let aux = k.param_u64("aux");
    let x_streams = k.param_u64("x_streams");
    let n = k.param_u32("n");
    let cols = k.param_u32("cols");
    let use_hadamard = k.param_u32("use_hadamard");
    let cid = k.ctaid_x();
    emit_gemv_nvfp4_t1_body(
        k,
        epi,
        cid,
        x,
        w_packed,
        w_scales,
        scale2_ptr,
        out,
        aux,
        x_streams,
        n,
        cols,
        use_hadamard,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_gemv_nvfp4_t1_body(
    k: &mut PtxKernel,
    epi: LinearEpilogue,
    cid: PtxReg,
    x: PtxReg,
    w_packed: PtxReg,
    w_scales: PtxReg,
    scale2_ptr: PtxReg,
    out: PtxReg,
    aux: PtxReg,
    x_streams: PtxReg,
    n: PtxReg,
    cols: PtxReg,
    use_hadamard: PtxReg,
) {
    // Uses 128 threads/CTA, dynamic SMEM `cols * 2 + 16` holding H16-rotated scaled f16x2 activations.
    // Each lane computes 32 E2M1 weights = 2 NVFP4 blocks per iteration (`v4.b32` 16B coalesced load!).
    let smem = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);

    // Reserve bytes [0..15] for x_scale/inv_x_scale, store f16x2 activations at `smem + 16`.
    let act_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {act_smem}, {smem}, 16;"));
    k.pdl_wait();

    // Pass A: load X in 16-elem blocks, optional H_16, store f32 temp? No: store f32 only requires cols*4,
    // wait: for NVFP4 decode T=1, `cols * 2` + `16` f16x2 fits inside ~4KB! If max(|x|) <= 64, inv_x=1;
    // do a lightweight global absmax scan in pass 1 (only 16-64 elements/thread from L2!).
    // Single-pass load of X: first 2048 cols stay in regs, cols >= 2048 spill to SMEM after act_smem.
    let local_max = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {local_max}, 0f00000000;"));
    let ovr_base = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {ovr_base}, {cols}, 2, {act_smem};"));
    let reg_x = k.reg_array(PtxType::F32, 16);
    for &rx in &reg_x {
        k.emit(format!("mov.f32 {rx}, 0f00000000;"));
    }

    let c0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {c0}, {tid}, 4;"));
    let p_has0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_has0}, {c0}, {cols};"));
    let l_m_end = k.label("xm_end");
    k.bra_if_not(p_has0, &l_m_end);
    {
        let xp0 = k.addr_add_u32_elem(x, c0, 2);
        let c8 = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {c8}, {c0}, 8;"));
        let xp1 = k.addr_add_u32_elem(x, c8, 2);
        let raw_lo = k.ld_global_nc_v4_b32(xp0);
        let raw_hi = k.ld_global_nc_v4_b32(xp1);
        let mut vals = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
        for i in 0..4 {
            let (a, b) = k.bf16x2_to_f32_pair(raw_lo[i]);
            vals[i * 2] = a;
            vals[i * 2 + 1] = b;
            let (cc, d) = k.bf16x2_to_f32_pair(raw_hi[i]);
            vals[8 + i * 2] = cc;
            vals[8 + i * 2 + 1] = d;
        }
        vals = emit_nvfp4_scale_x_block16(k, vals, use_hadamard);
        for (idx, &v) in vals.iter().enumerate() {
            k.emit(format!("mov.f32 {}, {v};", reg_x[idx]));
            let av = k.reg(PtxType::F32);
            k.emit(format!("abs.f32 {av}, {v};"));
            k.emit(format!("max.f32 {local_max}, {local_max}, {av};"));
        }

        let c_ovr = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {c_ovr}, {c0}, 2048;"));
        let l_ovr = k.label("xmovr");
        let p_ovr = k.reg(PtxType::Pred);
        k.emit_label(&l_ovr);
        k.emit(format!("setp.ge.u32 {p_ovr}, {c_ovr}, {cols};"));
        k.bra_if(p_ovr, &l_m_end);
        let oxp0 = k.addr_add_u32_elem(x, c_ovr, 2);
        let c8o = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {c8o}, {c_ovr}, 8;"));
        let oxp1 = k.addr_add_u32_elem(x, c8o, 2);
        let r_lo = k.ld_global_nc_v4_b32(oxp0);
        let r_hi = k.ld_global_nc_v4_b32(oxp1);
        let mut ovals = [PtxReg { id: 0, ty: PtxType::F32 }; 16];
        for i in 0..4 {
            let (a, b) = k.bf16x2_to_f32_pair(r_lo[i]);
            ovals[i * 2] = a;
            ovals[i * 2 + 1] = b;
            let (cc, d) = k.bf16x2_to_f32_pair(r_hi[i]);
            ovals[8 + i * 2] = cc;
            ovals[8 + i * 2 + 1] = d;
        }
        ovals = emit_nvfp4_scale_x_block16(k, ovals, use_hadamard);
        for &v in &ovals {
            let av = k.reg(PtxType::F32);
            k.emit(format!("abs.f32 {av}, {v};"));
            k.emit(format!("max.f32 {local_max}, {local_max}, {av};"));
        }
        let c_sub = k.reg(PtxType::U32);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {c_sub}, {c_ovr}, 2048;"));
        k.emit(format!("mad.lo.u32 {sp}, {c_sub}, 4, {ovr_base};"));
        for chunk in 0..4usize {
            let off = chunk * 16;
            k.emit(format!(
                "st.shared.v4.f32 [{sp}+{off}], {{{}, {}, {}, {}}};",
                ovals[chunk * 4],
                ovals[chunk * 4 + 1],
                ovals[chunk * 4 + 2],
                ovals[chunk * 4 + 3]
            ));
        }
        k.emit(format!("add.u32 {c_ovr}, {c_ovr}, 2048;"));
        k.bra(&l_ovr);
    }
    k.emit_label(&l_m_end);

    let w_max = k.warp_reduce_max_f32(local_max);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let wm_ptr = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {wm_ptr}, {wid}, 4, {smem};"));
    k.emit(format!("@{p_l0} st.shared.f32 [{wm_ptr}], {w_max};"));
    k.bar_sync();

    let m0 = k.reg(PtxType::F32);
    let m1 = k.reg(PtxType::F32);
    let m2 = k.reg(PtxType::F32);
    let m3 = k.reg(PtxType::F32);
    k.emit(format!("ld.shared.v4.f32 {{{m0}, {m1}, {m2}, {m3}}}, [{smem}];"));
    k.emit(format!("max.f32 {m0}, {m0}, {m1};"));
    k.emit(format!("max.f32 {m2}, {m2}, {m3};"));
    k.emit(format!("max.f32 {m0}, {m0}, {m2};"));
    let p_scale = k.reg(PtxType::Pred);
    let x_scale = k.reg(PtxType::F32);
    let inv_x = k.reg(PtxType::F32);
    let scaled_ratio = k.reg(PtxType::F32);
    k.emit(format!("setp.gt.f32 {p_scale}, {m0}, 0f44000000;")); // > 512.0
    k.emit(format!("div.rn.f32 {scaled_ratio}, {m0}, 0f44000000;"));
    k.emit(format!("selp.f32 {x_scale}, {scaled_ratio}, 0f3f800000, {p_scale};"));
    k.emit(format!("div.rn.f32 {inv_x}, 0f3f800000, {x_scale};"));

    // Pack scaled f16x2 activations into `act_smem` from registers (c < 2048) and overflow SMEM.
    let l_lx_end = k.label("xpack_end");
    k.bra_if_not(p_has0, &l_lx_end);
    {
        let mut h2s = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
        for i in 0..8 {
            let a = k.reg(PtxType::F32);
            let b = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {a}, {}, {inv_x};", reg_x[i * 2]));
            k.emit(format!("mul.f32 {b}, {}, {inv_x};", reg_x[i * 2 + 1]));
            h2s[i] = k.f32_pair_to_f16x2(a, b);
        }
        let sxp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sxp}, {c0}, 2, {act_smem};"));
        k.emit(format!("st.shared.v4.b32 [{sxp}], {{{}, {}, {}, {}}};", h2s[0], h2s[1], h2s[2], h2s[3]));
        k.emit(format!("st.shared.v4.b32 [{sxp}+16], {{{}, {}, {}, {}}};", h2s[4], h2s[5], h2s[6], h2s[7]));

        let c_ovr = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {c_ovr}, {c0}, 2048;"));
        let l_pko = k.label("xpovr");
        let p_pko = k.reg(PtxType::Pred);
        k.emit_label(&l_pko);
        k.emit(format!("setp.ge.u32 {p_pko}, {c_ovr}, {cols};"));
        k.bra_if(p_pko, &l_lx_end);
        let c_sub = k.reg(PtxType::U32);
        let sp = k.reg(PtxType::U32);
        k.emit(format!("sub.u32 {c_sub}, {c_ovr}, 2048;"));
        k.emit(format!("mad.lo.u32 {sp}, {c_sub}, 4, {ovr_base};"));
        let mut oh2 = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
        for chunk in 0..4usize {
            let f0 = k.reg(PtxType::F32);
            let f1 = k.reg(PtxType::F32);
            let f2 = k.reg(PtxType::F32);
            let f3 = k.reg(PtxType::F32);
            let off = chunk * 16;
            k.emit(format!("ld.shared.v4.f32 {{{f0}, {f1}, {f2}, {f3}}}, [{sp}+{off}];"));
            let m0 = k.reg(PtxType::F32);
            let m1 = k.reg(PtxType::F32);
            let m2 = k.reg(PtxType::F32);
            let m3 = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {m0}, {f0}, {inv_x};"));
            k.emit(format!("mul.f32 {m1}, {f1}, {inv_x};"));
            k.emit(format!("mul.f32 {m2}, {f2}, {inv_x};"));
            k.emit(format!("mul.f32 {m3}, {f3}, {inv_x};"));
            oh2[chunk * 2] = k.f32_pair_to_f16x2(m0, m1);
            oh2[chunk * 2 + 1] = k.f32_pair_to_f16x2(m2, m3);
        }
        let osxp = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {osxp}, {c_ovr}, 2, {act_smem};"));
        k.emit(format!("st.shared.v4.b32 [{osxp}], {{{}, {}, {}, {}}};", oh2[0], oh2[1], oh2[2], oh2[3]));
        k.emit(format!("st.shared.v4.b32 [{osxp}+16], {{{}, {}, {}, {}}};", oh2[4], oh2[5], oh2[6], oh2[7]));
        k.emit(format!("add.u32 {c_ovr}, {c_ovr}, 2048;"));
        k.bra(&l_pko);
    }
    k.emit_label(&l_lx_end);
    k.bar_sync();

    let sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc2}, [{scale2_ptr}];"));
    let out_mul = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {out_mul}, {sc2}, {x_scale};"));
    let out_mul_up = if epi == LinearEpilogue::SwiGluPair {
        let sc2_up = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {sc2_up}, [{scale2_ptr}+4];"));
        let m_up = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {m_up}, {sc2_up}, {x_scale};"));
        m_up
    } else {
        out_mul
    };

    let r0 = k.reg(PtxType::U32);
    let r1 = k.reg(PtxType::U32);
    let limit = if epi == LinearEpilogue::SwiGluPair {
        let tn = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {tn}, {n}, 1;"));
        k.emit(format!("mad.lo.u32 {r0}, {cid}, 4, {wid};"));
        k.emit(format!("add.u32 {r1}, {r0}, {n};"));
        tn
    } else {
        let w2 = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {w2}, {wid}, 1;"));
        k.emit(format!("mad.lo.u32 {r0}, {cid}, 8, {w2};"));
        k.emit(format!("add.u32 {r1}, {r0}, 1;"));
        n
    };
    let p_r0 = k.reg(PtxType::Pred);
    let p_r1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_r0}, {r0}, {n};"));
    k.emit(format!("setp.lt.u32 {p_r1}, {r1}, {limit};"));

    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half_cols}, {cols}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {cols}, 4;"));

    let w_off0 = k.reg(PtxType::U64);
    let w_off1 = k.reg(PtxType::U64);
    let s_off0 = k.reg(PtxType::U64);
    let s_off1 = k.reg(PtxType::U64);
    let w_base0 = k.reg(PtxType::U64);
    let w_base1 = k.reg(PtxType::U64);
    let s_base0 = k.reg(PtxType::U64);
    let s_base1 = k.reg(PtxType::U64);
    k.emit(format!("mul.wide.u32 {w_off0}, {r0}, {half_cols};"));
    k.emit(format!("add.u64 {w_base0}, {w_packed}, {w_off0};"));
    k.emit(format!("mul.wide.u32 {w_off1}, {r1}, {half_cols};"));
    k.emit(format!("add.u64 {w_base1}, {w_packed}, {w_off1};"));
    k.emit(format!("mul.wide.u32 {s_off0}, {r0}, {blk_cols};"));
    k.emit(format!("add.u64 {s_base0}, {w_scales}, {s_off0};"));
    k.emit(format!("mul.wide.u32 {s_off1}, {r1}, {blk_cols};"));
    k.emit(format!("add.u64 {s_base1}, {w_scales}, {s_off1};"));

    let acc0 = k.reg(PtxType::F32);
    let acc1 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {acc0}, 0f00000000;"));
    k.emit(format!("mov.f32 {acc1}, 0f00000000;"));

    let c16 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {c16}, 16;"));
    let k_idx = k.reg(PtxType::U32);
    let k_rem31 = k.reg(PtxType::U32);
    let p_v4 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {k_rem31}, {cols}, 31;"));
    k.emit(format!("setp.eq.u32 {p_v4}, {k_rem31}, 0;"));
    let l_k_end = k.label("k4_end");
    let l_k2_entry = k.label("k2_entry");
    k.bra_if_not(p_v4, &l_k2_entry);

    // Fast path (cols % 32 == 0): 32 elements (2 NVFP4 blocks) per lane per step -> 1024 elems / step.
    k.emit(format!("shl.b32 {k_idx}, {lane}, 5;"));
    let l_k4 = k.label("k4_v4");
    let p_k4 = k.reg(PtxType::Pred);
    k.emit_label(&l_k4);
    k.emit(format!("setp.ge.u32 {p_k4}, {k_idx}, {cols};"));
    k.bra_if(p_k4, &l_k_end);

    let sx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sx}, {k_idx}, 2, {act_smem};"));
    let mut xh2_32 = [PtxReg { id: 0, ty: PtxType::B32 }; 16];
    for ch in 0..4usize {
        let a = k.reg(PtxType::B32);
        let b = k.reg(PtxType::B32);
        let cc = k.reg(PtxType::B32);
        let d = k.reg(PtxType::B32);
        k.emit(format!("ld.shared.v4.b32 {{{a}, {b}, {cc}, {d}}}, [{sx}+{}];", ch * 16));
        xh2_32[ch * 4] = a;
        xh2_32[ch * 4 + 1] = b;
        xh2_32[ch * 4 + 2] = cc;
        xh2_32[ch * 4 + 3] = d;
    }

    let k_bytes = k.reg(PtxType::U32);
    let k_blks = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {k_bytes}, {k_idx}, 1;"));
    k.emit(format!("shr.u32 {k_blks}, {k_idx}, 4;"));

    let mut acc_rows_v4 = |p_active: PtxReg, wb: PtxReg, sb: PtxReg, acc: PtxReg, tag: &str| {
        let l_skip = k.label(tag);
        k.bra_if_not(p_active, &l_skip);
        let wp = k.addr_add_u32_elem(wb, k_bytes, 1);
        let sp = k.addr_add_u32_elem(sb, k_blks, 1);
        let raw_w = k.ld_global_nc_v4_stream(wp, pol);
        let sc_u16 = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {sc_u16}, [{sp}];"));
        let (fs0, fs1) = k.e4m3x2_u16_to_f32_pair(sc_u16);

        for (blk, fs, w0, w1, x_off) in [
            (0usize, fs0, raw_w[0], raw_w[1], 0usize),
            (1usize, fs1, raw_w[2], raw_w[3], 8usize),
        ] {
            let _ = blk;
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
        k.emit_label(&l_skip);
    };

    acc_rows_v4(p_r0, w_base0, s_base0, acc0, "nv4_s0");
    acc_rows_v4(p_r1, w_base1, s_base1, acc1, "nv4_s1");

    k.emit(format!("add.u32 {k_idx}, {k_idx}, 1024;"));
    k.bra(&l_k4);

    // Fallback when cols % 32 == 16: 16 elements / lane / step -> 512 elems / step via v2.b32.
    k.emit_label(&l_k2_entry);
    k.emit(format!("shl.b32 {k_idx}, {lane}, 4;"));
    let l_k2 = k.label("k2_v2");
    let p_k2 = k.reg(PtxType::Pred);
    k.emit_label(&l_k2);
    k.emit(format!("setp.ge.u32 {p_k2}, {k_idx}, {cols};"));
    k.bra_if(p_k2, &l_k_end);

    let sx2 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {sx2}, {k_idx}, 2, {act_smem};"));
    let mut xh2 = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
    for ch in 0..2 {
        let a = k.reg(PtxType::B32);
        let b = k.reg(PtxType::B32);
        let cc = k.reg(PtxType::B32);
        let d = k.reg(PtxType::B32);
        k.emit(format!("ld.shared.v4.b32 {{{a}, {b}, {cc}, {d}}}, [{sx2}+{}];", ch * 16));
        xh2[ch * 4] = a;
        xh2[ch * 4 + 1] = b;
        xh2[ch * 4 + 2] = cc;
        xh2[ch * 4 + 3] = d;
    }

    let kb2 = k.reg(PtxType::U32);
    let kblk2 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {kb2}, {k_idx}, 1;"));
    k.emit(format!("shr.u32 {kblk2}, {k_idx}, 4;"));

    let mut acc_rows_v2 = |p_active: PtxReg, wb: PtxReg, sb: PtxReg, acc: PtxReg, tag: &str| {
        let l_skip = k.label(tag);
        k.bra_if_not(p_active, &l_skip);
        let wp = k.addr_add_u32_elem(wb, kb2, 1);
        let sp = k.addr_add_u32_elem(sb, kblk2, 1);
        let raw_w = k.ld_global_nc_v2_stream(wp, pol);
        let sc_u32 = k.reg(PtxType::U32);
        k.emit(format!("ld.global.nc.u8 {sc_u32}, [{sp}];"));
        let f_s = k.e4m3_to_f32_exact(sc_u32);
        let p0 = k.e2m1x8_to_f16x2x4(raw_w[0]);
        let p1 = k.e2m1x8_to_f16x2x4(raw_w[1]);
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
        k.emit(format!("fma.rn.f32 {acc}, {sum16}, {f_s}, {acc};"));
        k.emit_label(&l_skip);
    };

    acc_rows_v2(p_r0, w_base0, s_base0, acc0, "nv2_s0");
    acc_rows_v2(p_r1, w_base1, s_base1, acc1, "nv2_s1");

    k.emit(format!("add.u32 {k_idx}, {k_idx}, 512;"));
    k.bra(&l_k2);
    k.emit_label(&l_k_end);
    let _ = c16;

    let r_sum0 = k.warp_reduce_sum_f32(acc0);
    let r_sum1 = k.warp_reduce_sum_f32(acc1);
    k.emit(format!("mul.f32 {r_sum0}, {r_sum0}, {out_mul};"));
    k.emit(format!("mul.f32 {r_sum1}, {r_sum1}, {out_mul_up};"));
    let t_zero = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t_zero}, 0;"));
    if epi == LinearEpilogue::SwiGluPair {
        let p_w = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_w}, {p_r0}, {p_l0};"));
        let gs = k.silu_f32(r_sum0);
        let sw = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {sw}, {gs}, {r_sum1};"));
        let bf = k.f32_to_bf16(sw);
        let dp = k.addr_add_u32_elem(out, r0, 2);
        k.emit(format!("@{p_w} st.global.b16 [{dp}], {bf};"));
    } else {
        let p_w0 = k.reg(PtxType::Pred);
        let p_w1 = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_w0}, {p_r0}, {p_l0};"));
        k.emit(format!("and.pred {p_w1}, {p_r1}, {p_l0};"));
        emit_linear_epilogue_store(k, epi, p_w0, t_zero, r0, n, r_sum0, out, aux, x_streams);
        emit_linear_epilogue_store(k, epi, p_w1, t_zero, r1, n, r_sum1, out, aux, x_streams);
    }
    k.pdl_launch_dependents();
    k.ret();
}

#[allow(clippy::type_complexity)]
fn emit_4way_select(
    k: &mut PtxKernel,
    with_t: bool,
) -> (
    PtxReg,
    PtxReg,
    PtxReg,
    PtxReg,
    PtxReg,
    PtxReg,
    PtxReg,
    PtxReg,
    Option<PtxReg>,
    PtxReg,
    PtxReg,
) {
    let x = k.param_u64("x");
    let mut wp = [PtxReg { id: 0, ty: PtxType::U64 }; 4];
    let mut ws = [PtxReg { id: 0, ty: PtxType::U64 }; 4];
    let mut s2 = [PtxReg { id: 0, ty: PtxType::U64 }; 4];
    let mut outs = [PtxReg { id: 0, ty: PtxType::U64 }; 4];
    let mut ns = [PtxReg { id: 0, ty: PtxType::U32 }; 4];
    let mut ends = [PtxReg { id: 0, ty: PtxType::U32 }; 4];
    for i in 0..4 {
        wp[i] = k.param_u64(&format!("wp{i}"));
        ws[i] = k.param_u64(&format!("ws{i}"));
        s2[i] = k.param_u64(&format!("s2{i}"));
        outs[i] = k.param_u64(&format!("out{i}"));
        ns[i] = k.param_u32(&format!("n{i}"));
        ends[i] = k.param_u32(&format!("end{i}"));
    }
    let t_total = if with_t { Some(k.param_u32("t_total")) } else { None };
    let cols = k.param_u32("cols");
    let use_hadamard = k.param_u32("use_hadamard");

    let cid = k.ctaid_x();
    let sel_wp = k.reg(PtxType::U64);
    let sel_ws = k.reg(PtxType::U64);
    let sel_s2 = k.reg(PtxType::U64);
    let sel_out = k.reg(PtxType::U64);
    let sel_n = k.reg(PtxType::U32);
    let prev_end = k.reg(PtxType::U32);
    k.emit(format!("mov.u64 {sel_wp}, {};", wp[3]));
    k.emit(format!("mov.u64 {sel_ws}, {};", ws[3]));
    k.emit(format!("mov.u64 {sel_s2}, {};", s2[3]));
    k.emit(format!("mov.u64 {sel_out}, {};", outs[3]));
    k.emit(format!("mov.u32 {sel_n}, {};", ns[3]));
    k.emit(format!("mov.u32 {prev_end}, {};", ends[2]));

    for i in (0..3usize).rev() {
        let p = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p}, {cid}, {};", ends[i]));
        k.emit(format!("selp.u64 {sel_wp}, {}, {sel_wp}, {p};", wp[i]));
        k.emit(format!("selp.u64 {sel_ws}, {}, {sel_ws}, {p};", ws[i]));
        k.emit(format!("selp.u64 {sel_s2}, {}, {sel_s2}, {p};", s2[i]));
        k.emit(format!("selp.u64 {sel_out}, {}, {sel_out}, {p};", outs[i]));
        k.emit(format!("selp.u32 {sel_n}, {}, {sel_n}, {p};", ns[i]));
        if i == 0 {
            k.emit(format!("selp.u32 {prev_end}, 0, {prev_end}, {p};"));
        } else {
            k.emit(format!("selp.u32 {prev_end}, {}, {prev_end}, {p};", ends[i - 1]));
        }
    }
    let cid_local = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {cid_local}, {cid}, {prev_end};"));
    let zero64 = k.reg(PtxType::U64);
    k.emit(format!("mov.u64 {zero64}, 0;"));
    (cid_local, x, sel_wp, sel_ws, sel_s2, sel_out, zero64, sel_n, t_total, cols, use_hadamard)
}

fn emit_linear_nvfp4_4way_t1(k: &mut PtxKernel) {
    let (cid_local, x, wp, ws, s2, out, zero64, n, _, cols, had) = emit_4way_select(k, false);
    emit_gemv_nvfp4_t1_body(
        k,
        LinearEpilogue::StoreBf16,
        cid_local,
        x,
        wp,
        ws,
        s2,
        out,
        zero64,
        zero64,
        n,
        cols,
        had,
    );
}

fn emit_linear_nvfp4_4way_t8(k: &mut PtxKernel) {
    let (cid_local, x, wp, ws, s2, out, zero64, n, t_total, cols, had) = emit_4way_select(k, true);
    emit_linear_nvfp4_body(
        k,
        LinearEpilogue::StoreBf16,
        cid_local,
        x,
        wp,
        ws,
        s2,
        out,
        zero64,
        zero64,
        t_total.expect("t_total parameter required for linear_nvfp4_4way_t8"),
        n,
        cols,
        had,
    );
}

fn emit_linear_nvfp4(k: &mut PtxKernel, epi: LinearEpilogue) {
    let x = k.param_u64("x");
    let w_packed = k.param_u64("w_packed");
    let w_scales = k.param_u64("w_scales");
    let scale2_ptr = k.param_u64("scale2_ptr");
    let out = k.param_u64("out");
    let aux = k.param_u64("aux");
    let x_streams = k.param_u64("x_streams");
    let t_total = k.param_u32("t_total");
    let n = k.param_u32("n");
    let cols = k.param_u32("cols");
    let use_hadamard = k.param_u32("use_hadamard");
    let cid_x = k.ctaid_x();
    emit_linear_nvfp4_body(
        k,
        epi,
        cid_x,
        x,
        w_packed,
        w_scales,
        scale2_ptr,
        out,
        aux,
        x_streams,
        t_total,
        n,
        cols,
        use_hadamard,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_linear_nvfp4_body(
    k: &mut PtxKernel,
    epi: LinearEpilogue,
    cid_x: PtxReg,
    x: PtxReg,
    w_packed: PtxReg,
    w_scales: PtxReg,
    scale2_ptr: PtxReg,
    out: PtxReg,
    aux: PtxReg,
    x_streams: PtxReg,
    t_total: PtxReg,
    n: PtxReg,
    cols: PtxReg,
    use_hadamard: PtxReg,
) {
    // Coalesced multi-token NVFP4 GEMM: K_SLICE=1024 (`v4.b32` + `u16` scale) when `cols % 32 == 0`,
    // K_SLICE=512 (`v2.b32`) fallback otherwise, 8 rows/CTA (4 gate+up pairs/CTA for SwiGluPair).
    const T_CHUNK: usize = 8;
    const K_SLICE_V4: usize = 1024;
    const K_SLICE_V2: usize = 512;

    k.set_maxntid(128);
    // SMEM: [8 * 2 * 4] per-half-slice x_scale (64 B, 16B aligned) + [8 * 1024 * 2] f16x2 (16,384 B).
    let smem = k.static_smem_u32(64 + T_CHUNK * K_SLICE_V4 * 2);
    let act_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {act_smem}, {smem}, 64;"));

    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_y = k.ctaid_y();

    let l_ep_done = k.label("ep_nv_done");
    let t0 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {T_CHUNK};"));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_total};"));
    k.bra_if(p_t0, &l_ep_done);
    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_total}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {T_CHUNK};"));

    let sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc2}, [{scale2_ptr}];"));
    let sc2_up = if epi == LinearEpilogue::SwiGluPair {
        let r = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {r}, [{scale2_ptr}+4];"));
        r
    } else {
        sc2
    };

    let r0 = k.reg(PtxType::U32);
    let r1 = k.reg(PtxType::U32);
    let limit = if epi == LinearEpilogue::SwiGluPair {
        let tn = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {tn}, {n}, 1;"));
        k.emit(format!("mad.lo.u32 {r0}, {cid_x}, 4, {wid};"));
        k.emit(format!("add.u32 {r1}, {r0}, {n};"));
        tn
    } else {
        let w2 = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {w2}, {wid}, 1;"));
        k.emit(format!("mad.lo.u32 {r0}, {cid_x}, 8, {w2};"));
        k.emit(format!("add.u32 {r1}, {r0}, 1;"));
        n
    };
    let p_r0 = k.reg(PtxType::Pred);
    let p_r1 = k.reg(PtxType::Pred);
    let p_any_r = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_r0}, {r0}, {n};"));
    k.emit(format!("setp.lt.u32 {p_r1}, {r1}, {limit};"));
    k.emit(format!("or.pred {p_any_r}, {p_r0}, {p_r1};"));

    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {half_cols}, {cols}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {cols}, 4;"));

    let make_row_ptrs = |k: &mut PtxKernel, r: PtxReg| -> (PtxReg, PtxReg) {
        let w_off = k.reg(PtxType::U64);
        let s_off = k.reg(PtxType::U64);
        let w_b = k.reg(PtxType::U64);
        let s_b = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {w_off}, {r}, {half_cols};"));
        k.emit(format!("add.u64 {w_b}, {w_packed}, {w_off};"));
        k.emit(format!("mul.wide.u32 {s_off}, {r}, {blk_cols};"));
        k.emit(format!("add.u64 {s_b}, {w_scales}, {s_off};"));
        (w_b, s_b)
    };
    let (w_base0, s_base0) = make_row_ptrs(k, r0);
    let (w_base1, s_base1) = make_row_ptrs(k, r1);

    let acc0 = k.reg_array(PtxType::F32, T_CHUNK);
    let acc1 = k.reg_array(PtxType::F32, T_CHUNK);
    for t in 0..T_CHUNK {
        k.emit(format!("mov.f32 {}, 0f00000000;", acc0[t]));
        k.emit(format!("mov.f32 {}, 0f00000000;", acc1[t]));
    }

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let c8 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {c8}, 8;"));
    let lk0 = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lk0}, {lane}, 4;"));

    k.pdl_wait();

    let cols_rem31 = k.reg(PtxType::U32);
    let p_v4 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {cols_rem31}, {cols}, 31;"));
    k.emit(format!("setp.eq.u32 {p_v4}, {cols_rem31}, 0;"));
    let l_ks_end = k.label("ks_end");
    let l_v2_entry = k.label("ks_v2");
    k.bra_if_not(p_v4, &l_v2_entry);

    // Fast path (`cols % 32 == 0`): K_SLICE = 1024, `ld.global.nc.v4.b32` + `u16` scale pair.
    {
        let half_id = k.reg(PtxType::U32);
        let lk_w = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {half_id}, {lane}, 4;"));
        k.emit(format!("shl.b32 {lk_w}, {lane}, 5;"));

        let k0 = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {k0}, 0;"));
        let l_ks4 = k.label("ks4");
        let p_ks4 = k.reg(PtxType::Pred);
        k.emit_label(&l_ks4);
        k.emit(format!("setp.ge.u32 {p_ks4}, {k0}, {cols};"));
        k.bra_if(p_ks4, &l_ks_end);

        let t_cur = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {t_cur}, {wid};"));
        let l_lt = k.label("lt4");
        let l_lt_end = k.label("lt4_end");
        let p_lt = k.reg(PtxType::Pred);
        k.emit_label(&l_lt);
        k.emit(format!("setp.ge.u32 {p_lt}, {t_cur}, {t_cnt};"));
        k.bra_if(p_lt, &l_lt_end);

        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t_cur};"));
        let half = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {half}, 0;"));
        let l_hf = k.label("hf4");
        let l_hf_end = k.label("hf4_end");
        let p_hf = k.reg(PtxType::Pred);
        k.emit_label(&l_hf);
        k.emit(format!("setp.ge.u32 {p_hf}, {half}, 2;"));
        k.bra_if(p_hf, &l_hf_end);

        let half_off = k.reg(PtxType::U32);
        let lk = k.reg(PtxType::U32);
        let gk = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {half_off}, {half}, 9;"));
        k.emit(format!("add.u32 {lk}, {half_off}, {lk0};"));
        k.emit(format!("add.u32 {gk}, {k0}, {lk};"));
        let p_kin = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_kin}, {gk}, {cols};"));
        let xvals = k.reg_array(PtxType::F32, 16);
        for &xv in &xvals {
            k.emit(format!("mov.f32 {xv}, 0f00000000;"));
        }
        let lmax = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {lmax}, 0f00000000;"));
        let l_xz = k.label("xz4");
        k.bra_if_not(p_kin, &l_xz);
        {
            let g_off = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {g_off}, {gt}, {cols}, {gk};"));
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
            let arr_in: [PtxReg; 16] = xvals[..16].try_into().unwrap();
            let arr_out = emit_nvfp4_scale_x_block16(k, arr_in, use_hadamard);
            for i in 0..16 {
                k.emit(format!("mov.f32 {}, {};", xvals[i], arr_out[i]));
                let av = k.reg(PtxType::F32);
                k.emit(format!("abs.f32 {av}, {};", arr_out[i]));
                k.emit(format!("max.f32 {lmax}, {lmax}, {av};"));
            }
        }
        k.emit_label(&l_xz);

        let slice_max = k.warp_reduce_max_f32(lmax);
        let p_sc = k.reg(PtxType::Pred);
        let sc_t = k.reg(PtxType::F32);
        let inv_t = k.reg(PtxType::F32);
        let sr = k.reg(PtxType::F32);
        k.emit(format!("setp.gt.f32 {p_sc}, {slice_max}, 0f44000000;"));
        k.emit(format!("div.rn.f32 {sr}, {slice_max}, 0f44000000;"));
        k.emit(format!("selp.f32 {sc_t}, {sr}, 0f3f800000, {p_sc};"));
        k.emit(format!("div.rn.f32 {inv_t}, 0f3f800000, {sc_t};"));

        let t2h = k.reg(PtxType::U32);
        let tsc_ptr = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {t2h}, {t_cur}, 2, {half};"));
        k.emit(format!("mad.lo.u32 {tsc_ptr}, {t2h}, 4, {smem};"));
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
        k.emit(format!("mad.lo.u32 {sx_off}, {t_cur}, {K_SLICE_V4}, {lk};"));
        k.emit(format!("mad.lo.u32 {sx_off}, {sx_off}, 2, {act_smem};"));
        k.emit(format!(
            "st.shared.v4.b32 [{sx_off}], {{{}, {}, {}, {}}};",
            h2_arr[0], h2_arr[1], h2_arr[2], h2_arr[3]
        ));
        k.emit(format!(
            "st.shared.v4.b32 [{sx_off}+16], {{{}, {}, {}, {}}};",
            h2_arr[4], h2_arr[5], h2_arr[6], h2_arr[7]
        ));

        k.emit(format!("add.u32 {half}, {half}, 1;"));
        k.bra(&l_hf);
        k.emit_label(&l_hf_end);

        k.emit(format!("add.u32 {t_cur}, {t_cur}, 4;"));
        k.bra(&l_lt);
        k.emit_label(&l_lt_end);
        k.bar_sync();

        let gk_w = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gk_w}, {k0}, {lk_w};"));
        let p_kw = k.reg(PtxType::Pred);
        let p_act = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_kw}, {gk_w}, {cols};"));
        k.emit(format!("and.pred {p_act}, {p_any_r}, {p_kw};"));
        let l_skip_m4 = k.label("skm4");
        k.bra_if_not(p_act, &l_skip_m4);
        {
            let kb = k.reg(PtxType::U32);
            let kblk = k.reg(PtxType::U32);
            k.emit(format!("shr.u32 {kb}, {gk_w}, 1;"));
            k.emit(format!("shr.u32 {kblk}, {gk_w}, 4;"));

            let load_row_v4 = |k: &mut PtxKernel,
                               p_row: PtxReg,
                               wb: PtxReg,
                               sb: PtxReg,
                               tag: &str|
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
                let l_sk = k.label(tag);
                k.bra_if_not(p_row, &l_sk);
                let wp = k.addr_add_u32_elem(wb, kb, 1);
                let sp = k.addr_add_u32_elem(sb, kblk, 1);
                let fetched = k.ld_global_nc_v4_stream(wp, pol);
                for (dst, src) in raw.iter().zip(fetched.iter()) {
                    k.emit(format!("mov.b32 {dst}, {src};"));
                }
                k.emit(format!("ld.global.nc.u16 {sc16}, [{sp}];"));
                k.emit_label(&l_sk);
                let (fs0, fs1) = k.e4m3x2_u16_to_f32_pair(sc16);
                (raw, fs0, fs1)
            };
            let (raw0, fs0_0, fs0_1) = load_row_v4(k, p_r0, w_base0, s_base0, "lr4_0");
            let (raw1, fs1_0, fs1_1) = load_row_v4(k, p_r1, w_base1, s_base1, "lr4_1");

            for bhalf in 0..2usize {
                let (ws0, w0_8) = {
                    let fs = if bhalf == 0 { fs0_0 } else { fs0_1 };
                    let p0 = k.e2m1x8_to_f16x2x4(raw0[bhalf * 2]);
                    let p1 = k.e2m1x8_to_f16x2x4(raw0[bhalf * 2 + 1]);
                    (fs, [p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3]])
                };
                let (ws1, w1_8) = {
                    let fs = if bhalf == 0 { fs1_0 } else { fs1_1 };
                    let p0 = k.e2m1x8_to_f16x2x4(raw1[bhalf * 2]);
                    let p1 = k.e2m1x8_to_f16x2x4(raw1[bhalf * 2 + 1]);
                    (fs, [p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3]])
                };

                let l_td = k.label("tm4");
                for t in 0..T_CHUNK {
                    let p_t = k.reg(PtxType::Pred);
                    k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
                    k.bra_if(p_t, &l_td);

                    let t2h = k.reg(PtxType::U32);
                    let st_p = k.reg(PtxType::U32);
                    let st_f = k.reg(PtxType::F32);
                    k.emit(format!("add.u32 {t2h}, {half_id}, {};", t * 2));
                    k.emit(format!("mad.lo.u32 {st_p}, {t2h}, 4, {smem};"));
                    k.emit(format!("ld.shared.f32 {st_f}, [{st_p}];"));

                    let sx = k.reg(PtxType::U32);
                    k.emit(format!("mad.lo.u32 {sx}, {t}, {K_SLICE_V4}, {lk_w};"));
                    k.emit(format!("mad.lo.u32 {sx}, {sx}, 2, {act_smem};"));
                    let mut xs = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
                    for ch in 0..2usize {
                        let a = k.reg(PtxType::B32);
                        let b = k.reg(PtxType::B32);
                        let cc = k.reg(PtxType::B32);
                        let dd = k.reg(PtxType::B32);
                        let off = bhalf * 32 + ch * 16;
                        k.emit(format!("ld.shared.v4.b32 {{{a}, {b}, {cc}, {dd}}}, [{sx}+{off}];"));
                        xs[ch * 4] = a;
                        xs[ch * 4 + 1] = b;
                        xs[ch * 4 + 2] = cc;
                        xs[ch * 4 + 3] = dd;
                    }

                    let accum_row = |k: &mut PtxKernel,
                                     p_r: PtxReg,
                                     w8: &[PtxReg; 8],
                                     ws: PtxReg,
                                     acc: PtxReg,
                                     tag: &str| {
                        let l_sk = k.label(tag);
                        k.bra_if_not(p_r, &l_sk);
                        let comb = k.reg(PtxType::F32);
                        k.emit(format!("mul.f32 {comb}, {ws}, {st_f};"));
                        let pa = k.reg(PtxType::B32);
                        k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", w8[0], xs[0]));
                        for m in 1..8 {
                            k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", w8[m], xs[m]));
                        }
                        let (f0, f1) = k.f16x2_to_f32_pair(pa);
                        let d16 = k.reg(PtxType::F32);
                        k.emit(format!("add.f32 {d16}, {f0}, {f1};"));
                        k.emit(format!("fma.rn.f32 {acc}, {d16}, {comb}, {acc};"));
                        k.emit_label(&l_sk);
                    };
                    accum_row(k, p_r0, &w0_8, ws0, acc0[t], "ac4_0");
                    accum_row(k, p_r1, &w1_8, ws1, acc1[t], "ac4_1");
                }
                k.emit_label(&l_td);
            }
        }
        k.emit_label(&l_skip_m4);
        k.bar_sync();

        k.emit(format!("add.u32 {k0}, {k0}, {K_SLICE_V4};"));
        k.bra(&l_ks4);
    }

    // Fallback path (`cols % 32 != 0`): K_SLICE = 512, `ld.global.nc.v2.b32` + `u8` scale.
    k.emit_label(&l_v2_entry);
    {
        let lk_w = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {lk_w}, {lane}, 4;"));

        let k0 = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {k0}, 0;"));
        let l_ks2 = k.label("ks2");
        let p_ks2 = k.reg(PtxType::Pred);
        k.emit_label(&l_ks2);
        k.emit(format!("setp.ge.u32 {p_ks2}, {k0}, {cols};"));
        k.bra_if(p_ks2, &l_ks_end);

        let t_cur = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {t_cur}, {wid};"));
        let l_lt = k.label("lt2");
        let l_lt_end = k.label("lt2_end");
        let p_lt = k.reg(PtxType::Pred);
        k.emit_label(&l_lt);
        k.emit(format!("setp.ge.u32 {p_lt}, {t_cur}, {t_cnt};"));
        k.bra_if(p_lt, &l_lt_end);

        let gt = k.reg(PtxType::U32);
        let gk = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t_cur};"));
        k.emit(format!("add.u32 {gk}, {k0}, {lk0};"));
        let p_kin = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_kin}, {gk}, {cols};"));
        let xvals = k.reg_array(PtxType::F32, 16);
        for &xv in &xvals {
            k.emit(format!("mov.f32 {xv}, 0f00000000;"));
        }
        let lmax = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {lmax}, 0f00000000;"));
        let l_xz = k.label("xz2");
        k.bra_if_not(p_kin, &l_xz);
        {
            let g_off = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {g_off}, {gt}, {cols}, {gk};"));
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
            let arr_in: [PtxReg; 16] = xvals[..16].try_into().unwrap();
            let arr_out = emit_nvfp4_scale_x_block16(k, arr_in, use_hadamard);
            for i in 0..16 {
                k.emit(format!("mov.f32 {}, {};", xvals[i], arr_out[i]));
                let av = k.reg(PtxType::F32);
                k.emit(format!("abs.f32 {av}, {};", arr_out[i]));
                k.emit(format!("max.f32 {lmax}, {lmax}, {av};"));
            }
        }
        k.emit_label(&l_xz);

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
        k.emit(format!("mad.lo.u32 {tsc_ptr}, {t_cur}, 4, {smem};"));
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
        k.emit(format!("mad.lo.u32 {sx_off}, {t_cur}, {K_SLICE_V2}, {lk0};"));
        k.emit(format!("mad.lo.u32 {sx_off}, {sx_off}, 2, {act_smem};"));
        k.emit(format!(
            "st.shared.v4.b32 [{sx_off}], {{{}, {}, {}, {}}};",
            h2_arr[0], h2_arr[1], h2_arr[2], h2_arr[3]
        ));
        k.emit(format!(
            "st.shared.v4.b32 [{sx_off}+16], {{{}, {}, {}, {}}};",
            h2_arr[4], h2_arr[5], h2_arr[6], h2_arr[7]
        ));

        k.emit(format!("add.u32 {t_cur}, {t_cur}, 4;"));
        k.bra(&l_lt);
        k.emit_label(&l_lt_end);
        k.bar_sync();

        let gk_w = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gk_w}, {k0}, {lk_w};"));
        let p_kw = k.reg(PtxType::Pred);
        let p_act = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_kw}, {gk_w}, {cols};"));
        k.emit(format!("and.pred {p_act}, {p_any_r}, {p_kw};"));
        let l_skip_m2 = k.label("skm2");
        k.bra_if_not(p_act, &l_skip_m2);
        {
            let kb = k.reg(PtxType::U32);
            let kblk = k.reg(PtxType::U32);
            k.emit(format!("shr.u32 {kb}, {gk_w}, 1;"));
            k.emit(format!("shr.u32 {kblk}, {gk_w}, 4;"));

            let load_row_v2 = |k: &mut PtxKernel,
                               p_row: PtxReg,
                               wb: PtxReg,
                               sb: PtxReg,
                               tag: &str|
             -> ([PtxReg; 8], PtxReg) {
                let raw = [k.reg(PtxType::B32), k.reg(PtxType::B32)];
                k.emit(format!("mov.b32 {}, 0;", raw[0]));
                k.emit(format!("mov.b32 {}, 0;", raw[1]));
                let sc_u32 = k.reg(PtxType::U32);
                k.emit(format!("mov.u32 {sc_u32}, 0;"));
                let l_sk = k.label(tag);
                k.bra_if_not(p_row, &l_sk);
                let wp = k.addr_add_u32_elem(wb, kb, 1);
                let sp = k.addr_add_u32_elem(sb, kblk, 1);
                let fetched = k.ld_global_nc_v2_stream(wp, pol);
                k.emit(format!("mov.b32 {}, {};", raw[0], fetched[0]));
                k.emit(format!("mov.b32 {}, {};", raw[1], fetched[1]));
                k.emit(format!("ld.global.nc.u8 {sc_u32}, [{sp}];"));
                k.emit_label(&l_sk);
                let ws = k.e4m3_to_f32_exact(sc_u32);
                let p0 = k.e2m1x8_to_f16x2x4(raw[0]);
                let p1 = k.e2m1x8_to_f16x2x4(raw[1]);
                ([p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3]], ws)
            };
            let (w0_8, ws0) = load_row_v2(k, p_r0, w_base0, s_base0, "lr2_0");
            let (w1_8, ws1) = load_row_v2(k, p_r1, w_base1, s_base1, "lr2_1");

            let l_td = k.label("tm2");
            for t in 0..T_CHUNK {
                let p_t = k.reg(PtxType::Pred);
                k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
                k.bra_if(p_t, &l_td);

                let st_p = k.reg(PtxType::U32);
                let st_f = k.reg(PtxType::F32);
                k.emit(format!("mad.lo.u32 {st_p}, {t}, 4, {smem};"));
                k.emit(format!("ld.shared.f32 {st_f}, [{st_p}];"));

                let sx = k.reg(PtxType::U32);
                k.emit(format!("mad.lo.u32 {sx}, {t}, {K_SLICE_V2}, {lk_w};"));
                k.emit(format!("mad.lo.u32 {sx}, {sx}, 2, {act_smem};"));
                let mut xs = [PtxReg { id: 0, ty: PtxType::B32 }; 8];
                for ch in 0..2usize {
                    let a = k.reg(PtxType::B32);
                    let b = k.reg(PtxType::B32);
                    let cc = k.reg(PtxType::B32);
                    let dd = k.reg(PtxType::B32);
                    let off = ch * 16;
                    k.emit(format!("ld.shared.v4.b32 {{{a}, {b}, {cc}, {dd}}}, [{sx}+{off}];"));
                    xs[ch * 4] = a;
                    xs[ch * 4 + 1] = b;
                    xs[ch * 4 + 2] = cc;
                    xs[ch * 4 + 3] = dd;
                }

                let accum_row = |k: &mut PtxKernel,
                                 p_r: PtxReg,
                                 w8: &[PtxReg; 8],
                                 ws: PtxReg,
                                 acc: PtxReg,
                                 tag: &str| {
                    let l_sk = k.label(tag);
                    k.bra_if_not(p_r, &l_sk);
                    let comb = k.reg(PtxType::F32);
                    k.emit(format!("mul.f32 {comb}, {ws}, {st_f};"));
                    let pa = k.reg(PtxType::B32);
                    k.emit(format!("mul.rn.f16x2 {pa}, {}, {};", w8[0], xs[0]));
                    for m in 1..8 {
                        k.emit(format!("fma.rn.f16x2 {pa}, {}, {}, {pa};", w8[m], xs[m]));
                    }
                    let (f0, f1) = k.f16x2_to_f32_pair(pa);
                    let d16 = k.reg(PtxType::F32);
                    k.emit(format!("add.f32 {d16}, {f0}, {f1};"));
                    k.emit(format!("fma.rn.f32 {acc}, {d16}, {comb}, {acc};"));
                    k.emit_label(&l_sk);
                };
                accum_row(k, p_r0, &w0_8, ws0, acc0[t], "ac2_0");
                accum_row(k, p_r1, &w1_8, ws1, acc1[t], "ac2_1");
            }
            k.emit_label(&l_td);
        }
        k.emit_label(&l_skip_m2);
        k.bar_sync();

        k.emit(format!("add.u32 {k0}, {k0}, {K_SLICE_V2};"));
        k.bra(&l_ks2);
    }

    k.emit_label(&l_ks_end);

    for t in 0..T_CHUNK {
        let p_t = k.reg(PtxType::Pred);
        k.emit(format!("setp.ge.u32 {p_t}, {t}, {t_cnt};"));
        k.bra_if(p_t, &l_ep_done);

        let r_sum0 = k.warp_reduce_sum_f32(acc0[t]);
        let r_sum1 = k.warp_reduce_sum_f32(acc1[t]);
        k.emit(format!("mul.f32 {r_sum0}, {r_sum0}, {sc2};"));
        k.emit(format!("mul.f32 {r_sum1}, {r_sum1}, {sc2_up};"));
        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t};"));
        let p_w0 = k.reg(PtxType::Pred);
        let p_w1 = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_w0}, {p_r0}, {p_l0};"));
        k.emit(format!("and.pred {p_w1}, {p_r1}, {p_l0};"));

        if epi == LinearEpilogue::SwiGluPair {
            let gs = k.silu_f32(r_sum0);
            let sw = k.reg(PtxType::F32);
            k.emit(format!("mul.f32 {sw}, {gs}, {r_sum1};"));
            let l_sk = k.label("sw_sk");
            k.bra_if_not(p_w0, &l_sk);
            let elem = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {elem}, {gt}, {n}, {r0};"));
            let dp = k.addr_add_u32_elem(out, elem, 2);
            let bf = k.f32_to_bf16(sw);
            k.emit(format!("st.global.b16 [{dp}], {bf};"));
            k.emit_label(&l_sk);
        } else {
            emit_linear_epilogue_store(k, epi, p_w0, gt, r0, n, r_sum0, out, aux, x_streams);
            emit_linear_epilogue_store(k, epi, p_w1, gt, r1, n, r_sum1, out, aux, x_streams);
        }
    }

    k.emit_label(&l_ep_done);
    k.pdl_launch_dependents();
    k.ret();
}
