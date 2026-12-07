use super::builder::{PtxKernel, PtxModule, PtxReg, PtxTarget, PtxType};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearEpilogue {
    StoreBf16,
    StoreF32,
    GrScatterAdd,
    SharedScaleAdd,
    SwiGluPair,
    GeGluPair,
}

impl LinearEpilogue {
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::StoreBf16 => "bf16",
            Self::StoreF32 => "f32",
            Self::GrScatterAdd => "gr_scatter",
            Self::SharedScaleAdd => "shared_add",
            Self::SwiGluPair => "swiglu",
            Self::GeGluPair => "geglu",
        }
    }

    pub const fn is_gated_pair(self) -> bool {
        matches!(self, Self::SwiGluPair | Self::GeGluPair)
    }
}

pub fn build_linear_module(target: PtxTarget) -> String {
    let mut m = PtxModule::new(target);

    m.add_kernel("reduce_absmax_bf16", emit_reduce_absmax_bf16);
    m.add_kernel("quantize_bf16_to_fp8", emit_quantize_bf16_to_fp8);
    m.add_kernel("quantize_bf16_to_nvfp4", emit_quantize_bf16_to_nvfp4);
    m.add_kernel("gemv_bf16_t1_bf16", emit_gemv_bf16_t1_bf16);
    m.add_kernel("gemv_bf16_t1_f32", |k| {
        emit_gemv_bf16_t1_universal(k, LinearEpilogue::StoreF32);
    });
    m.add_kernel("gemv_bf16_t1_swiglu", |k| {
        emit_gemv_bf16_t1_universal(k, LinearEpilogue::SwiGluPair);
    });
    m.add_kernel("gemv_bf16_t1_geglu", |k| {
        emit_gemv_bf16_t1_universal(k, LinearEpilogue::GeGluPair);
    });
    for epi in [
        LinearEpilogue::StoreBf16,
        LinearEpilogue::StoreF32,
        LinearEpilogue::SwiGluPair,
        LinearEpilogue::GeGluPair,
    ] {
        m.add_kernel(&format!("linear_bf16_{}", epi.suffix()), |k| {
            emit_linear_bf16(k, epi);
        });
    }

    for epi in [
        LinearEpilogue::StoreBf16,
        LinearEpilogue::StoreF32,
        LinearEpilogue::GrScatterAdd,
        LinearEpilogue::SharedScaleAdd,
        LinearEpilogue::SwiGluPair,
        LinearEpilogue::GeGluPair,
    ] {
        m.add_kernel(&format!("gemv_fp8_t1_{}", epi.suffix()), |k| emit_gemv_fp8_t1(k, epi));
        m.add_kernel(&format!("linear_fp8_{}", epi.suffix()), |k| emit_linear_fp8(k, epi));
        m.add_kernel(&format!("gemv_nvfp4_t1_{}", epi.suffix()), |k| emit_gemv_nvfp4_t1(k, epi));
        m.add_kernel(&format!("linear_nvfp4_{}", epi.suffix()), |k| emit_linear_nvfp4(k, epi));
    }
    m.add_kernel("linear_fp8_2way_bf16", emit_linear_fp8_2way_bf16);
    m.add_kernel("linear_fp8_splitk_f32", emit_linear_fp8_splitk_f32);
    m.add_kernel("linear_nvfp4_4way_t1", emit_linear_nvfp4_4way_t1);
    m.add_kernel("linear_nvfp4_4way_t8", emit_linear_nvfp4_4way_t8);
    m.add_kernel("linear_nvfp4_4way_32r_t8", emit_linear_nvfp4_4way_32r_t8);
    m.add_kernel("linear_nvfp4_splitk_f32", emit_linear_nvfp4_splitk_f32);
    m.add_kernel("linear_splitk_reduce_bf16", |k| {
        emit_linear_splitk_reduce(k, LinearEpilogue::StoreBf16);
    });
    m.add_kernel("linear_splitk_reduce_gr_scatter", |k| {
        emit_linear_splitk_reduce(k, LinearEpilogue::GrScatterAdd);
    });
    m.add_kernel(
        "linear_splitk_reduce_gr_scatter_norm",
        emit_linear_splitk_reduce_gr_scatter_norm,
    );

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
    k.emit(format!("and.b32 {base_code}, {base_code}, 0x7f;"));
    k.emit(format!("min.u32 {base_code}, {base_code}, 0x7e;"));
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
        LinearEpilogue::SwiGluPair | LinearEpilogue::GeGluPair => {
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
    if epi.is_gated_pair() {
        // Each warp handles row `d` (gate at row `d`, up at row `d + n`).
        k.emit(format!("mad.lo.u32 {r0}, {cid}, 4, {wid};"));
        k.emit(format!("add.u32 {r1}, {r0}, {n};"));
    } else {
        let w2 = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {w2}, {wid}, 1;"));
        k.emit(format!("mad.lo.u32 {r0}, {cid}, 8, {w2};"));
        k.emit(format!("add.u32 {r1}, {r0}, 1;"));
    }

    let limit = if epi.is_gated_pair() {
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

    if epi.is_gated_pair() {
        let p_w = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_w}, {p_r0}, {p_l0};"));
        let g_act = if epi == LinearEpilogue::GeGluPair {
            k.gelu_tanh_f32(red0)
        } else {
            k.silu_f32(red0)
        };
        let sw = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {sw}, {g_act}, {red1};"));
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

fn emit_linear_fp8_2way_bf16(k: &mut PtxKernel) {
    let x = k.param_u64("x");
    let w0 = k.param_u64("w0");
    let s0 = k.param_u64("s0");
    let o0 = k.param_u64("o0");
    let n0 = k.param_u32("n0");
    let e0 = k.param_u32("e0");
    let w1 = k.param_u64("w1");
    let s1 = k.param_u64("s1");
    let o1 = k.param_u64("o1");
    let n1 = k.param_u32("n1");
    let t_total = k.param_u32("t_total");
    let cols = k.param_u32("cols");

    let cid = k.ctaid_x();
    let p_seg0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_seg0}, {cid}, {e0};"));
    let sel_w = k.reg(PtxType::U64);
    let sel_s = k.reg(PtxType::U64);
    let sel_o = k.reg(PtxType::U64);
    let sel_n = k.reg(PtxType::U32);
    let cid_s1 = k.reg(PtxType::U32);
    let loc_cid = k.reg(PtxType::U32);
    k.emit(format!("selp.u64 {sel_w}, {w0}, {w1}, {p_seg0};"));
    k.emit(format!("selp.u64 {sel_s}, {s0}, {s1}, {p_seg0};"));
    k.emit(format!("selp.u64 {sel_o}, {o0}, {o1}, {p_seg0};"));
    k.emit(format!("selp.u32 {sel_n}, {n0}, {n1}, {p_seg0};"));
    k.emit(format!("sub.u32 {cid_s1}, {cid}, {e0};"));
    k.emit(format!("selp.u32 {loc_cid}, {cid}, {cid_s1}, {p_seg0};"));
    let zero64 = k.reg(PtxType::U64);
    k.emit(format!("mov.u64 {zero64}, 0;"));
    emit_linear_fp8_body(
        k,
        LinearEpilogue::StoreBf16,
        loc_cid,
        x,
        sel_w,
        sel_s,
        sel_o,
        zero64,
        zero64,
        t_total,
        sel_n,
        cols,
    );
}

fn emit_linear_fp8(k: &mut PtxKernel, epi: LinearEpilogue) {
    let x = k.param_u64("x");
    let w = k.param_u64("w");
    let scales = k.param_u64("scales");
    let out = k.param_u64("out");
    let aux = k.param_u64("aux");
    let x_streams = k.param_u64("x_streams");
    let t_total = k.param_u32("t_total");
    let n = k.param_u32("n");
    let cols = k.param_u32("cols");
    let cid_x = k.ctaid_x();
    emit_linear_fp8_body(k, epi, cid_x, x, w, scales, out, aux, x_streams, t_total, n, cols);
}

#[allow(clippy::too_many_arguments)]
fn emit_linear_fp8_body(
    k: &mut PtxKernel,
    epi: LinearEpilogue,
    cid_x: PtxReg,
    x: PtxReg,
    w: PtxReg,
    scales: PtxReg,
    out: PtxReg,
    aux: PtxReg,
    x_streams: PtxReg,
    t_total: PtxReg,
    n: PtxReg,
    cols: PtxReg,
) {
    // Tensor Core MMA (`m16n8k16`) 8-warp FP8 GEMM:
    // 16 output rows/CTA (16 gate+up pairs for SwiGluPair), K_SLICE = 1024 (8 warps x 128 K).
    const T_CHUNK: usize = 8;
    const K_SLICE: usize = 1024;
    const K_SMEM_STRIDE: usize = 1032;

    k.set_maxntid(256);
    // SMEM: 32 B for x_scale[0..8] + 8 * 1032 * 2 = 16,512 B for conflict-free X_f16[8][1032].
    let smem = k.static_smem_u32(32 + T_CHUNK * K_SMEM_STRIDE * 2);
    let act_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {act_smem}, {smem}, 32;"));

    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_y = k.ctaid_y();

    let l_ep_done = k.label("ep_fp8_done");
    let t0 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {T_CHUNK};"));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_total};"));
    k.bra_if(p_t0, &l_ep_done);
    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_total}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {T_CHUNK};"));

    let gid = k.reg(PtxType::U32);
    let tig = k.reg(PtxType::U32);
    let quad_base = k.reg(PtxType::U32);
    let tig2 = k.reg(PtxType::U32);
    let tig4 = k.reg(PtxType::U32);
    let odd_tig = k.reg(PtxType::U32);
    let odd_tig_16 = k.reg(PtxType::U32);
    let p_tig_ge2 = k.reg(PtxType::Pred);
    let col0 = k.reg(PtxType::U32);
    let col1 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {gid}, {lane}, 2;"));
    k.emit(format!("and.b32 {tig}, {lane}, 3;"));
    k.emit(format!("and.b32 {quad_base}, {lane}, 28;"));
    k.emit(format!("shl.b32 {tig2}, {tig}, 1;"));
    k.emit(format!("shl.b32 {tig4}, {tig}, 4;"));
    k.emit(format!("and.b32 {odd_tig}, {tig}, 1;"));
    k.emit(format!("shl.b32 {odd_tig_16}, {odd_tig}, 4;"));
    k.emit(format!("setp.ge.u32 {p_tig_ge2}, {tig}, 2;"));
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
    k.emit(format!("setp.lt.u32 {p_lo}, {row_lo}, {n};"));
    k.emit(format!("setp.lt.u32 {p_hi}, {row_hi}, {n};"));

    let p_gid_t = k.reg(PtxType::Pred);
    let p_col0 = k.reg(PtxType::Pred);
    let p_col1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_gid_t}, {gid}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col0}, {col0}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col1}, {col1}, {t_cnt};"));

    let cols_rem15 = k.reg(PtxType::U32);
    let p_cols16 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {cols_rem15}, {cols}, 15;"));
    k.emit(format!("setp.eq.u32 {p_cols16}, {cols_rem15}, 0;"));

    let make_fp8_ptr = |k: &mut PtxKernel, r: PtxReg| -> PtxReg {
        let off = k.reg(PtxType::U64);
        let ptr = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {off}, {r}, {cols};"));
        k.emit(format!("add.u64 {ptr}, {w}, {off};"));
        ptr
    };
    let w_base_lo = make_fp8_ptr(k, row_lo);
    let w_base_hi = make_fp8_ptr(k, row_hi);
    let (w_up_lo, w_up_hi) = if epi.is_gated_pair() {
        let skip = k.reg(PtxType::U64);
        let u0 = k.reg(PtxType::U64);
        let u1 = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {skip}, {n}, {cols};"));
        k.emit(format!("add.u64 {u0}, {w_base_lo}, {skip};"));
        k.emit(format!("add.u64 {u1}, {w_base_hi}, {skip};"));
        (u0, u1)
    } else {
        (w_base_lo, w_base_hi)
    };

    let smem_b_base = k.reg(PtxType::U32);
    let b_k_start = k.reg(PtxType::U32);
    let b_el = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {b_k_start}, {wid}, 7;"));
    k.emit(format!("add.u32 {b_k_start}, {b_k_start}, {tig2};"));
    k.emit(format!("mad.lo.u32 {b_el}, {gid}, {K_SMEM_STRIDE}, {b_k_start};"));
    k.emit(format!("mad.lo.u32 {smem_b_base}, {b_el}, 2, {act_smem};"));

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let c8 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {c8}, 8;"));
    let lk_lane = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lk_lane}, {lane}, 5;"));

    let mut c_acc = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for r in &mut c_acc {
        *r = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {r}, 0f00000000;"));
    }
    let mut c_up = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    if epi.is_gated_pair() {
        for r in &mut c_up {
            *r = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {r}, 0f00000000;"));
        }
    }

    k.pdl_wait();
    let k0 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k0}, 0;"));
    let l_ks = k.label("ks_fp8");
    let l_ks_end = k.label("ks_fp8_end");
    let p_ks = k.reg(PtxType::Pred);
    k.emit_label(&l_ks);
    k.emit(format!("setp.ge.u32 {p_ks}, {k0}, {cols};"));
    k.bra_if(p_ks, &l_ks_end);

    // Parallel staging: warp `wid` (< t_cnt) loads 32 BF16 elements per lane into X_f16[wid][1032] + x_scale[wid].
    let p_stage = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_stage}, {wid}, {t_cnt};"));
    let l_stage_done = k.label("st_fp8_done");
    k.bra_if_not(p_stage, &l_stage_done);
    {
        let gt = k.reg(PtxType::U32);
        let gk = k.reg(PtxType::U32);
        let gk_end = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {wid};"));
        k.emit(format!("add.u32 {gk}, {k0}, {lk_lane};"));
        k.emit(format!("add.u32 {gk_end}, {gk}, 32;"));

        let xvals = k.reg_array(PtxType::F32, 32);
        for &xv in &xvals {
            k.emit(format!("mov.f32 {xv}, 0f00000000;"));
        }
        let p_full32 = k.reg(PtxType::Pred);
        k.emit(format!("setp.le.u32 {p_full32}, {gk_end}, {cols};"));
        let l_nf = k.label("nf_fp8");
        let l_ld_dn = k.label("ld_fp8_dn");
        k.bra_if_not(p_full32, &l_nf);
        {
            let g_off = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {g_off}, {gt}, {cols}, {gk};"));
            let mut xp = k.addr_add_u32_elem(x, g_off, 2);
            for ch in 0..4usize {
                let r_v = k.ld_global_nc_v4_b32(xp);
                for i in 0..4 {
                    let (a, b) = k.bf16x2_to_f32_pair(r_v[i]);
                    k.emit(format!("mov.f32 {}, {a};", xvals[ch * 8 + i * 2]));
                    k.emit(format!("mov.f32 {}, {b};", xvals[ch * 8 + i * 2 + 1]));
                }
                if ch < 3 {
                    xp = k.addr_add_u32_elem(xp, c8, 2);
                }
            }
            k.bra(&l_ld_dn);
        }
        k.emit_label(&l_nf);
        for j in 0..32u32 {
            let gk_j = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gk_j}, {gk}, {j};"));
            let p_in = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_in}, {gk_j}, {cols};"));
            let l_skj = k.label("skj_fp8");
            k.bra_if_not(p_in, &l_skj);
            let ge_j = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {ge_j}, {gt}, {cols}, {gk_j};"));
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

        let tsc_ptr = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {tsc_ptr}, {wid}, 4, {smem};"));
        k.emit(format!("@{p_l0} st.shared.f32 [{tsc_ptr}], {sc_t};"));

        let sx_off = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sx_off}, {wid}, {K_SMEM_STRIDE}, {lk_lane};"));
        k.emit(format!("mad.lo.u32 {sx_off}, {sx_off}, 2, {act_smem};"));
        for ch in 0..4usize {
            let mut h2_ch = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
            for i in 0..4 {
                let a = k.reg(PtxType::F32);
                let b = k.reg(PtxType::F32);
                k.emit(format!("mul.f32 {a}, {}, {inv_t};", xvals[ch * 8 + i * 2]));
                k.emit(format!("mul.f32 {b}, {}, {inv_t};", xvals[ch * 8 + i * 2 + 1]));
                h2_ch[i] = k.f32_pair_to_f16x2(a, b);
            }
            k.emit(format!(
                "st.shared.v4.b32 [{sx_off}+{}], {{{}, {}, {}, {}}};",
                ch * 16, h2_ch[0], h2_ch[1], h2_ch[2], h2_ch[3]
            ));
        }
    }
    k.emit_label(&l_stage_done);
    k.bar_sync();

    let w_k_off = k.reg(PtxType::U32);
    let k_warp = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_k_off}, {wid}, 7;"));
    k.emit(format!("add.u32 {k_warp}, {k0}, {w_k_off};"));
    let p_kwarp = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_kwarp}, {k_warp}, {cols};"));
    let l_after_mma = k.label("after_fp8_mma");
    k.bra_if(p_kwarp, &l_after_mma);

    let x_sc0 = k.reg(PtxType::F32);
    let x_sc1 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {x_sc0}, 0f3f800000;"));
    k.emit(format!("mov.f32 {x_sc1}, 0f3f800000;"));
    let p_xsc0 = k.reg(PtxType::U32);
    let p_xsc1 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {p_xsc0}, {col0}, 4, {smem};"));
    k.emit(format!("mad.lo.u32 {p_xsc1}, {col1}, 4, {smem};"));
    k.emit(format!("@{p_col0} ld.shared.f32 {x_sc0}, [{p_xsc0}];"));
    k.emit(format!("@{p_col1} ld.shared.f32 {x_sc1}, [{p_xsc1}];"));

    let emit_fp8_128k_pass =
        |k: &mut PtxKernel, wb_lo: PtxReg, wb_hi: PtxReg, acc: &mut [PtxReg; 4], tag: &str| {
            let mut slice_c = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
            for r in &mut slice_c {
                *r = k.reg(PtxType::F32);
                k.emit(format!("mov.f32 {r}, 0f00000000;"));
            }

            let load_fp8_row = |k: &mut PtxKernel,
                                p_row: PtxReg,
                                wb: PtxReg,
                                k_lane: PtxReg,
                                p_fast16: PtxReg,
                                rtag: &str|
             -> [PtxReg; 4] {
                let raw = [
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                ];
                for r in &raw {
                    k.emit(format!("mov.b32 {r}, 0;"));
                }
                let l_tail = k.label(&format!("{rtag}_tl"));
                let l_done = k.label(&format!("{rtag}_dn"));
                let p_f = k.reg(PtxType::Pred);
                k.emit(format!("and.pred {p_f}, {p_row}, {p_fast16};"));
                k.bra_if_not(p_f, &l_tail);
                {
                    let wp = k.addr_add_u32_elem(wb, k_lane, 1);
                    let fetched = k.ld_global_nc_v4_stream(wp, pol);
                    for (dst, src) in raw.iter().zip(fetched.iter()) {
                        k.emit(format!("mov.b32 {dst}, {src};"));
                    }
                    k.bra(&l_done);
                }
                k.emit_label(&l_tail);
                {
                    let l_sk_row = k.label(&format!("{rtag}_skr"));
                    k.bra_if_not(p_row, &l_sk_row);
                    for wi in 0..4u32 {
                        let w_acc = k.reg(PtxType::U32);
                        k.emit(format!("mov.u32 {w_acc}, 0;"));
                        for bj in 0..4u32 {
                            let b_col = k.reg(PtxType::U32);
                            k.emit(format!("add.u32 {b_col}, {k_lane}, {};", wi * 4 + bj));
                            let p_bin = k.reg(PtxType::Pred);
                            k.emit(format!("setp.lt.u32 {p_bin}, {b_col}, {cols};"));
                            let l_skb = k.label(&format!("{rtag}_sb_{wi}_{bj}"));
                            k.bra_if_not(p_bin, &l_skb);
                            let bp = k.addr_add_u32_elem(wb, b_col, 1);
                            let bval = k.reg(PtxType::U32);
                            let bsh = k.reg(PtxType::U32);
                            k.emit(format!("ld.global.nc.u8 {bval}, [{bp}];"));
                            k.emit(format!("shl.b32 {bsh}, {bval}, {};", bj * 8));
                            k.emit(format!("or.b32 {w_acc}, {w_acc}, {bsh};"));
                            k.emit_label(&l_skb);
                        }
                        k.emit(format!("mov.b32 {}, {w_acc};", raw[wi as usize]));
                    }
                    k.emit_label(&l_sk_row);
                }
                k.emit_label(&l_done);
                raw
            };

            for c64 in 0..2usize {
                let k_chunk = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {k_chunk}, {k_warp}, {};", (c64 as u32) * 64));
                let p_kc = k.reg(PtxType::Pred);
                let l_skip_c64 = k.label(&format!("{tag}_sk64_{c64}"));
                k.emit(format!("setp.ge.u32 {p_kc}, {k_chunk}, {cols};"));
                k.bra_if(p_kc, &l_skip_c64);

                let k_lane = k.reg(PtxType::U32);
                let k_lane_end = k.reg(PtxType::U32);
                let p_kl16 = k.reg(PtxType::Pred);
                let p_fast16 = k.reg(PtxType::Pred);
                k.emit(format!("add.u32 {k_lane}, {k_chunk}, {tig4};"));
                k.emit(format!("add.u32 {k_lane_end}, {k_lane}, 16;"));
                k.emit(format!("setp.le.u32 {p_kl16}, {k_lane_end}, {cols};"));
                k.emit(format!("and.pred {p_fast16}, {p_cols16}, {p_kl16};"));

                let raw_lo = load_fp8_row(
                    k,
                    p_lo,
                    wb_lo,
                    k_lane,
                    p_fast16,
                    &format!("{tag}_lo_{c64}"),
                );
                let raw_hi = load_fp8_row(
                    k,
                    p_hi,
                    wb_hi,
                    k_lane,
                    p_fast16,
                    &format!("{tag}_hi_{c64}"),
                );

                for sub in 0..4usize {
                    let k_sub = k.reg(PtxType::U32);
                    let p_ksub = k.reg(PtxType::Pred);
                    k.emit(format!("add.u32 {k_sub}, {k_chunk}, {};", (sub as u32) * 16));
                    k.emit(format!("setp.ge.u32 {p_ksub}, {k_sub}, {cols};"));
                    k.bra_if(p_ksub, &l_skip_c64);

                    let src_lane = k.reg(PtxType::U32);
                    k.emit(format!("add.u32 {src_lane}, {quad_base}, {};", sub as u32));

                    let shfl_select_pair =
                        |k: &mut PtxKernel, w_pair0: PtxReg, w_pair1: PtxReg| -> PtxReg {
                            let s0 = k.reg(PtxType::B32);
                            let s1 = k.reg(PtxType::B32);
                            let sel = k.reg(PtxType::B32);
                            let sh = k.reg(PtxType::U32);
                            k.emit(format!("shfl.sync.idx.b32 {s0}, {w_pair0}, {src_lane}, 31, -1;"));
                            k.emit(format!("shfl.sync.idx.b32 {s1}, {w_pair1}, {src_lane}, 31, -1;"));
                            k.emit(format!("selp.b32 {sel}, {s1}, {s0}, {p_tig_ge2};"));
                            k.emit(format!("shr.u32 {sh}, {sel}, {odd_tig_16};"));
                            k.e4m3x2_lo_u32_to_f16x2(sh)
                        };

                    let a0 = shfl_select_pair(k, raw_lo[0], raw_lo[1]);
                    let a2 = shfl_select_pair(k, raw_lo[2], raw_lo[3]);
                    let a1 = shfl_select_pair(k, raw_hi[0], raw_hi[1]);
                    let a3 = shfl_select_pair(k, raw_hi[2], raw_hi[3]);

                    let b0 = k.reg(PtxType::B32);
                    let b1 = k.reg(PtxType::B32);
                    k.emit(format!("mov.b32 {b0}, 0;"));
                    k.emit(format!("mov.b32 {b1}, 0;"));
                    let off0 = (c64 * 4 + sub) * 32;
                    let off1 = off0 + 16;
                    k.emit(format!("@{p_gid_t} ld.shared.b32 {b0}, [{smem_b_base}+{off0}];"));
                    k.emit(format!("@{p_gid_t} ld.shared.b32 {b1}, [{smem_b_base}+{off1}];"));

                    k.mma_m16n8k16_f16_f32([a0, a1, a2, a3], [b0, b1], slice_c, slice_c);
                }

                k.emit_label(&l_skip_c64);
            }

            k.emit(format!("fma.rn.f32 {}, {}, {x_sc0}, {};", acc[0], slice_c[0], acc[0]));
            k.emit(format!("fma.rn.f32 {}, {}, {x_sc1}, {};", acc[1], slice_c[1], acc[1]));
            k.emit(format!("fma.rn.f32 {}, {}, {x_sc0}, {};", acc[2], slice_c[2], acc[2]));
            k.emit(format!("fma.rn.f32 {}, {}, {x_sc1}, {};", acc[3], slice_c[3], acc[3]));
        };

    emit_fp8_128k_pass(k, w_base_lo, w_base_hi, &mut c_acc, "main");
    if epi.is_gated_pair() {
        emit_fp8_128k_pass(k, w_up_lo, w_up_hi, &mut c_up, "up");
    }

    k.emit_label(&l_after_mma);
    k.bar_sync();

    k.emit(format!("add.u32 {k0}, {k0}, {K_SLICE};"));
    k.bra(&l_ks);
    k.emit_label(&l_ks_end);

    emit_mma_16x8_splitk_epilogue(
        k,
        epi,
        act_smem,
        tid,
        wid,
        gid,
        col0,
        t0,
        t_cnt,
        row_base,
        n,
        &c_acc,
        if epi.is_gated_pair() {
            Some(&c_up)
        } else {
            None
        },
        scales,
        scales,
        true,
        8,
        out,
        aux,
        x_streams,
    );

    k.emit_label(&l_ep_done);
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
    let out_mul_up = if epi.is_gated_pair() {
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
    let limit = if epi.is_gated_pair() {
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
    if epi.is_gated_pair() {
        let p_w = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_w}, {p_r0}, {p_l0};"));
        let gs = if epi == LinearEpilogue::GeGluPair {
            k.gelu_tanh_f32(r_sum0)
        } else {
            k.silu_f32(r_sum0)
        };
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
        false,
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

fn emit_linear_nvfp4_4way_32r_t8(k: &mut PtxKernel) {
    let (cid_local, x, wp, ws, s2, out, zero64, n, t_total, cols, had) = emit_4way_select(k, true);
    emit_linear_nvfp4_body(
        k,
        LinearEpilogue::StoreBf16,
        true,
        cid_local,
        x,
        wp,
        ws,
        s2,
        out,
        zero64,
        zero64,
        t_total.expect("t_total parameter required for linear_nvfp4_4way_32r_t8"),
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
        false,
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
fn emit_mma_16x8_splitk_epilogue(
    k: &mut PtxKernel,
    epi: LinearEpilogue,
    act_smem: PtxReg,
    tid: PtxReg,
    wid: PtxReg,
    gid: PtxReg,
    col0: PtxReg,
    t0: PtxReg,
    t_cnt: PtxReg,
    row_base: PtxReg,
    n: PtxReg,
    c: &[PtxReg; 4],
    c_up: Option<&[PtxReg; 4]>,
    scale_main: PtxReg,
    scale_up: PtxReg,
    is_per_row_scale: bool,
    num_warps: usize,
    out: PtxReg,
    aux: PtxReg,
    x_streams: PtxReg,
) {
    debug_assert!(num_warps == 4 || num_warps == 8);
    let up_smem_stride = (num_warps * 512) as u32;

    // Store each warp's [16, 8] F32 accumulators into act_smem (`wid * 512` B per warp).
    let st_lo = k.reg(PtxType::U32);
    let w_off = k.reg(PtxType::U32);
    let g_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_off}, {wid}, 9;"));
    k.emit(format!("shl.b32 {g_off}, {gid}, 5;"));
    k.emit(format!("add.u32 {st_lo}, {act_smem}, {w_off};"));
    k.emit(format!("add.u32 {st_lo}, {st_lo}, {g_off};"));
    k.emit(format!("mad.lo.u32 {st_lo}, {col0}, 4, {st_lo};"));
    k.emit(format!("st.shared.v2.f32 [{st_lo}], {{{}, {}}};", c[0], c[1]));
    k.emit(format!("st.shared.v2.f32 [{st_lo}+256], {{{}, {}}};", c[2], c[3]));
    if let Some(cu) = c_up {
        k.emit(format!(
            "st.shared.v2.f32 [{st_lo}+{up_smem_stride}], {{{}, {}}};",
            cu[0], cu[1]
        ));
        k.emit(format!(
            "st.shared.v2.f32 [{st_lo}+{}], {{{}, {}}};",
            up_smem_stride + 256,
            cu[2],
            cu[3]
        ));
    }
    k.bar_sync();

    let l_ep_after = k.label("ep_after");
    if num_warps == 8 {
        let p_act_tid = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_act_tid}, {tid}, 128;"));
        k.bra_if_not(p_act_tid, &l_ep_after);
    }

    // Coalesced half-warp mapping: t_loc = tid >> 4 (0..7), r_loc = tid & 15 (0..15).
    let r_loc = k.reg(PtxType::U32);
    let t_loc = k.reg(PtxType::U32);
    let row_out = k.reg(PtxType::U32);
    let gt = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {t_loc}, {tid}, 4;"));
    k.emit(format!("and.b32 {r_loc}, {tid}, 15;"));
    k.emit(format!("add.u32 {row_out}, {row_base}, {r_loc};"));
    k.emit(format!("add.u32 {gt}, {t0}, {t_loc};"));
    let p_row_out = k.reg(PtxType::Pred);
    let p_t_out = k.reg(PtxType::Pred);
    let p_w = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row_out}, {row_out}, {n};"));
    k.emit(format!("setp.lt.u32 {p_t_out}, {t_loc}, {t_cnt};"));
    k.emit(format!("and.pred {p_w}, {p_row_out}, {p_t_out};"));

    let smem_idx = k.reg(PtxType::U32);
    let base_red = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {smem_idx}, {r_loc}, 8, {t_loc};"));
    k.emit(format!("mad.lo.u32 {base_red}, {smem_idx}, 4, {act_smem};"));

    let sum_warps = |k: &mut PtxKernel, extra_off: u32| -> PtxReg {
        let mut vs = Vec::with_capacity(num_warps);
        for w in 0..num_warps {
            let v = k.reg(PtxType::F32);
            let off = extra_off + (w as u32) * 512;
            k.emit(format!("ld.shared.f32 {v}, [{base_red}+{off}];"));
            vs.push(v);
        }
        let s01 = k.reg(PtxType::F32);
        let s23 = k.reg(PtxType::F32);
        let s0123 = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {s01}, {}, {};", vs[0], vs[1]));
        k.emit(format!("add.f32 {s23}, {}, {};", vs[2], vs[3]));
        k.emit(format!("add.f32 {s0123}, {s01}, {s23};"));
        if num_warps == 8 {
            let s45 = k.reg(PtxType::F32);
            let s67 = k.reg(PtxType::F32);
            let s4567 = k.reg(PtxType::F32);
            let dot = k.reg(PtxType::F32);
            k.emit(format!("add.f32 {s45}, {}, {};", vs[4], vs[5]));
            k.emit(format!("add.f32 {s67}, {}, {};", vs[6], vs[7]));
            k.emit(format!("add.f32 {s4567}, {s45}, {s67};"));
            k.emit(format!("add.f32 {dot}, {s0123}, {s4567};"));
            dot
        } else {
            s0123
        }
    };

    let dot = sum_warps(k, 0);
    let sum = k.reg(PtxType::F32);
    if is_per_row_scale {
        let sc = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {sc}, 0f3f800000;"));
        let sp = k.addr_add_u32_elem(scale_main, row_out, 4);
        k.emit(format!("@{p_row_out} ld.global.nc.f32 {sc}, [{sp}];"));
        k.emit(format!("mul.f32 {sum}, {dot}, {sc};"));
    } else {
        k.emit(format!("mul.f32 {sum}, {dot}, {scale_main};"));
    }

    if epi.is_gated_pair() {
        let udot = sum_warps(k, up_smem_stride);
        let usum = k.reg(PtxType::F32);
        if is_per_row_scale {
            let row_up = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {row_up}, {row_out}, {n};"));
            let sc_u = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {sc_u}, 0f3f800000;"));
            let sp_u = k.addr_add_u32_elem(scale_up, row_up, 4);
            k.emit(format!("@{p_row_out} ld.global.nc.f32 {sc_u}, [{sp_u}];"));
            k.emit(format!("mul.f32 {usum}, {udot}, {sc_u};"));
        } else {
            k.emit(format!("mul.f32 {usum}, {udot}, {scale_up};"));
        }
        let gs = if epi == LinearEpilogue::GeGluPair {
            k.gelu_tanh_f32(sum)
        } else {
            k.silu_f32(sum)
        };
        let sw = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {sw}, {gs}, {usum};"));
        let l_sk = k.label("sw_sk");
        k.bra_if_not(p_w, &l_sk);
        let elem = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {elem}, {gt}, {n}, {row_out};"));
        let dp = k.addr_add_u32_elem(out, elem, 2);
        let bf = k.f32_to_bf16(sw);
        k.emit(format!("st.global.b16 [{dp}], {bf};"));
        k.emit_label(&l_sk);
    } else {
        emit_linear_epilogue_store(k, epi, p_w, gt, row_out, n, sum, out, aux, x_streams);
    }
    k.emit_label(&l_ep_after);
}

#[allow(clippy::too_many_arguments)]
fn emit_linear_nvfp4_body(
    k: &mut PtxKernel,
    epi: LinearEpilogue,
    two_tiles: bool,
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
    debug_assert!(!two_tiles || epi == LinearEpilogue::StoreBf16);
    // Tensor Core MMA (`m16n8k16`) 8-warp NVFP4 GEMM:
    // 16 (or 32 when two_tiles) output rows/CTA, K_SLICE = 1024 (8 warps x 128 K).
    const T_CHUNK: usize = 8;
    const K_SLICE: usize = 1024;
    const K_SMEM_STRIDE: usize = 1032;

    k.set_maxntid(256);
    // SMEM: 64 B for x_scale[8][2] + 8 * 1032 * 2 = 16,512 B for conflict-free X_f16[8][1032].
    let smem = k.static_smem_u32(64 + T_CHUNK * K_SMEM_STRIDE * 2);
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
    let sc2_up = if epi.is_gated_pair() {
        let r = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {r}, [{scale2_ptr}+4];"));
        r
    } else {
        sc2
    };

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
    let row_shift = if two_tiles { 5u32 } else { 4u32 };
    k.emit(format!("shl.b32 {row_base}, {cid_x}, {row_shift};"));
    k.emit(format!("add.u32 {row_lo}, {row_base}, {gid};"));
    k.emit(format!("add.u32 {row_hi}, {row_lo}, 8;"));
    let p_lo = k.reg(PtxType::Pred);
    let p_hi = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_lo}, {row_lo}, {n};"));
    k.emit(format!("setp.lt.u32 {p_hi}, {row_hi}, {n};"));

    let p_gid_t = k.reg(PtxType::Pred);
    let p_col0 = k.reg(PtxType::Pred);
    let p_col1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_gid_t}, {gid}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col0}, {col0}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col1}, {col1}, {t_cnt};"));

    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    let cols_rem31 = k.reg(PtxType::U32);
    let p_cols32 = k.reg(PtxType::Pred);
    k.emit(format!("shr.u32 {half_cols}, {cols}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {cols}, 4;"));
    k.emit(format!("and.b32 {cols_rem31}, {cols}, 31;"));
    k.emit(format!("setp.eq.u32 {p_cols32}, {cols_rem31}, 0;"));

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
    let (w_base_lo, s_base_lo) = make_row_ptrs(k, row_lo);
    let (w_base_hi, s_base_hi) = make_row_ptrs(k, row_hi);
    let (p_lo1, p_hi1, w_base_lo1, s_base_lo1, w_base_hi1, s_base_hi1) = if two_tiles {
        let row_lo1 = k.reg(PtxType::U32);
        let row_hi1 = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {row_lo1}, {row_lo}, 16;"));
        k.emit(format!("add.u32 {row_hi1}, {row_hi}, 16;"));
        let p0 = k.reg(PtxType::Pred);
        let p1 = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p0}, {row_lo1}, {n};"));
        k.emit(format!("setp.lt.u32 {p1}, {row_hi1}, {n};"));
        let (wl1, sl1) = make_row_ptrs(k, row_lo1);
        let (wh1, sh1) = make_row_ptrs(k, row_hi1);
        (Some(p0), Some(p1), Some(wl1), Some(sl1), Some(wh1), Some(sh1))
    } else {
        (None, None, None, None, None, None)
    };
    let (w_up_lo, s_up_lo, w_up_hi, s_up_hi) = if epi.is_gated_pair() {
        let w_skip = k.reg(PtxType::U64);
        let s_skip = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {w_skip}, {n}, {half_cols};"));
        k.emit(format!("mul.wide.u32 {s_skip}, {n}, {blk_cols};"));
        let w0 = k.reg(PtxType::U64);
        let w1 = k.reg(PtxType::U64);
        let s0 = k.reg(PtxType::U64);
        let s1 = k.reg(PtxType::U64);
        k.emit(format!("add.u64 {w0}, {w_base_lo}, {w_skip};"));
        k.emit(format!("add.u64 {w1}, {w_base_hi}, {w_skip};"));
        k.emit(format!("add.u64 {s0}, {s_base_lo}, {s_skip};"));
        k.emit(format!("add.u64 {s1}, {s_base_hi}, {s_skip};"));
        (w0, s0, w1, s1)
    } else {
        (w_base_lo, s_base_lo, w_base_hi, s_base_hi)
    };

    let smem_b_base = k.reg(PtxType::U32);
    let b_k_start = k.reg(PtxType::U32);
    let b_el = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {b_k_start}, {wid}, 7;"));
    k.emit(format!("add.u32 {b_k_start}, {b_k_start}, {tig2};"));
    k.emit(format!("mad.lo.u32 {b_el}, {gid}, {K_SMEM_STRIDE}, {b_k_start};"));
    k.emit(format!("mad.lo.u32 {smem_b_base}, {b_el}, 2, {act_smem};"));

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let c8 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {c8}, 8;"));
    let lk_lane = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lk_lane}, {lane}, 4;"));

    let mut zeros = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut c_acc = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for i in 0..4 {
        zeros[i] = k.reg(PtxType::F32);
        c_acc[i] = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {}, 0f00000000;", zeros[i]));
        k.emit(format!("mov.f32 {}, 0f00000000;", c_acc[i]));
    }
    let mut c_acc1 = if two_tiles {
        let mut arr = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
        for r in &mut arr {
            *r = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {r}, 0f00000000;"));
        }
        Some(arr)
    } else {
        None
    };
    let mut c_up = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    if epi.is_gated_pair() {
        for r in &mut c_up {
            *r = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {r}, 0f00000000;"));
        }
    }

    k.pdl_wait();

    let k0 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k0}, 0;"));
    let l_ks = k.label("ks_mma");
    let l_ks_end = k.label("ks_mma_end");
    let p_ks = k.reg(PtxType::Pred);
    k.emit_label(&l_ks);
    k.emit(format!("setp.ge.u32 {p_ks}, {k0}, {cols};"));
    k.bra_if(p_ks, &l_ks_end);

    // Parallel staging: warp `wid` (< t_cnt) stages X[wid, k0..k0+1024] in 2 x 512 subpasses -> x_scale[wid][0..2].
    let p_stage = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_stage}, {wid}, {t_cnt};"));
    let l_stage_done = k.label("st_nv_done");
    k.bra_if_not(p_stage, &l_stage_done);
    {
        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {wid};"));
        for sub in 0..2u32 {
            let k_sub_base = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {k_sub_base}, {k0}, {};", sub * 512));
            let l_sub_skip = k.label(&format!("nv_sub_sk_{sub}"));
            if sub == 1 {
                let p_sub = k.reg(PtxType::Pred);
                k.emit(format!("setp.ge.u32 {p_sub}, {k_sub_base}, {cols};"));
                k.bra_if(p_sub, &l_sub_skip);
            }

            let gk = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gk}, {k_sub_base}, {lk_lane};"));
            let p_kin = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_kin}, {gk}, {cols};"));

            let xvals = k.reg_array(PtxType::F32, 16);
            for &xv in &xvals {
                k.emit(format!("mov.f32 {xv}, 0f00000000;"));
            }
            let lmax = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {lmax}, 0f00000000;"));
            let l_xz = k.label(&format!("xz_nv_{sub}"));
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

            let sc_slot = k.reg(PtxType::U32);
            let tsc_ptr = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {sc_slot}, {wid}, 2, {sub};"));
            k.emit(format!("mad.lo.u32 {tsc_ptr}, {sc_slot}, 4, {smem};"));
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
    k.emit_label(&l_stage_done);
    k.bar_sync();

    let w_k_off = k.reg(PtxType::U32);
    let k_warp = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_k_off}, {wid}, 7;"));
    k.emit(format!("add.u32 {k_warp}, {k0}, {w_k_off};"));
    let p_kwarp = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_kwarp}, {k_warp}, {cols};"));
    let l_after_mma = k.label("after_nv_mma");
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
    k.emit(format!("mad.lo.u32 {p_xsc0}, {sc_idx0}, 4, {smem};"));
    k.emit(format!("mad.lo.u32 {p_xsc1}, {sc_idx1}, 4, {smem};"));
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

    let emit_nvfp4_128k_pass =
        |k: &mut PtxKernel, p_lo_t: PtxReg, wb_lo: PtxReg, sb_lo: PtxReg, p_hi_t: PtxReg, wb_hi: PtxReg, sb_hi: PtxReg, acc: &mut [PtxReg; 4], tag: &str| {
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

            let (raw_lo, fs_lo0, fs_lo1) = load_nvfp4_row(k, p_lo_t, wb_lo, sb_lo, &format!("{tag}_lo"));
            let (raw_hi, fs_hi0, fs_hi1) = load_nvfp4_row(k, p_hi_t, wb_hi, sb_hi, &format!("{tag}_hi"));
            let fs_lo0_b = k.reg(PtxType::B32);
            let fs_lo1_b = k.reg(PtxType::B32);
            let fs_hi0_b = k.reg(PtxType::B32);
            let fs_hi1_b = k.reg(PtxType::B32);
            k.emit(format!("mov.b32 {fs_lo0_b}, {fs_lo0};"));
            k.emit(format!("mov.b32 {fs_lo1_b}, {fs_lo1};"));
            k.emit(format!("mov.b32 {fs_hi0_b}, {fs_hi0};"));
            k.emit(format!("mov.b32 {fs_hi1_b}, {fs_hi1};"));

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
        };

    emit_nvfp4_128k_pass(
        k,
        p_lo,
        w_base_lo,
        s_base_lo,
        p_hi,
        w_base_hi,
        s_base_hi,
        &mut c_acc,
        "main",
    );
    if two_tiles {
        emit_nvfp4_128k_pass(
            k,
            p_lo1.unwrap(),
            w_base_lo1.unwrap(),
            s_base_lo1.unwrap(),
            p_hi1.unwrap(),
            w_base_hi1.unwrap(),
            s_base_hi1.unwrap(),
            c_acc1.as_mut().unwrap(),
            "tile1",
        );
    } else if epi.is_gated_pair() {
        emit_nvfp4_128k_pass(
            k,
            p_lo,
            w_up_lo,
            s_up_lo,
            p_hi,
            w_up_hi,
            s_up_hi,
            &mut c_up,
            "up",
        );
    }

    k.emit_label(&l_after_mma);
    k.bar_sync();

    k.emit(format!("add.u32 {k0}, {k0}, {K_SLICE};"));
    k.bra(&l_ks);
    k.emit_label(&l_ks_end);

    if two_tiles {
        let c1 = c_acc1.as_ref().unwrap();
        let st_lo = k.reg(PtxType::U32);
        let w_off = k.reg(PtxType::U32);
        let g_off = k.reg(PtxType::U32);
        k.emit(format!("shl.b32 {w_off}, {wid}, 9;"));
        k.emit(format!("shl.b32 {g_off}, {gid}, 5;"));
        k.emit(format!("add.u32 {st_lo}, {act_smem}, {w_off};"));
        k.emit(format!("add.u32 {st_lo}, {st_lo}, {g_off};"));
        k.emit(format!("mad.lo.u32 {st_lo}, {col0}, 4, {st_lo};"));
        k.emit(format!("st.shared.v2.f32 [{st_lo}], {{{}, {}}};", c_acc[0], c_acc[1]));
        k.emit(format!("st.shared.v2.f32 [{st_lo}+256], {{{}, {}}};", c_acc[2], c_acc[3]));
        k.emit(format!("st.shared.v2.f32 [{st_lo}+4096], {{{}, {}}};", c1[0], c1[1]));
        k.emit(format!("st.shared.v2.f32 [{st_lo}+4352], {{{}, {}}};", c1[2], c1[3]));
        k.bar_sync();

        let tile_ep = k.reg(PtxType::U32);
        let tid128 = k.reg(PtxType::U32);
        let tile_r = k.reg(PtxType::U32);
        let tile_smem = k.reg(PtxType::U32);
        let t_loc = k.reg(PtxType::U32);
        let r_loc = k.reg(PtxType::U32);
        let row_out = k.reg(PtxType::U32);
        let gt = k.reg(PtxType::U32);
        k.emit(format!("shr.u32 {tile_ep}, {tid}, 7;"));
        k.emit(format!("and.b32 {tid128}, {tid}, 127;"));
        k.emit(format!("shl.b32 {tile_r}, {tile_ep}, 4;"));
        k.emit(format!("shl.b32 {tile_smem}, {tile_ep}, 12;"));
        k.emit(format!("shr.u32 {t_loc}, {tid128}, 4;"));
        k.emit(format!("and.b32 {r_loc}, {tid128}, 15;"));
        k.emit(format!("add.u32 {row_out}, {row_base}, {tile_r};"));
        k.emit(format!("add.u32 {row_out}, {row_out}, {r_loc};"));
        k.emit(format!("add.u32 {gt}, {t0}, {t_loc};"));

        let p_row_out = k.reg(PtxType::Pred);
        let p_t_out = k.reg(PtxType::Pred);
        let p_w = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_row_out}, {row_out}, {n};"));
        k.emit(format!("setp.lt.u32 {p_t_out}, {t_loc}, {t_cnt};"));
        k.emit(format!("and.pred {p_w}, {p_row_out}, {p_t_out};"));
        k.bra_if_not(p_w, &l_ep_done);

        let smem_idx = k.reg(PtxType::U32);
        let base_red = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {smem_idx}, {r_loc}, 8, {t_loc};"));
        k.emit(format!("mad.lo.u32 {base_red}, {smem_idx}, 4, {act_smem};"));
        k.emit(format!("add.u32 {base_red}, {base_red}, {tile_smem};"));
        let mut vs = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
        for w in 0..8usize {
            vs[w] = k.reg(PtxType::F32);
            k.emit(format!("ld.shared.f32 {}, [{base_red}+{}];", vs[w], (w as u32) * 512));
        }
        let s01 = k.reg(PtxType::F32);
        let s23 = k.reg(PtxType::F32);
        let s45 = k.reg(PtxType::F32);
        let s67 = k.reg(PtxType::F32);
        let s0123 = k.reg(PtxType::F32);
        let s4567 = k.reg(PtxType::F32);
        let dot = k.reg(PtxType::F32);
        let sum = k.reg(PtxType::F32);
        k.emit(format!("add.f32 {s01}, {}, {};", vs[0], vs[1]));
        k.emit(format!("add.f32 {s23}, {}, {};", vs[2], vs[3]));
        k.emit(format!("add.f32 {s45}, {}, {};", vs[4], vs[5]));
        k.emit(format!("add.f32 {s67}, {}, {};", vs[6], vs[7]));
        k.emit(format!("add.f32 {s0123}, {s01}, {s23};"));
        k.emit(format!("add.f32 {s4567}, {s45}, {s67};"));
        k.emit(format!("add.f32 {dot}, {s0123}, {s4567};"));
        k.emit(format!("mul.f32 {sum}, {dot}, {sc2};"));

        let out_elem = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {out_elem}, {gt}, {n}, {row_out};"));
        let dp = k.addr_add_u32_elem(out, out_elem, 2);
        let bf = k.f32_to_bf16(sum);
        k.emit(format!("st.global.b16 [{dp}], {bf};"));
    } else {
        emit_mma_16x8_splitk_epilogue(
            k,
            epi,
            act_smem,
            tid,
            wid,
            gid,
            col0,
            t0,
            t_cnt,
            row_base,
            n,
            &c_acc,
            if epi.is_gated_pair() {
                Some(&c_up)
            } else {
                None
            },
            sc2,
            sc2_up,
            false,
            8,
            out,
            aux,
            x_streams,
        );
    }

    k.emit_label(&l_ep_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Deterministic 4-warp Split-K NVFP4 Tensor Core MMA (`m16n8k16_f16_f32`) partial GEMM.
/// Each CTA covers 16 output rows x 8 tokens x 512 K across 4 warps (128 threads, `8352 B` static SMEM)
/// and writes FP32 partial sums `part_out[(k_split * t_total + gt) * n + row]`.
fn emit_linear_nvfp4_splitk_f32(k: &mut PtxKernel) {
    const T_CHUNK: usize = 8;
    const K_SMEM_STRIDE: usize = 520;

    let x = k.param_u64("x");
    let w_packed = k.param_u64("w_packed");
    let w_scales = k.param_u64("w_scales");
    let scale2_ptr = k.param_u64("scale2_ptr");
    let part_out = k.param_u64("part_out");
    let t_total = k.param_u32("t_total");
    let n = k.param_u32("n");
    let cols = k.param_u32("cols");
    let use_hadamard = k.param_u32("use_hadamard");

    k.set_maxntid(128);
    let smem = k.static_smem_u32(32 + T_CHUNK * K_SMEM_STRIDE * 2);
    let act_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {act_smem}, {smem}, 32;"));

    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let cid_z = k.ctaid_z();

    let l_done = k.label("sk_nv_done");
    let t0 = k.reg(PtxType::U32);
    let k0 = k.reg(PtxType::U32);
    let row_base = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", T_CHUNK as u32));
    k.emit(format!("shl.b32 {k0}, {cid_z}, 9;"));
    k.emit(format!("shl.b32 {row_base}, {cid_x}, 4;"));
    let p_t0 = k.reg(PtxType::Pred);
    let p_k0 = k.reg(PtxType::Pred);
    let p_r0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_total};"));
    k.emit(format!("setp.ge.u32 {p_k0}, {k0}, {cols};"));
    k.emit(format!("setp.ge.u32 {p_r0}, {row_base}, {n};"));
    k.bra_if(p_t0, &l_done);
    k.bra_if(p_k0, &l_done);
    k.bra_if(p_r0, &l_done);
    k.pdl_wait();

    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_total}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", T_CHUNK as u32));

    let sc2 = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc2}, [{scale2_ptr}];"));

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

    let row_lo = k.reg(PtxType::U32);
    let row_hi = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {row_lo}, {row_base}, {gid};"));
    k.emit(format!("add.u32 {row_hi}, {row_lo}, 8;"));
    let p_lo = k.reg(PtxType::Pred);
    let p_hi = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_lo}, {row_lo}, {n};"));
    k.emit(format!("setp.lt.u32 {p_hi}, {row_hi}, {n};"));

    let p_gid_t = k.reg(PtxType::Pred);
    let p_col0 = k.reg(PtxType::Pred);
    let p_col1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_gid_t}, {gid}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col0}, {col0}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col1}, {col1}, {t_cnt};"));

    let half_cols = k.reg(PtxType::U32);
    let blk_cols = k.reg(PtxType::U32);
    let cols_rem31 = k.reg(PtxType::U32);
    let p_cols32 = k.reg(PtxType::Pred);
    k.emit(format!("shr.u32 {half_cols}, {cols}, 1;"));
    k.emit(format!("shr.u32 {blk_cols}, {cols}, 4;"));
    k.emit(format!("and.b32 {cols_rem31}, {cols}, 31;"));
    k.emit(format!("setp.eq.u32 {p_cols32}, {cols_rem31}, 0;"));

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
    let (w_base_lo, s_base_lo) = make_row_ptrs(k, row_lo);
    let (w_base_hi, s_base_hi) = make_row_ptrs(k, row_hi);

    let smem_b_base = k.reg(PtxType::U32);
    let b_k_start = k.reg(PtxType::U32);
    let b_el = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {b_k_start}, {wid}, 7;"));
    k.emit(format!("add.u32 {b_k_start}, {b_k_start}, {tig2};"));
    k.emit(format!("mad.lo.u32 {b_el}, {gid}, {K_SMEM_STRIDE}, {b_k_start};"));
    k.emit(format!("mad.lo.u32 {smem_b_base}, {b_el}, 2, {act_smem};"));

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let c8 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {c8}, 8;"));
    let lk_lane = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lk_lane}, {lane}, 4;"));

    let mut zeros = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    let mut c_acc = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for i in 0..4 {
        zeros[i] = k.reg(PtxType::F32);
        c_acc[i] = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {}, 0f00000000;", zeros[i]));
        k.emit(format!("mov.f32 {}, 0f00000000;", c_acc[i]));
    }

    // 4 warps stage X[t0..t0+t_cnt, k0..k0+512] across 2 iterations for up to 8 tokens.
    let t_cur = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t_cur}, {wid};"));
    let l_st = k.label("st_nv_sk");
    let l_st_end = k.label("st_nv_sk_end");
    let p_st = k.reg(PtxType::Pred);
    k.emit_label(&l_st);
    k.emit(format!("setp.ge.u32 {p_st}, {t_cur}, {t_cnt};"));
    k.bra_if(p_st, &l_st_end);
    {
        let gt = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {t_cur};"));
        let gk = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gk}, {k0}, {lk_lane};"));
        let p_kin = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_kin}, {gk}, {cols};"));

        let xvals = k.reg_array(PtxType::F32, 16);
        for &xv in &xvals {
            k.emit(format!("mov.f32 {xv}, 0f00000000;"));
        }
        let lmax = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {lmax}, 0f00000000;"));
        let l_xz = k.label("xz_nv_sk");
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
        k.emit(format!("mad.lo.u32 {sx_off}, {t_cur}, {K_SMEM_STRIDE}, {lk_lane};"));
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
    k.emit(format!("add.u32 {t_cur}, {t_cur}, 4;"));
    k.bra(&l_st);
    k.emit_label(&l_st_end);
    k.bar_sync();

    let w_k_off = k.reg(PtxType::U32);
    let k_warp = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_k_off}, {wid}, 7;"));
    k.emit(format!("add.u32 {k_warp}, {k0}, {w_k_off};"));
    let p_kwarp = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_kwarp}, {k_warp}, {cols};"));
    let l_after_mma = k.label("after_sk_nv_mma");
    k.bra_if(p_kwarp, &l_after_mma);

    let x_sc0 = k.reg(PtxType::F32);
    let x_sc1 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {x_sc0}, 0f3f800000;"));
    k.emit(format!("mov.f32 {x_sc1}, 0f3f800000;"));
    let p_xsc0 = k.reg(PtxType::U32);
    let p_xsc1 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {p_xsc0}, {col0}, 4, {smem};"));
    k.emit(format!("mad.lo.u32 {p_xsc1}, {col1}, 4, {smem};"));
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

    let load_nvfp4_row =
        |k: &mut PtxKernel, p_row: PtxReg, wb: PtxReg, sb: PtxReg, rtag: &str|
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
            let l_ld_done = k.label(&format!("{rtag}_dn"));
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
                k.bra(&l_ld_done);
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
            k.emit_label(&l_ld_done);
            let (fs0, fs1) = k.e4m3x2_u16_to_f32_pair(sc16);
            (raw, fs0, fs1)
        };

    let (raw_lo, fs_lo0, fs_lo1) = load_nvfp4_row(k, p_lo, w_base_lo, s_base_lo, "sk_lo");
    let (raw_hi, fs_hi0, fs_hi1) = load_nvfp4_row(k, p_hi, w_base_hi, s_base_hi, "sk_hi");
    let fs_lo0_b = k.reg(PtxType::B32);
    let fs_lo1_b = k.reg(PtxType::B32);
    let fs_hi0_b = k.reg(PtxType::B32);
    let fs_hi1_b = k.reg(PtxType::B32);
    k.emit(format!("mov.b32 {fs_lo0_b}, {fs_lo0};"));
    k.emit(format!("mov.b32 {fs_lo1_b}, {fs_lo1};"));
    k.emit(format!("mov.b32 {fs_hi0_b}, {fs_hi0};"));
    k.emit(format!("mov.b32 {fs_hi1_b}, {fs_hi1};"));

    let mut slice_c = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for r in &mut slice_c {
        *r = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {r}, 0f00000000;"));
    }

    let l_sub_end = k.label("sk_sub_end");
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
        let off0 = (sub_blk as u32) * 32;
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

    k.emit(format!("fma.rn.f32 {}, {}, {x_sc0}, {};", c_acc[0], slice_c[0], c_acc[0]));
    k.emit(format!("fma.rn.f32 {}, {}, {x_sc1}, {};", c_acc[1], slice_c[1], c_acc[1]));
    k.emit(format!("fma.rn.f32 {}, {}, {x_sc0}, {};", c_acc[2], slice_c[2], c_acc[2]));
    k.emit(format!("fma.rn.f32 {}, {}, {x_sc1}, {};", c_acc[3], slice_c[3], c_acc[3]));

    k.emit_label(&l_after_mma);
    k.bar_sync();

    // 4-warp Split-K reduction in act_smem (`[0..2048)` B).
    let st_lo = k.reg(PtxType::U32);
    let w_off = k.reg(PtxType::U32);
    let g_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_off}, {wid}, 9;"));
    k.emit(format!("shl.b32 {g_off}, {gid}, 5;"));
    k.emit(format!("add.u32 {st_lo}, {act_smem}, {w_off};"));
    k.emit(format!("add.u32 {st_lo}, {st_lo}, {g_off};"));
    k.emit(format!("mad.lo.u32 {st_lo}, {col0}, 4, {st_lo};"));
    k.emit(format!("st.shared.v2.f32 [{st_lo}], {{{}, {}}};", c_acc[0], c_acc[1]));
    k.emit(format!("st.shared.v2.f32 [{st_lo}+256], {{{}, {}}};", c_acc[2], c_acc[3]));
    k.bar_sync();

    let r_loc = k.reg(PtxType::U32);
    let t_loc = k.reg(PtxType::U32);
    let row_out = k.reg(PtxType::U32);
    let gt = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {t_loc}, {tid}, 4;"));
    k.emit(format!("and.b32 {r_loc}, {tid}, 15;"));
    k.emit(format!("add.u32 {row_out}, {row_base}, {r_loc};"));
    k.emit(format!("add.u32 {gt}, {t0}, {t_loc};"));
    let p_row_out = k.reg(PtxType::Pred);
    let p_t_out = k.reg(PtxType::Pred);
    let p_w = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row_out}, {row_out}, {n};"));
    k.emit(format!("setp.lt.u32 {p_t_out}, {t_loc}, {t_cnt};"));
    k.emit(format!("and.pred {p_w}, {p_row_out}, {p_t_out};"));
    k.bra_if_not(p_w, &l_done);

    let smem_idx = k.reg(PtxType::U32);
    let base_red = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {smem_idx}, {r_loc}, 8, {t_loc};"));
    k.emit(format!("mad.lo.u32 {base_red}, {smem_idx}, 4, {act_smem};"));
    let mut vs = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for w in 0..4usize {
        vs[w] = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {}, [{base_red}+{}];", vs[w], (w as u32) * 512));
    }
    let s01 = k.reg(PtxType::F32);
    let s23 = k.reg(PtxType::F32);
    let dot = k.reg(PtxType::F32);
    let sum = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {s01}, {}, {};", vs[0], vs[1]));
    k.emit(format!("add.f32 {s23}, {}, {};", vs[2], vs[3]));
    k.emit(format!("add.f32 {dot}, {s01}, {s23};"));
    k.emit(format!("mul.f32 {sum}, {dot}, {sc2};"));

    let kt = k.reg(PtxType::U32);
    let out_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {kt}, {cid_z}, {t_total}, {gt};"));
    k.emit(format!("mad.lo.u32 {out_idx}, {kt}, {n}, {row_out};"));
    let op = k.addr_add_u32_elem(part_out, out_idx, 4);
    k.emit(format!("st.global.f32 [{op}], {sum};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Deterministic Split-K reduction + linear epilogue for `linear_nvfp4_splitk_f32`.
/// Grid: `(ceil(n / 64), t_total, 1)`, Block: `64`.
fn emit_linear_splitk_reduce(k: &mut PtxKernel, epi: LinearEpilogue) {
    let part_out = k.param_u64("part_out");
    let out = k.param_u64("out");
    let aux = k.param_u64("aux");
    let x_streams = k.param_u64("x_streams");
    let t_total = k.param_u32("t_total");
    let n = k.param_u32("n");
    let k_splits = k.param_u32("k_splits");

    k.set_maxntid(64);
    let tid = k.tid_x();
    let cid_x = k.ctaid_x();
    let gt = k.ctaid_y();

    let l_done = k.label("sk_red_done");
    let row = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {row}, {cid_x}, 64, {tid};"));
    let p_t = k.reg(PtxType::Pred);
    let p_r = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t}, {gt}, {t_total};"));
    k.emit(format!("setp.ge.u32 {p_r}, {row}, {n};"));
    k.bra_if(p_t, &l_done);
    k.bra_if(p_r, &l_done);
    k.pdl_wait();

    let sum = k.reg(PtxType::F32);
    let ks = k.reg(PtxType::U32);
    k.emit(format!("mov.f32 {sum}, 0f00000000;"));
    k.emit(format!("mov.u32 {ks}, 0;"));
    let l_ks = k.label("sk_rk");
    let l_kse = k.label("sk_rke");
    let p_ks = k.reg(PtxType::Pred);
    k.emit_label(&l_ks);
    k.emit(format!("setp.ge.u32 {p_ks}, {ks}, {k_splits};"));
    k.bra_if(p_ks, &l_kse);
    let kt = k.reg(PtxType::U32);
    let idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {kt}, {ks}, {t_total}, {gt};"));
    k.emit(format!("mad.lo.u32 {idx}, {kt}, {n}, {row};"));
    let pp = k.addr_add_u32_elem(part_out, idx, 4);
    let pv = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {pv}, [{pp}];"));
    k.emit(format!("add.f32 {sum}, {sum}, {pv};"));
    k.emit(format!("add.u32 {ks}, {ks}, 1;"));
    k.bra(&l_ks);
    k.emit_label(&l_kse);

    let p_true = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_true}, {row}, {n};"));
    emit_linear_epilogue_store(k, epi, p_true, gt, row, n, sum, out, aux, x_streams);

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Deterministic 4-warp Split-K FP8 E4M3 Tensor Core MMA (`m16n8k16_f16_f32`) partial GEMM.
/// Each CTA covers 16 output rows x 8 tokens x 256 K across 4 warps (128 threads, `4256 B` static SMEM)
/// and writes scaled FP32 partial sums `part_out[(k_split * t_total + gt) * n + row]`.
fn emit_linear_fp8_splitk_f32(k: &mut PtxKernel) {
    const T_CHUNK: usize = 8;
    const K_SMEM_STRIDE: usize = 264;

    let x = k.param_u64("x");
    let w = k.param_u64("w");
    let scales = k.param_u64("scales");
    let part_out = k.param_u64("part_out");
    let t_total = k.param_u32("t_total");
    let n = k.param_u32("n");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    // SMEM: 32 B for x_scale[0..8] + 8 * 264 * 2 = 4224 B for X_f16[8][264] (4256 B total).
    let smem = k.static_smem_u32(32 + T_CHUNK * K_SMEM_STRIDE * 2);
    let act_smem = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {act_smem}, {smem}, 32;"));

    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();
    let cid_z = k.ctaid_z();

    let l_done = k.label("sk_fp8_done");
    let t0 = k.reg(PtxType::U32);
    let k0 = k.reg(PtxType::U32);
    let row_base = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {};", T_CHUNK as u32));
    k.emit(format!("shl.b32 {k0}, {cid_z}, 8;"));
    k.emit(format!("shl.b32 {row_base}, {cid_x}, 4;"));
    let p_t0 = k.reg(PtxType::Pred);
    let p_k0 = k.reg(PtxType::Pred);
    let p_r0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_total};"));
    k.emit(format!("setp.ge.u32 {p_k0}, {k0}, {cols};"));
    k.emit(format!("setp.ge.u32 {p_r0}, {row_base}, {n};"));
    k.bra_if(p_t0, &l_done);
    k.bra_if(p_k0, &l_done);
    k.bra_if(p_r0, &l_done);
    k.pdl_wait();

    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_total}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {};", T_CHUNK as u32));

    let gid = k.reg(PtxType::U32);
    let tig = k.reg(PtxType::U32);
    let quad_base = k.reg(PtxType::U32);
    let tig2 = k.reg(PtxType::U32);
    let tig4 = k.reg(PtxType::U32);
    let odd_tig = k.reg(PtxType::U32);
    let odd_tig_16 = k.reg(PtxType::U32);
    let p_tig_ge2 = k.reg(PtxType::Pred);
    let col0 = k.reg(PtxType::U32);
    let col1 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {gid}, {lane}, 2;"));
    k.emit(format!("and.b32 {tig}, {lane}, 3;"));
    k.emit(format!("and.b32 {quad_base}, {lane}, 28;"));
    k.emit(format!("shl.b32 {tig2}, {tig}, 1;"));
    k.emit(format!("shl.b32 {tig4}, {tig}, 4;"));
    k.emit(format!("and.b32 {odd_tig}, {tig}, 1;"));
    k.emit(format!("shl.b32 {odd_tig_16}, {odd_tig}, 4;"));
    k.emit(format!("setp.ge.u32 {p_tig_ge2}, {tig}, 2;"));
    k.emit(format!("mov.u32 {col0}, {tig2};"));
    k.emit(format!("add.u32 {col1}, {col0}, 1;"));

    let row_lo = k.reg(PtxType::U32);
    let row_hi = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {row_lo}, {row_base}, {gid};"));
    k.emit(format!("add.u32 {row_hi}, {row_lo}, 8;"));
    let p_lo = k.reg(PtxType::Pred);
    let p_hi = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_lo}, {row_lo}, {n};"));
    k.emit(format!("setp.lt.u32 {p_hi}, {row_hi}, {n};"));

    let p_gid_t = k.reg(PtxType::Pred);
    let p_col0 = k.reg(PtxType::Pred);
    let p_col1 = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_gid_t}, {gid}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col0}, {col0}, {t_cnt};"));
    k.emit(format!("setp.lt.u32 {p_col1}, {col1}, {t_cnt};"));

    let cols_rem15 = k.reg(PtxType::U32);
    let p_cols16 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {cols_rem15}, {cols}, 15;"));
    k.emit(format!("setp.eq.u32 {p_cols16}, {cols_rem15}, 0;"));

    let make_fp8_ptr = |k: &mut PtxKernel, r: PtxReg| -> PtxReg {
        let off = k.reg(PtxType::U64);
        let ptr = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {off}, {r}, {cols};"));
        k.emit(format!("add.u64 {ptr}, {w}, {off};"));
        ptr
    };
    let wb_lo = make_fp8_ptr(k, row_lo);
    let wb_hi = make_fp8_ptr(k, row_hi);

    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let lk_lane = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lk_lane}, {lane}, 3;")); // 8 elements per lane across 32 lanes = 256 K

    // Stage 8 tokens x 256 K across 4 warps (2 passes of up to 4 tokens; 1 v4 load/lane).
    for pass in 0..2u32 {
        let tok_s = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {tok_s}, {wid}, {};", pass * 4));
        let p_st = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_st}, {tok_s}, {t_cnt};"));
        let l_sk_tok = k.label(&format!("sk_fp8_st_{pass}"));
        k.bra_if_not(p_st, &l_sk_tok);
        {
            let gt_s = k.reg(PtxType::U32);
            let gk = k.reg(PtxType::U32);
            let gk_end = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gt_s}, {t0}, {tok_s};"));
            k.emit(format!("add.u32 {gk}, {k0}, {lk_lane};"));
            k.emit(format!("add.u32 {gk_end}, {gk}, 8;"));

            let xvals = k.reg_array(PtxType::F32, 8);
            for &xv in &xvals {
                k.emit(format!("mov.f32 {xv}, 0f00000000;"));
            }
            let p_full8 = k.reg(PtxType::Pred);
            k.emit(format!("setp.le.u32 {p_full8}, {gk_end}, {cols};"));
            let l_nf = k.label(&format!("sk_fp8_nf_{pass}"));
            let l_ld_dn = k.label(&format!("sk_fp8_ld_{pass}"));
            k.bra_if_not(p_full8, &l_nf);
            {
                let g_off = k.reg(PtxType::U32);
                k.emit(format!("mad.lo.u32 {g_off}, {gt_s}, {cols}, {gk};"));
                let xp = k.addr_add_u32_elem(x, g_off, 2);
                let r_v = k.ld_global_nc_v4_b32(xp);
                for i in 0..4 {
                    let (a, b) = k.bf16x2_to_f32_pair(r_v[i]);
                    k.emit(format!("mov.f32 {}, {a};", xvals[i * 2]));
                    k.emit(format!("mov.f32 {}, {b};", xvals[i * 2 + 1]));
                }
                k.bra(&l_ld_dn);
            }
            k.emit_label(&l_nf);
            for j in 0..8u32 {
                let gk_j = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {gk_j}, {gk}, {j};"));
                let p_in = k.reg(PtxType::Pred);
                k.emit(format!("setp.lt.u32 {p_in}, {gk_j}, {cols};"));
                let l_skj = k.label(&format!("sk_fp8_j_{pass}_{j}"));
                k.bra_if_not(p_in, &l_skj);
                let ge_j = k.reg(PtxType::U32);
                k.emit(format!("mad.lo.u32 {ge_j}, {gt_s}, {cols}, {gk_j};"));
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

            let tsc_ptr = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {tsc_ptr}, {tok_s}, 4, {smem};"));
            k.emit(format!("@{p_l0} st.shared.f32 [{tsc_ptr}], {sc_t};"));

            let sx_off = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {sx_off}, {tok_s}, {K_SMEM_STRIDE}, {lk_lane};"));
            k.emit(format!("mad.lo.u32 {sx_off}, {sx_off}, 2, {act_smem};"));
            let mut h2 = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
            for i in 0..4 {
                let a = k.reg(PtxType::F32);
                let b = k.reg(PtxType::F32);
                k.emit(format!("mul.f32 {a}, {}, {inv_t};", xvals[i * 2]));
                k.emit(format!("mul.f32 {b}, {}, {inv_t};", xvals[i * 2 + 1]));
                h2[i] = k.f32_pair_to_f16x2(a, b);
            }
            k.emit(format!(
                "st.shared.v4.b32 [{sx_off}], {{{}, {}, {}, {}}};",
                h2[0], h2[1], h2[2], h2[3]
            ));
        }
        k.emit_label(&l_sk_tok);
    }
    k.bar_sync();

    // Zero-init accumulators BEFORE partial-K warp skip so idle warps contribute 0.0.
    let mut c_acc = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for r in &mut c_acc {
        *r = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {r}, 0f00000000;"));
    }

    let w_k_off = k.reg(PtxType::U32);
    let k_warp = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_k_off}, {wid}, 6;"));
    k.emit(format!("add.u32 {k_warp}, {k0}, {w_k_off};"));
    let p_kwarp = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_kwarp}, {k_warp}, {cols};"));
    let l_after_mma = k.label("sk_fp8_after_mma");
    k.bra_if(p_kwarp, &l_after_mma);

    let x_sc0 = k.reg(PtxType::F32);
    let x_sc1 = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {x_sc0}, 0f3f800000;"));
    k.emit(format!("mov.f32 {x_sc1}, 0f3f800000;"));
    let p_xsc0 = k.reg(PtxType::U32);
    let p_xsc1 = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {p_xsc0}, {col0}, 4, {smem};"));
    k.emit(format!("mad.lo.u32 {p_xsc1}, {col1}, 4, {smem};"));
    k.emit(format!("@{p_col0} ld.shared.f32 {x_sc0}, [{p_xsc0}];"));
    k.emit(format!("@{p_col1} ld.shared.f32 {x_sc1}, [{p_xsc1}];"));

    let smem_b_base = k.reg(PtxType::U32);
    let b_k_start = k.reg(PtxType::U32);
    let b_el = k.reg(PtxType::U32);
    k.emit(format!("add.u32 {b_k_start}, {w_k_off}, {tig2};"));
    k.emit(format!("mad.lo.u32 {b_el}, {gid}, {K_SMEM_STRIDE}, {b_k_start};"));
    k.emit(format!("mad.lo.u32 {smem_b_base}, {b_el}, 2, {act_smem};"));

    let k_lane = k.reg(PtxType::U32);
    let k_lane_end = k.reg(PtxType::U32);
    let p_kl16 = k.reg(PtxType::Pred);
    let p_fast16 = k.reg(PtxType::Pred);
    k.emit(format!("add.u32 {k_lane}, {k_warp}, {tig4};"));
    k.emit(format!("add.u32 {k_lane_end}, {k_lane}, 16;"));
    k.emit(format!("setp.le.u32 {p_kl16}, {k_lane_end}, {cols};"));
    k.emit(format!("and.pred {p_fast16}, {p_cols16}, {p_kl16};"));

    let load_fp8_row = |k: &mut PtxKernel, p_row: PtxReg, wb: PtxReg, rtag: &str| -> [PtxReg; 4] {
        let raw = [
            k.reg(PtxType::B32),
            k.reg(PtxType::B32),
            k.reg(PtxType::B32),
            k.reg(PtxType::B32),
        ];
        for r in &raw {
            k.emit(format!("mov.b32 {r}, 0;"));
        }
        let l_tail = k.label(&format!("{rtag}_tl"));
        let l_done_r = k.label(&format!("{rtag}_dn"));
        let p_f = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_f}, {p_row}, {p_fast16};"));
        k.bra_if_not(p_f, &l_tail);
        {
            let wp = k.addr_add_u32_elem(wb, k_lane, 1);
            let fetched = k.ld_global_nc_v4_stream(wp, pol);
            for (dst, src) in raw.iter().zip(fetched.iter()) {
                k.emit(format!("mov.b32 {dst}, {src};"));
            }
            k.bra(&l_done_r);
        }
        k.emit_label(&l_tail);
        {
            let l_sk_row = k.label(&format!("{rtag}_skr"));
            k.bra_if_not(p_row, &l_sk_row);
            for wi in 0..4u32 {
                let w_acc = k.reg(PtxType::U32);
                k.emit(format!("mov.u32 {w_acc}, 0;"));
                for bj in 0..4u32 {
                    let b_col = k.reg(PtxType::U32);
                    k.emit(format!("add.u32 {b_col}, {k_lane}, {};", wi * 4 + bj));
                    let p_bin = k.reg(PtxType::Pred);
                    k.emit(format!("setp.lt.u32 {p_bin}, {b_col}, {cols};"));
                    let l_skb = k.label(&format!("{rtag}_sb_{wi}_{bj}"));
                    k.bra_if_not(p_bin, &l_skb);
                    let bp = k.addr_add_u32_elem(wb, b_col, 1);
                    let bval = k.reg(PtxType::U32);
                    let bsh = k.reg(PtxType::U32);
                    k.emit(format!("ld.global.nc.u8 {bval}, [{bp}];"));
                    k.emit(format!("shl.b32 {bsh}, {bval}, {};", bj * 8));
                    k.emit(format!("or.b32 {w_acc}, {w_acc}, {bsh};"));
                    k.emit_label(&l_skb);
                }
                k.emit(format!("mov.b32 {}, {w_acc};", raw[wi as usize]));
            }
            k.emit_label(&l_sk_row);
        }
        k.emit_label(&l_done_r);
        raw
    };

    let raw_lo = load_fp8_row(k, p_lo, wb_lo, "sk_fp8_lo");
    let raw_hi = load_fp8_row(k, p_hi, wb_hi, "sk_fp8_hi");

    let mut slice_c = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for r in &mut slice_c {
        *r = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {r}, 0f00000000;"));
    }

    let l_skip_sub = k.label("sk_fp8_sksub");
    for sub in 0..4usize {
        let k_sub = k.reg(PtxType::U32);
        let p_ksub = k.reg(PtxType::Pred);
        k.emit(format!("add.u32 {k_sub}, {k_warp}, {};", (sub as u32) * 16));
        k.emit(format!("setp.ge.u32 {p_ksub}, {k_sub}, {cols};"));
        k.bra_if(p_ksub, &l_skip_sub);

        let src_lane = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {src_lane}, {quad_base}, {};", sub as u32));

        let shfl_select_pair = |k: &mut PtxKernel, w_pair0: PtxReg, w_pair1: PtxReg| -> PtxReg {
            let s0 = k.reg(PtxType::B32);
            let s1 = k.reg(PtxType::B32);
            let sel = k.reg(PtxType::B32);
            let sh = k.reg(PtxType::U32);
            k.emit(format!("shfl.sync.idx.b32 {s0}, {w_pair0}, {src_lane}, 31, -1;"));
            k.emit(format!("shfl.sync.idx.b32 {s1}, {w_pair1}, {src_lane}, 31, -1;"));
            k.emit(format!("selp.b32 {sel}, {s1}, {s0}, {p_tig_ge2};"));
            k.emit(format!("shr.u32 {sh}, {sel}, {odd_tig_16};"));
            k.e4m3x2_lo_u32_to_f16x2(sh)
        };

        let a0 = shfl_select_pair(k, raw_lo[0], raw_lo[1]);
        let a2 = shfl_select_pair(k, raw_lo[2], raw_lo[3]);
        let a1 = shfl_select_pair(k, raw_hi[0], raw_hi[1]);
        let a3 = shfl_select_pair(k, raw_hi[2], raw_hi[3]);

        let b0 = k.reg(PtxType::B32);
        let b1 = k.reg(PtxType::B32);
        k.emit(format!("mov.b32 {b0}, 0;"));
        k.emit(format!("mov.b32 {b1}, 0;"));
        let off0 = sub * 32;
        let off1 = off0 + 16;
        k.emit(format!("@{p_gid_t} ld.shared.b32 {b0}, [{smem_b_base}+{off0}];"));
        k.emit(format!("@{p_gid_t} ld.shared.b32 {b1}, [{smem_b_base}+{off1}];"));

        k.mma_m16n8k16_f16_f32([a0, a1, a2, a3], [b0, b1], slice_c, slice_c);
    }
    k.emit_label(&l_skip_sub);

    k.emit(format!("mul.f32 {}, {}, {x_sc0};", c_acc[0], slice_c[0]));
    k.emit(format!("mul.f32 {}, {}, {x_sc1};", c_acc[1], slice_c[1]));
    k.emit(format!("mul.f32 {}, {}, {x_sc0};", c_acc[2], slice_c[2]));
    k.emit(format!("mul.f32 {}, {}, {x_sc1};", c_acc[3], slice_c[3]));

    k.emit_label(&l_after_mma);
    k.bar_sync();

    // 4-warp Split-K reduction in act_smem (`[0..2048)` B) + per-row FP8 scale.
    let st_lo = k.reg(PtxType::U32);
    let w_off = k.reg(PtxType::U32);
    let g_off = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_off}, {wid}, 9;"));
    k.emit(format!("shl.b32 {g_off}, {gid}, 5;"));
    k.emit(format!("add.u32 {st_lo}, {act_smem}, {w_off};"));
    k.emit(format!("add.u32 {st_lo}, {st_lo}, {g_off};"));
    k.emit(format!("mad.lo.u32 {st_lo}, {col0}, 4, {st_lo};"));
    k.emit(format!("st.shared.v2.f32 [{st_lo}], {{{}, {}}};", c_acc[0], c_acc[1]));
    k.emit(format!("st.shared.v2.f32 [{st_lo}+256], {{{}, {}}};", c_acc[2], c_acc[3]));
    k.bar_sync();

    let r_loc = k.reg(PtxType::U32);
    let t_loc = k.reg(PtxType::U32);
    let row_out = k.reg(PtxType::U32);
    let gt = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {t_loc}, {tid}, 4;"));
    k.emit(format!("and.b32 {r_loc}, {tid}, 15;"));
    k.emit(format!("add.u32 {row_out}, {row_base}, {r_loc};"));
    k.emit(format!("add.u32 {gt}, {t0}, {t_loc};"));
    let p_row_out = k.reg(PtxType::Pred);
    let p_t_out = k.reg(PtxType::Pred);
    let p_w = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_row_out}, {row_out}, {n};"));
    k.emit(format!("setp.lt.u32 {p_t_out}, {t_loc}, {t_cnt};"));
    k.emit(format!("and.pred {p_w}, {p_row_out}, {p_t_out};"));
    k.bra_if_not(p_w, &l_done);

    let smem_idx = k.reg(PtxType::U32);
    let base_red = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {smem_idx}, {r_loc}, 8, {t_loc};"));
    k.emit(format!("mad.lo.u32 {base_red}, {smem_idx}, 4, {act_smem};"));
    let mut vs = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for w in 0..4usize {
        vs[w] = k.reg(PtxType::F32);
        k.emit(format!("ld.shared.f32 {}, [{base_red}+{}];", vs[w], (w as u32) * 512));
    }
    let s01 = k.reg(PtxType::F32);
    let s23 = k.reg(PtxType::F32);
    let dot = k.reg(PtxType::F32);
    k.emit(format!("add.f32 {s01}, {}, {};", vs[0], vs[1]));
    k.emit(format!("add.f32 {s23}, {}, {};", vs[2], vs[3]));
    k.emit(format!("add.f32 {dot}, {s01}, {s23};"));

    let sp = k.addr_add_u32_elem(scales, row_out, 4);
    let sc = k.reg(PtxType::F32);
    k.emit(format!("ld.global.nc.f32 {sc}, [{sp}];"));
    let sum = k.reg(PtxType::F32);
    k.emit(format!("mul.f32 {sum}, {dot}, {sc};"));

    let kt = k.reg(PtxType::U32);
    let out_idx = k.reg(PtxType::U32);
    k.emit(format!("mad.lo.u32 {kt}, {cid_z}, {t_total}, {gt};"));
    k.emit(format!("mad.lo.u32 {out_idx}, {kt}, {n}, {row_out};"));
    let op = k.addr_add_u32_elem(part_out, out_idx, 4);
    k.emit(format!("st.global.f32 [{op}], {sum};"));

    k.emit_label(&l_done);
    k.pdl_launch_dependents();
    k.ret();
}

/// Fuses `linear_splitk_reduce_gr_scatter` and `gr_norm_grouped`:
/// sums `k_splits` FP32 partials into `r[cid, d] = fma(inj[cid], sum, r[cid, d])`,
/// writes updated BF16 `r`, reduces `sq` in 32 B SMEM, and writes normalized BF16 `xn`.
/// Grid: `(t_count * s_streams, 1, 1)`, Block: `256`.
fn emit_linear_splitk_reduce_gr_scatter_norm(k: &mut PtxKernel) {
    let part_out = k.param_u64("part_out");
    let r = k.param_u64("r");
    let inj = k.param_u64("inj");
    let hc_norm = k.param_u64("hc_norm");
    let xn = k.param_u64("xn");
    let t_count = k.param_u32("t_count");
    let h_dim = k.param_u32("h_dim");
    let s_streams = k.param_u32("s_streams");
    let k_splits = k.param_u32("k_splits");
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

    let l_slow = k.label("sk_norm_slow");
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
            let sums = k.reg_array(PtxType::F32, 8);
            for &sr in &sums {
                k.emit(format!("mov.f32 {sr}, 0f00000000;"));
            }

            let p_el0 = k.reg(PtxType::U64);
            let d64 = k.reg(PtxType::U64);
            let p_el = k.reg(PtxType::U64);
            let p_b = k.reg(PtxType::U64);
            let part_ptr = k.reg(PtxType::U64);
            let step_el = k.reg(PtxType::U64);
            let step_b = k.reg(PtxType::U64);
            k.emit(format!("mul.wide.u32 {p_el0}, {t_idx}, {h_dim};"));
            k.emit(format!("cvt.u64.u32 {d64}, {d_fast};"));
            k.emit(format!("add.u64 {p_el}, {p_el0}, {d64};"));
            k.emit(format!("shl.b64 {p_b}, {p_el}, 2;"));
            k.emit(format!("add.u64 {part_ptr}, {part_out}, {p_b};"));
            k.emit(format!("mul.wide.u32 {step_el}, {t_count}, {h_dim};"));
            k.emit(format!("shl.b64 {step_b}, {step_el}, 2;"));

            let ks = k.reg(PtxType::U32);
            k.emit(format!("mov.u32 {ks}, 0;"));
            let l_ks = k.label("f_ks");
            let l_kse = k.label("f_kse");
            let p_ks = k.reg(PtxType::Pred);
            k.emit_label(&l_ks);
            k.emit(format!("setp.ge.u32 {p_ks}, {ks}, {k_splits};"));
            k.bra_if(p_ks, &l_kse);
            let p_v = k.reg_array(PtxType::F32, 8);
            k.emit(format!(
                "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{part_ptr}];",
                p_v[0], p_v[1], p_v[2], p_v[3]
            ));
            k.emit(format!(
                "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{part_ptr}+16];",
                p_v[4], p_v[5], p_v[6], p_v[7]
            ));
            for i in 0..8usize {
                k.emit(format!("add.f32 {}, {}, {};", sums[i], sums[i], p_v[i]));
            }
            k.emit(format!("add.u64 {part_ptr}, {part_ptr}, {step_b};"));
            k.emit(format!("add.u32 {ks}, {ks}, 1;"));
            k.bra(&l_ks);
            k.emit_label(&l_kse);

            let rp = k.addr_add_u32_elem(r_row, d_fast, 2);
            let rv = k.ld_global_v4_b32(rp);
            let mut r_pk = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
            for i in 0..4usize {
                let (ro0, ro1) = k.bf16x2_to_f32_pair(rv[i]);
                let rn0 = r_nxt[i * 2];
                let rn1 = r_nxt[i * 2 + 1];
                k.emit(format!("fma.rn.f32 {rn0}, {g}, {}, {ro0};", sums[i * 2]));
                k.emit(format!("fma.rn.f32 {rn1}, {g}, {}, {ro1};", sums[i * 2 + 1]));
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
        let step_el = k.reg(PtxType::U64);
        let step_b = k.reg(PtxType::U64);
        let t_off = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {step_el}, {t_count}, {h_dim};"));
        k.emit(format!("shl.b64 {step_b}, {step_el}, 2;"));
        k.emit(format!("mul.wide.u32 {t_off}, {t_idx}, {h_dim};"));

        let d = k.reg(PtxType::U32);
        k.emit(format!("mov.u32 {d}, {tid};"));
        let l_p1 = k.label("s_p1");
        let l_p1_end = k.label("s_p1_end");
        let p1 = k.reg(PtxType::Pred);
        k.emit_label(&l_p1);
        k.emit(format!("setp.ge.u32 {p1}, {d}, {h_dim};"));
        k.bra_if(p1, &l_p1_end);

        let d64 = k.reg(PtxType::U64);
        let p_el = k.reg(PtxType::U64);
        let p_b = k.reg(PtxType::U64);
        let part_ptr = k.reg(PtxType::U64);
        k.emit(format!("cvt.u64.u32 {d64}, {d};"));
        k.emit(format!("add.u64 {p_el}, {t_off}, {d64};"));
        k.emit(format!("shl.b64 {p_b}, {p_el}, 2;"));
        k.emit(format!("add.u64 {part_ptr}, {part_out}, {p_b};"));

        let sum = k.reg(PtxType::F32);
        let ks = k.reg(PtxType::U32);
        k.emit(format!("mov.f32 {sum}, 0f00000000;"));
        k.emit(format!("mov.u32 {ks}, 0;"));
        let l_sks = k.label("s_ks");
        let l_skse = k.label("s_kse");
        let p_sks = k.reg(PtxType::Pred);
        k.emit_label(&l_sks);
        k.emit(format!("setp.ge.u32 {p_sks}, {ks}, {k_splits};"));
        k.bra_if(p_sks, &l_skse);
        let pv = k.reg(PtxType::F32);
        k.emit(format!("ld.global.nc.f32 {pv}, [{part_ptr}];"));
        k.emit(format!("add.f32 {sum}, {sum}, {pv};"));
        k.emit(format!("add.u64 {part_ptr}, {part_ptr}, {step_b};"));
        k.emit(format!("add.u32 {ks}, {ks}, 1;"));
        k.bra(&l_sks);
        k.emit_label(&l_skse);

        let rp = k.addr_add_u32_elem(r_row, d, 2);
        let r_raw = k.reg(PtxType::U16);
        k.emit(format!("ld.global.u16 {r_raw}, [{rp}];"));
        let r_old = k.bf16_to_f32(r_raw);
        let r_val = k.reg(PtxType::F32);
        k.emit(format!("fma.rn.f32 {r_val}, {g}, {sum}, {r_old};"));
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

fn emit_gemv_bf16_t1_universal(k: &mut PtxKernel, epi: LinearEpilogue) {
    // Dynamic SMEM: cols * 4 bytes holding X as F32. 4 warps/CTA, 2 rows/warp (or gate+up pair).
    let x = k.param_u64("x");
    let w = k.param_u64("w");
    let out = k.param_u64("out");
    let aux = k.param_u64("aux");
    let x_streams = k.param_u64("x_streams");
    let n = k.param_u32("n");
    let cols = k.param_u32("cols");

    k.set_maxntid(128);
    let smem = k.dyn_smem_u32();
    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid = k.ctaid_x();

    k.pdl_wait();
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

    let r0 = k.reg(PtxType::U32);
    let r1 = k.reg(PtxType::U32);
    let limit = if epi.is_gated_pair() {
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

    let cols_rem7 = k.reg(PtxType::U32);
    let p_cols8 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {cols_rem7}, {cols}, 7;"));
    k.emit(format!("setp.eq.u32 {p_cols8}, {cols_rem7}, 0;"));

    let k_idx = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {k_idx}, {lane}, 3;"));
    let l_k = k.label("k");
    let l_k_end = k.label("k_end");
    let p_k = k.reg(PtxType::Pred);
    k.emit_label(&l_k);
    k.emit(format!("setp.ge.u32 {p_k}, {k_idx}, {cols};"));
    k.bra_if(p_k, &l_k_end);

    let k_end8 = k.reg(PtxType::U32);
    let p_k8 = k.reg(PtxType::Pred);
    let p_fast8 = k.reg(PtxType::Pred);
    k.emit(format!("add.u32 {k_end8}, {k_idx}, 8;"));
    k.emit(format!("setp.le.u32 {p_k8}, {k_end8}, {cols};"));
    k.emit(format!("and.pred {p_fast8}, {p_cols8}, {p_k8};"));

    let l_tail = k.label("k_tail");
    let l_step_done = k.label("k_step_done");
    k.bra_if_not(p_fast8, &l_tail);
    {
        let sx_off = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sx_off}, {k_idx}, 4, {smem};"));
        let mut xs = [PtxReg { id: 0, ty: PtxType::F32 }; 8];
        for (i, slot) in xs.iter_mut().enumerate() {
            let _ = i;
            *slot = k.reg(PtxType::F32);
        }
        k.emit(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{sx_off}];",
            xs[0], xs[1], xs[2], xs[3]
        ));
        k.emit(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{sx_off}+16];",
            xs[4], xs[5], xs[6], xs[7]
        ));

        let wp0 = k.addr_add_u32_elem(ptr0, k_idx, 2);
        let wp1 = k.addr_add_u32_elem(ptr1, k_idx, 2);
        let l_s0 = k.label("f_s0");
        k.bra_if_not(p_r0, &l_s0);
        let v0 = k.ld_global_nc_v4_stream(wp0, pol);
        for (j, xv) in xs.chunks(2).enumerate() {
            let (f0, f1) = k.bf16x2_to_f32_pair(v0[j]);
            k.emit(format!("fma.rn.f32 {acc0}, {f0}, {}, {acc0};", xv[0]));
            k.emit(format!("fma.rn.f32 {acc0}, {f1}, {}, {acc0};", xv[1]));
        }
        k.emit_label(&l_s0);

        let l_s1 = k.label("f_s1");
        k.bra_if_not(p_r1, &l_s1);
        let v1 = k.ld_global_nc_v4_stream(wp1, pol);
        for (j, xv) in xs.chunks(2).enumerate() {
            let (f0, f1) = k.bf16x2_to_f32_pair(v1[j]);
            k.emit(format!("fma.rn.f32 {acc1}, {f0}, {}, {acc1};", xv[0]));
            k.emit(format!("fma.rn.f32 {acc1}, {f1}, {}, {acc1};", xv[1]));
        }
        k.emit_label(&l_s1);
        k.bra(&l_step_done);
    }

    k.emit_label(&l_tail);
    for j in 0..8u32 {
        let kj = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {kj}, {k_idx}, {j};"));
        let p_in = k.reg(PtxType::Pred);
        k.emit(format!("setp.lt.u32 {p_in}, {kj}, {cols};"));
        k.bra_if_not(p_in, &l_step_done);

        let sx = k.reg(PtxType::U32);
        let xf = k.reg(PtxType::F32);
        k.emit(format!("mad.lo.u32 {sx}, {kj}, 4, {smem};"));
        k.emit(format!("ld.shared.f32 {xf}, [{sx}];"));

        let l_t0 = k.label(&format!("t_s0_{j}"));
        k.bra_if_not(p_r0, &l_t0);
        let wp0j = k.addr_add_u32_elem(ptr0, kj, 2);
        let w0u = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {w0u}, [{wp0j}];"));
        let w0f = k.bf16_to_f32(w0u);
        k.emit(format!("fma.rn.f32 {acc0}, {w0f}, {xf}, {acc0};"));
        k.emit_label(&l_t0);

        let l_t1 = k.label(&format!("t_s1_{j}"));
        k.bra_if_not(p_r1, &l_t1);
        let wp1j = k.addr_add_u32_elem(ptr1, kj, 2);
        let w1u = k.reg(PtxType::U16);
        k.emit(format!("ld.global.nc.u16 {w1u}, [{wp1j}];"));
        let w1f = k.bf16_to_f32(w1u);
        k.emit(format!("fma.rn.f32 {acc1}, {w1f}, {xf}, {acc1};"));
        k.emit_label(&l_t1);
    }

    k.emit_label(&l_step_done);
    k.emit(format!("add.u32 {k_idx}, {k_idx}, 256;"));
    k.bra(&l_k);
    k.emit_label(&l_k_end);

    let red0 = k.warp_reduce_sum_f32(acc0);
    let red1 = k.warp_reduce_sum_f32(acc1);
    let p_l0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.eq.u32 {p_l0}, {lane}, 0;"));
    let t_zero = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {t_zero}, 0;"));

    if epi.is_gated_pair() {
        let _ = (aux, x_streams);
        let p_w = k.reg(PtxType::Pred);
        k.emit(format!("and.pred {p_w}, {p_r0}, {p_l0};"));
        let g_act = if epi == LinearEpilogue::GeGluPair {
            k.gelu_tanh_f32(red0)
        } else {
            k.silu_f32(red0)
        };
        let sw = k.reg(PtxType::F32);
        k.emit(format!("mul.f32 {sw}, {g_act}, {red1};"));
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

fn emit_linear_bf16(k: &mut PtxKernel, epi: LinearEpilogue) {
    // Tensor Core MMA (`m16n8k16_bf16_f32`) 8-warp BF16 GEMM:
    // 16 output rows/CTA (16 gate+up pairs for SwiGluPair/GeGluPair), K_SLICE = 1024 (8 warps x 128 K).
    const T_CHUNK: usize = 8;
    const K_SLICE: usize = 1024;
    const K_SMEM_STRIDE: usize = 1032;

    let x = k.param_u64("x");
    let w = k.param_u64("w");
    let out = k.param_u64("out");
    let aux = k.param_u64("aux");
    let x_streams = k.param_u64("x_streams");
    let t_total = k.param_u32("t_total");
    let n = k.param_u32("n");
    let cols = k.param_u32("cols");

    k.set_maxntid(256);
    // SMEM: 8 * 1032 * 2 = 16,512 B for conflict-free X_bf16[8][1032].
    let act_smem = k.static_smem_u32(T_CHUNK * K_SMEM_STRIDE * 2);

    let pol = k.create_evict_first_policy();
    let tid = k.tid_x();
    let wid = k.warp_id(tid);
    let lane = k.lane_id(tid);
    let cid_x = k.ctaid_x();
    let cid_y = k.ctaid_y();

    let l_ep_done = k.label("ep_bf16_done");
    let t0 = k.reg(PtxType::U32);
    k.emit(format!("mul.lo.u32 {t0}, {cid_y}, {T_CHUNK};"));
    let p_t0 = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_t0}, {t0}, {t_total};"));
    k.bra_if(p_t0, &l_ep_done);
    let t_rem = k.reg(PtxType::U32);
    let t_cnt = k.reg(PtxType::U32);
    k.emit(format!("sub.u32 {t_rem}, {t_total}, {t0};"));
    k.emit(format!("min.u32 {t_cnt}, {t_rem}, {T_CHUNK};"));

    let gid = k.reg(PtxType::U32);
    let tig = k.reg(PtxType::U32);
    let quad_base = k.reg(PtxType::U32);
    let tig2 = k.reg(PtxType::U32);
    let tig16 = k.reg(PtxType::U32);
    let tig_odd = k.reg(PtxType::U32);
    let p_tig_odd = k.reg(PtxType::Pred);
    let p_tig_ge2 = k.reg(PtxType::Pred);
    let col0 = k.reg(PtxType::U32);
    k.emit(format!("shr.u32 {gid}, {lane}, 2;"));
    k.emit(format!("and.b32 {tig}, {lane}, 3;"));
    k.emit(format!("and.b32 {quad_base}, {lane}, 28;"));
    k.emit(format!("shl.b32 {tig2}, {tig}, 1;"));
    k.emit(format!("shl.b32 {tig16}, {tig}, 4;"));
    k.emit(format!("and.b32 {tig_odd}, {tig}, 1;"));
    k.emit(format!("setp.ne.u32 {p_tig_odd}, {tig_odd}, 0;"));
    k.emit(format!("setp.ge.u32 {p_tig_ge2}, {tig}, 2;"));
    k.emit(format!("mov.u32 {col0}, {tig2};"));

    let row_base = k.reg(PtxType::U32);
    let row_lo = k.reg(PtxType::U32);
    let row_hi = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {row_base}, {cid_x}, 4;"));
    k.emit(format!("add.u32 {row_lo}, {row_base}, {gid};"));
    k.emit(format!("add.u32 {row_hi}, {row_lo}, 8;"));
    let p_lo = k.reg(PtxType::Pred);
    let p_hi = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_lo}, {row_lo}, {n};"));
    k.emit(format!("setp.lt.u32 {p_hi}, {row_hi}, {n};"));

    let p_gid_t = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_gid_t}, {gid}, {t_cnt};"));

    let cols_rem7 = k.reg(PtxType::U32);
    let p_cols8 = k.reg(PtxType::Pred);
    k.emit(format!("and.b32 {cols_rem7}, {cols}, 7;"));
    k.emit(format!("setp.eq.u32 {p_cols8}, {cols_rem7}, 0;"));

    let make_bf16_ptr = |k: &mut PtxKernel, r: PtxReg| -> PtxReg {
        let off = k.reg(PtxType::U64);
        let ptr = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {off}, {r}, {cols};"));
        k.emit(format!("shl.b64 {off}, {off}, 1;"));
        k.emit(format!("add.u64 {ptr}, {w}, {off};"));
        ptr
    };
    let w_base_lo = make_bf16_ptr(k, row_lo);
    let w_base_hi = make_bf16_ptr(k, row_hi);
    let (w_up_lo, w_up_hi) = if epi.is_gated_pair() {
        let skip = k.reg(PtxType::U64);
        let u0 = k.reg(PtxType::U64);
        let u1 = k.reg(PtxType::U64);
        k.emit(format!("mul.wide.u32 {skip}, {n}, {cols};"));
        k.emit(format!("shl.b64 {skip}, {skip}, 1;"));
        k.emit(format!("add.u64 {u0}, {w_base_lo}, {skip};"));
        k.emit(format!("add.u64 {u1}, {w_base_hi}, {skip};"));
        (u0, u1)
    } else {
        (w_base_lo, w_base_hi)
    };

    let smem_b_base = k.reg(PtxType::U32);
    let b_k_start = k.reg(PtxType::U32);
    let b_el = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {b_k_start}, {wid}, 7;"));
    k.emit(format!("add.u32 {b_k_start}, {b_k_start}, {tig2};"));
    k.emit(format!("mad.lo.u32 {b_el}, {gid}, {K_SMEM_STRIDE}, {b_k_start};"));
    k.emit(format!("mad.lo.u32 {smem_b_base}, {b_el}, 2, {act_smem};"));

    let c8 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {c8}, 8;"));
    let lk_lane = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {lk_lane}, {lane}, 5;"));

    let mut c_acc = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    for r in &mut c_acc {
        *r = k.reg(PtxType::F32);
        k.emit(format!("mov.f32 {r}, 0f00000000;"));
    }
    let mut c_up = [PtxReg { id: 0, ty: PtxType::F32 }; 4];
    if epi.is_gated_pair() {
        for r in &mut c_up {
            *r = k.reg(PtxType::F32);
            k.emit(format!("mov.f32 {r}, 0f00000000;"));
        }
    }

    k.pdl_wait();
    let k0 = k.reg(PtxType::U32);
    k.emit(format!("mov.u32 {k0}, 0;"));
    let l_ks = k.label("ks_bf16");
    let l_ks_end = k.label("ks_bf16_end");
    let p_ks = k.reg(PtxType::Pred);
    k.emit_label(&l_ks);
    k.emit(format!("setp.ge.u32 {p_ks}, {k0}, {cols};"));
    k.bra_if(p_ks, &l_ks_end);

    // Parallel staging: warp `wid` (< t_cnt) stages 32 BF16 elements per lane into act_smem.
    let p_stage = k.reg(PtxType::Pred);
    k.emit(format!("setp.lt.u32 {p_stage}, {wid}, {t_cnt};"));
    let l_stage_done = k.label("st_bf16_done");
    k.bra_if_not(p_stage, &l_stage_done);
    {
        let gt = k.reg(PtxType::U32);
        let gk = k.reg(PtxType::U32);
        let gk_end = k.reg(PtxType::U32);
        k.emit(format!("add.u32 {gt}, {t0}, {wid};"));
        k.emit(format!("add.u32 {gk}, {k0}, {lk_lane};"));
        k.emit(format!("add.u32 {gk_end}, {gk}, 32;"));

        let sx_off = k.reg(PtxType::U32);
        k.emit(format!("mad.lo.u32 {sx_off}, {wid}, {K_SMEM_STRIDE}, {lk_lane};"));
        k.emit(format!("mad.lo.u32 {sx_off}, {sx_off}, 2, {act_smem};"));

        let p_full32 = k.reg(PtxType::Pred);
        let p_fast_x = k.reg(PtxType::Pred);
        k.emit(format!("setp.le.u32 {p_full32}, {gk_end}, {cols};"));
        k.emit(format!("and.pred {p_fast_x}, {p_cols8}, {p_full32};"));

        let l_nf = k.label("nf_bf16");
        let l_ld_dn = k.label("ld_bf16_dn");
        k.bra_if_not(p_fast_x, &l_nf);
        {
            let g_off = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {g_off}, {gt}, {cols}, {gk};"));
            let mut xp = k.addr_add_u32_elem(x, g_off, 2);
            for ch in 0..4usize {
                let r_v = k.ld_global_nc_v4_b32(xp);
                k.emit(format!(
                    "st.shared.v4.b32 [{sx_off}+{}], {{{}, {}, {}, {}}};",
                    ch * 16, r_v[0], r_v[1], r_v[2], r_v[3]
                ));
                if ch < 3 {
                    xp = k.addr_add_u32_elem(xp, c8, 2);
                }
            }
            k.bra(&l_ld_dn);
        }
        k.emit_label(&l_nf);
        for j in 0..32u32 {
            let gk_j = k.reg(PtxType::U32);
            k.emit(format!("add.u32 {gk_j}, {gk}, {j};"));
            let p_in = k.reg(PtxType::Pred);
            k.emit(format!("setp.lt.u32 {p_in}, {gk_j}, {cols};"));
            let raw_j = k.reg(PtxType::U16);
            k.emit(format!("mov.u16 {raw_j}, 0;"));
            let l_skj = k.label("skj_bf16");
            k.bra_if_not(p_in, &l_skj);
            let ge_j = k.reg(PtxType::U32);
            k.emit(format!("mad.lo.u32 {ge_j}, {gt}, {cols}, {gk_j};"));
            let xpj = k.addr_add_u32_elem(x, ge_j, 2);
            k.emit(format!("ld.global.nc.u16 {raw_j}, [{xpj}];"));
            k.emit_label(&l_skj);
            k.emit(format!("st.shared.u16 [{sx_off}+{}], {raw_j};", j * 2));
        }
        k.emit_label(&l_ld_dn);
    }
    k.emit_label(&l_stage_done);
    k.bar_sync();

    let w_k_off = k.reg(PtxType::U32);
    let k_warp = k.reg(PtxType::U32);
    k.emit(format!("shl.b32 {w_k_off}, {wid}, 7;"));
    k.emit(format!("add.u32 {k_warp}, {k0}, {w_k_off};"));
    let p_kwarp = k.reg(PtxType::Pred);
    k.emit(format!("setp.ge.u32 {p_kwarp}, {k_warp}, {cols};"));
    let l_after_mma = k.label("after_bf16_mma");
    k.bra_if(p_kwarp, &l_after_mma);

    let emit_bf16_128k_pass =
        |k: &mut PtxKernel, wb_lo: PtxReg, wb_hi: PtxReg, acc: &mut [PtxReg; 4], tag: &str| {
            let load_bf16_row = |k: &mut PtxKernel,
                                 p_row: PtxReg,
                                 wb: PtxReg,
                                 k_lane: PtxReg,
                                 p_fast16: PtxReg,
                                 rtag: &str|
             -> [PtxReg; 8] {
                let raw = [
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                    k.reg(PtxType::B32),
                ];
                for r in &raw {
                    k.emit(format!("mov.b32 {r}, 0;"));
                }
                let l_tail = k.label(&format!("{rtag}_tl"));
                let l_done = k.label(&format!("{rtag}_dn"));
                let p_f = k.reg(PtxType::Pred);
                k.emit(format!("and.pred {p_f}, {p_row}, {p_fast16};"));
                k.bra_if_not(p_f, &l_tail);
                {
                    let wp0 = k.addr_add_u32_elem(wb, k_lane, 2);
                    let f0 = k.ld_global_nc_v4_stream(wp0, pol);
                    let k_lane8 = k.reg(PtxType::U32);
                    k.emit(format!("add.u32 {k_lane8}, {k_lane}, 8;"));
                    let wp1 = k.addr_add_u32_elem(wb, k_lane8, 2);
                    let f1 = k.ld_global_nc_v4_stream(wp1, pol);
                    for i in 0..4 {
                        k.emit(format!("mov.b32 {}, {};", raw[i], f0[i]));
                        k.emit(format!("mov.b32 {}, {};", raw[4 + i], f1[i]));
                    }
                    k.bra(&l_done);
                }
                k.emit_label(&l_tail);
                {
                    let l_sk_row = k.label(&format!("{rtag}_skr"));
                    k.bra_if_not(p_row, &l_sk_row);
                    for wi in 0..8u32 {
                        let e0 = k.reg(PtxType::U32);
                        let e1 = k.reg(PtxType::U32);
                        k.emit(format!("add.u32 {e0}, {k_lane}, {};", wi * 2));
                        k.emit(format!("add.u32 {e1}, {k_lane}, {};", wi * 2 + 1));
                        let p_e0 = k.reg(PtxType::Pred);
                        let p_e1 = k.reg(PtxType::Pred);
                        k.emit(format!("setp.lt.u32 {p_e0}, {e0}, {cols};"));
                        k.emit(format!("setp.lt.u32 {p_e1}, {e1}, {cols};"));

                        let u0 = k.reg(PtxType::U16);
                        let u1 = k.reg(PtxType::U16);
                        k.emit(format!("mov.u16 {u0}, 0;"));
                        k.emit(format!("mov.u16 {u1}, 0;"));

                        let l_s0 = k.label(&format!("{rtag}_s0_{wi}"));
                        k.bra_if_not(p_e0, &l_s0);
                        let ep0 = k.addr_add_u32_elem(wb, e0, 2);
                        k.emit(format!("ld.global.nc.u16 {u0}, [{ep0}];"));
                        k.emit_label(&l_s0);

                        let l_s1 = k.label(&format!("{rtag}_s1_{wi}"));
                        k.bra_if_not(p_e1, &l_s1);
                        let ep1 = k.addr_add_u32_elem(wb, e1, 2);
                        k.emit(format!("ld.global.nc.u16 {u1}, [{ep1}];"));
                        k.emit_label(&l_s1);

                        let z0 = k.reg(PtxType::U32);
                        let z1 = k.reg(PtxType::U32);
                        let sh1 = k.reg(PtxType::U32);
                        let pk = k.reg(PtxType::U32);
                        k.emit(format!("cvt.u32.u16 {z0}, {u0};"));
                        k.emit(format!("cvt.u32.u16 {z1}, {u1};"));
                        k.emit(format!("shl.b32 {sh1}, {z1}, 16;"));
                        k.emit(format!("or.b32 {pk}, {sh1}, {z0};"));
                        k.emit(format!("mov.b32 {}, {pk};", raw[wi as usize]));
                    }
                    k.emit_label(&l_sk_row);
                }
                k.emit_label(&l_done);
                raw
            };

            for c64 in 0..2usize {
                let k_chunk = k.reg(PtxType::U32);
                k.emit(format!("add.u32 {k_chunk}, {k_warp}, {};", (c64 as u32) * 64));
                let p_kc = k.reg(PtxType::Pred);
                let l_skip_c64 = k.label(&format!("{tag}_sk64_{c64}"));
                k.emit(format!("setp.ge.u32 {p_kc}, {k_chunk}, {cols};"));
                k.bra_if(p_kc, &l_skip_c64);

                let k_lane = k.reg(PtxType::U32);
                let k_lane_end = k.reg(PtxType::U32);
                let p_kl16 = k.reg(PtxType::Pred);
                let p_fast16 = k.reg(PtxType::Pred);
                k.emit(format!("add.u32 {k_lane}, {k_chunk}, {tig16};"));
                k.emit(format!("add.u32 {k_lane_end}, {k_lane}, 16;"));
                k.emit(format!("setp.le.u32 {p_kl16}, {k_lane_end}, {cols};"));
                k.emit(format!("and.pred {p_fast16}, {p_cols8}, {p_kl16};"));

                let raw_lo = load_bf16_row(
                    k,
                    p_lo,
                    wb_lo,
                    k_lane,
                    p_fast16,
                    &format!("{tag}_lo_{c64}"),
                );
                let raw_hi = load_bf16_row(
                    k,
                    p_hi,
                    wb_hi,
                    k_lane,
                    p_fast16,
                    &format!("{tag}_hi_{c64}"),
                );

                for sub in 0..4usize {
                    let k_sub = k.reg(PtxType::U32);
                    let p_ksub = k.reg(PtxType::Pred);
                    k.emit(format!("add.u32 {k_sub}, {k_chunk}, {};", (sub as u32) * 16));
                    k.emit(format!("setp.ge.u32 {p_ksub}, {k_sub}, {cols};"));
                    k.bra_if(p_ksub, &l_skip_c64);

                    let src_lane = k.reg(PtxType::U32);
                    k.emit(format!("add.u32 {src_lane}, {quad_base}, {};", sub as u32));

                    let shfl_select4 = |k: &mut PtxKernel, w4: &[PtxReg]| -> PtxReg {
                        let s0 = k.reg(PtxType::B32);
                        let s1 = k.reg(PtxType::B32);
                        let s2 = k.reg(PtxType::B32);
                        let s3 = k.reg(PtxType::B32);
                        k.emit(format!("shfl.sync.idx.b32 {s0}, {}, {src_lane}, 31, -1;", w4[0]));
                        k.emit(format!("shfl.sync.idx.b32 {s1}, {}, {src_lane}, 31, -1;", w4[1]));
                        k.emit(format!("shfl.sync.idx.b32 {s2}, {}, {src_lane}, 31, -1;", w4[2]));
                        k.emit(format!("shfl.sync.idx.b32 {s3}, {}, {src_lane}, 31, -1;", w4[3]));
                        let sel01 = k.reg(PtxType::B32);
                        let sel23 = k.reg(PtxType::B32);
                        let sel = k.reg(PtxType::B32);
                        k.emit(format!("selp.b32 {sel01}, {s1}, {s0}, {p_tig_odd};"));
                        k.emit(format!("selp.b32 {sel23}, {s3}, {s2}, {p_tig_odd};"));
                        k.emit(format!("selp.b32 {sel}, {sel23}, {sel01}, {p_tig_ge2};"));
                        sel
                    };

                    let a0 = shfl_select4(k, &raw_lo[0..4]);
                    let a2 = shfl_select4(k, &raw_lo[4..8]);
                    let a1 = shfl_select4(k, &raw_hi[0..4]);
                    let a3 = shfl_select4(k, &raw_hi[4..8]);

                    let b0 = k.reg(PtxType::B32);
                    let b1 = k.reg(PtxType::B32);
                    k.emit(format!("mov.b32 {b0}, 0;"));
                    k.emit(format!("mov.b32 {b1}, 0;"));
                    let off0 = (c64 * 4 + sub) * 32;
                    let off1 = off0 + 16;
                    k.emit(format!("@{p_gid_t} ld.shared.b32 {b0}, [{smem_b_base}+{off0}];"));
                    k.emit(format!("@{p_gid_t} ld.shared.b32 {b1}, [{smem_b_base}+{off1}];"));

                    k.mma_m16n8k16_bf16_f32([a0, a1, a2, a3], [b0, b1], *acc);
                }

                k.emit_label(&l_skip_c64);
            }
        };

    emit_bf16_128k_pass(k, w_base_lo, w_base_hi, &mut c_acc, "main");
    if epi.is_gated_pair() {
        emit_bf16_128k_pass(k, w_up_lo, w_up_hi, &mut c_up, "up");
    }

    k.emit_label(&l_after_mma);
    k.bar_sync();

    k.emit(format!("add.u32 {k0}, {k0}, {K_SLICE};"));
    k.bra(&l_ks);
    k.emit_label(&l_ks_end);

    let one = k.reg(PtxType::F32);
    k.emit(format!("mov.f32 {one}, 0f3f800000;"));
    emit_mma_16x8_splitk_epilogue(
        k,
        epi,
        act_smem,
        tid,
        wid,
        gid,
        col0,
        t0,
        t_cnt,
        row_base,
        n,
        &c_acc,
        if epi.is_gated_pair() {
            Some(&c_up)
        } else {
            None
        },
        one,
        one,
        false,
        8,
        out,
        aux,
        x_streams,
    );

    k.emit_label(&l_ep_done);
    k.pdl_launch_dependents();
    k.ret();
}
