use crate::cuda_driver::CudaDriverDeviceInfo;
use std::fmt::{self, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxTarget {
    Sm80,
    Sm89,
    Sm90a,
    Sm120a,
}

impl PtxTarget {
    pub fn from_device(info: &CudaDriverDeviceInfo) -> Self {
        if info.cc_major >= 12 && (info.driver_version == 0 || info.driver_version >= 12_080) {
            Self::Sm120a
        } else if info.cc_major == 9 {
            Self::Sm90a
        } else if info.cc_major == 8 && info.cc_minor >= 9 {
            Self::Sm89
        } else {
            Self::Sm80
        }
    }

    pub const fn version_str(self) -> &'static str {
        match self {
            Self::Sm80 => "8.0",
            Self::Sm89 => "8.1",
            Self::Sm90a => "8.5",
            Self::Sm120a => "8.7",
        }
    }

    pub const fn target_str(self) -> &'static str {
        match self {
            Self::Sm80 => "sm_80",
            Self::Sm89 => "sm_89",
            Self::Sm90a => "sm_90a",
            Self::Sm120a => "sm_120a",
        }
    }

    pub const fn supports_fp8_cvt(self) -> bool {
        matches!(self, Self::Sm89 | Self::Sm90a | Self::Sm120a)
    }

    pub const fn supports_fp4_cvt(self) -> bool {
        matches!(self, Self::Sm120a)
    }

    pub const fn supports_pdl(self) -> bool {
        matches!(self, Self::Sm90a | Self::Sm120a)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxType {
    Pred,
    B8,
    U16,
    B16,
    U32,
    S32,
    B32,
    F32,
    U64,
    S64,
    B64,
}

impl PtxType {
    const ALL: [PtxType; 11] = [
        Self::Pred,
        Self::B8,
        Self::U16,
        Self::B16,
        Self::U32,
        Self::S32,
        Self::B32,
        Self::F32,
        Self::U64,
        Self::S64,
        Self::B64,
    ];

    pub const fn ptx_decl_name(self) -> &'static str {
        match self {
            Self::Pred => ".pred",
            Self::B8 => ".b8",
            Self::U16 => ".u16",
            Self::B16 => ".b16",
            Self::U32 => ".u32",
            Self::S32 => ".s32",
            Self::B32 => ".b32",
            Self::F32 => ".f32",
            Self::U64 => ".u64",
            Self::S64 => ".s64",
            Self::B64 => ".b64",
        }
    }

    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Pred => "%p",
            Self::B8 => "%qb",
            Self::U16 => "%uh",
            Self::B16 => "%bh",
            Self::U32 => "%r",
            Self::S32 => "%rs",
            Self::B32 => "%b",
            Self::F32 => "%f",
            Self::U64 => "%rd",
            Self::S64 => "%rds",
            Self::B64 => "%bd",
        }
    }

    const fn idx(self) -> usize {
        match self {
            Self::Pred => 0,
            Self::B8 => 1,
            Self::U16 => 2,
            Self::B16 => 3,
            Self::U32 => 4,
            Self::S32 => 5,
            Self::B32 => 6,
            Self::F32 => 7,
            Self::U64 => 8,
            Self::S64 => 9,
            Self::B64 => 10,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PtxReg {
    pub id: usize,
    pub ty: PtxType,
}

impl fmt::Display for PtxReg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.ty.prefix(), self.id)
    }
}

pub struct PtxParam {
    pub name: String,
    pub ty: PtxType,
    pub reg: PtxReg,
}

pub struct PtxModule {
    pub target: PtxTarget,
    pub uses_dyn_smem: bool,
    kernels: Vec<String>,
}

impl PtxModule {
    pub fn new(target: PtxTarget) -> Self {
        Self {
            target,
            uses_dyn_smem: false,
            kernels: Vec::new(),
        }
    }

    pub fn add_kernel(&mut self, name: &str, build_fn: impl FnOnce(&mut PtxKernel)) {
        let mut kb = PtxKernel::new(self.target, name);
        build_fn(&mut kb);
        if kb.uses_dyn_smem {
            self.uses_dyn_smem = true;
        }
        self.kernels.push(kb.finish());
    }

    pub fn finish(self) -> String {
        let mut out = String::with_capacity(self.kernels.len() * 2048 + 128);
        let _ = writeln!(out, ".version {}", self.target.version_str());
        let _ = writeln!(out, ".target {}", self.target.target_str());
        let _ = writeln!(out, ".address_size 64");
        if self.uses_dyn_smem {
            let _ = writeln!(out, ".extern .shared .align 16 .b8 dyn_smem[];");
        }
        let _ = writeln!(out);
        for k in &self.kernels {
            out.push_str(k);
            out.push('\n');
        }
        out
    }
}

pub struct PtxKernel {
    pub target: PtxTarget,
    pub name: String,
    params: Vec<PtxParam>,
    reg_counts: [usize; 11],
    label_counter: usize,
    static_smem_bytes: Option<usize>,
    uses_dyn_smem: bool,
    maxntid: Option<u32>,
    body: String,
}

impl PtxKernel {
    pub fn new(target: PtxTarget, name: &str) -> Self {
        Self {
            target,
            name: name.to_string(),
            params: Vec::new(),
            reg_counts: [0; 11],
            label_counter: 0,
            static_smem_bytes: None,
            uses_dyn_smem: false,
            maxntid: None,
            body: String::with_capacity(4096),
        }
    }

    pub fn set_maxntid(&mut self, threads: u32) {
        self.maxntid = Some(threads);
    }

    pub fn reg(&mut self, ty: PtxType) -> PtxReg {
        let idx = ty.idx();
        let id = self.reg_counts[idx];
        self.reg_counts[idx] += 1;
        PtxReg { id, ty }
    }

    pub fn reg_array(&mut self, ty: PtxType, n: usize) -> Vec<PtxReg> {
        (0..n).map(|_| self.reg(ty)).collect()
    }

    pub fn param_u64(&mut self, name: &str) -> PtxReg {
        let r = self.reg(PtxType::U64);
        self.params.push(PtxParam {
            name: name.to_string(),
            ty: PtxType::U64,
            reg: r,
        });
        r
    }

    pub fn param_u32(&mut self, name: &str) -> PtxReg {
        let r = self.reg(PtxType::U32);
        self.params.push(PtxParam {
            name: name.to_string(),
            ty: PtxType::U32,
            reg: r,
        });
        r
    }

    pub fn param_f32(&mut self, name: &str) -> PtxReg {
        let r = self.reg(PtxType::F32);
        self.params.push(PtxParam {
            name: name.to_string(),
            ty: PtxType::F32,
            reg: r,
        });
        r
    }

    pub fn static_smem_u32(&mut self, bytes: usize) -> PtxReg {
        self.static_smem_bytes = Some(bytes.max(16));
        let r = self.reg(PtxType::U32);
        self.emit(format!("mov.u32 {r}, k_smem;"));
        r
    }

    pub fn dyn_smem_u32(&mut self) -> PtxReg {
        self.uses_dyn_smem = true;
        let r = self.reg(PtxType::U32);
        self.emit(format!("mov.u32 {r}, dyn_smem;"));
        r
    }

    pub fn emit(&mut self, line: impl AsRef<str>) {
        let _ = writeln!(self.body, "    {}", line.as_ref());
    }

    pub fn emit_raw(&mut self, line: impl AsRef<str>) {
        let _ = writeln!(self.body, "{}", line.as_ref());
    }

    pub fn label(&mut self, prefix: &str) -> String {
        let id = self.label_counter;
        self.label_counter += 1;
        format!("L_{prefix}_{id}")
    }

    pub fn emit_label(&mut self, lbl: &str) {
        let _ = writeln!(self.body, "{lbl}:");
    }

    pub fn bra(&mut self, lbl: &str) {
        self.emit(format!("bra {lbl};"));
    }

    pub fn bra_if(&mut self, pred: PtxReg, lbl: &str) {
        self.emit(format!("@{pred} bra {lbl};"));
    }

    pub fn bra_if_not(&mut self, pred: PtxReg, lbl: &str) {
        self.emit(format!("@!{pred} bra {lbl};"));
    }

    pub fn ret(&mut self) {
        self.emit("ret;");
    }

    pub fn tid_x(&mut self) -> PtxReg {
        let r = self.reg(PtxType::U32);
        self.emit(format!("mov.u32 {r}, %tid.x;"));
        r
    }

    pub fn ntid_x(&mut self) -> PtxReg {
        let r = self.reg(PtxType::U32);
        self.emit(format!("mov.u32 {r}, %ntid.x;"));
        r
    }

    pub fn ctaid_x(&mut self) -> PtxReg {
        let r = self.reg(PtxType::U32);
        self.emit(format!("mov.u32 {r}, %ctaid.x;"));
        r
    }

    pub fn ctaid_y(&mut self) -> PtxReg {
        let r = self.reg(PtxType::U32);
        self.emit(format!("mov.u32 {r}, %ctaid.y;"));
        r
    }

    pub fn ctaid_z(&mut self) -> PtxReg {
        let r = self.reg(PtxType::U32);
        self.emit(format!("mov.u32 {r}, %ctaid.z;"));
        r
    }

    pub fn lane_id(&mut self, tid: PtxReg) -> PtxReg {
        let r = self.reg(PtxType::U32);
        self.emit(format!("and.b32 {r}, {tid}, 31;"));
        r
    }

    pub fn warp_id(&mut self, tid: PtxReg) -> PtxReg {
        let r = self.reg(PtxType::U32);
        self.emit(format!("shr.u32 {r}, {tid}, 5;"));
        r
    }

    pub fn nctaid_x(&mut self) -> PtxReg {
        let r = self.reg(PtxType::U32);
        self.emit(format!("mov.u32 {r}, %nctaid.x;"));
        r
    }

    pub fn bar_sync(&mut self) {
        self.emit("bar.sync 0;");
    }

    pub fn pdl_wait(&mut self) {
        if self.target.supports_pdl() {
            self.emit("griddepcontrol.wait;");
        }
    }

    pub fn pdl_launch_dependents(&mut self) {
        if self.target.supports_pdl() {
            self.emit("griddepcontrol.launch_dependents;");
        }
    }

    pub fn create_evict_first_policy(&mut self) -> PtxReg {
        let p = self.reg(PtxType::B64);
        self.emit(format!("createpolicy.fractional.L2::evict_first.b64 {p}, 0f3f800000;"));
        p
    }

    pub fn create_evict_last_policy(&mut self) -> PtxReg {
        let p = self.reg(PtxType::B64);
        self.emit(format!("createpolicy.fractional.L2::evict_last.b64 {p}, 0f3f800000;"));
        p
    }

    pub fn ld_global_v4_keep(&mut self, addr: PtxReg, policy: PtxReg) -> [PtxReg; 4] {
        let d0 = self.reg(PtxType::B32);
        let d1 = self.reg(PtxType::B32);
        let d2 = self.reg(PtxType::B32);
        let d3 = self.reg(PtxType::B32);
        self.emit(format!(
            "ld.global.ca.L2::cache_hint.v4.b32 {{{d0}, {d1}, {d2}, {d3}}}, [{addr}], {policy};"
        ));
        [d0, d1, d2, d3]
    }

    pub fn e2m1x2_b8_to_f16x2(&mut self, b8: PtxReg) -> PtxReg {
        let dst = self.reg(PtxType::B32);
        if self.target.supports_fp4_cvt() {
            self.emit(format!("cvt.rn.f16x2.e2m1x2 {dst}, {b8};"));
            return dst;
        }
        let u16_tmp = self.reg(PtxType::U16);
        let u32_tmp = self.reg(PtxType::U32);
        let lo_u = self.reg(PtxType::U32);
        let hi_u = self.reg(PtxType::U32);
        let hi_s = self.reg(PtxType::U32);
        self.emit(format!("mov.b16 {u16_tmp}, {{{b8}, {b8}}};"));
        self.emit(format!("cvt.u32.u16 {u32_tmp}, {u16_tmp};"));
        self.emit(format!("and.b32 {lo_u}, {u32_tmp}, 0xf;"));
        self.emit(format!("shr.u32 {hi_s}, {u32_tmp}, 4;"));
        self.emit(format!("and.b32 {hi_u}, {hi_s}, 0xf;"));
        let f0 = self.e2m1_nibble_to_f32_alu(lo_u);
        let f1 = self.e2m1_nibble_to_f32_alu(hi_u);
        let pair = self.f32_pair_to_f16x2(f0, f1);
        self.emit(format!("mov.b32 {dst}, {pair};"));
        dst
    }

    pub fn ld_global_nc_v4_stream(&mut self, addr: PtxReg, policy: PtxReg) -> [PtxReg; 4] {
        let d0 = self.reg(PtxType::B32);
        let d1 = self.reg(PtxType::B32);
        let d2 = self.reg(PtxType::B32);
        let d3 = self.reg(PtxType::B32);
        self.emit(format!(
            "ld.global.nc.L2::cache_hint.v4.b32 {{{d0}, {d1}, {d2}, {d3}}}, [{addr}], {policy};"
        ));
        [d0, d1, d2, d3]
    }

    pub fn ld_global_nc_v2_stream(&mut self, addr: PtxReg, policy: PtxReg) -> [PtxReg; 2] {
        let d0 = self.reg(PtxType::B32);
        let d1 = self.reg(PtxType::B32);
        self.emit(format!(
            "ld.global.nc.L2::cache_hint.v2.b32 {{{d0}, {d1}}}, [{addr}], {policy};"
        ));
        [d0, d1]
    }

    pub fn ld_global_nc_v4_b32(&mut self, addr: PtxReg) -> [PtxReg; 4] {
        let d0 = self.reg(PtxType::B32);
        let d1 = self.reg(PtxType::B32);
        let d2 = self.reg(PtxType::B32);
        let d3 = self.reg(PtxType::B32);
        self.emit(format!(
            "ld.global.nc.v4.b32 {{{d0}, {d1}, {d2}, {d3}}}, [{addr}];"
        ));
        [d0, d1, d2, d3]
    }

    pub fn ld_global_v4_b32(&mut self, addr: PtxReg) -> [PtxReg; 4] {
        let d0 = self.reg(PtxType::B32);
        let d1 = self.reg(PtxType::B32);
        let d2 = self.reg(PtxType::B32);
        let d3 = self.reg(PtxType::B32);
        self.emit(format!("ld.global.v4.b32 {{{d0}, {d1}, {d2}, {d3}}}, [{addr}];"));
        [d0, d1, d2, d3]
    }

    pub fn st_global_v4_b32(&mut self, addr: PtxReg, src: [PtxReg; 4]) {
        self.emit(format!(
            "st.global.v4.b32 [{addr}], {{{}, {}, {}, {}}};",
            src[0], src[1], src[2], src[3]
        ));
    }

    pub fn addr_add_u32_elem(&mut self, base: PtxReg, elem_idx: PtxReg, elem_bytes: u32) -> PtxReg {
        let off = self.reg(PtxType::U64);
        let dst = self.reg(PtxType::U64);
        self.emit(format!("mul.wide.u32 {off}, {elem_idx}, {elem_bytes};"));
        self.emit(format!("add.u64 {dst}, {base}, {off};"));
        dst
    }

    pub fn bf16_to_f32(&mut self, raw_u16_or_u32: PtxReg) -> PtxReg {
        let u = self.reg(PtxType::U32);
        let sh = self.reg(PtxType::U32);
        let f = self.reg(PtxType::F32);
        match raw_u16_or_u32.ty {
            PtxType::U16 | PtxType::B16 => {
                self.emit(format!("cvt.u32.u16 {u}, {raw_u16_or_u32};"));
            }
            _ => {
                self.emit(format!("and.b32 {u}, {raw_u16_or_u32}, 0xffff;"));
            }
        }
        self.emit(format!("shl.b32 {sh}, {u}, 16;"));
        self.emit(format!("mov.b32 {f}, {sh};"));
        f
    }

    pub fn bf16x2_to_f32_pair(&mut self, b32_pair: PtxReg) -> (PtxReg, PtxReg) {
        let lo_u = self.reg(PtxType::U32);
        let hi_u = self.reg(PtxType::U32);
        let f_lo = self.reg(PtxType::F32);
        let f_hi = self.reg(PtxType::F32);
        self.emit(format!("shl.b32 {lo_u}, {b32_pair}, 16;"));
        self.emit(format!("and.b32 {hi_u}, {b32_pair}, 0xffff0000;"));
        self.emit(format!("mov.b32 {f_lo}, {lo_u};"));
        self.emit(format!("mov.b32 {f_hi}, {hi_u};"));
        (f_lo, f_hi)
    }

    pub fn f32_to_bf16(&mut self, src: PtxReg) -> PtxReg {
        let d = self.reg(PtxType::B16);
        self.emit(format!("cvt.rn.bf16.f32 {d}, {src};"));
        d
    }

    pub fn f32_pair_to_bf16x2(&mut self, lo: PtxReg, hi: PtxReg) -> PtxReg {
        let b_lo = self.f32_to_bf16(lo);
        let b_hi = self.f32_to_bf16(hi);
        let dst = self.reg(PtxType::B32);
        self.emit(format!("mov.b32 {dst}, {{{b_lo}, {b_hi}}};"));
        dst
    }

    pub fn f16x2_to_f32_pair(&mut self, b32_pair: PtxReg) -> (PtxReg, PtxReg) {
        let h0 = self.reg(PtxType::B16);
        let h1 = self.reg(PtxType::B16);
        let f0 = self.reg(PtxType::F32);
        let f1 = self.reg(PtxType::F32);
        self.emit(format!("mov.b32 {{{h0}, {h1}}}, {b32_pair};"));
        self.emit(format!("cvt.f32.f16 {f0}, {h0};"));
        self.emit(format!("cvt.f32.f16 {f1}, {h1};"));
        (f0, f1)
    }

    pub fn f32_pair_to_f16x2(&mut self, lo: PtxReg, hi: PtxReg) -> PtxReg {
        let dst = self.reg(PtxType::B32);
        self.emit(format!("cvt.rn.f16x2.f32 {dst}, {hi}, {lo};"));
        dst
    }

    /// Expands 1 byte storing 2 E4M3/F16-scalar -> use pair helper for throughput.
    pub fn e4m3_to_f32_exact(&mut self, byte_u32: PtxReg) -> PtxReg {
        if self.target.supports_fp8_cvt() {
            let masked = self.reg(PtxType::U32);
            let h16_lo = self.reg(PtxType::B16);
            let h16_hi = self.reg(PtxType::B16);
            let h2 = self.reg(PtxType::B32);
            let h_lo = self.reg(PtxType::B16);
            let h_hi = self.reg(PtxType::B16);
            let f_out = self.reg(PtxType::F32);
            self.emit(format!("and.b32 {masked}, {byte_u32}, 0xff;"));
            self.emit(format!("mov.b32 {{{h16_lo}, {h16_hi}}}, {masked};"));
            self.emit(format!("cvt.rn.f16x2.e4m3x2 {h2}, {h16_lo};"));
            self.emit(format!("mov.b32 {{{h_lo}, {h_hi}}}, {h2};"));
            self.emit(format!("cvt.f32.f16 {f_out}, {h_lo};"));
            return f_out;
        }
        // Sterbenz-exact E4M3FN -> F32 ALU decode on SM80.
        let mag = self.reg(PtxType::U32);
        let msh = self.reg(PtxType::U32);
        let b_norm_u = self.reg(PtxType::U32);
        let f_norm = self.reg(PtxType::F32);
        let f_sub = self.reg(PtxType::F32);
        let p_sub = self.reg(PtxType::Pred);
        let f_abs = self.reg(PtxType::F32);
        let b_abs = self.reg(PtxType::B32);
        let sign = self.reg(PtxType::U32);
        let s31 = self.reg(PtxType::U32);
        let b_signed = self.reg(PtxType::B32);
        let p_nan = self.reg(PtxType::Pred);
        let b_out = self.reg(PtxType::B32);
        let f_out = self.reg(PtxType::F32);

        self.emit(format!("and.b32 {mag}, {byte_u32}, 0x7f;"));
        self.emit(format!("shl.b32 {msh}, {mag}, 20;"));
        self.emit(format!("add.u32 {b_norm_u}, {msh}, 0x3c000000;"));
        self.emit(format!("mov.b32 {f_norm}, {b_norm_u};"));
        self.emit(format!("fma.rn.f32 {f_sub}, {f_norm}, 0f40000000, 0fbc800000;"));
        self.emit(format!("setp.lt.u32 {p_sub}, {mag}, 8;"));
        self.emit(format!("selp.f32 {f_abs}, {f_sub}, {f_norm}, {p_sub};"));
        self.emit(format!("mov.b32 {b_abs}, {f_abs};"));
        self.emit(format!("and.b32 {sign}, {byte_u32}, 0x80;"));
        self.emit(format!("shl.b32 {s31}, {sign}, 24;"));
        self.emit(format!("or.b32 {b_signed}, {b_abs}, {s31};"));
        self.emit(format!("setp.eq.u32 {p_nan}, {mag}, 0x7f;"));
        self.emit(format!("selp.b32 {b_out}, 0x7fc00000, {b_signed}, {p_nan};"));
        self.emit(format!("mov.b32 {f_out}, {b_out};"));
        f_out
    }

    pub fn e4m3x2_u16_to_f32_pair(&mut self, sc_u16: PtxReg) -> (PtxReg, PtxReg) {
        if self.target.supports_fp8_cvt() {
            let b16 = self.reg(PtxType::B16);
            let h2 = self.reg(PtxType::B32);
            self.emit(format!("mov.b16 {b16}, {sc_u16};"));
            self.emit(format!("cvt.rn.f16x2.e4m3x2 {h2}, {b16};"));
            return self.f16x2_to_f32_pair(h2);
        }
        let u32_all = self.reg(PtxType::U32);
        let u32_hi = self.reg(PtxType::U32);
        self.emit(format!("cvt.u32.u16 {u32_all}, {sc_u16};"));
        self.emit(format!("shr.u32 {u32_hi}, {u32_all}, 8;"));
        (self.e4m3_to_f32_exact(u32_all), self.e4m3_to_f32_exact(u32_hi))
    }

    /// Converts 4 packed E4M3 weights in a `.b32` word into two `.f16x2` (`b32`) registers:
    /// `dst[0]` = `(col0, col1)` and `dst[1]` = `(col2, col3)`.
    pub fn e4m3x4_to_f16x2_pair(&mut self, word_b32: PtxReg) -> [PtxReg; 2] {
        if self.target.supports_fp8_cvt() {
            let h0 = self.reg(PtxType::B16);
            let h1 = self.reg(PtxType::B16);
            let d0 = self.reg(PtxType::B32);
            let d1 = self.reg(PtxType::B32);
            self.emit(format!("mov.b32 {{{h0}, {h1}}}, {word_b32};"));
            self.emit(format!("cvt.rn.f16x2.e4m3x2 {d0}, {h0};"));
            self.emit(format!("cvt.rn.f16x2.e4m3x2 {d1}, {h1};"));
            return [d0, d1];
        }
        let w_u = self.reg(PtxType::U32);
        let u0 = self.reg(PtxType::U32);
        let u1 = self.reg(PtxType::U32);
        let u2 = self.reg(PtxType::U32);
        let u3 = self.reg(PtxType::U32);
        self.emit(format!("mov.b32 {w_u}, {word_b32};"));
        self.emit(format!("mov.u32 {u0}, {w_u};"));
        self.emit(format!("shr.u32 {u1}, {w_u}, 8;"));
        self.emit(format!("shr.u32 {u2}, {w_u}, 16;"));
        self.emit(format!("shr.u32 {u3}, {w_u}, 24;"));
        let f0 = self.e4m3_to_f32_exact(u0);
        let f1 = self.e4m3_to_f32_exact(u1);
        let f2 = self.e4m3_to_f32_exact(u2);
        let f3 = self.e4m3_to_f32_exact(u3);
        [self.f32_pair_to_f16x2(f0, f1), self.f32_pair_to_f16x2(f2, f3)]
    }

    /// Converts the low 2 packed E4M3 bytes in a 32-bit register into one `.f16x2` (`.b32`) register.
    pub fn e4m3x2_lo_u32_to_f16x2(&mut self, pair_u32: PtxReg) -> PtxReg {
        if self.target.supports_fp8_cvt() {
            let wb = self.reg(PtxType::B32);
            let b_lo = self.reg(PtxType::B16);
            let b_hi = self.reg(PtxType::B16);
            let dst = self.reg(PtxType::B32);
            self.emit(format!("mov.b32 {wb}, {pair_u32};"));
            self.emit(format!("mov.b32 {{{b_lo}, {b_hi}}}, {wb};"));
            self.emit(format!("cvt.rn.f16x2.e4m3x2 {dst}, {b_lo};"));
            return dst;
        }
        let u0 = self.reg(PtxType::U32);
        let u1 = self.reg(PtxType::U32);
        self.emit(format!("mov.b32 {u0}, {pair_u32};"));
        self.emit(format!("shr.u32 {u1}, {u0}, 8;"));
        let f0 = self.e4m3_to_f32_exact(u0);
        let f1 = self.e4m3_to_f32_exact(u1);
        self.f32_pair_to_f16x2(f0, f1)
    }

    /// Converts 4 packed E4M3 weights in a `.b32` word into four `f32` registers `(col0..col3)`.
    pub fn e4m3x4_to_f32x4(&mut self, word_b32: PtxReg) -> [PtxReg; 4] {
        if self.target.supports_fp8_cvt() {
            let [p0, p1] = self.e4m3x4_to_f16x2_pair(word_b32);
            let (f0, f1) = self.f16x2_to_f32_pair(p0);
            let (f2, f3) = self.f16x2_to_f32_pair(p1);
            return [f0, f1, f2, f3];
        }
        let w_u = self.reg(PtxType::U32);
        let u1 = self.reg(PtxType::U32);
        let u2 = self.reg(PtxType::U32);
        let u3 = self.reg(PtxType::U32);
        self.emit(format!("mov.b32 {w_u}, {word_b32};"));
        self.emit(format!("shr.u32 {u1}, {w_u}, 8;"));
        self.emit(format!("shr.u32 {u2}, {w_u}, 16;"));
        self.emit(format!("shr.u32 {u3}, {w_u}, 24;"));
        [
            self.e4m3_to_f32_exact(w_u),
            self.e4m3_to_f32_exact(u1),
            self.e4m3_to_f32_exact(u2),
            self.e4m3_to_f32_exact(u3),
        ]
    }

    /// Decodes a single 4-bit E2M1 nibble (`0..15` in low 4 bits of `u32`) to `f32`.
    pub fn e2m1_nibble_to_f32_alu(&mut self, nib_u32: PtxReg) -> PtxReg {
        let sign = self.reg(PtxType::U32);
        let s31 = self.reg(PtxType::U32);
        let mag = self.reg(PtxType::U32);
        let exp = self.reg(PtxType::U32);
        let mant = self.reg(PtxType::U32);
        let e126 = self.reg(PtxType::U32);
        let esh = self.reg(PtxType::U32);
        let msh = self.reg(PtxType::U32);
        let b_norm = self.reg(PtxType::B32);
        let f_m = self.reg(PtxType::F32);
        let f_sub_abs = self.reg(PtxType::F32);
        let b_sub_abs = self.reg(PtxType::B32);
        let b_sub = self.reg(PtxType::B32);
        let p_sub = self.reg(PtxType::Pred);
        let b_res = self.reg(PtxType::B32);
        let f_res = self.reg(PtxType::F32);

        self.emit(format!("and.b32 {sign}, {nib_u32}, 0x8;"));
        self.emit(format!("shl.b32 {s31}, {sign}, 28;"));
        self.emit(format!("and.b32 {mag}, {nib_u32}, 0x7;"));
        self.emit(format!("shr.u32 {exp}, {mag}, 1;"));
        self.emit(format!("and.b32 {mant}, {mag}, 0x1;"));

        self.emit(format!("add.u32 {e126}, {exp}, 126;"));
        self.emit(format!("shl.b32 {esh}, {e126}, 23;"));
        self.emit(format!("shl.b32 {msh}, {mant}, 22;"));
        self.emit(format!("or.b32 {b_norm}, {s31}, {esh};"));
        self.emit(format!("or.b32 {b_norm}, {b_norm}, {msh};"));

        self.emit(format!("cvt.rn.f32.u32 {f_m}, {mant};"));
        self.emit(format!("mul.f32 {f_sub_abs}, {f_m}, 0f3f000000;"));
        self.emit(format!("mov.b32 {b_sub_abs}, {f_sub_abs};"));
        self.emit(format!("or.b32 {b_sub}, {s31}, {b_sub_abs};"));

        self.emit(format!("setp.eq.u32 {p_sub}, {exp}, 0;"));
        self.emit(format!("selp.b32 {b_res}, {b_sub}, {b_norm}, {p_sub};"));
        self.emit(format!("mov.b32 {f_res}, {b_res};"));
        f_res
    }

    /// Converts 8 packed NVFP4 E2M1 nibbles in `word_b32` into four `.f16x2` (`b32`) registers:
    /// each `d[i]` holds `(even_lo_f16, odd_hi_f16)`.
    pub fn e2m1x8_to_f16x2x4(&mut self, word_b32: PtxReg) -> [PtxReg; 4] {
        if self.target.supports_fp4_cvt() {
            let b0 = self.reg(PtxType::B8);
            let b1 = self.reg(PtxType::B8);
            let b2 = self.reg(PtxType::B8);
            let b3 = self.reg(PtxType::B8);
            let d0 = self.reg(PtxType::B32);
            let d1 = self.reg(PtxType::B32);
            let d2 = self.reg(PtxType::B32);
            let d3 = self.reg(PtxType::B32);
            self.emit(format!("mov.b32 {{{b0}, {b1}, {b2}, {b3}}}, {word_b32};"));
            self.emit(format!("cvt.rn.f16x2.e2m1x2 {d0}, {b0};"));
            self.emit(format!("cvt.rn.f16x2.e2m1x2 {d1}, {b1};"));
            self.emit(format!("cvt.rn.f16x2.e2m1x2 {d2}, {b2};"));
            self.emit(format!("cvt.rn.f16x2.e2m1x2 {d3}, {b3};"));
            return [d0, d1, d2, d3];
        }
        let w_u = self.reg(PtxType::U32);
        let lut_lo = self.reg(PtxType::B32);
        let lut_hi = self.reg(PtxType::B32);
        self.emit(format!("mov.b32 {w_u}, {word_b32};"));
        self.emit(format!("mov.b32 {lut_lo}, 0x3e3c3800;"));
        self.emit(format!("mov.b32 {lut_hi}, 0x46444240;"));
        let mut out = [PtxReg { id: 0, ty: PtxType::B32 }; 4];
        for i in 0..4 {
            let b_u = if i == 0 {
                w_u
            } else {
                let s = self.reg(PtxType::U32);
                self.emit(format!("shr.u32 {s}, {w_u}, {};", i * 8));
                s
            };
            let mag_b = self.reg(PtxType::U32);
            let sel_raw = self.reg(PtxType::U32);
            let sel_u = self.reg(PtxType::U32);
            let sel_b = self.reg(PtxType::B32);
            let abs_h2 = self.reg(PtxType::B32);
            let sgn_b = self.reg(PtxType::U32);
            let sm_raw = self.reg(PtxType::U32);
            let sm_u = self.reg(PtxType::U32);
            let sm_b = self.reg(PtxType::B32);
            let d_out = self.reg(PtxType::B32);
            self.emit(format!("and.b32 {mag_b}, {b_u}, 0x77;"));
            self.emit(format!("mul.lo.u32 {sel_raw}, {mag_b}, 0x110;"));
            self.emit(format!("and.b32 {sel_u}, {sel_raw}, 0x7070;"));
            self.emit(format!("mov.b32 {sel_b}, {sel_u};"));
            self.emit(format!("prmt.b32 {abs_h2}, {lut_lo}, {lut_hi}, {sel_b};"));
            self.emit(format!("and.b32 {sgn_b}, {b_u}, 0x88;"));
            self.emit(format!("mul.lo.u32 {sm_raw}, {sgn_b}, 0x01001000;"));
            self.emit(format!("and.b32 {sm_u}, {sm_raw}, 0x80008000;"));
            self.emit(format!("mov.b32 {sm_b}, {sm_u};"));
            self.emit(format!("or.b32 {d_out}, {abs_h2}, {sm_b};"));
            out[i] = d_out;
        }
        out
    }

    pub fn e2m1x2_lo_byte_u32_to_f16x2(&mut self, byte_u32: PtxReg) -> PtxReg {
        if self.target.supports_fp4_cvt() {
            let wb = self.reg(PtxType::B32);
            let b0 = self.reg(PtxType::B8);
            let b1 = self.reg(PtxType::B8);
            let b2 = self.reg(PtxType::B8);
            let b3 = self.reg(PtxType::B8);
            let dst = self.reg(PtxType::B32);
            self.emit(format!("mov.b32 {wb}, {byte_u32};"));
            self.emit(format!("mov.b32 {{{b0}, {b1}, {b2}, {b3}}}, {wb};"));
            self.emit(format!("cvt.rn.f16x2.e2m1x2 {dst}, {b0};"));
            return dst;
        }
        let lut_lo = self.reg(PtxType::B32);
        let lut_hi = self.reg(PtxType::B32);
        let mag_b = self.reg(PtxType::U32);
        let sel_raw = self.reg(PtxType::U32);
        let sel_u = self.reg(PtxType::U32);
        let sel_b = self.reg(PtxType::B32);
        let abs_h2 = self.reg(PtxType::B32);
        let sgn_b = self.reg(PtxType::U32);
        let sm_raw = self.reg(PtxType::U32);
        let sm_u = self.reg(PtxType::U32);
        let sm_b = self.reg(PtxType::B32);
        let dst = self.reg(PtxType::B32);
        self.emit(format!("mov.b32 {lut_lo}, 0x3e3c3800;"));
        self.emit(format!("mov.b32 {lut_hi}, 0x46444240;"));
        self.emit(format!("and.b32 {mag_b}, {byte_u32}, 0x77;"));
        self.emit(format!("mul.lo.u32 {sel_raw}, {mag_b}, 0x110;"));
        self.emit(format!("and.b32 {sel_u}, {sel_raw}, 0x7070;"));
        self.emit(format!("mov.b32 {sel_b}, {sel_u};"));
        self.emit(format!("prmt.b32 {abs_h2}, {lut_lo}, {lut_hi}, {sel_b};"));
        self.emit(format!("and.b32 {sgn_b}, {byte_u32}, 0x88;"));
        self.emit(format!("mul.lo.u32 {sm_raw}, {sgn_b}, 0x01001000;"));
        self.emit(format!("and.b32 {sm_u}, {sm_raw}, 0x80008000;"));
        self.emit(format!("mov.b32 {sm_b}, {sm_u};"));
        self.emit(format!("or.b32 {dst}, {abs_h2}, {sm_b};"));
        dst
    }

    /// Quantizes two `f32` scalars `(even_lo, odd_hi)` to 1 E2M1x2 `.b8` register (`even` in low nibble).
    pub fn f32_pair_to_e2m1_b8(&mut self, lo: PtxReg, hi: PtxReg) -> PtxReg {
        let d = self.reg(PtxType::B8);
        if self.target.supports_fp4_cvt() {
            self.emit(format!("cvt.rn.satfinite.e2m1x2.f32 {d}, {hi}, {lo};"));
            return d;
        }
        let c_lo = self.f32_to_e2m1_nibble_alu(lo);
        let c_hi = self.f32_to_e2m1_nibble_alu(hi);
        let shifted = self.reg(PtxType::U32);
        let packed = self.reg(PtxType::U32);
        let packed_u16 = self.reg(PtxType::U16);
        let dummy = self.reg(PtxType::B8);
        self.emit(format!("shl.b32 {shifted}, {c_hi}, 4;"));
        self.emit(format!("or.b32 {packed}, {shifted}, {c_lo};"));
        self.emit(format!("cvt.u16.u32 {packed_u16}, {packed};"));
        self.emit(format!("mov.b16 {{{d}, {dummy}}}, {packed_u16};"));
        d
    }

    fn f32_to_e2m1_nibble_alu(&mut self, x: PtxReg) -> PtxReg {
        let absx = self.reg(PtxType::F32);
        let xbits = self.reg(PtxType::U32);
        let signbit = self.reg(PtxType::U32);
        let mag = self.reg(PtxType::U32);
        let p = self.reg(PtxType::Pred);
        self.emit(format!("abs.f32 {absx}, {x};"));
        self.emit(format!("mov.b32 {xbits}, {x};"));
        self.emit(format!("shr.u32 {signbit}, {xbits}, 31;"));
        self.emit(format!("shl.b32 {signbit}, {signbit}, 3;"));
        self.emit(format!("mov.u32 {mag}, 7;"));

        let checks: [(&str, &str, u32); 7] = [
            ("gt", "0f40a00000", 6), // <= 5.0
            ("ge", "0f40600000", 5), // < 3.5
            ("gt", "0f40200000", 4), // <= 2.5
            ("ge", "0f3fe00000", 3), // < 1.75
            ("gt", "0f3fa00000", 2), // <= 1.25
            ("ge", "0f3f400000", 1), // < 0.75
            ("gt", "0f3e800000", 0), // <= 0.25
        ];
        // Walk from largest threshold downward overwriting `mag` when `absx` stays below.
        for &(cmp, thresh, code) in &checks {
            let p_lt = self.reg(PtxType::Pred);
            if cmp == "gt" {
                self.emit(format!("setp.le.f32 {p_lt}, {absx}, {thresh};"));
            } else {
                self.emit(format!("setp.lt.f32 {p_lt}, {absx}, {thresh};"));
            }
            let _ = p;
            self.emit(format!("selp.u32 {mag}, {code}, {mag}, {p_lt};"));
        }
        let res = self.reg(PtxType::U32);
        self.emit(format!("or.b32 {res}, {signbit}, {mag};"));
        res
    }

    /// Quantizes two `f32` scalars `(even_lo, odd_hi)` into packed E4M3x2 `.b16`.
    pub fn f32_pair_to_e4m3_b16(&mut self, lo: PtxReg, hi: PtxReg) -> PtxReg {
        let d = self.reg(PtxType::B16);
        if self.target.supports_fp8_cvt() {
            self.emit(format!("cvt.rn.satfinite.e4m3x2.f32 {d}, {hi}, {lo};"));
            return d;
        }
        let b0 = self.f32_to_e4m3_byte_alu(lo);
        let b1 = self.f32_to_e4m3_byte_alu(hi);
        let b1sh = self.reg(PtxType::U32);
        let packed = self.reg(PtxType::U32);
        let u16_tmp = self.reg(PtxType::U16);
        self.emit(format!("shl.b32 {b1sh}, {b1}, 8;"));
        self.emit(format!("or.b32 {packed}, {b0}, {b1sh};"));
        self.emit(format!("cvt.u16.u32 {u16_tmp}, {packed};"));
        self.emit(format!("mov.b16 {d}, {u16_tmp};"));
        d
    }

    fn f32_to_e4m3_byte_alu(&mut self, x: PtxReg) -> PtxReg {
        let absx = self.reg(PtxType::F32);
        let xbits = self.reg(PtxType::U32);
        let sign = self.reg(PtxType::U32);
        let clamped = self.reg(PtxType::F32);
        let cbits = self.reg(PtxType::U32);
        let exp_u = self.reg(PtxType::U32);
        let exp_e4m3 = self.reg(PtxType::U32);
        let mant32 = self.reg(PtxType::U32);
        let p_tiny = self.reg(PtxType::Pred);
        let out = self.reg(PtxType::U32);

        self.emit(format!("abs.f32 {absx}, {x};"));
        self.emit(format!("mov.b32 {xbits}, {x};"));
        self.emit(format!("shr.u32 {sign}, {xbits}, 24;"));
        self.emit(format!("and.b32 {sign}, {sign}, 0x80;"));
        self.emit(format!("min.f32 {clamped}, {absx}, 0f43e00000;"));
        self.emit(format!("mov.b32 {cbits}, {clamped};"));
        self.emit(format!("shr.u32 {exp_u}, {cbits}, 23;"));

        let l_sub = self.label("e4m3_sub");
        let l_done = self.label("e4m3_done");
        self.emit(format!("setp.le.u32 {p_tiny}, {exp_u}, 120;"));
        self.bra_if(p_tiny, &l_sub);

        let rbit = self.reg(PtxType::U32);
        let sticky = self.reg(PtxType::U32);
        let lsb = self.reg(PtxType::U32);
        let rnd = self.reg(PtxType::U32);
        let p_rnd = self.reg(PtxType::Pred);
        let norm_code = self.reg(PtxType::U32);
        self.emit(format!("sub.u32 {exp_e4m3}, {exp_u}, 120;"));
        self.emit(format!("and.b32 {mant32}, {cbits}, 0x7fffff;"));
        self.emit(format!("shr.u32 {rbit}, {mant32}, 20;"));
        self.emit(format!("and.b32 {lsb}, {rbit}, 1;"));
        self.emit(format!("shr.u32 {rnd}, {mant32}, 19;"));
        self.emit(format!("and.b32 {rnd}, {rnd}, 1;"));
        self.emit(format!("and.b32 {sticky}, {mant32}, 0x7ffff;"));
        self.emit(format!("or.b32 {sticky}, {sticky}, {lsb};"));
        let p_st = self.reg(PtxType::Pred);
        let p_rb = self.reg(PtxType::Pred);
        self.emit(format!("setp.ne.u32 {p_st}, {sticky}, 0;"));
        self.emit(format!("setp.ne.u32 {p_rb}, {rnd}, 0;"));
        self.emit(format!("and.pred {p_rnd}, {p_st}, {p_rb};"));
        self.emit(format!("shl.b32 {norm_code}, {exp_e4m3}, 3;"));
        self.emit(format!("or.b32 {norm_code}, {norm_code}, {rbit};"));
        self.emit(format!("@{p_rnd} add.u32 {norm_code}, {norm_code}, 1;"));
        self.emit(format!("min.u32 {norm_code}, {norm_code}, 0x7e;"));
        self.emit(format!("or.b32 {out}, {sign}, {norm_code};"));
        self.bra(&l_done);

        self.emit_label(&l_sub);
        let f_scaled = self.reg(PtxType::F32);
        let sub_q = self.reg(PtxType::U32);
        self.emit(format!("mul.f32 {f_scaled}, {clamped}, 0f44000000;"));
        self.emit(format!("cvt.rni.u32.f32 {sub_q}, {f_scaled};"));
        self.emit(format!("min.u32 {sub_q}, {sub_q}, 8;"));
        self.emit(format!("or.b32 {out}, {sign}, {sub_q};"));

        self.emit_label(&l_done);
        out
    }

    pub fn exp_f32(&mut self, x: PtxReg) -> PtxReg {
        let scaled = self.reg(PtxType::F32);
        let res = self.reg(PtxType::F32);
        self.emit(format!("mul.f32 {scaled}, {x}, 0f3fb8aa3b;")); // log2(e)
        self.emit(format!("ex2.approx.ftz.f32 {res}, {scaled};"));
        res
    }

    pub fn sigmoid_f32(&mut self, x: PtxReg) -> PtxReg {
        let nx = self.reg(PtxType::F32);
        let one = self.reg(PtxType::F32);
        let denom = self.reg(PtxType::F32);
        let res = self.reg(PtxType::F32);
        self.emit(format!("neg.f32 {nx}, {x};"));
        let e = self.exp_f32(nx);
        self.emit(format!("mov.f32 {one}, 0f3f800000;"));
        self.emit(format!("add.f32 {denom}, {one}, {e};"));
        self.emit(format!("div.rn.f32 {res}, {one}, {denom};"));
        res
    }

    pub fn silu_f32(&mut self, x: PtxReg) -> PtxReg {
        let sig = self.sigmoid_f32(x);
        let res = self.reg(PtxType::F32);
        self.emit(format!("mul.f32 {res}, {x}, {sig};"));
        res
    }

    pub fn softplus_f32(&mut self, x: PtxReg) -> PtxReg {
        let p_big = self.reg(PtxType::Pred);
        let e = self.exp_f32(x);
        let op = self.reg(PtxType::F32);
        let l2 = self.reg(PtxType::F32);
        let ln = self.reg(PtxType::F32);
        let res = self.reg(PtxType::F32);
        self.emit(format!("setp.gt.f32 {p_big}, {x}, 0f41a00000;")); // > 20.0
        self.emit(format!("add.f32 {op}, 0f3f800000, {e};"));
        self.emit(format!("lg2.approx.ftz.f32 {l2}, {op};"));
        self.emit(format!("mul.f32 {ln}, {l2}, 0f3f317218;")); // ln(2)
        self.emit(format!("selp.f32 {res}, {x}, {ln}, {p_big};"));
        res
    }

    pub fn tanh_f32(&mut self, x: PtxReg) -> PtxReg {
        let x2 = self.reg(PtxType::F32);
        let clamped = self.reg(PtxType::F32);
        let res = self.reg(PtxType::F32);
        self.emit(format!("mul.f32 {x2}, {x}, 0f40000000;")); // 2.0 * x
        self.emit(format!("min.f32 {clamped}, {x2}, 0f41a00000;")); // min(..., 20.0)
        self.emit(format!("max.f32 {clamped}, {clamped}, 0fc1a00000;")); // max(..., -20.0)
        let sig = self.sigmoid_f32(clamped);
        self.emit(format!("fma.rn.f32 {res}, {sig}, 0f40000000, 0fbf800000;")); // 2*sig - 1
        res
    }

    pub fn gelu_tanh_f32(&mut self, x: PtxReg) -> PtxReg {
        let x2 = self.reg(PtxType::F32);
        let x3 = self.reg(PtxType::F32);
        let poly = self.reg(PtxType::F32);
        let inner = self.reg(PtxType::F32);
        let one_t = self.reg(PtxType::F32);
        let half_x = self.reg(PtxType::F32);
        let res = self.reg(PtxType::F32);
        let c_cubic = format!("0f{:08x}", 0.044715_f32.to_bits());
        let c_k = format!("0f{:08x}", 0.79788456_f32.to_bits());
        self.emit(format!("mul.f32 {x2}, {x}, {x};"));
        self.emit(format!("mul.f32 {x3}, {x2}, {x};"));
        self.emit(format!("fma.rn.f32 {poly}, {x3}, {c_cubic}, {x};"));
        self.emit(format!("mul.f32 {inner}, {poly}, {c_k};"));
        let th = self.tanh_f32(inner);
        self.emit(format!("add.f32 {one_t}, 0f3f800000, {th};"));
        self.emit(format!("mul.f32 {half_x}, {x}, 0f3f000000;"));
        self.emit(format!("mul.f32 {res}, {half_x}, {one_t};"));
        res
    }

    pub fn gelu_exact_f32(&mut self, x: PtxReg) -> PtxReg {
        let z = self.reg(PtxType::F32);
        let az = self.reg(PtxType::F32);
        let denom = self.reg(PtxType::F32);
        let t = self.reg(PtxType::F32);
        let p = self.reg(PtxType::F32);
        let z2 = self.reg(PtxType::F32);
        let nz2 = self.reg(PtxType::F32);
        let erf_abs = self.reg(PtxType::F32);
        let neg_erf = self.reg(PtxType::F32);
        let erf = self.reg(PtxType::F32);
        let p_neg = self.reg(PtxType::Pred);
        let one_erf = self.reg(PtxType::F32);
        let half_x = self.reg(PtxType::F32);
        let res = self.reg(PtxType::F32);
        let inv_s2 = format!("0f{:08x}", std::f32::consts::FRAC_1_SQRT_2.to_bits());
        let c_p = format!("0f{:08x}", 0.3275911_f32.to_bits());
        let a5 = format!("0f{:08x}", 1.0614054_f32.to_bits());
        let a4 = format!("0f{:08x}", (-1.453152_f32).to_bits());
        let a3 = format!("0f{:08x}", 1.4214137_f32.to_bits());
        let a2 = format!("0f{:08x}", (-0.28449674_f32).to_bits());
        let a1 = format!("0f{:08x}", 0.2548296_f32.to_bits());
        self.emit(format!("mul.f32 {z}, {x}, {inv_s2};"));
        self.emit(format!("abs.f32 {az}, {z};"));
        self.emit(format!("fma.rn.f32 {denom}, {az}, {c_p}, 0f3f800000;"));
        self.emit(format!("div.rn.f32 {t}, 0f3f800000, {denom};"));
        self.emit(format!("fma.rn.f32 {p}, {t}, {a5}, {a4};"));
        self.emit(format!("fma.rn.f32 {p}, {p}, {t}, {a3};"));
        self.emit(format!("fma.rn.f32 {p}, {p}, {t}, {a2};"));
        self.emit(format!("fma.rn.f32 {p}, {p}, {t}, {a1};"));
        self.emit(format!("mul.f32 {p}, {p}, {t};"));
        self.emit(format!("mul.f32 {z2}, {az}, {az};"));
        self.emit(format!("neg.f32 {nz2}, {z2};"));
        let ez = self.exp_f32(nz2);
        let prod = self.reg(PtxType::F32);
        self.emit(format!("mul.f32 {prod}, {p}, {ez};"));
        self.emit(format!("sub.f32 {erf_abs}, 0f3f800000, {prod};"));
        self.emit(format!("neg.f32 {neg_erf}, {erf_abs};"));
        self.emit(format!("setp.lt.f32 {p_neg}, {z}, 0f00000000;"));
        self.emit(format!("selp.f32 {erf}, {neg_erf}, {erf_abs}, {p_neg};"));
        self.emit(format!("add.f32 {one_erf}, 0f3f800000, {erf};"));
        self.emit(format!("mul.f32 {half_x}, {x}, 0f3f000000;"));
        self.emit(format!("mul.f32 {res}, {half_x}, {one_erf};"));
        res
    }

    pub fn sin_cos_f32(&mut self, angle: PtxReg) -> (PtxReg, PtxReg) {
        let s = self.reg(PtxType::F32);
        let c = self.reg(PtxType::F32);
        self.emit(format!("sin.approx.ftz.f32 {s}, {angle};"));
        self.emit(format!("cos.approx.ftz.f32 {c}, {angle};"));
        (s, c)
    }

    /// In-place length-16 orthonormal Walsh-Hadamard transform (scaled by 0.25 = 1/sqrt(16)).
    pub fn hadamard16_f32(&mut self, v: &mut [PtxReg; 16]) {
        for stride in [1usize, 2, 4, 8] {
            let mut i = 0usize;
            while i < 16 {
                for j in 0..stride {
                    let a = v[i + j];
                    let b = v[i + j + stride];
                    let sum = self.reg(PtxType::F32);
                    let diff = self.reg(PtxType::F32);
                    self.emit(format!("add.f32 {sum}, {a}, {b};"));
                    self.emit(format!("sub.f32 {diff}, {a}, {b};"));
                    v[i + j] = sum;
                    v[i + j + stride] = diff;
                }
                i += stride * 2;
            }
        }
        for slot in v.iter_mut() {
            let sc = self.reg(PtxType::F32);
            self.emit(format!("mul.f32 {sc}, {}, 0f3e800000;", *slot)); // * 0.25
            *slot = sc;
        }
    }

    pub fn warp_reduce_sum_f32(&mut self, mut acc: PtxReg) -> PtxReg {
        let tmp_a = self.reg(PtxType::B32);
        let tmp_b = self.reg(PtxType::B32);
        let other = self.reg(PtxType::F32);
        for off in [16u32, 8, 4, 2, 1] {
            self.emit(format!("mov.b32 {tmp_a}, {acc};"));
            self.emit(format!("shfl.sync.bfly.b32 {tmp_b}, {tmp_a}, {off}, 31, -1;"));
            self.emit(format!("mov.b32 {other}, {tmp_b};"));
            let next = self.reg(PtxType::F32);
            self.emit(format!("add.f32 {next}, {acc}, {other};"));
            acc = next;
        }
        acc
    }

    pub fn halfwarp_reduce_sum_f32(&mut self, mut acc: PtxReg) -> PtxReg {
        let tmp_a = self.reg(PtxType::B32);
        let tmp_b = self.reg(PtxType::B32);
        let other = self.reg(PtxType::F32);
        for off in [8u32, 4, 2, 1] {
            self.emit(format!("mov.b32 {tmp_a}, {acc};"));
            self.emit(format!("shfl.sync.bfly.b32 {tmp_b}, {tmp_a}, {off}, 31, -1;"));
            self.emit(format!("mov.b32 {other}, {tmp_b};"));
            let next = self.reg(PtxType::F32);
            self.emit(format!("add.f32 {next}, {acc}, {other};"));
            acc = next;
        }
        acc
    }

    pub fn quad_reduce_sum_f32(&mut self, mut acc: PtxReg) -> PtxReg {
        let tmp_a = self.reg(PtxType::B32);
        let tmp_b = self.reg(PtxType::B32);
        let other = self.reg(PtxType::F32);
        for off in [2u32, 1] {
            self.emit(format!("mov.b32 {tmp_a}, {acc};"));
            self.emit(format!("shfl.sync.bfly.b32 {tmp_b}, {tmp_a}, {off}, 31, -1;"));
            self.emit(format!("mov.b32 {other}, {tmp_b};"));
            let next = self.reg(PtxType::F32);
            self.emit(format!("add.f32 {next}, {acc}, {other};"));
            acc = next;
        }
        acc
    }

    pub fn oct_reduce_sum_f32(&mut self, mut acc: PtxReg) -> PtxReg {
        let tmp_a = self.reg(PtxType::B32);
        let tmp_b = self.reg(PtxType::B32);
        let other = self.reg(PtxType::F32);
        for off in [4u32, 2, 1] {
            self.emit(format!("mov.b32 {tmp_a}, {acc};"));
            self.emit(format!("shfl.sync.bfly.b32 {tmp_b}, {tmp_a}, {off}, 31, -1;"));
            self.emit(format!("mov.b32 {other}, {tmp_b};"));
            let next = self.reg(PtxType::F32);
            self.emit(format!("add.f32 {next}, {acc}, {other};"));
            acc = next;
        }
        acc
    }

    pub fn subwarp4_strided_reduce_sum_f32(&mut self, mut acc: PtxReg) -> PtxReg {
        let tmp_a = self.reg(PtxType::B32);
        let tmp_b = self.reg(PtxType::B32);
        let other = self.reg(PtxType::F32);
        for off in [16u32, 8] {
            self.emit(format!("mov.b32 {tmp_a}, {acc};"));
            self.emit(format!("shfl.sync.bfly.b32 {tmp_b}, {tmp_a}, {off}, 31, -1;"));
            self.emit(format!("mov.b32 {other}, {tmp_b};"));
            let next = self.reg(PtxType::F32);
            self.emit(format!("add.f32 {next}, {acc}, {other};"));
            acc = next;
        }
        acc
    }

    /// Tensor Core MMA: D = A * B + C (`m16n8k16`, row-major BF16 A, col-major BF16 B, F32 accumulators).
    /// A packs 4 `.b32` registers (`bf16x2` each), B packs 2 `.b32` registers, C/D are 4 `.f32` registers updated in place.
    pub fn mma_m16n8k16_bf16_f32(&mut self, a: [PtxReg; 4], b: [PtxReg; 2], c: [PtxReg; 4]) {
        self.emit(format!(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
            c[0], c[1], c[2], c[3],
            a[0], a[1], a[2], a[3],
            b[0], b[1],
            c[0], c[1], c[2], c[3],
        ));
    }

    pub fn mma_m16n8k16_f16_f32(
        &mut self,
        a: [PtxReg; 4],
        b: [PtxReg; 2],
        c: [PtxReg; 4],
        d: [PtxReg; 4],
    ) {
        self.emit(format!(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
            d[0], d[1], d[2], d[3],
            a[0], a[1], a[2], a[3],
            b[0], b[1],
            c[0], c[1], c[2], c[3],
        ));
    }

    pub fn warp_reduce_max_f32(&mut self, mut acc: PtxReg) -> PtxReg {
        let tmp_a = self.reg(PtxType::B32);
        let tmp_b = self.reg(PtxType::B32);
        let other = self.reg(PtxType::F32);
        for off in [16u32, 8, 4, 2, 1] {
            self.emit(format!("mov.b32 {tmp_a}, {acc};"));
            self.emit(format!("shfl.sync.bfly.b32 {tmp_b}, {tmp_a}, {off}, 31, -1;"));
            self.emit(format!("mov.b32 {other}, {tmp_b};"));
            let next = self.reg(PtxType::F32);
            self.emit(format!("max.f32 {next}, {acc}, {other};"));
            acc = next;
        }
        acc
    }

    pub fn warp_reduce_max_u64(&mut self, mut acc: PtxReg) -> PtxReg {
        let hi32_64 = self.reg(PtxType::U64);
        let lo = self.reg(PtxType::U32);
        let hi = self.reg(PtxType::U32);
        let lo_b = self.reg(PtxType::B32);
        let hi_b = self.reg(PtxType::B32);
        let other_lo_b = self.reg(PtxType::B32);
        let other_hi_b = self.reg(PtxType::B32);
        let other_lo = self.reg(PtxType::U32);
        let other_hi = self.reg(PtxType::U32);
        let lo64 = self.reg(PtxType::U64);
        let hi64 = self.reg(PtxType::U64);
        let hi64s = self.reg(PtxType::U64);
        let other = self.reg(PtxType::U64);
        for off in [16u32, 8, 4, 2, 1] {
            self.emit(format!("shr.u64 {hi32_64}, {acc}, 32;"));
            self.emit(format!("cvt.u32.u64 {lo}, {acc};"));
            self.emit(format!("cvt.u32.u64 {hi}, {hi32_64};"));
            self.emit(format!("mov.b32 {lo_b}, {lo};"));
            self.emit(format!("mov.b32 {hi_b}, {hi};"));
            self.emit(format!("shfl.sync.bfly.b32 {other_lo_b}, {lo_b}, {off}, 31, -1;"));
            self.emit(format!("shfl.sync.bfly.b32 {other_hi_b}, {hi_b}, {off}, 31, -1;"));
            self.emit(format!("mov.b32 {other_lo}, {other_lo_b};"));
            self.emit(format!("mov.b32 {other_hi}, {other_hi_b};"));
            self.emit(format!("cvt.u64.u32 {hi64}, {other_hi};"));
            self.emit(format!("shl.b64 {hi64s}, {hi64}, 32;"));
            self.emit(format!("cvt.u64.u32 {lo64}, {other_lo};"));
            self.emit(format!("or.b64 {other}, {hi64s}, {lo64};"));
            let next = self.reg(PtxType::U64);
            self.emit(format!("max.u64 {next}, {acc}, {other};"));
            acc = next;
        }
        acc
    }

    /// Monotone float32 + ascending tie-breaker id -> u64 key for lock-free `atom.global.max.u64`.
    pub fn pack_score_id_u64(&mut self, val_f32: PtxReg, id_u32: PtxReg) -> PtxReg {
        let vb = self.reg(PtxType::U32);
        let sgn = self.reg(PtxType::U32);
        let p_neg = self.reg(PtxType::Pred);
        let neg_b = self.reg(PtxType::U32);
        let pos_b = self.reg(PtxType::U32);
        let key_u32 = self.reg(PtxType::U32);
        let inv_id = self.reg(PtxType::U32);
        let key64 = self.reg(PtxType::U64);
        let id64 = self.reg(PtxType::U64);
        let hi64 = self.reg(PtxType::U64);
        let packed = self.reg(PtxType::U64);

        self.emit(format!("mov.b32 {vb}, {val_f32};"));
        self.emit(format!("and.b32 {sgn}, {vb}, 0x80000000;"));
        self.emit(format!("setp.ne.u32 {p_neg}, {sgn}, 0;"));
        self.emit(format!("not.b32 {neg_b}, {vb};"));
        self.emit(format!("or.b32 {pos_b}, {vb}, 0x80000000;"));
        self.emit(format!("selp.u32 {key_u32}, {neg_b}, {pos_b}, {p_neg};"));
        self.emit(format!("not.b32 {inv_id}, {id_u32};"));
        self.emit(format!("cvt.u64.u32 {key64}, {key_u32};"));
        self.emit(format!("shl.b64 {hi64}, {key64}, 32;"));
        self.emit(format!("cvt.u64.u32 {id64}, {inv_id};"));
        self.emit(format!("or.b64 {packed}, {hi64}, {id64};"));
        packed
    }

    /// Exact inverse of `pack_score_id_u64`, recovering `(val_f32, id_u32)`.
    pub fn unpack_score_id_u64(&mut self, packed: PtxReg) -> (PtxReg, PtxReg) {
        let hi64 = self.reg(PtxType::U64);
        let inv_id = self.reg(PtxType::U32);
        let id_u32 = self.reg(PtxType::U32);
        let key32 = self.reg(PtxType::U32);
        let msb = self.reg(PtxType::U32);
        let p_pos = self.reg(PtxType::Pred);
        let pos_bits = self.reg(PtxType::U32);
        let neg_bits = self.reg(PtxType::U32);
        let vb = self.reg(PtxType::U32);
        let val_f32 = self.reg(PtxType::F32);

        self.emit(format!("shr.u64 {hi64}, {packed}, 32;"));
        self.emit(format!("cvt.u32.u64 {inv_id}, {packed};"));
        self.emit(format!("cvt.u32.u64 {key32}, {hi64};"));
        self.emit(format!("not.b32 {id_u32}, {inv_id};"));
        self.emit(format!("and.b32 {msb}, {key32}, 0x80000000;"));
        self.emit(format!("setp.ne.u32 {p_pos}, {msb}, 0;"));
        self.emit(format!("and.b32 {pos_bits}, {key32}, 0x7fffffff;"));
        self.emit(format!("not.b32 {neg_bits}, {key32};"));
        self.emit(format!("selp.u32 {vb}, {pos_bits}, {neg_bits}, {p_pos};"));
        self.emit(format!("mov.b32 {val_f32}, {vb};"));
        (val_f32, id_u32)
    }

    pub fn finish(self) -> String {
        let mut s = String::with_capacity(self.body.len() + 512);
        let _ = writeln!(s, ".visible .entry {}(", self.name);
        for (i, p) in self.params.iter().enumerate() {
            let comma = if i + 1 < self.params.len() { "," } else { "" };
            let _ = writeln!(s, "    .param {} {}{}", p.ty.ptx_decl_name(), p.name, comma);
        }
        let _ = writeln!(s, ")");
        if let Some(nt) = self.maxntid {
            let _ = writeln!(s, ".maxntid {nt}, 1, 1");
        }
        let _ = writeln!(s, "{{");
        if let Some(bytes) = self.static_smem_bytes {
            let _ = writeln!(s, "    .shared .align 16 .b8 k_smem[{bytes}];");
        }
        for ty in PtxType::ALL {
            let cnt = self.reg_counts[ty.idx()];
            if cnt > 0 {
                let _ = writeln!(s, "    .reg {} {}<{cnt}>;", ty.ptx_decl_name(), ty.prefix());
            }
        }
        for p in &self.params {
            let _ = writeln!(s, "    ld.param{} {}, [{}];", p.ty.ptx_decl_name(), p.reg, p.name);
        }
        s.push_str(&self.body);
        let _ = writeln!(s, "}}");
        s
    }
}
