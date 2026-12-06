use crate::checkpoint::QuantError;
use athanor_ir::quant::{Exl3Codebook, WeightFormat};
use bytemuck::{Pod, Zeroable, pod_read_unaligned};
use core::mem::size_of;
use half::{bf16, f16};

pub const QK_K: usize = 256;
pub const QK_8_0: usize = 32;
pub const QK_NVFP4: usize = 64;

// SOURCE_REF: ggml-org/llama.cpp/ggml/src/ggml-common.h
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

// Doubled E2M1 levels so integer dot products apply the 0.5 factor once per sub-block scale.
pub const KVALUES_MXFP4: [i8; 16] = [
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
];

// Unsigned FP8 E4M3FN LUT over 0x00..=0x7F; 0x7F (NaN encoding) maps to 0.0f.
pub const UE4M3_LUT: [f32; 128] = {
    let mut table = [0.0f32; 128];
    let mut code = 0usize;
    while code < 128 {
        if code == 0x7F {
            table[code] = 0.0f32;
        } else {
            let exp = (code >> 3) & 0x0F;
            let mant = code & 0x07;
            if exp == 0 {
                table[code] = (mant as f32) / 512.0f32;
            } else {
                let f32_exp = (exp as u32) + 120;
                let f32_mant = (mant as u32) << 20;
                table[code] = f32::from_bits((f32_exp << 23) | f32_mant);
            }
        }
        code += 1;
    }
    table
};

pub fn decode_ue4m3(code: u8) -> Result<f32, QuantError> {
    if code >= 0x80 {
        return Err(QuantError::InvalidScale(code));
    }
    Ok(UE4M3_LUT[code as usize])
}

pub fn encode_ue4m3(val: f32) -> u8 {
    if val <= 0.0 || !val.is_finite() {
        return 0;
    }
    let mut best_code = 0u8;
    let mut best_err = f32::MAX;
    for (code, &cand) in UE4M3_LUT[..0x7F].iter().enumerate() {
        let err = (cand - val).abs();
        if err < best_err {
            best_err = err;
            best_code = code as u8;
        }
    }
    best_code
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ4_0 {
    pub d: u16,
    pub qs: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ5_0 {
    pub d: u16,
    pub qh: [u8; 4],
    pub qs: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ8_0 {
    pub d: u16,
    pub qs: [i8; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ4K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qs: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ5K {
    pub d: u16,
    pub dmin: u16,
    pub scales: [u8; 12],
    pub qh: [u8; 32],
    pub qs: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ4KR4 {
    pub d: [u16; 4],
    pub dmin: [u16; 4],
    pub scales: [u8; 48],
    pub qs: [u8; 512],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockQ6K {
    pub ql: [u8; 128],
    pub qh: [u8; 64],
    pub scales: [i8; 16],
    pub d: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockIq4Xs {
    pub d: u16,
    pub scales_h: u16,
    pub scales_l: [u8; 4],
    pub qs: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockIq4Ks {
    pub d: u16,
    pub scales_h: u16,
    pub scales_l: [u8; 4],
    pub qs: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockIq4KsR4 {
    pub d: [u16; 4],
    pub scales_h: [u16; 4],
    pub scales_l: [u8; 16],
    pub qs: [u8; 512],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct BlockNvfp4Gguf {
    pub d: [u8; 4],
    pub qs: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Nvfp4RowMajor {
    pub d: [u8; 4],
    pub qs: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

const _: () = const {
    assert!(size_of::<BlockQ4_0>() == 18);
    assert!(size_of::<BlockQ5_0>() == 22);
    assert!(size_of::<BlockQ8_0>() == 34);
    assert!(size_of::<BlockQ4K>() == 144);
    assert!(size_of::<BlockQ5K>() == 176);
    assert!(size_of::<BlockQ4KR4>() == 576);
    assert!(size_of::<BlockQ6K>() == 210);
    assert!(size_of::<BlockIq4Xs>() == 136);
    assert!(size_of::<BlockIq4Ks>() == 136);
    assert!(size_of::<BlockIq4KsR4>() == 544);
    assert!(size_of::<BlockNvfp4Gguf>() == 36);
    assert!(size_of::<Nvfp4RowMajor>() == 36);
    assert!(size_of::<BlockQ8K>() == 292);
};

pub trait QuantFormat {
    const BLOCK_ELEMS: usize;
    const BLOCK_BYTES: usize;
    const FORMAT: WeightFormat;

    fn dequantize_block(&self, out: &mut [f32]) -> Result<(), QuantError>;
}

impl QuantFormat for BlockQ4_0 {
    const BLOCK_ELEMS: usize = 32;
    const BLOCK_BYTES: usize = 18;
    const FORMAT: WeightFormat = WeightFormat::Q4_0;

    fn dequantize_block(&self, out: &mut [f32]) -> Result<(), QuantError> {
        if out.len() < Self::BLOCK_ELEMS {
            return Err(QuantError::InvalidShape("BlockQ4_0 output buffer < 32".into()));
        }
        let d = f16::from_bits(self.d).to_f32();
        for j in 0..16 {
            let q = self.qs[j];
            let v0 = ((q & 0x0F) as i32) - 8;
            let v1 = ((q >> 4) as i32) - 8;
            out[j] = d * (v0 as f32);
            out[j + 16] = d * (v1 as f32);
        }
        Ok(())
    }
}

impl QuantFormat for BlockQ5_0 {
    const BLOCK_ELEMS: usize = 32;
    const BLOCK_BYTES: usize = 22;
    const FORMAT: WeightFormat = WeightFormat::Q5_0;

    fn dequantize_block(&self, out: &mut [f32]) -> Result<(), QuantError> {
        if out.len() < Self::BLOCK_ELEMS {
            return Err(QuantError::InvalidShape("BlockQ5_0 output buffer < 32".into()));
        }
        let d = f16::from_bits(self.d).to_f32();
        let qh_u32 = u32::from_le_bytes(self.qh);
        for j in 0..16 {
            let q = self.qs[j];
            let xh0 = ((qh_u32 >> j) & 1) << 4;
            let xh1 = ((qh_u32 >> (j + 16)) & 1) << 4;
            let x0 = (((q & 0x0F) as u32 | xh0) as i32) - 16;
            let x1 = (((q >> 4) as u32 | xh1) as i32) - 16;
            out[j] = d * (x0 as f32);
            out[j + 16] = d * (x1 as f32);
        }
        Ok(())
    }
}

impl QuantFormat for BlockQ8_0 {
    const BLOCK_ELEMS: usize = 32;
    const BLOCK_BYTES: usize = 34;
    const FORMAT: WeightFormat = WeightFormat::Q8_0;

    fn dequantize_block(&self, out: &mut [f32]) -> Result<(), QuantError> {
        if out.len() < Self::BLOCK_ELEMS {
            return Err(QuantError::InvalidShape("BlockQ8_0 output buffer < 32".into()));
        }
        let d = f16::from_bits(self.d).to_f32();
        for (dst, &q) in out[..32].iter_mut().zip(&self.qs) {
            *dst = d * (q as f32);
        }
        Ok(())
    }
}

#[inline]
pub fn unpack_q4k_scales(scales: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let mut sc = [0u8; 8];
    let mut m = [0u8; 8];
    for j in 0..4 {
        sc[j] = scales[j] & 63;
        m[j] = scales[j + 4] & 63;
    }
    for j in 4..8 {
        sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        m[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
    (sc, m)
}

impl QuantFormat for BlockQ4K {
    const BLOCK_ELEMS: usize = 256;
    const BLOCK_BYTES: usize = 144;
    const FORMAT: WeightFormat = WeightFormat::Q4K;

    fn dequantize_block(&self, out: &mut [f32]) -> Result<(), QuantError> {
        if out.len() < Self::BLOCK_ELEMS {
            return Err(QuantError::InvalidShape("BlockQ4K output buffer < 256".into()));
        }
        let d = f16::from_bits(self.d).to_f32();
        let dmin = f16::from_bits(self.dmin).to_f32();
        let (sc, m) = unpack_q4k_scales(&self.scales);

        for il in 0..4 {
            let is = il * 2;
            let d1 = d * (sc[is] as f32);
            let m1 = dmin * (m[is] as f32);
            let d2 = d * (sc[is + 1] as f32);
            let m2 = dmin * (m[is + 1] as f32);
            let qs_chunk = &self.qs[il * 32..(il + 1) * 32];
            let out_chunk = &mut out[il * 64..(il + 1) * 64];
            for l in 0..32 {
                let q = qs_chunk[l];
                out_chunk[l] = d1 * ((q & 0x0F) as f32) - m1;
                out_chunk[l + 32] = d2 * ((q >> 4) as f32) - m2;
            }
        }
        Ok(())
    }
}

impl QuantFormat for BlockQ5K {
    const BLOCK_ELEMS: usize = 256;
    const BLOCK_BYTES: usize = 176;
    const FORMAT: WeightFormat = WeightFormat::Q5K;

    fn dequantize_block(&self, out: &mut [f32]) -> Result<(), QuantError> {
        if out.len() < Self::BLOCK_ELEMS {
            return Err(QuantError::InvalidShape("BlockQ5K output buffer < 256".into()));
        }
        let d = f16::from_bits(self.d).to_f32();
        let dmin = f16::from_bits(self.dmin).to_f32();
        let (sc, m) = unpack_q4k_scales(&self.scales);

        for il in 0..4 {
            let is = il * 2;
            let d1 = d * (sc[is] as f32);
            let m1 = dmin * (m[is] as f32);
            let d2 = d * (sc[is + 1] as f32);
            let m2 = dmin * (m[is + 1] as f32);
            let u1 = 1u8 << (2 * il);
            let u2 = 2u8 << (2 * il);
            let qs_chunk = &self.qs[il * 32..(il + 1) * 32];
            let out_chunk = &mut out[il * 64..(il + 1) * 64];
            for l in 0..32 {
                let q = qs_chunk[l];
                let h = self.qh[l];
                let q1 = (q & 0x0F) + u8::from((h & u1) != 0) * 16;
                let q2 = (q >> 4) + u8::from((h & u2) != 0) * 16;
                out_chunk[l] = d1 * (q1 as f32) - m1;
                out_chunk[l + 32] = d2 * (q2 as f32) - m2;
            }
        }
        Ok(())
    }
}

impl QuantFormat for BlockQ4KR4 {
    const BLOCK_ELEMS: usize = 1024;
    const BLOCK_BYTES: usize = 576;
    const FORMAT: WeightFormat = WeightFormat::Q4KR4;

    fn dequantize_block(&self, out: &mut [f32]) -> Result<(), QuantError> {
        if out.len() < Self::BLOCK_ELEMS {
            return Err(QuantError::InvalidShape("BlockQ4KR4 output buffer < 1024".into()));
        }
        for r in 0..4 {
            let d = f16::from_bits(self.d[r]).to_f32();
            let dmin = f16::from_bits(self.dmin[r]).to_f32();
            let row_scales: &[u8; 12] = self.scales[r * 12..(r + 1) * 12].try_into().unwrap();
            let (sc, m) = unpack_q4k_scales(row_scales);
            let row_out = &mut out[r * 256..(r + 1) * 256];
            for il in 0..4 {
                let is = il * 2;
                let d1 = d * (sc[is] as f32);
                let m1 = dmin * (m[is] as f32);
                let d2 = d * (sc[is + 1] as f32);
                let m2 = dmin * (m[is + 1] as f32);
                let out_chunk = &mut row_out[il * 64..(il + 1) * 64];
                for half in 0..2 {
                    let src_off = il * 128 + half * 64 + r * 16;
                    let dst_off = half * 16;
                    for k in 0..16 {
                        let q = self.qs[src_off + k];
                        out_chunk[dst_off + k] = d1 * ((q & 0x0F) as f32) - m1;
                        out_chunk[dst_off + k + 32] = d2 * ((q >> 4) as f32) - m2;
                    }
                }
            }
        }
        Ok(())
    }
}

impl QuantFormat for BlockQ6K {
    const BLOCK_ELEMS: usize = 256;
    const BLOCK_BYTES: usize = 210;
    const FORMAT: WeightFormat = WeightFormat::Q6K;

    fn dequantize_block(&self, out: &mut [f32]) -> Result<(), QuantError> {
        if out.len() < Self::BLOCK_ELEMS {
            return Err(QuantError::InvalidShape("BlockQ6K output buffer < 256".into()));
        }
        let d = f16::from_bits(self.d).to_f32();
        for n in 0..2 {
            let ql = &self.ql[n * 64..(n + 1) * 64];
            let qh = &self.qh[n * 32..(n + 1) * 32];
            let sc = &self.scales[n * 8..(n + 1) * 8];
            let y = &mut out[n * 128..(n + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0F) | ((qh[l] & 0x03) << 4)) as i8 - 32;
                let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 0x03) << 4)) as i8 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 0x03) << 4)) as i8 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 0x03) << 4)) as i8 - 32;
                y[l] = d * (sc[is] as f32) * (q1 as f32);
                y[l + 32] = d * (sc[is + 2] as f32) * (q2 as f32);
                y[l + 64] = d * (sc[is + 4] as f32) * (q3 as f32);
                y[l + 96] = d * (sc[is + 6] as f32) * (q4 as f32);
            }
        }
        Ok(())
    }
}

impl QuantFormat for BlockIq4Xs {
    const BLOCK_ELEMS: usize = 256;
    const BLOCK_BYTES: usize = 136;
    const FORMAT: WeightFormat = WeightFormat::Iq4Xs;

    fn dequantize_block(&self, out: &mut [f32]) -> Result<(), QuantError> {
        if out.len() < Self::BLOCK_ELEMS {
            return Err(QuantError::InvalidShape("BlockIq4Xs output buffer < 256".into()));
        }
        let d = f16::from_bits(self.d).to_f32();
        for ib in 0..8 {
            let ls = ((self.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32
                | ((((self.scales_h >> (2 * ib)) & 0x03) as i32) << 4);
            let dl = d * ((ls - 32) as f32);
            let qs_sb = &self.qs[ib * 16..(ib + 1) * 16];
            let out_sb = &mut out[ib * 32..(ib + 1) * 32];
            for j in 0..16 {
                let q = qs_sb[j];
                out_sb[j] = dl * (KVALUES_IQ4NL[(q & 0x0F) as usize] as f32);
                out_sb[j + 16] = dl * (KVALUES_IQ4NL[(q >> 4) as usize] as f32);
            }
        }
        Ok(())
    }
}

impl QuantFormat for BlockIq4Ks {
    const BLOCK_ELEMS: usize = 256;
    const BLOCK_BYTES: usize = 136;
    const FORMAT: WeightFormat = WeightFormat::Iq4Ks;

    fn dequantize_block(&self, out: &mut [f32]) -> Result<(), QuantError> {
        if out.len() < Self::BLOCK_ELEMS {
            return Err(QuantError::InvalidShape("BlockIq4Ks output buffer < 256".into()));
        }
        let d = f16::from_bits(self.d).to_f32();
        for il in 0..4 {
            let ib1 = il * 2;
            let ib2 = ib1 + 1;
            let ls1 = ((self.scales_l[ib1 / 2] >> (4 * (ib1 % 2))) & 0x0F) as i32
                | ((((self.scales_h >> (2 * ib1)) & 0x03) as i32) << 4);
            let ls2 = ((self.scales_l[ib2 / 2] >> (4 * (ib2 % 2))) & 0x0F) as i32
                | ((((self.scales_h >> (2 * ib2)) & 0x03) as i32) << 4);
            let dl1 = d * ((ls1 - 32) as f32);
            let dl2 = d * ((ls2 - 32) as f32);
            let qs_chunk = &self.qs[il * 32..(il + 1) * 32];
            let out_chunk = &mut out[il * 64..(il + 1) * 64];
            for l in 0..32 {
                let q = qs_chunk[l];
                out_chunk[l] = dl1 * (KVALUES_IQ4NL[(q & 0x0F) as usize] as f32);
                out_chunk[l + 32] = dl2 * (KVALUES_IQ4NL[(q >> 4) as usize] as f32);
            }
        }
        Ok(())
    }
}

impl QuantFormat for BlockIq4KsR4 {
    const BLOCK_ELEMS: usize = 1024;
    const BLOCK_BYTES: usize = 544;
    const FORMAT: WeightFormat = WeightFormat::Iq4KsR4;

    fn dequantize_block(&self, out: &mut [f32]) -> Result<(), QuantError> {
        if out.len() < Self::BLOCK_ELEMS {
            return Err(QuantError::InvalidShape("BlockIq4KsR4 output buffer < 1024".into()));
        }
        for r in 0..4 {
            let d = f16::from_bits(self.d[r]).to_f32();
            let sh = self.scales_h[r];
            let sl = &self.scales_l[r * 4..(r + 1) * 4];
            let row_out = &mut out[r * 256..(r + 1) * 256];
            for il in 0..4 {
                let ib1 = il * 2;
                let ib2 = ib1 + 1;
                let ls1 = ((sl[ib1 / 2] >> (4 * (ib1 % 2))) & 0x0F) as i32
                    | ((((sh >> (2 * ib1)) & 0x03) as i32) << 4);
                let ls2 = ((sl[ib2 / 2] >> (4 * (ib2 % 2))) & 0x0F) as i32
                    | ((((sh >> (2 * ib2)) & 0x03) as i32) << 4);
                let dl1 = d * ((ls1 - 32) as f32);
                let dl2 = d * ((ls2 - 32) as f32);
                let out_chunk = &mut row_out[il * 64..(il + 1) * 64];
                for half in 0..2 {
                    let src_off = il * 128 + half * 64 + r * 16;
                    let dst_off = half * 16;
                    for k in 0..16 {
                        let q = self.qs[src_off + k];
                        out_chunk[dst_off + k] = dl1 * (KVALUES_IQ4NL[(q & 0x0F) as usize] as f32);
                        out_chunk[dst_off + k + 32] =
                            dl2 * (KVALUES_IQ4NL[(q >> 4) as usize] as f32);
                    }
                }
            }
        }
        Ok(())
    }
}

impl QuantFormat for BlockNvfp4Gguf {
    const BLOCK_ELEMS: usize = 64;
    const BLOCK_BYTES: usize = 36;
    const FORMAT: WeightFormat = WeightFormat::Nvfp4Gguf;

    fn dequantize_block(&self, out: &mut [f32]) -> Result<(), QuantError> {
        if out.len() < Self::BLOCK_ELEMS {
            return Err(QuantError::InvalidShape("BlockNvfp4Gguf output buffer < 64".into()));
        }
        for sb in 0..4 {
            let d = decode_ue4m3(self.d[sb])? * 0.5;
            let qs_sb = &self.qs[sb * 8..(sb + 1) * 8];
            let out_sb = &mut out[sb * 16..(sb + 1) * 16];
            for j in 0..8 {
                let q = qs_sb[j];
                out_sb[j] = d * (KVALUES_MXFP4[(q & 0x0F) as usize] as f32);
                out_sb[j + 8] = d * (KVALUES_MXFP4[(q >> 4) as usize] as f32);
            }
        }
        Ok(())
    }
}

impl QuantFormat for Nvfp4RowMajor {
    const BLOCK_ELEMS: usize = 64;
    const BLOCK_BYTES: usize = 36;
    const FORMAT: WeightFormat = WeightFormat::Nvfp4RowMajor;

    fn dequantize_block(&self, out: &mut [f32]) -> Result<(), QuantError> {
        if out.len() < Self::BLOCK_ELEMS {
            return Err(QuantError::InvalidShape("Nvfp4RowMajor output buffer < 64".into()));
        }
        for sb in 0..4 {
            let d = decode_ue4m3(self.d[sb])? * 0.5;
            let qs_sb = &self.qs[sb * 8..(sb + 1) * 8];
            let out_sb = &mut out[sb * 16..(sb + 1) * 16];
            for i in 0..8 {
                let q = qs_sb[i];
                out_sb[2 * i] = d * (KVALUES_MXFP4[(q & 0x0F) as usize] as f32);
                out_sb[2 * i + 1] = d * (KVALUES_MXFP4[(q >> 4) as usize] as f32);
            }
        }
        Ok(())
    }
}

pub fn repack_q4k_to_r4(
    src: &[BlockQ4K],
    n_rows: usize,
    n_cols: usize,
) -> Result<Vec<BlockQ4KR4>, QuantError> {
    if !n_rows.is_multiple_of(4) || !n_cols.is_multiple_of(QK_K) {
        return Err(QuantError::InvalidShape(format!(
            "repack_q4k_to_r4 requires rows%4==0 and cols%256==0, got ({n_rows}, {n_cols})"
        )));
    }
    let blocks_per_row = n_cols / QK_K;
    if src.len() != n_rows * blocks_per_row {
        return Err(QuantError::InvalidShape(format!(
            "expected {} BlockQ4K blocks, got {}",
            n_rows * blocks_per_row,
            src.len()
        )));
    }

    let n_groups = n_rows / 4;
    let mut out = Vec::with_capacity(n_groups * blocks_per_row);
    for g in 0..n_groups {
        for c in 0..blocks_per_row {
            let rows = [
                &src[(g * 4) * blocks_per_row + c],
                &src[(g * 4 + 1) * blocks_per_row + c],
                &src[(g * 4 + 2) * blocks_per_row + c],
                &src[(g * 4 + 3) * blocks_per_row + c],
            ];
            let mut blk = BlockQ4KR4::zeroed();
            for r in 0..4 {
                blk.d[r] = rows[r].d;
                blk.dmin[r] = rows[r].dmin;
                blk.scales[r * 12..(r + 1) * 12].copy_from_slice(&rows[r].scales);
                for il in 0..4 {
                    for half in 0..2 {
                        let dst_off = il * 128 + half * 64 + r * 16;
                        let src_off = il * 32 + half * 16;
                        blk.qs[dst_off..dst_off + 16]
                            .copy_from_slice(&rows[r].qs[src_off..src_off + 16]);
                    }
                }
            }
            out.push(blk);
        }
    }
    Ok(out)
}

pub fn repack_iq4ks_to_r4(
    src: &[BlockIq4Ks],
    n_rows: usize,
    n_cols: usize,
) -> Result<Vec<BlockIq4KsR4>, QuantError> {
    if !n_rows.is_multiple_of(4) || !n_cols.is_multiple_of(QK_K) {
        return Err(QuantError::InvalidShape(format!(
            "repack_iq4ks_to_r4 requires rows%4==0 and cols%256==0, got ({n_rows}, {n_cols})"
        )));
    }
    let blocks_per_row = n_cols / QK_K;
    if src.len() != n_rows * blocks_per_row {
        return Err(QuantError::InvalidShape(format!(
            "expected {} BlockIq4Ks blocks, got {}",
            n_rows * blocks_per_row,
            src.len()
        )));
    }

    let n_groups = n_rows / 4;
    let mut out = Vec::with_capacity(n_groups * blocks_per_row);
    for g in 0..n_groups {
        for c in 0..blocks_per_row {
            let rows = [
                &src[(g * 4) * blocks_per_row + c],
                &src[(g * 4 + 1) * blocks_per_row + c],
                &src[(g * 4 + 2) * blocks_per_row + c],
                &src[(g * 4 + 3) * blocks_per_row + c],
            ];
            let mut blk = BlockIq4KsR4::zeroed();
            for r in 0..4 {
                blk.d[r] = rows[r].d;
                blk.scales_h[r] = rows[r].scales_h;
                blk.scales_l[r * 4..(r + 1) * 4].copy_from_slice(&rows[r].scales_l);
                for il in 0..4 {
                    for half in 0..2 {
                        let dst_off = il * 128 + half * 64 + r * 16;
                        let src_off = il * 32 + half * 16;
                        blk.qs[dst_off..dst_off + 16]
                            .copy_from_slice(&rows[r].qs[src_off..src_off + 16]);
                    }
                }
            }
            out.push(blk);
        }
    }
    Ok(out)
}

pub fn repack_nvfp4_gguf_to_row_major(
    src: &[BlockNvfp4Gguf],
) -> Result<Vec<Nvfp4RowMajor>, QuantError> {
    let mut out = Vec::with_capacity(src.len());
    for blk in src {
        for &scale in &blk.d {
            decode_ue4m3(scale)?;
        }
        let mut dst = Nvfp4RowMajor { d: blk.d, qs: [0u8; 32] };
        for sb in 0..4 {
            let s = &blk.qs[sb * 8..(sb + 1) * 8];
            let d = &mut dst.qs[sb * 8..(sb + 1) * 8];
            for i in 0..4 {
                d[i] = (s[2 * i] & 0x0F) | ((s[2 * i + 1] & 0x0F) << 4);
                d[i + 4] = (s[2 * i] >> 4) | (s[2 * i + 1] & 0xF0);
            }
        }
        out.push(dst);
    }
    Ok(out)
}

pub fn dequantize_tensor_to_f32(
    format: WeightFormat,
    bytes: &[u8],
    shape: &[u64],
) -> Result<Vec<f32>, QuantError> {
    if shape.is_empty() {
        return Err(QuantError::InvalidShape("empty shape".into()));
    }
    let mut total_elems = 1usize;
    for &d in shape {
        let dim = usize::try_from(d)
            .map_err(|_| QuantError::InvalidShape("dimension overflows usize".into()))?;
        total_elems = total_elems
            .checked_mul(dim)
            .ok_or_else(|| QuantError::InvalidShape("element count overflow".into()))?;
    }

    match format {
        WeightFormat::F32 => {
            if bytes.len() != total_elems * 4 {
                return Err(QuantError::InvalidShape("F32 byte len mismatch".into()));
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        }
        WeightFormat::F16 => {
            if bytes.len() != total_elems * 2 {
                return Err(QuantError::InvalidShape("F16 byte len mismatch".into()));
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes(c.try_into().unwrap()).to_f32())
                .collect())
        }
        WeightFormat::Bf16 => {
            if bytes.len() != total_elems * 2 {
                return Err(QuantError::InvalidShape("BF16 byte len mismatch".into()));
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes(c.try_into().unwrap()).to_f32())
                .collect())
        }
        WeightFormat::Q4_0 => dequant_blocks::<BlockQ4_0>(bytes, total_elems),
        WeightFormat::Q5_0 => dequant_blocks::<BlockQ5_0>(bytes, total_elems),
        WeightFormat::Q8_0 => dequant_blocks::<BlockQ8_0>(bytes, total_elems),
        WeightFormat::Q4K => dequant_blocks::<BlockQ4K>(bytes, total_elems),
        WeightFormat::Q5K => dequant_blocks::<BlockQ5K>(bytes, total_elems),
        WeightFormat::Q6K => dequant_blocks::<BlockQ6K>(bytes, total_elems),
        WeightFormat::Iq4Xs => dequant_blocks::<BlockIq4Xs>(bytes, total_elems),
        WeightFormat::Iq4Ks => dequant_blocks::<BlockIq4Ks>(bytes, total_elems),
        WeightFormat::Nvfp4Gguf => dequant_blocks::<BlockNvfp4Gguf>(bytes, total_elems),
        WeightFormat::Nvfp4RowMajor => dequant_blocks::<Nvfp4RowMajor>(bytes, total_elems),
        WeightFormat::Q4KR4 => dequant_r4_blocks::<BlockQ4KR4>(bytes, shape, total_elems),
        WeightFormat::Iq4KsR4 => dequant_r4_blocks::<BlockIq4KsR4>(bytes, shape, total_elems),
        other => Err(QuantError::UnsupportedFormat(format!(
            "dequantize_tensor_to_f32 does not handle {other:?}"
        ))),
    }
}

fn dequant_blocks<B: QuantFormat + Pod>(
    bytes: &[u8],
    total_elems: usize,
) -> Result<Vec<f32>, QuantError> {
    if !total_elems.is_multiple_of(B::BLOCK_ELEMS) {
        return Err(QuantError::InvalidShape(format!(
            "element count {total_elems} not divisible by {}",
            B::BLOCK_ELEMS
        )));
    }
    let n_blocks = total_elems / B::BLOCK_ELEMS;
    if bytes.len() != n_blocks * B::BLOCK_BYTES {
        return Err(QuantError::InvalidShape(format!(
            "expected {} bytes, got {}",
            n_blocks * B::BLOCK_BYTES,
            bytes.len()
        )));
    }
    let mut out = vec![0.0f32; total_elems];
    for (idx, chunk) in bytes.chunks_exact(B::BLOCK_BYTES).enumerate() {
        let blk: B = pod_read_unaligned(chunk);
        blk.dequantize_block(&mut out[idx * B::BLOCK_ELEMS..(idx + 1) * B::BLOCK_ELEMS])?;
    }
    Ok(out)
}

fn dequant_r4_blocks<B: QuantFormat + Pod>(
    bytes: &[u8],
    shape: &[u64],
    total_elems: usize,
) -> Result<Vec<f32>, QuantError> {
    if shape.len() < 2 {
        return Err(QuantError::InvalidShape("R4 layout requires >= 2D matrix".into()));
    }
    let n_cols = usize::try_from(shape[shape.len() - 1])
        .map_err(|_| QuantError::InvalidShape("cols overflow".into()))?;
    if n_cols == 0 || !n_cols.is_multiple_of(QK_K) {
        return Err(QuantError::InvalidShape("R4 cols must be divisible by 256".into()));
    }
    let n_rows = total_elems / n_cols;
    if !n_rows.is_multiple_of(4) {
        return Err(QuantError::InvalidShape("R4 rows must be divisible by 4".into()));
    }
    let blocks_per_row = n_cols / QK_K;
    let n_groups = n_rows / 4;
    let expected_blocks = n_groups * blocks_per_row;
    if bytes.len() != expected_blocks * B::BLOCK_BYTES {
        return Err(QuantError::InvalidShape("R4 tensor byte length mismatch".into()));
    }

    let mut out = vec![0.0f32; total_elems];
    let mut scratch = [0.0f32; 1024];
    for g in 0..n_groups {
        for c in 0..blocks_per_row {
            let blk_idx = g * blocks_per_row + c;
            let chunk = &bytes[blk_idx * B::BLOCK_BYTES..(blk_idx + 1) * B::BLOCK_BYTES];
            let blk: B = pod_read_unaligned(chunk);
            blk.dequantize_block(&mut scratch)?;
            for r in 0..4 {
                let row = g * 4 + r;
                let dst = &mut out[row * n_cols + c * QK_K..row * n_cols + (c + 1) * QK_K];
                dst.copy_from_slice(&scratch[r * QK_K..(r + 1) * QK_K]);
            }
        }
    }
    Ok(out)
}

/// 128-element orthogonal normalized Fast Walsh-Hadamard transform in-place.
pub fn had_128_inplace(x: &mut [f32; 128]) {
    let mut step = 1usize;
    while step < 128 {
        let mut i = 0usize;
        while i < 128 {
            for j in 0..step {
                let a = x[i + j];
                let b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
            i += step * 2;
        }
        step *= 2;
    }
    let inv_sqrt = (128.0_f32).sqrt().recip();
    for v in x.iter_mut() {
        *v *= inv_sqrt;
    }
}

/// Zero-LUT arithmetic `mul1` codebook matching ExLlamaV3 shift-register decoding.
#[inline]
pub fn exl3_mul1_codebook(x: u32) -> f32 {
    let h = x.wrapping_mul(0x83DC_D12D);
    let byte_sum =
        (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF);
    let scale = f16::from_bits(0x1eee).to_f32();
    let bias = f16::from_bits(0xc931).to_f32();
    ((byte_sum + 1024) as f32) * scale + bias
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Exl3Trellis {
    pub k_x2: u8,
    pub codebook: Exl3Codebook,
}

impl Exl3Trellis {
    pub fn new(k_x2: u8, codebook: Exl3Codebook) -> Result<Self, QuantError> {
        if !(2..=16).contains(&k_x2) {
            return Err(QuantError::InvalidDType(format!(
                "Exl3Trellis k_x2={k_x2} outside 2..=16"
            )));
        }
        Ok(Self { k_x2, codebook })
    }

    pub const fn tile_byte_len(self) -> usize {
        16 * self.k_x2 as usize
    }

    #[inline]
    pub fn codebook_value(self, state: u16) -> f32 {
        match self.codebook {
            Exl3Codebook::Mul1 => exl3_mul1_codebook(state as u32),
            Exl3Codebook::Mcg => {
                let h = (state as u32).wrapping_mul(0xCBAC_1FED).wrapping_add(1);
                let byte_sum =
                    (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF);
                ((byte_sum + 1024) as f32) * f16::from_bits(0x1eee).to_f32()
                    + f16::from_bits(0xc931).to_f32()
            }
            Exl3Codebook::ThreeInst => {
                let mut h = (state as u32).wrapping_mul(0x9E37_79B9);
                h ^= h >> 16;
                let byte_sum =
                    (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF);
                ((byte_sum + 1024) as f32) * f16::from_bits(0x1eee).to_f32()
                    + f16::from_bits(0xc931).to_f32()
            }
        }
    }

    pub fn decode_tile_16x16(
        self,
        packed: &[u8],
        init_state: u16,
        scale: f32,
        out: &mut [f32; 256],
    ) -> Result<(), QuantError> {
        let need = self.tile_byte_len();
        if packed.len() != need {
            return Err(QuantError::InvalidShape(format!(
                "Exl3Trellis tile expects {need} bytes, got {}",
                packed.len()
            )));
        }
        let k_lo = self.k_x2 / 2;
        let k_hi = self.k_x2.div_ceil(2);
        let mut state = init_state;
        let mut bit_pos = 0usize;

        for (idx, slot) in out.iter_mut().enumerate() {
            let bits = if idx % 2 == 0 { k_lo } else { k_hi } as usize;
            let mut sym = 0u16;
            for b in 0..bits {
                let byte_idx = (bit_pos + b) >> 3;
                let bit_in_byte = (bit_pos + b) & 7;
                let bit = ((packed[byte_idx] >> bit_in_byte) & 1) as u16;
                sym |= bit << b;
            }
            bit_pos += bits;
            state = (state << bits) | sym;
            *slot = self.codebook_value(state) * scale;
        }
        Ok(())
    }

    pub fn encode_tile_16x16(
        self,
        weights: &[f32; 256],
        init_state: u16,
        scale: f32,
    ) -> Result<Vec<u8>, QuantError> {
        let out_bytes = self.tile_byte_len();
        let mut packed = vec![0u8; out_bytes];
        let k_lo = self.k_x2 / 2;
        let k_hi = self.k_x2.div_ceil(2);
        let inv_scale = if scale.abs() > 1e-12 { 1.0 / scale } else { 0.0 };
        let mut state = init_state;
        let mut bit_pos = 0usize;

        for (idx, &w) in weights.iter().enumerate() {
            let bits = if idx % 2 == 0 { k_lo } else { k_hi } as usize;
            let target = w * inv_scale;
            let n_syms = 1u16 << bits;
            let mut best_sym = 0u16;
            let mut best_err = f32::MAX;
            for sym in 0..n_syms {
                let next_state = (state << bits) | sym;
                let err = (self.codebook_value(next_state) - target).abs();
                if err < best_err {
                    best_err = err;
                    best_sym = sym;
                }
            }
            for b in 0..bits {
                if (best_sym >> b) & 1 != 0 {
                    let byte_idx = (bit_pos + b) >> 3;
                    let bit_in_byte = (bit_pos + b) & 7;
                    packed[byte_idx] |= 1u8 << bit_in_byte;
                }
            }
            bit_pos += bits;
            state = (state << bits) | best_sym;
        }
        Ok(packed)
    }

    pub fn decode_128_hadamard(
        self,
        packed_half_tile: &[u8],
        init_state: u16,
        scale: f32,
        out: &mut [f32; 128],
    ) -> Result<(), QuantError> {
        let full_need = self.tile_byte_len();
        if packed_half_tile.len() != full_need {
            return Err(QuantError::InvalidShape(format!(
                "Exl3Trellis tile expects {full_need} bytes, got {}",
                packed_half_tile.len()
            )));
        }
        let mut tile = [0.0f32; 256];
        self.decode_tile_16x16(packed_half_tile, init_state, scale, &mut tile)?;
        out.copy_from_slice(&tile[..128]);
        had_128_inplace(out);
        Ok(())
    }
}

pub fn quantize_row_q8_0(src: &[f32]) -> Result<Vec<BlockQ8_0>, QuantError> {
    if !src.len().is_multiple_of(QK_8_0) {
        return Err(QuantError::InvalidShape("Q8_0 len must be divisible by 32".into()));
    }
    let mut blocks = Vec::with_capacity(src.len() / QK_8_0);
    for chunk in src.chunks_exact(QK_8_0) {
        let amax = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0i8; 32];
        for (dst, &x) in qs.iter_mut().zip(chunk) {
            *dst = (x * id).round().clamp(-127.0, 127.0) as i8;
        }
        blocks.push(BlockQ8_0 {
            d: f16::from_f32(d).to_bits(),
            qs,
        });
    }
    Ok(blocks)
}

pub fn quantize_row_q8k_into(src: &[f32], dst: &mut Vec<BlockQ8K>) -> Result<(), QuantError> {
    if !src.len().is_multiple_of(QK_K) {
        return Err(QuantError::InvalidShape("Q8_K len must be divisible by 256".into()));
    }
    let needed = src.len() / QK_K;
    dst.resize(needed, BlockQ8K::zeroed());
    for (block, chunk) in dst.iter_mut().zip(src.chunks_exact(QK_K)) {
        let mut amax = 0.0f32;
        for &v in chunk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        block.d = d;
        block.bsums.fill(0);
        for (i, &x) in chunk.iter().enumerate() {
            let q = (x * id).round().clamp(-127.0, 127.0) as i8;
            block.qs[i] = q;
            block.bsums[i / 16] += q as i16;
        }
    }
    Ok(())
}

pub fn quantize_row_q4k(src: &[f32]) -> Result<Vec<BlockQ4K>, QuantError> {
    if !src.len().is_multiple_of(QK_K) {
        return Err(QuantError::InvalidShape("Q4_K len must be divisible by 256".into()));
    }
    let mut blocks = Vec::with_capacity(src.len() / QK_K);
    for chunk in src.chunks_exact(QK_K) {
        let mut mins = [0.0f32; 8];
        let mut scales_f = [0.0f32; 8];
        for sb in 0..8 {
            let sub = &chunk[sb * 32..(sb + 1) * 32];
            let mut min_v = 0.0f32;
            let mut max_v = sub[0];
            for &v in sub {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            let pos_min = -min_v;
            mins[sb] = pos_min;
            scales_f[sb] = ((max_v + pos_min) / 15.0).max(0.0);
        }
        let max_sc = scales_f.iter().fold(0.0f32, |m, &v| m.max(v));
        let max_m = mins.iter().fold(0.0f32, |m, &v| m.max(v));
        let d = max_sc / 63.0;
        let dmin = max_m / 63.0;
        let d_f16 = f16::from_f32(d);
        let dmin_f16 = f16::from_f32(dmin);
        let d_eff = d_f16.to_f32();
        let dmin_eff = dmin_f16.to_f32();

        let mut sc_u8 = [0u8; 8];
        let mut m_u8 = [0u8; 8];
        for sb in 0..8 {
            sc_u8[sb] = if d_eff > 0.0 {
                (scales_f[sb] / d_eff).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            m_u8[sb] = if dmin_eff > 0.0 {
                (mins[sb] / dmin_eff).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
        }

        let mut scales = [0u8; 12];
        for j in 0..4 {
            scales[j] = (sc_u8[j] & 63) | ((sc_u8[j + 4] >> 4) << 6);
            scales[j + 4] = (m_u8[j] & 63) | ((m_u8[j + 4] >> 4) << 6);
        }
        for j in 4..8 {
            scales[j + 4] = (sc_u8[j] & 0x0F) | ((m_u8[j] & 0x0F) << 4);
        }

        let mut qs = [0u8; 128];
        for il in 0..4 {
            let is = il * 2;
            let d1 = d_eff * (sc_u8[is] as f32);
            let m1 = dmin_eff * (m_u8[is] as f32);
            let d2 = d_eff * (sc_u8[is + 1] as f32);
            let m2 = dmin_eff * (m_u8[is + 1] as f32);
            let inv1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
            let inv2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };
            for l in 0..32 {
                let x1 = chunk[il * 64 + l];
                let x2 = chunk[il * 64 + 32 + l];
                let q1 = ((x1 + m1) * inv1).round().clamp(0.0, 15.0) as u8;
                let q2 = ((x2 + m2) * inv2).round().clamp(0.0, 15.0) as u8;
                qs[il * 32 + l] = q1 | (q2 << 4);
            }
        }
        blocks.push(BlockQ4K {
            d: d_f16.to_bits(),
            dmin: dmin_f16.to_bits(),
            scales,
            qs,
        });
    }
    Ok(blocks)
}

pub fn quantize_row_iq4ks(src: &[f32]) -> Result<Vec<BlockIq4Ks>, QuantError> {
    if !src.len().is_multiple_of(QK_K) {
        return Err(QuantError::InvalidShape("IQ4_KS len must be divisible by 256".into()));
    }
    let mut blocks = Vec::with_capacity(src.len() / QK_K);
    for chunk in src.chunks_exact(QK_K) {
        let mut sub_scales = [0.0f32; 8];
        for sb in 0..8 {
            let sub = &chunk[sb * 32..(sb + 1) * 32];
            let amax = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            sub_scales[sb] = amax / 127.0;
        }
        let max_s = sub_scales.iter().fold(0.0f32, |m, &v| m.max(v));
        let d_f16 = f16::from_f32(max_s / 31.0);
        let d_eff = d_f16.to_f32();
        let mut scales_h = 0u16;
        let mut scales_l = [0u8; 4];
        let mut dl = [0.0f32; 8];
        for sb in 0..8 {
            let delta = if d_eff > 0.0 {
                (sub_scales[sb] / d_eff).round().clamp(1.0, 31.0) as i32
            } else {
                0
            };
            let ls = (delta + 32).clamp(0, 63) as u16;
            scales_l[sb / 2] |= ((ls & 0x0F) as u8) << (4 * (sb % 2));
            scales_h |= ((ls >> 4) & 0x03) << (2 * sb);
            dl[sb] = d_eff * ((ls as i32 - 32) as f32);
        }

        let mut qs = [0u8; 128];
        for il in 0..4 {
            let dl1 = dl[il * 2];
            let dl2 = dl[il * 2 + 1];
            for l in 0..32 {
                let x1 = chunk[il * 64 + l];
                let x2 = chunk[il * 64 + 32 + l];
                let q1 = nearest_iq4nl(x1, dl1);
                let q2 = nearest_iq4nl(x2, dl2);
                qs[il * 32 + l] = q1 | (q2 << 4);
            }
        }
        blocks.push(BlockIq4Ks {
            d: d_f16.to_bits(),
            scales_h,
            scales_l,
            qs,
        });
    }
    Ok(blocks)
}

pub fn quantize_row_nvfp4_gguf(src: &[f32]) -> Result<Vec<BlockNvfp4Gguf>, QuantError> {
    if !src.len().is_multiple_of(QK_NVFP4) {
        return Err(QuantError::InvalidShape("NVFP4 len must be divisible by 64".into()));
    }
    let mut blocks = Vec::with_capacity(src.len() / QK_NVFP4);
    for chunk in src.chunks_exact(QK_NVFP4) {
        let mut d = [0u8; 4];
        let mut qs = [0u8; 32];
        for sb in 0..4 {
            let sub = &chunk[sb * 16..(sb + 1) * 16];
            let amax = sub.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let code = encode_ue4m3(amax / 6.0);
            d[sb] = code;
            let scale = UE4M3_LUT[code as usize] * 0.5;
            for j in 0..8 {
                let q0 = nearest_mxfp4(sub[j], scale);
                let q1 = nearest_mxfp4(sub[j + 8], scale);
                qs[sb * 8 + j] = q0 | (q1 << 4);
            }
        }
        blocks.push(BlockNvfp4Gguf { d, qs });
    }
    Ok(blocks)
}

fn nearest_iq4nl(val: f32, dl: f32) -> u8 {
    if dl == 0.0 {
        return 7;
    }
    let mut best = 0u8;
    let mut best_err = f32::MAX;
    for (idx, &k) in KVALUES_IQ4NL.iter().enumerate() {
        let err = (dl * (k as f32) - val).abs();
        if err < best_err {
            best_err = err;
            best = idx as u8;
        }
    }
    best
}

fn nearest_mxfp4(val: f32, half_scale: f32) -> u8 {
    if half_scale == 0.0 {
        return 0;
    }
    let mut best = 0u8;
    let mut best_err = f32::MAX;
    for (idx, &k) in KVALUES_MXFP4.iter().enumerate() {
        let err = (half_scale * (k as f32) - val).abs();
        if err < best_err {
            best_err = err;
            best = idx as u8;
        }
    }
    best
}
