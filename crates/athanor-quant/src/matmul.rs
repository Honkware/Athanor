use crate::blocks::{
    BlockNvfp4Gguf, BlockQ4K, BlockQ8_0, BlockQ8K, KVALUES_MXFP4, QK_8_0, QK_K, QK_NVFP4,
    decode_ue4m3, quantize_row_q8k_into, unpack_q4k_scales,
};
use crate::checkpoint::QuantError;
use half::f16;

#[derive(Clone, Debug, Default)]
pub struct MatmulScratch {
    pub q8k_buf: Vec<BlockQ8K>,
    pub f32_buf: Vec<f32>,
}

/// CPU quantized dot-product and GEMM kernel interface.
pub trait QuantizedMatmul: Send + Sync {
    fn name(&self) -> &'static str;

    fn gemm_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        scratch: &mut MatmulScratch,
    ) -> Result<(), QuantError>;

    fn dot_f32(
        &self,
        a: &[f32],
        b: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError>;

    fn dot_q4k_q8k(
        &self,
        q4: &[BlockQ4K],
        q8: &[BlockQ8K],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError>;

    fn dot_q8_0_f32(
        &self,
        q8: &[BlockQ8_0],
        x: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError>;

    fn dot_nvfp4_f32(
        &self,
        nv: &[BlockNvfp4Gguf],
        x: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError>;
}

pub struct ScalarMatmul;

impl QuantizedMatmul for ScalarMatmul {
    fn name(&self) -> &'static str {
        "scalar"
    }

    fn gemm_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        scratch: &mut MatmulScratch,
    ) -> Result<(), QuantError> {
        validate_gemm_dims(a, b, c, m, n, k)?;
        if m == 0 || n == 0 || k == 0 {
            c.fill(0.0);
            return Ok(());
        }
        transpose_into_scratch(b, k, n, &mut scratch.f32_buf);
        for row in 0..m {
            let a_row = &a[row * k..(row + 1) * k];
            for col in 0..n {
                let b_col = &scratch.f32_buf[col * k..(col + 1) * k];
                c[row * n + col] = scalar_dot_f32(a_row, b_col);
            }
        }
        Ok(())
    }

    fn dot_f32(
        &self,
        a: &[f32],
        b: &[f32],
        _scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        if a.len() != b.len() {
            return Err(QuantError::InvalidShape(format!(
                "dot_f32 length mismatch: {} != {}",
                a.len(),
                b.len()
            )));
        }
        Ok(scalar_dot_f32(a, b))
    }

    fn dot_q4k_q8k(
        &self,
        q4: &[BlockQ4K],
        q8: &[BlockQ8K],
        _scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        if q4.len() != q8.len() {
            return Err(QuantError::InvalidShape(format!(
                "dot_q4k_q8k block count mismatch: {} != {}",
                q4.len(),
                q8.len()
            )));
        }
        let mut acc = 0.0f32;
        for (b4, b8) in q4.iter().zip(q8) {
            let d = f16::from_bits(b4.d).to_f32() * b8.d;
            let dmin = f16::from_bits(b4.dmin).to_f32() * b8.d;
            let (sc, m) = unpack_q4k_scales(&b4.scales);

            let mut min_sum = 0i32;
            for is in 0..8 {
                let bsum = (b8.bsums[2 * is] as i32) + (b8.bsums[2 * is + 1] as i32);
                min_sum += (m[is] as i32) * bsum;
            }

            let mut q_sum = 0i32;
            for il in 0..4 {
                let mut sum_lo = 0i32;
                let mut sum_hi = 0i32;
                let qs4 = &b4.qs[il * 32..(il + 1) * 32];
                let qs8 = &b8.qs[il * 64..(il + 1) * 64];
                for l in 0..32 {
                    let q = qs4[l];
                    sum_lo += ((q & 0x0F) as i32) * (qs8[l] as i32);
                    sum_hi += ((q >> 4) as i32) * (qs8[l + 32] as i32);
                }
                q_sum += (sc[il * 2] as i32) * sum_lo + (sc[il * 2 + 1] as i32) * sum_hi;
            }
            acc += d * (q_sum as f32) - dmin * (min_sum as f32);
        }
        Ok(acc)
    }

    fn dot_q8_0_f32(
        &self,
        q8: &[BlockQ8_0],
        x: &[f32],
        _scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        if x.len() != q8.len() * QK_8_0 {
            return Err(QuantError::InvalidShape(format!(
                "dot_q8_0_f32 length mismatch: {} != {}",
                x.len(),
                q8.len() * QK_8_0
            )));
        }
        let mut acc = 0.0f32;
        for (blk, x_chunk) in q8.iter().zip(x.chunks_exact(QK_8_0)) {
            let d = f16::from_bits(blk.d).to_f32();
            let mut sum = 0.0f32;
            for (&q, &xv) in blk.qs.iter().zip(x_chunk) {
                sum += (q as f32) * xv;
            }
            acc += d * sum;
        }
        Ok(acc)
    }

    fn dot_nvfp4_f32(
        &self,
        nv: &[BlockNvfp4Gguf],
        x: &[f32],
        _scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        if x.len() != nv.len() * QK_NVFP4 {
            return Err(QuantError::InvalidShape(format!(
                "dot_nvfp4_f32 length mismatch: {} != {}",
                x.len(),
                nv.len() * QK_NVFP4
            )));
        }
        let mut acc = 0.0f32;
        for (blk, x_blk) in nv.iter().zip(x.chunks_exact(QK_NVFP4)) {
            for sb in 0..4 {
                let d = decode_ue4m3(blk.d[sb])? * 0.5;
                let qs_sb = &blk.qs[sb * 8..(sb + 1) * 8];
                let x_sb = &x_blk[sb * 16..(sb + 1) * 16];
                let mut sum = 0.0f32;
                for j in 0..8 {
                    let q = qs_sb[j];
                    let w0 = KVALUES_MXFP4[(q & 0x0F) as usize] as f32;
                    let w1 = KVALUES_MXFP4[(q >> 4) as usize] as f32;
                    sum += w0 * x_sb[j] + w1 * x_sb[j + 8];
                }
                acc += d * sum;
            }
        }
        Ok(acc)
    }
}

pub struct Avx2Matmul {
    avx2_fma: bool,
}

impl Avx2Matmul {
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        let avx2_fma = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let avx2_fma = false;
        Self { avx2_fma }
    }

    pub fn is_active(&self) -> bool {
        self.avx2_fma
    }
}

impl Default for Avx2Matmul {
    fn default() -> Self {
        Self::new()
    }
}

impl QuantizedMatmul for Avx2Matmul {
    fn name(&self) -> &'static str {
        if self.avx2_fma { "avx2+fma" } else { "scalar-fallback" }
    }

    fn gemm_f32(
        &self,
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        scratch: &mut MatmulScratch,
    ) -> Result<(), QuantError> {
        #[cfg(target_arch = "x86_64")]
        if self.avx2_fma {
            validate_gemm_dims(a, b, c, m, n, k)?;
            if m == 0 || n == 0 || k == 0 {
                c.fill(0.0);
                return Ok(());
            }
            transpose_into_scratch(b, k, n, &mut scratch.f32_buf);
            for row in 0..m {
                let a_row = &a[row * k..(row + 1) * k];
                for col in 0..n {
                    let b_col = &scratch.f32_buf[col * k..(col + 1) * k];
                    // SAFETY: self.avx2_fma is guarded by runtime is_x86_feature_detected! for avx2 and fma, and slices match length k.
                    c[row * n + col] = unsafe { avx2_dot_f32(a_row, b_col) };
                }
            }
            return Ok(());
        }
        ScalarMatmul.gemm_f32(a, b, c, m, n, k, scratch)
    }

    fn dot_f32(
        &self,
        a: &[f32],
        b: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        #[cfg(target_arch = "x86_64")]
        if self.avx2_fma {
            if a.len() != b.len() {
                return Err(QuantError::InvalidShape(format!(
                    "dot_f32 length mismatch: {} != {}",
                    a.len(),
                    b.len()
                )));
            }
            // SAFETY: self.avx2_fma verified avx2+fma support and slice lengths are equal.
            return Ok(unsafe { avx2_dot_f32(a, b) });
        }
        ScalarMatmul.dot_f32(a, b, scratch)
    }

    fn dot_q4k_q8k(
        &self,
        q4: &[BlockQ4K],
        q8: &[BlockQ8K],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        #[cfg(target_arch = "x86_64")]
        if self.avx2_fma {
            if q4.len() != q8.len() {
                return Err(QuantError::InvalidShape(format!(
                    "dot_q4k_q8k block count mismatch: {} != {}",
                    q4.len(),
                    q8.len()
                )));
            }
            // SAFETY: self.avx2_fma verified avx2+fma support and block slices have equal lengths.
            return Ok(unsafe { avx2_dot_q4k_q8k(q4, q8) });
        }
        ScalarMatmul.dot_q4k_q8k(q4, q8, scratch)
    }

    fn dot_q8_0_f32(
        &self,
        q8: &[BlockQ8_0],
        x: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        #[cfg(target_arch = "x86_64")]
        if self.avx2_fma {
            if x.len() != q8.len() * QK_8_0 {
                return Err(QuantError::InvalidShape(format!(
                    "dot_q8_0_f32 length mismatch: {} != {}",
                    x.len(),
                    q8.len() * QK_8_0
                )));
            }
            // SAFETY: self.avx2_fma verified avx2+fma support and x length equals q8.len() * 32.
            return Ok(unsafe { avx2_dot_q8_0_f32(q8, x) });
        }
        ScalarMatmul.dot_q8_0_f32(q8, x, scratch)
    }

    fn dot_nvfp4_f32(
        &self,
        nv: &[BlockNvfp4Gguf],
        x: &[f32],
        scratch: &mut MatmulScratch,
    ) -> Result<f32, QuantError> {
        #[cfg(target_arch = "x86_64")]
        if self.avx2_fma {
            if x.len() != nv.len() * QK_NVFP4 {
                return Err(QuantError::InvalidShape(format!(
                    "dot_nvfp4_f32 length mismatch: {} != {}",
                    x.len(),
                    nv.len() * QK_NVFP4
                )));
            }
            // SAFETY: self.avx2_fma verified avx2+fma support and x length equals nv.len() * 64.
            return unsafe { avx2_dot_nvfp4_f32(nv, x) };
        }
        ScalarMatmul.dot_nvfp4_f32(nv, x, scratch)
    }
}

pub fn default_matmul() -> Box<dyn QuantizedMatmul> {
    let avx2 = Avx2Matmul::new();
    if avx2.is_active() {
        Box::new(avx2)
    } else {
        Box::new(ScalarMatmul)
    }
}

pub fn dot_q4k_f32_with_scratch(
    mm: &dyn QuantizedMatmul,
    q4: &[BlockQ4K],
    x: &[f32],
    scratch: &mut MatmulScratch,
) -> Result<f32, QuantError> {
    if x.len() != q4.len() * QK_K {
        return Err(QuantError::InvalidShape(format!(
            "dot_q4k_f32 length mismatch: {} != {}",
            x.len(),
            q4.len() * QK_K
        )));
    }
    quantize_row_q8k_into(x, &mut scratch.q8k_buf)?;
    let n = q4.len();
    let q8_slice = &scratch.q8k_buf[..n];
    // Split borrow impossible across q8k_buf and scratch; pass empty temporary scratch since dot_q4k_q8k needs none.
    let mut dummy = MatmulScratch::default();
    mm.dot_q4k_q8k(q4, q8_slice, &mut dummy)
}

fn validate_gemm_dims(
    a: &[f32],
    b: &[f32],
    c: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), QuantError> {
    if a.len() != m * k || b.len() != k * n || c.len() != m * n {
        return Err(QuantError::InvalidShape(format!(
            "gemm_f32 shape mismatch for ({m}, {n}, {k}): a={}, b={}, c={}",
            a.len(),
            b.len(),
            c.len()
        )));
    }
    Ok(())
}

fn transpose_into_scratch(b: &[f32], k: usize, n: usize, buf: &mut Vec<f32>) {
    buf.resize(k * n, 0.0);
    for r in 0..k {
        let src_row = &b[r * n..(r + 1) * n];
        for c in 0..n {
            buf[c * k + r] = src_row[c];
        }
    }
}

fn scalar_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    let n = a.len();
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut tail = 0.0f32;
    while i < n {
        tail += a[i] * b[i];
        i += 1;
    }
    (s0 + s1) + (s2 + s3) + tail
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_ps256(v: core::arch::x86_64::__m256) -> f32 {
    use core::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_dot_f32(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();

    while i + 16 <= n {
        // SAFETY: i + 16 <= n guarantees valid 32-byte unaligned loads from ap+i, bp+i, ap+i+8, bp+i+8.
        unsafe {
            let va0 = _mm256_loadu_ps(ap.add(i));
            let vb0 = _mm256_loadu_ps(bp.add(i));
            let va1 = _mm256_loadu_ps(ap.add(i + 8));
            let vb1 = _mm256_loadu_ps(bp.add(i + 8));
            acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
            acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
        }
        i += 16;
    }
    while i + 8 <= n {
        // SAFETY: i + 8 <= n guarantees valid 32-byte unaligned loads.
        unsafe {
            let va = _mm256_loadu_ps(ap.add(i));
            let vb = _mm256_loadu_ps(bp.add(i));
            acc0 = _mm256_fmadd_ps(va, vb, acc0);
        }
        i += 8;
    }
    // SAFETY: avx2+fma target feature is active inside this function.
    let mut sum = unsafe { hsum_ps256(_mm256_add_ps(acc0, acc1)) };
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_dot_q4k_q8k(q4: &[BlockQ4K], q8: &[BlockQ8K]) -> f32 {
    use core::arch::x86_64::*;
    let mask_0f = _mm256_set1_epi8(0x0F);
    let ones = _mm256_set1_epi16(1);
    let mut acc = 0.0f32;

    for (b4, b8) in q4.iter().zip(q8) {
        let d = f16::from_bits(b4.d).to_f32() * b8.d;
        let dmin = f16::from_bits(b4.dmin).to_f32() * b8.d;
        let (sc, m) = unpack_q4k_scales(&b4.scales);

        let mut min_sum = 0i32;
        for is in 0..8 {
            let bsum = (b8.bsums[2 * is] as i32) + (b8.bsums[2 * is + 1] as i32);
            min_sum += (m[is] as i32) * bsum;
        }

        let mut q_sum = 0i32;
        for il in 0..4 {
            // SAFETY: b4.qs is 128 bytes and b8.qs is 256 bytes, so il*32+32 <= 128 and il*64+64 <= 256.
            unsafe {
                let q4_vec = _mm256_loadu_si256(b4.qs.as_ptr().add(il * 32).cast());
                let q4_lo = _mm256_and_si256(q4_vec, mask_0f);
                let q4_hi = _mm256_and_si256(_mm256_srli_epi16(q4_vec, 4), mask_0f);

                let q8_lo = _mm256_loadu_si256(b8.qs.as_ptr().add(il * 64).cast());
                let q8_hi = _mm256_loadu_si256(b8.qs.as_ptr().add(il * 64 + 32).cast());

                let prod_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q4_lo, q8_lo), ones);
                let prod_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q4_hi, q8_hi), ones);

                let sum_lo128 = _mm_add_epi32(
                    _mm256_castsi256_si128(prod_lo),
                    _mm256_extracti128_si256::<1>(prod_lo),
                );
                let sum_hi128 = _mm_add_epi32(
                    _mm256_castsi256_si128(prod_hi),
                    _mm256_extracti128_si256::<1>(prod_hi),
                );
                let l_h = _mm_hadd_epi32(sum_lo128, sum_hi128);
                let reduced = _mm_hadd_epi32(l_h, l_h);
                let s_lo = _mm_extract_epi32::<0>(reduced);
                let s_hi = _mm_extract_epi32::<1>(reduced);
                q_sum += (sc[il * 2] as i32) * s_lo + (sc[il * 2 + 1] as i32) * s_hi;
            }
        }
        acc += d * (q_sum as f32) - dmin * (min_sum as f32);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_dot_q8_0_f32(q8: &[BlockQ8_0], x: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let mut acc = 0.0f32;
    for (blk, x_chunk) in q8.iter().zip(x.chunks_exact(QK_8_0)) {
        let d = f16::from_bits(blk.d).to_f32();
        let mut blk_sum = _mm256_setzero_ps();
        for group in 0..4 {
            // SAFETY: blk.qs is 32 bytes and x_chunk is 32 floats; group*8 + 8 <= 32.
            unsafe {
                let q_bytes = _mm_loadl_epi64(blk.qs.as_ptr().add(group * 8).cast());
                let q_i32 = _mm256_cvtepi8_epi32(q_bytes);
                let q_f32 = _mm256_cvtepi32_ps(q_i32);
                let x_f32 = _mm256_loadu_ps(x_chunk.as_ptr().add(group * 8));
                blk_sum = _mm256_fmadd_ps(q_f32, x_f32, blk_sum);
            }
        }
        // SAFETY: avx2+fma target feature is active inside this function.
        acc += d * unsafe { hsum_ps256(blk_sum) };
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_dot_nvfp4_f32(nv: &[BlockNvfp4Gguf], x: &[f32]) -> Result<f32, QuantError> {
    use core::arch::x86_64::*;
    let lut = _mm_setr_epi8(
        KVALUES_MXFP4[0],
        KVALUES_MXFP4[1],
        KVALUES_MXFP4[2],
        KVALUES_MXFP4[3],
        KVALUES_MXFP4[4],
        KVALUES_MXFP4[5],
        KVALUES_MXFP4[6],
        KVALUES_MXFP4[7],
        KVALUES_MXFP4[8],
        KVALUES_MXFP4[9],
        KVALUES_MXFP4[10],
        KVALUES_MXFP4[11],
        KVALUES_MXFP4[12],
        KVALUES_MXFP4[13],
        KVALUES_MXFP4[14],
        KVALUES_MXFP4[15],
    );
    let mask_0f = _mm_set1_epi8(0x0F);
    let mut acc = 0.0f32;

    for (blk, x_blk) in nv.iter().zip(x.chunks_exact(QK_NVFP4)) {
        for sb in 0..4 {
            let d = decode_ue4m3(blk.d[sb])? * 0.5;
            let x_sb = &x_blk[sb * 16..(sb + 1) * 16];
            // SAFETY: blk.qs has 32 bytes (sb*8 + 8 <= 32) and x_sb has 16 floats.
            let sb_dot = unsafe {
                let raw = _mm_loadl_epi64(blk.qs.as_ptr().add(sb * 8).cast());
                let lo_nib = _mm_and_si128(raw, mask_0f);
                let hi_nib = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f);
                let w_lo_i8 = _mm_shuffle_epi8(lut, lo_nib);
                let w_hi_i8 = _mm_shuffle_epi8(lut, hi_nib);

                let w_lo_f32 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo_i8));
                let w_hi_f32 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi_i8));
                let x_lo = _mm256_loadu_ps(x_sb.as_ptr());
                let x_hi = _mm256_loadu_ps(x_sb.as_ptr().add(8));
                let prod = _mm256_fmadd_ps(w_lo_f32, x_lo, _mm256_mul_ps(w_hi_f32, x_hi));
                hsum_ps256(prod)
            };
            acc += d * sb_dot;
        }
    }
    Ok(acc)
}
