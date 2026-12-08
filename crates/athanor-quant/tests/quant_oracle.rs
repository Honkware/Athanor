use athanor_ir::model::{ArchitectureKind, DType, GgufMetaValue, ModelConfig};
use athanor_ir::quant::{Exl3Codebook, KvCodecKind, WeightFormat};
use athanor_quant::blocks::{
    BlockNvfp4Gguf, BlockQ6K, Exl3Trellis, KVALUES_IQ4NL, KVALUES_MXFP4, QuantFormat, UE4M3_LUT,
    decode_ue4m3, dequantize_tensor_to_f32, exl3_mul1_codebook, had_128_inplace, quantize_row_iq4ks,
    quantize_row_nvfp4_gguf, quantize_row_q4k, quantize_row_q8_0, quantize_row_q8k_into,
    repack_iq4ks_to_r4, repack_nvfp4_gguf_to_row_major, repack_q4k_to_r4,
};
use athanor_quant::checkpoint::{
    GGUF_MAGIC, GgmlType, GgufArchive, MAX_ARRAY, MAX_ARRAY_DEPTH, MAX_DIMS, MAX_KV, MAX_SPLITS,
    MAX_STRING, MAX_TENSORS, QuantError, SafetensorsArchive, TensorSource,
    write_gguf_file_with_arrays, write_safetensors_file,
};
use athanor_quant::kv_codec::{
    Bf16KvCodec, HqE8KvCodec, IsoQuantKvCodec, KvCodec, KvRingWords, Nvfp4Row144KvCodec,
    invalidate_ring_bits,
};
use athanor_quant::matmul::{
    Avx2Matmul, MatmulScratch, QuantizedMatmul, ScalarMatmul, default_matmul,
    dot_q4k_f32_with_scratch,
};
use athanor_quant::tokenizer::Tokenizer;
use athanor_quant::vocab_trim::VocabTrimMap;
use bytemuck::Zeroable;
use half::{bf16, f16};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "athanor_quant_{tag}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&path).expect("create temp test dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path); // ignore: best-effort cleanup of temp test dir
    }
}

fn lcg_f32_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 32) as u32) as f32 / (u32::MAX as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

#[test]
fn oracle_q4k_vs_r4() {
    let n_rows = 8usize;
    let n_cols = 512usize;
    let src = lcg_f32_vec(n_rows * n_cols, 101, 2.5);
    let mut blocks = Vec::new();
    for row in src.chunks_exact(n_cols) {
        blocks.extend(quantize_row_q4k(row).unwrap());
    }

    let raw_bytes: Vec<u8> = blocks
        .iter()
        .flat_map(bytemuck::bytes_of)
        .copied()
        .collect();
    let deq_q4k =
        dequantize_tensor_to_f32(WeightFormat::Q4K, &raw_bytes, &[n_rows as u64, n_cols as u64])
            .unwrap();

    let r4_blocks = repack_q4k_to_r4(&blocks, n_rows, n_cols).unwrap();
    let r4_bytes: Vec<u8> = r4_blocks
        .iter()
        .flat_map(bytemuck::bytes_of)
        .copied()
        .collect();
    let deq_r4 = dequantize_tensor_to_f32(
        WeightFormat::Q4KR4,
        &r4_bytes,
        &[n_rows as u64, n_cols as u64],
    )
    .unwrap();

    assert_eq!(deq_q4k, deq_r4);

    for (i, (&orig, &dec)) in src.iter().zip(&deq_q4k).enumerate() {
        assert!(
            (orig - dec).abs() < 0.35,
            "q4k error too large at {i}: orig={orig}, dec={dec}"
        );
    }
}

#[test]
fn oracle_iq4ks_vs_r4() {
    let n_rows = 8usize;
    let n_cols = 512usize;
    let src = lcg_f32_vec(n_rows * n_cols, 202, 1.8);
    let mut blocks = Vec::new();
    for row in src.chunks_exact(n_cols) {
        blocks.extend(quantize_row_iq4ks(row).unwrap());
    }

    let raw_bytes: Vec<u8> = blocks
        .iter()
        .flat_map(bytemuck::bytes_of)
        .copied()
        .collect();
    let deq_iq4ks = dequantize_tensor_to_f32(
        WeightFormat::Iq4Ks,
        &raw_bytes,
        &[n_rows as u64, n_cols as u64],
    )
    .unwrap();

    let r4_blocks = repack_iq4ks_to_r4(&blocks, n_rows, n_cols).unwrap();
    let r4_bytes: Vec<u8> = r4_blocks
        .iter()
        .flat_map(bytemuck::bytes_of)
        .copied()
        .collect();
    let deq_r4 = dequantize_tensor_to_f32(
        WeightFormat::Iq4KsR4,
        &r4_bytes,
        &[n_rows as u64, n_cols as u64],
    )
    .unwrap();

    assert_eq!(deq_iq4ks, deq_r4);
    assert_eq!(KVALUES_IQ4NL.len(), 16);
}

#[test]
fn oracle_nvfp4_ue4m3_all_128_codes() {
    for code in 0u8..=0x7Eu8 {
        let exp = (code >> 3) & 0x0F;
        let mant = code & 0x07;
        let expected = if exp == 0 {
            (mant as f32) / 512.0
        } else {
            (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
        };
        let got = decode_ue4m3(code).expect("valid UE4M3 code");
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "UE4M3 mismatch at 0x{code:02x}"
        );
        assert_eq!(UE4M3_LUT[code as usize].to_bits(), expected.to_bits());
    }

    assert_eq!(decode_ue4m3(0x7F).unwrap(), 0.0f32);
    assert_eq!(UE4M3_LUT[0x7F], 0.0f32);

    for code in 0x80u8..=0xFFu8 {
        assert!(matches!(
            decode_ue4m3(code),
            Err(QuantError::InvalidScale(c)) if c == code
        ));
    }

    let vals = lcg_f32_vec(256, 303, 3.0);
    let gguf_blocks = quantize_row_nvfp4_gguf(&vals).unwrap();
    let rm_blocks = repack_nvfp4_gguf_to_row_major(&gguf_blocks).unwrap();

    let gguf_bytes: Vec<u8> = gguf_blocks.iter().flat_map(bytemuck::bytes_of).copied().collect();
    let rm_bytes: Vec<u8> = rm_blocks.iter().flat_map(bytemuck::bytes_of).copied().collect();
    let deq_gguf = dequantize_tensor_to_f32(WeightFormat::Nvfp4Gguf, &gguf_bytes, &[256]).unwrap();
    let deq_rm = dequantize_tensor_to_f32(WeightFormat::Nvfp4RowMajor, &rm_bytes, &[256]).unwrap();
    assert_eq!(deq_gguf, deq_rm);

    let mut bad = gguf_blocks[0];
    bad.d[2] = 0x85;
    let mut tmp = [0.0f32; 64];
    assert!(matches!(
        bad.dequantize_block(&mut tmp),
        Err(QuantError::InvalidScale(0x85))
    ));
    assert_eq!(KVALUES_MXFP4[7], 12);

    let mut q6k = BlockQ6K::zeroed();
    q6k.d = f16::from_f32(1.0).to_bits();
    q6k.scales[0] = 2;
    q6k.ql[0] = 0x05;
    q6k.qh[0] = 0x03; // q1 = (5 | (3 << 4)) - 32 = 53 - 32 = 21
    let mut q6_out = [0.0f32; 256];
    q6k.dequantize_block(&mut q6_out).unwrap();
    assert_eq!(q6_out[0], 42.0);
}

#[test]
fn oracle_exl3_mul1_and_had128() {
    let raw = lcg_f32_vec(128, 404, 1.5);
    let inv_sqrt = (128.0f32).sqrt().recip();
    let mut naive = [0.0f32; 128];
    for i in 0..128usize {
        let mut acc = 0.0f32;
        for j in 0..128usize {
            let sign = if ((i & j).count_ones() & 1) == 0 {
                1.0f32
            } else {
                -1.0f32
            };
            acc += sign * raw[j];
        }
        naive[i] = acc * inv_sqrt;
    }

    let mut fast: [f32; 128] = raw.clone().try_into().unwrap();
    had_128_inplace(&mut fast);
    for i in 0..128 {
        assert!((fast[i] - naive[i]).abs() < 1e-5, "had128 mismatch at {i}");
    }
    had_128_inplace(&mut fast);
    for i in 0..128 {
        assert!((fast[i] - raw[i]).abs() < 1e-5, "had128 involution failed at {i}");
    }

    let scale_f16 = f16::from_bits(0x1eee).to_f32();
    let bias_f16 = f16::from_bits(0xc931).to_f32();
    let mut sum_all = 0.0f64;
    let mut sum_sq = 0.0f64;
    for state in 0u32..=0xFFFFu32 {
        let h = state.wrapping_mul(0x83DC_D12D);
        let bsum: u32 = h.to_le_bytes().iter().map(|&b| b as u32).sum();
        let expected = ((bsum + 1024) as f32) * scale_f16 + bias_f16;
        let got = exl3_mul1_codebook(state);
        assert_eq!(got.to_bits(), expected.to_bits());
        sum_all += got as f64;
        sum_sq += (got as f64) * (got as f64);
    }
    let mean = sum_all / 65536.0;
    let var = sum_sq / 65536.0 - mean * mean;
    assert!(mean.abs() < 0.05, "mul1 mean {mean} not near 0");
    assert!((0.85..=1.15).contains(&var), "mul1 var {var} not near 1");

    let trellis = Exl3Trellis::new(4, Exl3Codebook::Mul1).unwrap();
    let w_tile: [f32; 256] = lcg_f32_vec(256, 505, 1.0).try_into().unwrap();
    let packed = trellis.encode_tile_16x16(&w_tile, 0x1234, 0.5).unwrap();
    let mut decoded_tile = [0.0f32; 256];
    trellis
        .decode_tile_16x16(&packed, 0x1234, 0.5, &mut decoded_tile)
        .unwrap();
    let mut half_had = [0.0f32; 128];
    trellis
        .decode_128_hadamard(&packed, 0x1234, 0.5, &mut half_had)
        .unwrap();
    let mut oracle_had: [f32; 128] = decoded_tile[..128].try_into().unwrap();
    had_128_inplace(&mut oracle_had);
    assert_eq!(half_had, oracle_had);
}

#[test]
fn oracle_isoquant_orthogonality_and_qjl_unbiased() {
    let codec = IsoQuantKvCodec::new(3, 4, true, 0xCAFE_BABE_1234_5678).unwrap();
    assert_eq!(
        codec.encoded_bytes(128).unwrap(),
        codec.kind().bytes_per_head_token(128)
    );

    for b in 0..16 {
        let m = codec.so4_block_matrix(b);
        for r in 0..4 {
            for c in 0..4 {
                let mut dot = 0.0f32;
                for k in 0..4 {
                    dot += m[k][r] * m[k][c];
                }
                let target = if r == c { 1.0 } else { 0.0 };
                assert!(
                    (dot - target).abs() < 1e-5,
                    "SO(4) block {b} orthogonality error ({r},{c}): {dot}"
                );
            }
        }
        // 4x4 determinant via cofactor expansion along row 0.
        let det = m[0][0]
            * (m[1][1] * (m[2][2] * m[3][3] - m[2][3] * m[3][2])
                - m[1][2] * (m[2][1] * m[3][3] - m[2][3] * m[3][1])
                + m[1][3] * (m[2][1] * m[3][2] - m[2][2] * m[3][1]))
            - m[0][1]
                * (m[1][0] * (m[2][2] * m[3][3] - m[2][3] * m[3][2])
                    - m[1][2] * (m[2][0] * m[3][3] - m[2][3] * m[3][0])
                    + m[1][3] * (m[2][0] * m[3][2] - m[2][2] * m[3][0]))
            + m[0][2]
                * (m[1][0] * (m[2][1] * m[3][3] - m[2][3] * m[3][1])
                    - m[1][1] * (m[2][0] * m[3][3] - m[2][3] * m[3][0])
                    + m[1][3] * (m[2][0] * m[3][1] - m[2][1] * m[3][0]))
            - m[0][3]
                * (m[1][0] * (m[2][1] * m[3][2] - m[2][2] * m[3][1])
                    - m[1][1] * (m[2][0] * m[3][2] - m[2][2] * m[3][0])
                    + m[1][2] * (m[2][0] * m[3][1] - m[2][1] * m[3][0]));
        assert!((det - 1.0).abs() < 1e-5, "SO(4) det={det} != 1");
    }

    let d = 64usize;
    let q = lcg_f32_vec(d, 701, 1.0);
    let k = lcg_f32_vec(d, 702, 1.0);
    let v = lcg_f32_vec(d, 703, 1.0);
    let exact_dot: f64 = q.iter().zip(&k).map(|(&a, &b)| (a as f64) * (b as f64)).sum();

    let n_trials = 512usize;
    let mut est_sum = 0.0f64;
    let qjl_probe = IsoQuantKvCodec::new(2, 4, true, 0).unwrap();
    let mut buf = vec![0u8; qjl_probe.encoded_bytes(d).unwrap()];
    for trial in 0..n_trials {
        let c = IsoQuantKvCodec::new(2, 4, true, 0x1000_0000 + trial as u64).unwrap();
        c.encode_kv_head(&k, &v, &mut buf).unwrap();
        est_sum += c.estimate_qk_dot(&q, &buf).unwrap() as f64;
    }
    let est_mean = est_sum / (n_trials as f64);
    assert!(
        (est_mean - exact_dot).abs() < 0.25,
        "QJL unbiased check failed: mean={est_mean}, exact={exact_dot}"
    );

    let codecs: Vec<Box<dyn KvCodec>> = vec![
        Box::new(Bf16KvCodec),
        Box::new(Nvfp4Row144KvCodec),
        Box::new(IsoQuantKvCodec::new(4, 4, false, 99).unwrap()),
        Box::new(HqE8KvCodec::default()),
    ];
    for c in codecs {
        let bsz = c.encoded_bytes(d).unwrap();
        assert_eq!(bsz, c.kind().bytes_per_head_token(d as u32));
        let mut enc = vec![0u8; bsz];
        let mut k_dec = vec![0.0f32; d];
        let mut v_dec = vec![0.0f32; d];
        c.encode_kv_head(&k, &v, &mut enc).unwrap();
        c.decode_kv_head(&enc, &mut k_dec, &mut v_dec).unwrap();
    }
}

#[test]
fn oracle_hq_ring_invalidation() {
    for &ring_len in &[1usize, 7, 63, 64, 65, 128, 129, 255, 256] {
        let mut ring = KvRingWords::new(ring_len);
        ring.set_all_valid();
        let mut oracle = vec![true; ring_len];

        let mut rng = 0xDEAD_BEEF_u64 ^ (ring_len as u64);
        for step in 0..64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let start = (rng >> 32) as usize % ring_len;
            let count = ((rng >> 16) as usize) % (ring_len + 5);
            if step % 17 == 0 {
                ring.set_all_valid();
                oracle.fill(true);
            }
            ring.invalidate_range(start, count);
            if count >= ring_len {
                oracle.fill(false);
            } else {
                for off in 0..count {
                    oracle[(start + off) % ring_len] = false;
                }
            }
            for (pos, &exp) in oracle.iter().enumerate() {
                assert_eq!(
                    ring.is_valid(pos),
                    exp,
                    "ring_len={ring_len} pos={pos} mismatch after start={start} count={count}"
                );
            }
            assert_eq!(
                ring.active_count(),
                oracle.iter().filter(|&&b| b).count()
            );
        }
    }

    let mut raw_words = [u64::MAX; 3];
    invalidate_ring_bits(&mut raw_words, 130, 120, 20);
    assert_eq!(raw_words[0] & ((1u64 << 10) - 1), 0);
    assert_eq!((raw_words[0] >> 10) & 1, 1);

    let codec = HqE8KvCodec::default();
    let head_dim = 32usize;
    let ring_len = 8usize;
    let stride = codec.encoded_bytes(head_dim).unwrap();
    assert_eq!(stride, KvCodecKind::HqE8_2b.bytes_per_head_token(head_dim as u32));

    let mut band = vec![0u8; ring_len * stride];
    for slot in 0..ring_len {
        let k = lcg_f32_vec(head_dim, 800 + slot as u64, 1.0);
        let v = lcg_f32_vec(head_dim, 900 + slot as u64, 1.0);
        codec
            .encode_kv_head(&k, &v, &mut band[slot * stride..(slot + 1) * stride])
            .unwrap();
    }
    let mut ring = KvRingWords::new(ring_len);
    ring.set_all_valid();
    ring.invalidate_range(6, 4); // clears slots 6, 7, 0, 1

    let mut k_q8 = vec![0i8; ring_len * head_dim];
    let mut v_q8 = vec![0i8; ring_len * head_dim];
    let mut k_sc = vec![(0.0f32, 0.0f32); ring_len];
    let mut v_sc = vec![(0.0f32, 0.0f32); ring_len];
    codec
        .decode_band_to_8bit(
            &band,
            head_dim,
            &ring,
            &mut k_q8,
            &mut v_q8,
            &mut k_sc,
            &mut v_sc,
        )
        .unwrap();

    for slot in [6usize, 7, 0, 1] {
        assert_eq!(k_sc[slot], (0.0, 0.0));
        assert!(k_q8[slot * head_dim..(slot + 1) * head_dim].iter().all(|&x| x == 0));
    }
    for slot in [2usize, 3, 4, 5] {
        assert!(k_sc[slot].0 >= 0.0);
        assert!(k_q8[slot * head_dim..(slot + 1) * head_dim].iter().any(|&x| x != 0));
    }
}

fn gguf_header(version: u32, tensor_count: u64, kv_count: u64) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    b.extend_from_slice(&version.to_le_bytes());
    b.extend_from_slice(&tensor_count.to_le_bytes());
    b.extend_from_slice(&kv_count.to_le_bytes());
    b
}

#[test]
fn oracle_gguf_cve_caps() {
    let mut bad_magic = gguf_header(3, 0, 0);
    bad_magic[0] = b'X';
    assert!(matches!(
        GgufArchive::from_bytes(bad_magic),
        Err(QuantError::InvalidHeader(_))
    ));

    assert!(matches!(
        GgufArchive::from_bytes(gguf_header(4, 0, 0)),
        Err(QuantError::InvalidHeader(_))
    ));
    assert!(matches!(
        GgufArchive::from_bytes(gguf_header(3, MAX_TENSORS + 1, 0)),
        Err(QuantError::SecurityCapExceeded(_))
    ));
    assert!(matches!(
        GgufArchive::from_bytes(gguf_header(3, 0, MAX_KV + 1)),
        Err(QuantError::SecurityCapExceeded(_))
    ));

    // Oversized string length > MAX_STRING
    let mut big_str = gguf_header(3, 0, 1);
    big_str.extend_from_slice(&(MAX_STRING + 1).to_le_bytes());
    assert!(matches!(
        GgufArchive::from_bytes(big_str),
        Err(QuantError::SecurityCapExceeded(_))
    ));

    // Truncated string length claiming more bytes than buffer holds (anti-OOM)
    let mut trunc_str = gguf_header(3, 0, 1);
    trunc_str.extend_from_slice(&1_000_000u64.to_le_bytes());
    trunc_str.extend_from_slice(b"abc");
    assert!(matches!(
        GgufArchive::from_bytes(trunc_str),
        Err(QuantError::OutOfBounds(_))
    ));

    // Array count > MAX_ARRAY
    let mut big_arr = gguf_header(3, 0, 1);
    big_arr.extend_from_slice(&3u64.to_le_bytes());
    big_arr.extend_from_slice(b"arr");
    big_arr.extend_from_slice(&9u32.to_le_bytes());
    big_arr.extend_from_slice(&4u32.to_le_bytes());
    big_arr.extend_from_slice(&(MAX_ARRAY + 1).to_le_bytes());
    assert!(matches!(
        GgufArchive::from_bytes(big_arr),
        Err(QuantError::SecurityCapExceeded(_))
    ));

    // Truncated array claiming 10M u32 elements in 40 bytes
    let mut trunc_arr = gguf_header(3, 0, 1);
    trunc_arr.extend_from_slice(&3u64.to_le_bytes());
    trunc_arr.extend_from_slice(b"arr");
    trunc_arr.extend_from_slice(&9u32.to_le_bytes());
    trunc_arr.extend_from_slice(&4u32.to_le_bytes());
    trunc_arr.extend_from_slice(&10_000_000u64.to_le_bytes());
    assert!(matches!(
        GgufArchive::from_bytes(trunc_arr),
        Err(QuantError::OutOfBounds(_))
    ));

    // Nested array depth > MAX_ARRAY_DEPTH (4)
    let mut deep_arr = gguf_header(3, 0, 1);
    deep_arr.extend_from_slice(&4u64.to_le_bytes());
    deep_arr.extend_from_slice(b"deep");
    for _ in 0..=MAX_ARRAY_DEPTH {
        deep_arr.extend_from_slice(&9u32.to_le_bytes());
        deep_arr.extend_from_slice(&9u32.to_le_bytes());
        deep_arr.extend_from_slice(&1u64.to_le_bytes());
    }
    deep_arr.extend_from_slice(&4u32.to_le_bytes());
    assert!(matches!(
        GgufArchive::from_bytes(deep_arr),
        Err(QuantError::SecurityCapExceeded(_))
    ));

    // Non-power-of-two general.alignment
    let mut bad_align = gguf_header(3, 0, 1);
    let key = b"general.alignment";
    bad_align.extend_from_slice(&(key.len() as u64).to_le_bytes());
    bad_align.extend_from_slice(key);
    bad_align.extend_from_slice(&4u32.to_le_bytes());
    bad_align.extend_from_slice(&24u32.to_le_bytes());
    assert!(matches!(
        GgufArchive::from_bytes(bad_align),
        Err(QuantError::InvalidHeader(_))
    ));

    // n_dims > MAX_DIMS
    let mut bad_dims = gguf_header(3, 1, 0);
    bad_dims.extend_from_slice(&1u64.to_le_bytes());
    bad_dims.extend_from_slice(b"t");
    bad_dims.extend_from_slice(&(MAX_DIMS + 1).to_le_bytes());
    assert!(matches!(
        GgufArchive::from_bytes(bad_dims),
        Err(QuantError::SecurityCapExceeded(_))
    ));

    // Duplicate tensor rejection
    let mut dup_t = gguf_header(3, 2, 0);
    for _ in 0..2 {
        dup_t.extend_from_slice(&3u64.to_le_bytes());
        dup_t.extend_from_slice(b"dup");
        dup_t.extend_from_slice(&1u32.to_le_bytes());
        dup_t.extend_from_slice(&4u64.to_le_bytes());
        dup_t.extend_from_slice(&0u32.to_le_bytes());
        dup_t.extend_from_slice(&0u64.to_le_bytes());
    }
    assert!(matches!(
        GgufArchive::from_bytes(dup_t),
        Err(QuantError::DuplicateTensor(_))
    ));

    // Split count > MAX_SPLITS
    let mut bad_split = gguf_header(3, 0, 1);
    let sk = b"split.count";
    bad_split.extend_from_slice(&(sk.len() as u64).to_le_bytes());
    bad_split.extend_from_slice(sk);
    bad_split.extend_from_slice(&4u32.to_le_bytes());
    bad_split.extend_from_slice(&((MAX_SPLITS as u32) + 1).to_le_bytes());
    assert!(matches!(
        GgufArchive::from_bytes(bad_split),
        Err(QuantError::SecurityCapExceeded(_))
    ));
}

#[test]
fn oracle_safetensors_and_gguf_roundtrip() {
    let dir = TempDir::new("roundtrip");

    // 1. Multi-shard Safetensors + config.json
    let cfg_json = serde_json::json!({
        "model_type": "llama",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 256
    });
    fs::write(dir.path.join("config.json"), cfg_json.to_string()).unwrap();

    let w0: Vec<u8> = [1.0f32, -2.0, 3.5, 0.25]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let w1: Vec<u8> = [bf16::from_f32(1.5), bf16::from_f32(-0.5)]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    write_safetensors_file(
        &dir.path.join("model-00001-of-00002.safetensors"),
        &[("a.weight", DType::F32, &[2, 2], &w0)],
        None,
    )
    .unwrap();
    write_safetensors_file(
        &dir.path.join("model-00002-of-00002.safetensors"),
        &[("b.weight", DType::Bf16, &[2], &w1)],
        None,
    )
    .unwrap();
    let idx_json = serde_json::json!({
        "weight_map": {
            "a.weight": "model-00001-of-00002.safetensors",
            "b.weight": "model-00002-of-00002.safetensors"
        }
    });
    fs::write(
        dir.path.join("model.safetensors.index.json"),
        idx_json.to_string(),
    )
    .unwrap();

    let st = SafetensorsArchive::open(&dir.path).unwrap();
    assert_eq!(st.shard_count(), 2);
    assert_eq!(st.model_config().unwrap().arch, ArchitectureKind::DenseTransformer);
    assert_eq!(st.tensor_bytes("a.weight").unwrap(), &w0[..]);
    assert_eq!(st.tensor_bytes("b.weight").unwrap(), &w1[..]);

    // 2. GGUF v3 roundtrip across quant formats + KV metadata + ModelConfig
    let gguf_path = dir.path.join("model.gguf");
    let q8_blocks = quantize_row_q8_0(&lcg_f32_vec(64, 910, 1.0)).unwrap();
    let q8_bytes: Vec<u8> = q8_blocks.iter().flat_map(bytemuck::bytes_of).copied().collect();
    let nv_blocks = quantize_row_nvfp4_gguf(&lcg_f32_vec(64, 911, 2.0)).unwrap();
    let nv_bytes: Vec<u8> = nv_blocks.iter().flat_map(bytemuck::bytes_of).copied().collect();
    let q6k_blk = [0u8; 210];

    let kv = vec![
        ("general.architecture", GgufMetaValue::String("llama".into())),
        ("llama.embedding_length", GgufMetaValue::U32(64)),
        ("llama.block_count", GgufMetaValue::U32(2)),
        ("llama.attention.head_count", GgufMetaValue::U32(4)),
        ("llama.attention.head_count_kv", GgufMetaValue::U32(2)),
        ("llama.vocab_size", GgufMetaValue::U32(256)),
        ("tokenizer.ggml.bos_token_id", GgufMetaValue::U32(1)),
        ("tokenizer.ggml.eos_token_id", GgufMetaValue::U32(2)),
    ];
    let tokens = ["<unk>", "<s>", "</s>", "h", "e", "l", "o", "he", "ll", "hello"];
    let merges = ["h e", "l l", "he ll", "hell o"];
    write_gguf_file_with_arrays(
        &gguf_path,
        &kv,
        &[
            ("tokenizer.ggml.tokens", &tokens),
            ("tokenizer.ggml.merges", &merges),
        ],
        &[
            ("tok_embd.weight", GgmlType::Q8_0, &[64], &q8_bytes),
            ("blk.0.ffn_down.weight", GgmlType::NVFP4, &[64], &nv_bytes),
            ("output.weight", GgmlType::Q6_K, &[256], &q6k_blk),
        ],
    )
    .unwrap();

    let sources: Vec<Box<dyn TensorSource>> = vec![
        Box::new(SafetensorsArchive::open(&dir.path).unwrap()),
        Box::new(GgufArchive::open(&gguf_path).unwrap()),
    ];
    assert_eq!(sources[0].tensor_names(), vec!["a.weight", "b.weight"]);
    assert_eq!(
        sources[1].tensor_names(),
        vec!["blk.0.ffn_down.weight", "output.weight", "tok_embd.weight"]
    );
    assert_eq!(sources[1].tensor_bytes("tok_embd.weight").unwrap(), &q8_bytes[..]);
    assert_eq!(
        sources[1].tensor_bytes("blk.0.ffn_down.weight").unwrap(),
        &nv_bytes[..]
    );

    let gguf = GgufArchive::open(&gguf_path).unwrap();
    assert_eq!(gguf.model_config().unwrap().hidden_size, 64);
    assert_eq!(
        gguf.kv_metadata().get("general.architecture").and_then(GgufMetaValue::as_str),
        Some("llama")
    );
    let gguf_tok = Tokenizer::from_gguf(&gguf).unwrap();
    assert_eq!(gguf_tok.bos_id(), Some(1));
    assert_eq!(gguf_tok.eos_id(), Some(2));

    // 3. Split GGUF open
    let s1 = dir.path.join("split-00001-of-00002.gguf");
    let s2 = dir.path.join("split-00002-of-00002.gguf");
    write_gguf_file_with_arrays(
        &s1,
        &[("split.count", GgufMetaValue::U32(2)), ("split.no", GgufMetaValue::U32(0))],
        &[],
        &[("shard0.weight", GgmlType::Q8_0, &[64], &q8_bytes)],
    )
    .unwrap();
    write_gguf_file_with_arrays(
        &s2,
        &[("split.count", GgufMetaValue::U32(2)), ("split.no", GgufMetaValue::U32(1))],
        &[],
        &[("shard1.weight", GgmlType::NVFP4, &[64], &nv_bytes)],
    )
    .unwrap();
    let split_gguf = GgufArchive::open(&s1).unwrap();
    assert_eq!(split_gguf.shard_count(), 2);
    assert_eq!(split_gguf.tensor_bytes("shard0.weight").unwrap(), &q8_bytes[..]);
    assert_eq!(split_gguf.tensor_bytes("shard1.weight").unwrap(), &nv_bytes[..]);
}

#[test]
fn oracle_avx2_vs_scalar_dot() {
    let scalar = ScalarMatmul;
    let avx2 = Avx2Matmul::new();
    let dyn_mm = default_matmul();
    assert!(!dyn_mm.name().is_empty());

    let mut scratch_s = MatmulScratch::default();
    let mut scratch_a = MatmulScratch::default();

    for &len in &[1usize, 7, 8, 9, 15, 16, 17, 31, 32, 64, 128, 256, 513] {
        let a = lcg_f32_vec(len, 1000 + len as u64, 2.0);
        let b = lcg_f32_vec(len, 2000 + len as u64, 2.0);
        let ds = scalar.dot_f32(&a, &b, &mut scratch_s).unwrap();
        let da = avx2.dot_f32(&a, &b, &mut scratch_a).unwrap();
        assert!((ds - da).abs() < 1e-3, "dot_f32 len={len}: {ds} != {da}");
    }

    let (m, n, k) = (5usize, 7usize, 67usize);
    let a = lcg_f32_vec(m * k, 3001, 1.5);
    let b = lcg_f32_vec(k * n, 3002, 1.5);
    let mut c_scalar = vec![0.0f32; m * n];
    let mut c_avx2 = vec![0.0f32; m * n];
    scalar
        .gemm_f32(&a, &b, &mut c_scalar, m, n, k, &mut scratch_s)
        .unwrap();
    avx2.gemm_f32(&a, &b, &mut c_avx2, m, n, k, &mut scratch_a)
        .unwrap();
    for i in 0..m * n {
        assert!((c_scalar[i] - c_avx2[i]).abs() < 1e-4);
    }

    let x_768 = lcg_f32_vec(768, 4001, 1.2);
    let w_768 = lcg_f32_vec(768, 4002, 1.2);
    let q4 = quantize_row_q4k(&w_768).unwrap();
    let mut q8k = Vec::new();
    quantize_row_q8k_into(&x_768, &mut q8k).unwrap();
    let d_q4_s = scalar.dot_q4k_q8k(&q4, &q8k, &mut scratch_s).unwrap();
    let d_q4_a = avx2.dot_q4k_q8k(&q4, &q8k, &mut scratch_a).unwrap();
    assert!((d_q4_s - d_q4_a).abs() < 1e-3);
    let d_q4_scratch = dot_q4k_f32_with_scratch(&avx2, &q4, &x_768, &mut scratch_a).unwrap();
    assert!((d_q4_a - d_q4_scratch).abs() < 1e-3);

    let q8_0 = quantize_row_q8_0(&w_768).unwrap();
    let d_q8_s = scalar.dot_q8_0_f32(&q8_0, &x_768, &mut scratch_s).unwrap();
    let d_q8_a = avx2.dot_q8_0_f32(&q8_0, &x_768, &mut scratch_a).unwrap();
    assert!((d_q8_s - d_q8_a).abs() < 1e-3);

    let nv = quantize_row_nvfp4_gguf(&w_768).unwrap();
    let d_nv_s = scalar.dot_nvfp4_f32(&nv, &x_768, &mut scratch_s).unwrap();
    let d_nv_a = avx2.dot_nvfp4_f32(&nv, &x_768, &mut scratch_a).unwrap();
    assert!((d_nv_s - d_nv_a).abs() < 1e-3);

    let mut bad_nv = vec![BlockNvfp4Gguf::zeroed(); 1];
    bad_nv[0].d[0] = 0x80;
    assert!(matches!(
        avx2.dot_nvfp4_f32(&bad_nv, &x_768[..64], &mut scratch_a),
        Err(QuantError::InvalidScale(0x80))
    ));
}

#[test]
fn oracle_tokenizer_hf_gguf_and_byte_fallback() {
    let tok_256 = Tokenizer::byte_fallback_default(256);
    assert_eq!(tok_256.vocab_size(), 256);
    assert_eq!(tok_256.bos_id(), Some(1));
    assert_eq!(tok_256.eos_id(), Some(2));
    let sample = "Athanor inference 2026! UTF-8: alpha";
    let ids_256 = tok_256.encode(sample, true);
    assert_eq!(ids_256[0], 1);
    assert!(ids_256.iter().all(|&id| (id as usize) < 256));
    assert_eq!(tok_256.decode(&ids_256), sample);

    let tok_512 = Tokenizer::byte_fallback_default(512);
    assert_eq!(tok_512.vocab_size(), 512);
    assert_eq!(tok_512.token_bytes(3 + b'A' as u32), Some(&b"A"[..]));
    let ids_512 = tok_512.encode(sample, false);
    assert_eq!(tok_512.decode(&ids_512), sample);

    let hf_json = serde_json::json!({
        "model": {
            "type": "BPE",
            "vocab": {
                "<s>": 0,
                "</s>": 1,
                "h": 2,
                "e": 3,
                "l": 4,
                "o": 5,
                "Ġ": 6,
                "w": 7,
                "r": 8,
                "d": 9,
                "he": 10,
                "ll": 11,
                "hell": 12,
                "hello": 13,
                "Ġw": 14,
                "or": 15,
                "ld": 16,
                "Ġwor": 17,
                "Ġworld": 18
            },
            "merges": [
                "h e",
                "l l",
                "he ll",
                "hell o",
                ["Ġ", "w"],
                ["o", "r"],
                ["Ġw", "or"],
                ["l", "d"],
                ["Ġwor", "ld"]
            ]
        },
        "added_tokens": [
            { "id": 0, "content": "<s>", "special": true },
            { "id": 1, "content": "</s>", "special": true }
        ],
        "pre_tokenizer": { "type": "ByteLevel", "add_prefix_space": false },
        "decoder": { "type": "ByteLevel" }
    });
    let hf_tok = Tokenizer::from_hf_json(&hf_json.to_string()).unwrap();
    assert_eq!(hf_tok.bos_id(), Some(0));
    assert_eq!(hf_tok.eos_id(), Some(1));
    let enc = hf_tok.encode("hello world", true);
    assert_eq!(enc, vec![0, 13, 18]);
    assert_eq!(hf_tok.decode(&enc), "hello world");
}

#[test]
fn oracle_vocab_trim_map_and_pack_abi() {
    assert!(VocabTrimMap::validate_ranks(&[], 16).is_err());
    assert!(VocabTrimMap::validate_ranks(&[1, 1], 16).is_err());
    assert!(VocabTrimMap::validate_ranks(&[16], 16).is_err());

    let map = VocabTrimMap::from_ranks(vec![5, 2, 7], 8).unwrap();
    assert_eq!(map.trimmed_vocab_size(), 3);
    assert_eq!(map.remap_to_target(0), Some(5));
    assert_eq!(map.remap_to_target(2), Some(7));
    assert_eq!(map.target_to_trimmed(5), Some(0));
    assert_eq!(map.target_to_trimmed(3), None);

    let row_bytes = 144usize;
    let mut src = vec![0u8; 8 * row_bytes];
    for r in 0..8usize {
        src[r * row_bytes..(r + 1) * row_bytes].fill(r as u8 + 10);
    }
    let gathered = map.gather_quant_rows(&src, row_bytes, WeightFormat::Q4K).unwrap();
    assert_eq!(gathered.len(), 3 * row_bytes);
    assert!(gathered[..row_bytes].iter().all(|&b| b == 15));
    assert!(gathered[row_bytes..2 * row_bytes].iter().all(|&b| b == 12));
    assert!(gathered[2 * row_bytes..].iter().all(|&b| b == 17));

    assert!(matches!(
        map.gather_quant_rows(&src, row_bytes, WeightFormat::Q4KR4),
        Err(QuantError::UnsupportedFormat(_))
    ));

    let base_mask = vec![false, true, true, false, false, true, false, false];
    let proj = map.project_mask(&base_mask).unwrap();
    assert_eq!(proj, vec![true, true, false]);
}

#[allow(dead_code)]
fn _assert_config_smoke(_: ModelConfig) {}

#[test]
fn oracle_ple_hash_and_lm_head_cert() {
    use athanor_quant::ple::{NgramHistory, PLE_NGRAM_HEADS, PleParams};
    use athanor_quant::vocab_trim::{LmHeadClusterCert, build_hot_vocab_ids};

    let params = PleParams {
        multipliers: [1_000_003, 1_000_033, 1_000_037],
        head_sizes: [125_000; PLE_NGRAM_HEADS],
        head_offsets: [0, 125_000, 250_000, 375_000, 500_000, 625_000, 750_000, 875_000,
            1_000_000, 1_125_000, 1_250_000, 1_375_000, 1_500_000, 1_625_000, 1_750_000, 1_875_000],
        weight_scale: 0.02,
        shard_rows: 15_625,
        total_rows: 2_000_000,
        eos: 248_044,
    };
    let mut rows = vec![0u64; 2 * PLE_NGRAM_HEADS];
    let h0 = NgramHistory::new(248_044);
    params.compute_row_ids(&[42, 99], h0, &mut rows).unwrap();
    let h1 = h0.advance(&[42], 248_044);
    assert_eq!(h1, NgramHistory { prev1: 42, prev2: 248_044 });
    let mut step_rows = vec![0u64; PLE_NGRAM_HEADS];
    params.compute_row_ids(&[99], h1, &mut step_rows).unwrap();
    assert_eq!(&rows[PLE_NGRAM_HEADS..], &step_rows[..]);

    let hot = build_hot_vocab_ids(248_320, 32_768, &[248_044, 248_045, 248_046, 248_077]);
    assert_eq!(hot.len(), 32_768);
    assert!(hot.contains(&248_044));
    assert!(hot.contains(&248_077));

    // Verify exact Cauchy-Schwarz cluster bound holds strictly.
    let w_block = vec![[1.0f32, 0.5, -0.25, 0.125], [1.2, 0.3, -0.35, 0.2], [0.9, 0.6, -0.2, 0.1]];
    let mut centroid = [0.0f32; 4];
    for row in &w_block {
        for d in 0..4 {
            centroid[d] += row[d] / (w_block.len() as f32);
        }
    }
    let mut radius = 0.0f32;
    for row in &w_block {
        let mut sq = 0.0f32;
        for d in 0..4 {
            let diff = row[d] - centroid[d];
            sq += diff * diff;
        }
        radius = radius.max(sq.sqrt());
    }
    radius += 1e-5;
    let hidden = [2.0f32, -1.5, 0.75, 3.0];
    let h_norm = hidden.iter().map(|x| x * x).sum::<f32>().sqrt();
    let ub = LmHeadClusterCert::block_upper_bound(&centroid, radius, &hidden, h_norm);
    for row in &w_block {
        let dot: f32 = row.iter().zip(&hidden).map(|(a, b)| a * b).sum();
        assert!(ub >= dot, "UB {ub} < dot {dot}");
    }

    // Adversarial: huge prime multipliers overflowing i64 into negative values.
    let overflow_params = PleParams {
        multipliers: [4_142_911_157_913_619_487i64, 7_319_884_712_345_678_901i64, -3_214_567_891_234_567_891i64],
        head_sizes: [125_000; PLE_NGRAM_HEADS],
        head_offsets: [0, 125_000, 250_000, 375_000, 500_000, 625_000, 750_000, 875_000,
            1_000_000, 1_125_000, 1_250_000, 1_375_000, 1_500_000, 1_625_000, 1_750_000, 1_875_000],
        weight_scale: 0.02,
        shard_rows: 15_625,
        total_rows: 2_000_000,
        eos: 248_044,
    };
    let mut neg_rows = vec![0u64; 3 * PLE_NGRAM_HEADS];
    overflow_params
        .compute_row_ids(&[248_043, 199_999, 17], NgramHistory::new(248_044), &mut neg_rows)
        .unwrap();
    for (idx, &r) in neg_rows.iter().enumerate() {
        let h = idx % PLE_NGRAM_HEADS;
        let lo = overflow_params.head_offsets[h] as u64;
        let hi = lo + overflow_params.head_sizes[h] as u64;
        assert!(r >= lo && r < hi && r < overflow_params.total_rows, "oob row {r} at head {h}");
    }
}

#[test]
fn oracle_hypercone_dual_bound_exact_top1() {
    use athanor_quant::vocab_trim::{HyperConeIndex, LmHeadClusterCert, build_hot_vocab_ids};

    let vocab = 1024usize;
    let hidden = 64usize;
    let hot_n = 64usize;
    let target_cones = 32usize;

    // Synthesize skewed cluster-structured BF16 weights with realistic norm spread.
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next_f32 = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((seed >> 40) as f32) / 16_777_216.0;
        u * 2.0 - 1.0
    };

    let num_proto = 16usize;
    let mut protos = vec![vec![0.0f32; hidden]; num_proto];
    for p in &mut protos {
        for x in p.iter_mut() {
            *x = next_f32() * 1.5;
        }
    }

    let mut weights_bf16 = vec![0u16; vocab * hidden];
    for v in 0..vocab {
        let proto = &protos[v % num_proto];
        for d in 0..hidden {
            let val = proto[d] + next_f32() * 0.22;
            weights_bf16[v * hidden + d] = bf16::from_f32(val).to_bits();
        }
    }

    let hot_ids = build_hot_vocab_ids(vocab, hot_n, &[1020, 1021]);
    let index = HyperConeIndex::build_from_bf16_rows(vocab, hidden, &weights_bf16, hot_ids.clone(), target_cones).unwrap();
    let bounds = index.compute_bounds_cpu_bf16(&weights_bf16).unwrap();
    assert_eq!(bounds.num_cones, index.num_cones);

    // Check unclustered contiguous blocks of same size as baseline for pruning tightness comparison.
    let mut naive_ball_hits = 0usize;
    let mut dual_cone_hits = 0usize;
    let mut total_cone_evals = 0usize;

    for q in 0..64usize {
        let mut h = vec![0.0f32; hidden];
        let proto = &protos[q % num_proto];
        for d in 0..hidden {
            // Alternate peaked alignment near a prototype and random directions.
            h[d] = if q % 2 == 0 {
                proto[d] * 3.0 + next_f32() * 0.15
            } else {
                next_f32() * 2.5
            };
        }
        let h_norm = h.iter().map(|v| v * v).sum::<f32>().sqrt();

        // Brute-force BF16 exact argmax.
        let mut ref_best_val = f32::NEG_INFINITY;
        let mut ref_best_id = 0usize;
        for v in 0..vocab {
            let mut dot = 0.0f32;
            for d in 0..hidden {
                let w = f32::from_bits((weights_bf16[v * hidden + d] as u32) << 16);
                dot += w * h[d];
            }
            if dot > ref_best_val {
                ref_best_val = dot;
                ref_best_id = v;
            }
        }

        // Hot pass first.
        let mut best_val = f32::NEG_INFINITY;
        let mut best_id = 0u32;
        for &vid in &index.hot_ids {
            let v = vid as usize;
            let mut dot = 0.0f32;
            for d in 0..hidden {
                let w = f32::from_bits((weights_bf16[v * hidden + d] as u32) << 16);
                dot += w * h[d];
            }
            if dot > best_val {
                best_val = dot;
                best_id = vid;
            }
        }

        // Screen cones and evaluate only survivors.
        for c in 0..index.num_cones {
            let ub = bounds.dual_upper_bound(c, &h, h_norm);
            let ball_only = LmHeadClusterCert::block_upper_bound(
                &bounds.cone_centroids[c * hidden..(c + 1) * hidden],
                bounds.r_ball[c],
                &h,
                h_norm,
            );
            total_cone_evals += 1;
            if ball_only + 1e-4 * h_norm >= best_val {
                naive_ball_hits += 1;
            }
            // Soundness invariant: Dual bound must never drop below any member's true dot product.
            let st = index.cone_starts[c] as usize;
            let cnt = index.cone_counts[c] as usize;
            for &vid in &index.cone_cold_ids[st..st + cnt] {
                let v = vid as usize;
                let mut dot = 0.0f32;
                for d in 0..hidden {
                    let w = f32::from_bits((weights_bf16[v * hidden + d] as u32) << 16);
                    dot += w * h[d];
                }
                assert!(ub + 1e-4 >= dot, "unsound dual UB {ub} < dot {dot} on q={q} c={c}");
            }

            if ub >= best_val {
                dual_cone_hits += 1;
                for &vid in &index.cone_cold_ids[st..st + cnt] {
                    let v = vid as usize;
                    let mut dot = 0.0f32;
                    for d in 0..hidden {
                        let w = f32::from_bits((weights_bf16[v * hidden + d] as u32) << 16);
                        dot += w * h[d];
                    }
                    if dot > best_val {
                        best_val = dot;
                        best_id = vid;
                    }
                }
            }
        }

        assert_eq!(best_id as usize, ref_best_id, "exact top-1 mismatch at query {q}");
    }

    assert!(dual_cone_hits <= naive_ball_hits, "dual={dual_cone_hits} > naive={naive_ball_hits}");
    assert!(dual_cone_hits * 2 < total_cone_evals, "expected >50% pruning on clustered cones, kept {dual_cone_hits}/{total_cone_evals}");
}

#[test]
fn oracle_host_ple_store_multishard_safetensors() {
    use athanor_quant::ple::{
        HostPleStore, NgramHistory, PLE_NGRAM_HEADS, PLE_ROW_BYTES, PLE_SHARDS, PLE_TOKEN_BYTES,
    };

    const PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding.";
    let dir = TempDir::new("ple_multishard");
    let shard_rows = 4usize;

    let multipliers = [1_000_003i64, 1_000_033i64, 1_000_037i64];
    let head_sizes = [32i64; PLE_NGRAM_HEADS];
    let head_offsets: Vec<i64> = (0..PLE_NGRAM_HEADS).map(|h| (h as i64) * 32).collect();
    let mult_bytes: Vec<u8> = multipliers.iter().flat_map(|v| v.to_le_bytes()).collect();
    let size_bytes: Vec<u8> = head_sizes.iter().flat_map(|v| v.to_le_bytes()).collect();
    let off_bytes: Vec<u8> = head_offsets.iter().flat_map(|v| v.to_le_bytes()).collect();
    let scale_bytes: Vec<u8> = 0.025f32.to_le_bytes().to_vec();

    let mut shard_data: Vec<(String, Vec<u8>)> = Vec::with_capacity(PLE_SHARDS);
    for s in 0..PLE_SHARDS {
        let mut buf = vec![0u8; shard_rows * PLE_ROW_BYTES];
        for r in 0..shard_rows {
            for b in 0..PLE_ROW_BYTES {
                buf[r * PLE_ROW_BYTES + b] = ((s * 17 + r * 31 + b * 7) % 120 + 1) as u8;
            }
        }
        shard_data.push((format!("{PREFIX}ngram_embedding.shard_{s}.weight"), buf));
    }

    let mult_name = format!("{PREFIX}layer_multipliers");
    let sizes_name = format!("{PREFIX}ngram_heads_vocab_sizes");
    let offs_name = format!("{PREFIX}ngram_heads_offsets");
    let scale_name = format!("{PREFIX}ngram_embedding.weight_scale");

    let mut f0_tensors: Vec<(&str, DType, &[u64], &[u8])> = vec![
        (&mult_name, DType::I64, &[3][..], &mult_bytes),
        (&sizes_name, DType::I64, &[16][..], &size_bytes),
        (&offs_name, DType::I64, &[16][..], &off_bytes),
        (&scale_name, DType::F32, &[1][..], &scale_bytes),
    ];
    let mut f1_tensors: Vec<(&str, DType, &[u64], &[u8])> = Vec::new();
    let mut f2_tensors: Vec<(&str, DType, &[u64], &[u8])> = Vec::new();
    let shard_shape = [shard_rows as u64, PLE_ROW_BYTES as u64];
    let mut weight_map = serde_json::Map::new();
    let shard_files = [
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    ];
    for name in [&mult_name, &sizes_name, &offs_name, &scale_name] {
        weight_map.insert(name.clone(), serde_json::Value::String(shard_files[0].into()));
    }
    for (s, (name, bytes)) in shard_data.iter().enumerate() {
        let fidx = if s < 42 {
            f0_tensors.push((name.as_str(), DType::F8E4m3, &shard_shape[..], bytes));
            0
        } else if s < 85 {
            f1_tensors.push((name.as_str(), DType::F8E4m3, &shard_shape[..], bytes));
            1
        } else {
            f2_tensors.push((name.as_str(), DType::F8E4m3, &shard_shape[..], bytes));
            2
        };
        weight_map.insert(name.clone(), serde_json::Value::String(shard_files[fidx].into()));
    }

    write_safetensors_file(&dir.path.join(shard_files[0]), &f0_tensors, None).unwrap();
    write_safetensors_file(&dir.path.join(shard_files[1]), &f1_tensors, None).unwrap();
    write_safetensors_file(&dir.path.join(shard_files[2]), &f2_tensors, None).unwrap();
    fs::write(
        dir.path.join("model.safetensors.index.json"),
        serde_json::json!({ "weight_map": weight_map }).to_string(),
    )
    .unwrap();

    let archive = SafetensorsArchive::open(&dir.path).unwrap();
    assert_eq!(archive.shard_count(), 3);
    assert!(archive.shard_path(3).is_none());
    for (s, (name, _)) in shard_data.iter().enumerate() {
        let expected_idx = if s < 42 {
            0
        } else if s < 85 {
            1
        } else {
            2
        };
        let fidx = archive.tensor_meta(name).unwrap().range.file_index;
        assert_eq!(
            archive.shard_path(fidx).unwrap(),
            dir.path.join(shard_files[expected_idx])
        );
    }

    let eos = 2i32;
    let store = HostPleStore::open(&dir.path, &archive, eos).unwrap();
    assert_eq!(
        store.table_bytes(),
        (PLE_SHARDS * shard_rows * PLE_ROW_BYTES) as u64
    );

    let tokens = [10i32, 42, 7, 199];
    let mut row_ids = vec![0u64; tokens.len() * PLE_NGRAM_HEADS];
    let mut gathered = vec![0u8; tokens.len() * PLE_TOKEN_BYTES];
    let h_end = store
        .gather_tokens(&tokens, NgramHistory::new(eos), &mut row_ids, &mut gathered)
        .unwrap();

    store
        .params()
        .compute_row_ids(&tokens, NgramHistory::new(eos), &mut row_ids)
        .unwrap();
    let mut oracle = vec![0u8; tokens.len() * PLE_TOKEN_BYTES];
    for (i, &r) in row_ids.iter().enumerate() {
        let s = (r as usize) / shard_rows;
        let local = (r as usize) % shard_rows;
        let bytes = archive
            .tensor_bytes(&format!("{PREFIX}ngram_embedding.shard_{s}.weight"))
            .unwrap();
        oracle[i * PLE_ROW_BYTES..(i + 1) * PLE_ROW_BYTES]
            .copy_from_slice(&bytes[local * PLE_ROW_BYTES..(local + 1) * PLE_ROW_BYTES]);
    }
    assert_eq!(gathered, oracle);

    // Step-by-step sequential gather matches batch gather bit-for-bit.
    let mut hist = NgramHistory::new(eos);
    let mut step_rows = vec![0u64; PLE_NGRAM_HEADS];
    let mut seq_out = Vec::with_capacity(tokens.len() * PLE_TOKEN_BYTES);
    let mut step_buf = vec![0u8; PLE_TOKEN_BYTES];
    for &tok in &tokens {
        hist = store
            .gather_tokens(&[tok], hist, &mut step_rows, &mut step_buf)
            .unwrap();
        seq_out.extend_from_slice(&step_buf);
    }
    assert_eq!(hist, h_end);
    assert_eq!(seq_out, oracle);
}

