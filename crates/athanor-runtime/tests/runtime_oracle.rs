use athanor_ir::arena::{ARENA_ALIGN, RegionId};
use athanor_ir::model::{ArchitectureKind, GgufMetaValue, LayerKind, ModelConfig};
use athanor_ir::plan::{BatchLadder, ContextBucket, build_decode_plan};
use athanor_ir::vram::{HardwareProbe, SyntheticHardwareProbe};
use athanor_quant::blocks::{
    quantize_row_iq4ks, quantize_row_nvfp4_gguf, quantize_row_q4k, quantize_row_q8_0,
};
use athanor_quant::checkpoint::{GgmlType, GgufArchive, write_gguf_file_with_arrays};
use athanor_sched::moe_policy::{EmpiricalGatePolicy, MoEDispatchPolicy, ResidencyTier};
use athanor_verify::parity::LayerTap;
use athanor_runtime::arena::AlignedHostArena;
use athanor_runtime::backend::{
    CudaGraphBackend, DecodeBackend, StepArgs, f32_slice_to_bf16_bytes, f32_slice_to_f16_bytes,
};
use athanor_runtime::engine::{write_synthetic_gguf, write_synthetic_safetensors_dir};
use athanor_runtime::hybrid_state::{
    CONV_TAP_WIDTH, GdnReplayRecords, HybridStatePool, ReplaySsm, StateSectionKind,
    StateSectionTable,
};
use athanor_runtime::moe_residency::{
    MoeResidencyPool, NgramBacking, NgramCacheSlot, NgramStore, SeqCell,
};
use athanor_runtime::overlap::{
    CausalDagMockBackend, CpuSyncOverlapBackend, OverlapBackend, StepRing, StreamKind,
};
use athanor_runtime::{LoadedModel, RuntimeError, TraceRecorder};
use half::f16;
use std::fs::{self, File};
use std::io::Write;
use std::mem::{align_of, size_of};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "athanor_runtime_{tag}_{}_{}",
            std::process::id(),
            id
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path); // ignore: best-effort cleanup of temp test directory
    }
}

fn lcg_f32_vec(len: usize, seed: u64, scale: f32, bias: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 32) as u32) as f32 / (u32::MAX as f32);
        out.push(bias + (u * 2.0 - 1.0) * scale);
    }
    out
}

#[test]
fn oracle_replay_ssm_fold_vs_sequential() {
    let qk_heads = 2usize;
    let value_heads = 4usize;
    let state_dim = 8usize;
    let max_window = 16usize;
    let conv_ch = (2 * qk_heads + value_heads) * state_dim;
    let conv_len = conv_ch * CONV_TAP_WIDTH;
    let s_len = value_heads * state_dim * state_dim;

    let mut ssm = ReplaySsm::new(qk_heads, value_heads, state_dim, max_window).unwrap();
    let mut records = GdnReplayRecords::new(qk_heads, value_heads, state_dim, max_window).unwrap();

    let s_init = lcg_f32_vec(s_len, 101, 0.25, 0.0);
    let conv_init = lcg_f32_vec(conv_len, 102, 0.5, 0.0);

    // 1. Speculative verify keeps pre-step S and conv immutable.
    let steps = 5usize;
    let taps = lcg_f32_vec(steps * conv_ch, 103, 0.4, 0.0);
    let qs = lcg_f32_vec(steps * qk_heads * state_dim, 104, 0.8, 0.0);
    let ks = lcg_f32_vec(steps * qk_heads * state_dim, 105, 0.8, 0.0);
    let vs = lcg_f32_vec(steps * value_heads * state_dim, 106, 0.6, 0.0);
    let betas = lcg_f32_vec(steps * value_heads, 107, 0.2, 0.5);
    let alphas = lcg_f32_vec(steps * value_heads, 108, 0.15, 0.8);
    let mut y_out = vec![0.0f32; steps * value_heads * state_dim];

    let s_snapshot = s_init.clone();
    let conv_snapshot = conv_init.clone();
    ssm.verify_speculative_window(
        &s_init,
        &conv_init,
        &taps,
        &qs,
        &ks,
        &vs,
        &betas,
        &alphas,
        steps,
        &mut y_out,
        &mut records,
    )
    .unwrap();
    assert_eq!(s_init, s_snapshot);
    assert_eq!(conv_init, conv_snapshot);
    assert_eq!(records.len(), steps);

    // 2. commit == 0 O(1) zero-write rollback.
    let mut s_rb = s_init.clone();
    let mut conv_rb = conv_init.clone();
    let rb_out = ssm
        .fold_window_inplace(&mut s_rb, &mut conv_rb, &records, 0)
        .unwrap();
    assert_eq!(rb_out.s_writes, 0);
    assert_eq!(rb_out.conv_writes, 0);
    assert_eq!(s_rb, s_init);
    assert_eq!(conv_rb, conv_init);

    // 3. COW src != dst and in-place fold parity across commit = 1, 2, 3, 5 (covering 3-tap publish_conv).
    for commit in [1usize, 2, 3, 5] {
        let mut s_seq = vec![0.0f32; s_len];
        let mut conv_seq = vec![0.0f32; conv_len];
        ssm.sequential_reference_fold(&s_init, &mut s_seq, &conv_init, &mut conv_seq, &records, commit)
            .unwrap();

        let mut s_cow = vec![99.0f32; s_len];
        let mut conv_cow = vec![99.0f32; conv_len];
        let cow_stats = ssm
            .fold_window_cow(
                &s_init,
                &mut s_cow,
                &conv_init,
                &mut conv_cow,
                &records,
                commit,
            )
            .unwrap();
        assert!(!cow_stats.used_sequential_fallback);
        assert_eq!(s_init, s_snapshot);
        assert_eq!(conv_init, conv_snapshot);
        assert_eq!(conv_cow, conv_seq);
        for (i, (&got, &want)) in s_cow.iter().zip(&s_seq).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "COW fold mismatch commit={commit} idx={i}: got={got} want={want}"
            );
        }

        let mut s_inp = s_init.clone();
        let mut conv_inp = conv_init.clone();
        ssm.fold_window_inplace(&mut s_inp, &mut conv_inp, &records, commit)
            .unwrap();
        assert_eq!(conv_inp, conv_seq);
        for (i, (&got, &want)) in s_inp.iter().zip(&s_seq).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "inplace fold mismatch commit={commit} idx={i}: got={got} want={want}"
            );
        }
    }

    // 4. < FLT_MIN underflow sequential fallback (0.001^16 < f32::MIN_POSITIVE).
    let mut underflow_rec =
        GdnReplayRecords::new(qk_heads, value_heads, state_dim, max_window).unwrap();
    let u_steps = 16usize;
    for t in 0..u_steps {
        let tap = lcg_f32_vec(conv_ch, 200 + t as u64, 0.2, 0.0);
        let key = lcg_f32_vec(qk_heads * state_dim, 300 + t as u64, 1.0, 0.0);
        let delta = lcg_f32_vec(value_heads * state_dim, 400 + t as u64, 0.3, 0.0);
        let alpha = vec![0.001f32; value_heads];
        underflow_rec.push_step(&tap, &key, &delta, &alpha).unwrap();
    }
    let mut s_uf_seq = vec![0.0f32; s_len];
    let mut conv_uf_seq = vec![0.0f32; conv_len];
    ssm.sequential_reference_fold(
        &s_init,
        &mut s_uf_seq,
        &conv_init,
        &mut conv_uf_seq,
        &underflow_rec,
        u_steps,
    )
    .unwrap();

    let mut s_uf_fold = vec![0.0f32; s_len];
    let mut conv_uf_fold = vec![0.0f32; conv_len];
    let uf_stats = ssm
        .fold_window_cow(
            &s_init,
            &mut s_uf_fold,
            &conv_init,
            &mut conv_uf_fold,
            &underflow_rec,
            u_steps,
        )
        .unwrap();
    assert!(uf_stats.used_sequential_fallback);
    assert_eq!(conv_uf_fold, conv_uf_seq);
    for (i, (&got, &want)) in s_uf_fold.iter().zip(&s_uf_seq).enumerate() {
        assert!(
            (got - want).abs() < 1e-6,
            "FLT_MIN fallback mismatch at {i}: got={got} want={want}"
        );
    }

    // 5. HybridStatePool COW clone_slot + fold_pool_slot + StateSectionTable accounting.
    let cfg = ModelConfig::tiny_hybrid_gdn();
    let section_table = StateSectionTable::from_model_config(&cfg, 64, 8);
    assert!(section_table.shareable_bytes() > 0);
    assert!(section_table.clone_bytes() > 0);
    assert_eq!(
        section_table.get("kv_pages").unwrap().kind,
        StateSectionKind::Shareable
    );
    assert_eq!(
        section_table.get("layer.0.gdn_s").unwrap().kind,
        StateSectionKind::Clone
    );

    let mut pool = HybridStatePool::new(&cfg, 4, 64, 16).unwrap();
    let kv_dim = (cfg.num_kv_heads * cfg.head_dim) as usize;
    let k0 = lcg_f32_vec(kv_dim, 501, 1.0, 0.0);
    let v0 = lcg_f32_vec(kv_dim, 502, 1.0, 0.0);
    pool.write_kv(0, 0, 0, &k0, &v0).unwrap();
    pool.clone_slot(0, 1).unwrap();
    let k1 = lcg_f32_vec(kv_dim, 503, 1.0, 0.0);
    let v1 = lcg_f32_vec(kv_dim, 504, 1.0, 0.0);
    pool.write_kv(1, 0, 1, &k1, &v1).unwrap();
    // Slot 0 page remains unaltered after slot 1 COW append.
    assert_ne!(pool.slot_page_ids(0).unwrap(), pool.slot_page_ids(1).unwrap());

    // Exercise fold_pool_slot on HybridStatePool for both COW (0 -> 2) and in-place (2 -> 2).
    let gdn_shape = pool.gdn_shapes()[0];
    let mut p_ssm = ReplaySsm::new(
        gdn_shape.qk_heads,
        gdn_shape.value_heads,
        gdn_shape.state_dim,
        8,
    )
    .unwrap();
    let mut p_rec = GdnReplayRecords::new(
        gdn_shape.qk_heads,
        gdn_shape.value_heads,
        gdn_shape.state_dim,
        8,
    )
    .unwrap();
    for t in 0..3u64 {
        let tap = lcg_f32_vec(gdn_shape.conv_channels, 600 + t, 0.2, 0.0);
        let key = lcg_f32_vec(gdn_shape.qk_heads * gdn_shape.state_dim, 610 + t, 0.9, 0.0);
        let delta = lcg_f32_vec(gdn_shape.value_heads * gdn_shape.state_dim, 620 + t, 0.3, 0.0);
        let alpha = vec![0.85f32; gdn_shape.value_heads];
        p_rec.push_step(&tap, &key, &delta, &alpha).unwrap();
    }
    let cow_pool_res = p_ssm
        .fold_pool_slot(&mut pool, 0, 0, 2, &p_rec, 2)
        .unwrap();
    assert_eq!(cow_pool_res.s_writes, gdn_shape.s_elems);
    let (conv2_after, s2_after) = pool.gdn_state_slices(2, 0).unwrap();
    assert!(s2_after.iter().any(|&v| v != 0.0));
    assert!(conv2_after.iter().any(|&v| v != 0.0));
    let (_, s0_still_zero) = pool.gdn_state_slices(0, 0).unwrap();
    assert!(s0_still_zero.iter().all(|&v| v == 0.0));
    let inp_pool_res = p_ssm
        .fold_pool_slot(&mut pool, 0, 2, 2, &p_rec, 0)
        .unwrap();
    assert_eq!(inp_pool_res.s_writes, 0);
}

#[test]
fn oracle_overlap_causal_dag() {
    let mut ring = StepRing::new(CausalDagMockBackend::new());
    ring.backend_mut()
        .mark_sequence_allocated(StreamKind::Meta, 0, 0);
    ring.backend_mut()
        .mark_sequence_allocated(StreamKind::Meta, 1, 1);

    for step in 0..8u64 {
        let eos_seq0 = step == 3;
        let seq_slot = if step <= 3 { 0 } else { 1 };
        ring.run_overlapped_step(step, seq_slot, eos_seq0).unwrap();
        if step == 5 {
            ring.backend_mut()
                .mark_sequence_allocated(StreamKind::Meta, StepRing::<CausalDagMockBackend>::ring_slot(step), 0);
        }
    }
    ring.run_overlapped_step(8, 0, true).unwrap();
    ring.backend().verify_no_hazards().unwrap();

    // Verify CpuSyncOverlapBackend handles same double-buffered schedule.
    let mut cpu_ring = StepRing::new(CpuSyncOverlapBackend::new());
    for step in 0..4u64 {
        cpu_ring.run_overlapped_step(step, 0, step == 3).unwrap();
    }
    assert!(cpu_ring.backend().completed_ops() >= 12);

    // Adversarial: unsynchronized cross-stream write/read hazard must be caught.
    let mut bad_dag = CausalDagMockBackend::new();
    let n0 = bad_dag
        .submit_kernel(StreamKind::Compute, 0, "write_logits", &[], &["ring[0].logits"])
        .unwrap();
    let n1 = bad_dag
        .submit_transfer(0, "unsync_d2h", &["ring[0].logits"], &["host[0].logits"])
        .unwrap();
    assert!(!bad_dag.is_happens_before(n0, n1));
    assert!(matches!(
        bad_dag.verify_no_hazards(),
        Err(RuntimeError::CausalHazard(_))
    ));

    // Adversarial: EOS double-free without intervening sequence allocation must be caught.
    let mut dbl_free = CausalDagMockBackend::new();
    dbl_free
        .submit_eos_free(StreamKind::Meta, 0, 2, &[])
        .unwrap();
    dbl_free
        .submit_eos_free(StreamKind::Meta, 1, 2, &[])
        .unwrap();
    assert!(matches!(
        dbl_free.verify_no_hazards(),
        Err(RuntimeError::CausalHazard(_))
    ));
}

#[test]
fn oracle_ngram_store_clock_eviction() {
    assert_eq!(size_of::<NgramCacheSlot>(), 96);
    assert_eq!(size_of::<SeqCell>(), 64);
    assert_eq!(align_of::<SeqCell>(), 64);

    let row_bytes = 32usize;
    let num_rows = 64u64;
    let mut backing_bytes = vec![0u8; (num_rows as usize) * row_bytes];
    for r in 0..num_rows {
        let off = (r as usize) * row_bytes;
        backing_bytes[off..off + 8]
            .copy_from_slice(&(r.wrapping_mul(0x1111_2222_3333_4444).wrapping_add(7)).to_le_bytes());
        backing_bytes[off + 8..off + 16].copy_from_slice(&r.to_le_bytes());
    }

    // 1. Disk pread backing + CLOCK eviction + backward-shift deletion.
    let dir = TempDir::new("ngram_pread");
    let path = dir.path.join("ngram.bin");
    {
        let mut f = File::create(&path).unwrap();
        f.write_all(&backing_bytes).unwrap();
        f.flush().unwrap();
    }
    let file = File::open(&path).unwrap();
    let file_len = backing_bytes.len() as u64;
    let mut store = NgramStore::with_max_resident(
        16,
        8,
        NgramBacking::DiskFile {
            file,
            file_len,
            row_bytes,
        },
    )
    .unwrap();

    let tokens = [10u32, 20, 30, 40, 20, 30, 55, 77];
    let mut pairs = vec![[0u64; 2]; tokens.len()];
    store.ngram_row_ids(&tokens, &mut pairs).unwrap();
    assert_eq!(pairs[2][0], pairs[5][0]); // repeated 2-gram (20, 30)

    let mut dst = vec![0u8; row_bytes];
    for r in 0..24u64 {
        let hit = store.get_or_load_row(r, &mut dst).unwrap();
        assert!(!hit);
        assert_eq!(
            &dst[..row_bytes],
            &backing_bytes[(r as usize) * row_bytes..((r as usize) + 1) * row_bytes]
        );
        store.verify_probe_invariants().unwrap();
    }
    assert_eq!(store.len(), 8);
    assert!(store.evictions() >= 16);

    // Hit on resident rows keeps clock_ref set and survives eviction ahead of unreferenced rows.
    let resident_ids: Vec<u64> = (16..24u64).filter(|&r| store.contains(r)).collect();
    assert!(!resident_ids.is_empty());
    let pinned_row = resident_ids[0];
    assert!(store.get_or_load_row(pinned_row, &mut dst).unwrap());

    // Delete every other resident row explicitly and verify backward-shift probe chain integrity.
    for &r in resident_ids.iter().skip(1).step_by(2) {
        assert!(store.delete(r));
        assert!(!store.contains(r));
        store.verify_probe_invariants().unwrap();
    }

    // 2. In-memory backing + MoeResidencyPool zero-D2H elastic vacate.
    let mut mem_store = NgramStore::new(
        16,
        NgramBacking::InMemory {
            data: backing_bytes.clone(),
            row_bytes,
        },
    )
    .unwrap();
    assert!(!mem_store.get_or_load_row(3, &mut dst).unwrap());
    assert!(mem_store.get_or_load_row(3, &mut dst).unwrap());
    assert_eq!(mem_store.cache_hits(), 1);

    let backing_tiers = vec![
        ResidencyTier::HostPinned(0),
        ResidencyTier::HostPinned(1),
        ResidencyTier::HostLocked(0),
        ResidencyTier::NvmeCold {
            file_id: 0,
            byte_offset: 0,
            len: 4096,
        },
    ];
    let initial_tiers = vec![
        ResidencyTier::VramRegular(0),
        ResidencyTier::VramElastic(0),
        ResidencyTier::HostLocked(0),
        ResidencyTier::NvmeCold {
            file_id: 0,
            byte_offset: 0,
            len: 4096,
        },
    ];
    let mut res_pool = MoeResidencyPool::new(backing_tiers, initial_tiers, 2, 4).unwrap();
    let vacated = res_pool.vacate_elastic(1).unwrap();
    assert_eq!(vacated, ResidencyTier::HostPinned(1));
    assert_eq!(res_pool.stats().zero_d2h_vacates, 1);
    assert_eq!(res_pool.stats().d2h_copies, 0);

    let mut gate = EmpiricalGatePolicy::new();
    for _ in 0..8 {
        gate.record_step_observation(&[3], 10_000);
    }
    let promoted_slot = res_pool.promote_to_elastic(1).unwrap();
    assert!(promoted_slot < 2);
    let swapped = res_pool.apply_policy_swap(&mut gate).unwrap();
    assert_eq!(swapped, Some((3, 1)));
    assert_eq!(res_pool.stats().d2h_copies, 0);
}

#[test]
fn oracle_tiny_gguf_and_safetensors_end_to_end_parity() {
    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();
    let dir = TempDir::new("tiny_parity");

    let configs = [
        ("dense", ModelConfig::tiny_dense()),
        ("moe", ModelConfig::tiny_moe()),
        ("gdn", ModelConfig::tiny_hybrid_gdn()),
    ];

    for (tag, cfg) in configs {
        let gguf_path = dir.path.join(format!("{tag}.gguf"));
        let st_dir = dir.path.join(format!("{tag}_st"));
        write_synthetic_gguf(&gguf_path, &cfg, 0xBEEF_1234).unwrap();
        write_synthetic_safetensors_dir(&st_dir, &cfg, 0xBEEF_1234).unwrap();

        let mut m_gguf = LoadedModel::open_path(&gguf_path, &hw).unwrap();
        let mut m_st = LoadedModel::open_path(&st_dir, &hw).unwrap();

        assert_eq!(m_gguf.config().arch, cfg.arch);
        assert_eq!(m_st.config().arch, cfg.arch);

        let prompt = [1u32, 7, 19, 42, 99, 128];
        let p_g = m_gguf.prefill(0, &prompt).unwrap();
        let p_s = m_st.prefill(0, &prompt).unwrap();
        assert_eq!(p_g.next_token, p_s.next_token, "{tag} prefill token mismatch");

        let mut max_diff = 0.0f32;
        for (&a, &b) in p_g.logits.iter().zip(&p_s.logits) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(max_diff < 1e-5, "{tag} prefill max_diff={max_diff}");

        let mut tok_g = p_g.next_token;
        let mut tok_s = p_s.next_token;
        for step in 0..6 {
            let sg = m_gguf.decode_step(0, tok_g).unwrap();
            let ss = m_st.decode_step(0, tok_s).unwrap();
            assert_eq!(
                sg.next_token, ss.next_token,
                "{tag} decode step {step} token mismatch"
            );
            let mut step_diff = 0.0f32;
            for (&a, &b) in sg.logits.iter().zip(&ss.logits) {
                step_diff = step_diff.max((a - b).abs());
            }
            assert!(
                step_diff < 1e-5,
                "{tag} decode step {step} max_diff={step_diff}"
            );
            tok_g = sg.next_token;
            tok_s = ss.next_token;
        }

        // Verify hidden_states(&tokens) does not mutate decode KV/GDN state.
        let pre_len = m_gguf.sequence_len(0).unwrap();
        let hs = m_gguf.hidden_states(&[1, 5, 9]).unwrap();
        assert_eq!(hs.len(), 3 * cfg.hidden_size as usize);
        assert_eq!(m_gguf.sequence_len(0).unwrap(), pre_len);

        let after_hs = m_gguf.decode_step(0, tok_g).unwrap();
        let baseline_next = m_st.decode_step(0, tok_s).unwrap();
        assert_eq!(after_hs.next_token, baseline_next.next_token);
        for (&a, &b) in after_hs.logits.iter().zip(&baseline_next.logits) {
            assert!((a - b).abs() < 1e-5);
        }

        // Verify LayerTap fires when installed.
        let tap = Arc::new(LayerTap::new());
        let tap_hits = Arc::new(AtomicUsize::new(0));
        let tap_hits_cb = Arc::clone(&tap_hits);
        let guard = tap.install(Arc::new(move |_name, vec_out| {
            assert!(!vec_out.is_empty());
            tap_hits_cb.fetch_add(1, Ordering::Relaxed);
        }));
        m_gguf.set_layer_tap(Some(Arc::clone(&tap)));
        let tapped_res = m_gguf.decode_step(0, after_hs.next_token).unwrap();
        assert!(tapped_res.logits.iter().all(|v| v.is_finite()));
        assert!(tap_hits.load(Ordering::Relaxed) >= cfg.num_layers as usize);
        drop(guard);
        assert!(!tap.is_enabled());

        // Verify reset_sequence restores bit-exact initial decode behavior and cache_probe works on >= 64 tokens.
        m_gguf.reset_sequence(0).unwrap();
        assert_eq!(m_gguf.sequence_len(0).unwrap(), 0);
        let p_g_replay = m_gguf.prefill(0, &prompt).unwrap();
        assert_eq!(p_g_replay.next_token, p_g.next_token);
        assert_eq!(p_g_replay.logits, p_g.logits);

        let long_prompt: Vec<u32> = (0..70u32).map(|i| (i * 3 + 1) % 256).collect();
        let long_res = m_gguf.prefill(1, &long_prompt).unwrap();
        assert!(long_res.logits.iter().all(|v| v.is_finite()));
        assert_eq!(m_gguf.cache_probe(&long_prompt), 64);
        let unrelated: Vec<u32> = (0..70u32).map(|i| (i * 5 + 200) % 256).collect();
        assert_eq!(m_gguf.cache_probe(&unrelated), 0);
    }

    // Verify 256-dim quantized GGUF formats (F16, BF16, Q8_0, Q4_K, Q6_K, IQ4_XS, NVFP4) load and step cleanly.
    let q_cfg = ModelConfig {
        arch: ArchitectureKind::DenseTransformer,
        model_type: "llama".into(),
        vocab_size: 256,
        hidden_size: 256,
        intermediate_size: 256,
        num_layers: 1,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: 64,
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        rope_neox: true,
        max_seq_len: 128,
        layer_kinds: vec![LayerKind::FullAttention],
        moe: None,
        tie_word_embeddings: false,
        bos_token_id: Some(1),
        eos_token_ids: vec![2],
        gdn_defaults: None,
        qwen4_hc: None,
        qsa: None,
        ple: None,
        ..ModelConfig::default()
    };
    let h = 256usize;
    let q_gguf = dir.path.join("quant_256.gguf");
    let emb_f32 = lcg_f32_vec(256 * h, 700, 0.1, 0.0);
    let q_w = lcg_f32_vec(h * h, 701, 0.1, 0.0);
    let k_w = lcg_f32_vec(128 * h, 702, 0.1, 0.0);
    let v_w = lcg_f32_vec(128 * h, 703, 0.1, 0.0);
    let o_w = lcg_f32_vec(h * h, 704, 0.1, 0.0);
    let gate_w = lcg_f32_vec(h * h, 705, 0.1, 0.0);
    let up_w = lcg_f32_vec(h * h, 706, 0.1, 0.0);
    let down_w = lcg_f32_vec(h * h, 707, 0.1, 0.0);
    let head_w = lcg_f32_vec(256 * h, 708, 0.1, 0.0);
    let norm_w = vec![1.0f32; h];

    let emb_f16 = f32_slice_to_f16_bytes(&emb_f32);
    let head_bf16 = f32_slice_to_bf16_bytes(&head_w);
    let q_q8: Vec<u8> = q_w
        .chunks_exact(h)
        .flat_map(|r| quantize_row_q8_0(r).unwrap())
        .flat_map(|b| [b.d.to_le_bytes().to_vec(), b.qs.iter().map(|&x| x as u8).collect()].concat())
        .collect();
    let k_q4k: Vec<u8> = k_w
        .chunks_exact(h)
        .flat_map(|r| quantize_row_q4k(r).unwrap())
        .flat_map(|b| {
            let mut v = Vec::with_capacity(144);
            v.extend_from_slice(&b.d.to_le_bytes());
            v.extend_from_slice(&b.dmin.to_le_bytes());
            v.extend_from_slice(&b.scales);
            v.extend_from_slice(&b.qs);
            v
        })
        .collect();
    let v_iq4: Vec<u8> = v_w
        .chunks_exact(h)
        .flat_map(|r| quantize_row_iq4ks(r).unwrap())
        .flat_map(|b| {
            let mut v = Vec::with_capacity(136);
            v.extend_from_slice(&b.d.to_le_bytes());
            v.extend_from_slice(&b.scales_h.to_le_bytes());
            v.extend_from_slice(&b.scales_l);
            v.extend_from_slice(&b.qs);
            v
        })
        .collect();
    let o_nvfp4: Vec<u8> = o_w
        .chunks_exact(h)
        .flat_map(|r| quantize_row_nvfp4_gguf(r).unwrap())
        .flat_map(|b| {
            let mut v = Vec::with_capacity(36);
            v.extend_from_slice(&b.d);
            v.extend_from_slice(&b.qs);
            v
        })
        .collect();
    let mut q6k_bytes = vec![0u8; h * 210];
    for row in 0..h {
        let d_bits = f16::from_f32(0.05).to_le_bytes();
        let off = row * 210;
        q6k_bytes[off + 192..off + 208].fill(1);
        q6k_bytes[off + 208..off + 210].copy_from_slice(&d_bits);
    }
    let up_f32: Vec<u8> = up_w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let down_bf16 = f32_slice_to_bf16_bytes(&down_w);
    let norm_f32: Vec<u8> = norm_w.iter().flat_map(|x| x.to_le_bytes()).collect();

    let q_kv = vec![
        ("general.architecture", GgufMetaValue::String("llama".into())),
        ("llama.embedding_length", GgufMetaValue::U32(256)),
        ("llama.block_count", GgufMetaValue::U32(1)),
        ("llama.attention.head_count", GgufMetaValue::U32(4)),
        ("llama.attention.head_count_kv", GgufMetaValue::U32(2)),
        ("llama.attention.key_length", GgufMetaValue::U32(64)),
        ("llama.feed_forward_length", GgufMetaValue::U32(256)),
        ("llama.vocab_size", GgufMetaValue::U32(256)),
        ("llama.context_length", GgufMetaValue::U32(128)),
    ];
    let q_tensors = vec![
        ("token_embd.weight", GgmlType::F16, &[256u64, 256][..], emb_f16.as_slice()),
        ("blk.0.attn_norm.weight", GgmlType::F32, &[256], norm_f32.as_slice()),
        ("blk.0.attn_q.weight", GgmlType::Q8_0, &[256, 256], q_q8.as_slice()),
        ("blk.0.attn_k.weight", GgmlType::Q4_K, &[256, 128], k_q4k.as_slice()),
        ("blk.0.attn_v.weight", GgmlType::IQ4_XS, &[256, 128], v_iq4.as_slice()),
        ("blk.0.attn_output.weight", GgmlType::NVFP4, &[256, 256], o_nvfp4.as_slice()),
        ("blk.0.ffn_norm.weight", GgmlType::F32, &[256], norm_f32.as_slice()),
        ("blk.0.ffn_gate.weight", GgmlType::Q6_K, &[256, 256], q6k_bytes.as_slice()),
        ("blk.0.ffn_up.weight", GgmlType::F32, &[256, 256], up_f32.as_slice()),
        ("blk.0.ffn_down.weight", GgmlType::BF16, &[256, 256], down_bf16.as_slice()),
        ("output_norm.weight", GgmlType::F32, &[256], norm_f32.as_slice()),
        ("output.weight", GgmlType::BF16, &[256, 256], head_bf16.as_slice()),
    ];
    write_gguf_file_with_arrays(&q_gguf, &q_kv, &[], &q_tensors).unwrap();
    let _ = gate_w;
    let q_archive = GgufArchive::open(&q_gguf).unwrap();
    let mut q_model = LoadedModel::load_from_source(&q_archive, Some(q_cfg.clone()), None, &hw).unwrap();
    let q_res = q_model.prefill(0, &[1, 9, 17]).unwrap();
    assert!(q_res.logits.iter().all(|v| v.is_finite()));
    let q_dec = q_model.decode_step(0, q_res.next_token).unwrap();
    assert!(q_dec.logits.iter().all(|v| v.is_finite()));

    // Verify AlignedHostArena 256-byte alignment and CudaGraphBackend topology checks on CPU.
    let plan = build_decode_plan(&q_cfg, 4, 8, 16);
    let mut arena = AlignedHostArena::from_layout(&plan.scratch_layout).unwrap();
    assert_eq!((arena.as_ptr() as usize) % ARENA_ALIGN, 0);
    arena
        .region_i32_mut(&plan.scratch_layout, plan.frame.input_ids)
        .unwrap()[0] = 42;
    assert_eq!(
        arena
            .region_i32(&plan.scratch_layout, plan.frame.input_ids)
            .unwrap()[0],
        42
    );
    assert!(matches!(
        arena.region_f32(&plan.scratch_layout, plan.frame.input_ids),
        Err(RuntimeError::Arena(_))
    ));
    assert!(matches!(
        arena.region_i32(&plan.scratch_layout, RegionId(9999)),
        Err(RuntimeError::Arena(_))
    ));
    let zero_arena = AlignedHostArena::new(0).unwrap();
    assert_eq!(zero_arena.byte_len(), ARENA_ALIGN);
    assert_eq!((zero_arena.as_ptr() as usize) % ARENA_ALIGN, 0);

    let mut cuda = CudaGraphBackend::new(8).unwrap();
    assert_eq!(cuda.backend_name(), "cuda-graph");
    assert_eq!(cuda.batch_ladder(), BatchLadder::build(8).as_slice());
    cuda.prepare_plan(&plan).unwrap();
    assert_eq!(cuda.prepared_signature(), Some(plan.topology_signature()));
    let cuda_args = StepArgs {
        batch_size: 2,
        bucket: ContextBucket::K2,
        slots: &[0, 1],
        reuse_device_loopback: false,
        host_input_ids: &[1, 2],
        host_positions: &[0, 0],
    };
    let mut cuda_out = [0i32; 2];
    assert!(matches!(
        cuda.step(&plan, &cuda_args, &mut cuda_out),
        Err(RuntimeError::CudaUnavailable(_))
    ));
}

#[test]
fn oracle_perfetto_trace_export() {
    let dir = TempDir::new("trace");
    let trace_path = dir.path.join("trace.perfetto.json");
    let hw = SyntheticHardwareProbe::with_single_card(0, 8, (0, 0))
        .probe()
        .unwrap();
    let mut model = LoadedModel::synthetic_tiny(ArchitectureKind::DenseTransformer, &hw).unwrap();

    model.record_trace_span(
        "runtime",
        "prefill",
        "cpu_main",
        100,
        240,
        serde_json::json!({"tokens": 4}),
    );
    model.trace_mut().record_gpu_stream_span(
        "compute_stream",
        "decode_graph_launch",
        350,
        85,
        serde_json::json!({"bucket": "K2", "batch": 1}),
    );
    assert_eq!(model.trace().event_count(), 2);
    model.export_trace(&trace_path).unwrap();

    let raw = fs::read_to_string(&trace_path).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let events = parsed["traceEvents"].as_array().unwrap();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0]["ph"], "X");
    assert_eq!(events[0]["cat"], "runtime");
    assert_eq!(events[0]["name"], "prefill");
    assert_eq!(events[0]["ts"], 100);
    assert_eq!(events[0]["dur"], 240);
    assert_eq!(events[1]["cat"], "gpu_stream");
    assert_eq!(events[1]["tid"], "compute_stream");

    let standalone = TraceRecorder::new();
    assert_eq!(standalone.event_count(), 0);
}

fn permute_neox_to_interleaved_head_rows(
    src_f32: &[f32],
    rows: usize,
    cols: usize,
    head_dim: usize,
) -> Vec<u8> {
    let pairs = head_dim / 2;
    let num_heads = rows / head_dim;
    let mut dst_f32 = vec![0.0f32; rows * cols];
    for h in 0..num_heads {
        let h_off = h * head_dim;
        for i in 0..pairs {
            let src0 = (h_off + i) * cols;
            let src1 = (h_off + pairs + i) * cols;
            let dst0 = (h_off + 2 * i) * cols;
            let dst1 = (h_off + 2 * i + 1) * cols;
            dst_f32[dst0..dst0 + cols].copy_from_slice(&src_f32[src0..src0 + cols]);
            dst_f32[dst1..dst1 + cols].copy_from_slice(&src_f32[src1..src1 + cols]);
        }
    }
    let mut bytes = Vec::with_capacity(dst_f32.len() * 4);
    for v in dst_f32 {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

#[test]
fn oracle_all_architecture_families_safetensors_and_gguf_parity() {
    use athanor_quant::checkpoint::TensorSource;

    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();
    let dir = TempDir::new("all_arch_parity");

    let families = [
        ("qwen3", ModelConfig::tiny_qwen3()),
        ("mistral", ModelConfig::tiny_mistral()),
        ("gemma2", ModelConfig::tiny_gemma2()),
        ("gemma3", ModelConfig::tiny_gemma3()),
        ("gemma4", ModelConfig::tiny_gemma4()),
        ("moe", ModelConfig::tiny_moe()),
    ];

    for (tag, cfg) in &families {
        let gguf_path = dir.path.join(format!("{tag}.gguf"));
        let st_dir = dir.path.join(format!("{tag}_st"));
        write_synthetic_gguf(&gguf_path, cfg, 0xCAFE_5A1E).unwrap();
        write_synthetic_safetensors_dir(&st_dir, cfg, 0xCAFE_5A1E).unwrap();

        let mut m_gguf = LoadedModel::open_path(&gguf_path, &hw).unwrap();
        let mut m_st = LoadedModel::open_path(&st_dir, &hw).unwrap();

        let prompt = [1u32, 7, 19, 42, 99];
        let p_g = m_gguf.prefill(0, &prompt).unwrap();
        let p_s = m_st.prefill(0, &prompt).unwrap();
        assert!(p_g.logits.iter().all(|v| v.is_finite()), "{tag} gguf prefill non-finite");
        assert!(p_s.logits.iter().all(|v| v.is_finite()), "{tag} st prefill non-finite");
        assert_eq!(p_g.next_token, p_s.next_token, "{tag} prefill token mismatch");

        let mut pre_diff = 0.0f32;
        for (&a, &b) in p_g.logits.iter().zip(&p_s.logits) {
            pre_diff = pre_diff.max((a - b).abs());
        }
        assert!(pre_diff < 1e-4, "{tag} prefill max_diff={pre_diff}");

        let mut tok_g = p_g.next_token;
        let mut tok_s = p_s.next_token;
        for step in 0..4 {
            let sg = m_gguf.decode_step(0, tok_g).unwrap();
            let ss = m_st.decode_step(0, tok_s).unwrap();
            assert!(sg.logits.iter().all(|v| v.is_finite()));
            assert!(ss.logits.iter().all(|v| v.is_finite()));
            assert_eq!(sg.next_token, ss.next_token, "{tag} decode step {step} token mismatch");

            let mut step_diff = 0.0f32;
            for (&a, &b) in sg.logits.iter().zip(&ss.logits) {
                step_diff = step_diff.max((a - b).abs());
            }
            assert!(step_diff < 1e-4, "{tag} decode step {step} max_diff={step_diff}");
            tok_g = sg.next_token;
            tok_s = ss.next_token;
        }
    }

    // Verify interleaved RoPE GGUF (rope_neox = false + per-head row permutation of Q/K weights)
    // matches un-permuted HF NeoX Safetensors checkpoint on tiny_mistral.
    let mistral_cfg = ModelConfig::tiny_mistral();
    let neox_gguf = dir.path.join("mistral.gguf");
    let st_mistral = dir.path.join("mistral_st");
    let inter_gguf = dir.path.join("mistral_interleaved.gguf");

    let archive = GgufArchive::open(&neox_gguf).unwrap();
    let mut kv_owned: Vec<(String, GgufMetaValue)> = archive
        .kv_metadata()
        .iter()
        .filter(|(k, _)| k.as_str() != "mistral.rope.neox")
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    kv_owned.push(("mistral.rope.neox".into(), GgufMetaValue::Bool(false)));
    let kv_refs: Vec<(&str, GgufMetaValue)> = kv_owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();

    let names = archive.tensor_names();
    let mut tensor_blobs: Vec<(String, GgmlType, Vec<u64>, Vec<u8>)> = Vec::with_capacity(names.len());
    for name in names {
        let meta = archive.tensor_meta(name).unwrap().clone();
        let raw = archive.tensor_bytes(name).unwrap().to_vec();
        let is_qk = (name.ends_with(".attn_q.weight") || name.ends_with(".attn_k.weight"))
            && meta.shape.len() == 2;
        let final_bytes = if is_qk {
            let cols = meta.shape[0] as usize;
            let rows = meta.shape[1] as usize;
            let f32_vals: Vec<f32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            permute_neox_to_interleaved_head_rows(
                &f32_vals,
                rows,
                cols,
                mistral_cfg.head_dim as usize,
            )
        } else {
            raw
        };
        tensor_blobs.push((
            name.to_string(),
            meta.ggml_type.unwrap_or(GgmlType::F32),
            meta.shape,
            final_bytes,
        ));
    }
    let entries: Vec<(&str, GgmlType, &[u64], &[u8])> = tensor_blobs
        .iter()
        .map(|(n, ty, sh, b)| (n.as_str(), *ty, sh.as_slice(), b.as_slice()))
        .collect();
    write_gguf_file_with_arrays(&inter_gguf, &kv_refs, &[], &entries).unwrap();

    let mut m_inter = LoadedModel::open_path(&inter_gguf, &hw).unwrap();
    let mut m_neox_st = LoadedModel::open_path(&st_mistral, &hw).unwrap();
    assert!(!m_inter.config().rope_neox);
    assert!(m_neox_st.config().rope_neox);

    let prompt = [1u32, 7, 19, 42, 99];
    let p_i = m_inter.prefill(0, &prompt).unwrap();
    let p_n = m_neox_st.prefill(0, &prompt).unwrap();
    assert_eq!(p_i.next_token, p_n.next_token, "interleaved RoPE prefill token mismatch");
    let pre_diff = p_i
        .logits
        .iter()
        .zip(&p_n.logits)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(pre_diff < 1e-4, "interleaved RoPE prefill max_diff={pre_diff}");

    let mut ti = p_i.next_token;
    let mut tn = p_n.next_token;
    for step in 0..4 {
        let si = m_inter.decode_step(0, ti).unwrap();
        let sn = m_neox_st.decode_step(0, tn).unwrap();
        assert_eq!(si.next_token, sn.next_token, "interleaved RoPE decode step {step} mismatch");
        let sdiff = si
            .logits
            .iter()
            .zip(&sn.logits)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(sdiff < 1e-4, "interleaved RoPE decode step {step} max_diff={sdiff}");
        ti = si.next_token;
        tn = sn.next_token;
    }
}
