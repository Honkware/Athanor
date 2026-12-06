use athanor_ir::quant::{DraftPlan, HarvestMode};
use athanor_sched::SchedError;
use athanor_sched::moe_policy::{
    BandwidthAnalyticPolicy, EmpiricalGatePolicy, ExpertLoad, GatePhase, HardwareBwProfile,
    MoEDispatchPolicy, ResidencyTier,
};
use athanor_sched::radix::{
    EDGE_CAP_TOKENS, FlightPolicy, FlightRole, KV_PAGE_TOKENS, NodeId, PageState,
    PhysicalPagePool, PrefixDigest, PrefixFlight, PrefixToken, RadixState, RetainedPayload,
};
use athanor_sched::spec::{
    CandidateSelector, DFlash2Drafter, DraftScratch, DraftSupport, Drafter, DrafterKind,
    GroupedDynamicCausalConv, SpeculativeVerifier, SplitMix64, SuffixSamDrafter,
    TOPK_EMPTY_SLOT, TrimmedMtpDrafter, VerifyContext, XPressRefiner, philox_gumbel,
};
use athanor_sched::voi::{StepUncertainty, VoiConfig, VoiController};

fn wrap_text(seq: &[u32]) -> Vec<PrefixToken> {
    seq.iter()
        .enumerate()
        .map(|(i, &id)| PrefixToken::text(id, i as u32))
        .collect()
}

fn make_tokens(seq_seed: u64, n_pages: usize, prefix: &[u32]) -> Vec<u32> {
    let page_toks = KV_PAGE_TOKENS as usize;
    let total = n_pages * page_toks;
    let mut out = Vec::with_capacity(total);
    let keep = prefix.len().min(total);
    out.extend_from_slice(&prefix[..keep]);
    let mut rng = SplitMix64(seq_seed ^ (n_pages as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    while out.len() < total {
        out.push((rng.next_u64() as u32) % 50_000 + 1);
    }
    out
}

fn naive_longest_common_page_prefix(entries: &[(Vec<u32>, bool)], query: &[u32]) -> usize {
    let page_toks = KV_PAGE_TOKENS as usize;
    let q_aligned = (query.len() / page_toks) * page_toks;
    let mut best = 0usize;
    for (seq, _) in entries {
        let lim = seq.len().min(q_aligned);
        let mut matched = 0usize;
        while matched + page_toks <= lim
            && seq[matched..matched + page_toks] == query[matched..matched + page_toks]
        {
            matched += page_toks;
        }
        if matched > best {
            best = matched;
        }
    }
    best
}

fn assert_pool_conservation(pool: &PhysicalPagePool, radix: &RadixState, total_pages: usize) {
    let c = pool.counts();
    assert_eq!(c.total, total_pages);
    assert_eq!(c.free + c.pending + c.written_idle + c.written_in_use, total_pages);
    assert_eq!(c.pending, 0);
    assert_eq!(radix.total_cached_pages(), c.written_idle + c.written_in_use);
}

#[test]
fn oracle_radix_conservation_and_lru_fuzz() {
    let pool_cap = 128usize;
    let mut pool = PhysicalPagePool::new(pool_cap);
    let mut radix = RadixState::new(256, false).unwrap();
    // Naive reference oracle: (sequence_tokens, pinned_in_tree)
    let mut oracle: Vec<(Vec<u32>, bool)> = Vec::new();
    let mut live_handles: Vec<(Vec<u32>, NodeId, bool)> = Vec::new();
    let mut stale_handles: Vec<NodeId> = Vec::new();
    let mut rng = SplitMix64(0x1234_5678_9abc_def0);

    let mut page_vocab: Vec<Vec<u32>> = Vec::new();
    for g in 0..16u32 {
        let mut p = Vec::with_capacity(KV_PAGE_TOKENS as usize);
        for k in 0..KV_PAGE_TOKENS {
            p.push(g * 1000 + k + 1);
        }
        page_vocab.push(p);
    }

    for step in 0..5_000u64 {
        let op = rng.next_u64() % 10;
        match op {
            0..=3 => {
                // Insert 1..=6 pages composed from page_vocab to trigger splits and shared prefixes.
                let n_pages = (rng.next_u64() % 6 + 1) as usize;
                let mut seq = Vec::with_capacity(n_pages * KV_PAGE_TOKENS as usize);
                let branch = if !oracle.is_empty() && rng.next_u64().is_multiple_of(2) {
                    let pick = (rng.next_u64() as usize) % oracle.len();
                    let take_pages = ((oracle[pick].0.len() / KV_PAGE_TOKENS as usize).min(n_pages))
                        .saturating_sub(1);
                    seq.extend_from_slice(&oracle[pick].0[..take_pages * KV_PAGE_TOKENS as usize]);
                    take_pages
                } else {
                    0
                };
                for _ in branch..n_pages {
                    let pg = &page_vocab[(rng.next_u64() as usize) % page_vocab.len()];
                    seq.extend_from_slice(pg);
                }

                let need_pages = seq.len() / KV_PAGE_TOKENS as usize;
                if pool.counts().free < need_pages {
                    radix.evict_pages(&mut pool, need_pages).unwrap();
                    oracle.retain(|(s, _)| radix.peek_prefix(&wrap_text(s)).matched_tokens == s.len());
                    live_handles.retain(|(_, id, pinned)| {
                        if !radix.is_node_alive(*id) {
                            assert!(!*pinned, "step {step} evicted pinned node during insert");
                            stale_handles.push(*id);
                            false
                        } else {
                            true
                        }
                    });
                }

                let pin = rng.next_u64().is_multiple_of(3);
                match radix.insert_text_tokens(&mut pool, &seq, RetainedPayload::KvPagesOnly, pin) {
                    Ok(res) => {
                        let expected_match = naive_longest_common_page_prefix(&oracle, &seq);
                        assert_eq!(
                            res.matched_tokens, expected_match,
                            "step {step} insert match mismatch"
                        );
                        if !oracle.iter().any(|(s, _)| s == &seq) {
                            oracle.push((seq.clone(), pin));
                        } else if pin
                            && let Some(entry) = oracle.iter_mut().find(|(s, _)| s == &seq)
                        {
                            entry.1 = true;
                        }
                        if pin {
                            live_handles.push((seq, res.node, true));
                        } else if !live_handles.iter().any(|(s, _, _)| s == &seq) {
                            live_handles.push((seq, res.node, false));
                        }
                    }
                    Err(SchedError::OutOfPages(_)) => {
                        assert!(pool.counts().free < need_pages);
                    }
                    Err(e) => panic!("unexpected insert error at step {step}: {e}"),
                }
            }
            4..=5 => {
                // Match prefix against both RadixState and naive oracle.
                let query = if !oracle.is_empty() && !rng.next_u64().is_multiple_of(4) {
                    let pick = (rng.next_u64() as usize) % oracle.len();
                    let mut q = oracle[pick].0.clone();
                    if rng.next_u64().is_multiple_of(3) {
                        q.extend_from_slice(&page_vocab[0]);
                    }
                    q
                } else {
                    make_tokens(step, 3, &[])
                };
                let got = radix.match_text_tokens(&query);
                let want = naive_longest_common_page_prefix(&oracle, &query);
                assert_eq!(got.matched_tokens, want, "step {step} match_prefix mismatch");
            }
            6 => {
                // Pin or unpin an existing handle, verifying generation safety on stale IDs.
                if !live_handles.is_empty() {
                    let idx = (rng.next_u64() as usize) % live_handles.len();
                    let (seq, id, is_pinned) = live_handles[idx].clone();
                    if is_pinned {
                        radix.unpin(&mut pool, id).unwrap();
                        live_handles[idx].2 = false;
                        if let Some(entry) = oracle.iter_mut().find(|(s, _)| s == &seq) {
                            let still_pinned =
                                live_handles.iter().any(|(ls, _, lp)| ls == &seq && *lp);
                            entry.1 = still_pinned;
                        }
                    } else if radix.is_node_alive(id) {
                        if radix.pin(&mut pool, id).is_ok() {
                            live_handles[idx].2 = true;
                            if let Some(entry) = oracle.iter_mut().find(|(s, _)| s == &seq) {
                                entry.1 = true;
                            }
                        }
                    } else {
                        stale_handles.push(id);
                        live_handles.swap_remove(idx);
                    }
                }
            }
            7 => {
                // Verify stale NodeId always fails with InvalidNodeId.
                if let Some(&stale) = stale_handles.last() {
                    let err = radix.pin(&mut pool, stale).unwrap_err();
                    assert!(matches!(err, SchedError::InvalidNodeId { .. }));
                }
            }
            8..=9 => {
                // Evict 1..=4 pages and verify no pinned sequence is evicted.
                let target = (rng.next_u64() % 4 + 1) as usize;
                let _evicted = radix.evict_pages(&mut pool, target).unwrap();
                oracle.retain(|(seq, pinned)| {
                    let present = radix.peek_prefix(&wrap_text(seq)).matched_tokens == seq.len();
                    if *pinned {
                        assert!(present, "step {step} evicted a pinned sequence!");
                    }
                    present
                });
                let mut idx = 0usize;
                while idx < live_handles.len() {
                    if !radix.is_node_alive(live_handles[idx].1) {
                        assert!(!live_handles[idx].2, "step {step} evicted a pinned node!");
                        stale_handles.push(live_handles[idx].1);
                        live_handles.swap_remove(idx);
                    } else {
                        idx += 1;
                    }
                }
            }
            _ => unreachable!(),
        }
        assert_pool_conservation(&pool, &radix, pool_cap);
    }

    // Independent naive Vec<(Vec<u32>, bool)> LRU oracle parity (500 seeded operations).
    let mut ind_pool = PhysicalPagePool::new(24);
    let mut ind_radix = RadixState::new(64, false).unwrap();
    let mut ind_oracle: Vec<(Vec<u32>, bool)> = Vec::new();
    let mut ind_nodes: Vec<(Vec<u32>, NodeId)> = Vec::new();
    let mut ind_rng = SplitMix64(0x9988_7766_5544_3322);
    for step in 0..500u64 {
        let action = ind_rng.next_u64() % 4;
        match action {
            0 => {
                // Insert unique 1-page sequence (distinct prefix -> distinct leaf).
                let seq = make_tokens(50_000 + step, 1, &[]);
                while ind_pool.counts().free < 1 {
                    let victim_pos = ind_oracle
                        .iter()
                        .position(|(_, pinned)| !*pinned)
                        .expect("at least one unpinned leaf when pool full");
                    let (v_seq, _) = ind_oracle.remove(victim_pos);
                    ind_nodes.retain(|(s, _)| s != &v_seq);
                    assert_eq!(ind_radix.evict_pages(&mut ind_pool, 1).unwrap(), 1);
                }
                let res = ind_radix
                    .insert_text_tokens(&mut ind_pool, &seq, RetainedPayload::KvPagesOnly, false)
                    .unwrap();
                ind_oracle.push((seq.clone(), false));
                ind_nodes.push((seq, res.node));
            }
            1 => {
                if !ind_oracle.is_empty() {
                    let pick = (ind_rng.next_u64() as usize) % ind_oracle.len();
                    let seq = ind_oracle[pick].0.clone();
                    let m = ind_radix.match_text_tokens(&seq);
                    assert_eq!(m.matched_tokens, 64);
                    if !ind_oracle[pick].1 {
                        let item = ind_oracle.remove(pick);
                        ind_oracle.push(item);
                    }
                }
            }
            2 => {
                if !ind_oracle.is_empty() {
                    let pick = (ind_rng.next_u64() as usize) % ind_oracle.len();
                    let unpinned_count = ind_oracle.iter().filter(|(_, p)| !*p).count();
                    let (seq, pinned) = &mut ind_oracle[pick];
                    let id = ind_nodes.iter().find(|(s, _)| s == seq).unwrap().1;
                    if *pinned {
                        ind_radix.unpin(&mut ind_pool, id).unwrap();
                        *pinned = false;
                        let item = ind_oracle.remove(pick);
                        ind_oracle.push(item);
                    } else if unpinned_count > 1 {
                        ind_radix.pin(&mut ind_pool, id).unwrap();
                        *pinned = true;
                    }
                }
            }
            3 => {
                if let Some(vpos) = ind_oracle.iter().position(|(_, p)| !*p) {
                    let (v_seq, _) = ind_oracle.remove(vpos);
                    ind_nodes.retain(|(s, _)| s != &v_seq);
                    assert_eq!(ind_radix.evict_pages(&mut ind_pool, 1).unwrap(), 1);
                    assert_eq!(ind_radix.peek_prefix(&wrap_text(&v_seq)).matched_tokens, 0);
                }
            }
            _ => unreachable!(),
        }
        let expected_lru: Vec<NodeId> = ind_oracle
            .iter()
            .filter(|(_, pinned)| !*pinned)
            .map(|(s, _)| ind_nodes.iter().find(|(ns, _)| ns == s).unwrap().1)
            .collect();
        assert_eq!(ind_radix.lru_evictable_order(), expected_lru);
        assert_pool_conservation(&ind_pool, &ind_radix, 24);
    }

    // Verify O(1) LRU order strictly evicts oldest unpinned leaf first.
    let mut lru_pool = PhysicalPagePool::new(16);
    let mut lru_radix = RadixState::new(32, false).unwrap();
    let s1 = make_tokens(101, 1, &[]);
    let s2 = make_tokens(202, 1, &[]);
    let s3 = make_tokens(303, 1, &[]);
    let n1 = lru_radix
        .insert_text_tokens(&mut lru_pool, &s1, RetainedPayload::KvPagesOnly, false)
        .unwrap()
        .node;
    let n2 = lru_radix
        .insert_text_tokens(&mut lru_pool, &s2, RetainedPayload::KvPagesOnly, false)
        .unwrap()
        .node;
    let n3 = lru_radix
        .insert_text_tokens(&mut lru_pool, &s3, RetainedPayload::KvPagesOnly, false)
        .unwrap()
        .node;
    assert_eq!(lru_radix.lru_evictable_order(), vec![n1, n2, n3]);
    // Touch n1 via match_prefix -> moves n1 to MRU tail.
    assert_eq!(lru_radix.match_text_tokens(&s1).matched_tokens, 64);
    assert_eq!(lru_radix.lru_evictable_order(), vec![n2, n3, n1]);
    // Pin n2 -> removes n2 from evictable LRU list.
    lru_radix.pin(&mut lru_pool, n2).unwrap();
    assert_eq!(lru_radix.lru_evictable_order(), vec![n3, n1]);
    // Evicting 1 page must evict n3 (oldest unpinned), never n2 or n1.
    assert_eq!(lru_radix.evict_pages(&mut lru_pool, 1).unwrap(), 1);
    assert!(!lru_radix.is_node_alive(n3));
    assert!(lru_radix.is_node_alive(n2));
    assert!(lru_radix.is_node_alive(n1));

    // Verify page-aligned split_at and automatic sole-child merge when !gdn_resumable and sum <= 256.
    let mut m_pool = PhysicalPagePool::new(32);
    let mut m_radix = RadixState::new(32, false).unwrap();
    let base_seq = make_tokens(777, 4, &[]); // 256 tokens = EDGE_CAP_TOKENS
    let leaf_256 = m_radix
        .insert_text_tokens(&mut m_pool, &base_seq, RetainedPayload::KvPagesOnly, false)
        .unwrap()
        .node;
    assert!(matches!(
        m_radix.split_at(leaf_256, 65),
        Err(SchedError::UnalignedSplit { offset: 65, .. })
    ));
    let mut div_seq = base_seq[..128].to_vec();
    div_seq.extend_from_slice(&make_tokens(888, 2, &[]));
    let div_leaf = m_radix
        .insert_text_tokens(&mut m_pool, &div_seq, RetainedPayload::KvPagesOnly, false)
        .unwrap()
        .node;
    assert_eq!(m_radix.active_nodes(), 4); // root + parent(128) + leaf_256(128) + div_leaf(128)
    assert_eq!(m_radix.match_text_tokens(&div_seq).matched_tokens, 256);
    assert_eq!(m_radix.lru_evictable_order(), vec![leaf_256, div_leaf]);
    // Touch leaf_256 so div_leaf becomes LRU head, then evict div_leaf -> parent(128) + leaf_256(128) merge!
    assert_eq!(m_radix.match_text_tokens(&base_seq).matched_tokens, 256);
    assert_eq!(m_radix.evict_pages(&mut m_pool, 2).unwrap(), 2);
    assert!(!m_radix.is_node_alive(div_leaf));
    assert_eq!(m_radix.active_nodes(), 2); // root + merged 256-token node
    assert_eq!(m_radix.node_len(leaf_256).unwrap(), EDGE_CAP_TOKENS);

    // Verify hybrid GDN clamping and !parent.gdn_resumable merge prevention.
    let mut g_pool = PhysicalPagePool::new(32);
    let mut g_radix = RadixState::new(32, true).unwrap();
    let tail_pg = g_pool.alloc_pending().unwrap();
    g_pool.publish_written(tail_pg).unwrap();
    let g_prefix = make_tokens(999, 2, &[]);
    let ckpt_node = g_radix
        .insert_text_tokens(
            &mut g_pool,
            &g_prefix,
            RetainedPayload::HybridCheckpoint {
                state_slot: 3,
                tail_page: Some(tail_pg),
            },
            false,
        )
        .unwrap()
        .node;
    let mut g_child_a = g_prefix.clone();
    g_child_a.extend_from_slice(&make_tokens(1111, 2, &[]));
    let g_leaf_a = g_radix
        .insert_text_tokens(&mut g_pool, &g_child_a, RetainedPayload::KvPagesOnly, false)
        .unwrap()
        .node;
    // Extending without a new HybridCheckpoint must clamp match_prefix back to ckpt_node (128 tokens)!
    let m = g_radix.match_text_tokens(&g_child_a);
    assert_eq!(m.matched_tokens, 128);
    assert_eq!(m.matched_node, ckpt_node);
    assert_eq!(m.gdn_checkpoint_node, Some(ckpt_node));
    // Adding a divergent branch and evicting it must NOT merge g_leaf_a into ckpt_node (gdn_resumable).
    let mut g_child_b = g_prefix.clone();
    g_child_b.extend_from_slice(&make_tokens(2222, 1, &[]));
    let _g_leaf_b = g_radix
        .insert_text_tokens(&mut g_pool, &g_child_b, RetainedPayload::KvPagesOnly, false)
        .unwrap()
        .node;
    assert_eq!(g_radix.active_nodes(), 4);
    g_radix.pin(&mut g_pool, g_leaf_a).unwrap();
    assert_eq!(g_radix.evict_pages(&mut g_pool, 1).unwrap(), 1);
    g_radix.unpin(&mut g_pool, g_leaf_a).unwrap();
    assert_eq!(g_radix.active_nodes(), 3);
    assert!(g_radix.is_node_alive(ckpt_node));
    assert!(g_radix.is_node_alive(g_leaf_a));
    assert_eq!(g_radix.node_len(ckpt_node).unwrap(), 128);

    // Verify PrefixDigest sensitivity to 3D M-RoPE position and media digest.
    let t_text = PrefixToken::text(42, 0);
    let t_mrope = PrefixToken {
        token_id: 42,
        mrope_pos: [0, 1, 0],
        media_digest: None,
    };
    let t_media_zero = PrefixToken {
        token_id: 42,
        mrope_pos: [0, 1, 0],
        media_digest: Some([0, 0]),
    };
    let d_a = PrefixDigest::INIT.step(t_text.token_id, t_text.mrope_pos, t_text.media_digest);
    let d_b = PrefixDigest::INIT.step(t_mrope.token_id, t_mrope.mrope_pos, t_mrope.media_digest);
    let d_c = PrefixDigest::INIT.step(
        t_media_zero.token_id,
        t_media_zero.mrope_pos,
        t_media_zero.media_digest,
    );
    assert_ne!(d_a, d_b);
    assert_ne!(d_b, d_c);
    assert_ne!(d_a, d_c);

    // Verify transactional retain_pages_or_rollback atomicity on mid-slice failure.
    let mut r_pool = PhysicalPagePool::new(4);
    let p0 = r_pool.alloc_pending().unwrap();
    let p1 = r_pool.alloc_pending().unwrap();
    let p2_pending = r_pool.alloc_pending().unwrap();
    r_pool.publish_written(p0).unwrap();
    r_pool.publish_written_in_use(p1).unwrap();
    assert!(r_pool.retain_pages_or_rollback(&[p0, p1, p2_pending]).is_err());
    assert_eq!(r_pool.state(p0).unwrap(), PageState::WrittenNotInUse);
    assert_eq!(
        r_pool.state(p1).unwrap(),
        PageState::WrittenInUse { reader_count: 1 }
    );
    assert_eq!(r_pool.state(p2_pending).unwrap(), PageState::PendingWrite);

    // Verify PrefixFlight policies and leader-abort promotion to oldest follower.
    let mut flights = PrefixFlight::new();
    let ind1 = flights.register(d_a, 10, FlightPolicy::Independent);
    let ind2 = flights.register(d_a, 11, FlightPolicy::Independent);
    assert_eq!(ind1.role, FlightRole::Leader);
    assert_eq!(ind2.role, FlightRole::Leader);
    assert_ne!(ind1.flight_id, ind2.flight_id);
    assert_eq!(flights.publish_prefill(ind1.flight_id).unwrap(), Vec::<u64>::new());
    assert_eq!(flights.complete_request(ind2.flight_id).unwrap(), Vec::<u64>::new());

    let f_lead = flights.register(d_b, 100, FlightPolicy::UntilPrefillPublished);
    let f_old = flights.register(d_b, 101, FlightPolicy::UntilPrefillPublished);
    let f_new = flights.register(d_b, 102, FlightPolicy::UntilPrefillPublished);
    assert_eq!(f_lead.role, FlightRole::Leader);
    assert_eq!(
        f_old.role,
        FlightRole::Follower {
            leader_req_id: 100
        }
    );
    assert_eq!(f_old.flight_id, f_lead.flight_id);
    let promo = flights.abort(f_lead.flight_id, 100).unwrap().unwrap();
    assert_eq!(promo.new_leader_req_id, 101);
    assert_eq!(promo.waiting_followers, 1);
    let released = flights.publish_prefill(f_lead.flight_id).unwrap();
    assert_eq!(released, vec![102]);
    assert_eq!(f_new.req_id, 102);

    let c_lead = flights.register(d_c, 200, FlightPolicy::UntilRequestCompleted);
    let _c_fol = flights.register(d_c, 201, FlightPolicy::UntilRequestCompleted);
    assert!(flights.publish_prefill(c_lead.flight_id).unwrap().is_empty());
    assert_eq!(flights.complete_request(c_lead.flight_id).unwrap(), vec![201]);
}

fn tv_distance(empirical: &[usize], draws: usize, target: &[f32]) -> f64 {
    let mut tv = 0.0_f64;
    for (c, &p) in empirical.iter().zip(target.iter()) {
        let emp = (*c as f64) / (draws as f64);
        tv += (emp - p as f64).abs();
    }
    0.5 * tv
}

fn chi_squared(empirical: &[usize], draws: usize, target: &[f32]) -> f64 {
    let mut stat = 0.0_f64;
    for (&c, &p) in empirical.iter().zip(target.iter()) {
        let expected = (draws as f64) * (p as f64);
        let diff = (c as f64) - expected;
        stat += (diff * diff) / expected;
    }
    stat
}

#[test]
fn oracle_spec_greedy_and_stochastic_tv_parity() {
    // 1. Greedy verification parity.
    let target_greedy = vec![
        0.1, 0.7, 0.1, 0.1, // argmax 1
        0.05, 0.05, 0.8, 0.1, // argmax 2
        0.6, 0.2, 0.1, 0.1, // bonus argmax 0
    ];
    let o1 = SpeculativeVerifier::verify_greedy(&[1, 2], &target_greedy, 4).unwrap();
    assert_eq!(o1.accepted_count, 2);
    assert_eq!(o1.correction_token, 0);

    let o2 = SpeculativeVerifier::verify_greedy(&[1, 3], &target_greedy, 4).unwrap();
    assert_eq!(o2.accepted_count, 1);
    assert_eq!(o2.correction_token, 2);

    // 2. Stochastic TV fidelity (< 0.02 over 40,000 draws) across OneHot, Sparse, Dense, Dense+d2t, Gumbel+d2t.
    let draws = 40_000usize;
    let vocab = 6usize;
    let target_dist: Vec<f32> = vec![0.35, 0.25, 0.15, 0.12, 0.08, 0.05];
    let mut target_pair = Vec::with_capacity(2 * vocab);
    target_pair.extend_from_slice(&target_dist);
    target_pair.extend_from_slice(&target_dist);

    let mut scratch = DraftScratch::new();
    let mut rng = SplitMix64(0xfeed_face_cafe_beef);

    // 2a. OneHot
    let mut counts_onehot = vec![0usize; vocab];
    for i in 0..draws {
        let draft_tok = (i % vocab) as u32;
        let out = SpeculativeVerifier::verify_rejection(
            &[draft_tok],
            DraftSupport::OneHot,
            &target_pair,
            vocab,
            rng.next_u64(),
            &mut scratch,
        )
        .unwrap();
        let tok = if out.accepted_count == 1 {
            draft_tok
        } else {
            out.correction_token
        };
        counts_onehot[tok as usize] += 1;
    }
    let tv_oh = tv_distance(&counts_onehot, draws, &target_dist);
    let chi_oh = chi_squared(&counts_onehot, draws, &target_dist);
    assert!(tv_oh < 0.02, "OneHot TV {tv_oh} >= 0.02");
    assert!(chi_oh < 25.0, "OneHot chi2 {chi_oh} >= 25.0");

    // 2b. Sparse (partial support k=3 missing tokens 3, 4, 5)
    let sparse_ids = [0u32, 1, 2];
    let sparse_probs = [0.20_f32, 0.50, 0.30];
    let mut counts_sparse = vec![0usize; vocab];
    for _ in 0..draws {
        let u = rng.next_f64_unit();
        let draft_tok = if u < 0.20 {
            0
        } else if u < 0.70 {
            1
        } else {
            2
        };
        let out = SpeculativeVerifier::verify_rejection(
            &[draft_tok],
            DraftSupport::Sparse {
                ids: &sparse_ids,
                probs: &sparse_probs,
                k: 3,
            },
            &target_pair,
            vocab,
            rng.next_u64(),
            &mut scratch,
        )
        .unwrap();
        let tok = if out.accepted_count == 1 {
            draft_tok
        } else {
            out.correction_token
        };
        counts_sparse[tok as usize] += 1;
    }
    let tv_sp = tv_distance(&counts_sparse, draws, &target_dist);
    let chi_sp = chi_squared(&counts_sparse, draws, &target_dist);
    assert!(tv_sp < 0.02, "Sparse TV {tv_sp} >= 0.02");
    assert!(chi_sp < 25.0, "Sparse chi2 {chi_sp} >= 25.0");

    // 2c. Dense (without d2t)
    let dense_q: Vec<f32> = vec![0.10, 0.40, 0.20, 0.15, 0.10, 0.05];
    let mut counts_dense = vec![0usize; vocab];
    for _ in 0..draws {
        let mut u = rng.next_f64_unit();
        let mut draft_tok = (vocab - 1) as u32;
        for (v, &q) in dense_q.iter().enumerate() {
            if u < q as f64 {
                draft_tok = v as u32;
                break;
            }
            u -= q as f64;
        }
        let out = SpeculativeVerifier::verify_rejection(
            &[draft_tok],
            DraftSupport::Dense {
                probs: &dense_q,
                d2t: None,
            },
            &target_pair,
            vocab,
            rng.next_u64(),
            &mut scratch,
        )
        .unwrap();
        let tok = if out.accepted_count == 1 {
            draft_tok
        } else {
            out.correction_token
        };
        counts_dense[tok as usize] += 1;
    }
    let tv_dn = tv_distance(&counts_dense, draws, &target_dist);
    let chi_dn = chi_squared(&counts_dense, draws, &target_dist);
    assert!(tv_dn < 0.02, "Dense TV {tv_dn} >= 0.02");
    assert!(chi_dn < 25.0, "Dense chi2 {chi_dn} >= 25.0");

    // 2d. Dense with FR-Spec d2t (trimmed vocab [1, 3, 5] -> full vocab 0..6)
    let d2t = [1u32, 3, 5];
    let trim_q: Vec<f32> = vec![0.50, 0.30, 0.20];
    let mut counts_d2t_dense = vec![0usize; vocab];
    for _ in 0..draws {
        let u = rng.next_f64_unit();
        let draft_tok = if u < 0.50 {
            d2t[0]
        } else if u < 0.80 {
            d2t[1]
        } else {
            d2t[2]
        };
        let out = SpeculativeVerifier::verify_rejection(
            &[draft_tok],
            DraftSupport::Dense {
                probs: &trim_q,
                d2t: Some(&d2t),
            },
            &target_pair,
            vocab,
            rng.next_u64(),
            &mut scratch,
        )
        .unwrap();
        let tok = if out.accepted_count == 1 {
            draft_tok
        } else {
            out.correction_token
        };
        counts_d2t_dense[tok as usize] += 1;
    }
    let tv_d2t = tv_distance(&counts_d2t_dense, draws, &target_dist);
    let chi_d2t = chi_squared(&counts_d2t_dense, draws, &target_dist);
    assert!(tv_d2t < 0.02, "Dense+d2t TV {tv_d2t} >= 0.02");
    assert!(chi_d2t < 25.0, "Dense+d2t chi2 {chi_d2t} >= 25.0");

    // 2e. d2t-keyed GumbelCoupled vs target distribution
    let mut counts_gumbel = vec![0usize; vocab];
    let mut coupled_accepts = 0usize;
    let seed = 0x5555_aaaa_1111_9999;
    for i in 0..draws {
        let pos = 1000 + i as u64;
        // Draft picks using trimmed q and Philox keyed by canonical d2t[j].
        let mut best_j = 0usize;
        let mut best_sc = f64::NEG_INFINITY;
        for (j, &target_id) in d2t.iter().enumerate() {
            let sc = (trim_q[j] as f64).ln() + philox_gumbel(seed, pos, target_id);
            if sc > best_sc {
                best_sc = sc;
                best_j = j;
            }
        }
        let out = SpeculativeVerifier::verify_gumbel_coupled(
            &[best_j as u32],
            &target_pair,
            vocab,
            pos,
            seed,
            Some(&d2t),
        )
        .unwrap();
        let tok = if out.accepted_count == 1 {
            coupled_accepts += 1;
            d2t[best_j]
        } else {
            out.correction_token
        };
        counts_gumbel[tok as usize] += 1;
    }
    let tv_gc = tv_distance(&counts_gumbel, draws, &target_dist);
    let chi_gc = chi_squared(&counts_gumbel, draws, &target_dist);
    assert!(tv_gc < 0.02, "GumbelCoupled+d2t TV {tv_gc} >= 0.02");
    assert!(chi_gc < 25.0, "GumbelCoupled+d2t chi2 {chi_gc} >= 25.0");
    assert!(
        coupled_accepts as f64 / draws as f64 > 0.35,
        "expected strong coupled acceptance on d2t support, got {}",
        coupled_accepts as f64 / draws as f64
    );

    // 3. TOPK_EMPTY_SLOT NaN guard
    let nan_scores = [f32::NAN, 2.0, f32::INFINITY, -1.0, f32::NEG_INFINITY];
    let mut ids = [0u32; 4];
    let mut probs = [0.0f32; 4];
    let valid = CandidateSelector::select_topk_from_scores(&nan_scores, 4, &mut ids, &mut probs)
        .unwrap();
    assert_eq!(valid, 2);
    assert_eq!(ids, [1, 3, TOPK_EMPTY_SLOT, TOPK_EMPTY_SLOT]);
    assert!((probs[0] + probs[1] - 1.0).abs() < 1e-6);
    assert_eq!(probs[2], 0.0);
    assert_eq!(probs[3], 0.0);

    let all_nan = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let valid0 =
        CandidateSelector::select_topk_from_scores(&all_nan, 3, &mut ids[..3], &mut probs[..3])
            .unwrap();
    assert_eq!(valid0, 0);
    assert_eq!(&ids[..3], &[TOPK_EMPTY_SLOT; 3]);
    assert_eq!(&probs[..3], &[0.0; 3]);

    // 4. SuffixSamDrafter: <64 list -> >=64 hash promotion + hard on_rewind rebuild
    let mut sam = SuffixSamDrafter::new(256).unwrap();
    let mut seed_stream = Vec::new();
    for tok in 0..70u32 {
        seed_stream.push(1);
        seed_stream.push(tok + 10);
    }
    seed_stream.extend_from_slice(&[5, 6, 7, 8, 5, 6]);
    sam.on_accept(&seed_stream).unwrap();
    assert!((1..sam.state_count()).any(|s| sam.is_state_hashed(s)));
    let ctx = VerifyContext {
        prefix_tokens: &seed_stream,
        hidden_states: None,
        hidden_dim: 0,
        seed: 7,
        base_pos: 0,
        greedy: true,
    };
    let out = sam.draft(&ctx, 2, &mut scratch).unwrap();
    assert_eq!(out.kind, DrafterKind::SuffixSam);
    assert_eq!(out.tokens, &[7, 8]);
    // Hard shrink removes the [5, 6, 7, 8, 5, 6] tail and rebuilds SAM cleanly.
    sam.on_rewind(140).unwrap();
    let out_after = sam
        .draft(
            &VerifyContext {
                prefix_tokens: &[5, 6],
                hidden_states: None,
                hidden_dim: 0,
                seed: 7,
                base_pos: 0,
                greedy: true,
            },
            2,
            &mut scratch,
        )
        .unwrap();
    assert!(out_after.tokens.is_empty());

    // 5. DFlash2Drafter + GroupedDynamicCausalConv causality + HarvestMode + TrimmedMtpDrafter + VOI
    let d = 8usize;
    let conv = GroupedDynamicCausalConv::new(d, 3, 4, vec![0.1; (d / 4) * 3 * d]).unwrap();
    let in_a = vec![1.0_f32; 4 * d];
    let mut in_b = in_a.clone();
    for v in &mut in_b[3 * d..4 * d] {
        *v = -5.0; // perturb future position 3
    }
    let mut out_a = vec![0.0_f32; 4 * d];
    let mut out_b = vec![0.0_f32; 4 * d];
    conv.forward(&in_a, 4, &mut out_a).unwrap();
    conv.forward(&in_b, 4, &mut out_b).unwrap();
    assert_eq!(out_a[..3 * d], out_b[..3 * d]); // strictly causal on steps 0..3

    let sel = CandidateSelector::new(d, 16, 4, vec![], vec![0.2; 16 * d]).unwrap();
    let shifted_plan = DraftPlan {
        harvest_mode: HarvestMode::Shifted,
        tap_layer_ids: vec![0, 1],
        block_size: 4,
        conv_kernel_size: 3,
        conv_group_size: 4,
        xpress_rank: 4,
        xpress_passes: 4,
        vocab_trim_size: None,
    };
    let mut df_shifted = DFlash2Drafter::new(shifted_plan, conv, sel, vec![0.3; d]).unwrap();
    assert_eq!(df_shifted.harvest_mode(), HarvestMode::Shifted);
    // Shifted mode with explicit hidden states requires >= 2 rows.
    assert!(matches!(
        df_shifted.draft(
            &VerifyContext {
                prefix_tokens: &[1, 2],
                hidden_states: Some(&in_a[..d]),
                hidden_dim: d,
                seed: 1,
                base_pos: 0,
                greedy: true,
            },
            2,
            &mut scratch
        ),
        Err(SchedError::LengthMismatch { .. })
    ));

    // TrimmedMtpDrafter with d2t + GumbelCoupled
    let mut mtp = TrimmedMtpDrafter::new(
        6,
        vec![1, 3, 5],
        4,
        2,
        vec![0.4; 2 * 3 * 4],
        vec![0.1; 6 * 4],
        true,
    )
    .unwrap();
    let mtp_out = mtp
        .draft(
            &VerifyContext {
                prefix_tokens: &[1, 2],
                hidden_states: Some(&[0.5, -0.2, 0.3, 0.8]),
                hidden_dim: 4,
                seed: 99,
                base_pos: 17,
                greedy: false,
            },
            2,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(mtp_out.kind, DrafterKind::TrimmedMtp);
    assert_eq!(mtp_out.tokens.len(), 2);
    assert!(mtp_out.tokens.iter().all(|t| d2t.contains(t)));

    // VOI T > 0 exactness + cum_vt + ladder_vt + escalation
    let mut max_probs_t1 = Vec::new();
    let mut max_probs_t05 = Vec::new();
    let logits = [2.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0];
    VoiController::dflash2_sampled_max_probs(&logits, 3, 1.0, &mut max_probs_t1).unwrap();
    VoiController::dflash2_sampled_max_probs(&logits, 3, 0.5, &mut max_probs_t05).unwrap();
    assert!(max_probs_t05[0] > max_probs_t1[0]);
    assert!(max_probs_t05[1] > max_probs_t1[1]);

    let voi = VoiController::new(VoiConfig::default()).unwrap();
    let high_conf = vec![0.95_f32; 12];
    let calm = StepUncertainty {
        logit_entropy: 0.3,
        top1_top2_margin: 0.8,
        draft_accept_ema: 0.9,
        last_accepted: 5,
        hidden_norm_delta: 0.1,
    };
    let dec_calm = voi.decide(&calm, &high_conf);
    assert_eq!(dec_calm.precision_tier, 0);
    assert!(dec_calm.draft_block_b >= 10);
    assert!(voi.ladder().contains(&(dec_calm.verifier_lookahead as u32)));

    let panicked = StepUncertainty {
        logit_entropy: 5.5,
        top1_top2_margin: 0.01,
        draft_accept_ema: 0.1,
        last_accepted: 0,
        hidden_norm_delta: 4.0,
    };
    let dec_crit = voi.decide(&panicked, &high_conf);
    assert_eq!(dec_crit.precision_tier, 2);
    assert_eq!(dec_crit.draft_block_b, 1);
    assert_eq!(dec_crit.verifier_lookahead, 2);
}

#[test]
fn oracle_xpress_folded_vs_unfolded() {
    let d = 16usize;
    let rank = 256usize;
    let max_block = 6usize;
    let vocab = 32usize;

    let conv = GroupedDynamicCausalConv::new(d, 3, 4, vec![0.05; (d / 4) * 3 * d]).unwrap();
    let mut embeds = vec![0.0_f32; vocab * d];
    let mut rng = SplitMix64(0xdead_beef_0001_0002);
    for e in &mut embeds {
        *e = (rng.next_f64_unit() as f32) * 2.0 - 1.0;
    }
    let sel = CandidateSelector::new(d, vocab, 4, vec![], embeds).unwrap();
    let plan = DraftPlan {
        harvest_mode: HarvestMode::MaskFill,
        tap_layer_ids: vec![0, 1],
        block_size: max_block as u32,
        conv_kernel_size: 3,
        conv_group_size: 4,
        xpress_rank: rank as u32,
        xpress_passes: 5,
        vocab_trim_size: None,
    };
    let base = DFlash2Drafter::new(plan, conv, sel, vec![0.1; d]).unwrap();

    let mut w_down = vec![0.0_f32; rank * d];
    let mut w_up = vec![0.0_f32; d * rank];
    for w in &mut w_down {
        *w = ((rng.next_f64_unit() as f32) - 0.5) * 0.25;
    }
    for w in &mut w_up {
        *w = ((rng.next_f64_unit() as f32) - 0.5) * 0.25;
    }

    let mut l_raw = vec![0.0_f32; max_block * max_block];
    for w in &mut l_raw {
        *w = ((rng.next_f64_unit() as f32) - 0.5) * 1.5;
    }

    // Outside K=4..=7 must be rejected.
    let base_clone = DFlash2Drafter::new(
        base.plan.clone(),
        base.conv.clone(),
        base.selector.clone(),
        base.mask_embedding.clone(),
    )
    .unwrap();
    assert!(XPressRefiner::new(base_clone, rank, 3, w_down.clone(), w_up.clone(), &l_raw).is_err());

    let mut xpress = XPressRefiner::new(base, rank, 5, w_down, w_up, &l_raw).unwrap();

    // Bit-identical parity between load-time folded L <- L*tril + I and unfolded causal mix + skip.
    for block_len in [1usize, 3, max_block] {
        let mut bottleneck = vec![0.0_f32; block_len * rank];
        for (i, b) in bottleneck.iter_mut().enumerate() {
            *b = if i == 0 {
                -0.0_f32
            } else {
                ((rng.next_f64_unit() as f32) - 0.5) * 4.0
            };
        }
        let mut out_folded = vec![0.0_f32; block_len * rank];
        let mut out_unfolded = vec![0.0_f32; block_len * rank];
        xpress
            .apply_folded_mix(&bottleneck, block_len, &mut out_folded)
            .unwrap();
        XPressRefiner::apply_unfolded_mix(
            &l_raw,
            max_block,
            &bottleneck,
            block_len,
            rank,
            &mut out_unfolded,
        )
        .unwrap();

        for idx in 0..(block_len * rank) {
            assert_eq!(
                out_folded[idx].to_bits(),
                out_unfolded[idx].to_bits(),
                "bit mismatch at block_len={block_len} idx={idx}"
            );
        }
    }

    // Verify tok_am1 conditioning and end-to-end drafting.
    let mut scratch = DraftScratch::new();
    let out1 = xpress
        .draft(
            &VerifyContext {
                prefix_tokens: &[5, 9],
                hidden_states: None,
                hidden_dim: d,
                seed: 42,
                base_pos: 10,
                greedy: true,
            },
            4,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(out1.kind, DrafterKind::DFlashXPress);
    assert_eq!(out1.tokens.len(), 4);
    assert_eq!(xpress.last_tok_am1, 5);
}

#[test]
fn oracle_moe_policy_qstar_and_hysteresis() {
    let hw = HardwareBwProfile {
        pcie_solo_bps: 24e9,
        cpu_solo_bps: 48e9,
        pcie_overlap_bps: 20e9,
        cpu_overlap_bps: 40e9,
        cpu_prefill_flops: 1e12,
        copy_overlap_s_per_tok: 0.0,
    };

    // FreeToken q* = p_ov / (p_ov + c_ov) = 20 / 60 = 1/3.
    let q_star = BandwidthAnalyticPolicy::free_token_q_star(&hw);
    assert!((q_star - (1.0 / 3.0)).abs() < 1e-12);

    // Locked-RAM split p / (2p + c) = 20 / (40 + 40) = 0.25.
    let q_locked = BandwidthAnalyticPolicy::locked_ram_q_star(&hw);
    assert!((q_locked - 0.25).abs() < 1e-12);

    let mut policy = BandwidthAnalyticPolicy::new();

    // Decode (T=1, negligible FLOPs): pinned split ~ 1/3, locked split ~ 1/4.
    let pinned_experts: Vec<ExpertLoad> = (0..12)
        .map(|id| ExpertLoad {
            expert_id: id,
            token_count: 1,
            expert_bytes: 1_000_000,
            tier: ResidencyTier::HostPinned(id),
        })
        .collect();
    let plan_pinned = policy.plan_dispatch(&pinned_experts, 1, 0.0, &hw);
    assert_eq!(plan_pinned.gpu_streamed.len(), 4);
    assert_eq!(plan_pinned.cpu_computed.len(), 8);

    let locked_experts: Vec<ExpertLoad> = (0..12)
        .map(|id| ExpertLoad {
            expert_id: id,
            token_count: 1,
            expert_bytes: 1_000_000,
            tier: ResidencyTier::HostLocked(id),
        })
        .collect();
    let plan_locked = policy.plan_dispatch(&locked_experts, 1, 0.0, &hw);
    assert_eq!(plan_locked.gpu_streamed.len(), 3);
    assert_eq!(plan_locked.cpu_computed.len(), 9);

    // fngine chunk-T prefill prefix selection: high-token-count experts must form GPU prefix.
    let prefill_experts = vec![
        ExpertLoad {
            expert_id: 0,
            token_count: 2,
            expert_bytes: 8_000_000,
            tier: ResidencyTier::HostPinned(0),
        },
        ExpertLoad {
            expert_id: 1,
            token_count: 64,
            expert_bytes: 8_000_000,
            tier: ResidencyTier::HostPinned(1),
        },
        ExpertLoad {
            expert_id: 2,
            token_count: 1,
            expert_bytes: 8_000_000,
            tier: ResidencyTier::HostPinned(2),
        },
        ExpertLoad {
            expert_id: 3,
            token_count: 128,
            expert_bytes: 8_000_000,
            tier: ResidencyTier::HostPinned(3),
        },
    ];
    let prefill_hw = HardwareBwProfile {
        cpu_prefill_flops: 40e9,
        ..hw
    };
    let prefill_plan = policy.plan_dispatch(&prefill_experts, 195, 10e6, &prefill_hw);
    assert!(!prefill_plan.gpu_streamed.is_empty());
    assert!(prefill_plan.gpu_streamed.contains(&3));
    assert!(prefill_plan.gpu_streamed.contains(&1));
    assert!(prefill_plan.cpu_computed.contains(&2));

    // LFRU 25% + 4 hysteresis & EMA (decay=0.999, min_ratio=2.0) scan resistance.
    let mut tiers = vec![ResidencyTier::VramElastic(0); 1];
    tiers.extend((1..=1000).map(ResidencyTier::HostPinned));
    // Warm up elastic expert 0 with 8 hits.
    for _ in 0..8 {
        policy.record_step_observation(&[0], 1_000);
    }
    // One-hit scan across 1000 distinct cold experts must NOT evict expert 0.
    for e in 1..=1000u32 {
        policy.record_step_observation(&[e], 1_000);
        assert_eq!(
            policy.recommend_swap(&tiers),
            None,
            "scan hit {e} evicted elastic expert 0"
        );
    }
    // Genuine workload shift: expert 42 gets sustained hits -> clears 25%+4 (>= 8+2+4=14) and 2x EMA.
    for _ in 0..20 {
        policy.record_step_observation(&[42], 1_000);
    }
    assert_eq!(policy.recommend_swap(&tiers), Some((42, 0)));

    // EmpiricalGatePolicy (colibri VkcHybGate): warmup 2, probe 4, reprobe 1024, 1.05x threshold.
    let mut gate = EmpiricalGatePolicy::new();
    assert!(matches!(gate.phase(), GatePhase::Warmup { remaining: 2 }));
    gate.record_step_observation(&[0], 500_000);
    gate.record_step_observation(&[0], 500_000);
    assert!(matches!(
        gate.phase(),
        GatePhase::ProbeCpuOnly { remaining: 4, .. }
    ));

    // Case A: hybrid is only 1.02x faster (< 1.05x) -> locks to CPU-only.
    for _ in 0..4 {
        let p = gate.plan_dispatch(&pinned_experts, 1, 0.0, &hw);
        assert!(p.gpu_streamed.is_empty());
        gate.record_step_observation(&[0], 1020);
    }
    assert!(matches!(
        gate.phase(),
        GatePhase::ProbeHybrid { remaining: 4, .. }
    ));
    for _ in 0..4 {
        gate.record_step_observation(&[0], 1000);
    }
    assert_eq!(
        gate.phase(),
        GatePhase::Locked {
            prefer_hybrid: false,
            remaining_steps: 1024
        }
    );

    // Advance 1024 steps -> triggers reprobe.
    for _ in 0..1024 {
        gate.record_step_observation(&[0], 1020);
    }
    assert!(matches!(
        gate.phase(),
        GatePhase::ProbeCpuOnly { remaining: 4, .. }
    ));

    // Case B: hybrid is 1.20x faster (>= 1.05x) -> locks to hybrid!
    for _ in 0..4 {
        gate.record_step_observation(&[0], 1200);
    }
    for _ in 0..4 {
        gate.record_step_observation(&[0], 1000);
    }
    assert_eq!(
        gate.phase(),
        GatePhase::Locked {
            prefer_hybrid: true,
            remaining_steps: 1024
        }
    );
}

#[test]
fn oracle_bayesian_voi_arbiter() {
    use athanor_sched::voi::{BayesianVoiArbiter, SpecArbiterPlan};

    let mut arbiter = BayesianVoiArbiter::default();
    assert_eq!(
        arbiter.choose_pre_draft(4, 0, true),
        SpecArbiterPlan::AutomatonForced { count: 4 }
    );
    assert_eq!(
        arbiter.choose_pre_draft(0, 0, true),
        SpecArbiterPlan::DFlash1Hop { verify_width: 8 }
    );

    // High confidence DFlash1 + strong suffix continuation expands beyond width 8.
    let high_p = [0.97f32; 7];
    let p_ext = arbiter.choose_post_dflash1(&high_p, 6, true);
    assert!(
        matches!(p_ext, SpecArbiterPlan::DFlashPlusSuffix { verify_width: 12 | 16, .. }),
        "expected suffix extension, got {p_ext:?}"
    );

    // Low acceptance observations shift Bayesian posterior so 2-hop is NOT selected when uncertain.
    for _ in 0..12 {
        arbiter.observe_dflash_round(7, 0);
    }
    let low_p = [0.4f32; 7];
    let p_low = arbiter.choose_post_dflash1(&low_p, 0, true);
    assert_eq!(p_low, SpecArbiterPlan::DFlash1Hop { verify_width: 8 });

    // Cold-start step cost at width=8 scales unobserved buckets proportionally instead of leaving T=1 at 2.25ms.
    let mut cold = BayesianVoiArbiter::default();
    let ratio_t1 = cold.verify_ms[0] / cold.verify_ms[2];
    cold.update_step_cost(8, 54.0, Some(7.8));
    assert!((cold.verify_ms[2] - 54.0).abs() < 1e-6);
    assert!((cold.dflash_round_ms - 7.8).abs() < 1e-6);
    assert!((cold.verify_ms[0] / cold.verify_ms[2] - ratio_t1).abs() < 1e-6);
    let plan = cold.choose_pre_draft(0, 0, true);
    assert!(
        matches!(plan, SpecArbiterPlan::DFlash1Hop { verify_width } if verify_width >= 4),
        "cold-start scaling collapsed to T=1: {plan:?}"
    );
}
