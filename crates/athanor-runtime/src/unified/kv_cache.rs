use crate::engine::RuntimeError;
use athanor_ir::model::{LayerKind, ModelConfig};
use athanor_quant::{CudaBuffer, CudaDriverContext, CudaStream, QuantError};
use athanor_sched::radix::{
    KV_PAGE_TOKENS, NodeId, PhysicalPagePool, PrefixToken, RadixState, RetainedPayload,
};

pub const UNIFIED_KV_PAGE_TOKENS: usize = KV_PAGE_TOKENS as usize;

#[derive(Clone, Debug, Default)]
struct SlotPageState {
    pinned_node: Option<NodeId>,
    radix_pages: Vec<u32>,
    private_pages: Vec<u32>,
    all_pages: Vec<u32>,
    seq_len: usize,
}

/// Manages multi-slot physical KV page tables with 64-token radix prefix sharing
/// and strict private tail page isolation so concurrent slots never overwrite shared prefixes.
pub struct SlotPageTable {
    pool: PhysicalPagePool,
    radix: RadixState,
    max_slots: usize,
    max_pages_per_slot: usize,
    slots: Vec<SlotPageState>,
}

impl SlotPageTable {
    pub fn new(
        max_slots: usize,
        total_pages: usize,
        max_pages_per_slot: usize,
    ) -> Result<Self, RuntimeError> {
        if max_slots == 0 || max_pages_per_slot == 0 || total_pages < max_pages_per_slot {
            return Err(RuntimeError::InvalidPlan(format!(
                "invalid unified KV page pool geometry: slots={max_slots} pages={total_pages} per_slot={max_pages_per_slot}"
            )));
        }
        let max_nodes = (total_pages * 4).max(64);
        Ok(Self {
            pool: PhysicalPagePool::new(total_pages),
            radix: RadixState::new(max_nodes, false)?,
            max_slots,
            max_pages_per_slot,
            slots: vec![SlotPageState::default(); max_slots],
        })
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn max_pages_per_slot(&self) -> usize {
        self.max_pages_per_slot
    }

    pub fn total_pages(&self) -> usize {
        self.pool.counts().total
    }

    pub fn free_pages(&self) -> usize {
        self.pool.counts().free
    }

    pub fn slot_seq_len(&self, slot: usize) -> Result<usize, RuntimeError> {
        self.slots
            .get(slot)
            .map(|s| s.seq_len)
            .ok_or_else(|| RuntimeError::InvalidPlan(format!("slot {slot} >= {}", self.max_slots)))
    }

    pub fn slot_pages(&self, slot: usize) -> Result<&[u32], RuntimeError> {
        self.slots
            .get(slot)
            .map(|s| s.all_pages.as_slice())
            .ok_or_else(|| RuntimeError::InvalidPlan(format!("slot {slot} >= {}", self.max_slots)))
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::InvalidPlan(format!(
                "slot {slot} >= {}",
                self.max_slots
            )));
        }
        let st = &mut self.slots[slot];
        if let Some(node) = st.pinned_node.take() {
            self.radix.unpin(&mut self.pool, node)?;
        }
        for pg in st.private_pages.drain(..) {
            self.pool.release_pages(&[pg])?;
            self.pool.free_written_idle(pg)?;
        }
        st.radix_pages.clear();
        st.all_pages.clear();
        st.seq_len = 0;
        Ok(())
    }

    fn alloc_one_private_page(&mut self) -> Result<u32, RuntimeError> {
        if self.pool.counts().free == 0 {
            let evicted = self.radix.evict_pages(&mut self.pool, 1)?;
            if evicted == 0 {
                return Err(RuntimeError::InvalidPlan(
                    "out of physical KV cache pages across active slots".into(),
                ));
            }
        }
        let pg = self.pool.alloc_pending()?;
        if let Err(err) = self.pool.publish_written_in_use(pg) {
            let _ = self.pool.abort_pending(pg); // ignore: best-effort rollback on failed publish
            return Err(err.into());
        }
        Ok(pg)
    }

    /// Resets `slot`, pins any reusable 64-token full-page prefix in the radix tree (strictly
    /// `< prompt.len()` so at least the final token runs forward for next-token logits), and
    /// allocates private pages for all tail tokens. Returns the matched cached token count.
    pub fn prepare_prefill(
        &mut self,
        slot: usize,
        prompt: &[u32],
    ) -> Result<usize, RuntimeError> {
        if prompt.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "prepare_prefill requires non-empty prompt".into(),
            ));
        }
        self.reset_slot(slot)?;

        let need_total = prompt.len().div_ceil(UNIFIED_KV_PAGE_TOKENS);
        if need_total > self.max_pages_per_slot {
            return Err(RuntimeError::InvalidPlan(format!(
                "prompt length {} needs {need_total} KV pages > max_pages_per_slot {}",
                prompt.len(),
                self.max_pages_per_slot
            )));
        }

        // Only full 64-token pages strictly preceding the last token enter the shared radix tree.
        let share_end = ((prompt.len() - 1) / UNIFIED_KV_PAGE_TOKENS) * UNIFIED_KV_PAGE_TOKENS;
        let mut matched_tokens = 0usize;
        let mut pinned_node = None;
        let mut radix_pages = Vec::new();

        if share_end > 0 {
            let share_slice = &prompt[..share_end];
            let wrapped: Vec<PrefixToken> = share_slice
                .iter()
                .enumerate()
                .map(|(i, &id)| PrefixToken::text(id, i as u32))
                .collect();

            // Temporarily pin any existing match so LRU eviction only reclaims unrelated pages.
            let pre_match = self.radix.peek_prefix(&wrapped);
            let pre_matched_pages = pre_match.matched_tokens / UNIFIED_KV_PAGE_TOKENS;
            let temp_pin = if pre_match.matched_node != self.radix.root_id() {
                self.radix.pin(&mut self.pool, pre_match.matched_node)?;
                Some(pre_match.matched_node)
            } else {
                None
            };

            let needed_new = need_total.saturating_sub(pre_matched_pages);
            let free_now = self.pool.counts().free;
            if free_now < needed_new {
                let deficit = needed_new - free_now;
                let evicted = self.radix.evict_pages(&mut self.pool, deficit)?;
                if free_now + evicted < needed_new {
                    if let Some(nid) = temp_pin {
                        let _ = self.radix.unpin(&mut self.pool, nid); // ignore: restoring before error return
                    }
                    return Err(RuntimeError::InvalidPlan(
                        "insufficient free KV pages after radix eviction".into(),
                    ));
                }
            }

            if let Some(nid) = temp_pin {
                self.radix.unpin(&mut self.pool, nid)?;
            }

            let ins = self.radix.insert_text_tokens(
                &mut self.pool,
                share_slice,
                RetainedPayload::KvPagesOnly,
                true,
            )?;
            matched_tokens = ins.matched_tokens;
            pinned_node = Some(ins.node);
            radix_pages = self.radix.peek_prefix(&wrapped).pages;
        } else {
            let free_now = self.pool.counts().free;
            if free_now < need_total {
                self.radix
                    .evict_pages(&mut self.pool, need_total - free_now)?;
            }
        }

        let private_needed = need_total.saturating_sub(radix_pages.len());
        let mut private_pages = Vec::with_capacity(private_needed);
        for _ in 0..private_needed {
            match self.alloc_one_private_page() {
                Ok(pg) => private_pages.push(pg),
                Err(err) => {
                    for p in private_pages {
                        let _ = self.pool.release_pages(&[p]); // ignore: rollback best-effort
                        let _ = self.pool.free_written_idle(p); // ignore: rollback best-effort
                    }
                    if let Some(nid) = pinned_node {
                        let _ = self.radix.unpin(&mut self.pool, nid); // ignore: rollback best-effort
                    }
                    return Err(err);
                }
            }
        }

        let mut all_pages = Vec::with_capacity(radix_pages.len() + private_pages.len());
        all_pages.extend_from_slice(&radix_pages);
        all_pages.extend_from_slice(&private_pages);

        self.slots[slot] = SlotPageState {
            pinned_node,
            radix_pages,
            private_pages,
            all_pages,
            seq_len: matched_tokens,
        };
        Ok(matched_tokens)
    }

    /// Ensures physical pages exist up to `new_len` tokens and updates `seq_len`.
    /// Returns `true` when at least one new physical page was added to the slot page table.
    pub fn advance_seq_len(&mut self, slot: usize, new_len: usize) -> Result<bool, RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::InvalidPlan(format!(
                "slot {slot} >= {}",
                self.max_slots
            )));
        }
        let need_pages = new_len.div_ceil(UNIFIED_KV_PAGE_TOKENS);
        if need_pages > self.max_pages_per_slot {
            return Err(RuntimeError::InvalidPlan(format!(
                "sequence length {new_len} exceeds max_pages_per_slot {}",
                self.max_pages_per_slot
            )));
        }

        let mut grew = false;
        while self.slots[slot].all_pages.len() < need_pages {
            let pg = self.alloc_one_private_page()?;
            let st = &mut self.slots[slot];
            st.private_pages.push(pg);
            st.all_pages.push(pg);
            grew = true;
        }
        self.slots[slot].seq_len = new_len;
        Ok(grew)
    }

    /// Rewinds `slot` back to `new_len` tokens, freeing trailing private pages while rejecting
    /// rewinding into pinned shared radix prefix pages.
    pub fn rewind_slot(&mut self, slot: usize, new_len: usize) -> Result<(), RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::InvalidPlan(format!(
                "slot {slot} >= {}",
                self.max_slots
            )));
        }
        let cur_len = self.slots[slot].seq_len;
        if new_len > cur_len {
            return Err(RuntimeError::StateError(format!(
                "cannot rewind slot {slot} forward from {cur_len} to {new_len}"
            )));
        }
        let radix_len = self.slots[slot].radix_pages.len();
        let pinned_tokens = radix_len * UNIFIED_KV_PAGE_TOKENS;
        if new_len < pinned_tokens {
            return Err(RuntimeError::StateError(format!(
                "cannot rewind slot {slot} to {new_len} below pinned radix prefix {pinned_tokens}"
            )));
        }

        let need_total_pages = new_len.div_ceil(UNIFIED_KV_PAGE_TOKENS);
        let keep_private = need_total_pages.saturating_sub(radix_len);
        while self.slots[slot].private_pages.len() > keep_private {
            if let Some(pg) = self.slots[slot].private_pages.pop() {
                self.pool.release_pages(&[pg])?;
                self.pool.free_written_idle(pg)?;
            }
        }
        let total_keep = radix_len + self.slots[slot].private_pages.len();
        self.slots[slot].all_pages.truncate(total_keep);
        self.slots[slot].seq_len = new_len;
        Ok(())
    }
}

pub struct GpuPagedKvLayer {
    pub k_pool: CudaBuffer,
    pub v_pool: CudaBuffer,
}

/// Heterogeneous per-KV-layer GPU paged KV cache pool + device page tables.
pub struct GpuPagedKvPool {
    pub layers: Vec<GpuPagedKvLayer>,
    pub page_table_dev: CudaBuffer,
    pub pos_dev: CudaBuffer,
    pub seq_len_dev: CudaBuffer,
    pub max_pages_per_slot: usize,
    pub total_vram_bytes: usize,
}

impl GpuPagedKvPool {
    pub fn allocate(
        ctx: &CudaDriverContext,
        stream: &CudaStream,
        cfg: &ModelConfig,
        total_pages: usize,
        max_slots: usize,
        max_pages_per_slot: usize,
    ) -> Result<Self, QuantError> {
        let mut layers = Vec::with_capacity(cfg.kv_layer_count());
        let mut total_vram_bytes = 0usize;

        for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
            if matches!(kind, LayerKind::GatedDeltaNet { .. }) {
                continue;
            }
            let spec = cfg.layer_attn_spec(l);
            let pool_bytes = total_pages
                * (spec.num_kv_heads as usize)
                * UNIFIED_KV_PAGE_TOKENS
                * (spec.head_dim as usize)
                * 2;
            let k_pool = ctx.alloc(pool_bytes)?;
            let v_pool = ctx.alloc(pool_bytes)?;
            k_pool.memset_zero_async(pool_bytes, stream)?;
            v_pool.memset_zero_async(pool_bytes, stream)?;
            total_vram_bytes += pool_bytes * 2;
            layers.push(GpuPagedKvLayer { k_pool, v_pool });
        }

        let pt_bytes = (max_slots * max_pages_per_slot * 4).max(4);
        let page_table_dev = ctx.alloc(pt_bytes)?;
        page_table_dev.memset_zero_async(pt_bytes, stream)?;
        let pos_dev = ctx.alloc(4)?;
        pos_dev.memset_zero_async(4, stream)?;
        let seq_len_dev = ctx.alloc(4)?;
        seq_len_dev.memset_zero_async(4, stream)?;
        stream.sync()?;
        total_vram_bytes += pt_bytes + 8;

        Ok(Self {
            layers,
            page_table_dev,
            pos_dev,
            seq_len_dev,
            max_pages_per_slot,
            total_vram_bytes,
        })
    }

    pub fn sync_slot_page_table(
        &self,
        slot: usize,
        pages: &[u32],
        stream: &CudaStream,
    ) -> Result<(), QuantError> {
        if pages.is_empty() {
            return Ok(());
        }
        let off_bytes = slot * self.max_pages_per_slot * 4;
        self.page_table_dev
            .slice_htod_async(off_bytes, pages, stream)
    }

    pub fn slot_page_table_ptr(&self, slot: usize) -> u64 {
        self.page_table_dev
            .slice_ptr(slot * self.max_pages_per_slot * 4)
    }

    pub fn layer_kv_ptrs(&self, kv_layer: usize) -> (u64, u64) {
        let lay = &self.layers[kv_layer];
        (lay.k_pool.dev_ptr(), lay.v_pool.dev_ptr())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_page_manager_shares_prefixes_isolates_tails_and_leaks_zero_pages() {
        let total = 12usize;
        let mut mgr = SlotPageTable::new(3, total, 4).unwrap();
        assert_eq!(mgr.free_pages(), total);

        // Prompt A: 135 tokens -> share_end = 128 (2 radix pages) + 1 private tail page (3 pages).
        let prompt_a: Vec<u32> = (10..145).collect();
        let m0 = mgr.prepare_prefill(0, &prompt_a).unwrap();
        assert_eq!(m0, 0);
        mgr.advance_seq_len(0, prompt_a.len()).unwrap();
        let pages_a = mgr.slot_pages(0).unwrap().to_vec();
        assert_eq!(pages_a.len(), 3);
        assert_eq!(mgr.free_pages(), total - 3);

        // Append past page boundary on slot 0 (up to 193 tokens -> 4 pages total).
        let grew = mgr.advance_seq_len(0, 193).unwrap();
        assert!(grew);
        assert_eq!(mgr.slot_pages(0).unwrap().len(), 4);
        assert_eq!(mgr.free_pages(), total - 4);

        // Prompt B shares first 130 tokens with A -> first 2 pages (128 tokens) hit radix cache!
        let mut prompt_b = prompt_a[..130].to_vec();
        prompt_b.extend(500..510);
        let m1 = mgr.prepare_prefill(1, &prompt_b).unwrap();
        assert_eq!(m1, 128);
        mgr.advance_seq_len(1, prompt_b.len()).unwrap();
        let pages_b = mgr.slot_pages(1).unwrap().to_vec();
        assert_eq!(pages_b.len(), 3);
        // Shared prefix pages identical; tail private page strictly distinct.
        assert_eq!(pages_b[..2], pages_a[..2]);
        assert_ne!(pages_b[2], pages_a[2]);
        // Only 1 new private page consumed.
        assert_eq!(mgr.free_pages(), total - 5);

        // Reset slot 0 -> its 2 private pages return to free pool; shared 2 stay pinned by slot 1.
        mgr.reset_slot(0).unwrap();
        assert_eq!(mgr.free_pages(), total - 3);

        // Exhaust pool by resetting slot 1 and inserting disjoint prompts into slot 2 cleanly.
        mgr.reset_slot(1).unwrap();
        assert_eq!(mgr.free_pages(), total - 2); // 2 radix pages held idle in LRU

        for round in 0..8u32 {
            let p: Vec<u32> = ((round * 1000)..(round * 1000 + 190)).collect();
            assert_eq!(mgr.prepare_prefill(2, &p).unwrap(), 0);
            mgr.advance_seq_len(2, p.len()).unwrap();
        }
        mgr.reset_slot(2).unwrap();
        // Force eviction of any idle cached pages by allocating full capacity privately.
        let mut p_short: Vec<u32> = (0..64).collect();
        let m_short = mgr.prepare_prefill(0, &p_short).unwrap();
        assert_eq!(m_short, 0);
        mgr.advance_seq_len(0, 256).unwrap();
        p_short[0] = 99;
        assert_eq!(mgr.prepare_prefill(1, &p_short).unwrap(), 0);
        mgr.advance_seq_len(1, 256).unwrap();
        mgr.prepare_prefill(2, &[77; 64]).unwrap();
        mgr.advance_seq_len(2, 256).unwrap();
        assert_eq!(mgr.free_pages(), 0);
        mgr.reset_slot(0).unwrap();
        mgr.reset_slot(1).unwrap();
        mgr.reset_slot(2).unwrap();
        assert_eq!(mgr.free_pages(), total);
    }

    #[test]
    fn rewind_slot_reclaims_private_pages_and_guards_pinned_radix_prefix() {
        let total = 10usize;
        let mut mgr = SlotPageTable::new(2, total, 6).unwrap();

        // 135 tokens -> 2 radix pages (128 tokens) + 1 private page (tokens 128..135).
        let prompt: Vec<u32> = (10..145).collect();
        mgr.prepare_prefill(0, &prompt).unwrap();
        mgr.advance_seq_len(0, 260).unwrap();
        assert_eq!(mgr.slot_seq_len(0).unwrap(), 260);
        assert_eq!(mgr.slot_pages(0).unwrap().len(), 5);
        assert_eq!(mgr.free_pages(), total - 5);

        // Rewind forward must fail without altering slot state.
        let fwd_err = mgr.rewind_slot(0, 261).unwrap_err();
        assert!(matches!(fwd_err, RuntimeError::StateError(_)));
        assert_eq!(mgr.slot_seq_len(0).unwrap(), 260);

        // Rewind into pinned radix prefix (< 128) must fail with StateError.
        let pin_err = mgr.rewind_slot(0, 127).unwrap_err();
        assert!(matches!(pin_err, RuntimeError::StateError(_)));
        assert_eq!(mgr.slot_seq_len(0).unwrap(), 260);
        assert_eq!(mgr.slot_pages(0).unwrap().len(), 5);

        // Invalid slot must fail with InvalidPlan.
        let slot_err = mgr.rewind_slot(2, 0).unwrap_err();
        assert!(matches!(slot_err, RuntimeError::InvalidPlan(_)));

        // Rewind to 190 tokens (3 pages total: 2 radix + 1 private) frees 2 trailing private pages.
        mgr.rewind_slot(0, 190).unwrap();
        assert_eq!(mgr.slot_seq_len(0).unwrap(), 190);
        assert_eq!(mgr.slot_pages(0).unwrap().len(), 3);
        assert_eq!(mgr.free_pages(), total - 3);

        // Rewind to exact pinned prefix boundary (128 tokens) frees remaining private page.
        mgr.rewind_slot(0, 128).unwrap();
        assert_eq!(mgr.slot_seq_len(0).unwrap(), 128);
        assert_eq!(mgr.slot_pages(0).unwrap().len(), 2);
        assert_eq!(mgr.free_pages(), total - 2);

        // Re-advancing allocates fresh private pages cleanly and reset releases all non-radix pages.
        assert!(mgr.advance_seq_len(0, 130).unwrap());
        assert_eq!(mgr.slot_pages(0).unwrap().len(), 3);
        assert_eq!(mgr.free_pages(), total - 3);
        mgr.reset_slot(0).unwrap();
        assert_eq!(mgr.free_pages(), total - 2); // 2 unpinned radix pages in LRU

        // Short prompt (< 1 page -> 0 pinned radix tokens) can rewind all the way to 0.
        mgr.prepare_prefill(1, &[1, 2, 3, 4]).unwrap();
        mgr.advance_seq_len(1, 70).unwrap();
        assert_eq!(mgr.slot_pages(1).unwrap().len(), 2);
        mgr.rewind_slot(1, 0).unwrap();
        assert_eq!(mgr.slot_seq_len(1).unwrap(), 0);
        assert!(mgr.slot_pages(1).unwrap().is_empty());
        assert_eq!(mgr.free_pages(), total - 2);
    }
}
