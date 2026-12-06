use crate::SchedError;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};

pub const EDGE_CAP_TOKENS: usize = 256;
pub const KV_PAGE_TOKENS: u32 = 64;
const MAX_EDGE_PAGES: usize = EDGE_CAP_TOKENS / (KV_PAGE_TOKENS as usize);
const INVALID_IDX: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct NodeId {
    pub index: u32,
    pub r#gen: u32,
}

impl NodeId {
    pub const fn new(index: u32, generation: u32) -> Self {
        Self {
            index,
            r#gen: generation,
        }
    }

    pub const fn generation(self) -> u32 {
        self.r#gen
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrefixToken {
    pub token_id: u32,
    pub mrope_pos: [u32; 3],
    pub media_digest: Option<[u64; 2]>,
}

impl PrefixToken {
    pub const fn text(token_id: u32, pos: u32) -> Self {
        Self {
            token_id,
            mrope_pos: [pos, pos, pos],
            media_digest: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct PrefixDigest(pub [u64; 2]);

impl PrefixDigest {
    pub const INIT: Self = Self([0x6a09_e667_f3bc_c908, 0xbb67_ae85_84ca_a73b]);

    #[inline]
    fn mix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    pub fn step(self, token_id: u32, mrope_pos: [u32; 3], media_digest: Option<[u64; 2]>) -> Self {
        let [mut h0, mut h1] = self.0;
        let lo = (token_id as u64) | ((mrope_pos[0] as u64) << 32);
        let hi = (mrope_pos[1] as u64) | ((mrope_pos[2] as u64) << 32);
        h0 = Self::mix64(h0 ^ lo);
        h1 = Self::mix64(h1 ^ hi ^ h0.rotate_left(19));
        match media_digest {
            Some([m0, m1]) => {
                h0 = Self::mix64(h0 ^ m0 ^ 0x517c_c1b7_2722_0a95);
                h1 = Self::mix64(h1 ^ m1 ^ 0x85eb_ca77_c2b2_ae63 ^ h0.rotate_left(29));
            }
            None => {
                h0 = Self::mix64(h0 ^ 0x243f_6a88_85a3_08d3);
                h1 = Self::mix64(h1 ^ h0.rotate_left(13));
            }
        }
        Self([h0, h1])
    }

    pub fn from_tokens(tokens: &[PrefixToken]) -> Self {
        let mut d = Self::INIT;
        for &tok in tokens {
            d = d.step(tok.token_id, tok.mrope_pos, tok.media_digest);
        }
        d
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RetainedPayload {
    KvPagesOnly,
    HybridCheckpoint {
        state_slot: u32,
        tail_page: Option<u32>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PageState {
    Unallocated,
    PendingWrite,
    WrittenNotInUse,
    WrittenInUse { reader_count: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PagePoolCounts {
    pub total: usize,
    pub free: usize,
    pub pending: usize,
    pub written_idle: usize,
    pub written_in_use: usize,
}

pub struct PhysicalPagePool {
    states: Vec<PageState>,
    next_free: Vec<u32>,
    free_head: u32,
    free_count: usize,
    pending_count: usize,
    written_idle_count: usize,
    written_in_use_count: usize,
}

impl PhysicalPagePool {
    pub fn new(total_pages: usize) -> Self {
        let mut states = Vec::with_capacity(total_pages);
        let mut next_free = Vec::with_capacity(total_pages);
        for i in 0..total_pages {
            states.push(PageState::Unallocated);
            let nxt = if i + 1 < total_pages {
                (i + 1) as u32
            } else {
                INVALID_IDX
            };
            next_free.push(nxt);
        }
        Self {
            states,
            next_free,
            free_head: if total_pages > 0 { 0 } else { INVALID_IDX },
            free_count: total_pages,
            pending_count: 0,
            written_idle_count: 0,
            written_in_use_count: 0,
        }
    }

    pub fn counts(&self) -> PagePoolCounts {
        PagePoolCounts {
            total: self.states.len(),
            free: self.free_count,
            pending: self.pending_count,
            written_idle: self.written_idle_count,
            written_in_use: self.written_in_use_count,
        }
    }

    pub fn state(&self, page: u32) -> Result<PageState, SchedError> {
        self.states
            .get(page as usize)
            .copied()
            .ok_or(SchedError::InvalidPageId(page))
    }

    pub fn alloc_pending(&mut self) -> Result<u32, SchedError> {
        if self.free_head == INVALID_IDX {
            return Err(SchedError::OutOfPages(self.states.len()));
        }
        let idx = self.free_head;
        let i = idx as usize;
        self.free_head = self.next_free[i];
        self.next_free[i] = INVALID_IDX;
        self.states[i] = PageState::PendingWrite;
        self.free_count -= 1;
        self.pending_count += 1;
        Ok(idx)
    }

    pub fn publish_written(&mut self, page: u32) -> Result<(), SchedError> {
        let i = page as usize;
        let st = self.states.get_mut(i).ok_or(SchedError::InvalidPageId(page))?;
        match *st {
            PageState::PendingWrite => {
                *st = PageState::WrittenNotInUse;
                self.pending_count -= 1;
                self.written_idle_count += 1;
                Ok(())
            }
            _ => Err(SchedError::PageStateError {
                page,
                detail: "publish requires PendingWrite",
            }),
        }
    }

    pub fn publish_written_in_use(&mut self, page: u32) -> Result<(), SchedError> {
        let i = page as usize;
        let st = self.states.get_mut(i).ok_or(SchedError::InvalidPageId(page))?;
        match *st {
            PageState::PendingWrite => {
                *st = PageState::WrittenInUse { reader_count: 1 };
                self.pending_count -= 1;
                self.written_in_use_count += 1;
                Ok(())
            }
            _ => Err(SchedError::PageStateError {
                page,
                detail: "publish_in_use requires PendingWrite",
            }),
        }
    }

    pub fn abort_pending(&mut self, page: u32) -> Result<(), SchedError> {
        let i = page as usize;
        let st = self.states.get_mut(i).ok_or(SchedError::InvalidPageId(page))?;
        match *st {
            PageState::PendingWrite => {
                *st = PageState::Unallocated;
                self.next_free[i] = self.free_head;
                self.free_head = page;
                self.pending_count -= 1;
                self.free_count += 1;
                Ok(())
            }
            _ => Err(SchedError::PageStateError {
                page,
                detail: "abort requires PendingWrite",
            }),
        }
    }

    pub fn free_written_idle(&mut self, page: u32) -> Result<(), SchedError> {
        let i = page as usize;
        let st = self.states.get_mut(i).ok_or(SchedError::InvalidPageId(page))?;
        match *st {
            PageState::WrittenNotInUse => {
                *st = PageState::Unallocated;
                self.next_free[i] = self.free_head;
                self.free_head = page;
                self.written_idle_count -= 1;
                self.free_count += 1;
                Ok(())
            }
            _ => Err(SchedError::PageStateError {
                page,
                detail: "free requires WrittenNotInUse",
            }),
        }
    }

    /// Atomically retains all pages or restores prior reader counts on the first invalid page.
    pub fn retain_pages_or_rollback(&mut self, pages: &[u32]) -> Result<(), SchedError> {
        for (pos, &page) in pages.iter().enumerate() {
            let i = page as usize;
            let res = match self.states.get_mut(i) {
                Some(st) => match *st {
                    PageState::WrittenNotInUse => {
                        *st = PageState::WrittenInUse { reader_count: 1 };
                        self.written_idle_count -= 1;
                        self.written_in_use_count += 1;
                        Ok(())
                    }
                    PageState::WrittenInUse { reader_count } => match reader_count.checked_add(1) {
                        Some(next) => {
                            *st = PageState::WrittenInUse { reader_count: next };
                            Ok(())
                        }
                        None => Err(SchedError::PageStateError {
                            page,
                            detail: "reader_count overflow",
                        }),
                    },
                    PageState::Unallocated | PageState::PendingWrite => {
                        Err(SchedError::PageStateError {
                            page,
                            detail: "cannot retain unallocated or pending page",
                        })
                    }
                },
                None => Err(SchedError::InvalidPageId(page)),
            };

            if let Err(err) = res {
                for &prev in pages[..pos].iter().rev() {
                    let pi = prev as usize;
                    if let PageState::WrittenInUse { reader_count } = self.states[pi] {
                        if reader_count <= 1 {
                            self.states[pi] = PageState::WrittenNotInUse;
                            self.written_in_use_count -= 1;
                            self.written_idle_count += 1;
                        } else {
                            self.states[pi] = PageState::WrittenInUse {
                                reader_count: reader_count - 1,
                            };
                        }
                    }
                }
                return Err(err);
            }
        }
        Ok(())
    }

    pub fn release_pages(&mut self, pages: &[u32]) -> Result<(), SchedError> {
        for (pos, &page) in pages.iter().enumerate() {
            let i = page as usize;
            let res = match self.states.get_mut(i) {
                Some(st) => match *st {
                    PageState::WrittenInUse { reader_count } if reader_count > 1 => {
                        *st = PageState::WrittenInUse {
                            reader_count: reader_count - 1,
                        };
                        Ok(())
                    }
                    PageState::WrittenInUse { reader_count: 1 } => {
                        *st = PageState::WrittenNotInUse;
                        self.written_in_use_count -= 1;
                        self.written_idle_count += 1;
                        Ok(())
                    }
                    _ => Err(SchedError::PageStateError {
                        page,
                        detail: "release requires WrittenInUse",
                    }),
                },
                None => Err(SchedError::InvalidPageId(page)),
            };

            if let Err(err) = res {
                for &prev in pages[..pos].iter().rev() {
                    let pi = prev as usize;
                    match self.states[pi] {
                        PageState::WrittenNotInUse => {
                            self.states[pi] = PageState::WrittenInUse { reader_count: 1 };
                            self.written_idle_count -= 1;
                            self.written_in_use_count += 1;
                        }
                        PageState::WrittenInUse { reader_count } => {
                            self.states[pi] = PageState::WrittenInUse {
                                reader_count: reader_count + 1,
                            };
                        }
                        _ => {}
                    }
                }
                return Err(err);
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct RadixNode {
    r#gen: u32,
    alive: bool,
    parent: u32,
    first_child: u32,
    prev_sibling: u32,
    next_sibling: u32,
    child_count: u32,
    ref_count: u32,
    lru_prev: u32,
    lru_next: u32,
    in_lru: bool,
    bucket_next: u32,
    next_free: u32,
    len: u16,
    num_pages: u8,
    pages: [u32; MAX_EDGE_PAGES],
    page_digests: [PrefixDigest; MAX_EDGE_PAGES],
    tokens: Vec<PrefixToken>,
    payload: RetainedPayload,
    gdn_resumable: bool,
}

impl RadixNode {
    fn empty(generation: u32, next_free: u32) -> Self {
        Self {
            r#gen: generation,
            alive: false,
            parent: INVALID_IDX,
            first_child: INVALID_IDX,
            prev_sibling: INVALID_IDX,
            next_sibling: INVALID_IDX,
            child_count: 0,
            ref_count: 0,
            lru_prev: INVALID_IDX,
            lru_next: INVALID_IDX,
            in_lru: false,
            bucket_next: INVALID_IDX,
            next_free,
            len: 0,
            num_pages: 0,
            pages: [0; MAX_EDGE_PAGES],
            page_digests: [PrefixDigest::INIT; MAX_EDGE_PAGES],
            tokens: Vec::new(),
            payload: RetainedPayload::KvPagesOnly,
            gdn_resumable: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatchResult {
    pub matched_tokens: usize,
    pub matched_node: NodeId,
    pub gdn_checkpoint_node: Option<NodeId>,
    pub pages: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InsertResult {
    pub node: NodeId,
    pub matched_tokens: usize,
    pub inserted_tokens: usize,
}

pub struct RadixState {
    slots: Vec<RadixNode>,
    free_head: u32,
    free_count: usize,
    buckets: Vec<u32>,
    bucket_mask: usize,
    lru_head: u32,
    lru_tail: u32,
    is_hybrid: bool,
}

impl RadixState {
    pub fn new(max_nodes: usize, is_hybrid: bool) -> Result<Self, SchedError> {
        if max_nodes < 2 {
            return Err(SchedError::InvalidConfig(
                "radix capacity must be at least 2 slots".into(),
            ));
        }
        let mut slots = Vec::with_capacity(max_nodes);
        let mut root = RadixNode::empty(0, INVALID_IDX);
        root.alive = true;
        root.gdn_resumable = is_hybrid;
        slots.push(root);

        for i in 1..max_nodes {
            let nxt = if i + 1 < max_nodes {
                (i + 1) as u32
            } else {
                INVALID_IDX
            };
            slots.push(RadixNode::empty(0, nxt));
        }

        let bucket_cap = (max_nodes * 2).next_power_of_two();
        Ok(Self {
            slots,
            free_head: 1,
            free_count: max_nodes - 1,
            buckets: vec![INVALID_IDX; bucket_cap],
            bucket_mask: bucket_cap - 1,
            lru_head: INVALID_IDX,
            lru_tail: INVALID_IDX,
            is_hybrid,
        })
    }

    pub const fn root_id(&self) -> NodeId {
        NodeId::new(0, 0)
    }

    pub fn active_nodes(&self) -> usize {
        self.slots.len() - self.free_count
    }

    pub fn is_node_alive(&self, id: NodeId) -> bool {
        self.slots
            .get(id.index as usize)
            .is_some_and(|n| n.alive && n.r#gen == id.r#gen)
    }

    pub fn node_ref_count(&self, id: NodeId) -> Result<u32, SchedError> {
        let idx = self.resolve_idx(id)?;
        Ok(self.slots[idx].ref_count)
    }

    pub fn node_len(&self, id: NodeId) -> Result<usize, SchedError> {
        let idx = self.resolve_idx(id)?;
        Ok(self.slots[idx].len as usize)
    }

    pub fn node_payload(&self, id: NodeId) -> Result<RetainedPayload, SchedError> {
        let idx = self.resolve_idx(id)?;
        Ok(self.slots[idx].payload)
    }

    pub fn total_cached_pages(&self) -> usize {
        let mut sum = 0usize;
        for n in &self.slots {
            if n.alive {
                sum += n.num_pages as usize;
                if matches!(n.payload, RetainedPayload::HybridCheckpoint { tail_page: Some(_), .. })
                {
                    sum += 1;
                }
            }
        }
        sum
    }

    pub fn lru_evictable_order(&self) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut cur = self.lru_head;
        while cur != INVALID_IDX {
            let n = &self.slots[cur as usize];
            out.push(NodeId::new(cur, n.r#gen));
            cur = n.lru_next;
        }
        out
    }

    #[inline]
    fn bucket_slot(&self, parent: u32, digest: PrefixDigest) -> usize {
        let h = PrefixDigest::mix64(digest.0[0] ^ ((parent as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
            ^ digest.0[1].rotate_left(17);
        (h as usize) & self.bucket_mask
    }

    fn bucket_insert(&mut self, idx: u32) {
        let parent = self.slots[idx as usize].parent;
        let digest = self.slots[idx as usize].page_digests[0];
        let b = self.bucket_slot(parent, digest);
        self.slots[idx as usize].bucket_next = self.buckets[b];
        self.buckets[b] = idx;
    }

    fn bucket_remove(&mut self, idx: u32) {
        let parent = self.slots[idx as usize].parent;
        let digest = self.slots[idx as usize].page_digests[0];
        let b = self.bucket_slot(parent, digest);
        let mut cur = self.buckets[b];
        let mut prev = INVALID_IDX;
        while cur != INVALID_IDX {
            let nxt = self.slots[cur as usize].bucket_next;
            if cur == idx {
                if prev == INVALID_IDX {
                    self.buckets[b] = nxt;
                } else {
                    self.slots[prev as usize].bucket_next = nxt;
                }
                self.slots[idx as usize].bucket_next = INVALID_IDX;
                return;
            }
            prev = cur;
            cur = nxt;
        }
    }

    fn bucket_find(&self, parent: u32, page_tokens: &[PrefixToken], digest: PrefixDigest) -> Option<u32> {
        let b = self.bucket_slot(parent, digest);
        let mut cur = self.buckets[b];
        let page_len = KV_PAGE_TOKENS as usize;
        while cur != INVALID_IDX {
            let n = &self.slots[cur as usize];
            if n.alive
                && n.parent == parent
                && n.page_digests[0] == digest
                && n.tokens.len() >= page_len
                && n.tokens[..page_len] == page_tokens[..page_len]
            {
                return Some(cur);
            }
            cur = n.bucket_next;
        }
        None
    }

    fn lru_unlink(&mut self, idx: u32) {
        let i = idx as usize;
        if !self.slots[i].in_lru {
            return;
        }
        let prev = self.slots[i].lru_prev;
        let next = self.slots[i].lru_next;
        if prev != INVALID_IDX {
            self.slots[prev as usize].lru_next = next;
        } else {
            self.lru_head = next;
        }
        if next != INVALID_IDX {
            self.slots[next as usize].lru_prev = prev;
        } else {
            self.lru_tail = prev;
        }
        self.slots[i].lru_prev = INVALID_IDX;
        self.slots[i].lru_next = INVALID_IDX;
        self.slots[i].in_lru = false;
    }

    fn lru_push_tail(&mut self, idx: u32) {
        if idx == 0 {
            return;
        }
        self.lru_unlink(idx);
        let i = idx as usize;
        self.slots[i].lru_prev = self.lru_tail;
        self.slots[i].lru_next = INVALID_IDX;
        self.slots[i].in_lru = true;
        if self.lru_tail != INVALID_IDX {
            self.slots[self.lru_tail as usize].lru_next = idx;
        } else {
            self.lru_head = idx;
        }
        self.lru_tail = idx;
    }

    fn lru_push_head(&mut self, idx: u32) {
        if idx == 0 {
            return;
        }
        self.lru_unlink(idx);
        let i = idx as usize;
        self.slots[i].lru_prev = INVALID_IDX;
        self.slots[i].lru_next = self.lru_head;
        self.slots[i].in_lru = true;
        if self.lru_head != INVALID_IDX {
            self.slots[self.lru_head as usize].lru_prev = idx;
        } else {
            self.lru_tail = idx;
        }
        self.lru_head = idx;
    }

    fn link_child(&mut self, parent: u32, child: u32) {
        let old_first = self.slots[parent as usize].first_child;
        self.slots[child as usize].parent = parent;
        self.slots[child as usize].prev_sibling = INVALID_IDX;
        self.slots[child as usize].next_sibling = old_first;
        if old_first != INVALID_IDX {
            self.slots[old_first as usize].prev_sibling = child;
        }
        self.slots[parent as usize].first_child = child;
        self.slots[parent as usize].child_count += 1;
        self.lru_unlink(parent);
    }

    fn unlink_child(&mut self, parent: u32, child: u32) {
        let prev = self.slots[child as usize].prev_sibling;
        let next = self.slots[child as usize].next_sibling;
        if prev != INVALID_IDX {
            self.slots[prev as usize].next_sibling = next;
        } else {
            self.slots[parent as usize].first_child = next;
        }
        if next != INVALID_IDX {
            self.slots[next as usize].prev_sibling = prev;
        }
        self.slots[child as usize].prev_sibling = INVALID_IDX;
        self.slots[child as usize].next_sibling = INVALID_IDX;
        self.slots[parent as usize].child_count -= 1;
    }

    fn replace_child(&mut self, parent: u32, old_child: u32, new_child: u32) {
        let prev = self.slots[old_child as usize].prev_sibling;
        let next = self.slots[old_child as usize].next_sibling;
        self.slots[new_child as usize].parent = parent;
        self.slots[new_child as usize].prev_sibling = prev;
        self.slots[new_child as usize].next_sibling = next;
        if prev != INVALID_IDX {
            self.slots[prev as usize].next_sibling = new_child;
        } else {
            self.slots[parent as usize].first_child = new_child;
        }
        if next != INVALID_IDX {
            self.slots[next as usize].prev_sibling = new_child;
        }
        self.slots[old_child as usize].prev_sibling = INVALID_IDX;
        self.slots[old_child as usize].next_sibling = INVALID_IDX;
    }

    fn alloc_slot(&mut self) -> Result<u32, SchedError> {
        if self.free_head == INVALID_IDX {
            return Err(SchedError::OutOfArenaNodes(self.slots.len()));
        }
        let idx = self.free_head;
        let i = idx as usize;
        self.free_head = self.slots[i].next_free;
        self.free_count -= 1;
        let generation = self.slots[i].r#gen;
        let mut node = RadixNode::empty(generation, INVALID_IDX);
        node.alive = true;
        self.slots[i] = node;
        Ok(idx)
    }

    fn free_slot(&mut self, idx: u32) {
        self.lru_unlink(idx);
        let i = idx as usize;
        let next_gen = self.slots[i].r#gen.wrapping_add(1);
        self.slots[i] = RadixNode::empty(next_gen, self.free_head);
        self.free_head = idx;
        self.free_count += 1;
    }

    fn resolve_idx(&self, id: NodeId) -> Result<usize, SchedError> {
        let i = id.index as usize;
        let node = self.slots.get(i).ok_or(SchedError::InvalidNodeId {
            index: id.index,
            generation: id.r#gen,
        })?;
        if node.alive && node.r#gen == id.r#gen {
            Ok(i)
        } else {
            Err(SchedError::InvalidNodeId {
                index: id.index,
                generation: id.r#gen,
            })
        }
    }

    /// Splits an edge at a KV-page-aligned offset, returning the new parent `NodeId` while
    /// keeping `id` valid on the suffix segment.
    pub fn split_at(&mut self, id: NodeId, offset: usize) -> Result<NodeId, SchedError> {
        let idx = self.resolve_idx(id)?;
        if idx == 0 {
            return Err(SchedError::InvalidConfig("cannot split radix root".into()));
        }
        let page_toks = KV_PAGE_TOKENS as usize;
        if offset == 0 || !offset.is_multiple_of(page_toks) {
            return Err(SchedError::UnalignedSplit {
                offset,
                page_tokens: KV_PAGE_TOKENS,
            });
        }
        let node_len = self.slots[idx].len as usize;
        if offset >= node_len {
            return Err(SchedError::InvalidConfig(format!(
                "split offset {offset} >= node len {node_len}"
            )));
        }
        let mid = self.split_at_internal(idx as u32, offset)?;
        Ok(NodeId::new(mid, self.slots[mid as usize].r#gen))
    }

    fn split_at_internal(&mut self, node_idx: u32, offset: usize) -> Result<u32, SchedError> {
        let mid_idx = self.alloc_slot()?;
        let split_pages = offset / (KV_PAGE_TOKENS as usize);
        let ni = node_idx as usize;
        let mi = mid_idx as usize;
        let old_parent = self.slots[ni].parent;
        let total_pages = self.slots[ni].num_pages as usize;
        let rem_pages = total_pages - split_pages;

        self.bucket_remove(node_idx);
        self.replace_child(old_parent, node_idx, mid_idx);

        let prefix_tokens = self.slots[ni].tokens[..offset].to_vec();
        let suffix_tokens = self.slots[ni].tokens.split_off(offset);
        self.slots[ni].tokens = suffix_tokens;
        self.slots[mi].tokens = prefix_tokens;

        for p in 0..split_pages {
            self.slots[mi].pages[p] = self.slots[ni].pages[p];
            self.slots[mi].page_digests[p] = self.slots[ni].page_digests[p];
        }
        for p in 0..rem_pages {
            self.slots[ni].pages[p] = self.slots[ni].pages[split_pages + p];
            self.slots[ni].page_digests[p] = self.slots[ni].page_digests[split_pages + p];
        }
        self.slots[mi].len = offset as u16;
        self.slots[mi].num_pages = split_pages as u8;
        self.slots[mi].payload = RetainedPayload::KvPagesOnly;
        self.slots[mi].gdn_resumable = false;

        self.slots[ni].len = (rem_pages * KV_PAGE_TOKENS as usize) as u16;
        self.slots[ni].num_pages = rem_pages as u8;

        self.link_child(mid_idx, node_idx);
        self.bucket_insert(mid_idx);
        self.bucket_insert(node_idx);
        Ok(mid_idx)
    }

    fn try_merge_upward(&mut self, mut idx: u32) {
        while idx != 0 {
            let i = idx as usize;
            if !self.slots[i].alive
                || self.slots[i].ref_count != 0
                || self.slots[i].child_count != 1
                || self.slots[i].gdn_resumable
            {
                break;
            }
            let child = self.slots[i].first_child;
            let ci = child as usize;
            let combined_len = self.slots[i].len as usize + self.slots[ci].len as usize;
            if combined_len > EDGE_CAP_TOKENS {
                break;
            }
            let gp = self.slots[i].parent;
            let p_pages = self.slots[i].num_pages as usize;
            let c_pages = self.slots[ci].num_pages as usize;

            self.bucket_remove(idx);
            self.bucket_remove(child);

            let mut merged_tokens =
                Vec::with_capacity(self.slots[i].tokens.len() + self.slots[ci].tokens.len());
            merged_tokens.extend_from_slice(&self.slots[i].tokens);
            merged_tokens.extend_from_slice(&self.slots[ci].tokens);
            self.slots[ci].tokens = merged_tokens;

            for p in (0..c_pages).rev() {
                self.slots[ci].pages[p_pages + p] = self.slots[ci].pages[p];
                self.slots[ci].page_digests[p_pages + p] = self.slots[ci].page_digests[p];
            }
            for p in 0..p_pages {
                self.slots[ci].pages[p] = self.slots[i].pages[p];
                self.slots[ci].page_digests[p] = self.slots[i].page_digests[p];
            }
            self.slots[ci].len = combined_len as u16;
            self.slots[ci].num_pages = (p_pages + c_pages) as u8;

            self.replace_child(gp, idx, child);
            self.bucket_insert(child);
            self.free_slot(idx);
            idx = gp;
        }
    }

    pub fn peek_prefix(&self, tokens: &[PrefixToken]) -> MatchResult {
        let page_toks = KV_PAGE_TOKENS as usize;
        let query_pages = tokens.len() / page_toks;
        let mut cur = 0u32;
        let mut page_cursor = 0usize;
        let mut pages = Vec::new();
        let mut deepest_gdn: Option<(usize, NodeId, usize)> = None;

        while page_cursor < query_pages {
            let p_slice = &tokens[page_cursor * page_toks..(page_cursor + 1) * page_toks];
            let d0 = PrefixDigest::from_tokens(p_slice);
            let Some(child) = self.bucket_find(cur, p_slice, d0) else {
                break;
            };
            let cn = &self.slots[child as usize];
            let mut matched_edge_pages = 1usize;
            pages.push(cn.pages[0]);

            while matched_edge_pages < cn.num_pages as usize
                && page_cursor + matched_edge_pages < query_pages
            {
                let off = matched_edge_pages * page_toks;
                let q_off = (page_cursor + matched_edge_pages) * page_toks;
                if cn.tokens[off..off + page_toks] == tokens[q_off..q_off + page_toks] {
                    pages.push(cn.pages[matched_edge_pages]);
                    matched_edge_pages += 1;
                } else {
                    break;
                }
            }

            page_cursor += matched_edge_pages;
            if matched_edge_pages == cn.num_pages as usize {
                cur = child;
                if cn.gdn_resumable {
                    deepest_gdn = Some((
                        page_cursor * page_toks,
                        NodeId::new(child, cn.r#gen),
                        pages.len(),
                    ));
                }
            } else {
                break;
            }
        }

        if self.is_hybrid {
            if let Some((tok_len, gdn_node, pg_len)) = deepest_gdn {
                pages.truncate(pg_len);
                return MatchResult {
                    matched_tokens: tok_len,
                    matched_node: gdn_node,
                    gdn_checkpoint_node: Some(gdn_node),
                    pages,
                };
            }
            return MatchResult {
                matched_tokens: 0,
                matched_node: self.root_id(),
                gdn_checkpoint_node: None,
                pages: Vec::new(),
            };
        }

        let matched_node = NodeId::new(cur, self.slots[cur as usize].r#gen);
        let gdn_checkpoint_node = deepest_gdn.map(|(_, nid, _)| nid);
        MatchResult {
            matched_tokens: page_cursor * page_toks,
            matched_node,
            gdn_checkpoint_node,
            pages,
        }
    }

    pub fn match_prefix(&mut self, tokens: &[PrefixToken]) -> MatchResult {
        let res = self.peek_prefix(tokens);
        let idx = res.matched_node.index as usize;
        if idx != 0
            && self.slots[idx].alive
            && self.slots[idx].ref_count == 0
            && self.slots[idx].child_count == 0
        {
            self.lru_push_tail(res.matched_node.index);
        }
        res
    }

    pub fn match_text_tokens(&mut self, token_ids: &[u32]) -> MatchResult {
        let wrapped: Vec<PrefixToken> = token_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| PrefixToken::text(id, i as u32))
            .collect();
        self.match_prefix(&wrapped)
    }

    pub fn insert_text_tokens(
        &mut self,
        pool: &mut PhysicalPagePool,
        token_ids: &[u32],
        payload: RetainedPayload,
        pin_leaf: bool,
    ) -> Result<InsertResult, SchedError> {
        let wrapped: Vec<PrefixToken> = token_ids
            .iter()
            .enumerate()
            .map(|(i, &id)| PrefixToken::text(id, i as u32))
            .collect();
        self.insert(pool, &wrapped, payload, pin_leaf)
    }

    pub fn insert(
        &mut self,
        pool: &mut PhysicalPagePool,
        tokens: &[PrefixToken],
        payload: RetainedPayload,
        pin_leaf: bool,
    ) -> Result<InsertResult, SchedError> {
        let page_toks = KV_PAGE_TOKENS as usize;
        let total_pages = tokens.len() / page_toks;
        if total_pages == 0 {
            if matches!(payload, RetainedPayload::HybridCheckpoint { .. }) {
                return Err(SchedError::InvalidConfig(
                    "hybrid checkpoint requires at least one full KV page".into(),
                ));
            }
            return Ok(InsertResult {
                node: self.root_id(),
                matched_tokens: 0,
                inserted_tokens: 0,
            });
        }

        if let RetainedPayload::HybridCheckpoint {
            tail_page: Some(tp),
            ..
        } = payload
        {
            let st = pool.state(tp)?;
            if st != PageState::WrittenNotInUse {
                return Err(SchedError::PageStateError {
                    page: tp,
                    detail: "checkpoint tail_page must be WrittenNotInUse",
                });
            }
        }

        let mut cur = 0u32;
        let mut page_cursor = 0usize;
        while page_cursor < total_pages {
            let p_slice = &tokens[page_cursor * page_toks..(page_cursor + 1) * page_toks];
            let d0 = PrefixDigest::from_tokens(p_slice);
            let Some(child) = self.bucket_find(cur, p_slice, d0) else {
                break;
            };
            let child_pages = self.slots[child as usize].num_pages as usize;
            let mut matched_edge_pages = 1usize;
            while matched_edge_pages < child_pages
                && page_cursor + matched_edge_pages < total_pages
            {
                let off = matched_edge_pages * page_toks;
                let q_off = (page_cursor + matched_edge_pages) * page_toks;
                if self.slots[child as usize].tokens[off..off + page_toks]
                    == tokens[q_off..q_off + page_toks]
                {
                    matched_edge_pages += 1;
                } else {
                    break;
                }
            }

            if matched_edge_pages == child_pages {
                cur = child;
                page_cursor += child_pages;
            } else {
                if self.free_count < 1 {
                    return Err(SchedError::OutOfArenaNodes(self.slots.len()));
                }
                let mid = self.split_at_internal(child, matched_edge_pages * page_toks)?;
                cur = mid;
                page_cursor += matched_edge_pages;
                break;
            }
        }

        let matched_tokens = page_cursor * page_toks;
        let rem_pages = total_pages - page_cursor;

        if rem_pages == 0 {
            let cur_id = NodeId::new(cur, self.slots[cur as usize].r#gen);
            self.update_existing_payload(pool, cur as usize, payload)?;
            if pin_leaf {
                self.pin(pool, cur_id)?;
            } else if cur != 0
                && self.slots[cur as usize].ref_count == 0
                && self.slots[cur as usize].child_count == 0
            {
                self.lru_push_tail(cur);
            }
            return Ok(InsertResult {
                node: cur_id,
                matched_tokens,
                inserted_tokens: 0,
            });
        }

        let needed_nodes = rem_pages.div_ceil(MAX_EDGE_PAGES);
        if self.free_count < needed_nodes {
            return Err(SchedError::OutOfArenaNodes(self.slots.len()));
        }

        let mut allocated_pages = Vec::with_capacity(rem_pages);
        for _ in 0..rem_pages {
            match pool.alloc_pending() {
                Ok(pg) => {
                    if let Err(err) = pool.publish_written(pg) {
                        for p in allocated_pages {
                            let _ = pool.free_written_idle(p); // ignore: rollback best-effort
                        }
                        let _ = pool.abort_pending(pg); // ignore: rollback best-effort
                        return Err(err);
                    }
                    allocated_pages.push(pg);
                }
                Err(err) => {
                    for p in allocated_pages {
                        let _ = pool.free_written_idle(p); // ignore: rollback best-effort
                    }
                    return Err(err);
                }
            }
        }

        let mut parent = cur;
        let mut pg_off = 0usize;
        let mut last_idx = cur;
        while pg_off < rem_pages {
            let chunk_pages = (rem_pages - pg_off).min(MAX_EDGE_PAGES);
            let chunk_toks = chunk_pages * page_toks;
            let tok_start = (page_cursor + pg_off) * page_toks;
            let node_idx = self.alloc_slot()?;
            let ni = node_idx as usize;

            self.slots[ni].tokens = tokens[tok_start..tok_start + chunk_toks].to_vec();
            self.slots[ni].len = chunk_toks as u16;
            self.slots[ni].num_pages = chunk_pages as u8;
            for p in 0..chunk_pages {
                self.slots[ni].pages[p] = allocated_pages[pg_off + p];
                let ps = tok_start + p * page_toks;
                self.slots[ni].page_digests[p] = PrefixDigest::from_tokens(&tokens[ps..ps + page_toks]);
            }
            if pg_off + chunk_pages == rem_pages {
                self.slots[ni].payload = payload;
                self.slots[ni].gdn_resumable =
                    matches!(payload, RetainedPayload::HybridCheckpoint { .. });
            }

            self.link_child(parent, node_idx);
            self.bucket_insert(node_idx);
            parent = node_idx;
            last_idx = node_idx;
            pg_off += chunk_pages;
        }

        let leaf_id = NodeId::new(last_idx, self.slots[last_idx as usize].r#gen);
        if pin_leaf {
            self.pin(pool, leaf_id)?;
        } else {
            self.lru_push_tail(last_idx);
        }

        Ok(InsertResult {
            node: leaf_id,
            matched_tokens,
            inserted_tokens: rem_pages * page_toks,
        })
    }

    fn update_existing_payload(
        &mut self,
        pool: &mut PhysicalPagePool,
        idx: usize,
        payload: RetainedPayload,
    ) -> Result<(), SchedError> {
        if let RetainedPayload::HybridCheckpoint { .. } = payload {
            if let RetainedPayload::HybridCheckpoint {
                tail_page: Some(old_tp),
                ..
            } = self.slots[idx].payload
            {
                let new_tp = match payload {
                    RetainedPayload::HybridCheckpoint { tail_page, .. } => tail_page,
                    _ => None,
                };
                if new_tp != Some(old_tp) {
                    if self.slots[idx].ref_count > 0 {
                        return Err(SchedError::PageStateError {
                            page: old_tp,
                            detail: "cannot replace tail_page on pinned checkpoint",
                        });
                    }
                    pool.free_written_idle(old_tp)?;
                }
            }
            self.slots[idx].payload = payload;
            self.slots[idx].gdn_resumable = true;
        }
        Ok(())
    }

    fn collect_path_pages(&self, idx: usize) -> Vec<u32> {
        let mut pages = Vec::new();
        if let RetainedPayload::HybridCheckpoint {
            tail_page: Some(tp),
            ..
        } = self.slots[idx].payload
        {
            pages.push(tp);
        }
        let mut cur = idx as u32;
        while cur != 0 && cur != INVALID_IDX {
            let n = &self.slots[cur as usize];
            pages.extend_from_slice(&n.pages[..n.num_pages as usize]);
            cur = n.parent;
        }
        pages
    }

    pub fn pin(&mut self, pool: &mut PhysicalPagePool, id: NodeId) -> Result<(), SchedError> {
        let idx = self.resolve_idx(id)?;
        if idx == 0 {
            return Ok(());
        }
        let pages = self.collect_path_pages(idx);
        pool.retain_pages_or_rollback(&pages)?;
        self.slots[idx].ref_count = self.slots[idx].ref_count.saturating_add(1);
        self.lru_unlink(idx as u32);
        Ok(())
    }

    pub fn unpin(&mut self, pool: &mut PhysicalPagePool, id: NodeId) -> Result<(), SchedError> {
        let idx = self.resolve_idx(id)?;
        if idx == 0 {
            return Ok(());
        }
        if self.slots[idx].ref_count == 0 {
            return Err(SchedError::InvalidConfig(format!(
                "unpin on zero ref_count node {}",
                id.index
            )));
        }
        let pages = self.collect_path_pages(idx);
        pool.release_pages(&pages)?;
        self.slots[idx].ref_count -= 1;
        if self.slots[idx].ref_count == 0 {
            if self.slots[idx].child_count == 0 {
                self.lru_push_tail(idx as u32);
            } else if self.slots[idx].child_count == 1 {
                self.try_merge_upward(idx as u32);
            } else {
                let parent = self.slots[idx].parent;
                if parent != 0 && self.slots[parent as usize].child_count == 1 {
                    self.try_merge_upward(parent);
                }
            }
        }
        Ok(())
    }

    pub fn evict_pages(
        &mut self,
        pool: &mut PhysicalPagePool,
        target_pages: usize,
    ) -> Result<usize, SchedError> {
        let mut evicted = 0usize;
        while evicted < target_pages && self.lru_head != INVALID_IDX {
            let victim = self.lru_head;
            self.lru_unlink(victim);
            let vi = victim as usize;
            let parent = self.slots[vi].parent;
            let num_pages = self.slots[vi].num_pages as usize;
            let victim_pages = self.slots[vi].pages;
            let tail_page = match self.slots[vi].payload {
                RetainedPayload::HybridCheckpoint { tail_page, .. } => tail_page,
                RetainedPayload::KvPagesOnly => None,
            };

            for &pg in &victim_pages[..num_pages] {
                pool.free_written_idle(pg)?;
                evicted += 1;
            }
            if let Some(tp) = tail_page {
                pool.free_written_idle(tp)?;
                evicted += 1;
            }

            self.bucket_remove(victim);
            self.unlink_child(parent, victim);
            self.free_slot(victim);

            if parent != 0 {
                let pi = parent as usize;
                if self.slots[pi].child_count == 0 && self.slots[pi].ref_count == 0 {
                    // Parent's last remaining child was just the LRU head, so parent stays oldest.
                    self.lru_push_head(parent);
                } else if self.slots[pi].child_count == 1 && self.slots[pi].ref_count == 0 {
                    self.try_merge_upward(parent);
                }
            }
        }
        Ok(evicted)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlightPolicy {
    Independent,
    UntilPrefillPublished,
    UntilRequestCompleted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FlightRole {
    Leader,
    Follower { leader_req_id: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightTicket {
    pub flight_id: u64,
    pub req_id: u64,
    pub role: FlightRole,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlightPromotion {
    pub flight_id: u64,
    pub new_leader_req_id: u64,
    pub waiting_followers: usize,
}

struct ActiveFlight {
    digest: PrefixDigest,
    policy: FlightPolicy,
    leader_req_id: u64,
    followers: VecDeque<u64>,
    prefill_published: bool,
}

#[derive(Default)]
pub struct PrefixFlight {
    next_id: u64,
    flights: HashMap<u64, ActiveFlight>,
    active_by_digest: HashMap<PrefixDigest, u64>,
}

impl PrefixFlight {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn active_count(&self) -> usize {
        self.flights.len()
    }

    pub fn register(
        &mut self,
        digest: PrefixDigest,
        req_id: u64,
        policy: FlightPolicy,
    ) -> FlightTicket {
        if policy != FlightPolicy::Independent
            && let Some(&flight_id) = self.active_by_digest.get(&digest)
            && let Some(entry) = self.flights.get_mut(&flight_id)
        {
            entry.followers.push_back(req_id);
            return FlightTicket {
                flight_id,
                req_id,
                role: FlightRole::Follower {
                    leader_req_id: entry.leader_req_id,
                },
            };
        }

        self.next_id += 1;
        let flight_id = self.next_id;
        self.flights.insert(
            flight_id,
            ActiveFlight {
                digest,
                policy,
                leader_req_id: req_id,
                followers: VecDeque::new(),
                prefill_published: false,
            },
        );
        if policy != FlightPolicy::Independent {
            self.active_by_digest.insert(digest, flight_id);
        }
        FlightTicket {
            flight_id,
            req_id,
            role: FlightRole::Leader,
        }
    }

    pub fn publish_prefill(&mut self, flight_id: u64) -> Result<Vec<u64>, SchedError> {
        let Some(entry) = self.flights.get_mut(&flight_id) else {
            return Err(SchedError::FlightNotFound(flight_id));
        };
        entry.prefill_published = true;
        if entry.policy == FlightPolicy::UntilRequestCompleted {
            return Ok(Vec::new());
        }
        let removed = self
            .flights
            .remove(&flight_id)
            .ok_or(SchedError::FlightNotFound(flight_id))?;
        if removed.policy != FlightPolicy::Independent {
            self.active_by_digest.remove(&removed.digest);
        }
        Ok(removed.followers.into_iter().collect())
    }

    pub fn complete_request(&mut self, flight_id: u64) -> Result<Vec<u64>, SchedError> {
        let removed = self
            .flights
            .remove(&flight_id)
            .ok_or(SchedError::FlightNotFound(flight_id))?;
        if removed.policy != FlightPolicy::Independent {
            self.active_by_digest.remove(&removed.digest);
        }
        Ok(removed.followers.into_iter().collect())
    }

    pub fn abort(
        &mut self,
        flight_id: u64,
        req_id: u64,
    ) -> Result<Option<FlightPromotion>, SchedError> {
        let Some(entry) = self.flights.get_mut(&flight_id) else {
            return Err(SchedError::FlightNotFound(flight_id));
        };
        if entry.leader_req_id == req_id {
            if let Some(new_leader) = entry.followers.pop_front() {
                entry.leader_req_id = new_leader;
                return Ok(Some(FlightPromotion {
                    flight_id,
                    new_leader_req_id: new_leader,
                    waiting_followers: entry.followers.len(),
                }));
            }
            let removed = self
                .flights
                .remove(&flight_id)
                .ok_or(SchedError::FlightNotFound(flight_id))?;
            if removed.policy != FlightPolicy::Independent {
                self.active_by_digest.remove(&removed.digest);
            }
            return Ok(None);
        }

        if let Some(pos) = entry.followers.iter().position(|&id| id == req_id) {
            entry.followers.remove(pos);
        }
        Ok(None)
    }
}
