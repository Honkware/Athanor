use std::collections::{BTreeMap, HashMap};

const NONE_IDX: usize = usize::MAX;
const HASH_INIT: [u64; 2] = [0x6a09_e667_f3bc_c908, 0xbb67_ae85_84ca_a73b];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixMatch {
    pub slot_idx: usize,
    pub matched_tokens: usize,
}

struct SlotEntry<T> {
    tokens: Vec<u32>,
    payload: T,
    bytes: usize,
    hash: [u64; 2],
    prev: usize,
    next: usize,
}

pub struct PrefixSnapshotStore<T> {
    max_entries: usize,
    max_bytes: usize,
    slots: Vec<Option<SlotEntry<T>>>,
    free_slots: Vec<usize>,
    head: usize,
    tail: usize,
    by_hash: HashMap<[u64; 2], Vec<usize>>,
    active_lens: BTreeMap<usize, usize>,
    probe_buf: Vec<usize>,
    live_count: usize,
    total_bytes: usize,
    hits: u64,
    misses: u64,
}

#[inline]
fn hash_step(state: [u64; 2], tok: u32) -> [u64; 2] {
    let mix = |mut x: u64| -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    };
    let h0 = mix(state[0] ^ (tok as u64).wrapping_mul(0x517c_c1b7_2722_0a95));
    let h1 = mix(state[1] ^ (tok as u64) ^ h0.rotate_left(19));
    [h0, h1]
}

fn hash_tokens(tokens: &[u32]) -> [u64; 2] {
    let mut h = HASH_INIT;
    for &tok in tokens {
        h = hash_step(h, tok);
    }
    h
}

impl<T> PrefixSnapshotStore<T> {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            slots: Vec::new(),
            free_slots: Vec::new(),
            head: NONE_IDX,
            tail: NONE_IDX,
            by_hash: HashMap::new(),
            active_lens: BTreeMap::new(),
            probe_buf: Vec::new(),
            live_count: 0,
            total_bytes: 0,
            hits: 0,
            misses: 0,
        }
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn len(&self) -> usize {
        self.live_count
    }

    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.free_slots.clear();
        self.head = NONE_IDX;
        self.tail = NONE_IDX;
        self.by_hash.clear();
        self.active_lens.clear();
        self.probe_buf.clear();
        self.live_count = 0;
        self.total_bytes = 0;
    }

    fn touch_mru(&mut self, idx: usize) {
        if self.head == idx {
            return;
        }
        let (prev, next) = {
            let entry = self.slots[idx].as_ref().expect("live LRU slot");
            (entry.prev, entry.next)
        };
        if prev != NONE_IDX {
            self.slots[prev].as_mut().expect("prev slot").next = next;
        }
        if next != NONE_IDX {
            self.slots[next].as_mut().expect("next slot").prev = prev;
        }
        if self.tail == idx {
            self.tail = prev;
        }
        let old_head = self.head;
        if old_head != NONE_IDX {
            self.slots[old_head].as_mut().expect("head slot").prev = idx;
        } else {
            self.tail = idx;
        }
        let entry = self.slots[idx].as_mut().expect("live LRU slot");
        entry.prev = NONE_IDX;
        entry.next = old_head;
        self.head = idx;
    }

    fn evict_lru(&mut self) -> bool {
        let victim = self.tail;
        if victim == NONE_IDX {
            return false;
        }
        let entry = self.slots[victim].take().expect("tail slot occupied");
        if entry.prev != NONE_IDX {
            self.slots[entry.prev]
                .as_mut()
                .expect("prev slot occupied")
                .next = NONE_IDX;
        } else {
            self.head = NONE_IDX;
        }
        self.tail = entry.prev;

        if let Some(bucket) = self.by_hash.get_mut(&entry.hash) {
            bucket.retain(|&s| s != victim);
            if bucket.is_empty() {
                self.by_hash.remove(&entry.hash);
            }
        }
        let tok_len = entry.tokens.len();
        if let Some(cnt) = self.active_lens.get_mut(&tok_len) {
            *cnt -= 1;
            if *cnt == 0 {
                self.active_lens.remove(&tok_len);
            }
        }
        self.total_bytes -= entry.bytes;
        self.live_count -= 1;
        self.free_slots.push(victim);
        true
    }

    pub fn lookup_exact(&mut self, prompt: &[u32]) -> Option<&T> {
        if prompt.is_empty() || self.live_count == 0 {
            self.misses += 1;
            return None;
        }
        let hash = hash_tokens(prompt);
        let found = self.by_hash.get(&hash).and_then(|bucket| {
            bucket.iter().copied().find(|&slot_idx| {
                self.slots[slot_idx]
                    .as_ref()
                    .is_some_and(|e| e.tokens.as_slice() == prompt)
            })
        });
        if let Some(idx) = found {
            self.hits += 1;
            self.touch_mru(idx);
            return self.slots[idx].as_ref().map(|e| &e.payload);
        }
        self.misses += 1;
        None
    }

    pub fn lookup_longest_prefix(&mut self, prompt: &[u32]) -> Option<(usize, &T)> {
        if prompt.len() <= 1 || self.live_count == 0 {
            self.misses += 1;
            return None;
        }
        if self
            .active_lens
            .keys()
            .next()
            .is_none_or(|&min_len| min_len >= prompt.len())
        {
            self.misses += 1;
            return None;
        }

        // Hash prompt incrementally across cached prefix lengths < prompt.len() without slice copies.
        self.probe_buf.clear();
        let mut h = HASH_INIT;
        let mut cursor = 0usize;
        for (&target_len, _) in self.active_lens.range(1..prompt.len()) {
            while cursor < target_len {
                h = hash_step(h, prompt[cursor]);
                cursor += 1;
            }
            if let Some(bucket) = self.by_hash.get(&h) {
                for &slot_idx in bucket {
                    if self.slots[slot_idx]
                        .as_ref()
                        .is_some_and(|e| e.tokens.len() == target_len)
                    {
                        self.probe_buf.push(slot_idx);
                    }
                }
            }
        }

        let mut matched: Option<(usize, usize)> = None;
        for &slot_idx in self.probe_buf.iter().rev() {
            let entry = self.slots[slot_idx].as_ref().expect("probed slot");
            let len = entry.tokens.len();
            if entry.tokens.as_slice() == &prompt[..len] {
                matched = Some((len, slot_idx));
                break;
            }
        }
        self.probe_buf.clear();

        if let Some((matched_len, slot_idx)) = matched {
            self.hits += 1;
            self.touch_mru(slot_idx);
            return self.slots[slot_idx]
                .as_ref()
                .map(|e| (matched_len, &e.payload));
        }
        self.misses += 1;
        None
    }

    pub fn insert(&mut self, tokens: Vec<u32>, payload: T, bytes: usize) -> bool {
        if tokens.is_empty() || self.max_entries == 0 || bytes > self.max_bytes {
            return false;
        }
        let hash = hash_tokens(&tokens);
        let existing = self.by_hash.get(&hash).and_then(|bucket| {
            bucket.iter().copied().find(|&slot_idx| {
                self.slots[slot_idx]
                    .as_ref()
                    .is_some_and(|e| e.tokens == tokens)
            })
        });

        if let Some(idx) = existing {
            self.touch_mru(idx);
            let old_bytes = self.slots[idx].as_ref().expect("existing slot").bytes;
            self.total_bytes -= old_bytes;
            self.slots[idx].as_mut().expect("existing slot").bytes = 0;
            while self.total_bytes > self.max_bytes - bytes {
                if !self.evict_lru() {
                    break;
                }
            }
            let slot = self.slots[idx].as_mut().expect("existing slot");
            slot.payload = payload;
            slot.bytes = bytes;
            self.total_bytes += bytes;
            return true;
        }

        while self.live_count >= self.max_entries || self.total_bytes > self.max_bytes - bytes {
            if !self.evict_lru() {
                break;
            }
        }

        let tok_len = tokens.len();
        let slot_idx = if let Some(free) = self.free_slots.pop() {
            free
        } else {
            let idx = self.slots.len();
            self.slots.push(None);
            idx
        };

        let old_head = self.head;
        if old_head != NONE_IDX {
            self.slots[old_head].as_mut().expect("head slot").prev = slot_idx;
        } else {
            self.tail = slot_idx;
        }
        self.head = slot_idx;
        self.slots[slot_idx] = Some(SlotEntry {
            tokens,
            payload,
            bytes,
            hash,
            prev: NONE_IDX,
            next: old_head,
        });

        self.by_hash.entry(hash).or_default().push(slot_idx);
        *self.active_lens.entry(tok_len).or_insert(0) += 1;
        self.live_count += 1;
        self.total_bytes += bytes;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use athanor_sched::spec::SplitMix64;

    struct NaivePrefixOracle<T> {
        max_entries: usize,
        max_bytes: usize,
        // Ordered MRU (index 0) -> LRU (last index).
        entries: Vec<(Vec<u32>, T, usize)>,
        hits: u64,
        misses: u64,
    }

    impl<T: Clone> NaivePrefixOracle<T> {
        fn new(max_entries: usize, max_bytes: usize) -> Self {
            Self {
                max_entries,
                max_bytes,
                entries: Vec::new(),
                hits: 0,
                misses: 0,
            }
        }

        fn total_bytes(&self) -> usize {
            self.entries.iter().map(|e| e.2).sum()
        }

        fn lookup_exact(&mut self, prompt: &[u32]) -> Option<T> {
            if prompt.is_empty() {
                self.misses += 1;
                return None;
            }
            if let Some(pos) = self.entries.iter().position(|e| e.0.as_slice() == prompt) {
                let item = self.entries.remove(pos);
                let out = item.1.clone();
                self.entries.insert(0, item);
                self.hits += 1;
                Some(out)
            } else {
                self.misses += 1;
                None
            }
        }

        fn lookup_longest_prefix(&mut self, prompt: &[u32]) -> Option<(usize, T)> {
            if prompt.len() <= 1 {
                self.misses += 1;
                return None;
            }
            let best = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| e.0.len() < prompt.len() && prompt.starts_with(&e.0))
                .max_by_key(|(_, e)| e.0.len())
                .map(|(pos, e)| (pos, e.0.len()));
            if let Some((pos, len)) = best {
                let item = self.entries.remove(pos);
                let out = item.1.clone();
                self.entries.insert(0, item);
                self.hits += 1;
                Some((len, out))
            } else {
                self.misses += 1;
                None
            }
        }

        fn insert(&mut self, tokens: Vec<u32>, payload: T, bytes: usize) -> bool {
            if tokens.is_empty() || self.max_entries == 0 || bytes > self.max_bytes {
                return false;
            }
            if let Some(pos) = self.entries.iter().position(|e| e.0 == tokens) {
                let mut item = self.entries.remove(pos);
                item.1 = payload;
                item.2 = bytes;
                while self.total_bytes() > self.max_bytes - bytes {
                    self.entries.pop();
                }
                self.entries.insert(0, item);
                return true;
            }
            while self.entries.len() >= self.max_entries
                || self.total_bytes() > self.max_bytes - bytes
            {
                if self.entries.pop().is_none() {
                    break;
                }
            }
            self.entries.insert(0, (tokens, payload, bytes));
            true
        }

        fn clear(&mut self) {
            self.entries.clear();
        }
    }

    #[test]
    fn oracle_lcp_matches_linear_scan() {
        let mut store = PrefixSnapshotStore::<u64>::new(12, 1024);
        let mut oracle = NaivePrefixOracle::<u64>::new(12, 1024);
        let mut rng = SplitMix64(0x4154_484E_4F52_9001);

        // Controlled overlapping prefixes and exact-length non-matches.
        assert!(store.insert(vec![1, 2], 20, 64));
        assert!(oracle.insert(vec![1, 2], 20, 64));
        assert!(store.insert(vec![1, 2, 3, 4], 40, 96));
        assert!(oracle.insert(vec![1, 2, 3, 4], 40, 96));
        assert!(store.insert(vec![1, 2, 3, 9], 99, 96));
        assert!(oracle.insert(vec![1, 2, 3, 9], 99, 96));

        assert_eq!(store.lookup_longest_prefix(&[1, 2]), None);
        assert_eq!(oracle.lookup_longest_prefix(&[1, 2]), None);
        assert_eq!(
            store.lookup_longest_prefix(&[1, 2, 3, 4]).map(|(n, &v)| (n, v)),
            Some((2, 20))
        );
        assert_eq!(oracle.lookup_longest_prefix(&[1, 2, 3, 4]), Some((2, 20)));
        assert_eq!(
            store.lookup_longest_prefix(&[1, 2, 3, 4, 5]).map(|(n, &v)| (n, v)),
            Some((4, 40))
        );
        assert_eq!(
            oracle.lookup_longest_prefix(&[1, 2, 3, 4, 5]),
            Some((4, 40))
        );
        // Diverging cached prefix [1, 2, 3, 9] must not match [1, 2, 3, 8, 7]; falls back to [1, 2].
        assert_eq!(
            store.lookup_longest_prefix(&[1, 2, 3, 8, 7]).map(|(n, &v)| (n, v)),
            Some((2, 20))
        );
        assert_eq!(
            oracle.lookup_longest_prefix(&[1, 2, 3, 8, 7]),
            Some((2, 20))
        );

        let mut next_val = 100u64;
        for step in 0..2_000 {
            let len = 1 + (rng.next_u64() as usize % 8);
            let seq: Vec<u32> = (0..len).map(|_| (rng.next_u64() % 3) as u32).collect();
            let op = rng.next_u64() % 10;
            if op < 4 {
                next_val += 1;
                let bytes = 32 + ((rng.next_u64() as usize % 6) * 32);
                let ok_s = store.insert(seq.clone(), next_val, bytes);
                let ok_o = oracle.insert(seq, next_val, bytes);
                assert_eq!(ok_s, ok_o, "insert mismatch at step {step}");
            } else if op < 7 {
                let got_s = store.lookup_longest_prefix(&seq).map(|(l, &v)| (l, v));
                let got_o = oracle.lookup_longest_prefix(&seq);
                assert_eq!(got_s, got_o, "longest prefix mismatch at step {step}");
            } else if op < 9 {
                let got_s = store.lookup_exact(&seq).copied();
                let got_o = oracle.lookup_exact(&seq);
                assert_eq!(got_s, got_o, "exact lookup mismatch at step {step}");
            } else if step % 97 == 0 {
                store.clear();
                oracle.clear();
            }

            assert_eq!(store.len(), oracle.entries.len(), "len mismatch at {step}");
            assert_eq!(
                store.total_bytes(),
                oracle.total_bytes(),
                "bytes mismatch at {step}"
            );
            assert_eq!(store.hits(), oracle.hits, "hits mismatch at {step}");
            assert_eq!(store.misses(), oracle.misses, "misses mismatch at {step}");
        }
    }

    #[test]
    fn oracle_lru_eviction_entry_and_byte_caps() {
        let m = PrefixMatch {
            slot_idx: 1,
            matched_tokens: 4,
        };
        assert_eq!(m.slot_idx, 1);
        assert_eq!(m.matched_tokens, 4);

        // Zero capacity and empty/oversized insert rejections.
        let mut zero_cap = PrefixSnapshotStore::<u32>::new(0, 1024);
        assert!(!zero_cap.insert(vec![1], 1, 16));
        assert!(zero_cap.is_empty());

        let mut cap3 = PrefixSnapshotStore::<u32>::new(3, 1000);
        assert!(!cap3.insert(vec![], 1, 16));
        assert!(!cap3.insert(vec![1], 1, 1001));
        assert!(cap3.is_empty());

        assert!(cap3.insert(vec![1], 10, 100));
        assert!(cap3.insert(vec![2], 20, 100));
        assert!(cap3.insert(vec![3], 30, 100));
        // Touch [1] via lookup_exact so [2] becomes LRU.
        assert_eq!(cap3.lookup_exact(&[1]).copied(), Some(10));
        assert!(cap3.insert(vec![4], 40, 100));
        assert_eq!(cap3.len(), 3);
        assert_eq!(cap3.lookup_exact(&[2]).copied(), None);
        assert_eq!(cap3.lookup_exact(&[1]).copied(), Some(10));

        // Touch [3] via lookup_longest_prefix so [4] becomes LRU.
        assert_eq!(
            cap3.lookup_longest_prefix(&[3, 99]).map(|(n, &v)| (n, v)),
            Some((1, 30))
        );
        assert!(cap3.insert(vec![5], 50, 100));
        assert_eq!(cap3.lookup_exact(&[4]).copied(), None);
        assert_eq!(cap3.lookup_exact(&[3]).copied(), Some(30));

        // Oversized entry fails without evicting existing entries.
        assert!(!cap3.insert(vec![6], 60, 1001));
        assert_eq!(cap3.len(), 3);
        assert_eq!(cap3.total_bytes(), 300);

        // Byte cap eviction and in-place resize overwrite.
        let mut byte_cap = PrefixSnapshotStore::<u32>::new(8, 250);
        assert!(byte_cap.insert(vec![10], 1, 100));
        assert!(byte_cap.insert(vec![20], 2, 100));
        assert_eq!(byte_cap.total_bytes(), 200);
        // Inserting 100B evicts [10] (100B) so total stays 200 <= 250.
        assert!(byte_cap.insert(vec![30], 3, 100));
        assert_eq!(byte_cap.len(), 2);
        assert_eq!(byte_cap.total_bytes(), 200);
        assert_eq!(byte_cap.lookup_exact(&[10]).copied(), None);
        // Overwriting [20] with 200B promotes it and evicts [30].
        assert!(byte_cap.insert(vec![20], 22, 200));
        assert_eq!(byte_cap.len(), 1);
        assert_eq!(byte_cap.total_bytes(), 200);
        assert_eq!(byte_cap.lookup_exact(&[20]).copied(), Some(22));
        assert_eq!(byte_cap.lookup_exact(&[30]).copied(), None);
    }

    #[test]
    fn oracle_hits_misses_and_clear() {
        let mut store = PrefixSnapshotStore::<&'static str>::new(4, 512);
        assert!(store.is_empty());
        assert_eq!(store.hits(), 0);
        assert_eq!(store.misses(), 0);

        assert_eq!(store.lookup_longest_prefix(&[]), None);
        assert_eq!(store.lookup_longest_prefix(&[1]), None);
        assert_eq!(store.lookup_exact(&[]), None);
        assert_eq!(store.misses(), 3);

        assert!(store.insert(vec![10, 20], "sys", 128));
        assert!(!store.is_empty());
        assert_eq!(store.len(), 1);
        assert_eq!(store.total_bytes(), 128);

        // Exact length must miss lookup_longest_prefix but hit lookup_exact.
        assert_eq!(store.lookup_longest_prefix(&[10, 20]), None);
        assert_eq!(store.misses(), 4);
        assert_eq!(store.lookup_exact(&[10, 20]).copied(), Some("sys"));
        assert_eq!(store.hits(), 1);

        assert_eq!(
            store.lookup_longest_prefix(&[10, 20, 30]).map(|(n, &v)| (n, v)),
            Some((2, "sys"))
        );
        assert_eq!(store.hits(), 2);

        store.clear();
        assert!(store.is_empty());
        assert_eq!(store.len(), 0);
        assert_eq!(store.total_bytes(), 0);
        assert_eq!(store.lookup_exact(&[10, 20]), None);
        assert_eq!(store.lookup_longest_prefix(&[10, 20, 30]), None);
        assert_eq!(store.misses(), 6);
    }
}
