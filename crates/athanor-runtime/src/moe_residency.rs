use crate::engine::RuntimeError;
use athanor_sched::moe_policy::{MoEDispatchPolicy, ResidencyTier};
use std::fs::File;
use std::mem::{align_of, size_of};
use std::os::unix::io::AsRawFd;

#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SeqCell {
    pub seq_id: u64,
    pub state_slot: u32,
    pub active_tokens: u32,
    pub last_expert_mask: u64,
    pub pinned_pages: u32,
    pub flags: u32,
    pub step_stamp: u64,
    pub _pad: [u64; 3],
}

const _: () = {
    assert!(size_of::<SeqCell>() == 64);
    assert!(align_of::<SeqCell>() == 64);
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidencyStats {
    pub zero_d2h_vacates: u64,
    pub d2h_copies: u64,
    pub h2d_copies: u64,
}

/// Tracks MoE expert residency tiers and enforces zero-D2H elastic VRAM eviction.
pub struct MoeResidencyPool {
    tiers: Vec<ResidencyTier>,
    backing_tiers: Vec<ResidencyTier>,
    free_elastic_slots: Vec<u32>,
    seq_cells: Vec<SeqCell>,
    stats: ResidencyStats,
}

impl MoeResidencyPool {
    pub fn new(
        backing_tiers: Vec<ResidencyTier>,
        initial_tiers: Vec<ResidencyTier>,
        elastic_vram_slots: u32,
        max_seq_cells: usize,
    ) -> Result<Self, RuntimeError> {
        if backing_tiers.len() != initial_tiers.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "backing_tiers len {} != initial_tiers len {}",
                backing_tiers.len(),
                initial_tiers.len()
            )));
        }
        for (idx, tier) in backing_tiers.iter().enumerate() {
            if tier.is_vram() {
                return Err(RuntimeError::InvalidArgument(format!(
                    "expert {idx} backing tier must reside outside VRAM"
                )));
            }
        }
        let mut used_elastic = vec![false; elastic_vram_slots as usize];
        for tier in &initial_tiers {
            if let ResidencyTier::VramElastic(slot) = *tier {
                let s = slot as usize;
                if s >= used_elastic.len() {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "elastic VRAM slot {slot} >= capacity {elastic_vram_slots}"
                    )));
                }
                if used_elastic[s] {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "duplicate initial elastic VRAM slot {slot}"
                    )));
                }
                used_elastic[s] = true;
            }
        }
        let mut free_elastic_slots = Vec::new();
        for (s, used) in used_elastic.iter().enumerate().rev() {
            if !*used {
                free_elastic_slots.push(s as u32);
            }
        }
        Ok(Self {
            tiers: initial_tiers,
            backing_tiers,
            free_elastic_slots,
            seq_cells: vec![SeqCell::default(); max_seq_cells],
            stats: ResidencyStats::default(),
        })
    }

    pub fn tiers(&self) -> &[ResidencyTier] {
        &self.tiers
    }

    pub fn backing_tiers(&self) -> &[ResidencyTier] {
        &self.backing_tiers
    }

    pub fn stats(&self) -> ResidencyStats {
        self.stats
    }

    pub fn seq_cells(&self) -> &[SeqCell] {
        &self.seq_cells
    }

    pub fn seq_cell(&self, idx: usize) -> Option<&SeqCell> {
        self.seq_cells.get(idx)
    }

    pub fn seq_cell_mut(&mut self, idx: usize) -> Option<&mut SeqCell> {
        self.seq_cells.get_mut(idx)
    }

    /// Vacates an elastic VRAM expert without any D2H copy since its backing tier holds immutable weights.
    pub fn vacate_elastic(&mut self, expert_id: usize) -> Result<ResidencyTier, RuntimeError> {
        let cur = *self.tiers.get(expert_id).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("expert_id {expert_id} out of bounds"))
        })?;
        let ResidencyTier::VramElastic(vram_slot) = cur else {
            return Err(RuntimeError::StateError(format!(
                "expert {expert_id} is {cur:?}, expected VramElastic for zero-D2H vacate"
            )));
        };
        let backing = self.backing_tiers[expert_id];
        self.tiers[expert_id] = backing;
        self.free_elastic_slots.push(vram_slot);
        self.stats.zero_d2h_vacates += 1;
        Ok(backing)
    }

    pub fn promote_to_elastic(&mut self, expert_id: usize) -> Result<u32, RuntimeError> {
        let cur = *self.tiers.get(expert_id).ok_or_else(|| {
            RuntimeError::InvalidArgument(format!("expert_id {expert_id} out of bounds"))
        })?;
        if cur.is_vram() {
            return Err(RuntimeError::StateError(format!(
                "expert {expert_id} is already in VRAM ({cur:?})"
            )));
        }
        let vram_slot = self.free_elastic_slots.pop().ok_or_else(|| {
            RuntimeError::StateError("no free elastic VRAM slot available".into())
        })?;
        self.tiers[expert_id] = ResidencyTier::VramElastic(vram_slot);
        self.stats.h2d_copies += 1;
        Ok(vram_slot)
    }

    pub fn swap_elastic(
        &mut self,
        promote_expert: usize,
        victim_expert: usize,
    ) -> Result<u32, RuntimeError> {
        self.vacate_elastic(victim_expert)?;
        self.promote_to_elastic(promote_expert)
    }

    pub fn apply_policy_swap(
        &mut self,
        policy: &mut impl MoEDispatchPolicy,
    ) -> Result<Option<(u32, u32)>, RuntimeError> {
        let Some((promote_id, victim_id)) = policy.recommend_swap(&self.tiers) else {
            return Ok(None);
        };
        self.swap_elastic(promote_id as usize, victim_id as usize)?;
        Ok(Some((promote_id, victim_id)))
    }
}

pub const NGRAM_SLOT_PAYLOAD_BYTES: usize = 64;

/// 96-byte fngine CLOCK cache slot holding n-gram row payload and eviction metadata.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NgramCacheSlot {
    pub key: u64,
    pub row_id: u64,
    pub file_offset: u64,
    pub clock_ref: u8,
    pub occupied: u8,
    pub byte_len: u16,
    pub hits: u32,
    pub data: [u8; NGRAM_SLOT_PAYLOAD_BYTES],
}

const _: () = {
    assert!(size_of::<NgramCacheSlot>() == 96);
};

impl Default for NgramCacheSlot {
    fn default() -> Self {
        Self {
            key: 0,
            row_id: 0,
            file_offset: 0,
            clock_ref: 0,
            occupied: 0,
            byte_len: 0,
            hits: 0,
            data: [0u8; NGRAM_SLOT_PAYLOAD_BYTES],
        }
    }
}

pub enum NgramBacking {
    InMemory {
        data: Vec<u8>,
        row_bytes: usize,
    },
    DiskFile {
        file: File,
        file_len: u64,
        row_bytes: usize,
    },
}

impl NgramBacking {
    pub fn row_bytes(&self) -> usize {
        match self {
            Self::InMemory { row_bytes, .. } | Self::DiskFile { row_bytes, .. } => *row_bytes,
        }
    }

    pub fn num_rows(&self) -> u64 {
        match self {
            Self::InMemory { data, row_bytes } => (data.len() / *row_bytes) as u64,
            Self::DiskFile {
                file_len,
                row_bytes,
                ..
            } => *file_len / (*row_bytes as u64),
        }
    }

    pub fn read_row(&self, row_id: u64, dst: &mut [u8]) -> Result<(), RuntimeError> {
        let row_bytes = self.row_bytes();
        if dst.len() < row_bytes {
            return Err(RuntimeError::InvalidArgument(format!(
                "dst buffer {} < row_bytes {row_bytes}",
                dst.len()
            )));
        }
        let off = row_id
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| RuntimeError::InvalidArgument("row offset overflow".into()))?;
        match self {
            Self::InMemory { data, .. } => {
                let start = off as usize;
                let end = start + row_bytes;
                let src = data.get(start..end).ok_or_else(|| {
                    RuntimeError::InvalidArgument(format!("in-memory row {row_id} out of bounds"))
                })?;
                dst[..row_bytes].copy_from_slice(src);
                Ok(())
            }
            Self::DiskFile { file, file_len, .. } => {
                let end = off
                    .checked_add(row_bytes as u64)
                    .ok_or_else(|| RuntimeError::InvalidArgument("disk read overflow".into()))?;
                if end > *file_len {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "disk row {row_id} range [{off}, {end}) exceeds file len {file_len}"
                    )));
                }
                let fd = file.as_raw_fd();
                let mut read_so_far = 0usize;
                while read_so_far < row_bytes {
                    let cur_off = (off + read_so_far as u64) as libc::off_t;
                    let rem = row_bytes - read_so_far;
                    // SAFETY: fd is an open valid File descriptor; dst[read_so_far..row_bytes] is valid for `rem` bytes.
                    let n = unsafe {
                        libc::pread(
                            fd,
                            dst.as_mut_ptr().add(read_so_far).cast::<libc::c_void>(),
                            rem,
                            cur_off,
                        )
                    };
                    if n < 0 {
                        let err = std::io::Error::last_os_error();
                        if err.kind() == std::io::ErrorKind::Interrupted {
                            continue;
                        }
                        return Err(RuntimeError::Io(err));
                    }
                    if n == 0 {
                        return Err(RuntimeError::StateError(format!(
                            "unexpected EOF in pread at offset {cur_off}"
                        )));
                    }
                    read_so_far += n as usize;
                }
                Ok(())
            }
        }
    }
}

/// Power-of-two linear-probing CLOCK cache with backward-shift deletion and pread backing.
pub struct NgramStore {
    slots: Vec<NgramCacheSlot>,
    mask: usize,
    len: usize,
    max_resident: usize,
    clock_hand: usize,
    evictions: u64,
    cache_hits: u64,
    cache_misses: u64,
    backing: NgramBacking,
}

impl NgramStore {
    pub fn new(capacity_pow2: usize, backing: NgramBacking) -> Result<Self, RuntimeError> {
        if capacity_pow2 < 4 || !capacity_pow2.is_power_of_two() {
            return Err(RuntimeError::InvalidArgument(format!(
                "NgramStore capacity {capacity_pow2} must be power of two >= 4"
            )));
        }
        let row_bytes = backing.row_bytes();
        if row_bytes == 0 || row_bytes > NGRAM_SLOT_PAYLOAD_BYTES {
            return Err(RuntimeError::InvalidArgument(format!(
                "row_bytes {row_bytes} must be in 1..={NGRAM_SLOT_PAYLOAD_BYTES}"
            )));
        }
        let max_resident = ((capacity_pow2 * 3) / 4).max(1);
        Ok(Self {
            slots: vec![NgramCacheSlot::default(); capacity_pow2],
            mask: capacity_pow2 - 1,
            len: 0,
            max_resident,
            clock_hand: 0,
            evictions: 0,
            cache_hits: 0,
            cache_misses: 0,
            backing,
        })
    }

    pub fn with_max_resident(
        capacity_pow2: usize,
        max_resident: usize,
        backing: NgramBacking,
    ) -> Result<Self, RuntimeError> {
        let mut store = Self::new(capacity_pow2, backing)?;
        if max_resident == 0 || max_resident >= capacity_pow2 {
            return Err(RuntimeError::InvalidArgument(format!(
                "max_resident {max_resident} must be in 1..{capacity_pow2}"
            )));
        }
        store.max_resident = max_resident;
        Ok(store)
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn cache_hits(&self) -> u64 {
        self.cache_hits
    }

    pub fn cache_misses(&self) -> u64 {
        self.cache_misses
    }

    pub fn row_bytes(&self) -> usize {
        self.backing.row_bytes()
    }

    #[inline]
    pub fn hash_2gram(t0: u32, t1: u32) -> u64 {
        let mut x = ((t0 as u64) << 32) | (t1 as u64);
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    #[inline]
    pub fn hash_3gram(t0: u32, t1: u32, t2: u32) -> u64 {
        let mut x = Self::hash_2gram(t0, t1) ^ (t2 as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    /// Maps each token position to `(2-gram row_id, 3-gram row_id)` in `0..num_rows`.
    pub fn ngram_row_ids(
        &self,
        tokens: &[u32],
        out_pairs: &mut [[u64; 2]],
    ) -> Result<(), RuntimeError> {
        let num_rows = self.backing.num_rows();
        if num_rows == 0 {
            return Err(RuntimeError::StateError("ngram backing has 0 rows".into()));
        }
        if out_pairs.len() < tokens.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "out_pairs len {} < tokens len {}",
                out_pairs.len(),
                tokens.len()
            )));
        }
        for (i, &t2) in tokens.iter().enumerate() {
            let t1 = if i >= 1 { tokens[i - 1] } else { 0 };
            let t0 = if i >= 2 { tokens[i - 2] } else { 0 };
            let r2 = Self::hash_2gram(t1, t2) % num_rows;
            let r3 = Self::hash_3gram(t0, t1, t2) % num_rows;
            out_pairs[i] = [r2, r3];
        }
        Ok(())
    }

    #[inline]
    fn key_for_row(row_id: u64) -> u64 {
        let mut x = row_id.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        (x ^ (x >> 31)) | 1
    }

    #[inline]
    fn home_slot(&self, key: u64) -> usize {
        (key as usize) & self.mask
    }

    fn find_slot(&self, key: u64, row_id: u64) -> Option<usize> {
        let mut idx = self.home_slot(key);
        for _ in 0..self.slots.len() {
            let slot = &self.slots[idx];
            if slot.occupied == 0 {
                return None;
            }
            if slot.key == key && slot.row_id == row_id {
                return Some(idx);
            }
            idx = (idx + 1) & self.mask;
        }
        None
    }

    fn delete_at_slot(&mut self, mut hole: usize) {
        self.slots[hole] = NgramCacheSlot::default();
        self.len -= 1;

        let mut cur = (hole + 1) & self.mask;
        while self.slots[cur].occupied != 0 {
            let home = self.home_slot(self.slots[cur].key);
            let dist_cur = cur.wrapping_sub(home) & self.mask;
            let dist_hole = hole.wrapping_sub(home) & self.mask;
            if dist_hole < dist_cur {
                self.slots[hole] = self.slots[cur];
                self.slots[cur] = NgramCacheSlot::default();
                hole = cur;
            }
            cur = (cur + 1) & self.mask;
        }
    }

    fn evict_one_clock(&mut self) -> Result<(), RuntimeError> {
        if self.len == 0 {
            return Err(RuntimeError::StateError("cannot evict from empty NgramStore".into()));
        }
        let max_scans = self.slots.len() * 2 + 1;
        for _ in 0..max_scans {
            let idx = self.clock_hand;
            self.clock_hand = (self.clock_hand + 1) & self.mask;
            if self.slots[idx].occupied == 0 {
                continue;
            }
            if self.slots[idx].clock_ref != 0 {
                self.slots[idx].clock_ref = 0;
                continue;
            }
            self.delete_at_slot(idx);
            self.evictions += 1;
            return Ok(());
        }
        Err(RuntimeError::StateError("CLOCK sweep failed to find victim".into()))
    }

    pub fn contains(&self, row_id: u64) -> bool {
        let key = Self::key_for_row(row_id);
        self.find_slot(key, row_id).is_some()
    }

    pub fn delete(&mut self, row_id: u64) -> bool {
        let key = Self::key_for_row(row_id);
        if let Some(idx) = self.find_slot(key, row_id) {
            self.delete_at_slot(idx);
            true
        } else {
            false
        }
    }

    pub fn get_or_load_row(&mut self, row_id: u64, dst: &mut [u8]) -> Result<bool, RuntimeError> {
        let row_bytes = self.backing.row_bytes();
        if dst.len() < row_bytes {
            return Err(RuntimeError::InvalidArgument(format!(
                "dst len {} < row_bytes {row_bytes}",
                dst.len()
            )));
        }
        let key = Self::key_for_row(row_id);
        if let Some(idx) = self.find_slot(key, row_id) {
            self.slots[idx].clock_ref = 1;
            self.slots[idx].hits = self.slots[idx].hits.saturating_add(1);
            dst[..row_bytes].copy_from_slice(&self.slots[idx].data[..row_bytes]);
            self.cache_hits += 1;
            return Ok(true);
        }

        self.cache_misses += 1;
        self.backing.read_row(row_id, dst)?;
        while self.len >= self.max_resident {
            self.evict_one_clock()?;
        }

        let mut idx = self.home_slot(key);
        for _ in 0..self.slots.len() {
            if self.slots[idx].occupied == 0 {
                let mut slot = NgramCacheSlot {
                    key,
                    row_id,
                    file_offset: row_id * (row_bytes as u64),
                    clock_ref: 1,
                    occupied: 1,
                    byte_len: row_bytes as u16,
                    hits: 1,
                    data: [0u8; NGRAM_SLOT_PAYLOAD_BYTES],
                };
                slot.data[..row_bytes].copy_from_slice(&dst[..row_bytes]);
                self.slots[idx] = slot;
                self.len += 1;
                return Ok(false);
            }
            idx = (idx + 1) & self.mask;
        }

        Err(RuntimeError::StateError("NgramStore full after CLOCK eviction".into()))
    }

    pub fn verify_probe_invariants(&self) -> Result<(), RuntimeError> {
        let mut counted = 0usize;
        for (idx, slot) in self.slots.iter().enumerate() {
            if slot.occupied == 0 {
                continue;
            }
            counted += 1;
            if self.find_slot(slot.key, slot.row_id) != Some(idx) {
                return Err(RuntimeError::StateError(format!(
                    "broken probe chain for row_id {} at slot {idx}",
                    slot.row_id
                )));
            }
        }
        if counted != self.len {
            return Err(RuntimeError::StateError(format!(
                "counted {counted} occupied slots != len {}",
                self.len
            )));
        }
        Ok(())
    }
}
