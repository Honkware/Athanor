use crate::model::DType;
use serde::{Deserialize, Serialize};

// SOURCE_REF: Neroued/ninfer/src/core/arena.h
// SOURCE_REF: satellitedown/cinference/src/core/layout.h
pub const ARENA_ALIGN: usize = 256;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct RegionId(pub u32);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ArenaRegion {
    pub offset: usize,
    pub bytes: usize,
    pub dtype: DType,
    pub shape: [u32; 4],
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ArenaLayout {
    pub peak_bytes: usize,
    pub regions: Vec<ArenaRegion>,
}

impl ArenaLayout {
    pub fn region(&self, id: RegionId) -> ArenaRegion {
        self.regions[id.0 as usize]
    }
}

/// Dry-run counterpart of host and device arenas; guarantees identical 256-byte aligned offsets.
#[derive(Default)]
pub struct LayoutBuilder {
    cursor: usize,
    peak: usize,
    regions: Vec<ArenaRegion>,
}

impl LayoutBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn alloc(&mut self, dtype: DType, shape: [u32; 4], align: usize) -> RegionId {
        let eff_align = align.max(ARENA_ALIGN);
        assert!(eff_align.is_power_of_two(), "alignment must be power of two");
        let bytes = dtype.byte_len(shape);
        let mask = eff_align - 1;
        let start = (self.cursor + mask) & !mask;
        self.cursor = start.checked_add(bytes).expect("arena layout overflow");
        self.peak = self.peak.max(self.cursor);
        let id = RegionId(self.regions.len() as u32);
        self.regions.push(ArenaRegion {
            offset: start,
            bytes,
            dtype,
            shape,
        });
        id
    }

    pub fn checkpoint(&self) -> usize {
        self.cursor
    }

    pub fn rewind(&mut self, saved: usize) {
        assert!(saved <= self.cursor, "cannot rewind past active cursor");
        self.cursor = saved;
    }

    pub fn finish(self) -> ArenaLayout {
        ArenaLayout {
            peak_bytes: self.peak,
            regions: self.regions,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct StaticFrameLayout {
    pub batch_slots: u32,
    pub input_ids: RegionId,
    pub positions: RegionId,
    pub slot_indices: RegionId,
    pub kv_seqlens: RegionId,
    pub block_table: RegionId,
    pub logits: RegionId,
    pub next_tokens: RegionId,
}

impl StaticFrameLayout {
    pub fn build(
        builder: &mut LayoutBuilder,
        batch_slots: u32,
        max_slots: u32,
        max_pages: u32,
        vocab_size: u32,
    ) -> Self {
        Self {
            batch_slots,
            input_ids: builder.alloc(DType::I32, [batch_slots, 1, 1, 1], ARENA_ALIGN),
            positions: builder.alloc(DType::I32, [batch_slots, 1, 1, 1], ARENA_ALIGN),
            slot_indices: builder.alloc(DType::I32, [batch_slots, 1, 1, 1], ARENA_ALIGN),
            kv_seqlens: builder.alloc(DType::I32, [max_slots, 1, 1, 1], ARENA_ALIGN),
            block_table: builder.alloc(DType::I32, [max_slots, max_pages, 1, 1], ARENA_ALIGN),
            logits: builder.alloc(DType::F32, [batch_slots, vocab_size, 1, 1], ARENA_ALIGN),
            next_tokens: builder.alloc(DType::I32, [batch_slots, 1, 1, 1], ARENA_ALIGN),
        }
    }
}
