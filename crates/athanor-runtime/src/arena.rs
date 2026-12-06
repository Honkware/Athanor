use crate::engine::RuntimeError;
use athanor_ir::arena::{ARENA_ALIGN, ArenaLayout, ArenaRegion, RegionId};
use athanor_ir::model::DType;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::mem::{align_of, size_of};
use std::ptr::NonNull;

pub trait ArenaScalar: Copy + 'static {
    const DTYPE: DType;
}

impl ArenaScalar for f32 {
    const DTYPE: DType = DType::F32;
}

impl ArenaScalar for i32 {
    const DTYPE: DType = DType::I32;
}

impl ArenaScalar for u32 {
    const DTYPE: DType = DType::U32;
}

/// 256-byte aligned host buffer matching device arena region offsets for zero-alloc decode steps.
pub struct AlignedHostArena {
    ptr: NonNull<u8>,
    layout: Layout,
    requested_bytes: usize,
}

// SAFETY: AlignedHostArena owns its heap allocation exclusively and only exposes borrows tied to &self or &mut self.
unsafe impl Send for AlignedHostArena {}
// SAFETY: AlignedHostArena has no interior mutability; shared references expose immutable byte/scalar views only.
unsafe impl Sync for AlignedHostArena {}

impl AlignedHostArena {
    pub fn new(bytes: usize) -> Result<Self, RuntimeError> {
        let alloc_bytes = bytes.max(ARENA_ALIGN);
        let layout = Layout::from_size_align(alloc_bytes, ARENA_ALIGN)
            .map_err(|e| RuntimeError::Arena(format!("invalid arena layout ({alloc_bytes} B): {e}")))?;
        // SAFETY: alloc_bytes >= ARENA_ALIGN > 0 and ARENA_ALIGN (256) is a power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or_else(|| {
            RuntimeError::Arena(format!("alloc_zeroed failed for {alloc_bytes} bytes"))
        })?;
        debug_assert_eq!((ptr.as_ptr() as usize) % ARENA_ALIGN, 0);
        Ok(Self {
            ptr,
            layout,
            requested_bytes: bytes,
        })
    }

    pub fn from_layout(arena_layout: &ArenaLayout) -> Result<Self, RuntimeError> {
        Self::new(arena_layout.peak_bytes)
    }

    pub fn byte_len(&self) -> usize {
        self.layout.size()
    }

    pub fn requested_bytes(&self) -> usize {
        self.requested_bytes
    }

    pub fn alignment(&self) -> usize {
        self.layout.align()
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn zero_all(&mut self) {
        // SAFETY: self.ptr is non-null and valid for writes across self.layout.size() bytes.
        unsafe {
            std::ptr::write_bytes(self.ptr.as_ptr(), 0, self.layout.size());
        }
    }

    pub fn ensure_capacity(&mut self, bytes: usize) -> Result<(), RuntimeError> {
        if bytes <= self.layout.size() {
            self.requested_bytes = self.requested_bytes.max(bytes);
            return Ok(());
        }
        *self = Self::new(bytes)?;
        Ok(())
    }

    fn validate_region<T: ArenaScalar>(
        &self,
        arena_layout: &ArenaLayout,
        id: RegionId,
    ) -> Result<(ArenaRegion, usize), RuntimeError> {
        let idx = id.0 as usize;
        let region = *arena_layout.regions.get(idx).ok_or_else(|| {
            RuntimeError::Arena(format!(
                "region id {} out of bounds (len {})",
                id.0,
                arena_layout.regions.len()
            ))
        })?;
        if region.dtype != T::DTYPE {
            return Err(RuntimeError::Arena(format!(
                "region {} dtype mismatch: expected {:?}, got {:?}",
                id.0,
                T::DTYPE,
                region.dtype
            )));
        }
        if !region.offset.is_multiple_of(ARENA_ALIGN) {
            return Err(RuntimeError::Arena(format!(
                "region {} offset {} is not {ARENA_ALIGN}-byte aligned",
                id.0, region.offset
            )));
        }
        let elem_size = size_of::<T>();
        if !region.bytes.is_multiple_of(elem_size) {
            return Err(RuntimeError::Arena(format!(
                "region {} byte length {} not divisible by element size {elem_size}",
                id.0, region.bytes
            )));
        }
        let end = region.offset.checked_add(region.bytes).ok_or_else(|| {
            RuntimeError::Arena(format!("region {} end offset overflow", id.0))
        })?;
        if end > self.layout.size() {
            return Err(RuntimeError::Arena(format!(
                "region {} range [{}, {}) exceeds arena size {}",
                id.0,
                region.offset,
                end,
                self.layout.size()
            )));
        }
        Ok((region, region.bytes / elem_size))
    }

    pub fn region_slice<T: ArenaScalar>(
        &self,
        arena_layout: &ArenaLayout,
        id: RegionId,
    ) -> Result<&[T], RuntimeError> {
        let (region, count) = self.validate_region::<T>(arena_layout, id)?;
        debug_assert!(align_of::<T>() <= ARENA_ALIGN);
        // SAFETY: validate_region confirmed 256-byte offset alignment (>= align_of::<T>()), bounds <= layout.size(),
        // matching DType, and zeroed/initialized byte backing owned by self.
        let slice = unsafe {
            std::slice::from_raw_parts(self.ptr.as_ptr().add(region.offset).cast::<T>(), count)
        };
        Ok(slice)
    }

    pub fn region_slice_mut<T: ArenaScalar>(
        &mut self,
        arena_layout: &ArenaLayout,
        id: RegionId,
    ) -> Result<&mut [T], RuntimeError> {
        let (region, count) = self.validate_region::<T>(arena_layout, id)?;
        debug_assert!(align_of::<T>() <= ARENA_ALIGN);
        // SAFETY: validate_region confirmed 256-byte offset alignment (>= align_of::<T>()), bounds <= layout.size(),
        // matching DType, and &mut self guarantees exclusive mutable access.
        let slice = unsafe {
            std::slice::from_raw_parts_mut(self.ptr.as_ptr().add(region.offset).cast::<T>(), count)
        };
        Ok(slice)
    }

    pub fn region_f32(
        &self,
        arena_layout: &ArenaLayout,
        id: RegionId,
    ) -> Result<&[f32], RuntimeError> {
        self.region_slice::<f32>(arena_layout, id)
    }

    pub fn region_f32_mut(
        &mut self,
        arena_layout: &ArenaLayout,
        id: RegionId,
    ) -> Result<&mut [f32], RuntimeError> {
        self.region_slice_mut::<f32>(arena_layout, id)
    }

    pub fn region_i32(
        &self,
        arena_layout: &ArenaLayout,
        id: RegionId,
    ) -> Result<&[i32], RuntimeError> {
        self.region_slice::<i32>(arena_layout, id)
    }

    pub fn region_i32_mut(
        &mut self,
        arena_layout: &ArenaLayout,
        id: RegionId,
    ) -> Result<&mut [i32], RuntimeError> {
        self.region_slice_mut::<i32>(arena_layout, id)
    }

    pub fn region_pair_f32_mut(
        &mut self,
        arena_layout: &ArenaLayout,
        first: RegionId,
        second: RegionId,
    ) -> Result<(&mut [f32], &mut [f32]), RuntimeError> {
        let (r0, c0) = self.validate_region::<f32>(arena_layout, first)?;
        let (r1, c1) = self.validate_region::<f32>(arena_layout, second)?;
        let end0 = r0.offset + r0.bytes;
        let end1 = r1.offset + r1.bytes;
        let disjoint = end0 <= r1.offset || end1 <= r0.offset;
        if !disjoint {
            return Err(RuntimeError::Arena(format!(
                "overlapping mutable arena regions {} and {}",
                first.0, second.0
            )));
        }
        let base = self.ptr.as_ptr();
        // SAFETY: disjoint check proves byte ranges [r0.offset..end0) and [r1.offset..end1) do not overlap,
        // both are 256-byte aligned and within layout.size(), and &mut self ensures exclusivity.
        unsafe {
            let s0 = std::slice::from_raw_parts_mut(base.add(r0.offset).cast::<f32>(), c0);
            let s1 = std::slice::from_raw_parts_mut(base.add(r1.offset).cast::<f32>(), c1);
            Ok((s0, s1))
        }
    }
}

impl Drop for AlignedHostArena {
    fn drop(&mut self) {
        // SAFETY: self.ptr was allocated with std::alloc::alloc_zeroed using self.layout and has not been freed.
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}
