use crate::engine::RuntimeError;
use athanor_ir::model::{LayerKind, ModelConfig};
use serde::{Deserialize, Serialize};

pub const CONV_TAP_WIDTH: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StateSectionKind {
    Shareable,
    Clone,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateSectionDescriptor {
    pub name: String,
    pub kind: StateSectionKind,
    pub byte_len: usize,
    pub offset: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateSectionTable {
    sections: Vec<StateSectionDescriptor>,
    shareable_bytes: usize,
    clone_bytes: usize,
    total_bytes: usize,
}

impl StateSectionTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_model_config(
        cfg: &ModelConfig,
        page_tokens: u32,
        max_pages_per_slot: u32,
    ) -> Self {
        let mut table = Self::new();
        let kv_page_bytes: usize = cfg
            .layer_kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| !matches!(k, LayerKind::GatedDeltaNet { .. }))
            .map(|(l, _)| {
                let spec = cfg.layer_attn_spec(l);
                (page_tokens as usize)
                    * (spec.num_kv_heads as usize)
                    * (spec.head_dim as usize)
                    * 2
                    * std::mem::size_of::<f32>()
            })
            .sum();
        table.register(
            "kv_pages",
            StateSectionKind::Shareable,
            kv_page_bytes * (max_pages_per_slot as usize),
        );

        for (layer_idx, kind) in cfg.layer_kinds.iter().enumerate() {
            if let LayerKind::GatedDeltaNet {
                qk_heads,
                value_heads,
                state_dim,
                conv_width,
            } = *kind
            {
                let conv_ch = (2 * qk_heads + value_heads) as usize * state_dim as usize;
                let conv_bytes = conv_ch * (conv_width.max(1) as usize) * std::mem::size_of::<f32>();
                let s_bytes =
                    (state_dim as usize) * (state_dim as usize) * (value_heads as usize) * std::mem::size_of::<f32>();
                table.register(
                    format!("layer.{layer_idx}.gdn_conv"),
                    StateSectionKind::Clone,
                    conv_bytes,
                );
                table.register(
                    format!("layer.{layer_idx}.gdn_s"),
                    StateSectionKind::Clone,
                    s_bytes,
                );
            }
        }
        table.register(
            "hq_residual",
            StateSectionKind::Clone,
            (cfg.hidden_size as usize) * std::mem::size_of::<f32>(),
        );
        table
    }

    pub fn register(
        &mut self,
        name: impl Into<String>,
        kind: StateSectionKind,
        byte_len: usize,
    ) -> usize {
        let idx = self.sections.len();
        let offset = self.total_bytes;
        self.sections.push(StateSectionDescriptor {
            name: name.into(),
            kind,
            byte_len,
            offset,
        });
        match kind {
            StateSectionKind::Shareable => self.shareable_bytes += byte_len,
            StateSectionKind::Clone => self.clone_bytes += byte_len,
        }
        self.total_bytes += byte_len;
        idx
    }

    pub fn sections(&self) -> &[StateSectionDescriptor] {
        &self.sections
    }

    pub fn shareable_bytes(&self) -> usize {
        self.shareable_bytes
    }

    pub fn clone_bytes(&self) -> usize {
        self.clone_bytes
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn get(&self, name: &str) -> Option<&StateSectionDescriptor> {
        self.sections.iter().find(|s| s.name == name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdnLayerShape {
    pub layer_idx: usize,
    pub qk_heads: usize,
    pub value_heads: usize,
    pub state_dim: usize,
    pub conv_width: usize,
    pub conv_channels: usize,
    pub conv_elems: usize,
    pub s_elems: usize,
}

impl GdnLayerShape {
    pub fn from_layer_kind(layer_idx: usize, kind: LayerKind) -> Option<Self> {
        if let LayerKind::GatedDeltaNet {
            qk_heads,
            value_heads,
            state_dim,
            conv_width,
        } = kind
        {
            let qk = qk_heads as usize;
            let vh = value_heads as usize;
            let sd = state_dim as usize;
            let cw = conv_width.max(1) as usize;
            let conv_channels = (2 * qk + vh) * sd;
            Some(Self {
                layer_idx,
                qk_heads: qk,
                value_heads: vh,
                state_dim: sd,
                conv_width: cw,
                conv_channels,
                conv_elems: conv_channels * cw,
                s_elems: sd * sd * vh,
            })
        } else {
            None
        }
    }
}

pub struct HybridStatePool {
    max_slots: usize,
    page_size: usize,
    total_pages: usize,
    max_pages_per_slot: usize,
    num_kv_layers: usize,
    kv_layer_kv_heads: Vec<usize>,
    kv_layer_head_dims: Vec<usize>,
    kv_layer_kv_dims: Vec<usize>,
    kv_layer_page_offsets: Vec<usize>,
    kv_layer_map: Vec<Option<usize>>,
    gdn_layer_map: Vec<Option<usize>>,
    gdn_shapes: Vec<GdnLayerShape>,
    hidden_size: usize,
    // Pre-allocated KV page backing: [total_pages, sum_layers(page_size * kv_dim_l)]
    page_kv_elems: usize,
    k_pages: Vec<f32>,
    v_pages: Vec<f32>,
    page_refs: Vec<u32>,
    free_pages: Vec<u32>,
    // Per-slot tables (each Vec pre-allocated to max_pages_per_slot)
    slot_pages: Vec<Vec<u32>>,
    slot_seq_lens: Vec<usize>,
    // Per-slot GDN state laid out flat: [max_slots, sum_gdn_elems]
    conv_offsets: Vec<usize>,
    s_offsets: Vec<usize>,
    slot_conv_stride: usize,
    slot_s_stride: usize,
    gdn_conv: Vec<f32>,
    gdn_s: Vec<f32>,
    hq_residual: Vec<f32>,
    section_table: StateSectionTable,
}

impl HybridStatePool {
    pub fn new(
        cfg: &ModelConfig,
        max_slots: usize,
        page_size: usize,
        total_pages: usize,
    ) -> Result<Self, RuntimeError> {
        if max_slots == 0 || page_size == 0 {
            return Err(RuntimeError::InvalidArgument(
                "HybridStatePool requires max_slots > 0 and page_size > 0".into(),
            ));
        }
        let max_pages_per_slot = (cfg.max_seq_len as usize).div_ceil(page_size).max(1);
        let mut kv_layer_map = Vec::with_capacity(cfg.layer_kinds.len());
        let mut gdn_layer_map = Vec::with_capacity(cfg.layer_kinds.len());
        let mut gdn_shapes = Vec::new();
        let mut conv_offsets = Vec::new();
        let mut s_offsets = Vec::new();
        let mut slot_conv_stride = 0usize;
        let mut slot_s_stride = 0usize;
        let mut kv_idx = 0usize;
        let mut kv_layer_kv_heads = Vec::new();
        let mut kv_layer_head_dims = Vec::new();
        let mut kv_layer_kv_dims = Vec::new();
        let mut kv_layer_page_offsets = Vec::new();
        let mut page_kv_elems = 0usize;

        for (idx, &kind) in cfg.layer_kinds.iter().enumerate() {
            if let Some(shape) = GdnLayerShape::from_layer_kind(idx, kind) {
                let g_idx = gdn_shapes.len();
                conv_offsets.push(slot_conv_stride);
                s_offsets.push(slot_s_stride);
                slot_conv_stride += shape.conv_elems;
                slot_s_stride += shape.s_elems;
                gdn_shapes.push(shape);
                gdn_layer_map.push(Some(g_idx));
                kv_layer_map.push(None);
            } else {
                let spec = cfg.layer_attn_spec(idx);
                let kh = spec.num_kv_heads as usize;
                let hd = spec.head_dim as usize;
                let kd = kh * hd;
                kv_layer_kv_heads.push(kh);
                kv_layer_head_dims.push(hd);
                kv_layer_kv_dims.push(kd);
                kv_layer_page_offsets.push(page_kv_elems);
                page_kv_elems += page_size * kd;
                kv_layer_map.push(Some(kv_idx));
                gdn_layer_map.push(None);
                kv_idx += 1;
            }
        }

        let eff_pages = if kv_idx > 0 { total_pages.max(1) } else { 0 };
        let k_pages = vec![0.0f32; eff_pages * page_kv_elems];
        let v_pages = vec![0.0f32; eff_pages * page_kv_elems];
        let page_refs = vec![0u32; eff_pages];
        let mut free_pages = Vec::with_capacity(eff_pages);
        for p in (0..eff_pages).rev() {
            free_pages.push(p as u32);
        }

        let mut slot_pages = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            slot_pages.push(Vec::with_capacity(max_pages_per_slot));
        }

        let hidden_size = cfg.hidden_size as usize;
        let section_table =
            StateSectionTable::from_model_config(cfg, page_size as u32, max_pages_per_slot as u32);

        Ok(Self {
            max_slots,
            page_size,
            total_pages: eff_pages,
            max_pages_per_slot,
            num_kv_layers: kv_idx,
            kv_layer_kv_heads,
            kv_layer_head_dims,
            kv_layer_kv_dims,
            kv_layer_page_offsets,
            kv_layer_map,
            gdn_layer_map,
            gdn_shapes,
            hidden_size,
            page_kv_elems,
            k_pages,
            v_pages,
            page_refs,
            free_pages,
            slot_pages,
            slot_seq_lens: vec![0usize; max_slots],
            conv_offsets,
            s_offsets,
            slot_conv_stride,
            slot_s_stride,
            gdn_conv: vec![0.0f32; max_slots * slot_conv_stride],
            gdn_s: vec![0.0f32; max_slots * slot_s_stride],
            hq_residual: vec![0.0f32; max_slots * hidden_size],
            section_table,
        })
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn total_pages(&self) -> usize {
        self.total_pages
    }

    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn section_table(&self) -> &StateSectionTable {
        &self.section_table
    }

    pub fn gdn_shapes(&self) -> &[GdnLayerShape] {
        &self.gdn_shapes
    }

    pub fn kv_layer_index(&self, model_layer: usize) -> Option<usize> {
        self.kv_layer_map.get(model_layer).copied().flatten()
    }

    pub fn gdn_layer_index(&self, model_layer: usize) -> Option<usize> {
        self.gdn_layer_map.get(model_layer).copied().flatten()
    }

    pub fn seq_len(&self, slot: usize) -> Result<usize, RuntimeError> {
        self.slot_seq_lens
            .get(slot)
            .copied()
            .ok_or_else(|| RuntimeError::StateError(format!("slot {slot} out of bounds")))
    }

    pub fn set_seq_len(&mut self, slot: usize, len: usize) -> Result<(), RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::StateError(format!("slot {slot} out of bounds")));
        }
        self.slot_seq_lens[slot] = len;
        Ok(())
    }

    pub fn slot_page_ids(&self, slot: usize) -> Result<&[u32], RuntimeError> {
        self.slot_pages
            .get(slot)
            .map(Vec::as_slice)
            .ok_or_else(|| RuntimeError::StateError(format!("slot {slot} out of bounds")))
    }

    pub fn hq_residual(&self, slot: usize) -> Result<&[f32], RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::StateError(format!("slot {slot} out of bounds")));
        }
        let off = slot * self.hidden_size;
        Ok(&self.hq_residual[off..off + self.hidden_size])
    }

    pub fn hq_residual_mut(&mut self, slot: usize) -> Result<&mut [f32], RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::StateError(format!("slot {slot} out of bounds")));
        }
        let off = slot * self.hidden_size;
        Ok(&mut self.hq_residual[off..off + self.hidden_size])
    }

    pub fn gdn_state_slices_mut(
        &mut self,
        slot: usize,
        gdn_layer: usize,
    ) -> Result<(&mut [f32], &mut [f32]), RuntimeError> {
        if slot >= self.max_slots || gdn_layer >= self.gdn_shapes.len() {
            return Err(RuntimeError::StateError(format!(
                "invalid slot {slot} or gdn_layer {gdn_layer}"
            )));
        }
        let shape = self.gdn_shapes[gdn_layer];
        let conv_off = slot * self.slot_conv_stride + self.conv_offsets[gdn_layer];
        let s_off = slot * self.slot_s_stride + self.s_offsets[gdn_layer];
        Ok((
            &mut self.gdn_conv[conv_off..conv_off + shape.conv_elems],
            &mut self.gdn_s[s_off..s_off + shape.s_elems],
        ))
    }

    pub fn gdn_state_slices(
        &self,
        slot: usize,
        gdn_layer: usize,
    ) -> Result<(&[f32], &[f32]), RuntimeError> {
        if slot >= self.max_slots || gdn_layer >= self.gdn_shapes.len() {
            return Err(RuntimeError::StateError(format!(
                "invalid slot {slot} or gdn_layer {gdn_layer}"
            )));
        }
        let shape = self.gdn_shapes[gdn_layer];
        let conv_off = slot * self.slot_conv_stride + self.conv_offsets[gdn_layer];
        let s_off = slot * self.slot_s_stride + self.s_offsets[gdn_layer];
        Ok((
            &self.gdn_conv[conv_off..conv_off + shape.conv_elems],
            &self.gdn_s[s_off..s_off + shape.s_elems],
        ))
    }

    fn alloc_page(&mut self) -> Result<u32, RuntimeError> {
        let page = self.free_pages.pop().ok_or_else(|| {
            RuntimeError::StateError("HybridStatePool out of physical KV pages".into())
        })?;
        self.page_refs[page as usize] = 1;
        Ok(page)
    }

    fn release_page(&mut self, page: u32) {
        let p = page as usize;
        if p < self.page_refs.len() && self.page_refs[p] > 0 {
            self.page_refs[p] -= 1;
            if self.page_refs[p] == 0 {
                self.free_pages.push(page);
            }
        }
    }

    pub fn reset_slot(&mut self, slot: usize) -> Result<(), RuntimeError> {
        if slot >= self.max_slots {
            return Err(RuntimeError::StateError(format!("slot {slot} out of bounds")));
        }
        while let Some(pg) = self.slot_pages[slot].pop() {
            let p = pg as usize;
            if p < self.page_refs.len() && self.page_refs[p] > 0 {
                self.page_refs[p] -= 1;
                if self.page_refs[p] == 0 {
                    self.free_pages.push(pg);
                }
            }
        }
        self.slot_seq_lens[slot] = 0;
        if self.slot_conv_stride > 0 {
            let cs = slot * self.slot_conv_stride;
            self.gdn_conv[cs..cs + self.slot_conv_stride].fill(0.0);
        }
        if self.slot_s_stride > 0 {
            let ss = slot * self.slot_s_stride;
            self.gdn_s[ss..ss + self.slot_s_stride].fill(0.0);
        }
        let hs = slot * self.hidden_size;
        self.hq_residual[hs..hs + self.hidden_size].fill(0.0);
        Ok(())
    }

    pub fn clone_slot(&mut self, src_slot: usize, dst_slot: usize) -> Result<(), RuntimeError> {
        if src_slot >= self.max_slots || dst_slot >= self.max_slots {
            return Err(RuntimeError::StateError(format!(
                "clone_slot ({src_slot} -> {dst_slot}) out of bounds"
            )));
        }
        if src_slot == dst_slot {
            return Ok(());
        }
        self.reset_slot(dst_slot)?;
        let n_pages = self.slot_pages[src_slot].len();
        for i in 0..n_pages {
            let pg = self.slot_pages[src_slot][i];
            self.page_refs[pg as usize] += 1;
            self.slot_pages[dst_slot].push(pg);
        }
        self.slot_seq_lens[dst_slot] = self.slot_seq_lens[src_slot];
        if self.slot_conv_stride > 0 {
            let s_off = src_slot * self.slot_conv_stride;
            let d_off = dst_slot * self.slot_conv_stride;
            self.gdn_conv
                .copy_within(s_off..s_off + self.slot_conv_stride, d_off);
        }
        if self.slot_s_stride > 0 {
            let s_off = src_slot * self.slot_s_stride;
            let d_off = dst_slot * self.slot_s_stride;
            self.gdn_s
                .copy_within(s_off..s_off + self.slot_s_stride, d_off);
        }
        let hs_src = src_slot * self.hidden_size;
        let hs_dst = dst_slot * self.hidden_size;
        self.hq_residual
            .copy_within(hs_src..hs_src + self.hidden_size, hs_dst);
        Ok(())
    }

    pub fn kv_layer_dims(&self, kv_layer: usize) -> Option<(usize, usize)> {
        Some((
            *self.kv_layer_kv_heads.get(kv_layer)?,
            *self.kv_layer_head_dims.get(kv_layer)?,
        ))
    }

    pub fn write_kv(
        &mut self,
        slot: usize,
        kv_layer: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), RuntimeError> {
        if slot >= self.max_slots || kv_layer >= self.num_kv_layers {
            return Err(RuntimeError::StateError(format!(
                "write_kv invalid slot {slot} or kv_layer {kv_layer}"
            )));
        }
        let kv_dim = self.kv_layer_kv_dims[kv_layer];
        if k.len() != kv_dim || v.len() != kv_dim {
            return Err(RuntimeError::InvalidArgument(format!(
                "write_kv vector len mismatch: expected {kv_dim}, got ({}, {})",
                k.len(),
                v.len()
            )));
        }
        let page_idx = pos / self.page_size;
        let page_off = pos % self.page_size;
        if page_idx >= self.max_pages_per_slot {
            return Err(RuntimeError::StateError(format!(
                "position {pos} exceeds max_pages_per_slot {}",
                self.max_pages_per_slot
            )));
        }
        while self.slot_pages[slot].len() <= page_idx {
            let new_pg = self.alloc_page()?;
            self.slot_pages[slot].push(new_pg);
        }

        let mut phys_page = self.slot_pages[slot][page_idx];
        if self.page_refs[phys_page as usize] > 1 {
            // COW shared physical KV page before mutating.
            let fresh_pg = self.alloc_page()?;
            let src_start = (phys_page as usize) * self.page_kv_elems;
            let dst_start = (fresh_pg as usize) * self.page_kv_elems;
            self.k_pages
                .copy_within(src_start..src_start + self.page_kv_elems, dst_start);
            self.v_pages
                .copy_within(src_start..src_start + self.page_kv_elems, dst_start);
            self.release_page(phys_page);
            self.slot_pages[slot][page_idx] = fresh_pg;
            phys_page = fresh_pg;
        }

        let base = (phys_page as usize) * self.page_kv_elems
            + self.kv_layer_page_offsets[kv_layer]
            + page_off * kv_dim;
        self.k_pages[base..base + kv_dim].copy_from_slice(k);
        self.v_pages[base..base + kv_dim].copy_from_slice(v);
        Ok(())
    }

    pub fn read_kv_head(
        &self,
        slot: usize,
        kv_layer: usize,
        pos: usize,
        kv_head: usize,
    ) -> Result<(&[f32], &[f32]), RuntimeError> {
        let page_idx = pos / self.page_size;
        let page_off = pos % self.page_size;
        let phys_page = *self
            .slot_pages
            .get(slot)
            .and_then(|p| p.get(page_idx))
            .ok_or_else(|| {
                RuntimeError::StateError(format!("missing KV page for slot {slot} pos {pos}"))
            })? as usize;
        if kv_layer >= self.num_kv_layers || kv_head >= self.kv_layer_kv_heads[kv_layer] {
            return Err(RuntimeError::StateError(format!(
                "kv index out of range: layer {kv_layer}, head {kv_head}"
            )));
        }
        let kv_dim = self.kv_layer_kv_dims[kv_layer];
        let head_dim = self.kv_layer_head_dims[kv_layer];
        let head_off = phys_page * self.page_kv_elems
            + self.kv_layer_page_offsets[kv_layer]
            + page_off * kv_dim
            + kv_head * head_dim;
        Ok((
            &self.k_pages[head_off..head_off + head_dim],
            &self.v_pages[head_off..head_off + head_dim],
        ))
    }

    pub fn gdn_fold_buffers_mut(
        &mut self,
        gdn_layer: usize,
        src_slot: usize,
        dst_slot: usize,
    ) -> Result<FoldBuffersMut<'_>, RuntimeError> {
        if src_slot >= self.max_slots
            || dst_slot >= self.max_slots
            || gdn_layer >= self.gdn_shapes.len()
            || src_slot == dst_slot
        {
            return Err(RuntimeError::StateError(format!(
                "invalid COW fold slots src={src_slot}, dst={dst_slot}, layer={gdn_layer}"
            )));
        }
        let shape = self.gdn_shapes[gdn_layer];
        let c_src = src_slot * self.slot_conv_stride + self.conv_offsets[gdn_layer];
        let c_dst = dst_slot * self.slot_conv_stride + self.conv_offsets[gdn_layer];
        let s_src = src_slot * self.slot_s_stride + self.s_offsets[gdn_layer];
        let s_dst = dst_slot * self.slot_s_stride + self.s_offsets[gdn_layer];

        let (conv_src, conv_dst) = disjoint_split_slice(
            &mut self.gdn_conv,
            c_src,
            c_dst,
            shape.conv_elems,
        );
        let (s_src_slice, s_dst_slice) =
            disjoint_split_slice(&mut self.gdn_s, s_src, s_dst, shape.s_elems);
        Ok((s_src_slice, s_dst_slice, conv_src, conv_dst))
    }
}

pub type FoldBuffersMut<'a> = (&'a [f32], &'a mut [f32], &'a [f32], &'a mut [f32]);

fn disjoint_split_slice(
    buf: &mut [f32],
    src_off: usize,
    dst_off: usize,
    len: usize,
) -> (&[f32], &mut [f32]) {
    if src_off < dst_off {
        let (left, right) = buf.split_at_mut(dst_off);
        (&left[src_off..src_off + len], &mut right[..len])
    } else {
        let (left, right) = buf.split_at_mut(src_off);
        (&right[..len], &mut left[dst_off..dst_off + len])
    }
}

#[derive(Clone, Debug)]
pub struct GdnReplayRecords {
    pub qk_heads: usize,
    pub value_heads: usize,
    pub state_dim: usize,
    pub conv_channels: usize,
    pub max_window: usize,
    len: usize,
    conv_taps: Vec<f32>,
    keys: Vec<f32>,
    deltas: Vec<f32>,
    alphas: Vec<f32>,
}

impl GdnReplayRecords {
    pub fn new(
        qk_heads: usize,
        value_heads: usize,
        state_dim: usize,
        max_window: usize,
    ) -> Result<Self, RuntimeError> {
        if qk_heads == 0 || value_heads == 0 || state_dim == 0 || max_window == 0 {
            return Err(RuntimeError::InvalidArgument(
                "GdnReplayRecords dimensions must be non-zero".into(),
            ));
        }
        if !value_heads.is_multiple_of(qk_heads) {
            return Err(RuntimeError::InvalidArgument(format!(
                "value_heads {value_heads} must be divisible by qk_heads {qk_heads}"
            )));
        }
        let conv_channels = (2 * qk_heads + value_heads) * state_dim;
        Ok(Self {
            qk_heads,
            value_heads,
            state_dim,
            conv_channels,
            max_window,
            len: 0,
            conv_taps: vec![0.0f32; max_window * conv_channels],
            keys: vec![0.0f32; max_window * qk_heads * state_dim],
            deltas: vec![0.0f32; max_window * value_heads * state_dim],
            alphas: vec![0.0f32; max_window * value_heads],
        })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    pub fn push_step(
        &mut self,
        conv_tap: &[f32],
        key: &[f32],
        delta: &[f32],
        alpha: &[f32],
    ) -> Result<(), RuntimeError> {
        if self.len >= self.max_window {
            return Err(RuntimeError::StateError(format!(
                "GdnReplayRecords window overflow (max {})",
                self.max_window
            )));
        }
        let k_len = self.qk_heads * self.state_dim;
        let d_len = self.value_heads * self.state_dim;
        if conv_tap.len() != self.conv_channels
            || key.len() != k_len
            || delta.len() != d_len
            || alpha.len() != self.value_heads
        {
            return Err(RuntimeError::InvalidArgument(
                "GdnReplayRecords push_step slice length mismatch".into(),
            ));
        }
        let t = self.len;
        self.conv_taps[t * self.conv_channels..(t + 1) * self.conv_channels]
            .copy_from_slice(conv_tap);
        self.keys[t * k_len..(t + 1) * k_len].copy_from_slice(key);
        self.deltas[t * d_len..(t + 1) * d_len].copy_from_slice(delta);
        self.alphas[t * self.value_heads..(t + 1) * self.value_heads].copy_from_slice(alpha);
        self.len += 1;
        Ok(())
    }

    pub fn conv_at(&self, step: usize) -> &[f32] {
        let c = self.conv_channels;
        &self.conv_taps[step * c..(step + 1) * c]
    }

    pub fn key_at(&self, step: usize) -> &[f32] {
        let k = self.qk_heads * self.state_dim;
        &self.keys[step * k..(step + 1) * k]
    }

    pub fn delta_at(&self, step: usize) -> &[f32] {
        let d = self.value_heads * self.state_dim;
        &self.deltas[step * d..(step + 1) * d]
    }

    pub fn alpha_at(&self, step: usize) -> &[f32] {
        let v = self.value_heads;
        &self.alphas[step * v..(step + 1) * v]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FoldOutcome {
    pub s_writes: usize,
    pub conv_writes: usize,
    pub used_sequential_fallback: bool,
}

pub struct ReplaySsm {
    pub qk_heads: usize,
    pub value_heads: usize,
    pub state_dim: usize,
    pub conv_channels: usize,
    pub max_window: usize,
    s_work: Vec<f32>,
    conv_work: Vec<f32>,
    suffix: Vec<f32>,
    k_norm_work: Vec<f32>,
    v_pred_work: Vec<f32>,
    delta_work: Vec<f32>,
    q_norm_work: Vec<f32>,
}

impl ReplaySsm {
    pub fn new(
        qk_heads: usize,
        value_heads: usize,
        state_dim: usize,
        max_window: usize,
    ) -> Result<Self, RuntimeError> {
        if qk_heads == 0 || value_heads == 0 || state_dim == 0 || max_window == 0 {
            return Err(RuntimeError::InvalidArgument(
                "ReplaySsm dimensions must be non-zero".into(),
            ));
        }
        if !value_heads.is_multiple_of(qk_heads) {
            return Err(RuntimeError::InvalidArgument(format!(
                "value_heads {value_heads} must be divisible by qk_heads {qk_heads}"
            )));
        }
        let conv_channels = (2 * qk_heads + value_heads) * state_dim;
        Ok(Self {
            qk_heads,
            value_heads,
            state_dim,
            conv_channels,
            max_window,
            s_work: vec![0.0f32; value_heads * state_dim * state_dim],
            conv_work: vec![0.0f32; conv_channels * CONV_TAP_WIDTH],
            suffix: vec![0.0f32; max_window],
            k_norm_work: vec![0.0f32; max_window * qk_heads * state_dim],
            v_pred_work: vec![0.0f32; state_dim],
            delta_work: vec![0.0f32; value_heads * state_dim],
            q_norm_work: vec![0.0f32; state_dim],
        })
    }

    pub fn l2_norm_into(src: &[f32], dst: &mut [f32]) {
        let mut sq = 0.0f64;
        for &v in src {
            let vf = v as f64;
            sq += vf * vf;
        }
        let inv = ((sq + 1e-12_f64).sqrt().recip()) as f32;
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s * inv;
        }
    }

    /// Runs speculative verification on an immutable pre-step `(s_src, conv_src)` into scratch,
    /// recording `(conv, key, delta, alpha)` transitions into `records`.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_speculative_window(
        &mut self,
        s_src: &[f32],
        conv_src: &[f32],
        conv_taps: &[f32],
        q_vecs: &[f32],
        k_vecs: &[f32],
        v_vecs: &[f32],
        betas: &[f32],
        alphas: &[f32],
        steps: usize,
        out_y: &mut [f32],
        records: &mut GdnReplayRecords,
    ) -> Result<(), RuntimeError> {
        let s_len = self.value_heads * self.state_dim * self.state_dim;
        let conv_len = self.conv_channels * CONV_TAP_WIDTH;
        let qk_len = self.qk_heads * self.state_dim;
        let v_len = self.value_heads * self.state_dim;
        if steps > self.max_window || steps > records.max_window {
            return Err(RuntimeError::InvalidArgument(format!(
                "verify steps {steps} exceeds max_window {}",
                self.max_window
            )));
        }
        if s_src.len() != s_len
            || conv_src.len() != conv_len
            || conv_taps.len() < steps * self.conv_channels
            || q_vecs.len() < steps * qk_len
            || k_vecs.len() < steps * qk_len
            || v_vecs.len() < steps * v_len
            || betas.len() < steps * self.value_heads
            || alphas.len() < steps * self.value_heads
            || out_y.len() < steps * v_len
        {
            return Err(RuntimeError::InvalidArgument(
                "verify_speculative_window buffer length mismatch".into(),
            ));
        }

        // Pre-step state s_src and conv_src remain untouched; copy to scratch work buffers.
        self.s_work.copy_from_slice(s_src);
        self.conv_work.copy_from_slice(conv_src);
        records.clear();

        let group_size = self.value_heads / self.qk_heads;
        let d = self.state_dim;
        let q_scale = (d as f32).sqrt().recip();

        for t in 0..steps {
            let tap = &conv_taps[t * self.conv_channels..(t + 1) * self.conv_channels];
            for (ch, &tap_v) in tap.iter().enumerate().take(self.conv_channels) {
                let base = ch * CONV_TAP_WIDTH;
                self.conv_work[base] = self.conv_work[base + 1];
                self.conv_work[base + 1] = self.conv_work[base + 2];
                self.conv_work[base + 2] = tap_v;
            }

            let q_step = &q_vecs[t * qk_len..(t + 1) * qk_len];
            let k_step = &k_vecs[t * qk_len..(t + 1) * qk_len];
            let v_step = &v_vecs[t * v_len..(t + 1) * v_len];
            let beta_step = &betas[t * self.value_heads..(t + 1) * self.value_heads];
            let alpha_step = &alphas[t * self.value_heads..(t + 1) * self.value_heads];
            let y_step = &mut out_y[t * v_len..(t + 1) * v_len];

            for vh in 0..self.value_heads {
                let kh = vh / group_size;
                let k_h = &k_step[kh * d..(kh + 1) * d];
                let q_h = &q_step[kh * d..(kh + 1) * d];
                let k_norm = &mut self.k_norm_work[..d];
                Self::l2_norm_into(k_h, k_norm);
                Self::l2_norm_into(q_h, &mut self.q_norm_work);
                for qv in &mut self.q_norm_work {
                    *qv *= q_scale;
                }

                let s_head = &mut self.s_work[vh * d * d..(vh + 1) * d * d];
                let alpha = alpha_step[vh];
                let beta = beta_step[vh];

                for i in 0..d {
                    let row = &s_head[i * d..(i + 1) * d];
                    let mut pred = 0.0f32;
                    for j in 0..d {
                        pred += (alpha * row[j]) * k_norm[j];
                    }
                    self.v_pred_work[i] = pred;
                }

                let v_h = &v_step[vh * d..(vh + 1) * d];
                let delta_h = &mut self.delta_work[vh * d..(vh + 1) * d];
                for i in 0..d {
                    let dl = beta * (v_h[i] - self.v_pred_work[i]);
                    delta_h[i] = dl;
                    let row = &mut s_head[i * d..(i + 1) * d];
                    let mut y_acc = 0.0f32;
                    for j in 0..d {
                        let next_s = alpha * row[j] + dl * k_norm[j];
                        row[j] = next_s;
                        y_acc += next_s * self.q_norm_work[j];
                    }
                    y_step[vh * d + i] = y_acc;
                }
            }

            records.push_step(tap, k_step, &self.delta_work, alpha_step)?;
        }
        Ok(())
    }

    pub fn publish_conv(
        &self,
        conv_src: Option<&[f32]>,
        conv_dst: &mut [f32],
        records: &GdnReplayRecords,
        commit: usize,
    ) -> Result<usize, RuntimeError> {
        if commit == 0 {
            return Ok(0);
        }
        if commit > records.len() {
            return Err(RuntimeError::InvalidArgument(format!(
                "publish_conv commit {commit} > recorded len {}",
                records.len()
            )));
        }
        let expected_len = self.conv_channels * CONV_TAP_WIDTH;
        if conv_dst.len() != expected_len
            || conv_src.is_some_and(|s| s.len() != expected_len)
        {
            return Err(RuntimeError::InvalidArgument(
                "publish_conv buffer size mismatch".into(),
            ));
        }

        if commit >= 3 {
            let t0 = records.conv_at(commit - 3);
            let t1 = records.conv_at(commit - 2);
            let t2 = records.conv_at(commit - 1);
            for ch in 0..self.conv_channels {
                let base = ch * CONV_TAP_WIDTH;
                conv_dst[base] = t0[ch];
                conv_dst[base + 1] = t1[ch];
                conv_dst[base + 2] = t2[ch];
            }
        } else if commit == 2 {
            let u0 = records.conv_at(0);
            let u1 = records.conv_at(1);
            for ch in 0..self.conv_channels {
                let base = ch * CONV_TAP_WIDTH;
                let src_t2 = match conv_src {
                    Some(src) => src[base + 2],
                    None => conv_dst[base + 2],
                };
                conv_dst[base] = src_t2;
                conv_dst[base + 1] = u0[ch];
                conv_dst[base + 2] = u1[ch];
            }
        } else {
            let u0 = records.conv_at(0);
            for (ch, &u_val) in u0.iter().enumerate().take(self.conv_channels) {
                let base = ch * CONV_TAP_WIDTH;
                let (src_t1, src_t2) = match conv_src {
                    Some(src) => (src[base + 1], src[base + 2]),
                    None => (conv_dst[base + 1], conv_dst[base + 2]),
                };
                conv_dst[base] = src_t1;
                conv_dst[base + 1] = src_t2;
                conv_dst[base + 2] = u_val;
            }
        }
        Ok(expected_len)
    }

    // SOURCE_REF: Neroued/ninfer/src/ops/linear_attention/gated_delta_net/replay/fold_io.cuh
    pub fn fold_window(
        &mut self,
        s_src: Option<&[f32]>,
        s_dst: &mut [f32],
        conv_src: Option<&[f32]>,
        conv_dst: &mut [f32],
        records: &GdnReplayRecords,
        commit: usize,
    ) -> Result<FoldOutcome, RuntimeError> {
        if commit == 0 {
            // O(1) zero-write rollback when zero draft tokens are committed.
            return Ok(FoldOutcome {
                s_writes: 0,
                conv_writes: 0,
                used_sequential_fallback: false,
            });
        }
        if commit > records.len() || commit > self.max_window {
            return Err(RuntimeError::InvalidArgument(format!(
                "fold_window commit {commit} invalid for len {} max {}",
                records.len(),
                self.max_window
            )));
        }
        let d = self.state_dim;
        let s_len = self.value_heads * d * d;
        if s_dst.len() != s_len || s_src.is_some_and(|s| s.len() != s_len) {
            return Err(RuntimeError::InvalidArgument(
                "fold_window S buffer length mismatch".into(),
            ));
        }

        let conv_writes = self.publish_conv(conv_src, conv_dst, records, commit)?;
        let qk_len = self.qk_heads * d;
        for t in 0..commit {
            let k_t = records.key_at(t);
            let kn_t = &mut self.k_norm_work[t * qk_len..(t + 1) * qk_len];
            for kh in 0..self.qk_heads {
                Self::l2_norm_into(&k_t[kh * d..(kh + 1) * d], &mut kn_t[kh * d..(kh + 1) * d]);
            }
        }

        let group_size = self.value_heads / self.qk_heads;
        let mut used_sequential_fallback = false;

        for vh in 0..self.value_heads {
            let kh = vh / group_size;
            self.suffix[commit - 1] = 1.0f32;
            let mut min_suffix = 1.0f32;
            for t in (0..commit - 1).rev() {
                let a_next = records.alpha_at(t + 1)[vh];
                let prod = self.suffix[t + 1] * a_next;
                self.suffix[t] = prod;
                if !prod.is_finite() || prod < min_suffix {
                    min_suffix = prod;
                }
            }
            let total_decay = self.suffix[0] * records.alpha_at(0)[vh];
            let needs_fallback = !total_decay.is_finite()
                || total_decay < f32::MIN_POSITIVE
                || !min_suffix.is_finite()
                || min_suffix < f32::MIN_POSITIVE;

            let head_off = vh * d * d;
            let dst_head = &mut s_dst[head_off..head_off + d * d];
            if needs_fallback {
                used_sequential_fallback = true;
                if let Some(src_all) = s_src {
                    dst_head.copy_from_slice(&src_all[head_off..head_off + d * d]);
                }
                for t in 0..commit {
                    let alpha = records.alpha_at(t)[vh];
                    let delta = &records.delta_at(t)[vh * d..(vh + 1) * d];
                    let kn = &self.k_norm_work[t * qk_len + kh * d..t * qk_len + (kh + 1) * d];
                    for i in 0..d {
                        let dl = delta[i];
                        let row = &mut dst_head[i * d..(i + 1) * d];
                        for j in 0..d {
                            row[j] = alpha * row[j] + dl * kn[j];
                        }
                    }
                }
            } else {
                let src_head = s_src.map(|all| &all[head_off..head_off + d * d]);
                for i in 0..d {
                    let dst_row = &mut dst_head[i * d..(i + 1) * d];
                    for j in 0..d {
                        let s0 = match src_head {
                            Some(src) => src[i * d + j],
                            None => dst_row[j],
                        };
                        let mut acc = 0.0f32;
                        for t in 0..commit {
                            let dl = records.delta_at(t)[vh * d + i];
                            let kn = self.k_norm_work[t * qk_len + kh * d + j];
                            acc += dl * (self.suffix[t] * kn);
                        }
                        dst_row[j] = total_decay * s0 + acc;
                    }
                }
            }
        }

        Ok(FoldOutcome {
            s_writes: s_len,
            conv_writes,
            used_sequential_fallback,
        })
    }

    pub fn fold_window_inplace(
        &mut self,
        s: &mut [f32],
        conv: &mut [f32],
        records: &GdnReplayRecords,
        commit: usize,
    ) -> Result<FoldOutcome, RuntimeError> {
        self.fold_window(None, s, None, conv, records, commit)
    }

    pub fn fold_window_cow(
        &mut self,
        s_src: &[f32],
        s_dst: &mut [f32],
        conv_src: &[f32],
        conv_dst: &mut [f32],
        records: &GdnReplayRecords,
        commit: usize,
    ) -> Result<FoldOutcome, RuntimeError> {
        self.fold_window(Some(s_src), s_dst, Some(conv_src), conv_dst, records, commit)
    }

    pub fn fold_pool_slot(
        &mut self,
        pool: &mut HybridStatePool,
        gdn_layer: usize,
        src_slot: usize,
        dst_slot: usize,
        records: &GdnReplayRecords,
        commit: usize,
    ) -> Result<FoldOutcome, RuntimeError> {
        if commit == 0 {
            return Ok(FoldOutcome {
                s_writes: 0,
                conv_writes: 0,
                used_sequential_fallback: false,
            });
        }
        if src_slot == dst_slot {
            let (conv, s) = pool.gdn_state_slices_mut(src_slot, gdn_layer)?;
            self.fold_window(None, s, None, conv, records, commit)
        } else {
            let (s_src, s_dst, conv_src, conv_dst) =
                pool.gdn_fold_buffers_mut(gdn_layer, src_slot, dst_slot)?;
            self.fold_window(Some(s_src), s_dst, Some(conv_src), conv_dst, records, commit)
        }
    }

    pub fn sequential_reference_fold(
        &self,
        s_src: &[f32],
        s_dst: &mut [f32],
        conv_src: &[f32],
        conv_dst: &mut [f32],
        records: &GdnReplayRecords,
        commit: usize,
    ) -> Result<(), RuntimeError> {
        if commit == 0 {
            return Ok(());
        }
        let d = self.state_dim;
        s_dst.copy_from_slice(s_src);
        conv_dst.copy_from_slice(conv_src);
        let group_size = self.value_heads / self.qk_heads;
        let mut k_norm = vec![0.0f32; d];

        for t in 0..commit {
            let tap = records.conv_at(t);
            for (ch, &tap_v) in tap.iter().enumerate().take(self.conv_channels) {
                let base = ch * CONV_TAP_WIDTH;
                conv_dst[base] = conv_dst[base + 1];
                conv_dst[base + 1] = conv_dst[base + 2];
                conv_dst[base + 2] = tap_v;
            }
            let k_t = records.key_at(t);
            let d_t = records.delta_at(t);
            let a_t = records.alpha_at(t);
            for vh in 0..self.value_heads {
                let kh = vh / group_size;
                Self::l2_norm_into(&k_t[kh * d..(kh + 1) * d], &mut k_norm);
                let alpha = a_t[vh];
                let head = &mut s_dst[vh * d * d..(vh + 1) * d * d];
                for i in 0..d {
                    let dl = d_t[vh * d + i];
                    for j in 0..d {
                        head[i * d + j] = alpha * head[i * d + j] + dl * k_norm[j];
                    }
                }
            }
        }
        Ok(())
    }
}
