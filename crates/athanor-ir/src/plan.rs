use crate::arena::{ARENA_ALIGN, ArenaLayout, LayoutBuilder, RegionId, StaticFrameLayout};
use crate::model::{DType, LayerKind, ModelConfig};
use serde::{Deserialize, Serialize};

// SOURCE_REF: Neroued/ninfer/include/ninfer/ops/context_bucket.h
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[repr(u8)]
pub enum ContextBucket {
    K2 = 0,
    K8 = 1,
    K16 = 2,
    K32 = 3,
    K64 = 4,
    K128 = 5,
    K256 = 6,
    K512 = 7,
    M1 = 8,
}

impl ContextBucket {
    pub const fn max_tokens(self) -> u32 {
        match self {
            Self::K2 => 2_048,
            Self::K8 => 8_192,
            Self::K16 => 16_384,
            Self::K32 => 32_768,
            Self::K64 => 65_536,
            Self::K128 => 131_072,
            Self::K256 => 262_144,
            Self::K512 => 524_288,
            Self::M1 => 1_048_576,
        }
    }

    pub const fn for_seq_len(len: u32) -> Self {
        if len <= 2_048 {
            Self::K2
        } else if len <= 8_192 {
            Self::K8
        } else if len <= 16_384 {
            Self::K16
        } else if len <= 32_768 {
            Self::K32
        } else if len <= 65_536 {
            Self::K64
        } else if len <= 131_072 {
            Self::K128
        } else if len <= 262_144 {
            Self::K256
        } else if len <= 524_288 {
            Self::K512
        } else {
            Self::M1
        }
    }
}

// SOURCE_REF: Neroued/ninfer/src/models/common/batch.cpp
pub struct BatchLadder;

impl BatchLadder {
    pub fn build(capacity: u32) -> Vec<u32> {
        if capacity == 0 {
            return Vec::new();
        }
        let mut ladder = Vec::new();
        for rows in 1..=capacity.min(8) {
            ladder.push(rows);
        }
        let mut base = 8u32;
        while base < capacity {
            for step in 1..=4 {
                let rows = base + (base * step) / 4;
                if rows >= capacity {
                    if ladder.last().copied() != Some(capacity) {
                        ladder.push(capacity);
                    }
                    return ladder;
                }
                if ladder.last().copied() != Some(rows) {
                    ladder.push(rows);
                }
            }
            base *= 2;
        }
        ladder
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct PatchSiteId(pub u16);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct WeightId(pub u32);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct TopologySignature(pub u64);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum DecodeOp {
    RmsNormResidual {
        x: RegionId,
        res: Option<RegionId>,
        w: WeightId,
        out: RegionId,
        res_out: RegionId,
        eps: f32,
    },
    QkvProj {
        layer: u16,
        x: RegionId,
        w_qkv: WeightId,
        out_qkv: RegionId,
    },
    QkRmsNormRope {
        layer: u16,
        qkv: RegionId,
        pos: RegionId,
        q_out: RegionId,
        k_out: RegionId,
    },
    FusedDecodeAttnKvAppend {
        site: PatchSiteId,
        layer: u16,
        q: RegionId,
        k: RegionId,
        v: RegionId,
        window: u32,
        ring: u32,
        page_size: u32,
        out: RegionId,
    },
    GatedDeltaNetStep {
        layer: u16,
        x: RegionId,
        out: RegionId,
    },
    DenseMlp {
        layer: u16,
        x: RegionId,
        out: RegionId,
    },
    MoeRouteAndCombine {
        layer: u16,
        x: RegionId,
        out: RegionId,
    },
    LmHead {
        x: RegionId,
        logits: RegionId,
    },
    ArgmaxAndAdvance {
        logits: RegionId,
        next_tokens: RegionId,
        input_ids: RegionId,
        positions: RegionId,
        vocab_valid: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecodePlan {
    pub frame: StaticFrameLayout,
    pub scratch_layout: ArenaLayout,
    pub ops: Vec<DecodeOp>,
    pub patch_sites: Vec<(PatchSiteId, ContextBucket)>,
}

impl DecodePlan {
    // SOURCE_REF: satellitedown/cinference/src/core/decode_graph.cpp
    pub fn topology_signature(&self) -> TopologySignature {
        const FNV_OFFSET: u64 = 1_469_598_103_934_665_603;
        const FNV_PRIME: u64 = 1_099_511_628_211;
        let mut h = FNV_OFFSET;
        for op in &self.ops {
            let tag: u64 = match op {
                DecodeOp::RmsNormResidual { .. } => 1,
                DecodeOp::QkvProj { .. } => 2,
                DecodeOp::QkRmsNormRope { .. } => 3,
                DecodeOp::FusedDecodeAttnKvAppend { .. } => 4,
                DecodeOp::GatedDeltaNetStep { .. } => 5,
                DecodeOp::DenseMlp { .. } => 6,
                DecodeOp::MoeRouteAndCombine { .. } => 7,
                DecodeOp::LmHead { .. } => 8,
                DecodeOp::ArgmaxAndAdvance { .. } => 9,
            };
            h ^= tag;
            h = h.wrapping_mul(FNV_PRIME);
        }
        h ^= self.frame.batch_slots as u64;
        h = h.wrapping_mul(FNV_PRIME);
        TopologySignature(h)
    }
}

pub fn build_decode_plan(
    cfg: &ModelConfig,
    batch_slots: u32,
    max_slots: u32,
    max_pages: u32,
) -> DecodePlan {
    let mut builder = LayoutBuilder::new();
    let frame = StaticFrameLayout::build(
        &mut builder,
        batch_slots,
        max_slots,
        max_pages,
        cfg.vocab_size,
    );
    let hidden = cfg.hidden_size;
    let q_dim = cfg.num_heads * cfg.head_dim;
    let kv_dim = cfg.num_kv_heads * cfg.head_dim;

    let x_cur = builder.alloc(DType::F32, [batch_slots, hidden, 1, 1], ARENA_ALIGN);
    let x_res = builder.alloc(DType::F32, [batch_slots, hidden, 1, 1], ARENA_ALIGN);
    let normed = builder.alloc(DType::F32, [batch_slots, hidden, 1, 1], ARENA_ALIGN);
    let qkv = builder.alloc(
        DType::F32,
        [batch_slots, q_dim + 2 * kv_dim, 1, 1],
        ARENA_ALIGN,
    );
    let q_rot = builder.alloc(DType::F32, [batch_slots, q_dim, 1, 1], ARENA_ALIGN);
    let k_rot = builder.alloc(DType::F32, [batch_slots, kv_dim, 1, 1], ARENA_ALIGN);
    let v_tmp = builder.alloc(DType::F32, [batch_slots, kv_dim, 1, 1], ARENA_ALIGN);
    let attn_out = builder.alloc(DType::F32, [batch_slots, hidden, 1, 1], ARENA_ALIGN);
    let mlp_out = builder.alloc(DType::F32, [batch_slots, hidden, 1, 1], ARENA_ALIGN);

    let mut ops = Vec::with_capacity(cfg.num_layers as usize * 5 + 3);
    let mut patch_sites = Vec::new();
    let default_bucket = ContextBucket::for_seq_len(cfg.max_seq_len);

    for (idx, kind) in cfg.layer_kinds.iter().enumerate() {
        let layer = idx as u16;
        let norm_w = WeightId(idx as u32 * 16);
        let qkv_w = WeightId(idx as u32 * 16 + 1);
        let ffn_norm_w = WeightId(idx as u32 * 16 + 4);

        ops.push(DecodeOp::RmsNormResidual {
            x: x_cur,
            res: if idx > 0 { Some(x_res) } else { None },
            w: norm_w,
            out: normed,
            res_out: x_res,
            eps: cfg.rms_norm_eps,
        });

        match *kind {
            LayerKind::GatedDeltaNet { .. } => {
                ops.push(DecodeOp::GatedDeltaNetStep {
                    layer,
                    x: normed,
                    out: attn_out,
                });
            }
            LayerKind::FullAttention | LayerKind::SlidingWindowAttention { .. } => {
                let window = match *kind {
                    LayerKind::SlidingWindowAttention { window } => window,
                    _ => 0,
                };
                let site = PatchSiteId(patch_sites.len() as u16);
                patch_sites.push((site, default_bucket));
                ops.push(DecodeOp::QkvProj {
                    layer,
                    x: normed,
                    w_qkv: qkv_w,
                    out_qkv: qkv,
                });
                ops.push(DecodeOp::QkRmsNormRope {
                    layer,
                    qkv,
                    pos: frame.positions,
                    q_out: q_rot,
                    k_out: k_rot,
                });
                ops.push(DecodeOp::FusedDecodeAttnKvAppend {
                    site,
                    layer,
                    q: q_rot,
                    k: k_rot,
                    v: v_tmp,
                    window,
                    ring: if window > 0 { (window * 2).next_power_of_two() } else { 0 },
                    page_size: 64,
                    out: attn_out,
                });
            }
        }

        ops.push(DecodeOp::RmsNormResidual {
            x: attn_out,
            res: Some(x_res),
            w: ffn_norm_w,
            out: normed,
            res_out: x_res,
            eps: cfg.rms_norm_eps,
        });

        if cfg.moe.is_some() {
            ops.push(DecodeOp::MoeRouteAndCombine {
                layer,
                x: normed,
                out: mlp_out,
            });
        } else {
            ops.push(DecodeOp::DenseMlp {
                layer,
                x: normed,
                out: mlp_out,
            });
        }
    }

    ops.push(DecodeOp::RmsNormResidual {
        x: mlp_out,
        res: Some(x_res),
        w: WeightId(u32::MAX - 1),
        out: normed,
        res_out: x_cur,
        eps: cfg.rms_norm_eps,
    });
    ops.push(DecodeOp::LmHead {
        x: normed,
        logits: frame.logits,
    });
    ops.push(DecodeOp::ArgmaxAndAdvance {
        logits: frame.logits,
        next_tokens: frame.next_tokens,
        input_ids: frame.input_ids,
        positions: frame.positions,
        vocab_valid: cfg.vocab_size,
    });

    DecodePlan {
        frame,
        scratch_layout: builder.finish(),
        ops,
        patch_sites,
    }
}
