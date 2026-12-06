use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrecisionClass {
    NeverQuantizeF32,
    NeverQuantizeBf16,
    HighPrecisionWeight,
    LowBitWeight,
}

// SOURCE_REF: ikawrakow/ik_llama.cpp/src/llama-quantize.cpp
// SOURCE_REF: gpillon/ignis/crates/artifact/src/inventory.rs
pub fn classify_tensor_name(
    name: &str,
    layer: Option<u32>,
    num_layers: u32,
) -> PrecisionClass {
    let lower = name.to_ascii_lowercase();
    if lower.contains("a_log")
        || lower.contains("dt_bias")
        || lower.contains("ssm_a")
        || lower.contains("ssm_dt")
        || lower.contains("scale_divisor")
    {
        return PrecisionClass::NeverQuantizeF32;
    }
    if lower.contains("norm")
        || lower.contains("conv1d")
        || lower.contains("shortconv")
        || lower.contains("a_b_proj")
        || lower.contains("ffn_gate_inp")
        || lower.contains(".gate.weight")
        || lower.contains("shared_expert_gate")
        || lower.contains("hc_attn")
        || lower.contains("hc_ffn")
    {
        return PrecisionClass::NeverQuantizeBf16;
    }
    if lower.contains("token_embd")
        || lower.contains("embed_tokens")
        || lower.contains("lm_head")
        || lower.contains("output.weight")
        || lower.contains("mtp")
        || lower.contains("dflash")
        || lower.contains("shared_expert")
    {
        return PrecisionClass::HighPrecisionWeight;
    }
    if let Some(l) = layer
        && num_layers >= 4
        && (l == 0 || l + 1 == num_layers)
        && (lower.contains("q_proj")
            || lower.contains("k_proj")
            || lower.contains("v_proj")
            || lower.contains("o_proj")
            || lower.contains("attn_"))
    {
        return PrecisionClass::HighPrecisionWeight;
    }
    PrecisionClass::LowBitWeight
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Exl3Codebook {
    ThreeInst = 0,
    Mcg = 1,
    Mul1 = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightFormat {
    Bf16,
    F16,
    F32,
    Q4_0,
    Q5_0,
    Q8_0,
    Q4K,
    Q4KR4,
    Q5K,
    Q6K,
    Q6KR4,
    Iq4Xs,
    Iq4Ks,
    Iq4KsR4,
    Nvfp4Gguf,
    Nvfp4RowMajor,
    Nvfp4Sm120Swizzled,
    Exl3Trellis { k_x2: u8, codebook: Exl3Codebook },
}

impl WeightFormat {
    pub const fn bits_per_weight(self) -> f64 {
        match self {
            Self::F32 => 32.0,
            Self::Bf16 | Self::F16 => 16.0,
            Self::Q8_0 => 8.5,
            Self::Q6K | Self::Q6KR4 => 6.5625,
            Self::Q5_0 | Self::Q5K => 5.5,
            Self::Q4_0 | Self::Q4K | Self::Q4KR4 => 4.5,
            Self::Iq4Xs | Self::Iq4Ks | Self::Iq4KsR4 => 4.25,
            Self::Nvfp4Gguf | Self::Nvfp4RowMajor | Self::Nvfp4Sm120Swizzled => 4.5,
            Self::Exl3Trellis { k_x2, .. } => (k_x2 as f64) * 0.5,
        }
    }

    // SOURCE_REF: ikawrakow/ik_llama.cpp/src/llama-quantize.cpp
    pub const fn allows_row_gather(self) -> bool {
        !matches!(
            self,
            Self::Q4KR4 | Self::Q6KR4 | Self::Iq4KsR4 | Self::Nvfp4Sm120Swizzled
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KvCodecKind {
    Bf16,
    Nvfp4Row144,
    PlanarRot { k_bits: u8, v_bits: u8 },
    IsoRot { k_bits: u8, v_bits: u8 },
    TurboQjl { k_bits: u8, v_bits: u8 },
    HqE8_2b,
}

impl KvCodecKind {
    // Total bytes for K + V of one head at one token position.
    pub const fn bytes_per_head_token(self, head_dim: u32) -> usize {
        let d = head_dim as usize;
        match self {
            Self::Bf16 => d * 4,
            Self::Nvfp4Row144 => 2 * (d / 2 + d / 16),
            Self::PlanarRot { k_bits, v_bits }
            | Self::IsoRot { k_bits, v_bits }
            | Self::TurboQjl { k_bits, v_bits } => {
                let k_bytes = (d * k_bits as usize).div_ceil(8) + 4;
                let v_bytes = (d * v_bits as usize).div_ceil(8) + 4;
                k_bytes + v_bytes
            }
            // SOURCE_REF: gpillon/ignis/crates/core/src/kv_format.rs
            Self::HqE8_2b => ((d * 2).div_ceil(8) + 8) * 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KvLayerPolicy {
    SwaRingExact {
        window: u32,
    },
    GlobalDirectCompressed {
        codec: KvCodecKind,
        sink_tokens: u32,
        recent_ring: u32,
        band_keys: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HarvestMode {
    MaskFill,
    Shifted,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftPlan {
    pub harvest_mode: HarvestMode,
    pub tap_layer_ids: Vec<u32>,
    pub block_size: u32,
    pub conv_kernel_size: u32,
    pub conv_group_size: u32,
    pub xpress_rank: u32,
    pub xpress_passes: u32,
    pub vocab_trim_size: Option<u32>,
}
