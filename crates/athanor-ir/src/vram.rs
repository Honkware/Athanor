use crate::IrError;
use crate::model::{LayerKind, ModelConfig};
use crate::quant::{KvCodecKind, WeightFormat};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

// SOURCE_REF: truespar/paddock/crates/paddock-estimator/src/lib.rs
pub const ALLOCATOR_SLACK_SHARE: f64 = 0.08;
pub const DEFAULT_VRAM_HEADROOM_BYTES: u64 = 1536 << 20;
pub const KV_POOL_SHARE_CAP: f64 = 0.40;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CardClass {
    CpuOnly,
    Rtx12Gb,
    Rtx16Gb,
    Rtx24Gb,
    Rtx5090_32Gb,
    RtxPro6000_96Gb,
}

impl CardClass {
    // SOURCE_REF: gpillon/ignis/crates/server/src/config/profile.rs
    pub const fn from_vram_bytes(bytes: u64) -> Self {
        let gib = bytes / (1024 * 1024 * 1024);
        if bytes == 0 {
            Self::CpuOnly
        } else if gib < 14 {
            Self::Rtx12Gb
        } else if gib < 20 {
            Self::Rtx16Gb
        } else if gib < 28 {
            Self::Rtx24Gb
        } else if gib < 48 {
            Self::Rtx5090_32Gb
        } else {
            Self::RtxPro6000_96Gb
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CardReading {
    pub index: usize,
    pub name: String,
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub compute_capability: Option<(u32, u32)>,
    pub card_class: CardClass,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HostHardwareProfile {
    pub cpu_cores: usize,
    pub cpu_brand: String,
    pub avx2: bool,
    pub avx512f: bool,
    pub fma: bool,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub pcie_bandwidth_gbps: f64,
    pub cards: Vec<CardReading>,
}

pub trait HardwareProbe: Send + Sync {
    fn probe(&self) -> Result<HostHardwareProfile, IrError>;
}

/// Probes CPU, RAM, and DRM sysfs VRAM without linking libcuda.so.1 or libnvidia-ml.so.1.
pub struct LinuxSysfsProbe;

#[cfg(target_os = "macos")]
fn probe_macos_host_hardware() -> (String, bool, bool, bool, u64, u64) {
    use core::ffi::{CStr, c_char, c_void};

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> i32;
    }

    let mut memsize: u64 = 0;
    let mut mem_len = std::mem::size_of::<u64>();
    // SAFETY: `memsize` and `mem_len` point to valid initialized stack storage; name is NUL-terminated.
    let rc_mem = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut memsize as *mut u64).cast(),
            &mut mem_len,
            std::ptr::null(),
            0,
        )
    };
    let total_ram_bytes = if rc_mem == 0 { memsize } else { 0 };
    // Conservative working-set availability headroom for unified memory systems.
    let available_ram_bytes = total_ram_bytes.saturating_mul(3) / 4;

    let mut brand_buf = [0u8; 256];
    let mut brand_len = brand_buf.len() - 1;
    // SAFETY: `brand_buf` has 255 writable bytes plus trailing NUL terminator guarantee.
    let rc_brand = unsafe {
        sysctlbyname(
            c"machdep.cpu.brand_string".as_ptr(),
            brand_buf.as_mut_ptr().cast(),
            &mut brand_len,
            std::ptr::null(),
            0,
        )
    };
    let cpu_brand = if rc_brand == 0 {
        let end = brand_buf.iter().position(|&b| b == 0).unwrap_or(brand_len);
        CStr::from_bytes_with_nul(&brand_buf[..=end.min(255)])
            .map(|c| c.to_string_lossy().trim().to_string())
            .unwrap_or_else(|_| String::from("Apple Silicon"))
    } else {
        String::from("Apple Silicon")
    };

    (
        cpu_brand,
        false,
        false,
        false,
        total_ram_bytes,
        available_ram_bytes,
    )
}

impl HardwareProbe for LinuxSysfsProbe {
    fn probe(&self) -> Result<HostHardwareProfile, IrError> {
        #[cfg(target_os = "macos")]
        let (cpu_brand, avx2, avx512f, fma, total_ram_bytes, available_ram_bytes) =
            probe_macos_host_hardware();

        #[cfg(not(target_os = "macos"))]
        let (cpu_brand, avx2, avx512f, fma, total_ram_bytes, available_ram_bytes) = {
            let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
            let mut cpu_brand = String::from("unknown-cpu");
            let mut avx2 = false;
            let mut avx512f = false;
            let mut fma = false;
            for line in cpuinfo.lines() {
                if let Some(val) = line.strip_prefix("model name")
                    && let Some((_, rest)) = val.split_once(':')
                {
                    cpu_brand = rest.trim().to_string();
                } else if let Some(val) = line.strip_prefix("flags")
                    && let Some((_, rest)) = val.split_once(':')
                {
                    for flag in rest.split_whitespace() {
                        match flag {
                            "avx2" => avx2 = true,
                            "avx512f" => avx512f = true,
                            "fma" => fma = true,
                            _ => {}
                        }
                    }
                }
            }

            let meminfo = fs::read_to_string("/proc/meminfo").unwrap_or_default();
            let total_ram_bytes = parse_meminfo_kb(&meminfo, "MemTotal:").unwrap_or(0) * 1024;
            let available_ram_bytes = parse_meminfo_kb(&meminfo, "MemAvailable:")
                .unwrap_or(total_ram_bytes / 1024)
                * 1024;
            (
                cpu_brand,
                avx2,
                avx512f,
                fma,
                total_ram_bytes,
                available_ram_bytes,
            )
        };

        let mut cards = Vec::new();
        if let Ok(entries) = fs::read_dir("/sys/class/drm") {
            let mut idx = 0usize;
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if !name.starts_with("card") || name.contains('-') {
                    continue;
                }
                let vram_path = entry.path().join("device/mem_info_vram_total");
                if let Ok(raw_vram) = fs::read_to_string(&vram_path)
                    && let Ok(total_vram_bytes) = raw_vram.trim().parse::<u64>()
                    && total_vram_bytes > 0
                {
                    let free_path = entry.path().join("device/mem_info_vram_used");
                    let used = fs::read_to_string(free_path)
                        .ok()
                        .and_then(|s| s.trim().parse::<u64>().ok())
                        .unwrap_or(0);
                    cards.push(CardReading {
                        index: idx,
                        name,
                        total_vram_bytes,
                        free_vram_bytes: total_vram_bytes.saturating_sub(used),
                        compute_capability: None,
                        card_class: CardClass::from_vram_bytes(total_vram_bytes),
                    });
                    idx += 1;
                }
            }
        }

        let cpu_cores = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);

        Ok(HostHardwareProfile {
            cpu_cores,
            cpu_brand,
            avx2,
            avx512f,
            fma,
            total_ram_bytes,
            available_ram_bytes,
            pcie_bandwidth_gbps: if cards.is_empty() { 0.0 } else { 24.0 },
            cards,
        })
    }
}

/// Deterministic hardware profile fixture for CPU-only CI and tests.
pub struct SyntheticHardwareProbe {
    pub profile: HostHardwareProfile,
}

impl SyntheticHardwareProbe {
    pub fn with_single_card(vram_gib: u64, ram_gib: u64, cc: (u32, u32)) -> Self {
        let total_vram = vram_gib * (1024 * 1024 * 1024);
        Self {
            profile: HostHardwareProfile {
                cpu_cores: 16,
                cpu_brand: "Synthetic-Xeon".into(),
                avx2: true,
                avx512f: true,
                fma: true,
                total_ram_bytes: ram_gib * (1024 * 1024 * 1024),
                available_ram_bytes: (ram_gib.saturating_sub(4)) * (1024 * 1024 * 1024),
                pcie_bandwidth_gbps: 26.0,
                cards: if vram_gib == 0 {
                    Vec::new()
                } else {
                    vec![CardReading {
                        index: 0,
                        name: format!("synthetic-{vram_gib}gb"),
                        total_vram_bytes: total_vram,
                        free_vram_bytes: total_vram.saturating_sub(512 << 20),
                        compute_capability: Some(cc),
                        card_class: CardClass::from_vram_bytes(total_vram),
                    }]
                },
            },
        }
    }
}

impl HardwareProbe for SyntheticHardwareProbe {
    fn probe(&self) -> Result<HostHardwareProfile, IrError> {
        Ok(self.profile.clone())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerTopology {
    pub quant: Option<WeightFormat>,
    pub device_ordinal: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopologyPlan {
    pub layers: Vec<Option<LayerTopology>>,
    pub regex_overrides: Vec<(String, LayerTopology)>,
}

impl TopologyPlan {
    pub fn empty(num_layers: usize) -> Self {
        Self {
            layers: vec![None; num_layers],
            regex_overrides: Vec::new(),
        }
    }

    pub fn add_regex_override(
        &mut self,
        pattern: &str,
        topo: LayerTopology,
    ) -> Result<(), IrError> {
        Regex::new(pattern).map_err(|source| IrError::InvalidRegex {
            pattern: pattern.to_string(),
            source,
        })?;
        self.regex_overrides.push((pattern.to_string(), topo));
        Ok(())
    }

    pub fn resolve(&self, layer_idx: usize, tensor_name: &str) -> Option<&LayerTopology> {
        for (pat, topo) in self.regex_overrides.iter().rev() {
            if let Ok(re) = Regex::new(pat)
                && re.is_match(tensor_name)
            {
                return Some(topo);
            }
        }
        self.layers.get(layer_idx).and_then(|o| o.as_ref())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MoeResidencyMode {
    AllVram,
    HybridVramPinnedRam,
    ThreeTierNvme,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VramPlan {
    pub card_class: CardClass,
    pub weight_format: WeightFormat,
    pub kv_codec: KvCodecKind,
    pub estimated_weight_bytes: u64,
    pub allocator_slack_bytes: u64,
    pub gdn_state_bytes_per_slot: u64,
    pub kv_pool_bytes: u64,
    pub max_kv_tokens: u64,
    pub max_concurrent_slots: u32,
    pub moe_residency: MoeResidencyMode,
    pub moe_gpu_resident_fraction: f64,
    pub topology: TopologyPlan,
    pub fits_in_vram: bool,
}

pub fn plan_vram(
    cfg: &ModelConfig,
    hw: &HostHardwareProfile,
    vram_override_bytes: Option<u64>,
) -> Result<VramPlan, IrError> {
    let raw_vram = vram_override_bytes
        .or_else(|| hw.cards.first().map(|c| c.free_vram_bytes))
        .unwrap_or(0);
    let card_class = if let Some(c) = hw.cards.first() {
        c.card_class
    } else {
        CardClass::from_vram_bytes(raw_vram)
    };
    let cc = hw.cards.first().and_then(|c| c.compute_capability);

    let budget_bytes = if raw_vram == 0 {
        hw.available_ram_bytes / 2
    } else {
        let headroom = DEFAULT_VRAM_HEADROOM_BYTES.min(raw_vram / 8);
        raw_vram.saturating_sub(headroom)
    };

    let (dense_elems, moe_elems) = estimate_param_elements(cfg);
    let gdn_bytes_per_slot = estimate_gdn_state_bytes(cfg);

    let candidate_formats: &[WeightFormat] = if raw_vram == 0 {
        &[WeightFormat::Q4KR4, WeightFormat::Q8_0, WeightFormat::Bf16]
    } else if matches!(cc, Some((maj, _)) if maj >= 10) {
        &[
            WeightFormat::Bf16,
            WeightFormat::Q8_0,
            WeightFormat::Nvfp4Sm120Swizzled,
            WeightFormat::Iq4KsR4,
        ]
    } else {
        &[
            WeightFormat::Bf16,
            WeightFormat::Q8_0,
            WeightFormat::Q4KR4,
            WeightFormat::Iq4KsR4,
        ]
    };

    let mut chosen_fmt = *candidate_formats.last().unwrap_or(&WeightFormat::Q4K);
    let mut weight_bytes = u64::MAX;
    let mut residency = MoeResidencyMode::AllVram;
    let mut gpu_frac = 1.0_f64;

    for &fmt in candidate_formats {
        let dense_b = ((dense_elems as f64) * fmt.bits_per_weight() / 8.0) as u64;
        let moe_b = ((moe_elems as f64) * fmt.bits_per_weight() / 8.0) as u64;
        let total = dense_b + moe_b;
        let slack = ((total as f64) * ALLOCATOR_SLACK_SHARE) as u64;
        if total + slack + gdn_bytes_per_slot <= (budget_bytes as f64 * 0.85) as u64 {
            chosen_fmt = fmt;
            weight_bytes = total;
            residency = MoeResidencyMode::AllVram;
            gpu_frac = 1.0;
            break;
        }
    }

    if weight_bytes == u64::MAX {
        chosen_fmt = candidate_formats[candidate_formats.len() - 1];
        let dense_b = ((dense_elems as f64) * chosen_fmt.bits_per_weight() / 8.0) as u64;
        let moe_b = ((moe_elems as f64) * chosen_fmt.bits_per_weight() / 8.0) as u64;
        weight_bytes = dense_b + moe_b;
        if cfg.moe.is_some() && raw_vram > 0 {
            let cap = (budget_bytes as f64 * 0.70) as u64;
            if dense_b < cap && moe_b > 0 {
                let avail_for_moe = cap - dense_b;
                gpu_frac = (avail_for_moe as f64 / moe_b as f64).clamp(0.05, 1.0);
                weight_bytes = dense_b + ((moe_b as f64) * gpu_frac) as u64;
                residency = if (moe_b as f64) * (1.0 - gpu_frac)
                    <= (hw.available_ram_bytes as f64 * 0.75)
                {
                    MoeResidencyMode::HybridVramPinnedRam
                } else {
                    MoeResidencyMode::ThreeTierNvme
                };
            } else {
                residency = MoeResidencyMode::ThreeTierNvme;
                gpu_frac = 0.05;
            }
        }
    }

    let allocator_slack_bytes = ((weight_bytes as f64) * ALLOCATOR_SLACK_SHARE) as u64;
    let remaining = budget_bytes.saturating_sub(weight_bytes + allocator_slack_bytes);

    let kv_codec = if raw_vram == 0 {
        KvCodecKind::Bf16
    } else if remaining > (4 << 30) {
        KvCodecKind::IsoRot {
            k_bits: 4,
            v_bits: 4,
        }
    } else {
        KvCodecKind::IsoRot {
            k_bits: 3,
            v_bits: 4,
        }
    };

    let kv_pool_cap = ((raw_vram.max(budget_bytes) as f64) * KV_POOL_SHARE_CAP) as u64;
    let kv_pool_bytes = remaining.min(kv_pool_cap);
    let per_token_kv_bytes: u64 = cfg
        .layer_kinds
        .iter()
        .enumerate()
        .filter(|(_, k)| !matches!(k, LayerKind::GatedDeltaNet { .. }))
        .map(|(l, _)| {
            let spec = cfg.layer_attn_spec(l);
            spec.num_kv_heads as u64 * kv_codec.bytes_per_head_token(spec.head_dim) as u64
        })
        .sum::<u64>()
        .max(1);
    let max_kv_tokens = kv_pool_bytes / per_token_kv_bytes;

    let slot_denom = gdn_bytes_per_slot.max(256 << 20);
    let max_concurrent_slots = if raw_vram == 0 {
        4
    } else {
        ((remaining / 4) / slot_denom).clamp(1, 32) as u32
    };

    let default_dev = if raw_vram == 0 { None } else { Some(0) };
    let topology = TopologyPlan {
        layers: vec![
            Some(LayerTopology {
                quant: Some(chosen_fmt),
                device_ordinal: default_dev,
            });
            cfg.num_layers as usize
        ],
        regex_overrides: Vec::new(),
    };

    let fits_in_vram = raw_vram == 0
        || (weight_bytes + allocator_slack_bytes + gdn_bytes_per_slot <= budget_bytes);

    if cfg.is_qwen4_moe() {
        let dense_b = 2_310_000_000u64; // FP8 dense layers + lm_head
        let embed_b = 2 * cfg.vocab_size as u64 * cfg.hidden_size as u64; // BF16 embed_tokens
        let dflash_b = 530_000_000u64; // FP8 DFlash2 weights + BF16 codebooks
        let moe_b = if let Some(m) = &cfg.moe {
            // NVFP4: ~4.5 bits/weight (packed codes + E4M3 16-elem scales)
            (cfg.num_layers as u64 * m.num_experts as u64 * 3 * cfg.hidden_size as u64 * m.moe_intermediate_size as u64 * 9) / 16
        } else {
            0
        };
        let total = dense_b + embed_b + dflash_b + moe_b;
        let allocator_slack_bytes = ((total as f64) * ALLOCATOR_SLACK_SHARE) as u64;
        let remaining = budget_bytes.saturating_sub(total + allocator_slack_bytes);
        let kv_codec = if raw_vram == 0 {
            KvCodecKind::Bf16
        } else {
            KvCodecKind::IsoRot { k_bits: 8, v_bits: 8 }
        };
        let kv_pool_cap = ((raw_vram.max(budget_bytes) as f64) * KV_POOL_SHARE_CAP) as u64;
        let kv_pool_bytes = remaining.min(kv_pool_cap);
        let kv_layers = cfg.kv_layer_count().max(1) as u64;
        let per_token_kv_bytes = kv_layers
            * cfg.num_kv_heads as u64
            * kv_codec.bytes_per_head_token(cfg.head_dim) as u64;
        let max_kv_tokens = kv_pool_bytes / per_token_kv_bytes.max(1);
        let topology = TopologyPlan {
            layers: vec![
                Some(LayerTopology {
                    quant: Some(WeightFormat::Nvfp4Sm120Swizzled),
                    device_ordinal: if raw_vram == 0 { None } else { Some(0) },
                });
                cfg.num_layers as usize
            ],
            regex_overrides: Vec::new(),
        };
        return Ok(VramPlan {
            card_class,
            weight_format: WeightFormat::Nvfp4Sm120Swizzled,
            kv_codec,
            estimated_weight_bytes: total,
            allocator_slack_bytes,
            gdn_state_bytes_per_slot: gdn_bytes_per_slot,
            kv_pool_bytes,
            max_kv_tokens,
            max_concurrent_slots: if raw_vram == 0 { 1 } else { 4 },
            moe_residency: if raw_vram == 0 || total <= budget_bytes {
                MoeResidencyMode::AllVram
            } else {
                MoeResidencyMode::HybridVramPinnedRam
            },
            moe_gpu_resident_fraction: 1.0,
            topology,
            fits_in_vram: raw_vram == 0 || (total + allocator_slack_bytes + gdn_bytes_per_slot <= budget_bytes),
        });
    }

    Ok(VramPlan {
        card_class,
        weight_format: chosen_fmt,
        kv_codec,
        estimated_weight_bytes: weight_bytes,
        allocator_slack_bytes,
        gdn_state_bytes_per_slot: gdn_bytes_per_slot,
        kv_pool_bytes,
        max_kv_tokens,
        max_concurrent_slots,
        moe_residency: residency,
        moe_gpu_resident_fraction: gpu_frac,
        topology,
        fits_in_vram,
    })
}

fn estimate_param_elements(cfg: &ModelConfig) -> (u64, u64) {
    let h = cfg.hidden_size as u64;
    let v = cfg.vocab_size as u64;
    let emb = v * h * if cfg.tie_word_embeddings { 1 } else { 2 };

    let mut dense = emb;
    let mut moe = 0u64;

    for (layer_idx, kind) in cfg.layer_kinds.iter().enumerate() {
        match *kind {
            LayerKind::GatedDeltaNet {
                qk_heads,
                value_heads,
                state_dim,
                ..
            } => {
                dense += h * (2 * qk_heads as u64 * state_dim as u64 + value_heads as u64 * state_dim as u64 * 2);
            }
            LayerKind::FullAttention | LayerKind::SlidingWindowAttention { .. } => {
                let spec = cfg.layer_attn_spec(layer_idx);
                let q_proj = h * (spec.num_heads as u64 * spec.head_dim as u64);
                let kv_mult = if spec.k_eq_v { 1 } else { 2 };
                let kv_proj = kv_mult * h * (spec.num_kv_heads as u64 * spec.head_dim as u64);
                let o_proj = (spec.num_heads as u64 * spec.head_dim as u64) * h;
                dense += q_proj + kv_proj + o_proj;
            }
        }
        if let Some(hc) = &cfg.qwen4_hc {
            let stream_h = hc.hc_count as u64 * h;
            dense += 4 * stream_h * hc.hc_lowrank as u64;
        }
        if let Some(m) = &cfg.moe {
            moe += 3 * h * m.moe_intermediate_size as u64 * m.num_experts as u64;
            if let Some(shared) = m.shared_expert_intermediate_size {
                dense += 3 * h * shared as u64;
            }
        } else {
            dense += 3 * h * cfg.intermediate_size as u64;
        }
    }
    (dense, moe)
}

fn estimate_gdn_state_bytes(cfg: &ModelConfig) -> u64 {
    let mut total = 0u64;
    for kind in &cfg.layer_kinds {
        if let LayerKind::GatedDeltaNet {
            qk_heads,
            value_heads,
            state_dim,
            conv_width,
        } = *kind
        {
            let s_bytes = state_dim as u64 * state_dim as u64 * value_heads as u64 * 4;
            let conv_ch = (2 * qk_heads + value_heads) as u64 * state_dim as u64;
            let conv_bytes = conv_ch * conv_width as u64 * 2;
            total += s_bytes + conv_bytes;
        }
    }
    total
}

#[cfg(not(target_os = "macos"))]
fn parse_meminfo_kb(meminfo: &str, key: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

pub fn load_config_from_dir(dir: &Path) -> Result<ModelConfig, IrError> {
    let cfg_path = dir.join("config.json");
    let raw = fs::read_to_string(&cfg_path)
        .map_err(|e| IrError::InvalidConfig(format!("read {}: {e}", cfg_path.display())))?;
    ModelConfig::from_hf_config_json(&raw)
}
