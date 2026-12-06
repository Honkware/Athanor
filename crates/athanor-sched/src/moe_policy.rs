use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

pub const LFRU_EMA_DECAY: f64 = 0.999;
pub const LFRU_EMA_MIN_RATIO: f64 = 2.0;
pub const VKCHYB_WARMUP_STEPS: u32 = 2;
pub const VKCHYB_PROBE_STEPS: u32 = 4;
pub const VKCHYB_REPROBE_INTERVAL: u64 = 1024;
pub const VKCHYB_THRESHOLD: f64 = 1.05;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResidencyTier {
    VramRegular(u32),
    VramElastic(u32),
    HostPinned(u32),
    HostLocked(u32),
    NvmeCold {
        file_id: u16,
        byte_offset: u64,
        len: u32,
    },
}

impl ResidencyTier {
    pub const fn is_vram(self) -> bool {
        matches!(self, Self::VramRegular(_) | Self::VramElastic(_))
    }

    const fn transfer_rank(self) -> u8 {
        match self {
            Self::VramRegular(_) => 0,
            Self::VramElastic(_) => 1,
            Self::HostPinned(_) => 2,
            Self::HostLocked(_) => 3,
            Self::NvmeCold { .. } => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HardwareBwProfile {
    pub pcie_solo_bps: f64,
    pub cpu_solo_bps: f64,
    pub pcie_overlap_bps: f64,
    pub cpu_overlap_bps: f64,
    pub cpu_prefill_flops: f64,
    pub copy_overlap_s_per_tok: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertLoad {
    pub expert_id: u32,
    pub token_count: u32,
    pub expert_bytes: u64,
    pub tier: ResidencyTier,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertDispatchPlan {
    pub gpu_resident: Vec<u32>,
    pub gpu_streamed: Vec<u32>,
    pub cpu_computed: Vec<u32>,
}

pub trait MoEDispatchPolicy {
    fn plan_dispatch(
        &mut self,
        active: &[ExpertLoad],
        chunk_tokens: usize,
        flops_per_tok: f64,
        hw: &HardwareBwProfile,
    ) -> ExpertDispatchPlan;

    fn record_step_observation(&mut self, active_experts: &[u32], latency_ns: u64);

    fn recommend_swap(&mut self, tiers: &[ResidencyTier]) -> Option<(u32, u32)>;
}

#[derive(Clone, Debug, Default)]
struct LfruTracker {
    step: u64,
    hits: Vec<u64>,
    ema: Vec<f64>,
    last_step: Vec<u64>,
}

impl LfruTracker {
    fn decayed_ema(&self, idx: usize) -> f64 {
        if idx >= self.ema.len() {
            return 0.0;
        }
        let dt = self.step.saturating_sub(self.last_step[idx]);
        if dt == 0 {
            self.ema[idx]
        } else {
            self.ema[idx] * LFRU_EMA_DECAY.powi(dt.min(100_000) as i32)
        }
    }

    fn record(&mut self, active_experts: &[u32]) {
        self.step += 1;
        for &eid in active_experts {
            let idx = eid as usize;
            if self.hits.len() <= idx {
                let len = idx + 1;
                self.hits.resize(len, 0);
                self.ema.resize(len, 0.0);
                self.last_step.resize(len, self.step);
            }
            let cur = self.decayed_ema(idx);
            self.ema[idx] = cur + (1.0 - LFRU_EMA_DECAY);
            self.last_step[idx] = self.step;
            self.hits[idx] += 1;
        }
    }

    /// Selects `(promote_cold, evict_elastic)` only when candidate clears `25% + 4` hit
    /// hysteresis and `2.0x` decayed EMA ratio.
    fn recommend_swap(&self, tiers: &[ResidencyTier]) -> Option<(u32, u32)> {
        let mut best_cold: Option<(u32, f64, u64)> = None;
        let mut worst_elastic: Option<(u32, f64, u64)> = None;

        for (i, &tier) in tiers.iter().enumerate() {
            let id = i as u32;
            let ema = self.decayed_ema(i);
            let hits = self.hits.get(i).copied().unwrap_or(0);
            match tier {
                ResidencyTier::VramElastic(_) => {
                    let replace = match worst_elastic {
                        None => true,
                        Some((wid, w_ema, w_hits)) => {
                            (ema, hits, id) < (w_ema, w_hits, wid)
                        }
                    };
                    if replace {
                        worst_elastic = Some((id, ema, hits));
                    }
                }
                ResidencyTier::HostPinned(_)
                | ResidencyTier::HostLocked(_)
                | ResidencyTier::NvmeCold { .. } => {
                    let replace = match best_cold {
                        None => true,
                        Some((cid, c_ema, c_hits)) => {
                            ema > c_ema
                                || (ema == c_ema && (hits > c_hits || (hits == c_hits && id < cid)))
                        }
                    };
                    if replace {
                        best_cold = Some((id, ema, hits));
                    }
                }
                ResidencyTier::VramRegular(_) => {}
            }
        }

        let (cand_id, cand_ema, cand_hits) = best_cold?;
        let (victim_id, victim_ema, victim_hits) = worst_elastic?;

        let hit_threshold = victim_hits.saturating_add(victim_hits / 4).saturating_add(4);
        if cand_hits < hit_threshold {
            return None;
        }
        let ema_ok = if victim_ema > 0.0 {
            cand_ema >= victim_ema * LFRU_EMA_MIN_RATIO
        } else {
            cand_ema > 0.0
        };
        if ema_ok {
            Some((cand_id, victim_id))
        } else {
            None
        }
    }
}

#[derive(Default)]
pub struct BandwidthAnalyticPolicy {
    tracker: LfruTracker,
}

impl BandwidthAnalyticPolicy {
    pub fn new() -> Self {
        Self::default()
    }

    /// FreeToken optimal pinned GPU-offload split `q* = min(1, p_ov / (p_ov + c_ov))`.
    pub fn free_token_q_star(hw: &HardwareBwProfile) -> f64 {
        let p = hw.pcie_overlap_bps.max(0.0);
        let c = hw.cpu_overlap_bps.max(0.0);
        let denom = p + c;
        if denom <= 0.0 {
            0.0
        } else {
            (p / denom).min(1.0)
        }
    }

    /// Locked-RAM split `p / (2p + c)` accounting for host bounce staging `W/c` plus DMA `W/p`.
    pub fn locked_ram_q_star(hw: &HardwareBwProfile) -> f64 {
        let p = hw.pcie_overlap_bps.max(0.0);
        let c = hw.cpu_overlap_bps.max(0.0);
        let denom = 2.0 * p + c;
        if denom <= 0.0 {
            0.0
        } else {
            (p / denom).min(1.0)
        }
    }

    fn expert_costs(e: &ExpertLoad, flops_per_tok: f64, hw: &HardwareBwProfile) -> (f64, f64) {
        let w = e.expert_bytes as f64;
        let p = hw.pcie_overlap_bps;
        let c = hw.cpu_overlap_bps;
        let m = e.token_count as f64;

        let pcie_base = if p > 0.0 { w / p } else { f64::INFINITY };
        let stage_cost = match e.tier {
            ResidencyTier::HostPinned(_) => 0.0,
            ResidencyTier::HostLocked(_) => {
                if c > 0.0 {
                    w / c
                } else {
                    f64::INFINITY
                }
            }
            ResidencyTier::NvmeCold { .. } => {
                if c > 0.0 {
                    2.0 * (w / c)
                } else {
                    f64::INFINITY
                }
            }
            ResidencyTier::VramRegular(_) | ResidencyTier::VramElastic(_) => 0.0,
        };
        let gpu_stream_cost = pcie_base + stage_cost + m * hw.copy_overlap_s_per_tok.max(0.0);

        let cpu_read = if c > 0.0 { w / c } else { f64::INFINITY };
        let cpu_compute = if hw.cpu_prefill_flops > 0.0 {
            (m * flops_per_tok.max(0.0)) / hw.cpu_prefill_flops
        } else {
            0.0
        };
        (gpu_stream_cost, cpu_read + cpu_compute)
    }

    fn analytic_split(
        active: &[ExpertLoad],
        _chunk_tokens: usize,
        flops_per_tok: f64,
        hw: &HardwareBwProfile,
    ) -> ExpertDispatchPlan {
        let mut gpu_resident = Vec::new();
        let mut off_gpu = Vec::new();
        for e in active {
            if e.tier.is_vram() {
                gpu_resident.push(e.expert_id);
            } else {
                off_gpu.push(*e);
            }
        }

        if off_gpu.is_empty() {
            return ExpertDispatchPlan {
                gpu_resident,
                gpu_streamed: Vec::new(),
                cpu_computed: Vec::new(),
            };
        }

        // Sort heaviest token count first so the fngine prefix places compute-heavy experts on GPU.
        off_gpu.sort_by(|a, b| {
            b.token_count
                .cmp(&a.token_count)
                .then_with(|| a.tier.transfer_rank().cmp(&b.tier.transfer_rank()))
                .then_with(|| a.expert_id.cmp(&b.expert_id))
        });

        let n = off_gpu.len();
        let mut p_costs = Vec::with_capacity(n);
        let mut c_costs = Vec::with_capacity(n);
        let mut total_cpu = 0.0_f64;

        for e in &off_gpu {
            let (pc, cc) = Self::expert_costs(e, flops_per_tok, hw);
            p_costs.push(pc);
            c_costs.push(cc);
            if cc.is_finite() {
                total_cpu += cc;
            } else {
                total_cpu = f64::INFINITY;
            }
        }

        let mut best_k = 0usize;
        let mut best_makespan = total_cpu;
        let mut prefix_pcie = 0.0_f64;
        let mut suffix_cpu = total_cpu;

        for k in 1..=n {
            let pc = p_costs[k - 1];
            let cc = c_costs[k - 1];
            prefix_pcie = if pc.is_finite() && prefix_pcie.is_finite() {
                prefix_pcie + pc
            } else {
                f64::INFINITY
            };
            if cc.is_finite() && suffix_cpu.is_finite() {
                suffix_cpu = (suffix_cpu - cc).max(0.0);
            }
            let makespan = prefix_pcie.max(suffix_cpu);
            if makespan.is_finite()
                && (!best_makespan.is_finite()
                    || matches!(makespan.partial_cmp(&best_makespan), Some(Ordering::Less)))
            {
                best_makespan = makespan;
                best_k = k;
            }
        }

        let gpu_streamed = off_gpu[..best_k].iter().map(|e| e.expert_id).collect();
        let cpu_computed = off_gpu[best_k..].iter().map(|e| e.expert_id).collect();

        ExpertDispatchPlan {
            gpu_resident,
            gpu_streamed,
            cpu_computed,
        }
    }
}

impl MoEDispatchPolicy for BandwidthAnalyticPolicy {
    fn plan_dispatch(
        &mut self,
        active: &[ExpertLoad],
        chunk_tokens: usize,
        flops_per_tok: f64,
        hw: &HardwareBwProfile,
    ) -> ExpertDispatchPlan {
        Self::analytic_split(active, chunk_tokens, flops_per_tok, hw)
    }

    fn record_step_observation(&mut self, active_experts: &[u32], _latency_ns: u64) {
        self.tracker.record(active_experts);
    }

    fn recommend_swap(&mut self, tiers: &[ResidencyTier]) -> Option<(u32, u32)> {
        self.tracker.recommend_swap(tiers)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GatePhase {
    Warmup {
        remaining: u32,
    },
    ProbeCpuOnly {
        remaining: u32,
        sum_ns: u128,
        samples: u32,
    },
    ProbeHybrid {
        remaining: u32,
        cpu_avg_ns: f64,
        sum_ns: u128,
        samples: u32,
    },
    Locked {
        prefer_hybrid: bool,
        remaining_steps: u64,
    },
}

/// Colibri `VkcHybGate`: 2 warmup steps, 4-step paired probe windows, 1024-step reprobe interval,
/// and 1.05x speedup switch threshold.
pub struct EmpiricalGatePolicy {
    pub warmup_steps: u32,
    pub probe_steps: u32,
    pub reprobe_interval: u64,
    pub speedup_threshold: f64,
    phase: GatePhase,
    tracker: LfruTracker,
}

impl Default for EmpiricalGatePolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl EmpiricalGatePolicy {
    pub fn new() -> Self {
        Self {
            warmup_steps: VKCHYB_WARMUP_STEPS,
            probe_steps: VKCHYB_PROBE_STEPS,
            reprobe_interval: VKCHYB_REPROBE_INTERVAL,
            speedup_threshold: VKCHYB_THRESHOLD,
            phase: GatePhase::Warmup {
                remaining: VKCHYB_WARMUP_STEPS,
            },
            tracker: LfruTracker::default(),
        }
    }

    pub fn phase(&self) -> GatePhase {
        self.phase
    }
}

impl MoEDispatchPolicy for EmpiricalGatePolicy {
    fn plan_dispatch(
        &mut self,
        active: &[ExpertLoad],
        chunk_tokens: usize,
        flops_per_tok: f64,
        hw: &HardwareBwProfile,
    ) -> ExpertDispatchPlan {
        let use_hybrid = match self.phase {
            GatePhase::Warmup { .. } | GatePhase::ProbeHybrid { .. } => true,
            GatePhase::ProbeCpuOnly { .. } => false,
            GatePhase::Locked { prefer_hybrid, .. } => prefer_hybrid,
        };
        if use_hybrid {
            BandwidthAnalyticPolicy::analytic_split(active, chunk_tokens, flops_per_tok, hw)
        } else {
            let mut gpu_resident = Vec::new();
            let mut cpu_computed = Vec::new();
            for e in active {
                if e.tier.is_vram() {
                    gpu_resident.push(e.expert_id);
                } else {
                    cpu_computed.push(e.expert_id);
                }
            }
            ExpertDispatchPlan {
                gpu_resident,
                gpu_streamed: Vec::new(),
                cpu_computed,
            }
        }
    }

    fn record_step_observation(&mut self, active_experts: &[u32], latency_ns: u64) {
        self.tracker.record(active_experts);
        self.phase = match self.phase {
            GatePhase::Warmup { remaining } => {
                if remaining <= 1 {
                    GatePhase::ProbeCpuOnly {
                        remaining: self.probe_steps,
                        sum_ns: 0,
                        samples: 0,
                    }
                } else {
                    GatePhase::Warmup {
                        remaining: remaining - 1,
                    }
                }
            }
            GatePhase::ProbeCpuOnly {
                remaining,
                sum_ns,
                samples,
            } => {
                let next_sum = sum_ns + latency_ns as u128;
                let next_samples = samples + 1;
                if remaining <= 1 {
                    let cpu_avg_ns = next_sum as f64 / (next_samples as f64).max(1.0);
                    GatePhase::ProbeHybrid {
                        remaining: self.probe_steps,
                        cpu_avg_ns,
                        sum_ns: 0,
                        samples: 0,
                    }
                } else {
                    GatePhase::ProbeCpuOnly {
                        remaining: remaining - 1,
                        sum_ns: next_sum,
                        samples: next_samples,
                    }
                }
            }
            GatePhase::ProbeHybrid {
                remaining,
                cpu_avg_ns,
                sum_ns,
                samples,
            } => {
                let next_sum = sum_ns + latency_ns as u128;
                let next_samples = samples + 1;
                if remaining <= 1 {
                    let hyb_avg_ns = next_sum as f64 / (next_samples as f64).max(1.0);
                    let prefer_hybrid =
                        hyb_avg_ns > 0.0 && cpu_avg_ns >= hyb_avg_ns * self.speedup_threshold;
                    GatePhase::Locked {
                        prefer_hybrid,
                        remaining_steps: self.reprobe_interval,
                    }
                } else {
                    GatePhase::ProbeHybrid {
                        remaining: remaining - 1,
                        cpu_avg_ns,
                        sum_ns: next_sum,
                        samples: next_samples,
                    }
                }
            }
            GatePhase::Locked {
                prefer_hybrid,
                remaining_steps,
            } => {
                if remaining_steps <= 1 {
                    GatePhase::ProbeCpuOnly {
                        remaining: self.probe_steps,
                        sum_ns: 0,
                        samples: 0,
                    }
                } else {
                    GatePhase::Locked {
                        prefer_hybrid,
                        remaining_steps: remaining_steps - 1,
                    }
                }
            }
        };
    }

    fn recommend_swap(&mut self, tiers: &[ResidencyTier]) -> Option<(u32, u32)> {
        self.tracker.recommend_swap(tiers)
    }
}
