use crate::VerifyError;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

pub const WARMUP_REPS: usize = 1;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheProbe {
    pub seq_len: usize,
    pub k_width: usize,
    pub v_width: usize,
    pub positions: Vec<usize>,
    pub host_kv_checked: bool,
}

impl CacheProbe {
    pub fn is_cold(&self) -> bool {
        self.seq_len == 0 && self.positions.is_empty() && self.host_kv_checked
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct WorkloadDigest(pub u64);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DecodeBenchConfig {
    pub max_new_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub batch_size: u32,
    pub seed: u64,
}

impl WorkloadDigest {
    pub fn compute(
        prompt_tokens: &[u32],
        output_tokens: &[u32],
        cfg: &DecodeBenchConfig,
    ) -> Self {
        const FNV_OFFSET: u64 = 1_469_598_103_934_665_603;
        const FNV_PRIME: u64 = 1_099_511_628_211;
        let mut h = FNV_OFFSET;
        let mut mix = |val: u64| {
            for b in val.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(FNV_PRIME);
            }
        };
        mix(prompt_tokens.len() as u64);
        for &tok in prompt_tokens {
            mix(tok as u64);
        }
        mix(output_tokens.len() as u64);
        for &tok in output_tokens {
            mix(tok as u64);
        }
        mix(cfg.max_new_tokens as u64);
        mix(cfg.temperature.to_bits() as u64);
        mix(cfg.top_p.to_bits() as u64);
        mix(cfg.batch_size as u64);
        mix(cfg.seed);
        Self(h)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchSample {
    pub cold_start_ms: f64,
    pub ttft_ms: f64,
    pub decode_tps: f64,
    pub prefill_tps: f64,
    pub greedy_tokens: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchRepInput {
    pub sample: BenchSample,
    pub cache_probe: CacheProbe,
    pub digest: WorkloadDigest,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchReceipt {
    pub warmup_reps: usize,
    pub reps: usize,
    pub digest: WorkloadDigest,
    pub mean_cold_start_ms: f64,
    pub mean_ttft_ms: f64,
    pub mean_decode_tps: f64,
    pub mean_prefill_tps: f64,
    pub samples: Vec<BenchSample>,
}

impl BenchReceipt {
    pub fn to_json(&self) -> Result<String, VerifyError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn to_csv(&self) -> String {
        let mut out = String::from(
            "rep,digest,cold_start_ms,ttft_ms,decode_tps,prefill_tps,output_len\n",
        );
        for (idx, s) in self.samples.iter().enumerate() {
            let _ = writeln!(
                out,
                "{},{:016x},{:.6},{:.6},{:.6},{:.6},{}",
                idx,
                self.digest.0,
                s.cold_start_ms,
                s.ttft_ms,
                s.decode_tps,
                s.prefill_tps,
                s.greedy_tokens.len()
            );
        }
        out
    }
}

pub fn greedy_pick(logits: &[f32]) -> Result<u32, VerifyError> {
    if logits.is_empty() {
        return Err(VerifyError::BenchGuardError("empty logit slice".into()));
    }
    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val.is_nan() {
            return Err(VerifyError::BenchGuardError(format!(
                "NaN logit at index {idx}"
            )));
        }
        if (best_idx.is_none() || val > best_val) && val != f32::NEG_INFINITY {
            best_val = val;
            best_idx = Some(idx);
        }
    }
    match best_idx {
        Some(idx) => Ok(idx as u32),
        None => Err(VerifyError::BenchGuardError(
            "all logits are -inf; no valid token".into(),
        )),
    }
}

pub struct BenchGuard;

impl BenchGuard {
    pub fn validate(
        warmup_reps: usize,
        warmup_discarded: bool,
        reps: &[BenchRepInput],
    ) -> Result<BenchReceipt, VerifyError> {
        if !warmup_discarded || warmup_reps < WARMUP_REPS {
            return Err(VerifyError::BenchGuardError(format!(
                "warmup_discarded={warmup_discarded} with warmup_reps={warmup_reps} violates required >= {WARMUP_REPS} discarded warmup rep"
            )));
        }
        if reps.is_empty() {
            return Err(VerifyError::BenchGuardError(
                "at least 1 measured rep required".into(),
            ));
        }

        let expected_digest = reps[0].digest;
        let expected_greedy = &reps[0].sample.greedy_tokens;
        let mut sum_cold = 0.0f64;
        let mut sum_ttft = 0.0f64;
        let mut sum_decode = 0.0f64;
        let mut sum_prefill = 0.0f64;

        for (idx, rep) in reps.iter().enumerate() {
            if !rep.cache_probe.host_kv_checked {
                return Err(VerifyError::BenchGuardError(format!(
                    "rep {idx} did not probe host KV cache"
                )));
            }
            if !rep.cache_probe.is_cold() {
                return Err(VerifyError::BenchGuardError(format!(
                    "rep {idx} started with warm KV cache (seq_len={}, positions={})",
                    rep.cache_probe.seq_len,
                    rep.cache_probe.positions.len()
                )));
            }
            let s = &rep.sample;
            if !s.cold_start_ms.is_finite() || s.cold_start_ms < 0.0 {
                return Err(VerifyError::BenchGuardError(format!(
                    "rep {idx} invalid cold_start_ms {}",
                    s.cold_start_ms
                )));
            }
            if !s.ttft_ms.is_finite() || s.ttft_ms <= 0.0 {
                return Err(VerifyError::BenchGuardError(format!(
                    "rep {idx} invalid ttft_ms {}",
                    s.ttft_ms
                )));
            }
            if !s.decode_tps.is_finite() || s.decode_tps <= 0.0 {
                return Err(VerifyError::BenchGuardError(format!(
                    "rep {idx} invalid decode_tps {}",
                    s.decode_tps
                )));
            }
            if !s.prefill_tps.is_finite() || s.prefill_tps <= 0.0 {
                return Err(VerifyError::BenchGuardError(format!(
                    "rep {idx} invalid prefill_tps {}",
                    s.prefill_tps
                )));
            }
            if rep.digest != expected_digest {
                return Err(VerifyError::BenchGuardError(format!(
                    "rep {idx} workload digest {:016x} != rep 0 {:016x}",
                    rep.digest.0, expected_digest.0
                )));
            }
            if &s.greedy_tokens != expected_greedy {
                return Err(VerifyError::BenchGuardError(format!(
                    "rep {idx} greedy output diverged from rep 0"
                )));
            }

            sum_cold += s.cold_start_ms;
            sum_ttft += s.ttft_ms;
            sum_decode += s.decode_tps;
            sum_prefill += s.prefill_tps;
        }

        let n = reps.len() as f64;
        Ok(BenchReceipt {
            warmup_reps,
            reps: reps.len(),
            digest: expected_digest,
            mean_cold_start_ms: sum_cold / n,
            mean_ttft_ms: sum_ttft / n,
            mean_decode_tps: sum_decode / n,
            mean_prefill_tps: sum_prefill / n,
            samples: reps.iter().map(|r| r.sample.clone()).collect(),
        })
    }
}
