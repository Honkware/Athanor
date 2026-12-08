use crate::backend::{BackendPreference, CpuReferenceBackend, DecodeBackend, StepArgs};
use crate::loop_guard::{GuardAction, LoopEvent, LoopGuard};
use crate::sampling::{
    SamplingParams, TopKAdjustedOutcome, sample_logits_with_bias,
    sample_topk_candidates_with_adjustments,
};
use crate::trace::TraceRecorder;
use athanor_ir::model::{ArchitectureKind, DType, GgufMetaValue, LayerKind, ModelConfig};
use athanor_ir::plan::{ContextBucket, DecodePlan, build_decode_plan};
use athanor_ir::vram::{HostHardwareProfile, VramPlan, load_config_from_dir, plan_vram};
use athanor_quant::checkpoint::{
    DEFAULT_GGUF_ALIGNMENT, GGUF_MAGIC, GgmlType, GgufArchive, SafetensorsArchive, TensorSource,
    write_gguf_file_with_arrays, write_safetensors_file,
};
use athanor_quant::{probe_cuda_device, probe_metal_device};
use athanor_quant::tokenizer::Tokenizer;
use athanor_sched::radix::{
    KV_PAGE_TOKENS, PhysicalPagePool, PrefixToken, RadixState, RetainedPayload,
};
use athanor_sched::spec::SplitMix64;
use athanor_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask};
use athanor_verify::parity::LayerTap;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RuntimeError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("ir error: {0}")]
    Ir(#[from] athanor_ir::IrError),
    #[error("quant error: {0}")]
    Quant(#[from] athanor_quant::QuantError),
    #[error("sched error: {0}")]
    Sched(#[from] athanor_sched::SchedError),
    #[error("arena error: {0}")]
    Arena(String),
    #[error("invalid plan: {0}")]
    InvalidPlan(String),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("missing tensor: {0}")]
    MissingTensor(String),
    #[error("cuda backend unavailable: {0}")]
    CudaUnavailable(String),
    #[error("metal backend unavailable: {0}")]
    MetalUnavailable(String),
    #[error("causal hazard detected: {0}")]
    CausalHazard(String),
    #[error("sequence state error: {0}")]
    StateError(String),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepTimingsNs {
    pub host_submit_ns: u64,
    pub compute_ns: u64,
    pub gpu_compute_ns: Option<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StepResult {
    pub next_token: u32,
    pub logits: Vec<f32>,
    pub timings: StepTimingsNs,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamGuardReport {
    pub events: Vec<LoopEvent>,
    pub repetition_stopped: bool,
}

#[allow(clippy::large_enum_variant)]
enum ExecutionBackend {
    Cpu(CpuReferenceBackend),
    Qwen4(Box<crate::qwen4::Qwen4Engine>),
    Qwen4Metal(Box<crate::metal::Qwen4MetalEngine>),
    Ptx(Box<crate::unified::UnifiedEngine>),
    Metal(Box<crate::metal::UnifiedMetalEngine>),
}

pub struct LoadedModel {
    config: ModelConfig,
    tokenizer: Tokenizer,
    vram_plan: VramPlan,
    decode_plan: DecodePlan,
    backend: ExecutionBackend,
    radix_pool: PhysicalPagePool,
    radix: RadixState,
    trace: TraceRecorder,
    gguf_chat_template: Option<String>,
}

impl LoadedModel {
    pub fn load_from_source(
        source: &dyn TensorSource,
        config: Option<ModelConfig>,
        tokenizer: Option<Tokenizer>,
        hw: &HostHardwareProfile,
    ) -> Result<Self, RuntimeError> {
        Self::load_from_source_with_backend(
            source,
            config,
            tokenizer,
            hw,
            BackendPreference::Auto,
        )
    }

    pub fn load_from_source_with_backend(
        source: &dyn TensorSource,
        config: Option<ModelConfig>,
        tokenizer: Option<Tokenizer>,
        hw: &HostHardwareProfile,
        pref: BackendPreference,
    ) -> Result<Self, RuntimeError> {
        Self::load_from_source_with_options(
            source,
            config,
            tokenizer,
            hw,
            pref,
            crate::unified::UnifiedOptions::default(),
        )
    }

    pub fn load_from_source_with_options(
        source: &dyn TensorSource,
        config: Option<ModelConfig>,
        tokenizer: Option<Tokenizer>,
        hw: &HostHardwareProfile,
        pref: BackendPreference,
        unified_opts: crate::unified::UnifiedOptions,
    ) -> Result<Self, RuntimeError> {
        let cfg = config
            .or_else(|| source.model_config().cloned())
            .ok_or_else(|| {
                RuntimeError::InvalidArgument(
                    "ModelConfig missing in both argument and TensorSource".into(),
                )
            })?;
        let tok = tokenizer
            .unwrap_or_else(|| Tokenizer::byte_fallback_default(cfg.vocab_size as usize));
        let mut vram_plan = plan_vram(&cfg, hw, None)?;
        let requested_slots = if unified_opts.max_slots > 0 {
            unified_opts.max_slots.clamp(1, 32)
        } else {
            vram_plan.max_concurrent_slots.clamp(1, 32) as usize
        };
        vram_plan.max_concurrent_slots = requested_slots as u32;
        let page_size = KV_PAGE_TOKENS as usize;
        let max_seq_cap = (cfg.max_seq_len as usize).min(unified_opts.max_seq_len.max(64));
        let pages_per_slot = max_seq_cap.div_ceil(page_size).max(2);

        if pref == BackendPreference::Cuda && probe_cuda_device(unified_opts.device_ordinal).is_none()
        {
            return Err(RuntimeError::CudaUnavailable(
                "no CUDA device available for PTX backend".into(),
            ));
        }
        if pref == BackendPreference::Metal
            && usize::try_from(unified_opts.device_ordinal)
                .ok()
                .and_then(probe_metal_device)
                .is_none()
        {
            return Err(RuntimeError::MetalUnavailable(
                "no Metal device available for MSL backend".into(),
            ));
        }
        if pref == BackendPreference::Metal
            && (cfg.gdn_layer_count() > 0 || cfg.is_qwen4_moe())
        {
            return Err(RuntimeError::MetalUnavailable(
                "Metal backend Stage 1 does not yet support Qwen4/GDN architectures (planned for Stage 2)".into(),
            ));
        }

        let want_ptx = match pref {
            BackendPreference::Cpu | BackendPreference::Metal => false,
            BackendPreference::Cuda => true,
            BackendPreference::Auto => {
                hw.cards.iter().any(|c| c.total_vram_bytes > 0)
                    && probe_cuda_device(unified_opts.device_ordinal).is_some()
            }
        } && cfg.gdn_layer_count() == 0
            && !cfg.is_qwen4_moe();

        if want_ptx {
            let mut opts = unified_opts;
            opts.max_slots = requested_slots;
            let engine = crate::unified::UnifiedEngine::open_from_source(source, cfg.clone(), opts)?;
            let decode_plan =
                build_decode_plan(&cfg, 1, requested_slots as u32, pages_per_slot as u32);
            let total_pages = (pages_per_slot * requested_slots).max(16);
            let radix_pool = PhysicalPagePool::new(total_pages);
            let radix = RadixState::new((total_pages * 2).max(16), false)?;
            return Ok(Self {
                config: cfg,
                tokenizer: tok,
                vram_plan,
                decode_plan,
                backend: ExecutionBackend::Ptx(Box::new(engine)),
                radix_pool,
                radix,
                trace: TraceRecorder::new(),
                gguf_chat_template: None,
            });
        }

        let want_metal = match pref {
            BackendPreference::Cpu | BackendPreference::Cuda => false,
            BackendPreference::Metal => true,
            BackendPreference::Auto => {
                hw.cards.iter().any(|c| c.total_vram_bytes > 0)
                    && usize::try_from(unified_opts.device_ordinal)
                        .ok()
                        .and_then(probe_metal_device)
                        .is_some()
            }
        } && cfg.gdn_layer_count() == 0
            && !cfg.is_qwen4_moe();

        if want_metal {
            let mut opts = unified_opts;
            opts.max_slots = requested_slots;
            let engine =
                crate::metal::UnifiedMetalEngine::open_from_source(source, cfg.clone(), opts)?;
            let decode_plan =
                build_decode_plan(&cfg, 1, requested_slots as u32, pages_per_slot as u32);
            let total_pages = (pages_per_slot * requested_slots).max(16);
            let radix_pool = PhysicalPagePool::new(total_pages);
            let radix = RadixState::new((total_pages * 2).max(16), false)?;
            return Ok(Self {
                config: cfg,
                tokenizer: tok,
                vram_plan,
                decode_plan,
                backend: ExecutionBackend::Metal(Box::new(engine)),
                radix_pool,
                radix,
                trace: TraceRecorder::new(),
                gguf_chat_template: None,
            });
        }

        let decode_plan =
            build_decode_plan(&cfg, 1, requested_slots as u32, pages_per_slot as u32);
        let total_pages = (pages_per_slot * requested_slots).max(16);

        let mut cpu = CpuReferenceBackend::from_tensor_source(
            source,
            cfg.clone(),
            requested_slots,
            page_size,
            total_pages,
        )?;
        cpu.prepare_plan(&decode_plan)?;
        let backend = ExecutionBackend::Cpu(cpu);

        let is_hybrid = cfg.gdn_layer_count() > 0;
        let radix_pool = PhysicalPagePool::new(total_pages);
        let radix = RadixState::new((total_pages * 2).max(16), is_hybrid)?;

        Ok(Self {
            config: cfg,
            tokenizer: tok,
            vram_plan,
            decode_plan,
            backend,
            radix_pool,
            radix,
            trace: TraceRecorder::new(),
            gguf_chat_template: None,
        })
    }

    pub fn open_qwen4(
        dir: impl AsRef<Path>,
        opts: crate::qwen4::Qwen4Options,
        hw: &HostHardwareProfile,
    ) -> Result<Self, RuntimeError> {
        let dir = dir.as_ref();
        let engine = crate::qwen4::Qwen4Engine::open(dir, opts)?;
        let config = engine.config().clone();
        let tokenizer = Tokenizer::open_model_dir(dir)?
            .ok_or_else(|| RuntimeError::InvalidArgument("missing tokenizer in model dir".into()))?;
        let mut vram_plan = plan_vram(&config, hw, None)?;
        // Qwen4Engine holds one resident sequence state on GPU; serialize slot checkouts to slot 0.
        vram_plan.max_concurrent_slots = 1;
        let page_size = KV_PAGE_TOKENS as usize;
        let max_seq_cap = (config.max_seq_len as usize).min(8192);
        let pages_per_slot = max_seq_cap.div_ceil(page_size).max(2);
        let decode_plan = build_decode_plan(&config, 1, 1, pages_per_slot as u32);
        let total_pages = pages_per_slot.max(16);
        let is_hybrid = config.gdn_layer_count() > 0;
        let radix_pool = PhysicalPagePool::new(total_pages);
        let radix = RadixState::new((total_pages * 2).max(16), is_hybrid)?;

        Ok(Self {
            config,
            tokenizer,
            vram_plan,
            decode_plan,
            backend: ExecutionBackend::Qwen4(Box::new(engine)),
            radix_pool,
            radix,
            trace: TraceRecorder::new(),
            gguf_chat_template: None,
        })
    }

    pub fn open_qwen4_metal(
        dir: impl AsRef<Path>,
        opts: crate::qwen4::Qwen4Options,
        hw: &HostHardwareProfile,
    ) -> Result<Self, RuntimeError> {
        let dir = dir.as_ref();
        let engine = crate::metal::Qwen4MetalEngine::open(dir, opts)?;
        let config = engine.config().clone();
        let tokenizer = Tokenizer::open_model_dir(dir)?
            .ok_or_else(|| RuntimeError::InvalidArgument("missing tokenizer in model dir".into()))?;
        let mut vram_plan = plan_vram(&config, hw, None)?;
        vram_plan.max_concurrent_slots = 1;
        let page_size = KV_PAGE_TOKENS as usize;
        let max_seq_cap = (config.max_seq_len as usize).min(engine.opts.max_seq_len.max(64));
        let pages_per_slot = max_seq_cap.div_ceil(page_size).max(2);
        let decode_plan = build_decode_plan(&config, 1, 1, pages_per_slot as u32);
        let total_pages = pages_per_slot.max(16);
        let is_hybrid = config.gdn_layer_count() > 0;
        let radix_pool = PhysicalPagePool::new(total_pages);
        let radix = RadixState::new((total_pages * 2).max(16), is_hybrid)?;

        Ok(Self {
            config,
            tokenizer,
            vram_plan,
            decode_plan,
            backend: ExecutionBackend::Qwen4Metal(Box::new(engine)),
            radix_pool,
            radix,
            trace: TraceRecorder::new(),
            gguf_chat_template: None,
        })
    }

    pub fn open_path(
        path: impl AsRef<Path>,
        hw: &HostHardwareProfile,
    ) -> Result<Self, RuntimeError> {
        Self::open_path_with_backend(path, hw, BackendPreference::Auto)
    }

    pub fn open_path_with_backend(
        path: impl AsRef<Path>,
        hw: &HostHardwareProfile,
        pref: BackendPreference,
    ) -> Result<Self, RuntimeError> {
        Self::open_path_with_options(
            path,
            hw,
            pref,
            crate::unified::UnifiedOptions::default(),
        )
    }

    pub fn open_path_with_options(
        path: impl AsRef<Path>,
        hw: &HostHardwareProfile,
        pref: BackendPreference,
        unified_opts: crate::unified::UnifiedOptions,
    ) -> Result<Self, RuntimeError> {
        let path = path.as_ref();
        let gguf_file = if path.is_file() {
            let ext_is_gguf = path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            if ext_is_gguf {
                Some(path.to_path_buf())
            } else {
                let mut magic = [0u8; 4];
                let mut f = File::open(path)?;
                if f.read_exact(&mut magic).is_ok() && u32::from_le_bytes(magic) == GGUF_MAGIC {
                    Some(path.to_path_buf())
                } else {
                    None
                }
            }
        } else if path.is_dir() && !dir_has_safetensors(path) {
            find_gguf_in_dir(path)
        } else {
            None
        };

        if let Some(gguf_path) = gguf_file {
            let gguf = GgufArchive::open(&gguf_path)?;
            let chat_tmpl = extract_gguf_chat_template(&gguf);
            let parent = gguf_path.parent().unwrap_or_else(|| Path::new("."));
            let tok = Tokenizer::from_gguf(&gguf)
                .ok()
                .or_else(|| Tokenizer::open_model_dir(parent).ok().flatten())
                .or_else(|| {
                    path.is_dir()
                        .then(|| Tokenizer::open_model_dir(path).ok().flatten())
                        .flatten()
                });
            let mut model =
                Self::load_from_source_with_options(&gguf, None, tok, hw, pref, unified_opts)?;
            model.gguf_chat_template = chat_tmpl;
            return Ok(model);
        }

        let base_dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or_else(|| Path::new("."))
        };
        if pref != BackendPreference::Cpu && base_dir.join("config.json").is_file() {
            let has_metal = usize::try_from(unified_opts.device_ordinal)
                .ok()
                .and_then(probe_metal_device)
                .is_some();
            if pref == BackendPreference::Metal && !has_metal {
                return Err(RuntimeError::MetalUnavailable(
                    "no Metal device available for MSL backend".into(),
                ));
            }
            let want_cuda = match pref {
                BackendPreference::Cpu | BackendPreference::Metal => false,
                BackendPreference::Cuda => true,
                BackendPreference::Auto => {
                    hw.cards.iter().any(|c| c.total_vram_bytes > 0)
                        && probe_cuda_device(unified_opts.device_ordinal).is_some()
                }
            };
            let want_metal_qwen4 = match pref {
                BackendPreference::Cpu | BackendPreference::Cuda => false,
                BackendPreference::Metal => has_metal,
                BackendPreference::Auto => {
                    hw.cards.iter().any(|c| c.total_vram_bytes > 0) && !want_cuda && has_metal
                }
            };
            if let Ok(cfg) = load_config_from_dir(base_dir) && cfg.is_qwen4_moe() {
                if want_cuda {
                    return Self::open_qwen4(base_dir, crate::qwen4::Qwen4Options::default(), hw);
                }
                if want_metal_qwen4 {
                    let q_opts = crate::qwen4::Qwen4Options {
                        device_ordinal: unified_opts.device_ordinal,
                        max_seq_len: unified_opts.max_seq_len,
                        ..crate::qwen4::Qwen4Options::default()
                    };
                    return Self::open_qwen4_metal(base_dir, q_opts, hw);
                }
            }
            if pref == BackendPreference::Metal
                && let Ok(cfg) = load_config_from_dir(base_dir)
                && cfg.gdn_layer_count() > 0
            {
                return Err(RuntimeError::MetalUnavailable(
                    "Metal backend Stage 2 supports Qwen4 MoE and dense/MoE transformers; non-Qwen4 GDN checkpoints are unsupported"
                        .into(),
                ));
            }
        }

        let st = SafetensorsArchive::open(path)?;
        let tok = Tokenizer::open_model_dir(base_dir)?;
        Self::load_from_source_with_options(&st, None, tok, hw, pref, unified_opts)
    }

    pub fn synthetic_tiny(
        arch: ArchitectureKind,
        hw: &HostHardwareProfile,
    ) -> Result<Self, RuntimeError> {
        Self::synthetic_tiny_with_backend(arch, hw, BackendPreference::Auto)
    }

    pub fn synthetic_tiny_with_backend(
        arch: ArchitectureKind,
        hw: &HostHardwareProfile,
        pref: BackendPreference,
    ) -> Result<Self, RuntimeError> {
        let cfg = match arch {
            ArchitectureKind::DenseTransformer => ModelConfig::tiny_dense(),
            ArchitectureKind::MixtureOfExperts => ModelConfig::tiny_moe(),
            ArchitectureKind::HybridAttentionGdn => ModelConfig::tiny_hybrid_gdn(),
        };
        let bytes = build_synthetic_gguf_bytes(&cfg, 0xA74A_2026)?;
        let gguf = GgufArchive::from_bytes(bytes)?;
        Self::load_from_source_with_backend(&gguf, Some(cfg), None, hw, pref)
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn gguf_chat_template(&self) -> Option<&str> {
        self.gguf_chat_template.as_deref()
    }

    pub fn vram_plan(&self) -> &VramPlan {
        &self.vram_plan
    }

    pub fn decode_plan(&self) -> &DecodePlan {
        &self.decode_plan
    }

    pub fn is_qwen4(&self) -> bool {
        matches!(
            self.backend,
            ExecutionBackend::Qwen4(_) | ExecutionBackend::Qwen4Metal(_)
        )
    }

    pub fn is_ptx(&self) -> bool {
        matches!(self.backend, ExecutionBackend::Ptx(_))
    }

    pub fn is_metal(&self) -> bool {
        matches!(
            self.backend,
            ExecutionBackend::Metal(_) | ExecutionBackend::Qwen4Metal(_)
        )
    }

    pub fn max_slots(&self) -> usize {
        match &self.backend {
            ExecutionBackend::Qwen4(_) | ExecutionBackend::Qwen4Metal(_) => 1,
            ExecutionBackend::Ptx(eng) => eng.max_slots(),
            ExecutionBackend::Metal(eng) => eng.max_slots(),
            ExecutionBackend::Cpu(_) => self.vram_plan.max_concurrent_slots.clamp(1, 32) as usize,
        }
    }

    pub fn supports_gpu_stream(&self) -> bool {
        matches!(
            self.backend,
            ExecutionBackend::Qwen4(_)
                | ExecutionBackend::Qwen4Metal(_)
                | ExecutionBackend::Ptx(_)
                | ExecutionBackend::Metal(_)
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_generate_stream<F>(
        &mut self,
        slot: u32,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        sampling: &crate::sampling::SamplingParams,
        automaton: Option<&mut JsonSchemaAutomaton>,
        cancel: Option<&AtomicBool>,
        on_token: F,
    ) -> Result<Option<(Vec<u32>, crate::qwen4::Qwen4RunStats)>, RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        match &mut self.backend {
            ExecutionBackend::Qwen4(q) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 backend supports slot 0 only, got {slot}"
                    )));
                }
                Ok(Some(q.generate_stream(
                    prompt_ids,
                    max_new_tokens,
                    stop_on_eos,
                    sampling,
                    automaton,
                    cancel,
                    on_token,
                )?))
            }
            ExecutionBackend::Ptx(eng) => Ok(Some(eng.generate_stream(
                slot as usize,
                prompt_ids,
                max_new_tokens,
                stop_on_eos,
                sampling,
                automaton,
                cancel,
                on_token,
            )?)),
            ExecutionBackend::Metal(eng) => Ok(Some(eng.generate_stream(
                slot as usize,
                prompt_ids,
                max_new_tokens,
                stop_on_eos,
                sampling,
                automaton,
                cancel,
                on_token,
            )?)),
            ExecutionBackend::Qwen4Metal(eng) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 metal backend supports slot 0 only, got {slot}"
                    )));
                }
                Ok(Some(eng.generate_stream(
                    prompt_ids,
                    max_new_tokens,
                    stop_on_eos,
                    sampling,
                    automaton,
                    cancel,
                    on_token,
                )?))
            }
            ExecutionBackend::Cpu(_) => Ok(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_generate_stream_with_guard<F>(
        &mut self,
        slot: u32,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        sampling: &SamplingParams,
        automaton: Option<&mut JsonSchemaAutomaton>,
        defer_schema_until_answer: bool,
        mut guard: Option<&mut LoopGuard>,
        cancel: Option<&AtomicBool>,
        on_token: F,
    ) -> Result<Option<(Vec<u32>, crate::qwen4::Qwen4RunStats, StreamGuardReport)>, RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        match &mut self.backend {
            ExecutionBackend::Qwen4(q) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 backend supports slot 0 only, got {slot}"
                    )));
                }
                let use_fast_qwen4 = guard.is_none()
                    && !defer_schema_until_answer
                    && !sampling.has_token_penalties()
                    && !sampling.has_dry()
                    && (!sampling.min_p.is_finite() || sampling.min_p <= 0.0);
                if use_fast_qwen4 {
                    let (toks, stats) = q.generate_stream(
                        prompt_ids,
                        max_new_tokens,
                        stop_on_eos,
                        sampling,
                        automaton,
                        cancel,
                        on_token,
                    )?;
                    return Ok(Some((toks, stats, StreamGuardReport::default())));
                }
                let res = run_qwen4_with_guard(
                    q,
                    &self.tokenizer,
                    prompt_ids,
                    max_new_tokens,
                    stop_on_eos,
                    sampling,
                    automaton,
                    defer_schema_until_answer,
                    guard,
                    cancel,
                    on_token,
                )?;
                Ok(Some(res))
            }
            ExecutionBackend::Ptx(eng) => {
                let (toks, stats, repetition_stopped) = eng.generate_stream_with_guard(
                    slot as usize,
                    prompt_ids,
                    max_new_tokens,
                    stop_on_eos,
                    sampling,
                    automaton,
                    defer_schema_until_answer,
                    guard.as_deref_mut(),
                    Some(&self.tokenizer),
                    cancel,
                    on_token,
                )?;
                let events = guard
                    .as_deref()
                    .map(|g| g.events().to_vec())
                    .unwrap_or_default();
                Ok(Some((
                    toks,
                    stats,
                    StreamGuardReport {
                        events,
                        repetition_stopped,
                    },
                )))
            }
            ExecutionBackend::Metal(eng) => {
                let (toks, stats, repetition_stopped) = eng.generate_stream_with_guard(
                    slot as usize,
                    prompt_ids,
                    max_new_tokens,
                    stop_on_eos,
                    sampling,
                    automaton,
                    defer_schema_until_answer,
                    guard.as_deref_mut(),
                    Some(&self.tokenizer),
                    cancel,
                    on_token,
                )?;
                let events = guard
                    .as_deref()
                    .map(|g| g.events().to_vec())
                    .unwrap_or_default();
                Ok(Some((
                    toks,
                    stats,
                    StreamGuardReport {
                        events,
                        repetition_stopped,
                    },
                )))
            }
            ExecutionBackend::Qwen4Metal(eng) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 metal backend supports slot 0 only, got {slot}"
                    )));
                }
                let (toks, stats, repetition_stopped) = eng.generate_stream_with_guard(
                    prompt_ids,
                    max_new_tokens,
                    stop_on_eos,
                    sampling,
                    automaton,
                    defer_schema_until_answer,
                    guard.as_deref_mut(),
                    Some(&self.tokenizer),
                    cancel,
                    on_token,
                )?;
                let events = guard
                    .as_deref()
                    .map(|g| g.events().to_vec())
                    .unwrap_or_default();
                Ok(Some((
                    toks,
                    stats,
                    StreamGuardReport {
                        events,
                        repetition_stopped,
                    },
                )))
            }
            ExecutionBackend::Cpu(_) => Ok(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_generate_qwen4_stream<F>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        stop_on_eos: bool,
        sampling: &crate::qwen4::Qwen4SamplingParams,
        automaton: Option<&mut JsonSchemaAutomaton>,
        cancel: Option<&AtomicBool>,
        on_token: F,
    ) -> Result<Option<(Vec<u32>, crate::qwen4::Qwen4RunStats)>, RuntimeError>
    where
        F: FnMut(u32) -> bool,
    {
        self.try_generate_stream(
            0,
            prompt_ids,
            max_new_tokens,
            stop_on_eos,
            sampling,
            automaton,
            cancel,
            on_token,
        )
    }

    pub fn backend_name(&self) -> &'static str {
        match &self.backend {
            ExecutionBackend::Cpu(cpu) => cpu.backend_name(),
            ExecutionBackend::Qwen4(_) => "cuda-qwen4",
            ExecutionBackend::Qwen4Metal(_) => "metal-qwen4",
            ExecutionBackend::Ptx(_) => "cuda-ptx",
            ExecutionBackend::Metal(_) => "metal-msl",
        }
    }

    pub fn quant_mode(&self) -> &'static str {
        match &self.backend {
            ExecutionBackend::Cpu(_) => "f32",
            ExecutionBackend::Qwen4(_) => "nvfp4",
            ExecutionBackend::Qwen4Metal(eng) => eng.quant_mode(),
            ExecutionBackend::Ptx(eng) => eng.quant_mode(),
            ExecutionBackend::Metal(eng) => eng.quant_mode(),
        }
    }

    pub fn is_cuda(&self) -> bool {
        matches!(
            self.backend,
            ExecutionBackend::Qwen4(_) | ExecutionBackend::Ptx(_)
        )
    }

    pub fn cpu_backend(&self) -> Option<&CpuReferenceBackend> {
        match &self.backend {
            ExecutionBackend::Cpu(cpu) => Some(cpu),
            ExecutionBackend::Qwen4(_)
            | ExecutionBackend::Qwen4Metal(_)
            | ExecutionBackend::Ptx(_)
            | ExecutionBackend::Metal(_) => None,
        }
    }

    pub fn cpu_backend_mut(&mut self) -> Option<&mut CpuReferenceBackend> {
        match &mut self.backend {
            ExecutionBackend::Cpu(cpu) => Some(cpu),
            ExecutionBackend::Qwen4(_)
            | ExecutionBackend::Qwen4Metal(_)
            | ExecutionBackend::Ptx(_)
            | ExecutionBackend::Metal(_) => None,
        }
    }

    pub fn set_layer_tap(&mut self, tap: Option<Arc<LayerTap>>) {
        if let ExecutionBackend::Cpu(cpu) = &mut self.backend {
            cpu.set_layer_tap(tap);
        }
    }

    pub fn sequence_len(&self, slot: u32) -> Result<usize, RuntimeError> {
        match &self.backend {
            ExecutionBackend::Cpu(cpu) => cpu.slot_seq_len(slot as usize),
            ExecutionBackend::Qwen4(q) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 backend supports slot 0 only, got {slot}"
                    )));
                }
                Ok(q.seq_pos)
            }
            ExecutionBackend::Ptx(eng) => eng.slot_seq_len(slot as usize),
            ExecutionBackend::Metal(eng) => eng.slot_seq_len(slot as usize),
            ExecutionBackend::Qwen4Metal(eng) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 metal backend supports slot 0 only, got {slot}"
                    )));
                }
                Ok(eng.seq_pos)
            }
        }
    }

    pub fn reset_sequence(&mut self, slot: u32) -> Result<(), RuntimeError> {
        match &mut self.backend {
            ExecutionBackend::Cpu(cpu) => cpu.reset_slot(slot as usize),
            ExecutionBackend::Qwen4(q) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 backend supports slot 0 only, got {slot}"
                    )));
                }
                q.reset()
            }
            ExecutionBackend::Qwen4Metal(eng) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 metal backend supports slot 0 only, got {slot}"
                    )));
                }
                eng.reset()
            }
            ExecutionBackend::Ptx(eng) => eng.reset_slot(slot as usize),
            ExecutionBackend::Metal(eng) => eng.reset_slot(slot as usize),
        }
    }

    pub fn rewind_slot(&mut self, slot: u32, new_len: usize) -> Result<(), RuntimeError> {
        match &mut self.backend {
            ExecutionBackend::Cpu(cpu) => cpu.rewind_slot(slot as usize, new_len),
            ExecutionBackend::Ptx(eng) => eng.rewind_slot(slot as usize, new_len),
            ExecutionBackend::Metal(eng) => eng.rewind_slot(slot as usize, new_len),
            ExecutionBackend::Qwen4(_) | ExecutionBackend::Qwen4Metal(_) => Err(RuntimeError::StateError(
                "cannot rewind slot on Qwen4 hybrid GatedDeltaNet backend".into(),
            )),
        }
    }

    pub fn verify_tokens_with_logits(
        &mut self,
        slot: u32,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        match &mut self.backend {
            ExecutionBackend::Ptx(eng) => eng.verify_tokens_with_logits(slot as usize, tokens),
            ExecutionBackend::Metal(eng) => eng.verify_tokens_with_logits(slot as usize, tokens),
            ExecutionBackend::Cpu(_) => {
                let mut out = Vec::with_capacity(tokens.len());
                for &tok in tokens {
                    let step = self.decode_step(slot, tok)?;
                    out.push(step.logits);
                }
                Ok(out)
            }
            ExecutionBackend::Qwen4(q) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 backend supports slot 0 only, got {slot}"
                    )));
                }
                let mut out = Vec::with_capacity(tokens.len());
                for &tok in tokens {
                    let (_, logits) = q.decode_step_with_logits(tok)?;
                    out.push(logits);
                }
                Ok(out)
            }
            ExecutionBackend::Qwen4Metal(eng) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 metal backend supports slot 0 only, got {slot}"
                    )));
                }
                eng.verify_tokens_with_logits(tokens)
            }
        }
    }

    pub fn verify_tokens_greedy(
        &mut self,
        slot: u32,
        tokens: &[u32],
    ) -> Result<Vec<u32>, RuntimeError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        match &mut self.backend {
            ExecutionBackend::Ptx(eng) => eng.verify_tokens_greedy(slot as usize, tokens),
            ExecutionBackend::Metal(eng) => eng.verify_tokens_greedy(slot as usize, tokens),
            ExecutionBackend::Cpu(_) => {
                let mut out = Vec::with_capacity(tokens.len());
                for &tok in tokens {
                    let (next_tok, _) = self.decode_step_greedy(slot, tok)?;
                    out.push(next_tok);
                }
                Ok(out)
            }
            ExecutionBackend::Qwen4(q) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 backend supports slot 0 only, got {slot}"
                    )));
                }
                let mut out = Vec::with_capacity(tokens.len());
                for &tok in tokens {
                    out.push(q.decode_step_greedy(tok)?);
                }
                Ok(out)
            }
            ExecutionBackend::Qwen4Metal(eng) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 metal backend supports slot 0 only, got {slot}"
                    )));
                }
                eng.verify_tokens_greedy(tokens)
            }
        }
    }

    pub fn cache_probe(&self, tokens: &[u32]) -> usize {
        if tokens.len() < KV_PAGE_TOKENS as usize {
            return 0;
        }
        let wrapped: Vec<PrefixToken> = tokens
            .iter()
            .enumerate()
            .map(|(i, &id)| PrefixToken::text(id, i as u32))
            .collect();
        self.radix.peek_prefix(&wrapped).matched_tokens
    }

    pub fn hidden_states(&self, tokens: &[u32]) -> Result<Vec<f32>, RuntimeError> {
        match &self.backend {
            ExecutionBackend::Cpu(cpu) => cpu.hidden_states(tokens),
            ExecutionBackend::Qwen4(_)
            | ExecutionBackend::Qwen4Metal(_)
            | ExecutionBackend::Ptx(_)
            | ExecutionBackend::Metal(_) => {
                let _ = tokens;
                Err(RuntimeError::InvalidArgument(
                    "hidden_states extraction is not supported on GPU backends".into(),
                ))
            }
        }
    }

    pub fn extract_hidden_states(&mut self, tokens: &[u32]) -> Result<Vec<f32>, RuntimeError> {
        match &mut self.backend {
            ExecutionBackend::Cpu(cpu) => cpu.hidden_states(tokens),
            ExecutionBackend::Ptx(eng) => eng.hidden_states(tokens),
            ExecutionBackend::Metal(eng) => eng.hidden_states(tokens),
            ExecutionBackend::Qwen4(_) | ExecutionBackend::Qwen4Metal(_) => {
                let _ = tokens;
                Err(RuntimeError::InvalidArgument(
                    "hidden_states extraction is not supported on qwen4 backend".into(),
                ))
            }
        }
    }

    fn register_prefill_prefix(&mut self, slot: u32, tokens: &[u32]) {
        let page_toks = KV_PAGE_TOKENS as usize;
        if tokens.len() >= page_toks {
            let need_pages = tokens.len() / page_toks;
            if self.radix_pool.counts().free < need_pages {
                let _ = self.radix.evict_pages(&mut self.radix_pool, need_pages); // ignore: best-effort prefix cache eviction when full
            }
            if self.radix_pool.counts().free >= need_pages {
                let payload = if self.config.gdn_layer_count() > 0 {
                    RetainedPayload::HybridCheckpoint {
                        state_slot: slot,
                        tail_page: None,
                    }
                } else {
                    RetainedPayload::KvPagesOnly
                };
                let _ = self.radix.insert_text_tokens(
                    &mut self.radix_pool,
                    tokens,
                    payload,
                    false,
                ); // ignore: prefix registration is advisory
            }
        }
    }

    pub fn prefill(&mut self, slot: u32, tokens: &[u32]) -> Result<StepResult, RuntimeError> {
        if tokens.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "prefill requires at least one token".into(),
            ));
        }

        let vocab = self.config.vocab_size as usize;
        let mut total_submit = 0u64;
        let mut total_compute = 0u64;
        let total_gpu_ns: Option<u64> = None;
        let (next_token, logits) = match &mut self.backend {
            ExecutionBackend::Cpu(cpu) => {
                cpu.reset_slot(slot as usize)?;
                let bucket = ContextBucket::for_seq_len(self.config.max_seq_len);
                let slot_arr = [slot as i32];
                let mut out_tok = [0i32];

                for (pos, &tok) in tokens.iter().enumerate() {
                    let input_arr = [tok as i32];
                    let pos_arr = [pos as i32];
                    let args = StepArgs {
                        batch_size: 1,
                        bucket,
                        slots: &slot_arr,
                        reuse_device_loopback: false,
                        host_input_ids: &input_arr,
                        host_positions: &pos_arr,
                    };
                    let t = cpu.step(&self.decode_plan, &args, &mut out_tok)?;
                    total_submit = total_submit.saturating_add(t.host_submit_ns);
                    total_compute = total_compute.saturating_add(t.compute_ns);
                }
                let logits = cpu.arena_logits_slice(&self.decode_plan)?[..vocab].to_vec();
                (out_tok[0] as u32, logits)
            }
            ExecutionBackend::Qwen4(q) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 backend supports slot 0 only, got {slot}"
                    )));
                }
                let t0 = Instant::now();
                let (next_tok, logits) = q.prefill_with_logits(tokens)?;
                total_compute = t0.elapsed().as_nanos() as u64;
                (next_tok, logits)
            }
            ExecutionBackend::Ptx(eng) => {
                let t0 = Instant::now();
                let (next_tok, logits) = eng.prefill_with_logits(slot as usize, tokens)?;
                total_compute = t0.elapsed().as_nanos() as u64;
                (next_tok, logits)
            }
            ExecutionBackend::Metal(eng) => {
                let t0 = Instant::now();
                let (next_tok, logits) = eng.prefill_with_logits(slot as usize, tokens)?;
                total_compute = t0.elapsed().as_nanos() as u64;
                (next_tok, logits)
            }
            ExecutionBackend::Qwen4Metal(eng) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 metal backend supports slot 0 only, got {slot}"
                    )));
                }
                let t0 = Instant::now();
                let (next_tok, logits) = eng.prefill_with_logits(tokens)?;
                total_compute = t0.elapsed().as_nanos() as u64;
                (next_tok, logits)
            }
        };

        self.register_prefill_prefix(slot, tokens);

        Ok(StepResult {
            next_token,
            logits,
            timings: StepTimingsNs {
                host_submit_ns: total_submit,
                compute_ns: total_compute,
                gpu_compute_ns: total_gpu_ns,
            },
        })
    }

    pub fn prefill_greedy(
        &mut self,
        slot: u32,
        tokens: &[u32],
    ) -> Result<(u32, StepTimingsNs), RuntimeError> {
        if tokens.is_empty() {
            return Err(RuntimeError::InvalidArgument(
                "prefill_greedy requires at least one token".into(),
            ));
        }

        let mut total_submit = 0u64;
        let mut total_compute = 0u64;
        let total_gpu_ns: Option<u64> = None;
        let next_token = match &mut self.backend {
            ExecutionBackend::Cpu(cpu) => {
                cpu.reset_slot(slot as usize)?;
                let bucket = ContextBucket::for_seq_len(self.config.max_seq_len);
                let slot_arr = [slot as i32];
                let mut out_tok = [0i32];

                for (pos, &tok) in tokens.iter().enumerate() {
                    let input_arr = [tok as i32];
                    let pos_arr = [pos as i32];
                    let args = StepArgs {
                        batch_size: 1,
                        bucket,
                        slots: &slot_arr,
                        reuse_device_loopback: false,
                        host_input_ids: &input_arr,
                        host_positions: &pos_arr,
                    };
                    let t = cpu.step(&self.decode_plan, &args, &mut out_tok)?;
                    total_submit = total_submit.saturating_add(t.host_submit_ns);
                    total_compute = total_compute.saturating_add(t.compute_ns);
                }
                out_tok[0] as u32
            }
            ExecutionBackend::Qwen4(q) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 backend supports slot 0 only, got {slot}"
                    )));
                }
                let t0 = Instant::now();
                let next_tok = q.prefill(tokens)?;
                total_compute = t0.elapsed().as_nanos() as u64;
                next_tok
            }
            ExecutionBackend::Ptx(eng) => {
                let t0 = Instant::now();
                let next_tok = eng.prefill_greedy(slot as usize, tokens)?;
                total_compute = t0.elapsed().as_nanos() as u64;
                next_tok
            }
            ExecutionBackend::Metal(eng) => {
                let t0 = Instant::now();
                let next_tok = eng.prefill_greedy(slot as usize, tokens)?;
                total_compute = t0.elapsed().as_nanos() as u64;
                next_tok
            }
            ExecutionBackend::Qwen4Metal(eng) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 metal backend supports slot 0 only, got {slot}"
                    )));
                }
                let t0 = Instant::now();
                let next_tok = eng.prefill(tokens)?;
                total_compute = t0.elapsed().as_nanos() as u64;
                next_tok
            }
        };

        self.register_prefill_prefix(slot, tokens);

        Ok((
            next_token,
            StepTimingsNs {
                host_submit_ns: total_submit,
                compute_ns: total_compute,
                gpu_compute_ns: total_gpu_ns,
            },
        ))
    }

    pub fn decode_step_into(
        &mut self,
        slot: u32,
        token: u32,
        out_logits: &mut [f32],
    ) -> Result<(u32, StepTimingsNs), RuntimeError> {
        let vocab = self.config.vocab_size as usize;
        if out_logits.len() < vocab {
            return Err(RuntimeError::InvalidArgument(format!(
                "out_logits len {} < vocab_size {vocab}",
                out_logits.len()
            )));
        }
        match &mut self.backend {
            ExecutionBackend::Cpu(cpu) => {
                let pos = cpu.slot_seq_len(slot as usize)? as i32;
                let bucket = ContextBucket::for_seq_len(self.config.max_seq_len);
                let input_arr = [token as i32];
                let pos_arr = [pos];
                let slot_arr = [slot as i32];
                let mut out_tok = [0i32];
                let args = StepArgs {
                    batch_size: 1,
                    bucket,
                    slots: &slot_arr,
                    reuse_device_loopback: false,
                    host_input_ids: &input_arr,
                    host_positions: &pos_arr,
                };
                let timings = cpu.step(&self.decode_plan, &args, &mut out_tok)?;
                let src_logits = cpu.arena_logits_slice(&self.decode_plan)?;
                out_logits[..vocab].copy_from_slice(&src_logits[..vocab]);
                Ok((out_tok[0] as u32, timings))
            }
            ExecutionBackend::Qwen4(q) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 backend supports slot 0 only, got {slot}"
                    )));
                }
                let t0 = Instant::now();
                let (next_tok, logits) = q.decode_step_with_logits(token)?;
                out_logits[..vocab].copy_from_slice(&logits[..vocab]);
                let compute_ns = t0.elapsed().as_nanos() as u64;
                Ok((
                    next_tok,
                    StepTimingsNs {
                        host_submit_ns: 0,
                        compute_ns,
                        gpu_compute_ns: None,
                    },
                ))
            }
            ExecutionBackend::Ptx(eng) => {
                let t0 = Instant::now();
                let next_tok = eng.decode_step_into(slot as usize, token, out_logits)?;
                let compute_ns = t0.elapsed().as_nanos() as u64;
                Ok((
                    next_tok,
                    StepTimingsNs {
                        host_submit_ns: 0,
                        compute_ns,
                        gpu_compute_ns: None,
                    },
                ))
            }
            ExecutionBackend::Metal(eng) => {
                let t0 = Instant::now();
                let next_tok = eng.decode_step_into(slot as usize, token, out_logits)?;
                let compute_ns = t0.elapsed().as_nanos() as u64;
                Ok((
                    next_tok,
                    StepTimingsNs {
                        host_submit_ns: 0,
                        compute_ns,
                        gpu_compute_ns: None,
                    },
                ))
            }
            ExecutionBackend::Qwen4Metal(eng) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 metal backend supports slot 0 only, got {slot}"
                    )));
                }
                let t0 = Instant::now();
                let next_tok = eng.decode_step_into(token, out_logits)?;
                let compute_ns = t0.elapsed().as_nanos() as u64;
                Ok((
                    next_tok,
                    StepTimingsNs {
                        host_submit_ns: 0,
                        compute_ns,
                        gpu_compute_ns: None,
                    },
                ))
            }
        }
    }

    pub fn decode_step(&mut self, slot: u32, token: u32) -> Result<StepResult, RuntimeError> {
        let mut logits = vec![0.0f32; self.config.vocab_size as usize];
        let (next_token, timings) = self.decode_step_into(slot, token, &mut logits)?;
        Ok(StepResult {
            next_token,
            logits,
            timings,
        })
    }

    pub fn decode_step_greedy(
        &mut self,
        slot: u32,
        token: u32,
    ) -> Result<(u32, StepTimingsNs), RuntimeError> {
        match &mut self.backend {
            ExecutionBackend::Cpu(cpu) => {
                let pos = cpu.slot_seq_len(slot as usize)? as i32;
                let bucket = ContextBucket::for_seq_len(self.config.max_seq_len);
                let input_arr = [token as i32];
                let pos_arr = [pos];
                let slot_arr = [slot as i32];
                let mut out_tok = [0i32];
                let args = StepArgs {
                    batch_size: 1,
                    bucket,
                    slots: &slot_arr,
                    reuse_device_loopback: false,
                    host_input_ids: &input_arr,
                    host_positions: &pos_arr,
                };
                let timings = cpu.step(&self.decode_plan, &args, &mut out_tok)?;
                Ok((out_tok[0] as u32, timings))
            }
            ExecutionBackend::Qwen4(q) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 backend supports slot 0 only, got {slot}"
                    )));
                }
                let t0 = Instant::now();
                let next_tok = q.decode_step_greedy(token)?;
                let compute_ns = t0.elapsed().as_nanos() as u64;
                Ok((
                    next_tok,
                    StepTimingsNs {
                        host_submit_ns: 0,
                        compute_ns,
                        gpu_compute_ns: None,
                    },
                ))
            }
            ExecutionBackend::Ptx(eng) => {
                let t0 = Instant::now();
                let next_tok = eng.decode_step_greedy(slot as usize, token)?;
                let compute_ns = t0.elapsed().as_nanos() as u64;
                Ok((
                    next_tok,
                    StepTimingsNs {
                        host_submit_ns: 0,
                        compute_ns,
                        gpu_compute_ns: None,
                    },
                ))
            }
            ExecutionBackend::Metal(eng) => {
                let t0 = Instant::now();
                let next_tok = eng.decode_step_greedy(slot as usize, token)?;
                let compute_ns = t0.elapsed().as_nanos() as u64;
                Ok((
                    next_tok,
                    StepTimingsNs {
                        host_submit_ns: 0,
                        compute_ns,
                        gpu_compute_ns: None,
                    },
                ))
            }
            ExecutionBackend::Qwen4Metal(eng) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 metal backend supports slot 0 only, got {slot}"
                    )));
                }
                let t0 = Instant::now();
                let next_tok = eng.decode_step_greedy(token)?;
                let compute_ns = t0.elapsed().as_nanos() as u64;
                Ok((
                    next_tok,
                    StepTimingsNs {
                        host_submit_ns: 0,
                        compute_ns,
                        gpu_compute_ns: None,
                    },
                ))
            }
        }
    }

    pub fn decode_greedy_loop(
        &mut self,
        slot: u32,
        first_token: u32,
        steps: u32,
        use_graph: bool,
    ) -> Result<(Vec<u32>, f64), RuntimeError> {
        let prev_graphs = if let ExecutionBackend::Ptx(eng) = &mut self.backend {
            let prev = eng.opts.use_graphs;
            eng.set_use_graphs(use_graph);
            Some(prev)
        } else {
            None
        };
        let t0 = Instant::now();
        let res = (|| {
            let mut toks = Vec::with_capacity(steps as usize);
            let mut cur = first_token;
            for _ in 0..steps {
                let (next_tok, _) = self.decode_step_greedy(slot, cur)?;
                toks.push(next_tok);
                cur = next_tok;
            }
            Ok((toks, t0.elapsed().as_secs_f64() * 1000.0))
        })();
        if let (ExecutionBackend::Ptx(eng), Some(prev)) = (&mut self.backend, prev_graphs) {
            eng.set_use_graphs(prev);
        }
        res
    }

    pub fn record_trace_span(
        &mut self,
        cat: &str,
        name: &str,
        tid: &str,
        start_us: u64,
        dur_us: u64,
        args: Value,
    ) {
        self.trace.span(cat, name, tid, start_us, dur_us, args);
    }

    pub fn trace(&self) -> &TraceRecorder {
        &self.trace
    }

    pub fn trace_mut(&mut self) -> &mut TraceRecorder {
        &mut self.trace
    }

    pub fn export_trace(&self, path: &Path) -> Result<(), RuntimeError> {
        self.trace.write_perfetto_json(path)
    }
}

fn extract_gguf_chat_template(gguf: &GgufArchive) -> Option<String> {
    let meta = gguf.kv_metadata();
    meta.get("tokenizer.chat_template")
        .or_else(|| meta.get("tokenizer.chat_template.default"))
        .and_then(GgufMetaValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn dir_has_safetensors(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for entry in rd.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s.ends_with(".safetensors") || s.ends_with(".safetensors.index.json") {
            return true;
        }
    }
    false
}

fn find_gguf_in_dir(dir: &Path) -> Option<PathBuf> {
    let mut ggufs = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = fs::read_dir(&d) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let lower = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if lower.ends_with(".gguf") {
                ggufs.push(p);
            }
        }
    }
    ggufs.sort();
    ggufs
        .iter()
        .find(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.contains("-00001-of-"))
        })
        .or_else(|| ggufs.first())
        .cloned()
}

#[allow(clippy::too_many_arguments)]
fn run_qwen4_with_guard<F>(
    q: &mut crate::qwen4::Qwen4Engine,
    tokenizer: &Tokenizer,
    prompt_ids: &[u32],
    max_new_tokens: usize,
    stop_on_eos: bool,
    sampling: &SamplingParams,
    mut automaton: Option<&mut JsonSchemaAutomaton>,
    defer_schema_until_answer: bool,
    mut guard: Option<&mut LoopGuard>,
    cancel: Option<&AtomicBool>,
    mut on_token: F,
) -> Result<(Vec<u32>, crate::qwen4::Qwen4RunStats, StreamGuardReport), RuntimeError>
where
    F: FnMut(u32) -> bool,
{
    if max_new_tokens == 0 || cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        let events = guard
            .as_deref()
            .map(|g| g.events().to_vec())
            .unwrap_or_default();
        return Ok((
            Vec::new(),
            q.build_run_stats(prompt_ids.len(), 0, 0.0, 0.0, 0, 0, 0, None, false),
            StreamGuardReport {
                events,
                repetition_stopped: false,
            },
        ));
    }

    enum GuardMaskChoice {
        None,
        AllAllowed,
        Forced(u32),
        Bitmask,
    }

    let mut prof = q.opts.profile.then(crate::qwen4::Qwen4Profile::default);
    q.reset()?;
    let t0 = Instant::now();
    let mut greedy_pred = q.prefill(prompt_ids)?;

    let eos = q.dims.eos_token_id;
    let vocab = q.dims.vocab_size;
    let mut bitmask = automaton.as_ref().map(|_| TokenBitmask::new(vocab));
    let mut rng = SplitMix64(sampling.seed);
    let track_history = sampling.has_token_penalties() || sampling.has_dry() || guard.is_some();
    let mut history = if track_history {
        let mut v = Vec::with_capacity(prompt_ids.len() + max_new_tokens);
        v.extend_from_slice(prompt_ids);
        v
    } else {
        Vec::new()
    };

    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut repetition_stopped = false;
    let mut acc_rounds = 0usize;
    let mut cur_row = (prompt_ids.len() - 1) % crate::qwen4::QWEN4_T_MAX;
    let mut step_topk: Option<(Vec<f32>, Vec<u32>)> = None;
    let mut step_logits: Option<Vec<f32>> = None;
    let mut ttft_ms = 0.0_f64;
    let mut decode_start: Option<Instant> = None;

    let is_greedy_cfg =
        !sampling.temperature.is_finite() || sampling.temperature <= 0.0 || sampling.top_k == 1;
    let use_topk_graph = !is_greedy_cfg && sampling.top_k <= crate::qwen4::QWEN4_GPU_TOPK;

    for step in 0..max_new_tokens {
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            break;
        }
        let guard_action = guard.as_deref().map(LoopGuard::next_action);
        if guard_action == Some(GuardAction::StopRepetition) {
            repetition_stopped = true;
            break;
        }
        let schema_active = automaton.is_some()
            && (!defer_schema_until_answer
                || !guard.as_deref().is_some_and(LoopGuard::in_thinking));

        let active_bias = match guard_action {
            Some(GuardAction::BiasToken { token, bias }) => Some((token, bias)),
            Some(GuardAction::ForceToken(_) | GuardAction::Continue | GuardAction::StopRepetition)
            | None => None,
        };

        if step > 0 {
            if q.seq_pos + 1 >= q.opts.max_seq_len {
                break;
            }
            let prev = *generated.last().expect("step > 0 implies generated");
            cur_row = 0;
            step_topk = None;
            step_logits = None;
            if use_topk_graph
                && !schema_active
                && !matches!(guard_action, Some(GuardAction::ForceToken(_)))
            {
                let (scores, ids) = q.decode_step_topk_profiled(prev, prof.as_mut())?;
                greedy_pred = ids.first().copied().unwrap_or(0);
                step_topk = Some((scores, ids));
            } else {
                greedy_pred = q.decode_step_greedy_profiled(prev, prof.as_mut())?;
            }
            acc_rounds += 1;
        }

        let (tok, is_forced_schema) = if let Some(GuardAction::ForceToken(ftok)) = guard_action {
            if schema_active && let Some(aut) = automaton.as_deref_mut() {
                if !aut
                    .try_accept_token(ftok)
                    .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                {
                    break;
                }
            }
            (ftok, false)
        } else {
            let mask_choice = if schema_active && let Some(aut) = automaton.as_deref_mut() {
                let bm = bitmask.as_mut().expect("bitmask allocated");
                match aut
                    .compute_mask_into(bm)
                    .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                {
                    MaskResult::Terminated => break,
                    MaskResult::ForcedTokens(ff) => match ff.first().copied() {
                        Some(ftok) => GuardMaskChoice::Forced(ftok),
                        None => break,
                    },
                    MaskResult::AllAllowed => GuardMaskChoice::AllAllowed,
                    MaskResult::Bitmask(_) => GuardMaskChoice::Bitmask,
                }
            } else {
                GuardMaskChoice::None
            };

            match mask_choice {
                GuardMaskChoice::Forced(ftok) => {
                    let aut = automaton.as_deref_mut().expect("automaton active");
                    if !aut
                        .try_accept_token(ftok)
                        .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                    {
                        break;
                    }
                    (ftok, true)
                }
                GuardMaskChoice::Bitmask => {
                    let bm = bitmask.as_ref().expect("bitmask initialized");
                    if step_logits.is_none() {
                        step_logits = Some(q.compute_logits_row(cur_row)?);
                    }
                    let Some(chosen) = sample_logits_with_bias(
                        step_logits.as_ref().expect("step_logits populated"),
                        Some(bm),
                        None,
                        &history,
                        sampling,
                        active_bias,
                        &mut rng,
                    ) else {
                        break;
                    };
                    let aut = automaton.as_deref_mut().expect("automaton active");
                    if !aut
                        .try_accept_token(chosen)
                        .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                    {
                        break;
                    }
                    (chosen, false)
                }
                GuardMaskChoice::None | GuardMaskChoice::AllAllowed => {
                    let chosen = if is_greedy_cfg
                        && sampling.greedy_argmax_unaffected(greedy_pred, &history, active_bias)
                    {
                        greedy_pred
                    } else {
                        let mut topk_pick = None;
                        if sampling.top_k <= crate::qwen4::QWEN4_GPU_TOPK {
                            if step_topk.is_none() {
                                step_topk = Some(q.compute_topk_row(cur_row)?);
                            }
                            if let Some((ref scores, ref ids)) = step_topk
                                && let TopKAdjustedOutcome::Picked(t) =
                                    sample_topk_candidates_with_adjustments(
                                        scores,
                                        ids,
                                        vocab,
                                        &history,
                                        sampling,
                                        active_bias,
                                        &mut rng,
                                    )
                            {
                                topk_pick = Some(t);
                            }
                        }
                        if let Some(t) = topk_pick {
                            t
                        } else {
                            if step_logits.is_none() {
                                step_logits = Some(q.compute_logits_row(cur_row)?);
                            }
                            let Some(c) = sample_logits_with_bias(
                                step_logits.as_ref().expect("step_logits populated"),
                                None,
                                None,
                                &history,
                                sampling,
                                active_bias,
                                &mut rng,
                            ) else {
                                break;
                            };
                            c
                        }
                    };
                    if matches!(mask_choice, GuardMaskChoice::AllAllowed)
                        && let Some(aut) = automaton.as_deref_mut()
                        && !aut
                            .try_accept_token(chosen)
                            .map_err(|e| RuntimeError::InvalidArgument(e.to_string()))?
                    {
                        break;
                    }
                    (chosen, false)
                }
            }
        };

        if step == 0 {
            ttft_ms = t0.elapsed().as_secs_f64() * 1000.0;
            decode_start = Some(Instant::now());
        }

        let is_eos = stop_on_eos && (tok == eos || tokenizer.eos_id() == Some(tok));
        generated.push(tok);
        if track_history {
            history.push(tok);
        }
        if !on_token(tok) || is_eos {
            break;
        }
        if let Some(g) = guard.as_deref_mut() {
            let piece_owned = tokenizer
                .token_bytes(tok)
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_default();
            if g.observe_token(tok, &piece_owned, is_forced_schema) == GuardAction::StopRepetition {
                repetition_stopped = true;
                break;
            }
        }
        if schema_active
            && let Some(aut) = automaton.as_deref()
            && aut.is_accepting()
            && matches!(
                aut.accepted_bytes()
                    .iter()
                    .rev()
                    .find(|b| !b.is_ascii_whitespace()),
                Some(b'}' | b']')
            )
        {
            break;
        }
    }

    let decode_ms = decode_start.map_or(0.0, |d| d.elapsed().as_secs_f64() * 1000.0);
    let stats = q.build_run_stats(
        prompt_ids.len(),
        generated.len(),
        ttft_ms,
        decode_ms,
        acc_rounds,
        generated.len().saturating_sub(1),
        0,
        prof,
        true,
    );
    let events = guard
        .as_deref()
        .map(|g| g.events().to_vec())
        .unwrap_or_default();
    Ok((
        generated,
        stats,
        StreamGuardReport {
            events,
            repetition_stopped,
        },
    ))
}

struct SyntheticTensor {
    gguf_name: String,
    hf_name: String,
    gguf_shape: Vec<u64>,
    hf_shape: Vec<u64>,
    data: Vec<f32>,
}

fn synth_fill(len: usize, seed: u64, scale: f32, bias: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 32) as u32) as f32 / (u32::MAX as f32);
        out.push(bias + (u * 2.0 - 1.0) * scale);
    }
    out
}

fn push_2d_tensor(
    out: &mut Vec<SyntheticTensor>,
    gguf_name: String,
    hf_name: String,
    rows: u64,
    cols: u64,
    seed: u64,
) {
    let scale = 0.25 / (cols as f32).sqrt().max(1.0);
    let data = synth_fill((rows * cols) as usize, seed, scale, 0.0);
    out.push(SyntheticTensor {
        gguf_name,
        hf_name,
        gguf_shape: vec![cols, rows],
        hf_shape: vec![rows, cols],
        data,
    });
}

fn push_1d_tensor(
    out: &mut Vec<SyntheticTensor>,
    gguf_name: String,
    hf_name: String,
    len: u64,
    seed: u64,
    scale: f32,
    bias: f32,
) {
    let data = synth_fill(len as usize, seed, scale, bias);
    out.push(SyntheticTensor {
        gguf_name,
        hf_name,
        gguf_shape: vec![len],
        hf_shape: vec![len],
        data,
    });
}

fn generate_synthetic_tensors(
    cfg: &ModelConfig,
    seed: u64,
    for_gguf: bool,
) -> Vec<SyntheticTensor> {
    let h = cfg.hidden_size as u64;
    let v = cfg.vocab_size as u64;
    let norm_bias = if !for_gguf && cfg.rms_norm_add_one {
        0.0
    } else {
        1.0
    };
    let mut list = Vec::new();
    let mut s = seed ^ 0x517C_C1B7_2722_0A95;
    let next_seed = |st: &mut u64| -> u64 {
        *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        *st
    };

    push_2d_tensor(
        &mut list,
        "token_embd.weight".into(),
        "model.embed_tokens.weight".into(),
        v,
        h,
        next_seed(&mut s),
    );

    for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
        push_1d_tensor(
            &mut list,
            format!("blk.{l}.attn_norm.weight"),
            format!("model.layers.{l}.input_layernorm.weight"),
            h,
            next_seed(&mut s),
            0.05,
            norm_bias,
        );

        match kind {
            LayerKind::FullAttention | LayerKind::SlidingWindowAttention { .. } => {
                let spec = cfg.layer_attn_spec(l);
                let q_dim = (spec.num_heads * spec.head_dim) as u64;
                let kv_dim = (spec.num_kv_heads * spec.head_dim) as u64;
                let hd = spec.head_dim as u64;
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.attn_q.weight"),
                    format!("model.layers.{l}.self_attn.q_proj.weight"),
                    q_dim,
                    h,
                    next_seed(&mut s),
                );
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.attn_k.weight"),
                    format!("model.layers.{l}.self_attn.k_proj.weight"),
                    kv_dim,
                    h,
                    next_seed(&mut s),
                );
                if !spec.k_eq_v {
                    push_2d_tensor(
                        &mut list,
                        format!("blk.{l}.attn_v.weight"),
                        format!("model.layers.{l}.self_attn.v_proj.weight"),
                        kv_dim,
                        h,
                        next_seed(&mut s),
                    );
                }
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.attn_output.weight"),
                    format!("model.layers.{l}.self_attn.o_proj.weight"),
                    h,
                    q_dim,
                    next_seed(&mut s),
                );
                if cfg.has_qkv_bias {
                    push_1d_tensor(
                        &mut list,
                        format!("blk.{l}.attn_q.bias"),
                        format!("model.layers.{l}.self_attn.q_proj.bias"),
                        q_dim,
                        next_seed(&mut s),
                        0.02,
                        0.0,
                    );
                    push_1d_tensor(
                        &mut list,
                        format!("blk.{l}.attn_k.bias"),
                        format!("model.layers.{l}.self_attn.k_proj.bias"),
                        kv_dim,
                        next_seed(&mut s),
                        0.02,
                        0.0,
                    );
                    if !spec.k_eq_v {
                        push_1d_tensor(
                            &mut list,
                            format!("blk.{l}.attn_v.bias"),
                            format!("model.layers.{l}.self_attn.v_proj.bias"),
                            kv_dim,
                            next_seed(&mut s),
                            0.02,
                            0.0,
                        );
                    }
                }
                if cfg.has_qk_norm {
                    push_1d_tensor(
                        &mut list,
                        format!("blk.{l}.attn_q_norm.weight"),
                        format!("model.layers.{l}.self_attn.q_norm.weight"),
                        hd,
                        next_seed(&mut s),
                        0.05,
                        norm_bias,
                    );
                    push_1d_tensor(
                        &mut list,
                        format!("blk.{l}.attn_k_norm.weight"),
                        format!("model.layers.{l}.self_attn.k_norm.weight"),
                        hd,
                        next_seed(&mut s),
                        0.05,
                        norm_bias,
                    );
                }
            }
            LayerKind::GatedDeltaNet {
                qk_heads,
                value_heads,
                state_dim,
                conv_width,
            } => {
                let qk_dim = (qk_heads * state_dim) as u64;
                let v_dim = (value_heads * state_dim) as u64;
                let conv_ch = 2 * qk_dim + v_dim;
                let kernel_dim = (conv_width + 1) as u64;
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.attn_qkv.weight"),
                    format!("model.layers.{l}.linear_attn.in_proj_qkv.weight"),
                    conv_ch,
                    h,
                    next_seed(&mut s),
                );
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.attn_gate.weight"),
                    format!("model.layers.{l}.linear_attn.in_proj_z.weight"),
                    v_dim,
                    h,
                    next_seed(&mut s),
                );
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.ssm_ba.weight"),
                    format!("model.layers.{l}.linear_attn.in_proj_ba.weight"),
                    2 * value_heads as u64,
                    h,
                    next_seed(&mut s),
                );
                let conv_data = synth_fill(
                    (conv_ch * kernel_dim) as usize,
                    next_seed(&mut s),
                    0.2,
                    0.0,
                );
                list.push(SyntheticTensor {
                    gguf_name: format!("blk.{l}.ssm_conv1d.weight"),
                    hf_name: format!("model.layers.{l}.linear_attn.conv1d.weight"),
                    gguf_shape: vec![kernel_dim, conv_ch],
                    hf_shape: vec![conv_ch, 1, kernel_dim],
                    data: conv_data,
                });
                push_1d_tensor(
                    &mut list,
                    format!("blk.{l}.ssm_a"),
                    format!("model.layers.{l}.linear_attn.a_log"),
                    value_heads as u64,
                    next_seed(&mut s),
                    0.3,
                    -0.8,
                );
                push_1d_tensor(
                    &mut list,
                    format!("blk.{l}.ssm_dt.bias"),
                    format!("model.layers.{l}.linear_attn.dt_bias"),
                    value_heads as u64,
                    next_seed(&mut s),
                    0.15,
                    0.05,
                );
                push_1d_tensor(
                    &mut list,
                    format!("blk.{l}.ssm_norm.weight"),
                    format!("model.layers.{l}.linear_attn.norm.weight"),
                    state_dim as u64,
                    next_seed(&mut s),
                    0.05,
                    1.0,
                );
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.ssm_out.weight"),
                    format!("model.layers.{l}.linear_attn.out_proj.weight"),
                    h,
                    v_dim,
                    next_seed(&mut s),
                );
            }
        }

        if cfg.has_post_attn_norm {
            push_1d_tensor(
                &mut list,
                format!("blk.{l}.post_attention_norm.weight"),
                format!("model.layers.{l}.post_attention_layernorm.weight"),
                h,
                next_seed(&mut s),
                0.05,
                norm_bias,
            );
            push_1d_tensor(
                &mut list,
                format!("blk.{l}.ffn_norm.weight"),
                format!("model.layers.{l}.pre_feedforward_layernorm.weight"),
                h,
                next_seed(&mut s),
                0.05,
                norm_bias,
            );
            push_1d_tensor(
                &mut list,
                format!("blk.{l}.post_ffw_norm.weight"),
                format!("model.layers.{l}.post_feedforward_layernorm.weight"),
                h,
                next_seed(&mut s),
                0.05,
                norm_bias,
            );
        } else {
            push_1d_tensor(
                &mut list,
                format!("blk.{l}.ffn_norm.weight"),
                format!("model.layers.{l}.post_attention_layernorm.weight"),
                h,
                next_seed(&mut s),
                0.05,
                norm_bias,
            );
        }

        if let Some(moe) = &cfg.moe {
            let ne = moe.num_experts as u64;
            let inter = moe.moe_intermediate_size as u64;
            push_2d_tensor(
                &mut list,
                format!("blk.{l}.ffn_gate_inp.weight"),
                format!("model.layers.{l}.mlp.gate.weight"),
                ne,
                h,
                next_seed(&mut s),
            );
            for e in 0..moe.num_experts {
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.ffn_gate.{e}.weight"),
                    format!("model.layers.{l}.mlp.experts.{e}.gate_proj.weight"),
                    inter,
                    h,
                    next_seed(&mut s),
                );
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.ffn_up.{e}.weight"),
                    format!("model.layers.{l}.mlp.experts.{e}.up_proj.weight"),
                    inter,
                    h,
                    next_seed(&mut s),
                );
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.ffn_down.{e}.weight"),
                    format!("model.layers.{l}.mlp.experts.{e}.down_proj.weight"),
                    h,
                    inter,
                    next_seed(&mut s),
                );
            }
            if let Some(sh_inter) = moe.shared_expert_intermediate_size {
                let sh = sh_inter as u64;
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.ffn_gate_shexp.weight"),
                    format!("model.layers.{l}.mlp.shared_expert.gate_proj.weight"),
                    sh,
                    h,
                    next_seed(&mut s),
                );
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.ffn_up_shexp.weight"),
                    format!("model.layers.{l}.mlp.shared_expert.up_proj.weight"),
                    sh,
                    h,
                    next_seed(&mut s),
                );
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.ffn_down_shexp.weight"),
                    format!("model.layers.{l}.mlp.shared_expert.down_proj.weight"),
                    h,
                    sh,
                    next_seed(&mut s),
                );
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                    format!("model.layers.{l}.mlp.shared_expert_gate.weight"),
                    1,
                    h,
                    next_seed(&mut s),
                );
            }
        } else {
            let inter = cfg.intermediate_size as u64;
            push_2d_tensor(
                &mut list,
                format!("blk.{l}.ffn_gate.weight"),
                format!("model.layers.{l}.mlp.gate_proj.weight"),
                inter,
                h,
                next_seed(&mut s),
            );
            push_2d_tensor(
                &mut list,
                format!("blk.{l}.ffn_up.weight"),
                format!("model.layers.{l}.mlp.up_proj.weight"),
                inter,
                h,
                next_seed(&mut s),
            );
            push_2d_tensor(
                &mut list,
                format!("blk.{l}.ffn_down.weight"),
                format!("model.layers.{l}.mlp.down_proj.weight"),
                h,
                inter,
                next_seed(&mut s),
            );
        }
    }

    push_1d_tensor(
        &mut list,
        "output_norm.weight".into(),
        "model.norm.weight".into(),
        h,
        next_seed(&mut s),
        0.05,
        norm_bias,
    );
    if !cfg.tie_word_embeddings {
        push_2d_tensor(
            &mut list,
            "output.weight".into(),
            "lm_head.weight".into(),
            v,
            h,
            next_seed(&mut s),
        );
    }
    list
}

fn synthetic_gguf_kv(cfg: &ModelConfig) -> Vec<(String, GgufMetaValue)> {
    let arch = cfg.model_type.as_str();
    let mut kv = vec![
        ("general.architecture".into(), GgufMetaValue::String(arch.into())),
        (format!("{arch}.embedding_length"), GgufMetaValue::U32(cfg.hidden_size)),
        (format!("{arch}.block_count"), GgufMetaValue::U32(cfg.num_layers)),
        (format!("{arch}.attention.head_count"), GgufMetaValue::U32(cfg.num_heads)),
        (format!("{arch}.feed_forward_length"), GgufMetaValue::U32(cfg.intermediate_size)),
        (format!("{arch}.vocab_size"), GgufMetaValue::U32(cfg.vocab_size)),
        (
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            GgufMetaValue::F32(cfg.rms_norm_eps),
        ),
        (format!("{arch}.rope.freq_base"), GgufMetaValue::F32(cfg.rope_theta)),
        (format!("{arch}.rope.neox"), GgufMetaValue::Bool(cfg.rope_neox)),
        (format!("{arch}.context_length"), GgufMetaValue::U32(cfg.max_seq_len)),
        (
            format!("{arch}.tie_word_embeddings"),
            GgufMetaValue::Bool(cfg.tie_word_embeddings),
        ),
    ];
    if let Some(gkv) = cfg.num_global_kv_heads {
        kv.push((format!("{arch}.attention.head_count_kv"), GgufMetaValue::U32(gkv)));
        kv.push((
            format!("{arch}.attention.head_count_kv_swa"),
            GgufMetaValue::U32(cfg.num_kv_heads),
        ));
    } else {
        kv.push((
            format!("{arch}.attention.head_count_kv"),
            GgufMetaValue::U32(cfg.num_kv_heads),
        ));
    }
    if let Some(ghd) = cfg.global_head_dim {
        kv.push((format!("{arch}.attention.key_length"), GgufMetaValue::U32(ghd)));
        kv.push((
            format!("{arch}.attention.key_length_swa"),
            GgufMetaValue::U32(cfg.head_dim),
        ));
    } else {
        kv.push((format!("{arch}.attention.key_length"), GgufMetaValue::U32(cfg.head_dim)));
    }
    if cfg.has_qkv_bias {
        kv.push((format!("{arch}.attention.bias"), GgufMetaValue::Bool(true)));
    }
    if cfg.has_qk_norm {
        kv.push((format!("{arch}.attention.qk_norm"), GgufMetaValue::Bool(true)));
    }
    if cfg.global_k_eq_v {
        kv.push((format!("{arch}.attention.k_eq_v"), GgufMetaValue::Bool(true)));
    }
    if let Some(scalar) = cfg.query_pre_attn_scalar {
        kv.push((
            format!("{arch}.attention.scale"),
            GgufMetaValue::F32(1.0 / scalar.sqrt()),
        ));
    }
    if let Some(cap) = cfg.attn_logit_softcapping {
        kv.push((format!("{arch}.attn_logit_softcapping"), GgufMetaValue::F32(cap)));
    }
    if let Some(cap) = cfg.final_logit_softcapping {
        kv.push((format!("{arch}.final_logit_softcapping"), GgufMetaValue::F32(cap)));
    }
    if let Some(lt) = cfg.rope_local_theta {
        kv.push((format!("{arch}.rope.freq_base_swa"), GgufMetaValue::F32(lt)));
    }
    if let Some(prf) = cfg.global_partial_rotary_factor {
        let eff_hd = cfg.global_head_dim.unwrap_or(cfg.head_dim);
        let rdim = ((eff_hd as f32 * prf).round() as u32).max(2);
        kv.push((format!("{arch}.rope.dimension_count"), GgufMetaValue::U32(rdim)));
    }
    if let Some(win) = cfg.layer_kinds.iter().find_map(|k| match *k {
        LayerKind::SlidingWindowAttention { window } => Some(window),
        _ => None,
    }) {
        kv.push((format!("{arch}.attention.sliding_window"), GgufMetaValue::U32(win)));
        if cfg.layer_kinds.len() > 1
            && matches!(cfg.layer_kinds.last(), Some(LayerKind::FullAttention))
            && cfg.layer_kinds[..cfg.layer_kinds.len() - 1]
                .iter()
                .all(|k| matches!(k, LayerKind::SlidingWindowAttention { .. }))
        {
            kv.push((
                format!("{arch}.attention.sliding_window_pattern"),
                GgufMetaValue::U32(cfg.num_layers),
            ));
        }
    }
    match cfg.rope_scaling {
        athanor_ir::model::RopeScaling::Linear { factor } => {
            kv.push((format!("{arch}.rope.scaling.type"), GgufMetaValue::String("linear".into())));
            kv.push((format!("{arch}.rope.scaling.factor"), GgufMetaValue::F32(factor)));
        }
        athanor_ir::model::RopeScaling::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        } => {
            kv.push((format!("{arch}.rope.scaling.type"), GgufMetaValue::String("llama3".into())));
            kv.push((format!("{arch}.rope.scaling.factor"), GgufMetaValue::F32(factor)));
            kv.push((
                format!("{arch}.rope.scaling.low_freq_factor"),
                GgufMetaValue::F32(low_freq_factor),
            ));
            kv.push((
                format!("{arch}.rope.scaling.high_freq_factor"),
                GgufMetaValue::F32(high_freq_factor),
            ));
            kv.push((
                format!("{arch}.rope.scaling.original_context_length"),
                GgufMetaValue::U32(original_max_position_embeddings),
            ));
        }
        athanor_ir::model::RopeScaling::Yarn {
            factor,
            beta_fast,
            beta_slow,
            original_max_position_embeddings,
            mscale,
            ..
        } => {
            kv.push((format!("{arch}.rope.scaling.type"), GgufMetaValue::String("yarn".into())));
            kv.push((format!("{arch}.rope.scaling.factor"), GgufMetaValue::F32(factor)));
            kv.push((format!("{arch}.rope.scaling.yarn_beta_fast"), GgufMetaValue::F32(beta_fast)));
            kv.push((format!("{arch}.rope.scaling.yarn_beta_slow"), GgufMetaValue::F32(beta_slow)));
            kv.push((
                format!("{arch}.rope.scaling.yarn_log_multiplier"),
                GgufMetaValue::F32(mscale),
            ));
            kv.push((
                format!("{arch}.rope.scaling.original_context_length"),
                GgufMetaValue::U32(original_max_position_embeddings),
            ));
        }
        athanor_ir::model::RopeScaling::Proportional { .. } => {
            kv.push((
                format!("{arch}.rope.scaling.type"),
                GgufMetaValue::String("proportional".into()),
            ));
        }
        athanor_ir::model::RopeScaling::None => {}
    }
    if let Some(bos) = cfg.bos_token_id {
        kv.push(("tokenizer.ggml.bos_token_id".into(), GgufMetaValue::U32(bos)));
    }
    if let Some(&eos) = cfg.eos_token_ids.first() {
        kv.push(("tokenizer.ggml.eos_token_id".into(), GgufMetaValue::U32(eos)));
    }
    if let Some(moe) = &cfg.moe {
        kv.push((format!("{arch}.expert_count"), GgufMetaValue::U32(moe.num_experts)));
        kv.push((
            format!("{arch}.expert_used_count"),
            GgufMetaValue::U32(moe.num_experts_per_tok),
        ));
        kv.push((
            format!("{arch}.expert_feed_forward_length"),
            GgufMetaValue::U32(moe.moe_intermediate_size),
        ));
        if let Some(sh) = moe.shared_expert_intermediate_size {
            kv.push((
                format!("{arch}.expert_shared_feed_forward_length"),
                GgufMetaValue::U32(sh),
            ));
        }
    }
    if let Some(gdn) = &cfg.gdn_defaults {
        kv.push((format!("{arch}.full_attention_interval"), GgufMetaValue::U32(2)));
        kv.push((format!("{arch}.ssm.state_size"), GgufMetaValue::U32(gdn.state_dim)));
        kv.push((format!("{arch}.ssm.group_count"), GgufMetaValue::U32(gdn.qk_heads)));
        kv.push((
            format!("{arch}.ssm.time_step_rank"),
            GgufMetaValue::U32(gdn.value_heads),
        ));
        kv.push((
            format!("{arch}.ssm.conv_kernel"),
            GgufMetaValue::U32(gdn.conv_width + 1),
        ));
    }
    kv
}

pub fn build_synthetic_gguf_bytes(cfg: &ModelConfig, seed: u64) -> Result<Vec<u8>, RuntimeError> {
    let kv = synthetic_gguf_kv(cfg);
    let tensors = generate_synthetic_tensors(cfg, seed, true);
    let alignment = DEFAULT_GGUF_ALIGNMENT;
    let mut buf = Vec::with_capacity(65_536);

    buf.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kv.len() as u64).to_le_bytes());

    for (key, val) in &kv {
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key.as_bytes());
        match val {
            GgufMetaValue::U32(v) => {
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufMetaValue::F32(v) => {
                buf.extend_from_slice(&6u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufMetaValue::Bool(b) => {
                buf.extend_from_slice(&7u32.to_le_bytes());
                buf.push(u8::from(*b));
            }
            GgufMetaValue::String(s) => {
                buf.extend_from_slice(&8u32.to_le_bytes());
                buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            }
            GgufMetaValue::I32(v) => {
                buf.extend_from_slice(&5u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufMetaValue::U64(v) => {
                buf.extend_from_slice(&10u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufMetaValue::I64(v) => {
                buf.extend_from_slice(&11u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufMetaValue::F64(v) => {
                buf.extend_from_slice(&12u32.to_le_bytes());
                buf.extend_from_slice(&v.to_le_bytes());
            }
            GgufMetaValue::ArrayLen(_) => {}
        }
    }

    let mut rel_offset = 0u64;
    let mut raw_payloads = Vec::with_capacity(tensors.len());
    for t in &tensors {
        let mut raw = Vec::with_capacity(t.data.len() * 4);
        for &val in &t.data {
            raw.extend_from_slice(&val.to_le_bytes());
        }
        buf.extend_from_slice(&(t.gguf_name.len() as u64).to_le_bytes());
        buf.extend_from_slice(t.gguf_name.as_bytes());
        buf.extend_from_slice(&(t.gguf_shape.len() as u32).to_le_bytes());
        for &d in &t.gguf_shape {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&(GgmlType::F32 as u32).to_le_bytes());
        buf.extend_from_slice(&rel_offset.to_le_bytes());
        let mask = (alignment - 1) as u64;
        let padded = (raw.len() as u64 + mask) & !mask;
        rel_offset += padded;
        raw_payloads.push(raw);
    }

    while !buf.len().is_multiple_of(alignment) {
        buf.push(0);
    }
    for raw in raw_payloads {
        buf.extend_from_slice(&raw);
        while !buf.len().is_multiple_of(alignment) {
            buf.push(0);
        }
    }
    Ok(buf)
}

pub fn write_synthetic_gguf(
    path: &Path,
    cfg: &ModelConfig,
    seed: u64,
) -> Result<(), RuntimeError> {
    let kv_owned = synthetic_gguf_kv(cfg);
    let kv_refs: Vec<(&str, GgufMetaValue)> = kv_owned
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    let tensors = generate_synthetic_tensors(cfg, seed, true);
    let raw_bytes: Vec<Vec<u8>> = tensors
        .iter()
        .map(|t| {
            let mut b = Vec::with_capacity(t.data.len() * 4);
            for &v in &t.data {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        })
        .collect();
    let entries: Vec<(&str, GgmlType, &[u64], &[u8])> = tensors
        .iter()
        .zip(&raw_bytes)
        .map(|(t, b)| (t.gguf_name.as_str(), GgmlType::F32, t.gguf_shape.as_slice(), b.as_slice()))
        .collect();
    write_gguf_file_with_arrays(path, &kv_refs, &[], &entries)?;
    Ok(())
}

pub fn write_synthetic_safetensors_dir(
    dir: &Path,
    cfg: &ModelConfig,
    seed: u64,
) -> Result<(), RuntimeError> {
    fs::create_dir_all(dir)?;
    let layer_types: Vec<&str> = cfg
        .layer_kinds
        .iter()
        .map(|k| match k {
            LayerKind::FullAttention => "full_attention",
            LayerKind::SlidingWindowAttention { .. } => "sliding_attention",
            LayerKind::GatedDeltaNet { .. } => "linear_attention",
        })
        .collect();
    let mut cfg_obj = serde_json::Map::new();
    cfg_obj.insert("model_type".into(), json!(cfg.model_type));
    cfg_obj.insert("hidden_size".into(), json!(cfg.hidden_size));
    cfg_obj.insert("intermediate_size".into(), json!(cfg.intermediate_size));
    cfg_obj.insert("num_hidden_layers".into(), json!(cfg.num_layers));
    cfg_obj.insert("num_attention_heads".into(), json!(cfg.num_heads));
    cfg_obj.insert("num_key_value_heads".into(), json!(cfg.num_kv_heads));
    cfg_obj.insert("head_dim".into(), json!(cfg.head_dim));
    cfg_obj.insert("vocab_size".into(), json!(cfg.vocab_size));
    cfg_obj.insert("rms_norm_eps".into(), json!(cfg.rms_norm_eps));
    cfg_obj.insert("rope_theta".into(), json!(cfg.rope_theta));
    cfg_obj.insert("max_position_embeddings".into(), json!(cfg.max_seq_len));
    cfg_obj.insert("tie_word_embeddings".into(), json!(cfg.tie_word_embeddings));
    cfg_obj.insert("layer_types".into(), json!(layer_types));
    match cfg.activation {
        athanor_ir::model::ActivationKind::SiLu => {}
        athanor_ir::model::ActivationKind::GeLuTanh => {
            cfg_obj.insert("hidden_activation".into(), json!("gelu_pytorch_tanh"));
        }
        athanor_ir::model::ActivationKind::GeLu => {
            cfg_obj.insert("hidden_activation".into(), json!("gelu"));
        }
    }
    if cfg.has_qkv_bias {
        cfg_obj.insert("attention_bias".into(), json!(true));
    }
    if cfg.has_qk_norm {
        cfg_obj.insert("qk_norm".into(), json!(true));
    }
    if let Some(s) = cfg.query_pre_attn_scalar {
        cfg_obj.insert("query_pre_attn_scalar".into(), json!(s));
    }
    if let Some(c) = cfg.attn_logit_softcapping {
        cfg_obj.insert("attn_logit_softcapping".into(), json!(c));
    }
    if let Some(c) = cfg.final_logit_softcapping {
        cfg_obj.insert("final_logit_softcapping".into(), json!(c));
    }
    if let Some(lt) = cfg.rope_local_theta {
        cfg_obj.insert("rope_local_base_freq".into(), json!(lt));
    }
    if let Some(ghd) = cfg.global_head_dim {
        cfg_obj.insert("global_head_dim".into(), json!(ghd));
    }
    if let Some(gkv) = cfg.num_global_kv_heads {
        cfg_obj.insert("num_global_key_value_heads".into(), json!(gkv));
    }
    if cfg.global_k_eq_v {
        cfg_obj.insert("attention_k_eq_v".into(), json!(true));
    }
    if let Some(prf) = cfg.global_partial_rotary_factor {
        cfg_obj.insert("partial_rotary_factor".into(), json!(prf));
    }
    if let Some(win) = cfg.layer_kinds.iter().find_map(|k| match *k {
        LayerKind::SlidingWindowAttention { window } => Some(window),
        _ => None,
    }) {
        cfg_obj.insert("sliding_window".into(), json!(win));
    }
    match cfg.rope_scaling {
        athanor_ir::model::RopeScaling::Proportional {
            partial_rotary_factor,
        } => {
            cfg_obj.insert(
                "rope_scaling".into(),
                json!({ "rope_type": "proportional", "partial_rotary_factor": partial_rotary_factor }),
            );
        }
        athanor_ir::model::RopeScaling::Linear { factor } => {
            cfg_obj.insert("rope_scaling".into(), json!({ "rope_type": "linear", "factor": factor }));
        }
        athanor_ir::model::RopeScaling::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        } => {
            cfg_obj.insert(
                "rope_scaling".into(),
                json!({
                    "rope_type": "llama3",
                    "factor": factor,
                    "low_freq_factor": low_freq_factor,
                    "high_freq_factor": high_freq_factor,
                    "original_max_position_embeddings": original_max_position_embeddings
                }),
            );
        }
        athanor_ir::model::RopeScaling::Yarn {
            factor,
            beta_fast,
            beta_slow,
            original_max_position_embeddings,
            mscale,
            mscale_all_dim,
        } => {
            cfg_obj.insert(
                "rope_scaling".into(),
                json!({
                    "rope_type": "yarn",
                    "factor": factor,
                    "beta_fast": beta_fast,
                    "beta_slow": beta_slow,
                    "original_max_position_embeddings": original_max_position_embeddings,
                    "mscale": mscale,
                    "mscale_all_dim": mscale_all_dim
                }),
            );
        }
        athanor_ir::model::RopeScaling::None => {}
    }
    if let Some(bos) = cfg.bos_token_id {
        cfg_obj.insert("bos_token_id".into(), json!(bos));
    }
    if let Some(&eos) = cfg.eos_token_ids.first() {
        cfg_obj.insert("eos_token_id".into(), json!(eos));
    }
    if let Some(moe) = &cfg.moe {
        cfg_obj.insert("num_experts".into(), json!(moe.num_experts));
        cfg_obj.insert("num_experts_per_tok".into(), json!(moe.num_experts_per_tok));
        cfg_obj.insert("moe_intermediate_size".into(), json!(moe.moe_intermediate_size));
        if let Some(sh) = moe.shared_expert_intermediate_size {
            cfg_obj.insert("shared_expert_intermediate_size".into(), json!(sh));
        }
        cfg_obj.insert("norm_topk_prob".into(), json!(moe.norm_topk_prob));
    }
    if let Some(gdn) = &cfg.gdn_defaults {
        cfg_obj.insert("linear_num_key_heads".into(), json!(gdn.qk_heads));
        cfg_obj.insert("linear_num_value_heads".into(), json!(gdn.value_heads));
        cfg_obj.insert("linear_key_head_dim".into(), json!(gdn.state_dim));
        cfg_obj.insert("linear_conv_kernel_dim".into(), json!(gdn.conv_width + 1));
    }
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&Value::Object(cfg_obj))?,
    )?;

    let tensors = generate_synthetic_tensors(cfg, seed, false);
    let raw_bytes: Vec<Vec<u8>> = tensors
        .iter()
        .map(|t| {
            let mut b = Vec::with_capacity(t.data.len() * 4);
            for &v in &t.data {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        })
        .collect();
    let entries: Vec<(&str, DType, &[u64], &[u8])> = tensors
        .iter()
        .zip(&raw_bytes)
        .map(|(t, b)| (t.hf_name.as_str(), DType::F32, t.hf_shape.as_slice(), b.as_slice()))
        .collect();
    write_safetensors_file(&dir.join("model.safetensors"), &entries, None)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use athanor_ir::vram::{HardwareProbe, SyntheticHardwareProbe};
    use std::sync::atomic::AtomicBool;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_tmp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "athanor_engine_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn non_qwen4_model_reports_false_and_skips_qwen4_stream() {
        let hw = SyntheticHardwareProbe::with_single_card(0, 8, (0, 0))
            .probe()
            .unwrap();
        let mut model = LoadedModel::synthetic_tiny(ArchitectureKind::DenseTransformer, &hw)
            .unwrap();
        assert!(!model.is_qwen4());
        let cancel = AtomicBool::new(false);
        let res = model
            .try_generate_qwen4_stream(
                &[1, 2, 3],
                4,
                true,
                &crate::qwen4::Qwen4SamplingParams::default(),
                None,
                Some(&cancel),
                |_| true,
            )
            .unwrap();
        assert!(res.is_none());
    }

    #[test]
    fn open_path_routes_qwen4_moe_strictly_by_backend_and_gpu_presence() {
        let dir = unique_tmp_dir("qwen4_route");
        let cfg_json = r#"{
            "model_type": "qwen4_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 1,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 512,
            "rms_norm_eps": 1e-6,
            "layer_types": ["linear_attention"],
            "hc_count": 4,
            "hc_lowrank": 32,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "partial_rotary_factor": 0.25,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 512
        }"#;
        fs::write(dir.join("config.json"), cfg_json).unwrap();

        let hw_cpu = SyntheticHardwareProbe::with_single_card(0, 8, (0, 0))
            .probe()
            .unwrap();
        let err_cpu = match LoadedModel::open_path_with_backend(&dir, &hw_cpu, BackendPreference::Cpu)
        {
            Err(e) => e,
            Ok(_) => panic!("expected missing safetensors error on Cpu backend"),
        };
        assert!(
            !matches!(err_cpu, RuntimeError::InvalidArgument(ref m) if m.contains("tokenizer")),
            "Cpu preference must not route into open_qwen4: {err_cpu}"
        );

        let err_auto_no_gpu =
            match LoadedModel::open_path_with_backend(&dir, &hw_cpu, BackendPreference::Auto) {
                Err(e) => e,
                Ok(_) => panic!("expected missing safetensors error when no GPU is present"),
            };
        assert!(
            !matches!(err_auto_no_gpu, RuntimeError::InvalidArgument(ref m) if m.contains("tokenizer")),
            "Auto without GPU must not route into open_qwen4: {err_auto_no_gpu}"
        );

        let err_cuda =
            match LoadedModel::open_path_with_backend(&dir, &hw_cpu, BackendPreference::Cuda) {
                Err(e) => e,
                Ok(_) => panic!("expected open_qwen4 error on directory without tokenizer/weights"),
            };
        assert!(
            matches!(err_cuda, RuntimeError::InvalidArgument(ref m) if m.contains("missing tokenizer")),
            "Cuda preference on qwen4_moe must route to open_qwen4 first, got: {err_cuda}"
        );

        let _ = fs::remove_dir_all(&dir); // ignore: best-effort temp test directory cleanup
    }

    #[test]
    fn open_path_routes_metal_strictly_by_preference_and_device() {
        let dense_dir = unique_tmp_dir("metal_route_dense");
        let dense_cfg = r#"{
            "model_type": "qwen3",
            "hidden_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "intermediate_size": 256,
            "vocab_size": 256,
            "rms_norm_eps": 1e-6
        }"#;
        fs::write(dense_dir.join("config.json"), dense_cfg).unwrap();

        let hw_cpu = SyntheticHardwareProbe::with_single_card(0, 8, (0, 0))
            .probe()
            .unwrap();

        let err_metal =
            match LoadedModel::open_path_with_backend(&dense_dir, &hw_cpu, BackendPreference::Metal)
            {
                Err(e) => e,
                Ok(_) => panic!("expected error opening incomplete dense model dir on Metal"),
            };
        if athanor_quant::probe_metal_device(0).is_none() {
            assert!(
                matches!(err_metal, RuntimeError::MetalUnavailable(_)),
                "Metal preference without Metal device must return MetalUnavailable, got: {err_metal}"
            );
        } else {
            assert!(
                !matches!(err_metal, RuntimeError::CudaUnavailable(_)),
                "Metal preference on Metal host must not report CudaUnavailable: {err_metal}"
            );
        }

        let err_auto =
            match LoadedModel::open_path_with_backend(&dense_dir, &hw_cpu, BackendPreference::Auto)
            {
                Err(e) => e,
                Ok(_) => panic!("expected missing weights error on incomplete dense model dir"),
            };
        assert!(
            !matches!(err_auto, RuntimeError::MetalUnavailable(_)),
            "Auto preference must not return MetalUnavailable when weights are missing: {err_auto}"
        );

        let qwen4_dir = unique_tmp_dir("metal_route_qwen4");
        let qwen4_cfg = r#"{
            "model_type": "qwen4_moe",
            "hidden_size": 2048,
            "num_hidden_layers": 1,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 512,
            "rms_norm_eps": 1e-6,
            "layer_types": ["linear_attention"],
            "hc_count": 4,
            "hc_lowrank": 32,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "partial_rotary_factor": 0.25,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 512
        }"#;
        fs::write(qwen4_dir.join("config.json"), qwen4_cfg).unwrap();

        let err_qwen4_metal =
            match LoadedModel::open_path_with_backend(&qwen4_dir, &hw_cpu, BackendPreference::Metal)
            {
                Err(e) => e,
                Ok(_) => panic!("expected error opening incomplete Qwen4 dir on Metal"),
            };
        if athanor_quant::probe_metal_device(0).is_none() {
            assert!(
                matches!(err_qwen4_metal, RuntimeError::MetalUnavailable(_)),
                "Metal preference on qwen4_moe without Metal device must return MetalUnavailable, got: {err_qwen4_metal}"
            );
        } else {
            assert!(
                matches!(err_qwen4_metal, RuntimeError::InvalidArgument(ref m) if m.contains("tokenizer")),
                "Metal preference on qwen4_moe on Metal host must route to open_qwen4_metal, got: {err_qwen4_metal}"
            );
        }

        let _ = fs::remove_dir_all(&dense_dir); // ignore: best-effort temp test directory cleanup
        let _ = fs::remove_dir_all(&qwen4_dir); // ignore: best-effort temp test directory cleanup
    }
}

