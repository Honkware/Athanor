use crate::backend::{
    BackendPreference, CpuReferenceBackend, DecodeBackend, GpuDenseModel, StepArgs,
};
use crate::trace::TraceRecorder;
use athanor_ir::model::{ArchitectureKind, DType, GgufMetaValue, LayerKind, ModelConfig};
use athanor_ir::plan::{ContextBucket, DecodePlan, build_decode_plan};
use athanor_ir::vram::{HostHardwareProfile, VramPlan, load_config_from_dir, plan_vram};
use athanor_quant::checkpoint::{
    DEFAULT_GGUF_ALIGNMENT, GGUF_MAGIC, GgmlType, GgufArchive, SafetensorsArchive, TensorSource,
    write_gguf_file_with_arrays, write_safetensors_file,
};
use athanor_quant::pack_abi::probe_cuda_device;
use athanor_quant::tokenizer::Tokenizer;
use athanor_sched::radix::{
    KV_PAGE_TOKENS, PhysicalPagePool, PrefixToken, RadixState, RetainedPayload,
};
use athanor_verify::automaton::JsonSchemaAutomaton;
use athanor_verify::parity::LayerTap;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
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

#[allow(clippy::large_enum_variant)]
enum ExecutionBackend {
    Cpu(CpuReferenceBackend),
    Cuda(GpuDenseModel),
    Qwen4(Box<crate::qwen4::Qwen4Engine>),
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
        let requested_slots = vram_plan.max_concurrent_slots.clamp(1, 32) as usize;
        let page_size = KV_PAGE_TOKENS as usize;
        let max_seq_cap = (cfg.max_seq_len as usize).min(8192);
        let pages_per_slot = max_seq_cap.div_ceil(page_size).max(2);

        let gpu_eligible = cfg.arch == ArchitectureKind::DenseTransformer
            && cfg.head_dim > 0
            && cfg.head_dim <= 256
            && cfg.head_dim.is_multiple_of(2)
            && cfg.num_kv_heads > 0
            && cfg.num_heads.is_multiple_of(cfg.num_kv_heads);
        let want_cuda = match pref {
            BackendPreference::Cpu => false,
            BackendPreference::Cuda => true,
            BackendPreference::Auto => {
                hw.cards.iter().any(|c| c.total_vram_bytes > 0)
                    && probe_cuda_device(0).is_some()
                    && gpu_eligible
                    && vram_plan.fits_in_vram
            }
        };

        let mut decode_plan =
            build_decode_plan(&cfg, 1, requested_slots as u32, pages_per_slot as u32);
        let mut total_pages = (pages_per_slot * requested_slots).max(16);

        let backend = if want_cuda {
            match GpuDenseModel::from_tensor_source(source, cfg.clone(), requested_slots) {
                Ok(gpu) => {
                    let actual_slots = gpu.max_slots().clamp(1, 32);
                    vram_plan.max_concurrent_slots = actual_slots as u32;
                    decode_plan = build_decode_plan(
                        &cfg,
                        1,
                        actual_slots as u32,
                        pages_per_slot as u32,
                    );
                    total_pages = (pages_per_slot * actual_slots).max(16);
                    ExecutionBackend::Cuda(gpu)
                }
                Err(err) => {
                    if pref == BackendPreference::Cuda {
                        return Err(err);
                    }
                    // ignore: Auto backend falls back to CpuReferenceBackend if CUDA upload fails.
                    let mut cpu = CpuReferenceBackend::from_tensor_source(
                        source,
                        cfg.clone(),
                        requested_slots,
                        page_size,
                        total_pages,
                    )?;
                    cpu.prepare_plan(&decode_plan)?;
                    ExecutionBackend::Cpu(cpu)
                }
            }
        } else {
            let mut cpu = CpuReferenceBackend::from_tensor_source(
                source,
                cfg.clone(),
                requested_slots,
                page_size,
                total_pages,
            )?;
            cpu.prepare_plan(&decode_plan)?;
            ExecutionBackend::Cpu(cpu)
        };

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
        let path = path.as_ref();
        let is_gguf = if path.is_file() {
            let ext_is_gguf = path
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
            if ext_is_gguf {
                true
            } else {
                let mut magic = [0u8; 4];
                let mut f = File::open(path)?;
                f.read_exact(&mut magic).is_ok()
                    && u32::from_le_bytes(magic) == GGUF_MAGIC
            }
        } else {
            false
        };

        if is_gguf {
            let gguf = GgufArchive::open(path)?;
            let parent = path.parent().unwrap_or_else(|| Path::new("."));
            let tok = Tokenizer::from_gguf(&gguf).ok().or_else(|| {
                let tj = parent.join("tokenizer.json");
                tj.is_file().then(|| Tokenizer::from_hf_file(&tj).ok()).flatten()
            });
            return Self::load_from_source_with_backend(&gguf, None, tok, hw, pref);
        }

        let base_dir = if path.is_dir() {
            path
        } else {
            path.parent().unwrap_or_else(|| Path::new("."))
        };
        if pref != BackendPreference::Cpu && base_dir.join("config.json").is_file() {
            let want_cuda = match pref {
                BackendPreference::Cpu => false,
                BackendPreference::Cuda => true,
                BackendPreference::Auto => {
                    hw.cards.iter().any(|c| c.total_vram_bytes > 0)
                        && probe_cuda_device(0).is_some()
                }
            };
            if want_cuda
                && let Ok(cfg) = load_config_from_dir(base_dir)
                && cfg.is_qwen4_moe()
            {
                return Self::open_qwen4(base_dir, crate::qwen4::Qwen4Options::default(), hw);
            }
        }

        let st = SafetensorsArchive::open(path)?;
        let tok = Tokenizer::open_model_dir(base_dir)?;
        Self::load_from_source_with_backend(&st, None, tok, hw, pref)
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

    pub fn vram_plan(&self) -> &VramPlan {
        &self.vram_plan
    }

    pub fn decode_plan(&self) -> &DecodePlan {
        &self.decode_plan
    }

    pub fn is_qwen4(&self) -> bool {
        matches!(self.backend, ExecutionBackend::Qwen4(_))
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
        match &mut self.backend {
            ExecutionBackend::Qwen4(q) => Ok(Some(q.generate_stream(
                prompt_ids,
                max_new_tokens,
                stop_on_eos,
                sampling,
                automaton,
                cancel,
                on_token,
            )?)),
            ExecutionBackend::Cpu(_) | ExecutionBackend::Cuda(_) => Ok(None),
        }
    }

    pub fn backend_name(&self) -> &'static str {
        match &self.backend {
            ExecutionBackend::Cpu(cpu) => cpu.backend_name(),
            ExecutionBackend::Cuda(gpu) => gpu.backend_name(),
            ExecutionBackend::Qwen4(_) => "cuda-qwen4",
        }
    }

    pub fn is_cuda(&self) -> bool {
        matches!(
            self.backend,
            ExecutionBackend::Cuda(_) | ExecutionBackend::Qwen4(_)
        )
    }

    pub fn cpu_backend(&self) -> Option<&CpuReferenceBackend> {
        match &self.backend {
            ExecutionBackend::Cpu(cpu) => Some(cpu),
            ExecutionBackend::Cuda(_) | ExecutionBackend::Qwen4(_) => None,
        }
    }

    pub fn cpu_backend_mut(&mut self) -> Option<&mut CpuReferenceBackend> {
        match &mut self.backend {
            ExecutionBackend::Cpu(cpu) => Some(cpu),
            ExecutionBackend::Cuda(_) | ExecutionBackend::Qwen4(_) => None,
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
            ExecutionBackend::Cuda(gpu) => gpu.slot_seq_len(slot as usize),
            ExecutionBackend::Qwen4(q) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 backend supports slot 0 only, got {slot}"
                    )));
                }
                Ok(q.seq_pos)
            }
        }
    }

    pub fn reset_sequence(&mut self, slot: u32) -> Result<(), RuntimeError> {
        match &mut self.backend {
            ExecutionBackend::Cpu(cpu) => cpu.reset_slot(slot as usize),
            ExecutionBackend::Cuda(gpu) => gpu.reset_slot(slot as usize),
            ExecutionBackend::Qwen4(q) => {
                if slot != 0 {
                    return Err(RuntimeError::InvalidArgument(format!(
                        "qwen4 backend supports slot 0 only, got {slot}"
                    )));
                }
                q.reset()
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
            ExecutionBackend::Cuda(gpu) => gpu.hidden_states(tokens),
            ExecutionBackend::Qwen4(_) => {
                let _ = tokens;
                Err(RuntimeError::InvalidArgument(
                    "hidden_states extraction is not supported on cuda-qwen4".into(),
                ))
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
        let mut total_gpu_ns: Option<u64> = None;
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
            ExecutionBackend::Cuda(gpu) => {
                gpu.reset_slot(slot as usize)?;
                let n = tokens.len();
                let mut gpu_ns_acc = 0u64;
                for &tok in &tokens[..n - 1] {
                    let (_, t) = gpu.step_into(slot as usize, tok, true, None)?;
                    total_compute = total_compute.saturating_add(t.compute_ns);
                    gpu_ns_acc = gpu_ns_acc.saturating_add(t.gpu_compute_ns.unwrap_or(0));
                }
                let mut logits = vec![0.0f32; vocab];
                let (next_tok, t) =
                    gpu.step_into(slot as usize, tokens[n - 1], true, Some(&mut logits))?;
                total_compute = total_compute.saturating_add(t.compute_ns);
                gpu_ns_acc = gpu_ns_acc.saturating_add(t.gpu_compute_ns.unwrap_or(0));
                total_gpu_ns = Some(gpu_ns_acc);
                (next_tok, logits)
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
        };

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
            ExecutionBackend::Cuda(gpu) => {
                gpu.step_into(slot as usize, token, true, Some(&mut out_logits[..vocab]))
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
            ExecutionBackend::Cuda(gpu) => gpu.step_into(slot as usize, token, true, None),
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
        }
    }

    pub fn decode_greedy_loop(
        &mut self,
        slot: u32,
        first_token: u32,
        steps: u32,
        use_graph: bool,
    ) -> Result<(Vec<u32>, f64), RuntimeError> {
        match &mut self.backend {
            ExecutionBackend::Cuda(gpu) => {
                gpu.decode_greedy_loop(slot as usize, first_token, steps, use_graph)
            }
            ExecutionBackend::Cpu(_) | ExecutionBackend::Qwen4(_) => {
                let _ = use_graph;
                let t0 = Instant::now();
                let mut toks = Vec::with_capacity(steps as usize);
                let mut cur = first_token;
                for _ in 0..steps {
                    let (next_tok, _) = self.decode_step_greedy(slot, cur)?;
                    toks.push(next_tok);
                    cur = next_tok;
                }
                Ok((toks, t0.elapsed().as_secs_f64() * 1000.0))
            }
        }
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

fn generate_synthetic_tensors(cfg: &ModelConfig, seed: u64) -> Vec<SyntheticTensor> {
    let h = cfg.hidden_size as u64;
    let v = cfg.vocab_size as u64;
    let q_dim = (cfg.num_heads * cfg.head_dim) as u64;
    let kv_dim = (cfg.num_kv_heads * cfg.head_dim) as u64;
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
            1.0,
        );

        match kind {
            LayerKind::FullAttention | LayerKind::SlidingWindowAttention { .. } => {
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
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.attn_v.weight"),
                    format!("model.layers.{l}.self_attn.v_proj.weight"),
                    kv_dim,
                    h,
                    next_seed(&mut s),
                );
                push_2d_tensor(
                    &mut list,
                    format!("blk.{l}.attn_output.weight"),
                    format!("model.layers.{l}.self_attn.o_proj.weight"),
                    h,
                    q_dim,
                    next_seed(&mut s),
                );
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

        push_1d_tensor(
            &mut list,
            format!("blk.{l}.ffn_norm.weight"),
            format!("model.layers.{l}.post_attention_layernorm.weight"),
            h,
            next_seed(&mut s),
            0.05,
            1.0,
        );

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
        1.0,
    );
    push_2d_tensor(
        &mut list,
        "output.weight".into(),
        "lm_head.weight".into(),
        v,
        h,
        next_seed(&mut s),
    );
    list
}

fn synthetic_gguf_kv(cfg: &ModelConfig) -> Vec<(String, GgufMetaValue)> {
    let arch = cfg.model_type.as_str();
    let mut kv = vec![
        ("general.architecture".into(), GgufMetaValue::String(arch.into())),
        (format!("{arch}.embedding_length"), GgufMetaValue::U32(cfg.hidden_size)),
        (format!("{arch}.block_count"), GgufMetaValue::U32(cfg.num_layers)),
        (format!("{arch}.attention.head_count"), GgufMetaValue::U32(cfg.num_heads)),
        (format!("{arch}.attention.head_count_kv"), GgufMetaValue::U32(cfg.num_kv_heads)),
        (format!("{arch}.attention.key_length"), GgufMetaValue::U32(cfg.head_dim)),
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
    let tensors = generate_synthetic_tensors(cfg, seed);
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
    let tensors = generate_synthetic_tensors(cfg, seed);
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

    let tensors = generate_synthetic_tensors(cfg, seed);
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
}

