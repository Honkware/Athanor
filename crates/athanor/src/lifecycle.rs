use crate::chat_template::{
    ChatTemplateFamily, ResolvedChatTemplate, detect_template_family, resolve_chat_template,
};
use crate::draft_compat::{DrafterKind, validate_draft_compatibility};
use crate::pull::{
    ResolveHfOptions, fetch_hf_metadata_only, parse_hf_spec, resolve_and_pull_hf,
};
use athanor_ir::model::{ArchitectureKind, ModelConfig};
use athanor_ir::vram::{HostHardwareProfile, VramPlan, load_config_from_dir, plan_vram};
use athanor_quant::Tokenizer;
use athanor_quant::checkpoint::{GgufArchive, TensorSource};
use athanor_runtime::{
    BackendPreference, LoadedModel, RuntimeError, ThinkingTags, UnifiedOptions,
    detect_thinking_tags,
};
use athanor_verify::automaton::TokTrie;
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::sync::{Mutex as AsyncMutex, Notify};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SupervisorState {
    Serving,
    Switching,
    Unloading,
    Unloaded,
    Loading,
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SwitchStage {
    Gate,
    CpuPrepare,
    Drain,
    TeardownAndJoin,
    Load,
    FallbackReload,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelTarget {
    Path(PathBuf),
    Synthetic(ArchitectureKind),
    Hf(String),
    WithDraft {
        target: Box<ModelTarget>,
        draft: String,
    },
}

impl ModelTarget {
    pub fn parse(spec: &str, force_synthetic: bool) -> Self {
        let trimmed = spec.trim();
        match trimmed {
            "synthetic" | "synthetic:dense" => Self::Synthetic(ArchitectureKind::DenseTransformer),
            "synthetic:moe" => Self::Synthetic(ArchitectureKind::MixtureOfExperts),
            "synthetic:hybrid" | "synthetic:gdn" => {
                Self::Synthetic(ArchitectureKind::HybridAttentionGdn)
            }
            _ if force_synthetic => Self::Synthetic(ArchitectureKind::DenseTransformer),
            other if parse_hf_spec(other).is_some() => Self::Hf(other.to_string()),
            other => Self::Path(PathBuf::from(other)),
        }
    }

    pub fn parse_with_draft(spec: &str, draft: Option<&str>, force_synthetic: bool) -> Self {
        let base = Self::parse(spec, force_synthetic);
        match draft.map(str::trim).filter(|s| !s.is_empty()) {
            Some(d) => Self::WithDraft {
                target: Box::new(base),
                draft: d.to_string(),
            },
            None => base,
        }
    }

    pub fn display_id(&self) -> String {
        match self {
            Self::Path(p) => p
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| p.display().to_string()),
            Self::Synthetic(ArchitectureKind::DenseTransformer) => "synthetic-dense".into(),
            Self::Synthetic(ArchitectureKind::MixtureOfExperts) => "synthetic-moe".into(),
            Self::Synthetic(ArchitectureKind::HybridAttentionGdn) => "synthetic-hybrid-gdn".into(),
            Self::Hf(raw) => parse_hf_spec(raw)
                .map(|s| s.repo_id)
                .unwrap_or_else(|| raw.clone()),
            Self::WithDraft { target, .. } => target.display_id(),
        }
    }
}

#[derive(Debug)]
pub enum LifecycleError {
    NoModelConfigured,
    Failed(String),
    PrepareFailed { id: String, detail: String },
    LoadFailed { id: String, detail: String },
    SwitchedBackAfterLoadFailure {
        next_id: String,
        prev_id: String,
        detail: String,
    },
    Runtime(RuntimeError),
    Verify(athanor_verify::VerifyError),
    Join(String),
}

impl std::fmt::Display for LifecycleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoModelConfigured => write!(f, "no model configured"),
            Self::Failed(msg) => write!(f, "supervisor is in failed state: {msg}"),
            Self::PrepareFailed { id, detail } => {
                write!(f, "cpu prepare failed for {id}: {detail}")
            }
            Self::LoadFailed { id, detail } => write!(f, "model load failed for {id}: {detail}"),
            Self::SwitchedBackAfterLoadFailure {
                next_id,
                prev_id,
                detail,
            } => write!(
                f,
                "model switch to {next_id} failed ({detail}); restored previous model {prev_id}"
            ),
            Self::Runtime(err) => write!(f, "runtime error: {err}"),
            Self::Verify(err) => write!(f, "verify error: {err}"),
            Self::Join(msg) => write!(f, "task join error: {msg}"),
        }
    }
}

impl std::error::Error for LifecycleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Runtime(e) => Some(e),
            Self::Verify(e) => Some(e),
            _ => None,
        }
    }
}

impl From<RuntimeError> for LifecycleError {
    fn from(err: RuntimeError) -> Self {
        Self::Runtime(err)
    }
}

impl From<athanor_verify::VerifyError> for LifecycleError {
    fn from(err: athanor_verify::VerifyError) -> Self {
        Self::Verify(err)
    }
}

pub struct ActiveModel {
    pub id: String,
    pub target: ModelTarget,
    pub model: Mutex<LoadedModel>,
    pub draft_model: Option<Mutex<LoadedModel>>,
    pub draft_id: Option<String>,
    pub config: ModelConfig,
    pub vram_plan: VramPlan,
    pub trie: Arc<TokTrie>,
    pub template_family: ChatTemplateFamily,
    pub chat_template: ResolvedChatTemplate,
    pub thinking_tags: ThinkingTags,
    pub max_slots: usize,
    slot_pool: Mutex<Vec<u32>>,
    slot_cv: Condvar,
}

fn read_template_files(base_dir: Option<&Path>) -> (Option<String>, Option<String>) {
    let Some(dir) = base_dir else {
        return (None, None);
    };
    let search_dir = if dir.is_dir() {
        dir
    } else {
        dir.parent().unwrap_or_else(|| Path::new("."))
    };
    let tok_cfg = ["tokenizer_config.json", "tokenizer-compat/tokenizer_config.json"]
        .into_iter()
        .find_map(|rel| std::fs::read_to_string(search_dir.join(rel)).ok());
    let jinja = ["chat_template.jinja", "tokenizer-compat/chat_template.jinja"]
        .into_iter()
        .find_map(|rel| std::fs::read_to_string(search_dir.join(rel)).ok());
    (tok_cfg, jinja)
}

impl ActiveModel {
    pub fn from_loaded(
        id: String,
        target: ModelTarget,
        loaded: LoadedModel,
    ) -> Result<Self, LifecycleError> {
        let base_dir = match &target {
            ModelTarget::Path(p) => Some(p.clone()),
            ModelTarget::WithDraft { target: inner, .. } => match inner.as_ref() {
                ModelTarget::Path(p) => Some(p.clone()),
                _ => None,
            },
            _ => None,
        };
        Self::from_loaded_with_parts(id, target, loaded, base_dir.as_deref(), None)
    }

    pub fn from_loaded_with_parts(
        id: String,
        target: ModelTarget,
        loaded: LoadedModel,
        resolved_path: Option<&Path>,
        draft_loaded: Option<(String, LoadedModel)>,
    ) -> Result<Self, LifecycleError> {
        let config = loaded.config().clone();
        let vram_plan = loaded.vram_plan().clone();
        let trie = build_tok_trie(loaded.tokenizer(), &config.eos_token_ids)?;
        let (tok_cfg, standalone_jinja) = read_template_files(resolved_path);
        let chat_template = resolve_chat_template(
            &config,
            tok_cfg.as_deref(),
            loaded.gguf_chat_template(),
            standalone_jinja.as_deref(),
        );
        let template_family = if chat_template.jinja_source.is_some() {
            chat_template.family
        } else {
            detect_template_family(&config, tok_cfg.as_deref())
        };
        let thinking_tags = detect_thinking_tags(
            loaded.tokenizer(),
            chat_template.jinja_source.as_deref(),
            None,
            None,
        );
        let max_slots = loaded.max_slots().clamp(1, 32);
        let free_slots: Vec<u32> = (0..max_slots as u32).rev().collect();
        let (draft_id, draft_model) = match draft_loaded {
            Some((d_id, d_model)) => (Some(d_id), Some(Mutex::new(d_model))),
            None => (None, None),
        };
        Ok(Self {
            id,
            target,
            model: Mutex::new(loaded),
            draft_model,
            draft_id,
            config,
            vram_plan,
            trie,
            template_family,
            chat_template,
            thinking_tags,
            max_slots,
            slot_pool: Mutex::new(free_slots),
            slot_cv: Condvar::new(),
        })
    }

    pub fn slot_counts(&self) -> (usize, usize) {
        let free = self
            .slot_pool
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .len();
        (self.max_slots.saturating_sub(free), self.max_slots)
    }

    pub fn checkout_slot(&self) -> u32 {
        let mut guard = self.slot_pool.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(slot) = guard.pop() {
                return slot;
            }
            guard = self.slot_cv.wait(guard).unwrap_or_else(|p| p.into_inner());
        }
    }

    pub fn return_slot(&self, slot: u32) {
        let mut guard = self.slot_pool.lock().unwrap_or_else(|p| p.into_inner());
        guard.push(slot);
        self.slot_cv.notify_one();
    }
}

pub fn build_tok_trie(tok: &Tokenizer, eos_ids: &[u32]) -> Result<Arc<TokTrie>, LifecycleError> {
    let vocab = tok.vocab_size();
    let mut tokens = Vec::with_capacity(vocab);
    for id in 0..vocab as u32 {
        tokens.push(tok.token_bytes(id).unwrap_or(&[]).to_vec());
    }
    let mut eos: Vec<u32> = eos_ids
        .iter()
        .copied()
        .filter(|&id| (id as usize) < vocab)
        .collect();
    if eos.is_empty()
        && let Some(e) = tok.eos_id()
        && (e as usize) < vocab
    {
        eos.push(e);
    }
    Ok(Arc::new(TokTrie::from_bytes(tokens, &eos)?))
}

#[derive(Clone, Debug)]
pub struct PreparedModel {
    pub id: String,
    pub target: ModelTarget,
    pub resolved_target: Option<PathBuf>,
    pub resolved_draft: Option<(String, PathBuf, DrafterKind)>,
}

pub trait EngineSlot: Send + Sync {
    fn prepare(
        &self,
        id: &str,
        target: &ModelTarget,
        hw: &HostHardwareProfile,
    ) -> Result<PreparedModel, LifecycleError>;

    fn load(
        &self,
        prepared: PreparedModel,
        hw: &HostHardwareProfile,
    ) -> Result<ActiveModel, LifecycleError>;
}

#[derive(Clone, Debug)]
pub struct LiveModelLoader {
    pub qwen4_opts: athanor_runtime::qwen4::Qwen4Options,
    pub unified_opts: UnifiedOptions,
    pub backend: BackendPreference,
    pub resolve_opts: ResolveHfOptions,
    pub strict_vram: bool,
}

impl Default for LiveModelLoader {
    fn default() -> Self {
        Self {
            qwen4_opts: athanor_runtime::qwen4::Qwen4Options::default(),
            unified_opts: UnifiedOptions::default(),
            backend: BackendPreference::Auto,
            resolve_opts: ResolveHfOptions::default(),
            strict_vram: false,
        }
    }
}

impl LiveModelLoader {
    pub fn with_qwen4_options(qwen4_opts: athanor_runtime::qwen4::Qwen4Options) -> Self {
        Self {
            qwen4_opts,
            ..Self::default()
        }
    }

    pub fn with_options(
        qwen4_opts: athanor_runtime::qwen4::Qwen4Options,
        unified_opts: UnifiedOptions,
    ) -> Self {
        Self {
            qwen4_opts,
            unified_opts,
            ..Self::default()
        }
    }
}

pub fn block_on_async<F>(fut: F) -> Result<F::Output, LifecycleError>
where
    F: std::future::Future + Send,
    F::Output: Send,
{
    if tokio::runtime::Handle::try_current().is_ok() {
        // Run inside a scoped thread so current_thread tests and spawn_blocking workers never panic or deadlock.
        std::thread::scope(|s| {
            s.spawn(move || -> Result<F::Output, LifecycleError> {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| LifecycleError::Join(e.to_string()))?;
                Ok(rt.block_on(fut))
            })
            .join()
            .map_err(|_| LifecycleError::Join("async bridge thread panicked".into()))?
        })
    } else {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| LifecycleError::Join(e.to_string()))?;
        Ok(rt.block_on(fut))
    }
}

fn find_gguf_for_config(dir: &Path) -> Option<PathBuf> {
    let mut ggufs = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if p.extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
            {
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

fn inspect_target_config(path: &Path) -> Result<Option<ModelConfig>, String> {
    if path.is_file() {
        let gguf = GgufArchive::open(path).map_err(|e| e.to_string())?;
        return Ok(gguf.model_config().cloned());
    }
    if path.is_dir() {
        if path.join("config.json").is_file() {
            let cfg = load_config_from_dir(path).map_err(|e| e.to_string())?;
            return Ok(Some(cfg));
        }
        if let Some(gguf_path) = find_gguf_for_config(path) {
            let gguf = GgufArchive::open(&gguf_path).map_err(|e| e.to_string())?;
            return Ok(gguf.model_config().cloned());
        }
    }
    Ok(None)
}

impl EngineSlot for LiveModelLoader {
    fn prepare(
        &self,
        id: &str,
        target: &ModelTarget,
        hw: &HostHardwareProfile,
    ) -> Result<PreparedModel, LifecycleError> {
        let (base_target, draft_opt) = match target {
            ModelTarget::WithDraft { target, draft } => (target.as_ref(), Some(draft.as_str())),
            other => (other, None),
        };

        let resolved_target = match base_target {
            ModelTarget::Synthetic(_) => {
                if draft_opt.is_some() {
                    return Err(LifecycleError::PrepareFailed {
                        id: id.to_string(),
                        detail: "draft model cannot be paired with synthetic target".into(),
                    });
                }
                None
            }
            ModelTarget::Path(path) => {
                if !path.exists() {
                    return Err(LifecycleError::PrepareFailed {
                        id: id.to_string(),
                        detail: format!("model path does not exist: {}", path.display()),
                    });
                }
                if path.is_dir() && path.join("config.json").exists() {
                    load_config_from_dir(path).map_err(|e| LifecycleError::PrepareFailed {
                        id: id.to_string(),
                        detail: e.to_string(),
                    })?;
                }
                Some(path.clone())
            }
            ModelTarget::Hf(raw) => {
                let spec = parse_hf_spec(raw).ok_or_else(|| LifecycleError::PrepareFailed {
                    id: id.to_string(),
                    detail: format!("invalid HF model spec {raw:?}"),
                })?;
                let snapshot = block_on_async(resolve_and_pull_hf(&spec, &self.resolve_opts))?
                    .map_err(|e| LifecycleError::PrepareFailed {
                        id: id.to_string(),
                        detail: e.to_string(),
                    })?;
                Some(snapshot)
            }
            ModelTarget::WithDraft { .. } => {
                return Err(LifecycleError::PrepareFailed {
                    id: id.to_string(),
                    detail: "nested draft model target is unsupported".into(),
                });
            }
        };

        if self.strict_vram
            && let Some(tp) = resolved_target.as_ref()
            && hw.cards.iter().any(|c| c.total_vram_bytes > 0)
            && let Ok(Some(cfg)) = inspect_target_config(tp)
            && let Ok(plan) = plan_vram(&cfg, hw, None)
            && !plan.fits_in_vram
        {
            return Err(LifecycleError::PrepareFailed {
                id: id.to_string(),
                detail: format!("strict_vram rejected target {id}: estimated VRAM exceeds budget"),
            });
        }

        let resolved_draft = if let Some(draft_raw) = draft_opt {
            let target_path = resolved_target.as_ref().ok_or_else(|| {
                LifecycleError::PrepareFailed {
                    id: id.to_string(),
                    detail: "draft model requires a resolved target model path".into(),
                }
            })?;

            let draft_hf = parse_hf_spec(draft_raw);
            let draft_meta_path = if let Some(ref dspec) = draft_hf {
                block_on_async(fetch_hf_metadata_only(dspec, &self.resolve_opts))?.map_err(|e| {
                    LifecycleError::PrepareFailed {
                        id: id.to_string(),
                        detail: format!("fetch draft metadata for {draft_raw}: {e}"),
                    }
                })?
            } else {
                let p = PathBuf::from(draft_raw);
                if !p.exists() {
                    return Err(LifecycleError::PrepareFailed {
                        id: id.to_string(),
                        detail: format!("draft path does not exist: {}", p.display()),
                    });
                }
                p
            };

            // Validate compatibility and VRAM budget BEFORE downloading drafter weights.
            let report = validate_draft_compatibility(target_path, &draft_meta_path, hw)
                .map_err(|detail| LifecycleError::PrepareFailed {
                    id: id.to_string(),
                    detail,
                })?;
            if !report.is_ok() {
                return Err(LifecycleError::PrepareFailed {
                    id: id.to_string(),
                    detail: report.errors.join("; "),
                });
            }
            for warn in &report.warnings {
                tracing::warn!(target = id, draft = draft_raw, "{warn}");
            }
            if self.strict_vram
                && report
                    .warnings
                    .iter()
                    .any(|w| w.contains("VRAM") || w.contains("memory"))
            {
                return Err(LifecycleError::PrepareFailed {
                    id: id.to_string(),
                    detail: format!(
                        "strict_vram rejected draft {draft_raw}: {}",
                        report.warnings.join("; ")
                    ),
                });
            }

            let draft_final_path = if let Some(ref dspec) = draft_hf {
                block_on_async(resolve_and_pull_hf(dspec, &self.resolve_opts))?.map_err(|e| {
                    LifecycleError::PrepareFailed {
                        id: id.to_string(),
                        detail: format!("download draft weights for {draft_raw}: {e}"),
                    }
                })?
            } else {
                draft_meta_path
            };
            let draft_name = draft_hf.map(|s| s.repo_id).unwrap_or_else(|| draft_raw.to_string());
            Some((draft_name, draft_final_path, report.kind))
        } else {
            None
        };

        Ok(PreparedModel {
            id: id.to_string(),
            target: target.clone(),
            resolved_target,
            resolved_draft,
        })
    }

    fn load(
        &self,
        prepared: PreparedModel,
        hw: &HostHardwareProfile,
    ) -> Result<ActiveModel, LifecycleError> {
        let base_target = match &prepared.target {
            ModelTarget::WithDraft { target, .. } => target.as_ref(),
            other => other,
        };

        let mut qwen4_opts = self.qwen4_opts.clone();
        let mut standalone_draft_spec: Option<(String, PathBuf)> = None;
        if let Some((draft_name, draft_path, kind)) = &prepared.resolved_draft {
            match kind {
                DrafterKind::DFlash2 => {
                    qwen4_opts.dflash_dir = Some(draft_path.clone());
                }
                DrafterKind::StandaloneLlm => {
                    standalone_draft_spec = Some((draft_name.clone(), draft_path.clone()));
                }
                DrafterKind::BuiltinMtp | DrafterKind::Eagle3 => {}
            }
        }

        let loaded = match (base_target, prepared.resolved_target.as_deref()) {
            (ModelTarget::Synthetic(arch), _) => {
                LoadedModel::synthetic_tiny_with_backend(*arch, hw, self.backend)
            }
            (_, Some(path))
                if self.backend != BackendPreference::Cpu
                    && crate::qwen4_cli::is_qwen4_model_dir(path) =>
            {
                let has_gpu = hw.cards.iter().any(|c| c.total_vram_bytes > 0);
                let has_cuda =
                    athanor_quant::probe_cuda_device(self.unified_opts.device_ordinal).is_some();
                let has_metal = usize::try_from(self.unified_opts.device_ordinal)
                    .ok()
                    .and_then(athanor_quant::probe_metal_device)
                    .is_some();
                let want_cuda = self.backend == BackendPreference::Cuda
                    || (self.backend == BackendPreference::Auto && has_gpu && has_cuda);
                let want_metal = self.backend == BackendPreference::Metal
                    || (self.backend == BackendPreference::Auto && has_gpu && !want_cuda && has_metal);
                if want_cuda {
                    LoadedModel::open_qwen4(path, qwen4_opts, hw)
                } else if want_metal {
                    if !has_metal {
                        Err(RuntimeError::MetalUnavailable(
                            "no Metal device available for Qwen4 MSL backend".into(),
                        ))
                    } else {
                        LoadedModel::open_qwen4_metal(path, qwen4_opts, hw)
                    }
                } else {
                    LoadedModel::open_path_with_options(
                        path,
                        hw,
                        self.backend,
                        self.unified_opts.clone(),
                    )
                }
            }
            (_, Some(path)) => LoadedModel::open_path_with_options(
                path,
                hw,
                self.backend,
                self.unified_opts.clone(),
            ),
            (_, None) => Err(RuntimeError::InvalidArgument(
                "missing resolved target model path".into(),
            )),
        }
        .map_err(|e| LifecycleError::LoadFailed {
            id: prepared.id.clone(),
            detail: e.to_string(),
        })?;

        let draft_loaded = if let Some((draft_name, draft_path)) = standalone_draft_spec {
            let mut draft_opts = self.unified_opts.clone();
            draft_opts.max_slots = 1;
            let draft_model = LoadedModel::open_path_with_options(
                &draft_path,
                hw,
                self.backend,
                draft_opts,
            )
            .map_err(|e| LifecycleError::LoadFailed {
                id: prepared.id.clone(),
                detail: format!("load draft model {draft_name}: {e}"),
            })?;
            Some((draft_name, draft_model))
        } else {
            None
        };

        ActiveModel::from_loaded_with_parts(
            prepared.id,
            prepared.target,
            loaded,
            prepared.resolved_target.as_deref(),
            draft_loaded,
        )
    }
}

pub struct SyntheticTestLoader {
    pub prepare_fail_targets: Mutex<HashSet<String>>,
    pub load_fail_targets: Mutex<HashSet<String>>,
    pub load_delay: Duration,
}

impl SyntheticTestLoader {
    pub fn new() -> Self {
        Self {
            prepare_fail_targets: Mutex::new(HashSet::new()),
            load_fail_targets: Mutex::new(HashSet::new()),
            load_delay: Duration::ZERO,
        }
    }

    pub fn fail_load_for(&self, id: &str) {
        let mut guard = self
            .load_fail_targets
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        guard.insert(id.to_string());
    }

    pub fn clear_failures(&self) {
        self.prepare_fail_targets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
        self.load_fail_targets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clear();
    }
}

impl Default for SyntheticTestLoader {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineSlot for SyntheticTestLoader {
    fn prepare(
        &self,
        id: &str,
        target: &ModelTarget,
        _hw: &HostHardwareProfile,
    ) -> Result<PreparedModel, LifecycleError> {
        let should_fail = self
            .prepare_fail_targets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(id);
        if should_fail {
            return Err(LifecycleError::PrepareFailed {
                id: id.to_string(),
                detail: "injected CPU prepare failure".into(),
            });
        }
        Ok(PreparedModel {
            id: id.to_string(),
            target: target.clone(),
            resolved_target: None,
            resolved_draft: None,
        })
    }

    fn load(
        &self,
        prepared: PreparedModel,
        hw: &HostHardwareProfile,
    ) -> Result<ActiveModel, LifecycleError> {
        if !self.load_delay.is_zero() {
            std::thread::sleep(self.load_delay);
        }
        let should_fail = self
            .load_fail_targets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&prepared.id);
        if should_fail {
            return Err(LifecycleError::LoadFailed {
                id: prepared.id,
                detail: "injected GPU load failure".into(),
            });
        }
        let base_target = match &prepared.target {
            ModelTarget::WithDraft { target, .. } => target.as_ref(),
            other => other,
        };
        let arch = match base_target {
            ModelTarget::Synthetic(a) => *a,
            ModelTarget::Path(_) | ModelTarget::Hf(_) | ModelTarget::WithDraft { .. } => {
                ArchitectureKind::DenseTransformer
            }
        };
        let loaded = LoadedModel::synthetic_tiny(arch, hw).map_err(|e| LifecycleError::LoadFailed {
            id: prepared.id.clone(),
            detail: e.to_string(),
        })?;
        ActiveModel::from_loaded(prepared.id, prepared.target, loaded)
    }
}

struct LifecycleCore {
    state: SupervisorState,
    active_count: usize,
    active_model: Option<Arc<ActiveModel>>,
    last_spec: Option<(String, ModelTarget)>,
    last_activity: Instant,
    last_error: Option<String>,
    stage_history: Vec<SwitchStage>,
}

struct SupervisorInner {
    core: Mutex<LifecycleCore>,
    drain_notify: Notify,
    state_notify: Notify,
    op_gate: AsyncMutex<()>,
    loader: Arc<dyn EngineSlot>,
    hw: HostHardwareProfile,
}

#[derive(Clone)]
pub struct UsageTracker {
    inner: Arc<SupervisorInner>,
}

impl UsageTracker {
    pub fn active_count(&self) -> usize {
        self.inner
            .core
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .active_count
    }

    pub fn state(&self) -> SupervisorState {
        self.inner
            .core
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .state
    }
}

pub struct InUseGuard {
    inner: Arc<SupervisorInner>,
}

impl Drop for InUseGuard {
    fn drop(&mut self) {
        let remaining = {
            let mut guard = self
                .inner
                .core
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            guard.active_count = guard.active_count.saturating_sub(1);
            guard.last_activity = Instant::now();
            guard.active_count
        };
        if remaining == 0 {
            self.inner.drain_notify.notify_waiters();
        }
    }
}

/// Keeps the supervisor `InUseGuard` alive across streamed HTTP/SSE responses until EOF or drop.
pub struct CountedBody<S> {
    stream: Pin<Box<S>>,
    _guard: InUseGuard,
}

impl<S> CountedBody<S> {
    pub fn new(stream: S, guard: InUseGuard) -> Self {
        Self {
            stream: Box::pin(stream),
            _guard: guard,
        }
    }
}

impl<S: Stream> Stream for CountedBody<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.stream.as_mut().poll_next(cx)
    }
}

#[derive(Clone)]
pub struct ModelSupervisor {
    inner: Arc<SupervisorInner>,
}

impl ModelSupervisor {
    pub fn new_unloaded(
        loader: Arc<dyn EngineSlot>,
        hw: HostHardwareProfile,
        initial: Option<(String, ModelTarget)>,
    ) -> Self {
        Self {
            inner: Arc::new(SupervisorInner {
                core: Mutex::new(LifecycleCore {
                    state: SupervisorState::Unloaded,
                    active_count: 0,
                    active_model: None,
                    last_spec: initial,
                    last_activity: Instant::now(),
                    last_error: None,
                    stage_history: Vec::new(),
                }),
                drain_notify: Notify::new(),
                state_notify: Notify::new(),
                op_gate: AsyncMutex::new(()),
                loader,
                hw,
            }),
        }
    }

    pub async fn start_with(
        loader: Arc<dyn EngineSlot>,
        hw: HostHardwareProfile,
        id: String,
        target: ModelTarget,
    ) -> Result<Self, LifecycleError> {
        let sup = Self::new_unloaded(loader, hw, Some((id, target)));
        sup.ensure_loaded().await?;
        Ok(sup)
    }

    pub fn usage_tracker(&self) -> UsageTracker {
        UsageTracker {
            inner: Arc::clone(&self.inner),
        }
    }

    pub fn hardware(&self) -> &HostHardwareProfile {
        &self.inner.hw
    }

    pub fn state(&self) -> SupervisorState {
        self.inner
            .core
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .state
    }

    pub fn slot_metrics(&self) -> (usize, usize, bool) {
        let guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
        match guard.active_model.as_ref() {
            Some(m) => {
                let (active_slots, max_slots) = m.slot_counts();
                (active_slots, max_slots, true)
            }
            None => (0, 0, false),
        }
    }

    pub fn active_model_id(&self) -> Option<String> {
        let guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
        guard
            .active_model
            .as_ref()
            .map(|m| m.id.clone())
            .or_else(|| guard.last_spec.as_ref().map(|(id, _)| id.clone()))
    }

    pub fn last_error(&self) -> Option<String> {
        self.inner
            .core
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last_error
            .clone()
    }

    pub fn stage_history(&self) -> Vec<SwitchStage> {
        self.inner
            .core
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .stage_history
            .clone()
    }

    pub fn try_acquire_if_serving(&self) -> Option<(Arc<ActiveModel>, InUseGuard)> {
        let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
        if guard.state != SupervisorState::Serving {
            return None;
        }
        let model = guard.active_model.as_ref().map(Arc::clone)?;
        guard.active_count += 1;
        guard.last_activity = Instant::now();
        Some((
            model,
            InUseGuard {
                inner: Arc::clone(&self.inner),
            },
        ))
    }

    pub async fn acquire_for_request(&self) -> Result<(Arc<ActiveModel>, InUseGuard), LifecycleError> {
        loop {
            let need_reload = {
                let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                match guard.state {
                    SupervisorState::Serving => {
                        if let Some(model) = guard.active_model.as_ref().map(Arc::clone) {
                            guard.active_count += 1;
                            guard.last_activity = Instant::now();
                            return Ok((
                                model,
                                InUseGuard {
                                    inner: Arc::clone(&self.inner),
                                },
                            ));
                        }
                        true
                    }
                    SupervisorState::Unloaded => true,
                    SupervisorState::Failed => {
                        return Err(LifecycleError::Failed(
                            guard
                                .last_error
                                .clone()
                                .unwrap_or_else(|| "unknown failure".into()),
                        ));
                    }
                    SupervisorState::Switching
                    | SupervisorState::Unloading
                    | SupervisorState::Loading => false,
                }
            };

            if need_reload {
                self.ensure_loaded().await?;
            } else {
                self.inner.state_notify.notified().await;
            }
        }
    }

    pub async fn ensure_loaded(&self) -> Result<Arc<ActiveModel>, LifecycleError> {
        let _gate = self.inner.op_gate.lock().await;
        let spec = {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            if guard.state == SupervisorState::Serving
                && let Some(model) = guard.active_model.as_ref().map(Arc::clone)
            {
                return Ok(model);
            }
            let Some(spec) = guard.last_spec.clone() else {
                return Err(LifecycleError::NoModelConfigured);
            };
            guard.state = SupervisorState::Loading;
            guard.last_error = None;
            spec
        };
        self.inner.state_notify.notify_waiters();

        let (id, target) = spec;
        let loader = Arc::clone(&self.inner.loader);
        let hw = self.inner.hw.clone();
        let load_res = tokio::task::spawn_blocking(move || {
            let prep = loader.prepare(&id, &target, &hw)?;
            loader.load(prep, &hw)
        })
        .await
        .map_err(|e| LifecycleError::Join(e.to_string()))?;

        match load_res {
            Ok(active) => {
                let arc = Arc::new(active);
                let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                guard.active_model = Some(Arc::clone(&arc));
                guard.state = SupervisorState::Serving;
                guard.last_activity = Instant::now();
                guard.last_error = None;
                drop(guard);
                self.inner.state_notify.notify_waiters();
                Ok(arc)
            }
            Err(err) => {
                let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                guard.state = SupervisorState::Failed;
                guard.last_error = Some(err.to_string());
                drop(guard);
                self.inner.state_notify.notify_waiters();
                Err(err)
            }
        }
    }

    pub async fn reload(&self) -> Result<Arc<ActiveModel>, LifecycleError> {
        self.ensure_loaded().await
    }

    /// Attempts idle unload only when `Serving` and `active_count == 0` under one lock check.
    pub async fn try_idle_unload(&self, idle_after: Duration) -> Result<bool, LifecycleError> {
        if idle_after.is_zero() {
            return Ok(false);
        }
        let Ok(_gate) = self.inner.op_gate.try_lock() else {
            return Ok(false);
        };
        let old = {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            if guard.state != SupervisorState::Serving
                || guard.active_count > 0
                || guard.last_activity.elapsed() < idle_after
            {
                return Ok(false);
            }
            guard.state = SupervisorState::Unloading;
            guard.active_model.take()
        };
        self.inner.state_notify.notify_waiters();

        if let Some(model) = old {
            tokio::task::spawn_blocking(move || drop(model))
                .await
                .map_err(|e| LifecycleError::Join(e.to_string()))?;
        }
        {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.state = SupervisorState::Unloaded;
        }
        self.inner.state_notify.notify_waiters();
        Ok(true)
    }

    pub async fn unload(&self) -> Result<(), LifecycleError> {
        let _gate = self.inner.op_gate.lock().await;
        {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            if guard.state == SupervisorState::Unloaded && guard.active_model.is_none() {
                return Ok(());
            }
            guard.state = SupervisorState::Unloading;
        }
        self.inner.state_notify.notify_waiters();

        loop {
            let notified = self.inner.drain_notify.notified();
            let done = {
                let guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                guard.active_count == 0
            };
            if done {
                break;
            }
            notified.await;
        }

        let old = {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.active_model.take()
        };
        if let Some(model) = old {
            tokio::task::spawn_blocking(move || drop(model))
                .await
                .map_err(|e| LifecycleError::Join(e.to_string()))?;
        }

        {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.state = SupervisorState::Unloaded;
        }
        self.inner.state_notify.notify_waiters();
        Ok(())
    }

    /// 5-stage switch: Gate -> CPU Prepare -> Drain -> Teardown+Join -> Load (with rollback on error).
    pub async fn switch_model(
        &self,
        next_id: String,
        next_target: ModelTarget,
    ) -> Result<Arc<ActiveModel>, LifecycleError> {
        let _gate = self.inner.op_gate.lock().await;
        let prev_spec = {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.stage_history.clear();
            guard.stage_history.push(SwitchStage::Gate);
            guard.last_spec.clone()
        };

        // Stage 2: CPU Prepare runs before draining so active streams are not stalled on I/O.
        let prep_loader = Arc::clone(&self.inner.loader);
        let prep_hw = self.inner.hw.clone();
        let prep_id = next_id.clone();
        let prep_target = next_target.clone();
        let prepared = tokio::task::spawn_blocking(move || {
            prep_loader.prepare(&prep_id, &prep_target, &prep_hw)
        })
        .await
        .map_err(|e| LifecycleError::Join(e.to_string()))??;
        {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.stage_history.push(SwitchStage::CpuPrepare);
            guard.state = SupervisorState::Switching;
        }
        self.inner.state_notify.notify_waiters();

        // Stage 3: Drain active requests (`InUseGuard` / `CountedBody` streams).
        loop {
            let notified = self.inner.drain_notify.notified();
            let drained = {
                let guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                guard.active_count == 0
            };
            if drained {
                break;
            }
            notified.await;
        }
        {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.stage_history.push(SwitchStage::Drain);
        }

        // Stage 4: Teardown + Join previous model before allocating the replacement on device.
        let prev_model = {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.stage_history.push(SwitchStage::TeardownAndJoin);
            guard.active_model.take()
        };
        if let Some(old) = prev_model {
            tokio::task::spawn_blocking(move || drop(old))
                .await
                .map_err(|e| LifecycleError::Join(e.to_string()))?;
        }

        // Stage 5: Load new model; reload previous model if GPU allocation or load fails.
        {
            let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
            guard.stage_history.push(SwitchStage::Load);
        }
        let load_loader = Arc::clone(&self.inner.loader);
        let load_hw = self.inner.hw.clone();
        let load_res =
            tokio::task::spawn_blocking(move || load_loader.load(prepared, &load_hw))
                .await
                .map_err(|e| LifecycleError::Join(e.to_string()))?;

        match load_res {
            Ok(active) => {
                let arc = Arc::new(active);
                let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                guard.active_model = Some(Arc::clone(&arc));
                guard.last_spec = Some((next_id, next_target));
                guard.state = SupervisorState::Serving;
                guard.last_activity = Instant::now();
                guard.last_error = None;
                drop(guard);
                self.inner.state_notify.notify_waiters();
                Ok(arc)
            }
            Err(load_err) => {
                let err_detail = load_err.to_string();
                if let Some((prev_id, prev_target)) = prev_spec {
                    let fb_loader = Arc::clone(&self.inner.loader);
                    let fb_hw = self.inner.hw.clone();
                    let fb_id = prev_id.clone();
                    let fb_target = prev_target.clone();
                    let fb_res = tokio::task::spawn_blocking(move || {
                        let prep = fb_loader.prepare(&fb_id, &fb_target, &fb_hw)?;
                        fb_loader.load(prep, &fb_hw)
                    })
                    .await
                    .map_err(|e| LifecycleError::Join(e.to_string()))?;

                    if let Ok(restored) = fb_res {
                        let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                        guard.stage_history.push(SwitchStage::FallbackReload);
                        guard.active_model = Some(Arc::new(restored));
                        guard.last_spec = Some((prev_id.clone(), prev_target));
                        guard.state = SupervisorState::Serving;
                        guard.last_activity = Instant::now();
                        guard.last_error = Some(err_detail.clone());
                        drop(guard);
                        self.inner.state_notify.notify_waiters();
                        return Err(LifecycleError::SwitchedBackAfterLoadFailure {
                            next_id,
                            prev_id,
                            detail: err_detail,
                        });
                    }
                }
                let mut guard = self.inner.core.lock().unwrap_or_else(|p| p.into_inner());
                guard.state = SupervisorState::Failed;
                guard.last_error = Some(err_detail);
                drop(guard);
                self.inner.state_notify.notify_waiters();
                Err(load_err)
            }
        }
    }
}

pub fn spawn_idle_reaper(supervisor: ModelSupervisor, idle_after: Duration) {
    if idle_after.is_zero() {
        return;
    }
    let check_period = (idle_after / 4).clamp(Duration::from_millis(50), Duration::from_secs(5));
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(check_period);
        loop {
            ticker.tick().await;
            if let Err(err) = supervisor.try_idle_unload(idle_after).await {
                tracing::warn!(error = %err, "idle unload failed");
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::read_template_files;
    use std::fs;

    #[test]
    fn read_template_files_falls_back_to_tokenizer_compat() {
        let dir = std::env::temp_dir().join(format!(
            "athanor_lifecycle_tpl_{}",
            std::process::id()
        ));
        let compat = dir.join("tokenizer-compat");
        fs::create_dir_all(&compat).unwrap();
        fs::write(compat.join("chat_template.jinja"), "{{ compat_tpl }}").unwrap();
        fs::write(compat.join("tokenizer_config.json"), r#"{"chat_template":"c"}"#).unwrap();

        let (cfg, jinja) = read_template_files(Some(&dir));
        assert_eq!(cfg.as_deref(), Some(r#"{"chat_template":"c"}"#));
        assert_eq!(jinja.as_deref(), Some("{{ compat_tpl }}"));

        fs::write(dir.join("chat_template.jinja"), "{{ root_tpl }}").unwrap();
        fs::write(dir.join("tokenizer_config.json"), r#"{"chat_template":"r"}"#).unwrap();
        let (cfg2, jinja2) = read_template_files(Some(&dir));
        assert_eq!(cfg2.as_deref(), Some(r#"{"chat_template":"r"}"#));
        assert_eq!(jinja2.as_deref(), Some("{{ root_tpl }}"));

        let _ = fs::remove_dir_all(&dir); // ignore: best-effort cleanup of temp test dir
    }
}
