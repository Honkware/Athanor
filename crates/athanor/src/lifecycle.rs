use athanor_ir::model::{ArchitectureKind, ModelConfig};
use athanor_ir::vram::{HostHardwareProfile, VramPlan, load_config_from_dir};
use athanor_quant::Tokenizer;
use athanor_runtime::{LoadedModel, RuntimeError};
use athanor_verify::automaton::TokTrie;
use futures_util::Stream;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::PathBuf;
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
}

impl ModelTarget {
    pub fn parse(spec: &str, force_synthetic: bool) -> Self {
        match spec.trim() {
            "synthetic" | "synthetic:dense" => Self::Synthetic(ArchitectureKind::DenseTransformer),
            "synthetic:moe" => Self::Synthetic(ArchitectureKind::MixtureOfExperts),
            "synthetic:hybrid" | "synthetic:gdn" => {
                Self::Synthetic(ArchitectureKind::HybridAttentionGdn)
            }
            _ if force_synthetic => Self::Synthetic(ArchitectureKind::DenseTransformer),
            other => Self::Path(PathBuf::from(other)),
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
    pub config: ModelConfig,
    pub vram_plan: VramPlan,
    pub trie: Arc<TokTrie>,
    slot_pool: Mutex<Vec<u32>>,
    slot_cv: Condvar,
}

impl ActiveModel {
    pub fn from_loaded(id: String, target: ModelTarget, loaded: LoadedModel) -> Result<Self, LifecycleError> {
        let config = loaded.config().clone();
        let vram_plan = loaded.vram_plan().clone();
        let trie = build_tok_trie(loaded.tokenizer(), &config.eos_token_ids)?;
        let max_slots = if loaded.is_qwen4() {
            1
        } else {
            vram_plan.max_concurrent_slots.clamp(1, 32)
        };
        let free_slots: Vec<u32> = (0..max_slots).rev().collect();
        Ok(Self {
            id,
            target,
            model: Mutex::new(loaded),
            config,
            vram_plan,
            trie,
            slot_pool: Mutex::new(free_slots),
            slot_cv: Condvar::new(),
        })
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

#[derive(Clone, Debug, Default)]
pub struct LiveModelLoader {
    pub qwen4_opts: athanor_runtime::qwen4::Qwen4Options,
}

impl LiveModelLoader {
    pub fn with_qwen4_options(qwen4_opts: athanor_runtime::qwen4::Qwen4Options) -> Self {
        Self { qwen4_opts }
    }
}

impl EngineSlot for LiveModelLoader {
    fn prepare(
        &self,
        id: &str,
        target: &ModelTarget,
        _hw: &HostHardwareProfile,
    ) -> Result<PreparedModel, LifecycleError> {
        if let ModelTarget::Path(path) = target {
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
        }
        Ok(PreparedModel {
            id: id.to_string(),
            target: target.clone(),
        })
    }

    fn load(
        &self,
        prepared: PreparedModel,
        hw: &HostHardwareProfile,
    ) -> Result<ActiveModel, LifecycleError> {
        let loaded = match &prepared.target {
            ModelTarget::Path(path) if crate::qwen4_cli::is_qwen4_model_dir(path) => {
                LoadedModel::open_qwen4(path, self.qwen4_opts.clone(), hw)
            }
            ModelTarget::Path(path) => LoadedModel::open_path(path, hw),
            ModelTarget::Synthetic(arch) => LoadedModel::synthetic_tiny(*arch, hw),
        }
        .map_err(|e| LifecycleError::LoadFailed {
            id: prepared.id.clone(),
            detail: e.to_string(),
        })?;
        ActiveModel::from_loaded(prepared.id, prepared.target, loaded)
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
        let arch = match prepared.target {
            ModelTarget::Synthetic(a) => a,
            ModelTarget::Path(_) => ArchitectureKind::DenseTransformer,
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
