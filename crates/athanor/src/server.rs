use crate::chat_template::{ChatMessage, ChatRenderOptions, render_chat_prompt, stop_strings};
use crate::lifecycle::{
    ActiveModel, CountedBody, LifecycleError, ModelSupervisor, ModelTarget,
};
use crate::metrics::{ServerMetrics, apply_cors_headers, check_api_key};
use crate::tool_stream::{
    ToolStreamEmitter, ToolStreamEvent, Utf8ChunkDecoder, build_tool_choice_schema,
};
use athanor_quant::Tokenizer;
use athanor_runtime::loop_guard::{
    GuardAction, LoopEvent, LoopGuard, LoopGuardConfig, prompt_opens_thinking,
};
use athanor_runtime::sampling::{SamplingParams, sample_logits_with_bias};
use athanor_runtime::speculative::generate_speculative_stream_deferred;
use athanor_sched::spec::SplitMix64;
use athanor_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask};
use axum::Router;
use axum::body::Body;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Json, State};
use axum::http::header::{HeaderName, HeaderValue, ORIGIN};
use axum::http::{Method, Request, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

pub const DEFAULT_MAX_WS_ACTIVE_RESPONSES: usize = 16;
pub const DEFAULT_MAX_WS_STREAM_SLOTS: usize = 32;
const LOOP_EVENT_HEADER: HeaderName = HeaderName::from_static("x-athanor-loop-event");

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub ws_idle_timeout: Duration,
    pub idle_unload_after: Duration,
    pub max_ws_active_responses: usize,
    pub max_ws_stream_slots: usize,
    pub api_key: Option<String>,
    pub cors_enabled: bool,
    pub cors_origins: Vec<String>,
    pub default_loop_guard: bool,
    pub default_thinking_budget: Option<usize>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            ws_idle_timeout: Duration::from_secs(300),
            idle_unload_after: Duration::ZERO,
            max_ws_active_responses: DEFAULT_MAX_WS_ACTIVE_RESPONSES,
            max_ws_stream_slots: DEFAULT_MAX_WS_STREAM_SLOTS,
            api_key: None,
            cors_enabled: false,
            cors_origins: Vec::new(),
            default_loop_guard: true,
            default_thinking_budget: None,
        }
    }
}

#[derive(Default)]
pub struct ResponseHistory {
    order: VecDeque<String>,
    entries: HashMap<String, String>,
}

impl ResponseHistory {
    pub fn insert(&mut self, id: String, transcript: String) {
        if let Some(existing) = self.entries.get_mut(&id) {
            *existing = transcript;
            return;
        }
        if self.order.len() >= 256
            && let Some(oldest) = self.order.pop_front()
        {
            self.entries.remove(&oldest);
        }
        self.order.push_back(id.clone());
        self.entries.insert(id, transcript);
    }

    pub fn get(&self, id: &str) -> Option<&str> {
        self.entries.get(id).map(String::as_str)
    }
}

#[derive(Clone)]
pub struct AppState {
    pub supervisor: ModelSupervisor,
    pub config: ServerConfig,
    pub responses: Arc<Mutex<ResponseHistory>>,
    pub req_counter: Arc<AtomicU64>,
    pub metrics: Arc<ServerMetrics>,
}

impl AppState {
    pub fn new(supervisor: ModelSupervisor, config: ServerConfig) -> Self {
        Self {
            supervisor,
            config,
            responses: Arc::new(Mutex::new(ResponseHistory::default())),
            req_counter: Arc::new(AtomicU64::new(1)),
            metrics: Arc::new(ServerMetrics::new()),
        }
    }

    fn next_id(&self, prefix: &str) -> String {
        let n = self.req_counter.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}_{n}")
    }
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/models", get(list_models_handler))
        .route("/v1/models/switch", post(switch_model_handler))
        .route("/v1/models/unload", post(unload_model_handler))
        .route("/v1/models/reload", post(reload_model_handler))
        .route("/v1/chat/completions", post(openai_chat_completions))
        .route("/v1/completions", post(openai_completions))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .route("/v1/responses", get(ws_responses_handler))
        .layer(middleware::from_fn_with_state(state.clone(), auth_and_cors_middleware))
        .with_state(state)
}

async fn auth_and_cors_middleware(
    State(state): State<AppState>,
    req: Request<Body>,
    next: Next,
) -> Response {
    let origin = req
        .headers()
        .get(ORIGIN)
        .and_then(|v| v.to_str().ok())
        .map(ToString::to_string);
    let path = req.uri().path().to_string();
    let cors_wildcard = ["*".to_string()];
    let allowed_origins: &[String] = if state.config.cors_origins.is_empty() {
        &cors_wildcard
    } else {
        &state.config.cors_origins
    };

    if state.config.cors_enabled && req.method() == Method::OPTIONS {
        let mut resp = StatusCode::NO_CONTENT.into_response();
        apply_cors_headers(origin.as_deref(), allowed_origins, resp.headers_mut());
        return resp;
    }

    let requires_auth = path != "/health" && (path.starts_with("/v1/") || path == "/metrics");
    if requires_auth
        && let Some(expected) = state.config.api_key.as_deref().filter(|k| !k.is_empty())
        && !check_api_key(req.headers(), expected)
    {
        let mut resp = if path.starts_with("/v1/messages") {
            anthropic_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "invalid or missing API key".to_string(),
            )
        } else {
            json_error(
                StatusCode::UNAUTHORIZED,
                "authentication_error",
                "invalid or missing API key".to_string(),
            )
        };
        if state.config.cors_enabled {
            apply_cors_headers(origin.as_deref(), allowed_origins, resp.headers_mut());
        }
        return resp;
    }

    let mut resp = next.run(req).await;
    if state.config.cors_enabled {
        apply_cors_headers(origin.as_deref(), allowed_origins, resp.headers_mut());
    }
    resp
}

pub async fn serve_listener(
    listener: tokio::net::TcpListener,
    state: AppState,
) -> anyhow::Result<()> {
    crate::lifecycle::spawn_idle_reaper(
        state.supervisor.clone(),
        state.config.idle_unload_after,
    );
    let router = build_router(state);
    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await; // ignore: ctrl_c exits cleanly if signal setup unavailable.
        })
        .await?;
    Ok(())
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn json_error(status: StatusCode, err_type: &str, message: String) -> Response {
    (
        status,
        Json(json!({
            "error": {
                "type": err_type,
                "message": message,
            }
        })),
    )
        .into_response()
}

fn anthropic_error(status: StatusCode, err_type: &str, message: String) -> Response {
    (
        status,
        Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message,
            }
        })),
    )
        .into_response()
}

fn lifecycle_err_response(err: LifecycleError, anthropic_fmt: bool) -> Response {
    let status = match &err {
        LifecycleError::NoModelConfigured | LifecycleError::PrepareFailed { .. } => {
            StatusCode::BAD_REQUEST
        }
        LifecycleError::SwitchedBackAfterLoadFailure { .. } => StatusCode::CONFLICT,
        _ => StatusCode::SERVICE_UNAVAILABLE,
    };
    if anthropic_fmt {
        anthropic_error(status, "api_error", err.to_string())
    } else {
        json_error(status, "server_error", err.to_string())
    }
}

struct MetricsRequestGuard {
    metrics: Arc<ServerMetrics>,
    failed: bool,
}

impl MetricsRequestGuard {
    fn start(metrics: &Arc<ServerMetrics>) -> Self {
        metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        metrics.active_requests.fetch_add(1, Ordering::Relaxed);
        Self {
            metrics: Arc::clone(metrics),
            failed: false,
        }
    }

    fn mark_error(&mut self) {
        if !self.failed {
            self.failed = true;
            self.metrics.requests_errors.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Drop for MetricsRequestGuard {
    fn drop(&mut self) {
        self.metrics.active_requests.fetch_sub(1, Ordering::Relaxed);
    }
}

async fn health_handler(State(state): State<AppState>) -> Response {
    let sup_state = state.supervisor.state();
    let tracker = state.supervisor.usage_tracker();
    let status_code = if matches!(sup_state, crate::lifecycle::SupervisorState::Failed) {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::OK
    };
    (
        status_code,
        Json(json!({
            "status": if status_code == StatusCode::OK { "ok" } else { "error" },
            "state": sup_state,
            "model": state.supervisor.active_model_id(),
            "active_requests": tracker.active_count(),
            "last_error": state.supervisor.last_error(),
        })),
    )
        .into_response()
}

async fn metrics_handler(State(state): State<AppState>) -> Response {
    let (active_slots, max_slots, model_loaded) = state.supervisor.slot_metrics();
    let body = state
        .metrics
        .render_prometheus(active_slots, max_slots, model_loaded);
    (
        StatusCode::OK,
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

async fn list_models_handler(State(state): State<AppState>) -> impl IntoResponse {
    let id = state
        .supervisor
        .active_model_id()
        .unwrap_or_else(|| "athanor-unloaded".to_string());
    Json(json!({
        "object": "list",
        "data": [{
            "id": id,
            "object": "model",
            "created": unix_timestamp(),
            "owned_by": "athanor",
            "state": state.supervisor.state(),
        }]
    }))
}

#[derive(Deserialize)]
struct SwitchRequest {
    model: String,
    id: Option<String>,
    #[serde(default)]
    draft: Option<String>,
    #[serde(default)]
    synthetic: bool,
}

async fn switch_model_handler(
    State(state): State<AppState>,
    Json(req): Json<SwitchRequest>,
) -> Response {
    let target = ModelTarget::parse_with_draft(&req.model, req.draft.as_deref(), req.synthetic);
    let model_id = req.id.unwrap_or_else(|| target.display_id());
    match state.supervisor.switch_model(model_id.clone(), target).await {
        Ok(active) => (
            StatusCode::OK,
            Json(json!({
                "status": "serving",
                "model": active.id,
                "draft": active.draft_id,
                "stage_history": state.supervisor.stage_history(),
                "vram_plan": active.vram_plan,
            })),
        )
            .into_response(),
        Err(err) => {
            let status = match &err {
                LifecycleError::PrepareFailed { .. } => StatusCode::BAD_REQUEST,
                _ => StatusCode::INTERNAL_SERVER_ERROR,
            };
            (
                status,
                Json(json!({
                    "error": err.to_string(),
                    "state": state.supervisor.state(),
                    "active_model": state.supervisor.active_model_id(),
                    "stage_history": state.supervisor.stage_history(),
                })),
            )
                .into_response()
        }
    }
}

async fn unload_model_handler(State(state): State<AppState>) -> Response {
    match state.supervisor.unload().await {
        Ok(()) => (
            StatusCode::OK,
            Json(json!({
                "status": "unloaded",
                "state": state.supervisor.state(),
            })),
        )
            .into_response(),
        Err(err) => lifecycle_err_response(err, false),
    }
}

async fn reload_model_handler(State(state): State<AppState>) -> Response {
    match state.supervisor.reload().await {
        Ok(active) => (
            StatusCode::OK,
            Json(json!({
                "status": "serving",
                "model": active.id,
                "state": state.supervisor.state(),
            })),
        )
            .into_response(),
        Err(err) => lifecycle_err_response(err, false),
    }
}

#[derive(Clone, Debug, Deserialize)]
struct ChatMessageInput {
    role: String,
    #[serde(default)]
    content: Value,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum StringOrVec {
    One(String),
    Many(Vec<String>),
}

impl StringOrVec {
    fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
struct ChatResponseFormat {
    #[serde(rename = "type")]
    kind: String,
    json_schema: Option<ChatJsonSchemaSpec>,
}

#[derive(Clone, Debug, Deserialize)]
struct ChatJsonSchemaSpec {
    #[allow(dead_code)]
    name: Option<String>,
    schema: Option<Value>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct AnthropicThinkingSpec {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    budget_tokens: Option<usize>,
}

#[derive(Clone, Copy, Debug, Default)]
struct SamplingOverrides {
    top_p: Option<f32>,
    top_k: Option<usize>,
    seed: Option<u64>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    min_p: Option<f32>,
    dry_multiplier: Option<f32>,
    dry_base: Option<f32>,
    dry_allowed_length: Option<usize>,
    dry_count_multiplier: Option<f32>,
    dry_count_base: Option<f32>,
    dry_count_allowed: Option<usize>,
    dry_count_min_match: Option<usize>,
    dry_penalty_last_n: Option<usize>,
}

impl SamplingOverrides {
    fn into_params(self, temperature: f32) -> SamplingParams {
        let mut params = SamplingParams::interactive_default();
        params.temperature = temperature;
        if let Some(v) = self.top_k {
            params.top_k = v;
        }
        if let Some(v) = self.top_p {
            params.top_p = v;
        }
        if let Some(v) = self.seed {
            params.seed = v;
        }
        if let Some(v) = self.repetition_penalty {
            params.repetition_penalty = v;
        }
        if let Some(v) = self.presence_penalty {
            params.presence_penalty = v;
        }
        if let Some(v) = self.frequency_penalty {
            params.frequency_penalty = v;
        }
        if let Some(v) = self.min_p {
            params.min_p = v;
        }
        if let Some(v) = self.dry_multiplier {
            params.dry_multiplier = v;
        }
        if let Some(v) = self.dry_base {
            params.dry_base = v;
        }
        if let Some(v) = self.dry_allowed_length {
            params.dry_allowed_length = v;
        }
        if let Some(v) = self.dry_count_multiplier {
            params.dry_count_multiplier = v;
        }
        if let Some(v) = self.dry_count_base {
            params.dry_count_base = v;
        }
        if let Some(v) = self.dry_count_allowed {
            params.dry_count_allowed = v;
        }
        if let Some(v) = self.dry_count_min_match {
            params.dry_count_min_match = v;
        }
        if let Some(v) = self.dry_penalty_last_n {
            params.dry_penalty_last_n = v;
        }
        params
    }
}

#[derive(Clone, Debug, Deserialize)]
struct ChatCompletionRequest {
    model: Option<String>,
    messages: Vec<ChatMessageInput>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    max_completion_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    dry_multiplier: Option<f32>,
    #[serde(default)]
    dry_base: Option<f32>,
    #[serde(default)]
    dry_allowed_length: Option<usize>,
    #[serde(default)]
    dry_count_multiplier: Option<f32>,
    #[serde(default)]
    dry_count_base: Option<f32>,
    #[serde(default)]
    dry_count_allowed: Option<usize>,
    #[serde(default)]
    dry_count_min_match: Option<usize>,
    #[serde(default)]
    dry_penalty_last_n: Option<usize>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<StringOrVec>,
    #[serde(default)]
    response_format: Option<ChatResponseFormat>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: Option<Value>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    loop_guard: Option<bool>,
}

#[derive(Clone, Debug, Deserialize)]
struct CompletionRequest {
    model: Option<String>,
    prompt: StringOrVec,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    dry_multiplier: Option<f32>,
    #[serde(default)]
    dry_base: Option<f32>,
    #[serde(default)]
    dry_allowed_length: Option<usize>,
    #[serde(default)]
    dry_count_multiplier: Option<f32>,
    #[serde(default)]
    dry_count_base: Option<f32>,
    #[serde(default)]
    dry_count_allowed: Option<usize>,
    #[serde(default)]
    dry_count_min_match: Option<usize>,
    #[serde(default)]
    dry_penalty_last_n: Option<usize>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<StringOrVec>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    loop_guard: Option<bool>,
}

#[derive(Clone, Debug, Deserialize)]
struct AnthropicMessageInput {
    role: String,
    content: Value,
}

#[derive(Clone, Debug, Deserialize)]
struct AnthropicMessagesRequest {
    model: Option<String>,
    max_tokens: u32,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<AnthropicMessageInput>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    dry_multiplier: Option<f32>,
    #[serde(default)]
    dry_base: Option<f32>,
    #[serde(default)]
    dry_allowed_length: Option<usize>,
    #[serde(default)]
    dry_count_multiplier: Option<f32>,
    #[serde(default)]
    dry_count_base: Option<f32>,
    #[serde(default)]
    dry_count_allowed: Option<usize>,
    #[serde(default)]
    dry_count_min_match: Option<usize>,
    #[serde(default)]
    dry_penalty_last_n: Option<usize>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    thinking: Option<AnthropicThinkingSpec>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    loop_guard: Option<bool>,
}

#[derive(Clone, Debug, Deserialize)]
struct AnthropicCountTokensRequest {
    #[allow(dead_code)]
    model: Option<String>,
    #[serde(default)]
    system: Option<Value>,
    messages: Vec<AnthropicMessageInput>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    thinking: Option<AnthropicThinkingSpec>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ToolChoiceMode {
    Auto,
    None,
    Required,
    Named(String),
}

fn parse_tool_choice(raw: Option<&Value>, anthropic_style: bool) -> Result<ToolChoiceMode, String> {
    let Some(val) = raw else {
        return Ok(ToolChoiceMode::Auto);
    };
    match val {
        Value::Null => Ok(ToolChoiceMode::Auto),
        Value::String(s) => match s.as_str() {
            "auto" => Ok(ToolChoiceMode::Auto),
            "none" => Ok(ToolChoiceMode::None),
            "required" => Ok(ToolChoiceMode::Required),
            "any" if anthropic_style => Ok(ToolChoiceMode::Required),
            other => Err(format!("unsupported tool_choice {other:?}")),
        },
        Value::Object(map) => {
            let kind = map.get("type").and_then(Value::as_str);
            match kind {
                Some("auto") => Ok(ToolChoiceMode::Auto),
                Some("none") => Ok(ToolChoiceMode::None),
                Some("any") | Some("required") => Ok(ToolChoiceMode::Required),
                Some("tool") => {
                    let name = map
                        .get("name")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| "tool_choice.name is required for type=\"tool\"".to_string())?;
                    Ok(ToolChoiceMode::Named(name.to_string()))
                }
                Some("function") => {
                    let name = map
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .or_else(|| map.get("name").and_then(Value::as_str))
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            "tool_choice.function.name is required for type=\"function\"".to_string()
                        })?;
                    Ok(ToolChoiceMode::Named(name.to_string()))
                }
                Some(other) => Err(format!("unsupported tool_choice.type {other:?}")),
                None => {
                    if let Some(name) = map.get("name").and_then(Value::as_str)
                        && !name.is_empty()
                    {
                        Ok(ToolChoiceMode::Named(name.to_string()))
                    } else {
                        Err("tool_choice object missing \"type\"".to_string())
                    }
                }
            }
        }
        _ => Err("tool_choice must be a string or object".to_string()),
    }
}

fn extract_text_from_value(val: &Value) -> String {
    match val {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut out = String::new();
            for part in parts {
                if let Some(txt) = part.get("text").and_then(Value::as_str) {
                    out.push_str(txt);
                } else if let Some(txt) = part.get("content").and_then(Value::as_str) {
                    out.push_str(txt);
                } else if part.get("type").and_then(Value::as_str) == Some("tool_use")
                    && let Some(name) = part.get("name").and_then(Value::as_str)
                {
                    let args = part
                        .get("input")
                        .map(|v| v.to_string())
                        .unwrap_or_else(|| "{}".into());
                    out.push_str(&format!("<tool_call><function={name}>{args}</function></tool_call>"));
                }
            }
            out
        }
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn format_openai_prompt(
    active: &ActiveModel,
    messages: &[ChatMessageInput],
    tools: Option<&[Value]>,
    enable_thinking: Option<bool>,
) -> String {
    let chat_msgs: Vec<ChatMessage> = messages
        .iter()
        .map(|msg| ChatMessage {
            role: msg.role.clone(),
            content: extract_text_from_value(&msg.content),
        })
        .collect();
    render_chat_prompt(
        &active.chat_template,
        &chat_msgs,
        &ChatRenderOptions {
            tools,
            enable_thinking,
            add_generation_prompt: true,
        },
    )
}

fn format_anthropic_prompt(
    active: &ActiveModel,
    system: Option<&Value>,
    messages: &[AnthropicMessageInput],
    tools: Option<&[Value]>,
    enable_thinking: Option<bool>,
) -> String {
    let mut chat_msgs = Vec::with_capacity(messages.len() + 1);
    if let Some(sys) = system {
        let sys_text = extract_text_from_value(sys);
        if !sys_text.is_empty() {
            chat_msgs.push(ChatMessage {
                role: "system".to_string(),
                content: sys_text,
            });
        }
    }
    for msg in messages {
        chat_msgs.push(ChatMessage {
            role: msg.role.clone(),
            content: extract_text_from_value(&msg.content),
        });
    }
    render_chat_prompt(
        &active.chat_template,
        &chat_msgs,
        &ChatRenderOptions {
            tools,
            enable_thinking,
            add_generation_prompt: true,
        },
    )
}

fn extract_schema_json(rf: Option<&ChatResponseFormat>) -> Result<Option<String>, String> {
    let Some(spec) = rf else {
        return Ok(None);
    };
    match spec.kind.as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some("{\"type\":\"object\"}".to_string())),
        "json_schema" => {
            let schema_val = spec
                .json_schema
                .as_ref()
                .and_then(|s| s.schema.as_ref())
                .ok_or_else(|| "response_format.json_schema.schema is required".to_string())?;
            Ok(Some(schema_val.to_string()))
        }
        other => Err(format!("unsupported response_format.type {other:?}")),
    }
}

fn push_piece_with_stops(
    generated: &mut String,
    piece: &str,
    stop_sequences: &[String],
    on_piece: &mut impl FnMut(&str) -> bool,
) -> Option<StopReason> {
    if piece.is_empty() {
        return None;
    }
    let prev_len = generated.len();
    generated.push_str(piece);
    let mut earliest: Option<usize> = None;
    for s in stop_sequences {
        if s.is_empty() {
            continue;
        }
        let mut from = prev_len.saturating_sub(s.len().saturating_sub(1));
        while !generated.is_char_boundary(from) {
            from -= 1;
        }
        if let Some(rel) = generated[from..].find(s.as_str()) {
            let abs = from + rel;
            earliest = Some(earliest.map_or(abs, |cur| cur.min(abs)));
        }
    }
    if let Some(cut) = earliest {
        if cut > prev_len && !on_piece(&generated[prev_len..cut]) {
            generated.truncate(cut);
            return Some(StopReason::Cancelled);
        }
        generated.truncate(cut);
        return Some(StopReason::StopSequence);
    }
    if !on_piece(piece) {
        return Some(StopReason::Cancelled);
    }
    None
}

fn decode_token_piece(tok: &Tokenizer, id: u32, utf8: &mut Utf8ChunkDecoder) -> String {
    if tok.bos_id() == Some(id) || tok.eos_id() == Some(id) {
        return String::new();
    }
    match tok.token_bytes(id) {
        Some(bytes) => {
            if bytes.is_ascii() && tok.decode(&[id]).is_empty() {
                String::new()
            } else {
                utf8.push(bytes)
            }
        }
        None => tok.decode(&[id]),
    }
}

struct SequenceLease {
    active: Arc<ActiveModel>,
    slot: u32,
}

impl Drop for SequenceLease {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.active.model.try_lock() {
            let _ = guard.reset_sequence(self.slot); // ignore: best-effort slot reset on drop.
            self.active.return_slot(self.slot);
        } else {
            let active = Arc::clone(&self.active);
            let slot = self.slot;
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn_blocking(move || {
                    {
                        let mut guard = active.model.lock().unwrap_or_else(|p| p.into_inner());
                        let _ = guard.reset_sequence(slot); // ignore: best-effort slot reset on drop.
                    }
                    active.return_slot(slot);
                });
            } else {
                self.active.return_slot(self.slot);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StopReason {
    Eos,
    Length,
    StopSequence,
    Cancelled,
    RepetitionDetected,
}

struct GenerationRequestCfg<'a> {
    prompt_tokens: &'a [u32],
    max_new_tokens: u32,
    temperature: f32,
    sampling: SamplingOverrides,
    stop_sequences: &'a [String],
    schema_json: Option<&'a str>,
    defer_schema_until_answer: bool,
    loop_guard_enabled: bool,
    thinking_budget: Option<usize>,
    starts_in_thinking: bool,
    cancel: Option<&'a AtomicBool>,
}

struct GenerationOutcome {
    text: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    stop_reason: StopReason,
    ttft_ms: f64,
    drafted_tokens: usize,
    accepted_tokens: usize,
    loop_events: Vec<LoopEvent>,
    loop_event_header: Option<&'static str>,
}

fn record_outcome_metrics(metrics: &ServerMetrics, out: &GenerationOutcome) {
    metrics
        .prompt_tokens_total
        .fetch_add(out.prompt_tokens as u64, Ordering::Relaxed);
    metrics
        .completion_tokens_total
        .fetch_add(out.completion_tokens as u64, Ordering::Relaxed);
    metrics.observe_ttft_ms(out.ttft_ms);
    if out.drafted_tokens > 0 {
        metrics
            .speculative_drafted_total
            .fetch_add(out.drafted_tokens as u64, Ordering::Relaxed);
    }
    if out.accepted_tokens > 0 {
        metrics
            .speculative_accepted_total
            .fetch_add(out.accepted_tokens as u64, Ordering::Relaxed);
    }
    for &ev in &out.loop_events {
        match ev {
            LoopEvent::ThinkingLoopBroken => {
                metrics
                    .loop_thinking_broken_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            LoopEvent::ThinkingBudgetReached => {
                metrics
                    .loop_thinking_budget_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            LoopEvent::RepetitionDetected => {
                metrics
                    .loop_repetition_stop_total
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

fn attach_loop_event_header(resp: &mut Response, header_val: Option<&'static str>) {
    if let Some(val) = header_val {
        resp.headers_mut()
            .insert(LOOP_EVENT_HEADER, HeaderValue::from_static(val));
    }
}

struct ToolFeed {
    emitter: ToolStreamEmitter,
    inject_on_brace: bool,
    in_thinking: bool,
    close_tag: String,
    think_tail: String,
    ws_buf: String,
    decided: bool,
}

impl ToolFeed {
    fn new(
        active: &ActiveModel,
        starts_in_thinking: bool,
        tools_enabled: bool,
        inject_on_brace: bool,
    ) -> Self {
        let mut emitter = if starts_in_thinking {
            ToolStreamEmitter::new_in_thinking(
                &active.thinking_tags.open_text,
                &active.thinking_tags.close_text,
            )
        } else {
            ToolStreamEmitter::with_thinking_tags(
                &active.thinking_tags.open_text,
                &active.thinking_tags.close_text,
            )
        };
        emitter.set_tools_enabled(tools_enabled);
        Self {
            emitter,
            inject_on_brace,
            in_thinking: starts_in_thinking && !active.thinking_tags.close_text.is_empty(),
            close_tag: active.thinking_tags.close_text.clone(),
            think_tail: String::new(),
            ws_buf: String::new(),
            decided: !inject_on_brace,
        }
    }

    fn push_str(&mut self, piece: &str) -> Vec<ToolStreamEvent> {
        if piece.is_empty() {
            return Vec::new();
        }
        if !self.inject_on_brace || self.decided {
            return self.emitter.push_str(piece);
        }
        if self.in_thinking {
            let mut combined = String::with_capacity(self.think_tail.len() + piece.len());
            combined.push_str(&self.think_tail);
            combined.push_str(piece);
            if let Some(pos) = combined.find(&self.close_tag) {
                let split_at = pos + self.close_tag.len();
                let tail_consumed = self.think_tail.len();
                self.think_tail.clear();
                self.in_thinking = false;
                let mut evs = if split_at > tail_consumed {
                    self.emitter
                        .push_str(&combined[tail_consumed..split_at])
                } else {
                    Vec::new()
                };
                if split_at < combined.len() {
                    evs.extend(self.push_post_think(&combined[split_at..]));
                }
                return evs;
            }
            let keep = self.close_tag.len().saturating_sub(1);
            if combined.len() > keep {
                let mut cut = combined.len() - keep;
                while !combined.is_char_boundary(cut) {
                    cut += 1;
                }
                self.think_tail = combined[cut..].to_string();
            } else {
                self.think_tail = combined;
            }
            return self.emitter.push_str(piece);
        }
        self.push_post_think(piece)
    }

    fn push_post_think(&mut self, piece: &str) -> Vec<ToolStreamEvent> {
        self.ws_buf.push_str(piece);
        let Some(non_ws) = self
            .ws_buf
            .bytes()
            .position(|b| !matches!(b, b' ' | b'\n' | b'\r' | b'\t'))
        else {
            return Vec::new();
        };
        self.decided = true;
        let first_b = self.ws_buf.as_bytes()[non_ws];
        let rest = std::mem::take(&mut self.ws_buf);
        if first_b == b'{' {
            let mut wrapped = String::with_capacity("<tool_call>".len() + rest.len());
            wrapped.push_str("<tool_call>");
            wrapped.push_str(&rest);
            self.emitter.push_str(&wrapped)
        } else {
            self.emitter.push_str(&rest)
        }
    }

    fn finish(mut self) -> (Vec<ToolStreamEvent>, Vec<crate::tool_stream::ParsedToolCall>) {
        let mut evs = if !self.ws_buf.is_empty() {
            self.emitter.push_str(&std::mem::take(&mut self.ws_buf))
        } else {
            Vec::new()
        };
        evs.extend(self.emitter.finish());
        (evs, self.emitter.into_completed_calls())
    }
}

fn run_generation_sync(
    active: &Arc<ActiveModel>,
    req_cfg: &GenerationRequestCfg<'_>,
    mut on_piece: impl FnMut(&str) -> bool,
) -> Result<GenerationOutcome, String> {
    let mut automaton = if let Some(schema) = req_cfg.schema_json {
        Some(
            JsonSchemaAutomaton::new(schema, Arc::clone(&active.trie))
                .map_err(|e| format!("invalid json schema: {e}"))?,
        )
    } else {
        None
    };

    let guard_cfg = LoopGuardConfig {
        enabled: req_cfg.loop_guard_enabled,
        thinking_budget: req_cfg.thinking_budget,
        ..LoopGuardConfig::default()
    };
    let use_guard = req_cfg.loop_guard_enabled || req_cfg.defer_schema_until_answer;
    let mut guard = use_guard.then(|| {
        LoopGuard::new(
            guard_cfg,
            active.thinking_tags.clone(),
            req_cfg.starts_in_thinking,
        )
    });

    let slot = active.checkout_slot();
    let _lease = SequenceLease {
        active: Arc::clone(active),
        slot,
    };

    let effective_prompt: Vec<u32> = if req_cfg.prompt_tokens.is_empty() {
        vec![active.config.bos_token_id.unwrap_or(0)]
    } else {
        req_cfg.prompt_tokens.to_vec()
    };

    if req_cfg.max_new_tokens == 0 {
        let loop_events = guard.as_ref().map(|g| g.events().to_vec()).unwrap_or_default();
        let loop_event_header = guard.as_ref().and_then(LoopGuard::primary_event_header);
        return Ok(GenerationOutcome {
            text: String::new(),
            prompt_tokens: req_cfg.prompt_tokens.len(),
            completion_tokens: 0,
            stop_reason: StopReason::Length,
            ttft_ms: 0.0,
            drafted_tokens: 0,
            accepted_tokens: 0,
            loop_events,
            loop_event_header,
        });
    }

    let sampling_params = req_cfg.sampling.into_params(req_cfg.temperature);
    let mut utf8 = Utf8ChunkDecoder::default();
    let mut generated = String::new();
    let mut completion_tokens = 0usize;
    let mut stop_reason = StopReason::Length;

    if let Some(ref draft_mutex) = active.draft_model {
        let bos_id = active.config.bos_token_id;
        let (spec_stats, local_stop) = {
            let mut target_model = active.model.lock().unwrap_or_else(|p| p.into_inner());
            let mut draft_model = draft_mutex.lock().unwrap_or_else(|p| p.into_inner());
            let mut local_stop = StopReason::Length;
            let (_toks, stats) = generate_speculative_stream_deferred(
                &mut target_model,
                &mut draft_model,
                slot,
                &effective_prompt,
                req_cfg.max_new_tokens as usize,
                4,
                &sampling_params,
                automaton.as_mut(),
                req_cfg.defer_schema_until_answer,
                guard.as_mut(),
                req_cfg.cancel,
                |tok| {
                    if req_cfg.cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                        local_stop = StopReason::Cancelled;
                        return false;
                    }
                    if active.trie.is_eos(tok) || active.config.eos_token_ids.contains(&tok) {
                        local_stop = StopReason::Eos;
                        return false;
                    }
                    completion_tokens += 1;
                    let piece = if bos_id == Some(tok) {
                        String::new()
                    } else if let Ok(bytes) = active.trie.token_bytes(tok) {
                        utf8.push(bytes)
                    } else {
                        String::new()
                    };
                    if let Some(reason) = push_piece_with_stops(
                        &mut generated,
                        &piece,
                        req_cfg.stop_sequences,
                        &mut on_piece,
                    ) {
                        local_stop = reason;
                        return false;
                    }
                    true
                },
            )
            .map_err(|e| e.to_string())?;
            (stats, local_stop)
        };
        stop_reason = if spec_stats.repetition_stopped {
            StopReason::RepetitionDetected
        } else if req_cfg.cancel.is_some_and(|c| c.load(Ordering::Acquire))
            && local_stop == StopReason::Length
        {
            StopReason::Cancelled
        } else {
            local_stop
        };
        let tail = utf8.finish();
        if !tail.is_empty() && stop_reason != StopReason::Cancelled {
            generated.push_str(&tail);
            let _ = on_piece(&tail); // ignore: downstream receiver may already have closed.
        }
        let loop_event_header = guard
            .as_ref()
            .and_then(LoopGuard::primary_event_header)
            .or_else(|| {
                if spec_stats.repetition_stopped {
                    Some(LoopEvent::RepetitionDetected.as_str())
                } else {
                    None
                }
            });
        return Ok(GenerationOutcome {
            text: generated,
            prompt_tokens: req_cfg.prompt_tokens.len(),
            completion_tokens,
            stop_reason,
            ttft_ms: spec_stats.ttft_ms,
            drafted_tokens: spec_stats.drafted_tokens,
            accepted_tokens: spec_stats.accepted_tokens,
            loop_events: spec_stats.events,
            loop_event_header,
        });
    }

    let (prefill_res, t_prefill_ms) = {
        let mut model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        if model.supports_gpu_stream() {
            let bos_id = active.config.bos_token_id;
            let res = model
                .try_generate_stream_with_guard(
                    slot,
                    &effective_prompt,
                    req_cfg.max_new_tokens as usize,
                    true,
                    &sampling_params,
                    automaton.as_mut(),
                    req_cfg.defer_schema_until_answer,
                    guard.as_mut(),
                    req_cfg.cancel,
                    |tok| {
                        if req_cfg.cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                            stop_reason = StopReason::Cancelled;
                            return false;
                        }
                        if active.trie.is_eos(tok) || active.config.eos_token_ids.contains(&tok) {
                            stop_reason = StopReason::Eos;
                            return false;
                        }
                        completion_tokens += 1;
                        let piece = if bos_id == Some(tok) {
                            String::new()
                        } else if let Ok(bytes) = active.trie.token_bytes(tok) {
                            utf8.push(bytes)
                        } else {
                            String::new()
                        };
                        if let Some(reason) = push_piece_with_stops(
                            &mut generated,
                            &piece,
                            req_cfg.stop_sequences,
                            &mut on_piece,
                        ) {
                            stop_reason = reason;
                            return false;
                        }
                        true
                    },
                )
                .map_err(|e| e.to_string())?;

            if let Some((_toks, stats, report)) = res {
                if report.repetition_stopped {
                    stop_reason = StopReason::RepetitionDetected;
                } else if req_cfg.cancel.is_some_and(|c| c.load(Ordering::Acquire))
                    && stop_reason == StopReason::Length
                {
                    stop_reason = StopReason::Cancelled;
                }
                let tail = utf8.finish();
                if !tail.is_empty() && stop_reason != StopReason::Cancelled {
                    generated.push_str(&tail);
                    let _ = on_piece(&tail); // ignore: downstream receiver may already have closed.
                }
                let loop_event_header = guard
                    .as_ref()
                    .and_then(LoopGuard::primary_event_header)
                    .or_else(|| {
                        report
                            .repetition_stopped
                            .then(|| LoopEvent::RepetitionDetected.as_str())
                    });
                let (drafted_tokens, accepted_tokens) = stats
                    .profile
                    .as_ref()
                    .map_or((0, 0), |p| (p.drafted_tokens, p.accepted_tokens));
                return Ok(GenerationOutcome {
                    text: generated,
                    prompt_tokens: req_cfg.prompt_tokens.len(),
                    completion_tokens,
                    stop_reason,
                    ttft_ms: stats.ttft_ms,
                    drafted_tokens,
                    accepted_tokens,
                    loop_events: report.events,
                    loop_event_header,
                });
            }
        }
        let t0 = Instant::now();
        let pre = model.prefill(slot, &effective_prompt).map_err(|e| e.to_string())?;
        (pre, t0.elapsed().as_secs_f64() * 1000.0)
    };

    let vocab = active.trie.vocab_size();
    let mut bitmask = TokenBitmask::new(vocab);
    let mut rng = SplitMix64(
        req_cfg
            .sampling
            .seed
            .unwrap_or_else(|| (slot as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    );
    let track_history = sampling_params.has_token_penalties()
        || sampling_params.has_dry()
        || guard.is_some();
    let mut history = if track_history {
        let mut v = Vec::with_capacity(effective_prompt.len() + req_cfg.max_new_tokens as usize);
        v.extend_from_slice(&effective_prompt);
        v
    } else {
        Vec::new()
    };

    let mut cur_tok = 0u32;
    for step in 0..req_cfg.max_new_tokens {
        if req_cfg.cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            stop_reason = StopReason::Cancelled;
            break;
        }
        let guard_action = guard.as_ref().map(LoopGuard::next_action);
        if guard_action == Some(GuardAction::StopRepetition) {
            stop_reason = StopReason::RepetitionDetected;
            break;
        }
        let schema_active = automaton.is_some()
            && (!req_cfg.defer_schema_until_answer
                || !guard.as_ref().is_some_and(LoopGuard::in_thinking));

        let step_logits_owned;
        let step_next_tok;
        let logits_ref: &[f32] = if step == 0 {
            step_next_tok = prefill_res.next_token;
            &prefill_res.logits
        } else {
            let step_res = {
                let mut model = active.model.lock().unwrap_or_else(|p| p.into_inner());
                model.decode_step(slot, cur_tok).map_err(|e| e.to_string())?
            };
            step_next_tok = step_res.next_token;
            step_logits_owned = step_res.logits;
            &step_logits_owned
        };

        let mut active_bias = None;
        let mut forced_guard = None;
        if let Some(act) = guard_action {
            match act {
                GuardAction::ForceToken(ft) => forced_guard = Some(ft),
                GuardAction::BiasToken { token, bias } => active_bias = Some((token, bias)),
                GuardAction::Continue | GuardAction::StopRepetition => {}
            }
        }

        let mut is_forced_schema = false;
        let chosen_opt = if let Some(ft) = forced_guard {
            if schema_active && let Some(auto) = automaton.as_mut() {
                if auto.try_accept_token(ft).map_err(|e| e.to_string())? {
                    Some(ft)
                } else {
                    None
                }
            } else {
                Some(ft)
            }
        } else if schema_active && let Some(auto) = automaton.as_mut() {
            match auto.compute_mask_into(&mut bitmask).map_err(|e| e.to_string())? {
                MaskResult::Terminated => None,
                MaskResult::AllAllowed => sample_logits_with_bias(
                    logits_ref,
                    None,
                    None,
                    &history,
                    &sampling_params,
                    active_bias,
                    &mut rng,
                ),
                MaskResult::ForcedTokens(toks) => {
                    is_forced_schema = true;
                    toks.first().copied()
                }
                MaskResult::Bitmask(_) => sample_logits_with_bias(
                    logits_ref,
                    Some(&bitmask),
                    None,
                    &history,
                    &sampling_params,
                    active_bias,
                    &mut rng,
                ),
            }
        } else if req_cfg.temperature <= 0.0
            && !sampling_params.needs_full_logits(&history, active_bias)
        {
            Some(step_next_tok)
        } else {
            sample_logits_with_bias(
                logits_ref,
                None,
                None,
                &history,
                &sampling_params,
                active_bias,
                &mut rng,
            )
        };

        let Some(chosen) = chosen_opt else {
            stop_reason = StopReason::Eos;
            break;
        };
        cur_tok = chosen;

        if schema_active
            && forced_guard.is_none()
            && let Some(auto) = automaton.as_mut()
        {
            let accepted = auto.try_accept_token(cur_tok).map_err(|e| e.to_string())?;
            if !accepted {
                stop_reason = StopReason::Eos;
                break;
            }
        }

        let is_eos = active.trie.is_eos(cur_tok)
            || active.config.eos_token_ids.contains(&cur_tok);
        if is_eos {
            stop_reason = StopReason::Eos;
            break;
        }

        completion_tokens += 1;
        if track_history {
            history.push(cur_tok);
        }
        let piece = {
            let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
            decode_token_piece(model.tokenizer(), cur_tok, &mut utf8)
        };
        if let Some(reason) =
            push_piece_with_stops(&mut generated, &piece, req_cfg.stop_sequences, &mut on_piece)
        {
            stop_reason = reason;
            break;
        }

        if let Some(g) = guard.as_mut()
            && g.observe_token(cur_tok, &piece, is_forced_schema) == GuardAction::StopRepetition
        {
            stop_reason = StopReason::RepetitionDetected;
            break;
        }

        if schema_active
            && let Some(auto) = automaton.as_ref()
            && auto.is_accepting()
            && matches!(
                auto.accepted_bytes()
                    .iter()
                    .rev()
                    .find(|b| !b.is_ascii_whitespace()),
                Some(b'}' | b']')
            )
        {
            stop_reason = StopReason::Eos;
            break;
        }
    }

    let tail = utf8.finish();
    if !tail.is_empty() && stop_reason != StopReason::Cancelled {
        generated.push_str(&tail);
        let _ = on_piece(&tail); // ignore: downstream receiver may already have closed.
    }

    let loop_events = guard.as_ref().map(|g| g.events().to_vec()).unwrap_or_default();
    let loop_event_header = guard.as_ref().and_then(LoopGuard::primary_event_header);

    Ok(GenerationOutcome {
        text: generated,
        prompt_tokens: req_cfg.prompt_tokens.len(),
        completion_tokens,
        stop_reason,
        ttft_ms: t_prefill_ms,
        drafted_tokens: 0,
        accepted_tokens: 0,
        loop_events,
        loop_event_header,
    })
}

fn format_openai_tool_calls(calls: &[crate::tool_stream::ParsedToolCall]) -> Vec<Value> {
    calls
        .iter()
        .map(|c| {
            json!({
                "id": c.id,
                "type": "function",
                "function": {
                    "name": c.name,
                    "arguments": c.arguments,
                }
            })
        })
        .collect()
}

fn push_openai_tool_events(
    events: Vec<ToolStreamEvent>,
    chat_id: &str,
    created: u64,
    model_name: &str,
    tx: &mpsc::Sender<Result<Event, Infallible>>,
) -> bool {
    for ev in events {
        let delta = match ev {
            ToolStreamEvent::TextDelta(t) => json!({ "content": t }),
            ToolStreamEvent::ReasoningDelta(r) => json!({ "reasoning_content": r }),
            ToolStreamEvent::ToolCallStart { index, id, name } => json!({
                "tool_calls": [{
                    "index": index,
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": "" }
                }]
            }),
            ToolStreamEvent::ToolArgumentsDelta { index, delta } => json!({
                "tool_calls": [{
                    "index": index,
                    "function": { "arguments": delta }
                }]
            }),
            ToolStreamEvent::ToolCallEnd { .. } => continue,
        };
        let payload = json!({
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "delta": delta,
                "finish_reason": null,
            }]
        });
        if tx
            .blocking_send(Ok(Event::default().data(payload.to_string())))
            .is_err()
        {
            return false;
        }
    }
    true
}

async fn openai_chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let mut req_metrics = MetricsRequestGuard::start(&state.metrics);
    let (active, in_use_guard) = match state.supervisor.acquire_for_request().await {
        Ok(pair) => pair,
        Err(err) => {
            req_metrics.mark_error();
            return lifecycle_err_response(err, false);
        }
    };

    let tool_choice = match parse_tool_choice(req.tool_choice.as_ref(), false) {
        Ok(tc) => tc,
        Err(msg) => {
            req_metrics.mark_error();
            return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };

    let rf_schema = match extract_schema_json(req.response_format.as_ref()) {
        Ok(s) => s,
        Err(msg) => {
            req_metrics.mark_error();
            return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };

    let (effective_tools, tools_enabled, schema_json, defer_schema, tool_choice_forced) =
        match &tool_choice {
            ToolChoiceMode::None => (None, false, rf_schema, false, false),
            ToolChoiceMode::Auto => (
                req.tools.as_deref().filter(|t| !t.is_empty()),
                true,
                rf_schema,
                false,
                false,
            ),
            ToolChoiceMode::Required | ToolChoiceMode::Named(_) => {
                if rf_schema.is_some() {
                    req_metrics.mark_error();
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "cannot combine response_format schema with forced tool_choice".to_string(),
                    );
                }
                let Some(tools_slice) = req.tools.as_deref().filter(|t| !t.is_empty()) else {
                    req_metrics.mark_error();
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "tool_choice requires non-empty tools list".to_string(),
                    );
                };
                let forced_name = match &tool_choice {
                    ToolChoiceMode::Named(n) => Some(n.as_str()),
                    _ => None,
                };
                let Some(tc_schema) = build_tool_choice_schema(tools_slice, forced_name) else {
                    req_metrics.mark_error();
                    return json_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "unable to build schema for requested tool_choice".to_string(),
                    );
                };
                (Some(tools_slice), true, Some(tc_schema), true, true)
            }
        };

    let enable_thinking = req.enable_thinking.or_else(|| {
        req.chat_template_kwargs
            .as_ref()
            .and_then(|v| v.get("enable_thinking"))
            .and_then(Value::as_bool)
    });
    let prompt_str = format_openai_prompt(&active, &req.messages, effective_tools, enable_thinking);
    let starts_in_thinking = prompt_opens_thinking(&prompt_str, &active.thinking_tags);
    let prompt_tokens = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        model.tokenizer().encode(&prompt_str, true)
    };
    let max_ctx = active.config.max_seq_len as usize;
    if prompt_tokens.len() > max_ctx {
        req_metrics.mark_error();
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "prompt is too long: {} tokens > {max_ctx} maximum",
                prompt_tokens.len()
            ),
        );
    }

    let requested_max = req.max_completion_tokens.or(req.max_tokens).unwrap_or(128);
    let max_new = requested_max.min((max_ctx - prompt_tokens.len()) as u32);
    let temperature = req.temperature.unwrap_or(0.0);
    let sampling = SamplingOverrides {
        top_p: req.top_p,
        top_k: req.top_k,
        seed: req.seed,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        min_p: req.min_p,
        dry_multiplier: req.dry_multiplier,
        dry_base: req.dry_base,
        dry_allowed_length: req.dry_allowed_length,
        dry_count_multiplier: req.dry_count_multiplier,
        dry_count_base: req.dry_count_base,
        dry_count_allowed: req.dry_count_allowed,
        dry_count_min_match: req.dry_count_min_match,
        dry_penalty_last_n: req.dry_penalty_last_n,
    };
    let loop_guard_enabled = req.loop_guard.unwrap_or(state.config.default_loop_guard);
    let thinking_budget = req
        .thinking_budget
        .or_else(|| (enable_thinking == Some(false)).then_some(0))
        .or(state.config.default_thinking_budget);

    let mut stop_seqs = req.stop.map(StringOrVec::into_vec).unwrap_or_default();
    for stop in stop_strings(active.template_family) {
        if !stop_seqs.iter().any(|s| s == stop) {
            stop_seqs.push((*stop).to_string());
        }
    }
    let model_name = req.model.unwrap_or_else(|| active.id.clone());
    let chat_id = state.next_id("chatcmpl");
    let created = unix_timestamp();

    if req.stream.unwrap_or(false) {
        let pre_loop_header = (loop_guard_enabled && starts_in_thinking && thinking_budget == Some(0))
            .then_some(LoopEvent::ThinkingBudgetReached.as_str());
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let active_c = Arc::clone(&active);
        let model_c = model_name.clone();
        let chat_c = chat_id.clone();
        let metrics_c = Arc::clone(&state.metrics);

        tokio::task::spawn_blocking(move || {
            let mut req_guard = req_metrics;
            let role_chunk = json!({
                "id": chat_c,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_c,
                "choices": [{
                    "index": 0,
                    "delta": { "role": "assistant" },
                    "finish_reason": null,
                }]
            });
            if tx
                .blocking_send(Ok(Event::default().data(role_chunk.to_string())))
                .is_err()
            {
                return;
            }

            let mut feed = ToolFeed::new(&active_c, starts_in_thinking, tools_enabled, tool_choice_forced);
            let cfg = GenerationRequestCfg {
                prompt_tokens: &prompt_tokens,
                max_new_tokens: max_new,
                temperature,
                sampling,
                stop_sequences: &stop_seqs,
                schema_json: schema_json.as_deref(),
                defer_schema_until_answer: defer_schema,
                loop_guard_enabled,
                thinking_budget,
                starts_in_thinking,
                cancel: None,
            };
            let gen_res = run_generation_sync(&active_c, &cfg, |piece| {
                let evs = feed.push_str(piece);
                push_openai_tool_events(evs, &chat_c, created, &model_c, &tx)
            });

            let (tail_evs, completed) = feed.finish();
            let _ = push_openai_tool_events(tail_evs, &chat_c, created, &model_c, &tx); // ignore: receiver may close early.

            let finish_reason = match &gen_res {
                Ok(out) => {
                    record_outcome_metrics(&metrics_c, out);
                    if !completed.is_empty() {
                        "tool_calls"
                    } else if out.stop_reason == StopReason::RepetitionDetected {
                        "repetition_detected"
                    } else if out.stop_reason == StopReason::Length {
                        "length"
                    } else {
                        "stop"
                    }
                }
                Err(_) => {
                    req_guard.mark_error();
                    "stop"
                }
            };
            let done_chunk = json!({
                "id": chat_c,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_c,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": finish_reason,
                }]
            });
            let _ = tx.blocking_send(Ok(Event::default().data(done_chunk.to_string()))); // ignore: client disconnect on close.
            let _ = tx.blocking_send(Ok(Event::default().data("[DONE]"))); // ignore: client disconnect on [DONE].
        });

        let body_stream = CountedBody::new(ReceiverStream::new(rx), in_use_guard);
        let mut resp = Sse::new(body_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        attach_loop_event_header(&mut resp, pre_loop_header);
        return resp;
    }

    let active_c = Arc::clone(&active);
    let gen_res = tokio::task::spawn_blocking(move || {
        let _hold = in_use_guard;
        let cfg = GenerationRequestCfg {
            prompt_tokens: &prompt_tokens,
            max_new_tokens: max_new,
            temperature,
            sampling,
            stop_sequences: &stop_seqs,
            schema_json: schema_json.as_deref(),
            defer_schema_until_answer: defer_schema,
            loop_guard_enabled,
            thinking_budget,
            starts_in_thinking,
            cancel: None,
        };
        run_generation_sync(&active_c, &cfg, |_| true)
    })
    .await;

    let outcome = match gen_res {
        Ok(Ok(out)) => out,
        Ok(Err(msg)) => {
            req_metrics.mark_error();
            return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
        Err(join_err) => {
            req_metrics.mark_error();
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                join_err.to_string(),
            );
        }
    };
    record_outcome_metrics(&state.metrics, &outcome);

    let mut feed = ToolFeed::new(&active, starts_in_thinking, tools_enabled, tool_choice_forced);
    let mut text = String::new();
    let mut reasoning = String::new();
    let head_evs = feed.push_str(&outcome.text);
    let (tail_evs, tool_calls) = feed.finish();
    for ev in head_evs.into_iter().chain(tail_evs) {
        match ev {
            ToolStreamEvent::TextDelta(t) => text.push_str(&t),
            ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
            _ => {}
        }
    }
    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else if outcome.stop_reason == StopReason::RepetitionDetected {
        "repetition_detected"
    } else if outcome.stop_reason == StopReason::Length {
        "length"
    } else {
        "stop"
    };

    let mut msg_obj = serde_json::Map::new();
    msg_obj.insert("role".into(), Value::String("assistant".into()));
    if !tool_calls.is_empty() {
        msg_obj.insert(
            "content".into(),
            if text.is_empty() {
                Value::Null
            } else {
                Value::String(text)
            },
        );
        msg_obj.insert(
            "tool_calls".into(),
            Value::Array(format_openai_tool_calls(&tool_calls)),
        );
    } else {
        msg_obj.insert("content".into(), Value::String(text));
    }
    if !reasoning.is_empty() {
        msg_obj.insert("reasoning_content".into(), Value::String(reasoning));
    }

    let mut resp = (
        StatusCode::OK,
        Json(json!({
            "id": chat_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{
                "index": 0,
                "message": Value::Object(msg_obj),
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": outcome.prompt_tokens,
                "completion_tokens": outcome.completion_tokens,
                "total_tokens": outcome.prompt_tokens + outcome.completion_tokens,
            }
        })),
    )
        .into_response();
    attach_loop_event_header(&mut resp, outcome.loop_event_header);
    resp
}

async fn openai_completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let mut req_metrics = MetricsRequestGuard::start(&state.metrics);
    let (active, in_use_guard) = match state.supervisor.acquire_for_request().await {
        Ok(pair) => pair,
        Err(err) => {
            req_metrics.mark_error();
            return lifecycle_err_response(err, false);
        }
    };

    let prompt_str = req.prompt.into_vec().join("\n");
    let starts_in_thinking = prompt_opens_thinking(&prompt_str, &active.thinking_tags);
    let prompt_tokens = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        model.tokenizer().encode(&prompt_str, true)
    };
    let max_ctx = active.config.max_seq_len as usize;
    if prompt_tokens.len() > max_ctx {
        req_metrics.mark_error();
        return json_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "prompt is too long: {} tokens > {max_ctx} maximum",
                prompt_tokens.len()
            ),
        );
    }
    let max_new = req
        .max_tokens
        .unwrap_or(128)
        .min((max_ctx - prompt_tokens.len()) as u32);
    let temperature = req.temperature.unwrap_or(0.0);
    let sampling = SamplingOverrides {
        top_p: req.top_p,
        top_k: req.top_k,
        seed: req.seed,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        min_p: req.min_p,
        dry_multiplier: req.dry_multiplier,
        dry_base: req.dry_base,
        dry_allowed_length: req.dry_allowed_length,
        dry_count_multiplier: req.dry_count_multiplier,
        dry_count_base: req.dry_count_base,
        dry_count_allowed: req.dry_count_allowed,
        dry_count_min_match: req.dry_count_min_match,
        dry_penalty_last_n: req.dry_penalty_last_n,
    };
    let loop_guard_enabled = req.loop_guard.unwrap_or(state.config.default_loop_guard);
    let thinking_budget = req.thinking_budget.or(state.config.default_thinking_budget);
    let stop_seqs = req.stop.map(StringOrVec::into_vec).unwrap_or_default();
    let model_name = req.model.unwrap_or_else(|| active.id.clone());
    let cmpl_id = state.next_id("cmpl");
    let created = unix_timestamp();

    if req.stream.unwrap_or(false) {
        let pre_loop_header = (loop_guard_enabled && starts_in_thinking && thinking_budget == Some(0))
            .then_some(LoopEvent::ThinkingBudgetReached.as_str());
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let active_c = Arc::clone(&active);
        let model_c = model_name.clone();
        let id_c = cmpl_id.clone();
        let metrics_c = Arc::clone(&state.metrics);

        tokio::task::spawn_blocking(move || {
            let mut req_guard = req_metrics;
            let cfg = GenerationRequestCfg {
                prompt_tokens: &prompt_tokens,
                max_new_tokens: max_new,
                temperature,
                sampling,
                stop_sequences: &stop_seqs,
                schema_json: None,
                defer_schema_until_answer: false,
                loop_guard_enabled,
                thinking_budget,
                starts_in_thinking,
                cancel: None,
            };
            let res = run_generation_sync(&active_c, &cfg, |piece| {
                let payload = json!({
                    "id": id_c,
                    "object": "text_completion",
                    "created": created,
                    "model": model_c,
                    "choices": [{ "text": piece, "index": 0, "finish_reason": null }]
                });
                tx.blocking_send(Ok(Event::default().data(payload.to_string())))
                    .is_ok()
            });
            let finish_reason = match &res {
                Ok(out) => {
                    record_outcome_metrics(&metrics_c, out);
                    if out.stop_reason == StopReason::RepetitionDetected {
                        "repetition_detected"
                    } else if out.stop_reason == StopReason::Length {
                        "length"
                    } else {
                        "stop"
                    }
                }
                Err(_) => {
                    req_guard.mark_error();
                    "stop"
                }
            };
            let done_payload = json!({
                "id": id_c,
                "object": "text_completion",
                "created": created,
                "model": model_c,
                "choices": [{ "text": "", "index": 0, "finish_reason": finish_reason }]
            });
            let _ = tx.blocking_send(Ok(Event::default().data(done_payload.to_string()))); // ignore: client disconnect on close.
            let _ = tx.blocking_send(Ok(Event::default().data("[DONE]"))); // ignore: client disconnect on [DONE].
        });

        let body_stream = CountedBody::new(ReceiverStream::new(rx), in_use_guard);
        let mut resp = Sse::new(body_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        attach_loop_event_header(&mut resp, pre_loop_header);
        return resp;
    }

    let res = tokio::task::spawn_blocking(move || {
        let _hold = in_use_guard;
        let cfg = GenerationRequestCfg {
            prompt_tokens: &prompt_tokens,
            max_new_tokens: max_new,
            temperature,
            sampling,
            stop_sequences: &stop_seqs,
            schema_json: None,
            defer_schema_until_answer: false,
            loop_guard_enabled,
            thinking_budget,
            starts_in_thinking,
            cancel: None,
        };
        run_generation_sync(&active, &cfg, |_| true)
    })
    .await;

    match res {
        Ok(Ok(outcome)) => {
            record_outcome_metrics(&state.metrics, &outcome);
            let finish_reason = if outcome.stop_reason == StopReason::RepetitionDetected {
                "repetition_detected"
            } else if outcome.stop_reason == StopReason::Length {
                "length"
            } else {
                "stop"
            };
            let mut resp = (
                StatusCode::OK,
                Json(json!({
                    "id": cmpl_id,
                    "object": "text_completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "text": outcome.text,
                        "index": 0,
                        "finish_reason": finish_reason,
                    }],
                    "usage": {
                        "prompt_tokens": outcome.prompt_tokens,
                        "completion_tokens": outcome.completion_tokens,
                        "total_tokens": outcome.prompt_tokens + outcome.completion_tokens,
                    }
                })),
            )
                .into_response();
            attach_loop_event_header(&mut resp, outcome.loop_event_header);
            resp
        }
        Ok(Err(msg)) => {
            req_metrics.mark_error();
            json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
        }
        Err(err) => {
            req_metrics.mark_error();
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                err.to_string(),
            )
        }
    }
}

async fn anthropic_count_tokens(
    State(state): State<AppState>,
    Json(req): Json<AnthropicCountTokensRequest>,
) -> Response {
    let (active, _in_use_guard) = match state.supervisor.acquire_for_request().await {
        Ok(pair) => pair,
        Err(err) => return lifecycle_err_response(err, true),
    };
    let enable_thinking = req.enable_thinking.or_else(|| {
        req.thinking.as_ref().and_then(|t| match t.kind.as_deref() {
            Some("disabled") => Some(false),
            Some("enabled") => Some(true),
            _ => t.budget_tokens.map(|_| true),
        })
    });
    let prompt_str = format_anthropic_prompt(
        &active,
        req.system.as_ref(),
        &req.messages,
        req.tools.as_deref(),
        enable_thinking,
    );
    let count = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        model.tokenizer().encode(&prompt_str, true).len()
    };
    (StatusCode::OK, Json(json!({ "input_tokens": count }))).into_response()
}

fn send_anthropic_event(
    tx: &mpsc::Sender<Result<Event, Infallible>>,
    event_name: &str,
    payload: Value,
) -> bool {
    tx.blocking_send(Ok(Event::default()
        .event(event_name)
        .data(payload.to_string())))
        .is_ok()
}

async fn anthropic_messages(
    State(state): State<AppState>,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Response {
    let mut req_metrics = MetricsRequestGuard::start(&state.metrics);
    let (active, in_use_guard) = match state.supervisor.acquire_for_request().await {
        Ok(pair) => pair,
        Err(err) => {
            req_metrics.mark_error();
            return lifecycle_err_response(err, true);
        }
    };

    let tool_choice = match parse_tool_choice(req.tool_choice.as_ref(), true) {
        Ok(tc) => tc,
        Err(msg) => {
            req_metrics.mark_error();
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
    };

    let (effective_tools, tools_enabled, schema_json, defer_schema, tool_choice_forced) =
        match &tool_choice {
            ToolChoiceMode::None => (None, false, None, false, false),
            ToolChoiceMode::Auto => (
                req.tools.as_deref().filter(|t| !t.is_empty()),
                true,
                None,
                false,
                false,
            ),
            ToolChoiceMode::Required | ToolChoiceMode::Named(_) => {
                let Some(tools_slice) = req.tools.as_deref().filter(|t| !t.is_empty()) else {
                    req_metrics.mark_error();
                    return anthropic_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "tool_choice requires non-empty tools list".to_string(),
                    );
                };
                let forced_name = match &tool_choice {
                    ToolChoiceMode::Named(n) => Some(n.as_str()),
                    _ => None,
                };
                let Some(tc_schema) = build_tool_choice_schema(tools_slice, forced_name) else {
                    req_metrics.mark_error();
                    return anthropic_error(
                        StatusCode::BAD_REQUEST,
                        "invalid_request_error",
                        "unable to build schema for requested tool_choice".to_string(),
                    );
                };
                (Some(tools_slice), true, Some(tc_schema), true, true)
            }
        };

    let enable_thinking = req.enable_thinking.or_else(|| {
        req.thinking.as_ref().and_then(|t| match t.kind.as_deref() {
            Some("disabled") => Some(false),
            Some("enabled") => Some(true),
            _ => t.budget_tokens.map(|_| true),
        })
    });
    let prompt_str = format_anthropic_prompt(
        &active,
        req.system.as_ref(),
        &req.messages,
        effective_tools,
        enable_thinking,
    );
    let starts_in_thinking = prompt_opens_thinking(&prompt_str, &active.thinking_tags);
    let prompt_tokens = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        model.tokenizer().encode(&prompt_str, true)
    };
    let max_ctx = active.config.max_seq_len as usize;
    if prompt_tokens.len() > max_ctx {
        req_metrics.mark_error();
        return anthropic_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "prompt is too long: {} tokens > {max_ctx} maximum",
                prompt_tokens.len()
            ),
        );
    }

    let max_new = req.max_tokens.min((max_ctx - prompt_tokens.len()) as u32);
    let temperature = req.temperature.unwrap_or(0.0);
    let sampling = SamplingOverrides {
        top_p: req.top_p,
        top_k: req.top_k,
        seed: req.seed,
        repetition_penalty: req.repetition_penalty,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        min_p: req.min_p,
        dry_multiplier: req.dry_multiplier,
        dry_base: req.dry_base,
        dry_allowed_length: req.dry_allowed_length,
        dry_count_multiplier: req.dry_count_multiplier,
        dry_count_base: req.dry_count_base,
        dry_count_allowed: req.dry_count_allowed,
        dry_count_min_match: req.dry_count_min_match,
        dry_penalty_last_n: req.dry_penalty_last_n,
    };
    let loop_guard_enabled = req.loop_guard.unwrap_or(state.config.default_loop_guard);
    let thinking_budget = req
        .thinking_budget
        .or_else(|| req.thinking.as_ref().and_then(|t| t.budget_tokens))
        .or_else(|| (enable_thinking == Some(false)).then_some(0))
        .or(state.config.default_thinking_budget);

    let mut stop_seqs = req.stop_sequences.unwrap_or_default();
    for stop in stop_strings(active.template_family) {
        if !stop_seqs.iter().any(|s| s == stop) {
            stop_seqs.push((*stop).to_string());
        }
    }
    let model_name = req.model.unwrap_or_else(|| active.id.clone());
    let msg_id = state.next_id("msg");

    if req.stream.unwrap_or(false) {
        let pre_loop_header = (loop_guard_enabled && starts_in_thinking && thinking_budget == Some(0))
            .then_some(LoopEvent::ThinkingBudgetReached.as_str());
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let active_c = Arc::clone(&active);
        let model_c = model_name.clone();
        let id_c = msg_id.clone();
        let input_tokens = prompt_tokens.len();
        let metrics_c = Arc::clone(&state.metrics);

        tokio::task::spawn_blocking(move || {
            let mut req_guard = req_metrics;
            let start_ev = json!({
                "type": "message_start",
                "message": {
                    "id": id_c,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": model_c,
                    "stop_reason": null,
                    "stop_sequence": null,
                    "usage": { "input_tokens": input_tokens, "output_tokens": 0 }
                }
            });
            if !send_anthropic_event(&tx, "message_start", start_ev) {
                return;
            }

            #[derive(Clone, Copy, PartialEq, Eq)]
            enum BlockKind {
                None,
                Thinking,
                Text,
                Tool,
            }

            let mut block_kind = BlockKind::None;
            let mut block_index = 0usize;
            let mut feed = ToolFeed::new(&active_c, starts_in_thinking, tools_enabled, tool_choice_forced);

            let close_block = |bk: &mut BlockKind, bi: &mut usize| -> bool {
                if *bk != BlockKind::None {
                    let stop_ev = json!({
                        "type": "content_block_stop",
                        "index": *bi
                    });
                    if !send_anthropic_event(&tx, "content_block_stop", stop_ev) {
                        return false;
                    }
                    *bi += 1;
                    *bk = BlockKind::None;
                }
                true
            };

            let mut emit_evs = |evs: Vec<ToolStreamEvent>| -> bool {
                for ev in evs {
                    match ev {
                        ToolStreamEvent::ReasoningDelta(r) => {
                            if block_kind != BlockKind::Thinking {
                                if !close_block(&mut block_kind, &mut block_index) {
                                    return false;
                                }
                                let open_ev = json!({
                                    "type": "content_block_start",
                                    "index": block_index,
                                    "content_block": { "type": "thinking", "thinking": "" }
                                });
                                if !send_anthropic_event(&tx, "content_block_start", open_ev) {
                                    return false;
                                }
                                block_kind = BlockKind::Thinking;
                            }
                            let delta_ev = json!({
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": { "type": "thinking_delta", "thinking": r }
                            });
                            if !send_anthropic_event(&tx, "content_block_delta", delta_ev) {
                                return false;
                            }
                        }
                        ToolStreamEvent::TextDelta(t) => {
                            if block_kind != BlockKind::Text {
                                if !close_block(&mut block_kind, &mut block_index) {
                                    return false;
                                }
                                let open_ev = json!({
                                    "type": "content_block_start",
                                    "index": block_index,
                                    "content_block": { "type": "text", "text": "" }
                                });
                                if !send_anthropic_event(&tx, "content_block_start", open_ev) {
                                    return false;
                                }
                                block_kind = BlockKind::Text;
                            }
                            let delta_ev = json!({
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": { "type": "text_delta", "text": t }
                            });
                            if !send_anthropic_event(&tx, "content_block_delta", delta_ev) {
                                return false;
                            }
                        }
                        ToolStreamEvent::ToolCallStart { id, name, .. } => {
                            if !close_block(&mut block_kind, &mut block_index) {
                                return false;
                            }
                            let open_ev = json!({
                                "type": "content_block_start",
                                "index": block_index,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": id,
                                    "name": name,
                                    "input": {}
                                }
                            });
                            if !send_anthropic_event(&tx, "content_block_start", open_ev) {
                                return false;
                            }
                            block_kind = BlockKind::Tool;
                        }
                        ToolStreamEvent::ToolArgumentsDelta { delta, .. } => {
                            let delta_ev = json!({
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": { "type": "input_json_delta", "partial_json": delta }
                            });
                            if !send_anthropic_event(&tx, "content_block_delta", delta_ev) {
                                return false;
                            }
                        }
                        ToolStreamEvent::ToolCallEnd { .. } => {
                            if !close_block(&mut block_kind, &mut block_index) {
                                return false;
                            }
                        }
                    }
                }
                true
            };

            let cfg = GenerationRequestCfg {
                prompt_tokens: &prompt_tokens,
                max_new_tokens: max_new,
                temperature,
                sampling,
                stop_sequences: &stop_seqs,
                schema_json: schema_json.as_deref(),
                defer_schema_until_answer: defer_schema,
                loop_guard_enabled,
                thinking_budget,
                starts_in_thinking,
                cancel: None,
            };
            let gen_res = run_generation_sync(&active_c, &cfg, |piece| emit_evs(feed.push_str(piece)));

            let (tail_evs, completed) = feed.finish();
            let _ = emit_evs(tail_evs); // ignore: client disconnect checked on terminal event.

            if block_kind == BlockKind::None && block_index == 0 {
                let open_ev = json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": { "type": "text", "text": "" }
                });
                if !send_anthropic_event(&tx, "content_block_start", open_ev) {
                    return;
                }
                block_kind = BlockKind::Text;
            }
            if block_kind != BlockKind::None {
                let stop_ev = json!({
                    "type": "content_block_stop",
                    "index": block_index
                });
                if !send_anthropic_event(&tx, "content_block_stop", stop_ev) {
                    return;
                }
            }

            let has_tools = !completed.is_empty();
            let (stop_reason, output_tokens) = match gen_res {
                Ok(out) => {
                    record_outcome_metrics(&metrics_c, &out);
                    let reason = if has_tools {
                        "tool_use"
                    } else if out.stop_reason == StopReason::Length {
                        "max_tokens"
                    } else if out.stop_reason == StopReason::StopSequence {
                        "stop_sequence"
                    } else {
                        "end_turn"
                    };
                    (reason, out.completion_tokens)
                }
                Err(_) => {
                    req_guard.mark_error();
                    ("end_turn", 0)
                }
            };

            let msg_delta = json!({
                "type": "message_delta",
                "delta": { "stop_reason": stop_reason, "stop_sequence": null },
                "usage": { "output_tokens": output_tokens }
            });
            let _ = send_anthropic_event(&tx, "message_delta", msg_delta); // ignore: client disconnect on terminal delta.
            let _ = send_anthropic_event(&tx, "message_stop", json!({ "type": "message_stop" })); // ignore: client disconnect on stop.
        });

        let body_stream = CountedBody::new(ReceiverStream::new(rx), in_use_guard);
        let mut resp = Sse::new(body_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
        attach_loop_event_header(&mut resp, pre_loop_header);
        return resp;
    }

    let active_c = Arc::clone(&active);
    let gen_res = tokio::task::spawn_blocking(move || {
        let _hold = in_use_guard;
        let cfg = GenerationRequestCfg {
            prompt_tokens: &prompt_tokens,
            max_new_tokens: max_new,
            temperature,
            sampling,
            stop_sequences: &stop_seqs,
            schema_json: schema_json.as_deref(),
            defer_schema_until_answer: defer_schema,
            loop_guard_enabled,
            thinking_budget,
            starts_in_thinking,
            cancel: None,
        };
        run_generation_sync(&active_c, &cfg, |_| true)
    })
    .await;

    let outcome = match gen_res {
        Ok(Ok(out)) => out,
        Ok(Err(msg)) => {
            req_metrics.mark_error();
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
        Err(err) => {
            req_metrics.mark_error();
            return anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", err.to_string());
        }
    };
    record_outcome_metrics(&state.metrics, &outcome);

    let mut feed = ToolFeed::new(&active, starts_in_thinking, tools_enabled, tool_choice_forced);
    let mut text = String::new();
    let mut reasoning = String::new();
    let head_evs = feed.push_str(&outcome.text);
    let (tail_evs, tool_calls) = feed.finish();
    for ev in head_evs.into_iter().chain(tail_evs) {
        match ev {
            ToolStreamEvent::TextDelta(t) => text.push_str(&t),
            ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
            _ => {}
        }
    }
    let mut blocks = Vec::new();
    if !reasoning.is_empty() {
        blocks.push(json!({ "type": "thinking", "thinking": reasoning }));
    }
    if !text.is_empty() || (tool_calls.is_empty() && blocks.is_empty()) {
        blocks.push(json!({ "type": "text", "text": text }));
    }
    for call in &tool_calls {
        let input_val = call.arguments_value().unwrap_or_else(|_| json!({}));
        blocks.push(json!({
            "type": "tool_use",
            "id": call.id,
            "name": call.name,
            "input": input_val,
        }));
    }
    let stop_reason = if !tool_calls.is_empty() {
        "tool_use"
    } else if outcome.stop_reason == StopReason::Length {
        "max_tokens"
    } else if outcome.stop_reason == StopReason::StopSequence {
        "stop_sequence"
    } else {
        "end_turn"
    };

    let mut resp = (
        StatusCode::OK,
        Json(json!({
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model_name,
            "content": blocks,
            "stop_reason": stop_reason,
            "stop_sequence": null,
            "usage": {
                "input_tokens": outcome.prompt_tokens,
                "output_tokens": outcome.completion_tokens,
            }
        })),
    )
        .into_response();
    attach_loop_event_header(&mut resp, outcome.loop_event_header);
    resp
}

struct ActiveWsTask {
    response_id: String,
    cancel: Arc<AtomicBool>,
}

enum WsWorkerMsg {
    Json(String),
    Finished {
        stream_key: String,
        response_id: String,
        transcript: Option<String>,
    },
}

#[derive(Deserialize)]
struct WsClientFrame {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    stream_id: Option<Value>,
    #[serde(default)]
    response_id: Option<String>,
    #[serde(default)]
    response: Option<WsResponseCreateSpec>,
    #[serde(default)]
    input: Option<Value>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default)]
    max_output_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    dry_multiplier: Option<f32>,
    #[serde(default)]
    dry_base: Option<f32>,
    #[serde(default)]
    dry_allowed_length: Option<usize>,
    #[serde(default)]
    dry_count_multiplier: Option<f32>,
    #[serde(default)]
    dry_count_base: Option<f32>,
    #[serde(default)]
    dry_count_allowed: Option<usize>,
    #[serde(default)]
    dry_count_min_match: Option<usize>,
    #[serde(default)]
    dry_penalty_last_n: Option<usize>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    loop_guard: Option<bool>,
    #[serde(default)]
    model: Option<String>,
}

#[derive(Default, Deserialize)]
struct WsResponseCreateSpec {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    input: Option<Value>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default)]
    max_output_tokens: Option<u32>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    dry_multiplier: Option<f32>,
    #[serde(default)]
    dry_base: Option<f32>,
    #[serde(default)]
    dry_allowed_length: Option<usize>,
    #[serde(default)]
    dry_count_multiplier: Option<f32>,
    #[serde(default)]
    dry_count_base: Option<f32>,
    #[serde(default)]
    dry_count_allowed: Option<usize>,
    #[serde(default)]
    dry_count_min_match: Option<usize>,
    #[serde(default)]
    dry_penalty_last_n: Option<usize>,
    #[serde(default)]
    thinking_budget: Option<usize>,
    #[serde(default)]
    loop_guard: Option<bool>,
}

async fn ws_responses_handler(
    State(state): State<AppState>,
    ws: WebSocketUpgrade,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| run_responses_ws(socket, state))
}

fn stream_id_key(val: Option<&Value>, fallback: &str) -> Result<(Value, String), String> {
    match val {
        None | Some(Value::Null) => Ok((Value::String(fallback.to_string()), fallback.to_string())),
        Some(Value::String(s)) => {
            if s.is_empty() {
                return Err("stream_id must be non-empty".into());
            }
            Ok((Value::String(s.clone()), s.clone()))
        }
        Some(Value::Number(n)) => {
            let Some(idx) = n.as_u64() else {
                return Err("numeric stream_id must be a non-negative integer".into());
            };
            if idx >= DEFAULT_MAX_WS_STREAM_SLOTS as u64 {
                return Err(format!(
                    "stream_id {idx} exceeds max multiplexed stream slots ({DEFAULT_MAX_WS_STREAM_SLOTS})"
                ));
            }
            Ok((Value::Number(n.clone()), format!("num:{idx}")))
        }
        Some(_) => Err("stream_id must be a string or integer".into()),
    }
}

async fn run_responses_ws(mut socket: WebSocket, state: AppState) {
    let (worker_tx, mut worker_rx) = mpsc::channel::<WsWorkerMsg>(256);
    let mut active_tasks: HashMap<String, ActiveWsTask> = HashMap::new();
    let mut stream_slots: VecDeque<String> = VecDeque::new();
    let mut last_meaningful = Instant::now();

    loop {
        let idle_deadline =
            tokio::time::Instant::from_std(last_meaningful + state.config.ws_idle_timeout);
        tokio::select! {
            _ = tokio::time::sleep_until(idle_deadline), if active_tasks.is_empty() => {
                let _ = socket.send(Message::Close(None)).await; // ignore: closing idle WS even if peer closed.
                break;
            }
            Some(msg) = worker_rx.recv() => {
                match msg {
                    WsWorkerMsg::Json(text) => {
                        if socket.send(Message::Text(text.into())).await.is_err() {
                            break;
                        }
                    }
                    WsWorkerMsg::Finished { stream_key, response_id, transcript } => {
                        active_tasks.remove(&stream_key);
                        if let Some(full) = transcript {
                            let mut hist = state.responses.lock().unwrap_or_else(|p| p.into_inner());
                            hist.insert(response_id, full);
                        }
                        last_meaningful = Instant::now();
                    }
                }
            }
            incoming = socket.recv() => {
                let Some(Ok(frame)) = incoming else {
                    break;
                };
                match frame {
                    Message::Ping(payload) => {
                        if socket.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Message::Pong(_) => {}
                    Message::Close(_) => break,
                    Message::Binary(_) => {}
                    Message::Text(raw) => {
                        let parsed: WsClientFrame = match serde_json::from_str(raw.as_ref()) {
                            Ok(v) => v,
                            Err(err) => {
                                last_meaningful = Instant::now();
                                let err_msg = json!({
                                    "type": "error",
                                    "error": { "code": "invalid_json", "message": err.to_string() }
                                });
                                if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                    break;
                                }
                                continue;
                            }
                        };
                        if parsed.kind == "ping" {
                            let pong = json!({ "type": "pong" });
                            if socket.send(Message::Text(pong.to_string().into())).await.is_err() {
                                break;
                            }
                            continue;
                        }
                        last_meaningful = Instant::now();

                        if parsed.kind == "response.cancel" {
                            let target_key = parsed.stream_id.as_ref().and_then(|sid| {
                                stream_id_key(Some(sid), "").ok().map(|(_, k)| k)
                            });
                            let found_key = if let Some(k) = target_key.filter(|k| active_tasks.contains_key(k)) {
                                Some(k)
                            } else if let Some(rid) = parsed.response_id.as_deref() {
                                active_tasks
                                    .iter()
                                    .find(|(_, t)| t.response_id == rid)
                                    .map(|(k, _)| k.clone())
                            } else {
                                None
                            };
                            if let Some(k) = found_key
                                && let Some(task) = active_tasks.get(&k)
                            {
                                task.cancel.store(true, Ordering::Release);
                            } else {
                                let err_msg = json!({
                                    "type": "error",
                                    "stream_id": parsed.stream_id,
                                    "error": {
                                        "code": "response_not_found",
                                        "message": "no active response matches cancel target"
                                    }
                                });
                                if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                    break;
                                }
                            }
                            continue;
                        }

                        if parsed.kind != "response.create" {
                            let err_msg = json!({
                                "type": "error",
                                "stream_id": parsed.stream_id,
                                "error": {
                                    "code": "unsupported_event",
                                    "message": format!("unsupported event type {:?}", parsed.kind)
                                }
                            });
                            if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                break;
                            }
                            continue;
                        }

                        let response_id = state.next_id("resp");
                        let (stream_val, stream_key) = match stream_id_key(parsed.stream_id.as_ref(), &response_id) {
                            Ok(pair) => pair,
                            Err(msg) => {
                                let err_msg = json!({
                                    "type": "error",
                                    "stream_id": parsed.stream_id,
                                    "error": { "code": "invalid_stream_id", "message": msg }
                                });
                                if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                    break;
                                }
                                continue;
                            }
                        };

                        if active_tasks.len() >= state.config.max_ws_active_responses {
                            let err_msg = json!({
                                "type": "error",
                                "stream_id": stream_val,
                                "error": {
                                    "code": "too_many_active_responses",
                                    "message": format!(
                                        "active responses per socket limit ({}) reached",
                                        state.config.max_ws_active_responses
                                    )
                                }
                            });
                            if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                break;
                            }
                            continue;
                        }

                        if active_tasks.contains_key(&stream_key) {
                            let err_msg = json!({
                                "type": "error",
                                "stream_id": stream_val,
                                "error": {
                                    "code": "duplicate_stream_id",
                                    "message": "stream_id already has an active response"
                                }
                            });
                            if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                break;
                            }
                            continue;
                        }

                        if !stream_slots.iter().any(|s| s == &stream_key) {
                            while stream_slots.len() >= state.config.max_ws_stream_slots {
                                if let Some(pos) = stream_slots
                                    .iter()
                                    .position(|s| !active_tasks.contains_key(s))
                                {
                                    stream_slots.remove(pos);
                                } else {
                                    break;
                                }
                            }
                            if stream_slots.len() >= state.config.max_ws_stream_slots {
                                let err_msg = json!({
                                    "type": "error",
                                    "stream_id": stream_val,
                                    "error": {
                                        "code": "stream_table_full",
                                        "message": "multiplexed stream_id table capacity reached"
                                    }
                                });
                                if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                    break;
                                }
                                continue;
                            }
                            stream_slots.push_back(stream_key.clone());
                        }

                        let spec = parsed.response.unwrap_or_default();
                        let input_val = spec.input.or(parsed.input).unwrap_or(Value::String(String::new()));
                        let instructions = spec.instructions.or(parsed.instructions);
                        let prev_id = spec.previous_response_id.or(parsed.previous_response_id);
                        let max_out = spec.max_output_tokens.or(parsed.max_output_tokens).unwrap_or(128);
                        let temperature = spec.temperature.or(parsed.temperature).unwrap_or(0.0);
                        let sampling = SamplingOverrides {
                            top_p: spec.top_p.or(parsed.top_p),
                            top_k: spec.top_k.or(parsed.top_k),
                            seed: spec.seed.or(parsed.seed),
                            repetition_penalty: spec.repetition_penalty.or(parsed.repetition_penalty),
                            presence_penalty: spec.presence_penalty.or(parsed.presence_penalty),
                            frequency_penalty: spec.frequency_penalty.or(parsed.frequency_penalty),
                            min_p: spec.min_p.or(parsed.min_p),
                            dry_multiplier: spec.dry_multiplier.or(parsed.dry_multiplier),
                            dry_base: spec.dry_base.or(parsed.dry_base),
                            dry_allowed_length: spec.dry_allowed_length.or(parsed.dry_allowed_length),
                            dry_count_multiplier: spec.dry_count_multiplier.or(parsed.dry_count_multiplier),
                            dry_count_base: spec.dry_count_base.or(parsed.dry_count_base),
                            dry_count_allowed: spec.dry_count_allowed.or(parsed.dry_count_allowed),
                            dry_count_min_match: spec.dry_count_min_match.or(parsed.dry_count_min_match),
                            dry_penalty_last_n: spec.dry_penalty_last_n.or(parsed.dry_penalty_last_n),
                        };
                        let loop_guard_enabled = spec
                            .loop_guard
                            .or(parsed.loop_guard)
                            .unwrap_or(state.config.default_loop_guard);
                        let thinking_budget = spec
                            .thinking_budget
                            .or(parsed.thinking_budget)
                            .or(state.config.default_thinking_budget);
                        let req_model = spec.model.or(parsed.model);

                        let mut full_prompt = String::new();
                        if let Some(pid) = prev_id.as_deref() {
                            let prior = {
                                let hist = state.responses.lock().unwrap_or_else(|p| p.into_inner());
                                hist.get(pid).map(ToString::to_string)
                            };
                            let Some(prior_text) = prior else {
                                let err_msg = json!({
                                    "type": "error",
                                    "stream_id": stream_val,
                                    "error": {
                                        "code": "previous_response_not_found",
                                        "message": format!("unknown previous_response_id {pid:?}")
                                    }
                                });
                                if socket.send(Message::Text(err_msg.to_string().into())).await.is_err() {
                                    break;
                                }
                                continue;
                            };
                            full_prompt.push_str(&prior_text);
                            full_prompt.push('\n');
                        }
                        if let Some(inst) = instructions {
                            full_prompt.push_str(&inst);
                            full_prompt.push('\n');
                        }
                        full_prompt.push_str(&extract_text_from_value(&input_val));

                        let cancel_flag = Arc::new(AtomicBool::new(false));
                        active_tasks.insert(
                            stream_key.clone(),
                            ActiveWsTask {
                                response_id: response_id.clone(),
                                cancel: Arc::clone(&cancel_flag),
                            },
                        );

                        let state_c = state.clone();
                        let tx_c = worker_tx.clone();
                        let sk_c = stream_key.clone();
                        let rid_c = response_id.clone();

                        tokio::spawn(async move {
                            let mut req_metrics = MetricsRequestGuard::start(&state_c.metrics);
                            let Ok((active, in_use_guard)) = state_c.supervisor.acquire_for_request().await else {
                                req_metrics.mark_error();
                                let err_json = json!({
                                    "type": "error",
                                    "stream_id": stream_val,
                                    "error": { "code": "model_unavailable", "message": "model unavailable" }
                                })
                                .to_string();
                                let _ = tx_c.send(WsWorkerMsg::Json(err_json)).await; // ignore: socket loop may already have closed.
                                let _ = tx_c.send(WsWorkerMsg::Finished { // ignore: socket loop may already have closed.
                                    stream_key: sk_c,
                                    response_id: rid_c,
                                    transcript: None,
                                }).await;
                                return;
                            };

                            let model_name = req_model.unwrap_or_else(|| active.id.clone());
                            let created_json = json!({
                                "type": "response.created",
                                "stream_id": stream_val,
                                "response": {
                                    "id": rid_c,
                                    "object": "response",
                                    "status": "in_progress",
                                    "model": model_name,
                                }
                            })
                            .to_string();
                            if tx_c.send(WsWorkerMsg::Json(created_json)).await.is_err() {
                                return;
                            }

                            let starts_in_thinking =
                                prompt_opens_thinking(&full_prompt, &active.thinking_tags);
                            let prompt_tokens = {
                                let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
                                model.tokenizer().encode(&full_prompt, true)
                            };
                            let max_ctx = active.config.max_seq_len as usize;
                            let max_new = if prompt_tokens.len() >= max_ctx {
                                0
                            } else {
                                max_out.min((max_ctx - prompt_tokens.len()) as u32)
                            };

                            let tx_blocking = tx_c.clone();
                            let stream_val_c = stream_val.clone();
                            let rid_blocking = rid_c.clone();
                            let cancel_blocking = Arc::clone(&cancel_flag);
                            let res = tokio::task::spawn_blocking(move || {
                                let _hold = in_use_guard;
                                let cfg = GenerationRequestCfg {
                                    prompt_tokens: &prompt_tokens,
                                    max_new_tokens: max_new,
                                    temperature,
                                    sampling,
                                    stop_sequences: &[],
                                    schema_json: None,
                                    defer_schema_until_answer: false,
                                    loop_guard_enabled,
                                    thinking_budget,
                                    starts_in_thinking,
                                    cancel: Some(&cancel_blocking),
                                };
                                run_generation_sync(&active, &cfg, |piece| {
                                    let delta_msg = json!({
                                        "type": "response.output_text.delta",
                                        "stream_id": stream_val_c,
                                        "response_id": rid_blocking,
                                        "output_index": 0,
                                        "content_index": 0,
                                        "delta": piece,
                                    })
                                    .to_string();
                                    tx_blocking.blocking_send(WsWorkerMsg::Json(delta_msg)).is_ok()
                                })
                            })
                            .await;

                            match res {
                                Ok(Ok(outcome)) if outcome.stop_reason == StopReason::Cancelled => {
                                    record_outcome_metrics(&state_c.metrics, &outcome);
                                    let cancelled = json!({
                                        "type": "response.cancelled",
                                        "stream_id": stream_val,
                                        "response": {
                                            "id": rid_c,
                                            "object": "response",
                                            "status": "cancelled",
                                            "model": model_name,
                                        }
                                    })
                                    .to_string();
                                    let _ = tx_c.send(WsWorkerMsg::Json(cancelled)).await; // ignore: socket may close concurrently.
                                    let _ = tx_c.send(WsWorkerMsg::Finished { // ignore: socket may close concurrently.
                                        stream_key: sk_c,
                                        response_id: rid_c,
                                        transcript: None,
                                    }).await;
                                }
                                Ok(Ok(outcome)) => {
                                    record_outcome_metrics(&state_c.metrics, &outcome);
                                    let done_text = json!({
                                        "type": "response.output_text.done",
                                        "stream_id": stream_val,
                                        "response_id": rid_c,
                                        "output_index": 0,
                                        "content_index": 0,
                                        "text": outcome.text,
                                    })
                                    .to_string();
                                    let _ = tx_c.send(WsWorkerMsg::Json(done_text)).await; // ignore: socket may close during flush.

                                    let completed = json!({
                                        "type": "response.completed",
                                        "stream_id": stream_val,
                                        "response": {
                                            "id": rid_c,
                                            "object": "response",
                                            "status": "completed",
                                            "model": model_name,
                                            "output": [{
                                                "type": "message",
                                                "role": "assistant",
                                                "content": [{ "type": "output_text", "text": outcome.text }],
                                            }],
                                            "usage": {
                                                "input_tokens": outcome.prompt_tokens,
                                                "output_tokens": outcome.completion_tokens,
                                                "total_tokens": outcome.prompt_tokens + outcome.completion_tokens,
                                            }
                                        }
                                    })
                                    .to_string();
                                    let _ = tx_c.send(WsWorkerMsg::Json(completed)).await; // ignore: socket may close during flush.

                                    let transcript = format!("{full_prompt}\n{}", outcome.text);
                                    let _ = tx_c.send(WsWorkerMsg::Finished { // ignore: socket may close during flush.
                                        stream_key: sk_c,
                                        response_id: rid_c,
                                        transcript: Some(transcript),
                                    }).await;
                                }
                                _ => {
                                    req_metrics.mark_error();
                                    let err_json = json!({
                                        "type": "error",
                                        "stream_id": stream_val,
                                        "error": { "code": "generation_failed", "message": "response generation failed" }
                                    })
                                    .to_string();
                                    let _ = tx_c.send(WsWorkerMsg::Json(err_json)).await; // ignore: socket may already have closed.
                                    let _ = tx_c.send(WsWorkerMsg::Finished { // ignore: socket may already have closed.
                                        stream_key: sk_c,
                                        response_id: rid_c,
                                        transcript: None,
                                    }).await;
                                }
                            }
                        });
                    }
                }
            }
        }
    }

    for (_, task) in active_tasks {
        task.cancel.store(true, Ordering::Release);
    }
}
