use crate::lifecycle::{
    ActiveModel, CountedBody, LifecycleError, ModelSupervisor, ModelTarget,
};
use crate::tool_stream::{ToolStreamEmitter, ToolStreamEvent, Utf8ChunkDecoder};
use athanor_quant::Tokenizer;
use athanor_runtime::qwen4::{Qwen4SamplingParams, sampling::sample_logits};
use athanor_sched::spec::SplitMix64;
use athanor_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, MaskResult, TokenBitmask};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Json, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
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

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub ws_idle_timeout: Duration,
    pub idle_unload_after: Duration,
    pub max_ws_active_responses: usize,
    pub max_ws_stream_slots: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            ws_idle_timeout: Duration::from_secs(300),
            idle_unload_after: Duration::ZERO,
            max_ws_active_responses: DEFAULT_MAX_WS_ACTIVE_RESPONSES,
            max_ws_stream_slots: DEFAULT_MAX_WS_STREAM_SLOTS,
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
}

impl AppState {
    pub fn new(supervisor: ModelSupervisor, config: ServerConfig) -> Self {
        Self {
            supervisor,
            config,
            responses: Arc::new(Mutex::new(ResponseHistory::default())),
            req_counter: Arc::new(AtomicU64::new(1)),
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
        .route("/v1/models", get(list_models_handler))
        .route("/v1/models/switch", post(switch_model_handler))
        .route("/v1/models/unload", post(unload_model_handler))
        .route("/v1/models/reload", post(reload_model_handler))
        .route("/v1/chat/completions", post(openai_chat_completions))
        .route("/v1/completions", post(openai_completions))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(anthropic_count_tokens))
        .route("/v1/responses", get(ws_responses_handler))
        .with_state(state)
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
    synthetic: bool,
}

async fn switch_model_handler(
    State(state): State<AppState>,
    Json(req): Json<SwitchRequest>,
) -> Response {
    let target = ModelTarget::parse(&req.model, req.synthetic);
    let model_id = req.id.unwrap_or_else(|| target.display_id());
    match state.supervisor.switch_model(model_id.clone(), target).await {
        Ok(active) => (
            StatusCode::OK,
            Json(json!({
                "status": "serving",
                "model": active.id,
                "stage_history": state.supervisor.stage_history(),
                "vram_plan": active.vram_plan,
            })),
        )
            .into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": err.to_string(),
                "state": state.supervisor.state(),
                "active_model": state.supervisor.active_model_id(),
                "stage_history": state.supervisor.stage_history(),
            })),
        )
            .into_response(),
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

#[derive(Clone, Copy, Debug, Default)]
struct SamplingOverrides {
    top_p: Option<f32>,
    top_k: Option<usize>,
    seed: Option<u64>,
}

impl SamplingOverrides {
    fn into_qwen4_params(self, temperature: f32) -> Qwen4SamplingParams {
        Qwen4SamplingParams {
            temperature,
            top_k: self.top_k.unwrap_or(0),
            top_p: self.top_p.unwrap_or(1.0),
            repetition_penalty: 1.0,
            seed: self.seed.unwrap_or(0x4154_484E_4F52_0001),
        }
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
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<StringOrVec>,
    #[serde(default)]
    response_format: Option<ChatResponseFormat>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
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
    stream: Option<bool>,
    #[serde(default)]
    stop: Option<StringOrVec>,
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
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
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

fn format_openai_prompt(messages: &[ChatMessageInput], tools: Option<&[Value]>) -> String {
    let mut prompt = String::new();
    if let Some(tool_list) = tools
        && !tool_list.is_empty()
    {
        prompt.push_str("<|system|>\nTools: ");
        prompt.push_str(&serde_json::to_string(tool_list).unwrap_or_default());
        prompt.push('\n');
    }
    for msg in messages {
        prompt.push_str("<|");
        prompt.push_str(&msg.role);
        prompt.push_str("|>\n");
        prompt.push_str(&extract_text_from_value(&msg.content));
        prompt.push('\n');
    }
    prompt.push_str("<|assistant|>\n");
    prompt
}

fn format_anthropic_prompt(
    system: Option<&Value>,
    messages: &[AnthropicMessageInput],
    tools: Option<&[Value]>,
) -> String {
    let mut prompt = String::new();
    if let Some(sys) = system {
        let sys_text = extract_text_from_value(sys);
        if !sys_text.is_empty() {
            prompt.push_str("System: ");
            prompt.push_str(&sys_text);
            prompt.push('\n');
        }
    }
    if let Some(tool_list) = tools
        && !tool_list.is_empty()
    {
        prompt.push_str("Tools: ");
        prompt.push_str(&serde_json::to_string(tool_list).unwrap_or_default());
        prompt.push('\n');
    }
    for msg in messages {
        prompt.push_str(&msg.role);
        prompt.push_str(": ");
        prompt.push_str(&extract_text_from_value(&msg.content));
        prompt.push('\n');
    }
    prompt.push_str("assistant: ");
    prompt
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
}

struct GenerationOutcome {
    text: String,
    prompt_tokens: usize,
    completion_tokens: usize,
    stop_reason: StopReason,
}

#[allow(clippy::too_many_arguments)]
fn run_generation_sync(
    active: &Arc<ActiveModel>,
    prompt_tokens: &[u32],
    max_new_tokens: u32,
    temperature: f32,
    sampling: SamplingOverrides,
    stop_sequences: &[String],
    schema_json: Option<&str>,
    cancel: Option<&AtomicBool>,
    mut on_piece: impl FnMut(&str) -> bool,
) -> Result<GenerationOutcome, String> {
    let mut automaton = if let Some(schema) = schema_json {
        Some(
            JsonSchemaAutomaton::new(schema, Arc::clone(&active.trie))
                .map_err(|e| format!("invalid json schema: {e}"))?,
        )
    } else {
        None
    };

    let slot = active.checkout_slot();
    let _lease = SequenceLease {
        active: Arc::clone(active),
        slot,
    };

    let effective_prompt: Vec<u32> = if prompt_tokens.is_empty() {
        vec![active.config.bos_token_id.unwrap_or(0)]
    } else {
        prompt_tokens.to_vec()
    };

    if max_new_tokens == 0 {
        return Ok(GenerationOutcome {
            text: String::new(),
            prompt_tokens: prompt_tokens.len(),
            completion_tokens: 0,
            stop_reason: StopReason::Length,
        });
    }

    let sampling_params = sampling.into_qwen4_params(temperature);
    let mut utf8 = Utf8ChunkDecoder::default();
    let mut generated = String::new();
    let mut completion_tokens = 0usize;
    let mut stop_reason = StopReason::Length;

    let prefill_res = {
        let mut model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        if model.is_qwen4() {
            let bos_id = active.config.bos_token_id;
            model
                .try_generate_qwen4_stream(
                    &effective_prompt,
                    max_new_tokens as usize,
                    true,
                    &sampling_params,
                    automaton.as_mut(),
                    cancel,
                    |tok| {
                        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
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
                        if let Some(reason) =
                            push_piece_with_stops(&mut generated, &piece, stop_sequences, &mut on_piece)
                        {
                            stop_reason = reason;
                            return false;
                        }
                        if schema_json.is_some() {
                            let t = generated.trim();
                            if (t.ends_with('}') || t.ends_with(']'))
                                && serde_json::from_str::<Value>(t).is_ok()
                            {
                                stop_reason = StopReason::Eos;
                                return false;
                            }
                        }
                        true
                    },
                )
                .map_err(|e| e.to_string())?;

            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) && stop_reason == StopReason::Length
            {
                stop_reason = StopReason::Cancelled;
            }
            let tail = utf8.finish();
            if !tail.is_empty() && stop_reason != StopReason::Cancelled {
                generated.push_str(&tail);
                let _ = on_piece(&tail); // ignore: downstream receiver may already have closed.
            }
            return Ok(GenerationOutcome {
                text: generated,
                prompt_tokens: prompt_tokens.len(),
                completion_tokens,
                stop_reason,
            });
        }
        model
            .prefill(slot, &effective_prompt)
            .map_err(|e| e.to_string())?
    };

    let vocab = active.trie.vocab_size();
    let mut bitmask = TokenBitmask::new(vocab);
    let mut forced_mask = TokenBitmask::new(vocab);
    let mut rng = SplitMix64(
        sampling
            .seed
            .unwrap_or_else(|| (slot as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
    );

    let first_tok = if let Some(auto) = automaton.as_mut() {
        match auto.compute_mask_into(&mut bitmask).map_err(|e| e.to_string())? {
            MaskResult::Terminated => None,
            MaskResult::AllAllowed => {
                sample_logits(&prefill_res.logits, None, None, &[], &sampling_params, &mut rng)
            }
            MaskResult::ForcedTokens(toks) => {
                sample_logits(&prefill_res.logits, None, Some(toks), &[], &sampling_params, &mut rng)
            }
            MaskResult::Bitmask(_) => sample_logits(
                &prefill_res.logits,
                Some(&bitmask),
                None,
                &[],
                &sampling_params,
                &mut rng,
            ),
        }
    } else if temperature <= 0.0 {
        Some(prefill_res.next_token)
    } else {
        sample_logits(&prefill_res.logits, None, None, &[], &sampling_params, &mut rng)
    };

    let Some(mut cur_tok) = first_tok else {
        return Ok(GenerationOutcome {
            text: generated,
            prompt_tokens: prompt_tokens.len(),
            completion_tokens: 0,
            stop_reason: StopReason::Eos,
        });
    };

    for step in 0..max_new_tokens {
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            stop_reason = StopReason::Cancelled;
            break;
        }
        if step > 0 {
            let mask_words_active = if let Some(auto) = automaton.as_mut() {
                match auto.compute_mask_into(&mut bitmask).map_err(|e| e.to_string())? {
                    MaskResult::Terminated => {
                        stop_reason = StopReason::Eos;
                        break;
                    }
                    MaskResult::AllAllowed => 0,
                    MaskResult::ForcedTokens(toks) => {
                        let Some(&first_forced) = toks.first() else {
                            stop_reason = StopReason::Eos;
                            break;
                        };
                        forced_mask.clear();
                        forced_mask.allow_token(first_forced);
                        2
                    }
                    MaskResult::Bitmask(_) => 1,
                }
            } else {
                0
            };

            let step_res = {
                let mut model = active.model.lock().unwrap_or_else(|p| p.into_inner());
                model
                    .decode_step(slot, cur_tok)
                    .map_err(|e| e.to_string())?
            };

            let next_tok_opt = if mask_words_active == 1 {
                if bitmask.is_allowed(step_res.next_token) && temperature <= 0.0 {
                    Some(step_res.next_token)
                } else {
                    sample_logits(
                        &step_res.logits,
                        Some(&bitmask),
                        None,
                        &[],
                        &sampling_params,
                        &mut rng,
                    )
                }
            } else if mask_words_active == 2 {
                if forced_mask.is_allowed(step_res.next_token) && temperature <= 0.0 {
                    Some(step_res.next_token)
                } else {
                    sample_logits(
                        &step_res.logits,
                        Some(&forced_mask),
                        None,
                        &[],
                        &sampling_params,
                        &mut rng,
                    )
                }
            } else if temperature <= 0.0 {
                Some(step_res.next_token)
            } else {
                sample_logits(
                    &step_res.logits,
                    None,
                    None,
                    &[],
                    &sampling_params,
                    &mut rng,
                )
            };

            let Some(chosen) = next_tok_opt else {
                stop_reason = StopReason::Eos;
                break;
            };
            cur_tok = chosen;
        }

        if let Some(auto) = automaton.as_mut() {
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
        let piece = {
            let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
            decode_token_piece(model.tokenizer(), cur_tok, &mut utf8)
        };
        if let Some(reason) =
            push_piece_with_stops(&mut generated, &piece, stop_sequences, &mut on_piece)
        {
            stop_reason = reason;
            break;
        }

        if let Some(auto) = automaton.as_ref()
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

    Ok(GenerationOutcome {
        text: generated,
        prompt_tokens: prompt_tokens.len(),
        completion_tokens,
        stop_reason,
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
    let (active, in_use_guard) = match state.supervisor.acquire_for_request().await {
        Ok(pair) => pair,
        Err(err) => return lifecycle_err_response(err, false),
    };

    let schema_json = match extract_schema_json(req.response_format.as_ref()) {
        Ok(s) => s,
        Err(msg) => return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
    };

    let prompt_str = format_openai_prompt(&req.messages, req.tools.as_deref());
    let prompt_tokens = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        model.tokenizer().encode(&prompt_str, true)
    };
    let max_ctx = active.config.max_seq_len as usize;
    if prompt_tokens.len() > max_ctx {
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
    };
    let stop_seqs = req.stop.map(StringOrVec::into_vec).unwrap_or_default();
    let model_name = req.model.unwrap_or_else(|| active.id.clone());
    let chat_id = state.next_id("chatcmpl");
    let created = unix_timestamp();

    if req.stream.unwrap_or(false) {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let active_c = Arc::clone(&active);
        let model_c = model_name.clone();
        let chat_c = chat_id.clone();

        tokio::task::spawn_blocking(move || {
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

            let mut emitter = ToolStreamEmitter::new();
            let gen_res = run_generation_sync(
                &active_c,
                &prompt_tokens,
                max_new,
                temperature,
                sampling,
                &stop_seqs,
                schema_json.as_deref(),
                None,
                |piece| {
                    let evs = emitter.push_str(piece);
                    push_openai_tool_events(evs, &chat_c, created, &model_c, &tx)
                },
            );

            let tail_evs = emitter.finish();
            let _ = push_openai_tool_events(tail_evs, &chat_c, created, &model_c, &tx); // ignore: receiver may close early.

            let finish_reason = match &gen_res {
                Ok(out) if !emitter.completed_calls().is_empty() => "tool_calls",
                Ok(out) if out.stop_reason == StopReason::Length => "length",
                _ => "stop",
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
        return Sse::new(body_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let gen_res = tokio::task::spawn_blocking(move || {
        let _hold = in_use_guard;
        run_generation_sync(
            &active,
            &prompt_tokens,
            max_new,
            temperature,
            sampling,
            &stop_seqs,
            schema_json.as_deref(),
            None,
            |_| true,
        )
    })
    .await;

    let outcome = match gen_res {
        Ok(Ok(out)) => out,
        Ok(Err(msg)) => return json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
        Err(join_err) => {
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                join_err.to_string(),
            );
        }
    };

    let mut emitter = ToolStreamEmitter::new();
    let mut text = String::new();
    let mut reasoning = String::new();
    for ev in emitter
        .push_str(&outcome.text)
        .into_iter()
        .chain(emitter.finish())
    {
        match ev {
            ToolStreamEvent::TextDelta(t) => text.push_str(&t),
            ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
            _ => {}
        }
    }
    let tool_calls = emitter.into_completed_calls();
    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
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

    (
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
        .into_response()
}

async fn openai_completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let (active, in_use_guard) = match state.supervisor.acquire_for_request().await {
        Ok(pair) => pair,
        Err(err) => return lifecycle_err_response(err, false),
    };

    let prompt_str = req.prompt.into_vec().join("\n");
    let prompt_tokens = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        model.tokenizer().encode(&prompt_str, true)
    };
    let max_ctx = active.config.max_seq_len as usize;
    if prompt_tokens.len() > max_ctx {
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
    };
    let stop_seqs = req.stop.map(StringOrVec::into_vec).unwrap_or_default();
    let model_name = req.model.unwrap_or_else(|| active.id.clone());
    let cmpl_id = state.next_id("cmpl");
    let created = unix_timestamp();

    if req.stream.unwrap_or(false) {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let active_c = Arc::clone(&active);
        let model_c = model_name.clone();
        let id_c = cmpl_id.clone();

        tokio::task::spawn_blocking(move || {
            let res = run_generation_sync(
                &active_c,
                &prompt_tokens,
                max_new,
                temperature,
                sampling,
                &stop_seqs,
                None,
                None,
                |piece| {
                    let payload = json!({
                        "id": id_c,
                        "object": "text_completion",
                        "created": created,
                        "model": model_c,
                        "choices": [{ "text": piece, "index": 0, "finish_reason": null }]
                    });
                    tx.blocking_send(Ok(Event::default().data(payload.to_string())))
                        .is_ok()
                },
            );
            let finish_reason = match res {
                Ok(out) if out.stop_reason == StopReason::Length => "length",
                _ => "stop",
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
        return Sse::new(body_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let res = tokio::task::spawn_blocking(move || {
        let _hold = in_use_guard;
        run_generation_sync(
            &active,
            &prompt_tokens,
            max_new,
            temperature,
            sampling,
            &stop_seqs,
            None,
            None,
            |_| true,
        )
    })
    .await;

    match res {
        Ok(Ok(outcome)) => {
            let finish_reason = if outcome.stop_reason == StopReason::Length {
                "length"
            } else {
                "stop"
            };
            (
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
                .into_response()
        }
        Ok(Err(msg)) => json_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg),
        Err(err) => json_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", err.to_string()),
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
    let prompt_str =
        format_anthropic_prompt(req.system.as_ref(), &req.messages, req.tools.as_deref());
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
    let (active, in_use_guard) = match state.supervisor.acquire_for_request().await {
        Ok(pair) => pair,
        Err(err) => return lifecycle_err_response(err, true),
    };

    let prompt_str =
        format_anthropic_prompt(req.system.as_ref(), &req.messages, req.tools.as_deref());
    let prompt_tokens = {
        let model = active.model.lock().unwrap_or_else(|p| p.into_inner());
        model.tokenizer().encode(&prompt_str, true)
    };
    let max_ctx = active.config.max_seq_len as usize;
    if prompt_tokens.len() > max_ctx {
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
    };
    let stop_seqs = req.stop_sequences.unwrap_or_default();
    let model_name = req.model.unwrap_or_else(|| active.id.clone());
    let msg_id = state.next_id("msg");

    if req.stream.unwrap_or(false) {
        let (tx, rx) = mpsc::channel::<Result<Event, Infallible>>(64);
        let active_c = Arc::clone(&active);
        let model_c = model_name.clone();
        let id_c = msg_id.clone();
        let input_tokens = prompt_tokens.len();

        tokio::task::spawn_blocking(move || {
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

            let mut block_open = false;
            let mut block_index = 0usize;
            let mut emitter = ToolStreamEmitter::new();

            let mut emit_evs = |evs: Vec<ToolStreamEvent>| -> bool {
                for ev in evs {
                    match ev {
                        ToolStreamEvent::TextDelta(t) => {
                            if !block_open {
                                let open_ev = json!({
                                    "type": "content_block_start",
                                    "index": block_index,
                                    "content_block": { "type": "text", "text": "" }
                                });
                                if !send_anthropic_event(&tx, "content_block_start", open_ev) {
                                    return false;
                                }
                                block_open = true;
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
                            if block_open {
                                let stop_ev = json!({
                                    "type": "content_block_stop",
                                    "index": block_index
                                });
                                if !send_anthropic_event(&tx, "content_block_stop", stop_ev) {
                                    return false;
                                }
                                block_index += 1;
                                block_open = false;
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
                            block_open = true;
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
                            if block_open {
                                let stop_ev = json!({
                                    "type": "content_block_stop",
                                    "index": block_index
                                });
                                if !send_anthropic_event(&tx, "content_block_stop", stop_ev) {
                                    return false;
                                }
                                block_index += 1;
                                block_open = false;
                            }
                        }
                        ToolStreamEvent::ReasoningDelta(_) => {}
                    }
                }
                true
            };

            let gen_res = run_generation_sync(
                &active_c,
                &prompt_tokens,
                max_new,
                temperature,
                sampling,
                &stop_seqs,
                None,
                None,
                |piece| emit_evs(emitter.push_str(piece)),
            );

            let tail_evs = emitter.finish();
            let _ = emit_evs(tail_evs); // ignore: client disconnect checked on terminal event.

            if !block_open && block_index == 0 {
                let open_ev = json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": { "type": "text", "text": "" }
                });
                if !send_anthropic_event(&tx, "content_block_start", open_ev) {
                    return;
                }
                block_open = true;
            }
            if block_open {
                let stop_ev = json!({
                    "type": "content_block_stop",
                    "index": block_index
                });
                if !send_anthropic_event(&tx, "content_block_stop", stop_ev) {
                    return;
                }
            }

            let has_tools = !emitter.completed_calls().is_empty();
            let (stop_reason, output_tokens) = match gen_res {
                Ok(out) => {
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
                Err(_) => ("end_turn", 0),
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
        return Sse::new(body_stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let gen_res = tokio::task::spawn_blocking(move || {
        let _hold = in_use_guard;
        run_generation_sync(
            &active,
            &prompt_tokens,
            max_new,
            temperature,
            sampling,
            &stop_seqs,
            None,
            None,
            |_| true,
        )
    })
    .await;

    let outcome = match gen_res {
        Ok(Ok(out)) => out,
        Ok(Err(msg)) => {
            return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
        }
        Err(err) => {
            return anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", err.to_string());
        }
    };

    let mut emitter = ToolStreamEmitter::new();
    let mut text = String::new();
    for ev in emitter
        .push_str(&outcome.text)
        .into_iter()
        .chain(emitter.finish())
    {
        if let ToolStreamEvent::TextDelta(t) = ev {
            text.push_str(&t);
        }
    }
    let tool_calls = emitter.into_completed_calls();
    let mut blocks = Vec::new();
    if !text.is_empty() || tool_calls.is_empty() {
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

    (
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
        .into_response()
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
                        };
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
                            let Ok((active, in_use_guard)) = state_c.supervisor.acquire_for_request().await else {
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
                                run_generation_sync(
                                    &active,
                                    &prompt_tokens,
                                    max_new,
                                    temperature,
                                    sampling,
                                    &[],
                                    None,
                                    Some(&cancel_blocking),
                                    |piece| {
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
                                    },
                                )
                            })
                            .await;

                            match res {
                                Ok(Ok(outcome)) if outcome.stop_reason == StopReason::Cancelled => {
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
