use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const STOPS: &[&str] = &["</parameter>", "</function>", "</tool_call>", "</think>"];
const TEXT_OPEN_TAGS: &[&str] = &["<tool_call>", "<think>"];
const TOOL_BODY_TAGS: &[&str] = &["</tool_call>", "<function="];
const FN_BODY_TAGS: &[&str] = &["</function>", "<parameter="];

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolStreamEvent {
    TextDelta(String),
    ReasoningDelta(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolArgumentsDelta {
        index: usize,
        delta: String,
    },
    ToolCallEnd {
        index: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl ParsedToolCall {
    pub fn arguments_value(&self) -> Result<Value, serde_json::Error> {
        serde_json::from_str(&self.arguments)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParseMode {
    Text,
    InThink,
    InToolCall,
    InFunction,
    InParameter,
}

struct ActiveToolCall {
    index: usize,
    id: String,
    name: String,
    args_json: String,
    param_count: usize,
    current_param_value: String,
}

pub struct ToolStreamEmitter {
    mode: ParseMode,
    buf: String,
    active: Option<ActiveToolCall>,
    completed: Vec<ParsedToolCall>,
}

impl Default for ToolStreamEmitter {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolStreamEmitter {
    pub fn new() -> Self {
        Self {
            mode: ParseMode::Text,
            buf: String::new(),
            active: None,
            completed: Vec::new(),
        }
    }

    pub fn push_str(&mut self, chunk: &str) -> Vec<ToolStreamEvent> {
        self.buf.push_str(chunk);
        let mut events = Vec::new();

        loop {
            match self.mode {
                ParseMode::Text => {
                    let next_tool = self.buf.find("<tool_call>");
                    let next_think = self.buf.find("<think>");
                    let earliest = match (next_tool, next_think) {
                        (Some(a), Some(b)) => {
                            if a <= b {
                                Some((a, "<tool_call>", ParseMode::InToolCall))
                            } else {
                                Some((b, "<think>", ParseMode::InThink))
                            }
                        }
                        (Some(a), None) => Some((a, "<tool_call>", ParseMode::InToolCall)),
                        (None, Some(b)) => Some((b, "<think>", ParseMode::InThink)),
                        (None, None) => None,
                    };

                    if let Some((idx, tag, next_mode)) = earliest {
                        if idx > 0 {
                            events.push(ToolStreamEvent::TextDelta(self.buf[..idx].to_string()));
                        }
                        self.buf.drain(..idx + tag.len());
                        self.mode = next_mode;
                        continue;
                    }

                    let hold = trailing_prefix_len(&self.buf, TEXT_OPEN_TAGS);
                    let safe_end = self.buf.len() - hold;
                    if safe_end > 0 {
                        events.push(ToolStreamEvent::TextDelta(self.buf[..safe_end].to_string()));
                        self.buf.drain(..safe_end);
                    }
                    break;
                }
                ParseMode::InThink => {
                    if let Some(idx) = self.buf.find("</think>") {
                        if idx > 0 {
                            events.push(ToolStreamEvent::ReasoningDelta(
                                self.buf[..idx].to_string(),
                            ));
                        }
                        self.buf.drain(..idx + "</think>".len());
                        self.mode = ParseMode::Text;
                        continue;
                    }
                    let hold = trailing_prefix_len(&self.buf, STOPS);
                    let safe_end = self.buf.len() - hold;
                    if safe_end > 0 {
                        events.push(ToolStreamEvent::ReasoningDelta(
                            self.buf[..safe_end].to_string(),
                        ));
                        self.buf.drain(..safe_end);
                    }
                    break;
                }
                ParseMode::InToolCall => {
                    trim_leading_ascii_ws(&mut self.buf);
                    if self.buf.is_empty() {
                        break;
                    }
                    if self.buf.starts_with("</tool_call>") {
                        self.buf.drain(.."</tool_call>".len());
                        self.mode = ParseMode::Text;
                        continue;
                    }
                    if let Some(after) = self.buf.strip_prefix("<function=") {
                        if let Some(rel_gt) = after.find('>') {
                            let name = after[..rel_gt].trim().to_string();
                            let drain_len = "<function=".len() + rel_gt + 1;
                            self.buf.drain(..drain_len);
                            let index = self.completed.len();
                            let id = format!("call_{index}");
                            events.push(ToolStreamEvent::ToolCallStart {
                                index,
                                id: id.clone(),
                                name: name.clone(),
                            });
                            events.push(ToolStreamEvent::ToolArgumentsDelta {
                                index,
                                delta: "{".to_string(),
                            });
                            self.active = Some(ActiveToolCall {
                                index,
                                id,
                                name,
                                args_json: "{".to_string(),
                                param_count: 0,
                                current_param_value: String::new(),
                            });
                            self.mode = ParseMode::InFunction;
                            continue;
                        }
                        break;
                    }
                    if is_prefix_of_any(&self.buf, TOOL_BODY_TAGS) {
                        break;
                    }
                    if let Some(lt) = self.buf.find('<') {
                        if lt > 0 {
                            self.buf.drain(..lt);
                            continue;
                        }
                        self.buf.drain(..1);
                        continue;
                    }
                    self.buf.clear();
                    break;
                }
                ParseMode::InFunction => {
                    trim_leading_ascii_ws(&mut self.buf);
                    if self.buf.is_empty() {
                        break;
                    }
                    if self.buf.starts_with("</function>") {
                        self.buf.drain(.."</function>".len());
                        self.close_active_function(&mut events);
                        self.mode = ParseMode::InToolCall;
                        continue;
                    }
                    if let Some(after) = self.buf.strip_prefix("<parameter=") {
                        if let Some(rel_gt) = after.find('>') {
                            let key = after[..rel_gt].trim().to_string();
                            let drain_len = "<parameter=".len() + rel_gt + 1;
                            self.buf.drain(..drain_len);

                            if let Some(active) = self.active.as_mut() {
                                let quoted_key = serde_json::to_string(&key).unwrap_or_default();
                                let mut delta = String::with_capacity(quoted_key.len() + 4);
                                if active.param_count > 0 {
                                    delta.push(',');
                                }
                                delta.push_str(&quoted_key);
                                delta.push_str(":\"");
                                active.args_json.push_str(&delta);
                                active.param_count += 1;
                                active.current_param_value.clear();
                                events.push(ToolStreamEvent::ToolArgumentsDelta {
                                    index: active.index,
                                    delta,
                                });
                            }
                            self.mode = ParseMode::InParameter;
                            continue;
                        }
                        break;
                    }
                    if is_prefix_of_any(&self.buf, FN_BODY_TAGS) {
                        break;
                    }
                    if let Some(lt) = self.buf.find('<') {
                        if lt > 0 {
                            self.buf.drain(..lt);
                            continue;
                        }
                        self.buf.drain(..1);
                        continue;
                    }
                    self.buf.clear();
                    break;
                }
                ParseMode::InParameter => {
                    if let Some(idx) = self.buf.find("</parameter>") {
                        let raw_val = self.buf[..idx].to_string();
                        self.emit_param_fragment(&raw_val, &mut events);
                        self.close_active_param(&mut events);
                        self.buf.drain(..idx + "</parameter>".len());
                        self.mode = ParseMode::InFunction;
                        continue;
                    }

                    let hold = trailing_prefix_len(&self.buf, STOPS);
                    let safe_end = self.buf.len() - hold;
                    if safe_end > 0 {
                        let raw_val = self.buf[..safe_end].to_string();
                        self.emit_param_fragment(&raw_val, &mut events);
                        self.buf.drain(..safe_end);
                    }
                    break;
                }
            }
        }

        events
    }

    pub fn finish(&mut self) -> Vec<ToolStreamEvent> {
        let mut events = Vec::new();
        match self.mode {
            ParseMode::Text => {
                if !self.buf.is_empty() {
                    events.push(ToolStreamEvent::TextDelta(std::mem::take(&mut self.buf)));
                }
            }
            ParseMode::InThink => {
                if !self.buf.is_empty() {
                    events.push(ToolStreamEvent::ReasoningDelta(std::mem::take(
                        &mut self.buf,
                    )));
                }
                self.mode = ParseMode::Text;
            }
            ParseMode::InParameter => {
                let tail = std::mem::take(&mut self.buf);
                self.emit_param_fragment(&tail, &mut events);
                self.close_active_param(&mut events);
                self.close_active_function(&mut events);
                self.mode = ParseMode::Text;
            }
            ParseMode::InFunction => {
                self.buf.clear();
                self.close_active_function(&mut events);
                self.mode = ParseMode::Text;
            }
            ParseMode::InToolCall => {
                self.buf.clear();
                self.mode = ParseMode::Text;
            }
        }
        events
    }

    pub fn completed_calls(&self) -> &[ParsedToolCall] {
        &self.completed
    }

    pub fn into_completed_calls(self) -> Vec<ParsedToolCall> {
        self.completed
    }

    fn emit_param_fragment(&mut self, fragment: &str, events: &mut Vec<ToolStreamEvent>) {
        if fragment.is_empty() {
            return;
        }
        if let Some(active) = self.active.as_mut() {
            active.current_param_value.push_str(fragment);
            let escaped = escape_json_str_inner(fragment);
            if !escaped.is_empty() {
                active.args_json.push_str(&escaped);
                events.push(ToolStreamEvent::ToolArgumentsDelta {
                    index: active.index,
                    delta: escaped,
                });
            }
        }
    }

    fn close_active_param(&mut self, events: &mut Vec<ToolStreamEvent>) {
        if let Some(active) = self.active.as_mut() {
            active.args_json.push('"');
            events.push(ToolStreamEvent::ToolArgumentsDelta {
                index: active.index,
                delta: "\"".to_string(),
            });
            active.current_param_value.clear();
        }
    }

    fn close_active_function(&mut self, events: &mut Vec<ToolStreamEvent>) {
        if let Some(mut active) = self.active.take() {
            active.args_json.push('}');
            events.push(ToolStreamEvent::ToolArgumentsDelta {
                index: active.index,
                delta: "}".to_string(),
            });
            events.push(ToolStreamEvent::ToolCallEnd {
                index: active.index,
            });
            self.completed.push(ParsedToolCall {
                index: active.index,
                id: active.id,
                name: active.name,
                arguments: active.args_json,
            });
        }
    }
}

/// Incremental UTF-8 decoder that buffers incomplete multi-byte sequences across token boundaries.
#[derive(Default)]
pub struct Utf8ChunkDecoder {
    pending: Vec<u8>,
}

impl Utf8ChunkDecoder {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid = std::str::from_utf8(&self.pending[..valid_up_to])
                            .unwrap_or_default();
                        out.push_str(valid);
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(invalid_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..invalid_len);
                    } else {
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

fn escape_json_str_inner(s: &str) -> String {
    let quoted = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    quoted[1..quoted.len() - 1].to_string()
}

fn trim_leading_ascii_ws(s: &mut String) {
    let offset = s
        .as_bytes()
        .iter()
        .position(|b| !matches!(b, b' ' | b'\n' | b'\r' | b'\t'))
        .unwrap_or(s.len());
    if offset > 0 {
        s.drain(..offset);
    }
}

fn trailing_prefix_len(buf: &str, patterns: &[&str]) -> usize {
    let bytes = buf.as_bytes();
    let max_check = patterns
        .iter()
        .map(|p| p.len().saturating_sub(1))
        .max()
        .unwrap_or(0)
        .min(bytes.len());
    for len in (1..=max_check).rev() {
        let suffix = &bytes[bytes.len() - len..];
        if patterns.iter().any(|p| p.as_bytes().starts_with(suffix)) {
            return len;
        }
    }
    0
}

fn is_prefix_of_any(buf: &str, patterns: &[&str]) -> bool {
    patterns.iter().any(|p| p.starts_with(buf))
}
