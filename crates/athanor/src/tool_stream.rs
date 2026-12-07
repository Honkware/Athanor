use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashSet};

pub const STOPS: &[&str] = &["</parameter>", "</function>", "</tool_call>", "</think>"];
const TOOL_OPEN_TAG: &str = "<tool_call>";
const MISTRAL_OPEN_TAG: &str = "[TOOL_CALLS]";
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
    InMistralStart,
    InToolJson { from_mistral: bool },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct JsonScanState {
    cursor: usize,
    depth: usize,
    in_string: bool,
    escaped: bool,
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
    think_open: String,
    think_close: String,
    tools_enabled: bool,
    json_scan: JsonScanState,
}

impl Default for ToolStreamEmitter {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolStreamEmitter {
    pub fn new() -> Self {
        Self::with_thinking_tags("<think>", "</think>")
    }

    pub fn with_thinking_tags(open: impl Into<String>, close: impl Into<String>) -> Self {
        Self {
            mode: ParseMode::Text,
            buf: String::new(),
            active: None,
            completed: Vec::new(),
            think_open: open.into(),
            think_close: close.into(),
            tools_enabled: true,
            json_scan: JsonScanState::default(),
        }
    }

    pub fn new_in_thinking(open: impl Into<String>, close: impl Into<String>) -> Self {
        let open = open.into();
        let close = close.into();
        let mode = if close.is_empty() {
            ParseMode::Text
        } else {
            ParseMode::InThink
        };
        Self {
            mode,
            buf: String::new(),
            active: None,
            completed: Vec::new(),
            think_open: open,
            think_close: close,
            tools_enabled: true,
            json_scan: JsonScanState::default(),
        }
    }

    pub fn set_tools_enabled(&mut self, enabled: bool) {
        self.tools_enabled = enabled;
    }

    pub fn push_str(&mut self, chunk: &str) -> Vec<ToolStreamEvent> {
        self.buf.push_str(chunk);
        let mut events = Vec::new();

        loop {
            match self.mode {
                ParseMode::Text => {
                    let think_active =
                        !self.think_open.is_empty() && !self.think_close.is_empty();
                    let mut earliest: Option<(usize, usize, ParseMode)> = None;

                    if think_active && let Some(idx) = self.buf.find(&self.think_open) {
                        earliest = Some((idx, self.think_open.len(), ParseMode::InThink));
                    }
                    if self.tools_enabled {
                        if let Some(idx) = self.buf.find(TOOL_OPEN_TAG)
                            && earliest.is_none_or(|(best, _, _)| idx < best)
                        {
                            earliest = Some((idx, TOOL_OPEN_TAG.len(), ParseMode::InToolCall));
                        }
                        if let Some(idx) = self.buf.find(MISTRAL_OPEN_TAG)
                            && earliest.is_none_or(|(best, _, _)| idx < best)
                        {
                            earliest =
                                Some((idx, MISTRAL_OPEN_TAG.len(), ParseMode::InMistralStart));
                        }
                    }

                    if let Some((idx, tag_len, next_mode)) = earliest {
                        if idx > 0 {
                            events.push(ToolStreamEvent::TextDelta(self.buf[..idx].to_string()));
                        }
                        self.buf.drain(..idx + tag_len);
                        self.json_scan = JsonScanState::default();
                        self.mode = next_mode;
                        continue;
                    }

                    let mut open_tags: [&str; 3] = ["", "", ""];
                    let mut tag_count = 0usize;
                    if think_active {
                        open_tags[tag_count] = self.think_open.as_str();
                        tag_count += 1;
                    }
                    if self.tools_enabled {
                        open_tags[tag_count] = TOOL_OPEN_TAG;
                        tag_count += 1;
                        open_tags[tag_count] = MISTRAL_OPEN_TAG;
                        tag_count += 1;
                    }
                    let hold = trailing_prefix_len(&self.buf, &open_tags[..tag_count]);
                    let safe_end = self.buf.len() - hold;
                    if safe_end > 0 {
                        events.push(ToolStreamEvent::TextDelta(self.buf[..safe_end].to_string()));
                        self.buf.drain(..safe_end);
                    }
                    break;
                }
                ParseMode::InThink => {
                    if self.think_close.is_empty() {
                        self.mode = ParseMode::Text;
                        continue;
                    }
                    if let Some(idx) = self.buf.find(&self.think_close) {
                        if idx > 0 {
                            events.push(ToolStreamEvent::ReasoningDelta(
                                self.buf[..idx].to_string(),
                            ));
                        }
                        self.buf.drain(..idx + self.think_close.len());
                        self.mode = ParseMode::Text;
                        continue;
                    }
                    let close_patterns = [self.think_close.as_str()];
                    let hold = trailing_prefix_len(&self.buf, &close_patterns);
                    let safe_end = self.buf.len() - hold;
                    if safe_end > 0 {
                        events.push(ToolStreamEvent::ReasoningDelta(
                            self.buf[..safe_end].to_string(),
                        ));
                        self.buf.drain(..safe_end);
                    }
                    break;
                }
                ParseMode::InMistralStart => {
                    let first_non_ws = self
                        .buf
                        .as_bytes()
                        .iter()
                        .position(|b| !matches!(b, b' ' | b'\n' | b'\r' | b'\t'));
                    let Some(pos) = first_non_ws else {
                        break;
                    };
                    let lead = self.buf.as_bytes()[pos];
                    if lead == b'{' || lead == b'[' {
                        self.buf.drain(..pos);
                        self.json_scan = JsonScanState::default();
                        self.mode = ParseMode::InToolJson { from_mistral: true };
                        continue;
                    }
                    let mut literal = String::with_capacity(MISTRAL_OPEN_TAG.len() + pos);
                    literal.push_str(MISTRAL_OPEN_TAG);
                    literal.push_str(&self.buf[..pos]);
                    events.push(ToolStreamEvent::TextDelta(literal));
                    self.buf.drain(..pos);
                    self.mode = ParseMode::Text;
                    continue;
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
                    if self.buf.starts_with('{') || self.buf.starts_with('[') {
                        self.json_scan = JsonScanState::default();
                        self.mode = ParseMode::InToolJson {
                            from_mistral: false,
                        };
                        continue;
                    }
                    if is_prefix_of_any(&self.buf, TOOL_BODY_TAGS) {
                        break;
                    }
                    if let Some(pos) = self.buf.find(['<', '{', '[']) {
                        if pos > 0 {
                            self.buf.drain(..pos);
                            continue;
                        }
                        self.buf.drain(..1);
                        continue;
                    }
                    self.buf.clear();
                    break;
                }
                ParseMode::InToolJson { from_mistral } => {
                    let bytes = self.buf.as_bytes();
                    let mut completed_end = None;
                    while self.json_scan.cursor < bytes.len() {
                        let b = bytes[self.json_scan.cursor];
                        self.json_scan.cursor += 1;
                        if self.json_scan.in_string {
                            if self.json_scan.escaped {
                                self.json_scan.escaped = false;
                            } else if b == b'\\' {
                                self.json_scan.escaped = true;
                            } else if b == b'"' {
                                self.json_scan.in_string = false;
                            }
                        } else {
                            match b {
                                b'"' => self.json_scan.in_string = true,
                                b'{' | b'[' => self.json_scan.depth += 1,
                                b'}' | b']' => {
                                    self.json_scan.depth = self.json_scan.depth.saturating_sub(1);
                                    if self.json_scan.depth == 0 {
                                        completed_end = Some(self.json_scan.cursor);
                                        break;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }

                    let Some(end) = completed_end else {
                        break;
                    };

                    if let Ok(val) = serde_json::from_str::<Value>(&self.buf[..end]) {
                        self.emit_json_tool_calls(&val, &mut events);
                    }
                    self.buf.drain(..end);
                    self.json_scan = JsonScanState::default();
                    self.mode = if from_mistral {
                        ParseMode::Text
                    } else {
                        ParseMode::InToolCall
                    };
                    continue;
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
            ParseMode::InMistralStart => {
                let mut literal = String::from(MISTRAL_OPEN_TAG);
                literal.push_str(&self.buf);
                self.buf.clear();
                events.push(ToolStreamEvent::TextDelta(literal));
                self.mode = ParseMode::Text;
            }
            ParseMode::InToolJson { .. } => {
                let raw = std::mem::take(&mut self.buf);
                if let Ok(val) = serde_json::from_str::<Value>(raw.trim()) {
                    self.emit_json_tool_calls(&val, &mut events);
                }
                self.json_scan = JsonScanState::default();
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

    fn emit_json_tool_calls(&mut self, val: &Value, events: &mut Vec<ToolStreamEvent>) {
        let items: &[Value] = match val {
            Value::Array(arr) => arr.as_slice(),
            Value::Object(_) => std::slice::from_ref(val),
            _ => return,
        };
        for item in items {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let (name, raw_args) = if let Some(n) = obj.get("name").and_then(Value::as_str) {
                (n, obj.get("arguments"))
            } else if let Some(func) = obj.get("function").and_then(Value::as_object)
                && let Some(n) = func.get("name").and_then(Value::as_str)
            {
                (n, func.get("arguments"))
            } else {
                continue;
            };
            if name.trim().is_empty() {
                continue;
            }

            let arguments = match raw_args {
                None | Some(Value::Null) => "{}".to_string(),
                Some(Value::String(s)) => {
                    let trimmed = s.trim();
                    if trimmed.is_empty() {
                        "{}".to_string()
                    } else if serde_json::from_str::<Value>(trimmed).is_ok() {
                        trimmed.to_string()
                    } else {
                        Value::String(s.clone()).to_string()
                    }
                }
                Some(other) => other.to_string(),
            };

            let index = self.completed.len();
            let id = obj
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("call_{index}"));

            events.push(ToolStreamEvent::ToolCallStart {
                index,
                id: id.clone(),
                name: name.to_string(),
            });
            events.push(ToolStreamEvent::ToolArgumentsDelta {
                index,
                delta: arguments.clone(),
            });
            events.push(ToolStreamEvent::ToolCallEnd { index });
            self.completed.push(ParsedToolCall {
                index,
                id,
                name: name.to_string(),
                arguments,
            });
        }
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

fn extract_tool_spec(tool: &Value) -> Option<(&str, Option<&Value>)> {
    if let Some(func) = tool.get("function").and_then(Value::as_object) {
        let name = func.get("name").and_then(Value::as_str).filter(|s| !s.is_empty())?;
        let params = func.get("parameters").or_else(|| func.get("input_schema"));
        return Some((name, params));
    }
    let obj = tool.as_object()?;
    let name = obj.get("name").and_then(Value::as_str).filter(|s| !s.is_empty())?;
    let params = obj.get("parameters").or_else(|| obj.get("input_schema"));
    Some((name, params))
}

fn collect_defs(src: &Map<String, Value>, root: &mut Map<String, Value>) -> bool {
    for defs_key in ["$defs", "definitions"] {
        if let Some(Value::Object(src_defs)) = src.get(defs_key) {
            let entry = root
                .entry(defs_key)
                .or_insert_with(|| Value::Object(Map::new()));
            let Some(dst_defs) = entry.as_object_mut() else {
                return false;
            };
            for (k, v) in src_defs {
                if let Some(existing) = dst_defs.get(k) {
                    if existing != v {
                        return false;
                    }
                } else {
                    dst_defs.insert(k.clone(), v.clone());
                }
            }
        }
    }
    true
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum JsonStartClass {
    Object,
    Array,
    String,
    Bool,
    Number,
    Null,
    Ambiguous,
}

fn schema_start_class(schema: &Value) -> JsonStartClass {
    let Some(obj) = schema.as_object() else {
        return JsonStartClass::Ambiguous;
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("object") => JsonStartClass::Object,
        Some("array") => JsonStartClass::Array,
        Some("string") => JsonStartClass::String,
        Some("boolean") => JsonStartClass::Bool,
        Some("integer" | "number") => JsonStartClass::Number,
        Some("null") => JsonStartClass::Null,
        _ => JsonStartClass::Ambiguous,
    }
}

fn merge_multi_tool_arguments(params_list: &[Value], root: &mut Map<String, Value>) -> Value {
    if params_list.windows(2).all(|w| w[0] == w[1]) {
        if let Some(obj) = params_list[0].as_object() {
            let _ = collect_defs(obj, root); // ignore: single-tool schema definitions copy cannot conflict.
        }
        return params_list[0].clone();
    }

    let mut prop_variants: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    let mut all_forbid_additional = true;
    let mut common_required: Option<HashSet<String>> = None;

    for schema in params_list {
        let Some(obj) = schema.as_object() else {
            return json!({ "type": "object" });
        };
        if !collect_defs(obj, root) {
            return json!({ "type": "object" });
        }
        let type_ok = match obj.get("type").and_then(Value::as_str) {
            Some("object") => true,
            None => obj.contains_key("properties"),
            Some(_) => false,
        };
        if !type_ok {
            return json!({ "type": "object" });
        }
        if obj.get("additionalProperties").and_then(Value::as_bool) != Some(false) {
            all_forbid_additional = false;
        }

        if let Some(props) = obj.get("properties").and_then(Value::as_object) {
            for (k, v) in props {
                let list = prop_variants.entry(k.clone()).or_default();
                if !list.contains(v) {
                    list.push(v.clone());
                }
            }
        } else {
            all_forbid_additional = false;
        }

        let tool_req: HashSet<String> = obj
            .get("required")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();
        common_required = Some(match common_required {
            None => tool_req,
            Some(prev) => prev.intersection(&tool_req).cloned().collect(),
        });
    }

    // JsonSchemaAutomaton enforces a hard 128-property limit per object schema.
    if prop_variants.len() > 128 {
        return json!({ "type": "object" });
    }

    let mut merged_props = Map::new();
    for (key, variants) in prop_variants {
        let merged = if variants.len() == 1 {
            variants.into_iter().next().unwrap_or(Value::Bool(true))
        } else {
            // JsonSchemaAutomaton picks the first union branch matching the first byte.
            let mut classes = Vec::with_capacity(variants.len());
            let mut disjoint = true;
            for v in &variants {
                let cls = schema_start_class(v);
                if cls == JsonStartClass::Ambiguous || classes.contains(&cls) {
                    disjoint = false;
                    break;
                }
                classes.push(cls);
            }
            if disjoint {
                json!({ "anyOf": variants })
            } else {
                Value::Bool(true)
            }
        };
        merged_props.insert(key, merged);
    }

    let mut out = Map::new();
    out.insert("type".to_string(), Value::String("object".to_string()));
    out.insert("properties".to_string(), Value::Object(merged_props));
    if let Some(req) = common_required
        && !req.is_empty()
    {
        let mut req_list: Vec<String> = req.into_iter().collect();
        req_list.sort();
        out.insert(
            "required".to_string(),
            Value::Array(req_list.into_iter().map(Value::String).collect()),
        );
    }
    if all_forbid_additional {
        out.insert("additionalProperties".to_string(), Value::Bool(false));
    }
    Value::Object(out)
}

/// Generates a JSON Schema string compatible with `JsonSchemaAutomaton` constraining
/// `{"name": <const or enum>, "arguments": <parameters schema>}`.
pub fn build_tool_choice_schema(tools: &[Value], forced_name: Option<&str>) -> Option<String> {
    if tools.is_empty() {
        return None;
    }

    let mut specs: Vec<(&str, Value)> = Vec::new();
    let mut seen = HashSet::new();
    for tool in tools {
        let Some((name, params_opt)) = extract_tool_spec(tool) else {
            continue;
        };
        if !seen.insert(name) {
            continue;
        }
        let params = match params_opt {
            Some(v) if v.is_object() || v.is_boolean() => v.clone(),
            _ => json!({ "type": "object" }),
        };
        specs.push((name, params));
    }
    if specs.is_empty() {
        return None;
    }

    let mut root = Map::new();
    let (name_schema, args_schema) = if let Some(target) = forced_name {
        let (_, params) = specs.into_iter().find(|(n, _)| *n == target)?;
        if let Some(obj) = params.as_object()
            && !collect_defs(obj, &mut root)
        {
            return None;
        }
        (json!({ "const": target }), params)
    } else if specs.len() == 1 {
        let (name, params) = specs.into_iter().next()?;
        if let Some(obj) = params.as_object()
            && !collect_defs(obj, &mut root)
        {
            return None;
        }
        (json!({ "enum": [name] }), params)
    } else {
        let names: Vec<Value> = specs.iter().map(|(n, _)| Value::String((*n).to_string())).collect();
        let params_list: Vec<Value> = specs.into_iter().map(|(_, p)| p).collect();
        let mut defs_root = Map::new();
        let merged = merge_multi_tool_arguments(&params_list, &mut defs_root);
        for (k, v) in defs_root {
            root.insert(k, v);
        }
        (json!({ "enum": names }), merged)
    };

    root.insert("type".to_string(), Value::String("object".to_string()));
    root.insert(
        "properties".to_string(),
        json!({
            "name": name_schema,
            "arguments": args_schema,
        }),
    );
    root.insert("required".to_string(), json!(["name", "arguments"]));
    root.insert("additionalProperties".to_string(), Value::Bool(false));

    serde_json::to_string(&Value::Object(root)).ok()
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

#[cfg(test)]
mod tests {
    use super::*;
    use athanor_verify::automaton::{JsonSchemaAutomaton, LockstepAutomaton, TokTrie};
    use std::sync::Arc;

    fn collect_stream(mut emitter: ToolStreamEmitter, raw: &str, chunk_size: usize) -> (String, String, Vec<ParsedToolCall>) {
        let mut text = String::new();
        let mut reasoning = String::new();
        for chunk in raw.as_bytes().chunks(chunk_size) {
            let s = std::str::from_utf8(chunk).expect("ascii test input");
            for ev in emitter.push_str(s) {
                match ev {
                    ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                    ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                    _ => {}
                }
            }
        }
        for ev in emitter.finish() {
            match ev {
                ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                _ => {}
            }
        }
        (text, reasoning, emitter.into_completed_calls())
    }

    fn byte_trie() -> Arc<TokTrie> {
        let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        vocab.push(b"</s>".to_vec());
        let eos = (vocab.len() - 1) as u32;
        Arc::new(TokTrie::from_bytes(vocab, &[eos]).expect("byte trie"))
    }

    fn automaton_accepts(schema_json: &str, candidate: &str) -> bool {
        let trie = byte_trie();
        let mut auto = JsonSchemaAutomaton::new(schema_json, Arc::clone(&trie)).expect("valid schema");
        for &b in candidate.as_bytes() {
            if !auto.try_accept_token(b as u32).expect("step") {
                return false;
            }
        }
        auto.is_accepting()
    }

    #[test]
    fn xml_hermes_json_and_mistral_tool_calls_across_chunk_splits() {
        let xml = "pre<tool_call><function=lookup><parameter=key>a\"b</parameter></function></tool_call>post";
        let hermes_obj = "pre<tool_call>\n{\"name\":\"lookup\",\"arguments\":{\"key\":\"a\\\"b\",\"n\":2}}\n</tool_call>post";
        let hermes_str_args = "<tool_call>{\"name\":\"lookup\",\"arguments\":\"{\\\"key\\\": \\\"v\\\"}\"}</tool_call>";
        let hermes_arr = "<tool_call>[{\"name\":\"a\",\"arguments\":{\"x\":1}},{\"name\":\"b\",\"arguments\":{\"y\":2}}]</tool_call>";
        let mistral_arr = "ok[TOOL_CALLS] [{\"name\":\"a\",\"arguments\":{\"x\":\"hello [1]\"}}]done";
        let mistral_obj = "[TOOL_CALLS]{\"name\":\"ping\"}";

        for cs in [1usize, 3, 7, 64] {
            let (t, _, c) = collect_stream(ToolStreamEmitter::new(), xml, cs);
            assert_eq!(t, "prepost");
            assert_eq!(c.len(), 1);
            assert_eq!(c[0].name, "lookup");
            assert_eq!(c[0].arguments_value().unwrap(), json!({ "key": "a\"b" }));

            let (t, _, c) = collect_stream(ToolStreamEmitter::new(), hermes_obj, cs);
            assert_eq!(t, "prepost");
            assert_eq!(c.len(), 1);
            assert_eq!(c[0].name, "lookup");
            assert_eq!(c[0].arguments_value().unwrap(), json!({ "key": "a\"b", "n": 2 }));

            let (_, _, c) = collect_stream(ToolStreamEmitter::new(), hermes_str_args, cs);
            assert_eq!(c.len(), 1);
            assert_eq!(c[0].arguments_value().unwrap(), json!({ "key": "v" }));

            let (_, _, c) = collect_stream(ToolStreamEmitter::new(), hermes_arr, cs);
            assert_eq!(c.len(), 2);
            assert_eq!(c[0].name, "a");
            assert_eq!(c[1].name, "b");

            let (t, _, c) = collect_stream(ToolStreamEmitter::new(), mistral_arr, cs);
            assert_eq!(t, "okdone");
            assert_eq!(c.len(), 1);
            assert_eq!(c[0].name, "a");
            assert_eq!(c[0].arguments_value().unwrap(), json!({ "x": "hello [1]" }));

            let (t, _, c) = collect_stream(ToolStreamEmitter::new(), mistral_obj, cs);
            assert_eq!(t, "");
            assert_eq!(c.len(), 1);
            assert_eq!(c[0].name, "ping");
            assert_eq!(c[0].arguments_value().unwrap(), json!({}));
        }
    }

    #[test]
    fn custom_thinking_tags_and_prompt_prefilled_mode() {
        let raw_thought = "before<thought>step A\nstep B</thought>after";
        let (t, r, c) = collect_stream(
            ToolStreamEmitter::with_thinking_tags("<thought>", "</thought>"),
            raw_thought,
            2,
        );
        assert_eq!(r, "step A\nstep B");
        assert_eq!(t, "beforeafter");
        assert!(c.is_empty());

        let raw_pipe = "reasoning trace<|/thought|>final answer";
        let (t, r, _) = collect_stream(
            ToolStreamEmitter::new_in_thinking("<|thought|>", "<|/thought|>"),
            raw_pipe,
            1,
        );
        assert_eq!(r, "reasoning trace");
        assert_eq!(t, "final answer");
    }

    #[test]
    fn tools_disabled_emits_tool_markup_as_plain_text() {
        let mut emitter = ToolStreamEmitter::with_thinking_tags("<think>", "</think>");
        emitter.set_tools_enabled(false);
        let raw = "<think>ok</think>hi <tool_call>{\"name\":\"x\"}</tool_call> [TOOL_CALLS][{\"name\":\"y\"}]";
        let (t, r, c) = collect_stream(emitter, raw, 2);
        assert_eq!(r, "ok");
        assert_eq!(
            t,
            "hi <tool_call>{\"name\":\"x\"}</tool_call> [TOOL_CALLS][{\"name\":\"y\"}]"
        );
        assert!(c.is_empty());
    }

    #[test]
    fn build_tool_choice_schema_matches_automaton_for_forced_and_multi_tool() {
        assert!(build_tool_choice_schema(&[], None).is_none());

        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "$defs": { "Unit": { "type": "string", "enum": ["c", "f"] } },
                        "type": "object",
                        "properties": {
                            "city": { "type": "string" },
                            "unit": { "$ref": "#/$defs/Unit" }
                        },
                        "required": ["city"],
                        "additionalProperties": false
                    }
                }
            }),
            json!({
                "name": "add_numbers",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "a": { "type": "integer" },
                        "b": { "type": "integer" }
                    },
                    "required": ["a", "b"],
                    "additionalProperties": false
                }
            }),
        ];

        assert!(build_tool_choice_schema(&tools, Some("missing")).is_none());

        let forced = build_tool_choice_schema(&tools, Some("get_weather")).expect("forced schema");
        assert!(automaton_accepts(
            &forced,
            r#"{"name":"get_weather","arguments":{"city":"Tokyo","unit":"c"}}"#
        ));
        assert!(!automaton_accepts(
            &forced,
            r#"{"name":"add_numbers","arguments":{"a":1,"b":2}}"#
        ));
        assert!(!automaton_accepts(
            &forced,
            r#"{"name":"get_weather","arguments":{"unit":"c"}}"#
        ));

        let choice = build_tool_choice_schema(&tools, None).expect("multi-tool schema");
        assert!(automaton_accepts(
            &choice,
            r#"{"name":"get_weather","arguments":{"city":"Paris","unit":"f"}}"#
        ));
        assert!(automaton_accepts(
            &choice,
            r#"{"name":"add_numbers","arguments":{"a":3,"b":4}}"#
        ));
        assert!(!automaton_accepts(
            &choice,
            r#"{"name":"unknown_fn","arguments":{}}"#
        ));
        assert!(!automaton_accepts(
            &choice,
            r#"{"name":"add_numbers","arguments":{"bogus":1}}"#
        ));
    }
}
