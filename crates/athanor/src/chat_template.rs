use athanor_ir::model::ModelConfig;
use minijinja::Environment;
use minijinja::syntax::SyntaxConfig;
use minijinja_contrib::pycompat::unknown_method_callback;
use serde_json::Value;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatTemplateFamily {
    ChatMl,
    Llama3,
    Mistral,
    Gemma,
    Generic,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedChatTemplate {
    pub family: ChatTemplateFamily,
    pub jinja_source: Option<String>,
    pub bos_token: String,
    pub eos_token: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChatRenderOptions<'a> {
    pub tools: Option<&'a [Value]>,
    pub enable_thinking: Option<bool>,
    pub add_generation_prompt: bool,
}

impl Default for ChatRenderOptions<'_> {
    fn default() -> Self {
        Self {
            tools: None,
            enable_thinking: None,
            add_generation_prompt: true,
        }
    }
}

fn inspect_template_text(raw: &str) -> Option<ChatTemplateFamily> {
    if raw.contains("<|im_start|>") {
        Some(ChatTemplateFamily::ChatMl)
    } else if raw.contains("<|start_header_id|>") {
        Some(ChatTemplateFamily::Llama3)
    } else if raw.contains("<start_of_turn>") {
        Some(ChatTemplateFamily::Gemma)
    } else if raw.contains("[INST]") {
        Some(ChatTemplateFamily::Mistral)
    } else {
        None
    }
}

fn extract_tokenizer_chat_template(val: &Value) -> Option<&str> {
    let ct = val.get("chat_template")?;
    match ct {
        Value::String(s) if !s.trim().is_empty() => Some(s.as_str()),
        Value::Array(items) => {
            if let Some(default_tmpl) = items.iter().find_map(|item| {
                let is_default = item.get("name").and_then(Value::as_str) == Some("default");
                let tmpl = item
                    .get("template")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())?;
                is_default.then_some(tmpl)
            }) {
                return Some(default_tmpl);
            }
            items.iter().find_map(|item| {
                item.get("template")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
            })
        }
        _ => None,
    }
}

fn extract_special_token(val: Option<&Value>) -> String {
    match val {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Object(map)) => map
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        _ => String::new(),
    }
}

pub fn detect_template_family(
    cfg: &ModelConfig,
    tokenizer_config_json: Option<&str>,
) -> ChatTemplateFamily {
    if let Some(raw_json) = tokenizer_config_json {
        if let Ok(val) = serde_json::from_str::<Value>(raw_json)
            && let Some(tmpl) = extract_tokenizer_chat_template(&val)
            && let Some(family) = inspect_template_text(tmpl)
        {
            return family;
        }
        if let Some(family) = inspect_template_text(raw_json) {
            return family;
        }
    }

    match cfg.model_type.to_ascii_lowercase().as_str() {
        "qwen2" | "qwen2_moe" | "qwen3" | "qwen3_moe" | "qwen3_next" | "qwen35"
        | "qwen35moe" | "qwen3_5" | "qwen4_moe" | "qwen4_moe_text" | "deepseek_v2"
        | "deepseek_v3" | "yi" | "internlm2" => {
            ChatTemplateFamily::ChatMl
        }
        "llama" | "llama3" => ChatTemplateFamily::Llama3,
        "mistral" | "mixtral" => ChatTemplateFamily::Mistral,
        other if other.starts_with("gemma") => ChatTemplateFamily::Gemma,
        _ => ChatTemplateFamily::Generic,
    }
}

pub fn resolve_chat_template(
    cfg: &ModelConfig,
    tokenizer_config_json: Option<&str>,
    gguf_chat_template: Option<&str>,
    standalone_jinja: Option<&str>,
) -> ResolvedChatTemplate {
    let parsed_tok = tokenizer_config_json.and_then(|raw| serde_json::from_str::<Value>(raw).ok());
    let bos_token = extract_special_token(parsed_tok.as_ref().and_then(|v| v.get("bos_token")));
    let eos_token = extract_special_token(parsed_tok.as_ref().and_then(|v| v.get("eos_token")));

    let jinja_source = standalone_jinja
        .filter(|s| !s.trim().is_empty())
        .map(ToString::to_string)
        .or_else(|| {
            parsed_tok
                .as_ref()
                .and_then(extract_tokenizer_chat_template)
                .map(ToString::to_string)
        })
        .or_else(|| {
            gguf_chat_template
                .filter(|s| !s.trim().is_empty())
                .map(ToString::to_string)
        });

    let family = jinja_source
        .as_deref()
        .and_then(inspect_template_text)
        .unwrap_or_else(|| detect_template_family(cfg, tokenizer_config_json));

    ResolvedChatTemplate {
        family,
        jinja_source,
        bos_token,
        eos_token,
    }
}

fn raise_exception(msg: String) -> Result<String, minijinja::Error> {
    Err(minijinja::Error::new(
        minijinja::ErrorKind::InvalidOperation,
        msg,
    ))
}

fn strftime_now(fmt: String) -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    // Howard Hinnant civil-from-days algorithm over UTC epoch.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    const MONTHS_SHORT: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    const MONTHS_FULL: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    let m_idx = (month as usize).saturating_sub(1).min(11);

    fmt.replace("%Y", &format!("{year:04}"))
        .replace("%m", &format!("{month:02}"))
        .replace("%d", &format!("{day:02}"))
        .replace("%b", MONTHS_SHORT[m_idx])
        .replace("%B", MONTHS_FULL[m_idx])
        .replace("%H", &format!("{hour:02}"))
        .replace("%M", &format!("{minute:02}"))
        .replace("%S", &format!("{second:02}"))
        .replace("%F", &format!("{year:04}-{month:02}-{day:02}"))
        .replace("%T", &format!("{hour:02}:{minute:02}:{second:02}"))
}

fn chat_jinja_env() -> &'static Environment<'static> {
    static ENV: OnceLock<Environment<'static>> = OnceLock::new();
    ENV.get_or_init(|| {
        let mut env = Environment::new();
        // Match HuggingFace ImmutableSandboxedEnvironment whitespace settings.
        if let Ok(syntax) = SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
        {
            env.set_syntax(syntax);
        }
        env.set_auto_escape_callback(|_| minijinja::AutoEscape::None);
        env.set_unknown_method_callback(unknown_method_callback);
        env.add_function("raise_exception", raise_exception);
        env.add_function("strftime_now", strftime_now);
        env
    })
}

fn json_to_jinja(v: &Value) -> minijinja::Value {
    match v {
        Value::Null => minijinja::Value::from(()),
        Value::Bool(b) => minijinja::Value::from(*b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                minijinja::Value::from(i)
            } else if let Some(u) = n.as_u64() {
                minijinja::Value::from(u)
            } else {
                minijinja::Value::from(n.as_f64().unwrap_or(0.0))
            }
        }
        Value::String(s) => minijinja::Value::from(s.as_str()),
        Value::Array(items) => minijinja::Value::from(
            items.iter().map(json_to_jinja).collect::<Vec<_>>(),
        ),
        Value::Object(map) => minijinja::Value::from_pairs(
            map.iter().map(|(k, val)| (k.as_str(), json_to_jinja(val))),
        ),
    }
}

pub fn render_chat_prompt(
    tmpl: &ResolvedChatTemplate,
    messages: &[ChatMessage],
    opts: &ChatRenderOptions<'_>,
) -> String {
    if let Some(source) = tmpl.jinja_source.as_deref()
        && let Ok(compiled) = chat_jinja_env().template_from_str(source)
    {
        let msg_vals: Vec<minijinja::Value> = messages
            .iter()
            .map(|m| {
                minijinja::Value::from_pairs([
                    ("role", minijinja::Value::from(m.role.as_str())),
                    ("content", minijinja::Value::from(m.content.as_str())),
                ])
            })
            .collect();

        let mut ctx_pairs: Vec<(&str, minijinja::Value)> = vec![
            ("messages", minijinja::Value::from(msg_vals)),
            (
                "add_generation_prompt",
                minijinja::Value::from(opts.add_generation_prompt),
            ),
            ("bos_token", minijinja::Value::from(tmpl.bos_token.as_str())),
            ("eos_token", minijinja::Value::from(tmpl.eos_token.as_str())),
        ];
        if let Some(enable_thinking) = opts.enable_thinking {
            ctx_pairs.push(("enable_thinking", minijinja::Value::from(enable_thinking)));
        }
        if let Some(tools) = opts.tools.filter(|t| !t.is_empty()) {
            let tool_vals: Vec<minijinja::Value> = tools.iter().map(json_to_jinja).collect();
            ctx_pairs.push(("tools", minijinja::Value::from(tool_vals)));
        }
        if let Ok(rendered) = compiled.render(minijinja::Value::from_pairs(ctx_pairs)) {
            return rendered;
        }
    }

    let tools_json = opts
        .tools
        .filter(|t| !t.is_empty())
        .and_then(|t| serde_json::to_string(t).ok());
    format_chat_prompt(tmpl.family, messages, tools_json.as_deref())
}

pub fn stop_strings(family: ChatTemplateFamily) -> &'static [&'static str] {
    match family {
        ChatTemplateFamily::ChatMl => &["<|im_end|>"],
        ChatTemplateFamily::Llama3 => &["<|eot_id|>"],
        ChatTemplateFamily::Mistral => &["</s>"],
        ChatTemplateFamily::Gemma => &["<end_of_turn>"],
        ChatTemplateFamily::Generic => &[],
    }
}

fn prepare_messages(messages: &[ChatMessage], tools_json: Option<&str>) -> Vec<ChatMessage> {
    let mut out = messages.to_vec();
    let Some(tools) = tools_json.map(str::trim).filter(|t| !t.is_empty()) else {
        return out;
    };
    let tool_block = format!("Available tools:\n{tools}");
    if let Some(first_sys) = out.iter_mut().find(|m| m.role.eq_ignore_ascii_case("system")) {
        if first_sys.content.trim().is_empty() {
            first_sys.content = tool_block;
        } else {
            first_sys.content = format!("{}\n\n{tool_block}", first_sys.content);
        }
    } else {
        out.insert(
            0,
            ChatMessage {
                role: "system".to_string(),
                content: tool_block,
            },
        );
    }
    out
}

pub fn format_chat_prompt(
    family: ChatTemplateFamily,
    messages: &[ChatMessage],
    tools_json: Option<&str>,
) -> String {
    let prepared = prepare_messages(messages, tools_json);
    let mut prompt = String::new();

    match family {
        ChatTemplateFamily::ChatMl => {
            for msg in &prepared {
                prompt.push_str("<|im_start|>");
                prompt.push_str(&msg.role);
                prompt.push('\n');
                prompt.push_str(&msg.content);
                prompt.push_str("<|im_end|>\n");
            }
            prompt.push_str("<|im_start|>assistant\n");
        }
        ChatTemplateFamily::Llama3 => {
            for msg in &prepared {
                prompt.push_str("<|start_header_id|>");
                prompt.push_str(&msg.role);
                prompt.push_str("<|end_header_id|>\n\n");
                prompt.push_str(&msg.content);
                prompt.push_str("<|eot_id|>");
            }
            prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
        ChatTemplateFamily::Mistral => {
            let mut pending_sys = String::new();
            for msg in &prepared {
                if msg.role.eq_ignore_ascii_case("system")
                    || msg.role.eq_ignore_ascii_case("developer")
                {
                    if !msg.content.is_empty() {
                        if !pending_sys.is_empty() {
                            pending_sys.push_str("\n\n");
                        }
                        pending_sys.push_str(&msg.content);
                    }
                } else if msg.role.eq_ignore_ascii_case("assistant") {
                    prompt.push_str(&msg.content);
                    prompt.push_str("</s>");
                } else {
                    prompt.push_str("[INST] ");
                    if !pending_sys.is_empty() {
                        prompt.push_str(&pending_sys);
                        pending_sys.clear();
                        if !msg.content.is_empty() {
                            prompt.push_str("\n\n");
                        }
                    }
                    prompt.push_str(&msg.content);
                    prompt.push_str(" [/INST]");
                }
            }
            if !pending_sys.is_empty() {
                prompt.push_str("[INST] ");
                prompt.push_str(&pending_sys);
                prompt.push_str(" [/INST]");
            }
        }
        ChatTemplateFamily::Gemma => {
            let mut pending_sys = String::new();
            for msg in &prepared {
                if msg.role.eq_ignore_ascii_case("system")
                    || msg.role.eq_ignore_ascii_case("developer")
                {
                    if !msg.content.is_empty() {
                        if !pending_sys.is_empty() {
                            pending_sys.push_str("\n\n");
                        }
                        pending_sys.push_str(&msg.content);
                    }
                } else {
                    let role = if msg.role.eq_ignore_ascii_case("assistant") {
                        "model"
                    } else {
                        "user"
                    };
                    prompt.push_str("<start_of_turn>");
                    prompt.push_str(role);
                    prompt.push('\n');
                    if !pending_sys.is_empty() && role == "user" {
                        prompt.push_str(&pending_sys);
                        pending_sys.clear();
                        if !msg.content.is_empty() {
                            prompt.push_str("\n\n");
                        }
                    }
                    prompt.push_str(&msg.content);
                    prompt.push_str("<end_of_turn>\n");
                }
            }
            if !pending_sys.is_empty() {
                prompt.push_str("<start_of_turn>user\n");
                prompt.push_str(&pending_sys);
                prompt.push_str("<end_of_turn>\n");
            }
            prompt.push_str("<start_of_turn>model\n");
        }
        ChatTemplateFamily::Generic => {
            for msg in &prepared {
                prompt.push_str("<|");
                prompt.push_str(&msg.role);
                prompt.push_str("|>\n");
                prompt.push_str(&msg.content);
                prompt.push('\n');
            }
            prompt.push_str("<|assistant|>\n");
        }
    }

    prompt
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_cfg(model_type: &str) -> ModelConfig {
        ModelConfig {
            model_type: model_type.to_string(),
            ..ModelConfig::default()
        }
    }

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: content.to_string(),
        }
    }

    #[test]
    fn detect_prefers_tokenizer_config_over_model_type() {
        let cfg = sample_cfg("llama");
        assert_eq!(detect_template_family(&cfg, None), ChatTemplateFamily::Llama3);

        let gemma_override =
            r#"{"chat_template": "{% for m in messages %}<start_of_turn>{{ m.role }}"}"#;
        assert_eq!(
            detect_template_family(&cfg, Some(gemma_override)),
            ChatTemplateFamily::Gemma
        );

        let chatml_override = r#"{"chat_template": "<|im_start|>user\n{{ content }}<|im_end|>"}"#;
        assert_eq!(
            detect_template_family(&sample_cfg("mistral"), Some(chatml_override)),
            ChatTemplateFamily::ChatMl
        );

        assert_eq!(
            detect_template_family(&sample_cfg("qwen3_moe"), None),
            ChatTemplateFamily::ChatMl
        );
        assert_eq!(
            detect_template_family(&sample_cfg("mistral"), None),
            ChatTemplateFamily::Mistral
        );
        assert_eq!(
            detect_template_family(&sample_cfg("gemma4_text"), None),
            ChatTemplateFamily::Gemma
        );
        assert_eq!(
            detect_template_family(&sample_cfg("unknown_arch"), None),
            ChatTemplateFamily::Generic
        );
    }

    #[test]
    fn formats_all_five_template_families_and_folds_system_and_tools() {
        let msgs = vec![
            msg("system", "Be concise."),
            msg("user", "Hello"),
            msg("assistant", "Hi!"),
            msg("user", "Call check"),
        ];
        let tools = Some(r#"[{"name":"check"}]"#);

        let chatml = format_chat_prompt(ChatTemplateFamily::ChatMl, &msgs, tools);
        assert!(chatml.starts_with(
            "<|im_start|>system\nBe concise.\n\nAvailable tools:\n[{\"name\":\"check\"}]<|im_end|>\n"
        ));
        assert!(chatml.ends_with("<|im_start|>assistant\n"));
        assert_eq!(stop_strings(ChatTemplateFamily::ChatMl), &["<|im_end|>"]);

        let llama3 = format_chat_prompt(ChatTemplateFamily::Llama3, &msgs, None);
        assert!(!llama3.contains("<|begin_of_text|>"));
        assert!(
            llama3.starts_with("<|start_header_id|>system<|end_header_id|>\n\nBe concise.<|eot_id|>")
        );
        assert!(llama3.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));
        assert_eq!(stop_strings(ChatTemplateFamily::Llama3), &["<|eot_id|>"]);

        let mistral = format_chat_prompt(ChatTemplateFamily::Mistral, &msgs, tools);
        assert_eq!(
            mistral,
            "[INST] Be concise.\n\nAvailable tools:\n[{\"name\":\"check\"}]\n\nHello [/INST]Hi!</s>[INST] Call check [/INST]"
        );
        assert_eq!(stop_strings(ChatTemplateFamily::Mistral), &["</s>"]);

        let gemma = format_chat_prompt(ChatTemplateFamily::Gemma, &msgs, tools);
        assert!(!gemma.contains("<start_of_turn>system"));
        assert_eq!(
            gemma,
            "<start_of_turn>user\nBe concise.\n\nAvailable tools:\n[{\"name\":\"check\"}]\n\nHello<end_of_turn>\n<start_of_turn>model\nHi!<end_of_turn>\n<start_of_turn>user\nCall check<end_of_turn>\n<start_of_turn>model\n"
        );
        assert_eq!(stop_strings(ChatTemplateFamily::Gemma), &["<end_of_turn>"]);

        let generic = format_chat_prompt(ChatTemplateFamily::Generic, &msgs, None);
        assert_eq!(
            generic,
            "<|system|>\nBe concise.\n<|user|>\nHello\n<|assistant|>\nHi!\n<|user|>\nCall check\n<|assistant|>\n"
        );
        assert!(stop_strings(ChatTemplateFamily::Generic).is_empty());
    }

    #[test]
    fn resolve_chat_template_precedence_and_tokens() {
        let cfg = sample_cfg("llama");
        let tok_cfg = json!({
            "bos_token": { "content": "<s>" },
            "eos_token": "</s>",
            "chat_template": [
                { "name": "tool_use", "template": "<|im_start|>tool\n{{ messages }}<|im_end|>" },
                { "name": "default", "template": "[INST] {{ messages[0].content }} [/INST]" }
            ]
        })
        .to_string();

        let from_tok = resolve_chat_template(
            &cfg,
            Some(&tok_cfg),
            Some("<start_of_turn>user\n{{ messages }}<end_of_turn>"),
            None,
        );
        assert_eq!(from_tok.family, ChatTemplateFamily::Mistral);
        assert_eq!(from_tok.bos_token, "<s>");
        assert_eq!(from_tok.eos_token, "</s>");
        assert_eq!(
            from_tok.jinja_source.as_deref(),
            Some("[INST] {{ messages[0].content }} [/INST]")
        );

        let from_standalone = resolve_chat_template(
            &cfg,
            Some(&tok_cfg),
            Some("[INST] gguf [/INST]"),
            Some("<|im_start|>user\n{{ messages[0].content }}<|im_end|>"),
        );
        assert_eq!(from_standalone.family, ChatTemplateFamily::ChatMl);
        assert_eq!(
            from_standalone.jinja_source.as_deref(),
            Some("<|im_start|>user\n{{ messages[0].content }}<|im_end|>")
        );

        let from_gguf = resolve_chat_template(
            &cfg,
            None,
            Some("<start_of_turn>user\n{{ messages[0].content }}<end_of_turn>"),
            None,
        );
        assert_eq!(from_gguf.family, ChatTemplateFamily::Gemma);
        assert_eq!(from_gguf.bos_token, "");
        assert_eq!(from_gguf.eos_token, "");
    }

    #[test]
    fn jinja_renders_qwen3_chatml_thinking_and_tools() {
        let tmpl_src = r#"{%- if tools -%}
{{- '<|im_start|>system\n' }}
{%- if messages[0].role == 'system' %}{{ messages[0].content }}{% endif -%}
{{- '\n<tools>' }}
{%- for tool in tools %}
{{- '\n' }}{{ tool|tojson }}
{%- endfor %}
{{- '\n</tools><|im_end|>\n' }}
{%- endif -%}
{%- for message in messages -%}
{%- if not (loop.first and tools and message.role == 'system') -%}
{{- '<|im_start|>' + message.role + '\n' + message.content.strip() + '<|im_end|>\n' }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' }}
{%- if enable_thinking is defined and enable_thinking is false %}
{{- '<think>\n\n</think>\n\n' }}
{%- else %}
{{- '<think>\n' }}
{%- endif -%}
{%- endif -%}"#;

        let resolved = ResolvedChatTemplate {
            family: ChatTemplateFamily::ChatMl,
            jinja_source: Some(tmpl_src.to_string()),
            bos_token: String::new(),
            eos_token: "<|im_end|>".to_string(),
        };
        let msgs = vec![
            msg("system", "Be terse."),
            msg("user", "  Check Paris weather  "),
        ];
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
            }
        })];

        let with_think = render_chat_prompt(
            &resolved,
            &msgs,
            &ChatRenderOptions {
                tools: Some(&tools),
                enable_thinking: Some(true),
                add_generation_prompt: true,
            },
        );
        assert!(with_think.contains("<tools>"));
        assert!(with_think.contains("\"get_weather\""));
        assert!(with_think.contains("<|im_start|>user\nCheck Paris weather<|im_end|>"));
        assert!(with_think.ends_with("<|im_start|>assistant\n<think>\n"));

        let default_think = render_chat_prompt(
            &resolved,
            &msgs,
            &ChatRenderOptions {
                tools: None,
                enable_thinking: None,
                add_generation_prompt: true,
            },
        );
        assert!(default_think.ends_with("<|im_start|>assistant\n<think>\n"));

        let no_think = render_chat_prompt(
            &resolved,
            &msgs,
            &ChatRenderOptions {
                tools: None,
                enable_thinking: Some(false),
                add_generation_prompt: true,
            },
        );
        assert!(no_think.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));

        let no_gen_prompt = render_chat_prompt(
            &resolved,
            &msgs,
            &ChatRenderOptions {
                tools: None,
                enable_thinking: Some(false),
                add_generation_prompt: false,
            },
        );
        assert!(!no_gen_prompt.contains("<|im_start|>assistant"));
    }

    #[test]
    fn jinja_renders_llama3_mistral_and_gemma_templates() {
        let llama3_src = concat!(
            "{{ bos_token }}",
            "{% for message in messages %}",
            "<|start_header_id|>{{ message.role }}<|end_header_id|>\n\n",
            "{{ message.content.strip() }}<|eot_id|>",
            "{% endfor %}",
            "{% if add_generation_prompt %}",
            "<|start_header_id|>assistant<|end_header_id|>\n\n",
            "{% endif %}"
        );
        let llama3_tok = json!({
            "bos_token": "<|begin_of_text|>",
            "eos_token": "<|eot_id|>",
            "chat_template": llama3_src,
        })
        .to_string();
        let llama3 = resolve_chat_template(&sample_cfg("llama"), Some(&llama3_tok), None, None);
        let msgs = vec![msg("user", " hi ")];
        let llama3_out = render_chat_prompt(&llama3, &msgs, &ChatRenderOptions::default());
        assert_eq!(
            llama3_out,
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        );

        let mistral_src = concat!(
            "{{ bos_token }}",
            "{% for message in messages %}",
            "{% if message.role == 'user' %}",
            "[INST] {{ message.content }} [/INST]",
            "{% elif message.role == 'assistant' %}",
            " {{ message.content }}{{ eos_token }}",
            "{% endif %}",
            "{% endfor %}"
        );
        let mistral = ResolvedChatTemplate {
            family: ChatTemplateFamily::Mistral,
            jinja_source: Some(mistral_src.to_string()),
            bos_token: "<s>".to_string(),
            eos_token: "</s>".to_string(),
        };
        let mistral_msgs = vec![
            msg("user", "1+1?"),
            msg("assistant", "2"),
            msg("user", "2+2?"),
        ];
        assert_eq!(
            render_chat_prompt(&mistral, &mistral_msgs, &ChatRenderOptions::default()),
            "<s>[INST] 1+1? [/INST] 2</s>[INST] 2+2? [/INST]"
        );

        let gemma_src = concat!(
            "{{ bos_token }}",
            "{% for message in messages %}",
            "{% set role = 'model' if message.role == 'assistant' else 'user' %}",
            "<start_of_turn>{{ role }}\n{{ message.content }}<end_of_turn>\n",
            "{% endfor %}",
            "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
        );
        let gemma = ResolvedChatTemplate {
            family: ChatTemplateFamily::Gemma,
            jinja_source: Some(gemma_src.to_string()),
            bos_token: "<bos>".to_string(),
            eos_token: "<eos>".to_string(),
        };
        assert_eq!(
            render_chat_prompt(
                &gemma,
                &[msg("user", "ping"), msg("assistant", "pong"), msg("user", "next")],
                &ChatRenderOptions::default()
            ),
            "<bos><start_of_turn>user\nping<end_of_turn>\n<start_of_turn>model\npong<end_of_turn>\n<start_of_turn>user\nnext<end_of_turn>\n<start_of_turn>model\n"
        );
    }

    #[test]
    fn malformed_or_raising_jinja_falls_back_to_format_chat_prompt() {
        let msgs = vec![msg("user", "Hello")];
        let broken_syntax = ResolvedChatTemplate {
            family: ChatTemplateFamily::ChatMl,
            jinja_source: Some("{% for m in messages ".to_string()),
            bos_token: String::new(),
            eos_token: String::new(),
        };
        let expected = format_chat_prompt(ChatTemplateFamily::ChatMl, &msgs, None);
        assert_eq!(
            render_chat_prompt(&broken_syntax, &msgs, &ChatRenderOptions::default()),
            expected
        );

        let raises = ResolvedChatTemplate {
            family: ChatTemplateFamily::Llama3,
            jinja_source: Some("{{ raise_exception('unsupported role') }}".to_string()),
            bos_token: String::new(),
            eos_token: String::new(),
        };
        assert_eq!(
            render_chat_prompt(&raises, &msgs, &ChatRenderOptions::default()),
            format_chat_prompt(ChatTemplateFamily::Llama3, &msgs, None)
        );
    }
}
