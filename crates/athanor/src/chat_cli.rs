use crate::chat_template::ChatMessage;
use crate::tool_stream::ToolStreamEvent;
use std::fmt::Write as _;
use std::io::{self, Write};

pub const SLASH_HELP: &str = "\
Commands:\n\
  /clear           Clear conversation turns while keeping the system prompt\n\
  /system <text>   Replace the active system prompt\n\
  /thinking        Toggle thinking mode (or pass /thinking on|off)\n\
  /help            Show this command summary\n\
  /exit, /quit     Leave interactive chat\n";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlashCommand {
    Clear,
    SetSystem(String),
    ToggleThinking(Option<bool>),
    Help,
    Exit,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlashEffect {
    Output(String),
    Exit,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatSession {
    pub system_prompt: Option<String>,
    pub enable_thinking: bool,
    pub turns: Vec<ChatMessage>,
}

impl ChatSession {
    pub fn new(system_prompt: Option<String>, enable_thinking: bool) -> Self {
        let system_prompt = system_prompt.and_then(|s| {
            let t = s.trim();
            (!t.is_empty()).then(|| t.to_string())
        });
        Self {
            system_prompt,
            enable_thinking,
            turns: Vec::new(),
        }
    }

    pub fn push_user(&mut self, content: impl Into<String>) {
        self.turns.push(ChatMessage {
            role: "user".to_string(),
            content: content.into(),
        });
    }

    pub fn push_assistant(&mut self, content: impl Into<String>) {
        self.turns.push(ChatMessage {
            role: "assistant".to_string(),
            content: content.into(),
        });
    }

    pub fn clear(&mut self) {
        self.turns.clear();
    }

    pub fn set_system(&mut self, prompt: impl Into<String>) {
        let text = prompt.into();
        let trimmed = text.trim();
        self.system_prompt = (!trimmed.is_empty()).then(|| trimmed.to_string());
    }

    pub fn messages(&self) -> Vec<ChatMessage> {
        let mut out = Vec::with_capacity(self.turns.len() + usize::from(self.system_prompt.is_some()));
        if let Some(sys) = self.system_prompt.as_ref().filter(|s| !s.is_empty()) {
            out.push(ChatMessage {
                role: "system".to_string(),
                content: sys.clone(),
            });
        }
        out.extend(self.turns.iter().cloned());
        out
    }

    pub fn apply_command(&mut self, cmd: &SlashCommand) -> SlashEffect {
        match cmd {
            SlashCommand::Clear => {
                self.clear();
                SlashEffect::Output("Conversation cleared.".to_string())
            }
            SlashCommand::SetSystem(text) => {
                self.set_system(text.clone());
                SlashEffect::Output("System prompt updated.".to_string())
            }
            SlashCommand::ToggleThinking(explicit) => {
                self.enable_thinking = explicit.unwrap_or(!self.enable_thinking);
                let state = if self.enable_thinking {
                    "enabled"
                } else {
                    "disabled"
                };
                SlashEffect::Output(format!("Thinking {state}."))
            }
            SlashCommand::Help => SlashEffect::Output(SLASH_HELP.trim_end().to_string()),
            SlashCommand::Exit => SlashEffect::Exit,
        }
    }
}

pub fn parse_slash_command(line: &str) -> Option<Result<SlashCommand, String>> {
    let trimmed = line.trim();
    if !trimmed.starts_with('/') {
        return None;
    }

    let (head, rest) = match trimmed.split_once(char::is_whitespace) {
        Some((h, r)) => (h, r.trim()),
        None => (trimmed, ""),
    };

    Some(match head {
        "/clear" => Ok(SlashCommand::Clear),
        "/system" => {
            if rest.is_empty() {
                Err("usage: /system <text>".to_string())
            } else {
                Ok(SlashCommand::SetSystem(rest.to_string()))
            }
        }
        "/thinking" => match rest.to_ascii_lowercase().as_str() {
            "" => Ok(SlashCommand::ToggleThinking(None)),
            "on" | "true" | "1" => Ok(SlashCommand::ToggleThinking(Some(true))),
            "off" | "false" | "0" => Ok(SlashCommand::ToggleThinking(Some(false))),
            _ => Err("usage: /thinking [on|off]".to_string()),
        },
        "/help" => Ok(SlashCommand::Help),
        "/exit" | "/quit" => Ok(SlashCommand::Exit),
        other => Err(format!("unknown command {other} (try /help)")),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamSection {
    Idle,
    Thinking,
    Answer,
}

pub struct ChatStreamPrinter {
    use_color: bool,
    section: StreamSection,
    trailing_newline: bool,
    thinking_buf: String,
    answer_buf: String,
}

impl ChatStreamPrinter {
    pub fn new(use_color: bool) -> Self {
        Self {
            use_color,
            section: StreamSection::Idle,
            trailing_newline: true,
            thinking_buf: String::new(),
            answer_buf: String::new(),
        }
    }

    pub fn push_event<W: Write>(
        &mut self,
        event: &ToolStreamEvent,
        out: &mut W,
    ) -> io::Result<()> {
        match event {
            ToolStreamEvent::ReasoningDelta(chunk) if !chunk.is_empty() => {
                if self.section != StreamSection::Thinking {
                    if self.section == StreamSection::Answer && !self.trailing_newline {
                        out.write_all(b"\n")?;
                    }
                    if self.use_color {
                        out.write_all(b"\x1b[2m[thinking]\n")?;
                    } else {
                        out.write_all(b"[thinking]\n")?;
                    }
                    self.section = StreamSection::Thinking;
                    self.trailing_newline = true;
                }
                out.write_all(chunk.as_bytes())?;
                out.flush()?;
                self.thinking_buf.push_str(chunk);
                self.trailing_newline = chunk.ends_with('\n');
            }
            ToolStreamEvent::TextDelta(chunk) if !chunk.is_empty() => {
                if self.section == StreamSection::Thinking {
                    if !self.trailing_newline {
                        out.write_all(b"\n")?;
                    }
                    if self.use_color {
                        out.write_all(b"[/thinking]\x1b[0m\n")?;
                    } else {
                        out.write_all(b"[/thinking]\n")?;
                    }
                }
                self.section = StreamSection::Answer;
                out.write_all(chunk.as_bytes())?;
                out.flush()?;
                self.answer_buf.push_str(chunk);
                self.trailing_newline = chunk.ends_with('\n');
            }
            _ => {}
        }
        Ok(())
    }

    pub fn finish<W: Write>(&mut self, out: &mut W) -> io::Result<()> {
        match self.section {
            StreamSection::Idle => {}
            StreamSection::Thinking => {
                if !self.trailing_newline {
                    out.write_all(b"\n")?;
                }
                if self.use_color {
                    out.write_all(b"[/thinking]\x1b[0m\n")?;
                } else {
                    out.write_all(b"[/thinking]\n")?;
                }
            }
            StreamSection::Answer => {
                if !self.trailing_newline {
                    out.write_all(b"\n")?;
                }
            }
        }
        self.section = StreamSection::Idle;
        self.trailing_newline = true;
        out.flush()
    }

    pub fn thinking_text(&self) -> &str {
        &self.thinking_buf
    }

    pub fn answer_text(&self) -> &str {
        &self.answer_buf
    }

    pub fn reset(&mut self) {
        self.section = StreamSection::Idle;
        self.trailing_newline = true;
        self.thinking_buf.clear();
        self.answer_buf.clear();
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    const TIB: f64 = GIB * 1024.0;

    let b = bytes as f64;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if b < MIB {
        format!("{:.1} KiB", b / KIB)
    } else if b < GIB {
        format!("{:.1} MiB", b / MIB)
    } else if b < TIB {
        format!("{:.2} GiB", b / GIB)
    } else {
        format!("{:.2} TiB", b / TIB)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheTableRow {
    pub repo_id: String,
    pub revision: String,
    pub total_bytes: u64,
    pub files: usize,
    pub snapshot_path: String,
}

pub fn format_cache_table(rows: &[CacheTableRow]) -> String {
    if rows.is_empty() {
        return "No cached models.\n".to_string();
    }

    let formatted: Vec<(String, String)> = rows
        .iter()
        .map(|r| (r.files.to_string(), format_bytes(r.total_bytes)))
        .collect();

    let mut w_repo = "MODEL".len();
    let mut w_rev = "REVISION".len();
    let mut w_files = "FILES".len();
    let mut w_size = "SIZE".len();
    let mut w_path = "PATH".len();

    for (r, (files_s, size_s)) in rows.iter().zip(&formatted) {
        w_repo = w_repo.max(r.repo_id.len());
        w_rev = w_rev.max(r.revision.len());
        w_files = w_files.max(files_s.len());
        w_size = w_size.max(size_s.len());
        w_path = w_path.max(r.snapshot_path.len());
    }

    let total_width = w_repo + w_rev + w_files + w_size + w_path + 8;
    let mut out = String::with_capacity((rows.len() + 4) * (total_width + 2));

    // ignore: fmt::Write for String is infallible.
    let _ = writeln!(
        out,
        "{:<w_repo$}  {:<w_rev$}  {:>w_files$}  {:>w_size$}  {:<w_path$}",
        "MODEL", "REVISION", "FILES", "SIZE", "PATH"
    );
    // ignore: fmt::Write for String is infallible.
    let _ = writeln!(out, "{}", "-".repeat(total_width));

    let mut total_bytes = 0u64;
    for (r, (files_s, size_s)) in rows.iter().zip(&formatted) {
        total_bytes = total_bytes.saturating_add(r.total_bytes);
        // ignore: fmt::Write for String is infallible.
        let _ = writeln!(
            out,
            "{:<w_repo$}  {:<w_rev$}  {:>w_files$}  {:>w_size$}  {:<w_path$}",
            r.repo_id, r.revision, files_s, size_s, r.snapshot_path
        );
    }

    // ignore: fmt::Write for String is infallible.
    let _ = writeln!(
        out,
        "Total: {} {} ({})",
        rows.len(),
        if rows.len() == 1 { "model" } else { "models" },
        format_bytes(total_bytes)
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_session_tracks_turns_system_and_clear() {
        let mut sess = ChatSession::new(Some("  Be concise.  ".to_string()), true);
        sess.push_user("Hello");
        sess.push_assistant("Hi.");
        let msgs = sess.messages();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0].role, "system");
        assert_eq!(msgs[0].content, "Be concise.");
        assert_eq!(msgs[1].role, "user");
        assert_eq!(msgs[2].role, "assistant");

        assert_eq!(
            sess.apply_command(&SlashCommand::Clear),
            SlashEffect::Output("Conversation cleared.".to_string())
        );
        assert!(sess.turns.is_empty());
        assert_eq!(sess.messages().len(), 1);
        assert_eq!(sess.messages()[0].content, "Be concise.");
    }

    #[test]
    fn slash_command_parser_and_effects() {
        assert!(parse_slash_command("hello world").is_none());
        assert_eq!(parse_slash_command("/clear"), Some(Ok(SlashCommand::Clear)));
        assert_eq!(
            parse_slash_command("  /system   Answer in Rust.  "),
            Some(Ok(SlashCommand::SetSystem("Answer in Rust.".to_string())))
        );
        assert!(matches!(parse_slash_command("/system   "), Some(Err(_))));
        assert_eq!(
            parse_slash_command("/thinking"),
            Some(Ok(SlashCommand::ToggleThinking(None)))
        );
        assert_eq!(
            parse_slash_command("/thinking off"),
            Some(Ok(SlashCommand::ToggleThinking(Some(false))))
        );
        assert_eq!(parse_slash_command("/exit"), Some(Ok(SlashCommand::Exit)));
        assert_eq!(parse_slash_command("/quit"), Some(Ok(SlashCommand::Exit)));
        assert_eq!(parse_slash_command("/help"), Some(Ok(SlashCommand::Help)));
        assert!(matches!(parse_slash_command("/unknown"), Some(Err(_))));

        let mut sess = ChatSession::new(None, false);
        assert_eq!(
            sess.apply_command(&SlashCommand::ToggleThinking(None)),
            SlashEffect::Output("Thinking enabled.".to_string())
        );
        assert!(sess.enable_thinking);
        assert_eq!(
            sess.apply_command(&SlashCommand::SetSystem("New sys".to_string())),
            SlashEffect::Output("System prompt updated.".to_string())
        );
        assert_eq!(sess.system_prompt.as_deref(), Some("New sys"));
        assert_eq!(sess.apply_command(&SlashCommand::Exit), SlashEffect::Exit);
    }

    #[test]
    fn stream_printer_separates_thinking_and_answer_cleanly() {
        let mut printer = ChatStreamPrinter::new(false);
        let mut out = Vec::new();
        printer
            .push_event(&ToolStreamEvent::ReasoningDelta("plan 1".to_string()), &mut out)
            .unwrap();
        printer
            .push_event(&ToolStreamEvent::ReasoningDelta(", plan 2".to_string()), &mut out)
            .unwrap();
        printer
            .push_event(&ToolStreamEvent::TextDelta("Final ".to_string()), &mut out)
            .unwrap();
        printer
            .push_event(&ToolStreamEvent::TextDelta("answer".to_string()), &mut out)
            .unwrap();
        printer.finish(&mut out).unwrap();

        let rendered = String::from_utf8(out).unwrap();
        assert_eq!(
            rendered,
            "[thinking]\nplan 1, plan 2\n[/thinking]\nFinal answer\n"
        );
        assert_eq!(printer.thinking_text(), "plan 1, plan 2");
        assert_eq!(printer.answer_text(), "Final answer");
    }

    #[test]
    fn format_bytes_and_cache_table_render_cleanly() {
        assert_eq!(format_bytes(0), "0 B");
        assert_eq!(format_bytes(512), "512 B");
        assert_eq!(format_bytes(1536), "1.5 KiB");
        assert_eq!(format_bytes(4 * 1024 * 1024), "4.0 MiB");
        assert_eq!(format_bytes(2 * 1024 * 1024 * 1024), "2.00 GiB");
        assert_eq!(format_bytes(3 * 1024 * 1024 * 1024 * 1024), "3.00 TiB");

        assert_eq!(format_cache_table(&[]), "No cached models.\n");

        let rows = vec![
            CacheTableRow {
                repo_id: "Qwen/Qwen4-35B-A3B".to_string(),
                revision: "main".to_string(),
                total_bytes: 2 * 1024 * 1024 * 1024,
                files: 12,
                snapshot_path: "/cache/qwen4/snapshots/abc".to_string(),
            },
            CacheTableRow {
                repo_id: "meta-llama/Llama-3.2".to_string(),
                revision: "v1".to_string(),
                total_bytes: 512 * 1024 * 1024,
                files: 4,
                snapshot_path: "/cache/llama/snapshots/def".to_string(),
            },
        ];
        let table = format_cache_table(&rows);
        assert!(table.contains("MODEL"));
        assert!(table.contains("Qwen/Qwen4-35B-A3B"));
        assert!(table.contains("2.00 GiB"));
        assert!(table.contains("512.0 MiB"));
        assert!(table.contains("Total: 2 models (2.50 GiB)"));
    }
}
