use crate::engine::RuntimeError;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TraceEvent {
    pub cat: String,
    pub name: String,
    pub ph: &'static str,
    pub pid: u32,
    pub tid: String,
    pub ts: u64,
    pub dur: u64,
    pub args: Value,
}

#[derive(Clone, Debug, Default)]
pub struct TraceRecorder {
    events: Vec<TraceEvent>,
}

impl TraceRecorder {
    pub fn new() -> Self {
        Self { events: Vec::new() }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            events: Vec::with_capacity(cap),
        }
    }

    pub fn span(
        &mut self,
        cat: &str,
        name: &str,
        tid: &str,
        start_us: u64,
        dur_us: u64,
        args: Value,
    ) {
        self.events.push(TraceEvent {
            cat: cat.to_string(),
            name: name.to_string(),
            ph: "X",
            pid: 1,
            tid: tid.to_string(),
            ts: start_us,
            dur: dur_us,
            args,
        });
    }

    pub fn record_gpu_stream_span(
        &mut self,
        stream: &str,
        name: &str,
        start_us: u64,
        dur_us: u64,
        args: Value,
    ) {
        self.span("gpu_stream", name, stream, start_us, dur_us, args);
    }

    pub fn event_count(&self) -> usize {
        self.events.len()
    }

    pub fn events(&self) -> &[TraceEvent] {
        &self.events
    }

    pub fn clear(&mut self) {
        self.events.clear();
    }

    pub fn to_perfetto_value(&self) -> Value {
        json!({
            "traceEvents": self.events,
            "displayTimeUnit": "ns",
        })
    }

    pub fn write_perfetto_json(&self, path: &Path) -> Result<(), RuntimeError> {
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        let payload = self.to_perfetto_value();
        serde_json::to_writer_pretty(&mut writer, &payload)?;
        writer.flush()?;
        Ok(())
    }
}
