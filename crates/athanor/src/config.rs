use anyhow::{Context, Result};
use athanor_ir::vram::{CardClass, HostHardwareProfile};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

pub const AUTO_BUDGET_PREFIX: &str = "# athanor:auto-budget=";

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AthanorConfig {
    pub model: Option<String>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub idle_unload_sec: Option<u64>,
    pub max_concurrent_slots: Option<u32>,
    pub max_kv_tokens: Option<u64>,
    pub vram_budget_gb: Option<u64>,
    pub ws_idle_timeout_sec: Option<u64>,
    pub synthetic: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardClassDefaults {
    pub card_class: CardClass,
    pub host: String,
    pub port: u16,
    pub idle_unload_sec: u64,
    pub max_concurrent_slots: u32,
    pub max_kv_tokens: u64,
    pub vram_budget_gb: Option<u64>,
    pub ws_idle_timeout_sec: u64,
}

impl CardClassDefaults {
    pub fn for_hardware(hw: &HostHardwareProfile) -> Self {
        let card_class = hw
            .cards
            .first()
            .map(|c| c.card_class)
            .unwrap_or(CardClass::CpuOnly);
        let (max_concurrent_slots, max_kv_tokens, idle_unload_sec, vram_budget_gb) =
            match card_class {
                CardClass::CpuOnly => (4, 8_192, 0, None),
                CardClass::Rtx12Gb => (4, 16_384, 300, Some(10)),
                CardClass::Rtx16Gb => (8, 32_768, 300, Some(14)),
                CardClass::Rtx24Gb => (8, 65_536, 600, Some(22)),
                CardClass::Rtx5090_32Gb => (16, 131_072, 600, Some(30)),
                CardClass::RtxPro6000_96Gb => (32, 262_144, 0, Some(92)),
            };
        Self {
            card_class,
            host: "127.0.0.1".to_string(),
            port: 8080,
            idle_unload_sec,
            max_concurrent_slots,
            max_kv_tokens,
            vram_budget_gb,
            ws_idle_timeout_sec: 300,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ServeOverrides {
    pub model: Option<String>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub idle_unload_sec: Option<u64>,
    pub synthetic: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedConfig {
    pub model: Option<String>,
    pub host: String,
    pub port: u16,
    pub idle_unload_sec: u64,
    pub max_concurrent_slots: u32,
    pub max_kv_tokens: u64,
    pub vram_budget_gb: Option<u64>,
    pub ws_idle_timeout_sec: u64,
    pub synthetic: bool,
    pub card_class: CardClass,
    pub auto_budget_bytes: Option<u64>,
    pub toml_loaded: bool,
}

pub fn parse_auto_budget_comment(raw: &str) -> Option<u64> {
    for line in raw.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(AUTO_BUDGET_PREFIX)
            && let Ok(val) = rest.trim().parse::<u64>()
        {
            return Some(val);
        }
    }
    None
}

pub fn render_toml_with_auto_budget(cfg: &AthanorConfig, budget_bytes: u64) -> Result<String> {
    let body = toml::to_string_pretty(cfg).context("serialize AthanorConfig to TOML")?;
    let mut out = String::with_capacity(body.len() + 64);
    writeln!(out, "{AUTO_BUDGET_PREFIX}{budget_bytes}")?;
    out.push_str(&body);
    Ok(out)
}

pub fn load_toml_config(path: &Path) -> Result<(AthanorConfig, Option<u64>)> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("read config file {}", path.display()))?;
    let budget = parse_auto_budget_comment(&raw);
    let parsed: AthanorConfig =
        toml::from_str(&raw).with_context(|| format!("parse TOML {}", path.display()))?;
    Ok((parsed, budget))
}

pub fn resolve_config_layered(
    toml_cfg: Option<&AthanorConfig>,
    auto_budget_bytes: Option<u64>,
    env_layer: &ServeOverrides,
    cli_layer: &ServeOverrides,
    hw: &HostHardwareProfile,
) -> ResolvedConfig {
    let defaults = CardClassDefaults::for_hardware(hw);
    let file_cfg = toml_cfg.cloned().unwrap_or_default();

    let model = cli_layer
        .model
        .clone()
        .or_else(|| env_layer.model.clone())
        .or(file_cfg.model);
    let host = cli_layer
        .host
        .clone()
        .or_else(|| env_layer.host.clone())
        .or(file_cfg.host)
        .unwrap_or(defaults.host);
    let port = cli_layer
        .port
        .or(env_layer.port)
        .or(file_cfg.port)
        .unwrap_or(defaults.port);
    let idle_unload_sec = cli_layer
        .idle_unload_sec
        .or(env_layer.idle_unload_sec)
        .or(file_cfg.idle_unload_sec)
        .unwrap_or(defaults.idle_unload_sec);
    let synthetic = cli_layer
        .synthetic
        .or(env_layer.synthetic)
        .or(file_cfg.synthetic)
        .unwrap_or(false);

    ResolvedConfig {
        model,
        host,
        port,
        idle_unload_sec,
        max_concurrent_slots: file_cfg
            .max_concurrent_slots
            .unwrap_or(defaults.max_concurrent_slots),
        max_kv_tokens: file_cfg.max_kv_tokens.unwrap_or(defaults.max_kv_tokens),
        vram_budget_gb: file_cfg.vram_budget_gb.or(defaults.vram_budget_gb),
        ws_idle_timeout_sec: file_cfg
            .ws_idle_timeout_sec
            .unwrap_or(defaults.ws_idle_timeout_sec),
        synthetic,
        card_class: defaults.card_class,
        auto_budget_bytes,
        toml_loaded: toml_cfg.is_some(),
    }
}

pub fn load_and_resolve_config(
    explicit_path: Option<&Path>,
    cli_layer: &ServeOverrides,
    hw: &HostHardwareProfile,
) -> Result<ResolvedConfig> {
    let candidate = explicit_path
        .map(|p| (p.to_path_buf(), true))
        .unwrap_or_else(|| (Path::new("athanor.toml").to_path_buf(), false));

    let (toml_cfg, auto_budget) = if candidate.0.exists() {
        let (cfg, budget) = load_toml_config(&candidate.0)?;
        (Some(cfg), budget)
    } else if candidate.1 {
        anyhow::bail!("config file not found: {}", candidate.0.display());
    } else {
        (None, None)
    };

    let env_layer = ServeOverrides {
        model: std::env::var("ATHANOR_MODEL").ok().filter(|s| !s.is_empty()),
        host: std::env::var("ATHANOR_HOST").ok().filter(|s| !s.is_empty()),
        port: std::env::var("ATHANOR_PORT")
            .ok()
            .and_then(|v| v.parse::<u16>().ok()),
        idle_unload_sec: std::env::var("ATHANOR_IDLE_UNLOAD_SEC")
            .ok()
            .and_then(|v| v.parse::<u64>().ok()),
        synthetic: std::env::var("ATHANOR_SYNTHETIC")
            .ok()
            .and_then(|v| parse_env_bool(&v)),
    };

    Ok(resolve_config_layered(
        toml_cfg.as_ref(),
        auto_budget,
        &env_layer,
        cli_layer,
        hw,
    ))
}

fn parse_env_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}
