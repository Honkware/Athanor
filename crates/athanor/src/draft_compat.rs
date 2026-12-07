use athanor_ir::model::ModelConfig;
use athanor_ir::vram::{
    DEFAULT_VRAM_HEADROOM_BYTES, HostHardwareProfile, load_config_from_dir, plan_vram,
};
use athanor_quant::checkpoint::{GgufArchive, TensorSource};
use athanor_quant::tokenizer::Tokenizer;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

const DFLASH_KV_CAP_TOKENS: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrafterKind {
    DFlash2,
    Eagle3,
    BuiltinMtp,
    StandaloneLlm,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftPreflightReport {
    pub kind: DrafterKind,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub target_vram_bytes: u64,
    pub draft_vram_bytes: u64,
}

impl DraftPreflightReport {
    pub fn is_ok(&self) -> bool {
        self.errors.is_empty()
    }
}

struct LoadedModelInspect {
    cfg: ModelConfig,
    tokenizer: Option<Tokenizer>,
}

enum DraftInspect {
    ConfigJson {
        raw: Value,
        dir: PathBuf,
    },
    Model(Box<LoadedModelInspect>),
}

fn find_gguf_or_header(dir: &Path) -> Option<PathBuf> {
    let mut ggufs = Vec::new();
    let mut headers = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = fs::read_dir(&d) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if name.ends_with(".gguf") {
                ggufs.push(p);
            } else if name.ends_with(".gguf.header") {
                headers.push(p);
            }
        }
    }
    ggufs.sort();
    if let Some(first) = ggufs
        .iter()
        .find(|p| {
            p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.contains("-00001-of-"))
        })
        .or_else(|| ggufs.first())
    {
        return Some(first.clone());
    }
    headers.sort();
    headers.into_iter().next()
}

fn inspect_model_endpoint(path: &Path) -> Result<LoadedModelInspect, String> {
    if path.is_file() {
        let ar = GgufArchive::open(path)
            .map_err(|e| format!("open GGUF {}: {e}", path.display()))?;
        let cfg = ar
            .model_config()
            .cloned()
            .ok_or_else(|| format!("missing model config metadata in {}", path.display()))?;
        let tokenizer = Tokenizer::from_gguf(&ar).ok();
        return Ok(LoadedModelInspect { cfg, tokenizer });
    }
    if !path.is_dir() {
        return Err(format!("model path does not exist: {}", path.display()));
    }
    if path.join("config.json").is_file() {
        let cfg = load_config_from_dir(path).map_err(|e| e.to_string())?;
        let tokenizer = Tokenizer::open_model_dir(path).map_err(|e| e.to_string())?;
        return Ok(LoadedModelInspect { cfg, tokenizer });
    }
    let Some(gguf_path) = find_gguf_or_header(path) else {
        return Err(format!(
            "no config.json, .gguf, or .gguf.header found in {}",
            path.display()
        ));
    };
    let ar = GgufArchive::open(&gguf_path)
        .map_err(|e| format!("open GGUF {}: {e}", gguf_path.display()))?;
    let cfg = ar
        .model_config()
        .cloned()
        .ok_or_else(|| format!("missing model config metadata in {}", gguf_path.display()))?;
    let tokenizer = Tokenizer::from_gguf(&ar).ok();
    Ok(LoadedModelInspect { cfg, tokenizer })
}

fn classify_config_json(val: &Value) -> DrafterKind {
    let text = val.get("text_config").unwrap_or(val);
    if val.get("dflash_config").is_some()
        || val.get("target_layer_ids").is_some()
        || text.get("target_layer_ids").is_some()
    {
        return DrafterKind::DFlash2;
    }
    let model_type = val
        .get("model_type")
        .or_else(|| text.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    let has_eagle_arch = val
        .get("architectures")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter().any(|v| {
                v.as_str()
                    .is_some_and(|s| s.to_ascii_lowercase().contains("eagle"))
            })
        });
    if val.get("eagle").is_some() || model_type.contains("eagle") || has_eagle_arch {
        return DrafterKind::Eagle3;
    }
    if val
        .get("num_nextn_predict_layers")
        .or_else(|| text.get("num_nextn_predict_layers"))
        .and_then(Value::as_u64)
        .is_some_and(|n| n > 0)
    {
        return DrafterKind::BuiltinMtp;
    }
    DrafterKind::StandaloneLlm
}

fn inspect_draft_endpoint(path: &Path) -> Result<(DrafterKind, DraftInspect), String> {
    if path.is_file() {
        let model = inspect_model_endpoint(path)?;
        return Ok((DrafterKind::StandaloneLlm, DraftInspect::Model(Box::new(model))));
    }
    if !path.is_dir() {
        return Err(format!("draft path does not exist: {}", path.display()));
    }
    let cfg_path = path.join("config.json");
    if cfg_path.is_file() {
        let raw_str = fs::read_to_string(&cfg_path)
            .map_err(|e| format!("read {}: {e}", cfg_path.display()))?;
        let raw: Value = serde_json::from_str(&raw_str)
            .map_err(|e| format!("parse {}: {e}", cfg_path.display()))?;
        let kind = classify_config_json(&raw);
        match kind {
            DrafterKind::DFlash2 | DrafterKind::Eagle3 => {
                return Ok((
                    kind,
                    DraftInspect::ConfigJson {
                        raw,
                        dir: path.to_path_buf(),
                    },
                ));
            }
            DrafterKind::BuiltinMtp | DrafterKind::StandaloneLlm => {
                let tokenizer = Tokenizer::open_model_dir(path).map_err(|e| e.to_string())?;
                let cfg = ModelConfig::from_hf_config_json(&raw_str).map_err(|e| e.to_string())?;
                return Ok((
                    kind,
                    DraftInspect::Model(Box::new(LoadedModelInspect { cfg, tokenizer })),
                ));
            }
        }
    }
    let model = inspect_model_endpoint(path)?;
    Ok((DrafterKind::StandaloneLlm, DraftInspect::Model(Box::new(model))))
}

fn tokenizer_stride_fingerprint(tok: &Tokenizer, vocab_size: usize) -> [u8; 32] {
    let mut hasher = Sha256::new();
    let n = vocab_size.min(tok.vocab_size());
    if n > 0 {
        let points = n.min(64);
        for i in 0..points {
            let id = ((i as u64 * n as u64) / points as u64) as u32;
            let bytes = tok.token_bytes(id).unwrap_or(&[]);
            hasher.update(id.to_le_bytes());
            hasher.update((bytes.len() as u32).to_le_bytes());
            hasher.update(bytes);
        }
    }
    hasher.finalize().into()
}

fn vram_budget_bytes(hw: &HostHardwareProfile) -> Option<u64> {
    let free = hw.cards.first().map(|c| c.free_vram_bytes)?;
    if free == 0 {
        return None;
    }
    let headroom = DEFAULT_VRAM_HEADROOM_BYTES.min(free / 8);
    Some(free.saturating_sub(headroom))
}

fn estimate_dflash_vram_bytes(cfg_v: &Value, target_cfg: &ModelConfig, n_taps: usize) -> (u64, u64) {
    let df_cfg = cfg_v.get("dflash_config").unwrap_or(cfg_v);
    let num_layers = cfg_v["num_hidden_layers"].as_u64().unwrap_or(5);
    let hidden = cfg_v["hidden_size"]
        .as_u64()
        .unwrap_or(target_cfg.hidden_size as u64);
    let inter = cfg_v["intermediate_size"]
        .as_u64()
        .unwrap_or(hidden * 3);
    let n_q = cfg_v["num_attention_heads"].as_u64().unwrap_or(16);
    let n_kv = cfg_v["num_key_value_heads"].as_u64().unwrap_or(2);
    let head_dim = cfg_v["head_dim"].as_u64().unwrap_or(128);
    let sel_rank = df_cfg["selector_rank"].as_u64().unwrap_or(256);
    let taps = (n_taps as u64).max(1);

    let fc_bytes = hidden * hidden * taps;
    let per_layer_proj = hidden * (n_q * head_dim * 2 + n_kv * head_dim * 2 + inter * 3);
    let codebook_bytes = 2 * (target_cfg.vocab_size as u64) * sel_rank * 2;
    let kv_bytes = num_layers * DFLASH_KV_CAP_TOKENS * n_kv * head_dim * 2 * 2;
    let total = fc_bytes + num_layers * per_layer_proj + hidden * sel_rank + codebook_bytes + kv_bytes;
    (total, kv_bytes)
}

fn read_safetensors_tensor_shape(dir: &Path, tensor_name: &str) -> Result<Option<Vec<u64>>, String> {
    let idx_path = dir.join("model.safetensors.index.json");
    let shard_path = if idx_path.is_file() {
        let idx_raw = fs::read_to_string(&idx_path)
            .map_err(|e| format!("read {}: {e}", idx_path.display()))?;
        let idx_val: Value = serde_json::from_str(&idx_raw)
            .map_err(|e| format!("parse {}: {e}", idx_path.display()))?;
        let Some(rel) = idx_val
            .get("weight_map")
            .and_then(|wm| wm.get(tensor_name))
            .and_then(Value::as_str)
        else {
            return Ok(None);
        };
        let p = Path::new(rel);
        if p.is_absolute()
            || p.components()
                .any(|c| !matches!(c, Component::Normal(_)))
        {
            return Err(format!("unsafe shard path {rel:?} in {}", idx_path.display()));
        }
        dir.join(p)
    } else {
        dir.join("model.safetensors")
    };
    if !shard_path.is_file() {
        return Ok(None);
    }

    let mut file = File::open(&shard_path)
        .map_err(|e| format!("open {}: {e}", shard_path.display()))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| format!("read safetensors header length {}: {e}", shard_path.display()))?;
    let hdr_len = usize::try_from(u64::from_le_bytes(len_buf))
        .map_err(|_| format!("safetensors header length overflow in {}", shard_path.display()))?;
    if hdr_len == 0 || hdr_len > (100 << 20) {
        return Err(format!(
            "safetensors header length {hdr_len} out of bounds in {}",
            shard_path.display()
        ));
    }
    let mut hdr_bytes = vec![0u8; hdr_len];
    file.read_exact(&mut hdr_bytes)
        .map_err(|e| format!("read safetensors header {}: {e}", shard_path.display()))?;
    let hdr: Value = serde_json::from_slice(&hdr_bytes)
        .map_err(|e| format!("parse safetensors header {}: {e}", shard_path.display()))?;
    let Some(shape_arr) = hdr
        .get(tensor_name)
        .and_then(|t| t.get("shape"))
        .and_then(Value::as_array)
    else {
        return Ok(None);
    };
    let mut shape = Vec::with_capacity(shape_arr.len());
    for d in shape_arr {
        let dim = d
            .as_u64()
            .ok_or_else(|| format!("non-integer shape dim on {tensor_name}"))?;
        shape.push(dim);
    }
    Ok(Some(shape))
}

pub fn validate_draft_compatibility(
    target_path: &Path,
    draft_path: &Path,
    hw: &HostHardwareProfile,
) -> Result<DraftPreflightReport, String> {
    let target = inspect_model_endpoint(target_path)?;
    let (kind, draft) = inspect_draft_endpoint(draft_path)?;
    let target_plan = plan_vram(&target.cfg, hw, None).map_err(|e| e.to_string())?;
    let target_vram_bytes = target_plan
        .estimated_weight_bytes
        .saturating_add(target_plan.allocator_slack_bytes)
        .saturating_add(target_plan.gdn_state_bytes_per_slot);

    let mut errors = Vec::new();
    let mut warnings = Vec::new();
    let draft_vram_bytes: u64;

    match (kind, draft) {
        (DrafterKind::DFlash2, DraftInspect::ConfigJson { raw, dir, .. }) => {
            let df_cfg = raw.get("dflash_config").unwrap_or(&raw);
            if !target.cfg.is_qwen4_moe() {
                errors.push(format!(
                    "DFlash2 drafter requires a qwen4_moe target model (found model_type {:?})",
                    target.cfg.model_type
                ));
            }
            if let Some(df_hidden) = raw.get("hidden_size").and_then(Value::as_u64) {
                if df_hidden != target.cfg.hidden_size as u64 {
                    errors.push(format!(
                        "DFlash2 hidden_size {df_hidden} != target hidden_size {}",
                        target.cfg.hidden_size
                    ));
                }
            } else {
                errors.push("DFlash2 config.json is missing hidden_size".into());
            }

            if let Some(df_vocab) = raw.get("vocab_size").and_then(Value::as_u64)
                && df_vocab != target.cfg.vocab_size as u64
            {
                errors.push(format!(
                    "DFlash2 vocab_size {df_vocab} != target vocab_size {}",
                    target.cfg.vocab_size
                ));
            }

            let target_layer_ids: Vec<u64> = df_cfg
                .get("target_layer_ids")
                .or_else(|| raw.get("target_layer_ids"))
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_u64).collect())
                .unwrap_or_default();
            if target_layer_ids.is_empty() {
                errors.push("DFlash2 config.json has empty or missing target_layer_ids".into());
            } else {
                for &lid in &target_layer_ids {
                    if lid >= target.cfg.num_layers as u64 {
                        errors.push(format!(
                            "DFlash2 target_layer_id {lid} >= target num_hidden_layers {}",
                            target.cfg.num_layers
                        ));
                    }
                }
            }

            let mask_token_id = df_cfg
                .get("mask_token_id")
                .or_else(|| raw.get("mask_token_id"))
                .and_then(Value::as_u64)
                .unwrap_or(248_077);
            if mask_token_id >= target.cfg.vocab_size as u64 {
                errors.push(format!(
                    "DFlash2 mask_token_id {mask_token_id} >= target vocab_size {}",
                    target.cfg.vocab_size
                ));
            }

            let st_single = dir.join("model.safetensors");
            let st_index = dir.join("model.safetensors.index.json");
            if st_single.is_file() || st_index.is_file() {
                let df_hidden = raw
                    .get("hidden_size")
                    .and_then(Value::as_u64)
                    .unwrap_or(target.cfg.hidden_size as u64);
                let expected_shape = [
                    df_hidden,
                    df_hidden.saturating_mul(target_layer_ids.len() as u64),
                ];
                match read_safetensors_tensor_shape(&dir, "fc.weight")? {
                    Some(shape) => {
                        if shape.as_slice() != expected_shape {
                            errors.push(format!(
                                "DFlash2 fc.weight shape {:?} != expected {:?}",
                                shape, expected_shape
                            ));
                        }
                    }
                    None => errors.push("DFlash2 safetensors is missing fc.weight".into()),
                }
            }

            let (est_total, df_kv_bytes) =
                estimate_dflash_vram_bytes(&raw, &target.cfg, target_layer_ids.len());
            draft_vram_bytes = est_total;

            if let Some(budget) = vram_budget_bytes(hw) {
                let combined = target_vram_bytes.saturating_add(draft_vram_bytes);
                if combined > budget {
                    warnings.push(format!(
                        "combined target + DFlash2 VRAM ({:.2} GiB) exceeds GPU budget ({:.2} GiB)",
                        combined as f64 / (1024.0 * 1024.0 * 1024.0),
                        budget as f64 / (1024.0 * 1024.0 * 1024.0),
                    ));
                } else if combined > (budget * 85) / 100 {
                    warnings.push(format!(
                        "combined target + DFlash2 VRAM is tight ({:.2} / {:.2} GiB)",
                        combined as f64 / (1024.0 * 1024.0 * 1024.0),
                        budget as f64 / (1024.0 * 1024.0 * 1024.0),
                    ));
                }
                if combined.saturating_add(target_plan.kv_pool_bytes) > budget {
                    warnings.push(format!(
                        "dense DFlash2 KV cache ({:.1} MiB) shrinks shared target KV pool",
                        df_kv_bytes as f64 / (1024.0 * 1024.0),
                    ));
                }
            }
        }
        (DrafterKind::Eagle3, DraftInspect::ConfigJson { raw, .. }) => {
            let text = raw.get("text_config").unwrap_or(&raw);
            if let Some(h) = text.get("hidden_size").and_then(Value::as_u64)
                && h != target.cfg.hidden_size as u64
            {
                errors.push(format!(
                    "Eagle3 hidden_size {h} != target hidden_size {}",
                    target.cfg.hidden_size
                ));
            }
            if let Some(v) = text.get("vocab_size").and_then(Value::as_u64)
                && v != target.cfg.vocab_size as u64
            {
                errors.push(format!(
                    "Eagle3 vocab_size {v} != target vocab_size {}",
                    target.cfg.vocab_size
                ));
            }
            errors.push("Eagle3 external drafter runtime is not yet supported by Athanor".into());
            let hidden = text
                .get("hidden_size")
                .and_then(Value::as_u64)
                .unwrap_or(target.cfg.hidden_size as u64);
            let inter = text
                .get("intermediate_size")
                .and_then(Value::as_u64)
                .unwrap_or(hidden * 3);
            draft_vram_bytes = hidden * (hidden * 4 + inter * 3) * 2;
        }
        (_, DraftInspect::Model(draft_model)) => {
            if draft_model.cfg.vocab_size != target.cfg.vocab_size {
                errors.push(format!(
                    "draft vocab_size {} != target vocab_size {}",
                    draft_model.cfg.vocab_size, target.cfg.vocab_size
                ));
            }
            if target.cfg.gdn_layer_count() > 0 {
                errors.push(format!(
                    "standalone drafter unsupported for target with {} GatedDeltaNet layers (state rollback unsupported)",
                    target.cfg.gdn_layer_count()
                ));
            }
            if draft_model.cfg.max_seq_len == 0 {
                errors.push("draft max_seq_len must be > 0".into());
            } else if draft_model.cfg.max_seq_len < target.cfg.max_seq_len {
                warnings.push(format!(
                    "draft max_seq_len {} < target max_seq_len {}; speculative context capped",
                    draft_model.cfg.max_seq_len, target.cfg.max_seq_len
                ));
            }

            if let (Some(t_tok), Some(d_tok)) =
                (target.tokenizer.as_ref(), draft_model.tokenizer.as_ref())
            {
                if t_tok.vocab_size() != d_tok.vocab_size() {
                    errors.push(format!(
                        "tokenizer vocab_size mismatch: target {} vs draft {}",
                        t_tok.vocab_size(),
                        d_tok.vocab_size()
                    ));
                } else {
                    let t_bos = t_tok.bos_id().or(target.cfg.bos_token_id);
                    let d_bos = d_tok.bos_id().or(draft_model.cfg.bos_token_id);
                    if t_bos != d_bos {
                        errors.push(format!(
                            "tokenizer BOS ID mismatch: target {t_bos:?} vs draft {d_bos:?}"
                        ));
                    }
                    let t_eos = t_tok
                        .eos_id()
                        .or_else(|| target.cfg.eos_token_ids.first().copied());
                    let d_eos = d_tok
                        .eos_id()
                        .or_else(|| draft_model.cfg.eos_token_ids.first().copied());
                    if t_eos != d_eos {
                        errors.push(format!(
                            "tokenizer EOS ID mismatch: target {t_eos:?} vs draft {d_eos:?}"
                        ));
                    }
                    let t_fp = tokenizer_stride_fingerprint(t_tok, target.cfg.vocab_size as usize);
                    let d_fp =
                        tokenizer_stride_fingerprint(d_tok, draft_model.cfg.vocab_size as usize);
                    if t_fp != d_fp {
                        errors.push(
                            "tokenizer 64-point token-bytes SHA256 fingerprint mismatch between target and draft"
                                .into(),
                        );
                    }
                }
            }

            let draft_plan = plan_vram(&draft_model.cfg, hw, None).map_err(|e| e.to_string())?;
            draft_vram_bytes = draft_plan
                .estimated_weight_bytes
                .saturating_add(draft_plan.allocator_slack_bytes)
                .saturating_add(draft_plan.gdn_state_bytes_per_slot);

            if let Some(budget) = vram_budget_bytes(hw) {
                let combined = target_vram_bytes.saturating_add(draft_vram_bytes);
                if combined > budget || !target_plan.fits_in_vram || !draft_plan.fits_in_vram {
                    warnings.push(format!(
                        "combined target + draft VRAM ({:.2} GiB) exceeds GPU budget ({:.2} GiB)",
                        combined as f64 / (1024.0 * 1024.0 * 1024.0),
                        budget as f64 / (1024.0 * 1024.0 * 1024.0),
                    ));
                } else if combined > (budget * 85) / 100
                    || combined.saturating_add(target_plan.kv_pool_bytes) > budget
                {
                    warnings.push(format!(
                        "combined target + draft VRAM is tight ({:.2} / {:.2} GiB)",
                        combined as f64 / (1024.0 * 1024.0 * 1024.0),
                        budget as f64 / (1024.0 * 1024.0 * 1024.0),
                    ));
                }
            } else if target_vram_bytes.saturating_add(draft_vram_bytes)
                > (hw.available_ram_bytes * 85) / 100
            {
                warnings.push("combined target + draft memory is tight for host RAM".into());
            }
        }
        (kind, _) => {
            return Err(format!("unexpected draft metadata format for {kind:?}"));
        }
    }

    Ok(DraftPreflightReport {
        kind,
        errors,
        warnings,
        target_vram_bytes,
        draft_vram_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use athanor_ir::model::{DType, GgufMetaValue};
    use athanor_ir::vram::{HardwareProbe, SyntheticHardwareProbe};
    use athanor_quant::checkpoint::{GgmlType, write_gguf_file_with_arrays, write_safetensors_file};
    use serde_json::json;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let d = std::env::temp_dir().join(format!(
            "athanor_draft_compat_{tag}_{}_{}",
            std::process::id(),
            nanos ^ (id as u128)
        ));
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_qwen4_target_config(dir: &Path, num_layers: u32, hidden_size: u32, vocab_size: u32) {
        fs::create_dir_all(dir).unwrap();
        let cfg = json!({
            "model_type": "qwen4_moe",
            "hidden_size": hidden_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "vocab_size": vocab_size,
            "num_experts": 8,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "hc_count": 4,
            "hc_lowrank": 64,
            "indexer_n_heads": 4,
            "linear_num_value_heads": 4,
            "full_attention_interval": 4
        });
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    }

    fn write_dense_config(dir: &Path, vocab_size: u32, max_seq_len: u32) {
        fs::create_dir_all(dir).unwrap();
        let cfg = json!({
            "model_type": "llama",
            "hidden_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": vocab_size,
            "max_position_embeddings": max_seq_len,
            "bos_token_id": 1,
            "eos_token_id": 2
        });
        fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    }

    fn write_hf_tokenizer(dir: &Path, vocab_size: usize, bos: &str, eos: &str, mut_idx: Option<usize>) {
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".into(), json!(0));
        vocab.insert(bos.into(), json!(1));
        vocab.insert(eos.into(), json!(2));
        for i in 3..vocab_size {
            let tok = if Some(i) == mut_idx {
                format!("mutated_tok_{i}")
            } else {
                format!("tok_{i}")
            };
            vocab.insert(tok, json!(i));
        }
        let tok_json = json!({
            "model": {
                "type": "BPE",
                "vocab": vocab,
                "merges": []
            },
            "added_tokens": [
                {"id": 1, "content": bos, "special": true},
                {"id": 2, "content": eos, "special": true}
            ]
        });
        fs::write(dir.join("tokenizer.json"), tok_json.to_string()).unwrap();
    }

    #[test]
    fn dflash2_preflight_validates_target_layers_mask_and_fc_shape() {
        let root = temp_dir("dflash2");
        let target_dir = root.join("qwen4_target");
        let draft_dir = root.join("dflash_draft");
        write_qwen4_target_config(&target_dir, 12, 128, 1024);
        fs::create_dir_all(&draft_dir).unwrap();

        let df_cfg = json!({
            "num_hidden_layers": 2,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "dflash_config": {
                "target_layer_ids": [2, 6, 10],
                "mask_token_id": 1000,
                "selector_rank": 32
            }
        });
        fs::write(draft_dir.join("config.json"), df_cfg.to_string()).unwrap();
        let hw = SyntheticHardwareProbe::with_single_card(24, 64, (8, 9))
            .probe()
            .unwrap();

        // Metadata-only (no model.safetensors) passes cleanly.
        let ok_rep = validate_draft_compatibility(&target_dir, &draft_dir, &hw).unwrap();
        assert_eq!(ok_rep.kind, DrafterKind::DFlash2);
        assert!(ok_rep.is_ok(), "unexpected errors: {:?}", ok_rep.errors);

        // Correct fc.weight [hidden_size, len(taps) * hidden_size] passes.
        let fc_bytes = vec![0u8; 128 * (3 * 128) * 2];
        write_safetensors_file(
            &draft_dir.join("model.safetensors"),
            &[("fc.weight", DType::Bf16, &[128, 3 * 128], &fc_bytes)],
            None::<&HashMap<String, String>>,
        )
        .unwrap();
        let ok_st = validate_draft_compatibility(&target_dir, &draft_dir, &hw).unwrap();
        assert!(ok_st.is_ok(), "unexpected errors: {:?}", ok_st.errors);

        // Mismatched fc.weight shape fails.
        let bad_fc_bytes = vec![0u8; 128 * 256 * 2];
        write_safetensors_file(
            &draft_dir.join("model.safetensors"),
            &[("fc.weight", DType::Bf16, &[128, 256], &bad_fc_bytes)],
            None::<&HashMap<String, String>>,
        )
        .unwrap();
        let bad_shape = validate_draft_compatibility(&target_dir, &draft_dir, &hw).unwrap();
        assert!(bad_shape.errors.iter().any(|e| e.contains("fc.weight")));

        // Out-of-range layer id, bad mask_token_id, and non-Qwen4 target all fail.
        let bad_df_cfg = json!({
            "hidden_size": 256,
            "dflash_config": {
                "target_layer_ids": [12],
                "mask_token_id": 1024
            }
        });
        fs::write(draft_dir.join("config.json"), bad_df_cfg.to_string()).unwrap();
        let dense_target = root.join("dense_target");
        write_dense_config(&dense_target, 1024, 4096);
        let bad_rep = validate_draft_compatibility(&dense_target, &draft_dir, &hw).unwrap();
        assert!(bad_rep.errors.len() >= 4, "errors: {:?}", bad_rep.errors);

        let _ = fs::remove_dir_all(&root); // ignore: cleanup temp directory.
    }

    #[test]
    fn standalone_preflight_checks_gdn_vocab_tokenizer_and_vram_warnings() {
        let root = temp_dir("standalone");
        let target_dir = root.join("target");
        let draft_dir = root.join("draft");
        write_dense_config(&target_dir, 256, 8192);
        write_dense_config(&draft_dir, 256, 4096);
        write_hf_tokenizer(&target_dir, 256, "<s>", "</s>", None);
        write_hf_tokenizer(&draft_dir, 256, "<s>", "</s>", None);

        let hw_ok = SyntheticHardwareProbe::with_single_card(32, 64, (8, 9))
            .probe()
            .unwrap();
        let rep = validate_draft_compatibility(&target_dir, &draft_dir, &hw_ok).unwrap();
        assert_eq!(rep.kind, DrafterKind::StandaloneLlm);
        assert!(rep.is_ok(), "unexpected errors: {:?}", rep.errors);
        assert!(rep.warnings.iter().any(|w| w.contains("max_seq_len")));

        // Mutating one strided token (id 64) triggers 64-point fingerprint failure.
        write_hf_tokenizer(&draft_dir, 256, "<s>", "</s>", Some(64));
        let bad_fp = validate_draft_compatibility(&target_dir, &draft_dir, &hw_ok).unwrap();
        assert!(bad_fp.errors.iter().any(|e| e.contains("fingerprint")));

        // Hybrid GDN target rejects standalone drafter cleanly.
        let hybrid_dir = root.join("hybrid_target");
        write_qwen4_target_config(&hybrid_dir, 8, 128, 256);
        let gdn_err = validate_draft_compatibility(&hybrid_dir, &draft_dir, &hw_ok).unwrap();
        assert!(gdn_err.errors.iter().any(|e| e.contains("GatedDeltaNet")));

        // Eagle3 classifies properly.
        let eagle_dir = root.join("eagle");
        fs::create_dir_all(&eagle_dir).unwrap();
        fs::write(
            eagle_dir.join("config.json"),
            json!({"eagle": {"num_layers": 1}, "hidden_size": 128, "vocab_size": 256}).to_string(),
        )
        .unwrap();
        let eagle_rep = validate_draft_compatibility(&target_dir, &eagle_dir, &hw_ok).unwrap();
        assert_eq!(eagle_rep.kind, DrafterKind::Eagle3);
        assert!(!eagle_rep.errors.is_empty());

        // GGUF target + GGUF draft works too.
        let gguf_target = root.join("t.gguf");
        let gguf_draft = root.join("d.gguf");
        let tokens: Vec<String> = (0..256).map(|i| format!("w{i}")).collect();
        let tok_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let kv = [
            ("general.architecture", GgufMetaValue::String("llama".into())),
            ("llama.embedding_length", GgufMetaValue::U32(64)),
            ("llama.block_count", GgufMetaValue::U32(2)),
            ("llama.attention.head_count", GgufMetaValue::U32(4)),
            ("llama.attention.head_count_kv", GgufMetaValue::U32(2)),
            ("llama.vocab_size", GgufMetaValue::U32(256)),
            ("tokenizer.ggml.bos_token_id", GgufMetaValue::U32(1)),
            ("tokenizer.ggml.eos_token_id", GgufMetaValue::U32(2)),
        ];
        write_gguf_file_with_arrays(
            &gguf_target,
            &kv,
            &[("tokenizer.ggml.tokens", &tok_refs)],
            &[("dummy", GgmlType::F32, &[4], &[0u8; 16])],
        )
        .unwrap();
        write_gguf_file_with_arrays(
            &gguf_draft,
            &kv,
            &[("tokenizer.ggml.tokens", &tok_refs)],
            &[("dummy", GgmlType::F32, &[4], &[0u8; 16])],
        )
        .unwrap();
        let gguf_rep = validate_draft_compatibility(&gguf_target, &gguf_draft, &hw_ok).unwrap();
        assert!(gguf_rep.is_ok(), "unexpected gguf errors: {:?}", gguf_rep.errors);

        // Tight 4 GiB card triggers combined VRAM / dense DFlash2 KV warning.
        let tight_q4_target = root.join("q4_tight");
        let tight_df = root.join("df_tight");
        write_qwen4_target_config(&tight_q4_target, 12, 128, 1024);
        fs::create_dir_all(&tight_df).unwrap();
        fs::write(
            tight_df.join("config.json"),
            json!({
                "num_hidden_layers": 5,
                "hidden_size": 128,
                "intermediate_size": 384,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "dflash_config": {"target_layer_ids": [2, 6, 10], "mask_token_id": 1000, "selector_rank": 64}
            })
            .to_string(),
        )
        .unwrap();
        let hw_tight = SyntheticHardwareProbe::with_single_card(4, 32, (8, 9))
            .probe()
            .unwrap();
        let tight_rep = validate_draft_compatibility(&tight_q4_target, &tight_df, &hw_tight).unwrap();
        assert!(tight_rep.is_ok(), "unexpected errors: {:?}", tight_rep.errors);
        assert!(
            tight_rep.warnings.iter().any(|w| w.contains("DFlash2")),
            "expected DFlash2 VRAM/KV warning, got {:?}",
            tight_rep.warnings
        );

        let _ = fs::remove_dir_all(&root); // ignore: cleanup temp directory.
    }
}
