use crate::IrError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArchitectureKind {
    DenseTransformer,
    MixtureOfExperts,
    HybridAttentionGdn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LayerKind {
    FullAttention,
    SlidingWindowAttention { window: u32 },
    GatedDeltaNet {
        qk_heads: u32,
        value_heads: u32,
        state_dim: u32,
        conv_width: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F32,
    F16,
    Bf16,
    F8E4m3,
    U8,
    I8,
    I32,
    I64,
    U32,
}

impl DType {
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::F8E4m3 | Self::U8 | Self::I8 => 1,
            Self::I64 => 8,
        }
    }

    pub fn byte_len(self, shape: [u32; 4]) -> usize {
        let mut elems: usize = 1;
        for d in shape {
            elems = elems.checked_mul(d.max(1) as usize).expect("shape overflow");
        }
        elems.checked_mul(self.byte_size()).expect("byte_len overflow")
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoeConfig {
    pub num_experts: u32,
    pub num_experts_per_tok: u32,
    pub moe_intermediate_size: u32,
    pub shared_expert_intermediate_size: Option<u32>,
    pub norm_topk_prob: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GdnDefaults {
    pub qk_heads: u32,
    pub value_heads: u32,
    pub state_dim: u32,
    pub conv_width: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4HyperConnConfig {
    pub hc_count: u32,
    pub hc_lowrank: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct QsaConfig {
    pub partial_rotary_factor: f32,
    pub output_gate_sigmoid: bool,
    pub indexer_n_heads: u32,
    pub indexer_kv_heads: u32,
    pub indexer_head_dim: u32,
    pub indexer_compress_ratio: u32,
    pub indexer_budget: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleConfig {
    pub layer_id: u32,
    pub ngram_size: u32,
    pub heads_per_ngram: u32,
    pub split_ngram_parts: u32,
    pub conv_kernel_size: u32,
    pub conv_dilation: u32,
    pub embed_dim: u32,
}

fn default_rope_neox() -> bool {
    true
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub arch: ArchitectureKind,
    pub model_type: String,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_layers: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    #[serde(default = "default_rope_neox")]
    pub rope_neox: bool,
    pub max_seq_len: u32,
    pub layer_kinds: Vec<LayerKind>,
    pub moe: Option<MoeConfig>,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub gdn_defaults: Option<GdnDefaults>,
    #[serde(default)]
    pub qwen4_hc: Option<Qwen4HyperConnConfig>,
    #[serde(default)]
    pub qsa: Option<QsaConfig>,
    #[serde(default)]
    pub ple: Option<PleConfig>,
}

impl ModelConfig {
    pub fn is_qwen4_moe(&self) -> bool {
        self.model_type == "qwen4_moe"
            || self.model_type == "qwen4_moe_text"
            || self.qwen4_hc.is_some()
    }

    pub fn kv_layer_count(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|k| !matches!(k, LayerKind::GatedDeltaNet { .. }))
            .count()
    }

    pub fn gdn_layer_count(&self) -> usize {
        self.layer_kinds
            .iter()
            .filter(|k| matches!(k, LayerKind::GatedDeltaNet { .. }))
            .count()
    }

    pub fn from_hf_config_json(raw: &str) -> Result<Self, IrError> {
        let root: Value =
            serde_json::from_str(raw).map_err(|e| IrError::InvalidConfig(e.to_string()))?;
        let text = root.get("text_config").unwrap_or(&root);

        let model_type = root
            .get("model_type")
            .or_else(|| text.get("model_type"))
            .and_then(Value::as_str)
            .unwrap_or("llama")
            .to_string();

        let hidden_size = req_u32(text, "hidden_size")?;
        let num_layers = req_u32(text, "num_hidden_layers")?;
        let num_heads = req_u32(text, "num_attention_heads")?;
        let num_kv_heads = text
            .get("num_key_value_heads")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(num_heads);
        let head_dim = text
            .get("head_dim")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or_else(|| hidden_size / num_heads.max(1));
        let vocab_size = req_u32(text, "vocab_size")?;
        let intermediate_size = text
            .get("intermediate_size")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(hidden_size * 4);
        let rms_norm_eps = text
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-6) as f32;
        let rope_params = text.get("rope_parameters").or_else(|| text.get("rope_scaling"));
        let rope_theta = text
            .get("rope_theta")
            .or_else(|| rope_params.and_then(|rp| rp.get("rope_theta")))
            .and_then(Value::as_f64)
            .unwrap_or(10_000.0) as f32;
        let max_seq_len = text
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .unwrap_or(32_768);
        let tie_word_embeddings = text
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let bos_token_id = text
            .get("bos_token_id")
            .and_then(Value::as_u64)
            .map(|v| v as u32);

        let mut eos_token_ids = Vec::new();
        if let Some(eos) = text.get("eos_token_id").or_else(|| root.get("eos_token_id")) {
            match eos {
                Value::Number(n) => {
                    if let Some(id) = n.as_u64() {
                        eos_token_ids.push(id as u32);
                    }
                }
                Value::Array(arr) => {
                    for item in arr {
                        if let Some(id) = item.as_u64() {
                            eos_token_ids.push(id as u32);
                        }
                    }
                }
                _ => {}
            }
        }

        let num_experts = text
            .get("num_experts")
            .or_else(|| text.get("num_local_experts"))
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        let moe = num_experts.map(|ne| MoeConfig {
            num_experts: ne,
            num_experts_per_tok: text
                .get("num_experts_per_tok")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .unwrap_or(2),
            moe_intermediate_size: text
                .get("moe_intermediate_size")
                .and_then(Value::as_u64)
                .map(|v| v as u32)
                .unwrap_or(intermediate_size),
            shared_expert_intermediate_size: text
                .get("shared_expert_intermediate_size")
                .and_then(Value::as_u64)
                .map(|v| v as u32),
            norm_topk_prob: text
                .get("norm_topk_prob")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        });

        let gdn_defaults = if text.get("linear_num_value_heads").is_some()
            || text.get("layer_types").is_some()
        {
            Some(GdnDefaults {
                qk_heads: text
                    .get("linear_num_key_heads")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(num_kv_heads),
                value_heads: text
                    .get("linear_num_value_heads")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(num_heads),
                state_dim: text
                    .get("linear_key_head_dim")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(128),
                conv_width: text
                    .get("linear_conv_kernel_dim")
                    .and_then(Value::as_u64)
                    .map(|v| v.saturating_sub(1) as u32)
                    .unwrap_or(3),
            })
        } else {
            None
        };

        let qwen4_hc = text
            .get("hc_count")
            .and_then(Value::as_u64)
            .map(|hc| Qwen4HyperConnConfig {
                hc_count: hc as u32,
                hc_lowrank: text
                    .get("hc_lowrank")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(256),
            });

        let qsa = text
            .get("indexer_n_heads")
            .and_then(Value::as_u64)
            .map(|inh| QsaConfig {
                partial_rotary_factor: text
                    .get("partial_rotary_factor")
                    .or_else(|| rope_params.and_then(|rp| rp.get("partial_rotary_factor")))
                    .and_then(Value::as_f64)
                    .unwrap_or(1.0) as f32,
                output_gate_sigmoid: text
                    .get("output_gate_type")
                    .and_then(Value::as_str)
                    .is_some_and(|s| s == "sigmoid"),
                indexer_n_heads: inh as u32,
                indexer_kv_heads: text
                    .get("indexer_kv_heads")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(1),
                indexer_head_dim: text
                    .get("indexer_head_dim")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(128),
                indexer_compress_ratio: text
                    .get("indexer_compress_ratio")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(4),
                indexer_budget: text
                    .get("indexer_budget")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(2048),
            });

        let ple = text
            .get("ngram_vocab_size_base")
            .and_then(Value::as_u64)
            .map(|_| PleConfig {
                layer_id: 1,
                ngram_size: text
                    .get("ngram_size")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(3),
                heads_per_ngram: text
                    .get("heads_per_ngram")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(8),
                split_ngram_parts: text
                    .get("split_ngram_parts")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(128),
                conv_kernel_size: text
                    .get("ple_conv_kernel_size")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(4),
                conv_dilation: 3,
                embed_dim: text
                    .get("ple_embed_dim")
                    .and_then(Value::as_u64)
                    .map(|v| v as u32)
                    .unwrap_or(hidden_size),
            });

        let sliding_window = text
            .get("sliding_window")
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        let layer_kinds = build_layer_kinds(text, num_layers, sliding_window, gdn_defaults)?;

        let arch = if layer_kinds
            .iter()
            .any(|k| matches!(k, LayerKind::GatedDeltaNet { .. }))
        {
            ArchitectureKind::HybridAttentionGdn
        } else if moe.is_some() {
            ArchitectureKind::MixtureOfExperts
        } else {
            ArchitectureKind::DenseTransformer
        };

        Ok(Self {
            arch,
            model_type,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            rope_neox: true,
            max_seq_len,
            layer_kinds,
            moe,
            tie_word_embeddings,
            bos_token_id,
            eos_token_ids,
            gdn_defaults,
            qwen4_hc,
            qsa,
            ple,
        })
    }

    pub fn from_gguf_kv(kv: &HashMap<String, GgufMetaValue>) -> Result<Self, IrError> {
        let arch_str = kv
            .get("general.architecture")
            .and_then(GgufMetaValue::as_str)
            .unwrap_or("llama")
            .to_string();

        let key = |suffix: &str| format!("{arch_str}.{suffix}");
        let hidden_size = kv_u32(kv, &key("embedding_length"))?;
        let num_layers = kv_u32(kv, &key("block_count"))?;
        let num_heads = kv_u32(kv, &key("attention.head_count"))?;
        let num_kv_heads = kv
            .get(&key("attention.head_count_kv"))
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(num_heads);
        let head_dim = kv
            .get(&key("attention.key_length"))
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or_else(|| hidden_size / num_heads.max(1));
        let intermediate_size = kv
            .get(&key("feed_forward_length"))
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(hidden_size * 4);
        let vocab_size = kv
            .get(&key("vocab_size"))
            .and_then(GgufMetaValue::as_u32)
            .or_else(|| kv.get("tokenizer.ggml.tokens").and_then(GgufMetaValue::array_len))
            .ok_or_else(|| IrError::InvalidConfig("missing vocab_size in GGUF".into()))?;
        let rms_norm_eps = kv
            .get(&key("attention.layer_norm_rms_epsilon"))
            .and_then(GgufMetaValue::as_f32)
            .unwrap_or(1e-6);
        let rope_theta = kv
            .get(&key("rope.freq_base"))
            .and_then(GgufMetaValue::as_f32)
            .unwrap_or(10_000.0);
        let max_seq_len = kv
            .get(&key("context_length"))
            .and_then(GgufMetaValue::as_u32)
            .unwrap_or(32_768);
        let bos_token_id = kv
            .get("tokenizer.ggml.bos_token_id")
            .and_then(GgufMetaValue::as_u32);
        let mut eos_token_ids = Vec::new();
        if let Some(eos) = kv
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufMetaValue::as_u32)
        {
            eos_token_ids.push(eos);
        }

        let moe = kv
            .get(&key("expert_count"))
            .and_then(GgufMetaValue::as_u32)
            .map(|num_experts| MoeConfig {
                num_experts,
                num_experts_per_tok: kv
                    .get(&key("expert_used_count"))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(2),
                moe_intermediate_size: kv
                    .get(&key("expert_feed_forward_length"))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(intermediate_size),
                shared_expert_intermediate_size: kv
                    .get(&key("expert_shared_feed_forward_length"))
                    .and_then(GgufMetaValue::as_u32),
                norm_topk_prob: arch_str != "olmoe",
            });

        let gdn_interval = kv
            .get(&key("full_attention_interval"))
            .and_then(GgufMetaValue::as_u32);
        let ssm_inner = kv
            .get(&key("ssm.state_size"))
            .and_then(GgufMetaValue::as_u32);
        let gdn_defaults = if gdn_interval.is_some() || ssm_inner.is_some() {
            Some(GdnDefaults {
                qk_heads: kv
                    .get(&key("ssm.group_count"))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(num_kv_heads),
                value_heads: kv
                    .get(&key("ssm.time_step_rank"))
                    .and_then(GgufMetaValue::as_u32)
                    .unwrap_or(num_heads),
                state_dim: ssm_inner.unwrap_or(128),
                conv_width: kv
                    .get(&key("ssm.conv_kernel"))
                    .and_then(GgufMetaValue::as_u32)
                    .map(|k| k.saturating_sub(1))
                    .unwrap_or(3),
            })
        } else {
            None
        };

        let sliding_window = kv
            .get(&key("attention.sliding_window"))
            .and_then(GgufMetaValue::as_u32);
        let mut layer_kinds = Vec::with_capacity(num_layers as usize);
        for l in 0..num_layers {
            if let (Some(interval), Some(gdn)) = (gdn_interval, gdn_defaults)
                && interval > 1
                && (l + 1) % interval != 0
            {
                layer_kinds.push(LayerKind::GatedDeltaNet {
                    qk_heads: gdn.qk_heads,
                    value_heads: gdn.value_heads,
                    state_dim: gdn.state_dim,
                    conv_width: gdn.conv_width,
                });
            } else if let Some(w) = sliding_window
                && w > 0
                && l % 2 == 1
            {
                layer_kinds.push(LayerKind::SlidingWindowAttention { window: w });
            } else {
                layer_kinds.push(LayerKind::FullAttention);
            }
        }

        let arch = if layer_kinds
            .iter()
            .any(|k| matches!(k, LayerKind::GatedDeltaNet { .. }))
        {
            ArchitectureKind::HybridAttentionGdn
        } else if moe.is_some() {
            ArchitectureKind::MixtureOfExperts
        } else {
            ArchitectureKind::DenseTransformer
        };

        let tie_word_embeddings = kv
            .get(&key("tie_word_embeddings"))
            .and_then(GgufMetaValue::as_bool)
            .unwrap_or(false);
        let rope_neox = kv
            .get(&key("rope.neox"))
            .and_then(GgufMetaValue::as_bool)
            .unwrap_or_else(|| {
                !matches!(
                    arch_str.as_str(),
                    "llama" | "mistral" | "baichuan" | "internlm2"
                )
            });

        Ok(Self {
            arch,
            model_type: arch_str,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            rope_neox,
            max_seq_len,
            layer_kinds,
            moe,
            tie_word_embeddings,
            bos_token_id,
            eos_token_ids,
            gdn_defaults,
            qwen4_hc: None,
            qsa: None,
            ple: None,
        })
    }

    pub fn tiny_dense() -> Self {
        Self {
            arch: ArchitectureKind::DenseTransformer,
            model_type: "llama".into(),
            vocab_size: 256,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            rope_neox: true,
            max_seq_len: 512,
            layer_kinds: vec![LayerKind::FullAttention, LayerKind::FullAttention],
            moe: None,
            tie_word_embeddings: false,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            gdn_defaults: None,
            qwen4_hc: None,
            qsa: None,
            ple: None,
        }
    }

    pub fn tiny_moe() -> Self {
        Self {
            arch: ArchitectureKind::MixtureOfExperts,
            model_type: "qwen3_moe".into(),
            vocab_size: 256,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            rope_neox: true,
            max_seq_len: 512,
            layer_kinds: vec![LayerKind::FullAttention, LayerKind::FullAttention],
            moe: Some(MoeConfig {
                num_experts: 4,
                num_experts_per_tok: 2,
                moe_intermediate_size: 64,
                shared_expert_intermediate_size: Some(64),
                norm_topk_prob: true,
            }),
            tie_word_embeddings: false,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            gdn_defaults: None,
            qwen4_hc: None,
            qsa: None,
            ple: None,
        }
    }

    pub fn tiny_hybrid_gdn() -> Self {
        let gdn = GdnDefaults {
            qk_heads: 2,
            value_heads: 4,
            state_dim: 16,
            conv_width: 3,
        };
        Self {
            arch: ArchitectureKind::HybridAttentionGdn,
            model_type: "qwen3_next".into(),
            vocab_size: 256,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            rope_neox: true,
            max_seq_len: 512,
            layer_kinds: vec![
                LayerKind::GatedDeltaNet {
                    qk_heads: gdn.qk_heads,
                    value_heads: gdn.value_heads,
                    state_dim: gdn.state_dim,
                    conv_width: gdn.conv_width,
                },
                LayerKind::FullAttention,
            ],
            moe: None,
            tie_word_embeddings: false,
            bos_token_id: Some(1),
            eos_token_ids: vec![2],
            gdn_defaults: Some(gdn),
            qwen4_hc: None,
            qsa: None,
            ple: None,
        }
    }

    pub fn qwen4_35b_a3b() -> Self {
        let gdn = GdnDefaults {
            qk_heads: 16,
            value_heads: 32,
            state_dim: 128,
            conv_width: 3,
        };
        let mut layer_kinds = Vec::with_capacity(40);
        for l in 0..40 {
            if (l + 1) % 4 == 0 {
                layer_kinds.push(LayerKind::FullAttention);
            } else {
                layer_kinds.push(LayerKind::GatedDeltaNet {
                    qk_heads: gdn.qk_heads,
                    value_heads: gdn.value_heads,
                    state_dim: gdn.state_dim,
                    conv_width: gdn.conv_width,
                });
            }
        }
        Self {
            arch: ArchitectureKind::HybridAttentionGdn,
            model_type: "qwen4_moe".into(),
            vocab_size: 248_320,
            hidden_size: 2048,
            intermediate_size: 8192,
            num_layers: 40,
            num_heads: 16,
            num_kv_heads: 2,
            head_dim: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            rope_neox: true,
            max_seq_len: 1_048_576,
            layer_kinds,
            moe: Some(MoeConfig {
                num_experts: 256,
                num_experts_per_tok: 8,
                moe_intermediate_size: 512,
                shared_expert_intermediate_size: Some(512),
                norm_topk_prob: true,
            }),
            tie_word_embeddings: false,
            bos_token_id: Some(248_044),
            eos_token_ids: vec![248_044, 248_046],
            gdn_defaults: Some(gdn),
            qwen4_hc: Some(Qwen4HyperConnConfig {
                hc_count: 4,
                hc_lowrank: 256,
            }),
            qsa: Some(QsaConfig {
                partial_rotary_factor: 0.25,
                output_gate_sigmoid: true,
                indexer_n_heads: 4,
                indexer_kv_heads: 1,
                indexer_head_dim: 128,
                indexer_compress_ratio: 4,
                indexer_budget: 2048,
            }),
            ple: Some(PleConfig {
                layer_id: 1,
                ngram_size: 3,
                heads_per_ngram: 8,
                split_ngram_parts: 128,
                conv_kernel_size: 4,
                conv_dilation: 3,
                embed_dim: 2048,
            }),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum GgufMetaValue {
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    String(String),
    ArrayLen(u32),
}

impl GgufMetaValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            Self::U32(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u32),
            Self::U64(v) => u32::try_from(v).ok(),
            Self::I64(v) if v >= 0 => u32::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn array_len(&self) -> Option<u32> {
        match *self {
            Self::ArrayLen(n) => Some(n),
            _ => None,
        }
    }
}

fn req_u32(val: &Value, key: &str) -> Result<u32, IrError> {
    val.get(key)
        .and_then(Value::as_u64)
        .map(|v| v as u32)
        .ok_or_else(|| IrError::InvalidConfig(format!("missing integer field {key}")))
}

fn kv_u32(kv: &HashMap<String, GgufMetaValue>, key: &str) -> Result<u32, IrError> {
    kv.get(key)
        .and_then(GgufMetaValue::as_u32)
        .ok_or_else(|| IrError::InvalidConfig(format!("missing GGUF key {key}")))
}

fn build_layer_kinds(
    text: &Value,
    num_layers: u32,
    sliding_window: Option<u32>,
    gdn_defaults: Option<GdnDefaults>,
) -> Result<Vec<LayerKind>, IrError> {
    if let Some(arr) = text.get("layer_types").and_then(Value::as_array) {
        if arr.len() != num_layers as usize {
            return Err(IrError::InvalidConfig(format!(
                "layer_types len {} != num_hidden_layers {}",
                arr.len(),
                num_layers
            )));
        }
        let gdn = gdn_defaults.unwrap_or(GdnDefaults {
            qk_heads: 16,
            value_heads: 48,
            state_dim: 128,
            conv_width: 3,
        });
        let mut out = Vec::with_capacity(arr.len());
        for entry in arr {
            let kind = match entry.as_str().unwrap_or("full_attention") {
                "linear_attention" | "gated_delta_net" | "mamba" => LayerKind::GatedDeltaNet {
                    qk_heads: gdn.qk_heads,
                    value_heads: gdn.value_heads,
                    state_dim: gdn.state_dim,
                    conv_width: gdn.conv_width,
                },
                "sliding_attention" => LayerKind::SlidingWindowAttention {
                    window: sliding_window.unwrap_or(128),
                },
                _ => LayerKind::FullAttention,
            };
            out.push(kind);
        }
        return Ok(out);
    }

    let full_interval = text
        .get("full_attention_interval")
        .and_then(Value::as_u64)
        .map(|v| v as u32);
    let mut out = Vec::with_capacity(num_layers as usize);
    for l in 0..num_layers {
        if let (Some(interval), Some(gdn)) = (full_interval, gdn_defaults)
            && interval > 1
            && (l + 1) % interval != 0
        {
            out.push(LayerKind::GatedDeltaNet {
                qk_heads: gdn.qk_heads,
                value_heads: gdn.value_heads,
                state_dim: gdn.state_dim,
                conv_width: gdn.conv_width,
            });
        } else if let Some(w) = sliding_window
            && w > 0
            && l % 2 == 1
        {
            out.push(LayerKind::SlidingWindowAttention { window: w });
        } else {
            out.push(LayerKind::FullAttention);
        }
    }
    Ok(out)
}
