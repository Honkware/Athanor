use athanor_ir::arena::{ARENA_ALIGN, LayoutBuilder};
use athanor_ir::model::{
    ActivationKind, ArchitectureKind, DType, GgufMetaValue, LayerKind, ModelConfig, RopeScaling,
};
use athanor_ir::plan::{BatchLadder, ContextBucket, build_decode_plan};
use athanor_ir::quant::{PrecisionClass, WeightFormat, classify_tensor_name};
use athanor_ir::vram::{
    CardClass, HardwareProbe, LayerTopology, LinuxSysfsProbe, MoeResidencyMode,
    SyntheticHardwareProbe, TopologyPlan, plan_vram,
};
use std::collections::HashMap;

#[test]
fn oracle_arena_alignment_determinism() {
    let mut b = LayoutBuilder::new();
    let r0 = b.alloc(DType::U8, [7, 1, 1, 1], 16);
    let r1 = b.alloc(DType::F32, [33, 1, 1, 1], ARENA_ALIGN);
    let ckpt = b.checkpoint();
    let r2 = b.alloc(DType::Bf16, [512, 1, 1, 1], ARENA_ALIGN);
    b.rewind(ckpt);
    let r3 = b.alloc(DType::Bf16, [512, 1, 1, 1], ARENA_ALIGN);
    let layout = b.finish();

    for r in &layout.regions {
        assert_eq!(r.offset % ARENA_ALIGN, 0);
    }
    assert_eq!(layout.region(r0).offset, 0);
    assert_eq!(layout.region(r1).offset, 256);
    assert_eq!(layout.region(r2).offset, layout.region(r3).offset);
}

#[test]
fn oracle_batch_ladder_quarter_octave() {
    assert_eq!(
        BatchLadder::build(32),
        vec![1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32]
    );
    assert_eq!(BatchLadder::build(5), vec![1, 2, 3, 4, 5]);
    assert_eq!(ContextBucket::for_seq_len(2048), ContextBucket::K2);
    assert_eq!(ContextBucket::for_seq_len(2049), ContextBucket::K8);
    assert_eq!(ContextBucket::M1.max_tokens(), 1_048_576);
}

#[test]
fn oracle_precision_classification_and_row_gather() {
    assert_eq!(
        classify_tensor_name("model.layers.3.linear_attn.a_log", Some(3), 64),
        PrecisionClass::NeverQuantizeF32
    );
    assert_eq!(
        classify_tensor_name("model.layers.3.linear_attn.conv1d.weight", Some(3), 64),
        PrecisionClass::NeverQuantizeBf16
    );
    assert_eq!(
        classify_tensor_name("model.layers.5.mlp.gate.weight", Some(5), 64),
        PrecisionClass::NeverQuantizeBf16
    );
    assert_eq!(
        classify_tensor_name("lm_head.weight", None, 64),
        PrecisionClass::HighPrecisionWeight
    );
    assert_eq!(
        classify_tensor_name("model.layers.0.self_attn.q_proj.weight", Some(0), 64),
        PrecisionClass::HighPrecisionWeight
    );
    assert_eq!(
        classify_tensor_name("model.layers.12.mlp.experts.4.down_proj.weight", Some(12), 64),
        PrecisionClass::LowBitWeight
    );

    assert!(!WeightFormat::Q4KR4.allows_row_gather());
    assert!(!WeightFormat::Iq4KsR4.allows_row_gather());
    assert!(WeightFormat::Q4K.allows_row_gather());
}

#[test]
fn oracle_hf_config_and_vram_planning_profiles() {
    let hybrid_json = r#"{
        "model_type": "qwen3_next",
        "hidden_size": 5120,
        "intermediate_size": 14336,
        "num_hidden_layers": 64,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 248320,
        "max_position_embeddings": 262144,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_conv_kernel_dim": 4
    }"#;
    let cfg = ModelConfig::from_hf_config_json(hybrid_json).unwrap();
    assert_eq!(cfg.arch, ArchitectureKind::HybridAttentionGdn);
    assert_eq!(cfg.gdn_layer_count(), 48);
    assert_eq!(cfg.kv_layer_count(), 16);

    let hw_5090 = SyntheticHardwareProbe::with_single_card(32, 64, (12, 0))
        .probe()
        .unwrap();
    assert_eq!(hw_5090.cards[0].card_class, CardClass::Rtx5090_32Gb);

    let plan = plan_vram(&cfg, &hw_5090, None).unwrap();
    // 48 * 128 * 128 * 48 * 4 B = 144 MiB recurrent + conv state per slot
    assert!(plan.gdn_state_bytes_per_slot >= 144 * 1024 * 1024);
    assert_eq!(plan.weight_format, WeightFormat::Q8_0);
    assert!(plan.max_kv_tokens > 0);

    let mut cfg_27b = cfg.clone();
    cfg_27b.intermediate_size = 22_016;
    let plan_27b = plan_vram(&cfg_27b, &hw_5090, None).unwrap();
    assert_eq!(plan_27b.weight_format, WeightFormat::Nvfp4Sm120Swizzled);
    assert!(plan_27b.max_kv_tokens > 0);

    let hw_cpu = LinuxSysfsProbe.probe().unwrap();
    let cpu_plan = plan_vram(&ModelConfig::tiny_moe(), &hw_cpu, Some(0)).unwrap();
    assert_eq!(cpu_plan.moe_residency, MoeResidencyMode::AllVram);

    let big_moe_json = r#"{
        "model_type": "qwen3_moe",
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 48,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "vocab_size": 151936,
        "num_experts": 128,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536,
        "shared_expert_intermediate_size": 3072
    }"#;
    let big_moe = ModelConfig::from_hf_config_json(big_moe_json).unwrap();
    let hw_16g = SyntheticHardwareProbe::with_single_card(16, 64, (8, 9))
        .probe()
        .unwrap();
    let moe_plan = plan_vram(&big_moe, &hw_16g, None).unwrap();
    assert_ne!(moe_plan.moe_residency, MoeResidencyMode::AllVram);
    assert!(moe_plan.moe_gpu_resident_fraction < 1.0);
}

#[test]
fn oracle_decode_plan_signature_and_topology_override() {
    let cfg = ModelConfig::tiny_hybrid_gdn();
    assert!(matches!(cfg.layer_kinds[0], LayerKind::GatedDeltaNet { .. }));
    let p1 = build_decode_plan(&cfg, 4, 8, 64);
    let p2 = build_decode_plan(&cfg, 4, 8, 64);
    let p3 = build_decode_plan(&cfg, 8, 8, 64);
    assert_eq!(p1.topology_signature(), p2.topology_signature());
    assert_ne!(p1.topology_signature(), p3.topology_signature());

    let mut topo = TopologyPlan::empty(4);
    topo.add_regex_override(
        r"lm_head",
        LayerTopology {
            quant: Some(WeightFormat::Q8_0),
            device_ordinal: Some(0),
        },
    )
    .unwrap();
    assert_eq!(
        topo.resolve(0, "lm_head.weight").unwrap().quant,
        Some(WeightFormat::Q8_0)
    );
}

#[test]
fn oracle_qwen4_hf_config_and_vram_fit() {
    let q4_json = r#"{
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "full_attention_interval": 4,
            "hc_count": 4,
            "hc_lowrank": 256,
            "heads_per_ngram": 8,
            "ngram_size": 3,
            "ngram_vocab_size_base": 10000000,
            "ple_conv_kernel_size": 4,
            "ple_embed_dim": 2048,
            "split_ngram_parts": 128,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "partial_rotary_factor": 0.25,
            "output_gate_type": "sigmoid",
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "rope_parameters": {
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25
            }
        }
    }"#;
    let cfg = ModelConfig::from_hf_config_json(q4_json).unwrap();
    assert!(cfg.is_qwen4_moe());
    assert_eq!(cfg.gdn_layer_count(), 30);
    assert_eq!(cfg.kv_layer_count(), 10);
    assert_eq!(cfg.rope_theta, 10_000_000.0);
    assert_eq!(cfg.qwen4_hc.unwrap().hc_count, 4);
    assert_eq!(cfg.qsa.unwrap().indexer_budget, 2048);
    assert_eq!(cfg.ple.unwrap().conv_dilation, 3);

    let hw_5090 = SyntheticHardwareProbe::with_single_card(32, 64, (12, 0))
        .probe()
        .unwrap();
    let plan = plan_vram(&cfg, &hw_5090, None).unwrap();
    assert!(plan.fits_in_vram);
    assert_eq!(plan.weight_format, WeightFormat::Nvfp4Sm120Swizzled);
    assert_eq!(plan.moe_residency, MoeResidencyMode::AllVram);
    assert!(plan.max_kv_tokens >= 16_384);
}

#[test]
fn oracle_hf_llama3_mistral_qwen2_qwen3_parsing() {
    let llama3_json = r#"{
        "model_type": "llama",
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 128256,
        "rope_theta": 500000.0,
        "rope_scaling": {
            "rope_type": "llama3",
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192
        }
    }"#;
    let l3 = ModelConfig::from_hf_config_json(llama3_json).unwrap();
    assert_eq!(l3.activation, ActivationKind::SiLu);
    assert!(!l3.has_qkv_bias);
    assert!(!l3.has_qk_norm);
    assert!(matches!(
        l3.rope_scaling,
        RopeScaling::Llama3 {
            factor,
            original_max_position_embeddings: 8192,
            ..
        } if (factor - 8.0).abs() < 1e-6
    ));
    let l3_inv = l3.compute_rope_inv_freq(0);
    assert_eq!(l3_inv.len(), 64);
    assert!(l3_inv[0] > l3_inv[63]);

    let mistral_json = r#"{
        "model_type": "mistral",
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "vocab_size": 32000,
        "sliding_window": 4096
    }"#;
    let mis = ModelConfig::from_hf_config_json(mistral_json).unwrap();
    assert!(
        mis.layer_kinds
            .iter()
            .all(|k| matches!(k, LayerKind::SlidingWindowAttention { window: 4096 }))
    );

    let qwen2_json = r#"{
        "model_type": "qwen2",
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "vocab_size": 152064
    }"#;
    let q2 = ModelConfig::from_hf_config_json(qwen2_json).unwrap();
    assert!(q2.has_qkv_bias);
    assert!(!q2.has_qk_norm);

    let qwen3_json = r#"{
        "model_type": "qwen3",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936
    }"#;
    let q3 = ModelConfig::from_hf_config_json(qwen3_json).unwrap();
    assert!(!q3.has_qkv_bias);
    assert!(q3.has_qk_norm);
}

#[test]
fn oracle_hf_and_gguf_gemma2_gemma3_gemma4_and_proportional_rope() {
    let gemma2_json = r#"{
        "model_type": "gemma2",
        "hidden_size": 2304,
        "intermediate_size": 9216,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "vocab_size": 256000,
        "sliding_window": 4096,
        "query_pre_attn_scalar": 256,
        "attn_logit_softcapping": 50.0,
        "final_logit_softcapping": 30.0
    }"#;
    let g2 = ModelConfig::from_hf_config_json(gemma2_json).unwrap();
    assert!(g2.rms_norm_add_one);
    assert!(g2.has_post_attn_norm);
    assert!(g2.has_post_ffn_norm);
    assert_eq!(g2.activation, ActivationKind::GeLuTanh);
    assert_eq!(g2.attn_logit_softcapping, Some(50.0));
    assert_eq!(g2.final_logit_softcapping, Some(30.0));
    assert!((g2.attn_scale(0) - 1.0 / 16.0).abs() < 1e-6);
    assert!(matches!(
        g2.layer_kinds[0],
        LayerKind::SlidingWindowAttention { window: 4096 }
    ));
    assert!(matches!(g2.layer_kinds[1], LayerKind::FullAttention));

    let gemma4_json = r#"{
        "model_type": "gemma4",
        "tie_word_embeddings": true,
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 2816,
            "intermediate_size": 2112,
            "num_hidden_layers": 6,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 2,
            "head_dim": 256,
            "global_head_dim": 512,
            "attention_k_eq_v": true,
            "vocab_size": 262144,
            "sliding_window": 1024,
            "num_experts": 128,
            "top_k_experts": 8,
            "moe_intermediate_size": 704,
            "final_logit_softcapping": 30.0,
            "layer_types": [
                "sliding_attention", "sliding_attention", "sliding_attention",
                "sliding_attention", "sliding_attention", "full_attention"
            ],
            "rope_parameters": {
                "sliding_attention": { "rope_theta": 10000.0 },
                "full_attention": {
                    "rope_theta": 1000000.0,
                    "rope_type": "proportional",
                    "partial_rotary_factor": 0.25
                }
            }
        }
    }"#;
    let g4 = ModelConfig::from_hf_config_json(gemma4_json).unwrap();
    assert!(!g4.rms_norm_add_one);
    assert!(g4.has_post_attn_norm);
    assert!(g4.has_post_ffn_norm);
    assert!(g4.has_qk_norm);
    assert!(g4.has_v_norm);
    assert!(g4.global_k_eq_v);
    assert_eq!(g4.attn_logit_softcapping, None);
    assert_eq!(g4.final_logit_softcapping, Some(30.0));
    assert!((g4.attn_scale(0) - 1.0).abs() < 1e-6);
    assert!((g4.attn_scale(5) - 1.0).abs() < 1e-6);
    assert_eq!(g4.moe.as_ref().unwrap().num_experts_per_tok, 8);

    let local_spec = g4.layer_attn_spec(0);
    assert_eq!(local_spec.num_kv_heads, 8);
    assert_eq!(local_spec.head_dim, 256);
    assert!(!local_spec.k_eq_v);
    assert_eq!(local_spec.rope_theta, 10_000.0);

    let global_spec = g4.layer_attn_spec(5);
    assert_eq!(global_spec.num_kv_heads, 2);
    assert_eq!(global_spec.head_dim, 512);
    assert!(global_spec.k_eq_v);
    assert!(global_spec.proportional_rope);
    assert_eq!(global_spec.rope_theta, 1_000_000.0);

    let g4_global_inv = g4.compute_rope_inv_freq(5);
    assert_eq!(g4_global_inv.len(), 256);
    // Proportional RoPE: denominator is full head_dim=512, only first 64 pairs rotate.
    assert!((g4_global_inv[0] - 1.0).abs() < 1e-6);
    let expected_pair1 = 1.0 / 1_000_000.0_f32.powf(2.0 / 512.0);
    assert!((g4_global_inv[1] - expected_pair1).abs() < 1e-6);
    assert_eq!(g4_global_inv[64], 0.0);
    assert_eq!(g4_global_inv[255], 0.0);

    let mut kv = HashMap::new();
    kv.insert("general.architecture".into(), GgufMetaValue::String("gemma4".into()));
    kv.insert("gemma4.embedding_length".into(), GgufMetaValue::U32(2816));
    kv.insert("gemma4.block_count".into(), GgufMetaValue::U32(6));
    kv.insert("gemma4.attention.head_count".into(), GgufMetaValue::U32(16));
    kv.insert("gemma4.attention.head_count_kv".into(), GgufMetaValue::U32(2));
    kv.insert("gemma4.attention.head_count_kv_swa".into(), GgufMetaValue::U32(8));
    kv.insert("gemma4.attention.key_length".into(), GgufMetaValue::U32(512));
    kv.insert("gemma4.attention.key_length_swa".into(), GgufMetaValue::U32(256));
    kv.insert("gemma4.attention.sliding_window".into(), GgufMetaValue::U32(1024));
    kv.insert("gemma4.attention.sliding_window_pattern".into(), GgufMetaValue::U32(6));
    kv.insert("gemma4.attention.k_eq_v".into(), GgufMetaValue::Bool(true));
    kv.insert("gemma4.rope.freq_base".into(), GgufMetaValue::F32(1_000_000.0));
    kv.insert("gemma4.rope.dimension_count".into(), GgufMetaValue::U32(128));
    kv.insert("gemma4.final_logit_softcapping".into(), GgufMetaValue::F32(30.0));
    kv.insert("gemma4.vocab_size".into(), GgufMetaValue::U32(262144));
    let g4_gguf = ModelConfig::from_gguf_kv(&kv).unwrap();
    assert!(!g4_gguf.rms_norm_add_one);
    assert!(g4_gguf.has_v_norm);
    assert_eq!(g4_gguf.layer_attn_spec(0).head_dim, 256);
    assert_eq!(g4_gguf.layer_attn_spec(5).head_dim, 512);
    assert_eq!(g4_gguf.layer_attn_spec(5).num_kv_heads, 2);
    assert!(g4_gguf.layer_attn_spec(5).proportional_rope);
    assert!((g4_gguf.compute_rope_inv_freq(5)[1] - expected_pair1).abs() < 1e-6);

    let hw_5090 = SyntheticHardwareProbe::with_single_card(32, 64, (12, 0))
        .probe()
        .unwrap();
    let plan = plan_vram(&g4, &hw_5090, None).unwrap();
    assert!(plan.max_kv_tokens > 0);
}

#[test]
fn oracle_yarn_and_linear_rope_scaling() {
    let mut cfg = ModelConfig::tiny_dense();
    cfg.rope_scaling = RopeScaling::Yarn {
        factor: 4.0,
        beta_fast: 32.0,
        beta_slow: 1.0,
        original_max_position_embeddings: 32_768,
        mscale: 1.0,
        mscale_all_dim: 0.0,
    };
    assert!(cfg.yarn_attention_factor(0) > 1.0);
    let inv = cfg.compute_rope_inv_freq(0);
    assert_eq!(inv.len(), 8);
    assert!(inv.iter().all(|v| v.is_finite() && *v > 0.0));
}

#[test]
fn oracle_qwen35_gguf_parsing_and_nextn_trim() {
    let mut kv = HashMap::new();
    kv.insert("general.architecture".into(), GgufMetaValue::String("qwen35".into()));
    kv.insert("qwen35.block_count".into(), GgufMetaValue::U32(65));
    kv.insert("qwen35.nextn_predict_layers".into(), GgufMetaValue::U32(1));
    kv.insert("qwen35.embedding_length".into(), GgufMetaValue::U32(5120));
    kv.insert("qwen35.feed_forward_length".into(), GgufMetaValue::U32(17408));
    kv.insert("qwen35.attention.head_count".into(), GgufMetaValue::U32(24));
    kv.insert("qwen35.attention.head_count_kv".into(), GgufMetaValue::U32(4));
    kv.insert("qwen35.attention.key_length".into(), GgufMetaValue::U32(256));
    kv.insert("qwen35.rope.dimension_count".into(), GgufMetaValue::U32(64));
    kv.insert("qwen35.rope.freq_base".into(), GgufMetaValue::F32(10_000_000.0));
    kv.insert("qwen35.ssm.conv_kernel".into(), GgufMetaValue::U32(4));
    kv.insert("qwen35.ssm.state_size".into(), GgufMetaValue::U32(128));
    kv.insert("qwen35.ssm.group_count".into(), GgufMetaValue::U32(16));
    kv.insert("qwen35.ssm.time_step_rank".into(), GgufMetaValue::U32(48));
    kv.insert("qwen35.full_attention_interval".into(), GgufMetaValue::U32(4));
    kv.insert("qwen35.vocab_size".into(), GgufMetaValue::U32(248320));

    let cfg27 = ModelConfig::from_gguf_kv(&kv).unwrap();
    assert_eq!(cfg27.num_layers, 64);
    assert_eq!(cfg27.gdn_layer_count(), 48);
    assert_eq!(cfg27.kv_layer_count(), 16);
    assert!(cfg27.has_qk_norm);
    assert!(cfg27.gdn_tiled_heads);
    assert!(!cfg27.rms_norm_add_one);
    assert!((cfg27.layer_attn_spec(3).partial_rotary_factor - 0.25).abs() < 1e-6);

    // Omitting full_attention_interval and nextn_predict_layers (e.g., qwen3.6-12b) defaults to interval 4.
    kv.remove("qwen35.full_attention_interval");
    kv.remove("qwen35.nextn_predict_layers");
    kv.insert("qwen35.block_count".into(), GgufMetaValue::U32(24));
    let cfg12 = ModelConfig::from_gguf_kv(&kv).unwrap();
    assert_eq!(cfg12.num_layers, 24);
    assert_eq!(cfg12.gdn_layer_count(), 18);
    assert_eq!(cfg12.kv_layer_count(), 6);
}
