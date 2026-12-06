use athanor_ir::arena::{ARENA_ALIGN, LayoutBuilder};
use athanor_ir::model::{ArchitectureKind, DType, LayerKind, ModelConfig};
use athanor_ir::plan::{BatchLadder, ContextBucket, build_decode_plan};
use athanor_ir::quant::{PrecisionClass, WeightFormat, classify_tensor_name};
use athanor_ir::vram::{
    CardClass, HardwareProbe, LayerTopology, LinuxSysfsProbe, MoeResidencyMode,
    SyntheticHardwareProbe, TopologyPlan, plan_vram,
};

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
