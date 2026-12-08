use athanor_quant::msl::{
    MslAttnParams, MslEmbedParams, MslLinearParams, MslLmHeadParams, MslMoeFfnParams,
    MslMoeReduceParams, MslMoeRouteParams, MslNormParams, MslQkNormRopeParams,
    MslQwen4EmbedParams, MslQwen4GdnConvParams, MslQwen4GdnOutNormParams, MslQwen4GdnRecParams,
    MslQwen4GrDownParams, MslQwen4GrInjectParams, MslQwen4GrNormParams, MslQwen4GrUpParams,
    MslQwen4PleConvParams, MslQwen4PleDequantParams, MslQwen4PleGateParams, MslQwen4QsaAttnParams,
    MslQwen4QsaIdxParams, MslQwen4QsaMergeParams, MslQwen4QsaPrepParams, MslQwen4QsaTopkParams,
    MslSoftcapParams, build_all_qwen4_msl_modules, build_all_unified_msl_modules,
    build_msl_qwen4_module,
};
use athanor_quant::{MetalContext, metal_device_count, probe_metal_device};
use std::mem::{align_of, size_of};

fn check_balanced_delimiters(src: &str, name: &str) {
    let mut brace_depth = 0isize;
    let mut paren_depth = 0isize;
    for ch in src.chars() {
        match ch {
            '{' => brace_depth += 1,
            '}' => {
                brace_depth -= 1;
                assert!(brace_depth >= 0, "{name}: unmatched closing brace");
            }
            '(' => paren_depth += 1,
            ')' => {
                paren_depth -= 1;
                assert!(paren_depth >= 0, "{name}: unmatched closing paren");
            }
            _ => {}
        }
    }
    assert_eq!(brace_depth, 0, "{name}: unclosed braces ({brace_depth})");
    assert_eq!(paren_depth, 0, "{name}: unclosed parens ({paren_depth})");
}

#[test]
fn msl_unified_modules_emit_cleanly_and_expose_all_kernels() {
    let modules = build_all_unified_msl_modules();
    assert_eq!(modules.len(), 3);

    let expected = [
        (
            "msl_linear",
            vec![
                "gemv_bf16",
                "linear_bf16",
                "gemv_fp8",
                "linear_fp8",
                "gemv_nvfp4",
                "gemv_nvfp4_had",
                "linear_nvfp4",
            ],
        ),
        (
            "msl_transformer",
            vec![
                "embed_gather_scaled_bf16",
                "rmsnorm_bf16",
                "residual_add_rmsnorm_bf16",
                "post_norm_residual_pre_norm_bf16",
                "qk_norm_rope_paged_kv_append",
                "paged_gqa_flash_decode",
                "paged_gqa_prefill_causal",
                "logit_softcap_f32",
                "mul_sigmoid_inplace_bf16",
                "hadamard16_bf16",
            ],
        ),
        (
            "msl_moe_lmhead",
            vec![
                "moe_route_and_shared_gate",
                "moe_up_act_bf16",
                "moe_up_act_fp8",
                "moe_up_act_nvfp4",
                "moe_down_combine_bf16",
                "moe_down_combine_fp8",
                "moe_down_combine_nvfp4",
                "moe_reduce_bf16",
                "lm_head_logits_bf16",
                "lm_head_logits_fp8",
                "lm_head_logits_nvfp4",
                "lm_head_topk_stage1_bf16",
                "lm_head_topk_stage1_fp8",
                "lm_head_topk_stage1_nvfp4",
                "lm_head_topk_reduce",
            ],
        ),
    ];

    for ((mod_name, src), (exp_name, kernels)) in modules.iter().zip(expected.iter()) {
        assert_eq!(mod_name, exp_name);
        assert!(src.contains("#include <metal_stdlib>"));
        assert!(src.contains("using namespace metal;"));
        assert!(!src.contains("bfloat"), "{mod_name} must use ushort for BF16 portability");
        assert!(!src.contains("INFINITY"), "{mod_name} must use finite NEG_INF_SENTINEL");
        assert!(!src.contains("isnan("), "{mod_name} must not rely on isnan under fast-math");
        assert!(!src.contains("div_ceil"), "{mod_name} leaked Rust method syntax");
        check_balanced_delimiters(src, mod_name);

        for kernel in kernels {
            let decl = format!("kernel void {kernel}(");
            assert!(
                src.contains(&decl),
                "{mod_name} missing kernel declaration `{decl}`"
            );
        }
    }
}

#[test]
fn msl_param_structs_match_four_byte_aligned_abi() {
    assert_eq!(align_of::<MslLinearParams>(), 4);
    assert_eq!(size_of::<MslLinearParams>(), 24);
    assert_eq!(align_of::<MslEmbedParams>(), 4);
    assert_eq!(size_of::<MslEmbedParams>(), 20);
    assert_eq!(align_of::<MslNormParams>(), 4);
    assert_eq!(size_of::<MslNormParams>(), 32);
    assert_eq!(align_of::<MslQkNormRopeParams>(), 4);
    assert_eq!(size_of::<MslQkNormRopeParams>(), 56);
    assert_eq!(align_of::<MslAttnParams>(), 4);
    assert_eq!(size_of::<MslAttnParams>(), 32);
    assert_eq!(align_of::<MslSoftcapParams>(), 4);
    assert_eq!(size_of::<MslSoftcapParams>(), 8);
    assert_eq!(align_of::<MslMoeRouteParams>(), 4);
    assert_eq!(size_of::<MslMoeRouteParams>(), 24);
    assert_eq!(align_of::<MslMoeFfnParams>(), 4);
    assert_eq!(size_of::<MslMoeFfnParams>(), 24);
    assert_eq!(align_of::<MslMoeReduceParams>(), 4);
    assert_eq!(size_of::<MslMoeReduceParams>(), 24);
    assert_eq!(align_of::<MslLmHeadParams>(), 4);
    assert_eq!(size_of::<MslLmHeadParams>(), 32);

    assert_eq!(align_of::<MslQwen4EmbedParams>(), 4);
    assert_eq!(size_of::<MslQwen4EmbedParams>(), 16);
    assert_eq!(align_of::<MslQwen4GrNormParams>(), 4);
    assert_eq!(size_of::<MslQwen4GrNormParams>(), 24);
    assert_eq!(align_of::<MslQwen4GrDownParams>(), 4);
    assert_eq!(size_of::<MslQwen4GrDownParams>(), 24);
    assert_eq!(align_of::<MslQwen4GrUpParams>(), 4);
    assert_eq!(size_of::<MslQwen4GrUpParams>(), 16);
    assert_eq!(align_of::<MslQwen4GrInjectParams>(), 4);
    assert_eq!(size_of::<MslQwen4GrInjectParams>(), 16);
    assert_eq!(align_of::<MslQwen4PleDequantParams>(), 4);
    assert_eq!(size_of::<MslQwen4PleDequantParams>(), 8);
    assert_eq!(align_of::<MslQwen4PleGateParams>(), 4);
    assert_eq!(size_of::<MslQwen4PleGateParams>(), 16);
    assert_eq!(align_of::<MslQwen4PleConvParams>(), 4);
    assert_eq!(size_of::<MslQwen4PleConvParams>(), 16);
    assert_eq!(align_of::<MslQwen4GdnConvParams>(), 4);
    assert_eq!(size_of::<MslQwen4GdnConvParams>(), 16);
    assert_eq!(align_of::<MslQwen4GdnRecParams>(), 4);
    assert_eq!(size_of::<MslQwen4GdnRecParams>(), 24);
    assert_eq!(align_of::<MslQwen4GdnOutNormParams>(), 4);
    assert_eq!(size_of::<MslQwen4GdnOutNormParams>(), 16);
    assert_eq!(align_of::<MslQwen4QsaPrepParams>(), 4);
    assert_eq!(size_of::<MslQwen4QsaPrepParams>(), 40);
    assert_eq!(align_of::<MslQwen4QsaIdxParams>(), 4);
    assert_eq!(size_of::<MslQwen4QsaIdxParams>(), 32);
    assert_eq!(align_of::<MslQwen4QsaTopkParams>(), 4);
    assert_eq!(size_of::<MslQwen4QsaTopkParams>(), 16);
    assert_eq!(align_of::<MslQwen4QsaAttnParams>(), 4);
    assert_eq!(size_of::<MslQwen4QsaAttnParams>(), 40);
    assert_eq!(align_of::<MslQwen4QsaMergeParams>(), 4);
    assert_eq!(size_of::<MslQwen4QsaMergeParams>(), 16);
}

#[test]
fn qwen4_msl_module_matches_static_oracle_and_exports_all_kernels() {
    let qwen4_src = build_msl_qwen4_module();
    let expected_kernels = [
        "qwen4_embed_gather_4stream",
        "qwen4_gr_norm_grouped",
        "qwen4_gr_down_silu_inject_bf16",
        "qwen4_gr_down_silu_inject_fp8",
        "qwen4_gr_up_mix_reduce_bf16",
        "qwen4_gr_up_mix_reduce_fp8",
        "qwen4_gr_residual_inject",
        "qwen4_moe_shared_gr_finalize",
        "qwen4_ple_dequant_fp8",
        "qwen4_ple_gate_gv_conv_norm",
        "qwen4_ple_dilated_conv_inject",
        "qwen4_gdn_conv4_silu",
        "qwen4_gdn_recurrent_fp32",
        "qwen4_gdn_out_norm_sigmoid",
        "qwen4_qsa_qk_norm_rope_kv_append",
        "qwen4_qsa_indexer_update_and_score",
        "qwen4_qsa_indexer_top512",
        "qwen4_qsa_attention_splitk",
        "qwen4_qsa_attention_merge_sigmoid",
    ];
    for name in expected_kernels {
        assert!(
            qwen4_src.contains(&format!("kernel void {name}(")),
            "missing expected Qwen4 MSL kernel `{name}`"
        );
    }

    let modules = build_all_qwen4_msl_modules();
    assert_eq!(modules.len(), 4);
    let mut total_kernels = 0usize;
    for (mod_name, src) in modules {
        assert!(src.contains("#include <metal_stdlib>"), "{mod_name} missing header");
        for forbidden in ["bfloat", "INFINITY", "isnan(", "div_ceil"] {
            assert!(!src.contains(forbidden), "{mod_name} contains forbidden token `{forbidden}`");
        }
        assert_eq!(src.matches('{').count(), src.matches('}').count(), "{mod_name} unbalanced braces");
        assert_eq!(src.matches('(').count(), src.matches(')').count(), "{mod_name} unbalanced parens");
        total_kernels += src.matches("kernel void ").count();
    }
    assert_eq!(total_kernels, 51);
}

#[test]
fn metal_probe_and_open_handle_missing_framework_safely() {
    let count = metal_device_count();
    if cfg!(not(target_os = "macos")) {
        assert_eq!(count, 0);
        assert!(probe_metal_device(0).is_none());
        assert!(MetalContext::open(0).is_err());
    } else if count > 0 {
        let info = probe_metal_device(0).expect("macOS with Metal devices must probe ordinal 0");
        assert!(!info.name.is_empty());
    }
}
