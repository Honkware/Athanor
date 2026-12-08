use athanor_quant::msl::{
    MslAttnParams, MslEmbedParams, MslLinearParams, MslLmHeadParams, MslMoeFfnParams,
    MslMoeReduceParams, MslMoeRouteParams, MslNormParams, MslQkNormRopeParams, MslSoftcapParams,
    build_all_unified_msl_modules,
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
