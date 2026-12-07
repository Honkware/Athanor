use athanor_quant::ptx::{PtxTarget, build_all_qwen4_modules};

const EXPECTED_KERNELS: &[(&str, &[&str])] = &[
    (
        "linear",
        &[
            "reduce_absmax_bf16",
            "quantize_bf16_to_fp8",
            "quantize_bf16_to_nvfp4",
            "gemv_bf16_t1_bf16",
            "gemv_fp8_t1_bf16",
            "gemv_fp8_t1_f32",
            "gemv_fp8_t1_gr_scatter",
            "gemv_fp8_t1_shared_add",
            "gemv_fp8_t1_swiglu",
            "linear_fp8_bf16",
            "linear_fp8_f32",
            "linear_fp8_gr_scatter",
            "linear_fp8_shared_add",
            "linear_fp8_swiglu",
            "linear_fp8_2way_bf16",
            "gemv_nvfp4_t1_bf16",
            "gemv_nvfp4_t1_f32",
            "gemv_nvfp4_t1_gr_scatter",
            "gemv_nvfp4_t1_shared_add",
            "gemv_nvfp4_t1_swiglu",
            "linear_nvfp4_bf16",
            "linear_nvfp4_f32",
            "linear_nvfp4_gr_scatter",
            "linear_nvfp4_shared_add",
            "linear_nvfp4_swiglu",
            "linear_nvfp4_4way_t1",
            "linear_nvfp4_4way_t8",
            "linear_nvfp4_4way_32r_t8",
            "linear_fp8_splitk_f32",
            "linear_nvfp4_splitk_f32",
            "linear_splitk_reduce_bf16",
            "linear_splitk_reduce_gr_scatter",
        ],
    ),
    (
        "gr_ple",
        &[
            "embed_gather_4stream",
            "gr_norm_grouped",
            "gr_down_silu_inject",
            "gr_down_silu_inject_t1",
            "gr_down_silu_inject_batch",
            "gr_down_mma_splitk",
            "gr_down_mma_packed_splitk",
            "gr_down_splitk_reduce",
            "gr_down_silu_inject_fp8_t1",
            "gr_down_silu_inject_fp8_batch",
            "gr_up_mix_reduce",
            "gr_up_mix_reduce_t1",
            "gr_up_mix_reduce_batch",
            "gr_up_mix_reduce_packed_t1",
            "gr_up_mix_reduce_packed_batch",
            "gr_up_mix_reduce_fp8_t1",
            "gr_up_mix_reduce_fp8_batch",
            "gr_residual_inject",
            "ple_dequant_fp8",
            "ple_gate_gv_conv_norm",
            "ple_dilated_conv_inject",
            "ple_conv_commit",
            "gr_collapse_streams",
        ],
    ),
    (
        "gdn",
        &[
            "gdn_conv4_silu",
            "gdn_gating",
            "gdn_recurrent_chronostate16",
            "gdn_recurrent_fp32",
            "gdn_recurrent_chronostate16_fused",
            "gdn_recurrent_fp32_fused",
            "gdn_commit_all_layers",
            "gdn_out_norm_sigmoid",
        ],
    ),
    (
        "qsa",
        &[
            "qsa_qk_norm_rope_kv_append",
            "qsa_indexer_update_and_score",
            "qsa_indexer_top512",
            "qsa_attention_splitk",
            "qsa_attention_merge_sigmoid",
        ],
    ),
    (
        "moe",
        &[
            "moe_route_and_shared_gate",
            "moe_compact_unique",
            "moe_reduce_route_compact_t8",
            "moe_up_swiglu_nvfp4_t1",
            "moe_up_swiglu_nvfp4_dedup",
            "moe_down_combine_nvfp4_t1",
            "moe_down_combine_nvfp4_dedup",
            "moe_shared_and_gr_finalize",
        ],
    ),
    (
        "lm_head_dflash",
        &[
            "hypercone_sketch_and_norm",
            "hypercone_init_best",
            "hypercone_hot_bf16",
            "hypercone_hot_nvfp4",
            "hypercone_screen_cones",
            "hypercone_eval_surviving_bf16",
            "hypercone_eval_surviving_nvfp4",
            "lm_head_full_argmax_bf16",
            "lm_head_full_argmax_nvfp4",
            "lm_head_residual_l2_nvfp4",
            "lm_head_norm_and_hot_bf16",
            "lm_head_screen_nvfp4_exact",
            "lm_head_screen_nvfp4_exact_t1",
            "lm_head_verify_surviving_bf16",
            "lm_head_unpack_argmax",
            "verify_greedy_and_roll",
            "dflash_capture_tap",
            "dflash_rmsnorm",
            "dflash_grouped_dyn_conv",
            "dflash_kv_norm_rope_append",
            "dflash_rope_swa_attn",
            "dflash_add_bf16",
            "dflash_top16_stage1_bf16",
            "dflash_top16_stage1_nvfp4",
            "dflash_top16_reduce",
            "dflash_candidate_selector",
        ],
    ),
];

#[test]
fn oracle_ptx_modules_validate_across_targets() {
    for target in [
        PtxTarget::Sm120a,
        PtxTarget::Sm90a,
        PtxTarget::Sm89,
        PtxTarget::Sm80,
    ] {
        let modules = build_all_qwen4_modules(target);
        assert_eq!(modules.len(), EXPECTED_KERNELS.len());

        let expected_target_str = match target {
            PtxTarget::Sm120a => ".target sm_120a",
            PtxTarget::Sm90a => ".target sm_90a",
            PtxTarget::Sm89 => ".target sm_89",
            PtxTarget::Sm80 => ".target sm_80",
        };
        let mut saw_hw_fp8_cvt = false;
        let mut saw_f16_mma = false;
        let mut saw_bf16_mma = false;
        let mut saw_moe_mma = false;

        for (mod_name, ptx) in modules {
            assert!(ptx.contains(".version "), "{mod_name} missing .version");
            assert!(
                ptx.contains(expected_target_str),
                "{mod_name} missing {expected_target_str}"
            );
            assert!(
                ptx.contains(".address_size 64"),
                "{mod_name} missing .address_size 64"
            );
            assert!(
                !ptx.contains("SOURCE_REF"),
                "{mod_name} leaked forbidden marker"
            );
            if ptx.contains("cvt.rn.f16x2.e4m3x2") {
                saw_hw_fp8_cvt = true;
            }
            if mod_name == "linear"
                && ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32")
            {
                saw_f16_mma = true;
            }
            if mod_name == "gr_ple"
                && ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32")
            {
                saw_bf16_mma = true;
            }
            if mod_name == "moe"
                && ptx.contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32")
            {
                saw_moe_mma = true;
            }

            let mut brace_depth = 0isize;
            for ch in ptx.chars() {
                if ch == '{' {
                    brace_depth += 1;
                } else if ch == '}' {
                    brace_depth -= 1;
                    assert!(brace_depth >= 0, "{mod_name} had negative brace depth");
                }
            }
            assert_eq!(brace_depth, 0, "{mod_name} unbalanced braces ({brace_depth})");

            let expected_list = EXPECTED_KERNELS
                .iter()
                .find(|(name, _)| *name == mod_name)
                .map(|(_, list)| *list)
                .expect("expected module entry");
            for sym in expected_list {
                let marker = format!(".visible .entry {sym}(");
                assert!(
                    ptx.contains(&marker),
                    "{mod_name} on {target:?} missing kernel symbol {sym}"
                );
            }

            for (lineno, line) in ptx.lines().enumerate() {
                let trimmed = line.trim();
                assert!(
                    !(trimmed.contains("atom.") && trimmed.contains(" _,")),
                    "{mod_name}:{lineno} uses forbidden '_' sink in atomic: {trimmed}"
                );
                assert!(
                    !trimmed.contains(".L2::evict_first.v4")
                        && !trimmed.contains(".L2::evict_last.v4"),
                    "{mod_name}:{lineno} has malformed L2 vector qualifier order: {trimmed}"
                );
                assert!(
                    !(trimmed.contains(".u16 ") && trimmed.contains("%bh")),
                    "{mod_name}:{lineno} mixes .u16 opcode with .b16 %bh reg: {trimmed}"
                );
            }
        }
        if target.supports_fp8_cvt() {
            assert!(
                saw_hw_fp8_cvt,
                "{target:?} failed to emit hardware cvt.rn.f16x2.e4m3x2"
            );
        }
        assert!(
            saw_f16_mma,
            "{target:?} linear module missing mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
        );
        assert!(
            saw_bf16_mma,
            "{target:?} gr_ple module missing mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
        );
        assert!(
            saw_moe_mma,
            "{target:?} moe module missing mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
        );
    }
}
