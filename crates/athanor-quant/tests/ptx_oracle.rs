use athanor_quant::ptx::{PtxTarget, build_all_qwen4_modules, build_all_unified_modules};

const EXPECTED_KERNELS: &[(&str, &[&str])] = &[
    (
        "linear",
        &[
            "reduce_absmax_bf16",
            "quantize_bf16_to_fp8",
            "quantize_bf16_to_nvfp4",
            "gemv_bf16_t1_bf16",
            "gemv_bf16_t1_f32",
            "gemv_bf16_t1_swiglu",
            "gemv_bf16_t1_geglu",
            "linear_bf16_bf16",
            "linear_bf16_f32",
            "linear_bf16_swiglu",
            "linear_bf16_geglu",
            "gemv_fp8_t1_bf16",
            "gemv_fp8_t1_f32",
            "gemv_fp8_t1_gr_scatter",
            "gemv_fp8_t1_shared_add",
            "gemv_fp8_t1_swiglu",
            "gemv_fp8_t1_geglu",
            "linear_fp8_bf16",
            "linear_fp8_f32",
            "linear_fp8_gr_scatter",
            "linear_fp8_shared_add",
            "linear_fp8_swiglu",
            "linear_fp8_geglu",
            "linear_fp8_2way_bf16",
            "gemv_nvfp4_t1_bf16",
            "gemv_nvfp4_t1_f32",
            "gemv_nvfp4_t1_gr_scatter",
            "gemv_nvfp4_t1_shared_add",
            "gemv_nvfp4_t1_swiglu",
            "gemv_nvfp4_t1_geglu",
            "linear_nvfp4_bf16",
            "linear_nvfp4_f32",
            "linear_nvfp4_gr_scatter",
            "linear_nvfp4_shared_add",
            "linear_nvfp4_swiglu",
            "linear_nvfp4_geglu",
            "linear_nvfp4_4way_t1",
            "linear_nvfp4_4way_t8",
            "linear_nvfp4_4way_32r_t8",
            "linear_fp8_splitk_f32",
            "linear_nvfp4_splitk_f32",
            "linear_splitk_reduce_bf16",
            "linear_splitk_reduce_gr_scatter",
            "linear_splitk_reduce_gr_scatter_norm",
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
            "moe_up_act_nvfp4_t1",
            "moe_up_act_nvfp4_dedup",
            "moe_up_act_bf16_t1",
            "moe_up_act_bf16_dedup",
            "moe_up_act_fp8_t1",
            "moe_up_act_fp8_dedup",
            "moe_down_combine_nvfp4_t1",
            "moe_down_combine_nvfp4_dedup",
            "moe_down_combine_bf16_t1",
            "moe_down_combine_bf16_dedup",
            "moe_down_combine_fp8_t1",
            "moe_down_combine_fp8_dedup",
            "moe_shared_and_gr_finalize",
            "moe_shared_gr_finalize_norm",
            "moe_reduce_bf16",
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
            "lm_head_full_argmax_fp8",
            "lm_head_full_argmax_nvfp4",
            "lm_head_residual_l2_nvfp4",
            "lm_head_norm_and_hot_bf16",
            "lm_head_screen_nvfp4_exact",
            "lm_head_screen_nvfp4_exact_t1",
            "lm_head_verify_surviving_bf16",
            "lm_head_unpack_argmax",
            "lm_head_logits_bf16",
            "lm_head_logits_fp8",
            "lm_head_logits_nvfp4",
            "lm_head_topk_bf16",
            "lm_head_topk_fp8",
            "lm_head_topk_nvfp4",
            "lm_head_topk_reduce",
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

const EXPECTED_TRANSFORMER_KERNELS: &[&str] = &[
    "embed_gather_scaled_bf16",
    "rmsnorm_bf16",
    "residual_add_rmsnorm_bf16",
    "post_norm_residual_pre_norm_bf16",
    "qk_norm_rope_paged_kv_append",
    "paged_gqa_flash_decode_direct",
    "paged_gqa_flash_decode_splitk",
    "paged_gqa_flash_decode_merge",
    "paged_gqa_prefill_causal",
    "logit_softcap_f32",
];

struct PtxEntry<'a> {
    name: &'a str,
    header_lines: Vec<&'a str>,
    body_lines: Vec<&'a str>,
}

fn parse_ptx_entries(ptx: &str) -> Vec<PtxEntry<'_>> {
    let mut entries = Vec::new();
    let lines: Vec<&str> = ptx.lines().collect();
    let mut i = 0usize;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if let Some(rest) = trimmed.strip_prefix(".visible .entry ") {
            let name = rest.split('(').next().expect("entry name").trim();
            let mut header_lines = Vec::new();
            while i < lines.len() && !lines[i].contains('{') {
                header_lines.push(lines[i]);
                i += 1;
            }
            assert!(i < lines.len(), "entry {name} missing opening brace");
            let mut depth = 0isize;
            let mut body_lines = Vec::new();
            while i < lines.len() {
                for ch in lines[i].chars() {
                    if ch == '{' {
                        depth += 1;
                    } else if ch == '}' {
                        depth -= 1;
                    }
                }
                body_lines.push(lines[i]);
                i += 1;
                if depth == 0 {
                    break;
                }
            }
            assert_eq!(depth, 0, "entry {name} unclosed braces");
            entries.push(PtxEntry {
                name,
                header_lines,
                body_lines,
            });
        } else {
            i += 1;
        }
    }
    entries
}

fn static_smem_bytes(entry: &PtxEntry<'_>) -> usize {
    let mut total = 0usize;
    for line in &entry.body_lines {
        let trimmed = line.split("//").next().unwrap_or("").trim();
        if !trimmed.starts_with(".shared ") {
            continue;
        }
        let elem_bytes = if trimmed.contains(".b8 ")
            || trimmed.contains(".u8 ")
            || trimmed.contains(".s8 ")
        {
            1
        } else if trimmed.contains(".b16 ")
            || trimmed.contains(".u16 ")
            || trimmed.contains(".s16 ")
            || trimmed.contains(".f16 ")
            || trimmed.contains(".bf16 ")
        {
            2
        } else if trimmed.contains(".b32 ")
            || trimmed.contains(".u32 ")
            || trimmed.contains(".s32 ")
            || trimmed.contains(".f32 ")
        {
            4
        } else if trimmed.contains(".b64 ")
            || trimmed.contains(".u64 ")
            || trimmed.contains(".s64 ")
            || trimmed.contains(".f64 ")
        {
            8
        } else {
            panic!("unrecognized .shared element type in {}: {trimmed}", entry.name);
        };
        let count = if let Some(lbr) = trimmed.rfind('[') {
            let rbr = trimmed[lbr..].find(']').expect("closing bracket on .shared");
            let inner = trimmed[lbr + 1..lbr + rbr].trim();
            if inner.is_empty() {
                0
            } else {
                inner
                    .parse::<usize>()
                    .unwrap_or_else(|e| panic!("bad .shared size in {}: {trimmed} ({e})", entry.name))
            }
        } else {
            1
        };
        total += count * elem_bytes;
    }
    total
}

fn parse_maxntid_threads(entry: &PtxEntry<'_>) -> Option<u32> {
    let line = entry
        .header_lines
        .iter()
        .map(|l| l.trim())
        .find(|l| l.starts_with(".maxntid "))?;
    let dims: Vec<u32> = line[".maxntid ".len()..]
        .split(',')
        .map(|part| {
            part.trim()
                .parse::<u32>()
                .unwrap_or_else(|e| panic!("bad .maxntid in {}: {line} ({e})", entry.name))
        })
        .collect();
    assert!(!dims.is_empty(), "empty .maxntid in {}", entry.name);
    Some(dims.into_iter().product())
}

fn verify_entry_branches(mod_name: &str, target: PtxTarget, entry: &PtxEntry<'_>) {
    use std::collections::HashSet;

    let mut defined = HashSet::new();
    for line in &entry.body_lines {
        let code = line.split("//").next().unwrap_or("").trim();
        if let Some(lbl) = code.strip_suffix(':')
            && !lbl.contains(char::is_whitespace)
            && !lbl.contains('{')
        {
            assert!(
                defined.insert(lbl),
                "{mod_name}::{} on {target:?} defines duplicate label {lbl}",
                entry.name
            );
        }
    }

    for (lineno, line) in entry.body_lines.iter().enumerate() {
        let code = line.split("//").next().unwrap_or("").trim();
        let instr = if code.starts_with('@') {
            code.split_once(char::is_whitespace)
                .map(|(_, rest)| rest.trim())
                .unwrap_or("")
        } else {
            code
        };
        let target_raw = instr
            .strip_prefix("bra.uni ")
            .or_else(|| instr.strip_prefix("bra "));
        if let Some(rest) = target_raw {
            let lbl = rest.trim_end_matches(';').trim();
            assert!(
                defined.contains(lbl),
                "{mod_name}::{} ({target:?}, body line {lineno}) branches to undefined label {lbl}",
                entry.name
            );
        }
    }
}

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
            match target {
                PtxTarget::Sm80 => {
                    assert!(
                        !ptx.contains("griddepcontrol"),
                        "{mod_name} on Sm80 emitted forbidden griddepcontrol"
                    );
                    assert!(
                        !ptx.contains("cvt.rn.f16x2.e2m1x2"),
                        "{mod_name} on Sm80 emitted forbidden cvt.rn.f16x2.e2m1x2"
                    );
                    assert!(
                        !ptx.contains("cvt.rn.f16x2.e4m3x2"),
                        "{mod_name} on Sm80 emitted forbidden cvt.rn.f16x2.e4m3x2"
                    );
                }
                PtxTarget::Sm89 => {
                    assert!(
                        !ptx.contains("griddepcontrol"),
                        "{mod_name} on Sm89 emitted forbidden griddepcontrol"
                    );
                    assert!(
                        !ptx.contains("cvt.rn.f16x2.e2m1x2"),
                        "{mod_name} on Sm89 emitted forbidden cvt.rn.f16x2.e2m1x2"
                    );
                }
                PtxTarget::Sm90a => {
                    assert!(
                        !ptx.contains("cvt.rn.f16x2.e2m1x2"),
                        "{mod_name} on Sm90a emitted forbidden cvt.rn.f16x2.e2m1x2"
                    );
                }
                PtxTarget::Sm120a => {}
            }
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

            let entries = parse_ptx_entries(&ptx);
            let expected_list = EXPECTED_KERNELS
                .iter()
                .find(|(name, _)| *name == mod_name)
                .map(|(_, list)| *list)
                .expect("expected module entry");
            assert_eq!(
                entries.len(),
                expected_list.len(),
                "{mod_name} on {target:?} kernel count mismatch"
            );
            for sym in expected_list {
                let marker = format!(".visible .entry {sym}(");
                assert!(
                    ptx.contains(&marker),
                    "{mod_name} on {target:?} missing kernel symbol {sym}"
                );
            }
            for entry in &entries {
                let smem_b = static_smem_bytes(entry);
                assert!(
                    smem_b <= 102_400,
                    "{mod_name}::{} on {target:?} exceeds 102400 B static SMEM ({smem_b} B)",
                    entry.name
                );
                if let Some(max_threads) = parse_maxntid_threads(entry) {
                    assert!(
                        (1..=1024).contains(&max_threads),
                        "{mod_name}::{} on {target:?} invalid .maxntid {max_threads}",
                        entry.name
                    );
                }
                verify_entry_branches(mod_name, target, entry);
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

#[test]
fn oracle_fused_and_logit_kernels_match_contracts() {
    let expected_contracts: &[(&str, &str, u32, usize, &[(&str, &str)])] = &[
        (
            "linear",
            "linear_splitk_reduce_gr_scatter_norm",
            256,
            32,
            &[
                (".u64", "part_out"),
                (".u64", "r"),
                (".u64", "inj"),
                (".u64", "hc_norm"),
                (".u64", "xn"),
                (".u32", "t_count"),
                (".u32", "h_dim"),
                (".u32", "s_streams"),
                (".u32", "k_splits"),
                (".u32", "w_stride"),
                (".f32", "add_one"),
                (".f32", "eps"),
            ],
        ),
        (
            "moe",
            "moe_shared_gr_finalize_norm",
            256,
            32,
            &[
                (".u64", "r"),
                (".u64", "y_accum"),
                (".u64", "shared_y"),
                (".u64", "shared_scale"),
                (".u64", "inj"),
                (".u64", "hc_norm"),
                (".u64", "xn"),
                (".u32", "t_count"),
                (".u32", "h_dim"),
                (".u32", "s_streams"),
                (".u32", "top_k"),
                (".u32", "w_stride"),
                (".f32", "add_one"),
                (".f32", "eps"),
            ],
        ),
        (
            "lm_head_dflash",
            "lm_head_logits_bf16",
            128,
            0,
            &[
                (".u64", "h"),
                (".u64", "w"),
                (".u64", "out_logits"),
                (".u32", "t_count"),
                (".u32", "vocab"),
                (".u32", "h_dim"),
            ],
        ),
        (
            "lm_head_dflash",
            "lm_head_logits_nvfp4",
            128,
            0,
            &[
                (".u64", "h"),
                (".u64", "w_packed"),
                (".u64", "w_scales"),
                (".f32", "tensor_scale"),
                (".u64", "out_logits"),
                (".u32", "t_count"),
                (".u32", "vocab"),
                (".u32", "h_dim"),
            ],
        ),
    ];

    for target in [
        PtxTarget::Sm120a,
        PtxTarget::Sm90a,
        PtxTarget::Sm89,
        PtxTarget::Sm80,
    ] {
        let modules = build_all_qwen4_modules(target);
        for &(mod_name, kernel_name, expected_threads, expected_smem, expected_params) in
            expected_contracts
        {
            let ptx = modules
                .iter()
                .find(|(m, _)| *m == mod_name)
                .map(|(_, p)| p.as_str())
                .expect("module exists");
            let entries = parse_ptx_entries(ptx);
            let entry = entries
                .iter()
                .find(|e| e.name == kernel_name)
                .expect("kernel entry exists");
            assert_eq!(parse_maxntid_threads(entry), Some(expected_threads));
            assert_eq!(static_smem_bytes(entry), expected_smem);

            let params: Vec<(&str, &str)> = entry
                .header_lines
                .iter()
                .filter_map(|line| {
                    let t = line.trim().strip_prefix(".param ")?;
                    let mut parts = t.trim_end_matches(',').split_whitespace();
                    Some((parts.next()?, parts.next()?))
                })
                .collect();
            assert_eq!(
                params, expected_params,
                "{kernel_name} on {target:?} parameter signature mismatch"
            );

            let body_joined = entry.body_lines.join("\n");
            if target.supports_pdl() {
                assert!(
                    body_joined.contains("griddepcontrol.wait;")
                        && body_joined.contains("griddepcontrol.launch_dependents;"),
                    "{kernel_name} on {target:?} missing PDL intrinsics"
                );
            }
            if kernel_name == "lm_head_logits_nvfp4" {
                assert_eq!(
                    body_joined.contains("cvt.rn.f16x2.e2m1x2"),
                    target.supports_fp4_cvt()
                );
                assert_eq!(
                    body_joined.contains("cvt.rn.f16x2.e4m3x2"),
                    target.supports_fp8_cvt()
                );
            }
        }
    }
}

#[test]
fn oracle_unified_ptx_modules_validate_across_targets() {
    let expected_unified_contracts: &[(&str, &str, u32, usize, &[(&str, &str)])] = &[
        (
            "linear",
            "linear_bf16_bf16",
            256,
            16_512,
            &[
                (".u64", "x"),
                (".u64", "w"),
                (".u64", "out"),
                (".u64", "aux"),
                (".u64", "x_streams"),
                (".u32", "t_total"),
                (".u32", "n"),
                (".u32", "cols"),
            ],
        ),
        (
            "moe",
            "moe_reduce_bf16",
            256,
            0,
            &[
                (".u64", "y_accum"),
                (".u64", "shared_y"),
                (".u64", "shared_scale"),
                (".u64", "out_bf16"),
                (".u32", "t_count"),
                (".u32", "h_dim"),
                (".u32", "top_k"),
            ],
        ),
        (
            "lm_head_dflash",
            "lm_head_topk_bf16",
            128,
            512,
            &[
                (".u64", "h"),
                (".u64", "w"),
                (".u64", "part_scores"),
                (".u64", "part_ids"),
                (".u32", "t_count"),
                (".u32", "vocab"),
                (".u32", "h_dim"),
                (".u32", "n_parts"),
            ],
        ),
        (
            "lm_head_dflash",
            "lm_head_topk_reduce",
            256,
            32_896,
            &[
                (".u64", "part_scores"),
                (".u64", "part_ids"),
                (".u64", "out_scores"),
                (".u64", "out_ids"),
                (".u32", "t_count"),
                (".u32", "n_parts"),
                (".u32", "k_top"),
                (".f32", "softcap"),
            ],
        ),
        (
            "transformer",
            "qk_norm_rope_paged_kv_append",
            128,
            4_096,
            &[
                (".u64", "q_buf"),
                (".u64", "k_in"),
                (".u64", "v_in"),
                (".u64", "q_bias"),
                (".u64", "k_bias"),
                (".u64", "v_bias"),
                (".u64", "q_norm_w"),
                (".u64", "k_norm_w"),
                (".u64", "inv_freq"),
                (".u64", "k_pool"),
                (".u64", "v_pool"),
                (".u64", "page_table"),
                (".u64", "pos_ptr"),
                (".u32", "pos_imm"),
                (".u32", "t_count"),
                (".u32", "num_heads"),
                (".u32", "num_kv_heads"),
                (".u32", "head_dim"),
                (".u32", "rotary_dim"),
                (".f32", "eps"),
                (".f32", "add_one"),
                (".u32", "flags"),
            ],
        ),
        (
            "transformer",
            "paged_gqa_flash_decode_direct",
            128,
            10_304,
            &[
                (".u64", "q"),
                (".u64", "k_pool"),
                (".u64", "v_pool"),
                (".u64", "page_table"),
                (".u64", "out"),
                (".u64", "seq_len_ptr"),
                (".u32", "seq_len_imm"),
                (".u32", "num_heads"),
                (".u32", "num_kv_heads"),
                (".u32", "head_dim"),
                (".u32", "window_size"),
                (".f32", "scale"),
                (".f32", "softcap"),
            ],
        ),
        (
            "transformer",
            "paged_gqa_flash_decode_splitk",
            128,
            10_304,
            &[
                (".u64", "q"),
                (".u64", "k_pool"),
                (".u64", "v_pool"),
                (".u64", "page_table"),
                (".u64", "partial_o"),
                (".u64", "partial_m"),
                (".u64", "partial_l"),
                (".u64", "seq_len_ptr"),
                (".u32", "seq_len_imm"),
                (".u32", "num_heads"),
                (".u32", "num_kv_heads"),
                (".u32", "head_dim"),
                (".u32", "window_size"),
                (".u32", "num_splits"),
                (".f32", "scale"),
                (".f32", "softcap"),
            ],
        ),
        (
            "transformer",
            "paged_gqa_flash_decode_merge",
            128,
            0,
            &[
                (".u64", "partial_o"),
                (".u64", "partial_m"),
                (".u64", "partial_l"),
                (".u64", "out"),
                (".u32", "num_heads"),
                (".u32", "head_dim"),
                (".u32", "num_splits"),
            ],
        ),
    ];

    for target in [
        PtxTarget::Sm120a,
        PtxTarget::Sm90a,
        PtxTarget::Sm89,
        PtxTarget::Sm80,
    ] {
        let modules = build_all_unified_modules(target);
        assert_eq!(modules.len(), EXPECTED_KERNELS.len() + 1);
        let expected_target_str = match target {
            PtxTarget::Sm120a => ".target sm_120a",
            PtxTarget::Sm90a => ".target sm_90a",
            PtxTarget::Sm89 => ".target sm_89",
            PtxTarget::Sm80 => ".target sm_80",
        };

        for (mod_name, ptx) in &modules {
            assert!(ptx.contains(".version "), "{mod_name} missing .version");
            assert!(
                ptx.contains(expected_target_str),
                "{mod_name} missing {expected_target_str}"
            );
            assert!(
                ptx.contains(".address_size 64"),
                "{mod_name} missing .address_size 64"
            );
            match target {
                PtxTarget::Sm80 => {
                    assert!(!ptx.contains("griddepcontrol"));
                    assert!(!ptx.contains("cvt.rn.f16x2.e2m1x2"));
                    assert!(!ptx.contains("cvt.rn.f16x2.e4m3x2"));
                }
                PtxTarget::Sm89 => {
                    assert!(!ptx.contains("griddepcontrol"));
                    assert!(!ptx.contains("cvt.rn.f16x2.e2m1x2"));
                }
                PtxTarget::Sm90a => {
                    assert!(!ptx.contains("cvt.rn.f16x2.e2m1x2"));
                }
                PtxTarget::Sm120a => {}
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

            let entries = parse_ptx_entries(ptx);
            let expected_list = if *mod_name == "transformer" {
                EXPECTED_TRANSFORMER_KERNELS
            } else {
                EXPECTED_KERNELS
                    .iter()
                    .find(|(name, _)| name == mod_name)
                    .map(|(_, list)| *list)
                    .expect("expected unified module entry")
            };
            assert_eq!(
                entries.len(),
                expected_list.len(),
                "{mod_name} on {target:?} kernel count mismatch"
            );
            for sym in expected_list {
                let marker = format!(".visible .entry {sym}(");
                assert!(
                    ptx.contains(&marker),
                    "{mod_name} on {target:?} missing kernel symbol {sym}"
                );
            }
            for entry in &entries {
                let smem_b = static_smem_bytes(entry);
                assert!(
                    smem_b <= 102_400,
                    "{mod_name}::{} on {target:?} exceeds 102400 B static SMEM ({smem_b} B)",
                    entry.name
                );
                if let Some(max_threads) = parse_maxntid_threads(entry) {
                    assert!(
                        (1..=1024).contains(&max_threads),
                        "{mod_name}::{} on {target:?} invalid .maxntid {max_threads}",
                        entry.name
                    );
                }
                verify_entry_branches(mod_name, target, entry);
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

        for &(mod_name, kernel_name, expected_threads, expected_smem, expected_params) in
            expected_unified_contracts
        {
            let ptx = modules
                .iter()
                .find(|(m, _)| *m == mod_name)
                .map(|(_, p)| p.as_str())
                .expect("module exists");
            let entries = parse_ptx_entries(ptx);
            let entry = entries
                .iter()
                .find(|e| e.name == kernel_name)
                .expect("contract kernel entry exists");
            assert_eq!(parse_maxntid_threads(entry), Some(expected_threads));
            assert_eq!(
                static_smem_bytes(entry),
                expected_smem,
                "{kernel_name} static SMEM mismatch"
            );
            let params: Vec<(&str, &str)> = entry
                .header_lines
                .iter()
                .filter_map(|line| {
                    let t = line.trim().strip_prefix(".param ")?;
                    let mut parts = t.trim_end_matches(',').split_whitespace();
                    Some((parts.next()?, parts.next()?))
                })
                .collect();
            assert_eq!(
                params, expected_params,
                "{kernel_name} on {target:?} parameter signature mismatch"
            );
            let body_joined = entry.body_lines.join("\n");
            if target.supports_pdl() {
                assert!(
                    body_joined.contains("griddepcontrol.wait;")
                        && body_joined.contains("griddepcontrol.launch_dependents;"),
                    "{kernel_name} on {target:?} missing PDL intrinsics"
                );
            }
            if kernel_name == "linear_bf16_bf16" {
                assert!(
                    body_joined.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"),
                    "{kernel_name} missing BF16 MMA instruction"
                );
            }
        }
    }
}

