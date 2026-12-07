pub mod builder;
pub mod gdn;
pub mod gr_ple;
pub mod linear;
pub mod lm_head_dflash;
pub mod moe;
pub mod qsa;
pub mod transformer;

pub use builder::{PtxKernel, PtxModule, PtxParam, PtxReg, PtxTarget, PtxType};
pub use gdn::build_gdn_module;
pub use gr_ple::{build_gr_ple_module, pack_bf16_mma_16x32};
pub use linear::{LinearEpilogue, build_linear_module};
pub use lm_head_dflash::build_lm_head_dflash_module;
pub use moe::build_moe_module;
pub use qsa::build_qsa_module;
pub use transformer::build_transformer_module;

/// Emits every Qwen4 + DFlash2 PTX module keyed by stable module name for the requested GPU target.
pub fn build_all_qwen4_modules(target: PtxTarget) -> Vec<(&'static str, String)> {
    vec![
        ("linear", build_linear_module(target)),
        ("gr_ple", build_gr_ple_module(target)),
        ("gdn", build_gdn_module(target)),
        ("qsa", build_qsa_module(target)),
        ("moe", build_moe_module(target)),
        ("lm_head_dflash", build_lm_head_dflash_module(target)),
    ]
}

/// Emits every PTX module required by the universal ExecutionBackend::Ptx engine.
pub fn build_all_unified_modules(target: PtxTarget) -> Vec<(&'static str, String)> {
    vec![
        ("linear", build_linear_module(target)),
        ("gr_ple", build_gr_ple_module(target)),
        ("gdn", build_gdn_module(target)),
        ("qsa", build_qsa_module(target)),
        ("moe", build_moe_module(target)),
        ("lm_head_dflash", build_lm_head_dflash_module(target)),
        ("transformer", build_transformer_module(target)),
    ]
}
