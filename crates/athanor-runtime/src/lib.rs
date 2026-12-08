pub mod arena;
pub mod backend;
pub mod engine;
pub mod hybrid_state;
pub mod loop_guard;
pub mod metal;
pub mod moe_residency;
pub mod overlap;
pub mod prefix_cache;
pub mod qwen4;
pub mod sampling;
pub mod speculative;
pub mod trace;
pub mod unified;

pub use backend::BackendPreference;
pub use engine::{LoadedModel, RuntimeError, StepResult, StepTimingsNs, StreamGuardReport};
pub use loop_guard::{
    GuardAction, LoopEvent, LoopGuard, LoopGuardConfig, ThinkingTags, detect_thinking_tags,
    prompt_opens_thinking,
};
pub use metal::UnifiedMetalEngine;
pub use prefix_cache::{PrefixMatch, PrefixSnapshotStore};
pub use qwen4::{
    DenseQuantMode, GdnStateMode, KvCacheMode, LmHeadMode, Qwen4Engine, Qwen4Options, Qwen4Profile,
    Qwen4RunStats, SpecMode,
};
pub use sampling::SamplingParams;
pub use speculative::{SpeculativeRunStats, generate_speculative_stream};
pub use trace::TraceRecorder;
pub use unified::{UnifiedEngine, UnifiedOptions, UnifiedQuantPref};
