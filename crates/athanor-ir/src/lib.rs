pub mod arena;
pub mod model;
pub mod plan;
pub mod quant;
pub mod vram;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum IrError {
    #[error("invalid model config: {0}")]
    InvalidConfig(String),
    #[error("invalid topology regex {pattern:?}: {source}")]
    InvalidRegex {
        pattern: String,
        source: regex::Error,
    },
    #[error("hardware probe failed: {0}")]
    ProbeFailed(String),
    #[error("memory budget error: {0}")]
    BudgetError(String),
}
