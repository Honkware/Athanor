pub mod moe_policy;
pub mod radix;
pub mod spec;
pub mod voi;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SchedError {
    #[error("invalid scheduler config: {0}")]
    InvalidConfig(String),
    #[error("out of radix arena slots (capacity {0})")]
    OutOfArenaNodes(usize),
    #[error("out of physical KV pages (capacity {0})")]
    OutOfPages(usize),
    #[error("stale or invalid node handle (index={index}, gen={generation})")]
    InvalidNodeId { index: u32, generation: u32 },
    #[error("invalid physical page id {0}")]
    InvalidPageId(u32),
    #[error("invalid page state transition for page {page}: {detail}")]
    PageStateError { page: u32, detail: &'static str },
    #[error("non-page-aligned split offset {offset} (page_tokens={page_tokens})")]
    UnalignedSplit { offset: usize, page_tokens: u32 },
    #[error("unknown prefix flight {0}")]
    FlightNotFound(u64),
    #[error("tensor length mismatch: expected {expected}, got {got}")]
    LengthMismatch { expected: usize, got: usize },
    #[error("invalid probability distribution: {0}")]
    InvalidDistribution(&'static str),
}
