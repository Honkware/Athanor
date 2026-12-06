pub mod automaton;
pub mod bench_guard;
pub mod kernel_check;
pub mod parity;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum VerifyError {
    #[error("invalid JSON schema: {0}")]
    InvalidSchema(String),
    #[error("invalid GBNF grammar: {0}")]
    InvalidGrammar(String),
    #[error("invalid regex {pattern:?}: {source}")]
    InvalidRegex {
        pattern: String,
        #[source]
        source: regex::Error,
    },
    #[error("token id {0} out of vocabulary bounds")]
    InvalidToken(u32),
    #[error("cannot rollback from {current:?} to {target:?}")]
    InvalidRollback {
        current: automaton::StateId,
        target: automaton::StateId,
    },
    #[error("token trie error: {0}")]
    TrieBuild(String),
    #[error("geometry manifest error: {0}")]
    GeometryError(String),
    #[error("parity check error: {0}")]
    ParityError(String),
    #[error("missing required kernel cells: {0:?}")]
    MissingRequiredCells(Vec<String>),
    #[error("kernel check error: {0}")]
    KernelCheckError(String),
    #[error("benchmark guard rejected run: {0}")]
    BenchGuardError(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("ir error: {0}")]
    Ir(#[from] athanor_ir::IrError),
}
