use crate::VerifyError;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CellOutcome {
    Pass,
    Fail(String),
    Skipped(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellSpec {
    pub name: String,
    pub required: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CellRecord {
    pub name: String,
    pub required: bool,
    pub outcome: CellOutcome,
    pub duration_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CellReport {
    pub records: Vec<CellRecord>,
    pub passed: usize,
    pub failed: usize,
    pub skipped: usize,
    pub missing_required: Vec<String>,
}

impl CellReport {
    pub fn all_passed(&self) -> bool {
        self.failed == 0 && self.missing_required.is_empty()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellRunConfig {
    pub only: Option<String>,
    pub fast: bool,
    pub require_manifest: bool,
}

impl CellRunConfig {
    pub fn from_args(args: &[&str]) -> Result<Self, VerifyError> {
        let mut cfg = Self::default();
        let mut i = 0usize;
        while i < args.len() {
            let arg = args[i];
            if arg == "--fast" {
                cfg.fast = true;
            } else if arg == "--require-manifest" {
                cfg.require_manifest = true;
            } else if arg == "--only" {
                let Some(pat) = args.get(i + 1) else {
                    return Err(VerifyError::KernelCheckError(
                        "--only flag requires a pattern argument".into(),
                    ));
                };
                if pat.is_empty() {
                    return Err(VerifyError::KernelCheckError(
                        "--only pattern must be non-empty".into(),
                    ));
                }
                cfg.only = Some((*pat).to_string());
                i += 1;
            } else if let Some(pat) = arg.strip_prefix("--only=") {
                if pat.is_empty() {
                    return Err(VerifyError::KernelCheckError(
                        "--only= pattern must be non-empty".into(),
                    ));
                }
                cfg.only = Some(pat.to_string());
            } else {
                return Err(VerifyError::KernelCheckError(format!(
                    "unrecognized kernel check flag {arg:?}"
                )));
            }
            i += 1;
        }
        Ok(cfg)
    }
}

pub struct CellTracker {
    manifest: Vec<CellSpec>,
    manifest_idx: HashMap<String, usize>,
    config: CellRunConfig,
    records: Vec<CellRecord>,
    seen: HashSet<String>,
}

impl CellTracker {
    pub fn new(manifest: Vec<CellSpec>, config: CellRunConfig) -> Result<Self, VerifyError> {
        let mut manifest_idx = HashMap::with_capacity(manifest.len());
        for (idx, spec) in manifest.iter().enumerate() {
            if spec.name.trim().is_empty() {
                return Err(VerifyError::KernelCheckError(
                    "cell spec name must be non-empty".into(),
                ));
            }
            if manifest_idx.insert(spec.name.clone(), idx).is_some() {
                return Err(VerifyError::KernelCheckError(format!(
                    "duplicate cell spec {:?} in manifest",
                    spec.name
                )));
            }
        }
        let cap = manifest.len();
        Ok(Self {
            manifest,
            manifest_idx,
            config,
            records: Vec::with_capacity(cap),
            seen: HashSet::with_capacity(cap),
        })
    }

    pub fn config(&self) -> &CellRunConfig {
        &self.config
    }

    pub fn should_run(&self, name: &str) -> bool {
        if let Some(pat) = &self.config.only
            && !name.contains(pat.as_str())
        {
            return false;
        }
        if self.config.fast
            && let Some(&idx) = self.manifest_idx.get(name)
            && !self.manifest[idx].required
        {
            return false;
        }
        true
    }

    pub fn record(
        &mut self,
        name: &str,
        outcome: CellOutcome,
        duration_ms: f64,
    ) -> Result<(), VerifyError> {
        let required = if self.manifest.is_empty() {
            false
        } else {
            let Some(&idx) = self.manifest_idx.get(name) else {
                return Err(VerifyError::KernelCheckError(format!(
                    "unknown kernel cell {name:?} not in manifest"
                )));
            };
            self.manifest[idx].required
        };
        if !self.seen.insert(name.to_string()) {
            return Err(VerifyError::KernelCheckError(format!(
                "duplicate record for kernel cell {name:?}"
            )));
        }
        self.records.push(CellRecord {
            name: name.to_string(),
            required,
            outcome,
            duration_ms,
        });
        Ok(())
    }

    pub fn run_cell<F>(&mut self, name: &str, op: F) -> Result<(), VerifyError>
    where
        F: FnOnce() -> Result<(), String>,
    {
        if let Some(pat) = &self.config.only
            && !name.contains(pat.as_str())
        {
            // Omit filtered-out cells so --require-manifest catches skipped required coverage.
            return Ok(());
        }
        if self.config.fast
            && let Some(&idx) = self.manifest_idx.get(name)
            && !self.manifest[idx].required
        {
            return self.record(name, CellOutcome::Skipped("fast mode".into()), 0.0);
        }
        let t0 = Instant::now();
        let outcome = match op() {
            Ok(()) => CellOutcome::Pass,
            Err(msg) => CellOutcome::Fail(msg),
        };
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.record(name, outcome, elapsed_ms)
    }

    pub fn report(&self) -> CellReport {
        let mut passed = 0usize;
        let mut failed = 0usize;
        let mut skipped = 0usize;
        let mut executed_names = HashSet::new();

        for rec in &self.records {
            match rec.outcome {
                CellOutcome::Pass => {
                    passed += 1;
                    executed_names.insert(rec.name.as_str());
                }
                CellOutcome::Fail(_) => {
                    failed += 1;
                    executed_names.insert(rec.name.as_str());
                }
                CellOutcome::Skipped(_) => {
                    skipped += 1;
                }
            }
        }

        let missing_required: Vec<String> = self
            .manifest
            .iter()
            .filter(|spec| spec.required && !executed_names.contains(spec.name.as_str()))
            .map(|spec| spec.name.clone())
            .collect();

        CellReport {
            records: self.records.clone(),
            passed,
            failed,
            skipped,
            missing_required,
        }
    }

    pub fn finish(self) -> Result<CellReport, VerifyError> {
        let report = self.report();
        if self.config.require_manifest && !report.missing_required.is_empty() {
            return Err(VerifyError::MissingRequiredCells(report.missing_required));
        }
        Ok(report)
    }
}
