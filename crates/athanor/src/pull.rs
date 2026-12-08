use futures_util::StreamExt;
use reqwest::StatusCode;
use reqwest::header::{ACCEPT_RANGES, AUTHORIZATION, CONTENT_LENGTH, CONTENT_RANGE, RANGE};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
#[cfg(not(unix))]
use std::sync::Mutex;
use std::time::Duration;
use tokio::sync::Semaphore;

pub const SEGMENT: u64 = 16 * 1024 * 1024;
pub const DEFAULT_CONCURRENCY: usize = 4;
pub const DEFAULT_MAX_RETRIES: usize = 5;
pub const DEFAULT_HF_BASE: &str = "https://huggingface.co";
const GGUF_HEADER_CHUNK_BYTES: u64 = 8 * 1024 * 1024;
const GGUF_HEADER_MAX_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug)]
pub enum PullError {
    PathTraversal(String),
    InvalidRepoId(String),
    InvalidSpec(String),
    Offline(String),
    NoMatchingFiles(String),
    HttpStatus { status: u16, detail: String },
    Transport(reqwest::Error),
    Io(std::io::Error),
    MissingLength(String),
    RangeMismatch { segment: usize, detail: String },
    Sha256Mismatch { expected: String, actual: String },
    Join(String),
}

impl std::fmt::Display for PullError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PathTraversal(p) => write!(f, "path traversal rejected for {p:?}"),
            Self::InvalidRepoId(r) => write!(f, "invalid repository identifier {r:?}"),
            Self::InvalidSpec(s) => write!(f, "invalid Hugging Face model spec {s:?}"),
            Self::Offline(msg) => write!(f, "offline mode prevented download: {msg}"),
            Self::NoMatchingFiles(msg) => write!(f, "no matching files: {msg}"),
            Self::HttpStatus { status, detail } => write!(f, "http error ({status}): {detail}"),
            Self::Transport(err) => write!(f, "transport error: {err}"),
            Self::Io(err) => write!(f, "io error: {err}"),
            Self::MissingLength(u) => write!(f, "missing or invalid content length from {u}"),
            Self::RangeMismatch { segment, detail } => {
                write!(f, "range response mismatch on segment {segment}: {detail}")
            }
            Self::Sha256Mismatch { expected, actual } => {
                write!(f, "sha256 mismatch: expected {expected}, actual {actual}")
            }
            Self::Join(msg) => write!(f, "download task join error: {msg}"),
        }
    }
}

impl std::error::Error for PullError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Transport(e) => Some(e),
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<reqwest::Error> for PullError {
    fn from(err: reqwest::Error) -> Self {
        Self::Transport(err)
    }
}

impl From<std::io::Error> for PullError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

fn http_status_err(status: StatusCode, detail: String) -> PullError {
    if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        PullError::HttpStatus {
            status: status.as_u16(),
            detail: format!(
                "{detail}: authentication required or gated repo; set HF_TOKEN or save token to ~/.cache/huggingface/token"
            ),
        }
    } else {
        PullError::HttpStatus {
            status: status.as_u16(),
            detail,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PullOptions {
    pub base_url: String,
    pub concurrency: usize,
    pub segment_bytes: u64,
    pub max_retries: usize,
    pub base_backoff_ms: u64,
    pub bearer_token: Option<String>,
}

impl Default for PullOptions {
    fn default() -> Self {
        Self {
            base_url: DEFAULT_HF_BASE.to_string(),
            concurrency: DEFAULT_CONCURRENCY,
            segment_bytes: SEGMENT,
            max_retries: DEFAULT_MAX_RETRIES,
            base_backoff_ms: 200,
            bearer_token: resolve_hf_token(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PullOutcome {
    pub dest_path: PathBuf,
    pub total_bytes: u64,
    pub bytes_downloaded: u64,
    pub segments_total: usize,
    pub segments_resumed: usize,
    pub sha256_hex: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HfModelSpec {
    pub repo_id: String,
    pub quant_tag: Option<String>,
    pub filename: Option<String>,
    pub revision: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct HfLfsInfo {
    pub oid: String,
    pub size: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct HfTreeEntry {
    #[serde(rename = "type")]
    pub kind: String,
    pub path: String,
    #[serde(default)]
    pub size: Option<u64>,
    #[serde(default)]
    pub lfs: Option<HfLfsInfo>,
}

#[derive(Clone, Debug)]
pub struct ResolveHfOptions {
    pub pull: PullOptions,
    pub cache_dir: PathBuf,
    pub offline: bool,
    pub refresh: bool,
}

impl Default for ResolveHfOptions {
    fn default() -> Self {
        Self {
            pull: PullOptions::default(),
            cache_dir: resolve_hf_cache_dir(),
            offline: false,
            refresh: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedModelEntry {
    pub repo_id: String,
    pub revision: String,
    pub snapshot_path: PathBuf,
    pub total_bytes: u64,
    pub files: usize,
}

fn validate_repo_id_parts(org: &str, repo: &str) -> Option<String> {
    let invalid_seg = |seg: &str| {
        seg.is_empty()
            || seg == "."
            || seg == ".."
            || seg.contains([':', '@', '/', '\\', '\0', '?', '#'])
            || seg.chars().any(char::is_whitespace)
    };
    if invalid_seg(org) || invalid_seg(repo) {
        return None;
    }
    let repo_id = format!("{org}/{repo}");
    validate_rel_path(&repo_id).ok()?;
    Some(repo_id)
}

fn parse_repo_quant_rev(org: &str, repo_part: &str) -> Option<HfModelSpec> {
    if repo_part.is_empty() || repo_part.contains(['/', '\\', '\0', '?', '#']) {
        return None;
    }
    let (left, rev_raw) = match repo_part.rsplit_once('@') {
        Some((l, r)) => (l, Some(r)),
        None => (repo_part, None),
    };
    if matches!(rev_raw, Some("")) {
        return None;
    }
    let (repo, quant_raw, rev) = match (left.split_once(':'), rev_raw) {
        (Some((repo, quant)), _) => {
            if repo.is_empty() || quant.is_empty() {
                return None;
            }
            (repo, Some(quant), rev_raw)
        }
        (None, Some(r)) => {
            if let Some((rev_only, quant)) = r.split_once(':') {
                if rev_only.is_empty() || quant.is_empty() {
                    return None;
                }
                (left, Some(quant), Some(rev_only))
            } else {
                (left, None, Some(r))
            }
        }
        (None, None) => (left, None, None),
    };
    let repo_id = validate_repo_id_parts(org, repo)?;
    let revision = rev.unwrap_or("main").to_string();
    validate_rel_path(&revision).ok()?;
    Some(HfModelSpec {
        repo_id,
        quant_tag: quant_raw.map(str::to_string),
        filename: None,
        revision,
    })
}

pub fn parse_hf_spec(raw: &str) -> Option<HfModelSpec> {
    let s = raw.trim();
    if s.is_empty() || s.contains(['\\', '\0']) || s.chars().any(char::is_whitespace) {
        return None;
    }

    let url_tail = s
        .strip_prefix("https://huggingface.co/")
        .or_else(|| s.strip_prefix("http://huggingface.co/"))
        .or_else(|| s.strip_prefix("https://hf.co/"))
        .or_else(|| s.strip_prefix("http://hf.co/"))
        .or_else(|| s.strip_prefix("huggingface.co/"))
        .or_else(|| s.strip_prefix("hf.co/"));
    if let Some(tail) = url_tail {
        let clean = tail
            .split('#')
            .next()
            .unwrap_or("")
            .split('?')
            .next()
            .unwrap_or("")
            .trim_end_matches('/');
        if clean.is_empty() {
            return None;
        }
        let segs: Vec<&str> = clean.split('/').collect();
        if segs.iter().any(|seg| seg.is_empty()) || segs.len() < 2 {
            return None;
        }
        if segs.len() == 2 {
            return parse_repo_quant_rev(segs[0], segs[1]);
        }
        let repo_id = validate_repo_id_parts(segs[0], segs[1])?;
        if segs.len() >= 4 && (segs[2] == "blob" || segs[2] == "resolve") {
            let revision = segs[3].to_string();
            validate_rel_path(&revision).ok()?;
            let filename = if segs.len() > 4 {
                let joined = segs[4..].join("/");
                validate_rel_path(&joined).ok()?;
                Some(joined)
            } else {
                None
            };
            return Some(HfModelSpec {
                repo_id,
                quant_tag: None,
                filename,
                revision,
            });
        }
        if segs.len() >= 4 && segs[2] == "tree" {
            let revision = segs[3].to_string();
            validate_rel_path(&revision).ok()?;
            return Some(HfModelSpec {
                repo_id,
                quant_tag: None,
                filename: None,
                revision,
            });
        }
        return None;
    }

    if let Some(after) = s.strip_prefix("hf://") {
        let clean = after
            .split('#')
            .next()
            .unwrap_or("")
            .split('?')
            .next()
            .unwrap_or("")
            .trim_end_matches('/');
        let segs: Vec<&str> = clean.split('/').collect();
        if segs.len() != 2 {
            return None;
        }
        return parse_repo_quant_rev(segs[0], segs[1]);
    }

    if s.contains("://")
        || s.starts_with('.')
        || s.starts_with('/')
        || s.starts_with('~')
        || s.starts_with("synthetic")
    {
        return None;
    }
    let lower = s.to_ascii_lowercase();
    if lower.ends_with(".gguf") || lower.ends_with(".safetensors") {
        return None;
    }
    if Path::new(s).exists() {
        return None;
    }
    let segs: Vec<&str> = s.split('/').collect();
    if segs.len() != 2 {
        return None;
    }
    parse_repo_quant_rev(segs[0], segs[1])
}

pub fn resolve_hf_cache_dir() -> PathBuf {
    resolve_hf_cache_dir_with(|key| std::env::var(key).ok())
}

fn resolve_hf_cache_dir_with(get_env: impl Fn(&str) -> Option<String>) -> PathBuf {
    let non_empty = |k: &str| {
        get_env(k)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    if let Some(p) = non_empty("ATHANOR_CACHE") {
        return PathBuf::from(p);
    }
    if let Some(p) = non_empty("HF_HUB_CACHE") {
        return PathBuf::from(p);
    }
    if let Some(p) = non_empty("HF_HOME") {
        return PathBuf::from(p).join("hub");
    }
    if let Some(p) = non_empty("XDG_CACHE_HOME") {
        return PathBuf::from(p).join("huggingface").join("hub");
    }
    if let Some(p) = non_empty("HOME") {
        return PathBuf::from(p)
            .join(".cache")
            .join("huggingface")
            .join("hub");
    }
    PathBuf::from(".cache").join("huggingface").join("hub")
}

pub fn resolve_hf_token() -> Option<String> {
    if let Ok(tok) = std::env::var("HF_TOKEN") {
        let trimmed = tok.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let path = Path::new(&home).join(".cache/huggingface/token");
        if let Ok(raw) = fs::read_to_string(path) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

pub fn validate_rel_path(rel: &str) -> Result<(), PullError> {
    if rel.is_empty() || rel.contains('\0') || rel.contains('\\') {
        return Err(PullError::PathTraversal(rel.to_string()));
    }
    let path = Path::new(rel);
    if path.is_absolute() {
        return Err(PullError::PathTraversal(rel.to_string()));
    }
    let mut saw_normal = false;
    for comp in path.components() {
        match comp {
            Component::Normal(seg) => {
                if seg.is_empty() || seg == "." || seg == ".." {
                    return Err(PullError::PathTraversal(rel.to_string()));
                }
                saw_normal = true;
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(PullError::PathTraversal(rel.to_string()));
            }
            Component::CurDir => {}
        }
    }
    if !saw_normal {
        return Err(PullError::PathTraversal(rel.to_string()));
    }
    Ok(())
}

pub fn safe_join_rel(root: &Path, rel: &str) -> Result<PathBuf, PullError> {
    validate_rel_path(rel)?;
    let mut joined = root.to_path_buf();
    for comp in Path::new(rel).components() {
        if let Component::Normal(seg) = comp {
            joined.push(seg);
        }
    }
    Ok(joined)
}

pub fn hf_resolve_url(
    base_url: &str,
    repo_id: &str,
    revision: &str,
    file: &str,
) -> Result<String, PullError> {
    validate_rel_path(repo_id).map_err(|_| PullError::InvalidRepoId(repo_id.to_string()))?;
    let segs: Vec<&str> = repo_id.split('/').filter(|s| !s.is_empty()).collect();
    if segs.len() != 2 {
        return Err(PullError::InvalidRepoId(repo_id.to_string()));
    }
    validate_rel_path(revision)?;
    validate_rel_path(file)?;
    let base = base_url.trim_end_matches('/');
    Ok(format!("{base}/{repo_id}/resolve/{revision}/{file}"))
}

pub fn part_path_for(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

pub fn bitmap_path_for(dest: &Path) -> PathBuf {
    let mut s = dest.as_os_str().to_os_string();
    s.push(".part.bitmap");
    PathBuf::from(s)
}

fn is_retryable_status(status: StatusCode) -> bool {
    matches!(status.as_u16(), 408 | 429 | 500 | 502 | 503 | 504)
}

fn backoff_duration(base_ms: u64, attempt: usize) -> Duration {
    let shift = (attempt as u32).min(6);
    let ms = base_ms.saturating_mul(1u64 << shift).min(15_000);
    Duration::from_millis(ms)
}

fn write_at_file(file: &File, offset: u64, data: &[u8]) -> Result<(), std::io::Error> {
    #[cfg(unix)]
    {
        file.write_all_at(data, offset)
    }
    #[cfg(not(unix))]
    {
        let mut clone = file.try_clone()?;
        clone.seek(SeekFrom::Start(offset))?;
        clone.write_all(data)
    }
}

fn parse_total_from_content_range(header_val: &str) -> Option<u64> {
    let (_, total_str) = header_val.split_once('/')?;
    let trimmed = total_str.trim();
    if trimmed == "*" {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

struct ProbeInfo {
    total_bytes: u64,
    accepts_ranges: bool,
}

async fn probe_remote(
    client: &reqwest::Client,
    url: &str,
    opts: &PullOptions,
) -> Result<ProbeInfo, PullError> {
    for attempt in 0..=opts.max_retries {
        let mut req = client.head(url);
        if let Some(tok) = &opts.bearer_token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        match req.send().await {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    let accepts_ranges = resp
                        .headers()
                        .get(ACCEPT_RANGES)
                        .and_then(|v| v.to_str().ok())
                        .map(|v| !v.eq_ignore_ascii_case("none"))
                        .unwrap_or(true);
                    if let Some(len) = resp
                        .headers()
                        .get(CONTENT_LENGTH)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.parse::<u64>().ok())
                    {
                        return Ok(ProbeInfo {
                            total_bytes: len,
                            accepts_ranges,
                        });
                    }
                    break;
                }
                if status == StatusCode::METHOD_NOT_ALLOWED || status == StatusCode::NOT_IMPLEMENTED
                {
                    break;
                }
                if is_retryable_status(status) && attempt < opts.max_retries {
                    tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                    continue;
                }
                return Err(http_status_err(status, format!("HEAD {url}")));
            }
            Err(err) => {
                if attempt < opts.max_retries {
                    tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                    continue;
                }
                return Err(PullError::Transport(err));
            }
        }
    }

    // Fallback when HEAD omits Content-Length or returns 405/501: probe bytes=0-0.
    for attempt in 0..=opts.max_retries {
        let mut req = client.get(url).header(RANGE, "bytes=0-0");
        if let Some(tok) = &opts.bearer_token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        match req.send().await {
            Ok(resp) => {
                let status = resp.status();
                if status == StatusCode::PARTIAL_CONTENT {
                    let total = resp
                        .headers()
                        .get(CONTENT_RANGE)
                        .and_then(|v| v.to_str().ok())
                        .and_then(parse_total_from_content_range)
                        .ok_or_else(|| PullError::MissingLength(url.to_string()))?;
                    return Ok(ProbeInfo {
                        total_bytes: total,
                        accepts_ranges: true,
                    });
                }
                if status == StatusCode::OK {
                    let len = resp
                        .headers()
                        .get(CONTENT_LENGTH)
                        .and_then(|v| v.to_str().ok())
                        .and_then(|s| s.parse::<u64>().ok())
                        .ok_or_else(|| PullError::MissingLength(url.to_string()))?;
                    return Ok(ProbeInfo {
                        total_bytes: len,
                        accepts_ranges: false,
                    });
                }
                if is_retryable_status(status) && attempt < opts.max_retries {
                    tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                    continue;
                }
                return Err(http_status_err(status, format!("Range probe {url}")));
            }
            Err(err) => {
                if attempt < opts.max_retries {
                    tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                    continue;
                }
                return Err(PullError::Transport(err));
            }
        }
    }
    Err(PullError::MissingLength(url.to_string()))
}

pub fn sha256_file_hex(path: &Path) -> Result<String, PullError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        // ignore: fmt::Write for String cannot fail.
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

async fn download_segment_with_retry(
    client: &reqwest::Client,
    url: &str,
    seg_idx: usize,
    start: u64,
    end: u64,
    part_file: &Arc<File>,
    opts: &PullOptions,
) -> Result<u64, PullError> {
    let expected_len = end - start + 1;
    let range_hdr = format!("bytes={start}-{end}");
    for attempt in 0..=opts.max_retries {
        let mut req = client.get(url).header(RANGE, &range_hdr);
        if let Some(tok) = &opts.bearer_token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = match req.send().await {
            Ok(r) => r,
            Err(err) => {
                if attempt < opts.max_retries {
                    tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                    continue;
                }
                return Err(PullError::Transport(err));
            }
        };

        let status = resp.status();
        if is_retryable_status(status) {
            if attempt < opts.max_retries {
                tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                continue;
            }
            return Err(http_status_err(status, format!("GET {url} {range_hdr}")));
        }
        if status != StatusCode::PARTIAL_CONTENT && status != StatusCode::OK {
            return Err(http_status_err(status, format!("GET {url} {range_hdr}")));
        }
        if status == StatusCode::OK && start > 0 {
            return Err(PullError::RangeMismatch {
                segment: seg_idx,
                detail: "server returned 200 OK instead of 206 Partial Content".into(),
            });
        }

        let mut stream = resp.bytes_stream();
        let mut cursor = start;
        let mut stream_err = None;
        while let Some(chunk_res) = stream.next().await {
            match chunk_res {
                Ok(chunk) => {
                    let chunk_len = chunk.len() as u64;
                    if cursor - start + chunk_len > expected_len {
                        return Err(PullError::RangeMismatch {
                            segment: seg_idx,
                            detail: format!("segment exceeded expected {expected_len} bytes"),
                        });
                    }
                    let file_ref = Arc::clone(part_file);
                    let write_off = cursor;
                    tokio::task::spawn_blocking(move || write_at_file(&file_ref, write_off, &chunk))
                        .await
                        .map_err(|e| PullError::Join(e.to_string()))??;
                    cursor += chunk_len;
                }
                Err(err) => {
                    stream_err = Some(err);
                    break;
                }
            }
        }
        if let Some(err) = stream_err {
            if attempt < opts.max_retries {
                tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                continue;
            }
            return Err(PullError::Transport(err));
        }

        let written = cursor - start;
        if written != expected_len {
            if attempt < opts.max_retries {
                tokio::time::sleep(backoff_duration(opts.base_backoff_ms, attempt)).await;
                continue;
            }
            return Err(PullError::RangeMismatch {
                segment: seg_idx,
                detail: format!("wrote {written} bytes, expected {expected_len}"),
            });
        }
        return Ok(written);
    }

    Err(PullError::RangeMismatch {
        segment: seg_idx,
        detail: "exhausted retry attempts".into(),
    })
}

pub async fn download_file(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    expected_sha256: Option<&str>,
    opts: &PullOptions,
) -> Result<PullOutcome, PullError> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }

    if dest.exists()
        && let Some(expected) = expected_sha256
    {
        let dest_clone = dest.to_path_buf();
        let existing_hash =
            tokio::task::spawn_blocking(move || sha256_file_hex(&dest_clone))
                .await
                .map_err(|e| PullError::Join(e.to_string()))??;
        if existing_hash.eq_ignore_ascii_case(expected) {
            let meta = fs::metadata(dest)?;
            return Ok(PullOutcome {
                dest_path: dest.to_path_buf(),
                total_bytes: meta.len(),
                bytes_downloaded: 0,
                segments_total: 0,
                segments_resumed: 0,
                sha256_hex: existing_hash,
            });
        }
    }

    let probe = probe_remote(client, url, opts).await?;
    let total_bytes = probe.total_bytes;
    let seg_size = opts.segment_bytes.max(1);
    let num_segments = if total_bytes == 0 {
        0
    } else {
        total_bytes.div_ceil(seg_size) as usize
    };

    let part_path = part_path_for(dest);
    let bitmap_path = bitmap_path_for(dest);

    let (part_file, bitmap_file, bitmap_state) = {
        let part_p = part_path.clone();
        let bmap_p = bitmap_path.clone();
        tokio::task::spawn_blocking(move || -> Result<(File, File, Vec<u8>), PullError> {
            let valid_resume = part_p.exists()
                && bmap_p.exists()
                && fs::metadata(&part_p).map(|m| m.len()).unwrap_or(u64::MAX) == total_bytes
                && fs::metadata(&bmap_p).map(|m| m.len()).unwrap_or(u64::MAX)
                    == num_segments as u64;

            let pf = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(!valid_resume)
                .open(&part_p)?;
            pf.set_len(total_bytes)?;

            let mut bf = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(!valid_resume)
                .open(&bmap_p)?;

            let mut state = vec![0u8; num_segments];
            if valid_resume && num_segments > 0 {
                bf.seek(SeekFrom::Start(0))?;
                bf.read_exact(&mut state)?;
                for b in &mut state {
                    if *b != 1 {
                        *b = 0;
                    }
                }
            } else {
                bf.set_len(num_segments as u64)?;
                if num_segments > 0 {
                    bf.seek(SeekFrom::Start(0))?;
                    bf.write_all(&state)?;
                    bf.sync_data()?;
                }
            }
            Ok((pf, bf, state))
        })
        .await
        .map_err(|e| PullError::Join(e.to_string()))??
    };

    let part_arc = Arc::new(part_file);
    let bmap_arc = Arc::new(bitmap_file);
    let segments_resumed = bitmap_state.iter().filter(|&&b| b == 1).count();
    let mut bytes_downloaded = 0u64;

    if total_bytes > 0 {
        if !probe.accepts_ranges {
            // Single-stream fallback when the upstream rejects Range requests.
            let mut req = client.get(url);
            if let Some(tok) = &opts.bearer_token {
                req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
            }
            let resp = req.send().await?;
            if !resp.status().is_success() {
                return Err(http_status_err(resp.status(), format!("GET {url}")));
            }
            let mut stream = resp.bytes_stream();
            let mut offset = 0u64;
            while let Some(chunk) = stream.next().await {
                let chunk = chunk?;
                let len = chunk.len() as u64;
                let pf = Arc::clone(&part_arc);
                tokio::task::spawn_blocking(move || write_at_file(&pf, offset, &chunk))
                    .await
                    .map_err(|e| PullError::Join(e.to_string()))??;
                offset += len;
            }
            if offset != total_bytes {
                return Err(PullError::RangeMismatch {
                    segment: 0,
                    detail: format!("full stream wrote {offset} != {total_bytes}"),
                });
            }
            bytes_downloaded = offset;
        } else {
            let sem = Arc::new(Semaphore::new(opts.concurrency.max(1)));
            let mut handles = Vec::new();
            for (seg_idx, &done) in bitmap_state.iter().enumerate() {
                if done == 1 {
                    continue;
                }
                let start = (seg_idx as u64) * seg_size;
                let end = (start + seg_size - 1).min(total_bytes - 1);
                let permit = sem
                    .clone()
                    .acquire_owned()
                    .await
                    .map_err(|e| PullError::Join(e.to_string()))?;
                let client_c = client.clone();
                let url_c = url.to_string();
                let part_c = Arc::clone(&part_arc);
                let bmap_c = Arc::clone(&bmap_arc);
                let opts_c = opts.clone();

                handles.push(tokio::spawn(async move {
                    let _permit = permit;
                    let written = download_segment_with_retry(
                        &client_c, &url_c, seg_idx, start, end, &part_c, &opts_c,
                    )
                    .await?;
                    tokio::task::spawn_blocking(move || -> Result<(), PullError> {
                        write_at_file(&bmap_c, seg_idx as u64, &[1u8])?;
                        Ok(())
                    })
                    .await
                    .map_err(|e| PullError::Join(e.to_string()))??;
                    Ok::<u64, PullError>(written)
                }));
            }
            for h in handles {
                let n = h.await.map_err(|e| PullError::Join(e.to_string()))??;
                bytes_downloaded += n;
            }
        }
    }

    drop(part_arc);
    drop(bmap_arc);

    let part_for_hash = part_path.clone();
    let actual_sha = tokio::task::spawn_blocking(move || sha256_file_hex(&part_for_hash))
        .await
        .map_err(|e| PullError::Join(e.to_string()))??;

    if let Some(expected) = expected_sha256
        && !actual_sha.eq_ignore_ascii_case(expected)
    {
        let _ = fs::remove_file(&part_path); // ignore: best-effort cleanup of mismatched .part file.
        let _ = fs::remove_file(&bitmap_path); // ignore: best-effort cleanup of mismatched bitmap.
        return Err(PullError::Sha256Mismatch {
            expected: expected.to_string(),
            actual: actual_sha,
        });
    }

    let part_final = part_path.clone();
    let dest_final = dest.to_path_buf();
    let bmap_final = bitmap_path.clone();
    tokio::task::spawn_blocking(move || -> Result<(), PullError> {
        let f = OpenOptions::new().read(true).open(&part_final)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&part_final, &dest_final)?;
        if bmap_final.exists() {
            let _ = fs::remove_file(&bmap_final); // ignore: final file is already atomically renamed.
        }
        Ok(())
    })
    .await
    .map_err(|e| PullError::Join(e.to_string()))??;

    Ok(PullOutcome {
        dest_path: dest.to_path_buf(),
        total_bytes,
        bytes_downloaded,
        segments_total: num_segments,
        segments_resumed,
        sha256_hex: actual_sha,
    })
}

async fn fetch_tree_page(
    client: &reqwest::Client,
    url: &str,
    bearer_token: Option<&str>,
) -> Result<(StatusCode, Option<String>, Option<Vec<HfTreeEntry>>), PullError> {
    let mut req = client.get(url);
    if let Some(tok) = bearer_token {
        req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
    }
    let resp = req.send().await?;
    let status = resp.status();
    let commit = resp
        .headers()
        .get("x-repo-commit")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && validate_rel_path(s).is_ok());
    if !status.is_success() {
        return Ok((status, commit, None));
    }
    let items: Vec<HfTreeEntry> = resp.json().await?;
    Ok((status, commit, Some(items)))
}

pub async fn list_hf_repo_tree(
    client: &reqwest::Client,
    base_url: &str,
    repo_id: &str,
    revision: &str,
    bearer_token: Option<&str>,
) -> Result<(Vec<HfTreeEntry>, Option<String>), PullError> {
    validate_rel_path(repo_id).map_err(|_| PullError::InvalidRepoId(repo_id.to_string()))?;
    validate_rel_path(revision)?;
    let base = base_url.trim_end_matches('/');

    let rec_url = format!("{base}/api/models/{repo_id}/tree/{revision}?recursive=true");
    let (status, mut commit, items_opt) = fetch_tree_page(client, &rec_url, bearer_token).await?;
    let items = if let Some(items) = items_opt {
        items
    } else if matches!(status.as_u16(), 400 | 404 | 422 | 501) {
        let plain_url = format!("{base}/api/models/{repo_id}/tree/{revision}");
        let (p_status, p_commit, p_items_opt) =
            fetch_tree_page(client, &plain_url, bearer_token).await?;
        if commit.is_none() {
            commit = p_commit;
        }
        let Some(p_items) = p_items_opt else {
            return Err(http_status_err(p_status, format!("list tree {plain_url}")));
        };
        p_items
    } else {
        return Err(http_status_err(status, format!("list tree {rec_url}")));
    };

    let mut files = Vec::new();
    let mut dirs = VecDeque::new();
    for item in items {
        if item.kind == "file" {
            validate_rel_path(&item.path)?;
            files.push(item);
        } else if item.kind == "directory" && validate_rel_path(&item.path).is_ok() {
            dirs.push_back((item.path, 1usize));
        }
    }

    // Bounded walk only when a non-recursive server returned top-level directory entries.
    let mut visited = 0usize;
    while let Some((dir_path, depth)) = dirs.pop_front() {
        if depth > 4 || visited >= 64 {
            break;
        }
        visited += 1;
        let sub_url = format!("{base}/api/models/{repo_id}/tree/{revision}/{dir_path}");
        let (_, _, sub_opt) = fetch_tree_page(client, &sub_url, bearer_token).await?;
        let Some(sub_items) = sub_opt else {
            continue;
        };
        for item in sub_items {
            if item.kind == "file" {
                validate_rel_path(&item.path)?;
                files.push(item);
            } else if item.kind == "directory" && validate_rel_path(&item.path).is_ok() {
                dirs.push_back((item.path, depth + 1));
            }
        }
    }

    Ok((files, commit))
}

pub async fn list_hf_repo_files(
    client: &reqwest::Client,
    base_url: &str,
    repo_id: &str,
    revision: &str,
    bearer_token: Option<&str>,
) -> Result<Vec<String>, PullError> {
    let (entries, _) =
        list_hf_repo_tree(client, base_url, repo_id, revision, bearer_token).await?;
    Ok(entries.into_iter().map(|e| e.path).collect())
}

pub async fn pull_hf_files(
    repo_id: &str,
    revision: &str,
    files: &[String],
    out_dir: &Path,
    opts: &PullOptions,
) -> Result<Vec<PullOutcome>, PullError> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .build()?;

    let target_files = if files.is_empty() {
        list_hf_repo_files(
            &client,
            &opts.base_url,
            repo_id,
            revision,
            opts.bearer_token.as_deref(),
        )
        .await?
    } else {
        files.to_vec()
    };

    let mut outcomes = Vec::with_capacity(target_files.len());
    for rel in &target_files {
        let dest = safe_join_rel(out_dir, rel)?;
        let url = hf_resolve_url(&opts.base_url, repo_id, revision, rel)?;
        let res = download_file(&client, &url, &dest, None, opts).await?;
        outcomes.push(res);
    }
    Ok(outcomes)
}

fn split_gguf_parts(path: &str) -> Option<(&str, u32, u32)> {
    if path.len() < 5 || !path[path.len() - 5..].eq_ignore_ascii_case(".gguf") {
        return None;
    }
    let stem = &path[..path.len() - 5];
    let (before_of, total_s) = stem.rsplit_once("-of-")?;
    if total_s.is_empty() || !total_s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (prefix, idx_s) = before_of.rsplit_once('-')?;
    if idx_s.is_empty() || !idx_s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let idx = idx_s.parse::<u32>().ok()?;
    let total = total_s.parse::<u32>().ok()?;
    Some((prefix, idx, total))
}

fn expand_gguf_shards(chosen: &HfTreeEntry, files: &[&HfTreeEntry]) -> Vec<HfTreeEntry> {
    let Some((prefix, _, total)) = split_gguf_parts(&chosen.path) else {
        return vec![chosen.clone()];
    };
    let mut shards: Vec<(u32, HfTreeEntry)> = files
        .iter()
        .filter_map(|e| {
            let (p, idx, tot) = split_gguf_parts(&e.path)?;
            (p == prefix && tot == total).then(|| (idx, (*e).clone()))
        })
        .collect();
    shards.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.path.cmp(&b.1.path)));
    if shards.is_empty() {
        vec![chosen.clone()]
    } else {
        shards.into_iter().map(|(_, e)| e).collect()
    }
}

fn matches_quant_boundary(path_lower: &str, qtag_lower: &str) -> bool {
    if qtag_lower.is_empty() {
        return false;
    }
    let is_sep = |b: u8| matches!(b, b'-' | b'_' | b'.' | b'/');
    let bytes = path_lower.as_bytes();
    let q_bytes = qtag_lower.as_bytes();
    if bytes.len() < q_bytes.len() {
        return false;
    }
    for start in 0..=bytes.len() - q_bytes.len() {
        if &bytes[start..start + q_bytes.len()] != q_bytes {
            continue;
        }
        let left_ok = start == 0 || is_sep(bytes[start - 1]);
        let end = start + q_bytes.len();
        let right_ok = end == bytes.len() || is_sep(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

fn is_skipped_path(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    for comp in Path::new(&lower).components() {
        if let Component::Normal(seg) = comp {
            let s = seg.to_string_lossy();
            if matches!(s.as_ref(), "original" | ".git" | "__pycache__" | "flax" | "onnx") {
                return true;
            }
        }
    }
    [
        ".bin", ".pt", ".pth", ".onnx", ".h5", ".tflite", ".ot", ".msgpack", ".ckpt", ".pkl",
        ".tar", ".zip", ".npz", ".npy", ".pb",
    ]
    .iter()
    .any(|ext| lower.ends_with(ext))
}

fn is_metadata_or_template_file(path: &str) -> bool {
    if is_skipped_path(path) {
        return false;
    }
    let lower = path.to_ascii_lowercase();
    let base = Path::new(&lower)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    matches!(
        base,
        "config.json"
            | "generation_config.json"
            | "tokenizer.json"
            | "tokenizer_config.json"
            | "special_tokens_map.json"
            | "added_tokens.json"
            | "vocab.json"
            | "merges.txt"
            | "tokenizer.model"
            | "spiece.model"
            | "chat_template.jinja"
            | "chat_template.json"
            | "preprocessor_config.json"
    ) || lower.ends_with(".jinja")
        || lower.ends_with(".safetensors.index.json")
        || lower == "dflash2/config.json"
        || lower == "tokenizer-compat/tokenizer.json"
        || lower == "tokenizer-compat/tokenizer_config.json"
}

fn is_mmproj_path(path: &str) -> bool {
    let base = Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    base.to_ascii_lowercase().contains("mmproj")
}

fn format_available_quants(ggufs: &[&HfTreeEntry]) -> Vec<String> {
    let mut labels = BTreeSet::new();
    for entry in ggufs {
        let label = if let Some((prefix, _, _)) = split_gguf_parts(&entry.path) {
            prefix.to_string()
        } else {
            entry
                .path
                .strip_suffix(".gguf")
                .or_else(|| entry.path.strip_suffix(".GGUF"))
                .unwrap_or(&entry.path)
                .to_string()
        };
        labels.insert(label);
    }
    labels.into_iter().collect()
}

pub fn select_repo_files(
    files: &[HfTreeEntry],
    spec: &HfModelSpec,
) -> Result<Vec<HfTreeEntry>, PullError> {
    let mut valid_files: Vec<&HfTreeEntry> = files
        .iter()
        .filter(|e| e.kind == "file" && validate_rel_path(&e.path).is_ok())
        .collect();
    valid_files.sort_by(|a, b| a.path.cmp(&b.path));

    if let Some(fname) = &spec.filename {
        let matched = valid_files.iter().copied().find(|e| e.path == *fname).or_else(|| {
            if fname.contains('/') {
                None
            } else {
                valid_files.iter().copied().find(|e| {
                    Path::new(&e.path)
                        .file_name()
                        .and_then(|s| s.to_str())
                        == Some(fname.as_str())
                })
            }
        });
        let Some(entry) = matched else {
            return Err(PullError::NoMatchingFiles(format!(
                "file {fname:?} not found in {}",
                spec.repo_id
            )));
        };
        return Ok(expand_gguf_shards(entry, &valid_files));
    }

    let mut ggufs: Vec<&HfTreeEntry> = valid_files
        .iter()
        .copied()
        .filter(|e| !is_skipped_path(&e.path) && e.path.to_ascii_lowercase().ends_with(".gguf"))
        .collect();

    if let Some(qtag) = &spec.quant_tag {
        let q_lower = qtag.to_ascii_lowercase();
        let want_mmproj = q_lower.contains("mmproj");
        let candidates: Vec<&HfTreeEntry> = ggufs
            .iter()
            .copied()
            .filter(|e| want_mmproj || !is_mmproj_path(&e.path))
            .collect();
        let chosen = candidates
            .iter()
            .copied()
            .find(|e| matches_quant_boundary(&e.path.to_ascii_lowercase(), &q_lower))
            .or_else(|| {
                candidates
                    .iter()
                    .copied()
                    .find(|e| e.path.to_ascii_lowercase().contains(&q_lower))
            });
        let Some(entry) = chosen else {
            let avail = format_available_quants(&candidates);
            return Err(PullError::NoMatchingFiles(format!(
                "no GGUF matching quant {qtag:?} in {}; available: [{}]",
                spec.repo_id,
                avail.join(", ")
            )));
        };
        return Ok(expand_gguf_shards(entry, &valid_files));
    }

    let safetensors: Vec<&HfTreeEntry> = valid_files
        .iter()
        .copied()
        .filter(|e| {
            !is_skipped_path(&e.path) && e.path.to_ascii_lowercase().ends_with(".safetensors")
        })
        .collect();
    let st_indices: Vec<&HfTreeEntry> = valid_files
        .iter()
        .copied()
        .filter(|e| {
            !is_skipped_path(&e.path)
                && e.path.to_ascii_lowercase().ends_with(".safetensors.index.json")
        })
        .collect();

    if !safetensors.is_empty() || !st_indices.is_empty() {
        let mut selected: Vec<HfTreeEntry> = valid_files
            .iter()
            .copied()
            .filter(|e| {
                if is_skipped_path(&e.path) {
                    return false;
                }
                let lower = e.path.to_ascii_lowercase();
                lower.ends_with(".safetensors") || is_metadata_or_template_file(&e.path)
            })
            .cloned()
            .collect();
        if selected.is_empty() {
            return Err(PullError::NoMatchingFiles(format!(
                "no safetensors or config files found in {}",
                spec.repo_id
            )));
        }
        selected.sort_by(|a, b| a.path.cmp(&b.path));
        return Ok(selected);
    }

    if !ggufs.is_empty() {
        let non_mmproj: Vec<&HfTreeEntry> = ggufs
            .iter()
            .copied()
            .filter(|e| !is_mmproj_path(&e.path))
            .collect();
        if !non_mmproj.is_empty() {
            ggufs = non_mmproj;
        }
        let chosen = ggufs
            .iter()
            .copied()
            .find(|e| matches_quant_boundary(&e.path.to_ascii_lowercase(), "q4_k_m"))
            .or_else(|| {
                ggufs
                    .iter()
                    .copied()
                    .find(|e| matches_quant_boundary(&e.path.to_ascii_lowercase(), "q8_0"))
            })
            .unwrap_or(ggufs[0]);
        return Ok(expand_gguf_shards(chosen, &valid_files));
    }

    Err(PullError::NoMatchingFiles(format!(
        "no safetensors or gguf model weights found in {}",
        spec.repo_id
    )))
}

fn hf_repo_cache_dir(cache_dir: &Path, repo_id: &str) -> Result<PathBuf, PullError> {
    validate_rel_path(repo_id).map_err(|_| PullError::InvalidRepoId(repo_id.to_string()))?;
    let segs: Vec<&str> = repo_id.split('/').filter(|s| !s.is_empty()).collect();
    if segs.len() != 2 {
        return Err(PullError::InvalidRepoId(repo_id.to_string()));
    }
    Ok(cache_dir.join(format!("models--{}--{}", segs[0], segs[1])))
}

fn find_cached_snapshot(repo_cache: &Path, revision: &str) -> Option<PathBuf> {
    let ref_path = safe_join_rel(&repo_cache.join("refs"), revision).ok()?;
    if ref_path.is_file()
        && let Ok(raw) = fs::read_to_string(&ref_path)
    {
        let snap_id = raw.trim();
        if !snap_id.is_empty()
            && validate_rel_path(snap_id).is_ok()
            && let Ok(snap_dir) = safe_join_rel(&repo_cache.join("snapshots"), snap_id)
            && snap_dir.is_dir()
        {
            return Some(snap_dir);
        }
    }
    if validate_rel_path(revision).is_ok()
        && let Ok(direct) = safe_join_rel(&repo_cache.join("snapshots"), revision)
        && direct.is_dir()
    {
        return Some(direct);
    }
    None
}

fn collect_snapshot_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.is_file() {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

fn gguf_split_complete(first_gguf: &Path) -> bool {
    let Some(name) = first_gguf.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let Some((prefix, _, total)) = split_gguf_parts(name) else {
        return true;
    };
    let Some(parent) = first_gguf.parent() else {
        return false;
    };
    (1..=total).all(|idx| {
        let shard = parent.join(format!("{prefix}-{idx:05}-of-{total:05}.gguf"));
        shard.is_file()
            && !part_path_for(&shard).exists()
            && !bitmap_path_for(&shard).exists()
    })
}

fn safetensors_index_complete(index_path: &Path) -> bool {
    let Ok(raw) = fs::read_to_string(index_path) else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    let Some(wm) = val.get("weight_map").and_then(|v| v.as_object()) else {
        return false;
    };
    let Some(base_dir) = index_path.parent() else {
        return false;
    };
    let mut seen = BTreeSet::new();
    for shard_val in wm.values() {
        let Some(rel) = shard_val.as_str() else {
            return false;
        };
        if !seen.insert(rel) {
            continue;
        }
        let Ok(p) = safe_join_rel(base_dir, rel) else {
            return false;
        };
        if !p.is_file() || part_path_for(&p).exists() || bitmap_path_for(&p).exists() {
            return false;
        }
    }
    !seen.is_empty()
}

fn snapshot_satisfies_spec(snapshot_dir: &Path, spec: &HfModelSpec) -> bool {
    let files = collect_snapshot_files(snapshot_dir);
    if files.is_empty() {
        return false;
    }
    let no_part = |p: &Path| !part_path_for(p).exists() && !bitmap_path_for(p).exists();

    if let Some(fname) = &spec.filename {
        if let Ok(exact) = safe_join_rel(snapshot_dir, fname)
            && exact.is_file()
            && no_part(&exact)
        {
            return gguf_split_complete(&exact);
        }
        return false;
    }

    if let Some(qtag) = &spec.quant_tag {
        let q_lower = qtag.to_ascii_lowercase();
        let mut matched: Vec<&Path> = files
            .iter()
            .filter_map(|p| {
                let rel = p.strip_prefix(snapshot_dir).ok()?.to_string_lossy();
                let lower = rel.to_ascii_lowercase();
                if lower.ends_with(".gguf")
                    && (matches_quant_boundary(&lower, &q_lower) || lower.contains(&q_lower))
                    && no_part(p)
                {
                    Some(p.as_path())
                } else {
                    None
                }
            })
            .collect();
        matched.sort();
        return matched.first().is_some_and(|p| gguf_split_complete(p));
    }

    if let Some(idx_path) = files.iter().find(|p| {
        p.file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.to_ascii_lowercase().ends_with(".safetensors.index.json"))
    }) {
        return safetensors_index_complete(idx_path);
    }

    let has_safetensors = files.iter().any(|p| {
        p.extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
            && no_part(p)
    });
    if has_safetensors {
        return true;
    }

    let mut ggufs: Vec<&Path> = files
        .iter()
        .filter_map(|p| {
            let ext = p.extension().and_then(|s| s.to_str())?;
            (ext.eq_ignore_ascii_case("gguf") && no_part(p)).then_some(p.as_path())
        })
        .collect();
    ggufs.sort();
    ggufs.first().is_some_and(|p| gguf_split_complete(p))
}

fn snapshot_has_metadata(snapshot_dir: &Path, spec: &HfModelSpec) -> bool {
    let files = collect_snapshot_files(snapshot_dir);
    if files.is_empty() {
        return false;
    }
    if snapshot_dir.join("config.json").is_file() {
        return true;
    }
    files.iter().any(|p| {
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if let Some(qtag) = &spec.quant_tag {
            let q = qtag.to_ascii_lowercase();
            (name.ends_with(".gguf") || name.ends_with(".gguf.header")) && name.contains(&q)
        } else {
            name.ends_with(".gguf") || name.ends_with(".gguf.header")
        }
    })
}

fn write_ref_file(repo_cache: &Path, revision: &str, snapshot_id: &str) -> Result<(), PullError> {
    let ref_path = safe_join_rel(&repo_cache.join("refs"), revision)?;
    if let Some(parent) = ref_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&ref_path, format!("{snapshot_id}\n"))?;
    Ok(())
}

pub async fn resolve_and_pull_hf(
    spec: &HfModelSpec,
    opts: &ResolveHfOptions,
) -> Result<PathBuf, PullError> {
    if let Some(fname) = &spec.filename {
        validate_rel_path(fname)?;
    }
    validate_rel_path(&spec.revision)?;
    let repo_cache = hf_repo_cache_dir(&opts.cache_dir, &spec.repo_id)?;

    if !opts.refresh
        && let Some(cached) = find_cached_snapshot(&repo_cache, &spec.revision)
        && snapshot_satisfies_spec(&cached, spec)
    {
        return Ok(cached);
    }

    if opts.offline {
        return Err(PullError::Offline(format!(
            "{} (revision {}) is not in cache {}",
            spec.repo_id,
            spec.revision,
            opts.cache_dir.display()
        )));
    }

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .build()?;
    let (entries, commit) = list_hf_repo_tree(
        &client,
        &opts.pull.base_url,
        &spec.repo_id,
        &spec.revision,
        opts.pull.bearer_token.as_deref(),
    )
    .await?;

    let snapshot_id = commit.unwrap_or_else(|| spec.revision.clone());
    validate_rel_path(&snapshot_id)?;
    let snapshot_dir = safe_join_rel(&repo_cache.join("snapshots"), &snapshot_id)?;
    let selected = select_repo_files(&entries, spec)?;
    let existed_before = snapshot_dir.exists();
    fs::create_dir_all(&snapshot_dir)?;

    let pull_res: Result<(), PullError> = async {
        for entry in &selected {
            let dest = safe_join_rel(&snapshot_dir, &entry.path)?;
            let expected_sha = entry.lfs.as_ref().map(|l| l.oid.as_str());
            if !opts.refresh
                && expected_sha.is_none()
                && dest.is_file()
                && entry
                    .size
                    .is_none_or(|sz| fs::metadata(&dest).map(|m| m.len() == sz).unwrap_or(false))
            {
                continue;
            }
            let url =
                hf_resolve_url(&opts.pull.base_url, &spec.repo_id, &spec.revision, &entry.path)?;
            download_file(&client, &url, &dest, expected_sha, &opts.pull).await?;

            if entry.path.to_ascii_lowercase().ends_with(".gguf") {
                let hdr_path = PathBuf::from(format!("{}.header", dest.display()));
                if hdr_path.exists() {
                    let _ = fs::remove_file(&hdr_path); // ignore: full gguf replaces metadata header stub.
                }
            }
        }
        Ok(())
    }
    .await;

    if let Err(err) = pull_res {
        if !existed_before && collect_snapshot_files(&snapshot_dir).is_empty() {
            let _ = fs::remove_dir_all(&snapshot_dir); // ignore: remove empty snapshot dir after failed pull.
            if repo_cache
                .join("snapshots")
                .read_dir()
                .map(|mut rd| rd.next().is_none())
                .unwrap_or(false)
                && !repo_cache.join("refs").exists()
            {
                let _ = fs::remove_dir_all(&repo_cache); // ignore: remove empty repo cache after failed pull.
            }
        }
        return Err(err);
    }

    write_ref_file(&repo_cache, &spec.revision, &snapshot_id)?;
    Ok(snapshot_dir)
}

fn gguf_scalar_skip(cur: &[u8], pos: &mut usize, ty: u32) -> Result<Option<u32>, PullError> {
    let need = |p: usize, n: usize, buf: &[u8]| -> Result<(), PullError> {
        if p.checked_add(n).is_none_or(|e| e > buf.len()) {
            return Err(PullError::RangeMismatch {
                segment: 0,
                detail: "truncated gguf header".into(),
            });
        }
        Ok(())
    };
    match ty {
        0 | 1 | 7 => {
            need(*pos, 1, cur)?;
            *pos += 1;
            Ok(None)
        }
        2 | 3 => {
            need(*pos, 2, cur)?;
            *pos += 2;
            Ok(None)
        }
        4 => {
            need(*pos, 4, cur)?;
            let v = u32::from_le_bytes(cur[*pos..*pos + 4].try_into().unwrap());
            *pos += 4;
            Ok(Some(v))
        }
        5 | 6 => {
            need(*pos, 4, cur)?;
            *pos += 4;
            Ok(None)
        }
        8 => {
            need(*pos, 8, cur)?;
            let len = u64::from_le_bytes(cur[*pos..*pos + 8].try_into().unwrap()) as usize;
            *pos += 8;
            need(*pos, len, cur)?;
            *pos += len;
            Ok(None)
        }
        10..=12 => {
            need(*pos, 8, cur)?;
            *pos += 8;
            Ok(None)
        }
        9 => {
            need(*pos, 12, cur)?;
            let elem_ty = u32::from_le_bytes(cur[*pos..*pos + 4].try_into().unwrap());
            let count = u64::from_le_bytes(cur[*pos + 4..*pos + 12].try_into().unwrap()) as usize;
            *pos += 12;
            for _ in 0..count {
                gguf_scalar_skip(cur, pos, elem_ty)?;
            }
            Ok(None)
        }
        other => Err(PullError::InvalidSpec(format!(
            "unsupported GGUF KV type {other}"
        ))),
    }
}

fn inspect_gguf_kv_end(buf: &[u8]) -> Result<Option<(usize, usize)>, PullError> {
    if buf.len() < 24 {
        return Ok(None);
    }
    let magic = u32::from_le_bytes(buf[0..4].try_into().unwrap());
    if magic != 0x4655_4747 {
        return Err(PullError::InvalidSpec(format!(
            "bad GGUF magic 0x{magic:08x}"
        )));
    }
    let version = u32::from_le_bytes(buf[4..8].try_into().unwrap());
    if version != 2 && version != 3 {
        return Err(PullError::InvalidSpec(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let kv_count = u64::from_le_bytes(buf[16..24].try_into().unwrap()) as usize;
    let mut pos = 24usize;
    let mut alignment = 32usize;

    for _ in 0..kv_count {
        if pos + 8 > buf.len() {
            return Ok(None);
        }
        let klen = u64::from_le_bytes(buf[pos..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if pos.checked_add(klen + 4).is_none_or(|e| e > buf.len()) {
            return Ok(None);
        }
        let key = &buf[pos..pos + klen];
        pos += klen;
        let val_ty = u32::from_le_bytes(buf[pos..pos + 4].try_into().unwrap());
        pos += 4;
        match gguf_scalar_skip(buf, &mut pos, val_ty) {
            Ok(maybe_u32) => {
                if key == b"general.alignment"
                    && let Some(a) = maybe_u32
                    && a.is_power_of_two()
                {
                    alignment = (a as usize).clamp(32, 1 << 20);
                }
            }
            Err(PullError::RangeMismatch { .. }) => return Ok(None),
            Err(e) => return Err(e),
        }
    }

    Ok(Some((pos, alignment)))
}

async fn fetch_gguf_header_file(
    client: &reqwest::Client,
    url: &str,
    header_dest: &Path,
    opts: &PullOptions,
) -> Result<(), PullError> {
    if let Some(parent) = header_dest.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut buf = Vec::<u8>::new();
    let mut offset = 0u64;
    let mut parsed_kv: Option<(usize, usize)> = None;

    while parsed_kv.is_none() && buf.len() < GGUF_HEADER_MAX_BYTES {
        let end = offset + GGUF_HEADER_CHUNK_BYTES - 1;
        let range_hdr = format!("bytes={offset}-{end}");
        let mut req = client.get(url).header(RANGE, &range_hdr);
        if let Some(tok) = &opts.bearer_token {
            req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
        }
        let resp = req.send().await?;
        let status = resp.status();
        if status != StatusCode::PARTIAL_CONTENT && status != StatusCode::OK {
            return Err(http_status_err(status, format!("GET header {url}")));
        }
        let total_opt = resp
            .headers()
            .get(CONTENT_RANGE)
            .and_then(|v| v.to_str().ok())
            .and_then(parse_total_from_content_range);

        let mut stream = resp.bytes_stream();
        while let Some(chunk_res) = stream.next().await {
            let chunk = chunk_res?;
            let take = chunk.len().min(GGUF_HEADER_MAX_BYTES - buf.len());
            buf.extend_from_slice(&chunk[..take]);
            if let Some(found) = inspect_gguf_kv_end(&buf)? {
                parsed_kv = Some(found);
                break;
            }
            if buf.len() >= GGUF_HEADER_MAX_BYTES {
                break;
            }
        }

        if parsed_kv.is_some() || status == StatusCode::OK {
            break;
        }
        offset = buf.len() as u64;
        if let Some(total) = total_opt
            && offset >= total
        {
            break;
        }
    }

    let Some((kv_end, alignment)) = parsed_kv else {
        return Err(PullError::RangeMismatch {
            segment: 0,
            detail: format!("could not locate complete GGUF KV header within {url}"),
        });
    };

    // Emit a zero-tensor GGUF header file so GgufArchive::open reads KV metadata cleanly without tensor blobs.
    let aligned = kv_end.div_ceil(alignment) * alignment;
    let mut out = Vec::with_capacity(aligned);
    out.extend_from_slice(&buf[..kv_end]);
    out[8..16].copy_from_slice(&0u64.to_le_bytes());
    out.resize(aligned, 0);
    fs::write(header_dest, out)?;
    Ok(())
}

pub async fn fetch_hf_metadata_only(
    spec: &HfModelSpec,
    opts: &ResolveHfOptions,
) -> Result<PathBuf, PullError> {
    if let Some(fname) = &spec.filename {
        validate_rel_path(fname)?;
    }
    validate_rel_path(&spec.revision)?;
    let repo_cache = hf_repo_cache_dir(&opts.cache_dir, &spec.repo_id)?;

    if !opts.refresh
        && let Some(cached) = find_cached_snapshot(&repo_cache, &spec.revision)
        && snapshot_has_metadata(&cached, spec)
    {
        return Ok(cached);
    }

    if opts.offline {
        return Err(PullError::Offline(format!(
            "{} (revision {}) metadata is not in cache {}",
            spec.repo_id,
            spec.revision,
            opts.cache_dir.display()
        )));
    }

    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .build()?;
    let (entries, commit) = list_hf_repo_tree(
        &client,
        &opts.pull.base_url,
        &spec.repo_id,
        &spec.revision,
        opts.pull.bearer_token.as_deref(),
    )
    .await?;

    let snapshot_id = commit.unwrap_or_else(|| spec.revision.clone());
    validate_rel_path(&snapshot_id)?;
    let snapshot_dir = safe_join_rel(&repo_cache.join("snapshots"), &snapshot_id)?;
    let selected = select_repo_files(&entries, spec)?;
    fs::create_dir_all(&snapshot_dir)?;

    let meta_entries: Vec<&HfTreeEntry> = entries
        .iter()
        .filter(|e| e.kind == "file" && is_metadata_or_template_file(&e.path))
        .collect();
    for entry in &meta_entries {
        let dest = safe_join_rel(&snapshot_dir, &entry.path)?;
        if !opts.refresh && dest.is_file() {
            continue;
        }
        let url = hf_resolve_url(&opts.pull.base_url, &spec.repo_id, &spec.revision, &entry.path)?;
        download_file(
            &client,
            &url,
            &dest,
            entry.lfs.as_ref().map(|l| l.oid.as_str()),
            &opts.pull,
        )
        .await?;
    }

    if !snapshot_dir.join("config.json").is_file()
        && let Some(gguf_entry) = selected
            .iter()
            .find(|e| e.path.to_ascii_lowercase().ends_with(".gguf"))
    {
        let gguf_dest = safe_join_rel(&snapshot_dir, &gguf_entry.path)?;
        let hdr_dest = PathBuf::from(format!("{}.header", gguf_dest.display()));
        if opts.refresh || (!gguf_dest.is_file() && !hdr_dest.is_file()) {
            let url = hf_resolve_url(
                &opts.pull.base_url,
                &spec.repo_id,
                &spec.revision,
                &gguf_entry.path,
            )?;
            fetch_gguf_header_file(&client, &url, &hdr_dest, &opts.pull).await?;
        }
    }

    write_ref_file(&repo_cache, &spec.revision, &snapshot_id)?;
    Ok(snapshot_dir)
}

pub fn list_cached_models(cache_dir: &Path) -> Result<Vec<CachedModelEntry>, PullError> {
    if !cache_dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for entry in fs::read_dir(cache_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(rest) = name.strip_prefix("models--") else {
            continue;
        };
        let Some((org, repo)) = rest.split_once("--") else {
            continue;
        };
        if org.is_empty() || repo.is_empty() {
            continue;
        }
        let repo_id = format!("{org}/{repo}");

        let mut snap_to_refs: HashMap<String, Vec<String>> = HashMap::new();
        let refs_dir = path.join("refs");
        if refs_dir.is_dir() {
            for rfile in collect_snapshot_files(&refs_dir) {
                if let Ok(rel) = rfile.strip_prefix(&refs_dir)
                    && let Ok(snap) = fs::read_to_string(&rfile)
                {
                    let snap_id = snap.trim().to_string();
                    if !snap_id.is_empty() {
                        snap_to_refs
                            .entry(snap_id)
                            .or_default()
                            .push(rel.to_string_lossy().into_owned());
                    }
                }
            }
        }

        let snaps_dir = path.join("snapshots");
        if !snaps_dir.is_dir() {
            continue;
        }
        for s_entry in fs::read_dir(&snaps_dir)? {
            let s_entry = s_entry?;
            let s_path = s_entry.path();
            if !s_path.is_dir() {
                continue;
            }
            let Some(snap_id) = s_path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let files = collect_snapshot_files(&s_path);
            let mut total_bytes = 0u64;
            for f in &files {
                if let Ok(meta) = fs::metadata(f) {
                    total_bytes = total_bytes.saturating_add(meta.len());
                }
            }
            let revision = snap_to_refs
                .get_mut(snap_id)
                .and_then(|v| {
                    v.sort();
                    if v.iter().any(|r| r == "main") {
                        Some("main".to_string())
                    } else {
                        v.first().cloned()
                    }
                })
                .unwrap_or_else(|| snap_id.to_string());

            out.push(CachedModelEntry {
                repo_id: repo_id.clone(),
                revision,
                snapshot_path: s_path,
                total_bytes,
                files: files.len(),
            });
        }
    }
    out.sort_by(|a, b| {
        a.repo_id
            .cmp(&b.repo_id)
            .then_with(|| a.revision.cmp(&b.revision))
            .then_with(|| a.snapshot_path.cmp(&b.snapshot_path))
    });
    Ok(out)
}

pub fn remove_cached_model(cache_dir: &Path, repo_or_all: &str) -> Result<usize, PullError> {
    if !cache_dir.is_dir() {
        return Ok(0);
    }
    let key = repo_or_all.trim();
    if key.is_empty() {
        return Err(PullError::InvalidSpec(repo_or_all.to_string()));
    }

    let count_snapshots = |repo_dir: &Path| -> usize {
        let snaps = repo_dir.join("snapshots");
        if !snaps.is_dir() {
            return 1;
        }
        let n = fs::read_dir(&snaps)
            .map(|rd| rd.flatten().filter(|e| e.path().is_dir()).count())
            .unwrap_or(0);
        n.max(1)
    };

    if key.eq_ignore_ascii_case("all") || key == "--all" || key == "*" {
        let mut removed = 0usize;
        for entry in fs::read_dir(cache_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir()
                && path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.starts_with("models--"))
            {
                removed += count_snapshots(&path);
                fs::remove_dir_all(&path)?;
            }
        }
        return Ok(removed);
    }

    let target_dir = if key.starts_with("models--") {
        safe_join_rel(cache_dir, key)?
    } else if let Some(spec) = parse_hf_spec(key) {
        hf_repo_cache_dir(cache_dir, &spec.repo_id)?
    } else {
        hf_repo_cache_dir(cache_dir, key)?
    };
    if !target_dir.exists() {
        return Ok(0);
    }
    let removed = count_snapshots(&target_dir);
    fs::remove_dir_all(&target_dir)?;
    Ok(removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let d = std::env::temp_dir().join(format!(
            "athanor_pull_unit_{tag}_{}_{}",
            std::process::id(),
            nanos ^ (id as u128)
        ));
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn sha256_hex_bytes(data: &[u8]) -> String {
        let digest = Sha256::digest(data);
        let mut out = String::with_capacity(64);
        for b in digest {
            // ignore: fmt::Write for String is infallible.
            let _ = write!(out, "{b:02x}");
        }
        out
    }

    fn file_entry(path: &str, size: u64, oid: Option<&str>) -> HfTreeEntry {
        HfTreeEntry {
            kind: "file".to_string(),
            path: path.to_string(),
            size: Some(size),
            lfs: oid.map(|o| HfLfsInfo {
                oid: o.to_string(),
                size,
            }),
        }
    }

    fn minimal_gguf_bytes() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // GGUF
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&1u64.to_le_bytes()); // tensor_count = 1
        buf.extend_from_slice(&2u64.to_le_bytes()); // kv_count = 2
        // KV 1: general.architecture = "llama"
        let k1 = b"general.architecture";
        buf.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        buf.extend_from_slice(k1);
        buf.extend_from_slice(&8u32.to_le_bytes());
        let v1 = b"llama";
        buf.extend_from_slice(&(v1.len() as u64).to_le_bytes());
        buf.extend_from_slice(v1);
        // KV 2: llama.vocab_size = 256
        let k2 = b"llama.vocab_size";
        buf.extend_from_slice(&(k2.len() as u64).to_le_bytes());
        buf.extend_from_slice(k2);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&256u32.to_le_bytes());
        // Trailing fake tensor table + huge payload tail to confirm header fetch stops early.
        buf.extend_from_slice(&vec![0xAAu8; 4096]);
        buf
    }

    #[test]
    fn parse_hf_spec_accepts_urls_uris_and_rejects_local_paths() {
        let s1 = parse_hf_spec("https://huggingface.co/Qwen/Qwen3-8B").unwrap();
        assert_eq!(s1.repo_id, "Qwen/Qwen3-8B");
        assert_eq!(s1.revision, "main");
        assert_eq!(s1.filename, None);
        assert_eq!(s1.quant_tag, None);

        let s2 = parse_hf_spec(
            "https://huggingface.co/bartowski/Llama-3-8B-GGUF/blob/v2/sub/model-Q4_K_M.gguf?download=true",
        )
        .unwrap();
        assert_eq!(s2.repo_id, "bartowski/Llama-3-8B-GGUF");
        assert_eq!(s2.revision, "v2");
        assert_eq!(s2.filename.as_deref(), Some("sub/model-Q4_K_M.gguf"));

        let s3 = parse_hf_spec("https://huggingface.co/Qwen/Qwen3-8B/resolve/rev1/model.safetensors")
            .unwrap();
        assert_eq!(s3.revision, "rev1");
        assert_eq!(s3.filename.as_deref(), Some("model.safetensors"));

        let s4 = parse_hf_spec("https://huggingface.co/Qwen/Qwen3-8B/tree/dev").unwrap();
        assert_eq!(s4.revision, "dev");
        assert_eq!(s4.filename, None);

        let s5 = parse_hf_spec("https://hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M").unwrap();
        assert_eq!(s5.repo_id, "Qwen/Qwen3-8B-GGUF");
        assert_eq!(s5.quant_tag.as_deref(), Some("Q4_K_M"));
        assert_eq!(s5.revision, "main");

        let s6 = parse_hf_spec("hf.co/Qwen/Qwen3-8B-GGUF:Q8_0").unwrap();
        assert_eq!(s6.repo_id, "Qwen/Qwen3-8B-GGUF");
        assert_eq!(s6.quant_tag.as_deref(), Some("Q8_0"));

        let s7 = parse_hf_spec("hf://Qwen/Qwen3-8B-GGUF:Q4_K_M@nightly").unwrap();
        assert_eq!(s7.repo_id, "Qwen/Qwen3-8B-GGUF");
        assert_eq!(s7.quant_tag.as_deref(), Some("Q4_K_M"));
        assert_eq!(s7.revision, "nightly");

        let s8 = parse_hf_spec("Qwen/Qwen3-0.6B:Q6_K@rev3").unwrap();
        assert_eq!(s8.repo_id, "Qwen/Qwen3-0.6B");
        assert_eq!(s8.quant_tag.as_deref(), Some("Q6_K"));
        assert_eq!(s8.revision, "rev3");

        assert!(parse_hf_spec("./org/repo").is_none());
        assert!(parse_hf_spec("/abs/path").is_none());
        assert!(parse_hf_spec("~/cache/model").is_none());
        assert!(parse_hf_spec("org/model.gguf").is_none());
        assert!(parse_hf_spec("org/model.safetensors").is_none());
        assert!(parse_hf_spec("synthetic").is_none());
        assert!(parse_hf_spec("synthetic:moe").is_none());
        assert!(parse_hf_spec("single_segment").is_none());

        let existing_dir = temp_dir("existing_local");
        let existing_sub = existing_dir.join("org").join("repo");
        fs::create_dir_all(&existing_sub).unwrap();
        assert!(parse_hf_spec(existing_sub.to_str().unwrap()).is_none());
        let _ = fs::remove_dir_all(&existing_dir); // ignore: cleanup temp directory.
    }

    #[test]
    fn resolve_hf_cache_dir_precedence() {
        let from_map = |pairs: &[(&str, &str)]| -> PathBuf {
            let map: HashMap<String, String> =
                pairs.iter().map(|(k, v)| ((*k).into(), (*v).into())).collect();
            resolve_hf_cache_dir_with(|k| map.get(k).cloned())
        };
        assert_eq!(
            from_map(&[
                ("ATHANOR_CACHE", "/a"),
                ("HF_HUB_CACHE", "/b"),
                ("HF_HOME", "/c"),
                ("XDG_CACHE_HOME", "/d"),
                ("HOME", "/e"),
            ]),
            PathBuf::from("/a")
        );
        assert_eq!(
            from_map(&[("HF_HUB_CACHE", "/b"), ("HF_HOME", "/c")]),
            PathBuf::from("/b")
        );
        assert_eq!(
            from_map(&[("HF_HOME", "/c"), ("XDG_CACHE_HOME", "/d")]),
            PathBuf::from("/c/hub")
        );
        assert_eq!(
            from_map(&[("XDG_CACHE_HOME", "/d"), ("HOME", "/e")]),
            PathBuf::from("/d/huggingface/hub")
        );
        assert_eq!(
            from_map(&[("HOME", "/e")]),
            PathBuf::from("/e/.cache/huggingface/hub")
        );
    }

    #[test]
    fn select_repo_files_handles_quants_shards_safetensors_and_fallbacks() {
        let gguf_entries = vec![
            file_entry("README.md", 100, None),
            file_entry("mmproj-f16.gguf", 500, Some("11")),
            file_entry("model-Q8_0-00001-of-00002.gguf", 1000, Some("aa")),
            file_entry("model-Q8_0-00002-of-00002.gguf", 1000, Some("bb")),
            file_entry("model-Q4_K_M-00001-of-00002.gguf", 600, Some("cc")),
            file_entry("model-Q4_K_M-00002-of-00002.gguf", 600, Some("dd")),
        ];

        // Explicit filename expands split shards.
        let spec_fn = HfModelSpec {
            repo_id: "org/repo".into(),
            quant_tag: None,
            filename: Some("model-Q8_0-00001-of-00002.gguf".into()),
            revision: "main".into(),
        };
        let sel_fn = select_repo_files(&gguf_entries, &spec_fn).unwrap();
        assert_eq!(
            sel_fn.iter().map(|e| e.path.as_str()).collect::<Vec<_>>(),
            vec![
                "model-Q8_0-00001-of-00002.gguf",
                "model-Q8_0-00002-of-00002.gguf"
            ]
        );

        // Explicit quant tag case-insensitive + shards.
        let spec_q = HfModelSpec {
            repo_id: "org/repo".into(),
            quant_tag: Some("q8_0".into()),
            filename: None,
            revision: "main".into(),
        };
        let sel_q = select_repo_files(&gguf_entries, &spec_q).unwrap();
        assert_eq!(sel_q.len(), 2);
        assert!(sel_q[0].path.contains("Q8_0"));

        // Missing quant lists available quants.
        let spec_missing = HfModelSpec {
            repo_id: "org/repo".into(),
            quant_tag: Some("IQ4_XS".into()),
            filename: None,
            revision: "main".into(),
        };
        let err = select_repo_files(&gguf_entries, &spec_missing).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("Q4_K_M") && msg.contains("Q8_0"));

        // Multi-GGUF fallback prefers Q4_K_M -> Q8_0 -> first.
        let spec_default = parse_hf_spec("org/repo").unwrap();
        let sel_def = select_repo_files(&gguf_entries, &spec_default).unwrap();
        assert_eq!(sel_def.len(), 2);
        assert!(sel_def[0].path.contains("Q4_K_M"));

        let q8_only = vec![
            file_entry("model-IQ2_XXS.gguf", 200, None),
            file_entry("model-Q8_0.gguf", 900, None),
        ];
        assert_eq!(
            select_repo_files(&q8_only, &spec_default).unwrap()[0].path,
            "model-Q8_0.gguf"
        );

        // Safetensors skips .bin / .pt / .onnx / .h5 / original/.
        let st_entries = vec![
            file_entry("config.json", 50, None),
            file_entry("tokenizer.json", 120, None),
            file_entry("chat_template.jinja", 80, None),
            file_entry("model.safetensors.index.json", 90, None),
            file_entry("model-00001-of-00002.safetensors", 1000, Some("11")),
            file_entry("model-00002-of-00002.safetensors", 1000, Some("22")),
            file_entry("pytorch_model.bin", 1000, None),
            file_entry("weights.pt", 1000, None),
            file_entry("model.onnx", 1000, None),
            file_entry("tf_model.h5", 1000, None),
            file_entry("original/consolidated.00.pth", 1000, None),
            file_entry("original/model.safetensors", 1000, None),
        ];
        let st_sel = select_repo_files(&st_entries, &spec_default).unwrap();
        let st_paths: Vec<&str> = st_sel.iter().map(|e| e.path.as_str()).collect();
        assert_eq!(
            st_paths,
            vec![
                "chat_template.jinja",
                "config.json",
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "model.safetensors.index.json",
                "tokenizer.json",
            ]
        );
    }

    async fn spawn_mock_hf(
        tree_json: String,
        files: HashMap<String, Vec<u8>>,
        require_auth: Option<String>,
        commit_sha: Option<String>,
    ) -> (std::net::SocketAddr, Arc<AtomicUsize>, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_srv = Arc::clone(&hits);
        let tree_arc = Arc::new(tree_json);
        let files_arc = Arc::new(files);
        let auth_arc = Arc::new(require_auth);
        let commit_arc = Arc::new(commit_sha);

        let handle = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                let hits_c = Arc::clone(&hits_srv);
                let tree_c = Arc::clone(&tree_arc);
                let files_c = Arc::clone(&files_arc);
                let auth_c = Arc::clone(&auth_arc);
                let commit_c = Arc::clone(&commit_arc);

                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 2048];
                    loop {
                        let Ok(n) = sock.read(&mut chunk).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                            break;
                        }
                    }
                    hits_c.fetch_add(1, Ordering::SeqCst);
                    let req_str = String::from_utf8_lossy(&buf);
                    let first_line = req_str.lines().next().unwrap_or("");
                    let mut parts = first_line.split_whitespace();
                    let method = parts.next().unwrap_or("GET");
                    let target = parts.next().unwrap_or("/");

                    if let Some(expected_tok) = auth_c.as_deref() {
                        let auth_ok = req_str.lines().any(|l| {
                            l.split_once(':').is_some_and(|(k, v)| {
                                k.eq_ignore_ascii_case("authorization")
                                    && v.trim() == format!("Bearer {expected_tok}")
                            })
                        });
                        if !auth_ok {
                            let resp = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                            let _ = sock.write_all(resp.as_bytes()).await; // ignore: mock response write.
                            return;
                        }
                    }

                    let commit_hdr = commit_c
                        .as_deref()
                        .map(|c| format!("X-Repo-Commit: {c}\r\n"))
                        .unwrap_or_default();

                    if target.starts_with("/api/models/") {
                        if target.contains("?recursive=true") {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{commit_hdr}Connection: close\r\n\r\n",
                                tree_c.len()
                            );
                            let _ = sock.write_all(hdr.as_bytes()).await; // ignore: mock response write.
                            let _ = sock.write_all(tree_c.as_bytes()).await; // ignore: mock response write.
                            return;
                        }
                        let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = sock.write_all(resp.as_bytes()).await; // ignore: mock response write.
                        return;
                    }

                    if let Some((_, file_rel)) = target.split_once("/resolve/")
                        && let Some((_, rel_path)) = file_rel.split_once('/')
                        && let Some(payload) = files_c.get(rel_path)
                    {
                        if method == "HEAD" {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\n{commit_hdr}Connection: close\r\n\r\n",
                                payload.len()
                            );
                            let _ = sock.write_all(hdr.as_bytes()).await; // ignore: mock response write.
                            return;
                        }
                        let range_hdr = req_str.lines().find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.eq_ignore_ascii_case("range")
                                .then(|| v.trim().to_string())
                        });
                        if let Some(rval) = range_hdr.and_then(|s| s.strip_prefix("bytes=").map(str::to_string))
                            && let Some((a, b)) = rval.split_once('-')
                        {
                            let start: usize = a.parse().unwrap_or(0);
                            let end: usize = b
                                .parse::<usize>()
                                .unwrap_or(payload.len().saturating_sub(1))
                                .min(payload.len().saturating_sub(1));
                            let slice = if start <= end && start < payload.len() {
                                &payload[start..=end]
                            } else {
                                &[]
                            };
                            let hdr = format!(
                                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                                slice.len(),
                                start,
                                end,
                                payload.len()
                            );
                            if sock.write_all(hdr.as_bytes()).await.is_ok() {
                                let _ = sock.write_all(slice).await; // ignore: mock body write.
                            }
                            return;
                        }
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                            payload.len()
                        );
                        if sock.write_all(hdr.as_bytes()).await.is_ok() {
                            let _ = sock.write_all(payload).await; // ignore: mock body write.
                        }
                        return;
                    }

                    let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = sock.write_all(resp.as_bytes()).await; // ignore: mock response write.
                });
            }
        });
        (addr, hits, handle)
    }

    #[tokio::test]
    async fn resolve_pull_cache_offline_auth_sha256_metadata_and_list_rm() {
        let cache_dir = temp_dir("hf_cache");
        let cfg_bytes = br#"{"model_type":"llama","vocab_size":256,"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4}"#.to_vec();
        let st_bytes = b"STUB_SAFETENSORS_WEIGHTS_BYTES".to_vec();
        let bad_sha = "0".repeat(64);
        let good_sha = sha256_hex_bytes(&st_bytes);

        let tree_ok = serde_json::json!([
            {"type": "file", "path": "config.json", "size": cfg_bytes.len()},
            {"type": "file", "path": "model.safetensors", "size": st_bytes.len(), "lfs": {"oid": good_sha, "size": st_bytes.len()}}
        ])
        .to_string();
        let mut files = HashMap::new();
        files.insert("config.json".into(), cfg_bytes.clone());
        files.insert("model.safetensors".into(), st_bytes.clone());

        let (addr, hits, srv) = spawn_mock_hf(
            tree_ok,
            files.clone(),
            Some("secret-tok".into()),
            Some("deadbeef1234".into()),
        )
        .await;

        let spec = parse_hf_spec("org/test-model").unwrap();

        // 1. Offline mode errors clearly when uncached.
        let offline_opts = ResolveHfOptions {
            pull: PullOptions {
                base_url: format!("http://{addr}"),
                bearer_token: Some("secret-tok".into()),
                ..PullOptions::default()
            },
            cache_dir: cache_dir.clone(),
            offline: true,
            refresh: false,
        };
        let off_err = resolve_and_pull_hf(&spec, &offline_opts).await.unwrap_err();
        assert!(matches!(off_err, PullError::Offline(_)));
        assert_eq!(hits.load(Ordering::SeqCst), 0);

        // 2. Missing token returns 401 with HF_TOKEN guidance.
        let unauth_opts = ResolveHfOptions {
            pull: PullOptions {
                base_url: format!("http://{addr}"),
                bearer_token: None,
                max_retries: 0,
                ..PullOptions::default()
            },
            cache_dir: cache_dir.clone(),
            offline: false,
            refresh: false,
        };
        let auth_err = resolve_and_pull_hf(&spec, &unauth_opts).await.unwrap_err();
        assert!(auth_err.to_string().contains("HF_TOKEN"));

        // 3. Metadata-only pull fetches config.json without model.safetensors.
        let auth_opts = ResolveHfOptions {
            pull: PullOptions {
                base_url: format!("http://{addr}"),
                bearer_token: Some("secret-tok".into()),
                max_retries: 1,
                base_backoff_ms: 5,
                ..PullOptions::default()
            },
            cache_dir: cache_dir.clone(),
            offline: false,
            refresh: false,
        };
        let meta_snap = fetch_hf_metadata_only(&spec, &auth_opts).await.unwrap();
        assert!(meta_snap.ends_with("models--org--test-model/snapshots/deadbeef1234"));
        assert!(meta_snap.join("config.json").is_file());
        assert!(!meta_snap.join("model.safetensors").exists());

        // 4. Full pull recognizes metadata-only is incomplete, downloads weights, and populates cache.
        let full_snap = resolve_and_pull_hf(&spec, &auth_opts).await.unwrap();
        assert_eq!(full_snap, meta_snap);
        assert!(full_snap.join("model.safetensors").is_file());

        // 5. Cache-first hit returns immediately with zero network requests (even offline).
        let hits_before = hits.load(Ordering::SeqCst);
        let cached_snap = resolve_and_pull_hf(&spec, &offline_opts).await.unwrap();
        assert_eq!(cached_snap, full_snap);
        assert_eq!(hits.load(Ordering::SeqCst), hits_before);

        // 6. List and remove cached models.
        let listed = list_cached_models(&cache_dir).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].repo_id, "org/test-model");
        assert_eq!(listed[0].revision, "main");
        assert_eq!(listed[0].files, 2);
        assert_eq!(
            listed[0].total_bytes,
            (cfg_bytes.len() + st_bytes.len()) as u64
        );

        // 7. GGUF metadata-only pull fetches header without full tensor tail.
        let gguf_bytes = minimal_gguf_bytes();
        let tree_gguf = serde_json::json!([
            {"type": "file", "path": "tiny-Q4_K_M.gguf", "size": gguf_bytes.len()}
        ])
        .to_string();
        let mut g_files = HashMap::new();
        g_files.insert("tiny-Q4_K_M.gguf".into(), gguf_bytes.clone());
        let (g_addr, _, g_srv) = spawn_mock_hf(tree_gguf, g_files, None, None).await;
        let g_spec = parse_hf_spec("org/tiny-gguf:Q4_K_M").unwrap();
        let g_opts = ResolveHfOptions {
            pull: PullOptions {
                base_url: format!("http://{g_addr}"),
                bearer_token: None,
                ..PullOptions::default()
            },
            cache_dir: cache_dir.clone(),
            offline: false,
            refresh: false,
        };
        let g_snap = fetch_hf_metadata_only(&g_spec, &g_opts).await.unwrap();
        assert!(!g_snap.join("tiny-Q4_K_M.gguf").exists());
        let hdr_path = g_snap.join("tiny-Q4_K_M.gguf.header");
        assert!(hdr_path.is_file());
        assert!(fs::metadata(&hdr_path).unwrap().len() < gguf_bytes.len() as u64);

        // 8. LFS SHA256 mismatch rejects bad payload and deletes .part files.
        let tree_bad_sha = serde_json::json!([
            {"type": "file", "path": "model.safetensors", "size": st_bytes.len(), "lfs": {"oid": bad_sha, "size": st_bytes.len()}}
        ])
        .to_string();
        let (b_addr, _, b_srv) = spawn_mock_hf(tree_bad_sha, files, None, None).await;
        let b_spec = parse_hf_spec("org/bad-sha").unwrap();
        let b_opts = ResolveHfOptions {
            pull: PullOptions {
                base_url: format!("http://{b_addr}"),
                bearer_token: None,
                ..PullOptions::default()
            },
            cache_dir: cache_dir.clone(),
            offline: false,
            refresh: false,
        };
        let sha_err = resolve_and_pull_hf(&b_spec, &b_opts).await.unwrap_err();
        assert!(matches!(sha_err, PullError::Sha256Mismatch { .. }));

        // Clean up by repo then all.
        assert_eq!(remove_cached_model(&cache_dir, "org/test-model").unwrap(), 1);
        assert_eq!(remove_cached_model(&cache_dir, "all").unwrap(), 1);
        assert!(list_cached_models(&cache_dir).unwrap().is_empty());

        srv.abort();
        g_srv.abort();
        b_srv.abort();
        let _ = fs::remove_dir_all(&cache_dir); // ignore: cleanup temp cache directory.
    }

    #[tokio::test]
    async fn list_hf_repo_tree_falls_back_when_recursive_unsupported() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            loop {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 1024];
                    loop {
                        let Ok(n) = sock.read(&mut chunk).await else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                            break;
                        }
                    }
                    let req = String::from_utf8_lossy(&buf);
                    let target = req.lines().next().unwrap_or("").split_whitespace().nth(1).unwrap_or("");
                    let (status, body) = if target.contains("?recursive=true") {
                        ("400 Bad Request", String::new())
                    } else if target.ends_with("/tree/main/Q4_K_M") {
                        (
                            "200 OK",
                            serde_json::json!([
                                {"type": "file", "path": "Q4_K_M/model-00001-of-00002.gguf", "size": 100},
                                {"type": "file", "path": "Q4_K_M/model-00002-of-00002.gguf", "size": 100}
                            ])
                            .to_string(),
                        )
                    } else if target.ends_with("/tree/main") {
                        (
                            "200 OK",
                            serde_json::json!([
                                {"type": "file", "path": "config.json", "size": 10},
                                {"type": "directory", "path": "Q4_K_M"}
                            ])
                            .to_string(),
                        )
                    } else {
                        ("404 Not Found", String::new())
                    };
                    let hdr = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await; // ignore: mock response write.
                    let _ = sock.write_all(body.as_bytes()).await; // ignore: mock response write.
                });
            }
        });

        let client = reqwest::Client::new();
        let (entries, _) = list_hf_repo_tree(
            &client,
            &format!("http://{addr}"),
            "org/repo",
            "main",
            None,
        )
        .await
        .unwrap();
        let paths: Vec<&str> = entries.iter().map(|e| e.path.as_str()).collect();
        assert_eq!(
            paths,
            vec![
                "config.json",
                "Q4_K_M/model-00001-of-00002.gguf",
                "Q4_K_M/model-00002-of-00002.gguf"
            ]
        );
        let spec = parse_hf_spec("org/repo:Q4_K_M").unwrap();
        let sel = select_repo_files(&entries, &spec).unwrap();
        assert_eq!(sel.len(), 2);

        srv.abort();
    }
}
