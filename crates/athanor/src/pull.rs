use futures_util::StreamExt;
use reqwest::StatusCode;
use reqwest::header::{ACCEPT_RANGES, AUTHORIZATION, CONTENT_LENGTH, CONTENT_RANGE, RANGE};
use serde::Deserialize;
use sha2::{Digest, Sha256};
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

#[derive(Debug)]
pub enum PullError {
    PathTraversal(String),
    InvalidRepoId(String),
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

#[derive(Deserialize)]
struct HfTreeItem {
    #[serde(rename = "type")]
    kind: String,
    path: String,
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
    matches!(
        status.as_u16(),
        408 | 429 | 500 | 502 | 503 | 504
    )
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
                return Err(PullError::HttpStatus {
                    status: status.as_u16(),
                    detail: format!("HEAD {url}"),
                });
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
                return Err(PullError::HttpStatus {
                    status: status.as_u16(),
                    detail: format!("Range probe {url}"),
                });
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
            return Err(PullError::HttpStatus {
                status: status.as_u16(),
                detail: format!("GET {url} {range_hdr}"),
            });
        }
        if status != StatusCode::PARTIAL_CONTENT && status != StatusCode::OK {
            return Err(PullError::HttpStatus {
                status: status.as_u16(),
                detail: format!("GET {url} {range_hdr}"),
            });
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
                            detail: format!(
                                "segment exceeded expected {expected_len} bytes"
                            ),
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
                return Err(PullError::HttpStatus {
                    status: resp.status().as_u16(),
                    detail: format!("GET {url}"),
                });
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

pub async fn list_hf_repo_files(
    client: &reqwest::Client,
    base_url: &str,
    repo_id: &str,
    revision: &str,
    bearer_token: Option<&str>,
) -> Result<Vec<String>, PullError> {
    validate_rel_path(repo_id).map_err(|_| PullError::InvalidRepoId(repo_id.to_string()))?;
    validate_rel_path(revision)?;
    let base = base_url.trim_end_matches('/');
    let url = format!("{base}/api/models/{repo_id}/tree/{revision}");
    let mut req = client.get(&url);
    if let Some(tok) = bearer_token {
        req = req.header(AUTHORIZATION, format!("Bearer {tok}"));
    }
    let resp = req.send().await?;
    if !resp.status().is_success() {
        return Err(PullError::HttpStatus {
            status: resp.status().as_u16(),
            detail: format!("list tree {url}"),
        });
    }
    let items: Vec<HfTreeItem> = resp.json().await?;
    let mut files = Vec::new();
    for item in items {
        if item.kind == "file" {
            validate_rel_path(&item.path)?;
            files.push(item.path);
        }
    }
    Ok(files)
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
