use athanor::config::{
    AthanorConfig, ServeOverrides, parse_auto_budget_comment, render_toml_with_auto_budget,
    resolve_config_layered,
};
use athanor::lifecycle::{
    CountedBody, LifecycleError, ModelSupervisor, ModelTarget, SupervisorState, SwitchStage,
    SyntheticTestLoader,
};
use athanor::pull::{
    PullError, PullOptions, download_file, hf_resolve_url, part_path_for, bitmap_path_for,
    safe_join_rel, sha256_file_hex,
};
use athanor::server::{AppState, ServerConfig, build_router};
use athanor::tool_stream::{STOPS, ToolStreamEmitter, ToolStreamEvent};
use athanor_ir::model::ArchitectureKind;
use athanor_ir::vram::{CardClass, HardwareProbe, SyntheticHardwareProbe};
use futures_util::StreamExt;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

fn temp_test_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("athanor_it_{tag}_{}_{}", std::process::id(), nanos));
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

#[tokio::test]
async fn oracle_pull_range_resume_and_sha256_cleanup() {
    let dir = temp_test_dir("pull");
    let mut payload = vec![0u8; 200 * 1024];
    for (idx, b) in payload.iter_mut().enumerate() {
        *b = ((idx * 31 + 17) % 251) as u8;
    }
    let payload_arc = Arc::new(payload);
    let mut hasher = Sha256::new();
    hasher.update(payload_arc.as_slice());
    let expected_sha: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let get_calls = Arc::new(AtomicUsize::new(0));
    let injected_503 = Arc::new(AtomicUsize::new(0));

    let p_srv = Arc::clone(&payload_arc);
    let calls_srv = Arc::clone(&get_calls);
    let fail_srv = Arc::clone(&injected_503);
    let srv = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let p_c = Arc::clone(&p_srv);
            let calls_c = Arc::clone(&calls_srv);
            let fail_c = Arc::clone(&fail_srv);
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
                let req_str = String::from_utf8_lossy(&buf);
                let first_line = req_str.lines().next().unwrap_or("");
                let method = first_line.split_whitespace().next().unwrap_or("GET");
                let range_hdr = req_str
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        if k.eq_ignore_ascii_case("range") {
                            Some(v.trim().to_string())
                        } else {
                            None
                        }
                    });

                if method == "HEAD" {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                        p_c.len()
                    );
                    let _ = sock.write_all(hdr.as_bytes()).await; // ignore: loopback peer may close early.
                    return;
                }

                calls_c.fetch_add(1, Ordering::SeqCst);
                if fail_c.fetch_add(1, Ordering::SeqCst) == 0 {
                    let resp = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = sock.write_all(resp.as_bytes()).await; // ignore: client retries on 503.
                    return;
                }

                if let Some(rval) = range_hdr.and_then(|s| s.strip_prefix("bytes=").map(str::to_string))
                    && let Some((a, b)) = rval.split_once('-')
                {
                    let start: usize = a.parse().unwrap_or(0);
                    let end: usize = b.parse::<usize>().unwrap_or(p_c.len() - 1).min(p_c.len() - 1);
                    let slice = &p_c[start..=end];
                    let hdr = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {}-{}/{}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                        slice.len(),
                        start,
                        end,
                        p_c.len()
                    );
                    if sock.write_all(hdr.as_bytes()).await.is_ok() {
                        let _ = sock.write_all(slice).await; // ignore: write completes response body to loopback peer.
                    }
                    return;
                }

                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                    p_c.len()
                );
                if sock.write_all(hdr.as_bytes()).await.is_ok() {
                    let _ = sock.write_all(&p_c).await; // ignore: write completes full body to loopback peer.
                }
            });
        }
    });

    // Pre-seed .part with segments 0 and 2 completed in bitmap [1, 0, 1, 0].
    let seg_bytes = 64 * 1024u64;
    let dest = dir.join("model.bin");
    let part = part_path_for(&dest);
    let bmap = bitmap_path_for(&dest);
    {
        let mut pf = fs::File::create(&part).expect("create part");
        pf.set_len(payload_arc.len() as u64).expect("set len");
        use std::io::Seek;
        pf.seek(std::io::SeekFrom::Start(0)).unwrap();
        pf.write_all(&payload_arc[0..64 * 1024]).unwrap();
        pf.seek(std::io::SeekFrom::Start(128 * 1024)).unwrap();
        pf.write_all(&payload_arc[128 * 1024..192 * 1024]).unwrap();
        fs::write(&bmap, [1u8, 0u8, 1u8, 0u8]).expect("write bitmap");
    }

    let client = reqwest::Client::new();
    let url = format!("http://{addr}/org/repo/resolve/main/model.bin");
    let opts = PullOptions {
        base_url: format!("http://{addr}"),
        concurrency: 2,
        segment_bytes: seg_bytes,
        max_retries: 3,
        base_backoff_ms: 5,
        bearer_token: None,
    };

    let outcome = download_file(&client, &url, &dest, Some(&expected_sha), &opts)
        .await
        .expect("resumed download succeeds");

    assert_eq!(outcome.segments_total, 4);
    assert_eq!(outcome.segments_resumed, 2);
    assert_eq!(outcome.bytes_downloaded, (64 * 1024 + 8 * 1024) as u64);
    assert_eq!(outcome.sha256_hex, expected_sha);
    assert!(dest.exists());
    assert!(!part.exists());
    assert!(!bmap.exists());
    // 2 missing segments + 1 retried 503 = 3 GET requests.
    assert_eq!(get_calls.load(Ordering::SeqCst), 3);
    assert_eq!(sha256_file_hex(&dest).unwrap(), expected_sha);

    // SHA-256 mismatch must delete .part and .part.bitmap and not create final dest.
    let bad_dest = dir.join("bad.bin");
    let bad_err = download_file(
        &client,
        &url,
        &bad_dest,
        Some("0000000000000000000000000000000000000000000000000000000000000000"),
        &opts,
    )
    .await
    .expect_err("sha256 mismatch must error");
    assert!(matches!(bad_err, PullError::Sha256Mismatch { .. }));
    assert!(!bad_dest.exists());
    assert!(!part_path_for(&bad_dest).exists());
    assert!(!bitmap_path_for(&bad_dest).exists());

    // Path traversal checks.
    assert!(safe_join_rel(&dir, "../escape").is_err());
    assert!(safe_join_rel(&dir, "/abs/path").is_err());
    assert!(safe_join_rel(&dir, "sub\\bad").is_err());
    assert!(hf_resolve_url("https://huggingface.co", "a/b/c", "main", "f.bin").is_err());
    assert_eq!(
        hf_resolve_url("https://huggingface.co/", "org/model", "main", "config.json").unwrap(),
        "https://huggingface.co/org/model/resolve/main/config.json"
    );

    srv.abort();
    let _ = fs::remove_dir_all(&dir); // ignore: cleanup temporary test files.
}

#[tokio::test]
async fn lifecycle_switch_fallback_and_idle_unload_race() {
    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();
    let loader = Arc::new(SyntheticTestLoader::new());
    let sup = ModelSupervisor::start_with(
        loader.clone(),
        hw,
        "m1".into(),
        ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
    )
    .await
    .expect("start m1");

    assert_eq!(sup.state(), SupervisorState::Serving);
    assert_eq!(sup.active_model_id().as_deref(), Some("m1"));

    // Successful 5-stage switch.
    let active_m2 = sup
        .switch_model(
            "m2".into(),
            ModelTarget::Synthetic(ArchitectureKind::MixtureOfExperts),
        )
        .await
        .expect("switch to m2");
    assert_eq!(active_m2.id, "m2");
    assert_eq!(
        sup.stage_history(),
        vec![
            SwitchStage::Gate,
            SwitchStage::CpuPrepare,
            SwitchStage::Drain,
            SwitchStage::TeardownAndJoin,
            SwitchStage::Load,
        ]
    );

    // Failed Stage 5 GPU load must restore previous model m2.
    loader.fail_load_for("m3_oom");
    let switch_err = sup
        .switch_model(
            "m3_oom".into(),
            ModelTarget::Synthetic(ArchitectureKind::HybridAttentionGdn),
        )
        .await
        .err()
        .expect("m3_oom should fail load");
    assert!(matches!(
        switch_err,
        LifecycleError::SwitchedBackAfterLoadFailure { .. }
    ));
    assert_eq!(sup.state(), SupervisorState::Serving);
    assert_eq!(sup.active_model_id().as_deref(), Some("m2"));
    assert!(sup.stage_history().contains(&SwitchStage::FallbackReload));

    // Active CountedBody holding InUseGuard must block idle_unload.
    let (_model, guard) = sup.acquire_for_request().await.expect("acquire");
    let mut counted = CountedBody::new(futures_util::stream::iter(vec![1u8, 2u8]), guard);
    assert_eq!(sup.usage_tracker().active_count(), 1);
    tokio::time::sleep(Duration::from_millis(25)).await;
    assert!(
        !sup.try_idle_unload(Duration::from_millis(10))
            .await
            .expect("try_idle_unload")
    );
    assert_eq!(sup.state(), SupervisorState::Serving);
    assert_eq!(counted.next().await, Some(1));
    drop(counted);
    assert_eq!(sup.usage_tracker().active_count(), 0);

    tokio::time::sleep(Duration::from_millis(25)).await;
    assert!(
        sup.try_idle_unload(Duration::from_millis(10))
            .await
            .expect("idle unload now succeeds")
    );
    assert_eq!(sup.state(), SupervisorState::Unloaded);

    // Next request transparently reloads m2.
    let (reloaded, g2) = sup.acquire_for_request().await.expect("transparent reload");
    assert_eq!(reloaded.id, "m2");
    assert_eq!(sup.state(), SupervisorState::Serving);
    drop(g2);
}

#[test]
fn oracle_tool_stream_monotonic_concat_all_splits() {
    let raw = "<think>check</par path</think>Hi 2 < 3!\n\
               <tool_call>\n\
               <function=write_file>\n\
               <parameter=path>src/lib.rs</parameter>\n\
               <parameter=content>let s = \"</par\";\n// </function> fake\n2 < 3</parameter>\n\
               </function>\n\
               </tool_call>";

    let expected_json: Value = json!({
        "path": "src/lib.rs",
        "content": "let s = \"</par\";\n// </function> fake\n2 < 3"
    });

    for chunk_size in [1usize, 2, 3, 5, 11, raw.len()] {
        let mut emitter = ToolStreamEmitter::new();
        let mut text = String::new();
        let mut reasoning = String::new();
        let mut arg_deltas: HashMap<usize, String> = HashMap::new();

        for chunk in raw.as_bytes().chunks(chunk_size) {
            let s = std::str::from_utf8(chunk).expect("ascii test input");
            for ev in emitter.push_str(s) {
                match ev {
                    ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                    ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                    ToolStreamEvent::ToolArgumentsDelta { index, delta } => {
                        arg_deltas.entry(index).or_default().push_str(&delta);
                    }
                    _ => {}
                }
            }
        }
        for ev in emitter.finish() {
            match ev {
                ToolStreamEvent::TextDelta(t) => text.push_str(&t),
                ToolStreamEvent::ReasoningDelta(r) => reasoning.push_str(&r),
                ToolStreamEvent::ToolArgumentsDelta { index, delta } => {
                    arg_deltas.entry(index).or_default().push_str(&delta);
                }
                _ => {}
            }
        }

        assert_eq!(reasoning, "check</par path");
        assert_eq!(text, "Hi 2 < 3!\n");
        for stop in STOPS {
            assert!(!reasoning.contains(stop));
        }

        let calls = emitter.into_completed_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write_file");
        assert_eq!(arg_deltas.get(&0).map(String::as_str), Some(calls[0].arguments.as_str()));
        let parsed: Value = serde_json::from_str(&calls[0].arguments).expect("valid tool JSON");
        assert_eq!(parsed, expected_json);
    }
}

#[test]
fn config_layering_and_auto_budget_provenance() {
    let hw = SyntheticHardwareProbe::with_single_card(24, 32, (8, 9))
        .probe()
        .unwrap();
    let cfg = AthanorConfig {
        model: Some("toml-model".into()),
        host: Some("0.0.0.0".into()),
        port: Some(9001),
        idle_unload_sec: Some(120),
        ..Default::default()
    };
    let rendered = render_toml_with_auto_budget(&cfg, 12_345_678).unwrap();
    assert_eq!(parse_auto_budget_comment(&rendered), Some(12_345_678));

    let env_layer = ServeOverrides {
        port: Some(9002),
        host: Some("127.0.0.2".into()),
        ..Default::default()
    };
    let cli_layer = ServeOverrides {
        port: Some(9003),
        ..Default::default()
    };
    let resolved = resolve_config_layered(Some(&cfg), Some(12_345_678), &env_layer, &cli_layer, &hw);
    assert_eq!(resolved.port, 9003);
    assert_eq!(resolved.host, "127.0.0.2");
    assert_eq!(resolved.model.as_deref(), Some("toml-model"));
    assert_eq!(resolved.idle_unload_sec, 120);
    assert_eq!(resolved.card_class, CardClass::Rtx24Gb);
    assert_eq!(resolved.auto_budget_bytes, Some(12_345_678));
}

struct WsClient {
    stream: TcpStream,
    buf: Vec<u8>,
}

impl WsClient {
    async fn connect(addr: std::net::SocketAddr, path: &str) -> Self {
        let mut stream = TcpStream::connect(addr).await.expect("ws tcp connect");
        let req = format!(
            "GET {path} HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n"
        );
        stream.write_all(req.as_bytes()).await.expect("ws handshake write");

        let mut buf = Vec::new();
        let mut tmp = [0u8; 1024];
        loop {
            let n = stream.read(&mut tmp).await.expect("ws handshake read");
            assert!(n > 0, "eof during ws handshake");
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let hdr = String::from_utf8_lossy(&buf[..pos]);
                assert!(hdr.contains("101 Switching Protocols"), "unexpected hdr: {hdr}");
                buf.drain(..pos + 4);
                break;
            }
        }
        Self { stream, buf }
    }

    async fn send_frame(&mut self, opcode: u8, payload: &[u8]) {
        self.try_send_frame(opcode, payload)
            .await
            .expect("ws send frame");
    }

    async fn try_send_frame(&mut self, opcode: u8, payload: &[u8]) -> std::io::Result<()> {
        let mut frame = Vec::with_capacity(14 + payload.len());
        frame.push(0x80 | (opcode & 0x0F));
        let len = payload.len();
        if len < 126 {
            frame.push(0x80 | (len as u8));
        } else if len <= u16::MAX as usize {
            frame.push(0x80 | 126);
            frame.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            frame.push(0x80 | 127);
            frame.extend_from_slice(&(len as u64).to_be_bytes());
        }
        let mask = [0x13u8, 0x37, 0x42, 0x99];
        frame.extend_from_slice(&mask);
        for (i, &b) in payload.iter().enumerate() {
            frame.push(b ^ mask[i & 3]);
        }
        self.stream.write_all(&frame).await
    }

    async fn ensure_bytes(&mut self, needed: usize) -> bool {
        let mut tmp = [0u8; 2048];
        while self.buf.len() < needed {
            match self.stream.read(&mut tmp).await {
                Ok(0) | Err(_) => return false,
                Ok(n) => self.buf.extend_from_slice(&tmp[..n]),
            }
        }
        true
    }

    async fn recv_frame(&mut self) -> Option<(u8, Vec<u8>)> {
        if !self.ensure_bytes(2).await {
            return None;
        }
        let b0 = self.buf[0];
        let b1 = self.buf[1];
        let opcode = b0 & 0x0F;
        let masked = (b1 & 0x80) != 0;
        let len_tag = b1 & 0x7F;
        let mut header_len = 2usize;
        let payload_len = if len_tag == 126 {
            header_len += 2;
            if !self.ensure_bytes(header_len).await {
                return None;
            }
            u16::from_be_bytes([self.buf[2], self.buf[3]]) as usize
        } else if len_tag == 127 {
            header_len += 8;
            if !self.ensure_bytes(header_len).await {
                return None;
            }
            u64::from_be_bytes(self.buf[2..10].try_into().unwrap()) as usize
        } else {
            len_tag as usize
        };
        if masked {
            header_len += 4;
        }
        if !self.ensure_bytes(header_len + payload_len).await {
            return None;
        }
        let mut data = self.buf[header_len..header_len + payload_len].to_vec();
        if masked {
            let m = &self.buf[header_len - 4..header_len];
            for (i, byte) in data.iter_mut().enumerate() {
                *byte ^= m[i & 3];
            }
        }
        self.buf.drain(..header_len + payload_len);
        Some((opcode, data))
    }
}

#[tokio::test]
async fn server_openai_anthropic_and_ws_responses() {
    let hw = SyntheticHardwareProbe::with_single_card(0, 16, (0, 0))
        .probe()
        .unwrap();
    let loader = Arc::new(SyntheticTestLoader::new());
    let supervisor = ModelSupervisor::start_with(
        loader,
        hw,
        "synthetic-dense".into(),
        ModelTarget::Synthetic(ArchitectureKind::DenseTransformer),
    )
    .await
    .expect("start supervisor");

    let srv_cfg = ServerConfig {
        ws_idle_timeout: Duration::from_millis(160),
        idle_unload_after: Duration::ZERO,
        ..ServerConfig::default()
    };
    let state = AppState::new(supervisor.clone(), srv_cfg);
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("addr");
    let router = build_router(state);
    let srv_handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await; // ignore: test server terminates on abort.
    });

    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // 1. OpenAI models & completions & chat with JSON schema constraint.
    let models_resp: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models_resp["data"][0]["id"], "synthetic-dense");

    let chat_resp: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "synthetic-dense",
            "messages": [{"role": "user", "content": "ok"}],
            "max_tokens": 256,
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "status",
                    "schema": {
                        "type": "object",
                        "properties": { "ok": { "type": "boolean" } },
                        "required": ["ok"],
                        "additionalProperties": false
                    }
                }
            }
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let content_str = chat_resp["choices"][0]["message"]["content"]
        .as_str()
        .expect("chat json content");
    let parsed_schema_out: Value = serde_json::from_str(content_str)
        .unwrap_or_else(|e| panic!("valid schema output failed ({e}) for {content_str:?}"));
    assert!(parsed_schema_out["ok"].is_boolean());

    let chat_sse = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 6,
            "stream": true
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(chat_sse.contains("data: [DONE]"));

    let cmpl_resp: Value = client
        .post(format!("{base}/v1/completions"))
        .json(&json!({
            "prompt": "hello",
            "max_tokens": 6
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cmpl_resp["object"], "text_completion");

    // 2. Anthropic /v1/messages SSE strict sequence + count_tokens + exact overflow HTTP 400.
    let msg_sse = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "max_tokens": 6,
            "stream": true,
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    let event_names: Vec<&str> = msg_sse
        .lines()
        .filter_map(|l| l.strip_prefix("event:"))
        .map(str::trim)
        .collect();
    assert_eq!(event_names.first().copied(), Some("message_start"));
    assert!(event_names.contains(&"content_block_start"));
    assert!(event_names.contains(&"content_block_stop"));
    let stop_idx = event_names.iter().position(|&e| e == "content_block_stop").unwrap();
    let msg_delta_idx = event_names.iter().position(|&e| e == "message_delta").unwrap();
    let msg_stop_idx = event_names.iter().position(|&e| e == "message_stop").unwrap();
    assert!(stop_idx < msg_delta_idx && msg_delta_idx < msg_stop_idx);

    let count_resp: Value = client
        .post(format!("{base}/v1/messages/count_tokens"))
        .json(&json!({
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(count_resp["input_tokens"].as_u64().unwrap() > 0);

    // Exceed tiny_dense max_seq_len (512).
    let long_prompt = "a".repeat(600);
    let overflow_http = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "max_tokens": 8,
            "messages": [{"role": "user", "content": long_prompt}]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(overflow_http.status(), reqwest::StatusCode::BAD_REQUEST);
    let overflow_json: Value = overflow_http.json().await.unwrap();
    let overflow_msg = overflow_json["error"]["message"].as_str().unwrap();
    assert!(
        overflow_msg.starts_with("prompt is too long: ") && overflow_msg.ends_with(" > 512 maximum"),
        "unexpected overflow message: {overflow_msg}"
    );

    // 3. Lifecycle HTTP endpoints: unload -> transparent reload via count_tokens -> switch.
    let unload_resp: Value = client
        .post(format!("{base}/v1/models/unload"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(unload_resp["status"], "unloaded");

    let health_unloaded: Value = client
        .get(format!("{base}/health"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(health_unloaded["state"], "unloaded");

    let count_reloaded: Value = client
        .post(format!("{base}/v1/messages/count_tokens"))
        .json(&json!({
            "messages": [{"role": "user", "content": "wake"}]
        }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(count_reloaded["input_tokens"].as_u64().unwrap() > 0);
    assert_eq!(supervisor.state(), SupervisorState::Serving);

    let sw_resp: Value = client
        .post(format!("{base}/v1/models/switch"))
        .json(&json!({ "model": "synthetic:moe", "id": "moe-live" }))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(sw_resp["model"], "moe-live");

    // 4. WebSocket /v1/responses: multiplexed stream_id, previous_response_id, cancel, slot cap, idle close unaffected by pings.
    let mut ws = WsClient::connect(addr, "/v1/responses").await;

    let req1 = json!({
        "type": "response.create",
        "stream_id": "s1",
        "response": { "input": "first turn", "max_output_tokens": 4 }
    });
    ws.send_frame(0x01, req1.to_string().as_bytes()).await;

    let mut first_response_id = None;
    while let Some((op, data)) = ws.recv_frame().await {
        if op == 0x01 {
            let ev: Value = serde_json::from_slice(&data).unwrap();
            assert_eq!(ev["stream_id"], "s1");
            if ev["type"] == "response.completed" {
                first_response_id = ev["response"]["id"].as_str().map(str::to_string);
                break;
            }
        }
    }
    let prev_id = first_response_id.expect("received first response id");

    // Follow-up using previous_response_id on numeric stream_id 3.
    let req2 = json!({
        "type": "response.create",
        "stream_id": 3,
        "response": {
            "input": "second turn",
            "previous_response_id": prev_id,
            "max_output_tokens": 4
        }
    });
    ws.send_frame(0x01, req2.to_string().as_bytes()).await;
    let mut saw_completed_2 = false;
    while let Some((op, data)) = ws.recv_frame().await {
        if op == 0x01 {
            let ev: Value = serde_json::from_slice(&data).unwrap();
            assert_eq!(ev["stream_id"], 3);
            if ev["type"] == "response.completed" {
                saw_completed_2 = true;
                break;
            }
        }
    }
    assert!(saw_completed_2);

    // Numeric stream_id == 32 exceeds max multiplexed stream slots (32).
    let bad_stream = json!({
        "type": "response.create",
        "stream_id": 32,
        "response": { "input": "oob", "max_output_tokens": 2 }
    });
    ws.send_frame(0x01, bad_stream.to_string().as_bytes()).await;
    let (op, data) = ws.recv_frame().await.expect("error frame");
    assert_eq!(op, 0x01);
    let err_ev: Value = serde_json::from_slice(&data).unwrap();
    assert_eq!(err_ev["type"], "error");
    assert_eq!(err_ev["error"]["code"], "invalid_stream_id");

    // Cancel path.
    let cancel_req = json!({
        "type": "response.create",
        "stream_id": "s_cancel",
        "response": { "input": "long", "max_output_tokens": 64 }
    });
    ws.send_frame(0x01, cancel_req.to_string().as_bytes()).await;
    ws.send_frame(
        0x01,
        json!({ "type": "response.cancel", "stream_id": "s_cancel" })
            .to_string()
            .as_bytes(),
    )
    .await;
    loop {
        let Some((op, data)) = ws.recv_frame().await else {
            panic!("unexpected ws close during cancel");
        };
        if op == 0x01 {
            let ev: Value = serde_json::from_slice(&data).unwrap();
            if matches!(
                ev["type"].as_str(),
                Some("response.cancelled" | "response.completed")
            ) {
                break;
            }
        }
    }

    // Idle close unaffected by pings: keep pinging every 35ms across > 160ms ws_idle_timeout.
    let mut saw_pong = false;
    let mut closed_by_idle = false;
    let deadline = tokio::time::Instant::now() + Duration::from_millis(600);
    while tokio::time::Instant::now() < deadline {
        if ws.try_send_frame(0x09, b"hb").await.is_err()
            || ws.try_send_frame(0x01, br#"{"type":"ping"}"#).await.is_err()
        {
            closed_by_idle = true;
            break;
        }
        match tokio::time::timeout(Duration::from_millis(45), ws.recv_frame()).await {
            Ok(Some((0x0A, _))) => saw_pong = true,
            Ok(Some((0x08, _))) | Ok(None) => {
                closed_by_idle = true;
                break;
            }
            Ok(Some((0x01, data))) => {
                let ev: Value = serde_json::from_slice(&data).unwrap_or(Value::Null);
                if ev["type"] == "pong" {
                    saw_pong = true;
                }
            }
            _ => {}
        }
    }
    assert!(saw_pong, "pings should receive pongs while idle");
    assert!(closed_by_idle, "idle timeout must close WS even while pings arrive");

    srv_handle.abort();
}
