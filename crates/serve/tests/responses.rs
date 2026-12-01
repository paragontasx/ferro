//! Contract and integration tests for `HEAD /v1/responses` and `POST /v1/responses`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, Response, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use serve::cli::ApiKey;
use serve::engine_thread::EngineHandle;
use serve::http::{AppState, HttpConfig, PromptKit, router};
use serve::metrics::Metrics;
use serve::sched::SchedConfig;
use serve::seam::{Core, CoreError, CoreInfo, Keep, MediaItem, Row, Run, Step};
use tokenizers::Tokenizer;
use tower::ServiceExt;

const KEY: &str = "resp-test-key-9e4b";
const SERVED: &str = "inkling2-mini-hrnax";

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn script_pack() -> PathBuf {
    repo().join("fixtures/packs/script")
}

fn encode_b64(bytes: &[u8]) -> String {
    const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = chunk.get(1).copied().map(u32::from).unwrap_or(0);
        let b2 = chunk.get(2).copied().map(u32::from).unwrap_or(0);
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(T[((n >> 18) & 63) as usize] as char);
        out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            T[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            T[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn fixture_data_url(file: &str, mime: &str) -> String {
    let bytes = std::fs::read(repo().join("fixtures/inkling2/vision/images").join(file)).unwrap();
    format!("data:{mime};base64,{}", encode_b64(&bytes))
}

fn post(path: &str, body: &Value) -> Request<Body> {
    Request::post(path)
        .header("authorization", format!("Bearer {KEY}"))
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn head_req(path: &str, auth: Option<&str>) -> Request<Body> {
    let mut b = Request::head(path);
    if let Some(a) = auth {
        b = b.header("authorization", a);
    }
    b.body(Body::empty()).unwrap()
}

async fn send(router: &Router, req: Request<Body>) -> (StatusCode, axum::http::HeaderMap, String) {
    let resp: Response<Body> = router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8(bytes.to_vec()).unwrap())
}

#[derive(Clone, Debug)]
struct RecordedPrompt {
    decoded: String,
    prompt_ids: Vec<u32>,
    media: Vec<MediaItem>,
}

struct DummyRow {
    target: u32,
    logits: Vec<f32>,
}

impl DummyRow {
    fn peaked(vocab: u32, target: u32) -> Self {
        let mut logits = vec![f32::NEG_INFINITY; vocab as usize];
        if let Some(slot) = logits.get_mut(target as usize) {
            *slot = 50.0;
        }
        Self { target, logits }
    }
}

impl Row for DummyRow {
    fn argmax(&self) -> Result<u32, CoreError> {
        Ok(self.target)
    }
    fn logits(&self) -> Result<&[f32], CoreError> {
        Ok(&self.logits)
    }
}

/// Minimal spy core that records decoded prompts and media items without needing `script-engine`.
struct SpyCore {
    info: CoreInfo,
    tok: Tokenizer,
    row: DummyRow,
    recorded: Arc<Mutex<Vec<RecordedPrompt>>>,
    held: u64,
}

impl Core for SpyCore {
    fn info(&self) -> CoreInfo {
        self.info.clone()
    }

    fn begin(&mut self, _slot: usize, prompt: &[u32]) -> Result<usize, CoreError> {
        self.held = 0;
        let decoded = self.tok.decode(prompt, false).unwrap_or_default();
        self.recorded.lock().unwrap().push(RecordedPrompt {
            decoded,
            prompt_ids: prompt.to_vec(),
            media: Vec::new(),
        });
        Ok(0)
    }

    fn media(&mut self, _slot: usize, items: &[MediaItem]) -> Result<(), CoreError> {
        if let Some(last) = self.recorded.lock().unwrap().last_mut() {
            last.media = items.to_vec();
        }
        Ok(())
    }

    fn prefill(&mut self, _slot: usize, ids: &[u32], _last: bool) -> Result<(), CoreError> {
        self.held = self.held.saturating_add(ids.len() as u64);
        Ok(())
    }

    fn decode(&mut self, _slot: usize, step: Step<'_>) -> Result<Run, CoreError> {
        match step {
            Step::Force(ids) => {
                self.held = self.held.saturating_add(ids.len() as u64);
                Ok(ids.to_vec())
            }
            Step::Choose {
                chooser,
                prior,
                pos,
            } => {
                let id = chooser.choose(pos, prior, &self.row)?;
                self.held = self.held.saturating_add(1);
                Ok(vec![id])
            }
        }
    }

    fn end(&mut self, _slot: usize, _keep: Keep) -> Result<(), CoreError> {
        self.held = 0;
        Ok(())
    }

    fn held(&self, _slot: usize) -> u64 {
        self.held
    }
}

struct SpyApp {
    router: Router,
    state: Arc<AppState>,
    recorded: Arc<Mutex<Vec<RecordedPrompt>>>,
    _engine: EngineHandle,
}

fn spy_app(config: HttpConfig) -> SpyApp {
    let dir = script_pack();
    let kit = PromptKit::from_pack_dir(&dir, 4096, None).unwrap();
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let end_sampling_id = tok.token_to_id("<|content_model_end_sampling|>").unwrap();
    let info = CoreInfo {
        vocab_rows: kit.specials.defined_vocab,
        defined_vocab: kit.specials.defined_vocab,
        ctx_size: 4096,
        slots: 1,
        chunk: 2048,
        stop_ids: kit.specials.chat_stop_ids.clone(),
    };
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let row = DummyRow::peaked(info.vocab_rows, end_sampling_id);
    let core = SpyCore {
        info,
        tok,
        row,
        recorded: Arc::clone(&recorded),
        held: 0,
    };
    let metrics = Arc::new(Metrics::new(4096, 1));
    let engine = EngineHandle::spawn_with_core(core, SchedConfig::default(), Arc::clone(&metrics));
    let state = Arc::new(
        AppState::new(SERVED.to_owned(), Some(ApiKey::new(KEY)), metrics).with_config(config),
    );
    state.set_ready(kit.into_serving(engine.scheduler()));
    SpyApp {
        router: router(Arc::clone(&state)),
        state,
        recorded,
        _engine: engine,
    }
}

#[tokio::test]
async fn head_responses_auth_loading_ready_and_405() {
    // Loading state -> 503 with Retry-After and empty body.
    let metrics = Arc::new(Metrics::new(4096, 1));
    let loading_state = Arc::new(AppState::new(
        SERVED.into(),
        Some(ApiKey::new(KEY)),
        metrics,
    ));
    let loading_router = router(Arc::clone(&loading_state));

    // Unauthenticated HEAD -> 401 before readiness check.
    let (s, _, b) = send(&loading_router, head_req("/v1/responses", None)).await;
    assert_eq!(s, 401);
    assert!(b.is_empty(), "HEAD 401 body must be empty: {b}");

    // Authenticated HEAD while loading -> 503 with Retry-After: 2.
    let auth = format!("Bearer {KEY}");
    let (s, h, b) = send(&loading_router, head_req("/v1/responses", Some(&auth))).await;
    assert_eq!(s, 503);
    assert_eq!(h["retry-after"], "2");
    assert!(b.is_empty(), "HEAD 503 body must be empty: {b}");

    // Ready state -> 200 OK empty body; wrong auth -> 401; GET -> 405 Allow: POST, HEAD.
    let a = spy_app(HttpConfig::default());
    let (s, _, b) = send(&a.router, head_req("/v1/responses", None)).await;
    assert_eq!(s, 401);
    assert!(b.is_empty());

    let (s, _, b) = send(
        &a.router,
        head_req("/v1/responses", Some(&format!("Bearer {KEY}bad"))),
    )
    .await;
    assert_eq!(s, 401);
    assert!(b.is_empty());

    let (s, _, b) = send(&a.router, head_req("/v1/responses", Some(&auth))).await;
    assert_eq!(s, 200);
    assert!(b.is_empty());

    let get_req = Request::get("/v1/responses")
        .header("authorization", &auth)
        .body(Body::empty())
        .unwrap();
    let (s, h, b) = send(&a.router, get_req).await;
    assert_eq!(s, 405);
    assert_eq!(h["allow"], "POST, HEAD");
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["error"]["code"], "method_not_allowed");

    // Stopping -> 503.
    a.state.set_stopping();
    let (s, _, b) = send(&a.router, head_req("/v1/responses", Some(&auth))).await;
    assert_eq!(s, 503);
    assert!(b.is_empty());
}

#[tokio::test]
async fn consecutive_tool_calls_merge_into_single_assistant_turn() {
    let a = spy_app(HttpConfig::default());
    let body = json!({
        "model": SERVED,
        "instructions": "You are a coding agent.",
        "reasoning": {"effort": "ultra"},
        "tools": [
            {"type": "function", "name": "read_file", "description": "Read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
            {"type": "custom", "name": "apply_patch", "description": "Patch", "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"}}
        ],
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Inspect and fix main.rs"}]},
            {"type": "reasoning", "id": "rs_prev", "summary": [{"type": "summary_text", "text": "Should be skipped"}]},
            {"type": "function_call", "call_id": "call_1", "name": "read_file", "arguments": "{\"path\":\"main.rs\"}"},
            {"type": "custom_tool_call", "call_id": "call_2", "name": "apply_patch", "input": "*** Begin Patch\n+ok\n*** End Patch"},
            {"type": "function_call_output", "call_id": "call_1", "output": "fn main() {}"},
            {"type": "custom_tool_call_output", "call_id": "call_2", "output": "Patched."}
        ]
    });
    let (s, h, resp_body) = send(&a.router, post("/v1/responses", &body)).await;
    assert_eq!(s, 200, "{resp_body}");
    assert_eq!(h["x-hivengine-effort"], "max (0.99)");

    let rec = a.recorded.lock().unwrap();
    assert_eq!(rec.len(), 1);
    let rendered = &rec[0].decoded;

    // Reasoning item skipped cleanly.
    assert!(
        !rendered.contains("Should be skipped"),
        "prior reasoning item must be skipped: {rendered}"
    );
    // Consecutive function_call + custom_tool_call merged into ONE assistant message ->
    // exactly ONE <|content_model_end_sampling|> token in the prompt!
    assert_eq!(
        rendered.matches("<|content_model_end_sampling|>").count(),
        1,
        "consecutive tool calls must share one assistant turn: {rendered}"
    );
    // Both calls present, custom_tool_call wrapped as {"input": ...}.
    assert!(
        rendered.contains(r#"<|message_model|>read_file<|content_invoke_tool_json|>{"name":"read_file","args":{"path":"main.rs"}}<|end_message|>"#),
        "{rendered}"
    );
    assert!(
        rendered.contains(r#"<|message_model|>apply_patch<|content_invoke_tool_json|>{"name":"apply_patch","args":{"input":"*** Begin Patch\n+ok\n*** End Patch"}}<|end_message|>"#),
        "{rendered}"
    );
    // Both tool outputs resolved their tool names via call_id.
    assert!(
        rendered.contains("<|message_tool|>read_file<|content_text|>fn main() {}<|end_message|>"),
        "{rendered}"
    );
    assert!(
        rendered.contains("<|message_tool|>apply_patch<|content_text|>Patched.<|end_message|>"),
        "{rendered}"
    );
}

#[tokio::test]
async fn multimodal_input_image_accepted_in_user_and_tool_outputs() {
    let a = spy_app(HttpConfig::default());
    let png_1x1 = fixture_data_url("png_rgb_1x1.png", "image/png");
    let png_41x79 = fixture_data_url("png_rgb_41x79.png", "image/png");
    let jpg_1x1 = fixture_data_url("jpeg_420_1x1.jpeg", "image/jpeg");

    let body = json!({
        "model": SERVED,
        "tools": [
            {"type": "function", "name": "view_image", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
            {"type": "custom", "name": "inspect_screen", "description": "Inspect"}
        ],
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Compare screenshots"},
                    {"type": "input_image", "image_url": png_1x1, "detail": "high"}
                ]
            },
            {"type": "function_call", "call_id": "c_img1", "name": "view_image", "arguments": "{\"path\":\"a.png\"}"},
            {"type": "custom_tool_call", "call_id": "c_img2", "name": "inspect_screen", "input": "capture"},
            {
                "type": "function_call_output",
                "call_id": "c_img1",
                "output": [
                    {"type": "input_text", "text": "tool shot 1"},
                    {"type": "input_image", "image_url": png_41x79}
                ]
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "c_img2",
                "output": [
                    {"type": "input_image", "image_url": jpg_1x1}
                ]
            }
        ]
    });
    let (s, _, resp_body) = send(&a.router, post("/v1/responses", &body)).await;
    assert_eq!(s, 200, "{resp_body}");

    {
        let rec = a.recorded.lock().unwrap();
        assert_eq!(rec.len(), 1);
        let media = &rec[0].media;
        assert_eq!(media.len(), 3, "expected 1 user image + 2 tool images");
        assert_eq!((media[0].rows, media[0].cols), (1, 1));
        assert_eq!((media[1].rows, media[1].cols), (41, 79));
        assert_eq!((media[2].rows, media[2].cols), (1, 1));

        // Placeholder expansion: 1x1 -> 1 token, 41x79 -> ceil(41/40)*ceil(79/40) = 4 tokens, 1x1 -> 1 token.
        let tok = Tokenizer::from_file(script_pack().join("tokenizer.json")).unwrap();
        let placeholder_id = tok.token_to_id("<|unused_200054|>").unwrap();
        let ph_count = rec[0]
            .prompt_ids
            .iter()
            .filter(|&&id| id == placeholder_id)
            .count();
        assert_eq!(ph_count, 1 + 4 + 1);
    }

    // Network URLs are refused with 400 and never echo secret bytes.
    let secret = "SECRET_IMAGE_TOKEN_XYZ";
    let bad = json!({
        "input": [{
            "type": "message",
            "role": "user",
            "content": [{"type": "input_image", "image_url": format!("https://example.com/{secret}.png")}]
        }]
    });
    let (s, _, err_body) = send(&a.router, post("/v1/responses", &bad)).await;
    assert_eq!(s, 400, "{err_body}");
    assert!(!err_body.contains(secret), "leaked URL secret: {err_body}");
}

#[tokio::test]
async fn body_limit_413_enforced_on_responses() {
    const LIMIT: usize = 512;
    let a = spy_app(HttpConfig {
        max_body_bytes: LIMIT,
        ..HttpConfig::default()
    });

    // Under limit -> 200.
    let small = json!({"input": "ok"});
    let (s, _, b) = send(&a.router, post("/v1/responses", &small)).await;
    assert_eq!(s, 200, "{b}");

    // Over limit -> 413 request_too_large.
    let big = json!({"input": "x".repeat(LIMIT)});
    assert!(big.to_string().len() > LIMIT);
    let (s, _, b) = send(&a.router, post("/v1/responses", &big)).await;
    assert_eq!(s, 413, "{b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["error"]["code"], "request_too_large");

    // Wrong model -> 404 model_not_found.
    let wrong_model = json!({"model": "nonexistent-model", "input": "hi"});
    let (s, _, b) = send(&a.router, post("/v1/responses", &wrong_model)).await;
    assert_eq!(s, 404, "{b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["error"]["code"], "model_not_found");
}

#[cfg(feature = "script-engine")]
mod scripted {
    use std::time::Duration;

    use serve::script_core::{ScriptCore, ScriptRule, ScriptSpec};
    use serve::tokenizer::stop_ids_from_dir;

    use super::*;

    fn spec() -> ScriptSpec {
        serde_json::from_str(&std::fs::read_to_string(script_pack().join("script.json")).unwrap())
            .unwrap()
    }

    struct ScriptApp {
        router: Router,
        metrics: Arc<Metrics>,
        _engine: EngineHandle,
    }

    fn app_with(spec: ScriptSpec, keepalive: Duration) -> ScriptApp {
        let dir = script_pack();
        let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let stops = stop_ids_from_dir(&dir).unwrap();
        let sched = spec.sched_config();
        let core = ScriptCore::from_spec(spec, tok, stops, 4096, 1);
        let metrics = Arc::new(Metrics::new(4096, 1));
        let engine = EngineHandle::spawn_with_core(core, sched, Arc::clone(&metrics));
        let kit = PromptKit::from_pack_dir(&dir, 4096, None).unwrap();
        let state = Arc::new(
            AppState::new(
                SERVED.to_owned(),
                Some(ApiKey::new(KEY)),
                Arc::clone(&metrics),
            )
            .with_config(HttpConfig {
                keepalive,
                ..HttpConfig::default()
            }),
        );
        state.set_ready(kit.into_serving(engine.scheduler()));
        ScriptApp {
            router: router(state),
            metrics,
            _engine: engine,
        }
    }

    fn app() -> ScriptApp {
        app_with(spec(), Duration::from_secs(5))
    }

    /// Parse `event: <type>\ndata: <json>\n\n` frames, ignoring `: keepalive` comments.
    fn parse_sse(body: &str) -> Vec<(String, Value)> {
        let mut out = Vec::new();
        for block in body.split("\n\n") {
            let block = block.trim();
            if block.is_empty() || block.starts_with(':') {
                continue;
            }
            let mut ev_name = None;
            let mut data_line = None;
            for line in block.lines() {
                if let Some(ev) = line.strip_prefix("event: ") {
                    ev_name = Some(ev.to_owned());
                } else if let Some(d) = line.strip_prefix("data: ") {
                    data_line = Some(d.to_owned());
                }
            }
            let ev_name = ev_name.expect("SSE block missing event: line");
            let data_str = data_line.expect("SSE block missing data: line");
            let data: Value = serde_json::from_str(&data_str).expect("SSE data must be valid JSON");
            assert_eq!(
                data["type"].as_str(),
                Some(ev_name.as_str()),
                "event: header must match data.type: {block}"
            );
            out.push((ev_name, data));
        }
        // Check strictly monotonic 0..N sequence_number across all events.
        for (i, (_, v)) in out.iter().enumerate() {
            assert_eq!(
                v["sequence_number"].as_u64(),
                Some(i as u64),
                "non-monotonic sequence_number at event {i}: {v}"
            );
        }
        out
    }

    #[tokio::test]
    async fn stream_and_plain_reasoning_plus_text_parity_and_silent_codex_fields() {
        let a = app();
        let codex_meta = json!({
            "model": SERVED,
            "instructions": "Be accurate.",
            "input": "What is 19x23?",
            "temperature": 0,
            "reasoning": {"effort": "high", "summary": "auto"},
            "previous_response_id": "resp_old_123",
            "store": false,
            "include": ["reasoning.encrypted_content"],
            "client_metadata": {"client": "codex-cli", "version": "0.171"},
            "service_tier": "default",
            "codex_output_schema": {"type": "object"},
            "stream_options": {"include_obfuscation": false},
            "prompt_cache_key": "thread-1",
            "text": {"verbosity": "medium", "format": {"type": "text"}},
            "truncation": "disabled",
            "metadata": {"turn": "1"},
            "safety_identifier": "local",
            "context_management": [],
            "prompt_cache_retention": "in-memory",
            "user": "dev",
            "stream": true
        });
        let (s, h, stream_body) = send(&a.router, post("/v1/responses", &codex_meta)).await;
        assert_eq!(s, 200, "{stream_body}");
        assert_eq!(h["content-type"], "text/event-stream");
        assert_eq!(h["cache-control"], "no-cache");
        assert!(
            h.get("x-hivengine-ignored").is_none(),
            "standard Codex metadata fields must be silently ignored: {:?}",
            h.get("x-hivengine-ignored")
        );
        assert_eq!(h["x-hivengine-effort"], "high (0.9)");

        let events = parse_sse(&stream_body);
        assert_eq!(events[0].0, "response.created");
        assert_eq!(events[1].0, "response.in_progress");
        assert_eq!(events.last().unwrap().0, "response.completed");

        let resp_id = events[0].1["response"]["id"].as_str().unwrap();
        assert!(resp_id.starts_with("resp_"));

        let mut reasoning_deltas = String::new();
        let mut text_deltas = String::new();
        let mut seen_types = Vec::new();
        for (ty, ev) in &events {
            seen_types.push(ty.as_str());
            if ty == "response.reasoning_summary_text.delta" {
                reasoning_deltas.push_str(ev["delta"].as_str().unwrap());
            } else if ty == "response.output_text.delta" {
                text_deltas.push_str(ev["delta"].as_str().unwrap());
            }
        }
        assert_eq!(reasoning_deltas, "Fine.");
        assert_eq!(text_deltas, "437");
        for required in [
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.reasoning_summary_text.delta",
            "response.reasoning_summary_text.done",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ] {
            assert!(
                seen_types.contains(&required),
                "missing SSE event {required} in {seen_types:?}"
            );
        }

        let completed = &events.last().unwrap().1["response"];
        assert_eq!(completed["status"], "completed");
        assert!(completed["incomplete_details"].is_null());
        assert_eq!(completed["model"], SERVED);
        let out = completed["output"].as_array().unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0]["type"], "reasoning");
        assert_eq!(out[0]["summary"][0]["text"], "Fine.");
        assert_eq!(out[1]["type"], "message");
        assert_eq!(out[1]["content"][0]["text"], "437");

        // Plain (stream: false) matches the exact same output structure.
        let mut plain_req = codex_meta.clone();
        plain_req["stream"] = json!(false);
        let (s, _, plain_body) = send(&a.router, post("/v1/responses", &plain_req)).await;
        assert_eq!(s, 200, "{plain_body}");
        let plain: Value = serde_json::from_str(&plain_body).unwrap();
        assert_eq!(plain["object"], "response");
        assert_eq!(plain["status"], "completed");
        assert_eq!(plain["output"][0]["type"], "reasoning");
        assert_eq!(plain["output"][0]["summary"][0]["text"], "Fine.");
        assert_eq!(plain["output"][1]["type"], "message");
        assert_eq!(plain["output"][1]["content"][0]["text"], "437");
        assert!(
            plain["usage"]["output_tokens_details"]["reasoning_tokens"]
                .as_u64()
                .unwrap()
                > 0
        );
    }

    #[tokio::test]
    async fn incremental_function_call_arguments_stream_across_multiple_deltas() {
        let mut sp = spec();
        sp.rules.insert(
            0,
            ScriptRule {
                when: "@@longcall@@".into(),
                emit: Some(
                    concat!(
                        "<|message_model|><|content_thinking|>Running command.<|end_message|>",
                        "<|message_model|>exec_command<|content_invoke_tool_json|>",
                        r#"{"name":"exec_command","args":{"cmd":"echo hello incremental streaming world from hivengine","workdir":"/workspace/project","timeout_ms":15000}}"#,
                        "<|end_message|><|content_model_end_sampling|>"
                    )
                    .into(),
                ),
                rows: None,
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            },
        );
        let a = app_with(sp, Duration::from_secs(5));

        // Test both flat Responses function tool AND nested Chat-style function tool.
        let req = json!({
            "input": "@@longcall@@",
            "stream": true,
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "description": "Run a shell command",
                    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
                },
                {
                    "type": "function",
                    "function": {
                        "name": "other_tool",
                        "description": "Nested schema form",
                        "parameters": {"type": "object"}
                    }
                }
            ]
        });
        let (s, _, body) = send(&a.router, post("/v1/responses", &req)).await;
        assert_eq!(s, 200, "{body}");

        let events = parse_sse(&body);
        let mut arg_deltas = Vec::new();
        let mut done_args = None;
        let mut fc_item_id = None;
        for (ty, ev) in &events {
            if ty == "response.output_item.added" && ev["item"]["type"] == "function_call" {
                fc_item_id = Some(ev["item"]["id"].as_str().unwrap().to_owned());
                assert_eq!(ev["item"]["name"], "exec_command");
            } else if ty == "response.function_call_arguments.delta" {
                assert_eq!(
                    ev["item_id"].as_str(),
                    fc_item_id.as_deref(),
                    "delta item_id mismatch"
                );
                arg_deltas.push(ev["delta"].as_str().unwrap().to_owned());
            } else if ty == "response.function_call_arguments.done" {
                done_args = Some(ev["arguments"].as_str().unwrap().to_owned());
            }
        }

        assert!(
            arg_deltas.len() >= 3,
            "expected incremental function_call_arguments.delta fragments from T1, got {:?}",
            arg_deltas
        );
        let joined = arg_deltas.concat();
        assert_eq!(done_args.as_deref(), Some(joined.as_str()));
        let parsed: Value = serde_json::from_str(&joined).unwrap();
        assert_eq!(
            parsed,
            json!({
                "cmd": "echo hello incremental streaming world from hivengine",
                "workdir": "/workspace/project",
                "timeout_ms": 15000
            })
        );

        let completed = &events.last().unwrap().1["response"];
        assert_eq!(completed["status"], "completed");
        let fc = completed["output"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "function_call")
            .unwrap();
        assert_eq!(fc["name"], "exec_command");
        assert_eq!(fc["arguments"], joined);
    }

    #[tokio::test]
    async fn custom_tool_stream_unwrap_and_roundtrip() {
        let mut sp = spec();
        let patch_text =
            "*** Begin Patch\n*** Update File: lib.rs\n@@\n-old\n+new \"quoted\"\n*** End Patch";
        let args_json = serde_json::to_string(&json!({
            "name": "apply_patch",
            "args": {"input": patch_text}
        }))
        .unwrap();
        sp.rules.insert(
            0,
            ScriptRule {
                when: "@@apply_patch_turn1@@".into(),
                emit: Some(format!(
                    "<|message_model|><|content_thinking|>Editing file.<|end_message|><|message_model|>apply_patch<|content_invoke_tool_json|>{args_json}<|end_message|><|content_model_end_sampling|>"
                )),
                rows: None,
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            },
        );
        sp.rules.insert(
            1,
            ScriptRule {
                when: "Patch applied successfully.".into(),
                emit: Some(
                    "<|message_model|><|content_text|>All patched!<|end_message|><|content_model_end_sampling|>"
                        .into(),
                ),
                rows: None,
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            },
        );
        let a = app_with(sp, Duration::from_secs(5));

        // Turn 1: declare custom tool, stream unwrapped custom_tool_call_input deltas.
        let tools = json!([{
            "type": "custom",
            "name": "apply_patch",
            "description": "Apply a unified patch",
            "format": {"type": "grammar", "syntax": "lark", "definition": "start: /.+/"}
        }]);
        let turn1 = json!({
            "input": "@@apply_patch_turn1@@",
            "tools": tools,
            "tool_choice": {"type": "custom", "name": "apply_patch"},
            "stream": true
        });
        let (s, _, body) = send(&a.router, post("/v1/responses", &turn1)).await;
        assert_eq!(s, 200, "{body}");

        let events = parse_sse(&body);
        let mut custom_deltas = Vec::new();
        let mut done_input = None;
        let mut ctc_item_id = None;
        for (ty, ev) in &events {
            if ty == "response.output_item.added" && ev["item"]["type"] == "custom_tool_call" {
                ctc_item_id = Some(ev["item"]["id"].as_str().unwrap().to_owned());
                assert_eq!(ev["item"]["name"], "apply_patch");
            } else if ty == "response.custom_tool_call_input.delta" {
                assert_eq!(ev["item_id"].as_str(), ctc_item_id.as_deref());
                custom_deltas.push(ev["delta"].as_str().unwrap().to_owned());
            } else if ty == "response.custom_tool_call_input.done" {
                done_input = Some(ev["input"].as_str().unwrap().to_owned());
            }
        }
        assert!(
            custom_deltas.len() >= 2,
            "expected incremental custom_tool_call_input.delta chunks, got {:?}",
            custom_deltas
        );
        assert_eq!(custom_deltas.concat(), patch_text);
        assert_eq!(done_input.as_deref(), Some(patch_text));

        let completed = &events.last().unwrap().1["response"];
        let ctc = completed["output"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "custom_tool_call")
            .unwrap();
        let call_id = ctc["call_id"].as_str().unwrap().to_owned();
        assert_eq!(ctc["name"], "apply_patch");
        assert_eq!(ctc["input"], patch_text);

        // Turn 2: feed custom_tool_call + custom_tool_call_output back in input history.
        let turn2 = json!({
            "tools": tools,
            "stream": false,
            "input": [
                {"type": "message", "role": "user", "content": "Update lib.rs"},
                {"type": "custom_tool_call", "call_id": call_id, "name": "apply_patch", "input": patch_text},
                {"type": "custom_tool_call_output", "call_id": call_id, "output": "Patch applied successfully."}
            ]
        });
        let (s, _, body2) = send(&a.router, post("/v1/responses", &turn2)).await;
        assert_eq!(s, 200, "{body2}");
        let v2: Value = serde_json::from_str(&body2).unwrap();
        assert_eq!(v2["status"], "completed");
        assert_eq!(v2["output"][0]["type"], "message");
        assert_eq!(v2["output"][0]["content"][0]["text"], "All patched!");
    }

    #[tokio::test]
    async fn finish_length_with_zero_tools_emits_response_incomplete() {
        let mut sp = spec();
        sp.rules.insert(
            0,
            ScriptRule {
                when: "@@verbose@@".into(),
                emit: Some(
                    "<|message_model|><|content_text|>one two three four five six seven eight nine ten eleven twelve<|end_message|><|content_model_end_sampling|>"
                        .into(),
                ),
                rows: None,
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            },
        );
        let a = app_with(sp, Duration::from_secs(5));

        // Streaming: must end with `response.incomplete` and reason `max_output_tokens`.
        let (s, _, body) = send(
            &a.router,
            post(
                "/v1/responses",
                &json!({"input": "@@verbose@@", "max_output_tokens": 5, "stream": true}),
            ),
        )
        .await;
        assert_eq!(s, 200, "{body}");
        let events = parse_sse(&body);
        let (last_ty, last_ev) = events.last().unwrap();
        assert_eq!(last_ty, "response.incomplete");
        assert_eq!(last_ev["response"]["status"], "incomplete");
        assert_eq!(
            last_ev["response"]["incomplete_details"],
            json!({"reason": "max_output_tokens"})
        );

        // Plain (non-streaming): status "incomplete" + incomplete_details.
        let (s, _, plain_body) = send(
            &a.router,
            post(
                "/v1/responses",
                &json!({"input": "@@verbose@@", "max_output_tokens": 5, "stream": false}),
            ),
        )
        .await;
        assert_eq!(s, 200, "{plain_body}");
        let plain: Value = serde_json::from_str(&plain_body).unwrap();
        assert_eq!(plain["status"], "incomplete");
        assert_eq!(
            plain["incomplete_details"],
            json!({"reason": "max_output_tokens"})
        );
    }

    #[tokio::test]
    async fn usage_reports_cached_and_reasoning_tokens_and_feeds_stats() {
        let a = app_with(
            ScriptSpec {
                fake_prefix_reuse: true,
                ..spec()
            },
            Duration::from_secs(5),
        );
        let prefix = "shared context words ".repeat(40);
        let secret = "private-responses-prompt-sentinel";

        // Turn 1: cold cache (cached_tokens == 0), reasoning_tokens > 0.
        let (s, _, b1) = send(
            &a.router,
            post(
                "/v1/responses",
                &json!({"input": format!("{prefix}{secret}"), "stream": false}),
            ),
        )
        .await;
        assert_eq!(s, 200, "{b1}");
        let r1: Value = serde_json::from_str(&b1).unwrap();
        let u1 = &r1["usage"];
        assert!(u1["input_tokens"].as_u64().unwrap() > 0);
        assert_eq!(u1["input_tokens_details"]["cached_tokens"], 0);
        assert!(u1["output_tokens"].as_u64().unwrap() > 0);
        assert!(
            u1["output_tokens_details"]["reasoning_tokens"]
                .as_u64()
                .unwrap()
                > 0
        );
        assert_eq!(
            u1["total_tokens"],
            u1["input_tokens"].as_u64().unwrap() + u1["output_tokens"].as_u64().unwrap()
        );

        // Turn 2: same prefix -> cached_tokens > 0!
        let (s, _, b2) = send(
            &a.router,
            post(
                "/v1/responses",
                &json!({"input": format!("{prefix}{secret} followup"), "stream": true}),
            ),
        )
        .await;
        assert_eq!(s, 200, "{b2}");
        let evs2 = parse_sse(&b2);
        let u2 = &evs2.last().unwrap().1["response"]["usage"];
        let cached2 = u2["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap();
        assert!(cached2 > 0, "expected cached_tokens > 0 on turn 2: {u2}");
        assert!(
            u2["output_tokens_details"]["reasoning_tokens"]
                .as_u64()
                .unwrap()
                > 0
        );

        // Verify /stats recorded both turns under route = "responses" with zero prompt leakage.
        let stats_req = Request::get("/stats")
            .header("authorization", format!("Bearer {KEY}"))
            .body(Body::empty())
            .unwrap();
        let (s, _, stats_body) = send(&a.router, stats_req).await;
        assert_eq!(s, 200);
        assert!(!stats_body.contains(secret), "stats leaked prompt text");
        let stats: Value = serde_json::from_str(&stats_body).unwrap();
        let recent = stats["recent"].as_array().unwrap();
        assert_eq!(recent.len(), 2);
        assert_eq!(recent[0]["route"], "responses");
        assert_eq!(recent[0]["stream"], true);
        assert_eq!(recent[0]["cached_n"], cached2);
        assert_eq!(recent[1]["route"], "responses");
        assert_eq!(recent[1]["stream"], false);
        assert_eq!(recent[1]["cached_n"], 0);
    }

    #[tokio::test]
    async fn engine_error_emits_response_failed_and_keepalive_fires_on_slow_stream() {
        let a = app_with(spec(), Duration::from_millis(20));

        // Streaming engine error -> response.failed event.
        let (s, _, b) = send(
            &a.router,
            post(
                "/v1/responses",
                &json!({"input": "@@boom@@", "stream": true}),
            ),
        )
        .await;
        assert_eq!(s, 200, "{b}");
        let evs = parse_sse(&b);
        let (last_ty, last_ev) = evs.last().unwrap();
        assert_eq!(last_ty, "response.failed");
        assert_eq!(last_ev["response"]["status"], "failed");
        assert_eq!(last_ev["response"]["error"]["code"], "engine_error");

        // Non-streaming engine error -> HTTP 500 JSON error.
        let (s, _, b) = send(
            &a.router,
            post(
                "/v1/responses",
                &json!({"input": "@@boom@@", "stream": false}),
            ),
        )
        .await;
        assert_eq!(s, 500, "{b}");
        let v: Value = serde_json::from_str(&b).unwrap();
        assert_eq!(v["error"]["code"], "engine_error");

        // Slow stream with 20ms keepalive emits `: keepalive` comments cleanly.
        let (s, _, b) = send(
            &a.router,
            post(
                "/v1/responses",
                &json!({"input": "@@slow@@", "stream": true}),
            ),
        )
        .await;
        assert_eq!(s, 200);
        assert!(b.contains(": keepalive\n\n"), "expected keepalive comment");
        let evs = parse_sse(&b);
        assert_eq!(evs.last().unwrap().0, "response.completed");
        assert!(a.metrics.snapshot().request_success_total >= 1);
    }

    #[tokio::test]
    async fn dropping_stream_body_cancels_in_flight_turn() {
        let a = app_with(spec(), Duration::from_secs(5));
        let resp = a
            .router
            .clone()
            .oneshot(post(
                "/v1/responses",
                &json!({"input": "@@slow@@", "stream": true}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), 200);
        // Drop the body before consuming the stream -> CancelGuard cancels the slot.
        drop(resp);

        let t0 = std::time::Instant::now();
        while a.metrics.snapshot().request_cancelled_total == 0 {
            assert!(
                t0.elapsed() < Duration::from_secs(5),
                "expected CancelGuard cancellation after dropping response stream"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(a.metrics.snapshot().request_cancelled_total, 1);
    }

    #[tokio::test]
    async fn finish_length_mid_tool_call_is_incomplete_while_completed_tool_call_is_completed() {
        let mut sp = spec();
        sp.rules.insert(
            0,
            ScriptRule {
                when: "@@cut_call@@".into(),
                emit: Some(
                    concat!(
                        "<|message_model|>exec_command<|content_invoke_tool_json|>",
                        r#"{"name":"exec_command","args":{"cmd":"echo a very long command string that will be truncated mid json arguments"}}"#,
                        "<|end_message|><|content_model_end_sampling|>"
                    )
                    .into(),
                ),
                rows: None,
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            },
        );
        sp.rules.insert(
            1,
            ScriptRule {
                when: "@@done_call_then_text@@".into(),
                emit: Some(
                    concat!(
                        "<|message_model|>exec_command<|content_invoke_tool_json|>",
                        r#"{"name":"exec_command","args":{"cmd":"ls"}}"#,
                        "<|end_message|><|message_model|><|content_text|>trailing verbose words one two three four five six seven eight<|end_message|><|content_model_end_sampling|>"
                    )
                    .into(),
                ),
                rows: None,
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            },
        );
        let a = app_with(sp, Duration::from_secs(5));
        let tok = Tokenizer::from_file(script_pack().join("tokenizer.json")).unwrap();
        let tools = json!([{
            "type": "function",
            "name": "exec_command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
        }]);

        // Truncated inside tool-call args -> 0 completed tool calls -> response.incomplete.
        let cut_budget = tok
            .encode(
                concat!(
                    "<|message_model|>exec_command<|content_invoke_tool_json|>",
                    r#"{"name":"exec_command","args":{"cmd":"echo a very"#
                ),
                false,
            )
            .unwrap()
            .get_ids()
            .len();
        let (s, _, b) = send(
            &a.router,
            post(
                "/v1/responses",
                &json!({"input": "@@cut_call@@", "tools": tools, "max_output_tokens": cut_budget, "stream": true}),
            ),
        )
        .await;
        assert_eq!(s, 200, "{b}");
        let evs = parse_sse(&b);
        assert_eq!(evs.last().unwrap().0, "response.incomplete");
        assert_eq!(evs.last().unwrap().1["response"]["status"], "incomplete");

        // Completed tool call followed by Finish::Length in trailing text -> response.completed.
        let after_call_budget = tok
            .encode(
                concat!(
                    "<|message_model|>exec_command<|content_invoke_tool_json|>",
                    r#"{"name":"exec_command","args":{"cmd":"ls"}}"#,
                    "<|end_message|><|message_model|><|content_text|>trailing"
                ),
                false,
            )
            .unwrap()
            .get_ids()
            .len();
        let (s, _, b) = send(
            &a.router,
            post(
                "/v1/responses",
                &json!({"input": "@@done_call_then_text@@", "tools": tools, "max_output_tokens": after_call_budget, "stream": true}),
            ),
        )
        .await;
        assert_eq!(s, 200, "{b}");
        let evs = parse_sse(&b);
        assert_eq!(evs.last().unwrap().0, "response.completed");
        assert_eq!(evs.last().unwrap().1["response"]["status"], "completed");
    }
}
