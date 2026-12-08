#![cfg(feature = "script-engine")]
//! HTTP surface tests over the script core, in-process (`tower::ServiceExt::oneshot`)
//! and over a loopback socket.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{Request, Response, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use serve::cli::ApiKey;
use serve::engine_thread::EngineHandle;
use serve::http::{AppState, HttpConfig, PromptKit, router};
use serve::metrics::Metrics;
use serve::script_core::{ScriptCore, ScriptRule, ScriptSpec};
use serve::tokenizer::stop_ids_from_dir;
use tokenizers::Tokenizer;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tower::ServiceExt;

const KEY: &str = "test-key-7f3a";
const SERVED: &str = "inkling2-mini-hrnax";

fn pack() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/packs/script")
}

fn spec() -> ScriptSpec {
    serde_json::from_str(&std::fs::read_to_string(pack().join("script.json")).unwrap()).unwrap()
}

struct App {
    state: Arc<AppState>,
    router: Router,
    _engine: EngineHandle,
    metrics: Arc<Metrics>,
}

fn app_with(spec: ScriptSpec, ctx: u64, slots: usize, keepalive: Duration) -> App {
    app_built(spec, ctx, slots, |s| {
        s.with_config(HttpConfig {
            keepalive,
            ..HttpConfig::default()
        })
    })
}

/// The harness, with `f` adjusting the state before it is shared.
fn app_built(
    spec: ScriptSpec,
    ctx: u64,
    slots: usize,
    f: impl FnOnce(AppState) -> AppState,
) -> App {
    let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();
    let stops = stop_ids_from_dir(&pack()).unwrap();
    let sched = spec.sched_config();
    let core = ScriptCore::from_spec(spec, tok, stops, ctx, slots);
    let metrics = Arc::new(Metrics::new(ctx, slots));
    let engine = EngineHandle::spawn_with_core(core, sched, Arc::clone(&metrics));
    let kit = PromptKit::from_pack_dir(&pack(), ctx, None).unwrap();
    let state = Arc::new(f(AppState::new(
        SERVED.to_owned(),
        Some(ApiKey::new(KEY)),
        Arc::clone(&metrics),
    )));
    state.set_ready(kit.into_serving(engine.scheduler()));
    App {
        router: router(Arc::clone(&state)),
        state,
        _engine: engine,
        metrics,
    }
}

fn app() -> App {
    app_with(spec(), 4096, 1, Duration::from_secs(5))
}

fn post(path: &str, body: &Value) -> Request<Body> {
    Request::post(path)
        .header("authorization", format!("Bearer {KEY}"))
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap()
}

fn get(path: &str) -> Request<Body> {
    Request::get(path)
        .header("authorization", format!("Bearer {KEY}"))
        .body(Body::empty())
        .unwrap()
}

async fn send(app: &App, req: Request<Body>) -> (StatusCode, axum::http::HeaderMap, String) {
    let resp: Response<Body> = app.router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8(bytes.to_vec()).unwrap())
}

fn user(text: &str) -> Value {
    json!([{"role": "user", "content": text}])
}

/// The `data:` payloads of an SSE body, in order (`[DONE]` kept as a string).
fn events(body: &str) -> Vec<Value> {
    body.split("\n\n")
        .filter_map(|e| e.strip_prefix("data: "))
        .map(|d| {
            if d == "[DONE]" {
                Value::String("[DONE]".into())
            } else {
                serde_json::from_str(d).unwrap()
            }
        })
        .collect()
}

/// Fold chat chunks back into a message (the client's view of §6.2).
fn fold_chunks(chunks: &[Value]) -> (String, String, Vec<(String, String, String)>, String) {
    let (mut reasoning, mut content, mut finish) = (String::new(), String::new(), String::new());
    let mut calls: Vec<(String, String, String)> = Vec::new();
    for c in chunks {
        let Some(choice) = c["choices"].get(0) else {
            continue;
        };
        let d = &choice["delta"];
        if let Some(t) = d["reasoning_content"].as_str() {
            reasoning.push_str(t);
        }
        if let Some(t) = d["content"].as_str() {
            content.push_str(t);
        }
        if let Some(tc) = d["tool_calls"].as_array() {
            for t in tc {
                let i = t["index"].as_u64().unwrap() as usize;
                if i == calls.len() {
                    calls.push((
                        t["id"].as_str().unwrap().to_owned(),
                        t["function"]["name"].as_str().unwrap().to_owned(),
                        String::new(),
                    ));
                }
                calls[i]
                    .2
                    .push_str(t["function"]["arguments"].as_str().unwrap());
            }
        }
        if let Some(f) = choice["finish_reason"].as_str() {
            finish = f.to_owned();
        }
    }
    (reasoning, content, calls, finish)
}

fn error_shape(body: &str, code: &str) -> Value {
    let v: Value = serde_json::from_str(body).unwrap();
    let e = &v["error"];
    assert!(e["message"].is_string(), "{body}");
    assert!(e["type"].is_string(), "{body}");
    assert_eq!(e["code"], code, "{body}");
    v
}

async fn wait_for(timeout: Duration, mut pred: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while !pred() {
        assert!(
            t0.elapsed() < timeout,
            "condition not reached in {timeout:?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn models_row_is_the_contracts() {
    let a = app();
    let (s, _, b) = send(&a, get("/v1/models")).await;
    assert_eq!(s, 200);
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(
        v,
        json!({"object":"list","data":[{"id":SERVED,"object":"model","owned_by":"hivengine","state":"ready"}]})
    );
    let (s, _, b) = send(&a, get(&format!("/v1/models/{SERVED}"))).await;
    assert_eq!(s, 200);
    assert_eq!(serde_json::from_str::<Value>(&b).unwrap()["state"], "ready");
    let (s, _, b) = send(&a, get("/v1/models/other")).await;
    assert_eq!(s, 404);
    error_shape(&b, "model_not_found");
    let (s, _, b) = send(&a, get("/health")).await;
    assert_eq!((s.as_u16(), b.as_str()), (200, r#"{"status":"ok"}"#));
    a.state.set_stopping();
    let (_, _, b) = send(&a, get("/v1/models")).await;
    assert!(b.contains(r#""state":"stopping""#));
    let (s, _, _) = send(&a, get("/health")).await;
    assert_eq!(s, 503);
}

#[tokio::test]
async fn every_route_needs_the_key() {
    // One deliberate exception: `GET /dashboard` (exact path) is answered without the key, because
    // a browser cannot send the header on navigation. It is a constant page with no engine data;
    // its data comes from `/stats`, which needs the key (below). Any other method on `/dashboard`,
    // and any other path near it, still needs the key.
    let a = app();
    let paths = [
        ("GET", "/v1/models"),
        ("GET", "/v1/models/x"),
        ("GET", "/health"),
        ("GET", "/metrics"),
        ("GET", "/stats"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/completions"),
        ("GET", "/nope"),
        ("POST", "/dashboard"),
        ("GET", "/dashboard/"),
    ];
    let bad: [Option<String>; 4] = [
        None,
        Some(format!("Bearer {KEY}x")),
        Some(format!("Basic {KEY}")),
        Some("Bearer".into()),
    ];
    for (m, p) in paths {
        for auth in &bad {
            let mut r = Request::builder().method(m).uri(p);
            if let Some(h) = auth {
                r = r.header("authorization", h);
            }
            let (s, _, b) = send(&a, r.body(Body::from("{}")).unwrap()).await;
            assert_eq!(s, 401, "{m} {p} {auth:?}");
            let v: Value = serde_json::from_str(&b).unwrap();
            assert_eq!(v["error"]["type"], "invalid_request_error");
            assert_eq!(v["error"]["code"], "invalid_api_key");
            assert!(!b.contains(KEY));
        }
    }
    // The scheme word in any case.
    let r = Request::get("/v1/models")
        .header("authorization", format!("bEARER {KEY}"))
        .body(Body::empty())
        .unwrap();
    assert_eq!(send(&a, r).await.0, 200);
    // 401s are not counted as rejected requests.
    assert_eq!(a.metrics.snapshot().request_rejected_total, 0);
    // The exception itself.
    let r = Request::get("/dashboard").body(Body::empty()).unwrap();
    assert_eq!(send(&a, r).await.0, 200);
}

#[tokio::test]
async fn loading_gives_503() {
    let metrics = Arc::new(Metrics::new(4096, 1));
    let state = Arc::new(AppState::new(
        SERVED.into(),
        Some(ApiKey::new(KEY)),
        Arc::clone(&metrics),
    ));
    let r = router(Arc::clone(&state));
    let resp = r
        .clone()
        .oneshot(post(
            "/v1/chat/completions",
            &json!({"messages": user("hi")}),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), 503);
    assert_eq!(resp.headers()["retry-after"], "2");
    let b = resp.into_body().collect().await.unwrap().to_bytes();
    error_shape(std::str::from_utf8(&b).unwrap(), "model_loading");
    let resp = r.clone().oneshot(get("/v1/models")).await.unwrap();
    let b = resp.into_body().collect().await.unwrap().to_bytes();
    assert!(
        std::str::from_utf8(&b)
            .unwrap()
            .contains(r#""state":"loading""#)
    );
    let resp = r.oneshot(get("/health")).await.unwrap();
    assert_eq!(resp.status(), 503);
    assert_eq!(metrics.snapshot().request_rejected_total, 1);
}

#[tokio::test]
async fn chat_stream_chunk_shapes() {
    let a = app();
    let (s, h, b) = send(
        &a,
        post(
            "/v1/chat/completions",
            &json!({"messages": user("What is 19×23?"), "stream": true,
                    "stream_options": {"include_usage": true}, "temperature": 0}),
        ),
    )
    .await;
    assert_eq!(s, 200);
    assert_eq!(h["content-type"], "text/event-stream");
    let ev = events(&b);
    assert_eq!(ev.last().unwrap(), "[DONE]");
    let chunks = &ev[..ev.len() - 1];
    let id = chunks[0]["id"].as_str().unwrap();
    assert!(id.starts_with("chatcmpl-"));
    for c in chunks {
        assert_eq!(c["id"], id);
        assert_eq!(c["object"], "chat.completion.chunk");
        assert_eq!(c["model"], SERVED);
        assert!(
            c["system_fingerprint"]
                .as_str()
                .unwrap()
                .starts_with("hivengine-0.5.0-")
        );
        assert!(c["created"].is_u64());
    }
    assert_eq!(
        chunks[0]["choices"][0]["delta"],
        json!({"role": "assistant", "content": ""})
    );
    let usage = chunks.last().unwrap();
    assert_eq!(usage["choices"], json!([]));
    let u = &usage["usage"];
    assert_eq!(
        u["total_tokens"],
        u["prompt_tokens"].as_u64().unwrap() + u["completion_tokens"].as_u64().unwrap()
    );
    assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 0);
    assert!(
        u["completion_tokens_details"]["reasoning_tokens"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert!(u["timings"]["prompt_ms"].is_number());
    let finish = &chunks[chunks.len() - 2];
    assert_eq!(finish["choices"][0]["delta"], json!({}));
    assert_eq!(finish["choices"][0]["finish_reason"], "stop");
    let (reasoning, content, calls, f) = fold_chunks(chunks);
    assert_eq!((reasoning.as_str(), content.as_str()), ("Fine.", "437"));
    assert!(calls.is_empty());
    assert_eq!(f, "stop");
}

#[tokio::test]
async fn no_usage_chunk_without_include_usage() {
    let a = app();
    let (_, _, b) = send(
        &a,
        post(
            "/v1/chat/completions",
            &json!({"messages": user("hi"), "stream": true}),
        ),
    )
    .await;
    let ev = events(&b);
    assert!(ev.iter().all(|e| e.get("usage").is_none()));
    assert_eq!(ev.last().unwrap(), "[DONE]");
}

#[tokio::test]
async fn plain_answer_equals_the_folded_stream() {
    let a = app();
    for text in ["hello", "@@weather@@ please"] {
        let tools = json!([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]);
        let body = json!({"messages": user(text), "tools": tools, "seed": 3});
        let (_, _, plain) = send(&a, post("/v1/chat/completions", &body)).await;
        let mut sbody = body.clone();
        sbody["stream"] = json!(true);
        let (_, _, streamed) = send(&a, post("/v1/chat/completions", &sbody)).await;
        let p: Value = serde_json::from_str(&plain).unwrap();
        assert_eq!(p["object"], "chat.completion");
        let m = &p["choices"][0]["message"];
        let ev = events(&streamed);
        let (reasoning, content, calls, finish) = fold_chunks(&ev[..ev.len() - 1]);
        assert_eq!(m["reasoning_content"].as_str().unwrap_or(""), reasoning);
        assert_eq!(m["content"].as_str().unwrap_or(""), content);
        assert_eq!(p["choices"][0]["finish_reason"], finish);
        let pcalls: Vec<(String, String)> = m["tool_calls"]
            .as_array()
            .map(|a| {
                a.iter()
                    .map(|c| {
                        (
                            c["function"]["name"].as_str().unwrap().to_owned(),
                            c["function"]["arguments"].as_str().unwrap().to_owned(),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        let scalls: Vec<(String, String)> = calls.into_iter().map(|c| (c.1, c.2)).collect();
        assert_eq!(pcalls, scalls);
        assert!(p["usage"]["completion_tokens"].as_u64().unwrap() > 0);
    }
}

#[tokio::test]
async fn completions_stream_and_plain() {
    let a = app();
    let body =
        json!({"prompt": "<|message_user|><|content_text|>hi<|end_message|>", "max_tokens": 200});
    let (s, _, b) = send(&a, post("/v1/completions", &body)).await;
    assert_eq!(s, 200);
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["object"], "text_completion");
    assert!(v["id"].as_str().unwrap().starts_with("cmpl-"));
    // Raw mode: the tags are delivered as text, the end-of-sampling id ends it.
    let want = "<|message_model|><|content_thinking|>Fine.<|end_message|><|message_model|><|content_text|>437<|end_message|>";
    assert_eq!(v["choices"][0]["text"], want);
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
    let mut sb = body.clone();
    sb["stream"] = json!(true);
    sb["stream_options"] = json!({"include_usage": true});
    let (_, _, b) = send(&a, post("/v1/completions", &sb)).await;
    let ev = events(&b);
    let text: String = ev
        .iter()
        .filter_map(|e| e["choices"].get(0).and_then(|c| c["text"].as_str()))
        .collect();
    assert_eq!(text, want);
    assert_eq!(ev[ev.len() - 2]["choices"], json!([]));
    // Token ids are taken as given.
    let ids: Vec<u32> = Tokenizer::from_file(pack().join("tokenizer.json"))
        .unwrap()
        .encode("hi", false)
        .unwrap()
        .get_ids()
        .to_vec();
    let (s, _, _) = send(&a, post("/v1/completions", &json!({"prompt": ids}))).await;
    assert_eq!(s, 200);
}

#[tokio::test]
async fn tool_call_stream_emits_start_and_arguments() {
    let a = app();
    let tools = json!([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]);
    let (_, _, b) = send(
        &a,
        post(
            "/v1/chat/completions",
            &json!({"messages": user("@@weather@@"), "tools": tools, "stream": true}),
        ),
    )
    .await;
    let ev = events(&b);
    let tc: Vec<&Value> = ev
        .iter()
        .filter_map(|e| e["choices"].get(0))
        .filter_map(|c| c["delta"].get("tool_calls"))
        .collect();
    assert!(tc.len() >= 2, "start and arguments: {tc:?}");
    let start = &tc[0][0];
    assert_eq!(start["index"], 0);
    assert_eq!(start["type"], "function");
    assert_eq!(start["function"]["name"], "get_weather");
    assert_eq!(start["function"]["arguments"], "");
    let id = start["id"].as_str().unwrap();
    assert!(id.starts_with("call_") && id.len() == 29);
    let args: String = tc[1..]
        .iter()
        .map(|chunk| {
            assert_eq!(chunk[0]["index"], 0);
            chunk[0]["function"]["arguments"].as_str().unwrap()
        })
        .collect();
    assert_eq!(args, r#"{"city":"Paris"}"#);
    let (_, _, _, finish) = fold_chunks(&ev[..ev.len() - 1]);
    assert_eq!(finish, "tool_calls");
}

#[tokio::test]
async fn errors_have_the_shape() {
    let a = app();
    let chat = "/v1/chat/completions";
    let cases: Vec<(Request<Body>, u16, &str)> = vec![
        (
            Request::post(chat)
                .header("authorization", format!("Bearer {KEY}"))
                .body(Body::from("{not json"))
                .unwrap(),
            400,
            "invalid_json",
        ),
        (
            post(chat, &json!({"messages": user("x"), "temperature": 5})),
            400,
            "invalid_value",
        ),
        (
            post(chat, &json!({"messages": user("x"), "echo": true})),
            400,
            "unsupported_parameter",
        ),
        (
            post(
                chat,
                &json!({"messages": [{"role":"user","content":[{"type":"image"}]}]}),
            ),
            400,
            "unsupported_content",
        ),
        (
            post("/v1/completions", &json!({"prompt": ""})),
            400,
            "empty_prompt",
        ),
        (
            post(chat, &json!({"messages": user(&"word ".repeat(1000))})),
            400,
            "context_length_exceeded",
        ),
        (
            post(chat, &json!({"messages": user("x"), "model": "other"})),
            404,
            "model_not_found",
        ),
        (get("/nope"), 404, "not_found"),
        (get(chat), 405, "method_not_allowed"),
    ];
    for (req, status, code) in cases {
        let (s, _, b) = send(&a, req).await;
        assert_eq!(s.as_u16(), status, "{code}: {b}");
        let v = error_shape(&b, code);
        let t = v["error"]["type"].as_str().unwrap();
        let want = match status {
            500 | 503 => "server_error",
            429 => "rate_limit_error",
            _ => "invalid_request_error",
        };
        assert_eq!(t, want);
    }
    // A template error carries the line and column.
    let (s, _, b) = send(
        &a,
        post(
            chat,
            &json!({"messages": [{"role":"assistant","content":"x","tool_calls":[{"function":{"name":"f","arguments":{}}}]}]}),
        ),
    )
    .await;
    if s == 400 {
        let v = error_shape(&b, "template_error");
        assert!(v["error"]["message"].as_str().unwrap().contains("line"));
    }
}

#[tokio::test]
async fn queue_statuses_come_before_any_header() {
    // One slot, queue depth 2, wait bound 300 ms (the script pack's limits).
    let a = app_with(spec(), 4096, 1, Duration::from_secs(5));
    let slow = json!({"messages": user("@@slow@@"), "stream": true});
    let running = tokio::spawn({
        let r = a.router.clone();
        let req = post("/v1/chat/completions", &slow);
        async move { r.oneshot(req).await.unwrap() }
    });
    wait_for(Duration::from_secs(2), || {
        a.metrics.snapshot().num_requests_running == 1
    })
    .await;
    let mut waiting = Vec::new();
    for _ in 0..2 {
        let r = a.router.clone();
        let req = post("/v1/chat/completions", &slow);
        waiting.push(tokio::spawn(async move { r.oneshot(req).await.unwrap() }));
    }
    wait_for(Duration::from_secs(2), || {
        a.metrics.snapshot().num_requests_waiting == 2
    })
    .await;
    let (s, h, b) = send(&a, post("/v1/chat/completions", &slow)).await;
    assert_eq!(s, 429);
    assert_eq!(h["retry-after"], "1");
    error_shape(&b, "queue_full");
    for w in waiting {
        let resp = w.await.unwrap();
        assert_eq!(
            resp.status(),
            503,
            "a stream that waited too long gets a real status"
        );
        assert_eq!(resp.headers()["retry-after"], "5");
        let b = resp.into_body().collect().await.unwrap().to_bytes();
        error_shape(std::str::from_utf8(&b).unwrap(), "queue_timeout");
    }
    let resp = running.await.unwrap();
    assert_eq!(resp.status(), 200);
    let _ = resp.into_body().collect().await;
    assert_eq!(a.metrics.snapshot().request_rejected_total, 3);
}

#[tokio::test]
async fn keepalive_comment_after_silence() {
    let mut s = spec();
    s.prefill_ms_per_chunk = 400;
    let a = app_with(s, 4096, 1, Duration::from_millis(100));
    let (_, _, b) = send(
        &a,
        post(
            "/v1/chat/completions",
            &json!({"messages": user("hi"), "stream": true}),
        ),
    )
    .await;
    let first_comment = b.find(": keepalive\n\n").expect("a keep-alive comment");
    let role = b.find(r#""role":"assistant""#).unwrap();
    let reasoning = b.find("reasoning_content").unwrap();
    assert!(role < first_comment && first_comment < reasoning, "{b}");
}

async fn serve_tcp(a: &App) -> std::net::SocketAddr {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let r = a.router.clone();
    tokio::spawn(async move { axum::serve(listener, r).await.unwrap() });
    addr
}

fn raw_post(path: &str, body: &Value) -> String {
    let b = body.to_string();
    format!(
        "POST {path} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {KEY}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}",
        b.len()
    )
}

#[tokio::test]
async fn stream_disconnect_cancels() {
    let a = app();
    let addr = serve_tcp(&a).await;
    let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
    sock.write_all(
        raw_post(
            "/v1/chat/completions",
            &json!({"messages": user("@@slow@@"), "stream": true}),
        )
        .as_bytes(),
    )
    .await
    .unwrap();
    let mut buf = vec![0u8; 4096];
    let n = sock.read(&mut buf).await.unwrap();
    assert!(String::from_utf8_lossy(&buf[..n]).starts_with("HTTP/1.1 200"));
    drop(sock);
    let t0 = Instant::now();
    wait_for(Duration::from_secs(3), || {
        let s = a.metrics.snapshot();
        s.request_cancelled_total == 1 && s.num_requests_running == 0
    })
    .await;
    assert!(t0.elapsed() < Duration::from_secs(1));
    assert_eq!(a.metrics.snapshot().request_success_total, 0);
}

#[tokio::test]
async fn non_stream_disconnect_cancels() {
    let a = app();
    let addr = serve_tcp(&a).await;
    let mut sock = tokio::net::TcpStream::connect(addr).await.unwrap();
    sock.write_all(
        raw_post(
            "/v1/chat/completions",
            &json!({"messages": user("@@slow@@")}),
        )
        .as_bytes(),
    )
    .await
    .unwrap();
    wait_for(Duration::from_secs(2), || {
        a.metrics.snapshot().num_requests_running == 1
    })
    .await;
    drop(sock);
    wait_for(Duration::from_secs(3), || {
        let s = a.metrics.snapshot();
        s.request_cancelled_total == 1 && s.num_requests_running == 0
    })
    .await;
    assert_eq!(a.metrics.snapshot().request_success_total, 0);
}

#[tokio::test]
async fn engine_error_mid_stream_is_an_error_event() {
    let a = app();
    let (s, _, b) = send(
        &a,
        post(
            "/v1/chat/completions",
            &json!({"messages": user("@@boom@@"), "stream": true}),
        ),
    )
    .await;
    assert_eq!(s, 200);
    let ev = events(&b);
    let last = ev.last().unwrap();
    assert_eq!(last["error"]["code"], "engine_error");
    assert_eq!(last["error"]["type"], "server_error");
    assert!(!b.contains("[DONE]"));
    assert_eq!(a.metrics.snapshot().request_failed_total, 1);
    // Not streamed: a 500.
    let (s, _, b) = send(
        &a,
        post(
            "/v1/chat/completions",
            &json!({"messages": user("@@boom@@")}),
        ),
    )
    .await;
    assert_eq!(s, 500);
    error_shape(&b, "engine_error");
}

#[tokio::test]
async fn max_tokens_is_cut_with_the_header() {
    let a = app_with(spec(), 300, 1, Duration::from_secs(5));
    let (s, h, b) = send(
        &a,
        post(
            "/v1/chat/completions",
            &json!({"messages": user("hi"), "max_tokens": 100000}),
        ),
    )
    .await;
    assert_eq!(s, 200, "{b}");
    let v: Value = serde_json::from_str(&b).unwrap();
    let prompt = v["usage"]["prompt_tokens"].as_u64().unwrap();
    assert_eq!(
        h["x-hivengine-max-tokens"],
        format!("100000 -> {}", 300 - prompt).as_str()
    );
    // A small ask: no header, and the budget ends the turn with `length`.
    let (_, h, b) = send(
        &a,
        post(
            "/v1/chat/completions",
            &json!({"messages": user("hi"), "max_tokens": 2}),
        ),
    )
    .await;
    assert!(h.get("x-hivengine-max-tokens").is_none());
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    assert_eq!(v["usage"]["completion_tokens"], 2);
}

#[tokio::test]
async fn ignored_fields_are_named_in_the_header() {
    let a = app();
    let (s, h, _) = send(
        &a,
        post(
            "/v1/chat/completions",
            &json!({"messages": user("hi"), "frobnicate": 1, "user": "u1"}),
        ),
    )
    .await;
    assert_eq!(s, 200);
    let v = h["x-hivengine-ignored"].to_str().unwrap();
    assert!(v.contains("frobnicate"));
    assert!(!v.contains("user"));
}

#[tokio::test]
async fn effort_header_is_set() {
    let a = app();
    for (body, want) in [
        (json!({"messages": user("hi")}), "0.9"),
        (
            json!({"messages": user("hi"), "reasoning_effort": "medium"}),
            "medium (0.7)",
        ),
        (
            json!({"messages": user("hi"), "chat_template_kwargs": {"enable_thinking": false}}),
            "none (0) (asked off)",
        ),
        (
            json!({"messages": user("hi"), "reasoning_effort": "max"}),
            "max (0.99)",
        ),
    ] {
        let (s, h, _) = send(&a, post("/v1/chat/completions", &body)).await;
        assert_eq!(s, 200);
        assert_eq!(h["x-hivengine-effort"], want, "{body}");
    }
}

#[tokio::test]
async fn unknown_route_404_and_wrong_method_405() {
    let a = app();
    let (s, _, b) = send(&a, get("/v1/unknown")).await;
    assert_eq!(s, 404);
    error_shape(&b, "not_found");
    let (s, h, b) = send(&a, get("/v1/chat/completions")).await;
    assert_eq!(s, 405);
    assert_eq!(h["allow"], "POST");
    error_shape(&b, "method_not_allowed");
    let r = Request::post("/v1/models")
        .header("authorization", format!("Bearer {KEY}"))
        .body(Body::empty())
        .unwrap();
    let (s, h, _) = send(&a, r).await;
    assert_eq!(s, 405);
    assert_eq!(h["allow"], "GET");
}

#[tokio::test]
async fn body_over_the_limit_is_413() {
    const LIMIT: usize = 1024;
    let a = app_built(spec(), 4096, 1, |s| {
        s.with_config(HttpConfig {
            max_body_bytes: LIMIT,
            ..HttpConfig::default()
        })
    });

    // At the exact limit: accepted (200) on both completion routes.
    for (path, payload) in [
        (
            "/v1/chat/completions",
            json!({"messages": user("hi")}).to_string(),
        ),
        ("/v1/completions", json!({"prompt": "hi"}).to_string()),
    ] {
        assert!(payload.len() < LIMIT);
        let mut exact = vec![b' '; LIMIT - payload.len()];
        exact.extend_from_slice(payload.as_bytes());
        assert_eq!(exact.len(), LIMIT);
        let r = Request::post(path)
            .header("authorization", format!("Bearer {KEY}"))
            .header("content-type", "application/json")
            .body(Body::from(exact))
            .unwrap();
        let (s, _, b) = send(&a, r).await;
        assert_eq!(s, 200, "{path} at exact limit failed: {b}");
    }
    assert_eq!(a.metrics.snapshot().request_rejected_total, 0);

    // 1 byte over the configured limit: 413 `request_too_large` naming the configured byte limit.
    for (idx, path) in ["/v1/chat/completions", "/v1/completions"]
        .iter()
        .enumerate()
    {
        let over = vec![b' '; LIMIT + 1];
        let r = Request::post(*path)
            .header("authorization", format!("Bearer {KEY}"))
            .body(Body::from(over))
            .unwrap();
        let (s, _, b) = send(&a, r).await;
        assert_eq!(s, 413, "{path}: {b}");
        let v = error_shape(&b, "request_too_large");
        assert!(
            v["error"]["message"]
                .as_str()
                .unwrap()
                .contains(&format!("{LIMIT} bytes")),
            "413 message must name configured limit: {b}"
        );
        assert_eq!(
            a.metrics.snapshot().request_rejected_total,
            (idx + 1) as u64
        );
    }
}

#[tokio::test]
async fn default_body_limit_is_256_mib_and_accepts_over_64_mib() {
    assert_eq!(serve::http::BODY_LIMIT, 256 << 20);
    assert_eq!(HttpConfig::default().max_body_bytes, 256 << 20);

    let a = app();
    let payload = json!({"messages": user("hi")}).to_string();
    let total = (64 << 20) + 64;
    let mut body = vec![b' '; total - payload.len()];
    body.extend_from_slice(payload.as_bytes());
    assert_eq!(body.len(), total);

    let r = Request::post("/v1/chat/completions")
        .header("authorization", format!("Bearer {KEY}"))
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let (s, _, b) = send(&a, r).await;
    assert_eq!(
        s, 200,
        "body > 64 MiB should pass under 256 MiB default: {b}"
    );
}

#[tokio::test]
async fn rules_from_the_script() {
    // The script core's `rules` decide answers by prompt text; an extra rule added in code.
    let mut s = spec();
    s.rules.insert(
        0,
        ScriptRule {
            when: "@@custom@@".into(),
            emit: Some(
                "<|message_model|><|content_thinking|>ok<|end_message|><|message_model|><|content_text|>custom<|end_message|><|content_model_end_sampling|>"
                    .into(),
            ),
            rows: None,
            ms_per_token: None,
            fail_at: None,
            panic_at: None,
        },
    );
    let a = app_with(s, 4096, 1, Duration::from_secs(5));
    let (_, _, b) = send(
        &a,
        post(
            "/v1/chat/completions",
            &json!({"messages": user("@@custom@@")}),
        ),
    )
    .await;
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "custom");
}

/// `max_tokens` ending generation inside the tool's name (`<|message_model|>get_wea…`):
/// neither the stream nor the plain answer carries the call; both end with `length`.
#[tokio::test]
async fn s2_tool_name_cut_by_max_tokens_is_not_delivered() {
    let a = app();
    let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();
    let head = tok
        .encode(
            "<|message_model|><|content_thinking|>Need it.<|end_message|><|message_model|>",
            false,
        )
        .unwrap()
        .get_ids()
        .len();
    let name = tok.encode("get_weather", false).unwrap().get_ids().len();
    assert!(name >= 2, "the cut must land inside the name");
    let tools = json!([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]);
    for cut in 1..name {
        let budget = head + cut;
        // Not streamed.
        let (s, _, b) = send(
            &a,
            post(
                "/v1/chat/completions",
                &json!({"messages": user("@@weather@@"), "tools": tools, "max_tokens": budget}),
            ),
        )
        .await;
        assert_eq!(s, 200, "{b}");
        let v: Value = serde_json::from_str(&b).unwrap();
        let choice = &v["choices"][0];
        assert_eq!(choice["finish_reason"], "length", "{b}");
        assert!(
            choice["message"]
                .get("tool_calls")
                .is_none_or(Value::is_null),
            "{b}"
        );
        assert!(!b.contains("get_wea"), "{b}");
        // Streamed.
        let (_, _, b) = send(
            &a,
            post(
                "/v1/chat/completions",
                &json!({"messages": user("@@weather@@"), "tools": tools, "max_tokens": budget,
                        "stream": true}),
            ),
        )
        .await;
        let ev = events(&b);
        assert_eq!(ev.last(), Some(&Value::String("[DONE]".into())), "{b}");
        let (_, _, calls, finish) = fold_chunks(&ev[..ev.len() - 1]);
        assert!(calls.is_empty(), "{calls:?}");
        assert_eq!(finish, "length");
        assert!(!b.contains("get_wea"), "{b}");
    }
    // The full name and its close fit: delivered as before.
    let all = tok
        .encode(
            r#"<|message_model|><|content_thinking|>Need it.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}<|end_message|>"#,
            false,
        )
        .unwrap()
        .get_ids()
        .len();
    let (_, _, b) = send(
        &a,
        post(
            "/v1/chat/completions",
            &json!({"messages": user("@@weather@@"), "tools": tools, "max_tokens": all + 1}),
        ),
    )
    .await;
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(
        v["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather",
        "{b}"
    );
}

/// Engine-thread panic (`@@panic@@`, the script core's `panic_at`) while
/// one request streams and another waits. The running ones fail with a 500 (an error event on the
/// stream), the waiting one with a 500 at once, a new one with a 500 at once (not after the
/// queue's wait), `/v1/models` stops saying `ready`, and the process's hook is called once.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn s3_engine_panic_fails_every_request_and_stops_ready() {
    let mut sp = spec();
    sp.queue_wait_ms = Some(30_000);
    let a = Arc::new(app_with(sp, 4096, 2, Duration::from_secs(5)));
    let hooked = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    {
        let hooked = Arc::clone(&hooked);
        a._engine
            .on_failure(move |m| hooked.lock().unwrap().push(m));
    }
    // A: a slow stream on slot 0.
    let a1 = Arc::clone(&a);
    let streaming = tokio::spawn(async move {
        send(
            &a1,
            post(
                "/v1/chat/completions",
                &json!({"messages": user("@@slow@@"), "stream": true}),
            ),
        )
        .await
    });
    wait_for(Duration::from_secs(5), || {
        a.metrics.snapshot().num_requests_running >= 1
    })
    .await;
    // P: panics at its 7th decode step, on slot 1.
    let a2 = Arc::clone(&a);
    let panicking = tokio::spawn(async move {
        send(
            &a2,
            post(
                "/v1/chat/completions",
                &json!({"messages": user("@@panic@@")}),
            ),
        )
        .await
    });
    wait_for(Duration::from_secs(5), || {
        a.metrics.snapshot().num_requests_running >= 2
    })
    .await;
    // B: waits for a slot.
    let a3 = Arc::clone(&a);
    let waiting = tokio::spawn(async move {
        send(
            &a3,
            post("/v1/chat/completions", &json!({"messages": user("hi")})),
        )
        .await
    });

    let t0 = Instant::now();
    let (s, _, b) = panicking.await.unwrap();
    assert_eq!(s, 500, "{b}");
    error_shape(&b, "engine_error");
    let (s, _, b) = waiting.await.unwrap();
    assert_eq!(s, 500, "{b}");
    error_shape(&b, "engine_error");
    let (s, _, b) = streaming.await.unwrap();
    assert_eq!(s, 200);
    let ev = events(&b);
    let last = ev.last().unwrap();
    assert_eq!(last["error"]["code"], "engine_error", "{b}");
    assert_eq!(last["error"]["type"], "server_error");
    assert!(!b.contains("[DONE]"));
    assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());

    // New requests: a 500 at once.
    let t1 = Instant::now();
    let (s, _, b) = send(
        &a,
        post("/v1/chat/completions", &json!({"messages": user("hi")})),
    )
    .await;
    assert_eq!(s, 500, "{b}");
    error_shape(&b, "engine_error");
    let (s, _, b) = send(&a, post("/v1/completions", &json!({"prompt": "hi"}))).await;
    assert_eq!(s, 500, "{b}");
    assert!(t1.elapsed() < Duration::from_millis(500));
    // Not `ready` any more.
    let (_, _, b) = send(&a, get("/v1/models")).await;
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["data"][0]["state"], "stopping", "{b}");
    let (s, _, _) = send(&a, get("/health")).await;
    assert_eq!(s, 503);
    assert!(a.state.engine_failed());
    // The hook ran once, with the panic's message; one registered now runs at once.
    let msgs = hooked.lock().unwrap().clone();
    assert_eq!(msgs.len(), 1, "{msgs:?}");
    assert!(
        msgs[0].contains("scripted panic at decode step 6"),
        "{msgs:?}"
    );
    let late = Arc::new(std::sync::Mutex::new(None));
    {
        let late = Arc::clone(&late);
        a._engine
            .on_failure(move |m| *late.lock().unwrap() = Some(m));
    }
    assert!(late.lock().unwrap().is_some());
    let m = a.metrics.snapshot();
    assert_eq!(m.num_requests_running, 0);
    assert_eq!(m.num_requests_waiting, 0);
}

/// A body that cannot be read (here the stream breaks) is a 400, not a 413.
#[tokio::test]
async fn body_read_failure_is_400_not_413() {
    let a = app();
    let chunks: Vec<Result<Vec<u8>, std::io::Error>> = vec![
        Ok(b"{\"messages\": [".to_vec()),
        Err(std::io::Error::other("connection reset")),
    ];
    let r = Request::post("/v1/chat/completions")
        .header("authorization", format!("Bearer {KEY}"))
        .body(Body::from_stream(tokio_stream::iter(chunks)))
        .unwrap();
    let (s, _, b) = send(&a, r).await;
    assert_eq!(s, 400, "{b}");
    error_shape(&b, "invalid_json");
    assert!(b.contains("could not be read"), "{b}");
}

#[tokio::test]
async fn stats_needs_the_key_and_has_the_shape() {
    let a = app();
    let r = Request::get("/stats").body(Body::empty()).unwrap();
    let (s, _, b) = send(&a, r).await;
    assert_eq!(s, 401);
    error_shape(&b, "invalid_api_key");

    let (s, h, b) = send(&a, get("/stats")).await;
    assert_eq!(s, 200);
    assert_eq!(h["content-type"], "application/json");
    assert_eq!(h["cache-control"], "no-store");
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["schema"], 1);
    assert_eq!(v["state"], "ready");
    assert_eq!(v["model"], SERVED);
    assert_eq!(v["fingerprint"], a.state.fingerprint.as_str());
    for k in [
        "now_unix_ms",
        "uptime_s",
        "config",
        "counters",
        "memory",
        "cache",
        "history",
        "recent",
    ] {
        assert!(v.get(k).is_some(), "missing {k}: {b}");
    }
    // No run info in this harness: ctx and slots still known, the flags null.
    assert_eq!(v["config"]["ctx_size"], 4096);
    assert_eq!(v["config"]["slots"], 1);
    assert!(v["config"]["kv_dtype"].is_null() && v["config"]["pack"].is_null());
    let c = &v["counters"];
    for k in [
        "prompt_tokens_total",
        "generation_tokens_total",
        "generation_tokens_live",
        "request_success_total",
        "request_cancelled_total",
        "request_failed_total",
        "request_rejected_total",
        "num_requests_running",
        "num_requests_waiting",
        "kv_tokens_held",
        "kv_cache_usage_perc",
        "prefill_tokens_total",
        "prefill_tokens_live",
        "prefill_tokens_cached_total",
        "requests_prefilling",
        "memory_mb",
        "spec_decode_num_drafts_total",
        "spec_decode_num_draft_tokens_total",
        "spec_decode_num_accepted_tokens_total",
        "prefix_disk_enabled",
        "prefix_disk_hits_total",
        "prefix_disk_misses_total",
        "prefix_disk_saved_total",
        "prefix_disk_restored_tokens_total",
        "prefix_disk_corrupt_total",
        "prefix_disk_evicted_total",
    ] {
        assert!(c.get(k).is_some(), "counter {k}: {b}");
    }
    assert_eq!(c["kv_capacity"], 4096);
    assert_eq!(c["free_slots"], 1);
    for k in [
        "footprint_bytes",
        "peak_footprint_bytes",
        "host_available_bytes",
    ] {
        assert!(v["memory"].get(k).is_some(), "memory {k}: {b}");
    }
    // No boot info for the scripted core: the bill is null, the drafter unknown.
    assert!(v["memory"]["bill"].is_null(), "{b}");
    assert!(v["memory"].get("bill").is_some(), "{b}");
    assert!(v["config"]["drafter"].is_null() && v["config"]["drafter_dtype"].is_null());
    assert_eq!(v["cache"], json!({"prompt_tokens": 0, "cached_tokens": 0}));
    assert_eq!(v["history"]["interval_ms"], 1000);
    assert_eq!(
        v["history"]["columns"],
        json!([
            "t_unix_ms",
            "generation_tokens_live",
            "prefill_tokens_computed",
            "running",
            "waiting",
            "kv_tokens_held",
            "footprint_bytes",
            "prefill_tokens_cached"
        ])
    );
    assert_eq!(c["prefill_tokens_cached_total"], 0);
    assert_eq!(v["history"]["samples"], json!([]));
    assert_eq!(v["recent"], json!([]));

    // Another method: 405 in the usual shape.
    let r = Request::post("/stats")
        .header("authorization", format!("Bearer {KEY}"))
        .body(Body::empty())
        .unwrap();
    let (s, h, b) = send(&a, r).await;
    assert_eq!(s, 405);
    assert_eq!(h["allow"], "GET");
    error_shape(&b, "method_not_allowed");
}

#[tokio::test]
async fn stats_recent_rows_hold_numbers_never_text() {
    let a = app();
    let secret = "zebra-quartz-prompt-words";
    let (s, _, plain) = send(
        &a,
        post("/v1/chat/completions", &json!({"messages": user(secret)})),
    )
    .await;
    assert_eq!(s, 200);
    let p: Value = serde_json::from_str(&plain).unwrap();
    let answer = p["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_owned();
    let thought = p["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .unwrap()
        .to_owned();
    let (s, _, _) = send(
        &a,
        post(
            "/v1/completions",
            &json!({"prompt": format!("{secret} again"), "stream": true}),
        ),
    )
    .await;
    assert_eq!(s, 200);
    let (s, _, _) = send(
        &a,
        post(
            "/v1/chat/completions",
            &json!({"messages": user("@@boom@@")}),
        ),
    )
    .await;
    assert_eq!(s, 500);

    let (_, _, b) = send(&a, get("/stats")).await;
    let v: Value = serde_json::from_str(&b).unwrap();
    let recent = v["recent"].as_array().unwrap();
    assert_eq!(recent.len(), 3, "{b}");
    // Newest first: the failure, the streamed completion, the chat.
    let failed = &recent[0];
    assert_eq!(failed["route"], "chat");
    assert_eq!(failed["error"], "engine_error");
    assert!(failed["gen_n"].is_null() && failed["finish"].is_null());
    let streamed = &recent[1];
    assert_eq!(streamed["route"], "completions");
    assert_eq!(streamed["stream"], true);
    assert!(streamed["effort"].is_null());
    let chat = &recent[2];
    assert_eq!(chat["route"], "chat");
    assert_eq!(chat["stream"], false);
    assert_eq!(chat["slot"], 0);
    assert!(chat["gen_n"].as_u64().unwrap() > 0);
    assert!(chat["prompt_n"].as_u64().unwrap() > 0);
    assert_eq!(chat["finish"], "stop");
    assert!(chat["error"].is_null());
    assert!(chat["effort"].is_string());
    for k in [
        "t_unix_ms",
        "id",
        "cached_n",
        "reasoning_n",
        "forced_n",
        "draft_n",
        "draft_accepted_n",
        "wait_ms",
        "prefill_ms",
        "decode_ms",
    ] {
        assert!(chat.get(k).is_some(), "row {k}: {b}");
    }
    // Privacy: no prompt text, no output text, no key.
    assert!(!b.contains(secret), "{b}");
    assert!(!b.contains(&answer) || answer.len() < 4, "{b}");
    assert!(!b.contains(&thought), "{b}");
    assert!(!b.contains(KEY), "{b}");
}

#[tokio::test]
async fn stats_cache_sums_follow_finished_requests() {
    let a = app();
    let (s, _, _) = send(
        &a,
        post(
            "/v1/chat/completions",
            &json!({"messages": user("hello there")}),
        ),
    )
    .await;
    assert_eq!(s, 200);
    let (_, _, b) = send(&a, get("/stats")).await;
    let v: Value = serde_json::from_str(&b).unwrap();
    let row = &v["recent"][0];
    let prompt_n = row["prompt_n"].as_u64().unwrap();
    assert!(prompt_n > 0, "{b}");
    assert_eq!(v["cache"]["prompt_tokens"], prompt_n, "{b}");
    assert_eq!(v["cache"]["cached_tokens"], row["cached_n"], "{b}");
    // The row still holds numbers and labels only.
    let obj = row.as_object().unwrap();
    for (k, val) in obj {
        match k.as_str() {
            "id" | "route" | "finish" | "effort" => assert!(val.is_string(), "{k}: {b}"),
            "stream" => assert!(val.is_boolean(), "{k}: {b}"),
            "error" => assert!(val.is_null(), "{k}: {b}"),
            _ => assert!(val.is_number(), "{k} is not a number: {b}"),
        }
    }
    // A failure adds nothing.
    let (s, _, _) = send(
        &a,
        post(
            "/v1/chat/completions",
            &json!({"messages": user("@@boom@@")}),
        ),
    )
    .await;
    assert_eq!(s, 500);
    let (_, _, b) = send(&a, get("/stats")).await;
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["cache"]["prompt_tokens"], prompt_n, "{b}");
}

#[tokio::test]
async fn stats_config_reports_boot_info_once_set() {
    use serve::http::stats::{BootInfo, MemBill, RunInfo};
    let a = app_built(spec(), 4096, 1, |s| {
        s.with_run_info(RunInfo {
            pack: "p".into(),
            kv_dtype: None,
            act_dtype: None,
            drafter_dtype: Some("i8"),
            drafter: true,
            prefill_chunk: 2048,
            prefix_disk: false,
            mem_budget_bytes: Some(48 << 30),
        })
    });
    // Before: the flags as given (kv/act left to the pack), no bill.
    let (_, _, b) = send(&a, get("/stats")).await;
    let v: Value = serde_json::from_str(&b).unwrap();
    assert!(v["config"]["kv_dtype"].is_null() && v["config"]["act_dtype"].is_null());
    assert_eq!(v["config"]["drafter_dtype"], "i8");
    assert_eq!(v["config"]["drafter"], true);
    assert!(v["memory"]["bill"].is_null());

    let bill = MemBill::from_terms([("weights.text", 10), ("kv.full", 20), ("scratch.text", 3)]);
    a.state.set_boot_info(BootInfo {
        kv_dtype: Some("q8"),
        act_dtype: Some("f16"),
        drafter_dtype: None,
        drafter: false,
        bill: Some(bill),
    });
    // A second set is ignored.
    a.state.set_boot_info(BootInfo::default());
    let (_, _, b) = send(&a, get("/stats")).await;
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["config"]["kv_dtype"], "q8");
    assert_eq!(v["config"]["act_dtype"], "f16");
    assert!(v["config"]["drafter_dtype"].is_null());
    assert_eq!(v["config"]["drafter"], false);
    assert_eq!(v["config"]["mem_budget_bytes"], 48u64 << 30);
    assert_eq!(
        v["memory"]["bill"],
        json!({"weights_bytes": 10, "kv_bytes": 20, "scratch_bytes": 3, "safety_bytes": 0,
               "other_bytes": 0, "total_bytes": 33})
    );
}

#[tokio::test]
async fn stats_history_grows_one_sample_per_call_and_caps() {
    use serve::http::stats::{HISTORY_CAP, sample};
    let a = app();
    for _ in 0..5 {
        sample(&a.state);
    }
    let (_, _, b) = send(&a, get("/stats")).await;
    let v: Value = serde_json::from_str(&b).unwrap();
    let samples = v["history"]["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 5);
    assert!(samples.iter().all(|s| s.as_array().unwrap().len() == 8));
    assert!(samples[0][0].as_u64().unwrap() <= samples[4][0].as_u64().unwrap());
    for _ in 0..HISTORY_CAP {
        sample(&a.state);
    }
    assert_eq!(a.state.history.len(), HISTORY_CAP);
}

#[tokio::test]
async fn stats_cached_counter_adds_up_to_the_finished_rows_cached_n() {
    use serve::http::stats::sample;
    // Fake reuse: the script core reports the common prefix with the slot's last prompt.
    let a = app_with(
        ScriptSpec {
            fake_prefix_reuse: true,
            ..spec()
        },
        4096,
        1,
        Duration::from_secs(5),
    );
    let long = "lorem ".repeat(200);
    for text in [long.clone(), format!("{long} and a little more")] {
        let (s, _, _) = send(
            &a,
            post("/v1/chat/completions", &json!({"messages": user(&text)})),
        )
        .await;
        assert_eq!(s, 200);
    }
    sample(&a.state);
    let (_, _, b) = send(&a, get("/stats")).await;
    let v: Value = serde_json::from_str(&b).unwrap();
    let cached: u64 = v["recent"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["cached_n"].as_u64().unwrap())
        .sum();
    assert!(cached > 0, "{b}");
    assert_eq!(
        v["recent"][1]["cached_n"], 0,
        "first prompt has nothing to reuse: {b}"
    );
    // Every prefill finished, so everything credited equals the rows' cached_n.
    assert_eq!(v["counters"]["prefill_tokens_cached_total"], cached, "{b}");
    assert_eq!(v["cache"]["cached_tokens"], cached, "{b}");
    let last = v["history"]["samples"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()
        .clone();
    assert_eq!(last[7], cached, "{b}");
    assert_eq!(a.metrics.snapshot().prefill_tokens_cached, cached);
    // Not on /metrics: that page stays as it was.
    let (_, _, m) = send(&a, get("/metrics")).await;
    assert!(!m.contains("prefill_tokens_cached"), "{m}");
}

#[tokio::test]
async fn dashboard_shell_is_public_constant_and_locked_down() {
    let a = app();
    let r = Request::get("/dashboard").body(Body::empty()).unwrap();
    let (s, h, b) = send(&a, r).await;
    assert_eq!(s, 200);
    assert_eq!(h["content-type"], "text/html; charset=utf-8");
    assert_eq!(h["cache-control"], "no-store");
    assert_eq!(h["x-content-type-options"], "nosniff");
    assert_eq!(h["referrer-policy"], "no-referrer");
    assert_eq!(h["x-frame-options"], "DENY");
    assert_eq!(
        h["content-security-policy"],
        "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    );
    assert!(b.starts_with("<!doctype html>"));
    assert_eq!(b, serve::http::dashboard::HTML);
    // No engine data in the shell.
    assert!(!b.contains(SERVED));
    assert!(!b.contains(&a.state.fingerprint));
    assert!(!b.contains(env!("CARGO_PKG_VERSION")));
    assert!(!b.contains(KEY));
    // The design mock's simulator and its label stay out of the real page.
    assert!(!b.contains("makeSim") && !b.contains("Simulated"));
    // The key goes to sessionStorage only, never localStorage (the theme may).
    assert!(!b.contains("localStorage.setItem(KEY"));
    // Keyed or not, the same bytes.
    let (s, _, keyed) = send(&a, get("/dashboard")).await;
    assert_eq!((s.as_u16(), keyed.as_str()), (200, b.as_str()));
    // Only GET is public.
    let r = Request::post("/dashboard").body(Body::empty()).unwrap();
    let (s, _, b) = send(&a, r).await;
    assert_eq!(s, 401);
    error_shape(&b, "invalid_api_key");
    let r = Request::post("/dashboard")
        .header("authorization", format!("Bearer {KEY}"))
        .body(Body::empty())
        .unwrap();
    let (s, h, _) = send(&a, r).await;
    assert_eq!(s, 405);
    assert_eq!(h["allow"], "GET");
}

#[tokio::test]
async fn stats_and_dashboard_report_spec_tokens_per_round() {
    let a = app();
    // Before any verify rounds: rounds == 0 and tokens_per_round is null.
    let (s, _, b) = send(&a, get("/stats")).await;
    assert_eq!(s, 200);
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["counters"]["spec_decode_num_drafts_total"], 0);
    assert!(
        v["counters"]["spec_decode_tokens_per_round"].is_null(),
        "{b}"
    );

    // 10 verify rounds, 80 drafted tokens, 36 accepted -> (36 + 10) / 10 = 4.6 tok/r.
    a.metrics.on_spec_round(10, 80, 36);
    let (s, _, b) = send(&a, get("/stats")).await;
    assert_eq!(s, 200);
    let v: Value = serde_json::from_str(&b).unwrap();
    assert_eq!(v["counters"]["spec_decode_num_drafts_total"], 10);
    assert_eq!(v["counters"]["spec_decode_num_draft_tokens_total"], 80);
    assert_eq!(v["counters"]["spec_decode_num_accepted_tokens_total"], 36);
    let tpr = v["counters"]["spec_decode_tokens_per_round"]
        .as_f64()
        .expect("tokens_per_round must be a number");
    assert!((tpr - 4.6).abs() < 1e-9, "got {tpr}");

    // Dashboard computes tok/r from spec_decode_num_drafts_total with the +1 bonus token per round.
    let html = serve::http::dashboard::HTML;
    assert!(html.contains("spec_decode_num_drafts_total"));
    assert!(html.contains("(ac+rounds)/rounds"));
    assert!(html.contains("tok/r"));
}

#[test]
fn request_log_done_includes_cached_tokens() {
    use chat::types::Finish;
    use serve::http::RequestLog;
    use serve::http::stats::Recent;
    use serve::turn::TurnTimings;

    let log = RequestLog {
        id: "chatcmpl-test1".into(),
        route: "chat",
        stream: true,
        effort: Some("high".into()),
        compacted: None,
        iq: None,
        recent: Arc::new(Recent::default()),
    };
    let timings = TurnTimings {
        wait_ms: 250.0,
        prompt_n: 4200,
        cached_n: 3800,
        prompt_ms: 1500.0,
        predicted_n: 120,
        predicted_ms: 2000.0,
        reasoning_tokens: 40,
        forced_tokens: 3,
        draft_n: 0,
        draft_accepted_n: 0,
        slot_id: 1,
        think_landing_stage: None,
        loop_guard_tripped: false,
        reasoning_conf: None,
    };
    assert_eq!(
        log.format_done(Finish::Stop, &timings),
        "req chatcmpl-test1 chat stream slot=1 prompt=4200 cached=3800 gen=120 (think=40) finish=stop wait=0.25s prefill=1.5s decode=2.0s (60.0 tok/s) effort=high forced=3"
    );

    let plain_log = RequestLog {
        id: "cmpl-test2".into(),
        route: "completions",
        stream: false,
        effort: None,
        compacted: None,
        iq: None,
        recent: Arc::new(Recent::default()),
    };
    let uncached = TurnTimings {
        wait_ms: 0.0,
        prompt_n: 100,
        cached_n: 0,
        prompt_ms: 100.0,
        predicted_n: 0,
        predicted_ms: 0.0,
        reasoning_tokens: 0,
        forced_tokens: 0,
        draft_n: 0,
        draft_accepted_n: 0,
        slot_id: 0,
        think_landing_stage: None,
        loop_guard_tripped: false,
        reasoning_conf: None,
    };
    assert_eq!(
        plain_log.format_done(Finish::Length, &uncached),
        "req cmpl-test2 completions plain slot=0 prompt=100 cached=0 gen=0 (think=0) finish=length wait=0.00s prefill=0.1s decode=0.0s (0.0 tok/s)"
    );
}
