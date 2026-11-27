#![cfg(feature = "script-engine")]
//! `/v1/chat/completions` and `/v1/completions` through Inkling 2's chat family,
//! over the script core (no model). The pack is the toy Inkling tokenizer, the pack's template and a
//! `generation_config.json` in a temporary folder.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use chat::family::Inkling2;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use serve::engine_thread::EngineHandle;
use serve::http::{AppState, PromptKit, router};
use serve::metrics::Metrics;
use serve::script_core::{ScriptCore, ScriptRule, ScriptSpec};
use tokenizers::Tokenizer;
use tower::ServiceExt;

const SERVED: &str = "inkling2-mini-hrnax";

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn pack(dir: &Path) {
    for (from, to) in [
        ("fixtures/tok/inkling2-toy/tokenizer.json", "tokenizer.json"),
        (
            "fixtures/tok/inkling2-toy/generation_config.json",
            "generation_config.json",
        ),
        (
            "fixtures/chat/inkling2_chat_template.jinja",
            "chat_template.jinja",
        ),
    ] {
        std::fs::copy(repo().join(from), dir.join(to)).unwrap();
    }
}

fn rule(when: &str, emit: &str) -> ScriptRule {
    ScriptRule {
        when: when.to_owned(),
        emit: Some(emit.to_owned()),
        rows: None,
        ms_per_token: None,
        fail_at: None,
        panic_at: None,
    }
}

struct App {
    router: Router,
    _engine: EngineHandle,
    _dir: tempfile::TempDir,
}

fn app() -> App {
    let dir = tempfile::tempdir().unwrap();
    pack(dir.path());
    let spec = ScriptSpec {
        vocab: 200_058,
        default:
            "<|message_model|><|content_text|>Fine.<|end_message|><|content_model_end_sampling|>"
                .to_owned(),
        rules: vec![
            rule(
                "@@think@@",
                "<|message_model|><|content_thinking|>Need it.<|end_message|><|message_model|><|content_text|>437<|end_message|><|content_model_end_sampling|>",
            ),
            rule(
                "@@weather@@",
                r#"<|message_model|><|content_thinking|>Two.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris"}}<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Rome","n":2}}<|end_message|><|content_model_end_sampling|>"#,
            ),
        ],
        ..ScriptSpec::default()
    };
    let tok = Tokenizer::from_file(dir.path().join("tokenizer.json")).unwrap();
    let sched = spec.sched_config();
    let core = ScriptCore::from_spec(spec, tok, vec![200_006], 4096, 1);
    let metrics = Arc::new(Metrics::new(4096, 1));
    let engine = EngineHandle::spawn_with_core(core, sched, Arc::clone(&metrics));
    let kit = PromptKit::from_pack_dir_for(dir.path(), 4096, None, &Inkling2).unwrap();
    assert_eq!(kit.family.model_type(), "inkling2_loop");
    assert_eq!(kit.specials.chat_stop_ids, [200_006]);
    let state = Arc::new(AppState::new(SERVED.to_owned(), None, metrics));
    state.set_ready(kit.into_serving(engine.scheduler()));
    App {
        router: router(state),
        _engine: engine,
        _dir: dir,
    }
}

async fn post(app: &App, path: &str, body: Value) -> (StatusCode, axum::http::HeaderMap, String) {
    let req = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8(bytes.to_vec()).unwrap())
}

#[tokio::test]
async fn thinking_and_text() {
    let app = app();
    let (s, h, body) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "@@think@@"}], "temperature": 0}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_eq!(h["x-hivengine-effort"], "0.9");
    let v: Value = serde_json::from_str(&body).unwrap();
    let m = &v["choices"][0]["message"];
    assert_eq!(m["reasoning_content"], "Need it.");
    assert_eq!(m["content"], "437");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn two_tool_calls() {
    let app = app();
    let (s, _, body) = post(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "@@weather@@ <|end_message|> in Paris and Rome"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
            "reasoning_effort": "low",
            "temperature": 0
        }),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    let calls = v["choices"][0]["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"Paris"}"#);
    assert_eq!(
        calls[1]["function"]["arguments"],
        r#"{"city":"Rome","n":2}"#
    );
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
}

#[tokio::test]
async fn streaming_and_effort_header() {
    let app = app();
    let (s, h, body) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "@@think@@"}], "stream": true,
               "chat_template_kwargs": {"reasoning_effort": 0.5}, "temperature": 0}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
    assert_eq!(h["x-hivengine-effort"], "0.5");
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut finish = None;
    for d in body.split("\n\n").filter_map(|e| e.strip_prefix("data: ")) {
        if d == "[DONE]" {
            continue;
        }
        let c: Value = serde_json::from_str(d).unwrap();
        let Some(ch) = c["choices"].get(0) else {
            continue;
        };
        reasoning.push_str(ch["delta"]["reasoning_content"].as_str().unwrap_or(""));
        content.push_str(ch["delta"]["content"].as_str().unwrap_or(""));
        if let Some(f) = ch["finish_reason"].as_str() {
            finish = Some(f.to_owned());
        }
    }
    assert_eq!((reasoning.as_str(), content.as_str()), ("Need it.", "437"));
    assert_eq!(finish.as_deref(), Some("stop"));
}

#[tokio::test]
async fn effort_out_of_range_is_a_400_by_name() {
    let app = app();
    let (s, _, body) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": 1.5}),
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["error"]["param"], "reasoning_effort");
    assert_eq!(v["error"]["code"], "invalid_value");
}

#[tokio::test]
async fn completions_are_raw() {
    let app = app();
    let (s, _, body) = post(
        &app,
        "/v1/completions",
        json!({"prompt": "<|message_user|><|content_text|>@@think@@<|end_message|>", "temperature": 0}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        v["choices"][0]["text"],
        "<|message_model|><|content_thinking|>Need it.<|end_message|><|message_model|><|content_text|>437<|end_message|>"
    );
}

#[tokio::test]
async fn enable_drafter_validation_ignored_header_and_timings() {
    let app = app();

    // Non-bool `enable_drafter` is 400 invalid_value on both routes.
    for (path, body) in [
        (
            "/v1/chat/completions",
            json!({"messages": [{"role": "user", "content": "hi"}], "enable_drafter": "yes"}),
        ),
        (
            "/v1/completions",
            json!({"prompt": "hi", "enable_drafter": 1}),
        ),
    ] {
        let (s, _, raw) = post(&app, path, body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{path}: {raw}");
        let v: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(v["error"]["code"], "invalid_value");
        assert_eq!(v["error"]["param"], "enable_drafter");
    }

    // With no drafter loaded (`ScriptCore::has_drafter() == false`), `enable_drafter` is accepted
    // and listed in `x-hivengine-ignored` (E6 §9.2); timings carry draft_n = 0 / draft_accepted_n = 0.
    let (s, h, raw) = post(
        &app,
        "/v1/chat/completions",
        json!({"messages": [{"role": "user", "content": "@@think@@"}], "temperature": 0, "enable_drafter": false}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{raw}");
    assert!(
        h["x-hivengine-ignored"]
            .to_str()
            .unwrap()
            .contains("enable_drafter"),
        "ignored header must list enable_drafter when no drafter is loaded"
    );
    let v: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(v["usage"]["timings"]["draft_n"], 0);
    assert_eq!(v["usage"]["timings"]["draft_accepted_n"], 0);

    // When omitted, `x-hivengine-ignored` is not emitted.
    let (s, h, raw) = post(
        &app,
        "/v1/completions",
        json!({"prompt": "hello", "temperature": 0}),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{raw}");
    assert!(h.get("x-hivengine-ignored").is_none());
    let v: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(v["usage"]["timings"]["draft_n"], 0);
    assert_eq!(v["usage"]["timings"]["draft_accepted_n"], 0);
}
