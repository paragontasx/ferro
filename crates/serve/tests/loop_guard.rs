//! CLI, `TurnWalk` speculative burst, `RequestLog`, and HTTP end-to-end tests for in-engine
//! real-time reasoning Loop-Guard (`T3`).

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use chat::detok::ByteTable;
use chat::encode::PromptEncoder;
use chat::family::{ChatFamily, Inkling2};
use chat::loop_guard::{LOOP_BREAK_CUE, LoopGuardConfig};
use chat::output::OutputConfig;
use chat::types::{Finish, Next, Params};
use serve::cli::{CliError, parse_serve_with_env};
use serve::http::{ChatOutput, RequestLog, resolve_loop_guard_enabled, stats::Recent};
use serve::metrics::Metrics;
use serve::sched::JobRequest;
use serve::seam::{Core, CoreError, CoreInfo, Keep, Run, Step, WalkNext, WalkOutcome, WalkStep};
use serve::turn::{SamplerChooser, Turn, TurnEvent, TurnStepResult, TurnTimings};
use tokenizers::Tokenizer;

fn empty_env(_: &str) -> Option<String> {
    None
}

#[test]
fn cli_loop_guard_flag_defaults_parsing_and_duplicate_rejection() {
    let base = ["--serve", "--model", "/tmp/m", "--port", "8080"];
    let parsed = parse_serve_with_env(&base, empty_env).expect("base args parse");
    assert!(!parsed.loop_guard);

    let enabled = [
        "--serve",
        "--model",
        "/tmp/m",
        "--port",
        "8080",
        "--loop-guard",
    ];
    let p2 = parse_serve_with_env(&enabled, empty_env).expect("--loop-guard parses");
    assert!(p2.loop_guard);

    let dup = [
        "--serve",
        "--model",
        "/tmp/m",
        "--port",
        "8080",
        "--loop-guard",
        "--loop-guard",
    ];
    assert_eq!(
        parse_serve_with_env(&dup, empty_env).unwrap_err(),
        CliError::BadValue("--loop-guard".to_owned())
    );
}

#[test]
fn resolve_loop_guard_truth_table_and_request_log() {
    assert!(!resolve_loop_guard_enabled(None, false));
    assert!(resolve_loop_guard_enabled(None, true));
    assert!(resolve_loop_guard_enabled(Some(true), false));
    assert!(resolve_loop_guard_enabled(Some(true), true));
    assert!(!resolve_loop_guard_enabled(Some(false), false));
    assert!(!resolve_loop_guard_enabled(Some(false), true));

    let log = RequestLog {
        id: "chatcmpl-lg1".into(),
        route: "chat",
        stream: false,
        effort: Some("high".into()),
        compacted: None,
        iq: None,
        recent: Arc::new(Recent::default()),
    };
    let mut t = TurnTimings {
        wait_ms: 0.0,
        prompt_n: 10,
        cached_n: 0,
        prompt_ms: 100.0,
        predicted_n: 400,
        predicted_ms: 1000.0,
        reasoning_tokens: 380,
        forced_tokens: 0,
        draft_n: 0,
        draft_accepted_n: 0,
        slot_id: 0,
        think_landing_stage: None,
        loop_guard_tripped: false,
        reasoning_conf: None,
    };
    assert!(!log.format_done(Finish::Stop, &t).contains("loop_guard="));

    t.think_landing_stage = Some("closed");
    t.loop_guard_tripped = true;
    let line = log.format_done(Finish::Stop, &t);
    assert!(
        line.contains("think_landing=closed") && line.ends_with(" loop_guard=tripped"),
        "got: {line}"
    );
}

/// Verifies that when `LoopDetector` trips mid-speculative burst in `TurnWalk::decided`, the
/// speculative round stops immediately on that exact token, injects the loop-break cue + Stage 3
/// close via `Step::Force` on the live slot (zero restart!), lands cleanly with `Finish::Stop`,
/// and sets `TurnTimings.loop_guard_tripped == true`.
#[test]
fn turn_walk_stops_speculative_burst_on_loop_guard_trip_and_sets_timings() {
    struct BurstSpecCore {
        burst_tokens: Vec<u32>,
        cursor: usize,
        forced_seen: Vec<u32>,
        stopped_mid_burst: bool,
    }

    impl Core for BurstSpecCore {
        fn info(&self) -> CoreInfo {
            CoreInfo {
                ctx_size: 4096,
                slots: 1,
                chunk: 64,
                defined_vocab: 200_058,
                vocab_rows: 200_058,
                stop_ids: vec![200_006],
            }
        }
        fn held(&self, _slot: usize) -> u64 {
            0
        }
        fn begin(&mut self, _slot: usize, _prompt: &[u32]) -> Result<usize, CoreError> {
            Ok(0)
        }
        fn prefill(&mut self, _slot: usize, _ids: &[u32], _last: bool) -> Result<(), CoreError> {
            Ok(())
        }
        fn decode(&mut self, _slot: usize, step: Step<'_>) -> Result<Run, CoreError> {
            match step {
                Step::Force(ids) => {
                    self.forced_seen.extend_from_slice(ids);
                    Ok(ids.to_vec())
                }
                Step::Choose { .. } => unreachable!("free steps go through decode_walk"),
            }
        }
        fn decode_walk(
            &mut self,
            _slot: usize,
            step: WalkStep<'_>,
        ) -> Result<WalkOutcome, CoreError> {
            let mut run = Vec::new();
            for i in 0..8 {
                if self.cursor >= self.burst_tokens.len() {
                    break;
                }
                let tok = self.burst_tokens[self.cursor];
                self.cursor += 1;
                run.push(tok);
                if step.walk.decided(tok) == WalkNext::Stop {
                    if i < 7 {
                        self.stopped_mid_burst = true;
                    }
                    break;
                }
            }
            Ok(WalkOutcome {
                run,
                spec: Default::default(),
            })
        }
        fn end(&mut self, _slot: usize, _keep: Keep) -> Result<(), CoreError> {
            Ok(())
        }
    }

    let tok_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/tok/inkling2-toy/tokenizer.json");
    let tok = Tokenizer::from_file(&tok_path).unwrap();
    let enc = PromptEncoder::from_file(&tok_path).unwrap();
    let specials = Arc::new(Inkling2.specials(&tok, vec![200_006]).unwrap());
    let table = Arc::new(ByteTable::from_tokenizer(&tok));

    let cue_ids = enc.encode_text_no_added(LOOP_BREAK_CUE).unwrap();
    // Script: open thinking, 256 tokens of a 20-token repeating cycle (trips at token 256 right on
    // a non-8 boundary because header took 2 tokens!), followed immediately by final answer + EOS.
    let mut script = vec![200_001u32, 200_008u32]; // <|message_model|><|content_thinking|>
    let cycle = enc.encode_text_no_added("0123456789ABCDEFGHIJ").unwrap();
    assert_eq!(cycle.len(), 20);
    for i in 0..256 {
        script.push(cycle[i % 20]);
    }
    script.extend(
        enc.encode_plain("FINAL_OK<|end_message|><|content_model_end_sampling|>")
            .unwrap(),
    );

    let cfg = OutputConfig {
        loop_guard: Some(LoopGuardConfig {
            cue_ids: cue_ids.clone(),
            newline_id: None,
        }),
        ..OutputConfig::chat()
    };
    let out = Inkling2.output(Arc::clone(&specials), Arc::clone(&table), cfg);
    let chooser = SamplerChooser::new(chat::sampler::Sampler::new(
        Params::default(),
        1,
        specials.defined_vocab,
        specials.masked_special_ids.clone(),
    ));
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let now = Instant::now();
    let job = JobRequest {
        id: "turn-lg-spec".into(),
        prompt: vec![1, 2],
        media: Vec::new(),
        budget: 1024,
        chooser: Box::new(chooser),
        output: Box::new(ChatOutput::new(out, "turn-lg-spec".into())),
        enable_drafter: true,
        collect_confidence: false,
    };
    let mut turn = Turn::new(job, 0, 2, now, now, cancel, tx);
    let mut core = BurstSpecCore {
        burst_tokens: script,
        cursor: 0,
        forced_seen: Vec::new(),
        stopped_mid_burst: false,
    };
    let metrics = Metrics::new(4096, 1);

    let mut finished_timings = None;
    let mut finished_reason = None;
    for _ in 0..1000 {
        match turn.step_decode(&mut core, &metrics) {
            TurnStepResult::Continue { .. } => {}
            TurnStepResult::Finished {
                finish, timings, ..
            } => {
                finished_reason = Some(finish);
                finished_timings = Some(timings);
                break;
            }
            TurnStepResult::CoreErr(e) => panic!("unexpected CoreErr: {e}"),
        }
    }

    assert!(
        core.stopped_mid_burst,
        "TurnWalk must break speculative burst immediately when loop-guard flips Free -> Force"
    );
    let mut expected_forced = cue_ids;
    expected_forced.extend_from_slice(&[200_010, 200_001, 200_004]);
    assert_eq!(core.forced_seen, expected_forced);
    assert_eq!(finished_reason, Some(Finish::Stop));
    let timings = finished_timings.expect("turn finished");
    assert!(timings.loop_guard_tripped);
    assert_eq!(timings.think_landing_stage, Some("closed"));

    let mut folded = chat::fold::Folded::default();
    while let Ok(ev) = rx.try_recv() {
        if let TurnEvent::Output(e) = ev {
            folded.push(&e);
        }
    }
    assert!(folded.reasoning.contains(LOOP_BREAK_CUE));
    assert_eq!(folded.content, "FINAL_OK");
    let _ = Next::Free;
}

#[cfg(feature = "script-engine")]
mod http_tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use axum::Router;
    use axum::body::Body;
    use axum::http::{Request, Response, StatusCode};
    use chat::loop_guard::LOOP_BREAK_CUE;
    use http_body_util::BodyExt;
    use serde_json::{Value, json};
    use serve::cli::ApiKey;
    use serve::engine_thread::EngineHandle;
    use serve::http::{AppState, PromptKit, router};
    use serve::metrics::Metrics;
    use serve::script_core::{ScriptCore, ScriptRule, ScriptSpec};
    use serve::tokenizer::stop_ids_from_dir;
    use tokenizers::Tokenizer;
    use tower::ServiceExt;

    const KEY: &str = "loop-guard-key";
    const SERVED: &str = "inkling2-mini-hrnax";

    fn pack() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/packs/script")
    }

    struct App {
        router: Router,
        _engine: EngineHandle,
    }

    fn app_with(spec: ScriptSpec, ctx: u64, loop_guard_cli: bool) -> App {
        let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();
        let stops = stop_ids_from_dir(&pack()).unwrap();
        let sched = spec.sched_config();
        let core = ScriptCore::from_spec(spec, tok, stops, ctx, 1);
        let metrics = Arc::new(Metrics::new(ctx, 1));
        let engine = EngineHandle::spawn_with_core(core, sched, Arc::clone(&metrics));
        let kit = PromptKit::from_pack_dir(&pack(), ctx, None)
            .unwrap()
            .with_loop_guard(loop_guard_cli);
        let state = Arc::new(AppState::new(
            SERVED.to_owned(),
            Some(ApiKey::new(KEY)),
            Arc::clone(&metrics),
        ));
        state.set_ready(kit.into_serving(engine.scheduler()));
        App {
            router: router(Arc::clone(&state)),
            _engine: engine,
        }
    }

    fn post(path: &str, body: &Value) -> Request<Body> {
        Request::post(path)
            .header("authorization", format!("Bearer {KEY}"))
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    async fn send(app: &App, req: Request<Body>) -> (StatusCode, axum::http::HeaderMap, String) {
        let resp: Response<Body> = app.router.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let headers = resp.headers().clone();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, headers, String::from_utf8(bytes.to_vec()).unwrap())
    }

    fn looping_spec() -> ScriptSpec {
        // 256 tokens of an exact 20-token loop (using digits & uppercase letters absent from
        // LOOP_BREAK_CUE so ScriptCore's Step::Force matching stays parked right at "FINAL 42." /
        // "QueryWeather").
        let cycle = "0123456789ABCDEFGHIJ"; // 20 bytes = 20 tokens on toy tokenizer
        let mut loop_256 = String::with_capacity(256);
        while loop_256.len() < 256 {
            loop_256.push_str(cycle);
        }
        loop_256.truncate(256);

        let default_emit = format!(
            "<|message_model|><|content_thinking|>{loop_256}FINAL 42.<|end_message|><|content_model_end_sampling|>"
        );
        let tool_emit = format!(
            "<|message_model|><|content_thinking|>{loop_256}QueryWeather<|content_invoke_tool_json|>{{\"name\":\"QueryWeather\",\"args\":{{\"city\":\"Paris\"}}}}<|end_message|><|content_model_end_sampling|>"
        );
        // Clean non-loop reasoning (> 300 tokens) that must NOT trip loop-guard.
        let mut clean_think = String::new();
        for i in 0..30 {
            clean_think.push_str(&format!("Step_{i:02}_val_{}_ok ", i * 17 + 3));
        }
        let clean_emit = format!(
            "<|message_model|><|content_thinking|>{clean_think}<|end_message|><|message_model|><|content_text|>Clean answer.<|end_message|><|content_model_end_sampling|>"
        );

        let mut spec: ScriptSpec =
            serde_json::from_str(&std::fs::read_to_string(pack().join("script.json")).unwrap())
                .unwrap();
        spec.default = default_emit;
        spec.rules = vec![
            ScriptRule {
                when: "TOOL_LOOP".into(),
                emit: Some(tool_emit),
                rows: None,
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            },
            ScriptRule {
                when: "CLEAN_THINK".into(),
                emit: Some(clean_emit),
                rows: None,
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            },
        ];
        spec.prefill_ms_per_chunk = 0;
        spec.fake_prefix_reuse = false;
        spec
    }

    #[tokio::test]
    async fn http_chat_loop_guard_disabled_enabled_tools_stream_and_validation() {
        // Server default `--loop-guard` is OFF.
        let app = app_with(looping_spec(), 8192, false);

        // 1. Non-bool `loop_guard` -> 400 invalid_value.
        for bad in [json!("true"), json!(1), json!({})] {
            let (st, _, raw) = send(
                &app,
                post(
                    "/v1/chat/completions",
                    &json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "loop_guard": bad
                    }),
                ),
            )
            .await;
            assert_eq!(st, StatusCode::BAD_REQUEST);
            let err: Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(err["error"]["code"], "invalid_value");
            assert_eq!(err["error"]["param"], "loop_guard");
        }

        // 2. Omitted `loop_guard` when CLI flag is off: ZERO behavior change, no header, no ignored.
        let (st_off, hdr_off, raw_off) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1024,
                    "temperature": 0
                }),
            ),
        )
        .await;
        assert_eq!(st_off, StatusCode::OK);
        assert!(hdr_off.get("x-hivengine-loop-guard").is_none());
        assert!(hdr_off.get("x-hivengine-think-landing").is_none());
        assert!(hdr_off.get("x-hivengine-ignored").is_none());
        let body_off: Value = serde_json::from_str(&raw_off).unwrap();
        assert_eq!(body_off["choices"][0]["finish_reason"], "stop");
        assert!(
            body_off["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .is_empty(),
            "when disabled, script never leaves thinking"
        );
        assert!(
            !body_off["choices"][0]["message"]["reasoning_content"]
                .as_str()
                .unwrap()
                .contains(LOOP_BREAK_CUE)
        );

        // 3. Per-request `"loop_guard": true` overrides CLI default OFF -> rescues in-place!
        let (st_on, hdr_on, raw_on) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1024,
                    "temperature": 0,
                    "loop_guard": true
                }),
            ),
        )
        .await;
        assert_eq!(st_on, StatusCode::OK);
        assert_eq!(
            hdr_on
                .get("x-hivengine-loop-guard")
                .and_then(|v| v.to_str().ok()),
            Some("tripped")
        );
        assert!(hdr_on.get("x-hivengine-ignored").is_none());
        let body_on: Value = serde_json::from_str(&raw_on).unwrap();
        assert_eq!(body_on["choices"][0]["finish_reason"], "stop");
        assert_eq!(body_on["choices"][0]["message"]["content"], "FINAL 42.");
        assert!(
            body_on["choices"][0]["message"]["reasoning_content"]
                .as_str()
                .unwrap()
                .contains(LOOP_BREAK_CUE)
        );

        // 4. Tool-calling turn with `"loop_guard": true` lands cleanly into `tool_calls`!
        let (st_tool, hdr_tool, raw_tool) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "TOOL_LOOP"}],
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "QueryWeather",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}}
                            }
                        }
                    }],
                    "max_tokens": 1024,
                    "temperature": 0,
                    "loop_guard": true
                }),
            ),
        )
        .await;
        assert_eq!(st_tool, StatusCode::OK);
        assert_eq!(
            hdr_tool
                .get("x-hivengine-loop-guard")
                .and_then(|v| v.to_str().ok()),
            Some("tripped")
        );
        let body_tool: Value = serde_json::from_str(&raw_tool).unwrap();
        assert_eq!(body_tool["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            body_tool["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "QueryWeather"
        );
        assert_eq!(
            body_tool["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            r#"{"city":"Paris"}"#
        );

        // 5. Clean non-loop reasoning with `"loop_guard": true` -> never trips, no header.
        let (st_clean, hdr_clean, raw_clean) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "CLEAN_THINK"}],
                    "max_tokens": 1024,
                    "temperature": 0,
                    "loop_guard": true
                }),
            ),
        )
        .await;
        assert_eq!(st_clean, StatusCode::OK);
        assert!(hdr_clean.get("x-hivengine-loop-guard").is_none());
        let body_clean: Value = serde_json::from_str(&raw_clean).unwrap();
        assert_eq!(body_clean["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            body_clean["choices"][0]["message"]["content"],
            "Clean answer."
        );

        // 6. Streaming (`stream: true`) with `"loop_guard": true` delivers cue + clean final text.
        let (st_sse, _, raw_sse) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1024,
                    "temperature": 0,
                    "stream": true,
                    "loop_guard": true
                }),
            ),
        )
        .await;
        assert_eq!(st_sse, StatusCode::OK);
        let mut streamed_reasoning = String::new();
        let mut streamed_content = String::new();
        let mut finish_reason = None;
        for line in raw_sse.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let chunk: Value = serde_json::from_str(data).unwrap();
            if let Some(c) = chunk["choices"].as_array().and_then(|a| a.first()) {
                if let Some(r) = c["delta"]["reasoning_content"].as_str() {
                    streamed_reasoning.push_str(r);
                }
                if let Some(t) = c["delta"]["content"].as_str() {
                    streamed_content.push_str(t);
                }
                if let Some(fr) = c["finish_reason"].as_str() {
                    finish_reason = Some(fr.to_owned());
                }
            }
        }
        assert!(streamed_reasoning.contains(LOOP_BREAK_CUE));
        assert_eq!(streamed_content, "FINAL 42.");
        assert_eq!(finish_reason.as_deref(), Some("stop"));
    }

    #[tokio::test]
    async fn http_cli_flag_default_on_per_request_disable_and_responses_route() {
        // Server default `--loop-guard` is ON.
        let app = app_with(looping_spec(), 8192, true);

        // 1. Omitted `loop_guard` inherits CLI `--loop-guard` ON -> trips & rescues!
        let (st_def, hdr_def, raw_def) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1024,
                    "temperature": 0
                }),
            ),
        )
        .await;
        assert_eq!(st_def, StatusCode::OK);
        assert_eq!(
            hdr_def
                .get("x-hivengine-loop-guard")
                .and_then(|v| v.to_str().ok()),
            Some("tripped")
        );
        let body_def: Value = serde_json::from_str(&raw_def).unwrap();
        assert_eq!(body_def["choices"][0]["message"]["content"], "FINAL 42.");
        assert_eq!(body_def["choices"][0]["finish_reason"], "stop");

        // 2. Per-request `"loop_guard": false` explicitly disables even when CLI `--loop-guard` is ON!
        let (st_no, hdr_no, raw_no) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 1024,
                    "temperature": 0,
                    "loop_guard": false
                }),
            ),
        )
        .await;
        assert_eq!(st_no, StatusCode::OK);
        assert!(hdr_no.get("x-hivengine-loop-guard").is_none());
        let body_no: Value = serde_json::from_str(&raw_no).unwrap();
        assert!(
            body_no["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .is_empty(),
            "per-request loop_guard=false must override CLI --loop-guard"
        );

        // 3. `/v1/responses` inherits CLI `--loop-guard` and translates `"loop_guard": true|false`.
        let (st_r, hdr_r, raw_r) = send(
            &app,
            post(
                "/v1/responses",
                &json!({
                    "input": "hi",
                    "max_output_tokens": 1024,
                    "temperature": 0,
                    "loop_guard": true
                }),
            ),
        )
        .await;
        assert_eq!(st_r, StatusCode::OK);
        assert!(hdr_r.get("x-hivengine-ignored").is_none());
        assert_eq!(
            hdr_r
                .get("x-hivengine-loop-guard")
                .and_then(|v| v.to_str().ok()),
            Some("tripped")
        );
        let body_r: Value = serde_json::from_str(&raw_r).unwrap();
        assert_eq!(body_r["status"], "completed");
        let msg_text = body_r["output"]
            .as_array()
            .unwrap()
            .iter()
            .find(|item| item["type"] == "message")
            .and_then(|item| item["content"][0]["text"].as_str())
            .unwrap_or("");
        assert_eq!(msg_text, "FINAL 42.");

        // `/v1/responses` explicit `"loop_guard": false` disables rescue.
        let (st_rf, hdr_rf, _) = send(
            &app,
            post(
                "/v1/responses",
                &json!({
                    "input": "hi",
                    "max_output_tokens": 1024,
                    "temperature": 0,
                    "loop_guard": false
                }),
            ),
        )
        .await;
        assert_eq!(st_rf, StatusCode::OK);
        assert!(hdr_rf.get("x-hivengine-loop-guard").is_none());
        assert!(hdr_rf.get("x-hivengine-ignored").is_none());
    }
}
