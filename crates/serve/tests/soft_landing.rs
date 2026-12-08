//! CLI, budget arithmetic, speculative `TurnWalk`, and HTTP integration tests for two-stage
//! soft thinking landing (`T1`).

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use chat::detok::ByteTable;
use chat::encode::PromptEncoder;
use chat::family::{ChatFamily, Inkling2};
use chat::output::{OutputConfig, THINK_WARN1_CUE, THINK_WARN2_CUE, ThinkBudgetConfig};
use chat::types::{Finish, Next, Params};
use serve::cli::{
    CliError, DEFAULT_THINK_RESERVE_ANSWER, DEFAULT_THINK_WARN1_CAP, DEFAULT_THINKING_BUDGET,
    parse_serve_with_env,
};
use serve::http::{
    ChatOutput, RequestLog, ThinkLandingConfig, resolve_effective_thinking_budget, stats::Recent,
};
use serve::metrics::Metrics;
use serve::sched::JobRequest;
use serve::seam::{Core, CoreError, CoreInfo, Keep, Run, Step, WalkNext, WalkOutcome, WalkStep};
use serve::turn::{SamplerChooser, Turn, TurnEvent, TurnStepResult, TurnTimings};
use tokenizers::Tokenizer;

fn empty_env(_: &str) -> Option<String> {
    None
}

#[test]
fn cli_soft_think_landing_flags_defaults_and_validation() {
    let base = ["--serve", "--model", "/tmp/m", "--port", "8080"];
    let parsed = parse_serve_with_env(&base, empty_env).expect("base args parse");
    assert_eq!(parsed.default_thinking_budget, DEFAULT_THINKING_BUDGET);
    assert_eq!(parsed.default_thinking_budget, 0);
    assert_eq!(parsed.think_warn1_cap, DEFAULT_THINK_WARN1_CAP);
    assert_eq!(parsed.think_warn1_cap, 32_768);
    assert_eq!(parsed.think_reserve_answer, DEFAULT_THINK_RESERVE_ANSWER);
    assert_eq!(parsed.think_reserve_answer, 2_048);
    assert!(!parsed.soft_think_landing);

    // All valid overrides accepted together.
    let custom = [
        "--serve",
        "--model",
        "/tmp/m",
        "--port",
        "8080",
        "--default-thinking-budget",
        "8192",
        "--think-warn1-cap",
        "4096",
        "--think-reserve-answer",
        "1024",
        "--soft-think-landing",
    ];
    let p2 = parse_serve_with_env(&custom, empty_env).expect("custom args parse");
    assert_eq!(p2.default_thinking_budget, 8192);
    assert_eq!(p2.think_warn1_cap, 4096);
    assert_eq!(p2.think_reserve_answer, 1024);
    assert!(p2.soft_think_landing);

    // Boundary values: 0 and 64 for default-thinking-budget, 32 for warn1-cap, 64 for reserve.
    for val in ["0", "64"] {
        let a = [
            "--serve",
            "--model",
            "/tmp/m",
            "--port",
            "8080",
            "--default-thinking-budget",
            val,
            "--think-warn1-cap",
            "32",
            "--think-reserve-answer",
            "64",
        ];
        assert!(parse_serve_with_env(&a, empty_env).is_ok(), "val={val}");
    }

    // Invalid values and duplicates rejected with CliError::BadValue.
    let bad_cases: &[(&[&str], &str)] = &[
        (
            &["--default-thinking-budget", "1"],
            "--default-thinking-budget",
        ),
        (
            &["--default-thinking-budget", "63"],
            "--default-thinking-budget",
        ),
        (
            &["--default-thinking-budget", "abc"],
            "--default-thinking-budget",
        ),
        (
            &[
                "--default-thinking-budget",
                "64",
                "--default-thinking-budget",
                "128",
            ],
            "--default-thinking-budget",
        ),
        (&["--think-warn1-cap", "0"], "--think-warn1-cap"),
        (&["--think-warn1-cap", "31"], "--think-warn1-cap"),
        (
            &["--think-warn1-cap", "64", "--think-warn1-cap", "64"],
            "--think-warn1-cap",
        ),
        (&["--think-reserve-answer", "0"], "--think-reserve-answer"),
        (&["--think-reserve-answer", "63"], "--think-reserve-answer"),
        (
            &[
                "--think-reserve-answer",
                "64",
                "--think-reserve-answer",
                "64",
            ],
            "--think-reserve-answer",
        ),
        (
            &["--soft-think-landing", "--soft-think-landing"],
            "--soft-think-landing",
        ),
    ];
    for (extra, bad_flag) in bad_cases {
        let mut argv: Vec<&str> = base.to_vec();
        argv.extend_from_slice(extra);
        let err = parse_serve_with_env(&argv, empty_env).unwrap_err();
        assert_eq!(
            err,
            CliError::BadValue((*bad_flag).to_owned()),
            "argv={argv:?}"
        );
    }
}

#[test]
fn effective_thinking_budget_arithmetic_matches_contract() {
    let off = ThinkLandingConfig::default();
    assert_eq!(resolve_effective_thinking_budget(None, 32_768, off), None);
    assert_eq!(
        resolve_effective_thinking_budget(Some(0), 32_768, off),
        None
    );

    // Explicit `tb` capped to leave answer room inside `granted` when `granted >= 128`.
    assert_eq!(
        resolve_effective_thinking_budget(Some(256), 512, off),
        Some(256)
    );
    assert_eq!(
        resolve_effective_thinking_budget(Some(256), 256, off),
        Some(192)
    );
    assert_eq!(
        resolve_effective_thinking_budget(Some(40_000), 32_768, off),
        Some(30_720)
    );
    assert_eq!(
        resolve_effective_thinking_budget(Some(256), 128, off),
        Some(96)
    );
    // Below 128 granted, keep raw_tb uncapped.
    assert_eq!(
        resolve_effective_thinking_budget(Some(256), 100, off),
        Some(256)
    );

    // Auto-landing (`--soft-think-landing`): activates when omitted and `granted >= 4096`.
    let auto = ThinkLandingConfig {
        auto_landing: true,
        ..ThinkLandingConfig::default()
    };
    assert_eq!(resolve_effective_thinking_budget(None, 4095, auto), None);
    assert_eq!(
        resolve_effective_thinking_budget(None, 4096, auto),
        Some(3072)
    );
    assert_eq!(
        resolve_effective_thinking_budget(None, 6000, auto),
        Some(4500)
    );
    assert_eq!(
        resolve_effective_thinking_budget(None, 8192, auto),
        Some(6144)
    );
    assert_eq!(
        resolve_effective_thinking_budget(None, 32_768, auto),
        Some(30_720)
    );
    // Explicit `"thinking_budget": 0` overrides `--soft-think-landing` and server default!
    let both = ThinkLandingConfig {
        default_thinking_budget: 8192,
        auto_landing: true,
        ..ThinkLandingConfig::default()
    };
    assert_eq!(
        resolve_effective_thinking_budget(Some(0), 32_768, both),
        None
    );
    assert_eq!(
        resolve_effective_thinking_budget(None, 32_768, both),
        Some(8192)
    );
    assert_eq!(
        resolve_effective_thinking_budget(None, 8192, both),
        Some(6144)
    );

    // Extreme reserve_answer never collapses auto-landing below granted/2 at granted >= 8192.
    let huge_reserve = ThinkLandingConfig {
        reserve_answer: 10_000,
        auto_landing: true,
        ..ThinkLandingConfig::default()
    };
    assert_eq!(
        resolve_effective_thinking_budget(None, 8192, huge_reserve),
        Some(4096)
    );
}

#[test]
fn request_log_appends_think_landing_stage_only_when_fired() {
    let log = RequestLog {
        id: "chatcmpl-sl1".into(),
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
        predicted_n: 50,
        predicted_ms: 500.0,
        reasoning_tokens: 40,
        forced_tokens: 5,
        draft_n: 0,
        draft_accepted_n: 0,
        slot_id: 0,
        think_landing_stage: None,
        loop_guard_tripped: false,
        reasoning_conf: None,
    };
    let plain = log.format_done(Finish::Stop, &t);
    assert!(!plain.contains("think_landing="));

    t.think_landing_stage = Some("warn2");
    let landed = log.format_done(Finish::Stop, &t);
    assert!(landed.ends_with(" think_landing=warn2"), "got: {landed}");
}

/// Speculative multi-token `Core` mock verifying that `TurnWalk::decided` immediately stops the
/// speculative round on the exact token where `OutputMachine::next()` flips `Free -> Force(_)`,
/// so forced cue/close tokens execute immediately on the next `step_decode` tick.
#[test]
fn turn_walk_stops_speculative_round_immediately_on_force_transition() {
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
            // Attempt a speculative burst of up to 8 tokens per call.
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

    let warn1_ids = enc.encode_text_no_added("[W1]").unwrap();
    let warn2_ids = enc.encode_text_no_added("[W2]").unwrap();
    let x_id = enc.encode_text_no_added("x").unwrap()[0];

    // Script: open thinking, 55 free 'x' tokens (budget=64 -> 1 header + 4 warn1 + 4 warn2 + 55 = 64),
    // then final answer + end tokens.
    let mut script = vec![200_001u32, 200_008u32]; // <|message_model|><|content_thinking|>
    script.extend(std::iter::repeat_n(x_id, 55));
    script.extend(
        enc.encode_plain("OK<|end_message|><|content_model_end_sampling|>")
            .unwrap(),
    );

    let cfg = OutputConfig {
        think_budget: Some(ThinkBudgetConfig {
            budget: 64,
            warn1_cap: 32_768,
            warn1_ids: warn1_ids.clone(),
            warn2_ids: warn2_ids.clone(),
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
        id: "turn-spec-test".into(),
        prompt: vec![1, 2],
        media: Vec::new(),
        budget: 256,
        chooser: Box::new(chooser),
        output: Box::new(ChatOutput::new(out, "turn-spec-test".into())),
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
    for _ in 0..300 {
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
        "TurnWalk::decided must break speculative burst immediately when output flips Free -> Force"
    );
    let mut expected_forced = Vec::new();
    expected_forced.extend_from_slice(&warn1_ids);
    expected_forced.extend_from_slice(&warn2_ids);
    expected_forced.extend_from_slice(&[200_010, 200_001, 200_004]); // END_MESSAGE, MESSAGE_MODEL, CONTENT_TEXT
    assert_eq!(core.forced_seen, expected_forced);
    assert_eq!(finished_reason, Some(Finish::Stop));
    assert_eq!(
        finished_timings.expect("finished").think_landing_stage,
        Some("closed")
    );

    let mut folded = chat::fold::Folded::default();
    while let Ok(ev) = rx.try_recv() {
        if let TurnEvent::Output(e) = ev {
            folded.push(&e);
        }
    }
    assert!(folded.reasoning.contains("[W1]"));
    assert!(folded.reasoning.contains("[W2]"));
    assert_eq!(folded.content, "OK");
    // Suppress unused imports warning if script-engine is off.
    let _ = (THINK_WARN1_CUE, THINK_WARN2_CUE, Next::Free);
}

#[cfg(feature = "script-engine")]
mod http_tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use axum::Router;
    use axum::body::Body;
    use axum::http::{Request, Response, StatusCode};
    use chat::output::{THINK_WARN1_CUE, THINK_WARN2_CUE};
    use http_body_util::BodyExt;
    use serde_json::{Value, json};
    use serve::cli::ApiKey;
    use serve::engine_thread::EngineHandle;
    use serve::http::{AppState, PromptKit, ThinkLandingConfig, router};
    use serve::metrics::Metrics;
    use serve::script_core::{ScriptCore, ScriptRule, ScriptSpec};
    use serve::tokenizer::stop_ids_from_dir;
    use tokenizers::Tokenizer;
    use tower::ServiceExt;

    const KEY: &str = "soft-landing-key";
    const SERVED: &str = "inkling2-mini-hrnax";

    fn pack() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/packs/script")
    }

    struct App {
        router: Router,
        _engine: EngineHandle,
    }

    fn app_with(spec: ScriptSpec, ctx: u64, think_landing: ThinkLandingConfig) -> App {
        let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();
        let stops = stop_ids_from_dir(&pack()).unwrap();
        let sched = spec.sched_config();
        let core = ScriptCore::from_spec(spec, tok, stops, ctx, 1);
        let metrics = Arc::new(Metrics::new(ctx, 1));
        let engine = EngineHandle::spawn_with_core(core, sched, Arc::clone(&metrics));
        let kit = PromptKit::from_pack_dir(&pack(), ctx, None)
            .unwrap()
            .with_think_landing(think_landing);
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

    fn runaway_text_spec(think_chars: usize) -> ScriptSpec {
        // Script emits `<|message_model|><|content_thinking|>` + `think_chars` of 'a' +
        // `Final 42.<|end_message|><|content_model_end_sampling|>`.
        // Without soft landing, the whole thing stays inside Thinking and prints NO content!
        // With soft landing, Stage 3 forces [END_MESSAGE, MESSAGE_MODEL, CONTENT_TEXT] before
        // `Final 42.`, so `Final 42.` lands cleanly in `content` with `finish_reason = "stop"`!
        // Use 'q' / 'z' (neither appears in THINK_WARN1_CUE / THINK_WARN2_CUE) so ScriptCore's
        // `Step::Force` matching never advances `step_idx` during cue injection.
        let emit = format!(
            "<|message_model|><|content_thinking|>{}Final 42.<|end_message|><|content_model_end_sampling|>",
            "q".repeat(think_chars)
        );
        let mut spec: ScriptSpec =
            serde_json::from_str(&std::fs::read_to_string(pack().join("script.json")).unwrap())
                .unwrap();
        spec.default = emit;
        spec.rules = vec![ScriptRule {
            when: "TOOL_LANDING".into(),
            emit: Some(format!(
                "<|message_model|><|content_thinking|>{}get_weather<|content_invoke_tool_json|>{{\"name\":\"get_weather\",\"args\":{{\"city\":\"Paris\"}}}}<|end_message|><|content_model_end_sampling|>",
                "z".repeat(think_chars)
            )),
            rows: None,
            ms_per_token: None,
            fail_at: None,
            panic_at: None,
        }];
        spec.prefill_ms_per_chunk = 0;
        spec.fake_prefix_reuse = false;
        spec
    }

    #[tokio::test]
    async fn http_chat_soft_landing_text_tools_stream_and_zero_overhead_when_off() {
        // On the byte-level toy tokenizer, THINK_WARN1_CUE is 86 tokens and THINK_WARN2_CUE is 109
        // tokens. With thinking_budget = 1024: warn1 @ 614 (+86 = 700), warn2 @ 870 (+109 = 979),
        // close @ 1024 (after 1024 - 195 - 1 = 828 'a' chars). Using 828 'a's puts `Final 42.`
        // immediately after Stage 3 close!
        let app = app_with(runaway_text_spec(828), 8192, ThinkLandingConfig::default());

        // 1. Invalid thinking_budget (1..=63) -> 400 invalid_value.
        let (st, _, raw) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "thinking_budget": 32
                }),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        let err: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(err["error"]["code"], "invalid_value");
        assert_eq!(err["error"]["param"], "thinking_budget");

        // 2. Disabled (omitted or 0): zero soft-landing interference, no header, no ignored warning.
        let (st_off, hdr_off, raw_off) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 2048,
                    "temperature": 0
                }),
            ),
        )
        .await;
        assert_eq!(st_off, StatusCode::OK);
        assert!(hdr_off.get("x-hivengine-think-landing").is_none());
        assert!(hdr_off.get("x-hivengine-ignored").is_none());
        let body_off: Value = serde_json::from_str(&raw_off).unwrap();
        assert!(
            body_off["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .is_empty(),
            "without soft landing the script never leaves thinking"
        );
        assert!(
            !body_off["choices"][0]["message"]["reasoning_content"]
                .as_str()
                .unwrap()
                .contains("[Note:")
        );

        let (st_z, hdr_z, raw_z) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 2048,
                    "temperature": 0,
                    "thinking_budget": 0
                }),
            ),
        )
        .await;
        assert_eq!(st_z, StatusCode::OK);
        assert!(hdr_z.get("x-hivengine-think-landing").is_none());
        assert!(hdr_z.get("x-hivengine-ignored").is_none());
        let body_z: Value = serde_json::from_str(&raw_z).unwrap();
        assert_eq!(
            body_z["choices"][0]["message"],
            body_off["choices"][0]["message"]
        );

        // 3. Active `thinking_budget: 1024` (no tools): injects warn1 + warn2 cues in reasoning,
        //    closes cleanly into content, emits `x-hivengine-think-landing: closed`, finish=stop.
        let (st_on, hdr_on, raw_on) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 2048,
                    "temperature": 0,
                    "thinking_budget": 1024
                }),
            ),
        )
        .await;
        assert_eq!(st_on, StatusCode::OK);
        assert_eq!(
            hdr_on
                .get("x-hivengine-think-landing")
                .and_then(|v| v.to_str().ok()),
            Some("closed")
        );
        assert!(hdr_on.get("x-hivengine-ignored").is_none());
        let body_on: Value = serde_json::from_str(&raw_on).unwrap();
        assert_eq!(body_on["choices"][0]["finish_reason"], "stop");
        assert_eq!(body_on["choices"][0]["message"]["content"], "Final 42.");
        let reasoning = body_on["choices"][0]["message"]["reasoning_content"]
            .as_str()
            .unwrap();
        assert!(reasoning.contains(THINK_WARN1_CUE), "missing warn1 cue");
        assert!(reasoning.contains(THINK_WARN2_CUE), "missing warn2 cue");

        // 4. Active `thinking_budget: 1024` WITH tools: lands cleanly into tool call (finish=tool_calls).
        let (st_tool, hdr_tool, raw_tool) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "TOOL_LANDING"}],
                    "max_tokens": 2048,
                    "temperature": 0,
                    "thinking_budget": 1024,
                    "tools": [{
                        "type": "function",
                        "function": {"name": "get_weather", "parameters": {"type": "object"}}
                    }]
                }),
            ),
        )
        .await;
        assert_eq!(st_tool, StatusCode::OK);
        assert_eq!(
            hdr_tool
                .get("x-hivengine-think-landing")
                .and_then(|v| v.to_str().ok()),
            Some("closed")
        );
        let body_tool: Value = serde_json::from_str(&raw_tool).unwrap();
        assert_eq!(body_tool["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(
            body_tool["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "get_weather"
        );
        assert_eq!(
            body_tool["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            r#"{"city":"Paris"}"#
        );

        // 5. Streaming SSE emits warn1 & warn2 through delta.reasoning_content and lands in content.
        let (st_sse, _, raw_sse) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 2048,
                    "temperature": 0,
                    "thinking_budget": 1024,
                    "stream": true
                }),
            ),
        )
        .await;
        assert_eq!(st_sse, StatusCode::OK);
        let mut sse_reasoning = String::new();
        let mut sse_content = String::new();
        let mut sse_finish = None;
        for chunk in raw_sse
            .split("\n\n")
            .filter_map(|s| s.strip_prefix("data: "))
        {
            if chunk == "[DONE]" {
                break;
            }
            let v: Value = serde_json::from_str(chunk).unwrap();
            if let Some(r) = v["choices"][0]["delta"]["reasoning_content"].as_str() {
                sse_reasoning.push_str(r);
            }
            if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                sse_content.push_str(c);
            }
            if let Some(f) = v["choices"][0]["finish_reason"].as_str() {
                sse_finish = Some(f.to_owned());
            }
        }
        assert!(sse_reasoning.contains(THINK_WARN1_CUE));
        assert!(sse_reasoning.contains(THINK_WARN2_CUE));
        assert_eq!(sse_content, "Final 42.");
        assert_eq!(sse_finish.as_deref(), Some("stop"));
    }

    #[tokio::test]
    async fn http_auto_soft_landing_and_responses_api() {
        // Auto-landing (`--soft-think-landing`) with max_tokens = 4096 -> effective_tb = 3072.
        // In toy tokenizer: warn1 = 86, warn2 = 109, +1 for CONTENT_THINKING = 196.
        // 3072 - 196 = 2876 'a' chars before `Final 42.`!
        let auto_cfg = ThinkLandingConfig {
            auto_landing: true,
            ..ThinkLandingConfig::default()
        };
        let app = app_with(runaway_text_spec(2876), 8192, auto_cfg);

        // Caller omits `thinking_budget` with `max_tokens: 4096`: auto-landing closes at 3072!
        let (st, hdr, raw) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4096,
                    "temperature": 0
                }),
            ),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(
            hdr.get("x-hivengine-think-landing")
                .and_then(|v| v.to_str().ok()),
            Some("closed")
        );
        let body: Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        assert_eq!(body["choices"][0]["message"]["content"], "Final 42.");

        // Caller explicitly passes `thinking_budget: 0`: disables auto-landing!
        let (st0, hdr0, raw0) = send(
            &app,
            post(
                "/v1/chat/completions",
                &json!({
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4096,
                    "temperature": 0,
                    "thinking_budget": 0
                }),
            ),
        )
        .await;
        assert_eq!(st0, StatusCode::OK);
        assert!(hdr0.get("x-hivengine-think-landing").is_none());
        let body0: Value = serde_json::from_str(&raw0).unwrap();
        assert!(
            body0["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .is_empty()
        );

        // `/v1/responses` forwards `thinking_budget` cleanly without `x-hivengine-ignored` and
        // sets `x-hivengine-think-landing: closed`.
        let app_resp = app_with(runaway_text_spec(828), 8192, ThinkLandingConfig::default());
        let (st_r, hdr_r, raw_r) = send(
            &app_resp,
            post(
                "/v1/responses",
                &json!({
                    "input": "hi",
                    "max_output_tokens": 2048,
                    "temperature": 0,
                    "thinking_budget": 1024
                }),
            ),
        )
        .await;
        assert_eq!(st_r, StatusCode::OK);
        assert!(hdr_r.get("x-hivengine-ignored").is_none());
        assert_eq!(
            hdr_r
                .get("x-hivengine-think-landing")
                .and_then(|v| v.to_str().ok()),
            Some("closed")
        );
        let body_r: Value = serde_json::from_str(&raw_r).unwrap();
        assert_eq!(body_r["status"], "completed");
        let output = body_r["output"].as_array().unwrap();
        let msg = output
            .iter()
            .find(|item| item["type"] == "message")
            .expect("message output item");
        assert_eq!(msg["content"][0]["text"], "Final 42.");
    }
}
