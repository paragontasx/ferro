//! CLI, hysteresis threshold, UTF-8 boundary, immutability, multi-turn hysteresis, Priority 2
//! fallback, Qwen4, `/v1/responses`, and HTTP end-to-end tests for hysteresis prefix-preserving
//! context compaction (`T4`).

use std::sync::Arc;

use chat::types::Finish;
use serve::cli::{CliError, parse_serve_with_env};
use serve::http::compact::{
    CompactionReport, MIN_TEXT_CHARS, MIN_TOOL_CHARS, TEXT_HEAD_CHARS, TEXT_TAIL_CHARS,
    TOOL_HEAD_CHARS, TOOL_TAIL_CHARS, elide_text, should_trigger, target_tokens,
};
use serve::http::{RequestLog, resolve_context_compact_enabled, stats::Recent};
use serve::turn::TurnTimings;

fn empty_env(_: &str) -> Option<String> {
    None
}

#[test]
fn cli_context_compact_flag_defaults_parsing_and_duplicate_rejection() {
    let base = ["--serve", "--model", "/tmp/m", "--port", "8080"];
    let parsed = parse_serve_with_env(&base, empty_env).expect("base args parse");
    assert!(!parsed.context_compact);

    let enabled = [
        "--serve",
        "--model",
        "/tmp/m",
        "--port",
        "8080",
        "--context-compact",
    ];
    let p2 = parse_serve_with_env(&enabled, empty_env).expect("--context-compact parses");
    assert!(p2.context_compact);

    let dup = [
        "--serve",
        "--model",
        "/tmp/m",
        "--port",
        "8080",
        "--context-compact",
        "--context-compact",
    ];
    assert_eq!(
        parse_serve_with_env(&dup, empty_env).unwrap_err(),
        CliError::BadValue("--context-compact".to_owned())
    );
}

#[test]
fn resolve_context_compact_truth_table_and_request_log() {
    assert!(!resolve_context_compact_enabled(None, false));
    assert!(resolve_context_compact_enabled(None, true));
    assert!(resolve_context_compact_enabled(Some(true), false));
    assert!(resolve_context_compact_enabled(Some(true), true));
    assert!(!resolve_context_compact_enabled(Some(false), false));
    assert!(!resolve_context_compact_enabled(Some(false), true));

    let report = CompactionReport {
        compacted_messages: 3,
        before_tokens: 5200,
        after_tokens: 2650,
    };
    assert_eq!(report.header_value(), "3 msgs (5200 -> 2650 tok)");

    let mut log = RequestLog {
        id: "chatcmpl-cc1".into(),
        route: "chat",
        stream: false,
        effort: Some("high".into()),
        compacted: None,
        iq: None,
        recent: Arc::new(Recent::default()),
    };
    let t = TurnTimings {
        wait_ms: 0.0,
        prompt_n: 2650,
        cached_n: 200,
        prompt_ms: 100.0,
        predicted_n: 40,
        predicted_ms: 500.0,
        reasoning_tokens: 10,
        forced_tokens: 0,
        draft_n: 0,
        draft_accepted_n: 0,
        slot_id: 0,
        think_landing_stage: None,
        loop_guard_tripped: false,
        reasoning_conf: None,
    };
    assert!(!log.format_done(Finish::Stop, &t).contains("compacted="));

    log.compacted = Some(report.header_value());
    let line = log.format_done(Finish::Stop, &t);
    assert!(
        line.ends_with(" compacted=3 msgs (5200 -> 2650 tok)"),
        "got: {line}"
    );
}

#[test]
fn hysteresis_threshold_and_target_math() {
    // Small unit-test window (ctx <= 8192): trigger > 88% (3604), target = 70% (2867).
    assert_eq!(target_tokens(4096), 2867);
    assert!(!should_trigger(2867, 4096));
    assert!(!should_trigger(3604, 4096));
    assert!(should_trigger(3605, 4096));
    assert!(should_trigger(4096, 4096));
    assert!(should_trigger(5200, 4096));

    // Boundary ctx = 8192 uses pure 70%.
    assert_eq!(target_tokens(8192), 5734);

    // ctx = 10_000 (> 8192): min(7000, 10000 - 4096 = 5904) = 5904.
    assert_eq!(target_tokens(10_000), 5904);

    // Real 32K and 262K windows: 70% < ctx - 4096, opening >= 18% runway.
    assert_eq!(target_tokens(32_768), 22_937);
    assert_eq!(target_tokens(262_144), 183_500);
    assert!(!should_trigger(230_686, 262_144));
    assert!(should_trigger(230_687, 262_144));
    assert!(230_686 - target_tokens(262_144) >= 47_000);
}

#[test]
fn elide_text_utf8_char_boundaries_and_thresholds() {
    // At or below threshold: untouched.
    let exact_tool = "a".repeat(MIN_TOOL_CHARS);
    assert!(
        elide_text(
            &exact_tool,
            MIN_TOOL_CHARS,
            TOOL_HEAD_CHARS,
            TOOL_TAIL_CHARS,
            "earlier tool output"
        )
        .is_none()
    );

    // 1200 multi-byte emoji chars (4800 bytes, still <= 1200 chars): untouched!
    let exact_tool_emoji = "🦀".repeat(MIN_TOOL_CHARS);
    assert_eq!(exact_tool_emoji.len(), MIN_TOOL_CHARS * 4);
    assert!(
        elide_text(
            &exact_tool_emoji,
            MIN_TOOL_CHARS,
            TOOL_HEAD_CHARS,
            TOOL_TAIL_CHARS,
            "earlier tool output"
        )
        .is_none()
    );

    // 1201 mixed multi-byte UTF-8 chars straddling char boundaries 400 and len-400.
    let mut mixed_tool = String::new();
    let alphabet = ['a', 'é', '中', '🦀', '漢', '🚀', 'Ж', 'z'];
    for i in 0..(MIN_TOOL_CHARS + 350) {
        mixed_tool.push(alphabet[i % alphabet.len()]);
    }
    let (compacted, elided) = elide_text(
        &mixed_tool,
        MIN_TOOL_CHARS,
        TOOL_HEAD_CHARS,
        TOOL_TAIL_CHARS,
        "earlier tool output",
    )
    .expect("tool text > 1200 chars must elide");
    assert_eq!(
        elided,
        (MIN_TOOL_CHARS + 350) - TOOL_HEAD_CHARS - TOOL_TAIL_CHARS
    );
    let expected_marker =
        format!("\n\n[ferro-compact: elided {elided} chars from earlier tool output]\n\n");
    let (head, tail) = compacted
        .split_once(&expected_marker)
        .expect("exact tool elision marker");
    assert_eq!(head.chars().count(), TOOL_HEAD_CHARS);
    assert_eq!(tail.chars().count(), TOOL_TAIL_CHARS);
    assert_eq!(
        head,
        mixed_tool.chars().take(TOOL_HEAD_CHARS).collect::<String>()
    );
    assert_eq!(
        tail,
        mixed_tool
            .chars()
            .skip(MIN_TOOL_CHARS + 350 - TOOL_TAIL_CHARS)
            .collect::<String>()
    );

    // Priority 2 text threshold (2400 untouched, 2401+ compacted with 600+600 & CJK/emoji).
    let exact_text = "漢".repeat(MIN_TEXT_CHARS);
    assert!(
        elide_text(
            &exact_text,
            MIN_TEXT_CHARS,
            TEXT_HEAD_CHARS,
            TEXT_TAIL_CHARS,
            "earlier message"
        )
        .is_none()
    );

    let mut mixed_msg = String::new();
    for i in 0..(MIN_TEXT_CHARS + 500) {
        mixed_msg.push(alphabet[(i + 3) % alphabet.len()]);
    }
    let (compacted2, elided2) = elide_text(
        &mixed_msg,
        MIN_TEXT_CHARS,
        TEXT_HEAD_CHARS,
        TEXT_TAIL_CHARS,
        "earlier message",
    )
    .expect("message text > 2400 chars must elide");
    assert_eq!(
        elided2,
        (MIN_TEXT_CHARS + 500) - TEXT_HEAD_CHARS - TEXT_TAIL_CHARS
    );
    let expected_marker2 =
        format!("\n\n[ferro-compact: elided {elided2} chars from earlier message]\n\n");
    let (head2, tail2) = compacted2
        .split_once(&expected_marker2)
        .expect("exact message elision marker");
    assert_eq!(head2.chars().count(), TEXT_HEAD_CHARS);
    assert_eq!(tail2.chars().count(), TEXT_TAIL_CHARS);
}

#[cfg(feature = "script-engine")]
mod http_tests {
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::sync::Arc;

    use axum::Router;
    use axum::body::Body;
    use axum::http::{Request, Response, StatusCode};
    use chat::api::check_chat_for;
    use chat::family::Qwen4;
    use chat::family::qwen4::{
        BUILTIN_QWEN4_TEMPLATE, TOK_ENDOFTEXT, TOK_IM_END, TOK_IM_START, TOK_IMAGE_PAD,
        TOK_THINK_CLOSE, TOK_THINK_OPEN, TOK_TOOL_CALL_CLOSE, TOK_TOOL_CALL_OPEN,
        TOK_TOOL_RESP_CLOSE, TOK_TOOL_RESP_OPEN, TOK_VIDEO_PAD, TOK_VISION_END, TOK_VISION_START,
    };
    use http_body_util::BodyExt;
    use serde_json::{Value, json};
    use serve::cli::ApiKey;
    use serve::engine_thread::EngineHandle;
    use serve::http::compact::{
        HEADER_COMPACTED, KEEP_TAIL, prepare_prompt_with_compacted, target_tokens,
    };
    use serve::http::{AppState, PromptKit, Serving, router};
    use serve::metrics::Metrics;
    use serve::script_core::{ScriptCore, ScriptRule, ScriptSpec};
    use serve::tokenizer::stop_ids_from_dir;
    use tokenizers::Tokenizer;
    use tower::ServiceExt;

    const KEY: &str = "compact-test-key";
    const SERVED: &str = "inkling2-mini-hrnax";
    const TAIL_NEEDLE: &str = "TAIL_NEEDLE_98765_VERBATIM";
    const MIDDLE_SECRET: &str = "MIDDLE_ELIDED_SECRET_424242";

    /// Minimal valid 1x1 RGB PNG (`data:image/png;base64,...`) for image immutability checks.
    const PNG_1X1_DATA_URL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

    fn pack() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/packs/script")
    }

    struct App {
        router: Router,
        serving: Arc<Serving>,
        _engine: EngineHandle,
    }

    fn app_with(spec: ScriptSpec, ctx: u64, context_compact_cli: bool) -> App {
        let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();
        let stops = stop_ids_from_dir(&pack()).unwrap();
        let sched = spec.sched_config();
        let core = ScriptCore::from_spec(spec, tok, stops, ctx, 1);
        let metrics = Arc::new(Metrics::new(ctx, 1));
        let engine = EngineHandle::spawn_with_core(core, sched, Arc::clone(&metrics));
        let kit = PromptKit::from_pack_dir(&pack(), ctx, None)
            .unwrap()
            .with_context_compact(context_compact_cli);
        let state = Arc::new(AppState::new(
            SERVED.to_owned(),
            Some(ApiKey::new(KEY)),
            Arc::clone(&metrics),
        ));
        state.set_ready(kit.into_serving(engine.scheduler()));
        let serving = state.serving().unwrap();
        App {
            router: router(Arc::clone(&state)),
            serving,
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

    fn needle_spec() -> ScriptSpec {
        let mut spec: ScriptSpec =
            serde_json::from_str(&std::fs::read_to_string(pack().join("script.json")).unwrap())
                .unwrap();
        spec.default =
            "<|message_model|><|content_text|>MISSING_NEEDLE<|end_message|><|content_model_end_sampling|>"
                .into();
        spec.rules = vec![
            ScriptRule {
                when: MIDDLE_SECRET.into(),
                emit: Some(
                    "<|message_model|><|content_text|>BAD_NOT_COMPACTED<|end_message|><|content_model_end_sampling|>"
                        .into(),
                ),
                rows: None,
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            },
            ScriptRule {
                when: TAIL_NEEDLE.into(),
                emit: Some(
                    "<|message_model|><|content_text|>NEEDLE_PRESERVED_OK<|end_message|><|content_model_end_sampling|>"
                        .into(),
                ),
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

    fn sample_tools() -> Value {
        json!([{
            "type": "function",
            "function": {
                "name": "read_log",
                "description": "Read a slice of build output.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"}
                    },
                    "required": ["path"]
                }
            }
        }])
    }

    /// Build a realistic 30-message `~5,200`-token synthetic agent conversation (1-byte-per-token
    /// toy tokenizer):
    /// - `messages[0]`: system prompt (immutable)
    /// - `messages[1..22]`: 21 middle turns including:
    ///   - `messages[3]`: bulky string tool output (`2,200` chars containing `MIDDLE_SECRET` in middle)
    ///   - `messages[6]`: bulky multipart tool output (`2,050` chars in `{"type":"text","text":...}`)
    ///   - `messages[9]`: short tool output (`220` chars, `< 1200` -> must remain untouched!)
    /// - `messages[22..30]`: last 8 messages (immutable, with `TAIL_NEEDLE` inside `messages[26]`).
    fn build_30_msg_overflow_conversation() -> Value {
        let mut msgs: Vec<Value> = Vec::with_capacity(30);
        msgs.push(json!({
            "role": "system",
            "content": "SYSTEM_ANCHOR_001: You are a concise Rust build agent."
        }));

        // Construct bulky tool output #1 (`2,200` chars, `MIDDLE_SECRET` around char 1000).
        let mut tool1 = String::with_capacity(2250);
        tool1.push_str("HEAD1_START:");
        while tool1.len() < 950 {
            tool1.push_str("alpha_log_row_");
        }
        tool1.push_str(MIDDLE_SECRET);
        while tool1.len() < 2188 {
            tool1.push_str("beta_log_row__");
        }
        tool1.truncate(2188);
        tool1.push_str(":TAIL1_END!!");
        assert_eq!(tool1.chars().count(), 2200);

        // Construct bulky tool output #2 (`2,050` chars, multipart `[{"type":"text","text":...}]`).
        let mut tool2 = String::with_capacity(2100);
        tool2.push_str("HEAD2_START:");
        while tool2.len() < 2038 {
            tool2.push_str("gamma_row_01__");
        }
        tool2.truncate(2038);
        tool2.push_str(":TAIL2_END!!");
        assert_eq!(tool2.chars().count(), 2050);

        // Short tool output (< 1200 chars -> untouched).
        let short_tool = format!("SHORT_TOOL_OK: {}", "s".repeat(48));

        // 1..22 = 21 middle messages (7 cycles of user + assistant(tool_call) + tool).
        for cycle in 0..7usize {
            let cid = format!("c{cycle}");
            msgs.push(json!({"role": "user", "content": format!("S{cycle}?") }));
            msgs.push(json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": cid,
                    "type": "function",
                    "function": {
                        "name": "read_log",
                        "arguments": format!("{{\"path\":\"{cycle}.log\"}}")
                    }
                }]
            }));
            let tool_msg = match cycle {
                0 => json!({"role": "tool", "tool_call_id": cid, "content": tool1}),
                1 => json!({
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": [{"type": "text", "text": tool2}]
                }),
                2 => json!({"role": "tool", "tool_call_id": cid, "content": short_tool}),
                _ => json!({"role": "tool", "tool_call_id": cid, "content": format!("ok{cycle}")}),
            };
            msgs.push(tool_msg);
        }
        assert_eq!(msgs.len(), 22);

        // 22..30 = last 8 messages (KEEP_TAIL = 8), with TAIL_NEEDLE at index 26.
        msgs.push(json!({"role": "user", "content": "Tail A"}));
        msgs.push(json!({"role": "assistant", "content": "Ack A"}));
        msgs.push(json!({"role": "user", "content": "Tail B"}));
        msgs.push(json!({"role": "assistant", "content": "Ack B"}));
        msgs.push(json!({
            "role": "user",
            "content": format!("Keep {TAIL_NEEDLE}.")
        }));
        msgs.push(json!({"role": "assistant", "content": "OK."}));
        msgs.push(json!({"role": "user", "content": "Tail D"}));
        msgs.push(json!({"role": "assistant", "content": "Done."}));
        assert_eq!(msgs.len(), 30);

        json!({
            "messages": msgs,
            "tools": sample_tools(),
            "max_tokens": 64,
            "temperature": 0
        })
    }

    fn parse_compacted_header(val: &str) -> (usize, u64, u64) {
        // Expected: "<count> msgs (<before> -> <after> tok)"
        let (count_str, rest) = val
            .split_once(" msgs (")
            .unwrap_or_else(|| panic!("bad header format: {val:?}"));
        let (before_str, rest2) = rest
            .split_once(" -> ")
            .unwrap_or_else(|| panic!("bad header format: {val:?}"));
        let after_str = rest2
            .strip_suffix(" tok)")
            .unwrap_or_else(|| panic!("bad header format: {val:?}"));
        (
            count_str.parse().unwrap(),
            before_str.parse().unwrap(),
            after_str.parse().unwrap(),
        )
    }

    #[tokio::test]
    async fn http_hard_overflow_rescue_disabled_vs_enabled_and_streaming() {
        let ctx = 4096u64;
        let app = app_with(needle_spec(), ctx, false);
        let base_body = build_30_msg_overflow_conversation();

        // 1. Non-bool `context_compact` -> 400 invalid_value.
        for bad in [json!("true"), json!(1), json!({})] {
            let mut body = base_body.clone();
            body["context_compact"] = bad;
            let (st, _, raw) = send(&app, post("/v1/chat/completions", &body)).await;
            assert_eq!(st, StatusCode::BAD_REQUEST);
            let err: Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(err["error"]["code"], "invalid_value");
            assert_eq!(err["error"]["param"], "context_compact");
        }

        // 2. Disabled (CLI off, param omitted): returns 400 context_length_exceeded.
        let (st_off, hdr_off, raw_off) = send(&app, post("/v1/chat/completions", &base_body)).await;
        assert_eq!(st_off, StatusCode::BAD_REQUEST, "body: {raw_off}");
        assert!(hdr_off.get(HEADER_COMPACTED).is_none());
        let err_off: Value = serde_json::from_str(&raw_off).unwrap();
        assert_eq!(err_off["error"]["code"], "context_length_exceeded");

        // 3. Enabled via per-request `"context_compact": true`: rescued cleanly into 200 OK!
        let mut on_body = base_body.clone();
        on_body["context_compact"] = json!(true);
        let (st_on, hdr_on, raw_on) = send(&app, post("/v1/chat/completions", &on_body)).await;
        assert_eq!(st_on, StatusCode::OK, "body: {raw_on}");
        assert!(hdr_on.get("x-hivengine-ignored").is_none());
        let hdr_val = hdr_on
            .get(HEADER_COMPACTED)
            .and_then(|v| v.to_str().ok())
            .expect("x-hivengine-compacted header must be present");
        let (count, before, after) = parse_compacted_header(hdr_val);
        assert_eq!(count, 2, "both bulky tool outputs should be compacted");
        assert!(before > 4800 && before < 6000, "before={before}");
        assert!(
            after <= target_tokens(ctx),
            "after={after} must be <= target {}",
            target_tokens(ctx)
        );
        let body_on: Value = serde_json::from_str(&raw_on).unwrap();
        assert_eq!(body_on["usage"]["prompt_tokens"].as_u64(), Some(after));
        assert_eq!(
            body_on["choices"][0]["message"]["content"],
            "NEEDLE_PRESERVED_OK"
        );

        // 4. Streaming (`stream: true`) emits x-hivengine-compacted header + clean SSE tokens.
        let mut sse_body = on_body.clone();
        sse_body["stream"] = json!(true);
        let (st_sse, hdr_sse, raw_sse) = send(&app, post("/v1/chat/completions", &sse_body)).await;
        assert_eq!(st_sse, StatusCode::OK, "body: {raw_sse}");
        assert_eq!(
            hdr_sse.get(HEADER_COMPACTED).and_then(|v| v.to_str().ok()),
            Some(hdr_val)
        );
        let mut streamed_text = String::new();
        for line in raw_sse.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let chunk: Value = serde_json::from_str(data).unwrap();
            if let Some(t) = chunk["choices"][0]["delta"]["content"].as_str() {
                streamed_text.push_str(t);
            }
        }
        assert_eq!(streamed_text, "NEEDLE_PRESERVED_OK");
    }

    #[tokio::test]
    async fn strict_immutability_invariants_oldest_first_and_hysteresis_turn_t_plus_1() {
        let ctx = 4096u64;
        let app = app_with(needle_spec(), ctx, true);
        let body = build_30_msg_overflow_conversation();
        let req = check_chat_for(&body, &app.serving.limits, app.serving.family).unwrap();

        let (prepared, compacted_req) =
            prepare_prompt_with_compacted(&app.serving, &req).expect("compaction succeeds");
        let report = prepared.compaction.expect("compaction report present");
        let compacted_req = compacted_req.expect("compacted request returned");

        assert_eq!(report.compacted_messages, 2);
        assert!(
            report.before_tokens > 4800,
            "before={}",
            report.before_tokens
        );
        assert!(
            report.after_tokens <= target_tokens(ctx),
            "after={} must be <= 2867",
            report.after_tokens
        );
        assert_eq!(prepared.prompt.len() as u64, report.after_tokens);

        // Strict immutability checks:
        // 1. messages[0] byte-identical
        assert_eq!(compacted_req.messages[0], req.messages[0]);
        // 2. tools byte-identical
        assert_eq!(compacted_req.tools, req.tools);
        // 3. last KEEP_TAIL (8) messages 100% byte-identical (including TAIL_NEEDLE verbatim)
        let n = req.messages.len();
        assert_eq!(
            compacted_req.messages[n - KEEP_TAIL..],
            req.messages[n - KEEP_TAIL..]
        );
        assert!(
            compacted_req.messages[26]["content"]
                .as_str()
                .unwrap()
                .contains(TAIL_NEEDLE)
        );
        // 4. short tool output (< 1200 chars at idx 9) 100% untouched
        assert_eq!(compacted_req.messages[9], req.messages[9]);
        // 5. bulky string tool output at idx 3 has head + marker + tail and no MIDDLE_SECRET
        let c3 = compacted_req.messages[3]["content"].as_str().unwrap();
        assert!(c3.starts_with("HEAD1_START:"));
        assert!(c3.ends_with(":TAIL1_END!!"));
        assert!(c3.contains("[ferro-compact: elided 1400 chars from earlier tool output]"));
        assert!(!c3.contains(MIDDLE_SECRET));
        // 6. bulky multipart tool output at idx 6 kept its array structure & compacted text part
        let c6 = compacted_req.messages[6]["content"][0]["text"]
            .as_str()
            .unwrap();
        assert!(c6.starts_with("HEAD2_START:"));
        assert!(c6.ends_with(":TAIL2_END!!"));
        assert!(c6.contains("[ferro-compact: elided 1250 chars from earlier tool output]"));

        // Oldest-first early-stop check: add a 3rd bulky tool output at idx 12 with ctx=6000
        // (target = 4200, trigger > 5280). Total is ~6400; compacting ONLY the oldest 2 bulky
        // tool outputs drops ~2500 tokens (down to ~3900 <= 4200), so the 3rd (newer) bulky tool
        // output MUST remain untouched!
        let app6k = app_with(needle_spec(), 6000, true);
        let mut body3 = body.clone();
        let tool3_text = format!("NEWER_TOOL3_KEEP:{}", "q".repeat(1300));
        body3["messages"][12]["content"] = json!(tool3_text);
        let req3 = check_chat_for(&body3, &app6k.serving.limits, app6k.serving.family).unwrap();
        let (prep3, creq3) = prepare_prompt_with_compacted(&app6k.serving, &req3).unwrap();
        let rep3 = prep3.compaction.expect("compacted at ctx=6000");
        let creq3 = creq3.expect("compacted req");
        assert!(rep3.after_tokens <= target_tokens(6000));
        assert_eq!(
            rep3.compacted_messages, 2,
            "should stop after compacting oldest 2 tool outputs"
        );
        assert_eq!(
            creq3.messages[12], req3.messages[12],
            "newer eligible tool output must remain untouched once <= target"
        );

        // Hysteresis test (Turn t+1): append a small assistant + user + tool exchange onto the
        // compacted conversation and send over HTTP -> stays < 88% (3605) and MUST NOT re-trigger!
        let mut turn2_msgs = compacted_req.messages;
        turn2_msgs.push(json!({
            "role": "assistant",
            "content": "Checking status.",
            "tool_calls": [{
                "id": "call_t2",
                "type": "function",
                "function": {"name": "read_log", "arguments": "{\"path\":\"t2.txt\"}"}
            }]
        }));
        turn2_msgs.push(json!({
            "role": "tool",
            "tool_call_id": "call_t2",
            "content": "build passed in 1.2s"
        }));
        turn2_msgs.push(json!({
            "role": "user",
            "content": "Great, summarize the result."
        }));
        let turn2_body = json!({
            "messages": turn2_msgs,
            "tools": sample_tools(),
            "max_tokens": 64,
            "temperature": 0,
            "context_compact": true
        });
        let (st2, hdr2, raw2) = send(&app, post("/v1/chat/completions", &turn2_body)).await;
        assert_eq!(st2, StatusCode::OK, "turn t+1 body: {raw2}");
        assert!(
            hdr2.get(HEADER_COMPACTED).is_none(),
            "turn t+1 must stay below 88% trigger and NOT emit x-hivengine-compacted (got {:?})",
            hdr2.get(HEADER_COMPACTED)
        );
        let parsed2: Value = serde_json::from_str(&raw2).unwrap();
        let pt2 = parsed2["usage"]["prompt_tokens"].as_u64().unwrap();
        assert!(pt2 < 3605, "turn t+1 prompt_tokens={pt2} must be < 88%");
        assert_eq!(
            parsed2["choices"][0]["message"]["content"],
            "NEEDLE_PRESERVED_OK"
        );

        // Proactive hysteresis boundary:
        // - ~90% of ctx_size (3605..4096, below hard overflow) MUST trigger compaction to <= 70%.
        // - ~85% of ctx_size (<= 3604) MUST NOT trigger compaction.
        let mut p90_msgs = vec![json!({"role": "system", "content": "SYS90"})];
        p90_msgs.push(json!({"role": "tool", "content": format!("H90:{}", "p".repeat(3_650))}));
        for i in 0..8usize {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            p90_msgs.push(json!({"role": role, "content": format!("t{i}")}));
        }
        let p90_body = json!({"messages": p90_msgs, "max_tokens": 32, "context_compact": true});
        let p90_req = check_chat_for(&p90_body, &app.serving.limits, app.serving.family).unwrap();
        let (p90_prep, _) = prepare_prompt_with_compacted(&app.serving, &p90_req).unwrap();
        let p90_rep = p90_prep
            .compaction
            .expect("90% prompt (> 88%) must proactively trigger compaction");
        assert!(
            p90_rep.before_tokens > 3604 && p90_rep.before_tokens < ctx,
            "before={} should be in (88%, 100%)",
            p90_rep.before_tokens
        );
        assert!(p90_rep.after_tokens <= target_tokens(ctx));

        let mut p85_msgs = vec![json!({"role": "system", "content": "SYS85"})];
        p85_msgs.push(json!({"role": "tool", "content": format!("H85:{}", "p".repeat(3_200))}));
        for i in 0..8usize {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            p85_msgs.push(json!({"role": role, "content": format!("t{i}")}));
        }
        let p85_body = json!({"messages": p85_msgs, "max_tokens": 32, "context_compact": true});
        let p85_req = check_chat_for(&p85_body, &app.serving.limits, app.serving.family).unwrap();
        let (p85_prep, p85_creq) = prepare_prompt_with_compacted(&app.serving, &p85_req).unwrap();
        assert!(p85_prep.prompt.len() <= 3604);
        assert!(
            p85_prep.compaction.is_none() && p85_creq.is_none(),
            "prompt <= 88% must NOT trigger compaction"
        );
    }

    #[tokio::test]
    async fn cli_flag_default_on_per_request_false_override_and_responses_route() {
        let ctx = 4096u64;
        let app = app_with(needle_spec(), ctx, true);
        let body = build_30_msg_overflow_conversation();

        // 1. Omitted `context_compact` inherits CLI `--context-compact` ON -> 200 OK!
        let (st_on, hdr_on, raw_on) = send(&app, post("/v1/chat/completions", &body)).await;
        assert_eq!(st_on, StatusCode::OK, "body: {raw_on}");
        assert!(hdr_on.get(HEADER_COMPACTED).is_some());

        // 2. Explicit `"context_compact": false` overrides CLI `--context-compact` -> 400!
        let mut off_body = body.clone();
        off_body["context_compact"] = json!(false);
        let (st_off, hdr_off, raw_off) = send(&app, post("/v1/chat/completions", &off_body)).await;
        assert_eq!(st_off, StatusCode::BAD_REQUEST, "body: {raw_off}");
        assert!(hdr_off.get(HEADER_COMPACTED).is_none());
        let err_off: Value = serde_json::from_str(&raw_off).unwrap();
        assert_eq!(err_off["error"]["code"], "context_length_exceeded");

        // 3. `/v1/responses` route (plain & streaming) translates `context_compact` and rescues!
        let mut input_items: Vec<Value> = Vec::new();
        let mut bulky_a = format!("R_HEAD_A:{}", "a".repeat(950));
        bulky_a.push_str(MIDDLE_SECRET);
        bulky_a.push_str(&"b".repeat(1200));
        let bulky_b = format!("R_HEAD_B:{}", "c".repeat(2100));

        for cycle in 0..7usize {
            let cid = format!("rc_{cycle}");
            input_items.push(json!({
                "type": "message",
                "role": "user",
                "content": format!("Resp step {cycle}")
            }));
            input_items.push(json!({
                "type": "function_call",
                "call_id": cid,
                "name": "read_log",
                "arguments": format!("{{\"path\":\"r_{cycle}.log\"}}")
            }));
            let out_text = match cycle {
                0 => bulky_a.as_str(),
                1 => bulky_b.as_str(),
                _ => "ok",
            };
            input_items.push(json!({
                "type": "function_call_output",
                "call_id": cid,
                "output": out_text
            }));
        }
        // Last 8 messages in translated conversation.
        for i in 0..4usize {
            let txt = if i == 2 {
                format!("Keep {TAIL_NEEDLE} intact.")
            } else {
                format!("Recent user {i}")
            };
            input_items.push(json!({"type": "message", "role": "user", "content": txt}));
            input_items.push(json!({
                "type": "message",
                "role": "assistant",
                "content": format!("Recent reply {i}")
            }));
        }

        let resp_req = json!({
            "instructions": "SYSTEM_RESP_ANCHOR",
            "tools": [{
                "type": "function",
                "name": "read_log",
                "description": "Read log",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }],
            "input": input_items,
            "max_output_tokens": 64,
            "temperature": 0
        });

        // Explicit `context_compact: false` on `/v1/responses` -> 400 context_length_exceeded.
        let mut resp_off = resp_req.clone();
        resp_off["context_compact"] = json!(false);
        let (st_roff, hdr_roff, raw_roff) = send(&app, post("/v1/responses", &resp_off)).await;
        assert_eq!(st_roff, StatusCode::BAD_REQUEST, "body: {raw_roff}");
        assert!(hdr_roff.get(HEADER_COMPACTED).is_none());

        // Plain `/v1/responses` inheriting CLI ON -> 200 OK with x-hivengine-compacted.
        let (st_r, hdr_r, raw_r) = send(&app, post("/v1/responses", &resp_req)).await;
        assert_eq!(st_r, StatusCode::OK, "body: {raw_r}");
        assert!(hdr_r.get("x-hivengine-ignored").is_none());
        let rhdr = hdr_r
            .get(HEADER_COMPACTED)
            .and_then(|v| v.to_str().ok())
            .expect("x-hivengine-compacted on /v1/responses");
        let (rcnt, rbefore, rafter) = parse_compacted_header(rhdr);
        assert_eq!(rcnt, 2);
        assert!(rbefore >= ctx);
        assert!(rafter <= target_tokens(ctx));
        let rbody: Value = serde_json::from_str(&raw_r).unwrap();
        assert_eq!(rbody["status"], "completed");
        let msg_text = rbody["output"][0]["content"][0]["text"].as_str().unwrap();
        assert_eq!(msg_text, "NEEDLE_PRESERVED_OK");

        // Streaming `/v1/responses` with explicit `context_compact: true` also emits the header!
        let mut resp_sse = resp_req.clone();
        resp_sse["stream"] = json!(true);
        resp_sse["context_compact"] = json!(true);
        let (st_rsse, hdr_rsse, raw_rsse) = send(&app, post("/v1/responses", &resp_sse)).await;
        assert_eq!(st_rsse, StatusCode::OK, "body: {raw_rsse}");
        assert_eq!(
            hdr_rsse.get(HEADER_COMPACTED).and_then(|v| v.to_str().ok()),
            Some(rhdr)
        );
        assert!(raw_rsse.contains("NEEDLE_PRESERVED_OK"));
    }

    #[tokio::test]
    async fn priority_2_fallback_honest_400_utf8_and_image_immutability() {
        let ctx = 4096u64;
        let app = app_with(needle_spec(), ctx, false);

        // 1. Priority 2 fallback: NO bulky tool messages, only a bulky middle user message
        // (> 2,400 chars with CJK + emoji straddling char 600!) overflowing ctx = 4096.
        let mut p2_msgs = vec![json!({"role": "system", "content": "SYS_P2"})];
        let mut utf8_user = format!("{}{}{}", "u".repeat(598), "🦀中漢🚀", "m".repeat(3100));
        utf8_user.push_str(&format!("{}{}", "🚀漢中🦀", "v".repeat(598)));
        assert_eq!(utf8_user.chars().count(), 598 + 4 + 3100 + 4 + 598);

        p2_msgs.push(json!({"role": "user", "content": utf8_user}));
        p2_msgs.push(json!({"role": "assistant", "content": "ok"}));
        // Add 8 tail messages (immutable).
        for i in 0..4usize {
            let txt = if i == 1 {
                format!("Keep {TAIL_NEEDLE}")
            } else {
                format!("tail u {i}")
            };
            p2_msgs.push(json!({"role": "user", "content": txt}));
            p2_msgs.push(json!({"role": "assistant", "content": format!("tail a {i}")}));
        }
        let p2_body = json!({
            "messages": p2_msgs,
            "max_tokens": 64,
            "temperature": 0,
            "context_compact": true
        });
        let p2_req = check_chat_for(&p2_body, &app.serving.limits, app.serving.family).unwrap();
        let (p2_prep, p2_creq) =
            prepare_prompt_with_compacted(&app.serving, &p2_req).expect("P2 compacts");
        let p2_rep = p2_prep.compaction.expect("P2 compaction report");
        let p2_creq = p2_creq.expect("P2 compacted request");
        assert_eq!(p2_rep.compacted_messages, 1);
        assert!(
            p2_rep.before_tokens >= ctx,
            "before={}",
            p2_rep.before_tokens
        );
        assert!(p2_rep.after_tokens <= target_tokens(ctx));
        let u1 = p2_creq.messages[1]["content"].as_str().unwrap();
        assert!(u1.contains("[ferro-compact: elided 3104 chars from earlier message]"));
        assert_eq!(p2_creq.messages[0], p2_req.messages[0]);
        assert_eq!(
            p2_creq.messages[p2_creq.messages.len() - KEEP_TAIL..],
            p2_req.messages[p2_req.messages.len() - KEEP_TAIL..]
        );

        let (st_p2, hdr_p2, raw_p2) = send(&app, post("/v1/chat/completions", &p2_body)).await;
        assert_eq!(st_p2, StatusCode::OK, "p2 body: {raw_p2}");
        assert!(hdr_p2.get(HEADER_COMPACTED).is_some());
        let p2_json: Value = serde_json::from_str(&raw_p2).unwrap();
        assert_eq!(
            p2_json["choices"][0]["message"]["content"],
            "NEEDLE_PRESERVED_OK"
        );

        // 2. Honest 400 when even after compaction the prompt still >= ctx_size (e.g. bulky tail).
        let mut unfixable_msgs = vec![json!({"role": "system", "content": "SYS"})];
        unfixable_msgs.push(json!({"role": "user", "content": "short middle"}));
        for i in 0..8usize {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            unfixable_msgs.push(json!({"role": role, "content": "T".repeat(600)}));
        }
        let unfixable_body = json!({
            "messages": unfixable_msgs,
            "max_tokens": 64,
            "context_compact": true
        });
        let (st_400, hdr_400, raw_400) =
            send(&app, post("/v1/chat/completions", &unfixable_body)).await;
        assert_eq!(st_400, StatusCode::BAD_REQUEST, "body: {raw_400}");
        assert!(hdr_400.get(HEADER_COMPACTED).is_none());
        let err_400: Value = serde_json::from_str(&raw_400).unwrap();
        assert_eq!(err_400["error"]["code"], "context_length_exceeded");

        // 3. Image immutability: multipart middle tool message with image_url + bulky text keeps
        // image_url byte-identical and preserves decoded MediaItem while compacting the text part.
        let mut img_msgs = vec![json!({"role": "system", "content": "SYS_IMG"})];
        img_msgs.push(json!({"role": "user", "content": "inspect"}));
        img_msgs.push(json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "id": "call_img",
                "type": "function",
                "function": {"name": "read_log", "arguments": "{\"path\":\"img.png\"}"}
            }]
        }));
        let image_part = json!({
            "type": "image_url",
            "image_url": {"url": PNG_1X1_DATA_URL}
        });
        img_msgs.push(json!({
            "role": "tool",
            "tool_call_id": "call_img",
            "content": [
                image_part.clone(),
                {"type": "text", "text": format!("IMG_HEAD:{}", "z".repeat(3800))}
            ]
        }));
        for i in 0..4usize {
            img_msgs.push(json!({"role": "user", "content": format!("u{i}")}));
            img_msgs.push(json!({"role": "assistant", "content": format!("a{i}")}));
        }
        let img_body = json!({
            "messages": img_msgs,
            "tools": sample_tools(),
            "context_compact": true
        });
        let img_req = check_chat_for(&img_body, &app.serving.limits, app.serving.family).unwrap();
        let (img_prep, img_creq) =
            prepare_prompt_with_compacted(&app.serving, &img_req).expect("image compaction ok");
        let img_rep = img_prep.compaction.expect("image msg text compacted");
        let img_creq = img_creq.expect("compacted img req");
        assert_eq!(img_rep.compacted_messages, 1);
        assert!(img_rep.after_tokens <= target_tokens(ctx));
        assert_eq!(img_prep.media.len(), 1, "decoded MediaItem must be intact");
        assert_eq!(
            img_creq.messages[3]["content"][0], image_part,
            "image_url content part must be 100% byte-identical"
        );
        assert!(
            img_creq.messages[3]["content"][1]["text"]
                .as_str()
                .unwrap()
                .contains("[ferro-compact: elided ")
        );
    }

    fn byte_to_gpt2_char(b: u8) -> char {
        if (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174 {
            char::from(b)
        } else {
            let mut n = 0u32;
            for c in 0u8..b {
                if !((33..=126).contains(&c) || (161..=172).contains(&c) || c >= 174) {
                    n += 1;
                }
            }
            char::from_u32(256 + n).expect("valid unicode scalar")
        }
    }

    #[test]
    fn qwen4_family_compaction_preserves_invariants() {
        // Build a minimal temporary Qwen4 tokenizer-compat pack dir (pure CPU, no weights).
        let dir = tempfile::tempdir().unwrap();
        let compat = dir.path().join("tokenizer-compat");
        std::fs::create_dir_all(&compat).unwrap();

        let specials: [(&str, u32); 13] = [
            (TOK_ENDOFTEXT, 256),
            (TOK_IM_START, 257),
            (TOK_IM_END, 258),
            (TOK_THINK_OPEN, 259),
            (TOK_THINK_CLOSE, 260),
            (TOK_TOOL_CALL_OPEN, 261),
            (TOK_TOOL_CALL_CLOSE, 262),
            (TOK_TOOL_RESP_OPEN, 263),
            (TOK_TOOL_RESP_CLOSE, 264),
            (TOK_VISION_START, 265),
            (TOK_VISION_END, 266),
            (TOK_IMAGE_PAD, 267),
            (TOK_VIDEO_PAD, 268),
        ];
        let mut vocab: BTreeMap<String, u32> = BTreeMap::new();
        for b in 0u8..=255 {
            vocab.insert(byte_to_gpt2_char(b).to_string(), u32::from(b));
        }
        let added: Vec<Value> = specials
            .iter()
            .map(|&(spelling, id)| {
                json!({
                    "id": id,
                    "content": spelling,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true,
                })
            })
            .collect();
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": true
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": true,
                "trim_offsets": true,
                "use_regex": true
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": vocab,
                "merges": []
            }
        });
        std::fs::write(
            compat.join("tokenizer.json"),
            serde_json::to_string(&tok_json).unwrap(),
        )
        .unwrap();
        std::fs::write(compat.join("chat_template.jinja"), BUILTIN_QWEN4_TEMPLATE).unwrap();
        std::fs::write(
            dir.path().join("generation_config.json"),
            json!({"eos_token_id": [258, 256], "temperature": 0.0, "top_p": 1.0}).to_string(),
        )
        .unwrap();

        let ctx = 4096u64;
        let kit = PromptKit::from_pack_dir_for(dir.path(), ctx, None, &Qwen4)
            .unwrap()
            .with_context_compact(true);
        let tok = Tokenizer::from_file(compat.join("tokenizer.json")).unwrap();
        let core = ScriptCore::from_spec(ScriptSpec::default(), tok, vec![258, 256], ctx, 1);
        let metrics = Arc::new(Metrics::new(ctx, 1));
        let engine = EngineHandle::spawn_with_core(core, Default::default(), metrics);
        let serving = kit.into_serving(engine.scheduler());

        let mut body = build_30_msg_overflow_conversation();
        // Qwen4's XML `# Tools` prompt template adds ~400 bytes of framing on the 1-byte toy
        // tokenizer, so pack the overflow into one bulky 3,900-char tool output to keep the
        // compacted prompt cleanly below `target_tokens(4096) == 2867` while staying ~5,300 raw.
        body["messages"][3]["content"] = json!(format!("QWEN_HEAD:{}", "q".repeat(3900)));
        body["messages"][6]["content"] = json!("short_qwen_tool_2");
        let req = check_chat_for(&body, &serving.limits, serving.family).unwrap();
        let (prep, creq) = prepare_prompt_with_compacted(&serving, &req).expect("Qwen4 compacts");
        let rep = prep.compaction.expect("Qwen4 compaction report");
        let creq = creq.expect("Qwen4 compacted request");
        assert_eq!(rep.compacted_messages, 1);
        assert!(rep.before_tokens > 4800, "before={}", rep.before_tokens);
        assert!(
            rep.after_tokens <= target_tokens(ctx),
            "qwen4 after={} must be <= {}",
            rep.after_tokens,
            target_tokens(ctx)
        );
        assert_eq!(creq.messages[0], req.messages[0]);
        assert_eq!(creq.tools, req.tools);
        assert_eq!(
            creq.messages[creq.messages.len() - KEEP_TAIL..],
            req.messages[req.messages.len() - KEEP_TAIL..]
        );
    }
}
