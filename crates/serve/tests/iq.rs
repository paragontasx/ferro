//! CLI, routing, canonicalization, confidence weighting, Quorum-2 early cancellation,
//! non-tool consensus, and SSE streaming parity/cancel tests for adaptive IQ routing (`T5`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, Request, Response, StatusCode};
use chat::fold::{Folded, FoldedCall};
use chat::sampler::VocabTailStats;
use chat::types::{Finish, Params, ReasoningConfidence, ToolChoice};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use serve::cli::{
    ApiKey, CliError, DEFAULT_IQ_BETA, DEFAULT_IQ_CONF_MEAN, DEFAULT_IQ_CONF_TAIL,
    DEFAULT_IQ_MAX_LANES, DEFAULT_IQ_TOOL_RTOK, parse_serve_with_env,
};
use serve::engine_thread::EngineHandle;
use serve::http::iq::{
    HEADER_IQ, IqConfig, IqDecision, IqRoute, LaneResult, canonical_json, extract_answer_key,
    extract_last_boxed, extract_tool_action_key, is_clean_candidate, passes_n1_fast_gate,
    resolve_route, select_weighted_winner, should_bypass_deterministic,
};
use serve::http::{AppState, HttpConfig, PromptKit, RequestLog, router, stats::Recent};
use serve::metrics::Metrics;
use serve::sched::SchedConfig;
use serve::seam::{Core, CoreError, CoreInfo, Keep, Row, Run, Step};
use serve::tokenizer::stop_ids_from_dir;
use serve::turn::TurnTimings;
use tokenizers::Tokenizer;
use tower::ServiceExt;

const KEY: &str = "iq-test-key";
const SERVED: &str = "inkling2-mini-hrnax";

fn empty_env(_: &str) -> Option<String> {
    None
}

fn pack() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/packs/script")
}

// ============================================================================
// 1. CLI parsing, defaults, bounds, duplicate rejection & RequestLog
// ============================================================================

#[test]
fn cli_iq_flags_defaults_bounds_and_duplicate_rejection() {
    let base = ["--serve", "--model", "/tmp/m", "--port", "8080"];
    let parsed = parse_serve_with_env(&base, empty_env).expect("base args parse");
    assert!(!parsed.iq_default);
    assert_eq!(parsed.iq_max_lanes, DEFAULT_IQ_MAX_LANES);
    assert_eq!(parsed.iq_max_lanes, 4);
    assert_eq!(parsed.iq_tool_rtok, DEFAULT_IQ_TOOL_RTOK);
    assert_eq!(parsed.iq_tool_rtok, 6_000);
    assert_eq!(parsed.iq_conf_mean, DEFAULT_IQ_CONF_MEAN);
    assert!((parsed.iq_conf_mean - (-0.95)).abs() < 1e-6);
    assert_eq!(parsed.iq_conf_tail, DEFAULT_IQ_CONF_TAIL);
    assert!((parsed.iq_conf_tail - (-1.15)).abs() < 1e-6);
    assert_eq!(parsed.iq_beta, DEFAULT_IQ_BETA);
    assert!((parsed.iq_beta - 4.0).abs() < 1e-6);

    // Valid overrides including boundary values.
    let custom = [
        "--serve",
        "--model",
        "/tmp/m",
        "--port",
        "8080",
        "--iq-default",
        "--iq-max-lanes",
        "16",
        "--iq-tool-rtok",
        "1",
        "--iq-conf-mean",
        "0.0",
        "--iq-conf-tail",
        "-2.25",
        "--iq-beta",
        "0.5",
    ];
    let p2 = parse_serve_with_env(&custom, empty_env).expect("custom iq flags parse");
    assert!(p2.iq_default);
    assert_eq!(p2.iq_max_lanes, 16);
    assert_eq!(p2.iq_tool_rtok, 1);
    assert_eq!(p2.iq_conf_mean, 0.0);
    assert!((p2.iq_conf_tail - (-2.25)).abs() < 1e-6);
    assert!((p2.iq_beta - 0.5).abs() < 1e-6);

    // Lower boundary for --iq-max-lanes = 2 and --iq-conf-tail = 0.0.
    let lo = [
        "--serve",
        "--model",
        "/tmp/m",
        "--port",
        "8080",
        "--iq-max-lanes",
        "2",
        "--iq-conf-mean",
        "-0.0",
        "--iq-conf-tail",
        "0.0",
        "--iq-beta",
        "8.25",
    ];
    let p3 = parse_serve_with_env(&lo, empty_env).expect("lower bounds parse");
    assert_eq!(p3.iq_max_lanes, 2);
    assert_eq!(p3.iq_conf_mean, 0.0);
    assert_eq!(p3.iq_conf_tail, 0.0);
    assert!((p3.iq_beta - 8.25).abs() < 1e-6);

    // Invalid bounds, non-finite floats, missing values, and duplicates -> CliError::BadValue.
    let bad_cases: &[(&[&str], &str)] = &[
        (&["--iq-default", "--iq-default"], "--iq-default"),
        (&["--iq-max-lanes", "0"], "--iq-max-lanes"),
        (&["--iq-max-lanes", "1"], "--iq-max-lanes"),
        (&["--iq-max-lanes", "17"], "--iq-max-lanes"),
        (&["--iq-max-lanes", "abc"], "--iq-max-lanes"),
        (&["--iq-max-lanes"], "--iq-max-lanes"),
        (
            &["--iq-max-lanes", "2", "--iq-max-lanes", "4"],
            "--iq-max-lanes",
        ),
        (&["--iq-tool-rtok", "0"], "--iq-tool-rtok"),
        (&["--iq-tool-rtok", "-5"], "--iq-tool-rtok"),
        (&["--iq-tool-rtok", "xyz"], "--iq-tool-rtok"),
        (
            &["--iq-tool-rtok", "10", "--iq-tool-rtok", "20"],
            "--iq-tool-rtok",
        ),
        (&["--iq-conf-mean", "0.01"], "--iq-conf-mean"),
        (&["--iq-conf-mean", "NaN"], "--iq-conf-mean"),
        (&["--iq-conf-mean", "inf"], "--iq-conf-mean"),
        (&["--iq-conf-mean", "-inf"], "--iq-conf-mean"),
        (&["--iq-conf-mean", "bad"], "--iq-conf-mean"),
        (
            &["--iq-conf-mean", "-0.5", "--iq-conf-mean", "-0.8"],
            "--iq-conf-mean",
        ),
        (&["--iq-conf-tail", "0.1"], "--iq-conf-tail"),
        (&["--iq-conf-tail", "NaN"], "--iq-conf-tail"),
        (&["--iq-conf-tail", "-inf"], "--iq-conf-tail"),
        (
            &["--iq-conf-tail", "-1.0", "--iq-conf-tail", "-1.2"],
            "--iq-conf-tail",
        ),
        (&["--iq-beta", "0.0"], "--iq-beta"),
        (&["--iq-beta", "-1.0"], "--iq-beta"),
        (&["--iq-beta", "NaN"], "--iq-beta"),
        (&["--iq-beta", "inf"], "--iq-beta"),
        (&["--iq-beta", "2.0", "--iq-beta", "3.0"], "--iq-beta"),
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

    // RequestLog formatting includes `iq=...` only when present.
    let mut log = RequestLog {
        id: "chatcmpl-iq1".into(),
        route: "chat",
        stream: false,
        effort: Some("high".into()),
        compacted: None,
        iq: None,
        recent: Arc::new(Recent::default()),
    };
    let timings = sample_timings(None, 0, None, false);
    assert!(!log.format_done(Finish::Stop, &timings).contains("iq="));
    log.iq = Some(
        IqDecision::Quorum2Hit {
            completed: 2,
            launched: 4,
        }
        .header_value(),
    );
    let line = log.format_done(Finish::ToolCalls, &timings);
    assert!(line.ends_with(" iq=quorum2_hit(2/4)"), "got: {line}");
}

// ============================================================================
// 2. Model suffix routing, canonical JSON, boxed extraction & scoring unit tests
// ============================================================================

#[test]
fn route_resolution_and_deterministic_bypass_truth_table() {
    // iq_default = false
    assert_eq!(resolve_route(SERVED, None, false), Ok(IqRoute::Direct));
    assert_eq!(
        resolve_route(SERVED, Some(SERVED), false),
        Ok(IqRoute::Direct)
    );
    assert_eq!(
        resolve_route(SERVED, Some(&format!("{SERVED}:quorum")), false),
        Ok(IqRoute::Quorum)
    );
    assert_eq!(
        resolve_route(SERVED, Some(&format!("{SERVED}:direct")), false),
        Ok(IqRoute::Direct)
    );

    // iq_default = true
    assert_eq!(resolve_route(SERVED, None, true), Ok(IqRoute::Quorum));
    assert_eq!(
        resolve_route(SERVED, Some(SERVED), true),
        Ok(IqRoute::Quorum)
    );
    assert_eq!(
        resolve_route(SERVED, Some(&format!("{SERVED}:quorum")), true),
        Ok(IqRoute::Quorum)
    );
    assert_eq!(
        resolve_route(SERVED, Some(&format!("{SERVED}:direct")), true),
        Ok(IqRoute::Direct)
    );

    // Unknown base models and unknown suffixes -> 404 model_not_found.
    for bad in [
        "other",
        "other:quorum",
        "other:direct",
        "inkling2-mini-hrnax:unknown",
        ":quorum",
        "",
    ] {
        let err = resolve_route(SERVED, Some(bad), false).unwrap_err();
        assert_eq!(err.status, 404, "bad={bad}");
        assert_eq!(err.code, "model_not_found", "bad={bad}");
    }

    // Deterministic bypass checks.
    let stoch = Params {
        temperature: 0.7,
        top_p: 0.95,
        ..Params::default()
    };
    assert!(!should_bypass_deterministic(&stoch, 4));
    assert!(!should_bypass_deterministic(&stoch, 2));
    assert!(should_bypass_deterministic(&stoch, 1));
    assert!(should_bypass_deterministic(&stoch, 0));

    let seeded = Params {
        seed: Some(123),
        ..stoch.clone()
    };
    assert!(should_bypass_deterministic(&seeded, 4));

    let greedy = Params {
        temperature: 0.0,
        ..stoch.clone()
    };
    assert!(should_bypass_deterministic(&greedy, 4));
}

#[test]
fn canonical_json_and_boxed_answer_extraction() {
    // Key sorting + nested objects + whitespace invariance.
    let a: Value = serde_json::from_str(
        r#"{ "b": 2, "a": 1, "nested": { "z": [1, {"y": true, "x": null}], "k": "v" } }"#,
    )
    .unwrap();
    let b: Value =
        serde_json::from_str(r#"{"nested":{"k":"v","z":[1,{"x":null,"y":true}]},"a":1,"b":2}"#)
            .unwrap();
    assert_eq!(canonical_json(&a), canonical_json(&b));
    assert_eq!(
        canonical_json(&a),
        r#"{"a":1,"b":2,"nested":{"k":"v","z":[1,{"x":null,"y":true}]}}"#
    );

    // Nested braces & final boxed extraction.
    assert_eq!(extract_last_boxed(r"Thus \boxed{42}."), Some("42".into()));
    assert_eq!(
        extract_last_boxed(r"Draft \boxed{12}, corrected \boxed{\frac{a + {b + c}}{d^{2}}}."),
        Some(r"\frac{a + {b + c}}{d^{2}}".into())
    );
    // Escaped braces inside \boxed and trailing double backslash before closing brace.
    assert_eq!(
        extract_last_boxed(r"Set is \boxed{\{1, 2\}} and path \boxed{x\\}."),
        Some(r"x\\".into())
    );
    assert_eq!(
        extract_last_boxed(r"Set is \boxed{\{1, 2\}}."),
        Some(r"\{1, 2\}".into())
    );
    // Unclosed second \boxed falls back to the earlier balanced \boxed.
    assert_eq!(
        extract_last_boxed(r"First \boxed{7}, broken \boxed{8 + {9"),
        Some("7".into())
    );

    // Full extract_answer_key priority chain: \boxed -> Final Answer / Answer -> last line.
    assert_eq!(
        extract_answer_key("Work...\nFinal Answer: 10\nActually \\boxed{  \\frac{1}{2}  }"),
        r"\frac{1}{2}"
    );
    assert_eq!(extract_answer_key("Step 1\n**Final Answer:**   C  \n"), "C");
    assert_eq!(extract_answer_key("Reasoning\nAnswer: `3.14`\n"), "3.14");
    assert_eq!(
        extract_answer_key("Reasoning\nFinal Answer:\n  42  \n"),
        "42"
    );
    assert_eq!(
        extract_answer_key("Line 1\n  Last   non-empty\tline  \n\n   "),
        "Last non-empty line"
    );
}

fn sample_timings(
    conf: Option<ReasoningConfidence>,
    rtok: u64,
    think_stage: Option<&'static str>,
    loop_tripped: bool,
) -> TurnTimings {
    TurnTimings {
        wait_ms: 0.0,
        prompt_n: 16,
        cached_n: 0,
        prompt_ms: 1.0,
        predicted_n: rtok + 8,
        predicted_ms: 10.0,
        reasoning_tokens: rtok,
        forced_tokens: 0,
        draft_n: 0,
        draft_accepted_n: 0,
        slot_id: 0,
        think_landing_stage: think_stage,
        loop_guard_tripped: loop_tripped,
        reasoning_conf: conf,
    }
}

fn make_text_lane(
    lane_idx: usize,
    content: &str,
    finish: Finish,
    lp: f32,
    think_stage: Option<&'static str>,
    loop_tripped: bool,
) -> LaneResult {
    let conf = Some(ReasoningConfidence {
        count: 10,
        mean_logprob: lp,
        tail512_mean_logprob: lp,
        min_window64_logprob: lp,
    });
    LaneResult {
        lane_idx,
        events: Vec::new(),
        folded: Folded {
            content: content.to_owned(),
            ..Folded::default()
        },
        finish,
        timings: sample_timings(conf, 10, think_stage, loop_tripped),
    }
}

fn make_tool_lane(
    lane_idx: usize,
    name: &str,
    args: &str,
    finish: Finish,
    lp: f32,
    think_stage: Option<&'static str>,
    loop_tripped: bool,
) -> LaneResult {
    let conf = Some(ReasoningConfidence {
        count: 10,
        mean_logprob: lp,
        tail512_mean_logprob: lp,
        min_window64_logprob: lp,
    });
    LaneResult {
        lane_idx,
        events: Vec::new(),
        folded: Folded {
            tool_calls: vec![FoldedCall {
                index: 0,
                id: format!("call_{lane_idx}"),
                name: name.to_owned(),
                arguments: args.to_owned(),
            }],
            ..Folded::default()
        },
        finish,
        timings: sample_timings(conf, 10, think_stage, loop_tripped),
    }
}

#[test]
fn confidence_weighting_and_unclean_downweighting_math() {
    // 1. Loop-tripped candidate with higher raw logprob (-0.10, w=0.25 -> 0.25)
    //    CANNOT beat 2 clean confident candidates (-0.35, w=1.0 -> 2 * exp(-1.0) ≈ 0.7358).
    let candidates = vec![
        make_text_lane(0, r"\boxed{WRONG}", Finish::Stop, -0.10, None, true),
        make_text_lane(1, r"\boxed{RIGHT}", Finish::Stop, -0.35, None, false),
        make_text_lane(2, r"\boxed{RIGHT}", Finish::Stop, -0.35, None, false),
    ];
    let winner = select_weighted_winner(
        &candidates,
        |c| extract_answer_key(&c.folded.content),
        false,
        &ToolChoice::Auto,
        4.0,
    );
    assert_eq!(candidates[winner].folded.content, r"\boxed{RIGHT}");

    // 2. Stage-3 forced-close candidate with higher raw logprob (-0.10 -> 0.25)
    //    CANNOT beat even a single clean candidate (-0.30 -> exp(-0.8) ≈ 0.4493 > 0.25).
    let single_pair = vec![
        make_text_lane(
            0,
            r"\boxed{FORCED_BAD}",
            Finish::Stop,
            -0.10,
            Some("closed"),
            false,
        ),
        make_text_lane(1, r"\boxed{CLEAN_OK}", Finish::Stop, -0.30, None, false),
    ];
    let winner2 = select_weighted_winner(
        &single_pair,
        |c| extract_answer_key(&c.folded.content),
        false,
        &ToolChoice::Auto,
        4.0,
    );
    assert_eq!(winner2, 1);

    // 3. Invalid tool JSON is marked unclean & isolated per lane so broken calls never group.
    let bad_tool_a = make_tool_lane(0, "run", "{broken", Finish::ToolCalls, -0.05, None, false);
    let bad_tool_b = make_tool_lane(1, "run", "{broken", Finish::ToolCalls, -0.05, None, false);
    let good_tool = make_tool_lane(
        2,
        "run",
        r#"{"cmd":"ls"}"#,
        Finish::ToolCalls,
        -0.30,
        None,
        false,
    );
    assert!(!is_clean_candidate(&bad_tool_a, true, &ToolChoice::Auto));
    assert!(is_clean_candidate(&good_tool, true, &ToolChoice::Auto));
    assert_ne!(
        extract_tool_action_key(&bad_tool_a.folded, 0),
        extract_tool_action_key(&bad_tool_b.folded, 1)
    );
    let tool_cands = vec![bad_tool_a, bad_tool_b, good_tool];
    let w3 = select_weighted_winner(
        &tool_cands,
        |c| extract_tool_action_key(&c.folded, c.lane_idx),
        true,
        &ToolChoice::Auto,
        4.0,
    );
    assert_eq!(w3, 2);

    // 4. Fast N=1 gate checks required tool calls, rtok, and confidence bounds.
    let cfg = IqConfig::default();
    let missing_req = make_text_lane(0, "no tool", Finish::Stop, -0.10, None, false);
    assert!(!passes_n1_fast_gate(
        &missing_req,
        true,
        &ToolChoice::Required,
        &cfg
    ));
    let mut deep_rtok = make_tool_lane(0, "run", "{}", Finish::ToolCalls, -0.10, None, false);
    deep_rtok.timings.reasoning_tokens = cfg.tool_rtok;
    assert!(!passes_n1_fast_gate(
        &deep_rtok,
        true,
        &ToolChoice::Required,
        &cfg
    ));
    let low_conf = make_tool_lane(0, "run", "{}", Finish::ToolCalls, -1.20, None, false);
    assert!(!passes_n1_fast_gate(
        &low_conf,
        true,
        &ToolChoice::Required,
        &cfg
    ));
    let ok_fast = make_tool_lane(0, "run", "{}", Finish::ToolCalls, -0.20, None, false);
    assert!(passes_n1_fast_gate(
        &ok_fast,
        true,
        &ToolChoice::Required,
        &cfg
    ));
}

// ============================================================================
// Concurrent mock Core for end-to-end HTTP IQ tests (runs without script-engine)
// ============================================================================

/// Script for one individual lane launch (`Core::begin` call `0, 1, 2, ...`).
#[derive(Clone, Debug)]
struct LaneScript {
    /// Sequence of `(token_id, target_raw_t1_logprob)` to emit on `Step::Choose`.
    /// Every token has `target_id` as the strict top logit with exact raw `T=1.0` logprob `lp`,
    /// so under `temperature=1.0, top_p=0.05` (stochastic, non-greedy!) the sampler picks
    /// `token_id` 100% deterministically while `Turn` records the exact `lp` in `ReasoningConfidence`.
    tokens: Vec<(u32, f32)>,
    /// Optional per-token decode delay (for testing concurrent cancellation & SSE keepalive).
    delay_per_token: Duration,
    /// Optional 0-based decode step at which `Core::decode` returns `CoreError::ScriptedFailure`.
    fail_at: Option<usize>,
}

impl LaneScript {
    fn from_text(tok: &Tokenizer, text: &str, reasoning_lp: f32) -> Self {
        let enc = tok.encode(text, false).expect("encode lane script");
        let ids: Vec<u32> = enc.get_ids().to_vec();
        Self {
            tokens: ids.into_iter().map(|id| (id, reasoning_lp)).collect(),
            delay_per_token: Duration::ZERO,
            fail_at: None,
        }
    }

    fn with_delay(mut self, delay: Duration) -> Self {
        self.delay_per_token = delay;
        self
    }

    fn with_fail_at(mut self, step: usize) -> Self {
        self.fail_at = Some(step);
        self
    }
}

struct MockRow {
    vocab: usize,
    topk: Vec<(u32, f32)>,
    stats: VocabTailStats,
    logits: OnceLock<Vec<f32>>,
}

impl MockRow {
    /// Construct a sparse logits row over `vocab` where `target` is the strict maximum logit
    /// (`10.0`) and its exact raw `T=1.0` `log_softmax` equals `target_lp` (`< 0.0`).
    ///
    /// Supplies GPU-style `(topk, VocabTailStats)` so `SamplerChooser` runs its O(1) zero-readback
    /// fast path with exact `T=1.0` logprobs.
    fn exact_logprob(vocab: usize, target: u32, target_lp: f32) -> Self {
        let l_target = 10.0_f64;
        let lp = f64::from(target_lp.min(-1e-4));
        let mass_other = (-lp).exp() - 1.0;

        let mut topk = Vec::with_capacity(32);
        topk.push((target, l_target as f32));

        let mut sum_t1 = 1.0_f64;
        let mut sum_t2 = 1.0_f64;
        if mass_other > 1e-12 {
            let k = (mass_other.ceil() as usize + 1).clamp(1, 31);
            let l_rival = (l_target + (mass_other / k as f64).ln()) as f32;
            let delta = f64::from(l_rival) - l_target;
            let mut placed = 0usize;
            for id in 0..vocab {
                if id as u32 == target {
                    continue;
                }
                topk.push((id as u32, l_rival));
                sum_t1 += delta.exp();
                sum_t2 += (delta * 0.5).exp();
                placed += 1;
                if placed == k {
                    break;
                }
            }
        }
        Self {
            vocab,
            topk,
            stats: VocabTailStats {
                max_logit: l_target as f32,
                sum_exp_t1: sum_t1 as f32,
                sum_exp_t2: sum_t2 as f32,
            },
            logits: OnceLock::new(),
        }
    }
}

impl Row for MockRow {
    fn argmax(&self) -> Result<u32, CoreError> {
        Ok(self.topk[0].0)
    }

    fn topk(&self) -> Option<&[(u32, f32)]> {
        Some(&self.topk)
    }

    fn topk_stats(&self) -> Option<VocabTailStats> {
        Some(self.stats)
    }

    fn logits(&self) -> Result<&[f32], CoreError> {
        let v = self.logits.get_or_init(|| {
            let mut full = vec![f32::NEG_INFINITY; self.vocab];
            for &(id, val) in &self.topk {
                if let Some(slot) = full.get_mut(id as usize) {
                    *slot = val;
                }
            }
            full
        });
        Ok(v)
    }
}

#[derive(Default)]
struct LaneTelemetry {
    /// Total `Core::begin` launches across the server lifetime.
    launches: AtomicUsize,
    /// Per-launch decode step counts (indexed by launch_idx).
    decode_steps: Mutex<Vec<usize>>,
    /// Per-launch flag: true if `Core::end` was called after reaching the end of its token script
    /// (vs cancelled/cut early).
    reached_end: Mutex<Vec<bool>>,
}

impl LaneTelemetry {
    fn launches(&self) -> usize {
        self.launches.load(Ordering::SeqCst)
    }

    fn steps_for(&self, launch_idx: usize) -> usize {
        self.decode_steps
            .lock()
            .unwrap()
            .get(launch_idx)
            .copied()
            .unwrap_or(0)
    }

    fn reached_end_for(&self, launch_idx: usize) -> bool {
        self.reached_end
            .lock()
            .unwrap()
            .get(launch_idx)
            .copied()
            .unwrap_or(false)
    }
}

#[derive(Default)]
struct MockSlot {
    held: u64,
    launch_idx: usize,
    script: Option<LaneScript>,
    cursor: usize,
    steps: usize,
}

struct MultiLaneMockCore {
    info: CoreInfo,
    scripts: Vec<LaneScript>,
    slots: Vec<MockSlot>,
    telemetry: Arc<LaneTelemetry>,
}

impl MultiLaneMockCore {
    fn new(
        vocab: u32,
        stop_ids: Vec<u32>,
        ctx_size: u64,
        num_slots: usize,
        scripts: Vec<LaneScript>,
    ) -> (Self, Arc<LaneTelemetry>) {
        let telemetry = Arc::new(LaneTelemetry::default());
        let core = Self {
            info: CoreInfo {
                vocab_rows: vocab,
                defined_vocab: vocab,
                ctx_size,
                slots: num_slots,
                chunk: 2048,
                stop_ids,
            },
            scripts,
            slots: (0..num_slots).map(|_| MockSlot::default()).collect(),
            telemetry: Arc::clone(&telemetry),
        };
        (core, telemetry)
    }
}

impl Core for MultiLaneMockCore {
    fn info(&self) -> CoreInfo {
        self.info.clone()
    }

    fn begin(&mut self, slot: usize, _prompt: &[u32]) -> Result<usize, CoreError> {
        let launch_idx = self.telemetry.launches.fetch_add(1, Ordering::SeqCst);
        {
            let mut steps = self.telemetry.decode_steps.lock().unwrap();
            if steps.len() <= launch_idx {
                steps.resize(launch_idx + 1, 0);
            }
            let mut ended = self.telemetry.reached_end.lock().unwrap();
            if ended.len() <= launch_idx {
                ended.resize(launch_idx + 1, false);
            }
        }
        let script = self
            .scripts
            .get(launch_idx)
            .or_else(|| self.scripts.last())
            .cloned()
            .expect("at least one lane script");
        let s = &mut self.slots[slot];
        s.held = 0;
        s.launch_idx = launch_idx;
        s.script = Some(script);
        s.cursor = 0;
        s.steps = 0;
        Ok(0)
    }

    fn prefill(&mut self, slot: usize, ids: &[u32], _last: bool) -> Result<(), CoreError> {
        self.slots[slot].held += ids.len() as u64;
        Ok(())
    }

    fn decode(&mut self, slot: usize, step: Step<'_>) -> Result<Run, CoreError> {
        let s = &mut self.slots[slot];
        let script = s.script.as_ref().expect("slot active");
        if !script.delay_per_token.is_zero() {
            std::thread::sleep(script.delay_per_token);
        }
        if script.fail_at == Some(s.steps) {
            return Err(CoreError::ScriptedFailure(format!(
                "lane {} scripted failure at step {}",
                s.launch_idx, s.steps
            )));
        }
        match step {
            Step::Force(ids) => {
                // Mirror ScriptCore: advance cursor if the forced token matches the next scripted
                // token, otherwise stay parked so post-close tokens still emit cleanly.
                for &id in ids {
                    if script.tokens.get(s.cursor).map(|&(t, _)| t) == Some(id) {
                        s.cursor += 1;
                    }
                }
                s.held += ids.len() as u64;
                s.steps += ids.len();
                self.telemetry.decode_steps.lock().unwrap()[s.launch_idx] = s.steps;
                Ok(ids.to_vec())
            }
            Step::Choose {
                chooser,
                prior,
                pos,
            } => {
                let (tok, lp) = script
                    .tokens
                    .get(s.cursor)
                    .copied()
                    .unwrap_or_else(|| (self.info.stop_ids[0], -0.05));
                let row = MockRow::exact_logprob(self.info.defined_vocab as usize, tok, lp);
                let chosen = chooser.choose(pos, prior, &row)?;
                s.cursor = (s.cursor + 1).min(script.tokens.len());
                s.held += 1;
                s.steps += 1;
                self.telemetry.decode_steps.lock().unwrap()[s.launch_idx] = s.steps;
                Ok(vec![chosen])
            }
        }
    }

    fn end(&mut self, slot: usize, _keep: Keep) -> Result<(), CoreError> {
        let s = &mut self.slots[slot];
        if let Some(script) = s.script.take() {
            let done_all = s.cursor >= script.tokens.len();
            self.telemetry.reached_end.lock().unwrap()[s.launch_idx] = done_all;
        }
        s.held = 0;
        Ok(())
    }

    fn held(&self, slot: usize) -> u64 {
        self.slots[slot].held
    }
}

struct TestApp {
    router: Router,
    telemetry: Arc<LaneTelemetry>,
    metrics: Arc<Metrics>,
    _engine: EngineHandle,
}

fn build_app(
    slots: usize,
    scripts: Vec<LaneScript>,
    iq: IqConfig,
    keepalive: Duration,
    loop_guard: bool,
) -> TestApp {
    let stops = stop_ids_from_dir(&pack()).unwrap();
    let ctx = 4096u64;
    let kit = PromptKit::from_pack_dir(&pack(), ctx, None)
        .unwrap()
        .with_iq(iq)
        .with_loop_guard(loop_guard);
    let vocab = kit.specials.defined_vocab;
    let (core, telemetry) = MultiLaneMockCore::new(vocab, stops, ctx, slots, scripts);
    let metrics = Arc::new(Metrics::new(ctx, slots));
    let engine = EngineHandle::spawn_with_core(core, SchedConfig::default(), Arc::clone(&metrics));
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
    TestApp {
        router: router(state),
        telemetry,
        metrics,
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

fn get(path: &str) -> Request<Body> {
    Request::get(path)
        .header("authorization", format!("Bearer {KEY}"))
        .body(Body::empty())
        .unwrap()
}

async fn send(app: &TestApp, req: Request<Body>) -> (StatusCode, HeaderMap, String) {
    let resp: Response<Body> = app.router.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, headers, String::from_utf8(bytes.to_vec()).unwrap())
}

fn weather_tool() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Lookup weather",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"}
                }
            }
        }
    }])
}

fn inkling_tool_emit(think: &str, tool_name: &str, args_json: &str) -> String {
    format!(
        "<|message_model|><|content_thinking|>{think}<|end_message|><|message_model|><|content_invoke_tool_json|>{{\"name\":\"{tool_name}\",\"args\":{args_json}}}<|end_message|><|content_model_end_sampling|>"
    )
}

fn inkling_text_emit(think: &str, text: &str) -> String {
    format!(
        "<|message_model|><|content_thinking|>{think}<|end_message|><|message_model|><|content_text|>{text}<|end_message|><|content_model_end_sampling|>"
    )
}

// ============================================================================
// 3. Model suffix routing HTTP end-to-end + /v1/models intact
// ============================================================================

#[tokio::test]
async fn http_model_suffix_routing_and_default_flag() {
    let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();
    let confident = LaneScript::from_text(&tok, &inkling_text_emit("quick", "Hello!"), -0.15);

    // A) --iq-default OFF: bare model & omitted model run direct (no x-hivengine-iq header);
    //    :quorum activates IQ; other:quorum -> 404; /v1/models untouched.
    let app = build_app(
        4,
        vec![confident.clone()],
        IqConfig::default(),
        Duration::from_secs(5),
        false,
    );

    let (st, hdrs, _) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "model": SERVED,
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 1.0,
                "top_p": 0.05
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(
        hdrs.get(HEADER_IQ).is_none(),
        "bare model with --iq-default off must not emit x-hivengine-iq"
    );
    assert_eq!(app.telemetry.launches(), 1);

    let (st, hdrs, _) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 1.0,
                "top_p": 0.05
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(hdrs.get(HEADER_IQ).is_none());

    let (st, hdrs, _) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 1.0,
                "top_p": 0.05
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        hdrs.get(HEADER_IQ).and_then(|v| v.to_str().ok()),
        Some("n1_fast")
    );

    let (st, _, body) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "model": "other:quorum",
                "messages": [{"role": "user", "content": "hi"}]
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);
    let err: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(err["error"]["code"], "model_not_found");

    let (st, _, models_body) = send(&app, get("/v1/models")).await;
    assert_eq!(st, StatusCode::OK);
    let models_json: Value = serde_json::from_str(&models_body).unwrap();
    assert_eq!(models_json["data"][0]["id"], SERVED);

    // B) --iq-default ON: bare model uses IQ; :direct bypasses IQ completely.
    let app_default = build_app(
        4,
        vec![confident],
        IqConfig {
            default_enabled: true,
            ..IqConfig::default()
        },
        Duration::from_secs(5),
        false,
    );
    let (st, hdrs, _) = send(
        &app_default,
        post(
            "/v1/chat/completions",
            &json!({
                "model": SERVED,
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 1.0,
                "top_p": 0.05
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        hdrs.get(HEADER_IQ).and_then(|v| v.to_str().ok()),
        Some("n1_fast")
    );

    let (st, hdrs, _) = send(
        &app_default,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:direct"),
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 1.0,
                "top_p": 0.05
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(
        hdrs.get(HEADER_IQ).is_none(),
        ":direct must bypass IQ completely even when --iq-default is true"
    );
}

// ============================================================================
// 4. Fast N=1 gate & deterministic bypass (zero wasted lanes)
// ============================================================================

#[tokio::test]
async fn http_fast_n1_gate_and_deterministic_bypass() {
    let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();

    // Confident clean tool turn -> launches EXACTLY 1 job (n1_fast).
    let confident_tool = LaneScript::from_text(
        &tok,
        &inkling_tool_emit("confident", "get_weather", r#"{"a":1,"b":2}"#),
        -0.20,
    );
    let app = build_app(
        4,
        vec![confident_tool],
        IqConfig::default(),
        Duration::from_secs(5),
        false,
    );
    let (st, hdrs, body) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "check"}],
                "tools": weather_tool(),
                "temperature": 1.0,
                "top_p": 0.05
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        hdrs.get(HEADER_IQ).and_then(|v| v.to_str().ok()),
        Some("n1_fast")
    );
    assert_eq!(
        app.telemetry.launches(),
        1,
        "confident N=1 turn must launch exactly 1 job"
    );
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");

    // Uncertain lane (low logprob = -2.0) STILL bypasses escalation on T=0, explicit seed, or slots=1.
    let uncertain = LaneScript::from_text(
        &tok,
        &inkling_text_emit("unsure thoughts", "Answer: 42"),
        -2.0,
    );
    let app_det = build_app(
        4,
        vec![uncertain.clone()],
        IqConfig::default(),
        Duration::from_secs(5),
        false,
    );

    // T = 0 (plain greedy) -> n1_deterministic, 1 launch.
    let (st, hdrs, _) = send(
        &app_det,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "greedy"}],
                "temperature": 0.0
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        hdrs.get(HEADER_IQ).and_then(|v| v.to_str().ok()),
        Some("n1_deterministic")
    );
    assert_eq!(app_det.telemetry.launches(), 1);

    // Explicit seed -> n1_deterministic, 1 additional launch.
    let (st, hdrs, _) = send(
        &app_det,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "seeded"}],
                "temperature": 1.0,
                "top_p": 0.05,
                "seed": 99
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        hdrs.get(HEADER_IQ).and_then(|v| v.to_str().ok()),
        Some("n1_deterministic")
    );
    assert_eq!(app_det.telemetry.launches(), 2);

    // slots = 1 -> effective_lanes = 1 < 2 -> n1_deterministic, 1 launch.
    let app_one_slot = build_app(
        1,
        vec![uncertain],
        IqConfig::default(),
        Duration::from_secs(5),
        false,
    );
    let (st, hdrs, _) = send(
        &app_one_slot,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "one-slot"}],
                "temperature": 1.0,
                "top_p": 0.05
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        hdrs.get(HEADER_IQ).and_then(|v| v.to_str().ok()),
        Some("n1_deterministic")
    );
    assert_eq!(app_one_slot.telemetry.launches(), 1);
}

// ============================================================================
// 5. Quorum-2 early cancellation on canonically equivalent tool JSON (N=4)
// ============================================================================

#[tokio::test]
async fn http_quorum2_early_cancels_straggler_on_canonical_tool_json() {
    let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();

    // Lane 0: uncertain (-2.0 < -0.95/-1.15) with action A -> triggers N=4 escalation.
    let lane0 = LaneScript::from_text(
        &tok,
        &inkling_tool_emit("uncertain reasoning", "get_weather", r#"{"a":9,"b":9}"#),
        -2.0,
    );
    // Lane 1: fast clean action B with {"b": 2, "a": 1} (confidence -0.25).
    let lane1 = LaneScript::from_text(
        &tok,
        &inkling_tool_emit("lane1 ok", "get_weather", r#"{ "b": 2, "a": 1 }"#),
        -0.25,
    );
    // Lane 2: fast clean action B with {"a":1,"b":2} (higher confidence -0.05 -> winner!).
    let lane2 = LaneScript::from_text(
        &tok,
        &inkling_tool_emit("lane2 best", "get_weather", r#"{"a":1,"b":2}"#),
        -0.05,
    );
    // Lane 3: slow straggler (300 reasoning tokens * 5ms = 1.5s+ if uncancelled!).
    let slow_think = "S".repeat(300);
    let lane3 = LaneScript::from_text(
        &tok,
        &inkling_tool_emit(&slow_think, "get_weather", r#"{"a":7,"b":7}"#),
        -0.30,
    )
    .with_delay(Duration::from_millis(5));
    let lane3_total_tokens = lane3.tokens.len();

    let app = build_app(
        4,
        vec![lane0, lane1, lane2, lane3],
        IqConfig::default(),
        Duration::from_secs(5),
        false,
    );

    let t0 = Instant::now();
    let (st, hdrs, body) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "call weather"}],
                "tools": weather_tool(),
                "temperature": 1.0,
                "top_p": 0.05
            }),
        ),
    )
    .await;
    let elapsed = t0.elapsed();

    assert_eq!(st, StatusCode::OK);
    let iq_hdr = hdrs
        .get(HEADER_IQ)
        .and_then(|v| v.to_str().ok())
        .expect("x-hivengine-iq header present");
    assert!(
        iq_hdr.starts_with("quorum2_hit("),
        "expected quorum2_hit(...), got {iq_hdr}"
    );
    assert_eq!(iq_hdr, "quorum2_hit(3/4)");
    assert!(
        elapsed < Duration::from_millis(1200),
        "straggler should be cancelled promptly, elapsed={elapsed:?}"
    );

    let resp_json: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(resp_json["choices"][0]["finish_reason"], "tool_calls");
    let args_str = resp_json["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .unwrap();
    let parsed_args: Value = serde_json::from_str(args_str).unwrap();
    assert_eq!(canonical_json(&parsed_args), r#"{"a":1,"b":2}"#);
    // Lane 2 had higher confidence (-0.05 vs -0.25), so its reasoning ("lane2 best") wins.
    assert_eq!(
        resp_json["choices"][0]["message"]["reasoning_content"],
        "lane2 best"
    );

    // Wait briefly for engine thread to process CancelGuard on the next tick and verify Lane 3
    // stopped early without completing all tokens.
    for _ in 0..40 {
        if app.metrics.snapshot().num_requests_running == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(app.telemetry.launches(), 4);
    assert!(
        !app.telemetry.reached_end_for(3),
        "Lane 3 must be cancelled before reaching the end of its script"
    );
    assert!(
        app.telemetry.steps_for(3) < lane3_total_tokens,
        "Lane 3 steps ({}) must be strictly less than full script ({lane3_total_tokens})",
        app.telemetry.steps_for(3)
    );
    assert!(
        app.metrics.snapshot().request_cancelled_total >= 1,
        "CancelGuard must register cancellation in metrics"
    );
}

#[tokio::test]
async fn http_quorum2_counts_clean_lane0_and_fallback_vote() {
    let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();

    // Case A: Lane 0 is clean but exceeds iq_tool_rtok (triggered via low tool_rtok=4);
    // Lane 1 agrees canonically -> quorum2_hit(2/4) cancels Lanes 2 & 3 immediately!
    let lane0 = LaneScript::from_text(
        &tok,
        &inkling_tool_emit("01234567", "get_weather", r#"{"b": 5, "a": 4}"#),
        -0.15,
    );
    let lane1 = LaneScript::from_text(
        &tok,
        &inkling_tool_emit("fast", "get_weather", r#"{"a":4,"b":5}"#),
        -0.10,
    );
    let slow = LaneScript::from_text(
        &tok,
        &inkling_tool_emit(&"Z".repeat(250), "get_weather", r#"{"a":0,"b":0}"#),
        -0.20,
    )
    .with_delay(Duration::from_millis(4));

    let app_q = build_app(
        4,
        vec![lane0, lane1, slow.clone(), slow],
        IqConfig {
            tool_rtok: 4,
            ..IqConfig::default()
        },
        Duration::from_secs(5),
        false,
    );
    let (st, hdrs, _) = send(
        &app_q,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "q01"}],
                "tools": weather_tool(),
                "temperature": 1.0,
                "top_p": 0.05
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        hdrs.get(HEADER_IQ).and_then(|v| v.to_str().ok()),
        Some("quorum2_hit(2/4)")
    );
    for _ in 0..40 {
        if app_q.metrics.snapshot().num_requests_running == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(!app_q.telemetry.reached_end_for(2));
    assert!(!app_q.telemetry.reached_end_for(3));

    // Case B: All 4 lanes produce distinct actions -> fallback vote(4/4) selects highest-confidence.
    let v0 = LaneScript::from_text(
        &tok,
        &inkling_tool_emit("l0", "get_weather", r#"{"a":0}"#),
        -2.0,
    );
    let v1 = LaneScript::from_text(
        &tok,
        &inkling_tool_emit("l1", "get_weather", r#"{"a":1}"#),
        -0.8,
    );
    let v2 = LaneScript::from_text(
        &tok,
        &inkling_tool_emit("l2", "get_weather", r#"{"a":2}"#),
        -0.08,
    );
    let v3 = LaneScript::from_text(
        &tok,
        &inkling_tool_emit("l3", "get_weather", r#"{"a":3}"#),
        -0.5,
    );
    let app_v = build_app(
        4,
        vec![v0, v1, v2, v3],
        IqConfig::default(),
        Duration::from_secs(5),
        false,
    );
    let (st, hdrs, body) = send(
        &app_v,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "vote"}],
                "tools": weather_tool(),
                "temperature": 1.0,
                "top_p": 0.05
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        hdrs.get(HEADER_IQ).and_then(|v| v.to_str().ok()),
        Some("vote(4/4)")
    );
    let resp: Value = serde_json::from_str(&body).unwrap();
    let args: Value = serde_json::from_str(
        resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(args, json!({"a": 2}));
}

// ============================================================================
// 6. Mode B non-tool consensus + strict-majority early cancel + forced-close downweight
// ============================================================================

#[tokio::test]
async fn http_nontool_boxed_consensus_and_strict_majority_early_cancel() {
    let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();

    // N=4 -> strict majority = (4/2) + 1 = 3.
    // Lane 0: clean \boxed{\frac{1}{2}} with low logprob (-1.8 -> escalates).
    // Lane 1: clean \boxed{\frac{1}{2}} (-0.25).
    // Lane 2: clean Final Answer: \frac{1}{2} (-0.05 -> same extracted key! 3rd clean match -> cancels Lane 3!).
    // Lane 3: slow straggler (150 tokens * 15ms).
    let l0 = LaneScript::from_text(
        &tok,
        &inkling_text_emit("t0", r"Step 1... \boxed{\frac{1}{2}}"),
        -1.8,
    );
    let l1 = LaneScript::from_text(
        &tok,
        &inkling_text_emit("t1", r"Check... \boxed{  \frac{1}{2}  }"),
        -0.25,
    );
    let l2 = LaneScript::from_text(
        &tok,
        &inkling_text_emit("t2", r"Final Answer: \frac{1}{2}"),
        -0.05,
    );
    let l3 = LaneScript::from_text(
        &tok,
        &inkling_text_emit(&"M".repeat(250), r"\boxed{999}"),
        -0.10,
    )
    .with_delay(Duration::from_millis(5));
    let l3_len = l3.tokens.len();

    let app = build_app(
        4,
        vec![l0, l1, l2, l3],
        IqConfig::default(),
        Duration::from_secs(5),
        false,
    );

    let (st, hdrs, body) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "solve math"}],
                "temperature": 1.0,
                "top_p": 0.05
            }),
        ),
    )
    .await;

    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        hdrs.get(HEADER_IQ).and_then(|v| v.to_str().ok()),
        Some("consensus(3/4)")
    );
    let resp: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        extract_answer_key(resp["choices"][0]["message"]["content"].as_str().unwrap()),
        r"\frac{1}{2}"
    );
    assert_eq!(resp["choices"][0]["message"]["reasoning_content"], "t2");

    for _ in 0..40 {
        if app.metrics.snapshot().num_requests_running == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(!app.telemetry.reached_end_for(3));
    assert!(app.telemetry.steps_for(3) < l3_len);
}

#[tokio::test]
async fn http_loop_guard_tripped_lane_is_downweighted_below_clean_lanes() {
    let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();

    // Lane 0: 256-token periodic loop with very high logprob (-0.05) -> trips loop-guard
    // (unclean -> escalates, gets 0.25x weight).
    let cycle = "0123456789ABCDEFGHIJ";
    let mut loop_256 = String::with_capacity(256);
    while loop_256.len() < 256 {
        loop_256.push_str(cycle);
    }
    loop_256.truncate(256);
    let l0 = LaneScript::from_text(
        &tok,
        &format!(
            "<|message_model|><|content_thinking|>{loop_256}\\boxed{{LOOP_BAD}}<|end_message|><|content_model_end_sampling|>"
        ),
        -0.05,
    );
    // Lane 1: clean with lower logprob (-0.30) -> weight exp(4 * -0.25) = 0.3679 > 0.25!
    let l1 = LaneScript::from_text(
        &tok,
        &inkling_text_emit("clean1", r"\boxed{CLEAN_WIN}"),
        -0.30,
    );

    let app = build_app(
        2,
        vec![l0, l1],
        IqConfig {
            max_lanes: 2,
            ..IqConfig::default()
        },
        Duration::from_secs(5),
        true,
    );

    let (st, hdrs, body) = send(
        &app,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "reason"}],
                "temperature": 1.0,
                "top_p": 0.05
            }),
        ),
    )
    .await;

    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        hdrs.get(HEADER_IQ).and_then(|v| v.to_str().ok()),
        Some("consensus(2/2)")
    );
    assert!(
        hdrs.get("x-hivengine-loop-guard").is_none(),
        "clean winning lane must not carry loop-guard header"
    );
    let resp: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(
        resp["choices"][0]["message"]["content"],
        r"\boxed{CLEAN_WIN}"
    );
}

// ============================================================================
// 7. SSE streaming parity, keepalive, zero pollution, disconnect cancel & all-error
// ============================================================================

fn fold_sse_body(sse_text: &str) -> (usize, Vec<Value>, bool) {
    let mut keepalives = 0usize;
    let mut chunks = Vec::new();
    let mut saw_done = false;
    for line in sse_text.lines() {
        if line == ": keepalive" {
            keepalives += 1;
        } else if let Some(rest) = line.strip_prefix("data: ") {
            if rest == "[DONE]" {
                saw_done = true;
            } else {
                chunks.push(serde_json::from_str(rest).expect("valid SSE JSON chunk"));
            }
        }
    }
    (keepalives, chunks, saw_done)
}

#[tokio::test]
async fn http_sse_streaming_parity_keepalive_and_zero_pollution() {
    let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();

    // Build two identical 2-lane runs (plain vs stream=true) with logprobs=true & include_usage=true.
    let make_scripts = || {
        let l0 = LaneScript::from_text(&tok, &inkling_text_emit("slow think", r"\boxed{42}"), -1.9)
            .with_delay(Duration::from_millis(8));
        let l1 = LaneScript::from_text(&tok, &inkling_text_emit("fast win", r"\boxed{42}"), -0.10);
        vec![l0, l1]
    };

    let app_plain = build_app(
        2,
        make_scripts(),
        IqConfig {
            max_lanes: 2,
            ..IqConfig::default()
        },
        Duration::from_millis(20),
        false,
    );
    let (st_p, hdrs_p, body_p) = send(
        &app_plain,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "parity"}],
                "temperature": 1.0,
                "top_p": 0.05,
                "logprobs": true,
                "top_logprobs": 2,
                "stream": false
            }),
        ),
    )
    .await;
    assert_eq!(st_p, StatusCode::OK);
    assert_eq!(
        hdrs_p.get(HEADER_IQ).and_then(|v| v.to_str().ok()),
        Some("consensus(2/2)")
    );
    let plain_json: Value = serde_json::from_str(&body_p).unwrap();

    let app_stream = build_app(
        2,
        make_scripts(),
        IqConfig {
            max_lanes: 2,
            ..IqConfig::default()
        },
        Duration::from_millis(20),
        false,
    );
    let (st_s, hdrs_s, body_s) = send(
        &app_stream,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "parity"}],
                "temperature": 1.0,
                "top_p": 0.05,
                "logprobs": true,
                "top_logprobs": 2,
                "stream": true,
                "stream_options": {"include_usage": true}
            }),
        ),
    )
    .await;
    assert_eq!(st_s, StatusCode::OK);
    assert_eq!(
        hdrs_s.get("content-type").and_then(|v| v.to_str().ok()),
        Some("text/event-stream")
    );
    assert_eq!(
        hdrs_s.get(HEADER_IQ).and_then(|v| v.to_str().ok()),
        Some("stream")
    );

    let (keepalives, chunks, saw_done) = fold_sse_body(&body_s);
    assert!(saw_done, "SSE stream must terminate with [DONE]");
    assert!(
        keepalives >= 1,
        "expected >= 1 SSE `: keepalive` comment while lanes ran, got {keepalives}"
    );

    // Reconstruct streamed message + logprobs and verify exact parity with stream=false.
    let mut s_reasoning = String::new();
    let mut s_content = String::new();
    let mut s_content_lps: Vec<Value> = Vec::new();
    let mut s_reasoning_lps: Vec<Value> = Vec::new();
    let mut s_finish = None;
    let mut s_usage = None;

    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    for ch in &chunks {
        if let Some(u) = ch.get("usage")
            && !u.is_null()
        {
            s_usage = Some(u.clone());
        }
        let Some(c0) = ch["choices"].as_array().and_then(|a| a.first()) else {
            continue;
        };
        if let Some(r) = c0["delta"].get("reasoning_content").and_then(Value::as_str) {
            s_reasoning.push_str(r);
        }
        if let Some(c) = c0["delta"].get("content").and_then(Value::as_str) {
            s_content.push_str(c);
        }
        if let Some(arr) = c0["logprobs"]["content"].as_array() {
            s_content_lps.extend(arr.iter().cloned());
        }
        if let Some(arr) = c0["logprobs"]["reasoning_content"].as_array() {
            s_reasoning_lps.extend(arr.iter().cloned());
        }
        if let Some(f) = c0["finish_reason"].as_str() {
            s_finish = Some(f.to_owned());
        }
    }

    assert_eq!(
        s_reasoning,
        plain_json["choices"][0]["message"]["reasoning_content"]
            .as_str()
            .unwrap()
    );
    assert_eq!(
        s_content,
        plain_json["choices"][0]["message"]["content"]
            .as_str()
            .unwrap()
    );
    assert!(!s_reasoning.contains("keepalive"));
    assert!(!s_content.contains("keepalive"));
    assert_eq!(
        s_finish.as_deref(),
        plain_json["choices"][0]["finish_reason"].as_str()
    );
    assert_eq!(
        Value::Array(s_content_lps),
        plain_json["choices"][0]["logprobs"]["content"]
    );
    assert_eq!(
        Value::Array(s_reasoning_lps),
        plain_json["choices"][0]["logprobs"]["reasoning_content"]
    );
    assert!(
        s_usage.is_some(),
        "include_usage=true must emit usage chunk"
    );
}

#[tokio::test]
async fn http_sse_client_disconnect_cancels_inflight_lanes_immediately() {
    let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();

    // Lane 0 finishes fast and uncertain -> escalates to 3 slow sibling lanes (160 toks * 20ms).
    let l0 = LaneScript::from_text(&tok, &inkling_text_emit("u", "tentative"), -2.0);
    let slow = LaneScript::from_text(&tok, &inkling_text_emit(&"W".repeat(160), "done"), -0.20)
        .with_delay(Duration::from_millis(20));
    let slow_len = slow.tokens.len();

    let app = build_app(
        4,
        vec![l0, slow.clone(), slow.clone(), slow],
        IqConfig::default(),
        Duration::from_millis(25),
        false,
    );

    let resp: Response<Body> = app
        .router
        .clone()
        .oneshot(post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "cancel me"}],
                "temperature": 1.0,
                "top_p": 0.05,
                "stream": true
            }),
        ))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Read keepalive frames until escalated siblings are confirmed in flight, then DROP the HTTP
    // response body stream (simulating client disconnect).
    let mut body = resp.into_body();
    let mut keepalives_seen = 0usize;
    for _ in 0..20 {
        let frame = body
            .frame()
            .await
            .expect("keepalive frame before disconnect")
            .expect("ok frame");
        let text = String::from_utf8(frame.into_data().unwrap().to_vec()).unwrap();
        assert_eq!(text, ": keepalive\n\n");
        keepalives_seen += 1;
        if app.telemetry.launches() >= 2 {
            break;
        }
    }
    assert!(keepalives_seen >= 1);
    assert!(
        app.telemetry.launches() >= 2,
        "siblings should have launched while streaming keepalives"
    );
    drop(body);

    // All in-flight sibling lanes must be cancelled promptly without reaching the end!
    let mut drained = false;
    for _ in 0..80 {
        if app.metrics.snapshot().num_requests_running == 0 {
            drained = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        drained,
        "in-flight lanes must drain promptly after stream drop"
    );
    assert!(
        app.metrics.snapshot().request_cancelled_total >= 1,
        "client disconnect must trigger CancelGuard cancellation"
    );
    for lane_idx in 1..app.telemetry.launches() {
        assert!(
            !app.telemetry.reached_end_for(lane_idx),
            "sibling lane {lane_idx} should have been cancelled before finishing"
        );
        assert!(
            app.telemetry.steps_for(lane_idx) < slow_len,
            "sibling lane {lane_idx} ran too many steps ({} >= {slow_len})",
            app.telemetry.steps_for(lane_idx)
        );
    }
}

#[tokio::test]
async fn http_all_lanes_error_returns_clean_error() {
    let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();
    let failing = LaneScript::from_text(&tok, &inkling_text_emit("x", "y"), -0.2).with_fail_at(0);

    // Plain mode -> HTTP 500 engine_error JSON.
    let app_p = build_app(
        2,
        vec![failing.clone()],
        IqConfig {
            max_lanes: 2,
            ..IqConfig::default()
        },
        Duration::from_secs(5),
        false,
    );
    let (st, _, body) = send(
        &app_p,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "fail"}],
                "temperature": 1.0,
                "top_p": 0.05
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::INTERNAL_SERVER_ERROR);
    let err: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(err["error"]["code"], "engine_error");

    // Stream mode -> SSE error event.
    let app_s = build_app(
        2,
        vec![failing],
        IqConfig {
            max_lanes: 2,
            ..IqConfig::default()
        },
        Duration::from_secs(5),
        false,
    );
    let (st, _, body) = send(
        &app_s,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "fail"}],
                "temperature": 1.0,
                "top_p": 0.05,
                "stream": true
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert!(body.contains("data: {\"error\":"), "got: {body}");
    assert!(body.contains("engine_error"), "got: {body}");
}

#[tokio::test]
async fn http_sse_tool_call_quorum_replay_matches_plain() {
    let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();
    let make_scripts = || {
        let l0 = LaneScript::from_text(
            &tok,
            &inkling_tool_emit("uncertain", "get_weather", r#"{"a":9,"b":9}"#),
            -2.0,
        );
        let l1 = LaneScript::from_text(
            &tok,
            &inkling_tool_emit("pick b1", "get_weather", r#"{"b": 2, "a": 1}"#),
            -0.30,
        );
        let l2 = LaneScript::from_text(
            &tok,
            &inkling_tool_emit("pick b2", "get_weather", r#"{"a":1,"b":2}"#),
            -0.05,
        );
        let l3 = LaneScript::from_text(
            &tok,
            &inkling_tool_emit(&"Q".repeat(250), "get_weather", r#"{"a":0,"b":0}"#),
            -0.40,
        )
        .with_delay(Duration::from_millis(5));
        vec![l0, l1, l2, l3]
    };

    let app_stream = build_app(
        4,
        make_scripts(),
        IqConfig::default(),
        Duration::from_millis(20),
        false,
    );
    let (st, hdrs, body) = send(
        &app_stream,
        post(
            "/v1/chat/completions",
            &json!({
                "model": format!("{SERVED}:quorum"),
                "messages": [{"role": "user", "content": "tool stream"}],
                "tools": weather_tool(),
                "temperature": 1.0,
                "top_p": 0.05,
                "stream": true
            }),
        ),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(
        hdrs.get(HEADER_IQ).and_then(|v| v.to_str().ok()),
        Some("stream")
    );
    let (_keepalives, chunks, saw_done) = fold_sse_body(&body);
    assert!(saw_done);
    let mut tool_name = String::new();
    let mut tool_args = String::new();
    let mut reasoning = String::new();
    let mut finish = None;
    for ch in &chunks {
        let Some(c0) = ch["choices"].as_array().and_then(|a| a.first()) else {
            continue;
        };
        if let Some(r) = c0["delta"].get("reasoning_content").and_then(Value::as_str) {
            reasoning.push_str(r);
        }
        if let Some(tcs) = c0["delta"].get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                if let Some(n) = tc["function"].get("name").and_then(Value::as_str) {
                    tool_name.push_str(n);
                }
                if let Some(a) = tc["function"].get("arguments").and_then(Value::as_str) {
                    tool_args.push_str(a);
                }
            }
        }
        if let Some(f) = c0["finish_reason"].as_str() {
            finish = Some(f.to_owned());
        }
    }
    assert_eq!(tool_name, "get_weather");
    let parsed: Value = serde_json::from_str(&tool_args).expect("valid replayed tool JSON");
    assert_eq!(canonical_json(&parsed), r#"{"a":1,"b":2}"#);
    assert_eq!(reasoning, "pick b2");
    assert_eq!(finish.as_deref(), Some("tool_calls"));
}
