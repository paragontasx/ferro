//! Unit, Turn/confidence, HTTP (streaming & plain), and toy-pack DFlash2 tests for native
//! `logprobs` + `top_logprobs` + incremental `ReasoningConfidence` (`T2`).

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use chat::detok::ByteTable;
use chat::encode::PromptEncoder;
use chat::family::{ChatFamily, Inkling2};
use chat::output::{OutputConfig, ThinkBudgetConfig};
use chat::sampler::{Sampler, VocabTailStats, splitmix64};
use chat::types::Params;
use serve::http::ChatOutput;
use serve::metrics::Metrics;
use serve::sched::JobRequest;
use serve::seam::{Chooser, Core, CoreError, CoreInfo, Keep, Row, Run, Step};
use serve::turn::{ReasoningConfidenceTracker, SamplerChooser, Turn, TurnEvent, TurnStepResult};
use tokenizers::Tokenizer;

#[cfg(target_os = "macos")]
#[path = "../../model-inkling2/tests/modelkit/mod.rs"]
mod modelkit;

fn make_topk_and_stats(logits: &[f32], k: usize) -> (Vec<(u32, f32)>, VocabTailStats) {
    let mut entries: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v))
        .collect();
    entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    entries.truncate(k);

    let max_logit = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum_t1 = 0.0_f32;
    let mut sum_t2 = 0.0_f32;
    for &v in logits {
        if v.is_finite() {
            sum_t1 += (v - max_logit).exp();
            sum_t2 += ((v - max_logit) * 0.5).exp();
        }
    }
    (
        entries,
        VocabTailStats {
            max_logit,
            sum_exp_t1: sum_t1,
            sum_exp_t2: sum_t2,
        },
    )
}

fn fp64_log_softmax(logits: &[f32]) -> Vec<f64> {
    let max_l = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_e: f64 = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| (f64::from(v) - max_l).exp())
        .sum();
    let log_z = max_l + sum_e.ln();
    logits
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (f64::from(v) - log_z).min(0.0)
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect()
}

struct CountingRow {
    logits: Vec<f32>,
    topk: Option<Vec<(u32, f32)>>,
    stats: Option<VocabTailStats>,
    argmax_calls: AtomicUsize,
    logits_calls: AtomicUsize,
}

impl CountingRow {
    fn with_topk(logits: Vec<f32>, k: usize) -> Self {
        let (tk, st) = make_topk_and_stats(&logits, k);
        Self {
            logits,
            topk: Some(tk),
            stats: Some(st),
            argmax_calls: AtomicUsize::new(0),
            logits_calls: AtomicUsize::new(0),
        }
    }

    fn without_topk(logits: Vec<f32>) -> Self {
        Self {
            logits,
            topk: None,
            stats: None,
            argmax_calls: AtomicUsize::new(0),
            logits_calls: AtomicUsize::new(0),
        }
    }
}

impl Row for CountingRow {
    fn argmax(&self) -> Result<u32, CoreError> {
        self.argmax_calls.fetch_add(1, Ordering::Relaxed);
        Ok(chat::sampler::raw_argmax_lowest_id(&self.logits))
    }

    fn topk(&self) -> Option<&[(u32, f32)]> {
        self.topk.as_deref()
    }

    fn topk_stats(&self) -> Option<VocabTailStats> {
        self.stats
    }

    fn logits(&self) -> Result<&[f32], CoreError> {
        self.logits_calls.fetch_add(1, Ordering::Relaxed);
        Ok(&self.logits)
    }
}

#[test]
fn sampler_chooser_zero_readback_fast_path_and_exact_fallback() {
    let vocab = 1024usize;
    let mut logits = Vec::with_capacity(vocab);
    for i in 0..vocab {
        let h = splitmix64(12345 + i as u64);
        let v = if i < 6 {
            16.0 - (i as f32) * 0.9
        } else {
            (((h >> 52) as i32 - 2048) as f32) * 0.001
        };
        logits.push(v);
    }
    let ref_lp = fp64_log_softmax(&logits);

    // 1. Plain greedy (`T = 0`) + logprobs ON -> 0 `logits()` calls, 0 `argmax()` calls,
    //    0-ULP identical token to `row.argmax()`, exact logprob & top_logprobs within 2e-5.
    let row = CountingRow::with_topk(logits.clone(), 64);
    let greedy_params = Params {
        temperature: 0.0,
        ..Params::default()
    };
    let chooser_off =
        SamplerChooser::new(Sampler::new(greedy_params.clone(), 1, vocab as u32, vec![]));
    let chooser_on = SamplerChooser::new(Sampler::new(greedy_params, 1, vocab as u32, vec![]))
        .with_logprobs(true, 5);

    let (tok_on, lp_on) = chooser_on.choose_with_logprob(0, &[], &row).unwrap();
    assert_eq!(
        row.logits_calls.load(Ordering::Relaxed),
        0,
        "greedy fast path must not read full logits"
    );
    assert_eq!(
        row.argmax_calls.load(Ordering::Relaxed),
        0,
        "greedy fast path uses topk[0].0 directly"
    );
    let (tok_off, lp_off) = chooser_off.choose_with_logprob(0, &[], &row).unwrap();
    assert_eq!(tok_on, tok_off);
    assert!(lp_off.is_none());
    let lp = lp_on.expect("greedy logprob present");
    assert_eq!(lp.id, tok_on);
    assert!((f64::from(lp.logprob) - ref_lp[tok_on as usize]).abs() <= 2e-5);
    assert_eq!(lp.top_logprobs.len(), 5);
    for (tid, tlp) in &lp.top_logprobs {
        assert!((f64::from(*tlp) - ref_lp[*tid as usize]).abs() <= 2e-5);
    }

    // 2. Stochastic (`T = 1.0, top_p = 0.95`) + logprobs ON -> 0 `logits()` calls on peaked row,
    //    0-ULP identical token to `logprobs = false`.
    let row_s = CountingRow::with_topk(logits.clone(), 64);
    let stoch_params = Params {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 0,
        ..Params::default()
    };
    let s_off = SamplerChooser::new(Sampler::new(
        stoch_params.clone(),
        777,
        vocab as u32,
        vec![],
    ));
    let s_on = SamplerChooser::new(Sampler::new(stoch_params, 777, vocab as u32, vec![]))
        .with_logprobs(true, 5);
    let (st_on, st_lp) = s_on.choose_with_logprob(3, &[], &row_s).unwrap();
    assert_eq!(
        row_s.logits_calls.load(Ordering::Relaxed),
        0,
        "peaked stochastic top_p=0.95 must stay on zero-readback fast path"
    );
    let (st_off, _) = s_off.choose_with_logprob(3, &[], &row_s).unwrap();
    assert_eq!(st_on, st_off);
    let st_lp = st_lp.unwrap();
    assert!((f64::from(st_lp.logprob) - ref_lp[st_on as usize]).abs() <= 2e-5);

    // 3. Out-of-top64 token via `logprob_for_token` -> cleanly falls back to `row.logits()`.
    let row_fb = CountingRow::with_topk(logits.clone(), 64);
    let tail_id = 500u32;
    assert!(
        !row_fb
            .topk
            .as_ref()
            .unwrap()
            .iter()
            .any(|&(id, _)| id == tail_id)
    );
    let fb_lp = s_on.logprob_for_token(tail_id, &row_fb).unwrap().unwrap();
    assert_eq!(row_fb.logits_calls.load(Ordering::Relaxed), 1);
    assert!((f64::from(fb_lp.logprob) - ref_lp[tail_id as usize]).abs() <= 1e-6);
    assert_eq!(fb_lp.top_logprobs.len(), 5);

    // 4. Core without `topk` / `topk_stats` (like Qwen4Core / ScriptCore) -> falls back cleanly
    //    for both greedy and stochastic.
    let row_no_tk = CountingRow::without_topk(logits.clone());
    let (g_tok, g_lp) = chooser_on.choose_with_logprob(0, &[], &row_no_tk).unwrap();
    assert_eq!(g_tok, tok_off);
    assert_eq!(row_no_tk.logits_calls.load(Ordering::Relaxed), 1);
    assert!((f64::from(g_lp.unwrap().logprob) - ref_lp[g_tok as usize]).abs() <= 1e-6);
}

#[test]
fn reasoning_confidence_tracker_exact_mean_tail512_and_min_window64() {
    // Small trace (< 64 tokens): min_window64 == tail512 == mean.
    let mut short = ReasoningConfidenceTracker::new();
    assert_eq!(short.snapshot(), None);
    let small_vals: Vec<f32> = (0..20).map(|i| -0.1 * (i as f32 + 1.0)).collect();
    for &v in &small_vals {
        short.push(v);
    }
    let c_short = short.snapshot().unwrap();
    let want_short = (small_vals.iter().map(|&v| f64::from(v)).sum::<f64>() / 20.0) as f32;
    assert_eq!(c_short.count, 20);
    assert!((c_short.mean_logprob - want_short).abs() <= 1e-5);
    assert!((c_short.tail512_mean_logprob - want_short).abs() <= 1e-5);
    assert!((c_short.min_window64_logprob - want_short).abs() <= 1e-5);

    // Long trace (700 tokens > 512 ring wrap): deliberate deep dip at [100..164] (evicted from tail512!)
    // and higher-confidence tail [188..700].
    let mut vals = Vec::with_capacity(700);
    for i in 0..700usize {
        let v = if (100..164).contains(&i) {
            -2.5_f32
        } else if i < 188 {
            -0.8_f32
        } else {
            -0.25_f32 - ((i % 7) as f32) * 0.02
        };
        vals.push(v);
    }
    let mut tracker = ReasoningConfidenceTracker::new();
    for &v in &vals {
        tracker.push(v);
    }
    let conf = tracker.snapshot().unwrap();
    let ref_mean = (vals.iter().map(|&v| f64::from(v)).sum::<f64>() / 700.0) as f32;
    let ref_tail512 = (vals[700 - 512..].iter().map(|&v| f64::from(v)).sum::<f64>() / 512.0) as f32;
    let ref_min64 = vals
        .windows(64)
        .map(|w| (w.iter().map(|&v| f64::from(v)).sum::<f64>() / 64.0) as f32)
        .fold(f32::INFINITY, f32::min);

    assert_eq!(conf.count, 700);
    assert!(
        (conf.mean_logprob - ref_mean).abs() <= 1e-5,
        "mean {} vs {ref_mean}",
        conf.mean_logprob
    );
    assert!(
        (conf.tail512_mean_logprob - ref_tail512).abs() <= 1e-5,
        "tail512 {} vs {ref_tail512}",
        conf.tail512_mean_logprob
    );
    assert!(
        (conf.min_window64_logprob - ref_min64).abs() <= 1e-5,
        "min_win64 {} vs {ref_min64}",
        conf.min_window64_logprob
    );
    assert!(
        conf.min_window64_logprob < -2.4 && conf.tail512_mean_logprob > -0.4,
        "min_window64 must survive ring eviction: {conf:?}"
    );
}

#[test]
fn turn_collect_confidence_tracks_only_free_reasoning_tokens_without_wire_logprobs() {
    struct LogitScriptCore {
        steps: Vec<(u32, f32)>, // (winning_id, secondary_logit)
        cursor: usize,
        vocab: u32,
    }
    impl Core for LogitScriptCore {
        fn info(&self) -> CoreInfo {
            CoreInfo {
                vocab_rows: self.vocab,
                defined_vocab: self.vocab,
                ctx_size: 4096,
                slots: 1,
                chunk: 64,
                stop_ids: vec![200_006],
            }
        }
        fn begin(&mut self, _slot: usize, _prompt: &[u32]) -> Result<usize, CoreError> {
            Ok(0)
        }
        fn prefill(&mut self, _slot: usize, _ids: &[u32], _last: bool) -> Result<(), CoreError> {
            Ok(())
        }
        fn decode(&mut self, _slot: usize, step: Step<'_>) -> Result<Run, CoreError> {
            match step {
                Step::Force(ids) => Ok(ids.to_vec()),
                Step::Choose {
                    chooser,
                    prior,
                    pos,
                } => {
                    let (win, runner_up) = self.steps[self.cursor];
                    self.cursor += 1;
                    // Build sparse-like row with finite logits on `win` (0.0) and `(win+1)` (runner_up).
                    let mut logits = vec![f32::NEG_INFINITY; self.vocab as usize];
                    logits[win as usize] = 0.0;
                    logits[((win + 1) % 200_000) as usize] = runner_up;
                    let row = CountingRow::without_topk(logits);
                    let tok = chooser.choose(pos, prior, &row)?;
                    Ok(vec![tok])
                }
            }
        }
        fn end(&mut self, _slot: usize, _keep: Keep) -> Result<(), CoreError> {
            Ok(())
        }
        fn held(&self, _slot: usize) -> u64 {
            0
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
    let a_id = enc.encode_text_no_added("a").unwrap()[0];
    let z_id = enc.encode_text_no_added("z").unwrap()[0];

    // Open thinking, generate 55 free reasoning 'a' tokens (with known logprob = ln(1/(1+e^-1))),
    // triggering forced Stage 1/2 cues and Stage 3 close, then emit 2 answer tokens 'z', then end.
    let mut steps = vec![
        (200_001, -10.0), // <|message_model|>
        (200_008, -10.0), // <|content_thinking|>
    ];
    for _ in 0..55 {
        steps.push((a_id, -1.0)); // exact logprob = -ln(1 + exp(-1))
    }
    steps.push((z_id, -5.0)); // answer token (must NOT enter reasoning_conf!)
    steps.push((z_id, -5.0));
    steps.push((200_002, -10.0)); // <|end_message|>
    steps.push((200_006, -10.0)); // <|content_model_end_sampling|>

    let cfg = OutputConfig {
        think_budget: Some(ThinkBudgetConfig {
            budget: 64,
            warn1_cap: 32_768,
            warn1_ids,
            warn2_ids,
            newline_id: None,
        }),
        ..OutputConfig::chat()
    };
    let out = Inkling2.output(Arc::clone(&specials), Arc::clone(&table), cfg);
    // Note: `with_logprobs` is NOT called — only `collect_confidence: true` on JobRequest!
    let chooser = SamplerChooser::new(Sampler::new(
        Params {
            temperature: 0.0,
            ..Params::default()
        },
        1,
        specials.defined_vocab,
        specials.masked_special_ids.clone(),
    ));
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let now = Instant::now();
    let job = JobRequest {
        id: "conf-only".into(),
        prompt: vec![1, 2],
        media: Vec::new(),
        budget: 256,
        chooser: Box::new(chooser),
        output: Box::new(ChatOutput::new(out, "conf-only".into())),
        enable_drafter: false,
        collect_confidence: true,
    };
    let mut turn = Turn::new(job, 0, 2, now, now, Arc::new(AtomicBool::new(false)), tx);
    let mut core = LogitScriptCore {
        steps,
        cursor: 0,
        vocab: specials.defined_vocab,
    };
    let metrics = Metrics::with_footprint_fn(4096, 1, || None);

    let timings = loop {
        match turn.step_decode(&mut core, &metrics) {
            TurnStepResult::Continue { .. } => {}
            TurnStepResult::Finished { timings, .. } => break timings,
            TurnStepResult::CoreErr(e) => panic!("core error: {e}"),
        }
    };

    assert_eq!(timings.think_landing_stage, Some("closed"));
    assert!(
        timings.forced_tokens > 0,
        "forced cues/close must have fired"
    );

    // Verify ZERO `TurnEvent::OutputLogprobs` were emitted when wire logprobs were disabled!
    let mut saw_wire_lp = false;
    while let Ok(ev) = rx.try_recv() {
        if matches!(ev, TurnEvent::OutputLogprobs { .. }) {
            saw_wire_lp = true;
        }
    }
    assert!(
        !saw_wire_lp,
        "collect_confidence alone must not emit wire OutputLogprobs"
    );

    let conf = timings
        .reasoning_conf
        .expect("reasoning_conf populated when collect_confidence=true");
    assert_eq!(
        conf.count, 55,
        "only the 55 free reasoning tokens (excluding tags, forced cues, and answer) count"
    );
    let want_lp = (-(1.0_f64 + (-1.0_f64).exp()).ln()) as f32;
    assert!((conf.mean_logprob - want_lp).abs() <= 1e-5);
    assert!((conf.tail512_mean_logprob - want_lp).abs() <= 1e-5);
    assert!((conf.min_window64_logprob - want_lp).abs() <= 1e-5);
}

#[cfg(feature = "script-engine")]
mod http_logprobs {
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::time::Duration;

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
    use tower::ServiceExt;

    const KEY: &str = "lp-test-key";
    const SERVED: &str = "inkling2-mini-hrnax";

    fn pack() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/packs/script")
    }

    struct App {
        router: Router,
        _engine: EngineHandle,
    }

    fn build_app(spec: ScriptSpec) -> App {
        let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();
        let stops = stop_ids_from_dir(&pack()).unwrap();
        let sched = spec.sched_config();
        let core = ScriptCore::from_spec(spec, tok, stops, 4096, 1);
        let metrics = Arc::new(Metrics::new(4096, 1));
        let engine = EngineHandle::spawn_with_core(core, sched, Arc::clone(&metrics));
        let kit = PromptKit::from_pack_dir(&pack(), 4096, None).unwrap();
        let state = Arc::new(
            AppState::new(
                SERVED.to_owned(),
                Some(ApiKey::new(KEY)),
                Arc::clone(&metrics),
            )
            .with_config(HttpConfig {
                keepalive: Duration::from_secs(5),
                ..HttpConfig::default()
            }),
        );
        state.set_ready(kit.into_serving(engine.scheduler()));
        App {
            router: router(Arc::clone(&state)),
            _engine: engine,
        }
    }

    async fn post_json(app: &App, path: &str, body: &Value) -> (StatusCode, String) {
        let req = Request::post(path)
            .header("authorization", format!("Bearer {KEY}"))
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp: Response<Body> = app.router.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8(bytes.to_vec()).unwrap())
    }

    fn parse_sse(body: &str) -> Vec<Value> {
        let mut out = Vec::new();
        for line in body.lines() {
            if let Some(rest) = line.strip_prefix("data: ") {
                if rest == "[DONE]" {
                    continue;
                }
                out.push(serde_json::from_str(rest).expect("valid SSE json"));
            }
        }
        out
    }

    fn sparse_lp(entries: &[(u32, f32)], id: u32) -> f32 {
        let max_l = entries
            .iter()
            .map(|&(_, v)| f64::from(v))
            .fold(f64::NEG_INFINITY, f64::max);
        let sum_e: f64 = entries
            .iter()
            .map(|&(_, v)| (f64::from(v) - max_l).exp())
            .sum();
        let log_z = max_l + sum_e.ln();
        let v = entries.iter().find(|&&(tid, _)| tid == id).unwrap().1;
        ((f64::from(v) - log_z).min(0.0)) as f32
    }

    #[tokio::test]
    async fn http_chat_logprobs_streaming_equals_plain_with_reasoning_utf8_and_off_unchanged() {
        let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();
        let table = chat::detok::ByteTable::from_tokenizer(&tok);
        let find_byte_tok = |byte: u8| -> u32 {
            (0..table.defined_vocab())
                .find(|&id| table.get(id) == Some(&[byte]))
                .unwrap_or_else(|| panic!("missing single-byte token 0x{byte:02x}"))
        };
        let b_a = find_byte_tok(b'A');
        let b_b = find_byte_tok(b'B');
        let b_c = find_byte_tok(b'C');
        // Multi-byte UTF-8 'é' = [0xC3, 0xA9] split across two tokens!
        let b_e1 = find_byte_tok(0xC3);
        let b_e2 = find_byte_tok(0xA9);
        let b_ok = find_byte_tok(b'!');
        let id_of = |s: &str| tok.token_to_id(s).unwrap_or_else(|| panic!("missing {s}"));
        let t_model = id_of("<|message_model|>");
        let t_think = id_of("<|content_thinking|>");
        let t_text = id_of("<|content_text|>");
        let t_end_msg = id_of("<|end_message|>");
        let t_end_samp = id_of("<|content_model_end_sampling|>");

        let rows = vec![
            vec![(t_model, 10.0)],
            vec![(t_think, 10.0)],
            vec![(b_a, 4.0), (b_b, 2.0), (b_c, 1.0), (b_ok, 0.0)], // reasoning 'A'
            vec![(b_b, 3.5), (b_a, 1.5), (b_c, 0.5)],              // reasoning 'B'
            vec![(t_end_msg, 10.0)],
            vec![(t_model, 10.0)],
            vec![(t_text, 10.0)],
            vec![(b_e1, 5.0), (b_a, 2.0), (b_b, 1.0)], // first byte of 'é'
            vec![(b_e2, 6.0), (b_c, 3.0), (b_a, 1.0)], // second byte of 'é'
            vec![(b_ok, 4.5), (b_a, 2.5), (b_b, 0.5), (b_c, -1.0)], // '!'
            vec![(t_end_msg, 10.0)],
            vec![(t_end_samp, 10.0)],
        ];
        let spec = ScriptSpec {
            vocab: 200_058,
            rules: vec![ScriptRule {
                when: "lp-chat".into(),
                emit: None,
                rows: Some(rows.clone()),
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            }],
            ..ScriptSpec::default()
        };
        let app = build_app(spec);

        // 1. `logprobs: false` omits `logprobs` completely on both plain and stream.
        let (st, raw_off) = post_json(
            &app,
            "/v1/chat/completions",
            &json!({"messages": [{"role": "user", "content": "lp-chat"}], "temperature": 0.0}),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let v_off: Value = serde_json::from_str(&raw_off).unwrap();
        assert!(v_off["choices"][0].get("logprobs").is_none());
        assert_eq!(v_off["choices"][0]["message"]["content"], "é!");
        assert_eq!(v_off["choices"][0]["message"]["reasoning_content"], "AB");

        let (st_s, raw_off_s) = post_json(
            &app,
            "/v1/chat/completions",
            &json!({"messages": [{"role": "user", "content": "lp-chat"}], "temperature": 0.0, "stream": true}),
        )
        .await;
        assert_eq!(st_s, StatusCode::OK);
        for chunk in parse_sse(&raw_off_s) {
            assert!(chunk["choices"][0].get("logprobs").is_none());
        }

        // 2. `logprobs: true, top_logprobs: 3`: plain vs folded streaming must be identical!
        let req_plain = json!({
            "messages": [{"role": "user", "content": "lp-chat"}],
            "temperature": 0.0,
            "logprobs": true,
            "top_logprobs": 3,
        });
        let (st_p, raw_p) = post_json(&app, "/v1/chat/completions", &req_plain).await;
        assert_eq!(st_p, StatusCode::OK, "{raw_p}");
        let v_p: Value = serde_json::from_str(&raw_p).unwrap();
        assert_eq!(v_p["choices"][0]["message"]["content"], "é!");
        assert_eq!(v_p["choices"][0]["message"]["reasoning_content"], "AB");

        let lp_p = &v_p["choices"][0]["logprobs"];
        let content_lps = lp_p["content"].as_array().unwrap();
        let reason_lps = lp_p["reasoning_content"].as_array().unwrap();
        assert_eq!(
            content_lps.len(),
            3,
            "2 UTF-8 bytes of 'é' + '!' = 3 tokens"
        );
        assert_eq!(reason_lps.len(), 2, "'A' + 'B' = 2 reasoning tokens");

        // Verify exact raw bytes for split multi-byte UTF-8 'é' ([0xC3], [0xA9]).
        assert_eq!(content_lps[0]["bytes"], json!([0xC3]));
        assert_eq!(content_lps[1]["bytes"], json!([0xA9]));
        assert_eq!(content_lps[2]["bytes"], json!([b'!']));
        assert_eq!(content_lps[2]["token"], "!");

        // Verify exact FP64 logprob values and top_logprobs counts.
        let want_r0 = sparse_lp(&rows[2], b_a);
        let want_r1 = sparse_lp(&rows[3], b_b);
        let want_c0 = sparse_lp(&rows[7], b_e1);
        let want_c1 = sparse_lp(&rows[8], b_e2);
        let want_c2 = sparse_lp(&rows[9], b_ok);
        assert!((reason_lps[0]["logprob"].as_f64().unwrap() as f32 - want_r0).abs() <= 1e-5);
        assert!((reason_lps[1]["logprob"].as_f64().unwrap() as f32 - want_r1).abs() <= 1e-5);
        assert!((content_lps[0]["logprob"].as_f64().unwrap() as f32 - want_c0).abs() <= 1e-5);
        assert!((content_lps[1]["logprob"].as_f64().unwrap() as f32 - want_c1).abs() <= 1e-5);
        assert!((content_lps[2]["logprob"].as_f64().unwrap() as f32 - want_c2).abs() <= 1e-5);
        assert_eq!(reason_lps[0]["top_logprobs"].as_array().unwrap().len(), 3);
        assert_eq!(content_lps[2]["top_logprobs"].as_array().unwrap().len(), 3);

        // Streamed request: fold streaming `logprobs` chunks and verify exact equality with plain!
        let mut req_stream = req_plain.clone();
        req_stream["stream"] = json!(true);
        let (st_st, raw_st) = post_json(&app, "/v1/chat/completions", &req_stream).await;
        assert_eq!(st_st, StatusCode::OK, "{raw_st}");
        let chunks = parse_sse(&raw_st);
        let mut s_content = String::new();
        let mut s_reason = String::new();
        let mut s_content_lps: Vec<Value> = Vec::new();
        let mut s_reason_lps: Vec<Value> = Vec::new();
        for c in &chunks {
            let ch = &c["choices"][0];
            assert!(
                ch.get("logprobs").is_some(),
                "logprobs key present on all chunks: {c}"
            );
            if let Some(t) = ch["delta"]["content"].as_str() {
                s_content.push_str(t);
            }
            if let Some(t) = ch["delta"]["reasoning_content"].as_str() {
                s_reason.push_str(t);
            }
            if let Some(arr) = ch["logprobs"]["content"].as_array() {
                s_content_lps.extend(arr.iter().cloned());
            }
            if let Some(arr) = ch["logprobs"]["reasoning_content"].as_array() {
                s_reason_lps.extend(arr.iter().cloned());
            }
        }
        assert_eq!(s_content, "é!");
        assert_eq!(s_reason, "AB");
        assert_eq!(Value::Array(s_content_lps), lp_p["content"]);
        assert_eq!(Value::Array(s_reason_lps), lp_p["reasoning_content"]);
    }

    #[tokio::test]
    async fn http_completions_logprobs_streaming_equals_plain_and_respects_stop() {
        let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();
        let table = chat::detok::ByteTable::from_tokenizer(&tok);
        let find_byte = |b: u8| -> u32 {
            (0..table.defined_vocab())
                .find(|&id| table.get(id) == Some(&[b]))
                .unwrap()
        };
        let b_h = find_byte(b'H');
        let b_i = find_byte(b'i');
        let b_x = find_byte(b'X');
        let b_y = find_byte(b'Y');
        let b_z = find_byte(b'Z');

        let rows = vec![
            vec![(b_h, 4.0), (b_i, 2.0), (b_x, 1.0), (b_y, 0.0)],
            vec![(b_i, 5.0), (b_h, 2.0), (b_x, 1.0)],
            vec![(b_x, 3.0), (b_y, 2.0), (b_z, 1.0)], // stop string "XY" starts here
            vec![(b_y, 3.0), (b_z, 1.0)],             // matches stop "XY" -> stripped!
            vec![(b_z, 5.0)],
        ];
        let spec = ScriptSpec {
            vocab: 200_058,
            rules: vec![ScriptRule {
                when: "lp-cmpl".into(),
                emit: None,
                rows: Some(rows.clone()),
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            }],
            ..ScriptSpec::default()
        };
        let app = build_app(spec);

        // 1. `logprobs: null` -> `choices[0].logprobs == null` (unchanged).
        let (st, raw_null) = post_json(
            &app,
            "/v1/completions",
            &json!({"prompt": "lp-cmpl", "temperature": 0.0, "stop": ["XY"]}),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let v_null: Value = serde_json::from_str(&raw_null).unwrap();
        assert_eq!(v_null["choices"][0]["text"], "Hi");
        assert!(v_null["choices"][0]["logprobs"].is_null());

        // 2. `logprobs: 3` with stop `["XY"]`: plain vs folded streaming exact match + stop stripped!
        let req_p = json!({
            "prompt": "lp-cmpl",
            "temperature": 0.0,
            "stop": ["XY"],
            "logprobs": 3,
        });
        let (st_p, raw_p) = post_json(&app, "/v1/completions", &req_p).await;
        assert_eq!(st_p, StatusCode::OK, "{raw_p}");
        let v_p: Value = serde_json::from_str(&raw_p).unwrap();
        assert_eq!(v_p["choices"][0]["text"], "Hi");
        let lp_p = &v_p["choices"][0]["logprobs"];
        assert_eq!(lp_p["tokens"], json!(["H", "i"]));
        assert_eq!(lp_p["text_offset"], json!([0, 1]));
        assert_eq!(lp_p["top_logprobs"][0].as_object().unwrap().len(), 3);
        assert_eq!(lp_p["top_logprobs"][1].as_object().unwrap().len(), 3);
        let got_lp0 = lp_p["token_logprobs"][0].as_f64().unwrap() as f32;
        let got_lp1 = lp_p["token_logprobs"][1].as_f64().unwrap() as f32;
        assert!((got_lp0 - sparse_lp(&rows[0], b_h)).abs() <= 1e-5);
        assert!((got_lp1 - sparse_lp(&rows[1], b_i)).abs() <= 1e-5);

        let mut req_s = req_p.clone();
        req_s["stream"] = json!(true);
        let (st_s, raw_s) = post_json(&app, "/v1/completions", &req_s).await;
        assert_eq!(st_s, StatusCode::OK, "{raw_s}");
        let chunks = parse_sse(&raw_s);
        let mut s_text = String::new();
        let mut s_tokens = Vec::new();
        let mut s_tlps = Vec::new();
        let mut s_tops = Vec::new();
        let mut s_offs = Vec::new();
        for c in &chunks {
            let ch = &c["choices"][0];
            if let Some(t) = ch["text"].as_str() {
                s_text.push_str(t);
            }
            if let Some(lp) = ch["logprobs"].as_object() {
                s_tokens.extend(lp["tokens"].as_array().unwrap().iter().cloned());
                s_tlps.extend(lp["token_logprobs"].as_array().unwrap().iter().cloned());
                s_tops.extend(lp["top_logprobs"].as_array().unwrap().iter().cloned());
                s_offs.extend(lp["text_offset"].as_array().unwrap().iter().cloned());
            }
        }
        assert_eq!(s_text, "Hi");
        assert_eq!(
            json!({
                "tokens": s_tokens,
                "token_logprobs": s_tlps,
                "top_logprobs": s_tops,
                "text_offset": s_offs,
            }),
            *lp_p
        );

        // 3. `logprobs: 0` emits empty top_logprobs maps alongside tokens/token_logprobs/text_offset.
        let (st_0, raw_0) = post_json(
            &app,
            "/v1/completions",
            &json!({"prompt": "lp-cmpl", "temperature": 0.0, "stop": ["XY"], "logprobs": 0}),
        )
        .await;
        assert_eq!(st_0, StatusCode::OK, "{raw_0}");
        let v_0: Value = serde_json::from_str(&raw_0).unwrap();
        assert_eq!(v_0["choices"][0]["logprobs"]["tokens"], json!(["H", "i"]));
        assert_eq!(
            v_0["choices"][0]["logprobs"]["top_logprobs"],
            json!([{}, {}])
        );
    }

    #[tokio::test]
    async fn http_chat_logprobs_with_forced_cues_and_validation_errors() {
        let tok = Tokenizer::from_file(pack().join("tokenizer.json")).unwrap();
        let table = chat::detok::ByteTable::from_tokenizer(&tok);
        let find_byte = |b: u8| -> u32 {
            (0..table.defined_vocab())
                .find(|&id| table.get(id) == Some(&[b]))
                .unwrap()
        };
        let b_r = find_byte(b'r');
        let b_q = find_byte(b'q');
        let b_a = find_byte(b'A');
        let id_of = |s: &str| tok.token_to_id(s).unwrap();
        let t_model = id_of("<|message_model|>");
        let t_think = id_of("<|content_thinking|>");
        let t_end_msg = id_of("<|end_message|>");
        let t_end_samp = id_of("<|content_model_end_sampling|>");

        // Open thinking, emit 70 'r' tokens (budget=64 triggers Stage 1/2 forced cues + Stage 3 close),
        // then emit 'A' answer + end.
        let mut rows = vec![vec![(t_model, 10.0)], vec![(t_think, 10.0)]];
        for _ in 0..70 {
            rows.push(vec![(b_r, 4.0), (b_q, 2.0), (b_a, 0.0)]);
        }
        rows.push(vec![(b_a, 5.0), (b_r, 1.0), (b_q, 0.0)]);
        rows.push(vec![(t_end_msg, 10.0)]);
        rows.push(vec![(t_end_samp, 10.0)]);

        let spec = ScriptSpec {
            vocab: 200_058,
            rules: vec![ScriptRule {
                when: "lp-forced".into(),
                emit: None,
                rows: Some(rows),
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            }],
            ..ScriptSpec::default()
        };
        let app = build_app(spec);

        let req_plain = json!({
            "messages": [{"role": "user", "content": "lp-forced"}],
            "temperature": 0.0,
            "thinking_budget": 64,
            "logprobs": true,
            "top_logprobs": 2,
        });
        let (st_p, raw_p) = post_json(&app, "/v1/chat/completions", &req_plain).await;
        assert_eq!(st_p, StatusCode::OK, "{raw_p}");
        let v_p: Value = serde_json::from_str(&raw_p).unwrap();
        let r_text = v_p["choices"][0]["message"]["reasoning_content"]
            .as_str()
            .unwrap();
        assert!(
            r_text.contains("~60% of reasoning budget")
                || r_text.contains("~85% of reasoning budget"),
            "expected forced thinking cues in reasoning_content: {r_text}"
        );
        let r_lps = v_p["choices"][0]["logprobs"]["reasoning_content"]
            .as_array()
            .unwrap();
        // Every reasoning logprob entry must be a freely chosen 'r' token (zero fabricated cue tokens!).
        assert!(!r_lps.is_empty());
        assert!(
            r_lps.iter().all(|e| e["token"] == "r"),
            "forced cue tokens must not fabricate logprobs: {r_lps:?}"
        );

        let mut req_s = req_plain.clone();
        req_s["stream"] = json!(true);
        let (st_s, raw_s) = post_json(&app, "/v1/chat/completions", &req_s).await;
        assert_eq!(st_s, StatusCode::OK, "{raw_s}");
        let mut s_r_lps = Vec::new();
        let mut s_c_lps = Vec::new();
        for c in parse_sse(&raw_s) {
            if let Some(arr) = c["choices"][0]["logprobs"]["reasoning_content"].as_array() {
                s_r_lps.extend(arr.iter().cloned());
            }
            if let Some(arr) = c["choices"][0]["logprobs"]["content"].as_array() {
                s_c_lps.extend(arr.iter().cloned());
            }
        }
        assert_eq!(
            Value::Array(s_r_lps),
            v_p["choices"][0]["logprobs"]["reasoning_content"]
        );
        assert_eq!(
            Value::Array(s_c_lps),
            v_p["choices"][0]["logprobs"]["content"]
        );

        // Validation error checks over HTTP.
        for (path, body) in [
            (
                "/v1/chat/completions",
                json!({"messages": [{"role": "user", "content": "hi"}], "top_logprobs": 5}),
            ),
            (
                "/v1/chat/completions",
                json!({"messages": [{"role": "user", "content": "hi"}], "logprobs": true, "top_logprobs": 21}),
            ),
            ("/v1/completions", json!({"prompt": "hi", "logprobs": 6})),
            ("/v1/completions", json!({"prompt": "hi", "logprobs": true})),
        ] {
            let (st, raw) = post_json(&app, path, &body).await;
            assert_eq!(st, StatusCode::BAD_REQUEST, "{path} {body} -> {raw}");
            let v: Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(v["error"]["code"], "invalid_value", "{raw}");
        }
    }
}

#[cfg(target_os = "macos")]
mod dflash2_toy_logprobs {
    use super::modelkit::{B, Kind, fresh_cx, ids, tiny};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use chat::sampler::Sampler;
    use chat::types::{Event, Finish, Next, Params, RawTokenLogprob};
    use dflash::config::{Pin, admit_config};
    use dflash::testkit::tiny::{config_json, random_tensors};
    use dflash::{DeviceWeights, GpuDrafter, Kit as DfKit};
    use gpu_rt::Elem;
    use model_inkling2::Model;
    use model_inkling2::ckpt::Policy;
    use model_inkling2::taps::target_facts;
    use serve::engine_thread::EngineHandle;
    use serve::inkling_core::InklingCore;
    use serve::metrics::Metrics;
    use serve::sched::{JobRequest, SchedConfig};
    use serve::seam::{Core, CoreError};
    use serve::turn::{OutputMachine, SamplerChooser, TurnEvent};

    const CTX: u64 = 128;
    const SMALL: Policy = Policy { grid: 4, keep: 4 };

    fn tiny_drafter_for(m: &Model<B>, seed: u64) -> Arc<GpuDrafter<B>> {
        let nv = m.visits.len() as u32;
        let tap_ids = vec![1, 5, 11, nv];
        let mask_id = (m.cfg.unpadded_vocab - 2) as u32;
        let facts = target_facts(&m.cfg, tap_ids, mask_id);
        let pin = Pin {
            name: "tiny-inkling-dflash2-lp",
            num_layers: 2,
            heads: 4,
            kv_heads: 2,
            head_dim: 16,
            intermediate: 96,
            sliding_window: 16,
            rope_theta: 10_000.0,
            rms_eps: 1e-6,
            block_size: 8,
            conv_group: 16,
            selector_rank: 8,
            selector_top_k: 4,
        };
        let cfg_bytes = serde_json::to_vec(&config_json(&pin, &facts)).unwrap();
        let cfg = admit_config(&cfg_bytes, &pin, &facts).expect("admit tiny drafter");
        let bits: HashMap<String, Vec<u16>> = random_tensors(&cfg, seed)
            .into_iter()
            .map(|(n, _, b)| (n, b))
            .collect();
        let w = DeviceWeights::from_bits(m.cx.backend().as_ref(), &cfg, |name| bits[name].clone())
            .expect("upload tiny drafter");
        let kit = DfKit::new(Arc::clone(&m.cx.ops));
        Arc::new(GpuDrafter::new(kit, cfg, w))
    }

    struct RawCaptureOutput {
        ids: Arc<Mutex<Vec<u32>>>,
        ended: bool,
        count: u64,
    }

    impl OutputMachine for RawCaptureOutput {
        fn next(&self) -> Next {
            if self.ended { Next::End } else { Next::Free }
        }
        fn push(&mut self, id: u32) -> Vec<Event> {
            self.ids.lock().unwrap().push(id);
            self.count += 1;
            vec![Event::Content(format!("{id},"))]
        }
        fn finish(&mut self, why: Finish) -> Vec<Event> {
            self.ended = true;
            vec![Event::End(why)]
        }
        fn completion_tokens(&self) -> u64 {
            self.count
        }
        fn reasoning_tokens(&self) -> u64 {
            0
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_one(
        handle: &EngineHandle,
        prompt: Vec<u32>,
        budget: u32,
        params: Params,
        seed_root: u64,
        lossless_spec: bool,
        vocab: u32,
        enable_drafter: bool,
    ) -> (Vec<u32>, Vec<RawTokenLogprob>, u64) {
        let ids_out = Arc::new(Mutex::new(Vec::new()));
        let chooser = SamplerChooser::new(
            Sampler::new(params, seed_root, vocab, vec![]).with_lossless_spec(lossless_spec),
        )
        .with_logprobs(true, 5);
        let mut grant = handle
            .scheduler()
            .submit(JobRequest {
                id: "dflash-lp".into(),
                prompt,
                media: Vec::new(),
                budget,
                chooser: Box::new(chooser),
                output: Box::new(RawCaptureOutput {
                    ids: Arc::clone(&ids_out),
                    ended: false,
                    count: 0,
                }),
                enable_drafter,
                collect_confidence: false,
            })
            .await
            .expect("grant");
        let mut lps = Vec::new();
        let mut draft_n = 0u64;
        while let Some(ev) = grant.recv().await {
            match ev {
                TurnEvent::OutputLogprobs { logprobs, .. } => lps.extend(logprobs),
                TurnEvent::Output(_) => {}
                TurnEvent::Done { timings, .. } => {
                    draft_n = timings.draft_n;
                    grant.disarm();
                    break;
                }
                TurnEvent::Error(e) => panic!("engine error: {e}"),
            }
        }
        let ids = ids_out.lock().unwrap().clone();
        (ids, lps, draft_n)
    }

    fn assert_lps_close(a: &[RawTokenLogprob], b: &[RawTokenLogprob], tol: f32, label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: logprob count mismatch");
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.id, y.id, "{label}: token id mismatch at pos {i}");
            let d = (x.logprob - y.logprob).abs();
            assert!(
                d <= tol,
                "{label}: pos {i} chosen logprob diff {d} > {tol} ({} vs {})",
                x.logprob,
                y.logprob
            );
            assert_eq!(
                x.top_logprobs.len(),
                y.top_logprobs.len(),
                "{label}: pos {i} top_logprobs len mismatch"
            );
            for (j, (tx, ty)) in x.top_logprobs.iter().zip(y.top_logprobs.iter()).enumerate() {
                assert_eq!(tx.0, ty.0, "{label}: pos {i} top[{j}] id mismatch");
                let td = (tx.1 - ty.1).abs();
                assert!(
                    td <= tol,
                    "{label}: pos {i} top[{j}] logprob diff {td} > {tol} ({} vs {})",
                    tx.1,
                    ty.1
                );
            }
        }
    }

    #[tokio::test]
    async fn toy_pack_dflash2_speculative_vs_plain_logprobs_and_lossless_parity() {
        let t = tiny(Kind::Plain);
        let vocab = t.cfg.unpadded_vocab as u32;
        let prompt = ids(701, 10, t.cfg.unpadded_vocab);
        let budget = 16u32;

        let metrics = Arc::new(Metrics::new(CTX, 1));
        let handle = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), Elem::BF16);
                let drafter = tiny_drafter_for(&m, 99);
                let v = t.cfg.unpadded_vocab as u32;
                let core = InklingCore::with_drafter(m, CTX, 1, v, vec![v - 1], SMALL, drafter)
                    .map_err(|e| CoreError::Backend(e.to_string()))?
                    .with_always_draft();
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::clone(&metrics),
        )
        .unwrap();

        // 1. Greedy (`T = 0.0`): drafted == plain in tokens AND logprobs (`<= 1e-5`).
        let greedy = Params {
            temperature: 0.0,
            ..Params::default()
        };
        let (g_spec_ids, g_spec_lps, g_draft_n) = run_one(
            &handle,
            prompt.clone(),
            budget,
            greedy.clone(),
            1,
            false,
            vocab,
            true,
        )
        .await;
        let (g_plain_ids, g_plain_lps, g_plain_draft_n) = run_one(
            &handle,
            prompt.clone(),
            budget,
            greedy,
            1,
            false,
            vocab,
            false,
        )
        .await;
        assert!(g_draft_n > 0, "expected DFlash2 drafting active");
        assert_eq!(g_plain_draft_n, 0);
        assert_eq!(g_spec_ids, g_plain_ids, "greedy drafted == plain tokens");
        assert_lps_close(&g_spec_lps, &g_plain_lps, 1e-5, "greedy dflash2 vs plain");

        // 2. Seeded stochastic (`T = 1.0, top_p = 0.95, seed = 42`): drafted == plain in tokens AND logprobs (`<= 1e-5`).
        let seeded = Params {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 0,
            seed: Some(42),
            ..Params::default()
        };
        let (s_spec_ids, s_spec_lps, s_draft_n) = run_one(
            &handle,
            prompt.clone(),
            budget,
            seeded.clone(),
            42,
            false,
            vocab,
            true,
        )
        .await;
        let (s_plain_ids, s_plain_lps, s_plain_draft_n) = run_one(
            &handle,
            prompt.clone(),
            budget,
            seeded,
            42,
            false,
            vocab,
            false,
        )
        .await;
        assert!(s_draft_n > 0, "expected seeded DFlash2 drafting active");
        assert_eq!(s_plain_draft_n, 0);
        assert_eq!(
            s_spec_ids, s_plain_ids,
            "seeded stochastic drafted == plain"
        );
        assert_lps_close(&s_spec_lps, &s_plain_lps, 1e-5, "seeded dflash2 vs plain");

        // 3. Unseeded lossless W4 DFlash2 (`lossless_spec = true`, `T = 1.0, top_p = 0.95`):
        //    verify every emitted token's logprob + top_logprobs matches exact FP64 log_softmax
        //    from an independent plain forward pass over the generated sequence!
        let lossless_params = Params {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 0,
            seed: None,
            ..Params::default()
        };
        let (l_ids, l_lps, l_draft_n) = run_one(
            &handle,
            prompt.clone(),
            budget,
            lossless_params.clone(),
            0xBEEF_CAFE,
            true,
            vocab,
            true,
        )
        .await;
        assert!(l_draft_n > 0, "expected lossless DFlash2 drafting active");
        assert_eq!(l_ids.len(), budget as usize);
        assert_eq!(l_lps.len(), budget as usize);

        // Independent exact FP64 reference forward pass on the exact generated prefix!
        let m_ref = t.model(fresh_cx(), Elem::BF16);
        let mut slot = m_ref.new_slot(CTX as u32).unwrap();
        let ref_sampler = Sampler::new(lossless_params, 1, vocab, vec![]);
        let mut row_view = m_ref
            .prefill(
                &mut slot,
                &model_inkling2::Input {
                    ids: &prompt,
                    patches: &[],
                },
                model_inkling2::Logits::Last,
                None,
            )
            .unwrap()
            .unwrap();
        let mut ref_lps = Vec::with_capacity(l_ids.len());
        for (idx, &tok) in l_ids.iter().enumerate() {
            let logits = m_ref.read(&row_view).unwrap();
            ref_lps.push(ref_sampler.logprob_from_logits(tok, &logits, 5));
            if idx + 1 < l_ids.len() {
                row_view = m_ref.decode(&mut slot, &[tok]).unwrap();
            }
        }
        assert_lps_close(&l_lps, &ref_lps, 2e-5, "lossless W4 dflash2 vs FP64 oracle");

        drop(handle);
    }
}
