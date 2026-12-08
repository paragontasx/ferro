#![cfg(feature = "script-engine")]
//! Integration tests for `Slot`, `Turn`, `Scheduler`, `EngineHandle`, and `ScriptCore`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chat::sampler::Sampler;
use chat::types::{Event, Finish, Next, Params};
use serve::engine_thread::EngineHandle;
use serve::metrics::Metrics;
use serve::sched::{JobRequest, SchedConfig, SlotGrant};
use serve::script_core::{ScriptCore, ScriptRule, ScriptSpec};
use serve::seam::{Chooser, Core, CoreError, CoreInfo, Keep, Row, Run, Step};
use serve::turn::{OutputMachine, SamplerChooser, TurnEvent, TurnTimings};
use tokenizers::Tokenizer;

const EOS_END_SAMPLING: u32 = 200_006;

fn script_pack_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/packs/script")
}

fn load_toy_tokenizer() -> Tokenizer {
    Tokenizer::from_file(script_pack_dir().join("tokenizer.json")).expect("load toy tokenizer")
}

fn greedy_chooser(defined_vocab: u32) -> Box<dyn Chooser + Send> {
    let params = Params {
        temperature: 0.0,
        ..Params::default()
    };
    Box::new(SamplerChooser::new(Sampler::new(
        params,
        0,
        defined_vocab,
        Vec::new(),
    )))
}

/// Lightweight byte-decoding `OutputMachine` for scheduler tests (T6 runs in parallel).
///
/// Treats `stop_ids` as end-of-turn (not counted in `completion_tokens`, §6.4),
/// optionally enforces a single `stop_string`, and optionally forces a prefix of
/// token ids before switching to `Next::Free`.
struct TestOutput {
    tokenizer: Tokenizer,
    stop_ids: Vec<u32>,
    stop_string: Option<String>,
    forced_queue: Vec<u32>,
    forced_cursor: usize,
    pending: String,
    pushed_ids: Vec<u32>,
    completion_tokens: u64,
    ended: bool,
    emitted_end: bool,
}

impl TestOutput {
    fn new(tokenizer: Tokenizer) -> Self {
        Self {
            tokenizer,
            stop_ids: vec![EOS_END_SAMPLING],
            stop_string: None,
            forced_queue: Vec::new(),
            forced_cursor: 0,
            pending: String::new(),
            pushed_ids: Vec::new(),
            completion_tokens: 0,
            ended: false,
            emitted_end: false,
        }
    }

    fn with_stop_string(mut self, stop: impl Into<String>) -> Self {
        self.stop_string = Some(stop.into());
        self
    }

    fn with_forced(mut self, ids: Vec<u32>) -> Self {
        self.forced_queue = ids;
        self
    }

    fn with_stop_ids(mut self, ids: Vec<u32>) -> Self {
        self.stop_ids = ids;
        self
    }
}

impl OutputMachine for TestOutput {
    fn next(&self) -> Next {
        if self.ended {
            return Next::End;
        }
        if let Some(&id) = self.forced_queue.get(self.forced_cursor) {
            return Next::Force(id);
        }
        Next::Free
    }

    fn push(&mut self, id: u32) -> Vec<Event> {
        if self.ended {
            return Vec::new();
        }
        if self.forced_queue.get(self.forced_cursor) == Some(&id) {
            self.forced_cursor += 1;
        }
        self.pushed_ids.push(id);

        if self.stop_ids.contains(&id) {
            self.ended = true;
            let mut events = Vec::new();
            if !self.pending.is_empty() {
                events.push(Event::Content(std::mem::take(&mut self.pending)));
            }
            self.emitted_end = true;
            events.push(Event::End(Finish::Stop));
            return events;
        }

        self.completion_tokens += 1;
        let piece = self.tokenizer.decode(&[id], false).unwrap_or_default();

        if let Some(ref stop) = self.stop_string {
            self.pending.push_str(&piece);
            if let Some(idx) = self.pending.find(stop.as_str()) {
                let before = self.pending[..idx].to_owned();
                self.pending.clear();
                self.ended = true;
                self.emitted_end = true;
                let mut events = Vec::new();
                if !before.is_empty() {
                    events.push(Event::Content(before));
                }
                events.push(Event::End(Finish::Stop));
                return events;
            }
            // Hold back a potential partial suffix of `stop`.
            let keep = (stop.len().saturating_sub(1)).min(self.pending.len());
            let mut split = self.pending.len() - keep;
            while split > 0 && !self.pending.is_char_boundary(split) {
                split -= 1;
            }
            if split > 0 {
                let emit = self.pending[..split].to_owned();
                self.pending.drain(..split);
                return vec![Event::Content(emit)];
            }
            Vec::new()
        } else if piece.is_empty() {
            Vec::new()
        } else {
            vec![Event::Content(piece)]
        }
    }

    fn finish(&mut self, finish: Finish) -> Vec<Event> {
        self.ended = true;
        if self.emitted_end {
            return Vec::new();
        }
        self.emitted_end = true;
        let mut events = Vec::new();
        if !self.pending.is_empty() {
            events.push(Event::Content(std::mem::take(&mut self.pending)));
        }
        events.push(Event::End(finish));
        events
    }

    fn completion_tokens(&self) -> u64 {
        self.completion_tokens
    }

    fn reasoning_tokens(&self) -> u64 {
        0
    }

    fn ended(&self) -> bool {
        self.ended
    }
}

/// Output machine that also mirrors pushed token ids to a shared log for assertions.
struct RecordingOutput {
    inner: TestOutput,
    pushed: Arc<Mutex<Vec<u32>>>,
}

impl RecordingOutput {
    fn new(inner: TestOutput, pushed: Arc<Mutex<Vec<u32>>>) -> Self {
        Self { inner, pushed }
    }
}

impl OutputMachine for RecordingOutput {
    fn next(&self) -> Next {
        self.inner.next()
    }

    fn push(&mut self, id: u32) -> Vec<Event> {
        self.pushed.lock().unwrap().push(id);
        self.inner.push(id)
    }

    fn finish(&mut self, finish: Finish) -> Vec<Event> {
        self.inner.finish(finish)
    }

    fn completion_tokens(&self) -> u64 {
        self.inner.completion_tokens()
    }

    fn reasoning_tokens(&self) -> u64 {
        self.inner.reasoning_tokens()
    }

    fn ended(&self) -> bool {
        self.inner.ended()
    }
}

/// Collect all text events and final outcome from a `SlotGrant`.
async fn collect_turn(
    mut grant: SlotGrant,
) -> Result<(String, Finish, TurnTimings), chat::types::ApiError> {
    let mut text = String::new();
    while let Some(ev) = grant.recv().await {
        match ev {
            TurnEvent::Output(Event::Content(s))
            | TurnEvent::OutputLogprobs {
                event: Event::Content(s),
                ..
            } => text.push_str(&s),
            TurnEvent::Output(Event::Reasoning(s))
            | TurnEvent::OutputLogprobs {
                event: Event::Reasoning(s),
                ..
            } => text.push_str(&s),
            TurnEvent::Output(_) | TurnEvent::OutputLogprobs { .. } => {}
            TurnEvent::Done { finish, timings } => {
                grant.disarm();
                return Ok((text, finish, timings));
            }
            TurnEvent::Error(err) => {
                grant.disarm();
                return Err(err);
            }
        }
    }
    panic!("turn event channel closed without Done or Error");
}

/// Wrapper around any `Core` that records `begin` and `decode` slot indices.
struct TracingCore<C> {
    inner: C,
    begins: Arc<Mutex<Vec<String>>>,
    decode_slots: Arc<Mutex<Vec<usize>>>,
    tokenizer: Tokenizer,
}

impl<C: Core> Core for TracingCore<C> {
    fn info(&self) -> CoreInfo {
        self.inner.info()
    }

    fn begin(&mut self, slot: usize, prompt: &[u32]) -> Result<usize, CoreError> {
        let decoded = self.tokenizer.decode(prompt, false).unwrap_or_default();
        self.begins.lock().unwrap().push(decoded);
        self.inner.begin(slot, prompt)
    }

    fn prefill(&mut self, slot: usize, ids: &[u32], last: bool) -> Result<(), CoreError> {
        self.inner.prefill(slot, ids, last)
    }

    fn decode(&mut self, slot: usize, step: Step<'_>) -> Result<Run, CoreError> {
        self.decode_slots.lock().unwrap().push(slot);
        self.inner.decode(slot, step)
    }

    fn end(&mut self, slot: usize, keep: Keep) -> Result<(), CoreError> {
        self.inner.end(slot, keep)
    }

    fn held(&self, slot: usize) -> u64 {
        self.inner.held(slot)
    }
}

fn encode_prompt(tok: &Tokenizer, text: &str) -> Vec<u32> {
    tok.encode(text, false).expect("encode").get_ids().to_vec()
}

fn make_job(
    id: &str,
    tok: &Tokenizer,
    prompt_text: &str,
    budget: u32,
    output: Box<dyn OutputMachine>,
) -> JobRequest {
    JobRequest {
        id: id.to_owned(),
        prompt: encode_prompt(tok, prompt_text),
        media: Vec::new(),
        budget,
        chooser: greedy_chooser(200_058),
        output,
        enable_drafter: true,
        collect_confidence: false,
    }
}

async fn wait_until<F>(timeout: Duration, mut pred: F)
where
    F: FnMut() -> bool,
{
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pred() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(pred(), "condition not met within {timeout:?}");
}

// ---------------------------------------------------------------------------
// 1. one_slot_runs_jobs_in_arrival_order
// ---------------------------------------------------------------------------
#[tokio::test]
async fn one_slot_runs_jobs_in_arrival_order() {
    let tok = load_toy_tokenizer();
    let spec = ScriptSpec {
        vocab: 200_058,
        default: "DEFAULT<|content_model_end_sampling|>".into(),
        rules: vec![
            ScriptRule {
                when: "JOB0".into(),
                emit: Some("ZERO<|content_model_end_sampling|>".into()),
                rows: None,
                ms_per_token: Some(15),
                fail_at: None,
                panic_at: None,
            },
            ScriptRule {
                when: "JOB1".into(),
                emit: Some("ONE<|content_model_end_sampling|>".into()),
                rows: None,
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            },
            ScriptRule {
                when: "JOB2".into(),
                emit: Some("TWO<|content_model_end_sampling|>".into()),
                rows: None,
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            },
            ScriptRule {
                when: "JOB3".into(),
                emit: Some("THREE<|content_model_end_sampling|>".into()),
                rows: None,
                ms_per_token: None,
                fail_at: None,
                panic_at: None,
            },
        ],
        ..ScriptSpec::default()
    };

    let core = ScriptCore::from_spec(spec, tok.clone(), vec![EOS_END_SAMPLING], 1024, 1);
    let begins = Arc::new(Mutex::new(Vec::new()));
    let decode_slots = Arc::new(Mutex::new(Vec::new()));
    let traced = TracingCore {
        inner: core,
        begins: Arc::clone(&begins),
        decode_slots: Arc::clone(&decode_slots),
        tokenizer: tok.clone(),
    };

    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 1, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core(traced, SchedConfig::default(), metrics.clone());
    let sched = handle.scheduler();

    // Job 0 takes slot 0 and runs slowly so Jobs 1..=3 queue up behind it in order.
    let grant0 = sched
        .submit(make_job(
            "j0",
            &tok,
            "JOB0",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("job0 granted");
    assert_eq!(grant0.slot_id(), 0);

    // Enqueue Jobs 1, 2, 3 sequentially so arrival order is strictly determined.
    let mut tasks = Vec::new();
    for (i, label) in [(1, "JOB1"), (2, "JOB2"), (3, "JOB3")] {
        let s = sched.clone();
        let t = tok.clone();
        let expected_waiting = i as u64;
        let m = metrics.clone();
        tasks.push(tokio::spawn(async move {
            let g = s
                .submit(make_job(
                    &format!("j{i}"),
                    &t,
                    label,
                    64,
                    Box::new(TestOutput::new(t.clone())),
                ))
                .await
                .expect("queued job granted");
            collect_turn(g).await.expect("queued job finished")
        }));
        wait_until(Duration::from_secs(2), || {
            m.snapshot().num_requests_waiting >= expected_waiting
        })
        .await;
    }

    let (text0, finish0, _) = collect_turn(grant0).await.expect("job0 done");
    assert_eq!(text0, "ZERO");
    assert_eq!(finish0, Finish::Stop);

    let mut texts = Vec::new();
    for task in tasks {
        let (txt, fin, _) = task.await.expect("join");
        assert_eq!(fin, Finish::Stop);
        texts.push(txt);
    }
    assert_eq!(texts, vec!["ONE", "TWO", "THREE"]);

    let order = begins.lock().unwrap().clone();
    assert_eq!(order, vec!["JOB0", "JOB1", "JOB2", "JOB3"]);

    handle.shutdown_and_join();
}

// ---------------------------------------------------------------------------
// 2. two_slots_advance_round_robin
// ---------------------------------------------------------------------------
#[tokio::test]
async fn two_slots_advance_round_robin() {
    let tok = load_toy_tokenizer();
    let spec = ScriptSpec {
        vocab: 200_058,
        default: "ABCDEF<|content_model_end_sampling|>".into(),
        rules: vec![
            ScriptRule {
                when: "SLOT_A".into(),
                emit: Some("AAAAAA<|content_model_end_sampling|>".into()),
                rows: None,
                ms_per_token: Some(5),
                fail_at: None,
                panic_at: None,
            },
            ScriptRule {
                when: "SLOT_B".into(),
                emit: Some("BBBBBB<|content_model_end_sampling|>".into()),
                rows: None,
                ms_per_token: Some(5),
                fail_at: None,
                panic_at: None,
            },
        ],
        prefill_ms_per_chunk: 25,
        ..ScriptSpec::default()
    };

    let core = ScriptCore::from_spec(spec, tok.clone(), vec![EOS_END_SAMPLING], 1024, 2);
    let begins = Arc::new(Mutex::new(Vec::new()));
    let decode_slots = Arc::new(Mutex::new(Vec::new()));
    let traced = TracingCore {
        inner: core,
        begins: Arc::clone(&begins),
        decode_slots: Arc::clone(&decode_slots),
        tokenizer: tok.clone(),
    };

    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 2, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core(traced, SchedConfig::default(), metrics);
    let sched = handle.scheduler();

    let s1 = sched.clone();
    let s2 = sched.clone();
    let t1 = tok.clone();
    let t2 = tok.clone();

    let (g1, g2) = tokio::join!(
        async move {
            s1.submit(make_job(
                "a",
                &t1,
                "SLOT_A",
                64,
                Box::new(TestOutput::new(t1.clone())),
            ))
            .await
            .expect("slot a")
        },
        async move {
            s2.submit(make_job(
                "b",
                &t2,
                "SLOT_B",
                64,
                Box::new(TestOutput::new(t2.clone())),
            ))
            .await
            .expect("slot b")
        },
    );

    assert_ne!(
        g1.slot_id(),
        g2.slot_id(),
        "jobs must occupy distinct slots"
    );

    let (r1, r2) = tokio::join!(collect_turn(g1), collect_turn(g2));
    let (txt1, fin1, _) = r1.expect("a ok");
    let (txt2, fin2, _) = r2.expect("b ok");
    assert_eq!(txt1, "AAAAAA");
    assert_eq!(fin1, Finish::Stop);
    assert_eq!(txt2, "BBBBBB");
    assert_eq!(fin2, Finish::Stop);

    // Every tick advances busy slots in slot order (0 then 1), so once both slots are
    // decoding they strictly alternate 0, 1, 0, 1, ...
    let trace = decode_slots.lock().unwrap().clone();
    assert_eq!(trace.len(), 14, "7 decode steps per slot (6 chars + EOS)");
    let alternating_transitions = trace.windows(2).filter(|w| w[0] != w[1]).count();
    assert!(
        alternating_transitions >= 10,
        "expected round-robin alternation between slots 0 and 1, got trace: {trace:?}"
    );
    // Whenever both slots are active in the middle of the run, slot 0 precedes slot 1.
    let mid = &trace[2..12];
    for pair in mid.as_chunks::<2>().0 {
        assert_ne!(pair[0], pair[1], "expected strict alternation in {trace:?}");
    }

    handle.shutdown_and_join();
}

// ---------------------------------------------------------------------------
// 3. queue_full_is_refused_at_depth
// ---------------------------------------------------------------------------
#[tokio::test]
async fn queue_full_is_refused_at_depth() {
    let tok = load_toy_tokenizer();
    let core = ScriptCore::from_pack_dir(&script_pack_dir(), 1024, 1).expect("load script pack");
    let config = SchedConfig {
        queue_depth: 2,
        queue_wait: Duration::from_secs(10),
        drain_timeout: Duration::from_secs(2),
    };
    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 1, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core(core, config, metrics.clone());
    let sched = handle.scheduler();

    // Occupy slot 0 with a slow request.
    let grant0 = sched
        .submit(make_job(
            "slow0",
            &tok,
            "@@slow@@",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("slot 0 granted");

    // Fill the waiting queue to depth 2.
    let mut waiting_tasks = Vec::new();
    for i in 1..=2 {
        let s = sched.clone();
        let t = tok.clone();
        waiting_tasks.push(tokio::spawn(async move {
            let g = s
                .submit(make_job(
                    &format!("w{i}"),
                    &t,
                    "plain",
                    64,
                    Box::new(TestOutput::new(t.clone())),
                ))
                .await
                .expect("waiting job eventually granted");
            collect_turn(g).await.expect("waiting job succeeds")
        }));
    }

    wait_until(Duration::from_secs(2), || {
        metrics.snapshot().num_requests_waiting == 2
    })
    .await;

    // 3rd waiting job must be refused immediately with 429 queue_full.
    let err = sched
        .submit(make_job(
            "overflow",
            &tok,
            "plain",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .err()
        .expect("must reject with queue_full");
    assert_eq!(err.status, 429);
    assert_eq!(err.code, "queue_full");
    assert_eq!(err.retry_after, Some(1));
    assert_eq!(metrics.snapshot().request_rejected_total, 1);

    // Cancel slot 0 so queued jobs run and finish cleanly.
    drop(grant0);
    for task in waiting_tasks {
        let (txt, fin, _) = task.await.expect("join");
        assert_eq!(fin, Finish::Stop);
        assert!(txt.contains("437"));
    }

    handle.shutdown_and_join();
}

// ---------------------------------------------------------------------------
// 4. a_waiting_job_times_out
// ---------------------------------------------------------------------------
#[tokio::test]
async fn a_waiting_job_times_out() {
    let tok = load_toy_tokenizer();
    let core = ScriptCore::from_pack_dir(&script_pack_dir(), 1024, 1).expect("load script pack");
    let config = SchedConfig {
        queue_depth: 2,
        queue_wait: Duration::from_millis(120),
        drain_timeout: Duration::from_secs(2),
    };
    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 1, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core(core, config, metrics.clone());
    let sched = handle.scheduler();

    // Occupy slot 0 for ~2 seconds (`@@slow@@` is ~40 tokens * 50ms).
    let grant0 = sched
        .submit(make_job(
            "blocker",
            &tok,
            "@@slow@@",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("slot 0 granted");

    let start = Instant::now();
    let err = sched
        .submit(make_job(
            "waiter",
            &tok,
            "plain",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .err()
        .expect("waiting job must time out");
    let elapsed = start.elapsed();

    assert_eq!(err.status, 503);
    assert_eq!(err.code, "queue_timeout");
    assert_eq!(err.retry_after, Some(5));
    assert!(
        elapsed >= Duration::from_millis(100) && elapsed < Duration::from_secs(1),
        "unexpected timeout duration: {elapsed:?}"
    );

    let snap = metrics.snapshot();
    assert_eq!(snap.request_rejected_total, 1);
    assert_eq!(snap.num_requests_waiting, 0);

    drop(grant0);
    handle.shutdown_and_join();
}

// ---------------------------------------------------------------------------
// 5. cancel_while_waiting_and_while_running_frees_the_slot
// ---------------------------------------------------------------------------
#[tokio::test]
async fn cancel_while_waiting_and_while_running_frees_the_slot() {
    let tok = load_toy_tokenizer();
    let core = ScriptCore::from_pack_dir(&script_pack_dir(), 1024, 1).expect("load script pack");
    let config = SchedConfig {
        queue_depth: 4,
        queue_wait: Duration::from_secs(10),
        drain_timeout: Duration::from_secs(2),
    };
    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 1, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core(core, config, metrics.clone());
    let sched = handle.scheduler();

    // Start a slow request on slot 0.
    let mut grant0 = sched
        .submit(make_job(
            "running",
            &tok,
            "@@slow@@",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("running granted");

    // Wait for at least one token so we know slot 0 is actively decoding.
    let first_ev = grant0.recv().await;
    assert!(matches!(first_ev, Some(TurnEvent::Output(_))));

    // Queue a second request, then cancel it while waiting by aborting its future.
    let s_wait = sched.clone();
    let t_wait = tok.clone();
    let waiting_task = tokio::spawn(async move {
        let _ = s_wait
            .submit(make_job(
                "waiter",
                &t_wait,
                "plain",
                64,
                Box::new(TestOutput::new(t_wait.clone())),
            ))
            .await;
    });

    wait_until(Duration::from_secs(2), || {
        metrics.snapshot().num_requests_waiting == 1
    })
    .await;

    waiting_task.abort();
    let _ = waiting_task.await;

    wait_until(Duration::from_secs(2), || {
        let snap = metrics.snapshot();
        snap.num_requests_waiting == 0 && snap.request_cancelled_total == 1
    })
    .await;

    // Now cancel the running request by dropping its SlotGrant.
    drop(grant0);

    wait_until(Duration::from_secs(2), || {
        let snap = metrics.snapshot();
        snap.num_requests_running == 0
            && snap.kv_tokens_held == 0
            && snap.request_cancelled_total == 2
    })
    .await;

    // Verify the slot is completely free and usable by the next job.
    let grant_next = sched
        .submit(make_job(
            "after_cancel",
            &tok,
            "plain",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("next job granted");
    assert_eq!(grant_next.slot_id(), 0);
    let (txt, fin, _) = collect_turn(grant_next).await.expect("next job ok");
    assert_eq!(fin, Finish::Stop);
    assert!(txt.contains("437"));

    handle.shutdown_and_join();
}

// ---------------------------------------------------------------------------
// 6. a_stop_string_ends_the_turn_with_no_further_decode
// ---------------------------------------------------------------------------
#[tokio::test]
async fn a_stop_string_ends_the_turn_with_no_further_decode() {
    let tok = load_toy_tokenizer();
    let spec = ScriptSpec {
        vocab: 200_058,
        default: "HelloSTOP_NEVER_DECODED_TAIL<|content_model_end_sampling|>".into(),
        ..ScriptSpec::default()
    };
    let core = ScriptCore::from_spec(spec, tok.clone(), vec![EOS_END_SAMPLING], 1024, 1);
    let decode_calls = core.decode_call_count();

    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 1, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core(core, SchedConfig::default(), metrics);
    let sched = handle.scheduler();

    let out = TestOutput::new(tok.clone()).with_stop_string("STOP");
    let grant = sched
        .submit(make_job("stop_test", &tok, "hi", 64, Box::new(out)))
        .await
        .expect("granted");

    let (txt, fin, timings) = collect_turn(grant).await.expect("ok");
    assert_eq!(txt, "Hello");
    assert_eq!(fin, Finish::Stop);

    // Toy tokenizer is 1 byte per token: "HelloSTOP" is 9 tokens.
    // The engine thread must NOT perform a 10th decode after the stop string matches.
    assert_eq!(decode_calls.load(Ordering::Relaxed), 9);
    assert_eq!(timings.predicted_n, 9);

    handle.shutdown_and_join();
}

// ---------------------------------------------------------------------------
// 7. a_run_of_three_tokens_stops_at_the_second
// ---------------------------------------------------------------------------
struct ThreeTokenRunCore {
    info: CoreInfo,
    held: Vec<u64>,
    decode_calls: Arc<AtomicU64>,
    run: Vec<u32>,
}

impl Core for ThreeTokenRunCore {
    fn info(&self) -> CoreInfo {
        self.info.clone()
    }

    fn begin(&mut self, slot: usize, _prompt: &[u32]) -> Result<usize, CoreError> {
        self.held[slot] = 0;
        Ok(0)
    }

    fn prefill(&mut self, slot: usize, ids: &[u32], _last: bool) -> Result<(), CoreError> {
        self.held[slot] += ids.len() as u64;
        Ok(())
    }

    fn decode(&mut self, slot: usize, _step: Step<'_>) -> Result<Run, CoreError> {
        self.decode_calls.fetch_add(1, Ordering::Relaxed);
        self.held[slot] += self.run.len() as u64;
        Ok(self.run.clone())
    }

    fn end(&mut self, slot: usize, _keep: Keep) -> Result<(), CoreError> {
        self.held[slot] = 0;
        Ok(())
    }

    fn held(&self, slot: usize) -> u64 {
        self.held[slot]
    }
}

#[tokio::test]
async fn a_run_of_three_tokens_stops_at_the_second() {
    let tok = load_toy_tokenizer();
    let decode_calls = Arc::new(AtomicU64::new(0));
    // Run of 3 tokens: 'A', EOS, 'Z'. Turn MUST stop at token 2 (EOS) and discard 'Z'.
    let core = ThreeTokenRunCore {
        info: CoreInfo {
            vocab_rows: 200_058,
            defined_vocab: 200_058,
            ctx_size: 1024,
            slots: 1,
            chunk: 2048,
            stop_ids: vec![EOS_END_SAMPLING],
        },
        held: vec![0],
        decode_calls: Arc::clone(&decode_calls),
        run: vec![u32::from(b'A'), EOS_END_SAMPLING, u32::from(b'Z')],
    };

    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 1, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core(core, SchedConfig::default(), metrics.clone());
    let sched = handle.scheduler();

    let pushed = Arc::new(Mutex::new(Vec::new()));
    let out = RecordingOutput::new(TestOutput::new(tok.clone()), Arc::clone(&pushed));

    let grant = sched
        .submit(make_job("run3", &tok, "prompt", 64, Box::new(out)))
        .await
        .expect("granted");

    let (txt, fin, timings) = collect_turn(grant).await.expect("ok");
    assert_eq!(txt, "A");
    assert_eq!(fin, Finish::Stop);
    assert_eq!(decode_calls.load(Ordering::Relaxed), 1);

    // Token 3 ('Z') must never be pushed, emitted, or counted in usage/metrics.
    assert_eq!(
        *pushed.lock().unwrap(),
        vec![u32::from(b'A'), EOS_END_SAMPLING]
    );
    assert_eq!(timings.predicted_n, 1);

    let snap = metrics.snapshot();
    assert_eq!(snap.generation_tokens_total, 1);
    assert_eq!(snap.generation_tokens_live, 1);
    assert_eq!(snap.kv_tokens_held, 0);

    handle.shutdown_and_join();
}

// ---------------------------------------------------------------------------
// 8. forced_tokens_are_fed_not_chosen
// ---------------------------------------------------------------------------
struct CountingChooser {
    inner: Box<dyn Chooser + Send>,
    calls: Arc<AtomicU64>,
}

impl Chooser for CountingChooser {
    fn choose(&self, pos: u64, prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.choose(pos, prior, row)
    }
}

#[tokio::test]
async fn forced_tokens_are_fed_not_chosen() {
    let tok = load_toy_tokenizer();
    let spec = ScriptSpec {
        vocab: 200_058,
        default: "XY<|content_model_end_sampling|>".into(),
        ..ScriptSpec::default()
    };
    let core = ScriptCore::from_spec(spec, tok.clone(), vec![EOS_END_SAMPLING], 1024, 1);
    let decode_calls = core.decode_call_count();

    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 1, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core(core, SchedConfig::default(), metrics);
    let sched = handle.scheduler();

    let choose_calls = Arc::new(AtomicU64::new(0));
    let chooser = Box::new(CountingChooser {
        inner: greedy_chooser(200_058),
        calls: Arc::clone(&choose_calls),
    });

    // Force two tokens ('F', 'G'), then let the model choose 'X', 'Y', EOS.
    let out = TestOutput::new(tok.clone()).with_forced(vec![u32::from(b'F'), u32::from(b'G')]);
    let job = JobRequest {
        id: "forced".into(),
        prompt: encode_prompt(&tok, "go"),
        media: Vec::new(),
        budget: 64,
        chooser,
        output: Box::new(out),
        enable_drafter: true,
        collect_confidence: false,
    };

    let grant = sched.submit(job).await.expect("granted");
    let (txt, fin, timings) = collect_turn(grant).await.expect("ok");

    assert_eq!(txt, "FGXY");
    assert_eq!(fin, Finish::Stop);
    assert_eq!(timings.forced_tokens, 2);
    assert_eq!(timings.predicted_n, 4);
    // 5 total decode calls (2 forced + 3 chosen: 'X', 'Y', EOS), but chooser called only 3 times!
    assert_eq!(decode_calls.load(Ordering::Relaxed), 5);
    assert_eq!(choose_calls.load(Ordering::Relaxed), 3);

    handle.shutdown_and_join();
}

// ---------------------------------------------------------------------------
// 9. budget_ends_with_length
// ---------------------------------------------------------------------------
#[tokio::test]
async fn budget_ends_with_length() {
    let tok = load_toy_tokenizer();
    let spec = ScriptSpec {
        vocab: 200_058,
        default: "ABCDEFGHIJ<|content_model_end_sampling|>".into(),
        ..ScriptSpec::default()
    };
    let core = ScriptCore::from_spec(spec, tok.clone(), vec![EOS_END_SAMPLING], 1024, 1);
    let decode_calls = core.decode_call_count();

    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 1, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core(core, SchedConfig::default(), metrics);
    let sched = handle.scheduler();

    let grant = sched
        .submit(make_job(
            "budget4",
            &tok,
            "prompt",
            4,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("granted");
    let (txt, fin, timings) = collect_turn(grant).await.expect("ok");
    assert_eq!(txt, "ABCD");
    assert_eq!(fin, Finish::Length);
    assert_eq!(timings.predicted_n, 4);
    assert_eq!(decode_calls.load(Ordering::Relaxed), 4);

    // Budget == 0 finishes immediately with Length and zero extra decode calls.
    let grant0 = sched
        .submit(make_job(
            "budget0",
            &tok,
            "prompt",
            0,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("granted");
    let (txt0, fin0, timings0) = collect_turn(grant0).await.expect("ok");
    assert_eq!(txt0, "");
    assert_eq!(fin0, Finish::Length);
    assert_eq!(timings0.predicted_n, 0);
    assert_eq!(decode_calls.load(Ordering::Relaxed), 4);

    handle.shutdown_and_join();
}

// ---------------------------------------------------------------------------
// 10. engine_error_resets_the_slot_and_the_next_job_runs
// ---------------------------------------------------------------------------
#[tokio::test]
async fn engine_error_resets_the_slot_and_the_next_job_runs() {
    let tok = load_toy_tokenizer();
    let core = ScriptCore::from_pack_dir(&script_pack_dir(), 1024, 1).expect("load script pack");
    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 1, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core(core, SchedConfig::default(), metrics.clone());
    let sched = handle.scheduler();

    // `@@boom@@` fails at decode step 5.
    let grant_boom = sched
        .submit(make_job(
            "boom",
            &tok,
            "please @@boom@@ now",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("boom granted");
    assert_eq!(grant_boom.slot_id(), 0);

    let err = collect_turn(grant_boom)
        .await
        .expect_err("@@boom@@ must fail with engine_error");
    assert_eq!(err.status, 500);
    assert_eq!(err.code, "engine_error");

    wait_until(Duration::from_secs(2), || {
        let snap = metrics.snapshot();
        snap.num_requests_running == 0 && snap.kv_tokens_held == 0 && snap.request_failed_total == 1
    })
    .await;

    // Next job must immediately reuse slot 0 and succeed cleanly.
    let grant_ok = sched
        .submit(make_job(
            "ok",
            &tok,
            "normal request",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("ok granted");
    assert_eq!(grant_ok.slot_id(), 0);

    let (txt, fin, _) = collect_turn(grant_ok).await.expect("ok finished");
    assert_eq!(fin, Finish::Stop);
    assert!(txt.contains("437"));
    assert_eq!(metrics.snapshot().request_success_total, 1);

    handle.shutdown_and_join();
}

// ---------------------------------------------------------------------------
// 11. shutdown_refuses_waiting_and_cuts_running_after_the_drain
// ---------------------------------------------------------------------------
#[tokio::test]
async fn shutdown_refuses_waiting_and_cuts_running_after_the_drain() {
    let tok = load_toy_tokenizer();
    let core = ScriptCore::from_pack_dir(&script_pack_dir(), 1024, 1).expect("load script pack");
    let config = SchedConfig {
        queue_depth: 2,
        queue_wait: Duration::from_secs(10),
        drain_timeout: Duration::from_millis(150),
    };
    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 1, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core(core, config, metrics.clone());
    let sched = handle.scheduler();

    // Start a slow request on slot 0 (~40 tokens * 50ms = ~2000ms >> 150ms drain).
    let mut grant_running = sched
        .submit(make_job(
            "slow",
            &tok,
            "@@slow@@",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("slow granted");

    // Queue a waiting job behind it.
    let s_wait = sched.clone();
    let t_wait = tok.clone();
    let waiting_task = tokio::spawn(async move {
        s_wait
            .submit(make_job(
                "waiter",
                &t_wait,
                "plain",
                64,
                Box::new(TestOutput::new(t_wait.clone())),
            ))
            .await
    });

    wait_until(Duration::from_secs(2), || {
        metrics.snapshot().num_requests_waiting == 1
    })
    .await;

    // Begin graceful shutdown.
    let shutdown_at = Instant::now();
    sched.begin_shutdown();
    assert!(sched.is_stopping());

    // Waiting job must be rejected immediately with 503 shutting_down.
    let wait_err = waiting_task
        .await
        .expect("join waiter")
        .err()
        .expect("waiter rejected");
    assert_eq!(wait_err.status, 503);
    assert_eq!(wait_err.code, "shutting_down");

    // Any new submission must also be rejected immediately with 503 shutting_down.
    let new_err = sched
        .submit(make_job(
            "after_shutdown",
            &tok,
            "plain",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .err()
        .expect("new job rejected");
    assert_eq!(new_err.status, 503);
    assert_eq!(new_err.code, "shutting_down");

    // Running job continues during the drain window, then gets cut with 503 shutting_down.
    let mut received_outputs = 0usize;
    let mut final_err = None;
    while let Some(ev) = grant_running.recv().await {
        match ev {
            TurnEvent::Output(_) | TurnEvent::OutputLogprobs { .. } => received_outputs += 1,
            TurnEvent::Error(err) => {
                final_err = Some(err);
                grant_running.disarm();
                break;
            }
            TurnEvent::Done { .. } => panic!("slow job must be cut by drain, not finish"),
        }
    }
    let cut_elapsed = shutdown_at.elapsed();
    let cut_err = final_err.expect("running job must receive shutting_down error");
    assert_eq!(cut_err.status, 503);
    assert_eq!(cut_err.code, "shutting_down");
    assert!(
        received_outputs >= 1,
        "expected running job to make progress during drain"
    );
    assert!(
        cut_elapsed >= Duration::from_millis(120),
        "running job was cut before drain window: {cut_elapsed:?}"
    );

    handle.shutdown_and_join();

    let snap = metrics.snapshot();
    assert_eq!(snap.num_requests_running, 0);
    assert_eq!(snap.num_requests_waiting, 0);
    assert_eq!(snap.kv_tokens_held, 0);
    assert_eq!(snap.request_failed_total, 1);
    assert_eq!(snap.request_rejected_total, 2);
}

// ---------------------------------------------------------------------------
// 12. counters_after_each_outcome
// ---------------------------------------------------------------------------
#[tokio::test]
async fn counters_after_each_outcome() {
    let tok = load_toy_tokenizer();
    let spec = ScriptSpec {
        vocab: 200_058,
        default: "OK12<|content_model_end_sampling|>".into(),
        rules: vec![
            ScriptRule {
                when: "@@slow@@".into(),
                emit: Some("SLOW_OUTPUT_STRING_LONG<|content_model_end_sampling|>".into()),
                rows: None,
                ms_per_token: Some(15),
                fail_at: None,
                panic_at: None,
            },
            ScriptRule {
                when: "@@boom@@".into(),
                emit: Some("ABCDEFGH<|content_model_end_sampling|>".into()),
                rows: None,
                ms_per_token: Some(2),
                fail_at: Some(3),
                panic_at: None,
            },
        ],
        prefill_ms_per_chunk: 2,
        ..ScriptSpec::default()
    };

    // Small chunk size (4) exercises multi-chunk prefill live->total transitions.
    let core = ScriptCore::from_spec(spec, tok.clone(), vec![EOS_END_SAMPLING], 1024, 1)
        .with_chunk_size(4);

    let config = SchedConfig {
        queue_depth: 1,
        queue_wait: Duration::from_millis(80),
        drain_timeout: Duration::from_secs(2),
    };
    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 1, || {
        Some(64 * 1024 * 1024)
    }));
    let mut handle = EngineHandle::spawn_with_core(core, config, metrics.clone());
    let sched = handle.scheduler();

    // Concurrent scraper thread taking >= 10,000 snapshots while all 4 outcomes execute.
    let stop_scraping = Arc::new(AtomicBool::new(false));
    let scraper_metrics = Arc::clone(&metrics);
    let scraper_stop = Arc::clone(&stop_scraping);
    let scraper = std::thread::spawn(move || {
        let mut count = 0u64;
        let mut prev_prefill_sum = 0u64;
        let mut prev_gen_live = 0u64;
        let mut prev_gen_sum = 0u64;

        while count < 10_000 || !scraper_stop.load(Ordering::Acquire) {
            let snap = scraper_metrics.snapshot();
            let prefill_sum = snap.prefill_tokens_live + snap.prefill_tokens_total;
            let gen_live = snap.generation_tokens_live;
            let gen_sum = snap.generation_tokens_live + snap.generation_tokens_total;

            assert!(
                prefill_sum >= prev_prefill_sum,
                "prefill_live + prefill_total fell: {prefill_sum} < {prev_prefill_sum}"
            );
            assert!(
                gen_live >= prev_gen_live,
                "generation_tokens_live fell: {gen_live} < {prev_gen_live}"
            );
            assert!(
                gen_sum >= prev_gen_sum,
                "generation_live + generation_total fell: {gen_sum} < {prev_gen_sum}"
            );
            assert_eq!(
                snap.num_requests_running + snap.free_slots(),
                snap.slots as u64,
                "running + free != slots"
            );
            assert!(snap.requests_prefilling <= snap.num_requests_running);
            assert!((0.0..=1.0).contains(&snap.kv_cache_usage_perc));

            prev_prefill_sum = prefill_sum;
            prev_gen_live = gen_live;
            prev_gen_sum = gen_sum;
            count += 1;
            if count >= 10_000 {
                std::thread::yield_now();
            }
        }
        count
    });

    // Outcome 1: Success (12-byte prompt = 3 prefill chunks of 4, 4 completion tokens "OK12").
    let prompt_ok = "0123456789ab"; // 12 tokens
    let g_ok = sched
        .submit(make_job(
            "ok",
            &tok,
            prompt_ok,
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("ok granted");
    let (txt, fin, _) = collect_turn(g_ok).await.expect("ok done");
    assert_eq!(txt, "OK12");
    assert_eq!(fin, Finish::Stop);

    // Outcome 2: Failed (engine error at step 3 on 8-byte prompt "@@boom@@").
    let g_fail = sched
        .submit(make_job(
            "fail",
            &tok,
            "@@boom@@",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("fail granted");
    let fail_err = collect_turn(g_fail).await.expect_err("must fail");
    assert_eq!(fail_err.status, 500);

    // Outcomes 3 & 4: Rejected (queue_full + queue_timeout) AND Cancelled (running).
    let mut g_slow = sched
        .submit(make_job(
            "slow_cancel",
            &tok,
            "@@slow@@xxxx", // 12 tokens
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("slow granted");
    // Wait until slot 0 finishes prefill and produces at least 1 token.
    let _ = g_slow.recv().await;

    // Fill depth=1 queue with a job that will time out after 80ms, and reject a 2nd with 429.
    let s_to = sched.clone();
    let t_to = tok.clone();
    let timeout_task = tokio::spawn(async move {
        s_to.submit(make_job(
            "timeout",
            &t_to,
            "wait",
            64,
            Box::new(TestOutput::new(t_to.clone())),
        ))
        .await
    });
    wait_until(Duration::from_secs(2), || {
        metrics.snapshot().num_requests_waiting == 1
    })
    .await;

    let qfull_err = sched
        .submit(make_job(
            "qfull",
            &tok,
            "overflow",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .err()
        .expect("queue_full");
    assert_eq!(qfull_err.status, 429);

    let to_err = timeout_task
        .await
        .expect("join timeout")
        .err()
        .expect("queue_timeout");
    assert_eq!(to_err.status, 503);
    assert_eq!(to_err.code, "queue_timeout");

    // Cancel the running slow request.
    drop(g_slow);
    wait_until(Duration::from_secs(2), || {
        let snap = metrics.snapshot();
        snap.num_requests_running == 0 && snap.request_cancelled_total == 1
    })
    .await;

    stop_scraping.store(true, Ordering::Release);
    let samples = scraper.join().expect("scraper thread ok");
    assert!(
        samples >= 10_000,
        "expected >= 10,000 snapshots, got {samples}"
    );

    let snap = metrics.snapshot();
    assert_eq!(snap.request_success_total, 1);
    assert_eq!(snap.request_failed_total, 1);
    assert_eq!(snap.request_cancelled_total, 1);
    assert_eq!(snap.request_rejected_total, 2); // 1 queue_full + 1 queue_timeout
    assert_eq!(snap.num_requests_running, 0);
    assert_eq!(snap.num_requests_waiting, 0);
    assert_eq!(snap.requests_prefilling, 0);
    assert_eq!(snap.prefill_tokens_live, 0);
    assert_eq!(snap.kv_tokens_held, 0);
    assert_eq!(snap.kv_cache_usage_perc, 0.0);
    // All 3 requests that entered a slot finished prefill: 12 + 8 + 12 = 32 prompt tokens.
    assert_eq!(snap.prompt_tokens_total, 32);
    assert_eq!(snap.prefill_tokens_total, 32);
    // Only the successful request adds to generation_tokens_total (4 tokens "OK12"),
    // while generation_tokens_live counts every token generated across ok + failed + cancelled.
    assert_eq!(snap.generation_tokens_total, 4);
    assert!(snap.generation_tokens_live > 4 + 3);

    handle.shutdown_and_join();
}

// ---------------------------------------------------------------------------
// Extra sanity test: ScriptCore sparse rows distribution + SamplerChooser
// ---------------------------------------------------------------------------
#[tokio::test]
async fn script_core_sparse_rows_work_with_sampler_chooser() {
    let tok = load_toy_tokenizer();
    let core = ScriptCore::from_pack_dir(&script_pack_dir(), 1024, 1).expect("load script pack");
    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 1, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core(core, SchedConfig::default(), metrics);
    let sched = handle.scheduler();

    let params = Params {
        temperature: 1.0,
        top_p: 1.0,
        seed: Some(42),
        ..Params::default()
    };
    let chooser = Box::new(SamplerChooser::new(Sampler::new(
        params,
        42,
        200_058,
        Vec::new(),
    )));
    let job = JobRequest {
        id: "dist".into(),
        prompt: encode_prompt(&tok, "@@dist@@"),
        media: Vec::new(),
        budget: 10,
        chooser,
        output: Box::new(TestOutput::new(tok.clone()).with_stop_ids(vec![EOS_END_SAMPLING])),
        enable_drafter: true,
        collect_confidence: false,
    };

    let grant = sched.submit(job).await.expect("granted");
    let (txt, fin, timings) = collect_turn(grant).await.expect("ok");
    assert_eq!(fin, Finish::Stop);
    assert_eq!(timings.predicted_n, 1);
    assert!(
        matches!(txt.as_str(), "A" | "B" | "C"),
        "expected draw from {{65,66,67}}, got {txt:?}"
    );

    handle.shutdown_and_join();
}

// ---------------------------------------------------------------------------
// 13. Keep::Prefix via Core::keeps_prefix and engine end_ok (EI T17c)
// ---------------------------------------------------------------------------
struct PrefixSpyCore<C> {
    inner: C,
    keeps_prefix_override: Option<bool>,
    fail_prefix_end: Arc<AtomicBool>,
    ends: Arc<Mutex<Vec<(usize, Keep)>>>,
    idle_held: Arc<Mutex<Vec<u64>>>,
}

impl<C: Core> Core for PrefixSpyCore<C> {
    fn info(&self) -> CoreInfo {
        self.inner.info()
    }

    fn begin(&mut self, slot: usize, prompt: &[u32]) -> Result<usize, CoreError> {
        self.inner.begin(slot, prompt)
    }

    fn prefill(&mut self, slot: usize, ids: &[u32], last: bool) -> Result<(), CoreError> {
        self.inner.prefill(slot, ids, last)
    }

    fn decode(&mut self, slot: usize, step: Step<'_>) -> Result<Run, CoreError> {
        self.inner.decode(slot, step)
    }

    fn end(&mut self, slot: usize, keep: Keep) -> Result<(), CoreError> {
        self.ends.lock().unwrap().push((slot, keep));
        if keep == Keep::Prefix && self.fail_prefix_end.swap(false, Ordering::AcqRel) {
            return Err(CoreError::ScriptedFailure("prefix end failed".into()));
        }
        let res = self.inner.end(slot, keep);
        self.idle_held.lock().unwrap().push(self.inner.held(slot));
        res
    }

    fn held(&self, slot: usize) -> u64 {
        self.inner.held(slot)
    }

    fn keeps_prefix(&self) -> bool {
        self.keeps_prefix_override
            .unwrap_or_else(|| self.inner.keeps_prefix())
    }
}

#[tokio::test]
async fn keeps_prefix_ends_with_prefix_on_finish_and_cancel_and_nothing_on_failure() {
    let tok = load_toy_tokenizer();
    let spec = ScriptSpec {
        vocab: 200_058,
        default: "OK<|content_model_end_sampling|>".into(),
        rules: vec![
            ScriptRule {
                when: "@@slow@@".into(),
                emit: Some("SLOW_OUTPUT_LONG_TEXT<|content_model_end_sampling|>".into()),
                rows: None,
                ms_per_token: Some(25),
                fail_at: None,
                panic_at: None,
            },
            ScriptRule {
                when: "@@boom@@".into(),
                emit: Some("ABCDEFGH<|content_model_end_sampling|>".into()),
                rows: None,
                ms_per_token: Some(2),
                fail_at: Some(2),
                panic_at: None,
            },
        ],
        prefill_ms_per_chunk: 25,
        ..ScriptSpec::default()
    };

    let inner =
        ScriptCore::from_spec(spec, tok.clone(), vec![EOS_END_SAMPLING], 64, 1).with_chunk_size(4);
    assert!(!inner.keeps_prefix(), "ScriptCore keeps default false");

    let fail_prefix_end = Arc::new(AtomicBool::new(false));
    let ends = Arc::new(Mutex::new(Vec::new()));
    let idle_held = Arc::new(Mutex::new(Vec::new()));
    let spy = PrefixSpyCore {
        inner,
        keeps_prefix_override: Some(true),
        fail_prefix_end: Arc::clone(&fail_prefix_end),
        ends: Arc::clone(&ends),
        idle_held: Arc::clone(&idle_held),
    };
    assert!(spy.keeps_prefix());

    let metrics = Arc::new(Metrics::with_footprint_fn(64, 1, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core(spy, SchedConfig::default(), metrics.clone());
    let sched = handle.scheduler();

    // 1. Normal finish -> Keep::Prefix; idle slot still reports 0 live KV and is grantable.
    let g1 = sched
        .submit(make_job(
            "finish",
            &tok,
            "hello",
            32,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("finish granted");
    let (txt, fin, _) = collect_turn(g1).await.expect("finish ok");
    assert_eq!(txt, "OK");
    assert_eq!(fin, Finish::Stop);
    assert_eq!(*ends.lock().unwrap(), vec![(0, Keep::Prefix)]);
    assert!(
        *idle_held.lock().unwrap().last().unwrap() > 0,
        "core kept non-zero held tokens when idle"
    );
    let snap = metrics.snapshot();
    assert_eq!(snap.num_requests_running, 0);
    assert_eq!(snap.free_slots(), 1);
    assert_eq!(snap.kv_tokens_held, 0);
    assert_eq!(snap.kv_cache_usage_perc, 0.0);

    // 2. Cancel while decoding -> Keep::Prefix; slot remains free and live KV returns to 0.
    let mut g2 = sched
        .submit(make_job(
            "cancel_decode",
            &tok,
            "@@slow@@",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("cancel_decode granted");
    let first_ev = g2.recv().await;
    assert!(matches!(first_ev, Some(TurnEvent::Output(_))));
    drop(g2);
    wait_until(Duration::from_secs(2), || {
        let s = metrics.snapshot();
        s.num_requests_running == 0 && s.request_cancelled_total == 1
    })
    .await;
    assert_eq!(
        *ends.lock().unwrap(),
        vec![(0, Keep::Prefix), (0, Keep::Prefix)]
    );
    let snap = metrics.snapshot();
    assert_eq!(snap.free_slots(), 1);
    assert_eq!(snap.kv_tokens_held, 0);

    // 3. Cancel while prefilling -> Keep::Prefix (8 chunks * 25ms = 200ms).
    let g3 = sched
        .submit(make_job(
            "cancel_prefill",
            &tok,
            "0123456789abcdef0123456789abcdef",
            32,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("cancel_prefill granted");
    wait_until(Duration::from_secs(2), || {
        metrics.snapshot().requests_prefilling == 1
    })
    .await;
    drop(g3);
    wait_until(Duration::from_secs(2), || {
        let s = metrics.snapshot();
        s.num_requests_running == 0 && s.request_cancelled_total == 2
    })
    .await;
    assert_eq!(
        *ends.lock().unwrap(),
        vec![(0, Keep::Prefix), (0, Keep::Prefix), (0, Keep::Prefix)]
    );
    assert_eq!(metrics.snapshot().kv_tokens_held, 0);

    // 4. Decode failure -> Keep::Nothing.
    let g4 = sched
        .submit(make_job(
            "decode_fail",
            &tok,
            "@@boom@@",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("decode_fail granted");
    let err = collect_turn(g4).await.expect_err("boom fails");
    assert_eq!(err.status, 500);
    assert_eq!(
        *ends.lock().unwrap(),
        vec![
            (0, Keep::Prefix),
            (0, Keep::Prefix),
            (0, Keep::Prefix),
            (0, Keep::Nothing),
        ]
    );
    assert_eq!(metrics.snapshot().kv_tokens_held, 0);

    // 5. Prefill failure (ContextExceeded > 64) -> Keep::Nothing.
    let too_long = "a".repeat(70);
    let g5 = sched
        .submit(make_job(
            "prefill_fail",
            &tok,
            &too_long,
            16,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("prefill_fail granted");
    let err = collect_turn(g5).await.expect_err("prefill exceeds ctx");
    assert_eq!(err.status, 500);
    assert_eq!(
        *ends.lock().unwrap(),
        vec![
            (0, Keep::Prefix),
            (0, Keep::Prefix),
            (0, Keep::Prefix),
            (0, Keep::Nothing),
            (0, Keep::Nothing),
        ]
    );

    // 6. If end(Keep::Prefix) returns Err, engine falls back to Keep::Nothing.
    fail_prefix_end.store(true, Ordering::Release);
    let g6 = sched
        .submit(make_job(
            "fallback",
            &tok,
            "hello",
            32,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("fallback granted");
    let (txt, fin, _) = collect_turn(g6).await.expect("fallback ok");
    assert_eq!(txt, "OK");
    assert_eq!(fin, Finish::Stop);
    assert_eq!(
        *ends.lock().unwrap(),
        vec![
            (0, Keep::Prefix),
            (0, Keep::Prefix),
            (0, Keep::Prefix),
            (0, Keep::Nothing),
            (0, Keep::Nothing),
            (0, Keep::Prefix),
            (0, Keep::Nothing),
        ]
    );

    handle.shutdown_and_join();
}

#[tokio::test]
async fn default_core_keeps_nothing_on_finish_cancel_and_failure() {
    let tok = load_toy_tokenizer();
    let inner = ScriptCore::from_pack_dir(&script_pack_dir(), 1024, 1).expect("load script pack");
    let ends = Arc::new(Mutex::new(Vec::new()));
    let spy = PrefixSpyCore {
        inner,
        keeps_prefix_override: None,
        fail_prefix_end: Arc::new(AtomicBool::new(false)),
        ends: Arc::clone(&ends),
        idle_held: Arc::new(Mutex::new(Vec::new())),
    };
    assert!(!spy.keeps_prefix(), "default keeps_prefix is false");

    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 1, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core(spy, SchedConfig::default(), metrics.clone());
    let sched = handle.scheduler();

    // Finish -> Keep::Nothing.
    let g1 = sched
        .submit(make_job(
            "ok",
            &tok,
            "plain",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("ok granted");
    let (_, fin, _) = collect_turn(g1).await.expect("ok done");
    assert_eq!(fin, Finish::Stop);

    // Cancel while decoding -> Keep::Nothing.
    let mut g2 = sched
        .submit(make_job(
            "cancel",
            &tok,
            "@@slow@@",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("cancel granted");
    let _ = g2.recv().await;
    drop(g2);
    wait_until(Duration::from_secs(2), || {
        let s = metrics.snapshot();
        s.num_requests_running == 0 && s.request_cancelled_total == 1
    })
    .await;

    // Failure -> Keep::Nothing.
    let g3 = sched
        .submit(make_job(
            "fail",
            &tok,
            "@@boom@@",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("fail granted");
    let err = collect_turn(g3).await.expect_err("boom fails");
    assert_eq!(err.status, 500);

    assert_eq!(
        *ends.lock().unwrap(),
        vec![(0, Keep::Nothing), (0, Keep::Nothing), (0, Keep::Nothing)]
    );

    handle.shutdown_and_join();
}

#[tokio::test]
async fn idle_touch_fires_periodically_when_idle() {
    use std::sync::atomic::AtomicU64;

    struct TouchProbe {
        inner: ScriptCore,
        touches: Arc<AtomicU64>,
    }
    impl Core for TouchProbe {
        fn info(&self) -> CoreInfo {
            self.inner.info()
        }
        fn begin(&mut self, slot: usize, prompt: &[u32]) -> Result<usize, CoreError> {
            self.inner.begin(slot, prompt)
        }
        fn prefill(&mut self, slot: usize, ids: &[u32], last: bool) -> Result<(), CoreError> {
            self.inner.prefill(slot, ids, last)
        }
        fn decode(&mut self, slot: usize, step: Step<'_>) -> Result<Run, CoreError> {
            self.inner.decode(slot, step)
        }
        fn end(&mut self, slot: usize, keep: Keep) -> Result<(), CoreError> {
            self.inner.end(slot, keep)
        }
        fn held(&self, slot: usize) -> u64 {
            self.inner.held(slot)
        }
        fn idle_touch(&mut self) {
            self.touches.fetch_add(1, Ordering::Relaxed);
        }
    }

    let tok = load_toy_tokenizer();
    let inner = ScriptCore::from_pack_dir(&script_pack_dir(), 1024, 1).expect("load script pack");
    let touches = Arc::new(AtomicU64::new(0));
    let probe = TouchProbe {
        inner,
        touches: Arc::clone(&touches),
    };
    let metrics = Arc::new(Metrics::with_footprint_fn(1024, 1, || Some(0)));
    let mut handle = EngineHandle::spawn_with_core_and_idle_touch(
        probe,
        SchedConfig::default(),
        metrics,
        Some(Duration::from_millis(20)),
    );
    wait_until(Duration::from_secs(2), || {
        touches.load(Ordering::Relaxed) >= 3
    })
    .await;

    let grant = handle
        .scheduler()
        .submit(make_job(
            "after_idle",
            &tok,
            "plain",
            64,
            Box::new(TestOutput::new(tok.clone())),
        ))
        .await
        .expect("granted after idle touch");
    let (_, fin, _) = collect_turn(grant)
        .await
        .expect("completed after idle touch");
    assert_eq!(fin, Finish::Stop);
    handle.shutdown_and_join();
}
