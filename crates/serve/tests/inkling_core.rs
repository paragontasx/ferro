#![cfg(target_os = "macos")]
//! `InklingCore` on the tiny fixture (no real model): the `Core` contract;
//! two slots do not disturb each other (bytes); rule X1 (a request answered after a prefix hit returns the
//! ids and logits bytes of the same request cold) for cuts at, before and after checkpoints and across the sliding
//! window; a cut `Run` then `Keep::Prefix` keeps no row past the last delivered token; the 8-bit store behind the core.

#[path = "../../model-inkling2/tests/modelkit/mod.rs"]
mod modelkit;
#[path = "../../model-inkling2/tests/vision_common/mod.rs"]
mod vision_common;

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use chat::types::{Event, Finish, Next};
use gpu_rt::{Backend, BufKind, Elem, View};
use model_common::Uploader;
use model_inkling2::ckpt::Policy;
use model_inkling2::vision::{Tiles, VisionScratch, VisionTower};
use model_inkling2::{Input, Logits, RowPatch};
use modelkit::{Kind, Tiny, backend, fresh_cx, ids, read_bytes, tiny};
use serve::engine_thread::EngineHandle;
use serve::inkling_core::{CHUNK, InklingCore, SLOT_EVICTION_DECAY_SECS, slot_eviction_score};
use serve::media::pixel_hash;
use serve::metrics::Metrics;
use serve::sched::{JobRequest, SchedConfig};
use serve::seam::{Chooser, Core, CoreError, CoreInfo, Keep, MediaItem, Row, Run, Step};
use serve::turn::{OutputMachine, TurnEvent, TurnTimings};

const CTX: u64 = 96;
/// The fixture's sliding window is 6 (ring of 14 rows), so a grid of 4 puts checkpoints inside and across it.
const SMALL: Policy = Policy { grid: 4, keep: 4 };

fn core_of(t: &Tiny, kv: Elem, slots: usize, policy: Policy) -> InklingCore {
    let m = t.model(fresh_cx(), kv);
    let v = t.cfg.unpadded_vocab as u32;
    InklingCore::with_policy(m, CTX, slots, v, vec![v - 1], policy).unwrap()
}

/// A chooser that records each row's host bytes and the host's argmax, and returns the GPU argmax.
#[derive(Default)]
struct Recorder {
    rows: RefCell<Vec<Vec<u8>>>,
    host_argmax: RefCell<Vec<u32>>,
}

impl Chooser for Recorder {
    fn choose(&self, _pos: u64, _prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
        let l = row.logits()?;
        let mut best = 0usize;
        for (i, &v) in l.iter().enumerate() {
            if v > l[best] {
                best = i;
            }
        }
        self.host_argmax.borrow_mut().push(best as u32);
        self.rows
            .borrow_mut()
            .push(l.iter().flat_map(|f| f.to_le_bytes()).collect());
        row.argmax()
    }
}

/// What a request returned: `begin`'s reused length, the decided ids, every row's logits bytes.
#[derive(Debug, PartialEq)]
struct Answer {
    reused: usize,
    ids: Vec<u32>,
    rows: Vec<Vec<u8>>,
}

/// One request on `slot`: `begin`, prefill of the rest in chunks of `chunk`, `n` decisions, `end(keep)`.
fn request(
    core: &mut InklingCore,
    slot: usize,
    prompt: &[u32],
    n: usize,
    chunk: usize,
    keep: Keep,
) -> Answer {
    let rec = Recorder::default();
    let reused = core.begin(slot, prompt).unwrap();
    assert!(
        reused < prompt.len(),
        "at least one prompt token is prefilled"
    );
    let rest = &prompt[reused..];
    let pieces: Vec<&[u32]> = rest.chunks(chunk).collect();
    for (i, c) in pieces.iter().enumerate() {
        core.prefill(slot, c, i + 1 == pieces.len()).unwrap();
    }
    let mut ids = Vec::new();
    for pos in 0..n {
        let run = core
            .decode(
                slot,
                Step::Choose {
                    chooser: &rec,
                    prior: &ids,
                    pos: pos as u64,
                },
            )
            .unwrap();
        assert_eq!(run.len(), 1, "one plain step per call (T20 adds rounds)");
        ids.extend(run);
    }
    assert_eq!(
        *rec.host_argmax.borrow(),
        ids,
        "host row argmax = GPU argmax"
    );
    core.end(slot, keep).unwrap();
    Answer {
        reused,
        ids,
        rows: rec.rows.into_inner(),
    }
}

fn cold(t: &Tiny, prompt: &[u32], n: usize) -> Answer {
    let mut c = core_of(t, Elem::BF16, 1, SMALL);
    request(&mut c, 0, prompt, n, 5, Keep::Nothing)
}

#[test]
fn the_core_contract() {
    let t = tiny(Kind::Plain);
    let mut core = core_of(t, Elem::BF16, 2, Policy::default());
    let info = core.info();
    assert_eq!(info.vocab_rows as usize, t.cfg.unpadded_vocab);
    assert_eq!((info.chunk, info.slots, info.ctx_size), (CHUNK, 2, CTX));
    assert!(matches!(
        core.begin(2, &[1]),
        Err(CoreError::InvalidSlot(2))
    ));
    assert!(matches!(
        core.prefill(5, &[1], true),
        Err(CoreError::InvalidSlot(5))
    ));
    assert_eq!(core.held(0), 0);

    // A cold request: nothing reused, every row comes from the model as `Model` gives it.
    let p = ids(21, 23, t.cfg.unpadded_vocab);
    let got = request(&mut core, 0, &p, 5, 7, Keep::Nothing);
    assert_eq!(got.reused, 0);
    assert_eq!(core.held(0), 0, "Keep::Nothing empties the slot");
    let m = t.model(fresh_cx(), Elem::BF16);
    let mut s = m.new_slot(CTX as u32).unwrap();
    let mut want = vec![read_bytes(
        &m.prefill(&mut s, &Input::text(&p), Logits::Last, None)
            .unwrap()
            .unwrap(),
    )];
    for &id in &got.ids[..4] {
        want.push(read_bytes(&m.decode(&mut s, &[id]).unwrap()));
    }
    assert_eq!(got.rows, want, "the core's rows are the model's, bytes");

    // held: prompt + the pending (decided, not yet fed) token while active.
    core.begin(0, &p).unwrap();
    core.prefill(0, &p, true).unwrap();
    assert_eq!(core.held(0), p.len() as u64);
    let r = core.decode(0, Step::Force(&[3, 4])).unwrap();
    assert_eq!(r, vec![3, 4]);
    assert_eq!(core.held(0), p.len() as u64 + 2);
    let bad = info.vocab_rows;
    assert!(
        core.decode(0, Step::Force(&[bad])).is_err(),
        "a forced id past the head"
    );
    core.end(0, Keep::Nothing).unwrap();

    // The context bound.
    core.begin(1, &p).unwrap();
    let long = ids(22, CTX as usize + 1, t.cfg.unpadded_vocab);
    assert!(matches!(
        core.prefill(1, &long, true),
        Err(CoreError::ContextExceeded { slot: 1, .. })
    ));
    // A forward the model refuses, then the slot ends and serves again, the same bytes.
    assert!(core.prefill(1, &[t.cfg.vocab as u32 + 7], true).is_err());
    core.end(1, Keep::Nothing).unwrap();
    let again = request(&mut core, 1, &p, 5, 7, Keep::Nothing);
    assert_eq!(again.rows, got.rows);

    // Images: without a vision tower attached, an empty list is fine and any image returns MediaUnsupported.
    core.begin(0, &p).unwrap();
    core.media(0, &[]).unwrap();
    let img = MediaItem {
        first_pos: 2,
        rows: 1,
        cols: 1,
        pixels: vec![0, 0, 0, 255],
        sha256: [7; 32],
    };
    assert!(matches!(
        core.media(0, &[img]),
        Err(CoreError::MediaUnsupported { slot: 0, count: 1 })
    ));
    core.end(0, Keep::Nothing).unwrap();
}

#[test]
fn two_slots_interleaved_equal_each_alone() {
    let t = tiny(Kind::Plain);
    let (pa, pb) = (
        ids(31, 27, t.cfg.unpadded_vocab),
        ids(32, 15, t.cfg.unpadded_vocab),
    );
    let mut core = core_of(t, Elem::BF16, 2, SMALL);
    let a = request(&mut core, 0, &pa, 6, 8, Keep::Nothing);
    let b = request(&mut core, 1, &pb, 6, 8, Keep::Nothing);
    let (ia, ib) = (Recorder::default(), Recorder::default());
    core.begin(0, &pa).unwrap();
    core.begin(1, &pb).unwrap();
    let ca: Vec<&[u32]> = pa.chunks(8).collect();
    let cb: Vec<&[u32]> = pb.chunks(8).collect();
    for i in 0..ca.len().max(cb.len()) {
        if let Some(c) = ca.get(i) {
            core.prefill(0, c, i + 1 == ca.len()).unwrap();
        }
        if let Some(c) = cb.get(i) {
            core.prefill(1, c, i + 1 == cb.len()).unwrap();
        }
    }
    let (mut xa, mut xb) = (Vec::new(), Vec::new());
    for pos in 0..6u64 {
        for (slot, rec, x) in [(0, &ia, &mut xa), (1, &ib, &mut xb)] {
            let r = core
                .decode(
                    slot,
                    Step::Choose {
                        chooser: rec,
                        prior: x,
                        pos,
                    },
                )
                .unwrap();
            x.extend(r);
        }
    }
    assert_eq!((xa, xb), (a.ids, b.ids));
    assert_eq!(*ia.rows.borrow(), a.rows, "slot 0 logits bytes");
    assert_eq!(*ib.rows.borrow(), b.rows, "slot 1 logits bytes");
}

/// X1 for a request whose prompt shares `shared` leading tokens with the first: the hit's answer is the cold one, and
/// the reused length is the newest checkpoint inside the shared part.
#[test]
fn a_prefix_hit_answers_as_cold_at_before_and_after_checkpoints() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let first = ids(41, 30, v);
    // Checkpoints of the first request (grid 4, keep 4, min-gap spread): 8, 16, 28 and its end 30.
    for (shared, want_reused) in [
        (31, 28), // the same prompt again: one token must be prefilled, so 28, not 30
        (30, 30), // the first prompt, then more: at the end checkpoint
        (28, 28), // shared part ends at a checkpoint
        (29, 28), // just after a checkpoint
        (27, 16), // just before 28 -> hits interior checkpoint 16
        (19, 16), // mid-history edit -> still hits interior checkpoint 16 (no blind gap!)
        (16, 16), // exact interior checkpoint hit
        (9, 8),   // just after the oldest kept checkpoint 8
        (7, 0),   // before every kept checkpoint
        (0, 0),   // nothing shared
    ] {
        let second: Vec<u32> = if shared > 30 {
            first.clone()
        } else {
            let mut s = first[..shared].to_vec();
            let more = ids(42 + shared as u64, 9, v);
            // The first new token differs from the first prompt's token there.
            let d = if shared < first.len() && more[0] == first[shared] {
                (more[0] + 1) % v as u32
            } else {
                more[0]
            };
            s.push(d);
            s.extend(&more[1..]);
            s
        };
        let mut core = core_of(t, Elem::BF16, 1, SMALL);
        let a = request(&mut core, 0, &first, 5, 6, Keep::Prefix);
        assert_eq!(a.reused, 0);
        assert_eq!(core.checkpoints(0), vec![8, 16, 28, 30]);
        assert_eq!(core.held(0), 30, "kept: the newest checkpoint");
        let hit = request(&mut core, 0, &second, 6, 5, Keep::Prefix);
        assert_eq!(hit.reused, want_reused, "shared {shared}");
        let c = cold(t, &second, 6);
        assert_eq!(hit.ids, c.ids, "shared {shared}: ids");
        assert_eq!(hit.rows, c.rows, "shared {shared}: logits bytes");
    }
}

/// A conversation: each prompt is the last prompt, the answer and a new turn. Every hit resumes at the end of the last
/// prompt (its decode rows are prefilled again) and answers as cold, turn after turn, past the window many times. Each
/// answer's 11 decode rows wrap the 14-row ring, so a hit that did not restore the ring would read them.
#[test]
fn a_conversation_reuses_each_prompt_and_answers_as_cold() {
    for kv in [Elem::BF16, Elem::U8] {
        let t = tiny(Kind::Plain);
        let v = t.cfg.unpadded_vocab;
        let mut core = core_of(t, kv, 2, SMALL);
        let mut prompt = ids(51, 11, v);
        let mut last_end = 0;
        for turn in 0..4u64 {
            let hit = request(&mut core, 1, &prompt, 12, 7, Keep::Prefix);
            assert_eq!(hit.reused, last_end, "{kv:?} turn {turn}");
            let mut c = core_of(t, kv, 1, SMALL);
            let want = request(&mut c, 0, &prompt, 12, 7, Keep::Nothing);
            assert_eq!(
                (hit.ids.clone(), hit.rows),
                (want.ids, want.rows),
                "{kv:?} turn {turn}"
            );
            last_end = prompt.len();
            prompt.extend(&hit.ids);
            prompt.extend(ids(60 + turn, 5, v));
        }
        assert_eq!(core.held(0), 0, "slot 0 untouched");
    }
}

/// A `Run` cut short then `Keep::Prefix`: no decode row is kept, delivered or not. The next request, whose prompt holds
/// every token the core decided, resumes at the prompt's end checkpoint (at or before the last delivered token) and
/// answers as cold.
#[test]
fn a_cut_run_then_keep_prefix_keeps_no_row_past_the_last_delivered_token() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let p = ids(71, 13, v);
    let mut core = core_of(t, Elem::BF16, 1, SMALL);
    core.begin(0, &p).unwrap();
    core.prefill(0, &p, true).unwrap();
    let rec = Recorder::default();
    let mut decided = Vec::new();
    for pos in 0..12u64 {
        decided.extend(
            core.decode(
                0,
                Step::Choose {
                    chooser: &rec,
                    prior: &decided,
                    pos,
                },
            )
            .unwrap(),
        );
    }
    // The turn delivered 2 of the 12 decided tokens (a cut run; 11 decode rows wrap the 14-row ring), then ended
    // keeping the prefix.
    let delivered = p.len() + 2;
    core.end(0, Keep::Prefix).unwrap();
    assert!(core.held(0) as usize <= delivered, "held {}", core.held(0));
    assert_eq!(core.checkpoints(0).last(), Some(&13));
    let mut next = p.clone();
    next.extend(&decided);
    next.extend(ids(72, 4, v));
    let hit = request(&mut core, 0, &next, 5, 6, Keep::Prefix);
    assert_eq!(hit.reused, 13);
    let c = cold(t, &next, 5);
    assert_eq!((hit.ids, hit.rows), (c.ids, c.rows));
}

/// Checkpoints follow the grid whatever the chunks: the core splits a chunk at a grid point.
#[test]
fn checkpoints_land_on_the_grid_whatever_the_chunks() {
    let t = tiny(Kind::Plain);
    let p = ids(81, 23, t.cfg.unpadded_vocab);
    for chunk in [1usize, 3, 10, 23] {
        let mut core = core_of(t, Elem::BF16, 1, Policy { grid: 5, keep: 3 });
        assert!(core.keeps_prefix());
        request(&mut core, 0, &p, 1, chunk, Keep::Prefix);
        assert_eq!(core.checkpoints(0), vec![10, 20, 23], "chunks of {chunk}");
    }
    // keep 0: no checkpoint, so nothing is ever reused and keeps_prefix is false.
    let mut core = core_of(t, Elem::BF16, 1, Policy { grid: 5, keep: 0 });
    assert!(!core.keeps_prefix());
    request(&mut core, 0, &p, 1, 4, Keep::Prefix);
    assert_eq!(core.begin(0, &p).unwrap(), 0);
}

/// Thread-safe chooser that records every FP32 logits row's bytes and host argmax, and returns GPU argmax.
struct SendRecorder {
    rows: Arc<Mutex<Vec<Vec<u8>>>>,
    host_argmax: Arc<Mutex<Vec<u32>>>,
}

impl Chooser for SendRecorder {
    fn choose(&self, _pos: u64, _prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
        let l = row.logits()?;
        let mut best = 0usize;
        for (i, &v) in l.iter().enumerate() {
            if v > l[best] {
                best = i;
            }
        }
        self.host_argmax.lock().unwrap().push(best as u32);
        self.rows
            .lock()
            .unwrap()
            .push(l.iter().flat_map(|f| f.to_le_bytes()).collect());
        row.argmax()
    }
}

/// Minimal `OutputMachine` for raw-id engine tests: records every pushed token id up to the turn budget.
struct IdsOutput {
    ids: Arc<Mutex<Vec<u32>>>,
    count: u64,
    ended: bool,
}

impl IdsOutput {
    fn new(ids: Arc<Mutex<Vec<u32>>>) -> Self {
        Self {
            ids,
            count: 0,
            ended: false,
        }
    }
}

impl OutputMachine for IdsOutput {
    fn next(&self) -> Next {
        if self.ended { Next::End } else { Next::Free }
    }

    fn push(&mut self, id: u32) -> Vec<Event> {
        if self.ended {
            return Vec::new();
        }
        self.ids.lock().unwrap().push(id);
        self.count += 1;
        Vec::new()
    }

    fn finish(&mut self, finish: Finish) -> Vec<Event> {
        self.ended = true;
        vec![Event::End(finish)]
    }

    fn completion_tokens(&self) -> u64 {
        self.count
    }

    fn reasoning_tokens(&self) -> u64 {
        0
    }

    fn ended(&self) -> bool {
        self.ended
    }
}

struct EngineSpy<C> {
    inner: C,
    begins: Arc<Mutex<Vec<usize>>>,
    ends: Arc<Mutex<Vec<Keep>>>,
    idle_held: Arc<Mutex<Vec<u64>>>,
}

impl<C: Core> Core for EngineSpy<C> {
    fn info(&self) -> CoreInfo {
        self.inner.info()
    }

    fn begin(&mut self, slot: usize, prompt: &[u32]) -> Result<usize, CoreError> {
        let reused = self.inner.begin(slot, prompt)?;
        self.begins.lock().unwrap().push(reused);
        Ok(reused)
    }

    fn prefill(&mut self, slot: usize, ids: &[u32], last: bool) -> Result<(), CoreError> {
        self.inner.prefill(slot, ids, last)
    }

    fn decode(&mut self, slot: usize, step: Step<'_>) -> Result<Run, CoreError> {
        self.inner.decode(slot, step)
    }

    fn end(&mut self, slot: usize, keep: Keep) -> Result<(), CoreError> {
        self.ends.lock().unwrap().push(keep);
        let r = self.inner.end(slot, keep);
        self.idle_held.lock().unwrap().push(self.inner.held(slot));
        r
    }

    fn held(&self, slot: usize) -> u64 {
        self.inner.held(slot)
    }

    fn keeps_prefix(&self) -> bool {
        self.inner.keeps_prefix()
    }

    fn media(&mut self, slot: usize, items: &[MediaItem]) -> Result<(), CoreError> {
        self.inner.media(slot, items)
    }

    fn begin_with_media(
        &mut self,
        slot: usize,
        prompt: &[u32],
        items: &[MediaItem],
    ) -> Result<usize, CoreError> {
        let reused = self.inner.begin_with_media(slot, prompt, items)?;
        self.begins.lock().unwrap().push(reused);
        Ok(reused)
    }
}

async fn run_engine_job(
    sched: &serve::sched::Scheduler,
    id: &str,
    prompt: Vec<u32>,
    budget: u32,
) -> (Vec<u32>, Vec<Vec<u8>>, TurnTimings) {
    run_engine_job_with_media(sched, id, prompt, Vec::new(), budget).await
}

async fn run_engine_job_with_media(
    sched: &serve::sched::Scheduler,
    id: &str,
    prompt: Vec<u32>,
    media: Vec<MediaItem>,
    budget: u32,
) -> (Vec<u32>, Vec<Vec<u8>>, TurnTimings) {
    let rows = Arc::new(Mutex::new(Vec::new()));
    let host_argmax = Arc::new(Mutex::new(Vec::new()));
    let decided = Arc::new(Mutex::new(Vec::new()));
    let mut grant = sched
        .submit(JobRequest {
            id: id.to_owned(),
            prompt,
            media,
            budget,
            chooser: Box::new(SendRecorder {
                rows: Arc::clone(&rows),
                host_argmax: Arc::clone(&host_argmax),
            }),
            output: Box::new(IdsOutput::new(Arc::clone(&decided))),
            enable_drafter: true,
            collect_confidence: false,
        })
        .await
        .expect("slot granted");
    assert_eq!(grant.slot_id(), 0);
    let mut done_timings = None;
    while let Some(ev) = grant.recv().await {
        match ev {
            TurnEvent::Output(_) | TurnEvent::OutputLogprobs { .. } => {}
            TurnEvent::Done { finish, timings } => {
                assert_eq!(finish, Finish::Length);
                grant.disarm();
                done_timings = Some(timings);
                break;
            }
            TurnEvent::Error(e) => panic!("unexpected engine error: {e:?}"),
        }
    }
    let timings = done_timings.expect("turn ended with Done");
    let got_ids = decided.lock().unwrap().clone();
    assert_eq!(
        *host_argmax.lock().unwrap(),
        got_ids,
        "host argmax equals GPU argmax"
    );
    let got_rows = rows.lock().unwrap().clone();
    (got_ids, got_rows, timings)
}

/// End-to-end prefix reuse through the engine thread with `InklingCore` on the tiny fixture.
/// Two requests in a row on one slot, the second extending the first prompt: `begin` reuses the first prompt's
/// end checkpoint, idle live KV metrics stay 0 while the slot holds its prefix and remains grantable, and the
/// second request's ids and logits bytes equal the same request on a fresh engine (rule X1).
#[tokio::test]
async fn engine_thread_reuses_prefix_end_to_end_matching_cold() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let first = ids(91, 14, v);

    let begins = Arc::new(Mutex::new(Vec::new()));
    let ends = Arc::new(Mutex::new(Vec::new()));
    let idle_held = Arc::new(Mutex::new(Vec::new()));

    let spy_begins = Arc::clone(&begins);
    let spy_ends = Arc::clone(&ends);
    let spy_idle = Arc::clone(&idle_held);

    let metrics = Arc::new(Metrics::with_footprint_fn(CTX, 1, || Some(0)));
    let mut engine = EngineHandle::spawn(
        move || {
            let core = core_of(tiny(Kind::Plain), Elem::BF16, 1, SMALL);
            Ok(Box::new(EngineSpy {
                inner: core,
                begins: spy_begins,
                ends: spy_ends,
                idle_held: spy_idle,
            }) as Box<dyn Core>)
        },
        SchedConfig::default(),
        Arc::clone(&metrics),
    )
    .expect("spawn inkling engine");
    let sched = engine.scheduler();

    // Request 1: cold prefill of `first`, decode 6 tokens.
    let (ids1, _rows1, t1) = run_engine_job(&sched, "req1", first.clone(), 6).await;
    assert_eq!(t1.cached_n, 0);
    assert_eq!(*begins.lock().unwrap(), vec![0]);
    assert_eq!(*ends.lock().unwrap(), vec![Keep::Prefix]);
    assert_eq!(
        *idle_held.lock().unwrap(),
        vec![first.len() as u64],
        "idle InklingCore slot holds its newest checkpoint"
    );
    let snap1 = metrics.snapshot();
    assert_eq!(snap1.num_requests_running, 0);
    assert_eq!(snap1.free_slots(), 1);
    assert_eq!(snap1.kv_tokens_held, 0);
    assert_eq!(snap1.kv_cache_usage_perc, 0.0);
    assert_eq!(snap1.prompt_tokens_total, first.len() as u64);
    assert_eq!(snap1.prefill_tokens_total, first.len() as u64);

    // Request 2: extends `first` with req1's answer and a new turn; reuses `first`'s end checkpoint.
    let mut second = first.clone();
    second.extend(&ids1);
    second.extend(ids(92, 5, v));

    let (hit_ids, hit_rows, t2) = run_engine_job(&sched, "req2", second.clone(), 6).await;
    assert_eq!(
        t2.cached_n,
        first.len() as u64,
        "second request reused first prompt's end checkpoint"
    );
    assert_eq!(*begins.lock().unwrap(), vec![0, first.len()]);
    assert_eq!(*ends.lock().unwrap(), vec![Keep::Prefix, Keep::Prefix]);
    assert_eq!(
        *idle_held.lock().unwrap(),
        vec![first.len() as u64, second.len() as u64]
    );
    let snap2 = metrics.snapshot();
    assert_eq!(snap2.num_requests_running, 0);
    assert_eq!(snap2.free_slots(), 1);
    assert_eq!(snap2.kv_tokens_held, 0);
    assert_eq!(snap2.kv_cache_usage_perc, 0.0);
    assert_eq!(
        snap2.prompt_tokens_total,
        (first.len() + second.len()) as u64
    );
    assert_eq!(
        snap2.prefill_tokens_total,
        second.len() as u64,
        "req2 only prefilled the uncached suffix"
    );
    engine.shutdown_and_join();

    // Fresh engine: run `second` cold and verify ids and logits bytes match (rule X1).
    let fresh_metrics = Arc::new(Metrics::with_footprint_fn(CTX, 1, || Some(0)));
    let mut fresh = EngineHandle::spawn(
        move || Ok(Box::new(core_of(tiny(Kind::Plain), Elem::BF16, 1, SMALL)) as Box<dyn Core>),
        SchedConfig::default(),
        fresh_metrics,
    )
    .expect("spawn fresh inkling engine");
    let (cold_ids, cold_rows, t_cold) = run_engine_job(&fresh.scheduler(), "cold", second, 6).await;
    assert_eq!(t_cold.cached_n, 0);
    assert_eq!(hit_ids, cold_ids, "X1: ids match cold engine");
    assert_eq!(hit_rows, cold_rows, "X1: logits bytes match cold engine");
    fresh.shutdown_and_join();
}

fn core_with_vision(t: &Tiny, kv: Elem, slots: usize, policy: Policy) -> InklingCore {
    let b = backend();
    let cfg = &vision_common::fixture().cfg;
    let src = vision_common::plain_source();
    let up = Uploader::new(Arc::clone(&b));
    let tower = VisionTower::load(cfg, &src, &up, &b).expect("tiny vision tower");
    let scratch = VisionScratch::new(&b, cfg, 16, Tiles::default()).expect("vision scratch");
    core_of(t, kv, slots, policy)
        .with_vision(tower, scratch)
        .expect("attach vision")
}

fn fixture_media(first_pos: u64, file: &str) -> MediaItem {
    let bytes = std::fs::read(vision_common::dir().join("images").join(file)).unwrap();
    let rgb = model_inkling2::vision::decode(&bytes).unwrap();
    let sha256 = pixel_hash(rgb.height, rgb.width, &rgb.data);
    MediaItem {
        first_pos,
        rows: rgb.height,
        cols: rgb.width,
        pixels: rgb.data,
        sha256,
    }
}

fn synthetic_media(first_pos: u64, height: u32, width: u32, fill: [u8; 3]) -> MediaItem {
    let mut pixels = Vec::with_capacity(height as usize * width as usize * 3);
    for y in 0..height {
        for x in 0..width {
            pixels.push(fill[0].wrapping_add((x & 31) as u8));
            pixels.push(fill[1].wrapping_add((y & 31) as u8));
            pixels.push(fill[2]);
        }
    }
    let sha256 = pixel_hash(height, width, &pixels);
    MediaItem {
        first_pos,
        rows: height,
        cols: width,
        pixels,
        sha256,
    }
}

fn request_with_media(
    core: &mut InklingCore,
    slot: usize,
    prompt: &[u32],
    items: &[MediaItem],
    n: usize,
    chunk: usize,
    keep: Keep,
) -> Answer {
    let rec = Recorder::default();
    let reused = core.begin_with_media(slot, prompt, items).unwrap();
    assert!(
        reused < prompt.len(),
        "at least one prompt token is prefilled"
    );
    let rest = &prompt[reused..];
    let pieces: Vec<&[u32]> = rest.chunks(chunk).collect();
    for (i, c) in pieces.iter().enumerate() {
        core.prefill(slot, c, i + 1 == pieces.len()).unwrap();
    }
    let mut ids = Vec::new();
    for pos in 0..n {
        let run = core
            .decode(
                slot,
                Step::Choose {
                    chooser: &rec,
                    prior: &ids,
                    pos: pos as u64,
                },
            )
            .unwrap();
        assert_eq!(run.len(), 1);
        ids.extend(run);
    }
    assert_eq!(*rec.host_argmax.borrow(), ids);
    core.end(slot, keep).unwrap();
    Answer {
        reused,
        ids,
        rows: rec.rows.into_inner(),
    }
}

/// `Core::media` encodes an image through `VisionTower` and patches prefill
/// chunks (including chunks split across the image span), producing the exact logits bytes of a
/// direct `VisionTower::encode` + `Model::prefill(RowPatch)` call, and accepting both RGB8 and
/// RGBA8 `MediaItem`s.
#[test]
fn vision_images_patch_prefill_and_match_direct_model() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let prompt = ids(101, 18, v);
    // `tower_odd.png` is 41x79 -> 4 tokens at positions 5..9 (split across chunk boundaries of 3 and grid 4).
    let img_rgb = fixture_media(5, "tower_odd.png");
    assert_eq!(
        model_inkling2::vision::image_tokens(img_rgb.rows, img_rgb.cols),
        4
    );

    let mut core = core_with_vision(t, Elem::BF16, 1, SMALL);
    assert!(core.has_vision());
    let got = request_with_media(
        &mut core,
        0,
        &prompt,
        std::slice::from_ref(&img_rgb),
        4,
        3,
        Keep::Nothing,
    );
    assert_eq!(got.reused, 0);

    // Direct model oracle: encode the same image and feed it as one RowPatch.
    let m = t.model(fresh_cx(), Elem::BF16);
    let b = backend();
    let vcfg = &vision_common::fixture().cfg;
    let tower = VisionTower::load(
        vcfg,
        &vision_common::plain_source(),
        &Uploader::new(Arc::clone(&b)),
        &b,
    )
    .unwrap();
    let scratch = VisionScratch::new(&b, vcfg, 16, Tiles::default()).unwrap();
    let px = model_inkling2::vision::preprocess(&model_inkling2::vision::Rgb {
        height: img_rgb.rows,
        width: img_rgb.cols,
        data: img_rgb.pixels.clone(),
    });
    let elem_len = u64::from(px.tokens()) * t.cfg.hidden as u64;
    let patch_view = View::new(
        b.alloc(elem_len * 4, BufKind::Scratch).unwrap(),
        Elem::F32,
        elem_len,
    );
    tower
        .encode(&m.cx, &scratch, &px, &patch_view, None)
        .unwrap();

    let mut slot = m.new_slot(CTX as u32).unwrap();
    let patch = RowPatch {
        at: 5,
        rows: &patch_view,
    };
    let mut want = vec![read_bytes(
        &m.prefill(
            &mut slot,
            &Input {
                ids: &prompt,
                patches: &[patch],
            },
            Logits::Last,
            None,
        )
        .unwrap()
        .unwrap(),
    )];
    for &id in &got.ids[..3] {
        want.push(read_bytes(&m.decode(&mut slot, &[id]).unwrap()));
    }
    assert_eq!(
        got.rows, want,
        "chunk-split image patches equal direct Model::prefill bytes"
    );

    // Text-only on the exact same ids must produce different logits (the image rows took effect).
    let text_only = request_with_media(&mut core, 0, &prompt, &[], 4, 3, Keep::Nothing);
    assert_ne!(
        got.rows, text_only.rows,
        "image rows must affect model logits"
    );

    // RGBA8 MediaItem (alpha = 255) gives byte-equal logits to RGB8.
    let rgba_pixels: Vec<u8> = img_rgb
        .pixels
        .as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2], 255])
        .collect();
    let img_rgba = MediaItem {
        pixels: rgba_pixels,
        ..img_rgb.clone()
    };
    let got_rgba = request_with_media(&mut core, 0, &prompt, &[img_rgba], 4, 7, Keep::Nothing);
    assert_eq!(got_rgba.rows, got.rows, "RGBA8 MediaItem equals RGB8 bytes");
}

/// Two different images of one size never share a prefix, while the same
/// image reuses checkpoints past (and even mid-span across) the image with cold-identical bytes (X1).
#[test]
fn two_different_images_of_one_size_never_share_a_prefix() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    // Prompt of 18 tokens; image occupies positions 6..10 (4 tokens, 41x79).
    // With SMALL (grid 4, keep 4), checkpoints of `first` land at 4, 8 (mid-image!), 12, 16, 18 -> kept: 8, 12, 16, 18.
    // Use keep: 6 so checkpoint 4 (before the image at 6) stays live even after extended prompts
    // add checkpoints at 20 and 23, letting us verify that a different image (and text-only) stops
    // at 4 (<= first_pos 6) and NEVER reuses 8, 12, 16, 18, 20, or 23.
    let policy = Policy { grid: 4, keep: 6 };
    let first = ids(201, 18, v);
    let mut extended = first.clone();
    extended.extend(ids(202, 5, v));

    let img_a = synthetic_media(6, 41, 79, [10, 40, 200]);
    let img_b = synthetic_media(6, 41, 79, [220, 30, 15]);
    assert_eq!((img_a.rows, img_a.cols), (img_b.rows, img_b.cols));
    assert_ne!(img_a.sha256, img_b.sha256);

    let mut core = core_with_vision(t, Elem::BF16, 1, policy);

    // 1. Cold request with image A.
    let a1 = request_with_media(
        &mut core,
        0,
        &first,
        std::slice::from_ref(&img_a),
        4,
        6,
        Keep::Prefix,
    );
    assert_eq!(a1.reused, 0);
    assert_eq!(core.checkpoints(0), vec![4, 8, 12, 16, 18]);
    let spans = core.ledger_spans(0);
    assert_eq!(spans.len(), 1);
    assert_eq!(
        (spans[0].first, spans[0].len, spans[0].hash),
        (6, 4, Some(img_a.sha256))
    );

    // 2. Extended prompt with the SAME image A: reuses right past the image to checkpoint 18 (X1).
    let a2 = request_with_media(
        &mut core,
        0,
        &extended,
        std::slice::from_ref(&img_a),
        4,
        5,
        Keep::Prefix,
    );
    assert_eq!(a2.reused, 18, "same image reuses checkpoint past the image");
    let mut cold_core = core_with_vision(t, Elem::BF16, 1, policy);
    let a2_cold = request_with_media(
        &mut cold_core,
        0,
        &extended,
        std::slice::from_ref(&img_a),
        4,
        5,
        Keep::Nothing,
    );
    assert_eq!(
        (&a2.ids, &a2.rows),
        (&a2_cold.ids, &a2_cold.rows),
        "X1: same-image hit matches cold"
    );

    // 3. Re-running `first` with SAME image A when checkpoint lands MID-IMAGE (at 8 of 6..10):
    // First seed a slot whose only checkpoints are 4, 8 (e.g. prompt len 10 -> checkpoints 4, 8, 10; same prompt leaves >=1 token so limit=9 -> reused=8!).
    let short = first[..10].to_vec();
    let mut mid_core = core_with_vision(t, Elem::BF16, 1, policy);
    let _ = request_with_media(
        &mut mid_core,
        0,
        &short,
        std::slice::from_ref(&img_a),
        3,
        5,
        Keep::Prefix,
    );
    let mid_hit = request_with_media(
        &mut mid_core,
        0,
        &short,
        std::slice::from_ref(&img_a),
        3,
        5,
        Keep::Prefix,
    );
    assert_eq!(
        mid_hit.reused, 8,
        "checkpoint landed mid-image at 8 of 6..10"
    );
    let mid_cold = request_with_media(
        &mut cold_core,
        0,
        &short,
        std::slice::from_ref(&img_a),
        3,
        5,
        Keep::Nothing,
    );
    assert_eq!(
        (mid_hit.ids, mid_hit.rows),
        (mid_cold.ids, mid_cold.rows),
        "X1: mid-image checkpoint hit matches cold"
    );

    // 4. DIFFERENT image B of the EXACT SAME SIZE on the EXACT SAME token ids:
    // MUST NOT share any prefix at or past position 6! Reuses only checkpoint 4 (before the image).
    let mut diff_core = core_with_vision(t, Elem::BF16, 1, policy);
    let _ = request_with_media(
        &mut diff_core,
        0,
        &first,
        std::slice::from_ref(&img_a),
        4,
        6,
        Keep::Prefix,
    );
    let b_hit = request_with_media(
        &mut diff_core,
        0,
        &extended,
        std::slice::from_ref(&img_b),
        4,
        5,
        Keep::Prefix,
    );
    assert_eq!(
        b_hit.reused, 4,
        "different image of same size must stop before first_pos=6"
    );
    let b_cold = request_with_media(
        &mut cold_core,
        0,
        &extended,
        std::slice::from_ref(&img_b),
        4,
        5,
        Keep::Nothing,
    );
    assert_eq!(
        (&b_hit.ids, &b_hit.rows),
        (&b_cold.ids, &b_cold.rows),
        "X1: different-image miss matches cold"
    );
    assert_ne!(
        b_cold.rows, a2_cold.rows,
        "image A and image B produce distinct logits"
    );

    // 5. Text-only request with the same token ids after an image request: must also stop at 4.
    let txt_hit = request_with_media(&mut diff_core, 0, &extended, &[], 4, 5, Keep::Nothing);
    assert_eq!(
        txt_hit.reused, 4,
        "text-only request must not reuse image span at 6"
    );
    let txt_cold = request_with_media(&mut cold_core, 0, &extended, &[], 4, 5, Keep::Nothing);
    assert_eq!((txt_hit.ids, txt_hit.rows), (txt_cold.ids, txt_cold.rows));
}

/// End-to-end through `EngineHandle` + `Scheduler` with `InklingCore` + `VisionTower`:
/// same image hits the prefix cache past the image; a different image of the same size does not.
#[tokio::test]
async fn engine_thread_media_prefix_reuse_and_isolation() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let first = ids(301, 14, v);
    let mut second = first.clone();
    second.extend(ids(302, 5, v));

    let img_a = fixture_media(4, "tower_odd.png"); // 41x79 -> 4 tokens at 4..8
    let img_b = synthetic_media(4, img_a.rows, img_a.cols, [240, 20, 180]);
    assert_eq!((img_a.rows, img_a.cols), (img_b.rows, img_b.cols));
    assert_ne!(img_a.sha256, img_b.sha256);

    let begins = Arc::new(Mutex::new(Vec::new()));
    let ends = Arc::new(Mutex::new(Vec::new()));
    let idle_held = Arc::new(Mutex::new(Vec::new()));
    let spy_begins = Arc::clone(&begins);
    let spy_ends = Arc::clone(&ends);
    let spy_idle = Arc::clone(&idle_held);

    let policy = Policy { grid: 4, keep: 6 };
    let metrics = Arc::new(Metrics::with_footprint_fn(CTX, 1, || Some(0)));
    let mut engine = EngineHandle::spawn(
        move || {
            let core = core_with_vision(tiny(Kind::Plain), Elem::BF16, 1, policy);
            Ok(Box::new(EngineSpy {
                inner: core,
                begins: spy_begins,
                ends: spy_ends,
                idle_held: spy_idle,
            }) as Box<dyn Core>)
        },
        SchedConfig::default(),
        Arc::clone(&metrics),
    )
    .expect("spawn vision inkling engine");
    let sched = engine.scheduler();

    // 1. Cold with image A.
    let (_ids1, _rows1, t1) =
        run_engine_job_with_media(&sched, "img_a_1", first.clone(), vec![img_a.clone()], 4).await;
    assert_eq!(t1.cached_n, 0);

    // 2. Extended prompt with SAME image A -> reuses all 14 tokens of `first`!
    let (hit_ids, hit_rows, t2) =
        run_engine_job_with_media(&sched, "img_a_2", second.clone(), vec![img_a.clone()], 4).await;
    assert_eq!(t2.cached_n, first.len() as u64);

    // 3. Same extended prompt with DIFFERENT image B of same size -> stops at checkpoint 4 (first_pos)!
    let (diff_ids, diff_rows, t3) =
        run_engine_job_with_media(&sched, "img_b", second.clone(), vec![img_b.clone()], 4).await;
    assert_eq!(
        t3.cached_n, 4,
        "different image must not reuse past first_pos=4"
    );
    assert_eq!(*begins.lock().unwrap(), vec![0, first.len(), 4]);
    engine.shutdown_and_join();

    // Cold checks (X1).
    let mut cold = core_with_vision(t, Elem::BF16, 1, policy);
    let cold_a = request_with_media(&mut cold, 0, &second, &[img_a], 4, 2048, Keep::Nothing);
    let cold_b = request_with_media(&mut cold, 0, &second, &[img_b], 4, 2048, Keep::Nothing);
    assert_eq!((hit_ids, hit_rows), (cold_a.ids, cold_a.rows));
    assert_eq!((diff_ids, diff_rows), (cold_b.ids, cold_b.rows));
}

/// Part A: `choose_slot` prefers empty slots over evicting a warm slot when `reusable == 0`,
/// and evicts the least-recently-used slot when every free slot holds a live cache.
#[test]
fn choose_slot_prefers_empty_and_lru_without_wiping_warm_cache() {
    let t = tiny(Kind::Plain);
    let mut core = core_of(t, Elem::BF16, 3, SMALL);

    let p0 = vec![1u32; 12];
    let p1 = vec![2u32; 12];
    let p2 = vec![3u32; 12];
    let p3 = vec![4u32; 12];
    let mut p0_next = p0.clone();
    p0_next.extend_from_slice(&[5, 6, 7, 8]);

    // Warm slot 0 only; slots 1 and 2 are empty.
    let _ = request(&mut core, 0, &p0, 2, 12, Keep::Prefix);
    assert_eq!(core.held(0), 12);
    assert_eq!(core.held(1), 0);
    assert_eq!(core.held(2), 0);

    // Unrelated cold prompt must pick empty slot 1, NOT overwrite warm slot 0.
    assert_eq!(core.choose_slot(&[0, 1, 2], &p1, &[]), 1);
    let _ = request(&mut core, 1, &p1, 2, 12, Keep::Prefix);

    // Next unrelated prompt must pick empty slot 2.
    assert_eq!(core.choose_slot(&[0, 1, 2], &p2, &[]), 2);
    let _ = request(&mut core, 2, &p2, 2, 12, Keep::Prefix);

    // Exact continuation of slot 0 still routes to slot 0 and refreshes its recency.
    assert_eq!(core.choose_slot(&[0, 1, 2], &p0_next, &[]), 0);
    let r0 = request(&mut core, 0, &p0_next, 2, 12, Keep::Prefix);
    assert_eq!(r0.reused, 12);

    // Now all 3 slots are warm, with recency order: slot 1 (oldest) < slot 2 < slot 0 (newest).
    // A 4th unrelated prompt must evict LRU slot 1, preserving slot 0 and slot 2.
    assert_eq!(core.choose_slot(&[0, 1, 2], &p3, &[]), 1);
}

/// Part B1: a pinned early anchor checkpoint (e.g. `<|message_user|>` boundary) survives rolling
/// `CKPT_KEEP` evictions as the conversation grows, so a later compaction still reuses the shared
/// system/tools prefix with 0-ULP cold-identical output (X1).
#[test]
fn pinned_early_anchor_survives_rolling_evictions_and_compaction_x1() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let user_tok = (v - 3) as u32;

    // Build a 30-token prompt where `user_tok` appears at index 5 (off the grid of 4).
    let mut first: Vec<u32> = ids(401, 30, v - 4);
    first[5] = user_tok;
    let mut core = core_of(t, Elem::BF16, 1, SMALL).with_anchor_token(Some(user_tok));

    let a = request(&mut core, 0, &first, 4, 7, Keep::Prefix);
    assert_eq!(a.reused, 0);
    assert_eq!(core.pinned_checkpoint(0), Some(5));
    // With keep=4 and 1 pinned anchor at 5, min-gap spread preserves anchor 5, interior midpoint 12,
    // and prompt tail [28, 30].
    assert_eq!(core.checkpoints(0), vec![5, 12, 28, 30]);

    // Simulate compaction: keep only the system+tools prefix `first[..5]` + `user_tok` + a brand-new summary.
    let mut compacted = first[..5].to_vec();
    compacted.push(user_tok);
    compacted.extend(ids(402, 11, v - 4));

    let hit = request(&mut core, 0, &compacted, 5, 6, Keep::Prefix);
    assert_eq!(hit.reused, 5, "compaction must reuse pinned anchor at 5");
    assert_eq!(core.pinned_checkpoint(0), Some(5));

    let c = cold(t, &compacted, 5);
    assert_eq!(hit.ids, c.ids, "X1 ids after pinned-anchor compaction");
    assert_eq!(
        hit.rows, c.rows,
        "X1 logits bytes after pinned-anchor compaction"
    );
}

/// Part B2: cross-slot prefix fork copies a matching checkpoint from another slot (idle OR busy,
/// BF16 and Q8 KV, and with Vision images), leaves the source slot intact, and matches cold to 0 ULP (X1).
#[test]
fn cross_slot_prefix_fork_idle_busy_q8_and_vision_matches_cold_x1() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let user_tok = (v - 3) as u32;

    // Shared 7-token system+tools prefix before `user_tok` (index 7).
    let sys: Vec<u32> = ids(501, 7, v - 4);
    let mut main_p = sys.clone();
    main_p.push(user_tok);
    main_p.extend(ids(502, 16, v - 4)); // len 24

    let mut sub_p = sys.clone();
    sub_p.push(user_tok);
    sub_p.extend(ids(503, 9, v - 4)); // len 17, diverges right after index 7 (at index 8)
    // Ensure sub_p diverges right after `user_tok`.
    if sub_p[8] == main_p[8] {
        sub_p[8] = (sub_p[8] + 1) % (v - 4) as u32;
    }

    for kv in [Elem::BF16, Elem::U8] {
        let mut core = core_of(t, kv, 3, SMALL).with_anchor_token(Some(user_tok));
        // 1. Main runs on slot 0 -> pins anchor at 7, rolling tip at 24.
        let _ = request(&mut core, 0, &main_p, 3, 8, Keep::Prefix);
        assert_eq!(core.pinned_checkpoint(0), Some(7));
        assert_eq!(core.held(0), 24);

        // 2. Subagent arrives while slots [0, 1, 2] are free:
        //    `choose_slot` MUST pick empty slot 1 (preserving main's 24-token cache in slot 0!),
        //    and `begin(1, &sub_p)` MUST cross-slot fork the pinned anchor (7 tokens) from slot 0!
        assert_eq!(core.choose_slot(&[0, 1, 2], &sub_p, &[]), 1);
        let sub_ans = request(&mut core, 1, &sub_p, 5, 6, Keep::Prefix);
        assert_eq!(
            sub_ans.reused, 7,
            "{kv:?}: subagent must fork anchor 7 from slot 0"
        );
        assert_eq!(
            core.pinned_checkpoint(1),
            Some(7),
            "{kv:?}: forked slot inherits pinned anchor"
        );
        assert_eq!(core.held(0), 24, "{kv:?}: source slot 0 stays untouched");

        let mut cold_core = core_of(t, kv, 1, SMALL);
        let sub_cold = request(&mut cold_core, 0, &sub_p, 5, 6, Keep::Nothing);
        assert_eq!(sub_ans.ids, sub_cold.ids, "{kv:?} X1 ids on idle fork");
        assert_eq!(
            sub_ans.rows, sub_cold.rows,
            "{kv:?} X1 logits bytes on idle fork"
        );

        // 3. Fork from a BUSY slot: slot 0 starts an extended turn (mid-prefill / mid-decode)
        //    while slot 2 forks `main_p`'s shared prefix from active slot 0!
        let mut main_p2 = main_p.clone();
        main_p2.extend(ids(504, 6, v - 4)); // len 30
        assert_eq!(core.choose_slot(&[0, 1, 2], &main_p2, &[]), 0);
        let r_main2 = core.begin(0, &main_p2).unwrap();
        assert_eq!(r_main2, 24, "{kv:?}: main resumes its intact slot 0 at 24");
        core.prefill(0, &main_p2[24..], true).unwrap();
        let rec0 = Recorder::default();
        let d0_first = core
            .decode(
                0,
                Step::Choose {
                    chooser: &rec0,
                    prior: &[],
                    pos: 0,
                },
            )
            .unwrap();
        // While slot 0 is actively decoding at len=30, slot 2 forks `main_p2` (checkpoint 30) from busy slot 0!
        let mut branch_p = main_p2.clone();
        branch_p.extend(ids(505, 5, v - 4)); // len 35
        let branch_ans = request(&mut core, 2, &branch_p, 4, 5, Keep::Prefix);
        assert_eq!(
            branch_ans.reused, 30,
            "{kv:?}: busy-slot fork reuses active slot 0's checkpoint 30"
        );
        assert_eq!(
            core.pinned_checkpoint(2),
            Some(7),
            "{kv:?}: busy-slot fork also copies pinned anchor 7 below 30"
        );
        let branch_cold = request(&mut cold_core, 0, &branch_p, 4, 5, Keep::Nothing);
        assert_eq!(branch_ans.ids, branch_cold.ids, "{kv:?} X1 ids busy fork");
        assert_eq!(
            branch_ans.rows, branch_cold.rows,
            "{kv:?} X1 logits busy fork"
        );

        // Slot 0 finishes decoding cleanly and still matches cold!
        let mut ids0 = d0_first;
        for pos in 1..4u64 {
            ids0.extend(
                core.decode(
                    0,
                    Step::Choose {
                        chooser: &rec0,
                        prior: &ids0,
                        pos,
                    },
                )
                .unwrap(),
            );
        }
        core.end(0, Keep::Prefix).unwrap();
        let main2_cold = request(&mut cold_core, 0, &main_p2, 4, 5, Keep::Nothing);
        assert_eq!(ids0, main2_cold.ids, "{kv:?}: busy source slot 0 intact");
        assert_eq!(
            rec0.rows.into_inner(),
            main2_cold.rows,
            "{kv:?}: busy source slot 0 logits intact"
        );
    }

    // 4. Cross-slot fork with Vision image spans: same image forks past the image (X1);
    //    different image of the exact same size does NOT fork past `first_pos`.
    let policy = Policy { grid: 4, keep: 6 };
    let img_a = synthetic_media(6, 41, 79, [20, 80, 210]);
    let img_b = synthetic_media(6, 41, 79, [230, 15, 40]);
    let first_img_p = ids(510, 16, v);
    let mut ext_img_p = first_img_p.clone();
    ext_img_p.extend(ids(511, 5, v));

    let mut vcore = core_with_vision(t, Elem::BF16, 3, policy);
    let _ = request_with_media(
        &mut vcore,
        0,
        &first_img_p,
        std::slice::from_ref(&img_a),
        3,
        6,
        Keep::Prefix,
    );
    // Fork into empty slot 1 with SAME image -> reuses 16 (past image 6..10), X1 cold-identical.
    let fork_same = request_with_media(
        &mut vcore,
        1,
        &ext_img_p,
        std::slice::from_ref(&img_a),
        4,
        5,
        Keep::Prefix,
    );
    assert_eq!(fork_same.reused, 16);
    // Fork into empty slot 2 with DIFFERENT image of same size -> stops at 4 (before first_pos=6)!
    let fork_diff = request_with_media(
        &mut vcore,
        2,
        &ext_img_p,
        std::slice::from_ref(&img_b),
        4,
        5,
        Keep::Prefix,
    );
    assert_eq!(fork_diff.reused, 4);

    let mut vcold = core_with_vision(t, Elem::BF16, 1, policy);
    let cold_same = request_with_media(&mut vcold, 0, &ext_img_p, &[img_a], 4, 5, Keep::Nothing);
    let cold_diff = request_with_media(&mut vcold, 0, &ext_img_p, &[img_b], 4, 5, Keep::Nothing);
    assert_eq!(
        (fork_same.ids, fork_same.rows),
        (cold_same.ids, cold_same.rows)
    );
    assert_eq!(
        (fork_diff.ids, fork_diff.rows),
        (cold_diff.ids, cold_diff.rows)
    );
}

/// Part C: opt-in `--reuse-decode-prefix` (off by default) checkpoints and reuses decoded rows
/// across turns, including a mid-decode checkpoint right after thinking closes so tool-call JSON
/// canonicalization still preserves thinking-block reuse.
#[test]
fn opt_in_reuse_decode_prefix_and_thinking_end_checkpoint() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let prompt = ids(601, 12, v - 4);

    // 1. Default is OFF: turn 2 only reuses `prompt.len()` (strict X1).
    let mut default_core = core_of(t, Elem::BF16, 1, SMALL);
    assert!(!default_core.reuses_decode_prefix());
    let t1_off = request(&mut default_core, 0, &prompt, 8, 6, Keep::Prefix);
    let mut next_off = prompt.clone();
    next_off.extend(&t1_off.ids);
    next_off.extend(ids(602, 5, v - 4));
    let t2_off = request(&mut default_core, 0, &next_off, 4, 6, Keep::Prefix);
    assert_eq!(t2_off.reused, prompt.len());

    // 2. Opt-in ON: turn 1 decodes 8 tokens (7 committed, 1 lazy pending). Turn 2 reuses 12 + 7 = 19!
    let mut opt_core = core_of(t, Elem::BF16, 1, SMALL).with_reuse_decode_prefix(true);
    assert!(opt_core.reuses_decode_prefix());
    let t1_on = request(&mut opt_core, 0, &prompt, 8, 6, Keep::Prefix);
    assert_eq!(opt_core.held(0), (prompt.len() + 7) as u64);
    let mut next_on = prompt.clone();
    next_on.extend(&t1_on.ids);
    next_on.extend(ids(602, 5, v - 4));
    let t2_on = request(&mut opt_core, 0, &next_on, 4, 6, Keep::Prefix);
    assert_eq!(
        t2_on.reused,
        prompt.len() + 7,
        "opt-in decode reuse skips all 7 committed decoded tokens"
    );
    assert_eq!(t2_on.ids.len(), 4);

    // 3. Thinking-end mid-decode checkpoint: force `[think_open, a, b, c, end_msg, tool_1, tool_2, tool_3, stop]`.
    //    On turn 2, mutate `tool_2` (simulating `chat_template.jinja` dictsort on tool JSON).
    //    Turn 2 must still reuse through the thinking-end checkpoint (`12 + 5 = 17` or `18`), NOT fall back to `12`!
    let think_open = (v - 2) as u32;
    let end_msg = (v - 1) as u32;
    let mut th_core = core_of(t, Elem::BF16, 1, SMALL)
        .with_reuse_decode_prefix(true)
        .with_thinking_tokens(think_open, end_msg);
    let gen_seq = vec![think_open, 2, 3, 4, end_msg, 10, 11, 12, 13];
    assert_eq!(th_core.begin(0, &prompt).unwrap(), 0);
    th_core.prefill(0, &prompt, true).unwrap();
    for &tok in &gen_seq {
        th_core.decode(0, Step::Force(&[tok])).unwrap();
    }
    th_core.end(0, Keep::Prefix).unwrap();
    // Thinking ended at index 4 (pos 12 + 5 = 17), committed when token `10` was forced; final decode at 12 + 8 = 20.
    let ckpts = th_core.checkpoints(0);
    assert!(
        ckpts.contains(&17),
        "expected thinking-end checkpoint at 17, got {ckpts:?}"
    );
    assert!(
        ckpts.contains(&20),
        "expected final decode checkpoint at 20, got {ckpts:?}"
    );

    let mut diverged = prompt.clone();
    diverged.extend_from_slice(&gen_seq);
    // Mutate `tool_2` (`11` at index 12 + 6 = 18) so full decode checkpoint 20 cannot match.
    diverged[18] = 19;
    diverged.extend(ids(603, 4, v - 4));
    let div_ans = request(&mut th_core, 0, &diverged, 3, 6, Keep::Prefix);
    assert_eq!(
        div_ans.reused, 17,
        "tool-JSON divergence must fall back to thinking-end checkpoint 17, not prompt end 12"
    );
}

/// C-Cache-1:
/// 1. End-of-turn checkpoint on EOS-terminated response reuses 100% of Turn 1's prompt +
///    generated response tokens on Turn 2 (`0` re-prefill of Turn 1 output), whereas disabling
///    decode reuse restores strict X1 prefill-only reuse.
/// 2. `choose_slot` across `C = 8` warm slots with distinct cached prefixes routes exact re-runs,
///    Turn 2 continuations, and majority-matched branches back to their own slot without stomping
///    any peer slot's cache.
#[test]
fn c_cache_1_eos_full_turn_reuse_and_c8_choose_slot_anti_stomping() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let eos = (v - 1) as u32;
    let prompt = ids(801, 14, v - 4);
    let response = ids(802, 7, v - 4);

    // 1. With `reuse_decode_prefix = true`, Turn 1 emits `response` + `eos` (so all 7 response
    //    tokens are committed and `eos` stays pending); Turn 2 reuses 100% (`14 + 7 = 21`).
    let mut core_on = core_of(t, Elem::BF16, 1, SMALL).with_reuse_decode_prefix(true);
    assert_eq!(core_on.begin(0, &prompt).unwrap(), 0);
    core_on.prefill(0, &prompt, true).unwrap();
    core_on.decode(0, Step::Force(&response)).unwrap();
    core_on.decode(0, Step::Force(&[eos])).unwrap();
    core_on.end(0, Keep::Prefix).unwrap();
    assert_eq!(core_on.held(0), (prompt.len() + response.len()) as u64);
    assert!(
        core_on
            .checkpoints(0)
            .contains(&((prompt.len() + response.len()) as u32))
    );

    let mut turn2 = prompt.clone();
    turn2.extend_from_slice(&response);
    turn2.push(eos);
    turn2.extend(ids(803, 5, v - 4));
    let t2_on = request(&mut core_on, 0, &turn2, 4, 6, Keep::Prefix);
    assert_eq!(
        t2_on.reused,
        prompt.len() + response.len(),
        "Turn 2 must reuse 100% of Turn 1 prompt + generated response"
    );

    // 2. With `reuse_decode_prefix = false` (strict X1), Turn 2 reuses only `prompt.len()` and
    //    matches a cold core to 0 ULP.
    let mut core_off = core_of(t, Elem::BF16, 1, SMALL).with_reuse_decode_prefix(false);
    assert_eq!(core_off.begin(0, &prompt).unwrap(), 0);
    core_off.prefill(0, &prompt, true).unwrap();
    core_off.decode(0, Step::Force(&response)).unwrap();
    core_off.decode(0, Step::Force(&[eos])).unwrap();
    core_off.end(0, Keep::Prefix).unwrap();
    assert_eq!(core_off.held(0), prompt.len() as u64);

    let t2_off = request(&mut core_off, 0, &turn2, 4, 6, Keep::Prefix);
    assert_eq!(t2_off.reused, prompt.len());
    let t2_cold = cold(t, &turn2, 4);
    assert_eq!((t2_off.ids, t2_off.rows), (t2_cold.ids, t2_cold.rows));

    // 3. `C = 8` unique-prompt anti-stomping: warm all 8 slots with distinct 20-token prompts
    //    (each has checkpoints [4, 8, 12, 16, 20] + 6 committed decode tokens -> held = 26).
    let mut c8 =
        core_of(t, Elem::BF16, 8, Policy { grid: 4, keep: 6 }).with_reuse_decode_prefix(true);
    let mut prompts8 = Vec::with_capacity(8);
    let mut turn2_8 = Vec::with_capacity(8);
    for slot in 0..8usize {
        let p = ids(900 + slot as u64 * 10, 20, v - 4);
        let ans = request(&mut c8, slot, &p, 7, 8, Keep::Prefix);
        let mut p_next = p.clone();
        p_next.extend_from_slice(&ans.ids);
        p_next.extend(ids(950 + slot as u64, 4, v - 4));
        prompts8.push(p);
        turn2_8.push(p_next);
    }
    let free8: Vec<usize> = (0..8).collect();
    // Arrival in reverse order (including slot 7 and slot 0):
    // - Exact re-run of `prompts8[s]` (`common == 20 >= last_prefill_end`) must pick slot `s`!
    // - Majority branch (`prompts8[s][..18] + diff`, `r = 16`, `16*2 >= 26`) must pick slot `s`!
    // - Turn 2 continuation `turn2_8[s]` (`r = 26 == held`) must pick slot `s`!
    for s in (0..8).rev() {
        assert_eq!(
            c8.choose_slot(&free8, &prompts8[s], &[]),
            s,
            "exact re-run of unique prompt {s} must route to slot {s}"
        );
        let mut branched = prompts8[s][..18].to_vec();
        branched.extend(ids(980 + s as u64, 4, v - 4));
        assert_eq!(
            c8.choose_slot(&free8, &branched, &[]),
            s,
            "majority branch of unique prompt {s} must route to slot {s} without stomping peers"
        );
        assert_eq!(
            c8.choose_slot(&free8, &turn2_8[s], &[]),
            s,
            "Turn 2 of unique prompt {s} must route to slot {s}"
        );
    }
}

/// T5: direct arithmetic invariants of `slot_eviction_score(held, idle_secs)`.
#[test]
fn slot_eviction_score_protects_deep_and_decays_stale() {
    assert_eq!(SLOT_EVICTION_DECAY_SECS, 30);

    // 422K slot idle 10s vs 1.2K slot idle 1s -> shallow slot evicted (350x cheaper).
    assert_eq!(slot_eviction_score(422_000, 10), 422_000);
    assert_eq!(slot_eviction_score(1_200, 1), 1_200);
    assert!(slot_eviction_score(422_000, 10) > slot_eviction_score(1_200, 1));

    // Equal-depth slots: older idle_secs has lower-or-equal score (strict LRU via tie-break).
    assert!(slot_eviction_score(100_000, 90) < slot_eviction_score(100_000, 5));

    // Stale deep slot (422K idle 600s -> 20,095) yields gracefully to fresh deep slot (100K idle 1s)
    // while still beating a tiny 1.2K slot idle 1s.
    assert_eq!(slot_eviction_score(422_000, 600), 20_095);
    assert_eq!(slot_eviction_score(100_000, 1), 100_000);
    assert!(slot_eviction_score(422_000, 600) < slot_eviction_score(100_000, 1));
    assert!(slot_eviction_score(422_000, 600) > slot_eviction_score(1_200, 1));

    // Extreme idle time saturates cleanly without overflow.
    assert_eq!(slot_eviction_score(422_000, u64::MAX), 0);
}

/// T5: a deep warm RAM slot paused 1s ago is protected across a burst of unrelated short prompts
/// (each arriving more recently than the deep slot); the shallow slot is repeatedly evicted while
/// the deep slot stays 100% warm for its next turn.
#[test]
fn choose_slot_protects_deep_slot_from_short_prompt_burst() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let base = Instant::now();
    let clock_secs = Arc::new(AtomicU64::new(0));
    let clock_ref = Arc::clone(&clock_secs);

    let m = t.model(fresh_cx(), Elem::BF16);
    let mut core = InklingCore::with_policy(
        m,
        1280,
        2,
        v as u32,
        vec![(v - 1) as u32],
        Policy { grid: 256, keep: 6 },
    )
    .unwrap()
    .with_clock(Arc::new(move || {
        base + Duration::from_secs(clock_ref.load(Ordering::SeqCst))
    }));

    // t = 0s: slot 0 warms a 1,000-token deep session.
    let deep = ids(1001, 1000, v - 4);
    let _ = request(&mut core, 0, &deep, 1, 256, Keep::Prefix);
    assert_eq!(core.held(0), 1000);

    // t = 1s: slot 1 warms a 50-token short prompt (strictly more recent than slot 0).
    clock_secs.store(1, Ordering::SeqCst);
    let first_short = ids(1100, 50, v - 4);
    assert_eq!(core.choose_slot(&[0, 1], &first_short, &[]), 1);
    let _ = request(&mut core, 1, &first_short, 1, 50, Keep::Prefix);
    assert_eq!(core.held(1), 50);

    // t = 2s..=9s: burst of 8 unrelated 50-token prompts must EVERY time evict shallow slot 1
    // and leave deep slot 0 untouched.
    for burst in 0..8u64 {
        clock_secs.store(2 + burst, Ordering::SeqCst);
        let short = ids(1200 + burst * 17, 50, v - 4);
        assert_eq!(
            core.choose_slot(&[0, 1], &short, &[]),
            1,
            "burst {burst}: short prompt must evict shallow slot 1, not deep slot 0"
        );
        let _ = request(&mut core, 1, &short, 1, 50, Keep::Prefix);
        assert_eq!(core.held(0), 1000, "burst {burst}: deep slot 0 stays warm");
        assert_eq!(core.held(1), 50);
    }

    // t = 10s: deep session resumes with 100% prefix reuse (1,000 cached tokens).
    clock_secs.store(10, Ordering::SeqCst);
    let mut deep_next = deep.clone();
    deep_next.extend(ids(1300, 16, v - 4));
    assert_eq!(core.choose_slot(&[0, 1], &deep_next, &[]), 0);
    let resumed = request(&mut core, 0, &deep_next, 1, 64, Keep::Prefix);
    assert_eq!(
        resumed.reused, 1000,
        "deep session must stay 100% warm across short-prompt burst"
    );
}

/// T5: equal-depth slots strictly evict LRU, and a stale deep slot idle long enough yields
/// gracefully to a fresh deep slot.
#[test]
fn choose_slot_equal_depth_lru_and_stale_deep_yields_to_fresh_deep() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let base = Instant::now();
    let clock_secs = Arc::new(AtomicU64::new(0));
    let clock_ref = Arc::clone(&clock_secs);

    let m = t.model(fresh_cx(), Elem::BF16);
    let mut core = InklingCore::with_policy(
        m,
        1280,
        3,
        v as u32,
        vec![(v - 1) as u32],
        Policy { grid: 256, keep: 6 },
    )
    .unwrap()
    .with_clock(Arc::new(move || {
        base + Duration::from_secs(clock_ref.load(Ordering::SeqCst))
    }));

    // 1. Equal-depth slots (all 120 tokens): warm slots 0 (t=0), 1 (t=5), 2 (t=10).
    let p0 = ids(1401, 120, v - 4);
    let p1 = ids(1402, 120, v - 4);
    let p2 = ids(1403, 120, v - 4);
    let p_new = ids(1404, 120, v - 4);

    let _ = request(&mut core, 0, &p0, 1, 120, Keep::Prefix);
    clock_secs.store(5, Ordering::SeqCst);
    let _ = request(&mut core, 1, &p1, 1, 120, Keep::Prefix);
    clock_secs.store(10, Ordering::SeqCst);
    let _ = request(&mut core, 2, &p2, 1, 120, Keep::Prefix);

    // Refresh slot 0 at t=15 with same length (120) so recency is: slot 1 < slot 2 < slot 0.
    clock_secs.store(15, Ordering::SeqCst);
    let _ = request(&mut core, 0, &p0, 1, 120, Keep::Prefix);
    assert_eq!(core.held(0), 120);
    assert_eq!(core.held(1), 120);
    assert_eq!(core.held(2), 120);

    // Within same <30s decay bucket (t=20): equal score, tie-break `last_used` -> evicts LRU slot 1.
    clock_secs.store(20, Ordering::SeqCst);
    assert_eq!(
        core.choose_slot(&[0, 1, 2], &p_new, &[]),
        1,
        "equal-depth slots must evict strict LRU (slot 1)"
    );

    // Across decay buckets (t=100): slot 1 (idle 95s -> score 30) still beats slot 2 (idle 90s ->
    // score 30, newer tick) and slot 0 (idle 85s -> score 40) -> still evicts LRU slot 1.
    clock_secs.store(100, Ordering::SeqCst);
    assert_eq!(
        core.choose_slot(&[0, 1, 2], &p_new, &[]),
        1,
        "equal-depth slots remain strict LRU across decay buckets"
    );

    // 2. Stale deep slot yields gracefully to a fresh deep slot after long idle decay.
    let clock2 = Arc::new(AtomicU64::new(0));
    let clock2_ref = Arc::clone(&clock2);
    let m2 = t.model(fresh_cx(), Elem::BF16);
    let mut core2 = InklingCore::with_policy(
        m2,
        1280,
        2,
        v as u32,
        vec![(v - 1) as u32],
        Policy { grid: 256, keep: 6 },
    )
    .unwrap()
    .with_clock(Arc::new(move || {
        base + Duration::from_secs(clock2_ref.load(Ordering::SeqCst))
    }));

    let deep_old = ids(1501, 1000, v - 4);
    let deep_fresh = ids(1502, 200, v - 4);
    let unrelated = ids(1503, 100, v - 4);

    // t = 0s: slot 0 holds 1,000 tokens.
    let _ = request(&mut core2, 0, &deep_old, 1, 256, Keep::Prefix);
    assert_eq!(core2.held(0), 1000);

    // t = 5s: slot 1 holds 200 tokens; at t = 10s deep slot 0 (score=1000) beats slot 1 (score=200).
    clock2.store(5, Ordering::SeqCst);
    let _ = request(&mut core2, 1, &deep_fresh, 1, 200, Keep::Prefix);
    assert_eq!(core2.held(1), 200);
    clock2.store(10, Ordering::SeqCst);
    assert_eq!(
        core2.choose_slot(&[0, 1], &unrelated, &[]),
        1,
        "briefly idle 1,000-tok slot protects against 200-tok slot"
    );

    // t = 599s: slot 1 is refreshed; at t = 600s slot 0 has been idle 600s (score = 1000/21 = 47)
    // vs fresh slot 1 idle 1s (score = 200/1 = 200) -> stale slot 0 yields cleanly!
    clock2.store(599, Ordering::SeqCst);
    let _ = request(&mut core2, 1, &deep_fresh, 1, 200, Keep::Prefix);
    clock2.store(600, Ordering::SeqCst);
    assert_eq!(
        core2.choose_slot(&[0, 1], &unrelated, &[]),
        0,
        "stale 1,000-tok slot idle 600s must yield to fresh 200-tok slot idle 1s"
    );
}
