#![cfg(target_os = "macos")]
//! End-to-end speculative decoding tests over `InklingCore`, `draft_round`,
//! `Walk`, `Turn`, and `EngineHandle` on the tiny Inkling fixture (no real model weights).
//!
//! Covers:
//! - Exactness (greedy and sampled, BF16 and 8-bit KV) across `ScriptedSource`,
//!   `OracleSource` (`wrong = 0.0, 0.25, 0.5, 1.0`), `RandomSource`, and a real `GpuDrafter`.
//! - Budget (`max_tokens`) cuts at 1, 2, 3, 5, 8, 9, 13.
//! - Turn end (EOS), forced tokens (`tool_choice`), and Inkling tool calls (`parallel_tool_calls:
//!   false`) inside a round via `Walk`.
//! - Prefix reuse (X1) and `Keep::Prefix` after drafted requests with a `GpuDrafter`.
//! - Two concurrent slots drafting in parallel equal each solo plain.
//! - `enable_drafter: false` decodes plain (`draft_n == 0`) with identical output.

#[path = "../../model-inkling2/tests/modelkit/mod.rs"]
mod modelkit;

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use chat::detok::ByteTable;
use chat::family::{ChatFamily, Inkling2};
use chat::output::{Mode, OutputConfig};
use chat::sampler::Sampler;
use chat::types::{Event, Finish, Next, Params, ToolDef};
use dflash::config::{Pin, admit_config};
use dflash::testkit::tiny::{config_json, random_tensors};
use dflash::{
    ChainSource, DeviceWeights, GpuDrafter, Kit as DfKit, OracleSource, RandomSource,
    ScriptedSource,
};
use gpu_rt::Elem;
use model_inkling2::Model;
use model_inkling2::ckpt::Policy;
use model_inkling2::taps::target_facts;
use modelkit::{B, Kind, Tiny, fresh_cx, ids, tiny};
use serve::engine_thread::EngineHandle;
use serve::inkling_core::InklingCore;
use serve::metrics::Metrics;
use serve::sched::{JobRequest, SchedConfig, Scheduler};
use serve::seam::{Chooser, Core, CoreError, Row, SpecStep, WalkNext, WalkOutcome, WalkStep};
use serve::turn::{OutputMachine, SamplerChooser, TurnEvent, TurnTimings};
use tokenizers::Tokenizer;

const CTX: u64 = 128;
const SMALL: Policy = Policy { grid: 4, keep: 4 };

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn tiny_drafter_with_dtype(
    m: &Model<B>,
    seed: u64,
    dtype: dflash::DrafterWeightDtype,
) -> Arc<GpuDrafter<B>> {
    let nv = m.visits.len() as u32;
    let tap_ids = vec![1, 5, 11, nv];
    let mask_id = (m.cfg.unpadded_vocab - 2) as u32;
    let facts = target_facts(&m.cfg, tap_ids, mask_id);
    let pin = Pin {
        name: "tiny-inkling-dflash2",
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
    let w = match dtype {
        dflash::DrafterWeightDtype::Bf16 => {
            DeviceWeights::from_bits(m.cx.backend().as_ref(), &cfg, |name| bits[name].clone())
        }
        dflash::DrafterWeightDtype::Int8 => {
            DeviceWeights::from_bits_i8(m.cx.backend().as_ref(), &cfg, |name| bits[name].clone())
        }
    }
    .expect("upload tiny drafter");
    let kit = DfKit::new(Arc::clone(&m.cx.ops));
    Arc::new(GpuDrafter::new(kit, cfg, w))
}

fn tiny_drafter_for(m: &Model<B>, seed: u64) -> Arc<GpuDrafter<B>> {
    tiny_drafter_with_dtype(m, seed, dflash::DrafterWeightDtype::Bf16)
}

fn tiny_drafter_i8_for(m: &Model<B>, seed: u64) -> Arc<GpuDrafter<B>> {
    tiny_drafter_with_dtype(m, seed, dflash::DrafterWeightDtype::Int8)
}

/// Chooser wrapper that records every logits row's exact bytes before delegating to `inner`.
struct RecordingChooser<C> {
    inner: C,
    rows: Arc<Mutex<Vec<Vec<u8>>>>,
}

impl<C: Chooser> Chooser for RecordingChooser<C> {
    fn choose(&self, pos: u64, prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
        let l = row.logits()?;
        self.rows
            .lock()
            .unwrap()
            .push(l.iter().flat_map(|f| f.to_le_bytes()).collect());
        self.inner.choose(pos, prior, row)
    }

    fn draft_hint(&self) -> Option<&Sampler> {
        self.inner.draft_hint()
    }
}

struct GreedyChooser;
impl Chooser for GreedyChooser {
    fn choose(&self, _pos: u64, _prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
        row.argmax()
    }
}

/// OutputMachine that records every decided id, optionally stops on a set of EOS ids, and
/// optionally forces an initial sequence of token ids (`tool_choice` simulation).
struct RecordOutput {
    ids: Arc<Mutex<Vec<u32>>>,
    stop_ids: Vec<u32>,
    forced: VecDeque<u32>,
    ended: bool,
    count: u64,
}

impl RecordOutput {
    fn new(ids: Arc<Mutex<Vec<u32>>>) -> Self {
        Self {
            ids,
            stop_ids: Vec::new(),
            forced: VecDeque::new(),
            ended: false,
            count: 0,
        }
    }

    fn with_stop(mut self, stop: u32) -> Self {
        self.stop_ids.push(stop);
        self
    }

    fn with_forced(mut self, forced: Vec<u32>) -> Self {
        self.forced = forced.into();
        self
    }
}

impl OutputMachine for RecordOutput {
    fn next(&self) -> Next {
        if self.ended {
            Next::End
        } else if let Some(&id) = self.forced.front() {
            Next::Force(id)
        } else {
            Next::Free
        }
    }

    fn push(&mut self, id: u32) -> Vec<Event> {
        if self.forced.front() == Some(&id) {
            self.forced.pop_front();
        }
        if self.stop_ids.contains(&id) {
            self.ended = true;
            return vec![Event::End(Finish::Stop)];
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
}

#[derive(Debug)]
struct RunResult {
    ids: Vec<u32>,
    rows: Vec<Vec<u8>>,
    finish: Finish,
    timings: TurnTimings,
}

#[allow(clippy::too_many_arguments)]
async fn run_job(
    sched: &Scheduler,
    prompt: Vec<u32>,
    budget: u32,
    chooser: Box<dyn Chooser + Send>,
    output: Box<dyn OutputMachine>,
    ids_out: Arc<Mutex<Vec<u32>>>,
    rows_out: Arc<Mutex<Vec<Vec<u8>>>>,
    enable_drafter: bool,
) -> RunResult {
    let mut grant = sched
        .submit(JobRequest {
            id: "req".into(),
            prompt,
            media: Vec::new(),
            budget,
            chooser,
            output,
            enable_drafter,
            collect_confidence: false,
        })
        .await
        .expect("slot granted");
    let mut finish = None;
    let mut timings = None;
    while let Some(ev) = grant.recv().await {
        match ev {
            TurnEvent::Output(_) | TurnEvent::OutputLogprobs { .. } => {}
            TurnEvent::Done {
                finish: f,
                timings: t,
            } => {
                grant.disarm();
                finish = Some(f);
                timings = Some(t);
                break;
            }
            TurnEvent::Error(e) => panic!("unexpected engine error: {e}"),
        }
    }
    RunResult {
        ids: ids_out.lock().unwrap().clone(),
        rows: rows_out.lock().unwrap().clone(),
        finish: finish.expect("finish"),
        timings: timings.expect("timings"),
    }
}

async fn run_plain_greedy(t: &Tiny, kv: Elem, prompt: &[u32], budget: u32) -> RunResult {
    let metrics = Arc::new(Metrics::new(CTX, 1));
    let kind = t.kind;
    let handle = EngineHandle::spawn(
        move || {
            let t = tiny(kind);
            let m = t.model(fresh_cx(), kv);
            let v = t.cfg.unpadded_vocab as u32;
            let core = InklingCore::with_policy(m, CTX, 1, v, vec![v - 1], SMALL)
                .map_err(|e| CoreError::Backend(e.to_string()))?;
            Ok(Box::new(core) as Box<dyn Core>)
        },
        SchedConfig::default(),
        Arc::clone(&metrics),
    )
    .unwrap();
    let sched = handle.scheduler();
    let ids_out = Arc::new(Mutex::new(Vec::new()));
    let rows_out = Arc::new(Mutex::new(Vec::new()));
    let res = run_job(
        &sched,
        prompt.to_vec(),
        budget,
        Box::new(RecordingChooser {
            inner: GreedyChooser,
            rows: Arc::clone(&rows_out),
        }),
        Box::new(RecordOutput::new(Arc::clone(&ids_out))),
        ids_out,
        rows_out,
        false,
    )
    .await;
    drop(handle);
    res
}

/// Greedy drafted decoding matches plain decoding in exact token IDs and
/// exact logits row bytes across scripted, oracle (0%, 25%, 50%, 100% wrong), random, and real
/// `GpuDrafter` — for BF16 & 8-bit KV stores.
#[tokio::test]
async fn drafted_greedy_equals_plain_across_all_sources_and_real_gpu_drafter() {
    for (kind, kv) in [(Kind::Plain, Elem::BF16), (Kind::Plain, Elem::U8)] {
        let t = tiny(kind);
        let prompt = ids(501, 11, t.cfg.unpadded_vocab);
        let budget = 20u32;
        let plain = run_plain_greedy(t, kv, &prompt, budget).await;
        assert_eq!(plain.ids.len(), budget as usize);
        assert_eq!(plain.rows.len(), budget as usize);
        assert_eq!(plain.timings.draft_n, 0);

        // 1. OracleSource across corruption rates (full acceptance, partial, zero) + Random + Scripted.
        let v = t.cfg.unpadded_vocab as u32;
        let scripted_chains = vec![
            plain.ids[1..4].to_vec(),                            // 3 exact matches
            vec![plain.ids[5], (plain.ids[6] + 1) % v, 0, 1, 2], // 1 match then mismatch
            vec![(plain.ids[8] + 2) % v, 3, 4],                  // 0 matches
            plain.ids[10..17].to_vec(),                          // 7 exact matches + bonus!
        ];
        type SourceFactory = Box<dyn FnOnce() -> Box<dyn ChainSource> + Send>;
        let cases: Vec<(&str, SourceFactory)> = vec![
            (
                "scripted",
                Box::new(move || Box::new(ScriptedSource::new(scripted_chains).with_max_draft(7))),
            ),
            {
                let truth = plain.ids.clone();
                let plen = prompt.len();
                (
                    "oracle_0.0",
                    Box::new(move || Box::new(OracleSource::new(truth, plen, 0.0, v, 7, 11))),
                )
            },
            {
                let truth = plain.ids.clone();
                let plen = prompt.len();
                (
                    "oracle_0.25",
                    Box::new(move || Box::new(OracleSource::new(truth, plen, 0.25, v, 7, 12))),
                )
            },
            {
                let truth = plain.ids.clone();
                let plen = prompt.len();
                (
                    "oracle_0.5",
                    Box::new(move || Box::new(OracleSource::new(truth, plen, 0.5, v, 7, 13))),
                )
            },
            {
                let truth = plain.ids.clone();
                let plen = prompt.len();
                (
                    "oracle_1.0",
                    Box::new(move || Box::new(OracleSource::new(truth, plen, 1.0, v, 7, 14))),
                )
            },
            (
                "random",
                Box::new(move || Box::new(RandomSource::new(15, v, 7))),
            ),
        ];

        for (label, make_src) in cases {
            let metrics = Arc::new(Metrics::new(CTX, 1));
            let handle = EngineHandle::spawn(
                move || {
                    let t = tiny(kind);
                    let m = t.model(fresh_cx(), kv);
                    let v = t.cfg.unpadded_vocab as u32;
                    let core = InklingCore::with_chain_sources(
                        m,
                        CTX,
                        1,
                        v,
                        vec![v - 1],
                        SMALL,
                        vec![make_src()],
                    )
                    .map_err(|e| CoreError::Backend(e.to_string()))?
                    .with_always_draft();
                    Ok(Box::new(core) as Box<dyn Core>)
                },
                SchedConfig::default(),
                Arc::clone(&metrics),
            )
            .unwrap();
            let sched = handle.scheduler();
            assert!(sched.has_drafter());
            let ids_out = Arc::new(Mutex::new(Vec::new()));
            let rows_out = Arc::new(Mutex::new(Vec::new()));
            let got = run_job(
                &sched,
                prompt.clone(),
                budget,
                Box::new(RecordingChooser {
                    inner: GreedyChooser,
                    rows: Arc::clone(&rows_out),
                }),
                Box::new(RecordOutput::new(Arc::clone(&ids_out))),
                ids_out,
                rows_out,
                true,
            )
            .await;
            assert_eq!(got.ids, plain.ids, "{kind:?}/{kv:?}/{label}: ids");
            assert_eq!(
                got.rows, plain.rows,
                "{kind:?}/{kv:?}/{label}: logits bytes"
            );
            assert!(got.timings.draft_n > 0, "{label}: must have drafted");
            let snap = metrics.snapshot();
            assert!(snap.spec_decode_num_drafts_total > 0);
            assert_eq!(snap.spec_decode_num_draft_tokens_total, got.timings.draft_n);
            assert_eq!(
                snap.spec_decode_num_accepted_tokens_total,
                got.timings.draft_accepted_n
            );
            if label == "oracle_0.0" {
                assert_eq!(
                    got.timings.draft_accepted_n, got.timings.draft_n,
                    "perfect oracle accepts 100%"
                );
            }
            if label == "oracle_1.0" {
                assert_eq!(
                    got.timings.draft_accepted_n, 0,
                    "all-wrong oracle accepts 0"
                );
            }
            drop(handle);
        }

        // 2. Real GPU drafter (tiny DFlash2 weights, real taps, real GpuRing).
        let metrics = Arc::new(Metrics::new(CTX, 1));
        let handle = EngineHandle::spawn(
            move || {
                let t = tiny(kind);
                let m = t.model(fresh_cx(), kv);
                let drafter = tiny_drafter_for(&m, 77);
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
        let sched = handle.scheduler();
        assert!(sched.has_drafter());
        let ids_out = Arc::new(Mutex::new(Vec::new()));
        let rows_out = Arc::new(Mutex::new(Vec::new()));
        let got = run_job(
            &sched,
            prompt.clone(),
            budget,
            Box::new(RecordingChooser {
                inner: GreedyChooser,
                rows: Arc::clone(&rows_out),
            }),
            Box::new(RecordOutput::new(Arc::clone(&ids_out))),
            ids_out,
            rows_out,
            true,
        )
        .await;
        assert_eq!(got.ids, plain.ids, "{kind:?}/{kv:?}/gpu_drafter: ids");
        assert_eq!(
            got.rows, plain.rows,
            "{kind:?}/{kv:?}/gpu_drafter: logits bytes"
        );
        assert!(got.timings.draft_n > 0);
        let snap = metrics.snapshot();
        assert!(snap.spec_decode_num_drafts_total > 0);
        assert_eq!(snap.spec_decode_num_draft_tokens_total, got.timings.draft_n);
        drop(handle);
    }
}

/// Sampled decoding with temperature, top_k, top_p, min_p, penalties,
/// and logit_bias produces identical token IDs and logits bytes for every seed, drafter on vs off.
#[tokio::test]
async fn drafted_sampled_equals_plain_per_seed() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab as u32;
    let prompt = ids(601, 10, t.cfg.unpadded_vocab);
    let budget = 14u32;

    let param_sets = [
        Params {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 20,
            ..Params::default()
        },
        Params {
            temperature: 1.4,
            min_p: 0.05,
            repetition_penalty: 1.2,
            presence_penalty: 0.4,
            frequency_penalty: 0.3,
            logit_bias: vec![(3, 2.5), (7, -3.0)],
            ..Params::default()
        },
    ];

    for (pi, params) in param_sets.iter().enumerate() {
        for seed in [1u64, 42, 9999] {
            let p_plain = params.clone();
            let m_plain = Arc::new(Metrics::new(CTX, 1));
            let h_plain = EngineHandle::spawn(
                move || {
                    let t = tiny(Kind::Plain);
                    let m = t.model(fresh_cx(), Elem::BF16);
                    let v = t.cfg.unpadded_vocab as u32;
                    let core = InklingCore::with_policy(m, CTX, 1, v, vec![v - 1], SMALL)
                        .map_err(|e| CoreError::Backend(e.to_string()))?;
                    Ok(Box::new(core) as Box<dyn Core>)
                },
                SchedConfig::default(),
                m_plain,
            )
            .unwrap();
            let ids_p = Arc::new(Mutex::new(Vec::new()));
            let rows_p = Arc::new(Mutex::new(Vec::new()));
            let plain = run_job(
                &h_plain.scheduler(),
                prompt.clone(),
                budget,
                Box::new(RecordingChooser {
                    inner: SamplerChooser::new(Sampler::new(p_plain, seed, v, vec![])),
                    rows: Arc::clone(&rows_p),
                }),
                Box::new(RecordOutput::new(Arc::clone(&ids_p))),
                ids_p,
                rows_p,
                false,
            )
            .await;
            drop(h_plain);

            // Compare against BOTH OracleSource(wrong=0.4) and real GpuDrafter!
            for use_gpu in [false, true] {
                let truth = plain.ids.clone();
                let plen = prompt.len();
                let p_draft = params.clone();
                let m_draft = Arc::new(Metrics::new(CTX, 1));
                let h_draft = EngineHandle::spawn(
                    move || {
                        let t = tiny(Kind::Plain);
                        let m = t.model(fresh_cx(), Elem::BF16);
                        let v = t.cfg.unpadded_vocab as u32;
                        let core = if use_gpu {
                            let drafter = tiny_drafter_for(&m, seed + 100);
                            InklingCore::with_drafter(m, CTX, 1, v, vec![v - 1], SMALL, drafter)
                        } else {
                            let src: Box<dyn ChainSource> =
                                Box::new(OracleSource::new(truth, plen, 0.4, v, 7, seed + 50));
                            InklingCore::with_chain_sources(
                                m,
                                CTX,
                                1,
                                v,
                                vec![v - 1],
                                SMALL,
                                vec![src],
                            )
                        }
                        .map_err(|e| CoreError::Backend(e.to_string()))?
                        .with_always_draft();
                        Ok(Box::new(core) as Box<dyn Core>)
                    },
                    SchedConfig::default(),
                    m_draft,
                )
                .unwrap();
                let ids_d = Arc::new(Mutex::new(Vec::new()));
                let rows_d = Arc::new(Mutex::new(Vec::new()));
                let drafted = run_job(
                    &h_draft.scheduler(),
                    prompt.clone(),
                    budget,
                    Box::new(RecordingChooser {
                        inner: SamplerChooser::new(Sampler::new(p_draft, seed, v, vec![])),
                        rows: Arc::clone(&rows_d),
                    }),
                    Box::new(RecordOutput::new(Arc::clone(&ids_d))),
                    ids_d,
                    rows_d,
                    true,
                )
                .await;
                assert_eq!(
                    drafted.ids, plain.ids,
                    "params {pi} seed {seed} gpu={use_gpu}: ids"
                );
                assert_eq!(
                    drafted.rows, plain.rows,
                    "params {pi} seed {seed} gpu={use_gpu}: logits bytes"
                );
                assert!(drafted.timings.draft_n > 0);
                drop(h_draft);
            }
        }
    }
}

/// `m` is cut by `max_tokens` (budget = 1, 2, 3, 5, 8, 9, 13) and output matches
/// plain decode in ids and logits bytes.
#[tokio::test]
async fn budget_cuts_mid_round_and_matches_plain() {
    let t = tiny(Kind::Plain);
    let prompt = ids(701, 10, t.cfg.unpadded_vocab);
    let full = run_plain_greedy(t, Elem::BF16, &prompt, 13).await;

    for budget in [1u32, 2, 3, 5, 8, 9, 13] {
        let truth = full.ids.clone();
        let plen = prompt.len();
        let metrics = Arc::new(Metrics::new(CTX, 1));
        let handle = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), Elem::BF16);
                let v = t.cfg.unpadded_vocab as u32;
                let src: Box<dyn ChainSource> =
                    Box::new(OracleSource::new(truth, plen, 0.0, v, 7, 1));
                let core =
                    InklingCore::with_chain_sources(m, CTX, 1, v, vec![v - 1], SMALL, vec![src])
                        .map_err(|e| CoreError::Backend(e.to_string()))?
                        .with_always_draft();
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            metrics,
        )
        .unwrap();
        let ids_out = Arc::new(Mutex::new(Vec::new()));
        let rows_out = Arc::new(Mutex::new(Vec::new()));
        let got = run_job(
            &handle.scheduler(),
            prompt.clone(),
            budget,
            Box::new(RecordingChooser {
                inner: GreedyChooser,
                rows: Arc::clone(&rows_out),
            }),
            Box::new(RecordOutput::new(Arc::clone(&ids_out))),
            ids_out,
            rows_out,
            true,
        )
        .await;
        assert_eq!(got.finish, Finish::Length, "budget {budget}");
        assert_eq!(got.timings.predicted_n, u64::from(budget));
        assert_eq!(got.ids, full.ids[..budget as usize], "budget {budget}: ids");
        assert_eq!(
            got.rows,
            full.rows[..budget as usize],
            "budget {budget}: logits"
        );
        // Budget 1 needs only the prefill-logits root; budget 2 needs root + 1 plain feed of root
        // (drafting a token would never be reached). Budget >= 3 drafts.
        if budget <= 2 {
            assert_eq!(got.timings.draft_n, 0, "budget {budget} must not draft");
        } else {
            assert!(got.timings.draft_n > 0, "budget {budget} must draft");
        }
        drop(handle);
    }
}

/// Forced tokens and stop strings mid-round:
/// 1. A turn end (EOS) inside a round stops the walk immediately (no post-EOS tokens chosen).
/// 2. Forced tokens (`tool_choice`, `Next::Force`) never trigger a draft round, then free tokens
///    resume drafting and match plain decode byte-for-byte.
#[tokio::test]
async fn turn_end_and_forced_tokens_inside_a_round() {
    let t = tiny(Kind::Plain);
    let prompt = ids(801, 10, t.cfg.unpadded_vocab);
    let full = run_plain_greedy(t, Elem::BF16, &prompt, 12).await;

    // 1. EOS occurs at generated index 3 (mid-way through round 1's 7-token chain!).
    let stop_tok = full.ids[3];
    let stop_pos = full.ids.iter().position(|&id| id == stop_tok).unwrap();
    assert!((1..=3).contains(&stop_pos));

    let truth = full.ids.clone();
    let plen = prompt.len();
    let metrics = Arc::new(Metrics::new(CTX, 1));
    let handle = EngineHandle::spawn(
        move || {
            let t = tiny(Kind::Plain);
            let m = t.model(fresh_cx(), Elem::BF16);
            let v = t.cfg.unpadded_vocab as u32;
            let src: Box<dyn ChainSource> = Box::new(OracleSource::new(truth, plen, 0.0, v, 7, 1));
            let core = InklingCore::with_chain_sources(m, CTX, 1, v, vec![v - 1], SMALL, vec![src])
                .map_err(|e| CoreError::Backend(e.to_string()))?
                .with_always_draft();
            Ok(Box::new(core) as Box<dyn Core>)
        },
        SchedConfig::default(),
        metrics,
    )
    .unwrap();
    let ids_out = Arc::new(Mutex::new(Vec::new()));
    let rows_out = Arc::new(Mutex::new(Vec::new()));
    let got = run_job(
        &handle.scheduler(),
        prompt.clone(),
        20,
        Box::new(RecordingChooser {
            inner: GreedyChooser,
            rows: Arc::clone(&rows_out),
        }),
        Box::new(RecordOutput::new(Arc::clone(&ids_out)).with_stop(stop_tok)),
        ids_out,
        rows_out,
        true,
    )
    .await;
    assert_eq!(got.finish, Finish::Stop);
    assert_eq!(got.ids, full.ids[..stop_pos]);
    // Chooser was called for positions 0..=stop_pos (inclusive of EOS), NEVER past EOS!
    assert_eq!(got.rows.len(), stop_pos + 1);
    assert_eq!(got.rows, full.rows[..=stop_pos]);
    drop(handle);

    // 2. Forced tokens (3 tokens forced via Next::Force, then 10 free tokens):
    let forced = vec![5u32, 11, 17];
    // Plain reference with same forced tokens:
    let h_plain = EngineHandle::spawn(
        move || {
            let t = tiny(Kind::Plain);
            let m = t.model(fresh_cx(), Elem::BF16);
            let v = t.cfg.unpadded_vocab as u32;
            let core = InklingCore::with_policy(m, CTX, 1, v, vec![v - 1], SMALL)
                .map_err(|e| CoreError::Backend(e.to_string()))?;
            Ok(Box::new(core) as Box<dyn Core>)
        },
        SchedConfig::default(),
        Arc::new(Metrics::new(CTX, 1)),
    )
    .unwrap();
    let ids_p = Arc::new(Mutex::new(Vec::new()));
    let rows_p = Arc::new(Mutex::new(Vec::new()));
    let plain_f = run_job(
        &h_plain.scheduler(),
        prompt.clone(),
        13,
        Box::new(RecordingChooser {
            inner: GreedyChooser,
            rows: Arc::clone(&rows_p),
        }),
        Box::new(RecordOutput::new(Arc::clone(&ids_p)).with_forced(forced.clone())),
        ids_p,
        rows_p,
        false,
    )
    .await;
    drop(h_plain);

    // Drafted with GpuDrafter and the exact same forced tokens:
    let h_draft = EngineHandle::spawn(
        move || {
            let t = tiny(Kind::Plain);
            let m = t.model(fresh_cx(), Elem::BF16);
            let drafter = tiny_drafter_for(&m, 88);
            let v = t.cfg.unpadded_vocab as u32;
            let core = InklingCore::with_drafter(m, CTX, 1, v, vec![v - 1], SMALL, drafter)
                .map_err(|e| CoreError::Backend(e.to_string()))?
                .with_always_draft();
            Ok(Box::new(core) as Box<dyn Core>)
        },
        SchedConfig::default(),
        Arc::new(Metrics::new(CTX, 1)),
    )
    .unwrap();
    let ids_d = Arc::new(Mutex::new(Vec::new()));
    let rows_d = Arc::new(Mutex::new(Vec::new()));
    let draft_f = run_job(
        &h_draft.scheduler(),
        prompt.clone(),
        13,
        Box::new(RecordingChooser {
            inner: GreedyChooser,
            rows: Arc::clone(&rows_d),
        }),
        Box::new(RecordOutput::new(Arc::clone(&ids_d)).with_forced(forced.clone())),
        ids_d,
        rows_d,
        true,
    )
    .await;
    assert_eq!(draft_f.ids, plain_f.ids);
    assert_eq!(draft_f.rows, plain_f.rows);
    assert_eq!(draft_f.timings.forced_tokens, 3);
    assert!(draft_f.timings.draft_n > 0);
    drop(h_draft);
}

/// A real Inkling 2 tool call (and `parallel_tool_calls: false` ending mid-round)
/// processed through `Walk::decided` produces identical `Event`s and `Finish::ToolCalls` as plain
/// decoding, and never chooses a token past the turn end.
#[tokio::test]
async fn inkling_tool_call_and_turn_end_inside_a_draft_round() {
    let tok_path = repo_root().join("fixtures/tok/inkling2-toy/tokenizer.json");
    let tok = Tokenizer::from_file(&tok_path).unwrap();
    let specials = Arc::new(Inkling2.specials(&tok, vec![200_006]).unwrap());
    let table = Arc::new(ByteTable::from_tokenizer(&tok));

    let script = r#"<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Athens"}}<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Rome"}}<|end_message|><|content_model_end_sampling|>"#;
    let stream_ids: Vec<u32> = tok.encode(script, false).unwrap().get_ids().to_vec();
    assert!(stream_ids.len() > 16);

    // Mock Core that emits `stream_ids` in 8-token walked rounds (simulating 7 accepted drafts per
    // round) when `draft == true`, and 1 token per call when `draft == false`.
    struct WalkMockCore {
        ids: Vec<u32>,
        cursor: usize,
        rounds_run: Arc<Mutex<u64>>,
        tokens_chosen: Arc<Mutex<usize>>,
        draft_mode: bool,
    }
    impl Core for WalkMockCore {
        fn info(&self) -> serve::seam::CoreInfo {
            serve::seam::CoreInfo {
                vocab_rows: 200_058,
                defined_vocab: 200_058,
                ctx_size: 4096,
                slots: 1,
                chunk: 2048,
                stop_ids: vec![200_006],
            }
        }
        fn has_drafter(&self) -> bool {
            self.draft_mode
        }
        fn begin(&mut self, _slot: usize, _prompt: &[u32]) -> Result<usize, CoreError> {
            self.cursor = 0;
            Ok(0)
        }
        fn prefill(&mut self, _slot: usize, _ids: &[u32], _last: bool) -> Result<(), CoreError> {
            Ok(())
        }
        fn decode(
            &mut self,
            _slot: usize,
            step: serve::seam::Step<'_>,
        ) -> Result<Vec<u32>, CoreError> {
            match step {
                serve::seam::Step::Force(ids) => Ok(ids.to_vec()),
                serve::seam::Step::Choose { .. } => {
                    let tok = self.ids.get(self.cursor).copied().unwrap_or(200_006);
                    self.cursor += 1;
                    *self.tokens_chosen.lock().unwrap() += 1;
                    Ok(vec![tok])
                }
            }
        }
        fn decode_walk(
            &mut self,
            _slot: usize,
            step: WalkStep<'_>,
        ) -> Result<WalkOutcome, CoreError> {
            let max_step = if self.draft_mode && step.draft { 8 } else { 1 };
            let mut run = Vec::new();
            for _ in 0..max_step {
                let tok = self.ids.get(self.cursor).copied().unwrap_or(200_006);
                self.cursor += 1;
                *self.tokens_chosen.lock().unwrap() += 1;
                run.push(tok);
                if step.walk.decided(tok) == WalkNext::Stop {
                    break;
                }
            }
            let spec = if self.draft_mode && step.draft && run.len() > 1 {
                *self.rounds_run.lock().unwrap() += 1;
                SpecStep {
                    rounds: 1,
                    drafted: (max_step - 1) as u64,
                    accepted: (run.len() - 1) as u64,
                    plain_ticks: 0,
                }
            } else {
                SpecStep::default()
            };
            Ok(WalkOutcome { run, spec })
        }
        fn end(&mut self, _slot: usize, _keep: serve::seam::Keep) -> Result<(), CoreError> {
            Ok(())
        }
        fn held(&self, _slot: usize) -> u64 {
            self.cursor as u64
        }
    }

    for parallel_tool_calls in [true, false] {
        let mut results = Vec::new();
        for draft_mode in [false, true] {
            let rounds_run = Arc::new(Mutex::new(0u64));
            let tokens_chosen = Arc::new(Mutex::new(0usize));
            let core = WalkMockCore {
                ids: stream_ids.clone(),
                cursor: 0,
                rounds_run: Arc::clone(&rounds_run),
                tokens_chosen: Arc::clone(&tokens_chosen),
                draft_mode,
            };
            let handle = EngineHandle::spawn_with_core(
                core,
                SchedConfig::default(),
                Arc::new(Metrics::new(4096, 1)),
            );
            let out_cfg = OutputConfig {
                mode: Mode::Chat,
                tools: vec![ToolDef {
                    name: "get_weather".into(),
                    description: None,
                    parameters: None,
                    strict: None,
                }],
                tool_choice: chat::types::ToolChoice::Auto,
                parallel_tool_calls,
                stop: vec![],
                forced_name_ids: vec![],
                call_id_seed: 12345,
                think_budget: None,
                loop_guard: None,
            };
            let family_out = Inkling2.output(Arc::clone(&specials), Arc::clone(&table), out_cfg);
            let output = Box::new(serve::http::ChatOutput::new(family_out, "req".into()));
            let mut grant = handle
                .scheduler()
                .submit(JobRequest {
                    id: "tc".into(),
                    prompt: vec![1, 2, 3],
                    media: Vec::new(),
                    budget: 256,
                    chooser: Box::new(GreedyChooser),
                    output,
                    enable_drafter: true,
                    collect_confidence: false,
                })
                .await
                .unwrap();
            let mut events = Vec::new();
            let mut fin = None;
            let mut tim = None;
            while let Some(ev) = grant.recv().await {
                match ev {
                    TurnEvent::Output(e) | TurnEvent::OutputLogprobs { event: e, .. } => {
                        events.push(e);
                    }
                    TurnEvent::Done { finish, timings } => {
                        grant.disarm();
                        fin = Some(finish);
                        tim = Some(timings);
                        break;
                    }
                    TurnEvent::Error(e) => panic!("{e}"),
                }
            }
            if draft_mode {
                assert!(*rounds_run.lock().unwrap() > 0, "multi-token rounds ran");
            }
            results.push((
                events,
                fin.unwrap(),
                tim.unwrap().predicted_n,
                *tokens_chosen.lock().unwrap(),
            ));
            drop(handle);
        }
        assert_eq!(
            results[0].0, results[1].0,
            "parallel={parallel_tool_calls}: events equal"
        );
        assert_eq!(results[0].1, Finish::ToolCalls);
        assert_eq!(results[1].1, Finish::ToolCalls);
        assert_eq!(
            results[0].2, results[1].2,
            "parallel={parallel_tool_calls}: predicted_n equal"
        );
        assert_eq!(
            results[0].3, results[1].3,
            "parallel={parallel_tool_calls}: walk stops at exact same token (zero overshoot)"
        );
    }
}

/// Prefix reuse (`Keep::Prefix`) with a live `GpuDrafter` produces
/// identical ids and logits bytes as cold plain decode across multi-turn prompts and after a
/// mid-round budget cut.
#[tokio::test]
async fn prefix_reuse_x1_after_drafted_requests_with_gpu_drafter() {
    let t = tiny(Kind::Plain);
    let p1 = ids(901, 14, t.cfg.unpadded_vocab);
    let mut p2 = p1.clone();
    p2.extend(ids(902, 7, t.cfg.unpadded_vocab));

    let cold_p1 = run_plain_greedy(t, Elem::BF16, &p1, 9).await;
    let cold_p2 = run_plain_greedy(t, Elem::BF16, &p2, 11).await;

    let metrics = Arc::new(Metrics::new(CTX, 1));
    let handle = EngineHandle::spawn(
        move || {
            let t = tiny(Kind::Plain);
            let m = t.model(fresh_cx(), Elem::BF16);
            let drafter = tiny_drafter_for(&m, 55);
            let v = t.cfg.unpadded_vocab as u32;
            let core = InklingCore::with_drafter(m, CTX, 1, v, vec![v - 1], SMALL, drafter)
                .map_err(|e| CoreError::Backend(e.to_string()))?
                .with_always_draft();
            Ok(Box::new(core) as Box<dyn Core>)
        },
        SchedConfig::default(),
        metrics,
    )
    .unwrap();
    let sched = handle.scheduler();

    // Turn 1: drafted, ends mid-round on budget=9, slot released with Keep::Prefix.
    let ids1 = Arc::new(Mutex::new(Vec::new()));
    let rows1 = Arc::new(Mutex::new(Vec::new()));
    let r1 = run_job(
        &sched,
        p1.clone(),
        9,
        Box::new(RecordingChooser {
            inner: GreedyChooser,
            rows: Arc::clone(&rows1),
        }),
        Box::new(RecordOutput::new(Arc::clone(&ids1))),
        ids1,
        rows1,
        true,
    )
    .await;
    assert_eq!(r1.ids, cold_p1.ids);
    assert_eq!(r1.rows, cold_p1.rows);
    assert!(r1.timings.draft_n > 0);

    // Turn 2: reuses Turn 1's prefill checkpoint (cached_n == p1.len()), still drafted!
    let ids2 = Arc::new(Mutex::new(Vec::new()));
    let rows2 = Arc::new(Mutex::new(Vec::new()));
    let r2 = run_job(
        &sched,
        p2.clone(),
        11,
        Box::new(RecordingChooser {
            inner: GreedyChooser,
            rows: Arc::clone(&rows2),
        }),
        Box::new(RecordOutput::new(Arc::clone(&ids2))),
        ids2,
        rows2,
        true,
    )
    .await;
    assert_eq!(
        r2.timings.cached_n,
        p1.len() as u64,
        "prefix checkpoint hit"
    );
    assert_eq!(r2.ids, cold_p2.ids, "X1 after drafted request: ids");
    assert_eq!(
        r2.rows, cold_p2.rows,
        "X1 after drafted request: logits bytes"
    );
    assert!(r2.timings.draft_n > 0);

    // Turn 3: same prompt with `enable_drafter: false` -> plain decode, draft_n == 0, same output!
    let ids3 = Arc::new(Mutex::new(Vec::new()));
    let rows3 = Arc::new(Mutex::new(Vec::new()));
    let r3 = run_job(
        &sched,
        p2.clone(),
        11,
        Box::new(RecordingChooser {
            inner: GreedyChooser,
            rows: Arc::clone(&rows3),
        }),
        Box::new(RecordOutput::new(Arc::clone(&ids3))),
        ids3,
        rows3,
        false,
    )
    .await;
    assert_eq!(
        r3.timings.draft_n, 0,
        "enable_drafter: false must not draft"
    );
    assert_eq!(r3.timings.draft_accepted_n, 0);
    assert_eq!(r3.ids, cold_p2.ids);
    assert_eq!(r3.rows, cold_p2.rows);
    drop(handle);
}

/// Two concurrent requests decoding together with `GpuDrafter` (2 slots, each
/// getting its own launch of ≤ 8 rows) equal each request run solo cold without a drafter.
#[tokio::test]
async fn two_concurrent_slots_drafting_equal_each_alone_plain() {
    let t = tiny(Kind::Plain);
    let pa = ids(1001, 10, t.cfg.unpadded_vocab);
    let pb = ids(1002, 13, t.cfg.unpadded_vocab);
    let want_a = run_plain_greedy(t, Elem::BF16, &pa, 12).await;
    let want_b = run_plain_greedy(t, Elem::BF16, &pb, 12).await;

    let metrics = Arc::new(Metrics::new(CTX, 2));
    let handle = EngineHandle::spawn(
        move || {
            let t = tiny(Kind::Plain);
            let m = t.model(fresh_cx(), Elem::BF16);
            let drafter = tiny_drafter_for(&m, 123);
            let v = t.cfg.unpadded_vocab as u32;
            let core = InklingCore::with_drafter(m, CTX, 2, v, vec![v - 1], SMALL, drafter)
                .map_err(|e| CoreError::Backend(e.to_string()))?
                .with_always_draft();
            Ok(Box::new(core) as Box<dyn Core>)
        },
        SchedConfig::default(),
        metrics,
    )
    .unwrap();
    let sched = handle.scheduler();

    let (ia, ra) = (
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
    );
    let (ib, rb) = (
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
    );
    let fa = run_job(
        &sched,
        pa,
        12,
        Box::new(RecordingChooser {
            inner: GreedyChooser,
            rows: Arc::clone(&ra),
        }),
        Box::new(RecordOutput::new(Arc::clone(&ia))),
        ia,
        ra,
        true,
    );
    let fb = run_job(
        &sched,
        pb,
        12,
        Box::new(RecordingChooser {
            inner: GreedyChooser,
            rows: Arc::clone(&rb),
        }),
        Box::new(RecordOutput::new(Arc::clone(&ib))),
        ib,
        rb,
        true,
    );
    let (got_a, got_b) = tokio::join!(fa, fb);
    assert_eq!(got_a.ids, want_a.ids);
    assert_eq!(got_a.rows, want_a.rows);
    assert_eq!(got_b.ids, want_b.ids);
    assert_eq!(got_b.rows, want_b.rows);
    assert!(got_a.timings.draft_n > 0);
    assert!(got_b.timings.draft_n > 0);
    drop(handle);
}

/// T21 F1/F2/F4: GPU 16-row tree + prompt-lookup (including drafter-skip fast path) matches plain
/// decode in token IDs and logits bytes across BF16 and Q8 KV, both greedy and sampled.
#[tokio::test]
async fn gpu_tree_and_prompt_lookup_exact_to_plain() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab as u32;
    let base = ids(1101, 12, t.cfg.unpadded_vocab);
    // Repeat a 12-token prefix so prompt-lookup finds a long (>= 10) exact match immediately!
    let mut prompt = base.clone();
    prompt.extend_from_slice(&ids(1102, 16, t.cfg.unpadded_vocab));
    prompt.extend_from_slice(&base);
    let budget = 24u32;

    for kv in [Elem::BF16, Elem::U8] {
        let plain = run_plain_greedy(t, kv, &prompt, budget).await;

        let metrics = Arc::new(Metrics::new(CTX, 1));
        let handle = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), kv);
                let drafter = tiny_drafter_for(&m, 2026);
                let v = t.cfg.unpadded_vocab as u32;
                let core = InklingCore::with_drafter(m, CTX, 1, v, vec![v - 1], SMALL, drafter)
                    .map_err(|e| CoreError::Backend(e.to_string()))?
                    .with_always_draft();
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            metrics,
        )
        .unwrap();
        let ids_d = Arc::new(Mutex::new(Vec::new()));
        let rows_d = Arc::new(Mutex::new(Vec::new()));
        let got = run_job(
            &handle.scheduler(),
            prompt.clone(),
            budget,
            Box::new(RecordingChooser {
                inner: GreedyChooser,
                rows: Arc::clone(&rows_d),
            }),
            Box::new(RecordOutput::new(Arc::clone(&ids_d))),
            ids_d,
            rows_d,
            true,
        )
        .await;
        assert_eq!(got.ids, plain.ids, "kv={kv:?} tree+lookup ids");
        assert_eq!(got.rows, plain.rows, "kv={kv:?} tree+lookup logits bytes");
        assert!(got.timings.draft_n > 0);
        drop(handle);

        // Also test RNG-coupled sampled tree at T=1.0 on the same repetitive prompt.
        let params = Params {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 32,
            ..Params::default()
        };
        let p_plain = params.clone();
        let h_plain = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), kv);
                let v = t.cfg.unpadded_vocab as u32;
                let core = InklingCore::with_policy(m, CTX, 1, v, vec![v - 1], SMALL)
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::new(Metrics::new(CTX, 1)),
        )
        .unwrap();
        let ip = Arc::new(Mutex::new(Vec::new()));
        let rp = Arc::new(Mutex::new(Vec::new()));
        let plain_s = run_job(
            &h_plain.scheduler(),
            prompt.clone(),
            budget,
            Box::new(RecordingChooser {
                inner: SamplerChooser::new(Sampler::new(p_plain, 4242, v, vec![])),
                rows: Arc::clone(&rp),
            }),
            Box::new(RecordOutput::new(Arc::clone(&ip))),
            ip,
            rp,
            false,
        )
        .await;
        drop(h_plain);

        let h_draft = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), kv);
                let drafter = tiny_drafter_for(&m, 2027);
                let v = t.cfg.unpadded_vocab as u32;
                let core = InklingCore::with_drafter(m, CTX, 1, v, vec![v - 1], SMALL, drafter)
                    .map_err(|e| CoreError::Backend(e.to_string()))?
                    .with_always_draft();
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::new(Metrics::new(CTX, 1)),
        )
        .unwrap();
        let id = Arc::new(Mutex::new(Vec::new()));
        let rd = Arc::new(Mutex::new(Vec::new()));
        let got_s = run_job(
            &h_draft.scheduler(),
            prompt.clone(),
            budget,
            Box::new(RecordingChooser {
                inner: SamplerChooser::new(Sampler::new(params, 4242, v, vec![])),
                rows: Arc::clone(&rd),
            }),
            Box::new(RecordOutput::new(Arc::clone(&id))),
            id,
            rd,
            true,
        )
        .await;
        assert_eq!(got_s.ids, plain_s.ids, "kv={kv:?} sampled tree ids");
        assert_eq!(
            got_s.rows, plain_s.rows,
            "kv={kv:?} sampled tree logits bytes"
        );
        assert!(got_s.timings.draft_n > 0);
        drop(h_draft);
    }
}

#[test]
fn warm_spec_pipelines_calibrates_slots_and_sampled_topk_skips_host_logits() {
    // 1. Verify `SamplerChooser` chooses purely from `Row::topk()` without touching `Row::logits()`.
    struct NoHostLogitsRow {
        pairs: Vec<(u32, f32)>,
    }
    impl Row for NoHostLogitsRow {
        fn argmax(&self) -> Result<u32, CoreError> {
            Ok(self.pairs[0].0)
        }
        fn topk(&self) -> Option<&[(u32, f32)]> {
            Some(&self.pairs)
        }
        fn logits(&self) -> Result<&[f32], CoreError> {
            panic!("sampled top-k fast path should not read full host logits");
        }
    }

    let mut full = vec![-10.0f32; 256];
    let mut pairs = Vec::with_capacity(32);
    for r in 0..32u32 {
        let id = 10 + r * 3;
        let val = 8.0 - (r as f32) * 0.25;
        full[id as usize] = val;
        pairs.push((id, val));
    }
    let sampler = Sampler::new(
        Params {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            ..Params::default()
        },
        7777,
        256,
        vec![],
    );
    let chooser = SamplerChooser::new(sampler.clone());
    let no_host = NoHostLogitsRow { pairs };
    for pos in 0..16u64 {
        let got = chooser.choose(pos, &[1, 2], &no_host).unwrap();
        let want = sampler.choose_from_logits(pos, &[1, 2], &full);
        assert_eq!(got, want, "pos={pos}");
    }

    // 2. Verify `InklingCore::warm_spec_pipelines` runs cleanly on a 2-slot GPU drafter core,
    // calibrates a deterministic `CostModel` on every slot, leaves slots clean (`held == 0`),
    // and `idle_touch` runs without error.
    let t = tiny(Kind::Plain);
    let m = t.model(fresh_cx(), Elem::BF16);
    let drafter = tiny_drafter_for(&m, 2028);
    let v = t.cfg.unpadded_vocab as u32;
    let mut core = InklingCore::with_drafter(m, 320, 2, v, vec![v - 1], SMALL, drafter).unwrap();
    assert!(!core.slot_cost_model(0).unwrap().is_calibrated());
    core.warm_spec_pipelines().unwrap();
    let cm0 = core.slot_cost_model(0).unwrap();
    let cm1 = core.slot_cost_model(1).unwrap();
    assert!(cm0.is_calibrated());
    assert_eq!(
        cm0, cm1,
        "all slots must share identical boot-calibrated CostModel"
    );
    assert_eq!(core.held(0), 0);
    assert_eq!(core.held(1), 0);
    core.idle_touch();
}

/// Hardware-verified zero-JIT regression test: after `InklingCore::warm_spec_pipelines`, running
/// target verify (chain & branching tree at every `rows = 1..=16`, both single-chunk and
/// multi-chunk contexts), ring append at every `keep = 1..=8`, solo draft at every `m = 1..=7`
/// (short and multi-chunk ring), and 2-slot paired draft + verify must compile **0** new Metal
/// pipelines.
#[test]
fn warm_spec_pipelines_compiles_all_decode_row_counts_zero_jit() {
    use dflash::{DraftBufs, PairDraftIn};
    use gpu_rt::{Backend, ScratchPool, metal};
    use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
    use model_common::Cx;
    use model_inkling2::taps::{InklingDraftTarget, TapBufs};
    use model_inkling2::tentative::{VerifyStep, prefill_with_ring};
    use model_inkling2::tree::VerifyTree;
    use model_inkling2::{Input, Logits};
    use ops::Ops;

    // Dedicated `MetalBackend` so `b.stats().pipelines_compiled` is isolated from tests running in parallel.
    let private_b = Arc::new(metal().expect("Metal device"));
    let private_pool = ScratchPool::default();
    let private_cx = Cx::new(Arc::new(
        Ops::new(Arc::clone(&private_b), private_pool.clone()).expect("ops"),
    ))
    .with_hrnax(Arc::new(
        HrnaxKernels::new_with_pool(
            Arc::clone(&private_b),
            HrnaxKernelOpts::default(),
            private_pool,
        )
        .expect("hrnax"),
    ));
    let t = tiny(Kind::Plain);
    let m = t.model(private_cx, Elem::BF16);
    let nv = m.visits.len() as u32;
    let tap_ids = vec![1, 5, 11, nv];
    let mask_id = (m.cfg.unpadded_vocab - 2) as u32;
    let facts = target_facts(&m.cfg, tap_ids, mask_id);
    // `sliding_window = 260` so a 256-token prefill produces `ring.len() + block_size > 256`,
    // exercising DFlash2 `block_attend (SINGLE=false)` + `combine` as well.
    let pin = Pin {
        name: "tiny-inkling-dflash2-long",
        num_layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 16,
        intermediate: 96,
        sliding_window: 260,
        rope_theta: 10_000.0,
        rms_eps: 1e-6,
        block_size: 8,
        conv_group: 16,
        selector_rank: 8,
        selector_top_k: 4,
    };
    let cfg_bytes = serde_json::to_vec(&config_json(&pin, &facts)).unwrap();
    let cfg = admit_config(&cfg_bytes, &pin, &facts).expect("admit drafter");
    let bits: HashMap<String, Vec<u16>> = random_tensors(&cfg, 2029)
        .into_iter()
        .map(|(n, _, b)| (n, b))
        .collect();
    let w = DeviceWeights::from_bits(m.cx.backend().as_ref(), &cfg, |name| bits[name].clone())
        .expect("upload drafter");
    let drafter = Arc::new(GpuDrafter::new(DfKit::new(Arc::clone(&m.cx.ops)), cfg, w));

    let v = t.cfg.unpadded_vocab as u32;
    let mut core =
        InklingCore::with_drafter(m, 320, 2, v, vec![v - 1], SMALL, Arc::clone(&drafter)).unwrap();
    core.warm_spec_pipelines().unwrap();

    let model = core.model();
    let b = model.cx.backend();
    let compiled_after_warm = b.stats().pipelines_compiled;

    let tok = |i: usize| -> u32 { ((i as u32) % (v - 1)) + 1 };
    let target = InklingDraftTarget::from_drafter_cfg(model, &drafter.cfg);
    let taps_a = TapBufs::alloc(
        b.as_ref(),
        drafter.cfg.tap_ids.len() as u32,
        model.cfg.hidden as u32,
    )
    .unwrap();
    let bufs_a = DraftBufs::alloc(b.as_ref(), &drafter.cfg).unwrap();
    let bufs_b = DraftBufs::alloc(b.as_ref(), &drafter.cfg).unwrap();

    // Test both single-chunk (`prefill_len = 4`) and multi-chunk (`prefill_len = 256`) contexts.
    for prefill_len in [4usize, 256] {
        let mut slot = model.new_slot(320).unwrap();
        let mut ring = drafter.new_ring().unwrap();
        let prompt: Vec<u32> = (0..prefill_len).map(tok).collect();
        let c0 = b.stats().pipelines_compiled;
        prefill_with_ring(
            model,
            &mut slot,
            &Input::text(&prompt),
            Logits::None,
            &drafter,
            &mut ring,
        )
        .unwrap();
        assert_eq!(
            b.stats().pipelines_compiled,
            c0,
            "prefill_len={prefill_len}: prefill_with_ring compiled new pipeline(s)"
        );

        // 1. Every verify row count `1..=16`, both linear chain (`None`) and branching tree.
        for rows in 1..=16usize {
            let step_ids: Vec<u32> = (0..rows).map(tok).collect();
            let c1 = b.stats().pipelines_compiled;
            let st_chain = VerifyStep::begin_tree(
                model,
                &mut slot,
                &step_ids,
                None,
                Some(&drafter.cfg.tap_ids),
                Some(&taps_a),
            )
            .unwrap();
            st_chain.commit(model, &mut slot, 0).unwrap();
            assert_eq!(
                b.stats().pipelines_compiled,
                c1,
                "prefill_len={prefill_len}: chain verify rows={rows} compiled new pipeline(s)"
            );

            if rows >= 3 {
                let mut parents: Vec<u32> = Vec::with_capacity(rows);
                parents.push(u32::MAX);
                for r in 1..rows - 1 {
                    parents.push((r - 1) as u32);
                }
                parents.push(0); // side branch off root
                let vtree = VerifyTree::from_parents(&parents).unwrap();
                let c2 = b.stats().pipelines_compiled;
                let st_tree = VerifyStep::begin_tree(
                    model,
                    &mut slot,
                    &step_ids,
                    Some(&vtree),
                    Some(&drafter.cfg.tap_ids),
                    Some(&taps_a),
                )
                .unwrap();
                st_tree.commit(model, &mut slot, 0).unwrap();
                assert_eq!(
                    b.stats().pipelines_compiled,
                    c2,
                    "prefill_len={prefill_len}: tree verify rows={rows} compiled new pipeline(s)"
                );
            }
        }

        // 2. Every draft length `m = 1..=7` (exercises `TR = 2..=8`, BF16 `lm_head`, `hidden_projection`,
        //    and both `SINGLE=true` and `SINGLE=false` `ds_block_attend`).
        for m_draft in 1..=7usize {
            let c3 = b.stats().pipelines_compiled;
            let (_, _, pr) = drafter
                .draft_lattice_into_after(
                    &target,
                    &ring,
                    &bufs_a,
                    tok(0),
                    u64::from(slot.len()),
                    m_draft,
                    None,
                )
                .unwrap();
            pr.unwrap();
            assert_eq!(
                b.stats().pipelines_compiled,
                c3,
                "prefill_len={prefill_len}: draft_lattice m={m_draft} compiled new pipeline(s)"
            );
        }

        // 3. Every accepted commit length `keep = 1..=8` (exercises `ds_matmul_bf16` `TR = 1..=8` in `append`).
        let ids8: Vec<u32> = (0..8).map(tok).collect();
        for keep in 1..=8u32 {
            let mut slot_k = model.new_slot(320).unwrap();
            let mut ring_k = drafter.new_ring().unwrap();
            let c4 = b.stats().pipelines_compiled;
            let st = VerifyStep::begin_tree(
                model,
                &mut slot_k,
                &ids8,
                None,
                Some(&drafter.cfg.tap_ids),
                Some(&taps_a),
            )
            .unwrap();
            let ticket = st
                .commit_with_ring_async(model, &mut slot_k, keep, &drafter, &mut ring_k, &taps_a)
                .unwrap();
            b.wait(ticket).unwrap();
            assert_eq!(
                b.stats().pipelines_compiled,
                c4,
                "prefill_len={prefill_len}: commit_with_ring keep={keep} compiled new pipeline(s)"
            );
        }

        // 4. 2-slot paired draft + verify with mixed sizes (`(7, 7)` and `(3, 2)`).
        let mut slot_b = model.new_slot(320).unwrap();
        let mut ring_b = drafter.new_ring().unwrap();
        prefill_with_ring(
            model,
            &mut slot_b,
            &Input::text(&prompt),
            Logits::None,
            &drafter,
            &mut ring_b,
        )
        .unwrap();
        for (ma, mb) in [(7usize, 7usize), (3, 2)] {
            let c5 = b.stats().pipelines_compiled;
            let (_, _, _, pra, prb) = drafter
                .draft_lattices_pair_into_after(
                    &target,
                    PairDraftIn {
                        ring: &ring,
                        bufs: &bufs_a,
                        root: tok(0),
                        anchor: u64::from(slot.len()),
                        m: ma,
                        prev: None,
                    },
                    PairDraftIn {
                        ring: &ring_b,
                        bufs: &bufs_b,
                        root: tok(1),
                        anchor: u64::from(slot_b.len()),
                        m: mb,
                        prev: None,
                    },
                )
                .unwrap();
            pra.unwrap();
            prb.unwrap();
            assert_eq!(
                b.stats().pipelines_compiled,
                c5,
                "prefill_len={prefill_len}: draft_lattices_pair ({ma}, {mb}) compiled new pipeline(s)"
            );
        }
        let c6 = b.stats().pipelines_compiled;
        let ids_a: Vec<u32> = (0..5).map(tok).collect();
        let ids_b: Vec<u32> = (0..6).map(tok).collect();
        let _ = model
            .step_trees_pair_with_topk(
                &mut slot,
                &ids_a,
                None,
                None,
                &mut slot_b,
                &ids_b,
                None,
                None,
            )
            .unwrap();
        model.commit(&mut slot, 0).unwrap();
        model.commit(&mut slot_b, 0).unwrap();
        assert_eq!(
            b.stats().pipelines_compiled,
            c6,
            "prefill_len={prefill_len}: step_trees_pair compiled new pipeline(s)"
        );
    }

    let compiled_after_ops = b.stats().pipelines_compiled;
    assert_eq!(
        compiled_after_ops,
        compiled_after_warm,
        "mid-request decode/verify/draft/append compiled {} new Metal pipelines after warm_spec_pipelines",
        compiled_after_ops - compiled_after_warm
    );
}

/// Tier 2: 2-slot paired decode (`decode_walk_pair`) — both plain (`decode_pair_with_topk`) and
/// GPU speculative (`draft_lattices_pair_into_after` + `VerifyStep::begin_trees_pair`) — produces
/// bit-identical token IDs and logits bytes to solo cold plain runs across BF16 and U8 KV under
/// sampled decoding (`T=1.0`, RNG-coupled).
#[tokio::test]
async fn two_concurrent_slots_pair_sampled_and_plain_equal_solo() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab as u32;
    let pa = ids(2101, 11, t.cfg.unpadded_vocab);
    let pb = ids(2102, 14, t.cfg.unpadded_vocab);
    let budget = 14u32;
    let params = Params {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        ..Params::default()
    };
    let seed_a = 31337u64;
    let seed_b = 42424u64;

    for kv in [Elem::BF16, Elem::U8] {
        // Solo plain reference for slot A and slot B.
        let run_solo = |prompt: Vec<u32>, seed: u64, p: Params| async move {
            let h = EngineHandle::spawn(
                move || {
                    let t = tiny(Kind::Plain);
                    let m = t.model(fresh_cx(), kv);
                    let v = t.cfg.unpadded_vocab as u32;
                    let core = InklingCore::with_policy(m, CTX, 1, v, vec![v - 1], SMALL)
                        .map_err(|e| CoreError::Backend(e.to_string()))?;
                    Ok(Box::new(core) as Box<dyn Core>)
                },
                SchedConfig::default(),
                Arc::new(Metrics::new(CTX, 1)),
            )
            .unwrap();
            let io = Arc::new(Mutex::new(Vec::new()));
            let ro = Arc::new(Mutex::new(Vec::new()));
            let res = run_job(
                &h.scheduler(),
                prompt,
                budget,
                Box::new(RecordingChooser {
                    inner: SamplerChooser::new(Sampler::new(p, seed, v, vec![])),
                    rows: Arc::clone(&ro),
                }),
                Box::new(RecordOutput::new(Arc::clone(&io))),
                io,
                ro,
                false,
            )
            .await;
            drop(h);
            res
        };
        let want_a = run_solo(pa.clone(), seed_a, params.clone()).await;
        let want_b = run_solo(pb.clone(), seed_b, params.clone()).await;

        for enable_drafter in [false, true] {
            let handle = EngineHandle::spawn(
                move || {
                    let t = tiny(Kind::Plain);
                    let m = t.model(fresh_cx(), kv);
                    let drafter = tiny_drafter_for(&m, 5150);
                    let v = t.cfg.unpadded_vocab as u32;
                    let core = InklingCore::with_drafter(m, CTX, 2, v, vec![v - 1], SMALL, drafter)
                        .map_err(|e| CoreError::Backend(e.to_string()))?
                        .with_always_draft();
                    Ok(Box::new(core) as Box<dyn Core>)
                },
                SchedConfig::default(),
                Arc::new(Metrics::new(CTX, 2)),
            )
            .unwrap();
            let sched = handle.scheduler();
            let (ia, ra) = (
                Arc::new(Mutex::new(Vec::new())),
                Arc::new(Mutex::new(Vec::new())),
            );
            let (ib, rb) = (
                Arc::new(Mutex::new(Vec::new())),
                Arc::new(Mutex::new(Vec::new())),
            );
            let fa = run_job(
                &sched,
                pa.clone(),
                budget,
                Box::new(RecordingChooser {
                    inner: SamplerChooser::new(Sampler::new(params.clone(), seed_a, v, vec![])),
                    rows: Arc::clone(&ra),
                }),
                Box::new(RecordOutput::new(Arc::clone(&ia))),
                ia,
                ra,
                enable_drafter,
            );
            let fb = run_job(
                &sched,
                pb.clone(),
                budget,
                Box::new(RecordingChooser {
                    inner: SamplerChooser::new(Sampler::new(params.clone(), seed_b, v, vec![])),
                    rows: Arc::clone(&rb),
                }),
                Box::new(RecordOutput::new(Arc::clone(&ib))),
                ib,
                rb,
                enable_drafter,
            );
            let (got_a, got_b) = tokio::join!(fa, fb);
            assert_eq!(
                got_a.ids, want_a.ids,
                "kv={kv:?} draft={enable_drafter} slot A ids"
            );
            assert_eq!(
                got_a.rows, want_a.rows,
                "kv={kv:?} draft={enable_drafter} slot A logits bytes"
            );
            assert_eq!(
                got_b.ids, want_b.ids,
                "kv={kv:?} draft={enable_drafter} slot B ids"
            );
            assert_eq!(
                got_b.rows, want_b.rows,
                "kv={kv:?} draft={enable_drafter} slot B logits bytes"
            );
            if enable_drafter {
                assert!(got_a.timings.draft_n > 0);
                assert!(got_b.timings.draft_n > 0);
            } else {
                assert_eq!(got_a.timings.draft_n, 0);
                assert_eq!(got_b.timings.draft_n, 0);
            }
            drop(handle);
        }
    }
}

/// Tier 2: `Core::choose_slot` routes an incoming request to free slot 1 when slot 1 holds a
/// longer reusable checkpointed prefix than slot 0 (preserving X1 bit-identity), and `SLICE_BUSY`
/// caps concurrent prefill chunks to 1024 rows while another slot is decoding.
#[tokio::test]
async fn prefix_affinity_choose_slot_and_slice_busy_concurrent_prefill() {
    // 1. Prefix-affinity slot selection (`choose_slot` picks slot 1 over slot 0).
    let t = tiny(Kind::Plain);
    let p0 = vec![2u32; 12];
    let p1 = vec![7u32; 12];
    let mut p1_followup = p1.clone();
    p1_followup.extend_from_slice(&ids(2203, 6, t.cfg.unpadded_vocab));

    let cold_followup = run_plain_greedy(t, Elem::BF16, &p1_followup, 8).await;

    let handle = EngineHandle::spawn(
        move || {
            let t = tiny(Kind::Plain);
            let m = t.model(fresh_cx(), Elem::BF16);
            let drafter = tiny_drafter_for(&m, 6060);
            let v = t.cfg.unpadded_vocab as u32;
            let core = InklingCore::with_drafter(m, CTX, 2, v, vec![v - 1], SMALL, drafter)
                .map_err(|e| CoreError::Backend(e.to_string()))?
                .with_always_draft();
            Ok(Box::new(core) as Box<dyn Core>)
        },
        SchedConfig::default(),
        Arc::new(Metrics::new(CTX, 2)),
    )
    .unwrap();
    let sched = handle.scheduler();

    // Populate both slots concurrently so slot 0 holds `p0` and slot 1 holds `p1`.
    let (i0, r0) = (
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
    );
    let (i1, r1) = (
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
    );
    let f0 = run_job(
        &sched,
        p0,
        4,
        Box::new(RecordingChooser {
            inner: GreedyChooser,
            rows: Arc::clone(&r0),
        }),
        Box::new(RecordOutput::new(Arc::clone(&i0))),
        i0,
        r0,
        true,
    );
    let f1 = run_job(
        &sched,
        p1.clone(),
        4,
        Box::new(RecordingChooser {
            inner: GreedyChooser,
            rows: Arc::clone(&r1),
        }),
        Box::new(RecordOutput::new(Arc::clone(&i1))),
        i1,
        r1,
        true,
    );
    let _ = tokio::join!(f0, f1);

    // Now both slots [0, 1] are free; `p1_followup` must be routed to slot 1 (`cached_n == 12`).
    let (ifup, rfup) = (
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
    );
    let got_fup = run_job(
        &sched,
        p1_followup,
        8,
        Box::new(RecordingChooser {
            inner: GreedyChooser,
            rows: Arc::clone(&rfup),
        }),
        Box::new(RecordOutput::new(Arc::clone(&ifup))),
        ifup,
        rfup,
        true,
    )
    .await;
    assert_eq!(
        got_fup.timings.cached_n,
        p1.len() as u64,
        "choose_slot must route p1_followup to slot 1 holding p1 checkpoint"
    );
    assert_eq!(got_fup.ids, cold_followup.ids, "X1 ids");
    assert_eq!(got_fup.rows, cold_followup.rows, "X1 logits bytes");
    drop(handle);

    // 2. Concurrent prefill slicing (`SLICE_BUSY = 1024` when another slot is decoding vs 2048 solo).
    use std::sync::atomic::{AtomicBool, Ordering};
    struct SliceTraceCore {
        prefill_chunks: Arc<Mutex<Vec<(usize, usize)>>>,
        held: [u64; 2],
        arm_notify: Arc<AtomicBool>,
        slot0_decoding: Arc<tokio::sync::Notify>,
    }
    impl Core for SliceTraceCore {
        fn info(&self) -> serve::seam::CoreInfo {
            serve::seam::CoreInfo {
                vocab_rows: 64,
                defined_vocab: 64,
                ctx_size: 4096,
                slots: 2,
                chunk: 2048,
                stop_ids: vec![63],
            }
        }
        fn begin(&mut self, slot: usize, _prompt: &[u32]) -> Result<usize, CoreError> {
            self.held[slot] = 0;
            Ok(0)
        }
        fn prefill(&mut self, slot: usize, ids: &[u32], _last: bool) -> Result<(), CoreError> {
            self.prefill_chunks.lock().unwrap().push((slot, ids.len()));
            self.held[slot] += ids.len() as u64;
            Ok(())
        }
        fn decode(
            &mut self,
            slot: usize,
            _step: serve::seam::Step<'_>,
        ) -> Result<Vec<u32>, CoreError> {
            self.held[slot] += 1;
            if slot == 0 && self.arm_notify.load(Ordering::SeqCst) {
                self.slot0_decoding.notify_one();
                std::thread::sleep(std::time::Duration::from_millis(15));
            }
            Ok(vec![1])
        }
        fn end(&mut self, slot: usize, _keep: serve::seam::Keep) -> Result<(), CoreError> {
            self.held[slot] = 0;
            Ok(())
        }
        fn held(&self, slot: usize) -> u64 {
            self.held[slot]
        }
    }

    let chunks = Arc::new(Mutex::new(Vec::new()));
    let arm_notify = Arc::new(AtomicBool::new(false));
    let notify = Arc::new(tokio::sync::Notify::new());
    let trace_core = SliceTraceCore {
        prefill_chunks: Arc::clone(&chunks),
        held: [0, 0],
        arm_notify: Arc::clone(&arm_notify),
        slot0_decoding: Arc::clone(&notify),
    };
    let h_slice = EngineHandle::spawn_with_core(
        trace_core,
        SchedConfig::default(),
        Arc::new(Metrics::new(4096, 2)),
    );
    let sc = h_slice.scheduler();

    // Solo 1500-token prefill when no slot is decoding runs as one 1500-row chunk.
    let (is0, rs0) = (
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
    );
    let _ = run_job(
        &sc,
        vec![3u32; 1500],
        1,
        Box::new(GreedyChooser),
        Box::new(RecordOutput::new(Arc::clone(&is0))),
        is0,
        rs0,
        false,
    )
    .await;
    assert_eq!(*chunks.lock().unwrap(), vec![(0, 1500)]);
    chunks.lock().unwrap().clear();

    // Start slot 0 decoding (8 steps), wait until slot 0 enters Decoding,
    // then submit a 1500-token job on slot 1: its prefill must be sliced to `SLICE_BUSY` (1024)!
    arm_notify.store(true, Ordering::SeqCst);
    let sc0 = sc.clone();
    let dec_task = tokio::spawn(async move {
        let (id0, rd0) = (
            Arc::new(Mutex::new(Vec::new())),
            Arc::new(Mutex::new(Vec::new())),
        );
        run_job(
            &sc0,
            vec![1u32; 8],
            8,
            Box::new(GreedyChooser),
            Box::new(RecordOutput::new(Arc::clone(&id0))),
            id0,
            rd0,
            false,
        )
        .await
    });
    notify.notified().await;
    let (ip1, rp1) = (
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
    );
    let _ = run_job(
        &sc,
        vec![4u32; 1500],
        1,
        Box::new(GreedyChooser),
        Box::new(RecordOutput::new(Arc::clone(&ip1))),
        ip1,
        rp1,
        false,
    )
    .await;
    let _ = dec_task.await.unwrap();
    let slot1_chunks: Vec<usize> = chunks
        .lock()
        .unwrap()
        .iter()
        .filter(|(s, _)| *s == 1)
        .map(|(_, len)| *len)
        .collect();
    assert_eq!(
        slot1_chunks[0],
        serve::engine_thread::SLICE_BUSY,
        "concurrent prefill must slice to SLICE_BUSY (1024), got {slot1_chunks:?}"
    );
    assert_eq!(slot1_chunks.iter().sum::<usize>(), 1500);
    drop(h_slice);

    // 3. Multi-slot busy-prefill cap: with 1 decoder + 3 concurrent 2,500-token prefillers,
    //    total prefill rows executed between consecutive decode steps must NEVER exceed SLICE_BUSY
    //    (1024), and prefilling slots must rotate round-robin without starving.
    #[derive(Clone, Debug)]
    enum Ev {
        Prefill(usize, usize),
        Decode(usize),
    }
    struct MultiSliceCore {
        events: Arc<Mutex<Vec<Ev>>>,
        held: [u64; 4],
        arm_notify: Arc<AtomicBool>,
        slot0_decoding: Arc<tokio::sync::Notify>,
    }
    impl Core for MultiSliceCore {
        fn info(&self) -> serve::seam::CoreInfo {
            serve::seam::CoreInfo {
                vocab_rows: 64,
                defined_vocab: 64,
                ctx_size: 4096,
                slots: 4,
                chunk: 2048,
                stop_ids: vec![63],
            }
        }
        fn begin(&mut self, slot: usize, _prompt: &[u32]) -> Result<usize, CoreError> {
            self.held[slot] = 0;
            Ok(0)
        }
        fn prefill(&mut self, slot: usize, ids: &[u32], _last: bool) -> Result<(), CoreError> {
            self.events
                .lock()
                .unwrap()
                .push(Ev::Prefill(slot, ids.len()));
            self.held[slot] += ids.len() as u64;
            Ok(())
        }
        fn decode(
            &mut self,
            slot: usize,
            _step: serve::seam::Step<'_>,
        ) -> Result<Vec<u32>, CoreError> {
            self.events.lock().unwrap().push(Ev::Decode(slot));
            self.held[slot] += 1;
            if slot == 0 && self.arm_notify.load(Ordering::SeqCst) {
                self.slot0_decoding.notify_one();
                std::thread::sleep(std::time::Duration::from_millis(8));
            }
            Ok(vec![1])
        }
        fn end(&mut self, slot: usize, _keep: serve::seam::Keep) -> Result<(), CoreError> {
            self.held[slot] = 0;
            Ok(())
        }
        fn held(&self, slot: usize) -> u64 {
            self.held[slot]
        }
    }

    let events = Arc::new(Mutex::new(Vec::new()));
    let arm2 = Arc::new(AtomicBool::new(true));
    let notify2 = Arc::new(tokio::sync::Notify::new());
    let h_multi = EngineHandle::spawn_with_core(
        MultiSliceCore {
            events: Arc::clone(&events),
            held: [0; 4],
            arm_notify: Arc::clone(&arm2),
            slot0_decoding: Arc::clone(&notify2),
        },
        SchedConfig::default(),
        Arc::new(Metrics::new(4096, 4)),
    );
    let scm = h_multi.scheduler();
    let scm0 = scm.clone();
    let dec0 = tokio::spawn(async move {
        let (ids, rows) = (
            Arc::new(Mutex::new(Vec::new())),
            Arc::new(Mutex::new(Vec::new())),
        );
        run_job(
            &scm0,
            vec![1u32; 8],
            12,
            Box::new(GreedyChooser),
            Box::new(RecordOutput::new(Arc::clone(&ids))),
            ids,
            rows,
            false,
        )
        .await
    });
    notify2.notified().await;
    let mut prefill_tasks = Vec::new();
    for tok in [4u32, 5, 6] {
        let scx = scm.clone();
        prefill_tasks.push(tokio::spawn(async move {
            let (ids, rows) = (
                Arc::new(Mutex::new(Vec::new())),
                Arc::new(Mutex::new(Vec::new())),
            );
            run_job(
                &scx,
                vec![tok; 2500],
                1,
                Box::new(GreedyChooser),
                Box::new(RecordOutput::new(Arc::clone(&ids))),
                ids,
                rows,
                false,
            )
            .await
        }));
    }
    let _ = dec0.await.unwrap();
    for t in prefill_tasks {
        let _ = t.await.unwrap();
    }
    let log = events.lock().unwrap().clone();
    let mut saw_decode0 = false;
    let mut burst = 0usize;
    let mut max_burst = 0usize;
    let mut busy_prefill_slots = Vec::new();
    for ev in &log {
        match *ev {
            Ev::Decode(0) => {
                if saw_decode0 {
                    max_burst = max_burst.max(burst);
                }
                saw_decode0 = true;
                burst = 0;
            }
            Ev::Decode(_) => {}
            Ev::Prefill(s, len) if saw_decode0 && s != 0 => {
                burst += len;
                busy_prefill_slots.push(s);
            }
            Ev::Prefill(_, _) => {}
        }
    }
    assert!(
        max_burst > 0 && max_burst <= serve::engine_thread::SLICE_BUSY,
        "inter-decode prefill burst must be in 1..={}, got max_burst={max_burst}, log={log:?}",
        serve::engine_thread::SLICE_BUSY
    );
    // Round-robin: first 3 busy prefill slices should touch at least 2 distinct slots (no single-slot hogging).
    let distinct: std::collections::BTreeSet<usize> =
        busy_prefill_slots.iter().take(3).copied().collect();
    assert!(
        distinct.len() >= 2,
        "concurrent prefillers must alternate round-robin, got {busy_prefill_slots:?}"
    );
    drop(h_multi);
}

/// Experimental Tier 2 cleanup: a single-slot pre-encoding refusal (out-of-vocab pending token on
/// slot 0) in `decode_walk_pair` — for both plain and GPU-drafted pairs — returns `Err` for slot 0
/// while completing healthy slot 1 bit-identically, and paired GPU rounds do not pollute the
/// shared single-slot `CostTable`.
#[test]
fn pair_decode_isolates_single_slot_errors_and_preserves_cost_table() {
    struct BadTokenChooser(u32);
    impl Chooser for BadTokenChooser {
        fn choose(&self, _pos: u64, _prior: &[u32], _row: &dyn Row) -> Result<u32, CoreError> {
            Ok(self.0)
        }
    }
    struct BudgetWalk {
        rem: u32,
        got: Vec<u32>,
    }
    impl serve::seam::Walk for BudgetWalk {
        fn decided(&mut self, id: u32) -> WalkNext {
            self.got.push(id);
            self.rem = self.rem.saturating_sub(1);
            if self.rem == 0 {
                WalkNext::Stop
            } else {
                WalkNext::Free
            }
        }
        fn remaining_budget(&self) -> u32 {
            self.rem
        }
    }

    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab as u32;
    let bad_tok = t.cfg.vocab as u32 + 7;
    let pa = ids(2301, 10, t.cfg.unpadded_vocab);
    let pb = ids(2302, 12, t.cfg.unpadded_vocab);

    // Solo plain reference for slot 1 (`pb`, 10 greedy tokens).
    let solo_b = {
        let m = t.model(fresh_cx(), Elem::BF16);
        let mut core = InklingCore::with_policy(m, CTX, 1, v, vec![v - 1], SMALL).unwrap();
        core.begin(0, &pb).unwrap();
        core.prefill(0, &pb, true).unwrap();
        let mut got = Vec::new();
        while got.len() < 10 {
            let mut w = BudgetWalk {
                rem: (10 - got.len()) as u32,
                got: Vec::new(),
            };
            let out = core
                .decode_walk(
                    0,
                    WalkStep {
                        chooser: &GreedyChooser,
                        prior: &got,
                        pos: got.len() as u64,
                        draft: false,
                        walk: &mut w,
                    },
                )
                .unwrap();
            got.extend(out.run);
        }
        got
    };

    // 1. Pre-encoding refusal on slot 0 (out-of-vocab pending token) never aborts slot 1 — both
    //    for plain `decode_pair_with_topk` and for GPU-drafted `begin_trees_pair`.
    for draft in [false, true] {
        let m = t.model(fresh_cx(), Elem::BF16);
        let drafter = tiny_drafter_for(&m, 7070);
        let mut core = InklingCore::with_drafter(m, CTX, 2, v, vec![v - 1], SMALL, drafter)
            .unwrap()
            .with_always_draft();
        core.begin(0, &pa).unwrap();
        core.prefill(0, &pa, true).unwrap();
        core.begin(1, &pb).unwrap();
        core.prefill(1, &pb, true).unwrap();

        // Step 1: slot 0 chooser emits `bad_tok` (`pending = Some(bad_tok)`), slot 1 chooses
        // legitimately. In plain mode both slots first draw from `last` (unarmed fallback); in
        // drafted mode slot 0 stops after `rem = 1` leaving `pending = Some(bad_tok)`.
        let mut wa0 = BudgetWalk {
            rem: 1,
            got: Vec::new(),
        };
        let mut wb0 = BudgetWalk {
            rem: 1,
            got: Vec::new(),
        };
        let (ra0, rb0) = core.decode_walk_pair(
            0,
            WalkStep {
                chooser: &BadTokenChooser(bad_tok),
                prior: &[],
                pos: 0,
                draft,
                walk: &mut wa0,
            },
            1,
            WalkStep {
                chooser: &GreedyChooser,
                prior: &[],
                pos: 0,
                draft,
                walk: &mut wb0,
            },
        );
        assert!(ra0.is_ok(), "draft={draft}: step 1 slot 0");
        let mut got_b = rb0.expect("step 1 slot 1").run;

        // Step 2: slot 0 now tries to feed `bad_tok` in the paired forward; slot 0 MUST error,
        // while healthy slot 1 MUST succeed with exact tokens matching `solo_b`.
        let mut wa1 = BudgetWalk {
            rem: 6,
            got: Vec::new(),
        };
        let mut wb1 = BudgetWalk {
            rem: (10 - got_b.len()) as u32,
            got: Vec::new(),
        };
        let (ra1, rb1) = core.decode_walk_pair(
            0,
            WalkStep {
                chooser: &GreedyChooser,
                prior: &[bad_tok],
                pos: 1,
                draft,
                walk: &mut wa1,
            },
            1,
            WalkStep {
                chooser: &GreedyChooser,
                prior: &got_b,
                pos: got_b.len() as u64,
                draft,
                walk: &mut wb1,
            },
        );
        assert!(
            ra1.is_err(),
            "draft={draft}: bad pending token on slot 0 must fail"
        );
        let out_b = rb1.unwrap_or_else(|e| {
            panic!("draft={draft}: healthy slot 1 must not be aborted by slot 0: {e}")
        });
        got_b.extend(out_b.run);
        assert_eq!(
            &got_b[..],
            &solo_b[..got_b.len()],
            "draft={draft}: healthy slot 1 tokens must stay exact"
        );
    }

    // 2. Paired GPU rounds must not pollute single-slot CostTable verify/draft EMAs.
    let m = t.model(fresh_cx(), Elem::BF16);
    let drafter = tiny_drafter_for(&m, 8080);
    let mut core = InklingCore::with_drafter(m, CTX, 2, v, vec![v - 1], SMALL, drafter)
        .unwrap()
        .with_always_draft();
    core.begin(0, &pa).unwrap();
    core.prefill(0, &pa, true).unwrap();
    core.begin(1, &pb).unwrap();
    core.prefill(1, &pb, true).unwrap();

    let mut ga = Vec::new();
    let mut gb = Vec::new();
    let mut paired_rounds = 0u64;
    for _ in 0..8 {
        if ga.len() >= 18 || gb.len() >= 18 {
            break;
        }
        let mut wa = BudgetWalk {
            rem: (18 - ga.len()) as u32,
            got: Vec::new(),
        };
        let mut wb = BudgetWalk {
            rem: (18 - gb.len()) as u32,
            got: Vec::new(),
        };
        let (ra, rb) = core.decode_walk_pair(
            0,
            WalkStep {
                chooser: &GreedyChooser,
                prior: &ga,
                pos: ga.len() as u64,
                draft: true,
                walk: &mut wa,
            },
            1,
            WalkStep {
                chooser: &GreedyChooser,
                prior: &gb,
                pos: gb.len() as u64,
                draft: true,
                walk: &mut wb,
            },
        );
        let oa = ra.expect("paired slot 0");
        let ob = rb.expect("paired slot 1");
        paired_rounds += oa.spec.rounds.min(ob.spec.rounds);
        ga.extend(oa.run);
        gb.extend(ob.run);
    }
    assert!(
        paired_rounds >= 4,
        "expected >= 4 paired GPU rounds, got {paired_rounds}"
    );
    let ct = core.cost_table();
    assert_eq!(
        ct.draft_ms(),
        0.0,
        "paired 2-slot drafts must not pollute single-slot CostTable.draft"
    );
    for bucket in [
        dflash::CtxBucket::Short,
        dflash::CtxBucket::Medium,
        dflash::CtxBucket::Long,
    ] {
        for rows in 1..=dflash::cost::MAX_VERIFY_ROWS {
            assert_eq!(
                ct.verify_cell(bucket, rows),
                None,
                "paired 2-slot verify must not pollute single-slot CostTable ({bucket:?}, rows={rows})"
            );
        }
    }
}

/// End-to-end Metal GPU verification of lossless speculative rejection sampling (both 1-slot solo
/// and 2-slot paired with `top_k = 0, top_p = 0.95, T = 1.0`), plus `http::chooser` gating so
/// explicitly seeded requests stay on the 0-ULP seed-exact path.
#[tokio::test]
async fn lossless_spec_runs_solo_and_paired_and_http_chooser_gates_on_seed() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab as u32;

    // 1. Verify `http::chooser` enables lossless_spec ONLY for unseeded stochastic requests.
    let specials = chat::types::Specials {
        defined_vocab: v,
        eos_ids: vec![v - 1],
        chat_stop_ids: vec![v - 1],
        masked_special_ids: vec![],
        added_tokens: vec![],
    };
    let unseeded = Params {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 0,
        seed: None,
        ..Params::default()
    };
    let seeded = Params {
        seed: Some(12345),
        ..unseeded.clone()
    };
    let greedy = Params {
        temperature: 0.0,
        seed: None,
        ..Params::default()
    };
    assert!(
        serve::http::chooser(&unseeded, &specials)
            .sampler()
            .use_lossless_spec()
    );
    assert!(
        !serve::http::chooser(&seeded, &specials)
            .sampler()
            .use_lossless_spec()
    );
    assert!(
        !serve::http::chooser(&greedy, &specials)
            .sampler()
            .use_lossless_spec()
    );

    // 2. Run 1-slot solo AND 2-slot paired lossless GPU speculative decoding with `top_k = 0`.
    let pa = ids(9101, 10, t.cfg.unpadded_vocab);
    let pb = ids(9202, 12, t.cfg.unpadded_vocab);
    let budget = 20u32;

    let handle = EngineHandle::spawn(
        move || {
            let t = tiny(Kind::Plain);
            let m = t.model(fresh_cx(), Elem::BF16);
            let drafter = tiny_drafter_for(&m, 9191);
            let v = t.cfg.unpadded_vocab as u32;
            let mut core = InklingCore::with_drafter(m, CTX, 2, v, vec![v - 1], SMALL, drafter)
                .map_err(|e| CoreError::Backend(e.to_string()))?
                .with_always_draft();
            core.warm_spec_pipelines()?;
            Ok(Box::new(core) as Box<dyn Core>)
        },
        SchedConfig::default(),
        Arc::new(Metrics::new(CTX, 2)),
    )
    .unwrap();
    let sched = handle.scheduler();

    // Solo lossless turn.
    let (isolo, rsolo) = (
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
    );
    let solo = run_job(
        &sched,
        pa.clone(),
        budget,
        Box::new(SamplerChooser::new(
            Sampler::new(unseeded.clone(), 55_001, v, vec![]).with_lossless_spec(true),
        )),
        Box::new(RecordOutput::new(Arc::clone(&isolo))),
        isolo,
        rsolo,
        true,
    )
    .await;
    assert!(!solo.ids.is_empty());
    assert!(solo.ids.iter().all(|&id| id < v));
    assert!(
        solo.timings.draft_n > 0,
        "solo lossless turn must run GPU speculative rounds"
    );

    // Paired 2-slot lossless turns.
    let (ia, ra) = (
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
    );
    let (ib, rb) = (
        Arc::new(Mutex::new(Vec::new())),
        Arc::new(Mutex::new(Vec::new())),
    );
    let fa = run_job(
        &sched,
        pa,
        budget,
        Box::new(SamplerChooser::new(
            Sampler::new(unseeded.clone(), 55_002, v, vec![]).with_lossless_spec(true),
        )),
        Box::new(RecordOutput::new(Arc::clone(&ia))),
        ia,
        ra,
        true,
    );
    let fb = run_job(
        &sched,
        pb,
        budget,
        Box::new(SamplerChooser::new(
            Sampler::new(unseeded, 55_003, v, vec![]).with_lossless_spec(true),
        )),
        Box::new(RecordOutput::new(Arc::clone(&ib))),
        ib,
        rb,
        true,
    );
    let (got_a, got_b) = tokio::join!(fa, fb);
    assert!(!got_a.ids.is_empty() && got_a.ids.iter().all(|&id| id < v));
    assert!(!got_b.ids.is_empty() && got_b.ids.iter().all(|&id| id < v));
    assert!(got_a.timings.draft_n > 0);
    assert!(got_b.timings.draft_n > 0);
    drop(handle);
}

/// Verify Block Verification handles `top_k = 20`, full-vocab `top_k = 0, top_p = 1.0`,
/// active `repetition_penalty`, and tight completion `budget` cuts cleanly on GPU speculative rounds.
#[tokio::test]
async fn lossless_block_verify_handles_topk_full_vocab_penalties_and_budget_cuts() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab as u32;
    let prompt = ids(9303, 12, t.cfg.unpadded_vocab);

    let handle = EngineHandle::spawn(
        move || {
            let t = tiny(Kind::Plain);
            let m = t.model(fresh_cx(), Elem::BF16);
            let drafter = tiny_drafter_for(&m, 9393);
            let v = t.cfg.unpadded_vocab as u32;
            let mut core = InklingCore::with_drafter(m, CTX, 1, v, vec![v - 1], SMALL, drafter)
                .map_err(|e| CoreError::Backend(e.to_string()))?
                .with_always_draft();
            core.warm_spec_pipelines()?;
            Ok(Box::new(core) as Box<dyn Core>)
        },
        SchedConfig::default(),
        Arc::new(Metrics::new(CTX, 1)),
    )
    .unwrap();
    let sched = handle.scheduler();

    let cases = [
        (
            Params {
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                ..Params::default()
            },
            16u32,
        ),
        (
            Params {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                ..Params::default()
            },
            16u32,
        ),
        (
            Params {
                temperature: 1.0,
                top_k: 0,
                top_p: 0.95,
                repetition_penalty: 1.12,
                ..Params::default()
            },
            16u32,
        ),
        (
            Params {
                temperature: 1.0,
                top_k: 0,
                top_p: 0.95,
                ..Params::default()
            },
            3u32,
        ),
    ];

    for (idx, (params, budget)) in cases.into_iter().enumerate() {
        let (io, ro) = (
            Arc::new(Mutex::new(Vec::new())),
            Arc::new(Mutex::new(Vec::new())),
        );
        let got = run_job(
            &sched,
            prompt.clone(),
            budget,
            Box::new(SamplerChooser::new(
                Sampler::new(params, 66_000 + idx as u64, v, vec![]).with_lossless_spec(true),
            )),
            Box::new(RecordOutput::new(Arc::clone(&io))),
            io,
            ro,
            true,
        )
        .await;
        assert!(
            !got.ids.is_empty() && got.ids.len() <= budget as usize,
            "case {idx}: len={} budget={budget}",
            got.ids.len()
        );
        assert!(got.ids.iter().all(|&id| id < v));
        assert!(
            got.timings.draft_n > 0,
            "case {idx}: must execute GPU speculative rounds"
        );
    }
    drop(handle);
}

/// Multi-slot N-way GPU batching verification:
/// 1. 4 concurrent seeded slots (`T = 1.0, top_k = 20`, BF16 KV, drafter OFF and ON): every slot
///    must match solo plain decoding 0-ULP bit-identically (token IDs AND logits bytes, `EI-D8`).
/// 2. 6 concurrent unseeded slots (`T = 1.0, top_k = 0, top_p = 0.95`, lossless spec ON, drafter ON):
///    exercises the live `6 × 262K` studio workload (`3+3+3+3+2+2 = 16` rows in one batched drafter
///    and one batched verify pass), verifying all 6 slots complete cleanly with GPU drafting active.
#[tokio::test]
async fn four_and_six_concurrent_slots_batch_exact_and_lossless() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab as u32;
    let budget = 16u32;

    // 1. 4 concurrent seeded slots: compare batched 4-slot (drafter OFF and ON) vs solo plain.
    let prompts4: Vec<Vec<u32>> = [101u64, 202, 303, 404]
        .iter()
        .enumerate()
        .map(|(i, &seed)| ids(seed, 8 + i * 2, t.cfg.unpadded_vocab))
        .collect();
    let seeds4 = [7001u64, 7002, 7003, 7004];
    let params_seeded = Params {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        ..Params::default()
    };

    let mut wants = Vec::with_capacity(4);
    for (p, &seed) in prompts4.iter().zip(seeds4.iter()) {
        let h = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), Elem::BF16);
                let v = t.cfg.unpadded_vocab as u32;
                let core = InklingCore::with_policy(m, CTX, 1, v, vec![v - 1], SMALL)
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::new(Metrics::new(CTX, 1)),
        )
        .unwrap();
        let io = Arc::new(Mutex::new(Vec::new()));
        let ro = Arc::new(Mutex::new(Vec::new()));
        let res = run_job(
            &h.scheduler(),
            p.clone(),
            budget,
            Box::new(RecordingChooser {
                inner: SamplerChooser::new(Sampler::new(params_seeded.clone(), seed, v, vec![])),
                rows: Arc::clone(&ro),
            }),
            Box::new(RecordOutput::new(Arc::clone(&io))),
            io,
            ro,
            false,
        )
        .await;
        drop(h);
        wants.push(res);
    }

    for enable_drafter in [false, true] {
        let handle = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), Elem::BF16);
                let drafter = tiny_drafter_for(&m, 7777);
                let v = t.cfg.unpadded_vocab as u32;
                let mut core = InklingCore::with_drafter(m, CTX, 4, v, vec![v - 1], SMALL, drafter)
                    .map_err(|e| CoreError::Backend(e.to_string()))?
                    .with_always_draft();
                core.warm_spec_pipelines()?;
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::new(Metrics::new(CTX, 4)),
        )
        .unwrap();
        let sched = handle.scheduler();
        let make_job4 = |i: usize| {
            let io = Arc::new(Mutex::new(Vec::new()));
            let ro = Arc::new(Mutex::new(Vec::new()));
            run_job(
                &sched,
                prompts4[i].clone(),
                budget,
                Box::new(RecordingChooser {
                    inner: SamplerChooser::new(Sampler::new(
                        params_seeded.clone(),
                        seeds4[i],
                        v,
                        vec![],
                    )),
                    rows: Arc::clone(&ro),
                }),
                Box::new(RecordOutput::new(Arc::clone(&io))),
                io,
                ro,
                enable_drafter,
            )
        };
        let (g0, g1, g2, g3) = tokio::join!(make_job4(0), make_job4(1), make_job4(2), make_job4(3));
        let gots = [g0, g1, g2, g3];
        for (i, (got, want)) in gots.iter().zip(wants.iter()).enumerate() {
            assert_eq!(
                got.ids, want.ids,
                "4-slot draft={enable_drafter} slot {i} token ids must match solo"
            );
            assert_eq!(
                got.rows, want.rows,
                "4-slot draft={enable_drafter} slot {i} logits bytes must match solo"
            );
            if enable_drafter {
                assert!(got.timings.draft_n > 0, "slot {i} must draft");
            } else {
                assert_eq!(got.timings.draft_n, 0);
            }
        }
        drop(handle);
    }

    // 2. 6 concurrent unseeded lossless slots (`top_k = 0, top_p = 0.95, T = 1.0`).
    let params_unseeded = Params {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 0,
        ..Params::default()
    };
    let handle6 = EngineHandle::spawn(
        move || {
            let t = tiny(Kind::Plain);
            let m = t.model(fresh_cx(), Elem::BF16);
            let drafter = tiny_drafter_for(&m, 8888);
            let v = t.cfg.unpadded_vocab as u32;
            let mut core = InklingCore::with_drafter(m, CTX, 6, v, vec![v - 1], SMALL, drafter)
                .map_err(|e| CoreError::Backend(e.to_string()))?
                .with_always_draft();
            core.warm_spec_pipelines()?;
            Ok(Box::new(core) as Box<dyn Core>)
        },
        SchedConfig::default(),
        Arc::new(Metrics::new(CTX, 6)),
    )
    .unwrap();
    let sched6 = handle6.scheduler();
    let make_job6 = |i: usize| {
        let io = Arc::new(Mutex::new(Vec::new()));
        let ro = Arc::new(Mutex::new(Vec::new()));
        let p = ids(900 + i as u64 * 17, 8 + i, t.cfg.unpadded_vocab);
        run_job(
            &sched6,
            p,
            budget,
            Box::new(SamplerChooser::new(
                Sampler::new(params_unseeded.clone(), 88_000 + i as u64, v, vec![])
                    .with_lossless_spec(true),
            )),
            Box::new(RecordOutput::new(Arc::clone(&io))),
            io,
            ro,
            true,
        )
    };
    let (r0, r1, r2, r3, r4, r5) = tokio::join!(
        make_job6(0),
        make_job6(1),
        make_job6(2),
        make_job6(3),
        make_job6(4),
        make_job6(5)
    );
    let gots6 = [r0, r1, r2, r3, r4, r5];
    for (i, got) in gots6.iter().enumerate() {
        assert!(!got.ids.is_empty(), "6-slot lossless slot {i} empty");
        assert!(got.ids.iter().all(|&id| id < v));
        assert!(
            got.timings.draft_n > 0,
            "6-slot lossless slot {i} must execute batched GPU speculative rounds"
        );
    }
    drop(handle6);
}

/// Parts A + B + C with a live `GpuDrafter` through `EngineHandle`:
/// 1. Default (`reuse_decode_prefix = false`): cross-slot fork of a pinned anchor from slot 0 into
///    empty slot 1 preserves slot 0's warm cache and produces 0-ULP cold-identical output (X1).
/// 2. Opt-in (`reuse_decode_prefix = true`): solo and 2-slot batched speculative rounds checkpoint
///    committed decoded tokens and reuse them on the follow-up turn.
#[tokio::test]
async fn drafter_cross_slot_fork_x1_and_opt_in_decode_prefix_reuse() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab;
    let user_tok = (v - 3) as u32;

    // 1. Cross-slot fork with GpuDrafter (default X1 mode: reuse_decode_prefix = false).
    let sys = ids(710, 7, v - 4);
    let mut main_p = sys.clone();
    main_p.push(user_tok);
    main_p.extend(ids(711, 16, v - 4)); // len 24
    let mut sub_p = sys.clone();
    sub_p.push(user_tok);
    sub_p.extend(ids(712, 9, v - 4)); // len 17
    if sub_p[8] == main_p[8] {
        sub_p[8] = (sub_p[8] + 1) % (v - 4) as u32;
    }
    let mut main_p2 = main_p.clone();
    main_p2.extend(ids(713, 6, v - 4)); // len 30

    let cold_sub = run_plain_greedy(t, Elem::BF16, &sub_p, 8).await;
    let cold_main2 = run_plain_greedy(t, Elem::BF16, &main_p2, 8).await;

    let handle_ab = EngineHandle::spawn(
        move || {
            let t = tiny(Kind::Plain);
            let m = t.model(fresh_cx(), Elem::BF16);
            let drafter = tiny_drafter_for(&m, 7701);
            let vocab = t.cfg.unpadded_vocab as u32;
            let core = InklingCore::with_drafter(m, CTX, 3, vocab, vec![vocab - 1], SMALL, drafter)
                .map_err(|e| CoreError::Backend(e.to_string()))?
                .with_always_draft()
                .with_anchor_token(Some(user_tok));
            Ok(Box::new(core) as Box<dyn Core>)
        },
        SchedConfig::default(),
        Arc::new(Metrics::new(CTX, 3)),
    )
    .unwrap();
    let sched_ab = handle_ab.scheduler();

    async fn run_greedy(sched: &Scheduler, prompt: Vec<u32>, budget: u32) -> RunResult {
        let io = Arc::new(Mutex::new(Vec::new()));
        let ro = Arc::new(Mutex::new(Vec::new()));
        run_job(
            sched,
            prompt,
            budget,
            Box::new(RecordingChooser {
                inner: GreedyChooser,
                rows: Arc::clone(&ro),
            }),
            Box::new(RecordOutput::new(Arc::clone(&io))),
            io,
            ro,
            true,
        )
        .await
    }

    // Main warms slot 0 (24 tokens, pinned anchor at 7).
    let r_m1 = run_greedy(&sched_ab, main_p, 8).await;
    assert_eq!(r_m1.timings.slot_id, 0);
    assert_eq!(r_m1.timings.cached_n, 0);

    // Subagent arrives while [0, 1, 2] are free -> lands on empty slot 1, forks anchor 7 from slot 0!
    let r_sub = run_greedy(&sched_ab, sub_p, 8).await;
    assert_eq!(
        r_sub.timings.slot_id, 1,
        "choose_slot must route subagent to empty slot 1"
    );
    assert_eq!(
        r_sub.timings.cached_n, 7,
        "subagent must fork pinned anchor 7 from slot 0"
    );
    assert!(r_sub.timings.draft_n > 0);
    assert_eq!(r_sub.ids, cold_sub.ids, "X1 ids on drafter cross-slot fork");
    assert_eq!(
        r_sub.rows, cold_sub.rows,
        "X1 logits bytes on drafter cross-slot fork"
    );

    // Main's follow-up still hits its intact 24-token cache on slot 0 (X1)!
    let r_m2 = run_greedy(&sched_ab, main_p2, 8).await;
    assert_eq!(r_m2.timings.slot_id, 0);
    assert_eq!(r_m2.timings.cached_n, 24);
    assert_eq!(r_m2.ids, cold_main2.ids, "X1 ids on preserved main slot");
    assert_eq!(
        r_m2.rows, cold_main2.rows,
        "X1 logits bytes on preserved main slot"
    );
    drop(handle_ab);

    // 2. Opt-in decode prefix reuse with GpuDrafter (2-slot batched speculative decode).
    let handle_c = EngineHandle::spawn(
        move || {
            let t = tiny(Kind::Plain);
            let m = t.model(fresh_cx(), Elem::BF16);
            let drafter = tiny_drafter_for(&m, 7702);
            let vocab = t.cfg.unpadded_vocab as u32;
            let core = InklingCore::with_drafter(m, CTX, 2, vocab, vec![vocab - 1], SMALL, drafter)
                .map_err(|e| CoreError::Backend(e.to_string()))?
                .with_always_draft()
                .with_reuse_decode_prefix(true);
            Ok(Box::new(core) as Box<dyn Core>)
        },
        SchedConfig::default(),
        Arc::new(Metrics::new(CTX, 2)),
    )
    .unwrap();
    let sched_c = handle_c.scheduler();

    let pa = ids(720, 12, v - 4);
    let pb = ids(721, 14, v - 4);
    let (ga1, gb1) = tokio::join!(
        run_greedy(&sched_c, pa.clone(), 10),
        run_greedy(&sched_c, pb.clone(), 10)
    );
    assert_eq!(ga1.ids.len(), 10);
    assert_eq!(gb1.ids.len(), 10);
    assert!(ga1.timings.draft_n > 0);
    assert!(gb1.timings.draft_n > 0);

    // Follow-up turns append all 10 generated tokens + 4 new tokens -> must reuse prompt + 9 committed decode tokens!
    let mut pa2 = pa.clone();
    pa2.extend_from_slice(&ga1.ids);
    pa2.extend_from_slice(&ids(722, 4, v - 4));
    let mut pb2 = pb.clone();
    pb2.extend_from_slice(&gb1.ids);
    pb2.extend_from_slice(&ids(723, 4, v - 4));

    let (ga2, gb2) = tokio::join!(run_greedy(&sched_c, pa2, 6), run_greedy(&sched_c, pb2, 6));
    assert_eq!(
        ga2.timings.cached_n,
        (pa.len() + 9) as u64,
        "slot A must reuse 9 committed speculative decode tokens"
    );
    assert_eq!(
        gb2.timings.cached_n,
        (pb.len() + 9) as u64,
        "slot B must reuse 9 committed speculative decode tokens"
    );
    assert_eq!(ga2.ids.len(), 6);
    assert_eq!(gb2.ids.len(), 6);
    drop(handle_c);
}

/// Verifies `vcap_for_streams` caps (`1 -> 8`, `2 -> 6`, `3..=4 -> 4`, `5 -> 3`, `6..=8 -> 2`)
/// and exact 0-ULP drafted == plain parity for 2-slot paired (`VCAP = 6`) and 3-slot batched
/// (`VCAP = 4`, `3 × 4 = 12 <= 16`) GPU speculative decode.
#[tokio::test]
async fn vcap_for_streams_bounds_and_two_and_three_slot_parity() {
    use dflash::tree::vcap_for_streams;

    assert_eq!(vcap_for_streams(1, 16), 8);
    assert_eq!(vcap_for_streams(2, 16), 6);
    assert_eq!(vcap_for_streams(3, 16), 4);
    assert_eq!(vcap_for_streams(4, 16), 4);
    assert_eq!(vcap_for_streams(5, 16), 3);
    assert_eq!(vcap_for_streams(6, 16), 2);
    assert_eq!(vcap_for_streams(8, 16), 2);
    for streams in 1..=8 {
        assert!(streams * vcap_for_streams(streams, 16) <= 16);
    }

    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab as u32;
    let budget = 14u32;
    let prompts: Vec<Vec<u32>> = [1101u64, 1202, 1303]
        .iter()
        .enumerate()
        .map(|(i, &seed)| ids(seed, 8 + i * 2, t.cfg.unpadded_vocab))
        .collect();
    let seeds = [9101u64, 9202, 9303];
    let params = Params {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        ..Params::default()
    };

    let mut plain_wants = Vec::with_capacity(3);
    for (p, &seed) in prompts.iter().zip(seeds.iter()) {
        let h = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), Elem::BF16);
                let v = t.cfg.unpadded_vocab as u32;
                let core = InklingCore::with_policy(m, CTX, 1, v, vec![v - 1], SMALL)
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::new(Metrics::new(CTX, 1)),
        )
        .unwrap();
        let io = Arc::new(Mutex::new(Vec::new()));
        let ro = Arc::new(Mutex::new(Vec::new()));
        let res = run_job(
            &h.scheduler(),
            p.clone(),
            budget,
            Box::new(RecordingChooser {
                inner: SamplerChooser::new(Sampler::new(params.clone(), seed, v, vec![])),
                rows: Arc::clone(&ro),
            }),
            Box::new(RecordOutput::new(Arc::clone(&io))),
            io,
            ro,
            false,
        )
        .await;
        drop(h);
        plain_wants.push(res);
    }

    for slots in [2usize, 3] {
        let handle = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), Elem::BF16);
                let drafter = tiny_drafter_for(&m, 9400 + slots as u64);
                let v = t.cfg.unpadded_vocab as u32;
                let mut core =
                    InklingCore::with_drafter(m, CTX, slots, v, vec![v - 1], SMALL, drafter)
                        .map_err(|e| CoreError::Backend(e.to_string()))?
                        .with_always_draft();
                core.warm_spec_pipelines()?;
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::new(Metrics::new(CTX, slots)),
        )
        .unwrap();
        let sched = handle.scheduler();
        let make_job = |i: usize| {
            let io = Arc::new(Mutex::new(Vec::new()));
            let ro = Arc::new(Mutex::new(Vec::new()));
            run_job(
                &sched,
                prompts[i].clone(),
                budget,
                Box::new(RecordingChooser {
                    inner: SamplerChooser::new(Sampler::new(params.clone(), seeds[i], v, vec![])),
                    rows: Arc::clone(&ro),
                }),
                Box::new(RecordOutput::new(Arc::clone(&io))),
                io,
                ro,
                true,
            )
        };
        let gots = if slots == 2 {
            let (g0, g1) = tokio::join!(make_job(0), make_job(1));
            vec![g0, g1]
        } else {
            let (g0, g1, g2) = tokio::join!(make_job(0), make_job(1), make_job(2));
            vec![g0, g1, g2]
        };
        for (i, got) in gots.iter().enumerate() {
            assert_eq!(got.ids, plain_wants[i].ids, "{slots}-slot slot {i} ids");
            assert_eq!(
                got.rows, plain_wants[i].rows,
                "{slots}-slot slot {i} logits bytes"
            );
            assert!(got.timings.draft_n > 0, "{slots}-slot slot {i} must draft");
        }
        drop(handle);
    }
}

/// Verifies Wave 2 `T1` (`concur-batch-rows`) with `C = 8` concurrent slots:
/// 1. `vcap_for_streams(8, MAX_BATCH_DECODE_ROWS)` grants `8` verify rows per slot (`64` total).
/// 2. 8 concurrent seeded slots (`drafter ON` vs `OFF`) match solo plain ids and logits bytes 0-ULP
///    while each slot drafts `> 1` token per speculative round (`> 2` verify rows/slot).
/// 3. 8 concurrent unseeded `W4` lossless slots (`top_k = 0, top_p = 0.95, T = 1.0, lossless_spec`)
///    complete cleanly with batched GPU speculative rounds active across all 8 slots.
#[tokio::test]
async fn eight_concurrent_slots_verify_8_rows_each_and_lossless_parity() {
    use dflash::tree::vcap_for_streams;
    use model_inkling2::attend::{MAX_BATCH_DECODE_ROWS, MAX_DECODE_ROWS};

    assert_eq!(MAX_DECODE_ROWS, 16);
    assert_eq!(MAX_BATCH_DECODE_ROWS, 64);
    assert_eq!(vcap_for_streams(8, MAX_BATCH_DECODE_ROWS as usize), 8);

    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab as u32;
    let budget = 16u32;
    let prompts: Vec<Vec<u32>> = (0..8)
        .map(|i| ids(4100 + i as u64 * 19, 8 + (i % 4) * 2, t.cfg.unpadded_vocab))
        .collect();
    let seeds: Vec<u64> = (0..8).map(|i| 18_100 + i as u64 * 101).collect();
    let params_seeded = Params {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        ..Params::default()
    };

    // 1. Solo plain references for each of the 8 slots.
    let mut wants = Vec::with_capacity(8);
    for (p, &seed) in prompts.iter().zip(seeds.iter()) {
        let h = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), Elem::BF16);
                let v = t.cfg.unpadded_vocab as u32;
                let core = InklingCore::with_policy(m, CTX, 1, v, vec![v - 1], SMALL)
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::new(Metrics::new(CTX, 1)),
        )
        .unwrap();
        let io = Arc::new(Mutex::new(Vec::new()));
        let ro = Arc::new(Mutex::new(Vec::new()));
        let res = run_job(
            &h.scheduler(),
            p.clone(),
            budget,
            Box::new(RecordingChooser {
                inner: SamplerChooser::new(Sampler::new(params_seeded.clone(), seed, v, vec![])),
                rows: Arc::clone(&ro),
            }),
            Box::new(RecordOutput::new(Arc::clone(&io))),
            io,
            ro,
            false,
        )
        .await;
        drop(h);
        wants.push(res);
    }

    // 2. 8 concurrent slots: drafter OFF vs drafter ON.
    for enable_drafter in [false, true] {
        let handle = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), Elem::BF16);
                let drafter = tiny_drafter_for(&m, 9911);
                let v = t.cfg.unpadded_vocab as u32;
                let mut core = InklingCore::with_drafter(m, CTX, 8, v, vec![v - 1], SMALL, drafter)
                    .map_err(|e| CoreError::Backend(e.to_string()))?
                    .with_always_draft();
                core.warm_spec_pipelines()?;
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::new(Metrics::new(CTX, 8)),
        )
        .unwrap();
        let sched = handle.scheduler();
        let make_job = |i: usize| {
            let io = Arc::new(Mutex::new(Vec::new()));
            let ro = Arc::new(Mutex::new(Vec::new()));
            run_job(
                &sched,
                prompts[i].clone(),
                budget,
                Box::new(RecordingChooser {
                    inner: SamplerChooser::new(Sampler::new(
                        params_seeded.clone(),
                        seeds[i],
                        v,
                        vec![],
                    )),
                    rows: Arc::clone(&ro),
                }),
                Box::new(RecordOutput::new(Arc::clone(&io))),
                io,
                ro,
                enable_drafter,
            )
        };
        let (g0, g1, g2, g3, g4, g5, g6, g7) = tokio::join!(
            make_job(0),
            make_job(1),
            make_job(2),
            make_job(3),
            make_job(4),
            make_job(5),
            make_job(6),
            make_job(7),
        );
        let gots = [g0, g1, g2, g3, g4, g5, g6, g7];
        for (i, (got, want)) in gots.iter().zip(wants.iter()).enumerate() {
            assert_eq!(
                got.ids, want.ids,
                "8-slot draft={enable_drafter} slot {i} ids != solo plain"
            );
            assert_eq!(
                got.rows, want.rows,
                "8-slot draft={enable_drafter} slot {i} logits bytes != solo plain"
            );
            if enable_drafter {
                assert!(got.timings.draft_n > 0, "8-slot slot {i} must draft");
            } else {
                assert_eq!(got.timings.draft_n, 0);
            }
        }
        drop(handle);
    }

    // 3. Direct 8-slot `InklingCore::decode_walk_batch` check: verify all 8 slots draft `>= 2`
    // tokens in a single round (impossible when `slot_cap = 2`), exercising `slot_cap = 8`.
    {
        struct AlwaysFreeWalk(u32);
        impl serve::seam::Walk for AlwaysFreeWalk {
            fn decided(&mut self, _id: u32) -> WalkNext {
                self.0 = self.0.saturating_sub(1);
                if self.0 == 0 {
                    WalkNext::Stop
                } else {
                    WalkNext::Free
                }
            }
            fn remaining_budget(&self) -> u32 {
                self.0
            }
        }
        let t = tiny(Kind::Plain);
        let m = t.model(fresh_cx(), Elem::BF16);
        let drafter = tiny_drafter_for(&m, 9922);
        let v = t.cfg.unpadded_vocab as u32;
        let mut core = InklingCore::with_drafter(m, CTX, 8, v, vec![v - 1], SMALL, drafter)
            .unwrap()
            .with_always_draft();
        core.warm_spec_pipelines().unwrap();
        for (s, prompt) in prompts.iter().enumerate().take(8) {
            let have = core.begin(s, prompt).unwrap();
            if have < prompt.len() {
                core.prefill(s, &prompt[have..], true).unwrap();
            }
        }
        let mut walks = [
            AlwaysFreeWalk(budget),
            AlwaysFreeWalk(budget),
            AlwaysFreeWalk(budget),
            AlwaysFreeWalk(budget),
            AlwaysFreeWalk(budget),
            AlwaysFreeWalk(budget),
            AlwaysFreeWalk(budget),
            AlwaysFreeWalk(budget),
        ];
        let step_items: Vec<(usize, WalkStep<'_>)> = walks
            .iter_mut()
            .enumerate()
            .map(|(s, w)| {
                (
                    s,
                    WalkStep {
                        pos: prompts[s].len() as u64,
                        prior: &prompts[s],
                        draft: true,
                        chooser: &GreedyChooser,
                        walk: w,
                    },
                )
            })
            .collect();
        let outcomes = core.decode_walk_batch(step_items);
        for (s, res) in outcomes.into_iter().enumerate() {
            let outcome = res.unwrap_or_else(|e| panic!("8-slot decode_walk_batch slot {s}: {e}"));
            assert!(
                outcome.spec.rounds == 1 && outcome.spec.drafted >= 2,
                "8-slot slot {s} expected >= 2 drafted tokens in 1 round (slot_cap=8), got {:?}",
                outcome.spec
            );
            let stats = core.slot_spec_stats(s).unwrap();
            assert_eq!(stats.rounds, 1);
            assert!(stats.drafted >= 2);
        }
    }

    // 4. 8 concurrent unseeded W4 lossless slots (`top_k = 0, top_p = 0.95, T = 1.0`).
    let params_unseeded = Params {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 0,
        ..Params::default()
    };
    let handle8 = EngineHandle::spawn(
        move || {
            let t = tiny(Kind::Plain);
            let m = t.model(fresh_cx(), Elem::BF16);
            let drafter = tiny_drafter_for(&m, 9933);
            let v = t.cfg.unpadded_vocab as u32;
            let mut core = InklingCore::with_drafter(m, CTX, 8, v, vec![v - 1], SMALL, drafter)
                .map_err(|e| CoreError::Backend(e.to_string()))?
                .with_always_draft();
            core.warm_spec_pipelines()?;
            Ok(Box::new(core) as Box<dyn Core>)
        },
        SchedConfig::default(),
        Arc::new(Metrics::new(CTX, 8)),
    )
    .unwrap();
    let sched8 = handle8.scheduler();
    let make_job8 = |i: usize| {
        let io = Arc::new(Mutex::new(Vec::new()));
        let ro = Arc::new(Mutex::new(Vec::new()));
        let p = ids(1900 + i as u64 * 23, 8 + (i % 4), t.cfg.unpadded_vocab);
        run_job(
            &sched8,
            p,
            budget,
            Box::new(SamplerChooser::new(
                Sampler::new(params_unseeded.clone(), 98_000 + i as u64, v, vec![])
                    .with_lossless_spec(true),
            )),
            Box::new(RecordOutput::new(Arc::clone(&io))),
            io,
            ro,
            true,
        )
    };
    let (r0, r1, r2, r3, r4, r5, r6, r7) = tokio::join!(
        make_job8(0),
        make_job8(1),
        make_job8(2),
        make_job8(3),
        make_job8(4),
        make_job8(5),
        make_job8(6),
        make_job8(7),
    );
    for (i, got) in [r0, r1, r2, r3, r4, r5, r6, r7].iter().enumerate() {
        assert!(!got.ids.is_empty(), "8-slot lossless slot {i} empty");
        assert!(got.ids.iter().all(|&id| id < v));
        assert!(
            got.timings.draft_n > 0,
            "8-slot lossless slot {i} must execute batched GPU speculative rounds"
        );
    }
    drop(handle8);
}

/// Verifies Wave 2 `T3` (`dflash-batch`) end-to-end in `serve` with an `INT8` `GpuDrafter` at
/// `C = 4` and `C = 8`: seeded 0-ULP parity vs solo plain decode and `W4` lossless rejection
/// sampling (`top_k = 0, top_p = 0.95, T = 1.0`).
#[tokio::test]
async fn four_and_eight_concurrent_slots_int8_batched_draft_and_lossless_parity() {
    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab as u32;
    let budget = 14u32;
    let prompts: Vec<Vec<u32>> = (0..8)
        .map(|i| ids(5200 + i as u64 * 29, 8 + (i % 4), t.cfg.unpadded_vocab))
        .collect();
    let seeds: Vec<u64> = (0..8).map(|i| 24_100 + i as u64 * 73).collect();
    let params_seeded = Params {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        ..Params::default()
    };

    let mut wants = Vec::with_capacity(8);
    for (p, &seed) in prompts.iter().zip(seeds.iter()) {
        let h = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), Elem::BF16);
                let v = t.cfg.unpadded_vocab as u32;
                let core = InklingCore::with_policy(m, CTX, 1, v, vec![v - 1], SMALL)
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::new(Metrics::new(CTX, 1)),
        )
        .unwrap();
        let io = Arc::new(Mutex::new(Vec::new()));
        let ro = Arc::new(Mutex::new(Vec::new()));
        let res = run_job(
            &h.scheduler(),
            p.clone(),
            budget,
            Box::new(RecordingChooser {
                inner: SamplerChooser::new(Sampler::new(params_seeded.clone(), seed, v, vec![])),
                rows: Arc::clone(&ro),
            }),
            Box::new(RecordOutput::new(Arc::clone(&io))),
            io,
            ro,
            false,
        )
        .await;
        drop(h);
        wants.push(res);
    }

    for slots in [4usize, 8] {
        let handle = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), Elem::BF16);
                let drafter = tiny_drafter_i8_for(&m, 9950 + slots as u64);
                let v = t.cfg.unpadded_vocab as u32;
                let mut core =
                    InklingCore::with_drafter(m, CTX, slots, v, vec![v - 1], SMALL, drafter)
                        .map_err(|e| CoreError::Backend(e.to_string()))?
                        .with_always_draft();
                core.warm_spec_pipelines()?;
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::new(Metrics::new(CTX, slots)),
        )
        .unwrap();
        let sched = handle.scheduler();
        let make_job = |i: usize| {
            let io = Arc::new(Mutex::new(Vec::new()));
            let ro = Arc::new(Mutex::new(Vec::new()));
            run_job(
                &sched,
                prompts[i].clone(),
                budget,
                Box::new(RecordingChooser {
                    inner: SamplerChooser::new(Sampler::new(
                        params_seeded.clone(),
                        seeds[i],
                        v,
                        vec![],
                    )),
                    rows: Arc::clone(&ro),
                }),
                Box::new(RecordOutput::new(Arc::clone(&io))),
                io,
                ro,
                true,
            )
        };
        let gots = if slots == 4 {
            let (g0, g1, g2, g3) = tokio::join!(make_job(0), make_job(1), make_job(2), make_job(3));
            vec![g0, g1, g2, g3]
        } else {
            let (g0, g1, g2, g3, g4, g5, g6, g7) = tokio::join!(
                make_job(0),
                make_job(1),
                make_job(2),
                make_job(3),
                make_job(4),
                make_job(5),
                make_job(6),
                make_job(7),
            );
            vec![g0, g1, g2, g3, g4, g5, g6, g7]
        };
        for (i, got) in gots.iter().enumerate() {
            assert_eq!(got.ids, wants[i].ids, "INT8 C={slots} slot {i} ids");
            assert_eq!(got.rows, wants[i].rows, "INT8 C={slots} slot {i} rows");
            assert!(
                got.timings.draft_n > 0,
                "INT8 C={slots} slot {i} must draft"
            );
        }
        drop(handle);
    }

    let params_unseeded = Params {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 0,
        ..Params::default()
    };
    for slots in [4usize, 8] {
        let handle = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), Elem::BF16);
                let drafter = tiny_drafter_i8_for(&m, 9980 + slots as u64);
                let v = t.cfg.unpadded_vocab as u32;
                let mut core =
                    InklingCore::with_drafter(m, CTX, slots, v, vec![v - 1], SMALL, drafter)
                        .map_err(|e| CoreError::Backend(e.to_string()))?
                        .with_always_draft();
                core.warm_spec_pipelines()?;
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::new(Metrics::new(CTX, slots)),
        )
        .unwrap();
        let sched = handle.scheduler();
        let make_job = |i: usize| {
            let io = Arc::new(Mutex::new(Vec::new()));
            let ro = Arc::new(Mutex::new(Vec::new()));
            run_job(
                &sched,
                prompts[i].clone(),
                budget,
                Box::new(SamplerChooser::new(
                    Sampler::new(params_unseeded.clone(), 95_000 + i as u64, v, vec![])
                        .with_lossless_spec(true),
                )),
                Box::new(RecordOutput::new(Arc::clone(&io))),
                io,
                ro,
                true,
            )
        };
        let gots = if slots == 4 {
            let (g0, g1, g2, g3) = tokio::join!(make_job(0), make_job(1), make_job(2), make_job(3));
            vec![g0, g1, g2, g3]
        } else {
            let (g0, g1, g2, g3, g4, g5, g6, g7) = tokio::join!(
                make_job(0),
                make_job(1),
                make_job(2),
                make_job(3),
                make_job(4),
                make_job(5),
                make_job(6),
                make_job(7),
            );
            vec![g0, g1, g2, g3, g4, g5, g6, g7]
        };
        for (i, got) in gots.iter().enumerate() {
            assert!(
                !got.ids.is_empty(),
                "INT8 lossless C={slots} slot {i} empty"
            );
            assert!(got.ids.iter().all(|&id| id < v));
            assert!(
                got.timings.draft_n > 0,
                "INT8 lossless C={slots} slot {i} must draft"
            );
        }
        drop(handle);
    }
}

/// Verifies T3 (`gpu-topk-topp`): GPU top-64 + `VocabTailStats` plumbing across `Model`,
/// `VerifyStep`, `InkRow`, `SamplerChooser`, and `row_target_dist` (lossless block verification):
/// 1. Seeded `top_k = 0, top_p = 0.95` with positive penalties (`rep/pres/freq`) matches plain
///    decode bit-for-bit AND populates `Row::topk()` + `Row::topk_stats()` matching full logits.
/// 2. Unseeded lossless block verification (`W4` parity) at `top_k = 0, top_p = 0.95` (both
///    unpenalized and with positive penalties) hits `try_dist_from_topk_with_stats` cleanly with
///    exact support and probability parity vs `dist_from_logits`.
#[tokio::test]
async fn gpu_topk_stats_fast_path_lossless_block_verify_and_penalty_parity() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct StatsCheckingChooser {
        inner: SamplerChooser,
        rows: Arc<Mutex<Vec<Vec<u8>>>>,
        stats_seen: Arc<AtomicUsize>,
        fast_hits: Arc<AtomicUsize>,
    }

    impl Chooser for StatsCheckingChooser {
        fn choose(&self, pos: u64, prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
            let logits = row.logits()?;
            self.rows
                .lock()
                .unwrap()
                .push(logits.iter().flat_map(|f| f.to_le_bytes()).collect());
            if let Some(st) = row.topk_stats() {
                self.stats_seen.fetch_add(1, Ordering::Relaxed);
                let max_ref = logits
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .fold(f32::NEG_INFINITY, f32::max);
                assert_eq!(
                    st.max_logit.to_bits(),
                    max_ref.to_bits(),
                    "Row::topk_stats max_logit must match full logits"
                );
                let mut l1_ref = 0.0_f64;
                let mut l2_ref = 0.0_f64;
                for &v in logits {
                    if v.is_finite() {
                        let d = f64::from(v) - f64::from(max_ref);
                        l1_ref += d.exp();
                        l2_ref += (d * 0.5).exp();
                    }
                }
                let rel1 = (f64::from(st.sum_exp_t1) - l1_ref).abs() / l1_ref;
                let rel2 = (f64::from(st.sum_exp_t2) - l2_ref).abs() / l2_ref;
                assert!(rel1 <= 1e-5, "Row::topk_stats l1 rel err {rel1:.3e}");
                assert!(rel2 <= 1e-5, "Row::topk_stats l2 rel err {rel2:.3e}");
                if let Some(pairs) = row.topk() {
                    let want_id = self.inner.sampler().choose_from_logits(pos, prior, logits);
                    if let Some(got_id) = self.inner.sampler().try_choose_from_topk_with_stats(
                        pos,
                        prior,
                        pairs,
                        Some(st),
                    ) {
                        assert_eq!(got_id, want_id, "fast path token mismatch at pos={pos}");
                        self.fast_hits.fetch_add(1, Ordering::Relaxed);
                    }
                    let want_dist = self.inner.sampler().dist_from_logits(prior, logits);
                    if let Some(got_dist) =
                        self.inner
                            .sampler()
                            .try_dist_from_topk_with_stats(prior, pairs, Some(st))
                    {
                        assert_eq!(got_dist.len(), want_dist.len(), "dist support len mismatch");
                        for (&(gid, gp), &(wid, wp)) in got_dist.iter().zip(want_dist.iter()) {
                            assert_eq!(gid, wid, "dist token id mismatch");
                            assert!(
                                (gp - wp).abs() <= 1e-12,
                                "dist prob diff too large: {gp} vs {wp}"
                            );
                        }
                    }
                }
            }
            self.inner.choose(pos, prior, row)
        }

        fn draft_hint(&self) -> Option<&Sampler> {
            self.inner.draft_hint()
        }
    }

    let t = tiny(Kind::Plain);
    let v = t.cfg.unpadded_vocab as u32;
    let prompt = ids(6301, 10, t.cfg.unpadded_vocab);
    let budget = 14u32;

    let param_cases = [
        // Case 0: sharp temperature on tiny random toy weights so top-64 covers top_p=0.95 -> fast path hits.
        (
            Params {
                temperature: 0.15,
                top_k: 0,
                top_p: 0.95,
                min_p: 0.0,
                ..Params::default()
            },
            true,
        ),
        // Case 1: positive penalties (`rep/pres/freq`) + `top_p=0.95, min_p=0.25` -> fast path hits with penalties.
        (
            Params {
                temperature: 0.2,
                top_k: 0,
                top_p: 0.95,
                min_p: 0.05,
                repetition_penalty: 1.15,
                presence_penalty: 0.25,
                frequency_penalty: 0.15,
                ..Params::default()
            },
            true,
        ),
        // Case 2: flat random toy logits at T=1.0, top_k=0, top_p=0.95 (tests both fast path & clean fallback parity).
        (
            Params {
                temperature: 1.0,
                top_k: 0,
                top_p: 0.95,
                min_p: 0.0,
                repetition_penalty: 1.1,
                presence_penalty: 0.1,
                frequency_penalty: 0.05,
                ..Params::default()
            },
            false,
        ),
    ];

    for (ci, (params, expect_fast_hits)) in param_cases.iter().enumerate() {
        let seed = 42_000 + ci as u64;
        let h_plain = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), Elem::BF16);
                let v = t.cfg.unpadded_vocab as u32;
                let core = InklingCore::with_policy(m, CTX, 1, v, vec![v - 1], SMALL)
                    .map_err(|e| CoreError::Backend(e.to_string()))?;
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::new(Metrics::new(CTX, 1)),
        )
        .unwrap();
        let ids_p = Arc::new(Mutex::new(Vec::new()));
        let rows_p = Arc::new(Mutex::new(Vec::new()));
        let stats_p = Arc::new(AtomicUsize::new(0));
        let hits_p = Arc::new(AtomicUsize::new(0));
        let plain = run_job(
            &h_plain.scheduler(),
            prompt.clone(),
            budget,
            Box::new(StatsCheckingChooser {
                inner: SamplerChooser::new(Sampler::new(params.clone(), seed, v, vec![])),
                rows: Arc::clone(&rows_p),
                stats_seen: Arc::clone(&stats_p),
                fast_hits: Arc::clone(&hits_p),
            }),
            Box::new(RecordOutput::new(Arc::clone(&ids_p))),
            ids_p,
            rows_p,
            false,
        )
        .await;
        drop(h_plain);
        assert!(
            stats_p.load(Ordering::Relaxed) >= (budget as usize - 1),
            "plain decode case {ci} must populate topk_stats on every decode step"
        );
        if *expect_fast_hits {
            assert!(
                hits_p.load(Ordering::Relaxed) > 0,
                "plain decode case {ci} must engage GPU topk fast path"
            );
        }

        // Seeded GPU drafter parity (0-ULP ids & logits bytes).
        let h_draft = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), Elem::BF16);
                let drafter = tiny_drafter_for(&m, 5510 + ci as u64);
                let v = t.cfg.unpadded_vocab as u32;
                let core = InklingCore::with_drafter(m, CTX, 1, v, vec![v - 1], SMALL, drafter)
                    .map_err(|e| CoreError::Backend(e.to_string()))?
                    .with_always_draft();
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::new(Metrics::new(CTX, 1)),
        )
        .unwrap();
        let ids_d = Arc::new(Mutex::new(Vec::new()));
        let rows_d = Arc::new(Mutex::new(Vec::new()));
        let stats_d = Arc::new(AtomicUsize::new(0));
        let hits_d = Arc::new(AtomicUsize::new(0));
        let drafted = run_job(
            &h_draft.scheduler(),
            prompt.clone(),
            budget,
            Box::new(StatsCheckingChooser {
                inner: SamplerChooser::new(Sampler::new(params.clone(), seed, v, vec![])),
                rows: Arc::clone(&rows_d),
                stats_seen: Arc::clone(&stats_d),
                fast_hits: Arc::clone(&hits_d),
            }),
            Box::new(RecordOutput::new(Arc::clone(&ids_d))),
            ids_d,
            rows_d,
            true,
        )
        .await;
        drop(h_draft);
        assert_eq!(drafted.ids, plain.ids, "case {ci} drafted ids vs plain");
        assert_eq!(
            drafted.rows, plain.rows,
            "case {ci} drafted logits vs plain"
        );
        assert!(drafted.timings.draft_n > 0, "case {ci} must draft");
        assert!(
            stats_d.load(Ordering::Relaxed) > 0,
            "case {ci} verify rows must carry topk_stats"
        );

        // Unseeded lossless Block Verification (`W4` path) using `row_target_dist` -> `try_dist_from_topk_with_stats`.
        let h_lossless = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), Elem::BF16);
                let drafter = tiny_drafter_for(&m, 5590 + ci as u64);
                let v = t.cfg.unpadded_vocab as u32;
                let mut core = InklingCore::with_drafter(m, CTX, 1, v, vec![v - 1], SMALL, drafter)
                    .map_err(|e| CoreError::Backend(e.to_string()))?
                    .with_always_draft();
                core.warm_spec_pipelines()?;
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            Arc::new(Metrics::new(CTX, 1)),
        )
        .unwrap();
        let ids_l = Arc::new(Mutex::new(Vec::new()));
        let rows_l = Arc::new(Mutex::new(Vec::new()));
        let lossless = run_job(
            &h_lossless.scheduler(),
            prompt.clone(),
            budget,
            Box::new(SamplerChooser::new(
                Sampler::new(params.clone(), 88_000 + ci as u64, v, vec![])
                    .with_lossless_spec(true),
            )),
            Box::new(RecordOutput::new(Arc::clone(&ids_l))),
            ids_l,
            rows_l,
            true,
        )
        .await;
        drop(h_lossless);
        assert_eq!(
            lossless.ids.len(),
            budget as usize,
            "lossless case {ci} must fill budget"
        );
        assert!(lossless.ids.iter().all(|&id| id < v));
        assert!(
            lossless.timings.draft_n > 0,
            "lossless case {ci} must execute GPU block verification rounds"
        );
    }
}

/// Verifies Item #3 (`solo_vcap_at`):
/// 1. `solo_vcap_at` opens solo `VCAP` from `8` to `16` on `skip_drafter` lookup rounds and
///    deep Q8 KV (`anchor >= 65_536`), while keeping short-context / BF16 solo at `8`.
/// 2. End-to-end solo `run_gpu_tree_round` on a repeating prompt triggers `skip_drafter` with
///    up to `16`-row lookup verification (`draft_n >= 8`, matching plain 0-ULP on `BF16` and `U8`).
#[tokio::test]
async fn solo_vcap_16_on_skip_drafter_lookup_and_deep_q8() {
    use dflash::tree::solo_vcap_at;

    assert_eq!(solo_vcap_at(16, 0, false, false), 8);
    assert_eq!(solo_vcap_at(16, 65_535, true, false), 8);
    assert_eq!(solo_vcap_at(16, 65_536, true, false), 16);
    assert_eq!(solo_vcap_at(16, 128_000, false, false), 8);
    assert_eq!(solo_vcap_at(16, 0, false, true), 16);
    assert_eq!(solo_vcap_at(10, 0, false, true), 10);

    let t = tiny(Kind::Plain);
    let base = ids(1301, 14, t.cfg.unpadded_vocab);
    let mut prompt = base.clone();
    prompt.extend_from_slice(&ids(1302, 18, t.cfg.unpadded_vocab));
    prompt.extend_from_slice(&base);
    let budget = 24u32;

    for kv in [Elem::BF16, Elem::U8] {
        let plain = run_plain_greedy(t, kv, &prompt, budget).await;
        let metrics = Arc::new(Metrics::new(CTX, 1));
        let handle = EngineHandle::spawn(
            move || {
                let t = tiny(Kind::Plain);
                let m = t.model(fresh_cx(), kv);
                let drafter = tiny_drafter_i8_for(&m, 2027);
                let v = t.cfg.unpadded_vocab as u32;
                let mut core = InklingCore::with_drafter(m, CTX, 1, v, vec![v - 1], SMALL, drafter)
                    .map_err(|e| CoreError::Backend(e.to_string()))?
                    .with_always_draft();
                core.warm_spec_pipelines()?;
                Ok(Box::new(core) as Box<dyn Core>)
            },
            SchedConfig::default(),
            metrics,
        )
        .unwrap();
        let ids_d = Arc::new(Mutex::new(Vec::new()));
        let rows_d = Arc::new(Mutex::new(Vec::new()));
        let got = run_job(
            &handle.scheduler(),
            prompt.clone(),
            budget,
            Box::new(RecordingChooser {
                inner: GreedyChooser,
                rows: Arc::clone(&rows_d),
            }),
            Box::new(RecordOutput::new(Arc::clone(&ids_d))),
            ids_d,
            rows_d,
            true,
        )
        .await;
        assert_eq!(got.ids, plain.ids, "kv={kv:?} skip-drafter vcap=16 ids");
        assert_eq!(got.rows, plain.rows, "kv={kv:?} skip-drafter vcap=16 rows");
        assert!(
            got.timings.draft_n >= 8,
            "kv={kv:?} lookup-skip vcap=16 must propose >= 8 draft tokens (got {})",
            got.timings.draft_n
        );
        drop(handle);
    }
}
