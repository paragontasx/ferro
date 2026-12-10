//! Core seam between the scheduler/engine thread and any model backend.
//!
//! Implemented by `InklingCore` (real & toy Inkling 2 HR-NAX packs) and `ScriptCore` (feature `script-engine`).

use std::cell::RefCell;

use chat::types::RawTokenLogprob;
use thiserror::Error;

/// Static geometry and serving parameters of a loaded core.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreInfo {
    /// Output rows of the language-model head (e.g. 200,058 for Inkling 2 Mini).
    pub vocab_rows: u32,
    /// Defined vocabulary tokens (e.g. 200,058 for Inkling 2 Mini; rows `>= defined_vocab` are undefined).
    pub defined_vocab: u32,
    /// Tokens of context per slot (`--ctx-size`).
    pub ctx_size: u64,
    /// Number of concurrent request slots (`--max-concurrent`).
    pub slots: usize,
    /// Maximum tokens per `Core::prefill` chunk (2,048 for Inkling 2 Mini).
    pub chunk: u32,
    /// EOS token ids from `generation_config.json`.
    pub stop_ids: Vec<u32>,
}

/// Errors produced by a `Core` operation; the engine thread resets the slot and turns this into
/// an OpenAI `500 engine_error`.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid slot index {0}")]
    InvalidSlot(usize),
    #[error("slot {slot} context exceeded ({have} + {add} > {ctx_size})")]
    ContextExceeded {
        slot: usize,
        have: u64,
        add: u64,
        ctx_size: u64,
    },
    #[error("no logits row available for slot {0}")]
    NoLogits(usize),
    #[error("backend error: {0}")]
    Backend(String),
    #[error("scripted failure: {0}")]
    ScriptedFailure(String),
    /// `Core::media` was given images by a core that takes none.
    #[error("slot {slot}: this model takes no images ({count} given)")]
    MediaUnsupported { slot: usize, count: usize },
}

/// Policy passed to `Core::end` when a request finishes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Keep {
    /// Reset the slot completely (E4).
    Nothing,
    /// Retain prefix state for future reuse (E5).
    Prefix,
}

/// Outcome of one [`Core::idle_work`] pass between ticks while all slots are free.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdleWork {
    /// One unit of background work was performed (call again if still idle).
    Did,
    /// Work remains, but the staging queue is at its byte limit; pause briefly and retry.
    Blocked,
    /// Nothing left to stage; sleep until a request arrives or `idle_touch` is due.
    Nothing,
}

/// Tokens decided in one `Core::decode` step (1 in E4; 1..=K in E6).
pub type Run = Vec<u32>;

/// Read-only view of the current logits row for one slot, supporting either GPU argmax (4 bytes
/// read back, E4-D9) or full FP32 host readback.
pub trait Row {
    /// Plain greedy argmax (lowest id on ties), executed on the GPU when available.
    fn argmax(&self) -> Result<u32, CoreError>;
    /// Optional precomputed GPU top-K `(token_id, logit)` pairs over `0..vocab_rows` (`None` when unavailable).
    fn topk(&self) -> Option<&[(u32, f32)]> {
        None
    }
    /// Optional precomputed GPU full-vocab tail statistics paired with [`Self::topk`] (`None` when unavailable).
    fn topk_stats(&self) -> Option<chat::sampler::VocabTailStats> {
        None
    }
    /// Full FP32 logits row on the host (`vocab_rows` elements).
    fn logits(&self) -> Result<&[f32], CoreError>;
}

/// Pure token chooser (implemented by `chat::sampler`, §9.2, E4-D10).
pub trait Chooser {
    fn choose(&self, pos: u64, prior: &[u32], row: &dyn Row) -> Result<u32, CoreError>;

    /// Choose a token and optionally return its raw `T = 1.0` model logprob + `top_logprobs`.
    fn choose_with_logprob(
        &self,
        pos: u64,
        prior: &[u32],
        row: &dyn Row,
    ) -> Result<(u32, Option<RawTokenLogprob>), CoreError> {
        Ok((self.choose(pos, prior, row)?, None))
    }

    /// Extract exact raw `T = 1.0` model logprob + `top_logprobs` for an already-selected token
    /// (e.g. accepted speculative draft or lossless residual token) from target `row`.
    /// Returns `Ok(None)` when logprobs/confidence collection is disabled.
    fn logprob_for_token(
        &self,
        _tok: u32,
        _row: &dyn Row,
    ) -> Result<Option<RawTokenLogprob>, CoreError> {
        Ok(None)
    }

    /// True when the caller requested wire JSON `logprobs` on HTTP responses.
    fn wants_wire_logprobs(&self) -> bool {
        false
    }

    /// True when either wire JSON `logprobs` or internal `ReasoningConfidence` tracking
    /// (`--soft-think-landing` / `iq-quorum`) needs per-token logprobs.
    fn wants_logprobs(&self) -> bool {
        self.wants_wire_logprobs()
    }

    /// Enable chosen-token logprob extraction for incremental `ReasoningConfidence` tracking
    /// without enabling wire JSON `logprobs` output (used when `JobRequest::collect_confidence`).
    fn enable_confidence(&mut self) {}

    /// Optional read-only access to the request's [`chat::sampler::Sampler`] so speculative tree
    /// drafting can couple to the target's deterministic RNG draw without changing any output
    /// (EI-D8, T21 F1).
    fn draft_hint(&self) -> Option<&chat::sampler::Sampler> {
        None
    }
}

/// Plain greedy chooser: delegates to [`Row::argmax`].
pub struct Argmax;

impl Chooser for Argmax {
    fn choose(&self, _pos: u64, _prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
        row.argmax()
    }
}

/// Signal from [`Walk::decided`] telling a speculative round whether the turn can choose another
/// free token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkNext {
    /// Output machine is still in `Next::Free`, budget remains, and the request is not cancelled.
    Free,
    /// Stop choosing: the output machine ended, a forced token is due, the budget is spent, or
    /// the request was cancelled.
    Stop,
}

/// Callback invoked once per decided token, in order, before the next token of a speculative round
/// is chosen.
///
/// Pushes each decided token into the output machine, updates live token counts, and emits SSE
/// events immediately so forced tokens, stop strings, tool calls, and turn ends inside a round
/// take effect before any subsequent token is chosen.
pub trait Walk {
    /// Deliver one decided token id. Returns [`WalkNext::Stop`] if no further token may be chosen.
    fn decided(&mut self, id: u32) -> WalkNext;

    /// Deliver one decided token id paired with its optional raw `T = 1.0` model logprob.
    fn decided_with_logprob(&mut self, id: u32, _logprob: Option<RawTokenLogprob>) -> WalkNext {
        self.decided(id)
    }

    /// Maximum additional tokens allowed by the request's completion budget after any tokens
    /// already delivered to [`Walk::decided`].
    fn remaining_budget(&self) -> u32 {
        u32::MAX
    }
}

/// Speculative-decoding counters produced by one [`Core::decode_walk`] call (EI §9.5, E6 §8.5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecStep {
    /// Draft rounds that verified at least one guess (`0` or `1`).
    pub rounds: u64,
    /// Guesses verified in this step (`rows - 1` when `rounds == 1`).
    pub drafted: u64,
    /// Guesses accepted in this step.
    pub accepted: u64,
    /// Plain decode ticks executed while the drafter was armed.
    pub plain_ticks: u64,
}

/// Result of [`Core::decode_walk`]: the tokens delivered to `walk` and speculative counters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WalkOutcome {
    pub run: Run,
    pub spec: SpecStep,
}

/// Arguments to [`Core::decode_walk`] for a `Next::Free` turn step.
pub struct WalkStep<'a> {
    pub chooser: &'a dyn Chooser,
    pub prior: &'a [u32],
    pub pos: u64,
    /// False when the caller set `enable_drafter: false` for this request.
    pub draft: bool,
    pub walk: &'a mut dyn Walk,
}

/// One decode instruction from the turn loop to `Core::decode`.
pub enum Step<'a> {
    Choose {
        chooser: &'a dyn Chooser,
        prior: &'a [u32],
        pos: u64,
    },
    Force(&'a [u32]),
}

/// Owns the model and every slot's state. Lives on the engine thread; not `Send`.
pub trait Core {
    fn info(&self) -> CoreInfo;

    /// Make `slot` ready for `prompt`. Returns how many leading prompt tokens its state already
    /// holds (0 in E4; prefix-cache hit length in E5).
    fn begin(&mut self, slot: usize, prompt: &[u32]) -> Result<usize, CoreError>;

    /// Compute one chunk of prompt (at most `info().chunk` tokens). `last` asks for the last
    /// row's logits to be retained for the first `decode`.
    fn prefill(&mut self, slot: usize, ids: &[u32], last: bool) -> Result<(), CoreError>;

    /// Advance by one decision: feeds `Force` tokens or lets `chooser` pick from the current row.
    /// Returns the tokens now decided, in order (length 1 in E4; 1..=K in E6).
    fn decode(&mut self, slot: usize, step: Step<'_>) -> Result<Run, CoreError>;

    /// Release the slot after a request ends (or fails/cancels).
    fn end(&mut self, slot: usize, keep: Keep) -> Result<(), CoreError>;

    /// Number of tokens currently held in `slot`'s state (feeds `vllm:kv_cache_usage_perc`).
    fn held(&self, slot: usize) -> u64;

    /// Whether this core retains prefix state across requests when ended with [`Keep::Prefix`].
    ///
    /// Defaults to `false`. `InklingCore` overrides this to `true` while its checkpoint policy
    /// keeps at least one checkpoint.
    fn keeps_prefix(&self) -> bool {
        false
    }

    /// Whether this core has a speculative drafter loaded.
    fn has_drafter(&self) -> bool {
        false
    }

    /// Configure whether the active request on `slot` allows drafting (`enable_drafter`).
    /// Called immediately after `begin` and before the first `prefill`.
    fn set_draft(&mut self, _slot: usize, _enable: bool) {}

    /// Optional per-request speculative decoding summary line (`hivengine: spec: ...`)
    /// logged when a request finishes.
    fn spec_summary(&self, _slot: usize) -> Option<String> {
        None
    }

    /// Pre-compile speculative tree verification and non-contiguous path-commit GPU pipelines
    /// during startup warm-up so live requests never incur Metal JIT stalls.
    fn warm_spec_pipelines(&mut self) -> Result<(), CoreError> {
        Ok(())
    }

    /// Pre-compile context-dependent attention GPU pipelines (e.g., adaptive long-context
    /// `CHUNK` tiers above `32K` and deep `NSG = 8` combine) during startup warm-up so live
    /// requests crossing tier boundaries never incur Metal JIT stalls, with or without a drafter.
    fn warm_attn_pipelines(&mut self) -> Result<(), CoreError> {
        Ok(())
    }

    /// Tiny idle keep-alive so an idle Metal queue keeps its residency sets wired
    /// across idle minutes without reading weights. Called only when all slots are free and no job waits.
    fn idle_touch(&mut self) {}

    /// Perform at most one unit of background idle work (e.g., staging one prefix cache file to the
    /// disk writer thread) while all slots are free and no request is waiting.
    fn idle_work(&mut self) -> IdleWork {
        IdleWork::Nothing
    }

    /// Pick which free slot in `free` (non-empty, sorted ascending) to grant to an incoming request
    /// (`prompt`, `items`). Defaults to `free[0]`; `InklingCore` picks the free slot with the
    /// longest reusable checkpointed prefix (ties broken by `free[0]`).
    fn choose_slot(&self, free: &[usize], _prompt: &[u32], _items: &[MediaItem]) -> usize {
        free[0]
    }

    /// True when [`Core::decode_walk_pair`] batches two active slots into one shared GPU pass
    /// (`InklingCore`). Defaults to `false` so `ScriptCore` and test wrappers preserve
    /// their exact single-slot call trace.
    fn supports_pair_walk(&self) -> bool {
        false
    }

    /// Batched 2-slot walked decode step (`slot_a != slot_b`). Returns independent per-slot results
    /// so a pre-encoding refusal on one slot never aborts the other.
    fn decode_walk_pair(
        &mut self,
        slot_a: usize,
        step_a: WalkStep<'_>,
        slot_b: usize,
        step_b: WalkStep<'_>,
    ) -> (
        Result<WalkOutcome, CoreError>,
        Result<WalkOutcome, CoreError>,
    ) {
        let ra = self.decode_walk(slot_a, step_a);
        let rb = self.decode_walk(slot_b, step_b);
        (ra, rb)
    }

    /// Batched N-slot walked decode step across `2..=16` active slots in one shared GPU pass.
    /// Defaults to `decode_walk_pair` for 2 slots when `supports_pair_walk()` is true, or
    /// sequential `decode_walk` per slot for cores without multi-slot GPU batching.
    fn decode_walk_batch(
        &mut self,
        slots: Vec<(usize, WalkStep<'_>)>,
    ) -> Vec<Result<WalkOutcome, CoreError>> {
        if slots.len() == 2 && self.supports_pair_walk() {
            let mut it = slots.into_iter();
            let (sa, step_a) = it.next().expect("len 2");
            let (sb, step_b) = it.next().expect("len 2");
            let (ra, rb) = self.decode_walk_pair(sa, step_a, sb, step_b);
            return vec![ra, rb];
        }
        slots
            .into_iter()
            .map(|(s, st)| self.decode_walk(s, st))
            .collect()
    }

    /// Walked free-token decode step.
    ///
    /// Calls `step.walk.decided_with_logprob(id, lp)` for every decided token, in order, before
    /// choosing the next token, stopping immediately when it returns [`WalkNext::Stop`]. The
    /// default wraps `step.chooser` to capture logprobs across [`Core::decode`] so cores without
    /// a drafter (`ScriptCore`, test mocks) remain byte-identical and still emit exact logprobs.
    fn decode_walk(&mut self, slot: usize, step: WalkStep<'_>) -> Result<WalkOutcome, CoreError> {
        struct CaptureChooser<'a> {
            inner: &'a dyn Chooser,
            captured: RefCell<Vec<(u32, Option<RawTokenLogprob>)>>,
        }
        impl Chooser for CaptureChooser<'_> {
            fn choose(&self, pos: u64, prior: &[u32], row: &dyn Row) -> Result<u32, CoreError> {
                let (tok, lp) = self.inner.choose_with_logprob(pos, prior, row)?;
                self.captured.borrow_mut().push((tok, lp));
                Ok(tok)
            }
            fn choose_with_logprob(
                &self,
                pos: u64,
                prior: &[u32],
                row: &dyn Row,
            ) -> Result<(u32, Option<RawTokenLogprob>), CoreError> {
                self.inner.choose_with_logprob(pos, prior, row)
            }
            fn logprob_for_token(
                &self,
                tok: u32,
                row: &dyn Row,
            ) -> Result<Option<RawTokenLogprob>, CoreError> {
                self.inner.logprob_for_token(tok, row)
            }
            fn wants_wire_logprobs(&self) -> bool {
                self.inner.wants_wire_logprobs()
            }
            fn wants_logprobs(&self) -> bool {
                self.inner.wants_logprobs()
            }
            fn draft_hint(&self) -> Option<&chat::sampler::Sampler> {
                self.inner.draft_hint()
            }
        }
        let capture = CaptureChooser {
            inner: step.chooser,
            captured: RefCell::new(Vec::new()),
        };
        let run = self.decode(
            slot,
            Step::Choose {
                chooser: &capture,
                prior: step.prior,
                pos: step.pos,
            },
        )?;
        let mut cap_iter = capture.captured.into_inner().into_iter();
        let mut delivered = Vec::with_capacity(run.len());
        for tok in run {
            let lp = cap_iter
                .next()
                .and_then(|(ctok, lp)| (ctok == tok).then_some(lp).flatten());
            delivered.push(tok);
            if step.walk.decided_with_logprob(tok, lp) == WalkNext::Stop {
                break;
            }
        }
        Ok(WalkOutcome {
            run: delivered,
            spec: SpecStep::default(),
        })
    }

    /// Hand `slot` the request's images, after `begin` and before the first `prefill`. A core with
    /// vision encodes each image once and places its rows at the image's placeholder positions.
    /// The default, for a core without vision (`ScriptCore`), accepts an empty list and refuses any image.
    fn media(&mut self, slot: usize, items: &[MediaItem]) -> Result<(), CoreError> {
        if items.is_empty() {
            Ok(())
        } else {
            Err(CoreError::MediaUnsupported {
                slot,
                count: items.len(),
            })
        }
    }

    /// Make `slot` ready for `prompt` and its decoded `items`.
    ///
    /// Returns how many leading prompt tokens `slot` already holds. A core with both prefix reuse
    /// and vision overrides this so `begin` sees each image's SHA-256 before choosing a checkpoint
    /// and encodes only the images whose rows will be prefilled. The default calls [`Core::begin`]
    /// then [`Core::media`], leaving cores without vision (`ScriptCore`) unchanged.
    fn begin_with_media(
        &mut self,
        slot: usize,
        prompt: &[u32],
        items: &[MediaItem],
    ) -> Result<usize, CoreError> {
        let reused = self.begin(slot, prompt)?;
        self.media(slot, items)?;
        Ok(reused)
    }
}

/// One decoded image of a request, as the prompt kit hands it to [`Core::media`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaItem {
    /// Prompt position of the image's first placeholder token.
    pub first_pos: u64,
    /// Height in pixels (1..=4096, EI-D13).
    pub rows: u32,
    /// Width in pixels (1..=4096, EI-D13).
    pub cols: u32,
    /// Decoded pixels, row-major: RGB8 (`rows × cols × 3`, alpha-composited as `vision::decode`
    /// returns) or RGBA8 (`rows × cols × 4`).
    pub pixels: Vec<u8>,
    /// SHA-256 of the decoded image (dimensions and pixels); the prefix ledger compares it for
    /// image spans (EI-D15).
    pub sha256: [u8; 32],
}
