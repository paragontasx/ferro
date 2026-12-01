#![cfg(feature = "script-engine")]
//! ScriptCore implementing [`Core`] behind `--features script-engine`.
//!
//! Compiled ONLY when the `script-engine` feature is enabled so the release
//! binary contains neither `ScriptCore` nor the `"hivengine_script"` marker.
//! Drives Level 2 tests over `fixtures/packs/script/` with no GPU.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::sched::SchedConfig;
use crate::seam::{Core, CoreError, CoreInfo, Keep, Row, Run, Step};
use crate::tokenizer::stop_ids_from_dir;

/// `config.json` `model_type` value selecting `ScriptCore`.
pub const SCRIPT_MODEL_TYPE: &str = "hivengine_script";

/// Default prefill chunk size advertised by `ScriptCore::info()`.
pub const SCRIPT_DEFAULT_CHUNK: u32 = 2048;

fn default_vocab() -> u32 {
    200_058
}

/// One prompt-matching rule inside `script.json` (§11.2).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ScriptRule {
    /// Substring matched against the decoded prompt (first matching rule wins).
    pub when: String,
    /// Scripted text tokenized with `add_special_tokens = false` (tags as tags).
    #[serde(default)]
    pub emit: Option<String>,
    /// Explicit per-step `(token_id, logit)` rows for sampler distribution tests.
    #[serde(default)]
    pub rows: Option<Vec<Vec<(u32, f32)>>>,
    /// Optional per-token delay in milliseconds (cancellation / drain / queue tests).
    #[serde(default)]
    pub ms_per_token: Option<u64>,
    /// Optional 0-based decode step index at which to return `CoreError::ScriptedFailure`.
    #[serde(default)]
    pub fail_at: Option<usize>,
    /// Optional 0-based decode step index at which the engine thread **panics** (panic-policy tests).
    #[serde(default)]
    pub panic_at: Option<usize>,
}

/// Top-level `script.json` specification (§11.2).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ScriptSpec {
    #[serde(default = "default_vocab")]
    pub vocab: u32,
    #[serde(default)]
    pub default: String,
    #[serde(default)]
    pub rules: Vec<ScriptRule>,
    #[serde(default)]
    pub prefill_ms_per_chunk: u64,
    #[serde(default)]
    pub planned_bytes: u64,
    #[serde(default)]
    pub queue_depth: Option<usize>,
    #[serde(default)]
    pub queue_wait_ms: Option<u64>,
    #[serde(default)]
    pub drain_ms: Option<u64>,
    /// Panic while the pack is read on the boot thread (panic-policy tests).
    #[serde(default)]
    pub panic_at_boot: bool,
    /// Off by default. When on, `begin` reports as reused the common prefix of the prompt with the
    /// prompt that slot last began with, as if that slot had kept its KV cache. Fake reuse for the
    /// `dashboard_preview` example only; nothing is really kept.
    #[serde(default)]
    pub fake_prefix_reuse: bool,
}

impl Default for ScriptSpec {
    fn default() -> Self {
        Self {
            vocab: default_vocab(),
            default: String::new(),
            rules: Vec::new(),
            prefill_ms_per_chunk: 0,
            planned_bytes: 0,
            queue_depth: None,
            queue_wait_ms: None,
            drain_ms: None,
            panic_at_boot: false,
            fake_prefix_reuse: false,
        }
    }
}

impl ScriptSpec {
    /// Build a [`SchedConfig`] applying any overrides present in `script.json`.
    pub fn sched_config(&self) -> SchedConfig {
        let mut cfg = SchedConfig::default();
        if let Some(depth) = self.queue_depth {
            cfg.queue_depth = depth;
        }
        if let Some(wait_ms) = self.queue_wait_ms {
            cfg.queue_wait = Duration::from_millis(wait_ms);
        }
        if let Some(drain_ms) = self.drain_ms {
            cfg.drain_timeout = Duration::from_millis(drain_ms);
        }
        cfg
    }
}

struct ScriptRow {
    logits: Vec<f32>,
}

impl ScriptRow {
    fn peaked(vocab: usize, target: u32) -> Self {
        let mut logits = vec![0.0_f32; vocab];
        if let Some(slot) = logits.get_mut(target as usize) {
            *slot = 50.0;
        }
        Self { logits }
    }

    fn from_sparse(vocab: usize, entries: &[(u32, f32)]) -> Self {
        let mut logits = vec![f32::NEG_INFINITY; vocab];
        for &(id, val) in entries {
            if let Some(slot) = logits.get_mut(id as usize) {
                *slot = val;
            }
        }
        Self { logits }
    }
}

impl Row for ScriptRow {
    fn argmax(&self) -> Result<u32, CoreError> {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in self.logits.iter().enumerate() {
            if v.is_nan() {
                continue;
            }
            if v > best_val {
                best_val = v;
                best_id = i as u32;
            }
        }
        Ok(best_id)
    }

    fn logits(&self) -> Result<&[f32], CoreError> {
        Ok(&self.logits)
    }
}

#[derive(Default)]
struct ScriptSlot {
    held: u64,
    step_idx: usize,
    prefill_done: bool,
    emit_ids: Vec<u32>,
    rows: Option<Vec<Vec<(u32, f32)>>>,
    ms_per_token: u64,
    fail_at: Option<usize>,
    panic_at: Option<usize>,
    /// The prompt this slot last began with (kept only under `fake_prefix_reuse`; never cleared).
    last_prompt: Vec<u32>,
}

impl ScriptSlot {
    fn clear_all(&mut self) {
        self.held = 0;
        self.step_idx = 0;
        self.prefill_done = false;
        self.emit_ids.clear();
        self.rows = None;
        self.ms_per_token = 0;
        self.fail_at = None;
        self.panic_at = None;
    }

    fn clear_turn_keep_held(&mut self) {
        self.step_idx = 0;
        self.prefill_done = false;
        self.emit_ids.clear();
        self.rows = None;
        self.ms_per_token = 0;
        self.fail_at = None;
        self.panic_at = None;
    }
}

/// GPU-free scripted [`Core`] for Level 2 integration and scheduler tests (§11.2).
pub struct ScriptCore {
    spec: ScriptSpec,
    tokenizer: Tokenizer,
    info: CoreInfo,
    slots: Vec<ScriptSlot>,
    decode_calls: Arc<AtomicU64>,
}

impl ScriptCore {
    /// Load a script pack directory containing `script.json`, `tokenizer.json`,
    /// and `generation_config.json` (e.g. `fixtures/packs/script`).
    pub fn from_pack_dir(dir: &Path, ctx_size: u64, slots: usize) -> Result<Self, CoreError> {
        let script_path = dir.join("script.json");
        let raw = std::fs::read_to_string(&script_path).map_err(|e| {
            CoreError::Backend(format!("cannot read {}: {e}", script_path.display()))
        })?;
        let spec: ScriptSpec = serde_json::from_str(&raw)
            .map_err(|e| CoreError::Backend(format!("invalid {}: {e}", script_path.display())))?;
        assert!(!spec.panic_at_boot, "scripted panic while reading the pack");

        let tok_path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| CoreError::Backend(format!("cannot load {}: {e}", tok_path.display())))?;

        let stop_ids = stop_ids_from_dir(dir)
            .map_err(|e| CoreError::Backend(format!("cannot read stop ids: {e}")))?;

        Ok(Self::from_spec(spec, tokenizer, stop_ids, ctx_size, slots))
    }

    /// Construct a `ScriptCore` in memory from a [`ScriptSpec`] and tokenizer.
    pub fn from_spec(
        spec: ScriptSpec,
        tokenizer: Tokenizer,
        stop_ids: Vec<u32>,
        ctx_size: u64,
        slots: usize,
    ) -> Self {
        let defined_vocab = (tokenizer.get_vocab_size(true) as u32).min(spec.vocab);
        let info = CoreInfo {
            vocab_rows: spec.vocab,
            defined_vocab,
            ctx_size,
            slots,
            chunk: SCRIPT_DEFAULT_CHUNK,
            stop_ids,
        };
        let slot_states = (0..slots).map(|_| ScriptSlot::default()).collect();
        Self {
            spec,
            tokenizer,
            info,
            slots: slot_states,
            decode_calls: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Override the prefill chunk size reported by `Core::info()`.
    pub fn with_chunk_size(mut self, chunk: u32) -> Self {
        self.info.chunk = chunk.max(1);
        self
    }

    /// Access the loaded `script.json` specification.
    pub fn spec(&self) -> &ScriptSpec {
        &self.spec
    }

    /// Scheduler config with any `script.json` overrides applied.
    pub fn sched_config(&self) -> SchedConfig {
        self.spec.sched_config()
    }

    /// Shared counter incremented on every `Core::decode` invocation.
    pub fn decode_call_count(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.decode_calls)
    }

    /// Current total number of `Core::decode` invocations.
    pub fn decode_calls(&self) -> u64 {
        self.decode_calls.load(Ordering::Relaxed)
    }

    /// Borrow the pack tokenizer (useful in tests building prompts).
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    fn encode_script(&self, text: &str) -> Result<Vec<u32>, CoreError> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| CoreError::Backend(format!("script encode failed: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }

    fn eos_id(&self) -> u32 {
        self.info.stop_ids.first().copied().unwrap_or(0)
    }
}

impl Core for ScriptCore {
    fn info(&self) -> CoreInfo {
        self.info.clone()
    }

    fn begin(&mut self, slot: usize, prompt: &[u32]) -> Result<usize, CoreError> {
        if slot >= self.slots.len() {
            return Err(CoreError::InvalidSlot(slot));
        }

        let decoded = self.tokenizer.decode(prompt, false).unwrap_or_default();
        let matched = self
            .spec
            .rules
            .iter()
            .find(|rule| decoded.contains(&rule.when))
            .cloned();

        let panic_at = matched.as_ref().and_then(|r| r.panic_at);
        let (emit_ids, rows, ms_per_token, fail_at) = match matched {
            Some(rule) => {
                let emit_ids = if let Some(ref emit) = rule.emit {
                    self.encode_script(emit)?
                } else if rule.rows.is_some() {
                    Vec::new()
                } else {
                    self.encode_script(&self.spec.default)?
                };
                (
                    emit_ids,
                    rule.rows,
                    rule.ms_per_token.unwrap_or(0),
                    rule.fail_at,
                )
            }
            None => (self.encode_script(&self.spec.default)?, None, 0, None),
        };

        let fake_reuse = self.spec.fake_prefix_reuse;
        let st = &mut self.slots[slot];
        let reused = if fake_reuse {
            let n = st
                .last_prompt
                .iter()
                .zip(prompt)
                .take_while(|(a, b)| a == b)
                .count();
            st.last_prompt.clear();
            st.last_prompt.extend_from_slice(prompt);
            n
        } else {
            0
        };
        st.held = reused as u64;
        st.step_idx = 0;
        st.prefill_done = prompt.is_empty() || reused >= prompt.len();
        st.emit_ids = emit_ids;
        st.rows = rows;
        st.ms_per_token = ms_per_token;
        st.fail_at = fail_at;
        st.panic_at = panic_at;

        Ok(reused)
    }

    fn prefill(&mut self, slot: usize, ids: &[u32], last: bool) -> Result<(), CoreError> {
        let Some(st) = self.slots.get_mut(slot) else {
            return Err(CoreError::InvalidSlot(slot));
        };

        let add = ids.len() as u64;
        if st.held.saturating_add(add) > self.info.ctx_size {
            return Err(CoreError::ContextExceeded {
                slot,
                have: st.held,
                add,
                ctx_size: self.info.ctx_size,
            });
        }

        if self.spec.prefill_ms_per_chunk > 0 {
            std::thread::sleep(Duration::from_millis(self.spec.prefill_ms_per_chunk));
        }

        st.held = st.held.saturating_add(add);
        if last {
            st.prefill_done = true;
        }
        Ok(())
    }

    fn decode(&mut self, slot: usize, step: Step<'_>) -> Result<Run, CoreError> {
        if slot >= self.slots.len() {
            return Err(CoreError::InvalidSlot(slot));
        }

        let eos = self.eos_id();
        let vocab = self.info.vocab_rows as usize;
        let ctx_size = self.info.ctx_size;

        let st = &mut self.slots[slot];
        if !st.prefill_done {
            return Err(CoreError::NoLogits(slot));
        }

        self.decode_calls.fetch_add(1, Ordering::Relaxed);

        if st.ms_per_token > 0 {
            std::thread::sleep(Duration::from_millis(st.ms_per_token));
        }

        if st.panic_at == Some(st.step_idx) {
            panic!(
                "scripted panic at decode step {} on slot {slot}",
                st.step_idx
            );
        }

        if st.fail_at == Some(st.step_idx) {
            return Err(CoreError::ScriptedFailure(format!(
                "scripted failure at step {} on slot {slot}",
                st.step_idx
            )));
        }

        match step {
            Step::Force(ids) => {
                let add = ids.len() as u64;
                if st.held.saturating_add(add) > ctx_size {
                    return Err(CoreError::ContextExceeded {
                        slot,
                        have: st.held,
                        add,
                        ctx_size,
                    });
                }
                for &fid in ids {
                    if st.emit_ids.get(st.step_idx) == Some(&fid) {
                        st.step_idx += 1;
                    }
                    st.held = st.held.saturating_add(1);
                }
                Ok(ids.to_vec())
            }
            Step::Choose {
                chooser,
                prior,
                pos,
            } => {
                if st.held.saturating_add(1) > ctx_size {
                    return Err(CoreError::ContextExceeded {
                        slot,
                        have: st.held,
                        add: 1,
                        ctx_size,
                    });
                }

                let row = if let Some(ref rows) = st.rows {
                    if let Some(entries) = rows.get(st.step_idx) {
                        ScriptRow::from_sparse(vocab, entries)
                    } else if let Some(&tok) = st.emit_ids.get(st.step_idx) {
                        ScriptRow::peaked(vocab, tok)
                    } else {
                        ScriptRow::peaked(vocab, eos)
                    }
                } else if let Some(&tok) = st.emit_ids.get(st.step_idx) {
                    ScriptRow::peaked(vocab, tok)
                } else if st.fail_at.is_some_and(|f| st.step_idx < f) {
                    let filler = if (b'x' as usize) < vocab {
                        u32::from(b'x')
                    } else {
                        0
                    };
                    ScriptRow::peaked(vocab, filler)
                } else {
                    ScriptRow::peaked(vocab, eos)
                };

                let chosen = chooser.choose(pos, prior, &row)?;
                st.held = st.held.saturating_add(1);
                st.step_idx += 1;
                Ok(vec![chosen])
            }
        }
    }

    fn end(&mut self, slot: usize, keep: Keep) -> Result<(), CoreError> {
        let Some(st) = self.slots.get_mut(slot) else {
            return Err(CoreError::InvalidSlot(slot));
        };
        match keep {
            Keep::Nothing => st.clear_all(),
            Keep::Prefix => st.clear_turn_keep_held(),
        }
        Ok(())
    }

    fn held(&self, slot: usize) -> u64 {
        self.slots.get(slot).map_or(0, |s| s.held)
    }
}
