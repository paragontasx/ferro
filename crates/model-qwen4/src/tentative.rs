//! Multi-token speculative chain verification (`verify_chain` / `verify_chain_into`),
//! exact recurrent-state rollback (`commit_accepted`), and tap-capturing prefill/decode helpers
//! for DFlash2 speculative decoding on Qwen4 (`Qwen4-35B-A3B`).
//!
//! Because Qwen4 combines `30` Gated DeltaNet recurrent layers, `1` PLE dilated conv/hash layer,
//! and `10` QSA layers with a compressed MQA indexer (`compress_ratio = 4`), speculative
//! verification takes a `~63.11 MiB` recurrent snapshot before forwarding `[root, d_1..=d_m]`:
//! - **Full accept (`accepted == tokens.len()`):** zero rollback work needed!
//! - **Partial accept (`k < tokens.len()`):** restores the snapshot + `kv_pos_before` and
//!   replays only the `k` accepted tokens so every DeltaNet `S` matrix, conv state, PLE hash/conv,
//!   and QSA indexer tail is **bitwise identical** to having never seen the rejected draft tokens.

use dflash::{GpuDrafter, GpuRing};
use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem, View};

use crate::error::{Qwen4Error, Result};
use crate::layer::AttnGpuLayer;
use crate::model::{BatchRunSlot, LogitsMode, Qwen4Model};
use crate::ple::update_conv_state;
use crate::state::{Qwen4ReadoutMode, Qwen4RecurrentSnapshot, Qwen4State, Qwen4VocabTailStats};
use crate::taps::{Qwen4TapBufs, TapCapture};

/// Maximum rows verified in one DFlash2 chain step (`1` root + up to `7` drafts = `8` rows).
pub const MAX_VERIFY_CHAIN_ROWS: usize = 8;

/// Maximum rows verified in one DFlash2 multi-branch tree step (`1` root + up to `15` tree nodes).
pub const MAX_VERIFY_TREE_ROWS: usize = 16;

/// Validated speculative verification tree topology (`1..=MAX_VERIFY_TREE_ROWS` nodes in
/// topological order with `parents[0] == u32::MAX` and `parents[t] < t`).
#[derive(Clone, Debug)]
pub struct Qwen4TreeSpec {
    pub parents: Vec<u32>,
    pub depths: [u32; MAX_VERIFY_TREE_ROWS],
    pub anc: [u32; MAX_VERIFY_TREE_ROWS * MAX_VERIFY_TREE_ROWS],
    pub fork_slot: [u32; MAX_VERIFY_TREE_ROWS],
    pub num_forks: u32,
    pub max_depth: u32,
    pub is_chain: bool,
}

impl Qwen4TreeSpec {
    /// Builds and validates a [`Qwen4TreeSpec`] from topological `parents` (`parents[0] == u32::MAX`).
    pub fn from_parents(parents: &[u32]) -> Result<Self> {
        let n = parents.len();
        if n == 0 || n > MAX_VERIFY_TREE_ROWS {
            return Err(Qwen4Error::InvalidInput(format!(
                "Qwen4TreeSpec requires 1..={MAX_VERIFY_TREE_ROWS} nodes, got {n}"
            )));
        }
        if parents[0] != u32::MAX {
            return Err(Qwen4Error::InvalidInput(format!(
                "Qwen4TreeSpec root parents[0] must be u32::MAX, got {}",
                parents[0]
            )));
        }

        let mut depths = [0u32; MAX_VERIFY_TREE_ROWS];
        let mut anc = [0u32; MAX_VERIFY_TREE_ROWS * MAX_VERIFY_TREE_ROWS];
        let mut max_depth = 0u32;
        let mut last_noncontig_child = [None::<usize>; MAX_VERIFY_TREE_ROWS];
        let mut is_chain = true;

        for t in 1..n {
            let p = parents[t] as usize;
            if p >= t {
                return Err(Qwen4Error::InvalidInput(format!(
                    "Qwen4TreeSpec parents[{t}] = {p} must be < {t}"
                )));
            }
            let d = depths[p] + 1;
            if d as usize >= MAX_VERIFY_TREE_ROWS {
                return Err(Qwen4Error::InvalidInput(format!(
                    "Qwen4TreeSpec depth {d} >= {MAX_VERIFY_TREE_ROWS}"
                )));
            }
            depths[t] = d;
            max_depth = max_depth.max(d);
            let p_base = p * MAX_VERIFY_TREE_ROWS;
            let t_base = t * MAX_VERIFY_TREE_ROWS;
            for k in 0..d as usize {
                anc[t_base + k] = anc[p_base + k];
            }
            anc[t_base + d as usize] = t as u32;
            if p != t - 1 {
                is_chain = false;
                last_noncontig_child[p] = Some(t);
            }
        }

        let mut fork_slot = [u32::MAX; MAX_VERIFY_TREE_ROWS];
        let mut active_slots: Vec<Option<usize>> = Vec::new();
        for t in 0..n {
            for slot in &mut active_slots {
                if let Some(last_u) = *slot
                    && last_u < t
                {
                    *slot = None;
                }
            }
            if let Some(last_u) = last_noncontig_child[t] {
                let s = if let Some(free) = active_slots.iter().position(|x| x.is_none()) {
                    active_slots[free] = Some(last_u);
                    free
                } else {
                    active_slots.push(Some(last_u));
                    active_slots.len() - 1
                };
                fork_slot[t] = s as u32;
            }
        }

        Ok(Self {
            parents: parents.to_vec(),
            depths,
            anc,
            fork_slot,
            num_forks: active_slots.len() as u32,
            max_depth,
            is_chain,
        })
    }
}

/// GPU-side tree topology views passed into layer kernels during read-only tree verification.
pub(crate) struct GpuTreeCtx<'a, B: Backend> {
    pub parents_host: &'a [u32],
    pub num_forks: u32,
    pub max_depth: u32,
    pub parents: View<B>,
    pub depths: View<B>,
    pub anc: View<B>,
    pub fork_slot: View<B>,
    pub tree_lens: View<B>,
}

/// Per-slot input for [`Qwen4Model::verify_chains_batch_into`].
pub struct Qwen4BatchVerifyIn<'a, B: Backend> {
    pub state: &'a mut Qwen4State<B>,
    pub snap: &'a mut Qwen4RecurrentSnapshot<B>,
    pub tokens: &'a [u32],
    pub taps: Option<&'a mut Qwen4TapBufs<B>>,
}

/// Per-slot input for [`Qwen4Model::decode_steps_batch`] (1 token per slot, plain decode).
pub struct Qwen4BatchDecodeIn<'a, B: Backend> {
    pub state: &'a mut Qwen4State<B>,
    pub token: u32,
    pub taps: Option<&'a mut Qwen4TapBufs<B>>,
}

/// Per-slot input for [`Qwen4Model::commit_accepted_batch_async`].
pub struct Qwen4BatchCommitIn<'a, B: Backend> {
    pub state: &'a mut Qwen4State<B>,
    pub snap: &'a Qwen4RecurrentSnapshot<B>,
    pub kv_pos_before: u32,
    pub accepted_tokens: &'a [u32],
    pub ring: Option<(&'a GpuDrafter<B>, &'a mut GpuRing<B>, &'a Qwen4TapBufs<B>)>,
}

/// GPU logits, precomputed argmax, and optional GPU top-K + tail stats produced by
/// [`Qwen4Model::verify_chain_into`] / [`Qwen4Model::verify_chain_into_with_readout`] using a
/// caller-owned reusable [`Qwen4RecurrentSnapshot`].
pub struct Qwen4VerifyStep<B: Backend> {
    logits: View<B>,
    argmax: Vec<u32>,
    topk: Vec<(u32, f32)>,
    topk_k: u32,
    topk_stats: Vec<Qwen4VocabTailStats>,
    rows: u32,
    vocab: u32,
    kv_pos_before: u32,
}

impl<B: Backend> Qwen4VerifyStep<B> {
    pub fn rows(&self) -> u32 {
        self.rows
    }

    pub fn vocab(&self) -> u32 {
        self.vocab
    }

    pub fn kv_pos_before(&self) -> u32 {
        self.kv_pos_before
    }

    /// Precomputed GPU greedy argmax for row `idx` (`0..rows`).
    pub fn argmax(&self, idx: u32) -> Option<u32> {
        self.argmax.get(idx as usize).copied()
    }

    /// Precomputed GPU top-K `(token_id, logit)` pairs for row `idx` (`0..rows`), ordered
    /// descending by logit (`None` when verified in [`Qwen4ReadoutMode::Argmax`] mode).
    pub fn topk(&self, idx: u32) -> Option<&[(u32, f32)]> {
        let k = self.topk_k as usize;
        if k == 0 || idx >= self.rows {
            return None;
        }
        let start = (idx as usize) * k;
        self.topk.get(start..start + k)
    }

    /// Precomputed GPU full-vocab tail stats for row `idx` (`0..rows`), paired with [`Self::topk`]
    /// (`None` when verified in [`Qwen4ReadoutMode::Argmax`] mode).
    pub fn topk_stats(&self, idx: u32) -> Option<Qwen4VocabTailStats> {
        self.topk_stats.get(idx as usize).copied()
    }

    /// Full F32 logits view `[rows, vocab]`.
    pub fn logits_view(&self) -> &View<B> {
        &self.logits
    }

    /// F32 logits slice `[vocab]` for row `idx` (`0..rows`).
    pub fn row_view(&self, idx: u32) -> View<B> {
        assert!(idx < self.rows, "verify row {idx} >= {}", self.rows);
        self.logits.slice(
            u64::from(idx) * u64::from(self.vocab),
            u64::from(self.vocab),
        )
    }

    /// Reads row `idx`'s FP32 logits `[vocab]` directly into `out`, reusing its allocation.
    pub fn read_logits_row_f32(&self, backend: &B, idx: u32, out: &mut Vec<f32>) -> Result<()> {
        if idx >= self.rows {
            return Err(Qwen4Error::InvalidInput(format!(
                "verify row {idx} >= {}",
                self.rows
            )));
        }
        let view = self.row_view(idx);
        out.resize(self.vocab as usize, 0.0);
        backend.read_f32(&view.buf, view.offset, out)?;
        Ok(())
    }

    /// Reads row `idx`'s FP32 logits `[vocab]` back to the host.
    pub fn logits_row_f32(&self, backend: &B, idx: u32) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.read_logits_row_f32(backend, idx, &mut out)?;
        Ok(out)
    }
}

/// Output of [`Qwen4Model::verify_chain`], bundling the per-row GPU logits + precomputed argmax
/// with the pre-verify recurrent snapshot and `kv_pos_before` for [`Qwen4Model::commit_accepted`].
pub struct Qwen4VerifyOut<B: Backend> {
    pub snap: Qwen4RecurrentSnapshot<B>,
    pub kv_pos_before: u32,
    step: Qwen4VerifyStep<B>,
}

impl<B: Backend> Qwen4VerifyOut<B> {
    pub fn rows(&self) -> u32 {
        self.step.rows()
    }

    pub fn vocab(&self) -> u32 {
        self.step.vocab()
    }

    pub fn kv_pos_before(&self) -> u32 {
        self.kv_pos_before
    }

    pub fn snap(&self) -> &Qwen4RecurrentSnapshot<B> {
        &self.snap
    }

    /// Precomputed GPU greedy argmax for row `idx` (`0..rows`).
    pub fn argmax(&self, idx: u32) -> Option<u32> {
        self.step.argmax(idx)
    }

    /// Precomputed GPU top-K `(token_id, logit)` pairs for row `idx` (`0..rows`).
    pub fn topk(&self, idx: u32) -> Option<&[(u32, f32)]> {
        self.step.topk(idx)
    }

    /// Precomputed GPU full-vocab tail stats for row `idx` (`0..rows`).
    pub fn topk_stats(&self, idx: u32) -> Option<Qwen4VocabTailStats> {
        self.step.topk_stats(idx)
    }

    /// Full F32 logits view `[rows, vocab]`.
    pub fn logits_view(&self) -> &View<B> {
        self.step.logits_view()
    }

    /// F32 logits slice `[vocab]` for row `idx` (`0..rows`).
    pub fn row_view(&self, idx: u32) -> View<B> {
        self.step.row_view(idx)
    }

    /// Reads row `idx`'s FP32 logits `[vocab]` back to the host.
    pub fn logits_row_f32(&self, backend: &B, idx: u32) -> Result<Vec<f32>> {
        self.step.logits_row_f32(backend, idx)
    }

    /// Commits `accepted_tokens` (exact rollback + replay when `accepted_tokens.len() < rows()`,
    /// zero-work fast path when all rows are accepted).
    pub fn commit_accepted(
        &self,
        model: &Qwen4Model<B>,
        state: &mut Qwen4State<B>,
        accepted_tokens: &[u32],
    ) -> Result<()> {
        model.commit_accepted(state, &self.snap, self.kv_pos_before, accepted_tokens)
    }

    /// Commits `accepted_tokens` and appends their captured BF16 taps (`0..accepted_tokens.len()`)
    /// from `tap_bufs` into `ring` at `kv_pos_before` in a single fused Metal command buffer.
    pub fn commit_with_ring(
        &self,
        model: &Qwen4Model<B>,
        state: &mut Qwen4State<B>,
        accepted_tokens: &[u32],
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &Qwen4TapBufs<B>,
    ) -> Result<()> {
        model.commit_accepted_with_ring(
            state,
            &self.snap,
            self.kv_pos_before,
            accepted_tokens,
            drafter,
            ring,
            tap_bufs,
        )
    }
}

impl<B: Backend> Qwen4Model<B> {
    fn validate_tokens(&self, state: &Qwen4State<B>, tokens: &[u32]) -> Result<()> {
        let vocab = self.config().text_config.vocab_size;
        for &tok in tokens {
            if tok >= vocab {
                return Err(Qwen4Error::InvalidInput(format!(
                    "token_id {tok} >= vocab_size {vocab}"
                )));
            }
        }
        let add = u32::try_from(tokens.len())
            .map_err(|_| Qwen4Error::InvalidInput("token slice length overflow".into()))?;
        if state.seq_len().saturating_add(add) > state.max_ctx() {
            return Err(Qwen4Error::InvalidInput(format!(
                "context exceeded: seq_len {} + {} > max_ctx {}",
                state.seq_len(),
                add,
                state.max_ctx()
            )));
        }
        Ok(())
    }

    /// Prefills `token_ids` while capturing all `token_ids.len()` rows' BF16 taps into `taps`
    /// (`token_ids.len() <= taps.max_rows()`). Leaves the final token's FP32 logits in `state`.
    pub fn prefill_with_taps(
        &self,
        state: &mut Qwen4State<B>,
        token_ids: &[u32],
        taps: &mut Qwen4TapBufs<B>,
    ) -> Result<()> {
        if token_ids.is_empty() {
            return Ok(());
        }
        self.validate_tokens(state, token_ids)?;
        if token_ids.len() > taps.max_rows() as usize {
            return Err(Qwen4Error::InvalidInput(format!(
                "prefill_with_taps: {} tokens > tap buffer capacity {}",
                token_ids.len(),
                taps.max_rows()
            )));
        }
        let dst = taps.view_for(token_ids.len() as u32)?;
        let chunk_cap = self.opts().max_chunk.max(1) as usize;
        let total_chunks = token_ids.len().div_ceil(chunk_cap);
        let mut row_off = 0u32;
        for (idx, chunk) in token_ids.chunks(chunk_cap).enumerate() {
            let mode = if idx + 1 == total_chunks {
                LogitsMode::Last
            } else {
                LogitsMode::None
            };
            let cap = TapCapture {
                tap_ids: taps.tap_ids(),
                mode: taps.mode(),
                dst: &dst,
                dst_row_offset: row_off,
                chunk_row_start: 0,
            };
            let _ = self.run_chunk_with_mode(state, chunk, mode, Some(&cap))?;
            row_off += chunk.len() as u32;
        }
        Ok(())
    }

    /// Prefills `token_ids` (chunked by `min(opts.max_chunk, tap_bufs.max_rows())`), capturing
    /// taps for only the tail `min(token_ids.len(), ring.cap())` tokens and appending them directly
    /// to `ring` on the GPU with zero host readback.
    pub fn prefill_with_ring(
        &self,
        state: &mut Qwen4State<B>,
        token_ids: &[u32],
        compute_logits: bool,
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &mut Qwen4TapBufs<B>,
    ) -> Result<()> {
        if token_ids.is_empty() {
            return Ok(());
        }
        self.validate_tokens(state, token_ids)?;

        let total = token_ids.len();
        let keep_total = total.min(ring.cap());
        let keep_from = total - keep_total;
        let chunk_cap = self.opts().max_chunk.max(1).min(tap_bufs.max_rows().max(1)) as usize;
        let total_chunks = total.div_ceil(chunk_cap);

        let mut offset = 0usize;
        for (idx, chunk) in token_ids.chunks(chunk_cap).enumerate() {
            let chunk_end = offset + chunk.len();
            let pos0 = state.seq_len();
            let mode = if compute_logits && idx + 1 == total_chunks {
                LogitsMode::Last
            } else {
                LogitsMode::None
            };

            if chunk_end <= keep_from {
                let _ = self.run_chunk_with_mode(state, chunk, mode, None)?;
            } else {
                let chunk_row_start = keep_from.saturating_sub(offset) as u32;
                let cap_rows = (chunk.len() as u32) - chunk_row_start;
                let dst = tap_bufs.view_for(cap_rows)?;
                let cap = TapCapture {
                    tap_ids: tap_bufs.tap_ids(),
                    mode: tap_bufs.mode(),
                    dst: &dst,
                    dst_row_offset: 0,
                    chunk_row_start,
                };
                let _ = self.run_chunk_with_mode(state, chunk, mode, Some(&cap))?;
                self.append_taps_to_ring(
                    drafter,
                    ring,
                    tap_bufs,
                    cap_rows,
                    u64::from(pos0 + chunk_row_start),
                )?;
            }
            offset = chunk_end;
        }
        Ok(())
    }

    /// Advances by one plain decode token while capturing its taps and appending to `ring`
    /// using the lightweight [`Qwen4ReadoutMode::Argmax`] readout.
    pub fn decode_step_with_ring(
        &self,
        state: &mut Qwen4State<B>,
        token_id: u32,
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &mut Qwen4TapBufs<B>,
    ) -> Result<()> {
        self.decode_step_with_ring_readout(
            state,
            token_id,
            drafter,
            ring,
            tap_bufs,
            Qwen4ReadoutMode::Argmax,
        )
    }

    /// Like [`Self::decode_step_with_ring`] with explicit [`Qwen4ReadoutMode`].
    #[allow(clippy::too_many_arguments)]
    pub fn decode_step_with_ring_readout(
        &self,
        state: &mut Qwen4State<B>,
        token_id: u32,
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &mut Qwen4TapBufs<B>,
        readout: Qwen4ReadoutMode,
    ) -> Result<()> {
        self.validate_tokens(state, &[token_id])?;
        let pos0 = state.seq_len();
        let dst = tap_bufs.view_for(1)?;
        let cap = TapCapture {
            tap_ids: tap_bufs.tap_ids(),
            mode: tap_bufs.mode(),
            dst: &dst,
            dst_row_offset: 0,
            chunk_row_start: 0,
        };
        let _ = self.run_chunk_inner(
            state,
            &[token_id],
            LogitsMode::Last,
            Some(&cap),
            None,
            None,
            readout,
            None,
        )?;
        self.append_taps_to_ring(drafter, ring, tap_bufs, 1, u64::from(pos0))
    }

    /// Appends the first `keep` rows of `tap_bufs` (`0..keep`) to `ring` starting at `pos0` in
    /// one Metal command buffer.
    pub fn append_taps_to_ring(
        &self,
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &Qwen4TapBufs<B>,
        keep: u32,
        pos0: u64,
    ) -> Result<()> {
        if let Some(ticket) = self.append_taps_to_ring_async(drafter, ring, tap_bufs, keep, pos0)? {
            self.kit().backend().wait(ticket)?;
        }
        Ok(())
    }

    /// Non-blocking variant of [`Self::append_taps_to_ring`]: commits the ring-append command
    /// buffer and returns its ticket so the next round's `draft_chain_into_after` can queue
    /// immediately behind it with zero CPU-GPU bubble.
    pub fn append_taps_to_ring_async(
        &self,
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &Qwen4TapBufs<B>,
        keep: u32,
        pos0: u64,
    ) -> Result<Option<B::Ticket>> {
        if keep == 0 {
            return Ok(None);
        }
        let packed = tap_bufs.prefix(keep)?;
        let mut batch = self.kit().backend().begin();
        drafter.append(&mut batch, ring, &packed, keep as usize, pos0)?;
        let ticket = self.kit().backend().commit(batch);
        Ok(Some(ticket))
    }

    /// Runs tentative multi-token chain verification on `tokens` (`1..=8` rows: `[root, d_1..=d_m]`),
    /// copying the pre-verify recurrent state into a fresh [`Qwen4RecurrentSnapshot`] returned
    /// inside [`Qwen4VerifyOut`].
    ///
    /// Computes all `tokens.len()` FP32 logit rows + GPU argmax and optionally captures all
    /// `tokens.len()` BF16 tap rows into `taps`. Follow with [`Self::commit_accepted`].
    pub fn verify_chain(
        &self,
        state: &mut Qwen4State<B>,
        tokens: &[u32],
        taps: Option<&mut Qwen4TapBufs<B>>,
    ) -> Result<Qwen4VerifyOut<B>> {
        let mut snap = self.alloc_recurrent_snapshot(state)?;
        let step = self.verify_chain_into(state, &mut snap, tokens, taps)?;
        Ok(Qwen4VerifyOut {
            snap,
            kv_pos_before: step.kv_pos_before,
            step,
        })
    }

    /// Zero-allocation variant of [`Self::verify_chain`] that fuses the pre-verify recurrent
    /// snapshot + 40-layer verify forward + reusable replay capture + logits/argmax into ONE
    /// Metal command buffer using caller-owned `snap`.
    pub fn verify_chain_into(
        &self,
        state: &mut Qwen4State<B>,
        snap: &mut Qwen4RecurrentSnapshot<B>,
        tokens: &[u32],
        taps: Option<&mut Qwen4TapBufs<B>>,
    ) -> Result<Qwen4VerifyStep<B>> {
        self.verify_chain_into_with_readout(state, snap, tokens, taps, Qwen4ReadoutMode::Argmax)
    }

    /// Like [`Self::verify_chain_into`] with explicit [`Qwen4ReadoutMode`] (`Argmax` on pure
    /// greedy, `TopkStats` when sampling / logprobs / confidence is active).
    pub fn verify_chain_into_with_readout(
        &self,
        state: &mut Qwen4State<B>,
        snap: &mut Qwen4RecurrentSnapshot<B>,
        tokens: &[u32],
        taps: Option<&mut Qwen4TapBufs<B>>,
        readout: Qwen4ReadoutMode,
    ) -> Result<Qwen4VerifyStep<B>> {
        if tokens.is_empty() || tokens.len() > MAX_VERIFY_CHAIN_ROWS {
            return Err(Qwen4Error::InvalidInput(format!(
                "verify_chain requires 1..={MAX_VERIFY_CHAIN_ROWS} tokens, got {}",
                tokens.len()
            )));
        }
        self.validate_tokens(state, tokens)?;
        let rows = tokens.len() as u32;
        let kv_pos_before = state.pos();

        // Single fused Metal command buffer: pre-verify recurrent snapshot + full verify forward +
        // replay buffer capture + all-row logits/(argmax or topk_stats) + optional BF16 taps.
        let out = match taps {
            Some(bufs) => {
                let dst = bufs.view_for(rows)?;
                let cap = TapCapture {
                    tap_ids: bufs.tap_ids(),
                    mode: bufs.mode(),
                    dst: &dst,
                    dst_row_offset: 0,
                    chunk_row_start: 0,
                };
                self.run_chunk_inner(
                    state,
                    tokens,
                    LogitsMode::All,
                    Some(&cap),
                    None,
                    Some(snap),
                    readout,
                    None,
                )?
                .expect("LogitsMode::All always returns logits")
            }
            None => self
                .run_chunk_inner(
                    state,
                    tokens,
                    LogitsMode::All,
                    None,
                    None,
                    Some(snap),
                    readout,
                    None,
                )?
                .expect("LogitsMode::All always returns logits"),
        };

        Ok(Qwen4VerifyStep {
            logits: out.logits,
            argmax: out.argmax,
            topk: out.topk,
            topk_k: out.topk_k,
            topk_stats: out.topk_stats,
            rows,
            vocab: self.config().text_config.vocab_size,
            kv_pos_before,
        })
    }

    /// Read-only multi-branch tree verification (`1..=16` nodes): leaves `state` recurrent state,
    /// `seq_len`, and `rope_pos` untouched at `kv_pos_before`, writes tree KV slots at
    /// `kv_pos_before + t`, records replay buffers in `snap`, and returns all `rows` logits.
    pub fn verify_tree(
        &self,
        state: &mut Qwen4State<B>,
        tokens: &[u32],
        tree: &Qwen4TreeSpec,
        taps: Option<&mut Qwen4TapBufs<B>>,
    ) -> Result<Qwen4VerifyOut<B>> {
        let mut snap = self.alloc_recurrent_snapshot(state)?;
        let step = self.verify_tree_into(state, &mut snap, tokens, tree, taps)?;
        Ok(Qwen4VerifyOut {
            snap,
            kv_pos_before: step.kv_pos_before,
            step,
        })
    }

    /// Reusable-snapshot variant of [`Self::verify_tree`].
    pub fn verify_tree_into(
        &self,
        state: &mut Qwen4State<B>,
        snap: &mut Qwen4RecurrentSnapshot<B>,
        tokens: &[u32],
        tree: &Qwen4TreeSpec,
        taps: Option<&mut Qwen4TapBufs<B>>,
    ) -> Result<Qwen4VerifyStep<B>> {
        self.verify_tree_into_with_readout(
            state,
            snap,
            tokens,
            tree,
            taps,
            Qwen4ReadoutMode::Argmax,
        )
    }

    /// Like [`Self::verify_tree_into`] with explicit [`Qwen4ReadoutMode`].
    pub fn verify_tree_into_with_readout(
        &self,
        state: &mut Qwen4State<B>,
        snap: &mut Qwen4RecurrentSnapshot<B>,
        tokens: &[u32],
        tree: &Qwen4TreeSpec,
        taps: Option<&mut Qwen4TapBufs<B>>,
        readout: Qwen4ReadoutMode,
    ) -> Result<Qwen4VerifyStep<B>> {
        if tokens.is_empty() || tokens.len() > MAX_VERIFY_TREE_ROWS {
            return Err(Qwen4Error::InvalidInput(format!(
                "verify_tree requires 1..={MAX_VERIFY_TREE_ROWS} tokens, got {}",
                tokens.len()
            )));
        }
        if tree.parents.len() != tokens.len() {
            return Err(Qwen4Error::InvalidInput(format!(
                "verify_tree: tree.parents len {} != tokens len {}",
                tree.parents.len(),
                tokens.len()
            )));
        }
        if state.has_3d_indexer_tail() {
            return Err(Qwen4Error::InvalidInput(
                "verify_tree does not support an active 3D mRoPE indexer tail".into(),
            ));
        }
        self.validate_tokens(state, tokens)?;
        let rows = tokens.len() as u32;
        let kv_pos_before = state.pos();
        if kv_pos_before.saturating_add(tree.max_depth + 1) > state.max_ctx() {
            return Err(Qwen4Error::InvalidInput(format!(
                "verify_tree: max_depth {} at pos {} exceeds max_ctx {}",
                tree.max_depth,
                kv_pos_before,
                state.max_ctx()
            )));
        }

        let out = match taps {
            Some(bufs) => {
                let dst = bufs.view_for(rows)?;
                let cap = TapCapture {
                    tap_ids: bufs.tap_ids(),
                    mode: bufs.mode(),
                    dst: &dst,
                    dst_row_offset: 0,
                    chunk_row_start: 0,
                };
                self.run_chunk_inner(
                    state,
                    tokens,
                    LogitsMode::All,
                    Some(&cap),
                    None,
                    Some(snap),
                    readout,
                    Some(tree),
                )?
                .expect("LogitsMode::All always returns logits")
            }
            None => self
                .run_chunk_inner(
                    state,
                    tokens,
                    LogitsMode::All,
                    None,
                    None,
                    Some(snap),
                    readout,
                    Some(tree),
                )?
                .expect("LogitsMode::All always returns logits"),
        };

        Ok(Qwen4VerifyStep {
            logits: out.logits,
            argmax: out.argmax,
            topk: out.topk,
            topk_k: out.topk_k,
            topk_stats: out.topk_stats,
            rows,
            vocab: self.config().text_config.vocab_size,
            kv_pos_before,
        })
    }

    /// Commits `accepted_path` (`0..verified_len`, strictly increasing starting at `0`) after a
    /// [`Self::verify_tree`] / [`Self::verify_tree_into`] call, compacting QSA KV when non-contiguous
    /// and replaying lightweight recurrent updates directly onto the untouched `state`.
    pub fn commit_accepted_path(
        &self,
        state: &mut Qwen4State<B>,
        snap: &Qwen4RecurrentSnapshot<B>,
        kv_pos_before: u32,
        accepted_path: &[u32],
        accepted_tokens: &[u32],
    ) -> Result<()> {
        let _ = self.commit_accepted_path_inner(
            state,
            snap,
            kv_pos_before,
            accepted_path,
            accepted_tokens,
            None,
            true,
        )?;
        Ok(())
    }

    /// Like [`Self::commit_accepted_path`] and appends gathered taps to `ring` in the same batch.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_accepted_path_with_ring(
        &self,
        state: &mut Qwen4State<B>,
        snap: &Qwen4RecurrentSnapshot<B>,
        kv_pos_before: u32,
        accepted_path: &[u32],
        accepted_tokens: &[u32],
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &Qwen4TapBufs<B>,
    ) -> Result<()> {
        let _ = self.commit_accepted_path_inner(
            state,
            snap,
            kv_pos_before,
            accepted_path,
            accepted_tokens,
            Some((drafter, ring, tap_bufs)),
            true,
        )?;
        Ok(())
    }

    /// Non-blocking variant of [`Self::commit_accepted_path_with_ring`].
    #[allow(clippy::too_many_arguments)]
    pub fn commit_accepted_path_with_ring_async(
        &self,
        state: &mut Qwen4State<B>,
        snap: &Qwen4RecurrentSnapshot<B>,
        kv_pos_before: u32,
        accepted_path: &[u32],
        accepted_tokens: &[u32],
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &Qwen4TapBufs<B>,
    ) -> Result<Option<B::Ticket>> {
        self.commit_accepted_path_inner(
            state,
            snap,
            kv_pos_before,
            accepted_path,
            accepted_tokens,
            Some((drafter, ring, tap_bufs)),
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_accepted_path_inner(
        &self,
        state: &mut Qwen4State<B>,
        snap: &Qwen4RecurrentSnapshot<B>,
        kv_pos_before: u32,
        accepted_path: &[u32],
        accepted_tokens: &[u32],
        ring_append: Option<(&GpuDrafter<B>, &mut GpuRing<B>, &Qwen4TapBufs<B>)>,
        wait: bool,
    ) -> Result<Option<B::Ticket>> {
        if !snap.replay_valid
            || !snap.verified_tree
            || snap.verified_kv_pos_before != kv_pos_before
            || state.pos() != kv_pos_before
        {
            return Err(Qwen4Error::InvalidInput(format!(
                "commit_accepted_path: invalid tree snapshot (valid={} tree={} snap_pos={} kv_pos_before={} state_pos={})",
                snap.replay_valid,
                snap.verified_tree,
                snap.verified_kv_pos_before,
                kv_pos_before,
                state.pos()
            )));
        }
        let verified_rows = snap.verified_tokens.len() as u32;
        if accepted_path.is_empty() || accepted_path.len() > snap.verified_tokens.len() {
            return Err(Qwen4Error::InvalidInput(format!(
                "commit_accepted_path: invalid path len {} for {} verified rows",
                accepted_path.len(),
                verified_rows
            )));
        }
        if accepted_path[0] != 0 || accepted_path.windows(2).any(|w| w[0] >= w[1]) {
            return Err(Qwen4Error::InvalidInput(format!(
                "commit_accepted_path: path must start at 0 and strictly increase: {accepted_path:?}"
            )));
        }
        if accepted_tokens.len() != accepted_path.len() {
            return Err(Qwen4Error::InvalidInput(format!(
                "commit_accepted_path: tokens len {} != path len {}",
                accepted_tokens.len(),
                accepted_path.len()
            )));
        }
        for (&row_idx, &tok) in accepted_path.iter().zip(accepted_tokens.iter()) {
            let expected = snap.verified_tokens.get(row_idx as usize).ok_or_else(|| {
                Qwen4Error::InvalidInput(format!(
                    "commit_accepted_path: row {row_idx} >= {verified_rows}"
                ))
            })?;
            if *expected != tok {
                return Err(Qwen4Error::InvalidInput(format!(
                    "commit_accepted_path: token mismatch at row {row_idx}: got {tok}, expected {expected}"
                )));
            }
        }

        let keep = accepted_path.len() as u32;
        let contiguous = accepted_path
            .iter()
            .enumerate()
            .all(|(i, &p)| p == i as u32);
        let tc = &self.config().text_config;
        let hc_w = tc.hc_width();
        let kit = self.kit();
        let mut batch = kit.backend().begin();

        let path_gpu = if contiguous {
            None
        } else {
            let v = kit.scratch(&mut batch, Elem::U32, u64::from(keep))?;
            kit.backend()
                .write(&v.buf, v.offset, &host::u32_bytes(accepted_path))?;
            Some(v)
        };

        let gather_or_slice = |batch: &mut B::Batch, src: &View<B>, cols: u32| -> Result<View<B>> {
            if contiguous {
                Ok(src.slice(0, u64::from(keep) * u64::from(cols)))
            } else {
                let dst = kit.scratch(batch, src.elem, u64::from(keep) * u64::from(cols))?;
                let pg = path_gpu.as_ref().expect("allocated");
                kit.ops.gather_rows(batch, src, cols, pg, 1, &dst)?;
                Ok(dst)
            }
        };

        for (i, layer) in self.layers().iter().enumerate() {
            if let (Some(ple_w), Some(ple_st), Some(ple_r)) = (
                &layer.ple,
                state.ple_states[i].as_mut(),
                snap.ple_replays[i].as_ref(),
            ) {
                for &tok in accepted_tokens {
                    let _ = ple_w.hash_params.hash_step(&mut ple_st.hash, tok);
                }
                let normed_k = gather_or_slice(&mut batch, &ple_r.normed, hc_w)?;
                update_conv_state(
                    kit,
                    &mut batch,
                    &normed_k,
                    &ple_st.conv_state,
                    keep,
                    hc_w,
                    ple_st.hist_len,
                )?;
            }

            match &layer.attn {
                AttnGpuLayer::DeltaNet(dn) => {
                    let dn_st = state.deltanet_states[i].as_ref().expect("deltanet state");
                    let dn_r = snap.deltanet_replays[i].as_ref().expect("deltanet replay");
                    let qk_cols = dn.k_heads * dn.k_dim;
                    let qkv_raw_k = gather_or_slice(&mut batch, &dn_r.qkv_raw, dn.conv_dim)?;
                    let qkv_act_k = gather_or_slice(&mut batch, &dn_r.qkv_act, dn.conv_dim)?;
                    let q_norm_k = gather_or_slice(&mut batch, &dn_r.q_norm, qk_cols)?;
                    let k_norm_k = gather_or_slice(&mut batch, &dn_r.k_norm, qk_cols)?;
                    let decay_k = gather_or_slice(&mut batch, &dn_r.decay, dn.v_heads)?;
                    let beta_k = gather_or_slice(&mut batch, &dn_r.beta, dn.v_heads)?;

                    update_conv_state(
                        kit,
                        &mut batch,
                        &qkv_raw_k,
                        &dn_st.conv_state,
                        keep,
                        dn.conv_dim,
                        dn_st.conv_hist,
                    )?;
                    dn.run_recurrence(
                        kit, &mut batch, dn_st, &q_norm_k, &k_norm_k, &qkv_act_k, &decay_k,
                        &beta_k, keep, None,
                    )?;
                }
                AttnGpuLayer::Qsa(qsa) => {
                    let qsa_st = state.qsa_states[i].as_mut().expect("qsa state");
                    let qsa_r = snap.qsa_idx_replays[i].as_ref().expect("qsa replay");
                    if let Some(ref pg) = path_gpu {
                        qsa.compact_kv(kit, &mut batch, qsa_st, kv_pos_before, pg, keep)?;
                    }
                    let idx_cols = qsa.indexer.idx_out_dim();
                    let iqk_k = gather_or_slice(&mut batch, &qsa_r.iqk, idx_cols)?;
                    qsa.indexer.ingest_iqk(
                        kit,
                        &mut batch,
                        &mut qsa_st.indexer,
                        &iqk_k,
                        keep,
                        kv_pos_before,
                        snap.verified_rope_pos_before,
                        None,
                    )?;
                }
            }
        }

        let last_row = *accepted_path.last().expect("non-empty");
        let v = u64::from(tc.vocab_size);
        let src_row = snap.verify_logits.slice(u64::from(last_row) * v, v);
        kit.ops.copy(&mut batch, &src_row, &state.logits)?;

        if let Some((drafter, ring, tap_bufs)) = ring_append {
            let packed = if contiguous {
                tap_bufs.prefix(keep)?
            } else {
                let src_taps = tap_bufs.view_for(verified_rows)?;
                let tap_cols = u32::try_from(tap_bufs.tap_row_width())
                    .map_err(|_| Qwen4Error::InvalidInput("tap width overflow".into()))?;
                gather_or_slice(&mut batch, &src_taps, tap_cols)?
            };
            drafter.append(
                &mut batch,
                ring,
                &packed,
                keep as usize,
                u64::from(kv_pos_before),
            )?;
        }

        let ticket = kit.backend().commit(batch);

        state.seq_len = kv_pos_before + keep;
        state.rope_pos = snap.verified_rope_pos_before + keep;
        state.has_logits = true;
        state.cached_argmax = snap.verified_argmax.get(last_row as usize).copied();
        state.cached_topk = snap.verified_topk_row(last_row as usize);
        if wait {
            kit.backend().wait(ticket)?;
            return Ok(None);
        }
        Ok(Some(ticket))
    }

    /// Commits `accepted_tokens` after a [`Self::verify_chain`] / [`Self::verify_chain_into`] call:
    /// - Full accept (`keep == verified_len`): zero rollback work needed!
    /// - Partial accept (`0 < keep < verified_len`): restores `snap` and replays ONLY the tiny
    ///   per-layer recurrent state updates (`DeltaNet` recurrence + conv, `PLE` conv + hash, `QSA`
    ///   indexer group/tail update) from cached verify-step buffers in ONE Metal command buffer
    ///   (zero 40-layer matmul replay!) — **bitwise 0-ULP identical** to plain decode.
    pub fn commit_accepted(
        &self,
        state: &mut Qwen4State<B>,
        snap: &Qwen4RecurrentSnapshot<B>,
        kv_pos_before: u32,
        accepted_tokens: &[u32],
    ) -> Result<()> {
        let _ =
            self.commit_accepted_inner(state, snap, kv_pos_before, accepted_tokens, None, true)?;
        Ok(())
    }

    /// Commits `accepted_tokens` AND appends their captured BF16 taps (`0..keep`) to `ring` in
    /// one fused Metal command buffer (eliminating the separate ring-append GPU roundtrip).
    #[allow(clippy::too_many_arguments)]
    pub fn commit_accepted_with_ring(
        &self,
        state: &mut Qwen4State<B>,
        snap: &Qwen4RecurrentSnapshot<B>,
        kv_pos_before: u32,
        accepted_tokens: &[u32],
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &Qwen4TapBufs<B>,
    ) -> Result<()> {
        let _ = self.commit_accepted_inner(
            state,
            snap,
            kv_pos_before,
            accepted_tokens,
            Some((drafter, ring, tap_bufs)),
            true,
        )?;
        Ok(())
    }

    /// Non-blocking variant of [`Self::commit_accepted_with_ring`]: submits the fused recurrent
    /// rollback/replay + GPU drafter ring append command buffer and returns its in-flight
    /// [`Backend::Ticket`] without waiting, so the next round's
    /// [`dflash::GpuDrafter::draft_chain_into_after`] overlaps CPU draft encoding and GPU
    /// execution with zero CPU-GPU bubble.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_accepted_with_ring_async(
        &self,
        state: &mut Qwen4State<B>,
        snap: &Qwen4RecurrentSnapshot<B>,
        kv_pos_before: u32,
        accepted_tokens: &[u32],
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &Qwen4TapBufs<B>,
    ) -> Result<Option<B::Ticket>> {
        self.commit_accepted_inner(
            state,
            snap,
            kv_pos_before,
            accepted_tokens,
            Some((drafter, ring, tap_bufs)),
            false,
        )
    }

    fn commit_accepted_inner(
        &self,
        state: &mut Qwen4State<B>,
        snap: &Qwen4RecurrentSnapshot<B>,
        kv_pos_before: u32,
        accepted_tokens: &[u32],
        ring_append: Option<(&GpuDrafter<B>, &mut GpuRing<B>, &Qwen4TapBufs<B>)>,
        wait: bool,
    ) -> Result<Option<B::Ticket>> {
        let verified_len = state.pos().checked_sub(kv_pos_before).ok_or_else(|| {
            Qwen4Error::InvalidInput(format!(
                "commit_accepted: state pos {} < kv_pos_before {kv_pos_before}",
                state.pos()
            ))
        })?;
        let keep = u32::try_from(accepted_tokens.len())
            .map_err(|_| Qwen4Error::InvalidInput("accepted_tokens length overflow".into()))?;
        if keep > verified_len {
            return Err(Qwen4Error::InvalidInput(format!(
                "commit_accepted: accepted {keep} > verified {verified_len}"
            )));
        }
        if keep == verified_len {
            // All verified tokens accepted: recurrent states, KV cache, and QSA indexer are
            // already exact — only append taps to ring if requested.
            if let Some((drafter, ring, tap_bufs)) = ring_append
                && keep > 0
            {
                let ticket = self.append_taps_to_ring_async(
                    drafter,
                    ring,
                    tap_bufs,
                    keep,
                    u64::from(kv_pos_before),
                )?;
                if wait {
                    if let Some(t) = ticket {
                        self.kit().backend().wait(t)?;
                    }
                    return Ok(None);
                }
                return Ok(ticket);
            }
            return Ok(None);
        }

        if accepted_tokens.is_empty() {
            self.restore_recurrent(state, snap, kv_pos_before)?;
            return Ok(None);
        }

        // Fast zero-matmul recurrent-only replay when `snap` captured the verified prefix!
        let can_fast_replay = snap.replay_valid
            && snap.verified_kv_pos_before == kv_pos_before
            && snap.verified_tokens.len() >= accepted_tokens.len()
            && snap.verified_tokens[..accepted_tokens.len()] == *accepted_tokens;

        if can_fast_replay {
            let tc = &self.config().text_config;
            let hc_w = tc.hc_width();
            let kit = self.kit();
            let mut batch = kit.backend().begin();

            // 1. Restore pre-verify recurrent state (`snap -> state`).
            self.encode_restore_recurrent(&mut batch, state, snap, kv_pos_before)?;

            // 2. Replay ONLY lightweight recurrent state updates for `0..keep` (0 matmuls!).
            for (i, layer) in self.layers().iter().enumerate() {
                if let (Some(ple_w), Some(ple_st), Some(ple_r)) = (
                    &layer.ple,
                    state.ple_states[i].as_mut(),
                    snap.ple_replays[i].as_ref(),
                ) {
                    for &tok in accepted_tokens {
                        let _ = ple_w.hash_params.hash_step(&mut ple_st.hash, tok);
                    }
                    let normed_k = ple_r.normed.slice(0, u64::from(keep) * u64::from(hc_w));
                    update_conv_state(
                        kit,
                        &mut batch,
                        &normed_k,
                        &ple_st.conv_state,
                        keep,
                        hc_w,
                        ple_st.hist_len,
                    )?;
                }

                match &layer.attn {
                    AttnGpuLayer::DeltaNet(dn) => {
                        let dn_st = state.deltanet_states[i].as_ref().expect("deltanet state");
                        let dn_r = snap.deltanet_replays[i].as_ref().expect("deltanet replay");
                        let conv_k = u64::from(keep) * u64::from(dn.conv_dim);
                        let qk_k = u64::from(keep) * u64::from(dn.k_heads) * u64::from(dn.k_dim);
                        let ab_k = u64::from(keep) * u64::from(dn.v_heads);

                        update_conv_state(
                            kit,
                            &mut batch,
                            &dn_r.qkv_raw.slice(0, conv_k),
                            &dn_st.conv_state,
                            keep,
                            dn.conv_dim,
                            dn_st.conv_hist,
                        )?;
                        dn.run_recurrence(
                            kit,
                            &mut batch,
                            dn_st,
                            &dn_r.q_norm.slice(0, qk_k),
                            &dn_r.k_norm.slice(0, qk_k),
                            &dn_r.qkv_act.slice(0, conv_k),
                            &dn_r.decay.slice(0, ab_k),
                            &dn_r.beta.slice(0, ab_k),
                            keep,
                            None,
                        )?;
                    }
                    AttnGpuLayer::Qsa(qsa) => {
                        let qsa_st = state.qsa_states[i].as_mut().expect("qsa state");
                        let qsa_r = snap.qsa_idx_replays[i].as_ref().expect("qsa replay");
                        let iqk_k = qsa_r
                            .iqk
                            .slice(0, u64::from(keep) * u64::from(qsa.indexer.idx_out_dim()));
                        qsa.indexer.ingest_iqk(
                            kit,
                            &mut batch,
                            &mut qsa_st.indexer,
                            &iqk_k,
                            keep,
                            kv_pos_before,
                            snap.verified_rope_pos_before,
                            None,
                        )?;
                    }
                }
            }

            // 3. Copy already-computed logits for row `keep - 1` into `state.logits`.
            let v = u64::from(tc.vocab_size);
            let src_row = snap.verify_logits.slice(u64::from(keep - 1) * v, v);
            kit.ops.copy(&mut batch, &src_row, &state.logits)?;

            // 4. Fuse GPU drafter ring append into the exact same Metal command buffer!
            if let Some((drafter, ring, tap_bufs)) = ring_append {
                let packed = tap_bufs.prefix(keep)?;
                drafter.append(
                    &mut batch,
                    ring,
                    &packed,
                    keep as usize,
                    u64::from(kv_pos_before),
                )?;
            }

            let ticket = kit.backend().commit(batch);

            state.seq_len = kv_pos_before + keep;
            state.rope_pos = snap.verified_rope_pos_before + keep;
            state.has_logits = true;
            state.cached_argmax = snap.verified_argmax.get((keep - 1) as usize).copied();
            state.cached_topk = snap.verified_topk_row((keep - 1) as usize);
            if wait {
                kit.backend().wait(ticket)?;
                return Ok(None);
            }
            return Ok(Some(ticket));
        }

        // Fallback (caller provided a manually-taken snapshot without verify_chain_into).
        self.restore_recurrent(state, snap, kv_pos_before)?;
        self.validate_tokens(state, accepted_tokens)?;
        let _ = self.run_chunk_with_mode(state, accepted_tokens, LogitsMode::Last, None)?;
        if let Some((drafter, ring, tap_bufs)) = ring_append {
            let ticket = self.append_taps_to_ring_async(
                drafter,
                ring,
                tap_bufs,
                keep,
                u64::from(kv_pos_before),
            )?;
            if wait {
                if let Some(t) = ticket {
                    self.kit().backend().wait(t)?;
                }
                return Ok(None);
            }
            return Ok(ticket);
        }
        Ok(None)
    }

    /// Runs speculative multi-token chain verification across `items.len()` independent slots in
    /// ONE shared GPU forward pass (reading every dense/HC/MoE/`lm_head` weight ONCE across all
    /// slots), fusing pre-verify snapshots, 40-layer forward, replay capture, taps, and logits/
    /// argmax into a single Metal command buffer.
    pub fn verify_chains_batch_into(
        &self,
        items: &mut [Qwen4BatchVerifyIn<'_, B>],
    ) -> Result<Vec<Qwen4VerifyStep<B>>> {
        let readouts = vec![Qwen4ReadoutMode::Argmax; items.len()];
        self.verify_chains_batch_into_with_readout(items, &readouts)
    }

    /// Like [`Self::verify_chains_batch_into`] with per-slot [`Qwen4ReadoutMode`] selection
    /// (`readouts.len() == items.len()`).
    pub fn verify_chains_batch_into_with_readout(
        &self,
        items: &mut [Qwen4BatchVerifyIn<'_, B>],
        readouts: &[Qwen4ReadoutMode],
    ) -> Result<Vec<Qwen4VerifyStep<B>>> {
        if items.len() != readouts.len() {
            return Err(Qwen4Error::InvalidInput(format!(
                "verify_chains_batch_into_with_readout: {} items != {} readouts",
                items.len(),
                readouts.len()
            )));
        }
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if items.len() == 1 {
            let it = &mut items[0];
            let step = self.verify_chain_into_with_readout(
                it.state,
                it.snap,
                it.tokens,
                it.taps.as_deref_mut(),
                readouts[0],
            )?;
            return Ok(vec![step]);
        }

        // Pre-allocate zero-copy destination tap views so `TapCapture` can borrow them cleanly.
        let mut tap_views: Vec<Option<View<B>>> = Vec::with_capacity(items.len());
        for it in items.iter() {
            let v = match it.taps.as_ref() {
                Some(bufs) => Some(bufs.view_for(it.tokens.len() as u32)?),
                None => None,
            };
            tap_views.push(v);
        }

        let mut run_slots: Vec<BatchRunSlot<'_, B>> = Vec::with_capacity(items.len());
        for ((it, dst_opt), &readout) in items.iter_mut().zip(tap_views.iter()).zip(readouts.iter())
        {
            let tap_capture = match (it.taps.as_ref(), dst_opt.as_ref()) {
                (Some(bufs), Some(dst)) => Some(TapCapture {
                    tap_ids: bufs.tap_ids(),
                    mode: bufs.mode(),
                    dst,
                    dst_row_offset: 0,
                    chunk_row_start: 0,
                }),
                _ => None,
            };
            run_slots.push(BatchRunSlot {
                state: it.state,
                tokens: it.tokens,
                tap_capture,
                verify_snap: Some(it.snap),
                readout,
            });
        }

        let raw_outs = self.run_batch_inner(&mut run_slots)?;
        let vocab = self.config().text_config.vocab_size;
        Ok(raw_outs
            .into_iter()
            .map(|out| {
                let rows = out.argmax.len() as u32;
                Qwen4VerifyStep {
                    logits: out.logits,
                    argmax: out.argmax,
                    topk: out.topk,
                    topk_k: out.topk_k,
                    topk_stats: out.topk_stats,
                    rows,
                    vocab,
                    kv_pos_before: out.kv_pos_before,
                }
            })
            .collect())
    }

    /// Runs a 1-token plain decode step across `items.len()` independent slots in ONE shared GPU
    /// forward pass (reading every dense/HC/MoE/`lm_head` weight ONCE across all slots).
    pub fn decode_steps_batch(&self, items: &mut [Qwen4BatchDecodeIn<'_, B>]) -> Result<()> {
        let readouts = vec![Qwen4ReadoutMode::Argmax; items.len()];
        self.decode_steps_batch_with_readout(items, &readouts)
    }

    /// Like [`Self::decode_steps_batch`] with per-slot [`Qwen4ReadoutMode`] selection
    /// (`readouts.len() == items.len()`).
    pub fn decode_steps_batch_with_readout(
        &self,
        items: &mut [Qwen4BatchDecodeIn<'_, B>],
        readouts: &[Qwen4ReadoutMode],
    ) -> Result<()> {
        if items.len() != readouts.len() {
            return Err(Qwen4Error::InvalidInput(format!(
                "decode_steps_batch_with_readout: {} items != {} readouts",
                items.len(),
                readouts.len()
            )));
        }
        if items.is_empty() {
            return Ok(());
        }
        if items.len() == 1 {
            let it = &mut items[0];
            let tok = [it.token];
            match it.taps.as_deref_mut() {
                Some(bufs) => {
                    let dst = bufs.view_for(1)?;
                    let cap = TapCapture {
                        tap_ids: bufs.tap_ids(),
                        mode: bufs.mode(),
                        dst: &dst,
                        dst_row_offset: 0,
                        chunk_row_start: 0,
                    };
                    let _ = self.run_chunk_inner(
                        it.state,
                        &tok,
                        LogitsMode::Last,
                        Some(&cap),
                        None,
                        None,
                        readouts[0],
                        None,
                    )?;
                }
                None => {
                    self.decode_step_with_readout(it.state, it.token, readouts[0])?;
                }
            }
            return Ok(());
        }

        let tok_bufs: Vec<[u32; 1]> = items.iter().map(|it| [it.token]).collect();
        let mut tap_views: Vec<Option<View<B>>> = Vec::with_capacity(items.len());
        for it in items.iter() {
            let v = match it.taps.as_ref() {
                Some(bufs) => Some(bufs.view_for(1)?),
                None => None,
            };
            tap_views.push(v);
        }

        let mut run_slots: Vec<BatchRunSlot<'_, B>> = Vec::with_capacity(items.len());
        for (((it, tok_arr), dst_opt), &readout) in items
            .iter_mut()
            .zip(tok_bufs.iter())
            .zip(tap_views.iter())
            .zip(readouts.iter())
        {
            let tap_capture = match (it.taps.as_ref(), dst_opt.as_ref()) {
                (Some(bufs), Some(dst)) => Some(TapCapture {
                    tap_ids: bufs.tap_ids(),
                    mode: bufs.mode(),
                    dst,
                    dst_row_offset: 0,
                    chunk_row_start: 0,
                }),
                _ => None,
            };
            run_slots.push(BatchRunSlot {
                state: it.state,
                tokens: tok_arr.as_slice(),
                tap_capture,
                verify_snap: None,
                readout,
            });
        }

        let _ = self.run_batch_inner(&mut run_slots)?;
        Ok(())
    }

    /// Commits accepted speculative prefixes AND appends captured BF16 taps to each slot's DFlash2
    /// ring across `items.len()` slots in ONE fused Metal command buffer, returning an async
    /// [`Backend::Ticket`] (or `None` when no GPU work was required).
    pub fn commit_accepted_batch_async(
        &self,
        items: &mut [Qwen4BatchCommitIn<'_, B>],
    ) -> Result<Option<B::Ticket>> {
        if items.is_empty() {
            return Ok(None);
        }
        if items.len() == 1 {
            let it = &mut items[0];
            let ring_arg = it.ring.as_mut().map(|(d, r, t)| (*d, &mut **r, *t));
            return self.commit_accepted_inner(
                it.state,
                it.snap,
                it.kv_pos_before,
                it.accepted_tokens,
                ring_arg,
                false,
            );
        }

        let tc = &self.config().text_config;
        let hc_w = tc.hc_width();
        let v = u64::from(tc.vocab_size);
        let kit = self.kit();

        // Validate every slot and check whether all partial commits support fast zero-matmul replay.
        let mut all_fast = true;
        for it in items.iter() {
            let verified_len = it
                .state
                .pos()
                .checked_sub(it.kv_pos_before)
                .ok_or_else(|| {
                    Qwen4Error::InvalidInput(format!(
                        "commit_accepted_batch: state pos {} < kv_pos_before {}",
                        it.state.pos(),
                        it.kv_pos_before
                    ))
                })?;
            let keep = u32::try_from(it.accepted_tokens.len())
                .map_err(|_| Qwen4Error::InvalidInput("accepted_tokens length overflow".into()))?;
            if keep > verified_len {
                return Err(Qwen4Error::InvalidInput(format!(
                    "commit_accepted_batch: accepted {keep} > verified {verified_len}"
                )));
            }
            if keep < verified_len {
                let fast = keep > 0
                    && it.snap.replay_valid
                    && it.snap.verified_kv_pos_before == it.kv_pos_before
                    && it.snap.verified_tokens.len() >= it.accepted_tokens.len()
                    && it.snap.verified_tokens[..it.accepted_tokens.len()] == *it.accepted_tokens;
                if !fast {
                    all_fast = false;
                }
            }
        }

        if !all_fast {
            let mut last_ticket = None;
            for it in items.iter_mut() {
                if let Some(t) = last_ticket.take() {
                    kit.backend().wait(t)?;
                }
                let ring_arg = it.ring.as_mut().map(|(d, r, t)| (*d, &mut **r, *t));
                last_ticket = self.commit_accepted_inner(
                    it.state,
                    it.snap,
                    it.kv_pos_before,
                    it.accepted_tokens,
                    ring_arg,
                    false,
                )?;
            }
            return Ok(last_ticket);
        }

        let mut batch = kit.backend().begin();
        let mut encoded_any = false;
        #[allow(clippy::type_complexity)]
        let mut host_updates: Vec<(
            usize,
            u32,
            u32,
            Option<u32>,
            Option<(Vec<(u32, f32)>, Qwen4VocabTailStats)>,
        )> = Vec::new();

        for (idx, it) in items.iter_mut().enumerate() {
            let verified_len = it.state.pos() - it.kv_pos_before;
            let keep = it.accepted_tokens.len() as u32;
            if keep < verified_len {
                encoded_any = true;
                self.encode_restore_recurrent(&mut batch, it.state, it.snap, it.kv_pos_before)?;
                for (i, layer) in self.layers().iter().enumerate() {
                    if let (Some(ple_w), Some(ple_st), Some(ple_r)) = (
                        &layer.ple,
                        it.state.ple_states[i].as_mut(),
                        it.snap.ple_replays[i].as_ref(),
                    ) {
                        for &tok in it.accepted_tokens {
                            let _ = ple_w.hash_params.hash_step(&mut ple_st.hash, tok);
                        }
                        let normed_k = ple_r.normed.slice(0, u64::from(keep) * u64::from(hc_w));
                        update_conv_state(
                            kit,
                            &mut batch,
                            &normed_k,
                            &ple_st.conv_state,
                            keep,
                            hc_w,
                            ple_st.hist_len,
                        )?;
                    }

                    match &layer.attn {
                        AttnGpuLayer::DeltaNet(dn) => {
                            let dn_st = it.state.deltanet_states[i]
                                .as_ref()
                                .expect("deltanet state");
                            let dn_r = it.snap.deltanet_replays[i]
                                .as_ref()
                                .expect("deltanet replay");
                            let conv_k = u64::from(keep) * u64::from(dn.conv_dim);
                            let qk_k =
                                u64::from(keep) * u64::from(dn.k_heads) * u64::from(dn.k_dim);
                            let ab_k = u64::from(keep) * u64::from(dn.v_heads);

                            update_conv_state(
                                kit,
                                &mut batch,
                                &dn_r.qkv_raw.slice(0, conv_k),
                                &dn_st.conv_state,
                                keep,
                                dn.conv_dim,
                                dn_st.conv_hist,
                            )?;
                            dn.run_recurrence(
                                kit,
                                &mut batch,
                                dn_st,
                                &dn_r.q_norm.slice(0, qk_k),
                                &dn_r.k_norm.slice(0, qk_k),
                                &dn_r.qkv_act.slice(0, conv_k),
                                &dn_r.decay.slice(0, ab_k),
                                &dn_r.beta.slice(0, ab_k),
                                keep,
                                None,
                            )?;
                        }
                        AttnGpuLayer::Qsa(qsa) => {
                            let qsa_st = it.state.qsa_states[i].as_mut().expect("qsa state");
                            let qsa_r = it.snap.qsa_idx_replays[i].as_ref().expect("qsa replay");
                            let iqk_k = qsa_r
                                .iqk
                                .slice(0, u64::from(keep) * u64::from(qsa.indexer.idx_out_dim()));
                            qsa.indexer.ingest_iqk(
                                kit,
                                &mut batch,
                                &mut qsa_st.indexer,
                                &iqk_k,
                                keep,
                                it.kv_pos_before,
                                it.snap.verified_rope_pos_before,
                                None,
                            )?;
                        }
                    }
                }
                let src_row = it.snap.verify_logits.slice(u64::from(keep - 1) * v, v);
                kit.ops.copy(&mut batch, &src_row, &it.state.logits)?;
                host_updates.push((
                    idx,
                    it.kv_pos_before + keep,
                    it.snap.verified_rope_pos_before + keep,
                    it.snap.verified_argmax.get((keep - 1) as usize).copied(),
                    it.snap.verified_topk_row((keep - 1) as usize),
                ));
            }
        }

        // Collect all active drafter ring appends and batch them into ONE `drafter.append_batch`
        // call whenever every active slot shares the same drafter instance.
        let mut packed_views: Vec<Option<View<B>>> = Vec::with_capacity(items.len());
        let mut shared_drafter: Option<&GpuDrafter<B>> = None;
        let mut all_same_drafter = true;
        let mut ring_count = 0usize;
        for it in items.iter() {
            let keep = it.accepted_tokens.len() as u32;
            if let Some((drafter, _, tap_bufs)) = it.ring.as_ref()
                && keep > 0
            {
                packed_views.push(Some(tap_bufs.prefix(keep)?));
                ring_count += 1;
                match shared_drafter {
                    None => shared_drafter = Some(*drafter),
                    Some(first) => {
                        if !std::ptr::eq(first, *drafter) {
                            all_same_drafter = false;
                        }
                    }
                }
            } else {
                packed_views.push(None);
            }
        }

        if ring_count > 0 {
            encoded_any = true;
            if all_same_drafter && let Some(drafter) = shared_drafter {
                let mut ring_appends: Vec<dflash::BatchRingAppend<'_, B>> =
                    Vec::with_capacity(ring_count);
                for (it, packed_opt) in items.iter_mut().zip(packed_views.iter()) {
                    if let (Some((_, ring, _)), Some(packed)) =
                        (it.ring.as_mut(), packed_opt.as_ref())
                    {
                        ring_appends.push(dflash::BatchRingAppend {
                            ring,
                            taps: packed,
                            n: it.accepted_tokens.len(),
                            pos: u64::from(it.kv_pos_before),
                        });
                    }
                }
                drafter.append_batch(&mut batch, &mut ring_appends)?;
            } else {
                for (it, packed_opt) in items.iter_mut().zip(packed_views.iter()) {
                    if let (Some((drafter, ring, _)), Some(packed)) =
                        (it.ring.as_mut(), packed_opt.as_ref())
                    {
                        drafter.append(
                            &mut batch,
                            ring,
                            packed,
                            it.accepted_tokens.len(),
                            u64::from(it.kv_pos_before),
                        )?;
                    }
                }
            }
        }

        let ticket = if encoded_any {
            Some(kit.backend().commit(batch))
        } else {
            None
        };
        for (idx, seq_len, rope_pos, argmax, topk) in host_updates {
            items[idx].state.seq_len = seq_len;
            items[idx].state.rope_pos = rope_pos;
            items[idx].state.has_logits = true;
            items[idx].state.cached_argmax = argmax;
            items[idx].state.cached_topk = topk;
        }
        Ok(ticket)
    }
}

#[cfg(all(test, target_os = "macos"))]
mod batch_ring_commit_tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use dflash::config::{Pin, admit_config};
    use dflash::testkit::tiny::{config_json, random_tensors};
    use dflash::{DeviceWeights, DrafterWeightDtype, GpuDrafter, GpuRing, Kit as DfKit};
    use gpu_rt::{Backend, MetalBackend, View, metal};

    use super::*;
    use crate::{KvDtype, PleMode, Qwen4Config, Qwen4LoadOpts, ToyPackKind, generate_toy_pack};

    const TOY_PIN: Pin = Pin {
        name: "toy-qwen4-batch-append",
        num_layers: 2,
        heads: 4,
        kv_heads: 2,
        head_dim: 16,
        intermediate: 96,
        sliding_window: 32,
        rope_theta: 10_000.0,
        rms_eps: 1e-6,
        block_size: 8,
        conv_group: 16,
        selector_rank: 8,
        selector_top_k: 4,
    };

    fn read_bytes(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<u8> {
        let mut out = vec![0u8; v.bytes() as usize];
        b.read(&v.buf, v.offset, &mut out).unwrap();
        out
    }

    fn assert_ring_eq(
        b: &MetalBackend,
        got: &GpuRing<MetalBackend>,
        want: &GpuRing<MetalBackend>,
        layers: usize,
        ctx: &str,
    ) {
        assert_eq!(
            (got.base(), got.len(), got.end()),
            (want.base(), want.len(), want.end()),
            "{ctx}: ring run mismatch"
        );
        for li in 0..layers {
            assert_eq!(
                read_bytes(b, &got.k(li)),
                read_bytes(b, &want.k(li)),
                "{ctx}: layer {li} ring.k mismatch"
            );
            assert_eq!(
                read_bytes(b, &got.v(li)),
                read_bytes(b, &want.v(li)),
                "{ctx}: layer {li} ring.v mismatch"
            );
        }
    }

    #[test]
    fn commit_accepted_batch_with_rings_matches_solo_zero_ulp() {
        let mut cfg = Qwen4Config::tiny_toy();
        cfg.text_config.indexer_budget = 8;
        cfg.text_config.indexer_compress_ratio = 4;
        cfg.text_config.max_position_embeddings = 128;
        cfg.validate().unwrap();

        let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, 0xB15_7204).unwrap();
        let opts = Qwen4LoadOpts {
            ple_mode: PleMode::Mmap,
            kv_dtype: KvDtype::Q8,
            max_ctx: 64,
            max_chunk: 8,
            ..Qwen4LoadOpts::default()
        };
        let model = Qwen4Model::load(metal().unwrap(), pack.path(), &opts).unwrap();
        let b = model.backend();
        let facts = cfg.dflash_target_facts_with(vec![0, 1, 2, 3], cfg.text_config.vocab_size - 1);
        let mut cfg_val = config_json(&TOY_PIN, &facts);
        cfg_val["is_causal"] = serde_json::json!(true);
        let df_cfg =
            admit_config(&serde_json::to_vec(&cfg_val).unwrap(), &TOY_PIN, &facts).unwrap();
        let bits: HashMap<String, Vec<u16>> = random_tensors(&df_cfg, 0xB15_D4F2)
            .into_iter()
            .map(|(n, _, v)| (n, v))
            .collect();

        for dtype in [DrafterWeightDtype::Bf16, DrafterWeightDtype::Int8] {
            let dw = match dtype {
                DrafterWeightDtype::Bf16 => {
                    DeviceWeights::from_bits(b.as_ref(), &df_cfg, |n| bits[n].clone())
                }
                DrafterWeightDtype::Int8 => {
                    DeviceWeights::from_bits_i8(b.as_ref(), &df_cfg, |n| bits[n].clone())
                }
            }
            .unwrap();
            let drafter = GpuDrafter::new(DfKit::new(Arc::clone(model.ops())), df_cfg.clone(), dw);

            // 4 slots with heterogeneous prompt lengths, verify chains, and accepted counts
            // (partial accept = 1, partial accept = 5, full accept = 4, partial accept = 3,
            // plus slot 3 tested with `ring = None` on a second pass).
            let prompts: [&[u32]; 4] = [
                &[3, 7, 11, 15],
                &[20, 21, 22, 23, 24, 25, 26],
                &[40, 41, 42, 43, 44, 45, 46, 47, 48, 49],
                &[5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53],
            ];
            let chains: [&[u32]; 4] = [
                &[4, 5, 6, 7],
                &[10, 11, 12, 13, 14, 15, 16],
                &[30, 31, 32, 33],
                &[50, 51, 52, 53, 54],
            ];
            let keeps = [1usize, 5, 4, 3]; // slot 2 is full accept, others partial
            let next_toks = [12u32, 28, 44, 58];

            for omit_slot3_ring in [false, true] {
                let mut solo_st = Vec::new();
                let mut batch_st = Vec::new();
                let mut solo_sn = Vec::new();
                let mut batch_sn = Vec::new();
                let mut solo_rings = Vec::new();
                let mut batch_rings = Vec::new();
                let mut solo_tp = Vec::new();
                let mut batch_tp = Vec::new();
                let mut pos0s = Vec::new();

                for p in prompts {
                    let mut ss = model.new_state(64).unwrap();
                    let mut bs = model.new_state(64).unwrap();
                    let mut sr = drafter.new_ring().unwrap();
                    let mut br = drafter.new_ring().unwrap();
                    let mut stp = Qwen4TapBufs::for_drafter(b.as_ref(), &drafter.cfg, 16).unwrap();
                    let mut btp = Qwen4TapBufs::for_drafter(b.as_ref(), &drafter.cfg, 16).unwrap();
                    model
                        .prefill_with_ring(&mut ss, p, true, &drafter, &mut sr, &mut stp)
                        .unwrap();
                    model
                        .prefill_with_ring(&mut bs, p, true, &drafter, &mut br, &mut btp)
                        .unwrap();
                    pos0s.push(ss.pos());
                    solo_sn.push(model.alloc_recurrent_snapshot(&ss).unwrap());
                    batch_sn.push(model.alloc_recurrent_snapshot(&bs).unwrap());
                    solo_st.push(ss);
                    batch_st.push(bs);
                    solo_rings.push(sr);
                    batch_rings.push(br);
                    solo_tp.push(stp);
                    batch_tp.push(btp);
                }

                // Run identical batched verify on both sets so captured taps are identical.
                for (st_vec, sn_vec, tp_vec) in [
                    (&mut solo_st, &mut solo_sn, &mut solo_tp),
                    (&mut batch_st, &mut batch_sn, &mut batch_tp),
                ] {
                    let mut items: Vec<Qwen4BatchVerifyIn<'_, MetalBackend>> = st_vec
                        .iter_mut()
                        .zip(sn_vec.iter_mut())
                        .zip(tp_vec.iter_mut())
                        .enumerate()
                        .map(|(i, ((st, sn), tp))| Qwen4BatchVerifyIn {
                            state: st,
                            snap: sn,
                            tokens: chains[i],
                            taps: Some(tp),
                        })
                        .collect();
                    let _ = model.verify_chains_batch_into(&mut items).unwrap();
                }

                // Solo per-slot commits.
                for i in 0..4 {
                    let use_ring = !(omit_slot3_ring && i == 3);
                    if use_ring {
                        if let Some(t) = model
                            .commit_accepted_with_ring_async(
                                &mut solo_st[i],
                                &solo_sn[i],
                                pos0s[i],
                                &chains[i][..keeps[i]],
                                &drafter,
                                &mut solo_rings[i],
                                &solo_tp[i],
                            )
                            .unwrap()
                        {
                            b.wait(t).unwrap();
                        }
                    } else {
                        model
                            .commit_accepted(
                                &mut solo_st[i],
                                &solo_sn[i],
                                pos0s[i],
                                &chains[i][..keeps[i]],
                            )
                            .unwrap();
                    }
                }

                // Batched commit with ONE `drafter.append_batch` across all active rings.
                {
                    let mut citems: Vec<Qwen4BatchCommitIn<'_, MetalBackend>> = batch_st
                        .iter_mut()
                        .zip(batch_sn.iter())
                        .zip(batch_rings.iter_mut())
                        .enumerate()
                        .map(|(i, ((st, sn), ring))| {
                            let use_ring = !(omit_slot3_ring && i == 3);
                            Qwen4BatchCommitIn {
                                state: st,
                                snap: sn,
                                kv_pos_before: pos0s[i],
                                accepted_tokens: &chains[i][..keeps[i]],
                                ring: use_ring.then_some((&drafter, ring, &batch_tp[i])),
                            }
                        })
                        .collect();
                    let tk = model
                        .commit_accepted_batch_async(&mut citems)
                        .unwrap()
                        .expect("non-empty batch commit returns ticket");
                    b.wait(tk).unwrap();
                }

                for i in 0..4 {
                    assert_eq!(batch_st[i].pos(), solo_st[i].pos());
                    assert_ring_eq(
                        b.as_ref(),
                        &batch_rings[i],
                        &solo_rings[i],
                        drafter.cfg.num_layers,
                        &format!("dtype={dtype:?} omit3={omit_slot3_ring} slot={i}"),
                    );
                    model.decode_step(&mut solo_st[i], next_toks[i]).unwrap();
                    model.decode_step(&mut batch_st[i], next_toks[i]).unwrap();
                    let s_bits: Vec<u32> = model
                        .logits_f32(&solo_st[i])
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();
                    let b_bits: Vec<u32> = model
                        .logits_f32(&batch_st[i])
                        .unwrap()
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();
                    assert_eq!(
                        b_bits, s_bits,
                        "dtype={dtype:?} omit3={omit_slot3_ring} slot={i}: post-commit decode logits differ"
                    );
                }
            }
        }
    }
}
