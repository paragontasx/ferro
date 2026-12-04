//! Multi-token speculative chain verification (`verify_chain` / `verify_chain_into`),
//! exact recurrent-state rollback (`commit_accepted`), and tap-capturing prefill/decode helpers
//! for DFlash2 speculative decoding on Qwen4 (`Qwen4-35B-A3B`).
//!
//! Because Qwen4 combines `30` Gated DeltaNet recurrent layers, `1` PLE dilated conv/hash layer,
//! and `10` QSA layers with a compressed MQA indexer (`compress_ratio = 4`), speculative
//! verification takes a `~61.55 MiB` recurrent snapshot before forwarding `[root, d_1..=d_m]`:
//! - **Full accept (`accepted == tokens.len()`):** zero rollback work needed!
//! - **Partial accept (`k < tokens.len()`):** restores the snapshot + `kv_pos_before` and
//!   replays only the `k` accepted tokens so every DeltaNet `S` matrix, conv state, PLE hash/conv,
//!   and QSA indexer tail is **bitwise identical** to having never seen the rejected draft tokens.

use dflash::{GpuDrafter, GpuRing};
use gpu_rt::elem::host;
use gpu_rt::{Backend, Elem, View};

use crate::error::{Qwen4Error, Result};
use crate::model::{LogitsMode, Qwen4Model};
use crate::state::{Qwen4RecurrentSnapshot, Qwen4State};
use crate::taps::{Qwen4TapBufs, TapCapture};

/// Maximum rows verified in one DFlash2 chain step (`1` root + up to `7` drafts = `8` rows).
pub const MAX_VERIFY_CHAIN_ROWS: usize = 8;

/// GPU logits and precomputed argmax produced by [`Qwen4Model::verify_chain_into`] using a
/// caller-owned reusable [`Qwen4RecurrentSnapshot`].
pub struct Qwen4VerifyStep<B: Backend> {
    logits: View<B>,
    argmax: Vec<u32>,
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

    /// Reads row `idx`'s FP32 logits `[vocab]` back to the host.
    pub fn logits_row_f32(&self, backend: &B, idx: u32) -> Result<Vec<f32>> {
        if idx >= self.rows {
            return Err(Qwen4Error::InvalidInput(format!(
                "verify row {idx} >= {}",
                self.rows
            )));
        }
        let view = self.row_view(idx);
        let mut raw = vec![0u8; view.bytes() as usize];
        backend.read(&view.buf, view.offset, &mut raw)?;
        Ok(host::decode_f32(Elem::F32, &raw))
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
    /// from `tap_bufs` into `ring` at `kv_pos_before`.
    pub fn commit_with_ring(
        &self,
        model: &Qwen4Model<B>,
        state: &mut Qwen4State<B>,
        accepted_tokens: &[u32],
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &Qwen4TapBufs<B>,
    ) -> Result<()> {
        model.commit_accepted(state, &self.snap, self.kv_pos_before, accepted_tokens)?;
        model.append_taps_to_ring(
            drafter,
            ring,
            tap_bufs,
            accepted_tokens.len() as u32,
            u64::from(self.kv_pos_before),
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

    /// Advances by one plain decode token while capturing its taps and appending to `ring`.
    pub fn decode_step_with_ring(
        &self,
        state: &mut Qwen4State<B>,
        token_id: u32,
        drafter: &GpuDrafter<B>,
        ring: &mut GpuRing<B>,
        tap_bufs: &mut Qwen4TapBufs<B>,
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
        let _ = self.run_chunk_with_mode(state, &[token_id], LogitsMode::Last, Some(&cap))?;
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
        if keep == 0 {
            return Ok(());
        }
        let packed = tap_bufs.prefix(keep)?;
        let mut batch = self.kit().backend().begin();
        drafter.append(&mut batch, ring, &packed, keep as usize, pos0)?;
        let ticket = self.kit().backend().commit(batch);
        self.kit().backend().wait(ticket)?;
        Ok(())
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

    /// Zero-allocation variant of [`Self::verify_chain`] that writes the pre-verify recurrent
    /// snapshot into a caller-owned reusable `snap` buffer (`~61.55 MiB` on `Qwen4-35B-A3B`).
    pub fn verify_chain_into(
        &self,
        state: &mut Qwen4State<B>,
        snap: &mut Qwen4RecurrentSnapshot<B>,
        tokens: &[u32],
        taps: Option<&mut Qwen4TapBufs<B>>,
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

        // 1. Snapshot all recurrent state (30 DeltaNet S+conv, PLE conv+hash, QSA indexer tails).
        self.snapshot_recurrent_into(state, snap)?;

        // 2. Forward all `rows` tokens, computing all `rows` logits + argmax + optional BF16 taps.
        let (logits, argmax) = match taps {
            Some(bufs) => {
                let dst = bufs.view_for(rows)?;
                let cap = TapCapture {
                    tap_ids: bufs.tap_ids(),
                    mode: bufs.mode(),
                    dst: &dst,
                    dst_row_offset: 0,
                    chunk_row_start: 0,
                };
                self.run_chunk_with_mode(state, tokens, LogitsMode::All, Some(&cap))?
                    .expect("LogitsMode::All always returns logits")
            }
            None => self
                .run_chunk_with_mode(state, tokens, LogitsMode::All, None)?
                .expect("LogitsMode::All always returns logits"),
        };

        Ok(Qwen4VerifyStep {
            logits,
            argmax,
            rows,
            vocab: self.config().text_config.vocab_size,
            kv_pos_before,
        })
    }

    /// Commits `accepted_tokens` after a [`Self::verify_chain`] / [`Self::verify_chain_into`] call:
    /// - If `accepted_tokens.len()` equals the verified chain length (`state.pos() - kv_pos_before`):
    ///   zero rollback work needed!
    /// - If `accepted_tokens.len()` is strictly smaller (partial accept `k`): restores `snap` +
    ///   `kv_pos_before` and replays only the `k` accepted tokens so all DeltaNet `S` matrices,
    ///   conv states, PLE hash/conv, and QSA indexer tails are **bitwise identical** to having
    ///   never seen the rejected draft tokens.
    pub fn commit_accepted(
        &self,
        state: &mut Qwen4State<B>,
        snap: &Qwen4RecurrentSnapshot<B>,
        kv_pos_before: u32,
        accepted_tokens: &[u32],
    ) -> Result<()> {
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
            // already exact — zero rollback work needed!
            return Ok(());
        }

        // Partial accept: restore pre-verify recurrent snapshot + KV position, then replay only
        // the `keep` accepted tokens.
        self.restore_recurrent(state, snap, kv_pos_before)?;
        if !accepted_tokens.is_empty() {
            self.validate_tokens(state, accepted_tokens)?;
            let _ = self.run_chunk_with_mode(state, accepted_tokens, LogitsMode::Last, None)?;
        }
        Ok(())
    }
}
