//! What the drafter needs from its target model. The drafter has no embedding and no head of
//! its own (`docs/dflash2-notes.md` §2): it reads the target's taps, embeds its block through the target's input
//! embedding, and reads out through the target's head. Everything that differs between targets is behind this trait
//! (e.g. Inkling 2 Mini: 4 taps × 2304, normed embedding, cap 30 after the correction, 200,058 valid ids).
//!
//! The data methods here are the CPU side, used by the twin and by tests. The GPU side (T13) is [`DraftTargetGpu`], a
//! subtrait per backend, so this trait keeps its shape and stays usable without a GPU.

use gpu_rt::{Backend, Elem, View};
use ops::{Ops, OpsError};

/// Where the soft cap enters the selector's score (`selector_softcap_mode`, notes §4.7–4.9).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoftcapMode {
    /// `cap · tanh((unary + edge) / cap)`: the cap applies to the whole lattice score. Inkling's drafter.
    AfterCorrection,
    /// `cap · tanh(unary / cap) + edge`: SGLang's default and z-lab's only mode. Admitted by no target today.
    BeforeCorrection,
}

impl SoftcapMode {
    /// The config's spelling.
    pub fn name(self) -> &'static str {
        match self {
            SoftcapMode::AfterCorrection => "after_correction",
            SoftcapMode::BeforeCorrection => "before_correction",
        }
    }

    pub fn parse(s: &str) -> Option<SoftcapMode> {
        match s {
            "after_correction" => Some(SoftcapMode::AfterCorrection),
            "before_correction" => Some(SoftcapMode::BeforeCorrection),
            _ => None,
        }
    }
}

/// A logit soft cap and where it enters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Softcap {
    pub cap: f32,
    pub mode: SoftcapMode,
}

/// What the target's input embedding is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Embedding {
    /// `embed_norm(embed(ids))`: Inkling 2.
    Normed,
    /// `embed(ids)`: raw embedding without normalization.
    Raw,
}

/// The fixed facts of a target, as the drafter's admission and forward see them.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetFacts {
    /// The capture ids the drafter must be trained on, ascending (Inkling `[5, 23, 41, 48]`).
    pub tap_ids: Vec<u32>,
    /// Values per tap (the target's hidden size).
    pub tap_width: usize,
    /// The target's hidden size, which the drafter's must equal (the block rows are target embeddings).
    pub hidden: usize,
    /// Rows of the target's head and embedding, which the drafter's `vocab_size` (codebook rows) must equal.
    pub vocab_rows: usize,
    /// Ids the readout may propose: the head is read over `0..valid_vocab` only (Inkling 200,058, notes §4.6).
    pub valid_vocab: usize,
    /// The block's mask id the drafter was trained with (Inkling 200056).
    pub mask_id: u32,
    /// The soft cap the drafter's config must declare; `None`: the config must declare none.
    pub softcap: Option<Softcap>,
    pub embedding: Embedding,
}

impl TargetFacts {
    /// Taps per token.
    pub fn taps_per_token(&self) -> usize {
        self.tap_ids.len()
    }

    /// Values of one token's concatenated taps (the `fc` input width).
    pub fn tap_row(&self) -> usize {
        self.tap_ids.len() * self.tap_width
    }
}

/// The drafter's target model.
pub trait DraftTarget {
    fn facts(&self) -> &TargetFacts;

    /// Block input rows: the target's input embedding of `ids`, `[ids.len()][hidden]`, BF16 values as `f32`.
    fn embed(&self, ids: &[u32]) -> Vec<f32>;

    /// The target's head over `rows` (`[n][hidden]`, BF16 values): logits `[n][valid_vocab]`, FP32, no cap.
    fn head_logits(&self, rows: &[f32], n: usize) -> Vec<f32>;
}

/// The target's GPU side, used by the GPU drafter (`forward`, `select`). T20 implements it for Inkling on the model's
/// own buffers; the testkit's tiny targets implement it on uploaded tables.
pub trait DraftTargetGpu<B: Backend>: DraftTarget {
    /// Block input rows into `out` (BF16 `[ids.len()][hidden]`): the target's input embedding of `ids`, the same bytes
    /// as [`DraftTarget::embed`]. The default computes them on the host and writes them now (before `batch` runs).
    fn embed_gpu(
        &self,
        ops: &Ops<B>,
        batch: &mut B::Batch,
        ids: &[u32],
        out: &View<B>,
    ) -> Result<(), OpsError> {
        let _ = batch;
        let h = self.facts().hidden;
        if out.elem != Elem::BF16 || out.len != (ids.len() * h) as u64 {
            return Err(OpsError::ViewMismatch {
                what: "embed out",
                detail: format!(
                    "{:?} × {}, want BF16 × {}",
                    out.elem,
                    out.len,
                    ids.len() * h
                ),
            });
        }
        let rows = self.embed(ids);
        ops.backend().write(
            &out.buf,
            out.offset,
            &gpu_rt::elem::host::encode_f32(Elem::BF16, &rows),
        )?;
        Ok(())
    }

    /// The head over `rows` (BF16 `[n][hidden]`) into `logits` (FP32 `[n][valid_vocab]`), no cap: the same bytes as
    /// [`DraftTarget::head_logits`].
    fn head_gpu(
        &self,
        ops: &Ops<B>,
        batch: &mut B::Batch,
        rows: &View<B>,
        n: u32,
        logits: &View<B>,
    ) -> Result<(), OpsError>;

    /// Row pitch (in elements) written by [`Self::head_gpu_strided`]. Defaults to `valid_vocab`.
    fn head_stride(&self) -> usize {
        self.facts().valid_vocab
    }

    /// Strided head readout into `logits` (`FP32 [n][self.head_stride()]`, where columns `0..valid_vocab` hold the
    /// unpadded logits). Overridden by targets with padded heads (`head_out > valid_vocab`) so readout avoids an
    /// intermediate `slice_cols` copy.
    fn head_gpu_strided(
        &self,
        ops: &Ops<B>,
        batch: &mut B::Batch,
        rows: &View<B>,
        n: u32,
        logits: &View<B>,
    ) -> Result<(), OpsError> {
        self.head_gpu(ops, batch, rows, n, logits)
    }

    /// Optional hot-vocab size (`Some(hot_n)` when a quantized hot draft head is attached).
    fn hot_vocab_len(&self) -> Option<usize> {
        None
    }

    /// Optional `U32 [hot_n]` device table mapping local index `0..hot_n` back to original `vocab_id`.
    fn hot_vocab_ids(&self) -> Option<&View<B>> {
        None
    }

    /// Optional quantized hot-vocab draft head readout into `logits` (`FP32 [n][hot_vocab_len]`).
    fn head_hot_gpu(
        &self,
        _ops: &Ops<B>,
        _batch: &mut B::Batch,
        _rows: &View<B>,
        _n: u32,
        _logits: &View<B>,
    ) -> Result<(), OpsError> {
        Err(OpsError::Shape("hot draft head not available".into()))
    }
}

/// Optional pre-built hot-vocab draft head attached to [`crate::GpuDrafter`] when the target
/// wrapper itself does not hold one (e.g. per-round `InklingDraftTarget::from_drafter_cfg`).
pub trait HotHead<B: Backend>: Send + Sync {
    fn hot_vocab_len(&self) -> usize;
    fn hot_vocab_ids(&self) -> &View<B>;
    fn head_hot_gpu(
        &self,
        kit: &crate::kernels::Kit<B>,
        batch: &mut B::Batch,
        rows: &View<B>,
        n: u32,
        logits: &View<B>,
    ) -> Result<(), OpsError>;
    fn warm_pipelines(&self, kit: &crate::kernels::Kit<B>) -> Result<(), OpsError>;
}
