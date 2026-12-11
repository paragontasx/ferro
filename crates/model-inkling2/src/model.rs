//! The Inkling 2 text model on the GPU: load from a [`WeightSource`], per-slot state, a
//! decode step of 1–16 rows (tentative until [`Model::commit`]), a prefill chunk of up to 4,096 rows.
//!
//! ```text
//! x = norm_w(embed[id], embed_norm)        ← image rows replace x here, `Input::patches`
//! the 48 visits (`looprun`)                ← taps read the stream entering a visit, `TapSink`
//! out = norm_w(depth(blocks, rms(x), output_query), norm)          (tap id 48 reads `out`)
//! logits = tanh(unembed(out) / 30) · 30, first `unpadded_vocab`
//! ```
//!
//! Decode and verify rows use the decode kernels, prefill uses the prefill kernels; a row's
//! bytes do not depend on the other rows or the row count within a phase; a row's K/V are in the store before any
//! row reads them. Rows of one step are consecutive positions of one request.

use std::sync::Arc;

use gpu_rt::{Arg, Backend, BufKind, Elem, View};
use model_common::source::{PLAIN, WeightSource};
use model_common::{Cx, Linear, ModelError, Phase, Result, Uploader};

use crate::attend::{MAX_BATCH_DECODE_ROWS, MAX_DECODE_ROWS, MAX_PREFILL_ROWS};
use crate::gpu::{K, Kit, count};
use crate::layer::{Bank, Fwd, Layer, RMS_EPS, SlotSlice, Stream, TailTrim};
use crate::looprun::{self, LoopBufs, TapSink, Visit};
use crate::small;
use crate::state::{Open, Slot, VocabTailStats, store_spec};
use crate::tree::{TreeRun, VerifyTree};
use crate::twin::TextConfig;

const SOFTCAP_CUT: K = K {
    name: "ik_softcap_cut",
    header: "",
    body: include_str!("../msl/softcap_cut.metal"),
    inputs: &["x", "V", "keep", "cap"],
    outputs: &["out"],
};

/// Which rows' logits a prefill returns (a decode step returns every row's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Logits {
    None,
    /// The last row only (the head runs on one row).
    Last,
    All,
}

/// Head projection and readout options for Inkling 2 decode/verify steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadoutOpts {
    /// When `true` (ONLY valid on pure greedy argmax-only calls with `temp == 0`,
    /// `logprobs == false`, and no raw softcapped logit dump), skips `tanh` softcapping
    /// (`cap = 0.0`) while keeping exact `Elem::F32` logits and running lightweight `ops.argmax`
    /// (strictly preserving 0-ULP greedy argmax; `topk` and `stats` are omitted).
    pub skip_softcap: bool,
    /// Requested output element type for the logits buffer (`Elem::F32` default; `Elem::F16`
    /// allowed ONLY on sampled verify rounds with `rows >= 8`, `!skip_softcap`, and a head
    /// supporting fused softcap (`Linear::Zipf` or prerotated `Linear::Hrnax(Tier::T8)`)).
    /// Always falls back to `Elem::F32` when `skip_softcap` is true, `rows < 8`, or unsupported.
    pub logits_elem: Elem,
}

impl Default for ReadoutOpts {
    fn default() -> Self {
        Self {
            skip_softcap: false,
            logits_elem: Elem::F32,
        }
    }
}

impl ReadoutOpts {
    /// Exact FP32 softcapped logits (default; 100% backwards-compatible).
    pub const fn f32_softcap() -> Self {
        Self {
            skip_softcap: false,
            logits_elem: Elem::F32,
        }
    }

    /// Pure greedy argmax-only readout (`Elem::F32` exact, `cap = 0.0` skips `tanh` + `ops.argmax`).
    pub const fn greedy_no_softcap() -> Self {
        Self {
            skip_softcap: true,
            logits_elem: Elem::F32,
        }
    }

    /// Sampled verify readout (requests `Elem::F16` softcapped logits directly into
    /// `ops.topk_vocab_with_stats(F16)` when `rows >= 8` on Zipf/T8 heads; stays `F32` otherwise).
    pub const fn sampled_verify() -> Self {
        Self {
            skip_softcap: false,
            logits_elem: Elem::F16,
        }
    }
}

/// Load-time choices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelOpts {
    /// K/V type of the store: BF16 (`kv 16`), F32 (`kv 32`, default on N1 packs), or U8 = the
    /// 8-bit store of the full visits (`kv 8`, [`crate::store8`], T17b).
    pub kv: Elem,
    /// Activation precision for exact BF16 attention linears and native NVFP4/MXFP8 routed
    /// experts: `F16` (legacy Q1/N0 default) or `F32` (Option A default on N1 packs).
    pub act: Elem,
}

impl Default for ModelOpts {
    fn default() -> Self {
        ModelOpts {
            kv: Elem::BF16,
            act: Elem::F16,
        }
    }
}

impl ModelOpts {
    /// Default precision for an admitted HR-NAX pack:
    /// - N1 packs (any `attn_tiers` entry is `AttnTier::Bf16`): Option A (`F32` KV, `F32` acts).
    /// - `hrnax-v4` Speed packs (non-BF16 attention): native `F16` KV and `F16` acts.
    /// - Legacy `hrnax-v1` / `v3` packs (all T8 attention): `BF16` KV, `F16` acts.
    pub fn default_for_pack(pack: &hrnax_format::HrnaxPack) -> Self {
        let Some(c) = pack.config() else {
            return ModelOpts::default();
        };
        if c.attn_tiers.contains(&hrnax_format::AttnTier::Bf16) {
            ModelOpts {
                kv: Elem::F32,
                act: Elem::F32,
            }
        } else if c.format_version == 4 {
            ModelOpts {
                kv: Elem::F16,
                act: Elem::F16,
            }
        } else {
            ModelOpts::default()
        }
    }
}

/// Rows that replace embedded rows after `embed_norm` (§8: image rows). SEAM for T14/T15.
pub struct RowPatch<'a, B: Backend> {
    /// First row of the chunk replaced.
    pub at: u32,
    /// F32 `[k][hidden]`: replaces rows `at .. at + k`.
    pub rows: &'a View<B>,
}

/// What one forward reads: token ids (every row has one; at an image row it is the placeholder) and the rows that
/// replace embeddings.
pub struct Input<'a, B: Backend> {
    pub ids: &'a [u32],
    pub patches: &'a [RowPatch<'a, B>],
}

impl<'a, B: Backend> Input<'a, B> {
    /// Text only.
    pub fn text(ids: &'a [u32]) -> Self {
        Input { ids, patches: &[] }
    }
}

/// Copies the stream at the taps the drafter reads (SGLang's capture ids, §3.3): id `i < visits` = the stream entering
/// visit `i`, id `visits` = the output after the final norm. `out` F32 `[ids.len()][keep_rows][hidden]`, slot `j` for
/// `ids[j]`. SEAM for T20.
pub struct Taps<'a, B: Backend> {
    pub ids: &'a [u32],
    pub out: &'a View<B>,
    pub(crate) nd: u64,
    pub(crate) keep_rows: Option<u32>,
}

impl<'a, B: Backend> Taps<'a, B> {
    pub fn new(ids: &'a [u32], out: &'a View<B>) -> Self {
        Taps {
            ids,
            out,
            nd: 0,
            keep_rows: None,
        }
    }

    /// Capture only the last `keep_rows` rows of `x` into `out` (`[ids.len()][keep_rows][hidden]`).
    pub fn tail(ids: &'a [u32], out: &'a View<B>, keep_rows: u32) -> Self {
        Taps {
            ids,
            out,
            nd: 0,
            keep_rows: Some(keep_rows),
        }
    }

    fn put(&self, ops: &ops::Ops<B>, batch: &mut B::Batch, id: u32, x: &View<B>) -> Result<()> {
        let src = if self.nd < x.len {
            x.slice(x.len - self.nd, self.nd)
        } else {
            x.clone()
        };
        for (j, _) in self.ids.iter().enumerate().filter(|(_, i)| **i == id) {
            ops.copy(batch, &src, &self.out.slice(j as u64 * self.nd, self.nd))?;
        }
        Ok(())
    }
}

struct TapAdapter<'t, 'a, B: Backend> {
    taps: &'t Taps<'a, B>,
    ops: Arc<ops::Ops<B>>,
}

impl<B: Backend> TapSink<B> for TapAdapter<'_, '_, B> {
    fn tap(&mut self, batch: &mut B::Batch, v: usize, x: &View<B>) -> Result<()> {
        self.taps.put(&self.ops, batch, v as u32, x)
    }
}

struct BatchTapAdapter<'t, 'a, B: Backend> {
    slots: Vec<(Option<&'t Taps<'a, B>>, u32, u32)>,
    d: u32,
    ops: Arc<ops::Ops<B>>,
}

impl<B: Backend> TapSink<B> for BatchTapAdapter<'_, '_, B> {
    fn tap(&mut self, batch: &mut B::Batch, v: usize, x: &View<B>) -> Result<()> {
        let d = u64::from(self.d);
        for &(tap_opt, row_off, rows) in &self.slots {
            if let Some(t) = tap_opt {
                let xs = x.slice(u64::from(row_off) * d, u64::from(rows) * d);
                t.put(&self.ops, batch, v as u32, &xs)?;
            }
        }
        Ok(())
    }
}

/// One slot's inputs to a batched multi-slot decode/verify forward
/// (`ids.len() <= MAX_DECODE_ROWS`, `Σ ids.len() <= MAX_BATCH_DECODE_ROWS`).
pub struct BatchSlotIn<'a, 't, B: Backend> {
    pub slot: &'a mut Slot<B>,
    pub ids: &'a [u32],
    pub tree: Option<&'a VerifyTree>,
    pub taps: Option<&'a Taps<'t, B>>,
}

/// Output tuple of one slot inside a batched multi-slot decode/verify forward: `(logits, argmax, topk, k_per_row)`.
pub type DecodeOut<B> = (View<B>, Vec<u32>, Vec<(u32, f32)>, u32);

/// Full decode/verify output of one slot including GPU top-k pairs and full-vocab tail stats.
pub struct DecodeTopkOut<B: Backend> {
    pub logits: View<B>,
    pub argmax: Vec<u32>,
    pub topk: Vec<(u32, f32)>,
    pub topk_k: u32,
    pub stats: Vec<VocabTailStats>,
}

impl<B: Backend> DecodeTopkOut<B> {
    pub(crate) fn into_legacy(self) -> DecodeOut<B> {
        (self.logits, self.argmax, self.topk, self.topk_k)
    }
}

pub struct Model<B: Backend> {
    pub cfg: TextConfig,
    pub cx: Cx<B>,
    pub kit: Kit<B>,
    pub opts: ModelOpts,
    /// `[vocab][hidden]` as stored.
    pub embed: View<B>,
    pub embed_norm: View<B>,
    pub norm: View<B>,
    /// `hidden → head_out` (the padded vocabulary: 201,088 on the pack).
    pub head: Linear<B>,
    pub head_out: u32,
    /// F32 `[1][hidden]`.
    pub output_query: View<B>,
    pub layers: Vec<Layer<B>>,
    pub visits: Vec<Visit>,
}

impl<B: Backend> Model<B> {
    /// Loads the text model of `cfg` from `src` under the checkpoint names (`model.llm.*`): plain
    /// fixtures, a toy HR-NAX pack, or the real pack through [`crate::pack::HrnaxPackSource`].
    pub fn load(
        cfg: TextConfig,
        src: &dyn WeightSource,
        cx: Cx<B>,
        opts: ModelOpts,
    ) -> Result<Self> {
        if !matches!(opts.act, Elem::F16 | Elem::F32) {
            return Err(ModelError::Unsupported {
                name: "act".into(),
                why: format!(
                    "unsupported activation dtype {:?} (want F16 or F32)",
                    opts.act
                ),
            });
        }
        let up = Uploader::new(Arc::clone(cx.backend()));
        let kit = Kit::with_mk(Arc::clone(&cx.ops), Arc::clone(&cx.mk));
        let d = cfg.hidden as u64;
        let vocab = cfg.vocab as u32;
        let embed = up.plain(src, "model.llm.embed.weight", PLAIN, &[u64::from(vocab), d])?;
        let embed_norm = up.plain(src, "model.llm.embed_norm.weight", PLAIN, &[d])?;
        let norm = up.plain(src, "model.llm.norm.weight", PLAIN, &[d])?;
        let head_out = vocab;
        let head = Linear::load_head(src, &up, "model.llm.unembed", d as u32, head_out)?;
        let f32v = |name: &str, shape: &[u64]| Uploader::<B>::host_f32(src, name, PLAIN, shape);
        let enc = |v: &[f32]| up.bytes(Elem::F32, &gpu_rt::elem::host::encode_f32(Elem::F32, v));
        let output_query = enc(&f32v("model.llm.attn_res.output_query", &[d])?)?;
        let ncore = cfg.core_end - cfg.core_start;
        let q = f32v(
            "model.llm.middle_cycle_cross_pass_queries",
            &[2 * ncore as u64, d],
        )?;
        let kv = f32v(
            "model.llm.middle_cycle_cross_pass_kv_queries",
            &[2 * ncore as u64, d],
        )?;
        let row = |v: &[f32], i: usize| v[i * d as usize..(i + 1) * d as usize].to_vec();
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            // Checkpoint rows `[query, mlp]` and `[key, value]` per looped layer; the forward reads [q, k, v, mlp].
            let mq = cfg.in_core(l).then(|| {
                let i = l - cfg.core_start;
                [
                    row(&q, 2 * i),
                    row(&kv, 2 * i),
                    row(&kv, 2 * i + 1),
                    row(&q, 2 * i + 1),
                ]
            });
            layers.push(Layer::load(&cfg, src, &up, &cx, l, mq, opts.act)?);
        }
        let visits = looprun::schedule(&cfg);
        Ok(Model {
            cfg,
            cx,
            kit,
            opts,
            embed,
            embed_norm,
            norm,
            head,
            head_out,
            output_query,
            layers,
            visits,
        })
    }

    /// A slot of `capacity` tokens, every state zero.
    pub fn new_slot(&self, capacity: u32) -> Result<Slot<B>> {
        Slot::new(
            self.cx.backend().as_ref(),
            store_spec(&self.cfg, capacity, self.opts.kv)?,
        )
    }

    /// Back to an empty context (a fresh, zeroed store of the same shape).
    pub fn reset(&self, slot: &mut Slot<B>) -> Result<()> {
        *slot = Slot::new(self.cx.backend().as_ref(), slot.store.spec().clone())?;
        Ok(())
    }

    /// A decode step of `ids.len()` (1–8) consecutive rows at positions `slot.len() ..`. Their K/V and conv inputs
    /// are tentative until [`Model::commit`]; returns F32 logits `[rows][unpadded_vocab]`.
    pub fn step(
        &self,
        slot: &mut Slot<B>,
        input: &Input<'_, B>,
        taps: Option<&Taps<'_, B>>,
    ) -> Result<View<B>> {
        let n = input.ids.len() as u32;
        if !(1..=MAX_DECODE_ROWS).contains(&n) {
            return Err(ModelError::Shape(format!(
                "a decode step of {n} rows (1..={MAX_DECODE_ROWS})"
            )));
        }
        let (out, _, _, _, _) = self.forward(
            slot,
            input,
            Phase::Decode,
            Logits::All,
            taps,
            None,
            false,
            false,
            false,
            ReadoutOpts::default(),
        )?;
        slot.open = Open::Step(n);
        Ok(out.expect("a step returns logits"))
    }

    /// [`Model::step`] that reuses `slot`'s decode logits buffer (zero per-step Metal allocations; valid until the
    /// next decode/verify forward on `slot`) and computes GPU argmax of all `rows` in the same command buffer,
    /// avoiding up to 16 extra GPU round-trips during greedy speculative verification.
    pub fn step_with_argmax(
        &self,
        slot: &mut Slot<B>,
        input: &Input<'_, B>,
        taps: Option<&Taps<'_, B>>,
    ) -> Result<(View<B>, Vec<u32>)> {
        self.step_tree_with_argmax(slot, input, None, taps)
    }

    /// Tentative decode step over a `1..=16`-row [`VerifyTree`] (`None` or a linear chain takes the chain fast path).
    /// Bit-identical (0 ULP) per tree row to 1-token-at-a-time decode (T21 F4).
    pub fn step_tree_with_argmax(
        &self,
        slot: &mut Slot<B>,
        input: &Input<'_, B>,
        tree: Option<&VerifyTree>,
        taps: Option<&Taps<'_, B>>,
    ) -> Result<(View<B>, Vec<u32>)> {
        let out = self.step_tree_with_topk_stats(slot, input, tree, taps)?;
        Ok((out.logits, out.argmax))
    }

    /// Like [`Self::step_tree_with_argmax`], also returning precomputed GPU top-k `(id, logit)` pairs (`k_per_row <= 64`)
    /// per row from the same verify command buffer so sampled verification avoids full-vocab FP32 host readback.
    #[allow(clippy::type_complexity)]
    pub fn step_tree_with_topk(
        &self,
        slot: &mut Slot<B>,
        input: &Input<'_, B>,
        tree: Option<&VerifyTree>,
        taps: Option<&Taps<'_, B>>,
    ) -> Result<(View<B>, Vec<u32>, Vec<(u32, f32)>, u32)> {
        self.step_tree_with_topk_stats(slot, input, tree, taps)
            .map(DecodeTopkOut::into_legacy)
    }

    /// Like [`Self::step_tree_with_topk`], also returning per-row full-vocab [`VocabTailStats`].
    pub fn step_tree_with_topk_stats(
        &self,
        slot: &mut Slot<B>,
        input: &Input<'_, B>,
        tree: Option<&VerifyTree>,
        taps: Option<&Taps<'_, B>>,
    ) -> Result<DecodeTopkOut<B>> {
        self.step_tree_with_readout(slot, input, tree, taps, ReadoutOpts::default())
    }

    /// Tentative decode/tree verify step with explicit [`ReadoutOpts`]:
    /// - [`ReadoutOpts::f32_softcap()`]: exact FP32 softcapped logits + top-64 + tail stats.
    /// - [`ReadoutOpts::greedy_no_softcap()`]: exact FP32 un-softcapped logits (`cap = 0.0`) +
    ///   fast `ops.argmax` (pure greedy only; `topk` and `stats` are empty).
    /// - [`ReadoutOpts::sampled_verify()`]: FP16 softcapped logits (`M >= 8` on Zipf/T8 heads)
    ///   directly into `ops.topk_vocab_with_stats(F16)`, falling back to FP32 otherwise.
    pub fn step_tree_with_readout(
        &self,
        slot: &mut Slot<B>,
        input: &Input<'_, B>,
        tree: Option<&VerifyTree>,
        taps: Option<&Taps<'_, B>>,
        readout: ReadoutOpts,
    ) -> Result<DecodeTopkOut<B>> {
        let n = input.ids.len() as u32;
        if !(1..=MAX_DECODE_ROWS).contains(&n) {
            return Err(ModelError::Shape(format!(
                "a decode step of {n} rows (1..={MAX_DECODE_ROWS})"
            )));
        }
        if let Some(tr) = tree
            && tr.rows != n
        {
            return Err(ModelError::Shape(format!(
                "tree has {} rows, input has {n}",
                tr.rows
            )));
        }
        let active_tree = tree.filter(|tr| !tr.is_chain());
        let (out, argmax, topk, topk_k, stats) = self.forward(
            slot,
            input,
            Phase::Decode,
            Logits::All,
            taps,
            active_tree,
            false,
            true,
            true,
            readout,
        )?;
        slot.open = Open::Step(n);
        Ok(DecodeTopkOut {
            logits: out.expect("a step returns logits"),
            argmax,
            topk,
            topk_k,
            stats,
        })
    }

    /// Keeps the first `keep` rows of the open step (the drafter's `a + 1`; 0 drops them all) and closes it.
    pub fn commit(&self, slot: &mut Slot<B>, keep: u32) -> Result<()> {
        self.commit_with(slot, keep, |_| Ok(()))
    }

    /// [`Model::commit`] with extra read-only / ring-append work encoded into the same command buffer
    ///.
    pub fn commit_with<F>(&self, slot: &mut Slot<B>, keep: u32, extra: F) -> Result<()>
    where
        F: FnOnce(&mut B::Batch) -> Result<()>,
    {
        let ticket = self.commit_with_async(slot, keep, extra)?;
        if let Err(e) = self.cx.backend().wait(ticket) {
            slot.failed = true;
            return Err(e.into());
        }
        Ok(())
    }

    /// Like [`Model::commit_with`], but submits the command buffer asynchronously and returns its [`Backend::Ticket`]
    /// so the caller can overlap commit + drafter ring append with CPU work and next-round encoding (T21).
    pub fn commit_with_async<F>(&self, slot: &mut Slot<B>, keep: u32, extra: F) -> Result<B::Ticket>
    where
        F: FnOnce(&mut B::Batch) -> Result<()>,
    {
        slot.usable()?;
        let Open::Step(n) = slot.open else {
            return Err(ModelError::Request("commit with no open step".into()));
        };
        if keep > n {
            return Err(ModelError::Request(format!(
                "commit {keep} rows of a step of {n}"
            )));
        }
        let b = self.cx.backend();
        let mut batch = b.begin();
        let r = slot
            .store
            .commit(&self.kit, &mut batch, keep)
            .map_err(ModelError::from)
            .and_then(|()| extra(&mut batch));
        slot.open = Open::Idle;
        if let Err(e) = r {
            slot.failed = true;
            return Err(e);
        }
        Ok(b.commit(batch))
    }

    /// Commits a topological accepted tree `path` asynchronously (compacting K/V when non-contiguous, advancing all
    /// conv tails along `path`, and passing the uploaded `path_view` to `extra` for tap packing + ring append, T21 F4).
    pub fn commit_path_with_async<F>(
        &self,
        slot: &mut Slot<B>,
        path: &[u32],
        extra: F,
    ) -> Result<B::Ticket>
    where
        F: FnOnce(&mut B::Batch, &View<B>) -> Result<()>,
    {
        slot.usable()?;
        let Open::Step(n) = slot.open else {
            return Err(ModelError::Request("commit_path with no open step".into()));
        };
        if path.len() as u32 > n {
            return Err(ModelError::Request(format!(
                "commit_path {} rows of a step of {n}",
                path.len()
            )));
        }
        let b = self.cx.backend();
        let d = self.cfg.hidden as u32;
        let keep_vocab = self.cfg.unpadded_vocab as u32;
        let path_view = {
            let db = slot.ensure_decode_bufs(b.as_ref(), d, keep_vocab, 1)?;
            db.tree.upload_path(b.as_ref(), path)?
        };
        let mut batch = b.begin();
        let r = slot
            .store
            .commit_path(&self.kit, &mut batch, path, &path_view)
            .map_err(ModelError::from)
            .and_then(|()| extra(&mut batch, &path_view));
        slot.open = Open::Idle;
        if let Err(e) = r {
            slot.failed = true;
            return Err(e);
        }
        Ok(b.commit(batch))
    }

    /// Commits accepted chain or tree paths across multiple slots in **one** GPU command buffer,
    /// invoking `after(&mut batch, &path_views)` before submitting so the caller can pack taps and
    /// run a single batched [`dflash::GpuDrafter::append_batch`] in the same command buffer.
    ///
    /// Each `(slot, path)` entry may be a contiguous chain (`0..keep`, including `&[]` for
    /// `keep == 0`) or a non-contiguous topological tree path (`path[d] >= d`). `path_views[i]` is
    /// `Some(view)` when `path` is non-contiguous (uploaded to `slot`'s tree path buffer) and
    /// `None` when `path` is contiguous. Validates every slot and path up front before mutating any
    /// state or encoding GPU work; returns `Ok(None)` when `items` is empty.
    pub fn commit_paths_batch_with_async<F>(
        &self,
        items: &mut [(&mut Slot<B>, &[u32])],
        after: F,
    ) -> Result<Option<B::Ticket>>
    where
        F: FnOnce(&mut B::Batch, &[Option<View<B>>]) -> Result<()>,
    {
        if items.is_empty() {
            return Ok(None);
        }
        for (slot, path) in items.iter() {
            slot.usable()?;
            let Open::Step(n) = slot.open else {
                return Err(ModelError::Request(
                    "commit_paths_batch with no open step".into(),
                ));
            };
            let keep = path.len() as u32;
            if keep > n {
                return Err(ModelError::Request(format!(
                    "commit_paths_batch {keep} rows of a step of {n}"
                )));
            }
            for (d, &r) in path.iter().enumerate() {
                if r < d as u32 || r >= n {
                    return Err(ModelError::Request(format!(
                        "commit_paths_batch invalid entry path[{d}] = {r} (rows {n})"
                    )));
                }
            }
        }

        let b = self.cx.backend();
        let d = self.cfg.hidden as u32;
        let keep_vocab = self.cfg.unpadded_vocab as u32;
        let mut path_views: Vec<Option<View<B>>> = Vec::with_capacity(items.len());
        for (slot, path) in items.iter_mut() {
            let contiguous = path.iter().enumerate().all(|(idx, &r)| r == idx as u32);
            if contiguous {
                path_views.push(None);
            } else {
                let db = slot.ensure_decode_bufs(b.as_ref(), d, keep_vocab, 1)?;
                let pv = db.tree.upload_path(b.as_ref(), path)?;
                path_views.push(Some(pv));
            }
        }

        let mut batch = b.begin();
        let mut res: Result<()> = Ok(());
        for ((slot, path), pv_opt) in items.iter_mut().zip(path_views.iter()) {
            let r = match pv_opt {
                None => slot
                    .store
                    .commit(&self.kit, &mut batch, path.len() as u32)
                    .map_err(ModelError::from),
                Some(pv) => slot
                    .store
                    .commit_path(&self.kit, &mut batch, path, pv)
                    .map_err(ModelError::from),
            };
            slot.open = Open::Idle;
            if let Err(e) = r {
                slot.failed = true;
                res = Err(e);
                break;
            }
        }
        if res.is_ok() {
            res = after(&mut batch, &path_views);
        }
        if let Err(e) = res {
            for (slot, _) in items.iter_mut() {
                slot.open = Open::Idle;
                slot.failed = true;
            }
            return Err(e);
        }
        Ok(Some(b.commit(batch)))
    }

    /// [`Model::step`] and [`Model::commit`] of every row in one command buffer: plain decode (T21).
    pub fn decode(&self, slot: &mut Slot<B>, ids: &[u32]) -> Result<View<B>> {
        let n = ids.len() as u32;
        if !(1..=MAX_DECODE_ROWS).contains(&n) {
            return Err(ModelError::Shape(format!(
                "a decode step of {n} rows (1..={MAX_DECODE_ROWS})"
            )));
        }
        let (out, _, _, _, _) = self.forward(
            slot,
            &Input::text(ids),
            Phase::Decode,
            Logits::All,
            None,
            None,
            true,
            false,
            false,
            ReadoutOpts::default(),
        )?;
        Ok(out.expect("a decode returns logits"))
    }

    /// Like [`Model::decode`], but reuses `slot`'s decode logits buffer (zero Metal allocations; valid until the next
    /// forward on `slot`) and computes GPU argmax in the same command buffer (1 GPU wait total for plain greedy decode).
    pub fn decode_with_argmax(
        &self,
        slot: &mut Slot<B>,
        ids: &[u32],
    ) -> Result<(View<B>, Vec<u32>)> {
        let out = self.decode_with_topk_stats(slot, ids)?;
        Ok((out.logits, out.argmax))
    }

    /// Auto-committed decode step returning logits plus precomputed GPU argmax and top-k `(id, logit)` pairs per row.
    #[allow(clippy::type_complexity)]
    pub fn decode_with_topk(
        &self,
        slot: &mut Slot<B>,
        ids: &[u32],
    ) -> Result<(View<B>, Vec<u32>, Vec<(u32, f32)>, u32)> {
        self.decode_with_topk_stats(slot, ids)
            .map(DecodeTopkOut::into_legacy)
    }

    /// Auto-committed decode step returning logits plus precomputed GPU argmax, top-k pairs, and full-vocab [`VocabTailStats`].
    pub fn decode_with_topk_stats(
        &self,
        slot: &mut Slot<B>,
        ids: &[u32],
    ) -> Result<DecodeTopkOut<B>> {
        self.decode_with_readout(slot, ids, ReadoutOpts::default())
    }

    /// Auto-committed decode step with explicit [`ReadoutOpts`].
    pub fn decode_with_readout(
        &self,
        slot: &mut Slot<B>,
        ids: &[u32],
        readout: ReadoutOpts,
    ) -> Result<DecodeTopkOut<B>> {
        let n = ids.len() as u32;
        if !(1..=MAX_DECODE_ROWS).contains(&n) {
            return Err(ModelError::Shape(format!(
                "a decode step of {n} rows (1..={MAX_DECODE_ROWS})"
            )));
        }
        let (out, argmax, topk, topk_k, stats) = self.forward(
            slot,
            &Input::text(ids),
            Phase::Decode,
            Logits::All,
            None,
            None,
            true,
            true,
            true,
            readout,
        )?;
        Ok(DecodeTopkOut {
            logits: out.expect("a decode returns logits"),
            argmax,
            topk,
            topk_k,
            stats,
        })
    }

    /// Batched tentative decode/tree verification across **two** active slots in one `1..=64`-row GPU forward
    /// (`ids_a.len(), ids_b.len() <= MAX_DECODE_ROWS` and `Σ <= MAX_BATCH_DECODE_ROWS`),
    /// delegating to [`Self::step_trees_batch_with_topk`].
    #[allow(clippy::too_many_arguments)]
    pub fn step_trees_pair_with_topk(
        &self,
        slot_a: &mut Slot<B>,
        ids_a: &[u32],
        tree_a: Option<&VerifyTree>,
        taps_a: Option<&Taps<'_, B>>,
        slot_b: &mut Slot<B>,
        ids_b: &[u32],
        tree_b: Option<&VerifyTree>,
        taps_b: Option<&Taps<'_, B>>,
    ) -> Result<(DecodeOut<B>, DecodeOut<B>)> {
        let mut items = [
            BatchSlotIn {
                slot: slot_a,
                ids: ids_a,
                tree: tree_a,
                taps: taps_a,
            },
            BatchSlotIn {
                slot: slot_b,
                ids: ids_b,
                tree: tree_b,
                taps: taps_b,
            },
        ];
        let mut outs = self.forward_batch(&mut items, false, ReadoutOpts::default())?;
        let out_b = outs.pop().expect("2 outputs").into_legacy();
        let out_a = outs.pop().expect("2 outputs").into_legacy();
        Ok((out_a, out_b))
    }

    /// Auto-committed 2-slot plain decode forward (`ids_a.len(), ids_b.len() <= MAX_DECODE_ROWS` and
    /// `Σ <= MAX_BATCH_DECODE_ROWS`), delegating to [`Self::decode_pair_with_topk_stats`].
    pub fn decode_pair_with_topk(
        &self,
        slot_a: &mut Slot<B>,
        ids_a: &[u32],
        slot_b: &mut Slot<B>,
        ids_b: &[u32],
    ) -> Result<(DecodeOut<B>, DecodeOut<B>)> {
        let (a, b) = self.decode_pair_with_topk_stats(slot_a, ids_a, slot_b, ids_b)?;
        Ok((a.into_legacy(), b.into_legacy()))
    }

    /// Auto-committed 2-slot plain decode forward returning full-vocab [`VocabTailStats`] per slot.
    pub fn decode_pair_with_topk_stats(
        &self,
        slot_a: &mut Slot<B>,
        ids_a: &[u32],
        slot_b: &mut Slot<B>,
        ids_b: &[u32],
    ) -> Result<(DecodeTopkOut<B>, DecodeTopkOut<B>)> {
        let mut items = [
            BatchSlotIn {
                slot: slot_a,
                ids: ids_a,
                tree: None,
                taps: None,
            },
            BatchSlotIn {
                slot: slot_b,
                ids: ids_b,
                tree: None,
                taps: None,
            },
        ];
        let mut outs = self.forward_batch(&mut items, true, ReadoutOpts::default())?;
        let out_b = outs.pop().expect("2 outputs");
        let out_a = outs.pop().expect("2 outputs");
        Ok((out_a, out_b))
    }

    /// Batched tentative decode/verify forward across `N >= 1` slots (`ids.len() <= MAX_DECODE_ROWS`
    /// per slot and `Σ ids.len() <= MAX_BATCH_DECODE_ROWS`), sharing all 48 visits' weight reads +
    /// `lm_head` once while keeping KV/conv/tree state strictly isolated per slot.
    pub fn step_trees_batch_with_topk(
        &self,
        items: &mut [BatchSlotIn<'_, '_, B>],
    ) -> Result<Vec<DecodeOut<B>>> {
        Ok(self
            .step_trees_batch_with_topk_stats(items)?
            .into_iter()
            .map(DecodeTopkOut::into_legacy)
            .collect())
    }

    /// Like [`Self::step_trees_batch_with_topk`], also returning per-row [`VocabTailStats`].
    pub fn step_trees_batch_with_topk_stats(
        &self,
        items: &mut [BatchSlotIn<'_, '_, B>],
    ) -> Result<Vec<DecodeTopkOut<B>>> {
        self.forward_batch(items, false, ReadoutOpts::default())
    }

    /// Batched tentative decode/verify forward across `N >= 1` slots with explicit [`ReadoutOpts`].
    pub fn step_trees_batch_with_readout(
        &self,
        items: &mut [BatchSlotIn<'_, '_, B>],
        readout: ReadoutOpts,
    ) -> Result<Vec<DecodeTopkOut<B>>> {
        self.forward_batch(items, false, readout)
    }

    /// Auto-committed batched N-slot plain decode forward (`ids.len() <= MAX_DECODE_ROWS` per slot
    /// and `Σ ids.len() <= MAX_BATCH_DECODE_ROWS`), sharing one target weight read + `lm_head` across
    /// all `N` slots.
    pub fn decode_batch_with_topk(
        &self,
        items: &mut [BatchSlotIn<'_, '_, B>],
    ) -> Result<Vec<DecodeOut<B>>> {
        Ok(self
            .decode_batch_with_topk_stats(items)?
            .into_iter()
            .map(DecodeTopkOut::into_legacy)
            .collect())
    }

    /// Like [`Self::decode_batch_with_topk`], also returning per-row [`VocabTailStats`].
    pub fn decode_batch_with_topk_stats(
        &self,
        items: &mut [BatchSlotIn<'_, '_, B>],
    ) -> Result<Vec<DecodeTopkOut<B>>> {
        self.forward_batch(items, true, ReadoutOpts::default())
    }

    /// Auto-committed batched N-slot decode forward with explicit [`ReadoutOpts`].
    pub fn decode_batch_with_readout(
        &self,
        items: &mut [BatchSlotIn<'_, '_, B>],
        readout: ReadoutOpts,
    ) -> Result<Vec<DecodeTopkOut<B>>> {
        self.forward_batch(items, true, readout)
    }

    /// Resolves `(effective_cap, effective_logits_elem)` enforcing precision safety guards:
    /// - `skip_softcap == true`: ALWAYS `Elem::F32` (never F16/BF16 on greedy) and `cap = 0.0`.
    /// - `logits_elem == Elem::F16`: ONLY when `!skip_softcap && phase == Phase::Decode && rows >= 8 && !tracing`
    ///   and the head runs fused softcap (`Linear::Zipf` or prerotated `Linear::Hrnax(Tier::T8)`).
    fn resolve_head_readout(
        &self,
        readout: ReadoutOpts,
        rows: u32,
        phase: Phase,
        has_head_rot: bool,
    ) -> (f32, Elem) {
        if readout.skip_softcap {
            return (0.0, Elem::F32);
        }
        let cap = self.cfg.logit_cap as f32;
        let supports_f16 = match &self.head {
            Linear::Zipf(_) => true,
            Linear::Hrnax(h) => has_head_rot && h.tier == hrnax_format::Tier::T8,
            _ => false,
        };
        let elem = if readout.logits_elem == Elem::F16
            && phase == Phase::Decode
            && rows >= 8
            && !self.cx.tracing()
            && supports_f16
        {
            Elem::F16
        } else {
            Elem::F32
        };
        (cap, elem)
    }

    fn forward_batch(
        &self,
        items: &mut [BatchSlotIn<'_, '_, B>],
        auto_commit: bool,
        readout: ReadoutOpts,
    ) -> Result<Vec<DecodeTopkOut<B>>> {
        if items.is_empty() {
            return Err(ModelError::Shape("a batched decode step of 0 slots".into()));
        }
        let d = self.cfg.hidden as u32;
        let max_tap = self.visits.len() as u32;
        let mut n_tot = 0u32;
        for item in items.iter() {
            item.slot.usable()?;
            if item.slot.open != Open::Idle {
                return Err(ModelError::Request(
                    "a step is open: commit it before the next forward".into(),
                ));
            }
            let n_i = item.ids.len() as u32;
            if n_i == 0 || n_i > MAX_DECODE_ROWS {
                return Err(ModelError::Shape(format!(
                    "a batched decode step with a {n_i}-row slot (1..={MAX_DECODE_ROWS})"
                )));
            }
            n_tot = n_tot.saturating_add(n_i);
            if let Some(&bad) = item.ids.iter().find(|&&id| id as usize >= self.cfg.vocab) {
                return Err(ModelError::Shape(format!(
                    "token id {bad} ≥ vocab {}",
                    self.cfg.vocab
                )));
            }
            if let Some(tr) = item.tree
                && tr.rows != n_i
            {
                return Err(ModelError::Shape(format!(
                    "tree has {} rows, input has {n_i}",
                    tr.rows
                )));
            }
            if let Some(t) = item.taps {
                let nd_s = u64::from(n_i) * u64::from(d);
                if t.out.elem != Elem::F32
                    || t.out.len != t.ids.len() as u64 * nd_s
                    || t.ids.iter().any(|&i| i > max_tap)
                {
                    return Err(ModelError::Shape(format!(
                        "taps {:?} into {} {:?} values for {n_i} rows (ids ≤ {max_tap})",
                        t.ids, t.out.len, t.out.elem
                    )));
                }
            }
        }
        if n_tot == 0 || n_tot > MAX_BATCH_DECODE_ROWS {
            return Err(ModelError::Shape(format!(
                "a batched decode step of {n_tot} total rows across {} slots (1..={MAX_BATCH_DECODE_ROWS})",
                items.len()
            )));
        }

        let mut pos0s = Vec::with_capacity(items.len());
        for i in 0..items.len() {
            let n_i = items[i].ids.len() as u32;
            match items[i].slot.store.begin_step(n_i) {
                Ok(p) => pos0s.push(p),
                Err(e) => {
                    for prev in items[..i].iter_mut() {
                        prev.slot.open = Open::Step(prev.ids.len() as u32);
                        let _ = self.commit(prev.slot, 0);
                    }
                    return Err(e.into());
                }
            }
        }

        match self.forward_batch_inner(items, &pos0s, auto_commit, readout) {
            Ok(res) => {
                if !auto_commit {
                    for item in items.iter_mut() {
                        item.slot.open = Open::Step(item.ids.len() as u32);
                    }
                }
                Ok(res)
            }
            Err(e) => {
                for item in items.iter_mut() {
                    item.slot.failed = true;
                }
                Err(e)
            }
        }
    }

    fn forward_batch_inner(
        &self,
        items: &mut [BatchSlotIn<'_, '_, B>],
        pos0s: &[u32],
        auto_commit: bool,
        readout: ReadoutOpts,
    ) -> Result<Vec<DecodeTopkOut<B>>> {
        let cx = &self.cx;
        let ops = &cx.ops;
        let b = cx.backend();
        let n_slots = items.len();
        let d = self.cfg.hidden as u32;
        let nb_max = u64::from(ops::DEPTH_MAX_BLOCKS);
        let eps = self.cfg.eps as f32;
        let keep_vocab = self.cfg.unpadded_vocab as u32;
        let topk_k = keep_vocab.min(crate::state::DECODE_TOPK);

        let mut ids_all = [0u32; MAX_BATCH_DECODE_ROWS as usize];
        let mut row_offs = Vec::with_capacity(n_slots);
        let mut rows_per = Vec::with_capacity(n_slots);
        let mut n = 0u32;
        for item in items.iter() {
            let n_i = item.ids.len() as u32;
            row_offs.push(n);
            rows_per.push(n_i);
            ids_all[n as usize..(n + n_i) as usize].copy_from_slice(item.ids);
            n += n_i;
        }
        let nd = u64::from(n) * u64::from(d);
        let tk_len = u64::from(n) * u64::from(topk_k);
        let st_len = u64::from(n) * u64::from(ops::topk::TOPK_VOCAB_STATS_LEN);

        type UploadedTree<B> = (u32, u32, View<B>, View<B>, View<B>, View<B>, View<B>);
        let mut tvs: Vec<Option<UploadedTree<B>>> = Vec::with_capacity(n_slots);
        let mut logits_dsts: Vec<Option<View<B>>> = Vec::with_capacity(n_slots);

        let (idv, tau, mut s, mut lb, topk_views, logits_all) = {
            let active_0 = items[0].tree.filter(|tr| !tr.is_chain());
            let db_0 = items[0]
                .slot
                .ensure_decode_bufs(b.as_ref(), d, keep_vocab, n)?;
            let idv = db_0.idv.slice(0, u64::from(n));
            b.write(
                &idv.buf,
                idv.offset,
                &gpu_rt::elem::host::u32_bytes(&ids_all[..n as usize]),
            )?;
            let tv_0 = if let Some(tr) = active_0 {
                db_0.tree.upload_tree(b.as_ref(), tr)?;
                Some((
                    tr.max_depth,
                    tr.n_paths,
                    db_0.tree.depths.clone(),
                    db_0.tree.conv_src.clone(),
                    db_0.tree.leaf_masks.clone(),
                    db_0.tree.path_nodes.clone(),
                    db_0.tree.path_max_depth.clone(),
                ))
            } else {
                None
            };
            tvs.push(tv_0);
            logits_dsts.push(None);
            (
                idv,
                db_0.tau.slice(0, u64::from(n)),
                Stream {
                    x: db_0.x.slice(0, nd),
                    stack: db_0.stack.slice(0, nb_max * nd),
                    nb: 0,
                },
                LoopBufs {
                    xp: db_0.xp.slice(0, nd),
                    bank: Bank {
                        stack: db_0.bank_stack.slice(0, nb_max * nd),
                        nb: 0,
                        part: db_0.bank_part.slice(0, nd),
                        part_raw: false,
                    },
                },
                (topk_k > 0).then(|| {
                    (
                        db_0.topk_ids.slice(0, tk_len),
                        db_0.topk_vals.slice(0, tk_len),
                        db_0.topk_stats.slice(0, st_len),
                    )
                }),
                db_0.logits.slice(0, u64::from(n) * u64::from(keep_vocab)),
            )
        };

        for i in 1..n_slots {
            let n_i = rows_per[i];
            let active_i = items[i].tree.filter(|tr| !tr.is_chain());
            let db_i = items[i]
                .slot
                .ensure_decode_bufs(b.as_ref(), d, keep_vocab, n_i)?;
            let tv_i = if let Some(tr) = active_i {
                db_i.tree.upload_tree(b.as_ref(), tr)?;
                Some((
                    tr.max_depth,
                    tr.n_paths,
                    db_i.tree.depths.clone(),
                    db_i.tree.conv_src.clone(),
                    db_i.tree.leaf_masks.clone(),
                    db_i.tree.path_nodes.clone(),
                    db_i.tree.path_max_depth.clone(),
                ))
            } else {
                None
            };
            tvs.push(tv_i);
            logits_dsts.push(Some(
                db_i.logits.slice(0, u64::from(n_i) * u64::from(keep_vocab)),
            ));
        }

        let mut early_tickets = Vec::new();
        let mut batch = b.begin();
        small::embed_rms_norm(
            &self.kit,
            &mut batch,
            &self.embed,
            self.cfg.vocab as u32,
            &idv,
            &self.embed_norm,
            n,
            d,
            eps,
            &s.x,
        )?;

        let tree_runs: Vec<Option<TreeRun<'_, B>>> = tvs
            .iter()
            .map(|tv_opt| {
                tv_opt.as_ref().map(|tv| TreeRun {
                    max_depth: tv.0,
                    n_paths: tv.1,
                    depths: &tv.2,
                    conv_src: &tv.3,
                    leaf_masks: &tv.4,
                    path_nodes: &tv.5,
                    path_max_depth: &tv.6,
                })
            })
            .collect();

        for i in 0..n_slots {
            let tau_i = tau.slice(u64::from(row_offs[i]), u64::from(rows_per[i]));
            small::tau_tree(
                &self.kit,
                &mut batch,
                tree_runs[i].as_ref().map(|tr| tr.depths),
                pos0s[i],
                rows_per[i],
                self.cfg.alpha as f32,
                self.cfg.n_floor as f32,
                &tau_i,
            )?;
        }

        let f = Fwd {
            cx,
            kit: &self.kit,
            phase: Phase::Decode,
            rows: n,
            pos0: pos0s[0],
            tau: &tau,
            tree: None,
            tree_depths: None,
            last_visit_trim: None,
        };
        let taps_vec: Vec<Option<Taps<'_, B>>> = items
            .iter()
            .zip(rows_per.iter())
            .map(|(it, &n_i)| {
                it.taps.map(|t| Taps {
                    ids: t.ids,
                    out: t.out,
                    nd: u64::from(t.keep_rows.unwrap_or(n_i)) * u64::from(d),
                    keep_rows: t.keep_rows,
                })
            })
            .collect();
        let any_taps = taps_vec.iter().any(Option::is_some);
        let mut tap_adapter = any_taps.then(|| BatchTapAdapter {
            slots: taps_vec
                .iter()
                .enumerate()
                .map(|(i, t)| (t.as_ref(), row_offs[i], rows_per[i]))
                .collect(),
            d,
            ops: Arc::clone(ops),
        });
        {
            let mut slot_slices: Vec<SlotSlice<'_, B>> = items
                .iter_mut()
                .enumerate()
                .map(|(i, it)| {
                    let td = it
                        .tree
                        .filter(|tr| !tr.is_chain())
                        .map(|tr| &tr.depths[..tr.rows as usize]);
                    SlotSlice {
                        store: &mut it.slot.store,
                        row_off: row_offs[i],
                        rows: rows_per[i],
                        pos0: pos0s[i],
                        tree: tree_runs[i],
                        tree_depths: td,
                    }
                })
                .collect();
            looprun::run_slots(
                &self.cfg,
                &self.layers,
                &self.visits,
                &f,
                &mut batch,
                &mut slot_slices,
                &mut s,
                &mut lb,
                tap_adapter.as_mut().map(|a| a as &mut dyn TapSink<B>),
                Some(&mut early_tickets),
            )?;
        }

        // Final depth read, norm, head (+ fused hfull + softcap_cut for HR-NAX T8 / Zipf head, §5.2).
        let scale = (1.0 / f64::from(d).sqrt()) as f32;
        let st = s.stack.slice(0, u64::from(s.nb.max(1)) * nd);
        let normed = cx.scratch(&mut batch, Elem::F32, nd)?;
        let head_su = (!cx.tracing() && d.is_multiple_of(128) && d <= 4096)
            .then_some(match &self.head {
                Linear::Hrnax(h_head) if h_head.in_features == d => Some(&h_head.su),
                Linear::Zipf(z_head) if z_head.in_features == d => Some(&z_head.su),
                _ => None,
            })
            .flatten();
        let head_rot = if let Some(su) = head_su {
            let hrnax = cx.hrnax()?;
            let xr = hrnax.scratch(&mut batch, Elem::F16, nd)?;
            let cr = hrnax.scratch(&mut batch, Elem::F32, u64::from(n))?;
            small::depth_rms_hfull(
                &self.kit,
                &mut batch,
                &st,
                s.nb,
                &s.x,
                RMS_EPS,
                None,
                n,
                d,
                &self.output_query,
                1,
                scale,
                &self.norm,
                eps,
                [su, su, su],
                &normed,
                &xr,
                &cr,
            )?;
            Some((xr, cr))
        } else if d.is_multiple_of(4) && d <= 8192 {
            small::depth_rms_norm(
                &self.kit,
                &mut batch,
                &st,
                s.nb,
                &s.x,
                true,
                RMS_EPS,
                None,
                n,
                d,
                &self.output_query,
                1,
                scale,
                Some((&self.norm, eps)),
                &normed,
                None,
            )?;
            None
        } else {
            let part = cx.scratch(&mut batch, Elem::F32, nd)?;
            ops.rms_norm(&mut batch, &s.x, n, d, None, RMS_EPS, &part)?;
            let fin = cx.scratch(&mut batch, Elem::F32, nd)?;
            ops.depth_attn(
                &mut batch,
                &st,
                s.nb,
                &part,
                n,
                d,
                &self.output_query,
                1,
                scale,
                &fin,
            )?;
            ops.rms_norm(&mut batch, &fin, n, d, Some(&self.norm), eps, &normed)?;
            None
        };
        for (i, t_opt) in taps_vec.iter().enumerate() {
            if let Some(t) = t_opt {
                let slice_v = normed.slice(
                    u64::from(row_offs[i]) * u64::from(d),
                    u64::from(rows_per[i]) * u64::from(d),
                );
                t.put(ops, &mut batch, self.visits.len() as u32, &slice_v)?;
            }
        }

        let (head_cap, logits_elem) =
            self.resolve_head_readout(readout, n, Phase::Decode, head_rot.is_some());
        let logits_all = View {
            buf: logits_all.buf,
            offset: logits_all.offset,
            elem: logits_elem,
            len: u64::from(n) * u64::from(keep_vocab),
        };

        if let (Some((xr, cr)), Linear::Zipf(z_head)) = (&head_rot, &self.head) {
            cx.hrnax()?.project_zipf_head_prerotated(
                &mut batch,
                z_head,
                hrnax_kernels::RotatedInput { x_rot: xr, c: cr },
                n,
                hrnax_kernels::Phase::Decode,
                keep_vocab,
                head_cap,
                &logits_all,
            )?;
        } else if let (Some((xr, cr)), Linear::Hrnax(h_head)) = (&head_rot, &self.head)
            && h_head.tier == hrnax_format::Tier::T8
        {
            cx.hrnax()?.project_prerotated_softcap(
                &mut batch,
                h_head,
                hrnax_kernels::RotatedInput { x_rot: xr, c: cr },
                n,
                keep_vocab,
                head_cap,
                &logits_all,
            )?;
        } else if let Linear::Zipf(z_head) = &self.head {
            cx.hrnax()?.project_zipf_head(
                &mut batch,
                z_head,
                &normed,
                n,
                hrnax_kernels::Phase::Decode,
                keep_vocab,
                head_cap,
                &logits_all,
            )?;
        } else if readout.skip_softcap && self.head_out == keep_vocab {
            if let (Some((xr, cr)), Linear::Hrnax(h_head)) = (&head_rot, &self.head) {
                cx.hrnax()?.project_prerotated(
                    &mut batch,
                    h_head,
                    hrnax_kernels::RotatedInput { x_rot: xr, c: cr },
                    n,
                    hrnax_kernels::Phase::Decode,
                    &logits_all,
                )?;
            } else {
                self.head
                    .apply(cx, &mut batch, &normed, n, Phase::Decode, &logits_all)?;
            }
        } else {
            let raw = cx.scratch(
                &mut batch,
                Elem::F32,
                u64::from(n) * u64::from(self.head_out),
            )?;
            if let (Some((xr, cr)), Linear::Hrnax(h_head)) = (&head_rot, &self.head) {
                cx.hrnax()?.project_prerotated(
                    &mut batch,
                    h_head,
                    hrnax_kernels::RotatedInput { x_rot: xr, c: cr },
                    n,
                    hrnax_kernels::Phase::Decode,
                    &raw,
                )?;
            } else {
                self.head
                    .apply(cx, &mut batch, &normed, n, Phase::Decode, &raw)?;
            }
            if readout.skip_softcap {
                let ho = u64::from(self.head_out);
                let kv = u64::from(keep_vocab);
                for r in 0..u64::from(n) {
                    ops.copy(
                        &mut batch,
                        &raw.slice(r * ho, kv),
                        &logits_all.slice(r * kv, kv),
                    )?;
                }
            } else {
                SOFTCAP_CUT.run(
                    &self.kit,
                    &mut batch,
                    &[],
                    &[
                        Arg::Buf(&raw),
                        Arg::scalar_u32(self.head_out),
                        Arg::scalar_u32(keep_vocab),
                        Arg::scalar_f32(head_cap),
                    ],
                    &[&logits_all],
                    [count("logits", u64::from(keep_vocab))?, n, 1],
                    [64, 1, 1],
                )?;
            }
        }

        let mut out_logits: Vec<View<B>> = Vec::with_capacity(n_slots);
        out_logits.push(logits_all.slice(0, u64::from(rows_per[0]) * u64::from(keep_vocab)));
        for i in 1..n_slots {
            let len_i = u64::from(rows_per[i]) * u64::from(keep_vocab);
            let src = logits_all.slice(u64::from(row_offs[i]) * u64::from(keep_vocab), len_i);
            let raw_dst = logits_dsts[i].take().expect("allocated for i >= 1");
            let dst = View {
                buf: raw_dst.buf,
                offset: raw_dst.offset,
                elem: logits_elem,
                len: len_i,
            };
            ops.copy(&mut batch, &src, &dst)?;
            out_logits.push(dst);
        }

        if let Some((tk_ids, tk_vals, tk_stats)) = &topk_views {
            if readout.skip_softcap {
                ops.argmax(
                    &mut batch,
                    &logits_all,
                    n,
                    keep_vocab,
                    &tk_ids.slice(0, u64::from(n)),
                )?;
            } else {
                ops.topk_vocab_with_stats(
                    &mut batch,
                    &logits_all,
                    n,
                    keep_vocab,
                    keep_vocab,
                    topk_k,
                    tk_ids,
                    tk_vals,
                    tk_stats,
                )?;
            }
        }
        if auto_commit {
            for (i, item) in items.iter_mut().enumerate() {
                item.slot.store.commit(&self.kit, &mut batch, rows_per[i])?;
            }
        }
        b.wait(b.commit(batch))?;
        for t in early_tickets {
            b.wait(t)?;
        }

        let (mut am_all, mut pairs_all, k_out, mut stats_all) =
            if let Some((tk_ids, tk_vals, tk_stats)) = &topk_views {
                if readout.skip_softcap {
                    let mut raw_ids = vec![0u8; (n as usize) * 4];
                    b.read(&tk_ids.buf, tk_ids.offset, &mut raw_ids)?;
                    let am_all = gpu_rt::elem::host::bytes_u32(&raw_ids);
                    (am_all, Vec::new(), 0, Vec::new())
                } else {
                    let elems = (n * topk_k) as usize;
                    let st_elems = (n * ops::topk::TOPK_VOCAB_STATS_LEN) as usize;
                    let mut raw_ids = vec![0u8; elems * 4];
                    let mut raw_vals = vec![0u8; elems * 4];
                    let mut raw_stats = vec![0u8; st_elems * 4];
                    b.read(&tk_ids.buf, tk_ids.offset, &mut raw_ids)?;
                    b.read(&tk_vals.buf, tk_vals.offset, &mut raw_vals)?;
                    b.read(&tk_stats.buf, tk_stats.offset, &mut raw_stats)?;
                    let ids = gpu_rt::elem::host::bytes_u32(&raw_ids);
                    let vals = gpu_rt::elem::host::decode_f32(Elem::F32, &raw_vals);
                    let st_f32 = gpu_rt::elem::host::decode_f32(Elem::F32, &raw_stats);
                    let k_usz = topk_k as usize;
                    let mut am_all = Vec::with_capacity(n as usize);
                    let mut stats_all = Vec::with_capacity(n as usize);
                    for r in 0..n as usize {
                        let id0 = ids[r * k_usz];
                        am_all.push(if id0 == u32::MAX { 0 } else { id0 });
                        stats_all.push(VocabTailStats {
                            max_logit: st_f32[r * 3],
                            sum_exp_t1: st_f32[r * 3 + 1],
                            sum_exp_t2: st_f32[r * 3 + 2],
                        });
                    }
                    let pairs_all: Vec<(u32, f32)> = ids.into_iter().zip(vals).collect();
                    (am_all, pairs_all, topk_k, stats_all)
                }
            } else {
                (Vec::new(), Vec::new(), 0, Vec::new())
            };

        let k_usz = k_out as usize;
        let has_am = !am_all.is_empty();
        let mut outs = Vec::with_capacity(n_slots);
        let mut am_drain = am_all.drain(..);
        let mut tk_drain = pairs_all.drain(..);
        let mut st_drain = stats_all.drain(..);
        for (i, lv) in out_logits.into_iter().enumerate() {
            let n_i = rows_per[i] as usize;
            let am_i: Vec<u32> = if has_am {
                am_drain.by_ref().take(n_i).collect()
            } else {
                Vec::new()
            };
            let tk_i: Vec<(u32, f32)> = if k_usz > 0 {
                tk_drain.by_ref().take(n_i * k_usz).collect()
            } else {
                Vec::new()
            };
            let st_i: Vec<VocabTailStats> = if k_usz > 0 {
                st_drain.by_ref().take(n_i).collect()
            } else {
                Vec::new()
            };
            outs.push(DecodeTopkOut {
                logits: lv,
                argmax: am_i,
                topk: tk_i,
                topk_k: k_out,
                stats: st_i,
            });
        }
        Ok(outs)
    }

    /// A prefill chunk of 1–4,096 rows at `slot.len() ..`, committed. Returns the logits `logits` asks for.
    pub fn prefill(
        &self,
        slot: &mut Slot<B>,
        input: &Input<'_, B>,
        logits: Logits,
        taps: Option<&Taps<'_, B>>,
    ) -> Result<Option<View<B>>> {
        let n = input.ids.len() as u32;
        if !(1..=MAX_PREFILL_ROWS).contains(&n) {
            return Err(ModelError::Shape(format!(
                "a prefill chunk of {n} rows (1..={MAX_PREFILL_ROWS})"
            )));
        }
        let (out, _, _, _, _) = self.forward(
            slot,
            input,
            Phase::Prefill,
            logits,
            taps,
            None,
            true,
            false,
            false,
            ReadoutOpts::default(),
        )?;
        Ok(out)
    }

    fn owned(&self, elem: Elem, len: u64) -> Result<View<B>> {
        let b = self.cx.backend();
        Ok(View::new(
            b.alloc((len * elem.size() as u64).max(4), BufKind::Scratch)?,
            elem,
            len,
        ))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn forward(
        &self,
        slot: &mut Slot<B>,
        input: &Input<'_, B>,
        phase: Phase,
        logits: Logits,
        taps: Option<&Taps<'_, B>>,
        tree: Option<&VerifyTree>,
        auto_commit: bool,
        with_argmax: bool,
        reuse_logits: bool,
        readout: ReadoutOpts,
    ) -> Result<(
        Option<View<B>>,
        Vec<u32>,
        Vec<(u32, f32)>,
        u32,
        Vec<VocabTailStats>,
    )> {
        slot.usable()?;
        if slot.open != Open::Idle {
            return Err(ModelError::Request(
                "a step is open: commit it before the next forward".into(),
            ));
        }
        let n = input.ids.len() as u32;
        if let Some(&bad) = input.ids.iter().find(|&&id| id as usize >= self.cfg.vocab) {
            return Err(ModelError::Shape(format!(
                "token id {bad} ≥ vocab {}",
                self.cfg.vocab
            )));
        }
        let d = self.cfg.hidden as u32;
        let nd = u64::from(n) * u64::from(d);
        for p in input.patches {
            if p.rows.elem != Elem::F32
                || !p.rows.len.is_multiple_of(u64::from(d))
                || u64::from(p.at) * u64::from(d) + p.rows.len > nd
            {
                return Err(ModelError::Shape(format!(
                    "row patch at {} of {} {:?} values in a chunk of {n} rows",
                    p.at, p.rows.len, p.rows.elem
                )));
            }
        }
        if let Some(t) = taps {
            let max = self.visits.len() as u32;
            let tap_rows = t.keep_rows.unwrap_or(n);
            let tap_nd = u64::from(tap_rows) * u64::from(d);
            if t.out.elem != Elem::F32
                || tap_rows == 0
                || tap_rows > n
                || t.out.len != t.ids.len() as u64 * tap_nd
                || t.ids.iter().any(|&i| i > max)
            {
                return Err(ModelError::Shape(format!(
                    "taps {:?} into {} {:?} values for {tap_rows}/{n} rows (ids ≤ {max})",
                    t.ids, t.out.len, t.out.elem
                )));
            }
        }
        let pos0 = match phase {
            Phase::Decode => slot.store.begin_step(n)?,
            Phase::Prefill => slot.store.begin_prefill(n)?,
        };
        match self.forward_inner(
            slot,
            input,
            phase,
            logits,
            taps,
            tree,
            pos0,
            auto_commit,
            with_argmax,
            reuse_logits,
            readout,
        ) {
            Ok(v) => Ok(v),
            Err(e) => {
                slot.failed = true;
                Err(e)
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn forward_inner(
        &self,
        slot: &mut Slot<B>,
        input: &Input<'_, B>,
        phase: Phase,
        logits: Logits,
        taps: Option<&Taps<'_, B>>,
        tree: Option<&VerifyTree>,
        pos0: u32,
        auto_commit: bool,
        with_argmax: bool,
        reuse_logits: bool,
        readout: ReadoutOpts,
    ) -> Result<(
        Option<View<B>>,
        Vec<u32>,
        Vec<(u32, f32)>,
        u32,
        Vec<VocabTailStats>,
    )> {
        let cx = &self.cx;
        let ops = &cx.ops;
        let b = cx.backend();
        let n = input.ids.len() as u32;
        let d = self.cfg.hidden as u32;
        let nd = u64::from(n) * u64::from(d);
        let nb_max = u64::from(ops::DEPTH_MAX_BLOCKS);
        let eps = self.cfg.eps as f32;
        let keep_vocab = self.cfg.unpadded_vocab as u32;
        let topk_k = keep_vocab.min(crate::state::DECODE_TOPK);

        let (idv, tau, mut s, mut lb, topk_views, logits_buf, tree_views) =
            if phase == Phase::Decode {
                let db = slot.ensure_decode_bufs(b.as_ref(), d, keep_vocab, n)?;
                let idv = db.idv.slice(0, u64::from(n));
                b.write(
                    &idv.buf,
                    idv.offset,
                    &gpu_rt::elem::host::u32_bytes(input.ids),
                )?;
                let tv = if let Some(tr) = tree {
                    db.tree.upload_tree(b.as_ref(), tr)?;
                    Some((
                        tr.max_depth,
                        tr.n_paths,
                        db.tree.depths.clone(),
                        db.tree.conv_src.clone(),
                        db.tree.leaf_masks.clone(),
                        db.tree.path_nodes.clone(),
                        db.tree.path_max_depth.clone(),
                    ))
                } else {
                    None
                };
                let tk_len = u64::from(n) * u64::from(topk_k);
                let st_len = u64::from(n) * u64::from(ops::topk::TOPK_VOCAB_STATS_LEN);
                (
                    idv,
                    db.tau.slice(0, u64::from(n)),
                    Stream {
                        x: db.x.slice(0, nd),
                        stack: db.stack.slice(0, nb_max * nd),
                        nb: 0,
                    },
                    LoopBufs {
                        xp: db.xp.slice(0, nd),
                        bank: Bank {
                            stack: db.bank_stack.slice(0, nb_max * nd),
                            nb: 0,
                            part: db.bank_part.slice(0, nd),
                            part_raw: false,
                        },
                    },
                    (topk_k > 0).then(|| {
                        (
                            db.topk_ids.slice(0, tk_len),
                            db.topk_vals.slice(0, tk_len),
                            db.topk_stats.slice(0, st_len),
                        )
                    }),
                    reuse_logits.then(|| db.logits.clone()),
                    tv,
                )
            } else {
                let idv = self.owned(Elem::U32, u64::from(n))?;
                b.write(&idv.buf, 0, &gpu_rt::elem::host::u32_bytes(input.ids))?;
                (
                    idv,
                    self.owned(Elem::F32, u64::from(n))?,
                    Stream {
                        x: self.owned(Elem::F32, nd)?,
                        stack: self.owned(Elem::F32, nb_max * nd)?,
                        nb: 0,
                    },
                    LoopBufs {
                        xp: self.owned(Elem::F32, nd)?,
                        bank: Bank {
                            stack: self.owned(Elem::F32, nb_max * nd)?,
                            nb: 0,
                            part: self.owned(Elem::F32, nd)?,
                            part_raw: false,
                        },
                    },
                    None,
                    None,
                    None,
                )
            };

        let mut early_tickets = Vec::new();
        let mut batch = b.begin();
        small::embed_rms_norm(
            &self.kit,
            &mut batch,
            &self.embed,
            self.cfg.vocab as u32,
            &idv,
            &self.embed_norm,
            n,
            d,
            eps,
            &s.x,
        )?;
        // SEAM (T14/T15): image rows replace the embedded rows here, after the norm (§5.2, §8).
        for p in input.patches {
            ops.copy(
                &mut batch,
                p.rows,
                &s.x.slice(u64::from(p.at) * u64::from(d), p.rows.len),
            )?;
        }
        cx.record(&mut batch, || "top.embed_norm".into(), &s.x)?;
        let tree_run = tree_views.as_ref().map(|tv| TreeRun {
            max_depth: tv.0,
            n_paths: tv.1,
            depths: &tv.2,
            conv_src: &tv.3,
            leaf_masks: &tv.4,
            path_nodes: &tv.5,
            path_max_depth: &tv.6,
        });
        small::tau_tree(
            &self.kit,
            &mut batch,
            tree_run.as_ref().map(|tr| tr.depths),
            pos0,
            n,
            self.cfg.alpha as f32,
            self.cfg.n_floor as f32,
            &tau,
        )?;
        let last_visit_trim = if phase == Phase::Prefill && !cx.tracing() && taps.is_none() {
            match logits {
                Logits::None => Some(TailTrim::ConvTailsOnly),
                Logits::Last => Some(TailTrim::LastRow),
                Logits::All => None,
            }
        } else {
            None
        };
        let f = Fwd {
            cx,
            kit: &self.kit,
            phase,
            rows: n,
            pos0,
            tau: &tau,
            tree: tree_run,
            tree_depths: tree
                .filter(|tr| !tr.is_chain())
                .map(|tr| &tr.depths[..tr.rows as usize]),
            last_visit_trim,
        };
        let taps = taps.map(|t| Taps {
            ids: t.ids,
            out: t.out,
            nd: u64::from(t.keep_rows.unwrap_or(n)) * u64::from(d),
            keep_rows: t.keep_rows,
        });
        let mut adapter = taps.as_ref().map(|t| TapAdapter {
            taps: t,
            ops: Arc::clone(ops),
        });
        looprun::run(
            &self.cfg,
            &self.layers,
            &self.visits,
            &f,
            &mut batch,
            &mut slot.store,
            &mut s,
            &mut lb,
            adapter.as_mut().map(|a| a as &mut dyn TapSink<B>),
            Some(&mut early_tickets),
        )?;

        // Final depth read, norm, head (§5.2).
        let scale = (1.0 / f64::from(d).sqrt()) as f32;
        let out_rows = match logits {
            Logits::None => 0,
            Logits::Last => 1,
            Logits::All => n,
        };
        let mut head_rot: Option<(View<B>, View<B>)> = None;
        let mut normed_opt: Option<View<B>> = None;
        let mut first = n - out_rows;
        if out_rows > 0 || taps.is_some() {
            let (st_norm, x_norm, norm_rows) =
                if out_rows == 1 && taps.is_none() && n > 1 && !cx.tracing() {
                    first = 0;
                    let du = u64::from(d);
                    let st_last = if s.nb > 0 {
                        let st_buf = cx.scratch(&mut batch, Elem::F32, u64::from(s.nb) * du)?;
                        for blk in 0..s.nb {
                            let src = s
                                .stack
                                .slice((u64::from(blk) * u64::from(n) + u64::from(n - 1)) * du, du);
                            let dst = st_buf.slice(u64::from(blk) * du, du);
                            ops.copy(&mut batch, &src, &dst)?;
                        }
                        st_buf
                    } else {
                        s.stack.slice(0, du)
                    };
                    (st_last, s.x.slice(u64::from(n - 1) * du, du), 1u32)
                } else {
                    (
                        s.stack.slice(0, u64::from(s.nb.max(1)) * nd),
                        s.x.clone(),
                        n,
                    )
                };
            let norm_nd = u64::from(norm_rows) * u64::from(d);
            let normed = cx.scratch(&mut batch, Elem::F32, norm_nd)?;
            let head_su = (!cx.tracing() && out_rows > 0 && d.is_multiple_of(128) && d <= 4096)
                .then_some(match &self.head {
                    Linear::Hrnax(h_head) if h_head.in_features == d => Some(&h_head.su),
                    Linear::Zipf(z_head) if z_head.in_features == d => Some(&z_head.su),
                    _ => None,
                })
                .flatten();
            head_rot = if let Some(su) = head_su {
                let hrnax = cx.hrnax()?;
                let xr = hrnax.scratch(&mut batch, Elem::F16, norm_nd)?;
                let cr = hrnax.scratch(&mut batch, Elem::F32, u64::from(norm_rows))?;
                small::depth_rms_hfull(
                    &self.kit,
                    &mut batch,
                    &st_norm,
                    s.nb,
                    &x_norm,
                    RMS_EPS,
                    None,
                    norm_rows,
                    d,
                    &self.output_query,
                    1,
                    scale,
                    &self.norm,
                    eps,
                    [su, su, su],
                    &normed,
                    &xr,
                    &cr,
                )?;
                Some((xr, cr))
            } else if d.is_multiple_of(4) && d <= 8192 {
                small::depth_rms_norm(
                    &self.kit,
                    &mut batch,
                    &st_norm,
                    s.nb,
                    &x_norm,
                    true,
                    RMS_EPS,
                    None,
                    norm_rows,
                    d,
                    &self.output_query,
                    1,
                    scale,
                    Some((&self.norm, eps)),
                    &normed,
                    None,
                )?;
                None
            } else {
                let part = cx.scratch(&mut batch, Elem::F32, norm_nd)?;
                ops.rms_norm(&mut batch, &x_norm, norm_rows, d, None, RMS_EPS, &part)?;
                let fin = cx.scratch(&mut batch, Elem::F32, norm_nd)?;
                ops.depth_attn(
                    &mut batch,
                    &st_norm,
                    s.nb,
                    &part,
                    norm_rows,
                    d,
                    &self.output_query,
                    1,
                    scale,
                    &fin,
                )?;
                ops.rms_norm(
                    &mut batch,
                    &fin,
                    norm_rows,
                    d,
                    Some(&self.norm),
                    eps,
                    &normed,
                )?;
                None
            };
            cx.record(&mut batch, || "top.norm".into(), &normed)?;
            if let Some(t) = &taps {
                t.put(ops, &mut batch, self.visits.len() as u32, &normed)?;
            }
            normed_opt = Some(normed);
        }
        let out = if out_rows > 0 {
            let normed = normed_opt
                .as_ref()
                .expect("normed computed when out_rows > 0");
            let keep = self.cfg.unpadded_vocab as u32;
            let (head_cap, logits_elem) =
                self.resolve_head_readout(readout, out_rows, phase, head_rot.is_some());
            let o_len = u64::from(out_rows) * u64::from(keep);
            let o = match logits_buf {
                Some(lv) => View {
                    buf: lv.buf,
                    offset: lv.offset,
                    elem: logits_elem,
                    len: o_len,
                },
                None => self.owned(logits_elem, o_len)?,
            };
            let hphase = match phase {
                Phase::Decode => hrnax_kernels::Phase::Decode,
                Phase::Prefill => hrnax_kernels::Phase::Prefill,
            };
            if let (Some((xr, cr)), Linear::Zipf(z_head)) = (&head_rot, &self.head) {
                let hx_rot = xr.slice(
                    u64::from(first) * u64::from(d),
                    u64::from(out_rows) * u64::from(d),
                );
                let hc = cr.slice(u64::from(first), u64::from(out_rows));
                cx.hrnax()?.project_zipf_head_prerotated(
                    &mut batch,
                    z_head,
                    hrnax_kernels::RotatedInput {
                        x_rot: &hx_rot,
                        c: &hc,
                    },
                    out_rows,
                    hphase,
                    keep,
                    head_cap,
                    &o,
                )?;
            } else if phase == Phase::Decode
                && let (Some((xr, cr)), Linear::Hrnax(h_head)) = (&head_rot, &self.head)
                && h_head.tier == hrnax_format::Tier::T8
            {
                let hx_rot = xr.slice(
                    u64::from(first) * u64::from(d),
                    u64::from(out_rows) * u64::from(d),
                );
                let hc = cr.slice(u64::from(first), u64::from(out_rows));
                cx.hrnax()?.project_prerotated_softcap(
                    &mut batch,
                    h_head,
                    hrnax_kernels::RotatedInput {
                        x_rot: &hx_rot,
                        c: &hc,
                    },
                    out_rows,
                    keep,
                    head_cap,
                    &o,
                )?;
            } else if let Linear::Zipf(z_head) = &self.head {
                let hx = normed.slice(
                    u64::from(first) * u64::from(d),
                    u64::from(out_rows) * u64::from(d),
                );
                cx.hrnax()?.project_zipf_head(
                    &mut batch, z_head, &hx, out_rows, hphase, keep, head_cap, &o,
                )?;
            } else if readout.skip_softcap && self.head_out == keep {
                if let (Some((xr, cr)), Linear::Hrnax(h_head)) = (&head_rot, &self.head) {
                    let hx_rot = xr.slice(
                        u64::from(first) * u64::from(d),
                        u64::from(out_rows) * u64::from(d),
                    );
                    let hc = cr.slice(u64::from(first), u64::from(out_rows));
                    cx.hrnax()?.project_prerotated(
                        &mut batch,
                        h_head,
                        hrnax_kernels::RotatedInput {
                            x_rot: &hx_rot,
                            c: &hc,
                        },
                        out_rows,
                        hphase,
                        &o,
                    )?;
                } else {
                    let hx = normed.slice(
                        u64::from(first) * u64::from(d),
                        u64::from(out_rows) * u64::from(d),
                    );
                    self.head.apply(cx, &mut batch, &hx, out_rows, phase, &o)?;
                }
            } else {
                let raw = cx.scratch(
                    &mut batch,
                    Elem::F32,
                    u64::from(out_rows) * u64::from(self.head_out),
                )?;
                if let (Some((xr, cr)), Linear::Hrnax(h_head)) = (&head_rot, &self.head) {
                    let hx_rot = xr.slice(
                        u64::from(first) * u64::from(d),
                        u64::from(out_rows) * u64::from(d),
                    );
                    let hc = cr.slice(u64::from(first), u64::from(out_rows));
                    cx.hrnax()?.project_prerotated(
                        &mut batch,
                        h_head,
                        hrnax_kernels::RotatedInput {
                            x_rot: &hx_rot,
                            c: &hc,
                        },
                        out_rows,
                        hphase,
                        &raw,
                    )?;
                } else {
                    let hx = normed.slice(
                        u64::from(first) * u64::from(d),
                        u64::from(out_rows) * u64::from(d),
                    );
                    self.head
                        .apply(cx, &mut batch, &hx, out_rows, phase, &raw)?;
                }
                if readout.skip_softcap {
                    let ho = u64::from(self.head_out);
                    let kv = u64::from(keep);
                    for r in 0..u64::from(out_rows) {
                        ops.copy(&mut batch, &raw.slice(r * ho, kv), &o.slice(r * kv, kv))?;
                    }
                } else {
                    SOFTCAP_CUT.run(
                        &self.kit,
                        &mut batch,
                        &[],
                        &[
                            Arg::Buf(&raw),
                            Arg::scalar_u32(self.head_out),
                            Arg::scalar_u32(keep),
                            Arg::scalar_f32(head_cap),
                        ],
                        &[&o],
                        [count("logits", u64::from(keep))?, out_rows, 1],
                        [64, 1, 1],
                    )?;
                }
            }
            cx.record(&mut batch, || "top.logits".into(), &o)?;
            if with_argmax && let Some((tk_ids, tk_vals, tk_stats)) = &topk_views {
                if readout.skip_softcap {
                    ops.argmax(
                        &mut batch,
                        &o,
                        out_rows,
                        keep,
                        &tk_ids.slice(0, u64::from(out_rows)),
                    )?;
                } else {
                    let tk_len = u64::from(out_rows) * u64::from(topk_k);
                    let st_len = u64::from(out_rows) * u64::from(ops::topk::TOPK_VOCAB_STATS_LEN);
                    ops.topk_vocab_with_stats(
                        &mut batch,
                        &o,
                        out_rows,
                        keep,
                        keep,
                        topk_k,
                        &tk_ids.slice(0, tk_len),
                        &tk_vals.slice(0, tk_len),
                        &tk_stats.slice(0, st_len),
                    )?;
                }
            }
            Some(o)
        } else {
            None
        };
        if phase == Phase::Prefill || auto_commit {
            slot.store.commit(&self.kit, &mut batch, n)?;
        }
        b.wait(b.commit(batch))?;
        for t in early_tickets {
            b.wait(t)?;
        }
        let (argmax, topk_pairs, k_out, topk_stats) = if with_argmax
            && out_rows > 0
            && let Some((tk_ids, tk_vals, tk_stats)) = &topk_views
        {
            if readout.skip_softcap {
                let mut raw_ids = vec![0u8; (out_rows as usize) * 4];
                b.read(&tk_ids.buf, tk_ids.offset, &mut raw_ids)?;
                let am = gpu_rt::elem::host::bytes_u32(&raw_ids);
                (am, Vec::new(), 0, Vec::new())
            } else {
                let elems = (out_rows * topk_k) as usize;
                let st_elems = (out_rows * ops::topk::TOPK_VOCAB_STATS_LEN) as usize;
                let mut raw_ids = vec![0u8; elems * 4];
                let mut raw_vals = vec![0u8; elems * 4];
                let mut raw_stats = vec![0u8; st_elems * 4];
                b.read(&tk_ids.buf, tk_ids.offset, &mut raw_ids)?;
                b.read(&tk_vals.buf, tk_vals.offset, &mut raw_vals)?;
                b.read(&tk_stats.buf, tk_stats.offset, &mut raw_stats)?;
                let ids = gpu_rt::elem::host::bytes_u32(&raw_ids);
                let vals = gpu_rt::elem::host::decode_f32(Elem::F32, &raw_vals);
                let st_f32 = gpu_rt::elem::host::decode_f32(Elem::F32, &raw_stats);
                let k_usz = topk_k as usize;
                let mut am = Vec::with_capacity(out_rows as usize);
                let mut stats = Vec::with_capacity(out_rows as usize);
                for r in 0..out_rows as usize {
                    let id0 = ids[r * k_usz];
                    am.push(if id0 == u32::MAX { 0 } else { id0 });
                    stats.push(VocabTailStats {
                        max_logit: st_f32[r * 3],
                        sum_exp_t1: st_f32[r * 3 + 1],
                        sum_exp_t2: st_f32[r * 3 + 2],
                    });
                }
                let pairs: Vec<(u32, f32)> = ids.into_iter().zip(vals).collect();
                (am, pairs, topk_k, stats)
            }
        } else {
            (Vec::new(), Vec::new(), 0, Vec::new())
        };
        Ok((out, argmax, topk_pairs, k_out, topk_stats))
    }

    /// Pre-compiles every decode-phase pipeline whose Metal template depends on `rows` (`1..=16`
    /// dense/fused attention waves, `o_proj`, `lm_head` for both F32 target decode and BF16
    /// drafter readout, dynamic conv `weight_proj`, router logits, and any plain-matmul gate
    /// fallback) on unrun batches so mid-request tree-size changes never trigger Metal JIT stalls.
    pub fn warm_decode_rows_pipelines(&self) -> Result<()> {
        use std::collections::HashSet;

        use ops::PlainWeight;

        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        enum LinSig {
            Hrnax {
                tier: hrnax_format::Tier,
                inf: u32,
                outf: u32,
            },
            Zipf {
                inf: u32,
                vocab: u32,
                t8: u32,
                t4: u32,
            },
            Plain {
                elem: Elem,
                groups: u32,
                inf: u32,
                outf: u32,
            },
            Bf16 {
                act: Elem,
                inf: u32,
                outf: u32,
            },
        }

        fn lin_sig<B: Backend>(lin: &Linear<B>) -> LinSig {
            match lin {
                Linear::Hrnax(h) => LinSig::Hrnax {
                    tier: h.tier,
                    inf: h.in_features,
                    outf: h.out_features,
                },
                Linear::Zipf(z) => LinSig::Zipf {
                    inf: z.in_features,
                    vocab: z.vocab_size,
                    t8: z.t8_rows,
                    t4: z.t4_rows,
                },
                Linear::Plain(p) => LinSig::Plain {
                    elem: p.w.elem,
                    groups: p.groups,
                    inf: p.in_features,
                    outf: p.out_features,
                },
                Linear::Bf16(b) => LinSig::Bf16 {
                    act: b.act,
                    inf: b.in_features(),
                    outf: b.out_features(),
                },
            }
        }

        fn plain_sig<B: Backend>(p: &PlainWeight<B>) -> (Elem, u32, u32, u32) {
            (p.w.elem, p.groups, p.in_features, p.out_features)
        }

        let cx = &self.cx;
        let b = cx.backend();

        let mut seen_waves: HashSet<[LinSig; 6]> = HashSet::new();
        let mut unique_waves: Vec<&Layer<B>> = Vec::new();
        let mut seen_o: HashSet<LinSig> = HashSet::new();
        let mut unique_o: Vec<&Linear<B>> = Vec::new();
        let mut seen_plain: HashSet<(Elem, u32, u32, u32)> = HashSet::new();
        let mut unique_plain: Vec<&PlainWeight<B>> = Vec::new();
        let mut seen_router: HashSet<(Elem, u32, u32, u32, bool)> = HashSet::new();
        let mut unique_routers: Vec<&model_common::Router<B>> = Vec::new();
        let mut seen_hrnax_moe: HashSet<(hrnax_format::Tier, u32, u32, u32, u32)> = HashSet::new();
        let mut unique_hrnax_moe: Vec<(&hrnax_kernels::HrnaxExpertBank<B>, u32, f32, f32)> =
            Vec::new();

        let mut seen_native_moe: HashSet<(hrnax_kernels::NativeFmt, u32, u32, u32, u32)> =
            HashSet::new();
        let mut unique_native_moe: Vec<(&hrnax_kernels::NativeExpertBank<B>, u32, f32, f32)> =
            Vec::new();
        let mut max_in: u64 = u64::from(self.head.in_features());
        let mut max_plain_in: u64 = 1;
        let mut max_plain_out: u64 = 1;

        for l in &self.layers {
            let wsig = [
                lin_sig(&l.q),
                lin_sig(&l.r),
                lin_sig(&l.gate),
                lin_sig(&l.k),
                lin_sig(&l.v),
                lin_sig(&l.sink),
            ];
            if seen_waves.insert(wsig) {
                for lin in [&l.q, &l.r, &l.gate, &l.k, &l.v, &l.sink] {
                    max_in = max_in.max(u64::from(lin.in_features()));
                }
                unique_waves.push(l);
            }
            if seen_o.insert(lin_sig(&l.o)) {
                max_in = max_in.max(u64::from(l.o.in_features()));
                unique_o.push(&l.o);
            }
            if let crate::layer::KvConvW::Dynamic { k_proj, v_proj, .. } = &l.conv {
                for pw in [k_proj, v_proj] {
                    if seen_plain.insert(plain_sig(pw)) {
                        max_plain_in =
                            max_plain_in.max(u64::from(pw.groups) * u64::from(pw.in_features));
                        max_plain_out =
                            max_plain_out.max(u64::from(pw.groups) * u64::from(pw.out_features));
                        unique_plain.push(pw);
                    }
                }
            }
            if let Some(gates) = &l.gates {
                for gw in [&gates.qkv, &gates.mlp] {
                    if gw.down.out_features > 128 || gw.forget.w.elem != gw.gain.w.elem {
                        for pw in [&gw.down, &gw.forget, &gw.gain] {
                            if seen_plain.insert(plain_sig(pw)) {
                                max_plain_in = max_plain_in
                                    .max(u64::from(pw.groups) * u64::from(pw.in_features));
                                max_plain_out = max_plain_out
                                    .max(u64::from(pw.groups) * u64::from(pw.out_features));
                                unique_plain.push(pw);
                            }
                        }
                    }
                }
            }
            let r = &l.moe.router;
            if seen_router.insert((r.w.elem, r.experts, r.hidden, r.top, r.norm)) {
                max_plain_in = max_plain_in.max(u64::from(r.hidden));
                unique_routers.push(r);
            }
            if let crate::moe::Experts::Hrnax(bank) = &l.moe.experts {
                let sig = (bank.tier, bank.experts, bank.hidden, bank.inter, l.moe.top);
                if seen_hrnax_moe.insert(sig) {
                    max_in = max_in.max(u64::from(bank.hidden));
                    unique_hrnax_moe.push((bank, l.moe.top, l.moe.gate_cap, l.moe.up_cap));
                }
            }
            if let crate::moe::Experts::Native(bank) = &l.moe.experts {
                let sig = (bank.fmt(), bank.experts, bank.hidden, bank.inter, l.moe.top);
                if seen_native_moe.insert(sig) {
                    max_in = max_in.max(u64::from(bank.hidden));
                    unique_native_moe.push((bank, l.moe.top, l.moe.gate_cap, l.moe.up_cap));
                }
            }
        }

        // Temporary dummy buffers allocated directly on the backend (dropped on return, zero
        // ScratchPool high-water expansion, zero GPU execution).
        let max_rows = u64::from(MAX_BATCH_DECODE_ROWS);
        let head_max_rows: u32 = MAX_BATCH_DECODE_ROWS;
        let layer_max_out = unique_waves
            .iter()
            .flat_map(|l| [&l.q, &l.r, &l.gate, &l.k, &l.v, &l.sink])
            .chain(unique_o.iter().copied())
            .map(|lin| u64::from(lin.out_features()))
            .max()
            .unwrap_or(1);
        let y_f32_elems = (max_rows * layer_max_out)
            .max(u64::from(head_max_rows) * u64::from(self.head.out_features()))
            .max(max_rows * max_plain_out);
        let x_f32_elems = (3 * max_rows * max_in).max(max_rows * max_plain_in);
        let x_bf16_elems = u64::from(head_max_rows) * u64::from(self.head.in_features());

        let x_f32 = View::new(
            b.alloc((x_f32_elems * 4).max(4), BufKind::Scratch)?,
            Elem::F32,
            x_f32_elems,
        );
        let y_f32 = View::new(
            b.alloc((y_f32_elems * 4).max(4), BufKind::Scratch)?,
            Elem::F32,
            y_f32_elems,
        );
        let x_bf16 = View::new(
            b.alloc((x_bf16_elems * 2).max(4), BufKind::Scratch)?,
            Elem::BF16,
            x_bf16_elems,
        );

        // 1. Attention projection waves + o_proj across `1..=MAX_DECODE_ROWS` plus batched NAX
        // decode buckets (`32` for `17..=32` rows `TM=32`, `64` for `33..=64` rows `TM=64`).
        for r in (1..=MAX_DECODE_ROWS).chain([32, 64]) {
            if r > MAX_BATCH_DECODE_ROWS {
                continue;
            }
            let ru = u64::from(r);
            let mut batch = b.begin();
            for l in &unique_waves {
                let d_in = u64::from(l.q.in_features());
                let xq = x_f32.slice(0, ru * d_in);
                let yq = y_f32.slice(0, ru * u64::from(l.q.out_features()));
                let yr = y_f32.slice(0, ru * u64::from(l.r.out_features()));
                let yg = y_f32.slice(0, ru * u64::from(l.gate.out_features()));
                let yk = y_f32.slice(0, ru * u64::from(l.k.out_features()));
                let yv = y_f32.slice(0, ru * u64::from(l.v.out_features()));
                let ys = y_f32.slice(0, ru * u64::from(l.sink.out_features()));
                let promoted_sink = match &l.sink {
                    Linear::Plain(p)
                        if (l.q.is_bf16() || l.q.is_hrnax())
                            && cx.hrnax.is_some()
                            && p.groups == 1
                            && p.w.elem == Elem::BF16
                            && p.in_features > 0
                            && p.in_features.is_multiple_of(128) =>
                    {
                        Some(Linear::Bf16(model_common::linear::Bf16Linear {
                            lin: hrnax_kernels::Bf16DenseLinear {
                                w: View {
                                    buf: p.w.buf.clone(),
                                    offset: p.w.offset,
                                    elem: Elem::U8,
                                    len: p.w.len * 2,
                                },
                                in_features: p.in_features,
                                out_features: p.out_features,
                            },
                            act: Elem::F32,
                        }))
                    }
                    _ => None,
                };
                let sink_ref = promoted_sink.as_ref().unwrap_or(&l.sink);
                if (l.q.is_bf16() || l.q.is_hrnax())
                    && cx.hrnax.is_some()
                    && let crate::layer::KvConvW::Dynamic { k_proj, v_proj, .. } = &l.conv
                    && k_proj.groups == 1
                    && k_proj.w.elem == Elem::BF16
                    && k_proj.in_features.is_multiple_of(128)
                    && v_proj.groups == 1
                    && v_proj.w.elem == Elem::BF16
                    && v_proj.in_features.is_multiple_of(128)
                {
                    let to_bf16 = |p: &PlainWeight<B>| {
                        Linear::Bf16(model_common::linear::Bf16Linear {
                            lin: hrnax_kernels::Bf16DenseLinear {
                                w: View {
                                    buf: p.w.buf.clone(),
                                    offset: p.w.offset,
                                    elem: Elem::U8,
                                    len: p.w.len * 2,
                                },
                                in_features: p.in_features,
                                out_features: p.out_features,
                            },
                            act: Elem::F32,
                        })
                    };
                    let kl = to_bf16(k_proj);
                    let vl = to_bf16(v_proj);
                    let yt = y_f32.slice(0, ru * u64::from(k_proj.out_features));
                    let yv2 = y_f32.slice(0, ru * u64::from(v_proj.out_features));
                    Linear::apply_wave(
                        cx,
                        &mut batch,
                        &[(sink_ref, &xq, &ys), (&kl, &xq, &yt), (&vl, &xq, &yv2)],
                        r,
                        Phase::Decode,
                    )?;
                }
                Linear::apply_wave(
                    cx,
                    &mut batch,
                    &[
                        (&l.q, &xq, &yq),
                        (&l.r, &xq, &yr),
                        (&l.gate, &xq, &yg),
                        (&l.k, &xq, &yk),
                        (&l.v, &xq, &yv),
                        (sink_ref, &xq, &ys),
                    ],
                    r,
                    Phase::Decode,
                )?;
                // Also warm the 3-group `hrnax_hfull_only_multi` pipeline and 5-way `project_wave_prerotated`
                // pipeline (T8/T4 attention) used on decode visits.
                if r == 1 && l.q.is_hrnax() {
                    let xk = x_f32.slice(ru * d_in, ru * u64::from(l.k.in_features()));
                    let xv = x_f32.slice(2 * ru * d_in, ru * u64::from(l.v.in_features()));
                    Linear::apply_wave(
                        cx,
                        &mut batch,
                        &[
                            (&l.q, &xq, &yq),
                            (&l.r, &xq, &yr),
                            (&l.gate, &xq, &yg),
                            (&l.k, &xk, &yk),
                            (&l.v, &xv, &yv),
                            (&l.sink, &xq, &ys),
                        ],
                        r,
                        Phase::Decode,
                    )?;
                }
                if let (
                    Linear::Hrnax(lq),
                    Linear::Hrnax(lr),
                    Linear::Hrnax(lg),
                    Linear::Hrnax(lk),
                    Linear::Hrnax(lv),
                ) = (&l.q, &l.r, &l.gate, &l.k, &l.v)
                    && matches!(lq.tier, hrnax_format::Tier::T8 | hrnax_format::Tier::T4)
                    && lr.tier == lq.tier
                    && lg.tier == lq.tier
                    && lk.tier == lq.tier
                    && lv.tier == lq.tier
                {
                    let hrnax = cx.hrnax()?;
                    let xr = hrnax.scratch(&mut batch, Elem::F16, ru * d_in)?;
                    let cr = hrnax.scratch(&mut batch, Elem::F32, ru)?;
                    let rot = hrnax_kernels::RotatedInput { x_rot: &xr, c: &cr };
                    hrnax.project_wave_prerotated(
                        &mut batch,
                        &[
                            hrnax_kernels::WaveProj {
                                lin: lq,
                                rot,
                                out: &yq,
                            },
                            hrnax_kernels::WaveProj {
                                lin: lr,
                                rot,
                                out: &yr,
                            },
                            hrnax_kernels::WaveProj {
                                lin: lg,
                                rot,
                                out: &yg,
                            },
                            hrnax_kernels::WaveProj {
                                lin: lk,
                                rot,
                                out: &yk,
                            },
                            hrnax_kernels::WaveProj {
                                lin: lv,
                                rot,
                                out: &yv,
                            },
                        ],
                        r,
                        hrnax_kernels::Phase::Decode,
                    )?;
                }
            }
            for o in &unique_o {
                let xo = x_f32.slice(0, ru * u64::from(o.in_features()));
                let yo = y_f32.slice(0, ru * u64::from(o.out_features()));
                o.apply(cx, &mut batch, &xo, r, Phase::Decode, &yo)?;
            }
            drop(batch);
        }

        // 2. Output head for both F32 target verify/decode (including fused softcap_cut) and BF16 drafter readout.
        let keep_vocab = self.cfg.unpadded_vocab as u32;
        for r in (1..=MAX_DECODE_ROWS).chain([32, 64]) {
            if r > head_max_rows {
                continue;
            }
            let ru = u64::from(r);
            let mut batch = b.begin();
            let xf = x_f32.slice(0, ru * u64::from(self.head.in_features()));
            let xb = x_bf16.slice(0, ru * u64::from(self.head.in_features()));
            let yh = y_f32.slice(0, ru * u64::from(self.head.out_features()));
            self.head
                .apply(cx, &mut batch, &xf, r, Phase::Decode, &yh)?;
            self.head
                .apply(cx, &mut batch, &xb, r, Phase::Decode, &yh)?;
            match &self.head {
                Linear::Hrnax(h_head) if h_head.tier == hrnax_format::Tier::T8 => {
                    let hrnax = cx.hrnax()?;
                    let xr =
                        hrnax.scratch(&mut batch, Elem::F16, ru * u64::from(h_head.in_features))?;
                    let cr = hrnax.scratch(&mut batch, Elem::F32, ru)?;
                    let yk = y_f32.slice(0, ru * u64::from(keep_vocab));
                    hrnax.project_prerotated_softcap(
                        &mut batch,
                        h_head,
                        hrnax_kernels::RotatedInput { x_rot: &xr, c: &cr },
                        r,
                        keep_vocab,
                        self.cfg.logit_cap as f32,
                        &yk,
                    )?;
                    hrnax.project_prerotated_softcap(
                        &mut batch,
                        h_head,
                        hrnax_kernels::RotatedInput { x_rot: &xr, c: &cr },
                        r,
                        keep_vocab,
                        0.0,
                        &yk,
                    )?;
                    if r >= 8 {
                        let yk16 = View {
                            buf: y_f32.buf.clone(),
                            offset: y_f32.offset,
                            elem: Elem::F16,
                            len: ru * u64::from(keep_vocab),
                        };
                        hrnax.project_prerotated_softcap(
                            &mut batch,
                            h_head,
                            hrnax_kernels::RotatedInput { x_rot: &xr, c: &cr },
                            r,
                            keep_vocab,
                            self.cfg.logit_cap as f32,
                            &yk16,
                        )?;
                    }
                }
                Linear::Zipf(z_head) => {
                    let hrnax = cx.hrnax()?;
                    let xr =
                        hrnax.scratch(&mut batch, Elem::F16, ru * u64::from(z_head.in_features))?;
                    let cr = hrnax.scratch(&mut batch, Elem::F32, ru)?;
                    let yk = y_f32.slice(0, ru * u64::from(keep_vocab));
                    hrnax.project_zipf_head_prerotated(
                        &mut batch,
                        z_head,
                        hrnax_kernels::RotatedInput { x_rot: &xr, c: &cr },
                        r,
                        hrnax_kernels::Phase::Decode,
                        keep_vocab,
                        self.cfg.logit_cap as f32,
                        &yk,
                    )?;
                    if r >= 8 {
                        let yk16 = View {
                            buf: y_f32.buf.clone(),
                            offset: y_f32.offset,
                            elem: Elem::F16,
                            len: ru * u64::from(keep_vocab),
                        };
                        hrnax.project_zipf_head_prerotated(
                            &mut batch,
                            z_head,
                            hrnax_kernels::RotatedInput { x_rot: &xr, c: &cr },
                            r,
                            hrnax_kernels::Phase::Decode,
                            keep_vocab,
                            self.cfg.logit_cap as f32,
                            &yk16,
                        )?;
                    }
                }
                _ => {}
            }
            if r == 8 && keep_vocab > 0 && keep_vocab <= ops::topk::TOPK_VOCAB_MAX_N {
                let topk_k = keep_vocab.min(crate::state::DECODE_TOPK);
                let yk16 = View {
                    buf: y_f32.buf.clone(),
                    offset: y_f32.offset,
                    elem: Elem::F16,
                    len: ru * u64::from(keep_vocab),
                };
                let tk_ids = cx
                    .ops
                    .scratch(&mut batch, Elem::U32, ru * u64::from(topk_k))?;
                let tk_vals = cx
                    .ops
                    .scratch(&mut batch, Elem::F32, ru * u64::from(topk_k))?;
                let tk_stats = cx.ops.scratch(
                    &mut batch,
                    Elem::F32,
                    ru * u64::from(ops::topk::TOPK_VOCAB_STATS_LEN),
                )?;
                cx.ops.topk_vocab_with_stats(
                    &mut batch, &yk16, r, keep_vocab, keep_vocab, topk_k, &tk_ids, &tk_vals,
                    &tk_stats,
                )?;
            }
            drop(batch);
        }

        // 3. Plain-weight matmuls (dynamic conv weight_proj, router logits + fused topk_bucket, gate fallback)
        // across all decode/verify row buckets (`1, 2, 4, 8, 16, 32, 64`).
        for r in [1u32, 2, 4, 8, 16, 32, 64] {
            if r > MAX_BATCH_DECODE_ROWS {
                continue;
            }
            let ru = u64::from(r);
            let mut batch = b.begin();
            if r <= 8 || r > MAX_DECODE_ROWS {
                for pw in &unique_plain {
                    let xp = x_f32.slice(0, ru * u64::from(pw.groups) * u64::from(pw.in_features));
                    let yp = y_f32.slice(0, ru * u64::from(pw.groups) * u64::from(pw.out_features));
                    cx.ops.matmul(&mut batch, pw, &xp, r, &yp)?;
                }
            }
            for router in &unique_routers {
                let xr = x_f32.slice(0, ru * u64::from(router.hidden));
                if r <= 8 || r > MAX_DECODE_ROWS {
                    let _ = router.route(cx, &mut batch, &xr, r)?;
                }
                if (2..=crate::moe::router_bucket_max_rows()).contains(&r) {
                    let _ = router.route_with_buckets(cx, &mut batch, &xr, r)?;
                }
            }
            drop(batch);
        }

        // 4. HR-NAX routed MoE decode pipelines (`T4` Cand A and/or `T8` Cand B), including fused
        // post-MLP `short_conv + resid` pipelines, across decode row buckets.
        if !unique_hrnax_moe.is_empty() || !unique_native_moe.is_empty() {
            let hrnax = cx.hrnax()?;
            let conv_k = self.cfg.conv_k as u32;
            let conv_elem = self.layers[0].mlp_sconv.elem;
            let max_h = unique_hrnax_moe
                .iter()
                .map(|(bank, _, _, _)| u64::from(bank.hidden))
                .chain(
                    unique_native_moe
                        .iter()
                        .map(|(b, _, _, _)| u64::from(b.hidden)),
                )
                .max()
                .unwrap_or(1);
            let max_slots = unique_hrnax_moe
                .iter()
                .map(|(_, topk, _, _)| max_rows * u64::from(*topk))
                .chain(
                    unique_native_moe
                        .iter()
                        .map(|(_, topk, _, _)| max_rows * u64::from(*topk)),
                )
                .max()
                .unwrap_or(1);
            let ids_buf = View::new(
                b.alloc((max_slots * 4).max(4), BufKind::Scratch)?,
                Elem::U32,
                max_slots,
            );
            let w_buf = View::new(
                b.alloc((max_slots * 4).max(4), BufKind::Scratch)?,
                Elem::F32,
                max_slots,
            );
            let xr_buf = View::new(
                b.alloc((max_rows * max_h * 2).max(4), BufKind::Scratch)?,
                Elem::F16,
                max_rows * max_h,
            );
            let c_buf = View::new(
                b.alloc((max_rows * 4).max(4), BufKind::Scratch)?,
                Elem::F32,
                max_rows,
            );
            let tail_buf = View::new(
                b.alloc((u64::from(conv_k - 1) * max_h * 4).max(4), BufKind::Scratch)?,
                Elem::F32,
                u64::from(conv_k - 1) * max_h,
            );
            let cw_buf = View::new(
                b.alloc(
                    (u64::from(conv_k) * max_h * conv_elem.size() as u64).max(4),
                    BufKind::Scratch,
                )?,
                conv_elem,
                u64::from(conv_k) * max_h,
            );
            let conv_div = small::conv_div(false, conv_k);
            for r in [1u32, 2, 4, 8, 16, 32, 64] {
                if r > MAX_BATCH_DECODE_ROWS {
                    continue;
                }
                let ru = u64::from(r);
                let mut batch = b.begin();
                for &(bank, topk, gate_cap, up_cap) in &unique_hrnax_moe {
                    let h = u64::from(bank.hidden);
                    let slots = ru * u64::from(topk);
                    let xm = x_f32.slice(0, ru * h);
                    let ym = y_f32.slice(0, ru * h);
                    let ids = ids_buf.slice(0, slots);
                    let weights = w_buf.slice(0, slots);
                    let call = hrnax_kernels::HrnaxRouted {
                        x: &xm,
                        rows: r,
                        ids: &ids,
                        weights: &weights,
                        topk,
                        gate_cap,
                        up_cap,
                        out: &ym,
                    };
                    hrnax.routed(&mut batch, bank, &call, hrnax_kernels::Phase::Decode)?;
                    let xr = xr_buf.slice(0, ru * h);
                    let cr = c_buf.slice(0, ru);
                    let tail = tail_buf.slice(0, u64::from(conv_k - 1) * h);
                    let cw = cw_buf.slice(0, u64::from(conv_k) * h);
                    let sl = hrnax_kernels::MoeConvSlice {
                        row_off: 0,
                        rows: r,
                        tail: &tail,
                        conv_w: &cw,
                        resid: &xm,
                        pending: Some(&ym),
                        conv_src: None,
                        out: &ym,
                        conv_k,
                        conv_div,
                    };
                    hrnax.routed_decode_fused_conv(
                        &mut batch,
                        bank,
                        hrnax_kernels::RotatedInput { x_rot: &xr, c: &cr },
                        r,
                        &ids,
                        &weights,
                        topk,
                        gate_cap,
                        up_cap,
                        None,
                        &[sl],
                    )?;
                }
                // Native experts (Plan N): unfused decode and fused reduce + conv pipelines
                // matching the model's configured activation precision (`F16` or `F32`).
                for &(bank, topk, gate_cap, up_cap) in &unique_native_moe {
                    let h = u64::from(bank.hidden);
                    let slots = ru * u64::from(topk);
                    let xm = x_f32.slice(0, ru * h);
                    let ym = y_f32.slice(0, ru * h);
                    let x16 = xr_buf.slice(0, ru * h);
                    let x_act = if self.opts.act == Elem::F32 {
                        &xm
                    } else {
                        &x16
                    };
                    let ids = ids_buf.slice(0, slots);
                    let weights = w_buf.slice(0, slots);
                    hrnax.native_routed_decode(
                        &mut batch, bank, x_act, r, &ids, &weights, topk, gate_cap, up_cap, &ym,
                    )?;
                    let tail = tail_buf.slice(0, u64::from(conv_k - 1) * h);
                    let cw = cw_buf.slice(0, u64::from(conv_k) * h);
                    let sl = hrnax_kernels::MoeConvSlice {
                        row_off: 0,
                        rows: r,
                        tail: &tail,
                        conv_w: &cw,
                        resid: &xm,
                        pending: Some(&ym),
                        conv_src: None,
                        out: &ym,
                        conv_k,
                        conv_div,
                    };
                    hrnax.native_decode_fused_conv(
                        &mut batch,
                        bank,
                        x_act,
                        r,
                        &ids,
                        &weights,
                        topk,
                        gate_cap,
                        up_cap,
                        None,
                        &[sl],
                    )?;
                }
                drop(batch);
            }
        }

        Ok(())
    }

    /// Pre-compiles every full-attention (`window == 0`) decode/tree/shared-prefix/combine Metal
    /// pipeline across all adaptive `CHUNK` tiers reachable within `1..=ctx_size` (`512`, and
    /// `1024 / 2048 / 4096` when `ctx_size > 32_768 / 65_536 / 131_072`) on unrun batches so
    /// long-context requests never incur first-crossing Metal PSO JIT stalls mid-decode.
    pub fn warm_full_attn_chunk_pipelines(
        &self,
        kv_elem: Elem,
        ctx_size: u64,
        with_tree: bool,
        with_shared_prefix: bool,
    ) -> Result<()> {
        use std::collections::HashSet;

        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        struct FullAttnWarmSig {
            hq: u32,
            hkv: u32,
            hd: u32,
            dr: u32,
            rel_len: u32,
            scale_bits: u32,
            q_elem: Elem,
            q8_group: Option<u32>,
        }

        if ctx_size == 0 {
            return Ok(());
        }
        let kit = Kit::with_mk(Arc::clone(&self.cx.ops), Arc::clone(&self.cx.mk));
        let mut seen: HashSet<FullAttnWarmSig> = HashSet::new();
        for l in &self.layers {
            if l.sliding || l.geo.window > 0 {
                continue;
            }
            let q_elem = if (l.q.is_hrnax() || l.native_act == Elem::F16) && kv_elem != Elem::F32 {
                Elem::F16
            } else {
                Elem::F32
            };
            let q8_group = (kv_elem == Elem::U8).then(|| crate::store8::group(l.kv_width));
            let sig = FullAttnWarmSig {
                hq: l.geo.hq,
                hkv: l.geo.hkv,
                hd: l.geo.hd,
                dr: l.geo.dr,
                rel_len: l.geo.rel_len,
                scale_bits: l.geo.scale.to_bits(),
                q_elem,
                q8_group,
            };
            if seen.insert(sig) {
                crate::attend::warm_full_chunk_pipelines(
                    &kit,
                    &l.geo,
                    kv_elem,
                    q8_group,
                    q_elem,
                    ctx_size,
                    with_tree,
                    with_shared_prefix,
                )?;
            }
        }
        Ok(())
    }

    /// Reads a logits view to the host (transparently decoding `F16`, `BF16`, or `F32` to `Vec<f32>`).
    pub fn read(&self, v: &View<B>) -> Result<Vec<f32>> {
        let mut raw = vec![0u8; v.bytes() as usize];
        self.cx.backend().read(&v.buf, v.offset, &mut raw)?;
        Ok(gpu_rt::elem::host::decode_f32(v.elem, &raw))
    }

    /// Reads row `row` (`[unpadded_vocab]`) of a decode/verify logits view to host `Vec<f32>`,
    /// transparently decoding `Elem::F16` (sampled verify fallback) or `Elem::F32`.
    pub fn logits_row_f32(&self, logits: &View<B>, row: u32) -> Result<Vec<f32>> {
        let vocab = u64::from(self.cfg.unpadded_vocab as u32);
        let start = u64::from(row) * vocab;
        if start + vocab > logits.len {
            return Err(ModelError::Shape(format!(
                "logits_row_f32: row {row} out of range for {} elements (vocab {vocab})",
                logits.len
            )));
        }
        self.read(&logits.slice(start, vocab))
    }
}
