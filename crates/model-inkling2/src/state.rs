//! Per-slot state: one T6 [`Store`] (full K/V of the 8 full visits, the rings of the
//! 40 sliding ones, the four conv tails of all 48) and what the model needs to know about the open step.
//!
//! The depth memory (`blocks`, `bank`) is per token and never stored; nothing else crosses tokens. A slot is one
//! request's context; prefix reuse and checkpoints (§6.3) are T17's, on top of [`Store::cut`] and the buffers this
//! module exposes.

use gpu_rt::{Backend, BufKind, Elem, View};
use model_common::{ModelError, Result};

use crate::attend::{MAX_BATCH_DECODE_ROWS, MAX_DECODE_ROWS};
use crate::store::{Store, StoreSpec, Tail};
use crate::tree::TreeDevice;
use crate::twin::TextConfig;

/// Rows a step may hold above the committed length (16 for F4 tree verify, T21).
pub const SPARE_ROWS: u32 = 16;
/// Precomputed GPU vocabulary top-k width per decode/verify row (`64 × 8 B = 512 B`/row + `12 B` tail stats).
pub const DECODE_TOPK: u32 = 64;

/// Full-vocabulary online log-sum-exp stats computed alongside GPU top-k (`12 B/row`).
///
/// Over all finite logits `x_j` in `0..unpadded_vocab`:
/// - `max_logit = max_j x_j`
/// - `sum_exp_t1 = Σ_j exp(x_j - max_logit)` (`T_0 = 1.0`)
/// - `sum_exp_t2 = Σ_j exp((x_j - max_logit) * 0.5)` (`T_0 = 2.0`)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VocabTailStats {
    pub max_logit: f32,
    pub sum_exp_t1: f32,
    pub sum_exp_t2: f32,
}

/// The store's shape for `cfg` at `capacity` tokens with K/V of `elem` (BF16 serves; F32 for tests).
pub fn store_spec(cfg: &TextConfig, capacity: u32, elem: Elem) -> Result<StoreSpec> {
    let visits = cfg.visits();
    let widths: Vec<usize> = visits
        .iter()
        .map(|&l| {
            let (_, hkv, hd) = cfg.attn_geometry(l);
            hkv * hd
        })
        .collect();
    if widths.iter().any(|&w| w != widths[0]) {
        return Err(ModelError::Shape(
            "sliding and full visits with different K/V widths: the store holds one width".into(),
        ));
    }
    Ok(StoreSpec {
        full: visits.iter().map(|&l| !cfg.sliding(l)).collect(),
        kv_width: widths[0] as u32,
        hidden: cfg.hidden as u32,
        conv_k: cfg.conv_k as u32,
        window: cfg.window as u32,
        spare: SPARE_ROWS,
        capacity,
        elem,
    })
}

/// What a slot is in the middle of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Open {
    Idle,
    /// A decode step of this many tentative rows, waiting for [`crate::Model::commit`].
    Step(u32),
}

/// Pre-allocated internal working buffers for decode/batch-verify steps (`1..=MAX_BATCH_DECODE_ROWS`
/// rows), avoiding 7+ Metal buffer allocations per decode/verify step. Never escape
/// `Model::forward_inner` / `Model::forward_batch_inner`.
pub(crate) struct DecodeBufs<B: Backend> {
    pub cap_rows: u32,
    pub idv: View<B>,
    pub tau: View<B>,
    pub x: View<B>,
    pub stack: View<B>,
    pub xp: View<B>,
    pub bank_stack: View<B>,
    pub bank_part: View<B>,
    pub topk_ids: View<B>,
    pub topk_vals: View<B>,
    pub topk_stats: View<B>,
    pub logits: View<B>,
    pub tree: TreeDevice<B>,
}

impl<B: Backend> DecodeBufs<B> {
    #[allow(dead_code)]
    pub(crate) fn alloc(b: &B, hidden: u32, unpadded_vocab: u32) -> Result<Self> {
        Self::alloc_rows(b, hidden, unpadded_vocab, MAX_BATCH_DECODE_ROWS)
    }

    pub(crate) fn alloc_rows(
        b: &B,
        hidden: u32,
        unpadded_vocab: u32,
        max_rows: u32,
    ) -> Result<Self> {
        let m = u64::from(max_rows);
        let md = m * u64::from(hidden);
        let tk = m * u64::from(DECODE_TOPK);
        let st = m * u64::from(ops::topk::TOPK_VOCAB_STATS_LEN);
        let mk = |elem: Elem, len: u64| -> Result<View<B>> {
            let buf = b.alloc((len * elem.size() as u64).max(4), BufKind::Scratch)?;
            Ok(View::new(buf, elem, len))
        };
        let nb = u64::from(ops::DEPTH_MAX_BLOCKS);
        Ok(Self {
            cap_rows: max_rows,
            idv: mk(Elem::U32, m)?,
            tau: mk(Elem::F32, m)?,
            x: mk(Elem::F32, md)?,
            stack: mk(Elem::F32, nb * md)?,
            xp: mk(Elem::F32, md)?,
            bank_stack: mk(Elem::F32, nb * md)?,
            bank_part: mk(Elem::F32, md)?,
            topk_ids: mk(Elem::U32, tk)?,
            topk_vals: mk(Elem::F32, tk)?,
            topk_stats: mk(Elem::F32, st)?,
            logits: mk(Elem::F32, m * u64::from(unpadded_vocab))?,
            tree: TreeDevice::alloc(b)?,
        })
    }
}

/// One request's state on the device.
pub struct Slot<B: Backend> {
    pub store: Store<B>,
    pub(crate) open: Open,
    /// Set by an error inside a forward; [`crate::Model::reset`] before reuse.
    pub failed: bool,
    pub(crate) decode_bufs: Option<DecodeBufs<B>>,
}

impl<B: Backend> Slot<B> {
    pub fn new(backend: &B, spec: StoreSpec) -> Result<Slot<B>> {
        Ok(Slot {
            store: Store::new(backend, spec)?,
            open: Open::Idle,
            failed: false,
            decode_bufs: None,
        })
    }

    pub(crate) fn ensure_decode_bufs(
        &mut self,
        b: &B,
        hidden: u32,
        unpadded_vocab: u32,
        min_rows: u32,
    ) -> Result<&DecodeBufs<B>> {
        if self
            .decode_bufs
            .as_ref()
            .is_none_or(|db| db.cap_rows < min_rows)
        {
            let cap = if min_rows > MAX_DECODE_ROWS {
                MAX_BATCH_DECODE_ROWS
            } else {
                MAX_DECODE_ROWS
            };
            self.decode_bufs = Some(DecodeBufs::alloc_rows(b, hidden, unpadded_vocab, cap)?);
        }
        Ok(self.decode_bufs.as_ref().expect("set above"))
    }

    /// Back to an empty context without reallocating (T17b; also after a failed forward): see
    /// [`Store::clear`].
    pub fn clear(&mut self, backend: &B) -> Result<()> {
        self.store.clear(backend)?;
        self.open = Open::Idle;
        self.failed = false;
        Ok(())
    }

    /// Tokens committed to the context.
    pub fn len(&self) -> u32 {
        self.store.len()
    }

    pub fn is_empty(&self) -> bool {
        self.store.is_empty()
    }

    /// The open step's tentative rows (0 when idle).
    pub fn open_rows(&self) -> u32 {
        match self.open {
            Open::Idle => 0,
            Open::Step(n) => n,
        }
    }

    /// Bytes of device state.
    pub fn bytes(&self) -> u64 {
        self.store.spec().bytes()
    }

    pub(crate) fn usable(&self) -> Result<()> {
        if self.failed {
            return Err(ModelError::Request(
                "an earlier call failed on this slot: reset it first".into(),
            ));
        }
        Ok(())
    }

    /// Every live byte of the state, per part, in a fixed order: per visit the K and V rows a later token can still
    /// read (every committed row of a full visit; the last `window` positions of a sliding ring, in position order),
    /// then its four tails. For the chunk and phase checks; reads the device (call between forwards).
    pub fn snapshot(&self, b: &B) -> Result<Vec<(String, Vec<u8>)>> {
        let spec = self.store.spec();
        let len = self.store.len();
        let mut out = Vec::new();
        let read = |v: &gpu_rt::View<B>, off: u64, n: u64| -> Result<Vec<u8>> {
            let mut buf = vec![0u8; n as usize];
            if n > 0 {
                b.read(&v.buf, v.offset + off, &mut buf)?;
            }
            Ok(buf)
        };
        for (v, &full) in spec.full.iter().enumerate() {
            let (k, vv) = self.store.kv(v);
            let es = u64::from(spec.kv_width) * k.elem.size() as u64;
            for (name, view) in [("k", k), ("v", vv)] {
                let bytes = if full {
                    read(view, 0, u64::from(len) * es)?
                } else {
                    let lo = len.saturating_sub(spec.window);
                    let mut all = Vec::new();
                    for p in lo..len {
                        let slot = u64::from(self.store.ring_slot(p));
                        all.extend(read(view, slot * es, es)?);
                    }
                    all
                };
                out.push((format!("v{v}.{name}"), bytes));
            }
            // The 8-bit store's scales of the committed rows.
            if let Some((ks, vs)) = self.store.scales(v) {
                let per = u64::from(spec.kv_width / crate::store8::group(spec.kv_width)) * 4;
                for (name, view) in [("k", ks), ("v", vs)] {
                    out.push((
                        format!("v{v}.{name}.scales"),
                        read(view, 0, u64::from(len) * per)?,
                    ));
                }
            }
            for t in Tail::ALL {
                let tv = self.store.tail(v, t);
                out.push((
                    format!("v{v}.tail.{}", t as usize),
                    read(tv, 0, tv.bytes())?,
                ));
            }
        }
        Ok(out)
    }
}
