//! The memory bill of an Inkling 2 `hrnax-v1` pack, from the config, the pack headers, and the serving
//! parameters alone: no tensor body is read, nothing is allocated.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use gpu_rt::Elem;
use hrnax_format::{HrnaxPack, NativeFormat, TensorClass, TensorId};

use crate::config::Config;
use crate::state::store_spec;
use crate::store::Tail;
use crate::twin::TextConfig;

/// A device buffer's bytes are billed rounded up to this (16 KiB, the Metal page).
pub const ROUND: u64 = 16 << 10;
const GIB: u64 = 1 << 30;
/// Text scratch covering a 2,048-row prefill chunk plus up to 64-row batch decode/verify and drafter
/// scratch with FP16 linear activations (`act=f16`). Measured on Mac Studio: `1.784 GiB` 2,048-row
/// prefill + `0.419 GiB` decode/verify pool (`2.203 GiB`) + drafter/warm-up scratch (64-row batch
/// adds `~45 MiB` inside existing `~300 MiB` headroom) → `2.500 GiB`.
pub const SCRATCH_TEXT: u64 = 5 << 29;
/// Text scratch for Option A FP32 linear activations (`act=f32`): 2,048-row F32 residual/MoE +
/// multi-plane NAX prefill pool + up to 64-row batch decode/verify. Measured on Mac Studio via
/// `hivengine agree --scratch-probe` on `inkling2-hrnax-n1`: `3.235 GiB` scratch pool + drafter/warm-up
/// scratch → `3.500 GiB`.
pub const SCRATCH_TEXT_F32: u64 = 7 << 29;
/// Text scratch for opt-in 4,096-row prefill chunks with FP16 linear activations (`4.500 GiB`).
pub const SCRATCH_TEXT_4K: u64 = 9 << 29;
/// Text scratch for opt-in 4,096-row prefill chunks with FP32 linear activations (`6.000 GiB`).
pub const SCRATCH_TEXT_F32_4K: u64 = 6 << 30;
/// Vision scratch for one 4,096 × 4,096 image.
pub const SCRATCH_VISION: u64 = GIB;
/// The load safety net.
pub const SAFETY: u64 = GIB;
/// A checkpoint every this many prefilled tokens.
pub const CKPT_GRID: u64 = crate::ckpt::CKPT_GRID as u64;
/// Newest checkpoints kept per slot for F32 KV (`kv_bits == 32`).
pub const CKPT_KEEP: u64 = crate::ckpt::CKPT_KEEP as u64;
/// Newest checkpoints kept per slot for compact KV (`<= 16`-bit: `F16`/`BF16`/`Q8`).
pub const CKPT_KEEP_COMPACT: u64 = crate::ckpt::CKPT_KEEP_COMPACT as u64;

/// Checkpoints kept per slot for KV width `kv_bits` (`12` when `<= 16`, `6` when `> 16`).
pub const fn ckpt_keep_for_bits(kv_bits: u32) -> u64 {
    crate::ckpt::ckpt_keep_for_bits(kv_bits) as u64
}

/// What the bill is for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Params {
    /// Context tokens per slot.
    pub ctx: u64,
    /// Request slots.
    pub slots: u64,
    /// K/V bits: 8 (Q8), 16 (BF16/F16), or 32 (F32).
    pub kv_bits: u32,
    /// FP32 linear activations (`act=f32`, Option A) use the larger F32 scratch pool.
    pub act_f32: bool,
    /// `model.visual.*` is billed.
    pub vision: bool,
    /// The drafter in `<pack>/dflash2/`, when present and not turned off.
    pub drafter: Option<DrafterFacts>,
    /// Idle prefill chunk size in rows (`<= 2048` bills `SCRATCH_TEXT*`; `> 2048` bills `SCRATCH_TEXT*_4K`).
    pub prefill_chunk: u32,
}

/// The drafter's figures, read from `dflash2/config.json` and the header of `dflash2/model.safetensors`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrafterFacts {
    /// Bytes of every tensor as stored (BF16).
    pub weight_bytes: u64,
    /// Tensors (each one device buffer).
    pub tensors: u64,
    /// Bytes of one request's ring: layers × (K, V) × kv heads × head size × 2 B × (sliding window − 1).
    pub ring_bytes: u64,
}

impl DrafterFacts {
    /// Reads `dir` (`<pack>/dflash2`): headers only, defaulting to INT8 drafter weights + optional
    /// `hot_vocab.json` draft head.
    pub fn read(dir: &Path) -> Result<DrafterFacts, String> {
        Self::read_with_dtype(dir, true)
    }

    /// Reads `dir` (`<pack>/dflash2`) for either `int8_weights = true` (`DeviceWeights::from_loaded_i8`)
    /// or `int8_weights = false` (`DeviceWeights::from_loaded` BF16), plus optional `hot_vocab.json`.
    pub fn read_with_dtype(dir: &Path, int8_weights: bool) -> Result<DrafterFacts, String> {
        let cfg_path = dir.join("config.json");
        let text = std::fs::read_to_string(&cfg_path)
            .map_err(|e| format!("{}: {e}", cfg_path.display()))?;
        let v: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", cfg_path.display()))?;
        let u = |k: &str| {
            v.get(k)
                .and_then(serde_json::Value::as_u64)
                .ok_or_else(|| format!("{}: no {k}", cfg_path.display()))
        };
        let (layers, kv_heads, head_dim, window, hidden) = (
            u("num_hidden_layers")?,
            u("num_key_value_heads")?,
            u("head_dim")?,
            u("sliding_window")?,
            u("hidden_size")?,
        );
        let w_path = dir.join("model.safetensors");
        let shard = safetensors_mmap::Shard::open(&w_path)
            .map_err(|e| format!("{}: {e}", w_path.display()))?;
        let mut weight_bytes = 0u64;
        let mut tensors = 0u64;
        for t in shard.tensors() {
            if int8_weights && dflash::forward::is_quantized_tensor(&t.name) && t.shape.len() == 2 {
                let out = t.shape[0];
                let inp = t.shape[1];
                weight_bytes += (out * inp).max(4) + (out * 2).max(4);
                tensors += 2;
            } else {
                weight_bytes += t.len().max(4);
                tensors += 1;
            }
        }
        let hv_path = dir.join(dflash::HOT_VOCAB);
        if hv_path.symlink_metadata().is_ok() {
            let hv_bytes =
                std::fs::read(&hv_path).map_err(|e| format!("{}: {e}", hv_path.display()))?;
            let ids: Vec<u32> = serde_json::from_slice(&hv_bytes)
                .map_err(|e| format!("{}: {e}", hv_path.display()))?;
            let hot_n = ids.len() as u64;
            weight_bytes += (hot_n * (hidden / 2)).max(4) + (hot_n * 2).max(4) + (hot_n * 4).max(4);
            tensors += 3;
        }
        Ok(DrafterFacts {
            weight_bytes,
            tensors,
            ring_bytes: layers * 2 * kv_heads * head_dim * 2 * window.saturating_sub(1),
        })
    }
}

/// One line of the bill.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Term {
    pub name: &'static str,
    /// What the bill counts (weights: rounded per buffer).
    pub bytes: u64,
    /// The exact bytes (weights: the sum of the buffers' sizes; state: equal to `bytes`).
    pub exact: u64,
    /// Device buffers behind the term (0 for estimates).
    pub buffers: u64,
    /// How the term was formed.
    pub note: String,
    /// True for estimated scratch terms.
    pub estimate: bool,
}

/// The bill: its terms and their sum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bill {
    pub params: Params,
    pub terms: Vec<Term>,
}

impl Bill {
    /// The sum of every term.
    pub fn total(&self) -> u64 {
        self.terms.iter().map(|t| t.bytes).sum()
    }

    /// The term named `name`.
    pub fn term(&self, name: &str) -> Option<&Term> {
        self.terms.iter().find(|t| t.name == name)
    }

    /// Bytes of the terms whose names start with `prefix`.
    pub fn sum_of(&self, prefix: &str) -> u64 {
        self.terms
            .iter()
            .filter(|t| t.name.starts_with(prefix))
            .map(|t| t.bytes)
            .sum()
    }

    /// One line per term and the total, in GiB (the preflight's `bill:` block).
    pub fn lines(&self) -> Vec<String> {
        let g = |b: u64| b as f64 / GIB as f64;
        let mut out = vec![format!(
            "bill: family=inkling2 ctx {} slots {} kv={} vision={} drafter={}",
            self.params.ctx,
            self.params.slots,
            self.params.kv_bits,
            if self.params.vision { "billed" } else { "off" },
            if self.params.drafter.is_some() {
                "present"
            } else {
                "none"
            },
        )];
        for t in &self.terms {
            out.push(format!(
                "  {:<18} {:>8.3} GiB{}  {}",
                t.name,
                g(t.bytes),
                if t.estimate { " [E]" } else { "    " },
                t.note
            ));
        }
        out.push(format!("  {:<18} {:>8.3} GiB", "total", g(self.total())));
        out
    }
}

fn round_up(b: u64) -> u64 {
    b.max(4).div_ceil(ROUND) * ROUND
}

#[derive(Default)]
struct Walk {
    exact: u64,
    rounded: u64,
    buffers: u64,
    largest: u64,
}

impl Walk {
    fn buf(&mut self, bytes: u64) {
        let b = bytes.max(4);
        self.exact += b;
        self.rounded += round_up(b);
        self.buffers += 1;
        self.largest = self.largest.max(b);
    }
}

/// The text model's (`text: true`) or the vision tower's weights buffers for an `hrnax-v1` pack,
/// matching `Model::load`, `Layer::load`, `Moe::load`, `VisionTower::load`, and `Uploader`'s
/// shared-`su` deduplication to the exact byte and buffer count.
fn weights_walk_hrnax(pack: &HrnaxPack, text: bool) -> Walk {
    let mut w = Walk::default();
    let prefix = if text { "model.llm." } else { "model.visual." };
    let elems = |shape: &[u64]| shape.iter().product::<u64>();

    let mut ctrl: BTreeMap<String, u64> = BTreeMap::new();
    let mut looped_layers: Vec<String> = Vec::new();
    let mut sliding_layers: BTreeSet<String> = BTreeSet::new();
    let mut hidden: u64 = 0;

    for tv in &pack.admission().tensors {
        if !matches!(tv.class, TensorClass::Plain(_)) {
            continue;
        }
        let e = pack.entry(tv.id);
        let n = e.name.as_str();
        if !n.starts_with(prefix) {
            continue;
        }
        if n == "model.llm.embed_norm.weight" && !e.shape.is_empty() {
            hidden = e.shape[0];
        }
        let layer = |name: &str| -> String {
            name.split('.').take(4).collect::<Vec<_>>().join(".") // model.llm.layers.{l}
        };
        if !text {
            w.buf(e.len());
            continue;
        }
        if n.contains(".controllers.") {
            let leaf = n.rsplit('.').next().unwrap_or_default();
            let group = if n.contains(".controllers.mlp.") {
                "mlp"
            } else {
                "qkv"
            };
            *ctrl
                .entry(format!("{}|{group}|{leaf}", layer(n)))
                .or_default() += e.len();
            if n.contains(".controllers.attn.down_weight") {
                looped_layers.push(layer(n));
            }
        } else if n.ends_with(".attn_norm.weight") {
            sliding_layers.insert(layer(n));
            w.buf(4 * elems(&e.shape));
        } else if n.ends_with(".q_input_norm.weight") {
            w.buf(3 * 4 * elems(&e.shape));
        } else if n.ends_with(".k_input_norm.weight") || n.ends_with(".v_input_norm.weight") {
        } else if n.contains(".attn_res.") {
            w.buf(4 * elems(&e.shape));
        } else if n.contains(".middle_cycle_cross_pass_") {
        } else {
            w.buf(e.len());
        }
    }
    for b in ctrl.values() {
        w.buf(*b);
    }
    if text {
        for l in &looped_layers {
            w.buf(4 * 4 * hidden); // q_all (q_qkv + q_mlp stacked)
            if sliding_layers.contains(l) {
                w.buf(3 * 4 * hidden); // attn_q3
            }
        }
    }

    // Dense HR-NAX linears: `hrq_w`, `hrq_s`, and deduplicated unique `hrq_su`.
    let mut seen_su: BTreeSet<TensorId> = BTreeSet::new();
    for g in &pack.admission().dense_groups {
        if !g.base.starts_with(prefix) {
            continue;
        }
        w.buf(pack.entry(g.w).len());
        w.buf(pack.entry(g.s).len());
        if seen_su.insert(g.su) {
            w.buf(pack.entry(g.su).len());
        }
    }

    // `hrnax-v4` Zipf-split unembed head (`w_t8`, `s_t8`, `w_t4`, `s_t4`, `su`, `vocab_perm`): 6 buffers.
    if let Some(z) = &pack.admission().zipf_head
        && z.base.starts_with(prefix)
    {
        w.buf(pack.entry(z.w_t8).len());
        w.buf(pack.entry(z.s_t8).len());
        w.buf(pack.entry(z.w_t4).len());
        w.buf(pack.entry(z.s_t4).len());
        w.buf(pack.entry(z.su).len());
        w.buf(pack.entry(z.vocab_perm).len());
    }

    // Stacked HR-NAX routed-expert banks: 6 device buffers per bank.
    for b in &pack.admission().expert_banks {
        if !b.prefix.starts_with(prefix) {
            continue;
        }
        for id in b.members() {
            w.buf(pack.entry(id).len());
        }
    }

    // Native `hrnax-v3` expert banks (`Uploader::native_bank_streamed`): per matrix the codes and
    // block scales as stored, plus NVFP4 `g` (`F32 [E]`, from amax / denom) or MXFP8 `rexp`
    // (`U8 [E * N]`, per-row largest E8M0 byte): 6 device buffers per bank. `amax` and the
    // denominator are read at load, not kept.
    for b in &pack.admission().native_banks {
        if !b.prefix.starts_with(prefix) {
            continue;
        }
        let e = u64::from(b.experts);
        for (codes, scale, n) in [
            (b.w13, b.w13_scale, 2 * u64::from(b.inter)),
            (b.w2, b.w2_scale, u64::from(b.hidden)),
        ] {
            w.buf(pack.entry(codes).len());
            w.buf(pack.entry(scale).len());
            w.buf(match b.format {
                NativeFormat::Nvfp4 => 4 * e,
                NativeFormat::Mxfp8 => e * n,
            });
        }
    }
    w
}

/// The largest single weights buffer of an `hrnax-v1` Inkling 2 pack (for `max_buffer_length`).
pub fn largest_buffer_hrnax(pack: &HrnaxPack) -> u64 {
    weights_walk_hrnax(pack, true)
        .largest
        .max(weights_walk_hrnax(pack, false).largest)
}

/// The memory bill for an `hrnax-v1` pack named by `cfg` and `pack`, served with `p`.
pub fn bill_hrnax(
    cfg: &Config,
    text: &TextConfig,
    pack: &HrnaxPack,
    p: &Params,
) -> Result<Bill, String> {
    let kv_elem = match p.kv_bits {
        8 => Elem::U8,
        16 => Elem::BF16,
        32 => Elem::F32,
        other => {
            return Err(format!(
                "kv {other}: only 8-bit Q8, 16-bit BF16/F16, and 32-bit F32 stores are supported"
            ));
        }
    };
    bill_hrnax_elem(cfg, text, pack, p, kv_elem)
}

/// [`bill_hrnax`] with an explicit KV storage element type (`Elem::U8`, `Elem::BF16`, `Elem::F16`, or `Elem::F32`).
pub fn bill_hrnax_elem(
    cfg: &Config,
    text: &TextConfig,
    pack: &HrnaxPack,
    p: &Params,
    kv_elem: Elem,
) -> Result<Bill, String> {
    let tw = weights_walk_hrnax(pack, true);
    let vw = weights_walk_hrnax(pack, false);
    bill_with_walks(cfg, text, tw, vw, p, kv_elem)
}

fn bill_with_walks(
    cfg: &Config,
    text: &TextConfig,
    tw: Walk,
    mut vw: Walk,
    p: &Params,
    kv_elem: Elem,
) -> Result<Bill, String> {
    if p.slots == 0 {
        return Err("slots must be at least 1".into());
    }
    let kv_label = match kv_elem {
        Elem::U8 => "Q8",
        Elem::BF16 => "BF16",
        Elem::F16 => "F16",
        Elem::F32 => "F32",
        other => {
            return Err(format!(
                "kv {other:?}: only U8 (Q8), BF16, F16, and F32 stores are supported"
            ));
        }
    };
    let gib = |b: u64| b as f64 / GIB as f64;
    let mut terms = Vec::new();
    terms.push(Term {
        name: "weights.text",
        bytes: tw.rounded,
        exact: tw.exact,
        buffers: tw.buffers,
        note: format!(
            "model.llm.*: {} buffers, {} B exact, each rounded to 16 KiB",
            tw.buffers, tw.exact
        ),
        estimate: false,
    });
    // `VisionTower::load` also allocates one F32 `inv_freq` buffer of `head_dim / 4` values (`BufKind::Weights`).
    vw.buf(u64::from(cfg.vision.head_dim() / 4) * 4);
    terms.push(Term {
        name: "weights.vision",
        bytes: if p.vision { vw.rounded } else { 0 },
        exact: if p.vision { vw.exact } else { 0 },
        buffers: if p.vision { vw.buffers } else { 0 },
        note: if p.vision {
            format!(
                "model.visual.*: {} buffers, {} B exact, each rounded to 16 KiB",
                vw.buffers, vw.exact
            )
        } else {
            "vision off".into()
        },
        estimate: false,
    });
    let (dw, dr) = match &p.drafter {
        Some(d) => (
            Term {
                name: "drafter.weights",
                bytes: d.weight_bytes + d.tensors * ROUND,
                exact: d.weight_bytes,
                buffers: d.tensors,
                note: format!("dflash2/: {} buffers", d.tensors),
                estimate: false,
            },
            d.ring_bytes,
        ),
        None => (
            Term {
                name: "drafter.weights",
                bytes: 0,
                exact: 0,
                buffers: 0,
                note: "no drafter".into(),
                estimate: false,
            },
            0,
        ),
    };
    terms.push(dw);

    let cap = u32::try_from(p.ctx).map_err(|_| format!("ctx {} is too large", p.ctx))?;
    let spec = store_spec(text, cap, kv_elem).map_err(|e| e.to_string())?;
    let es = spec.elem.size() as u64;
    let w = u64::from(spec.kv_width);
    let nfull = spec.full.iter().filter(|&&f| f).count() as u64;
    let nslide = spec.full.len() as u64 - nfull;
    let (full_kv, full_kv_row_bytes, full_kv_bufs) = if spec.q8() {
        let row_bytes = crate::store8::bytes_per_row(spec.kv_width);
        (
            nfull * u64::from(spec.capacity) * row_bytes,
            row_bytes,
            4u64,
        )
    } else {
        (
            nfull * 2 * es * w * u64::from(spec.capacity),
            2 * es * w,
            2u64,
        )
    };
    let ring_elem = spec.ring_elem();
    let ring_es = ring_elem.size() as u64;
    let ring_label = match ring_elem {
        Elem::BF16 => "BF16",
        Elem::F16 => "F16",
        Elem::F32 => "F32",
        _ => kv_label,
    };
    let rings = nslide * 2 * ring_es * w * u64::from(spec.ring_rows());
    let tails: u64 = spec.full.len() as u64
        * Tail::ALL
            .iter()
            .map(|&t| 4 * u64::from(spec.tail_width(t)) * u64::from(spec.conv_k - 1 + spec.spare))
            .sum::<u64>();
    debug_assert_eq!(full_kv + rings + tails, spec.bytes());
    let s = p.slots;
    let state = |name: &'static str, one: u64, buffers: u64, note: String| Term {
        name,
        bytes: s * one,
        exact: s * one,
        buffers,
        note,
        estimate: false,
    };
    let full_note = if spec.q8() {
        format!(
            "{s} × {} tokens × {nfull} full visits × (K+V) {full_kv_row_bytes} B Q8 (codes + F32 scales/{})",
            p.ctx,
            crate::store8::group(spec.kv_width),
        )
    } else {
        format!(
            "{s} × {} tokens × {nfull} full visits × (K+V) {full_kv_row_bytes} B {kv_label}",
            p.ctx,
        )
    };
    terms.push(state(
        "kv.full",
        full_kv,
        s * nfull * full_kv_bufs,
        full_note,
    ));
    terms.push(state(
        "kv.rings",
        rings,
        s * nslide * 2,
        format!(
            "{s} × {nslide} sliding visits × {} rows × {} B {ring_label}",
            spec.ring_rows(),
            2 * ring_es * w
        ),
    ));
    terms.push(state(
        "kv.tails",
        tails,
        s * 8,
        format!(
            "{s} × {} visits × 4 tails × {} rows F32",
            spec.full.len(),
            spec.conv_k - 1 + spec.spare
        ),
    ));
    terms.push(state(
        "drafter.rings",
        dr,
        0,
        if dr > 0 {
            format!("{s} × {} B", dr)
        } else {
            "no drafter".into()
        },
    ));
    let n_ckpt = crate::ckpt::keep_for_kv(kv_elem) as u64;
    let ckpt_state = crate::ckpt::bytes(&spec);
    let one_ckpt = ckpt_state + dr;
    let ckpt_bufs = if dr == 0 {
        s * n_ckpt * (nslide * 2 + spec.full.len() as u64 * 4)
    } else {
        0
    };
    let ckpt_note = if dr > 0 {
        format!(
            "{s} × {n_ckpt} × (ckpt {ckpt_state} B + drafter ring {dr} B = {:.3} GiB); every {CKPT_GRID}, keep {n_ckpt} (min-gap)",
            gib(one_ckpt)
        )
    } else {
        format!(
            "{s} × {n_ckpt} × {ckpt_state} B ({:.3} GiB); every {CKPT_GRID}, keep {n_ckpt} (min-gap)",
            gib(one_ckpt)
        )
    };
    terms.push(state(
        "checkpoints",
        n_ckpt * one_ckpt,
        ckpt_bufs,
        ckpt_note,
    ));
    let (scratch_text, scratch_note) = match (p.prefill_chunk > 2048, p.act_f32) {
        (false, true) => (
            SCRATCH_TEXT_F32,
            "2,048-row F32 prefill + 64-row batch decode/drafter scratch (measured 3.235 GiB + drafter)",
        ),
        (false, false) => (
            SCRATCH_TEXT,
            "2,048-row prefill + 64-row batch decode/drafter scratch (measured 2.203 GiB + drafter)",
        ),
        (true, true) => (
            SCRATCH_TEXT_F32_4K,
            "4096-row F32 prefill + 64-row batch decode/drafter scratch",
        ),
        (true, false) => (
            SCRATCH_TEXT_4K,
            "4096-row prefill + 64-row batch decode/drafter scratch",
        ),
    };
    terms.push(Term {
        name: "scratch.text",
        bytes: scratch_text,
        exact: scratch_text,
        buffers: 0,
        note: scratch_note.into(),
        estimate: false,
    });
    terms.push(Term {
        name: "scratch.vision",
        bytes: if p.vision { SCRATCH_VISION } else { 0 },
        exact: if p.vision { SCRATCH_VISION } else { 0 },
        buffers: 0,
        note: if p.vision {
            format!(
                "one 4096 × 4096 image ({} visual layers)",
                cfg.vision.num_hidden_layers
            )
        } else {
            "vision off".into()
        },
        estimate: p.vision,
    });
    terms.push(Term {
        name: "safety",
        bytes: SAFETY,
        exact: SAFETY,
        buffers: 0,
        note: "load safety net".into(),
        estimate: false,
    });
    Ok(Bill {
        params: p.clone(),
        terms,
    })
}

/// Exact device bytes of one [`crate::store::SharedPrefix`] holding `prefix_tokens` rows across
/// all full-attention visits of `spec` (codes + F32 scales for Q8; `2 * elem.size()` for float).
pub fn shared_prefix_bytes(spec: &crate::store::StoreSpec, prefix_tokens: u32) -> u64 {
    let nfull = spec.full.iter().filter(|&&f| f).count() as u64;
    let per_visit_row = if spec.q8() {
        crate::store8::bytes_per_row(spec.kv_width)
    } else {
        2 * u64::from(spec.kv_width) * spec.elem.size() as u64
    };
    nfull * u64::from(prefix_tokens) * per_visit_row
}

/// Device buffers allocated by one [`crate::store::SharedPrefix`] (`4 * nfull` for Q8, `2 * nfull` otherwise).
pub fn shared_prefix_bufs(spec: &crate::store::StoreSpec) -> u64 {
    let nfull = spec.full.iter().filter(|&&f| f).count() as u64;
    nfull * if spec.q8() { 4 } else { 2 }
}

/// Default bounded pool cap for [`crate::store::SharedPrefixBank`]: `0` when `slots < 2`,
/// otherwise `1 × ctx` full-KV bytes (fits `2×256K` under 48 GiB and `8×256K` under 128 GiB).
pub fn shared_prefix_cap_bytes(spec: &crate::store::StoreSpec, slots: u64) -> u64 {
    if slots < 2 {
        0
    } else {
        shared_prefix_bytes(spec, spec.capacity)
    }
}

/// [`bill_hrnax_elem`] including an explicit bounded `shared_cap_bytes` pool term (`"shared_prefix"`
/// when `shared_cap_bytes > 0`).
pub fn bill_hrnax_shared_cap(
    cfg: &Config,
    text: &TextConfig,
    pack: &HrnaxPack,
    p: &Params,
    kv_elem: Elem,
    shared_cap_bytes: u64,
) -> Result<Bill, String> {
    let mut b = bill_hrnax_elem(cfg, text, pack, p, kv_elem)?;
    if shared_cap_bytes > 0 {
        let cap = u32::try_from(p.ctx).map_err(|_| format!("ctx {} is too large", p.ctx))?;
        let spec = store_spec(text, cap, kv_elem).map_err(|e| e.to_string())?;
        let bufs = shared_prefix_bufs(&spec);
        let gib = shared_cap_bytes as f64 / GIB as f64;
        let term = Term {
            name: "shared_prefix",
            bytes: shared_cap_bytes,
            exact: shared_cap_bytes,
            buffers: bufs,
            note: format!(
                "SharedPrefixBank cap {gib:.3} GiB ({bufs} bufs/entry, weak ref-counted)"
            ),
            estimate: false,
        };
        if let Some(pos) = b.terms.iter().position(|t| t.name == "scratch.text") {
            b.terms.insert(pos, term);
        } else {
            b.terms.push(term);
        }
    }
    Ok(b)
}
