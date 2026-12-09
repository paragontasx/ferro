//! One decoder layer and one **visit** of it on the GPU, exactly as the CPU twin
//! (`twin::forward`) computes it:
//!
//! ```text
//! n = rms(x)                                   (written straight into the block stack on a boundary layer)
//! attention inputs: layer 0 (x, x, x); else depth(blocks, n, attn_q)   1 query (sliding) or 3 (full)
//! passes 2, 3: q, k, v ← gate(·, messages)     the three gates as one grouped matmul chain
//! norms (one launch, `norm_split`): sliding one `attn_norm`, full `q_/k_/v_input_norm`
//! attention (T6): projections, static or dynamic K/V conv, clips (× τ on full visits), V norm, store put, attend,
//! o_proj; then the post-attention conv
//! boundary: blocks ← blocks ++ [n]; r = a      otherwise r = x + a
//! h = depth(blocks, rms(r), mlp_q); passes 2, 3: h ← gate(h, m_mlp); h = moe(norm_w(h)); post-MLP conv; x = r + h
//! ```
//!
//! Everything between the linears is FP32 (the reference keeps the stream, convs, depth reads and router in FP32);
//! K/V go to the store in its format (BF16 serving). A visit's launches are encoded into the caller's batch.

use gpu_rt::{Arg, Backend, Elem, View};
use hrnax_format::Tier;
use hrnax_kernels::{MoeConvSlice, RotatedInput, WaveProj};
use model_common::source::{PLAIN, WeightSource};
use model_common::{Cx, Linear, ModelError, Phase, Result, Uploader};
use ops::PlainWeight;

use crate::attend::{self, AttnIn, Geometry};
use crate::attend_multi::{self, MultiSlotIn};
use crate::gpu::{K, Kit, count, ty};
use crate::moe::{Moe, MoeSpec};
use crate::small::{self, Conv};
use crate::store::{Store, Tail};
use crate::twin::TextConfig;

/// Epsilon of the reference's unweighted RMS norms (`unweighted_rms_norm`'s default; `docs/inkling2-forward-notes.md` 3).
pub const RMS_EPS: f32 = 1e-6;

const NORM_SPLIT: K = K {
    name: "ik_norm_split",
    header: "",
    body: include_str!("../msl/norm_split.metal"),
    inputs: &["x", "w", "SS", "NW", "N", "d", "eps"],
    outputs: &["out"],
};

/// A message gate's three plain linears (§5.3), `groups` gates side by side: `down` `[g][rank][2d]`, `forget` and
/// `gain` `[g][d][rank]`.
pub struct GateW<B: Backend> {
    pub down: PlainWeight<B>,
    pub forget: PlainWeight<B>,
    pub gain: PlainWeight<B>,
}

/// A looped layer's message gates and its cross-pass queries (§5.2, forward notes 6).
pub struct Gates<B: Backend> {
    /// The q, k and v gates (checkpoint `controllers.{attn,k,v}`) as one grouped set.
    pub qkv: GateW<B>,
    /// `controllers.mlp`.
    pub mlp: GateW<B>,
    /// F32 `[3][d]`: the message queries of q, k, v.
    pub q_qkv: View<B>,
    /// F32 `[1][d]`: the message query of the expert input.
    pub q_mlp: View<B>,
    /// F32 `[4][d]`: `[q, k, v, mlp]` stacked for single-launch 1-row depth attention (T21).
    pub q_all: View<B>,
}

/// The K and V convs of a layer (§5.4, §5.5; U3 tap orders in the forward notes).
pub enum KvConvW<B: Backend> {
    /// Sliding layers: `[C][K]` each.
    Static { k: View<B>, v: View<B> },
    /// Full layers: `static_w` `[K][C]` and `weight_proj` `[H·K][d]` (F32 output) each.
    Dynamic {
        k_w: View<B>,
        v_w: View<B>,
        k_proj: PlainWeight<B>,
        v_proj: PlainWeight<B>,
    },
}

pub struct Layer<B: Backend> {
    pub index: usize,
    pub sliding: bool,
    /// `index mod block == 0`: the stream restarts here and `rms(x)` joins the blocks.
    pub boundary: bool,
    pub geo: Geometry,
    pub d: u32,
    pub kv_width: u32,
    pub conv_k: u32,
    pub eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub q: Linear<B>,
    pub k: Linear<B>,
    pub v: Linear<B>,
    pub r: Linear<B>,
    pub o: Linear<B>,
    pub gate: Linear<B>,
    pub sink: Linear<B>,
    /// `[hq][hd]`, `[hq][dr]`, `[dr][rel_len]`, as stored.
    pub q_scale: View<B>,
    pub rel_scale: View<B>,
    pub relp: View<B>,
    pub conv: KvConvW<B>,
    /// F32 `[1][d]` (sliding `attn_norm`) or `[3][d]` (full `q_/k_/v_input_norm`).
    pub attn_norms: View<B>,
    pub attn_sconv: View<B>,
    pub mlp_sconv: View<B>,
    pub mlp_norm: View<B>,
    pub moe: Moe<B>,
    /// Activation precision for native NVFP4/MXFP8 routed experts (`F16` or `F32`).
    pub native_act: Elem,
    /// F32 depth query of the attention input: `[1][d]` sliding, `[3][d]` full; none on layer 0.
    pub attn_q: Option<View<B>>,
    /// Sliding looped layers: the sliding query three times, `[3][d]`, so passes 2 and 3 gate q, k, v from one read.
    pub attn_q3: Option<View<B>>,
    /// F32 `[1][d]`.
    pub mlp_q: View<B>,
    /// Looped layers only.
    pub gates: Option<Gates<B>>,
}

/// How the final prefill visit (`L23`) may trim unread rows when `taps.is_none()` and
/// `logits != Logits::All`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TailTrim {
    /// `Logits::None`: compute only the rows needed to keep all 4 conv tails and full K/V store
    /// bit-identical (skips `x_out` and `final_norm`).
    ConvTailsOnly,
    /// `Logits::Last`: also compute exact `x_out[n - 1]` for the final norm and head row.
    LastRow,
}

/// What every visit of one forward shares.
pub struct Fwd<'a, B: Backend> {
    pub cx: &'a Cx<B>,
    pub kit: &'a Kit<B>,
    pub phase: Phase,
    /// New rows of this forward and the position of the first.
    pub rows: u32,
    pub pos0: u32,
    /// F32 `[rows]`: τ of the rows (full visits multiply q and r by it).
    pub tau: &'a View<B>,
    /// Optional tree verify tables (`None` for plain decode, chain verify, and prefill).
    pub tree: Option<crate::tree::TreeRun<'a, B>>,
    /// Host depths slice (`&tr.depths[..rows]`) matching `tree`, when `tree.is_some()`.
    pub tree_depths: Option<&'a [u32]>,
    /// Optional tail trim mode for the final prefill visit (`None` for decode, tracing, taps, or `Logits::All`).
    pub last_visit_trim: Option<TailTrim>,
}

impl<B: Backend> Fwd<'_, B> {
    fn f32(&self, batch: &mut B::Batch, len: u64) -> Result<View<B>> {
        self.cx.scratch(batch, Elem::F32, len)
    }

    /// Records `v<visit>.<name>` when the context traces (test seam).
    pub fn record(&self, batch: &mut B::Batch, v: usize, name: &str, x: &View<B>) -> Result<()> {
        self.cx.record(batch, || format!("v{v}.{name}"), x)
    }
}

/// Per-slot slice within a single- or multi-slot forward (`row_off .. row_off + rows` inside `0..f.rows`).
pub struct SlotSlice<'a, B: Backend> {
    pub store: &'a mut Store<B>,
    pub row_off: u32,
    pub rows: u32,
    pub pos0: u32,
    pub tree: Option<crate::tree::TreeRun<'a, B>>,
    pub tree_depths: Option<&'a [u32]>,
}

/// The residual stream of the new rows and their block stack (depth memory).
pub struct Stream<B: Backend> {
    /// F32 `[rows][d]`.
    pub x: View<B>,
    /// F32 `[4][rows][d]`: block `b` of every row at `b · rows · d`.
    pub stack: View<B>,
    /// Blocks in the stack.
    pub nb: u32,
}

/// The cross-pass bank of passes 2 and 3: the previous pass's later core blocks and its output (raw when `part_raw`,
/// else already unweighted-RMS-normalised).
pub struct Bank<B: Backend> {
    /// F32 `[nb][rows][d]`.
    pub stack: View<B>,
    pub nb: u32,
    /// F32 `[rows][d]`.
    pub part: View<B>,
    /// True when `part` holds raw `x` so `depth_rms_norm` normalises it inline (0-ULP identical to `pass_messages`).
    pub part_raw: bool,
}

fn f32_rows<B: Backend>(
    src: &dyn WeightSource,
    _up: &Uploader<B>,
    name: &str,
    shape: &[u64],
) -> Result<Vec<f32>> {
    Uploader::<B>::host_f32(src, name, PLAIN, shape)
}

fn upload_f32<B: Backend>(up: &Uploader<B>, v: &[f32]) -> Result<View<B>> {
    up.bytes(Elem::F32, &gpu_rt::elem::host::encode_f32(Elem::F32, v))
}

fn view_key<B: Backend>(b: &B, v: &View<B>) -> Option<(usize, u64, Elem, u64)> {
    let ptr = b.host_ptr(&v.buf)?;
    Some((ptr.addr().get(), v.offset, v.elem, v.len))
}

/// A plain `[out][in]` matrix as a matmul weight.
fn plain_w<B: Backend>(
    src: &dyn WeightSource,
    up: &Uploader<B>,
    name: &str,
    out_f: u32,
    in_f: u32,
) -> Result<PlainWeight<B>> {
    Ok(PlainWeight {
        w: up.plain(src, name, PLAIN, &[u64::from(out_f), u64::from(in_f)])?,
        groups: 1,
        out_features: out_f,
        in_features: in_f,
    })
}

/// `names.len()` plain `[out][in]` matrices of one dtype side by side as one grouped matmul weight.
fn grouped_w<B: Backend>(
    src: &dyn WeightSource,
    up: &Uploader<B>,
    names: &[String],
    out_f: u32,
    in_f: u32,
) -> Result<PlainWeight<B>> {
    let mut bytes = Vec::new();
    let mut elem = None;
    for name in names {
        let t = src
            .plain(name)
            .ok_or_else(|| ModelError::MissingWeight(name.clone()))?;
        let e = Uploader::<B>::check(name, &t, PLAIN, &[u64::from(out_f), u64::from(in_f)])?;
        if *elem.get_or_insert(e) != e {
            return Err(ModelError::WeightType {
                name: name.clone(),
                dtype: format!("{:?} (the other gates differ)", t.dtype),
            });
        }
        bytes.extend_from_slice(&t.bytes);
    }
    Ok(PlainWeight {
        w: up.bytes(elem.expect("one gate at least"), &bytes)?,
        groups: names.len() as u32,
        out_features: out_f,
        in_features: in_f,
    })
}

fn gate_w<B: Backend>(
    src: &dyn WeightSource,
    up: &Uploader<B>,
    p: &str,
    which: &[&str],
    d: u32,
    rank: u32,
) -> Result<GateW<B>> {
    let names = |leaf: &str| -> Vec<String> {
        which
            .iter()
            .map(|c| format!("{p}controllers.{c}.{leaf}"))
            .collect()
    };
    Ok(GateW {
        down: grouped_w(src, up, &names("down_weight"), rank, 2 * d)?,
        forget: grouped_w(src, up, &names("forget_weight"), d, rank)?,
        gain: grouped_w(src, up, &names("gain_weight"), d, rank)?,
    })
}

/// `cfg`'s geometry of layer `l` for T6's attention.
pub fn geometry(cfg: &TextConfig, l: usize) -> Geometry {
    let (hq, hkv, hd) = cfg.attn_geometry(l);
    Geometry {
        hq: hq as u32,
        hkv: hkv as u32,
        hd: hd as u32,
        dr: cfg.d_rel as u32,
        rel_len: cfg.rel_len(l) as u32,
        window: if cfg.sliding(l) { cfg.window as u32 } else { 0 },
        scale: (1.0 / (hd as f64).sqrt()) as f32,
    }
}

impl<B: Backend> Layer<B> {
    /// Layer `l` under its checkpoint names (`model.llm.layers.{l}.*`, `model.llm.attn_res.*`). `msg_queries` is the
    /// looped layer's `[q, k, v, mlp]` message queries (from `middle_cycle_cross_pass_{,kv_}queries`), else `None`.
    /// `act` sets the activation precision (`F16` or `F32`) for exact BF16 attention linears and
    /// native NVFP4/MXFP8 routed experts.
    pub fn load(
        cfg: &TextConfig,
        src: &dyn WeightSource,
        up: &Uploader<B>,
        cx: &Cx<B>,
        l: usize,
        msg_queries: Option<[Vec<f32>; 4]>,
        act: Elem,
    ) -> Result<Self> {
        let p = format!("model.llm.layers.{l}.");
        let sliding = cfg.sliding(l);
        let geo = geometry(cfg, l);
        let (hq, hkv, hd, dr) = (geo.hq, geo.hkv, geo.hd, geo.dr);
        let d = cfg.hidden as u32;
        let du = u64::from(d);
        let kvw = hkv * hd;
        let kk = cfg.conv_k as u32;
        let lin = |base: &str, i: u32, o: u32| Linear::load(src, up, &format!("{p}{base}"), i, o);
        // `hrnax-v3` `attn_tiers = bf16`: the six attention linears are the release's exact BF16.
        let attn_bf16 = src.attn_bf16(l as u32);
        let alin = |base: &str, i: u32, o: u32| -> Result<Linear<B>> {
            if attn_bf16 {
                let mut l = Linear::load_bf16(src, up, &format!("{p}{base}"), i, o)?;
                if let Linear::Bf16(ref mut b) = l {
                    b.act = act;
                }
                Ok(l)
            } else {
                lin(base, i, o)
            }
        };
        let conv_w = |name: &str, c: u32| -> Result<View<B>> {
            up.plain(
                src,
                &format!("{p}{name}"),
                PLAIN,
                &[u64::from(c), 1, u64::from(kk)],
            )
        };
        let conv = if sliding {
            KvConvW::Static {
                k: conv_w("attn.k_sconv.weight", kvw)?,
                v: conv_w("attn.v_sconv.weight", kvw)?,
            }
        } else {
            let sw = |c: &str| {
                up.plain(
                    src,
                    &format!("{p}attn.{c}_sconv.static_w"),
                    PLAIN,
                    &[u64::from(kk), u64::from(kvw)],
                )
            };
            let pj = |c: &str| {
                plain_w(
                    src,
                    up,
                    &format!("{p}attn.{c}_sconv.weight_proj"),
                    hkv * kk,
                    d,
                )
            };
            KvConvW::Dynamic {
                k_w: sw("k")?,
                v_w: sw("v")?,
                k_proj: pj("k")?,
                v_proj: pj("v")?,
            }
        };
        let norms: Vec<f32> = if sliding {
            f32_rows(src, up, &format!("{p}attn_norm.weight"), &[du])?
        } else {
            let mut v = Vec::new();
            for c in ["q", "k", "v"] {
                v.extend(f32_rows(
                    src,
                    up,
                    &format!("{p}{c}_input_norm.weight"),
                    &[du],
                )?);
            }
            v
        };
        let attn_q = if l == 0 {
            None
        } else {
            let nq: u64 = if sliding { 1 } else { 3 };
            let name = format!("model.llm.attn_res.attn_queries.{}", l - 1);
            let shape: Vec<u64> = if sliding { vec![du] } else { vec![nq, du] };
            Some(f32_rows(src, up, &name, &shape)?)
        };
        let looped = cfg.in_core(l);
        if looped != msg_queries.is_some() {
            return Err(ModelError::Shape(format!(
                "layer {l}: message queries given to a layer {}in the loop",
                if looped { "" } else { "not " }
            )));
        }
        if looped && l == 0 {
            return Err(ModelError::Shape(
                "a loop that starts at layer 0 (it has no attention query to gate)".into(),
            ));
        }
        let attn_q3 = match (&attn_q, looped && sliding) {
            (Some(q), true) => Some(upload_f32(up, &q.repeat(3))?),
            _ => None,
        };
        let gates = match msg_queries {
            Some([mq, mk, mv, mm]) => {
                let rank = cfg.gate_rank as u32;
                let all: Vec<f32> = [mq, mk, mv, mm].concat();
                let q_all = upload_f32(up, &all)?;
                let q_qkv = q_all.slice(0, 3 * du);
                let q_mlp = q_all.slice(3 * du, du);
                Some(Gates {
                    qkv: gate_w(src, up, &p, &["attn", "k", "v"], d, rank)?,
                    mlp: gate_w(src, up, &p, &["mlp"], d, rank)?,
                    q_qkv,
                    q_mlp,
                    q_all,
                })
            }
            None => None,
        };
        let moe = Moe::load(
            src,
            up,
            cx,
            &format!("{p}mlp"),
            &MoeSpec {
                experts: cfg.experts as u32,
                hidden: d,
                inter: cfg.inter as u32,
                top: cfg.topk as u32,
                route_scale: cfg.route_scale as f32,
                gate_cap: cfg.gate_cap as f32,
                up_cap: cfg.up_cap as f32,
            },
        )?;
        Ok(Layer {
            index: l,
            sliding,
            boundary: l.is_multiple_of(cfg.block),
            geo,
            d,
            kv_width: kvw,
            conv_k: kk,
            eps: cfg.eps as f32,
            qk_clip: cfg.qk_clip as f32,
            rel_clip: cfg.rel_clip as f32,
            q: alin("attn.wq_du", d, hq * hd)?,
            k: alin("attn.wk_dv", d, kvw)?,
            v: alin("attn.wv_dv", d, kvw)?,
            r: alin("attn.wr_du", d, hq * dr)?,
            o: alin("attn.wo_ud", hq * hd, d)?,
            gate: alin("attn.gate_attn", d, hq * hd)?,
            sink: lin("attn.attn_sink_proj", d, hq)?,
            q_scale: up.plain(
                src,
                &format!("{p}attn.q_l2_clip.scale"),
                PLAIN,
                &[u64::from(hq), u64::from(hd)],
            )?,
            rel_scale: up.plain(
                src,
                &format!("{p}attn.rel_l2_clip.scale"),
                PLAIN,
                &[u64::from(hq), u64::from(dr)],
            )?,
            relp: up.plain(
                src,
                &format!("{p}attn.rel_logits_proj.proj"),
                PLAIN,
                &[u64::from(dr), u64::from(geo.rel_len)],
            )?,
            conv,
            attn_norms: upload_f32(up, &norms)?,
            attn_sconv: conv_w("attn_sconv.weight", d)?,
            mlp_sconv: conv_w("mlp_sconv.weight", d)?,
            mlp_norm: up.plain(src, &format!("{p}mlp_norm.weight"), PLAIN, &[du])?,
            moe,
            native_act: act,
            attn_q: attn_q.map(|q| upload_f32(up, &q)).transpose()?,
            attn_q3,
            mlp_q: upload_f32(
                up,
                &f32_rows(
                    src,
                    up,
                    &format!("model.llm.attn_res.mlp_queries.{l}"),
                    &[du],
                )?,
            )?,
            gates,
        })
    }

    /// The message gate (§5.3) of `slots` gates side by side: `h`, `m` `[rows][slots][d]` F32 → a new view.
    fn gate(
        &self,
        f: &Fwd<'_, B>,
        batch: &mut B::Batch,
        w: &GateW<B>,
        slots: u32,
        h: &View<B>,
        m: &View<B>,
    ) -> Result<View<B>> {
        let (n, d) = (f.rows, self.d);
        let rows = n * slots;
        let len = u64::from(rows) * u64::from(d);
        let rank = w.down.out_features;
        if rank <= 128 && w.forget.w.elem == w.gain.w.elem {
            let dd = f.f32(batch, u64::from(rows) * u64::from(rank))?;
            let out = f.f32(batch, len)?;
            if (f.phase == Phase::Prefill || (n > 16 && f.kit.has_nax()))
                && !matches!(self.q, Linear::Plain(_))
            {
                small::msg_gate_down_prefill(
                    f.kit, batch, h, m, &w.down.w, n, slots, d, rank, RMS_EPS, &dd,
                )?;
                small::msg_gate_apply_prefill(
                    f.kit,
                    batch,
                    &dd,
                    &w.forget.w,
                    &w.gain.w,
                    h,
                    m,
                    n,
                    slots,
                    d,
                    rank,
                    &out,
                )?;
            } else {
                small::msg_gate_down(
                    f.kit, batch, h, m, &w.down.w, n, slots, d, rank, RMS_EPS, &dd,
                )?;
                small::msg_gate_apply(
                    f.kit,
                    batch,
                    &dd,
                    &w.forget.w,
                    &w.gain.w,
                    h,
                    m,
                    n,
                    slots,
                    d,
                    rank,
                    &out,
                )?;
            }
            return Ok(out);
        }
        let cat = f.f32(batch, 2 * len)?;
        small::msg_gate_in(f.kit, batch, h, m, rows, d, RMS_EPS, &cat)?;
        let dd = f.f32(batch, u64::from(rows) * u64::from(rank))?;
        f.cx.ops.matmul(batch, &w.down, &cat, n, &dd)?;
        let fo = f.f32(batch, len)?;
        f.cx.ops.matmul(batch, &w.forget, &dd, n, &fo)?;
        let gn = f.f32(batch, len)?;
        f.cx.ops.matmul(batch, &w.gain, &dd, n, &gn)?;
        let out = f.f32(batch, len)?;
        small::msg_gate_out(f.kit, batch, &fo, &gn, h, m, &out)?;
        Ok(out)
    }

    /// `out[s][row]` = norm of `x[row][s or 0]` with weight `s` or 0 (one launch for the visit's attention norms).
    #[allow(clippy::too_many_arguments)]
    fn norm_split(
        &self,
        f: &Fwd<'_, B>,
        batch: &mut B::Batch,
        x: &View<B>,
        src_slots: u32,
        out_slots: u32,
        out: &View<B>,
    ) -> Result<()> {
        let nw = (self.attn_norms.len / u64::from(self.d)) as u32;
        NORM_SPLIT.run(
            f.kit,
            batch,
            &[("OutT", ty(out.elem))],
            &[
                Arg::Buf(x),
                Arg::Buf(&self.attn_norms),
                Arg::scalar_u32(src_slots),
                Arg::scalar_u32(nw),
                Arg::scalar_u32(f.rows),
                Arg::scalar_u32(self.d),
                Arg::scalar_f32(self.eps),
            ],
            &[out],
            [count("norm split", u64::from(f.rows) * 256)?, out_slots, 1],
            [256, 1, 1],
        )?;
        Ok(())
    }

    /// Returns `[su_q, su_k, su_v]` when all 5 attention projections (`q, r, gate, k, v`) are
    /// `Linear::Hrnax` with width `d % 128 == 0 && d <= 4096` and compatible shared `su` vectors
    /// (`q/r/gate` share `su_q`; when `slots == 1`, `k/v` also share `su_q`).
    fn attn_hrnax_sus(&self, b: &B, slots: u32) -> Option<[&View<B>; 3]> {
        if !self.d.is_multiple_of(128) || self.d == 0 || self.d > 4096 {
            return None;
        }
        let (
            Linear::Hrnax(hq),
            Linear::Hrnax(hr),
            Linear::Hrnax(hg),
            Linear::Hrnax(hk),
            Linear::Hrnax(hv),
        ) = (&self.q, &self.r, &self.gate, &self.k, &self.v)
        else {
            return None;
        };
        if hq.in_features != self.d
            || hr.in_features != self.d
            || hg.in_features != self.d
            || hk.in_features != self.d
            || hv.in_features != self.d
        {
            return None;
        }
        let kq = view_key(b, &hq.su)?;
        if view_key(b, &hr.su)? != kq || view_key(b, &hg.su)? != kq {
            return None;
        }
        if slots == 1 {
            if view_key(b, &hk.su)? != kq || view_key(b, &hv.su)? != kq {
                return None;
            }
            Some([&hq.su, &hq.su, &hq.su])
        } else {
            Some([&hq.su, &hk.su, &hv.su])
        }
    }

    /// One visit (index `v` of the 48) over `s` for the open rows of `store`; `bank` on passes 2 and 3.
    pub fn visit(
        &self,
        f: &Fwd<'_, B>,
        batch: &mut B::Batch,
        store: &mut Store<B>,
        v: usize,
        s: &mut Stream<B>,
        bank: Option<&Bank<B>>,
    ) -> Result<()> {
        let mut one = [SlotSlice {
            store,
            row_off: 0,
            rows: f.rows,
            pos0: f.pos0,
            tree: f.tree,
            tree_depths: f.tree_depths,
        }];
        self.visit_slots(f, batch, &mut one, v, s, bank)
    }

    /// [`Self::visit`] generalized across one or more disjoint per-slot row slices (`sum(sl.rows) == f.rows`),
    /// sharing all weight-bound projections, norms, gates, and routed expert dispatches in one pass (Tier 2).
    pub fn visit_slots(
        &self,
        f: &Fwd<'_, B>,
        batch: &mut B::Batch,
        slot_slices: &mut [SlotSlice<'_, B>],
        v: usize,
        s: &mut Stream<B>,
        bank: Option<&Bank<B>>,
    ) -> Result<()> {
        self.visit_slots_io(
            f,
            batch,
            slot_slices,
            v,
            &s.x,
            &s.x,
            &s.stack,
            &mut s.nb,
            bank,
            None,
        )
    }

    /// [`Self::visit_slots`] with explicit `(x_in, x_out)` stream views (zero-copy prelude restart)
    /// and optional precomputed pass-wide cross-pass messages `(m3, mm)` (`hrnax-fuse`).
    #[allow(clippy::too_many_arguments)]
    pub fn visit_slots_io(
        &self,
        f: &Fwd<'_, B>,
        batch: &mut B::Batch,
        slot_slices: &mut [SlotSlice<'_, B>],
        v: usize,
        x_in: &View<B>,
        x_out: &View<B>,
        stack: &View<B>,
        nb: &mut u32,
        bank: Option<&Bank<B>>,
        pre_msgs: Option<(&View<B>, &View<B>)>,
    ) -> Result<()> {
        self.visit_slots_io_with_trim(
            f,
            batch,
            slot_slices,
            v,
            x_in,
            x_out,
            stack,
            nb,
            bank,
            pre_msgs,
            None,
        )
    }

    /// [`Self::visit_slots_io`] with optional final-visit prefill tail trimming (`tail_trim`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn visit_slots_io_with_trim(
        &self,
        f: &Fwd<'_, B>,
        batch: &mut B::Batch,
        slot_slices: &mut [SlotSlice<'_, B>],
        v: usize,
        x_in: &View<B>,
        x_out: &View<B>,
        stack: &View<B>,
        nb: &mut u32,
        bank: Option<&Bank<B>>,
        pre_msgs: Option<(&View<B>, &View<B>)>,
        tail_trim: Option<TailTrim>,
    ) -> Result<()> {
        let (cx, kit) = (f.cx, f.kit);
        let ops = &cx.ops;
        let b = cx.backend().as_ref();
        let (n, d) = (f.rows, self.d);
        let nd = u64::from(n) * u64::from(d);
        let un = u64::from(n);
        let scale = (1.0 / f64::from(d).sqrt()) as f32;
        let g = &self.geo;
        f.record(batch, v, "x", x_in)?;

        // n = rms(x); on a boundary layer it is the next block, written in place.
        if self.boundary && *nb >= ops::DEPTH_MAX_BLOCKS {
            return Err(ModelError::Shape(format!(
                "visit {v}: a fifth block (the depth read holds {})",
                ops::DEPTH_MAX_BLOCKS
            )));
        }
        let fast_depth = d.is_multiple_of(4) && d <= 8192;

        // Messages of passes 2 and 3 (reused from pass-wide `ik_pass_messages` when provided).
        let msgs = match (pre_msgs, bank, &self.gates) {
            (Some((m3, mm)), _, Some(gw)) => Some((m3.clone(), mm.clone(), gw)),
            (Some(_), _, None) => {
                return Err(ModelError::Shape(format!(
                    "visit {v} (layer {}): messages for a layer outside the loop",
                    self.index
                )));
            }
            (None, Some(bk), Some(gw)) => {
                let bs = bk.stack.slice(0, u64::from(bk.nb.max(1)) * nd);
                if fast_depth {
                    let m3 = f.f32(batch, 3 * nd)?;
                    let mm = f.f32(batch, nd)?;
                    small::depth_rms_norm(
                        kit,
                        batch,
                        &bs,
                        bk.nb,
                        &bk.part,
                        bk.part_raw,
                        RMS_EPS,
                        None,
                        n,
                        d,
                        &gw.q_all,
                        4,
                        scale,
                        None,
                        &m3,
                        Some(&mm),
                    )?;
                    Some((m3, mm, gw))
                } else if n == 1 {
                    let m4 = f.f32(batch, 4 * nd)?;
                    ops.depth_attn(batch, &bs, bk.nb, &bk.part, 1, d, &gw.q_all, 4, scale, &m4)?;
                    let m3 = m4.slice(0, 3 * nd);
                    let mm = m4.slice(3 * nd, nd);
                    Some((m3, mm, gw))
                } else {
                    let m3 = f.f32(batch, 3 * nd)?;
                    ops.depth_attn(batch, &bs, bk.nb, &bk.part, n, d, &gw.q_qkv, 3, scale, &m3)?;
                    let mm = f.f32(batch, nd)?;
                    ops.depth_attn(batch, &bs, bk.nb, &bk.part, n, d, &gw.q_mlp, 1, scale, &mm)?;
                    Some((m3, mm, gw))
                }
            }
            (None, None, _) => None,
            (None, Some(_), None) => {
                return Err(ModelError::Shape(format!(
                    "visit {v} (layer {}): messages for a layer outside the loop",
                    self.index
                )));
            }
        };

        // Attention inputs + norms (+ fused HR-NAX full-row rotation when attention is HR-NAX).
        let slots: u32 = if self.sliding && msgs.is_none() { 1 } else { 3 };
        let attn_sus = (!cx.tracing())
            .then(|| self.attn_hrnax_sus(b, slots))
            .flatten();
        let (qkv, attn_rot) = if let Some(q) = &self.attn_q
            && fast_depth
        {
            let stack_dst = self.boundary.then(|| stack.slice(u64::from(*nb) * nd, nd));
            let st = stack.slice(0, u64::from((*nb).max(1)) * nd);
            match &msgs {
                None => {
                    let nq = (q.len / u64::from(d)) as u32;
                    let qkv = f.f32(batch, u64::from(slots) * nd)?;
                    if let Some(sus) = attn_sus
                        && nq == slots
                    {
                        let hrnax = cx.hrnax()?;
                        let x_rot = hrnax.scratch(batch, Elem::F16, u64::from(slots) * nd)?;
                        let c_rot = hrnax.scratch(batch, Elem::F32, u64::from(slots) * un)?;
                        small::depth_rms_hfull(
                            kit,
                            batch,
                            &st,
                            *nb,
                            x_in,
                            RMS_EPS,
                            stack_dst.as_ref(),
                            n,
                            d,
                            q,
                            nq,
                            scale,
                            &self.attn_norms,
                            self.eps,
                            sus,
                            &qkv,
                            &x_rot,
                            &c_rot,
                        )?;
                        (qkv, Some((x_rot, c_rot, slots)))
                    } else {
                        small::depth_rms_norm(
                            kit,
                            batch,
                            &st,
                            *nb,
                            x_in,
                            true,
                            RMS_EPS,
                            stack_dst.as_ref(),
                            n,
                            d,
                            q,
                            nq,
                            scale,
                            Some((&self.attn_norms, self.eps)),
                            &qkv,
                            None,
                        )?;
                        (qkv, None)
                    }
                }
                Some((m3, _, gw)) => {
                    let (dq, nq) = match &self.attn_q3 {
                        Some(q3) => (q3, 3u32),
                        None => (q, (q.len / u64::from(d)) as u32),
                    };
                    if nq != 3 {
                        return Err(ModelError::Shape(format!(
                            "visit {v}: {nq} attention inputs to gate"
                        )));
                    }
                    let ain = f.f32(batch, 3 * nd)?;
                    small::depth_rms_norm(
                        kit,
                        batch,
                        &st,
                        *nb,
                        x_in,
                        true,
                        RMS_EPS,
                        stack_dst.as_ref(),
                        n,
                        d,
                        dq,
                        3,
                        scale,
                        None,
                        &ain,
                        None,
                    )?;
                    let gated = self.gate(f, batch, &gw.qkv, 3, &ain, m3)?;
                    let qkv = f.f32(batch, u64::from(slots) * nd)?;
                    if let Some(sus) = attn_sus
                        && slots == 3
                    {
                        let hrnax = cx.hrnax()?;
                        let x_rot = hrnax.scratch(batch, Elem::F16, 3 * nd)?;
                        let c_rot = hrnax.scratch(batch, Elem::F32, 3 * un)?;
                        small::norm_hfull(
                            kit,
                            batch,
                            &gated,
                            &self.attn_norms,
                            sus,
                            n,
                            d,
                            3,
                            RMS_EPS,
                            self.eps,
                            None,
                            &qkv,
                            &x_rot,
                            &c_rot,
                        )?;
                        (qkv, Some((x_rot, c_rot, 3)))
                    } else {
                        self.norm_split(f, batch, &gated, 3, slots, &qkv)?;
                        (qkv, None)
                    }
                }
            }
        } else if self.attn_q.is_none()
            && msgs.is_none()
            && slots == 1
            && let Some(sus) = attn_sus
        {
            // Layer 0 (v0): fuse unweighted rms(x) -> stack[0] + attn_norm -> qkv + hfull(qkv) into 1 dispatch.
            let stack_dst = self.boundary.then(|| stack.slice(u64::from(*nb) * nd, nd));
            let qkv = f.f32(batch, nd)?;
            let hrnax = cx.hrnax()?;
            let x_rot = hrnax.scratch(batch, Elem::F16, nd)?;
            let c_rot = hrnax.scratch(batch, Elem::F32, un)?;
            small::norm_hfull(
                kit,
                batch,
                x_in,
                &self.attn_norms,
                sus,
                n,
                d,
                1,
                RMS_EPS,
                self.eps,
                stack_dst.as_ref(),
                &qkv,
                &x_rot,
                &c_rot,
            )?;
            (qkv, Some((x_rot, c_rot, 1)))
        } else {
            let normed = if self.boundary {
                stack.slice(u64::from(*nb) * nd, nd)
            } else {
                f.f32(batch, nd)?
            };
            ops.rms_norm(batch, x_in, n, d, None, RMS_EPS, &normed)?;
            let (ain, ain_slots) = match (&self.attn_q, msgs.is_some()) {
                (None, _) => (x_in.clone(), 1),
                (Some(q), with_msgs) => {
                    let (q, nq) = match (&self.attn_q3, with_msgs) {
                        (Some(q3), true) => (q3, 3),
                        _ => (q, (q.len / u64::from(d)) as u32),
                    };
                    let out = f.f32(batch, u64::from(nq) * nd)?;
                    let st = stack.slice(0, u64::from((*nb).max(1)) * nd);
                    ops.depth_attn(batch, &st, *nb, &normed, n, d, q, nq, scale, &out)?;
                    (out, nq)
                }
            };
            let (ain, ain_slots) = match &msgs {
                Some((m3, _, gw)) => {
                    if ain_slots != 3 {
                        return Err(ModelError::Shape(format!(
                            "visit {v}: {ain_slots} attention inputs to gate"
                        )));
                    }
                    (self.gate(f, batch, &gw.qkv, 3, &ain, m3)?, 3)
                }
                None => (ain, ain_slots),
            };
            let qkv = f.f32(batch, u64::from(slots) * nd)?;
            self.norm_split(f, batch, &ain, ain_slots, slots, &qkv)?;
            (qkv, None)
        };
        let part = |i: u64| qkv.slice(if slots == 3 { i * nd } else { 0 }, nd);
        let (q_n, k_n, v_n) = (part(0), part(1), part(2));

        let tail_len = self.conv_k.saturating_sub(1);
        let trim = tail_trim.and_then(|mode| {
            if f.phase != Phase::Prefill
                || cx.tracing()
                || slot_slices.len() != 1
                || self.boundary
                || msgs.is_some()
                || tail_len == 0
            {
                return None;
            }
            let keep_moe = match mode {
                TailTrim::ConvTailsOnly => tail_len,
                TailTrim::LastRow => tail_len + 1,
            };
            let keep_attn = tail_len + keep_moe;
            (n > keep_attn).then_some((mode, keep_attn, keep_moe))
        });
        let q_rows = trim.map_or(n, |(_, ka, _)| ka);
        let q_off = n - q_rows;
        let qu = u64::from(q_rows);
        let q_n_in = if q_off == 0 {
            q_n.clone()
        } else {
            q_n.slice(u64::from(q_off) * u64::from(d), qu * u64::from(d))
        };

        // Attention (§5.4). Wave-schedule all independent projections (dyn conv projs, Q, R, Gate, K, V, Sink)
        // in ONE single barrier wave (no separate hfull barrier when Stage 1 pre-rotated!).
        let (hq, hkv, hd, dr) = (g.hq, g.hkv, g.hd, g.dr);
        let qlen = qu * u64::from(hq) * u64::from(hd);
        let kvlen = un * u64::from(self.kv_width);
        let dyn_taps = match &self.conv {
            KvConvW::Static { .. } => None,
            KvConvW::Dynamic { .. } => {
                let taps = un * u64::from(hkv) * u64::from(self.conv_k);
                let kt = f.f32(batch, taps)?;
                let vt = f.f32(batch, taps)?;
                Some((kt, vt))
            }
        };
        let qp = f.f32(batch, qlen)?;
        let rp = f.f32(batch, qu * u64::from(hq) * u64::from(dr))?;
        let gt = f.f32(batch, qlen)?;
        let sink = f.f32(batch, qu * u64::from(hq))?;
        let kp = f.f32(batch, kvlen)?;
        let vp = f.f32(batch, kvlen)?;
        let promote_bf16 = |p: &PlainWeight<B>, act: Elem| -> Linear<B> {
            if (self.q.is_bf16() || self.q.is_hrnax())
                && cx.hrnax.is_some()
                && (f.phase == Phase::Decode || cx.has_nax())
                && p.groups == 1
                && p.w.elem == Elem::BF16
                && p.in_features > 0
                && p.in_features.is_multiple_of(128)
                && matches!(act, Elem::F32 | Elem::F16 | Elem::BF16)
            {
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
                    act,
                })
            } else {
                Linear::Plain(PlainWeight {
                    w: p.w.clone(),
                    groups: p.groups,
                    out_features: p.out_features,
                    in_features: p.in_features,
                })
            }
        };
        let sink_opt = match &self.sink {
            Linear::Plain(p) => Some(promote_bf16(p, q_n.elem)),
            _ => None,
        };
        let sink_lin = sink_opt.as_ref().unwrap_or(&self.sink);
        let dyn_lins = match &self.conv {
            KvConvW::Dynamic { k_proj, v_proj, .. } => Some((
                promote_bf16(k_proj, k_n.elem),
                promote_bf16(v_proj, v_n.elem),
            )),
            KvConvW::Static { .. } => None,
        };
        if let Some((x_rot, c_rot, rot_slots)) = &attn_rot {
            let hrnax = cx.hrnax()?;
            let hphase = match f.phase {
                Phase::Decode => hrnax_kernels::Phase::Decode,
                Phase::Prefill => hrnax_kernels::Phase::Prefill,
            };
            let (
                Linear::Hrnax(lq),
                Linear::Hrnax(lr),
                Linear::Hrnax(lg),
                Linear::Hrnax(lk),
                Linear::Hrnax(lv),
            ) = (&self.q, &self.r, &self.gate, &self.k, &self.v)
            else {
                unreachable!("attn_rot requires all 5 attention projections to be Hrnax");
            };
            let xr0 = x_rot.slice(0, nd);
            let c0 = c_rot.slice(0, un);
            let (xr0_q, c0_q) = if q_off == 0 {
                (xr0.clone(), c0.clone())
            } else {
                (
                    xr0.slice(u64::from(q_off) * u64::from(d), qu * u64::from(d)),
                    c0.slice(u64::from(q_off), qu),
                )
            };
            let (xr1, c1, xr2, c2) = if *rot_slots == 3 {
                (
                    x_rot.slice(nd, nd),
                    c_rot.slice(un, un),
                    x_rot.slice(2 * nd, nd),
                    c_rot.slice(2 * un, un),
                )
            } else {
                (xr0.clone(), c0.clone(), xr0.clone(), c0.clone())
            };
            let r0 = RotatedInput {
                x_rot: &xr0_q,
                c: &c0_q,
            };
            let r1 = RotatedInput {
                x_rot: &xr1,
                c: &c1,
            };
            let r2 = RotatedInput {
                x_rot: &xr2,
                c: &c2,
            };
            if f.phase == Phase::Decode
                && (n <= 16 || !cx.has_nax())
                && matches!(lq.tier, Tier::T8 | Tier::T4)
                && lr.tier == lq.tier
                && lg.tier == lq.tier
                && lk.tier == lq.tier
                && lv.tier == lq.tier
            {
                hrnax.project_wave_prerotated(
                    batch,
                    &[
                        WaveProj {
                            lin: lq,
                            rot: r0,
                            out: &qp,
                        },
                        WaveProj {
                            lin: lr,
                            rot: r0,
                            out: &rp,
                        },
                        WaveProj {
                            lin: lg,
                            rot: r0,
                            out: &gt,
                        },
                        WaveProj {
                            lin: lk,
                            rot: r1,
                            out: &kp,
                        },
                        WaveProj {
                            lin: lv,
                            rot: r2,
                            out: &vp,
                        },
                    ],
                    n,
                    hphase,
                )?;
            } else {
                hrnax.project_prerotated(batch, lq, r0, q_rows, hphase, &qp)?;
                hrnax.project_prerotated(batch, lr, r0, q_rows, hphase, &rp)?;
                hrnax.project_prerotated(batch, lg, r0, q_rows, hphase, &gt)?;
                hrnax.project_prerotated(batch, lk, r1, n, hphase, &kp)?;
                hrnax.project_prerotated(batch, lv, r2, n, hphase, &vp)?;
            }
            if q_rows == n {
                if let (Some((kl, vl)), Some((kt, vt))) = (&dyn_lins, &dyn_taps) {
                    Linear::apply_wave(
                        cx,
                        batch,
                        &[(sink_lin, &q_n, &sink), (kl, &k_n, kt), (vl, &v_n, vt)],
                        n,
                        f.phase,
                    )?;
                } else {
                    sink_lin.apply(cx, batch, &q_n, n, f.phase, &sink)?;
                }
            } else {
                if let (Some((kl, vl)), Some((kt, vt))) = (&dyn_lins, &dyn_taps) {
                    Linear::apply_wave(cx, batch, &[(kl, &k_n, kt), (vl, &v_n, vt)], n, f.phase)?;
                }
                sink_lin.apply(cx, batch, &q_n_in, q_rows, f.phase, &sink)?;
            }
        } else {
            if q_rows == n {
                let mut wave: Vec<(&Linear<B>, &View<B>, &View<B>)> = Vec::with_capacity(8);
                wave.extend_from_slice(&[
                    (&self.q, &q_n, &qp),
                    (&self.r, &q_n, &rp),
                    (&self.gate, &q_n, &gt),
                    (&self.k, &k_n, &kp),
                    (&self.v, &v_n, &vp),
                    (sink_lin, &q_n, &sink),
                ]);
                if let (Some((kl, vl)), Some((kt, vt))) = (&dyn_lins, &dyn_taps) {
                    wave.push((kl, &k_n, kt));
                    wave.push((vl, &v_n, vt));
                }
                Linear::apply_wave(cx, batch, &wave, n, f.phase)?;
            } else {
                let mut kv_wave: Vec<(&Linear<B>, &View<B>, &View<B>)> = Vec::with_capacity(4);
                kv_wave.extend_from_slice(&[(&self.k, &k_n, &kp), (&self.v, &v_n, &vp)]);
                if let (Some((kl, vl)), Some((kt, vt))) = (&dyn_lins, &dyn_taps) {
                    kv_wave.push((kl, &k_n, kt));
                    kv_wave.push((vl, &v_n, vt));
                }
                Linear::apply_wave(cx, batch, &kv_wave, n, f.phase)?;
                let q_wave = [
                    (&self.q, &q_n_in, &qp),
                    (&self.r, &q_n_in, &rp),
                    (&self.gate, &q_n_in, &gt),
                    (sink_lin, &q_n_in, &sink),
                ];
                Linear::apply_wave(cx, batch, &q_wave, q_rows, f.phase)?;
            }
        }
        // Overlap fused Q+R L2-clips with fused K+V conv+clip/rms+put in one wave (disjoint buffers, 2 launches total).
        let tau = (!self.sliding).then(|| {
            if q_off == 0 {
                f.tau.clone()
            } else {
                f.tau.slice(u64::from(q_off), qu)
            }
        });
        let q_f16 = !cx.tracing()
            && (self.q.is_hrnax() || self.native_act == Elem::F16)
            && slot_slices.iter().all(|sl| !sl.store.visit_is_f32(v));
        let qp_attn = if q_f16 {
            let qp_f16 = cx.scratch(batch, Elem::F16, qlen)?;
            small::qr_clip_to_f16(
                kit,
                batch,
                &qp,
                &rp,
                &self.q_scale,
                &self.rel_scale,
                tau.as_ref(),
                q_rows,
                hq,
                hd,
                dr,
                self.qk_clip,
                self.rel_clip,
                &qp_f16,
            )?;
            qp_f16
        } else {
            small::qr_clip(
                kit,
                batch,
                &qp,
                &rp,
                &self.q_scale,
                &self.rel_scale,
                tau.as_ref(),
                q_rows,
                hq,
                hd,
                dr,
                self.qk_clip,
                self.rel_clip,
            )?;
            qp
        };
        let dyn_stride = u64::from(hkv) * u64::from(self.conv_k);
        let q_stride = u64::from(hq) * u64::from(hd);
        let r_stride = u64::from(hq) * u64::from(dr);
        let use_o_combine_hfull = if !cx.tracing()
            && f.phase == Phase::Decode
            && let Linear::Hrnax(h_o) = &self.o
            && h_o.in_features == hq * hd
        {
            slot_slices.iter().any(|sl| {
                let max_depth = sl.tree.as_ref().map(|t| t.max_depth);
                let is_q8 = sl.store.visit_is_q8(v);
                if let Some((_, shared_len)) = sl.store.shared_prefix()
                    && !self.sliding
                {
                    attend::can_combine_2region_hfull_for_store(
                        g, shared_len, sl.pos0, sl.rows, max_depth, is_q8,
                    )
                } else {
                    attend::can_combine_hfull_for_store(g, sl.pos0, sl.rows, max_depth, is_q8)
                }
            })
        } else {
            false
        };
        let mut o_opt: Option<View<B>> = (!use_o_combine_hfull)
            .then(|| f.f32(batch, qlen))
            .transpose()?;
        let o_rot_pair = if use_o_combine_hfull {
            let hrnax = cx.hrnax()?;
            Some((
                hrnax.scratch(batch, Elem::F16, qlen)?,
                hrnax.scratch(batch, Elem::F32, un)?,
            ))
        } else {
            None
        };

        let mut slot_srcs = Vec::with_capacity(slot_slices.len());
        let mut shared_infos = Vec::with_capacity(slot_slices.len());
        for sl in slot_slices.iter_mut() {
            let ro = u64::from(sl.row_off);
            let sr = sl.rows;
            let su = u64::from(sr);
            let s_kvlen = su * u64::from(self.kv_width);
            let kp_s = kp.slice(ro * u64::from(self.kv_width), s_kvlen);
            let vp_s = vp.slice(ro * u64::from(self.kv_width), s_kvlen);
            let dyn_s = dyn_taps.as_ref().map(|(kt, vt)| {
                (
                    kt.slice(ro * dyn_stride, su * dyn_stride),
                    vt.slice(ro * dyn_stride, su * dyn_stride),
                )
            });
            let conv_src = sl.tree.as_ref().map(|t| t.conv_src);
            let src = if !cx.tracing()
                && (!sl.store.visit_is_q8(v) || hd == crate::store8::group(self.kv_width))
                && hd <= 128
            {
                match (&self.conv, &dyn_s) {
                    (KvConvW::Static { k: kw, v: vw }, _) => sl.store.conv_put_tree(
                        kit,
                        batch,
                        v,
                        &kp_s,
                        &vp_s,
                        kw,
                        vw,
                        None,
                        conv_src,
                        hkv,
                        hd,
                        self.qk_clip,
                        self.eps,
                    )?,
                    (KvConvW::Dynamic { k_w, v_w, .. }, Some((kt, vt))) => sl.store.conv_put_tree(
                        kit,
                        batch,
                        v,
                        &kp_s,
                        &vp_s,
                        k_w,
                        v_w,
                        Some((kt, vt)),
                        conv_src,
                        hkv,
                        hd,
                        self.qk_clip,
                        self.eps,
                    )?,
                    (KvConvW::Dynamic { .. }, None) => unreachable!(),
                }
            } else {
                let kc = f.f32(batch, s_kvlen)?;
                let vc = f.f32(batch, s_kvlen)?;
                match (&self.conv, &dyn_s) {
                    (KvConvW::Static { k, v: vw }, _) => {
                        sl.store.conv_tree(
                            kit,
                            batch,
                            v,
                            Tail::KIn,
                            Conv::Static { w: k },
                            &kp_s,
                            conv_src,
                            &kc,
                        )?;
                        sl.store.conv_tree(
                            kit,
                            batch,
                            v,
                            Tail::VIn,
                            Conv::Static { w: vw },
                            &vp_s,
                            conv_src,
                            &vc,
                        )?;
                    }
                    (KvConvW::Dynamic { k_w, v_w, .. }, Some((kt, vt))) => {
                        let dk = Conv::Dynamic {
                            w: k_w,
                            proj: kt,
                            heads: hkv,
                        };
                        sl.store
                            .conv_tree(kit, batch, v, Tail::KIn, dk, &kp_s, conv_src, &kc)?;
                        let dv = Conv::Dynamic {
                            w: v_w,
                            proj: vt,
                            heads: hkv,
                        };
                        sl.store
                            .conv_tree(kit, batch, v, Tail::VIn, dv, &vp_s, conv_src, &vc)?;
                    }
                    (KvConvW::Dynamic { .. }, None) => unreachable!(),
                }
                ops.l2_clip(batch, &kc, sr, hkv, hd, None, self.qk_clip, None, &kc)?;
                let vn = f.f32(batch, s_kvlen)?;
                small::rms_per_head(kit, batch, &vc, sr, hkv, hd, self.eps, &vn)?;
                f.record(batch, v, "kv.k", &kc)?;
                f.record(batch, v, "kv.v", &vn)?;
                sl.store.put(kit, batch, v, &kc, &vn)?
            };
            shared_infos.push(sl.store.shared_kv_src(v));
            slot_srcs.push(src);
        }

        // Phase A (single-read batched shared-prefix pass over [0..P) for decode slots sharing `(id, P)`).
        let mut phase_a_parts: Vec<Option<(View<B>, u32, u32)>> = vec![None; slot_slices.len()];
        if f.phase == Phase::Decode && shared_infos.iter().any(Option::is_some) {
            let mut groups: Vec<(u64, u32, attend::KvSrc<B>, Vec<usize>)> = Vec::new();
            for (idx, info) in shared_infos.iter().enumerate() {
                if let Some((sid, slen, sh_src)) = info {
                    if let Some((_, _, _, members)) = groups
                        .iter_mut()
                        .find(|(id, len, _, _)| *id == *sid && *len == *slen)
                    {
                        members.push(idx);
                    } else {
                        groups.push((*sid, *slen, sh_src.clone(), vec![idx]));
                    }
                }
            }
            for (_sid, slen, sh_src, members) in groups {
                let m_shared: u32 = members.iter().map(|&idx| slot_slices[idx].rows).sum();
                let mut row_pos_host = Vec::with_capacity(m_shared as usize);
                for &idx in &members {
                    let sl = &slot_slices[idx];
                    for r in 0..sl.rows as usize {
                        let d_r = sl.tree_depths.map_or(r as u32, |ds| ds[r]);
                        row_pos_host.push(sl.pos0 + d_r);
                    }
                }
                let row_pos_view = cx.scratch(batch, Elem::U32, u64::from(m_shared))?;
                cx.backend().write(
                    &row_pos_view.buf,
                    row_pos_view.offset,
                    &gpu_rt::elem::host::u32_bytes(&row_pos_host),
                )?;

                let contiguous = members.windows(2).all(|w| w[1] == w[0] + 1);
                let (q_shared, r_shared) = if contiguous {
                    let ro0 = u64::from(slot_slices[members[0]].row_off);
                    let mu = u64::from(m_shared);
                    (
                        qp_attn.slice(ro0 * q_stride, mu * q_stride),
                        rp.slice(ro0 * r_stride, mu * r_stride),
                    )
                } else {
                    let mu = u64::from(m_shared);
                    let qs = cx.scratch(batch, qp_attn.elem, mu * q_stride)?;
                    let rs = f.f32(batch, mu * r_stride)?;
                    let mut dst_r = 0u64;
                    for &idx in &members {
                        let sl = &slot_slices[idx];
                        let ro = u64::from(sl.row_off);
                        let su = u64::from(sl.rows);
                        ops.copy(
                            batch,
                            &qp_attn.slice(ro * q_stride, su * q_stride),
                            &qs.slice(dst_r * q_stride, su * q_stride),
                        )?;
                        ops.copy(
                            batch,
                            &rp.slice(ro * r_stride, su * r_stride),
                            &rs.slice(dst_r * r_stride, su * r_stride),
                        )?;
                        dst_r += su;
                    }
                    (qs, rs)
                };

                let nch_a =
                    attend::decode_shared_prefix_nch_for_store(slen, sh_src.scales.is_some());
                let part_unit = u64::from(hq) * u64::from(nch_a) * (u64::from(hd) + 2);
                let part_shared = f.f32(batch, u64::from(m_shared) * part_unit)?;
                attend::decode_shared_prefix_part(
                    kit,
                    batch,
                    g,
                    &sh_src,
                    slen,
                    &q_shared,
                    &r_shared,
                    &self.relp,
                    &row_pos_view,
                    m_shared,
                    &part_shared,
                )?;
                let mut cur_r = 0u64;
                for &idx in &members {
                    let su = u64::from(slot_slices[idx].rows);
                    phase_a_parts[idx] = Some((
                        part_shared.slice(cur_r * part_unit, su * part_unit),
                        nch_a,
                        slen,
                    ));
                    cur_r += su;
                }
            }
        }

        // Track T1: single-launch multi-slot batched attention for eligible non-2-region decode
        // slots on M5 NAX (8 lanes/launch BF16/F16 sliding & full; 5 lanes/launch Q8 full coop).
        // C == 1, HwClass::Simd, Prefill, 2-region SharedPrefix, F32 KV, and HD != 128 stay on
        // the existing single-slot path untouched.
        let mut handled: Vec<bool> = Vec::new();
        if f.phase == Phase::Decode
            && trim.is_none()
            && slot_slices.len() >= 2
            && kit.has_nax()
            && g.hd == 128
            && g.dr <= 16
        {
            let mut group_h: Vec<usize> = Vec::new();
            let mut group_o: Vec<usize> = Vec::new();
            for (idx, sl) in slot_slices.iter().enumerate() {
                if phase_a_parts[idx].is_some() {
                    continue;
                }
                let src = &slot_srcs[idx];
                if !attend_multi::is_slot_eligible(kit, g, src, sl.rows) {
                    continue;
                }
                if o_rot_pair.is_some()
                    && attend::can_combine_hfull_for_store(
                        g,
                        sl.pos0,
                        sl.rows,
                        sl.tree.as_ref().map(|t| t.max_depth),
                        src.scales.is_some(),
                    )
                {
                    group_h.push(idx);
                } else {
                    group_o.push(idx);
                }
            }
            if group_h.len() >= 2 || group_o.len() >= 2 {
                handled.resize(slot_slices.len(), false);
                let inp_all = AttnIn {
                    q: &qp_attn,
                    r: &rp,
                    relp: &self.relp,
                    sink: &sink,
                    gate: Some(&gt),
                };
                if group_h.len() >= 2 {
                    let (o_rot, o_c) = o_rot_pair.as_ref().expect("group_h requires o_rot_pair");
                    let Linear::Hrnax(h_o) = &self.o else {
                        unreachable!();
                    };
                    let ms_h: Vec<MultiSlotIn<'_, B>> = group_h
                        .iter()
                        .map(|&idx| {
                            let sl = &slot_slices[idx];
                            MultiSlotIn {
                                src: &slot_srcs[idx],
                                row_off: sl.row_off,
                                rows: sl.rows,
                                pos0: sl.pos0,
                                tree: sl.tree,
                            }
                        })
                        .collect();
                    attend_multi::decode_with_hfull_multi(
                        kit, batch, g, &inp_all, &ms_h, &h_o.su, o_rot, o_c,
                    )?;
                    for &idx in &group_h {
                        handled[idx] = true;
                    }
                }
                if group_o.len() >= 2 {
                    let o_buf = match o_opt.as_ref() {
                        Some(v) => v,
                        None => o_opt.insert(f.f32(batch, qlen)?),
                    };
                    let ms_o: Vec<MultiSlotIn<'_, B>> = group_o
                        .iter()
                        .map(|&idx| {
                            let sl = &slot_slices[idx];
                            MultiSlotIn {
                                src: &slot_srcs[idx],
                                row_off: sl.row_off,
                                rows: sl.rows,
                                pos0: sl.pos0,
                                tree: sl.tree,
                            }
                        })
                        .collect();
                    attend_multi::decode_multi(kit, batch, g, &inp_all, &ms_o, o_buf)?;
                    if let Some((o_rot, o_c)) = &o_rot_pair {
                        let Linear::Hrnax(h_o) = &self.o else {
                            unreachable!();
                        };
                        // Coalesce contiguous row spans of `group_o` into minimal `hfull_only` launches.
                        let mut span: Option<(u32, u32)> = None;
                        let mut flush_span = |sp: (u32, u32)| -> Result<()> {
                            let (off, rows_s) = sp;
                            let ro = u64::from(off);
                            let su = u64::from(rows_s);
                            let o_s = o_buf.slice(ro * q_stride, su * q_stride);
                            let o_rot_s = o_rot.slice(ro * q_stride, su * q_stride);
                            let o_c_s = o_c.slice(ro, su);
                            cx.hrnax()?.hfull_only(
                                batch,
                                &o_s,
                                &h_o.su,
                                rows_s,
                                hq * hd,
                                &o_rot_s,
                                &o_c_s,
                            )?;
                            Ok(())
                        };
                        for &idx in &group_o {
                            let sl = &slot_slices[idx];
                            match span {
                                Some((off, len)) if off + len == sl.row_off => {
                                    span = Some((off, len + sl.rows));
                                }
                                Some(prev) => {
                                    flush_span(prev)?;
                                    span = Some((sl.row_off, sl.rows));
                                }
                                None => {
                                    span = Some((sl.row_off, sl.rows));
                                }
                            }
                        }
                        if let Some(last_sp) = span {
                            flush_span(last_sp)?;
                        }
                    }
                    for &idx in &group_o {
                        handled[idx] = true;
                    }
                }
            }
        }

        for (idx, sl) in slot_slices.iter().enumerate() {
            if handled.get(idx).copied().unwrap_or(false) {
                continue;
            }
            let ro = u64::from(sl.row_off);
            let sr = sl.rows;
            let su = u64::from(sr);
            let src = &slot_srcs[idx];
            let (q_ro, q_su, attn_rows, attn_pos0) = if trim.is_some() {
                (0u64, qu, q_rows, sl.pos0 + q_off)
            } else {
                (ro, su, sr, sl.pos0)
            };
            let qp_s = qp_attn.slice(q_ro * q_stride, q_su * q_stride);
            let rp_s = rp.slice(q_ro * r_stride, q_su * r_stride);
            let sink_s = sink.slice(q_ro * u64::from(hq), q_su * u64::from(hq));
            let gt_s = gt.slice(q_ro * q_stride, q_su * q_stride);
            let inp = AttnIn {
                q: &qp_s,
                r: &rp_s,
                relp: &self.relp,
                sink: &sink_s,
                gate: Some(&gt_s),
            };
            if let Some((part_a_s, nch_a, slen)) = &phase_a_parts[idx] {
                if let Some((o_rot, o_c)) = &o_rot_pair {
                    let Linear::Hrnax(h_o) = &self.o else {
                        unreachable!();
                    };
                    let o_rot_s = o_rot.slice(ro * q_stride, su * q_stride);
                    let o_c_s = o_c.slice(ro, su);
                    if attend::can_combine_2region_hfull_for_store(
                        g,
                        *slen,
                        sl.pos0,
                        sr,
                        sl.tree.as_ref().map(|t| t.max_depth),
                        src.scales.is_some(),
                    ) {
                        attend::decode_2region_combine_with_hfull(
                            kit,
                            batch,
                            g,
                            part_a_s,
                            *nch_a,
                            src,
                            *slen,
                            &inp,
                            sl.pos0,
                            sr,
                            sl.tree.as_ref(),
                            &h_o.su,
                            &o_rot_s,
                            &o_c_s,
                        )?;
                    } else {
                        let o_buf = match o_opt.as_ref() {
                            Some(v) => v,
                            None => o_opt.insert(f.f32(batch, qlen)?),
                        };
                        let o_s = o_buf.slice(ro * q_stride, su * q_stride);
                        attend::decode_2region_combine(
                            kit,
                            batch,
                            g,
                            part_a_s,
                            *nch_a,
                            src,
                            *slen,
                            &inp,
                            sl.pos0,
                            sr,
                            sl.tree.as_ref(),
                            &o_s,
                        )?;
                        cx.hrnax()?.hfull_only(
                            batch,
                            &o_s,
                            &h_o.su,
                            sr,
                            hq * hd,
                            &o_rot_s,
                            &o_c_s,
                        )?;
                    }
                } else {
                    let o_s = o_opt
                        .as_ref()
                        .expect("o allocated")
                        .slice(q_ro * q_stride, q_su * q_stride);
                    attend::decode_2region_combine(
                        kit,
                        batch,
                        g,
                        part_a_s,
                        *nch_a,
                        src,
                        *slen,
                        &inp,
                        sl.pos0,
                        sr,
                        sl.tree.as_ref(),
                        &o_s,
                    )?;
                }
            } else if let Some((o_rot, o_c)) = &o_rot_pair {
                let Linear::Hrnax(h_o) = &self.o else {
                    unreachable!();
                };
                let o_rot_s = o_rot.slice(ro * q_stride, su * q_stride);
                let o_c_s = o_c.slice(ro, su);
                if attend::can_combine_hfull_for_store(
                    g,
                    sl.pos0,
                    sr,
                    sl.tree.as_ref().map(|t| t.max_depth),
                    src.scales.is_some(),
                ) {
                    attend::decode_with_hfull(
                        kit,
                        batch,
                        g,
                        src,
                        &inp,
                        sl.pos0,
                        sr,
                        sl.tree.as_ref(),
                        &h_o.su,
                        &o_rot_s,
                        &o_c_s,
                    )?;
                } else {
                    let o_buf = match o_opt.as_ref() {
                        Some(v) => v,
                        None => o_opt.insert(f.f32(batch, qlen)?),
                    };
                    let o_s = o_buf.slice(ro * q_stride, su * q_stride);
                    match &sl.tree {
                        Some(tr) => {
                            attend::decode_tree(kit, batch, g, src, &inp, sl.pos0, sr, tr, &o_s)?;
                        }
                        None => {
                            attend::decode(kit, batch, g, src, &inp, sl.pos0, sr, &o_s)?;
                        }
                    }
                    cx.hrnax()?
                        .hfull_only(batch, &o_s, &h_o.su, sr, hq * hd, &o_rot_s, &o_c_s)?;
                }
            } else {
                let o_s = o_opt
                    .as_ref()
                    .expect("o allocated")
                    .slice(q_ro * q_stride, q_su * q_stride);
                match (f.phase, &sl.tree, &shared_infos[idx]) {
                    (Phase::Decode, Some(tr), _) => {
                        attend::decode_tree(kit, batch, g, src, &inp, sl.pos0, sr, tr, &o_s)?;
                    }
                    (Phase::Decode, None, _) => {
                        attend::decode(kit, batch, g, src, &inp, sl.pos0, sr, &o_s)?;
                    }
                    (Phase::Prefill, _, Some((_, slen, sh_src))) => {
                        attend::prefill_2region(
                            kit, batch, g, sh_src, *slen, src, &inp, attn_pos0, attn_rows, &o_s,
                        )?;
                    }
                    (Phase::Prefill, _, None) => {
                        attend::prefill(kit, batch, g, src, &inp, attn_pos0, attn_rows, &o_s)?;
                    }
                }
            }
        }
        let a = f.f32(batch, qu * u64::from(d))?;
        if let Some((o_rot, o_c)) = &o_rot_pair {
            let Linear::Hrnax(h_o) = &self.o else {
                unreachable!();
            };
            cx.hrnax()?.project_prerotated(
                batch,
                h_o,
                RotatedInput {
                    x_rot: o_rot,
                    c: o_c,
                },
                n,
                hrnax_kernels::Phase::Decode,
                &a,
            )?;
        } else {
            self.o.apply(
                cx,
                batch,
                o_opt.as_ref().expect("o allocated"),
                q_rows,
                f.phase,
                &a,
            )?;
        }
        f.record(batch, v, "self_attn.o_proj", &a)?;

        if let Some((trim_mode, keep_attn, keep_moe)) = trim {
            return self.visit_tail_stage45(
                f,
                batch,
                slot_slices[0].store,
                v,
                x_in,
                x_out,
                stack,
                *nb,
                &a,
                trim_mode,
                keep_attn,
                keep_moe,
            );
        }

        // Stage 4: Post-attention conv (+ resid) + MLP depth_rms (+ mlp_norm + MoE hfull on no-msg visits).
        // Native experts (Plan N) take the normed row directly (`&hn` when `native_act == F32`, or
        // an F16 copy `moe_x16` when `native_act == F16`) instead of a rotation.
        let native_f16 = self.moe.is_native() && self.native_act == Elem::F16;
        let (r, hn, moe_rot, moe_x16) = if !cx.tracing() && d.is_multiple_of(128) && d <= 4096 {
            if self.boundary {
                *nb += 1;
            }
            let st = stack.slice(0, u64::from((*nb).max(1)) * nd);
            let r = f.f32(batch, nd)?;
            let gu_su = self.moe.hrnax_gate_up_su();
            match &msgs {
                None => {
                    let hn = f.f32(batch, nd)?;
                    let moe_x16 = if native_f16 {
                        Some(cx.hrnax()?.scratch(batch, Elem::F16, nd)?)
                    } else {
                        None
                    };
                    let moe_rot = if gu_su.is_some() {
                        let hrnax = cx.hrnax()?;
                        Some((
                            hrnax.scratch(batch, Elem::F16, nd)?,
                            hrnax.scratch(batch, Elem::F32, un)?,
                        ))
                    } else {
                        None
                    };
                    for sl in slot_slices.iter_mut() {
                        let off = u64::from(sl.row_off) * u64::from(d);
                        let len = u64::from(sl.rows) * u64::from(d);
                        let a_s = a.slice(off, len);
                        let r_s = r.slice(off, len);
                        let hn_s = hn.slice(off, len);
                        let resid_s = (!self.boundary).then(|| x_in.slice(off, len));
                        let conv_src = sl.tree.as_ref().map(|t| t.conv_src);
                        let (tail_v, pend_opt, _sr) =
                            sl.store.prepare_fused_conv(v, Tail::AttnOut)?;
                        let rot_slice = moe_rot.as_ref().map(|(xr, cr)| {
                            (
                                xr.slice(off, len),
                                cr.slice(u64::from(sl.row_off), u64::from(sl.rows)),
                            )
                        });
                        let hfull_arg = match (gu_su, rot_slice.as_ref()) {
                            (Some(su), Some((xr, cr))) => Some((su, xr, cr)),
                            _ => None,
                        };
                        let half_slice = moe_x16.as_ref().map(|x| x.slice(off, len));
                        small::attn_sconv_depth_rms(
                            kit,
                            batch,
                            &tail_v,
                            &a_s,
                            &self.attn_sconv,
                            resid_s.as_ref(),
                            conv_src,
                            pend_opt.as_ref(),
                            &st,
                            *nb,
                            sl.rows,
                            n,
                            sl.row_off,
                            d,
                            self.conv_k,
                            &self.mlp_q,
                            scale,
                            RMS_EPS,
                            Some((&self.mlp_norm, self.eps)),
                            hfull_arg,
                            half_slice.as_ref(),
                            &r_s,
                            &hn_s,
                        )?;
                        sl.store
                            .finish_fused_conv_prefill(kit, batch, v, Tail::AttnOut, &a_s)?;
                    }
                    (r, hn, moe_rot, moe_x16)
                }
                Some((_, mm, gw)) => {
                    let h = f.f32(batch, nd)?;
                    for sl in slot_slices.iter_mut() {
                        let off = u64::from(sl.row_off) * u64::from(d);
                        let len = u64::from(sl.rows) * u64::from(d);
                        let a_s = a.slice(off, len);
                        let r_s = r.slice(off, len);
                        let h_s = h.slice(off, len);
                        let resid_s = (!self.boundary).then(|| x_in.slice(off, len));
                        let conv_src = sl.tree.as_ref().map(|t| t.conv_src);
                        let (tail_v, pend_opt, _sr) =
                            sl.store.prepare_fused_conv(v, Tail::AttnOut)?;
                        small::attn_sconv_depth_rms(
                            kit,
                            batch,
                            &tail_v,
                            &a_s,
                            &self.attn_sconv,
                            resid_s.as_ref(),
                            conv_src,
                            pend_opt.as_ref(),
                            &st,
                            *nb,
                            sl.rows,
                            n,
                            sl.row_off,
                            d,
                            self.conv_k,
                            &self.mlp_q,
                            scale,
                            RMS_EPS,
                            None,
                            None,
                            None,
                            &r_s,
                            &h_s,
                        )?;
                        sl.store
                            .finish_fused_conv_prefill(kit, batch, v, Tail::AttnOut, &a_s)?;
                    }
                    let h = self.gate(f, batch, &gw.mlp, 1, &h, mm)?;
                    let hn = f.f32(batch, nd)?;
                    if let Some(su) = gu_su {
                        let hrnax = cx.hrnax()?;
                        let xr = hrnax.scratch(batch, Elem::F16, nd)?;
                        let cr = hrnax.scratch(batch, Elem::F32, un)?;
                        small::norm_hfull(
                            kit,
                            batch,
                            &h,
                            &self.mlp_norm,
                            [su, su, su],
                            n,
                            d,
                            1,
                            RMS_EPS,
                            self.eps,
                            None,
                            &hn,
                            &xr,
                            &cr,
                        )?;
                        (r, hn, Some((xr, cr)), None)
                    } else if native_f16 {
                        let x16 = cx.hrnax()?.scratch(batch, Elem::F16, nd)?;
                        small::norm_half(
                            kit,
                            batch,
                            &h,
                            &self.mlp_norm,
                            n,
                            d,
                            self.eps,
                            &hn,
                            &x16,
                        )?;
                        (r, hn, None, Some(x16))
                    } else {
                        ops.rms_norm(batch, &h, n, d, Some(&self.mlp_norm), self.eps, &hn)?;
                        (r, hn, None, None)
                    }
                }
            }
        } else {
            // Tracing or non-128-aligned `d` fallback.
            let r = if self.boundary {
                let ac = f.f32(batch, nd)?;
                for sl in slot_slices.iter_mut() {
                    let off = u64::from(sl.row_off) * u64::from(d);
                    let len = u64::from(sl.rows) * u64::from(d);
                    let a_s = a.slice(off, len);
                    let ac_s = ac.slice(off, len);
                    let conv_src = sl.tree.as_ref().map(|t| t.conv_src);
                    sl.store.conv_tree(
                        kit,
                        batch,
                        v,
                        Tail::AttnOut,
                        Conv::Static {
                            w: &self.attn_sconv,
                        },
                        &a_s,
                        conv_src,
                        &ac_s,
                    )?;
                }
                f.record(batch, v, "post_attention_convolution", &ac)?;
                *nb += 1;
                ac
            } else if !cx.tracing() {
                let r = f.f32(batch, nd)?;
                for sl in slot_slices.iter_mut() {
                    let off = u64::from(sl.row_off) * u64::from(d);
                    let len = u64::from(sl.rows) * u64::from(d);
                    let a_s = a.slice(off, len);
                    let x_s = x_in.slice(off, len);
                    let r_s = r.slice(off, len);
                    let conv_src = sl.tree.as_ref().map(|t| t.conv_src);
                    sl.store.conv_resid_tree(
                        kit,
                        batch,
                        v,
                        Tail::AttnOut,
                        Conv::Static {
                            w: &self.attn_sconv,
                        },
                        &a_s,
                        &x_s,
                        conv_src,
                        &r_s,
                    )?;
                }
                r
            } else {
                let ac = f.f32(batch, nd)?;
                for sl in slot_slices.iter_mut() {
                    let off = u64::from(sl.row_off) * u64::from(d);
                    let len = u64::from(sl.rows) * u64::from(d);
                    let a_s = a.slice(off, len);
                    let ac_s = ac.slice(off, len);
                    let conv_src = sl.tree.as_ref().map(|t| t.conv_src);
                    sl.store.conv_tree(
                        kit,
                        batch,
                        v,
                        Tail::AttnOut,
                        Conv::Static {
                            w: &self.attn_sconv,
                        },
                        &a_s,
                        conv_src,
                        &ac_s,
                    )?;
                }
                f.record(batch, v, "post_attention_convolution", &ac)?;
                let r = f.f32(batch, nd)?;
                ops.add(batch, x_in, &ac, &r)?;
                r
            };
            f.record(batch, v, "r", &r)?;
            let st = stack.slice(0, u64::from((*nb).max(1)) * nd);
            let hn = if fast_depth {
                match &msgs {
                    None => {
                        let hn = f.f32(batch, nd)?;
                        small::depth_rms_norm(
                            kit,
                            batch,
                            &st,
                            *nb,
                            &r,
                            true,
                            RMS_EPS,
                            None,
                            n,
                            d,
                            &self.mlp_q,
                            1,
                            scale,
                            Some((&self.mlp_norm, self.eps)),
                            &hn,
                            None,
                        )?;
                        hn
                    }
                    Some((_, mm, gw)) => {
                        let h = f.f32(batch, nd)?;
                        small::depth_rms_norm(
                            kit,
                            batch,
                            &st,
                            *nb,
                            &r,
                            true,
                            RMS_EPS,
                            None,
                            n,
                            d,
                            &self.mlp_q,
                            1,
                            scale,
                            None,
                            &h,
                            None,
                        )?;
                        let h = self.gate(f, batch, &gw.mlp, 1, &h, mm)?;
                        let hn = f.f32(batch, nd)?;
                        ops.rms_norm(batch, &h, n, d, Some(&self.mlp_norm), self.eps, &hn)?;
                        hn
                    }
                }
            } else {
                let nr = f.f32(batch, nd)?;
                ops.rms_norm(batch, &r, n, d, None, RMS_EPS, &nr)?;
                let h = f.f32(batch, nd)?;
                ops.depth_attn(batch, &st, *nb, &nr, n, d, &self.mlp_q, 1, scale, &h)?;
                let h = match &msgs {
                    Some((_, mm, gw)) => self.gate(f, batch, &gw.mlp, 1, &h, mm)?,
                    None => h,
                };
                let hn = f.f32(batch, nd)?;
                ops.rms_norm(batch, &h, n, d, Some(&self.mlp_norm), self.eps, &hn)?;
                hn
            };
            (r, hn, None, None)
        };

        // Stage 5: Experts + post-MLP conv + residual add -> `x_out`.
        let fused_decode = !cx.tracing()
            && f.phase == Phase::Decode
            && ((self.moe.is_hrnax() && moe_rot.is_some())
                || (self.moe.is_native() && (moe_x16.is_some() || self.native_act == Elem::F32)));
        if fused_decode {
            struct OwnedSlice<B: Backend> {
                row_off: u32,
                rows: u32,
                tail: View<B>,
                resid: View<B>,
                pending: Option<View<B>>,
                out: View<B>,
            }
            let mut owned = Vec::with_capacity(slot_slices.len());
            for sl in slot_slices.iter_mut() {
                let off = u64::from(sl.row_off) * u64::from(d);
                let len = u64::from(sl.rows) * u64::from(d);
                let (tail_v, pend_opt, _sr) = sl.store.prepare_fused_conv(v, Tail::MlpOut)?;
                owned.push(OwnedSlice {
                    row_off: sl.row_off,
                    rows: sl.rows,
                    tail: tail_v,
                    resid: r.slice(off, len),
                    pending: pend_opt,
                    out: x_out.slice(off, len),
                });
            }
            let conv_div = small::conv_div(false, self.conv_k);
            let slices: Vec<MoeConvSlice<'_, B>> = owned
                .iter()
                .zip(slot_slices.iter())
                .map(|(o, sl)| MoeConvSlice {
                    row_off: o.row_off,
                    rows: o.rows,
                    tail: &o.tail,
                    conv_w: &self.mlp_sconv,
                    resid: &o.resid,
                    pending: o.pending.as_ref(),
                    conv_src: sl.tree.as_ref().map(|t| t.conv_src),
                    out: &o.out,
                    conv_k: self.conv_k,
                    conv_div,
                })
                .collect();
            match (&moe_rot, &moe_x16) {
                (Some((moe_xr, moe_c)), _) => {
                    self.moe.forward_hrnax_decode_fused(
                        cx,
                        batch,
                        &hn,
                        RotatedInput {
                            x_rot: moe_xr,
                            c: moe_c,
                        },
                        n,
                        &slices,
                    )?;
                }
                (None, Some(x16)) => {
                    self.moe
                        .forward_native_decode_fused(cx, batch, &hn, x16, n, &slices)?;
                }
                (None, None) if self.moe.is_native() => {
                    self.moe
                        .forward_native_decode_fused(cx, batch, &hn, &hn, n, &slices)?;
                }
                (None, None) => unreachable!("checked by fused_decode"),
            }
            return Ok(());
        }

        let m = f.f32(batch, nd)?;
        let routing = self.run_moe(
            cx,
            kit,
            batch,
            &hn,
            moe_rot.as_ref(),
            moe_x16.as_ref(),
            n,
            f.phase,
            &m,
        )?;
        cx.record(batch, || format!("v{v}.mlp.gate.idx"), &routing.ids)?;
        cx.record(batch, || format!("v{v}.mlp.gate.w"), &routing.weights)?;
        f.record(batch, v, "mlp", &m)?;
        if !cx.tracing() {
            for sl in slot_slices.iter_mut() {
                let off = u64::from(sl.row_off) * u64::from(d);
                let len = u64::from(sl.rows) * u64::from(d);
                let m_s = m.slice(off, len);
                let r_s = r.slice(off, len);
                let x_s = x_out.slice(off, len);
                let conv_src = sl.tree.as_ref().map(|t| t.conv_src);
                sl.store.conv_resid_tree(
                    kit,
                    batch,
                    v,
                    Tail::MlpOut,
                    Conv::Static { w: &self.mlp_sconv },
                    &m_s,
                    &r_s,
                    conv_src,
                    &x_s,
                )?;
            }
        } else {
            let mc = f.f32(batch, nd)?;
            for sl in slot_slices.iter_mut() {
                let off = u64::from(sl.row_off) * u64::from(d);
                let len = u64::from(sl.rows) * u64::from(d);
                let m_s = m.slice(off, len);
                let mc_s = mc.slice(off, len);
                let conv_src = sl.tree.as_ref().map(|t| t.conv_src);
                sl.store.conv_tree(
                    kit,
                    batch,
                    v,
                    Tail::MlpOut,
                    Conv::Static { w: &self.mlp_sconv },
                    &m_s,
                    conv_src,
                    &mc_s,
                )?;
            }
            f.record(batch, v, "post_mlp_convolution", &mc)?;
            ops.add(batch, &r, &mc, x_out)?;
        }
        f.record(batch, v, "out", x_out)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe(
        &self,
        cx: &Cx<B>,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        hn: &View<B>,
        moe_rot: Option<&(View<B>, View<B>)>,
        moe_x16: Option<&View<B>>,
        rows: u32,
        phase: Phase,
        out: &View<B>,
    ) -> Result<model_common::Routing<B>> {
        if !cx.tracing()
            && phase == Phase::Prefill
            && self.moe.is_hrnax()
            && let Some((moe_xr, moe_c)) = moe_rot
        {
            self.moe.forward_hrnax_prefill_prerotated(
                cx,
                batch,
                hn,
                RotatedInput {
                    x_rot: moe_xr,
                    c: moe_c,
                },
                rows,
                out,
            )
        } else if self.moe.is_native() {
            if let Some(x16) = moe_x16 {
                self.moe
                    .forward_native(cx, batch, hn, x16, rows, phase, out)
            } else if self.native_act == Elem::F32 {
                self.moe.forward_native(cx, batch, hn, hn, rows, phase, out)
            } else {
                self.moe.forward(cx, kit, batch, hn, rows, phase, out)
            }
        } else {
            self.moe.forward(cx, kit, batch, hn, rows, phase, out)
        }
    }

    /// Trimmed Stage 4 & 5 for the final non-boundary, no-message prefill visit (`L23`):
    /// updates `Tail::AttnOut` and `Tail::MlpOut` bit-identically and writes `x_out[n - 1]` when
    /// `TailTrim::LastRow` is requested.
    #[allow(clippy::too_many_arguments)]
    fn visit_tail_stage45(
        &self,
        f: &Fwd<'_, B>,
        batch: &mut B::Batch,
        store: &mut Store<B>,
        v: usize,
        x_in: &View<B>,
        x_out: &View<B>,
        stack: &View<B>,
        nb: u32,
        a_tail: &View<B>,
        trim_mode: TailTrim,
        keep_attn: u32,
        keep_moe: u32,
    ) -> Result<()> {
        let (cx, kit) = (f.cx, f.kit);
        let ops = &cx.ops;
        let (n, d) = (f.rows, self.d);
        let nd = u64::from(n) * u64::from(d);
        let scale = (1.0 / f64::from(d).sqrt()) as f32;
        let tail_len = self.conv_k - 1;
        let attn_start = n - keep_attn;
        let moe_start = n - keep_moe;
        let moe_local_off = u64::from(tail_len) * u64::from(d);
        let moe_len = u64::from(keep_moe) * u64::from(d);
        let attn_len = u64::from(keep_attn) * u64::from(d);
        let resid_attn = x_in.slice(u64::from(attn_start) * u64::from(d), attn_len);
        let native_f16 = self.moe.is_native() && self.native_act == Elem::F16;

        let (r_moe, hn_moe, moe_rot, moe_x16) = if d.is_multiple_of(128) && d <= 4096 {
            let st = stack.slice(0, u64::from(nb.max(1)) * nd);
            let r_attn = f.f32(batch, attn_len)?;
            let hn_attn = f.f32(batch, attn_len)?;
            let moe_x16_attn = if native_f16 {
                Some(cx.hrnax()?.scratch(batch, Elem::F16, attn_len)?)
            } else {
                None
            };
            let gu_su = self.moe.hrnax_gate_up_su();
            let moe_rot_attn = if gu_su.is_some() {
                let hrnax = cx.hrnax()?;
                Some((
                    hrnax.scratch(batch, Elem::F16, attn_len)?,
                    hrnax.scratch(batch, Elem::F32, u64::from(keep_attn))?,
                ))
            } else {
                None
            };
            let hfull_arg = match (gu_su, moe_rot_attn.as_ref()) {
                (Some(su), Some((xr, cr))) => Some((su, xr, cr)),
                _ => None,
            };
            small::attn_sconv_depth_rms(
                kit,
                batch,
                store.tail(v, Tail::AttnOut),
                a_tail,
                &self.attn_sconv,
                Some(&resid_attn),
                None,
                None,
                &st,
                nb,
                keep_attn,
                n,
                attn_start,
                d,
                self.conv_k,
                &self.mlp_q,
                scale,
                RMS_EPS,
                Some((&self.mlp_norm, self.eps)),
                hfull_arg,
                moe_x16_attn.as_ref(),
                &r_attn,
                &hn_attn,
            )?;
            small::tail_advance(
                kit,
                batch,
                store.tail(v, Tail::AttnOut),
                a_tail,
                keep_attn,
                d,
                self.conv_k,
            )?;
            (
                r_attn.slice(moe_local_off, moe_len),
                hn_attn.slice(moe_local_off, moe_len),
                moe_rot_attn.map(|(xr, cr)| {
                    (
                        xr.slice(moe_local_off, moe_len),
                        cr.slice(u64::from(tail_len), u64::from(keep_moe)),
                    )
                }),
                moe_x16_attn.map(|x| x.slice(moe_local_off, moe_len)),
            )
        } else {
            let r_attn = f.f32(batch, attn_len)?;
            small::short_conv_stage_resid_tree(
                kit,
                batch,
                Conv::Static {
                    w: &self.attn_sconv,
                },
                store.tail(v, Tail::AttnOut),
                a_tail,
                keep_attn,
                d,
                self.conv_k,
                &r_attn,
                None,
                Some(&resid_attn),
                None,
            )?;
            small::tail_advance(
                kit,
                batch,
                store.tail(v, Tail::AttnOut),
                a_tail,
                keep_attn,
                d,
                self.conv_k,
            )?;
            let r_moe = r_attn.slice(moe_local_off, moe_len);
            let st_moe = f.f32(batch, u64::from(nb.max(1)) * moe_len)?;
            for blk in 0..nb {
                let src = stack.slice(
                    (u64::from(blk) * u64::from(n) + u64::from(moe_start)) * u64::from(d),
                    moe_len,
                );
                let dst = st_moe.slice(u64::from(blk) * moe_len, moe_len);
                ops.copy(batch, &src, &dst)?;
            }
            let hn_moe = f.f32(batch, moe_len)?;
            if d.is_multiple_of(4) && d <= 8192 {
                small::depth_rms_norm(
                    kit,
                    batch,
                    &st_moe,
                    nb,
                    &r_moe,
                    true,
                    RMS_EPS,
                    None,
                    keep_moe,
                    d,
                    &self.mlp_q,
                    1,
                    scale,
                    Some((&self.mlp_norm, self.eps)),
                    &hn_moe,
                    None,
                )?;
            } else {
                let nr = f.f32(batch, moe_len)?;
                ops.rms_norm(batch, &r_moe, keep_moe, d, None, RMS_EPS, &nr)?;
                let h = f.f32(batch, moe_len)?;
                ops.depth_attn(
                    batch,
                    &st_moe,
                    nb,
                    &nr,
                    keep_moe,
                    d,
                    &self.mlp_q,
                    1,
                    scale,
                    &h,
                )?;
                ops.rms_norm(
                    batch,
                    &h,
                    keep_moe,
                    d,
                    Some(&self.mlp_norm),
                    self.eps,
                    &hn_moe,
                )?;
            }
            (r_moe, hn_moe, None, None)
        };

        let m_tail = f.f32(batch, moe_len)?;
        self.run_moe(
            cx,
            kit,
            batch,
            &hn_moe,
            moe_rot.as_ref(),
            moe_x16.as_ref(),
            keep_moe,
            f.phase,
            &m_tail,
        )?;
        if trim_mode == TailTrim::LastRow {
            let m_prev = m_tail.slice(0, u64::from(tail_len) * u64::from(d));
            let m_last = m_tail.slice(u64::from(tail_len) * u64::from(d), u64::from(d));
            let r_last = r_moe.slice(u64::from(tail_len) * u64::from(d), u64::from(d));
            let x_last = x_out.slice(u64::from(n - 1) * u64::from(d), u64::from(d));
            small::short_conv_stage_resid_tree(
                kit,
                batch,
                Conv::Static { w: &self.mlp_sconv },
                &m_prev,
                &m_last,
                1,
                d,
                self.conv_k,
                &x_last,
                None,
                Some(&r_last),
                None,
            )?;
        }
        small::tail_advance(
            kit,
            batch,
            store.tail(v, Tail::MlpOut),
            &m_tail,
            keep_moe,
            d,
            self.conv_k,
        )?;
        Ok(())
    }
}
