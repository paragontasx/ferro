//! The text forward of §5.2–§5.6 in FP64, with the state that crosses tokens: per visit its K/V rows (all of them
//! on full visits, the last `window` on sliding ones) and its four conv tails (K input, V input, attention output,
//! expert output; 3 rows each, zeros at the start of a context). Depth memory (`blocks`, `bank`) is per token and
//! never stored. Any number of new rows per call: one call with the whole prompt and one call per token give the
//! same values.

// Per-row, per-head index loops read most plainly as such here.
#![allow(clippy::needless_range_loop)]

use super::config::TextConfig;
use super::math::{Mat, add, depth, dot, l2_clip, rms, rms_w, sigmoid, softcap, softmax};
use super::trace::Trace;
use super::weights::{KvConv, Layer, MsgGate, Weights};

/// Epsilon of the reference's unweighted RMS norms (`unweighted_rms_norm` default): the stream's norm before a
/// depth read, the bank, the message gates' inputs. The value norm and the weighted norms take `rms_norm_eps`.
const RMS_EPS: f64 = 1e-6;

/// Switches that each break one formula of §5, for the tests that show the fixture catches it. `Variant::default()`
/// is the reference.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Variant {
    /// Static conv: tap `j` applied to input `t − j` instead of `t − (K−1) + j`.
    pub static_taps_reversed: bool,
    /// Dynamic conv: the tap of lag `l` taken from index `K−1−l` (static and dynamic part).
    pub dynamic_lags_reversed: bool,
    /// Experts: the sigmoid takes the capped gate instead of the raw one.
    pub capped_gate_in_sigmoid: bool,
    /// Relative bias: distances at or beyond the extent take the last entry instead of 0.
    pub rel_bias_beyond_extent: bool,
    /// Block boundaries: the stream continues (`x + a`) instead of restarting from `a`.
    pub no_restart_at_boundary: bool,
    /// Messages: the cross-pass rows in the checkpoint's order `[q, mlp, k, v]` instead of `[q, k, v, mlp]`.
    pub message_order_checkpoint: bool,
    /// Passes 2 and 3 continue from the previous pass instead of restarting from the prelude's output.
    pub no_prelude_restart: bool,
    /// Attention: no sink logit.
    pub no_sink: bool,
}

/// K/V rows of one visit.
#[derive(Clone, Debug, Default)]
struct Kv {
    pos: Vec<usize>,
    k: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
}

/// The per-visit state of one context.
#[derive(Clone, Debug)]
pub struct State {
    /// Tokens already in the context.
    pub len: usize,
    kv: Vec<Kv>,
    /// Per visit: tails of the K input, V input, attention output, expert output (3 rows each).
    tails: Vec<[Vec<Vec<f64>>; 4]>,
}

impl State {
    pub fn new(cfg: &TextConfig) -> State {
        let visits = cfg.visits();
        let tails = visits
            .iter()
            .map(|&l| {
                let (_, hkv, hd) = cfg.attn_geometry(l);
                let z = |c: usize| vec![vec![0.0; c]; cfg.conv_k - 1];
                [z(hkv * hd), z(hkv * hd), z(cfg.hidden), z(cfg.hidden)]
            })
            .collect();
        State {
            len: 0,
            kv: vec![Kv::default(); visits.len()],
            tails,
        }
    }

    /// The four tails of each visit as `v<visit>.tail.<i>`, overwriting earlier ones.
    pub fn record_tails(&self, trace: &mut Trace) {
        for (v, t) in self.tails.iter().enumerate() {
            for (i, rows) in t.iter().enumerate() {
                trace.set(&format!("v{v}.tail.{i}"), rows);
            }
        }
    }

    /// K/V rows held by a visit, oldest first: (positions, K rows, V rows).
    pub fn kv(&self, visit: usize) -> (&[usize], &[Vec<f64>], &[Vec<f64>]) {
        let kv = &self.kv[visit];
        (&kv.pos, &kv.k, &kv.v)
    }
}

/// The twin: weights, config and a variant.
pub struct Twin<'a> {
    pub cfg: &'a TextConfig,
    pub w: &'a Weights,
    pub variant: Variant,
}

/// The residual stream of the new rows and their depth memory.
#[derive(Clone)]
struct Stream {
    x: Vec<Vec<f64>>,
    /// `blocks[b][t]`.
    blocks: Vec<Vec<Vec<f64>>>,
}

/// The cross-pass bank: the core's later block rows of the previous pass and its normalized output.
struct Bank {
    blocks: Vec<Vec<Vec<f64>>>,
    partial: Vec<Vec<f64>>,
}

fn row_blocks(blocks: &[Vec<Vec<f64>>], t: usize) -> Vec<&[f64]> {
    blocks.iter().map(|b| b[t].as_slice()).collect()
}

impl Twin<'_> {
    /// Embeds `ids` (`norm_w(embed[id], embed_norm)`) and runs [`Twin::forward_rows`].
    pub fn forward(&self, state: &mut State, ids: &[u32], trace: &mut Trace) -> Vec<Vec<f64>> {
        let rows: Vec<Vec<f64>> = ids
            .iter()
            .map(|&id| {
                rms_w(
                    self.w.embed.row(id as usize),
                    &self.w.embed_norm,
                    self.cfg.eps,
                )
            })
            .collect();
        trace.push_rows("top.embed_norm", &rows);
        self.forward_rows(state, rows, trace)
    }

    /// Runs already-embedded rows (image rows replace text rows after the embedding norm, §8) and returns the logits
    /// of each, cut to `unpadded_vocab`.
    pub fn forward_rows(
        &self,
        state: &mut State,
        x: Vec<Vec<f64>>,
        trace: &mut Trace,
    ) -> Vec<Vec<f64>> {
        let cfg = self.cfg;
        let n = x.len();
        let pos0 = state.len;
        let mut visit = 0usize;
        let start = Stream {
            x,
            blocks: Vec::new(),
        };
        let prelude = self.run(
            0..cfg.core_start,
            start,
            None,
            state,
            pos0,
            &mut visit,
            trace,
        );
        let mut s = prelude.clone();
        for pass in 0..cfg.passes {
            let mut bank = None;
            if pass > 0 {
                bank = Some(Bank {
                    blocks: s.blocks[prelude.blocks.len() + 1..].to_vec(),
                    partial: s.x.iter().map(|r| rms(r, RMS_EPS)).collect(),
                });
                if !self.variant.no_prelude_restart {
                    s = prelude.clone();
                }
            }
            s = self.run(
                cfg.core_start..cfg.core_end,
                s,
                bank,
                state,
                pos0,
                &mut visit,
                trace,
            );
        }
        s = self.run(
            cfg.core_end..cfg.layers,
            s,
            None,
            state,
            pos0,
            &mut visit,
            trace,
        );
        state.len += n;

        let partial: Vec<Vec<f64>> = s.x.iter().map(|r| rms(r, RMS_EPS)).collect();
        let mut fin = Vec::with_capacity(n);
        let mut normed = Vec::with_capacity(n);
        for t in 0..n {
            let h = depth(
                &row_blocks(&s.blocks, t),
                &partial[t],
                std::slice::from_ref(&self.w.output_query),
            );
            normed.push(rms_w(&h[0], &self.w.norm, cfg.eps));
            fin.push(h);
        }
        trace.push_rows("top.final_input.in", &partial);
        trace.push_nested("top.final_input", &fin);
        trace.push_rows("top.norm", &normed);
        let raw = self.w.unembed.apply_rows(&normed);
        trace.push_rows("top.lm_head", &raw);
        let logits: Vec<Vec<f64>> = raw
            .iter()
            .map(|r| {
                r[..cfg.unpadded_vocab]
                    .iter()
                    .map(|&v| softcap(v, cfg.logit_cap))
                    .collect()
            })
            .collect();
        trace.push_rows("top.logits", &logits);
        logits
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        layers: std::ops::Range<usize>,
        mut s: Stream,
        bank: Option<Bank>,
        state: &mut State,
        pos0: usize,
        visit: &mut usize,
        trace: &mut Trace,
    ) -> Stream {
        for l in layers {
            let messages = bank.as_ref().map(|b| {
                let qs = if self.variant.message_order_checkpoint {
                    &self.w.msg_queries_checkpoint
                } else {
                    &self.w.msg_queries
                };
                let q = &qs[l - self.cfg.core_start];
                (0..s.x.len())
                    .map(|t| depth(&row_blocks(&b.blocks, t), &b.partial[t], q))
                    .collect::<Vec<_>>()
            });
            s = self.visit(l, *visit, s, messages, state, pos0, trace);
            *visit += 1;
        }
        s
    }

    #[allow(clippy::too_many_arguments)]
    fn visit(
        &self,
        l: usize,
        v: usize,
        mut s: Stream,
        messages: Option<Vec<Vec<Vec<f64>>>>,
        state: &mut State,
        pos0: usize,
        trace: &mut Trace,
    ) -> Stream {
        let cfg = self.cfg;
        let w = &self.w.layers[l];
        let eps = cfg.eps;
        let n = s.x.len();
        let tag = |name: &str| format!("v{v}.{name}");
        if let Some(m) = &messages {
            trace.push_nested(&tag("message_input"), m);
        }
        trace.push_rows(&tag("x"), &s.x);
        let normed: Vec<Vec<f64>> = s.x.iter().map(|r| rms(r, RMS_EPS)).collect();

        // Attention inputs: the depth read of the attention query (none on layer 0).
        let ain: Option<Vec<Vec<Vec<f64>>>> = w.attn_query.as_ref().map(|q| {
            (0..n)
                .map(|t| depth(&row_blocks(&s.blocks, t), &normed[t], q))
                .collect()
        });
        if let Some(a) = &ain {
            trace.push_rows(&tag("attention_input.in"), &normed);
            trace.push_nested(&tag("attention_input"), a);
        }
        let mut qkv: [Vec<Vec<f64>>; 3] = [vec![], vec![], vec![]];
        for t in 0..n {
            for (i, slot) in qkv.iter_mut().enumerate() {
                let src = match &ain {
                    None => &s.x[t],
                    Some(a) => &a[t][if w.sliding { 0 } else { i }],
                };
                slot.push(src.clone());
            }
        }
        if let (Some(m), Some(g)) = (&messages, &w.msg_gates) {
            for (i, (slot, name)) in qkv
                .iter_mut()
                .zip(["q_message_gate", "k_message_gate", "v_message_gate"])
                .enumerate()
            {
                for t in 0..n {
                    slot[t] = msg_gate(&g[i], &slot[t], &m[t][i]);
                }
                trace.push_rows(&tag(name), slot);
            }
        }
        let qkv_n: [Vec<Vec<f64>>; 3] = std::array::from_fn(|i| {
            let nw = &w.attn_norms[if w.sliding { 0 } else { i }];
            qkv[i].iter().map(|r| rms_w(r, nw, eps)).collect()
        });
        if w.sliding {
            if messages.is_some() {
                let stacked: Vec<Vec<Vec<f64>>> = (0..n)
                    .map(|t| {
                        vec![
                            qkv_n[0][t].clone(),
                            qkv_n[1][t].clone(),
                            qkv_n[2][t].clone(),
                        ]
                    })
                    .collect();
                trace.push_nested(&tag("input_layernorm"), &stacked);
            } else {
                trace.push_rows(&tag("input_layernorm"), &qkv_n[0]);
            }
        } else {
            for (i, name) in [
                "q_input_layernorm",
                "k_input_layernorm",
                "v_input_layernorm",
            ]
            .iter()
            .enumerate()
            {
                trace.push_rows(&tag(name), &qkv_n[i]);
            }
        }

        let a = self.attend(l, v, &qkv_n, state, pos0, trace);
        let a = self.static_conv(&a, &mut state.tails[v][2], &w.attn_sconv);
        trace.push_rows(&tag("post_attention_convolution"), &a);

        let boundary = l.is_multiple_of(cfg.block);
        if boundary {
            s.blocks.push(normed);
        }
        let r: Vec<Vec<f64>> = if boundary && !self.variant.no_restart_at_boundary {
            a
        } else {
            s.x.iter().zip(&a).map(|(x, a)| add(x, a)).collect()
        };
        let nr: Vec<Vec<f64>> = r.iter().map(|row| rms(row, RMS_EPS)).collect();
        trace.push_rows(&tag("mlp_input.in"), &nr);
        let mq = std::slice::from_ref(&w.mlp_query);
        let hd: Vec<Vec<Vec<f64>>> = (0..n)
            .map(|t| depth(&row_blocks(&s.blocks, t), &nr[t], mq))
            .collect();
        trace.push_nested(&tag("mlp_input"), &hd);
        let mut h: Vec<Vec<f64>> = hd.into_iter().map(|mut o| o.remove(0)).collect();
        if let (Some(m), Some(g)) = (&messages, &w.msg_gates) {
            for t in 0..n {
                h[t] = msg_gate(&g[3], &h[t], &m[t][3]);
            }
            trace.push_rows(&tag("mlp_message_gate"), &h);
        }
        let hn: Vec<Vec<f64>> = h.iter().map(|row| rms_w(row, &w.mlp_norm, eps)).collect();
        trace.push_rows(&tag("post_attention_layernorm"), &hn);
        let moe = self.moe(w, &hn, &tag, trace);
        trace.push_rows(&tag("mlp"), &moe);
        let m = self.static_conv(&moe, &mut state.tails[v][3], &w.mlp_sconv);
        trace.push_rows(&tag("post_mlp_convolution"), &m);
        trace.push_rows(&tag("r"), &r);
        let out: Vec<Vec<f64>> = r.iter().zip(&m).map(|(r, m)| add(r, m)).collect();
        trace.push_rows(&tag("out"), &out);
        s.x = out;
        s
    }

    /// §5.4 for the new rows of visit `v`; returns `o_proj(o · sigmoid(gate))`.
    fn attend(
        &self,
        l: usize,
        v: usize,
        qkv_n: &[Vec<Vec<f64>>; 3],
        state: &mut State,
        pos0: usize,
        trace: &mut Trace,
    ) -> Vec<Vec<f64>> {
        let cfg = self.cfg;
        let w = &self.w.layers[l];
        let (hq, hkv, hd) = cfg.attn_geometry(l);
        let dr = cfg.d_rel;
        let rlen = cfg.rel_len(l);
        let n = qkv_n[0].len();
        let tag = |name: &str| format!("v{v}.{name}");
        let [q_n, k_n, v_n] = qkv_n;

        let qp = w.q.apply_rows(q_n);
        let kp = w.k.apply_rows(k_n);
        let vp = w.v.apply_rows(v_n);
        trace.push_rows(&tag("self_attn.k_proj"), &kp);
        trace.push_rows(&tag("self_attn.v_proj"), &vp);
        let (kc, vc) = {
            let tails = &mut state.tails[v];
            let (t0, rest) = tails.split_at_mut(1);
            let (kc, vc) = match (&w.k_conv, &w.v_conv) {
                (KvConv::Static(kw), KvConv::Static(vw)) => (
                    self.static_conv(&kp, &mut t0[0], kw),
                    self.static_conv(&vp, &mut rest[0], vw),
                ),
                (
                    KvConv::Dynamic {
                        static_w: ks,
                        proj: kpj,
                    },
                    KvConv::Dynamic {
                        static_w: vs,
                        proj: vpj,
                    },
                ) => {
                    let kwp = kpj.apply_rows(k_n);
                    let vwp = vpj.apply_rows(v_n);
                    trace.push_rows(&tag("self_attn.k_sconv.weight_proj"), &kwp);
                    trace.push_rows(&tag("self_attn.v_sconv.weight_proj"), &vwp);
                    (
                        self.dynamic_conv(&kp, &kwp, &mut t0[0], ks, hkv),
                        self.dynamic_conv(&vp, &vwp, &mut rest[0], vs, hkv),
                    )
                }
                _ => unreachable!("K and V convs are of one kind per layer"),
            };
            (kc, vc)
        };
        trace.push_rows(&tag("self_attn.k_sconv"), &kc);
        trace.push_rows(&tag("self_attn.v_sconv"), &vc);
        trace.push_rows(&tag("self_attn.q_proj"), &qp);
        let rp = w.r.apply_rows(q_n);
        trace.push_rows(&tag("self_attn.r_proj"), &rp);
        let gate = w.gate.apply_rows(q_n);
        trace.push_rows(&tag("self_attn.gate_proj"), &gate);
        let sink = w.sink.apply_rows(q_n);
        trace.push_rows(&tag("self_attn.sink_proj"), &sink);

        let heads = |x: &[f64],
                     h: usize,
                     d: usize,
                     f: &dyn Fn(usize, &[f64]) -> Vec<f64>|
         -> Vec<Vec<f64>> {
            (0..h).map(|i| f(i, &x[i * d..(i + 1) * d])).collect()
        };
        let mut q: Vec<Vec<Vec<f64>>> = qp
            .iter()
            .map(|x| {
                heads(x, hq, hd, &|i, u| {
                    l2_clip(u, Some(&w.q_scale[i * hd..(i + 1) * hd]), cfg.qk_clip)
                })
            })
            .collect();
        let k: Vec<Vec<Vec<f64>>> = kc
            .iter()
            .map(|x| heads(x, hkv, hd, &|_, u| l2_clip(u, None, cfg.qk_clip)))
            .collect();
        let vv: Vec<Vec<Vec<f64>>> = vc
            .iter()
            .map(|x| heads(x, hkv, hd, &|_, u| rms(u, cfg.eps)))
            .collect();
        let mut r: Vec<Vec<Vec<f64>>> = rp
            .iter()
            .map(|x| {
                heads(x, hq, dr, &|i, u| {
                    l2_clip(u, Some(&w.rel_scale[i * dr..(i + 1) * dr]), cfg.rel_clip)
                })
            })
            .collect();
        trace.push_nested(&tag("self_attn.q_l2_clip"), &q);
        trace.push_nested(&tag("self_attn.k_l2_clip"), &k);
        trace.push_nested(&tag("self_attn.rel_l2_clip"), &r);
        if !w.sliding {
            for t in 0..n {
                let pos = (pos0 + t) as f64;
                let tau = 1.0 + cfg.alpha * ((pos + 1.0) / cfg.n_floor).max(1.0).ln();
                q[t].iter_mut().flatten().for_each(|x| *x *= tau);
                r[t].iter_mut().flatten().for_each(|x| *x *= tau);
            }
        }
        trace.push_nested(&tag("self_attn.rel_logits_proj.in"), &r);
        let bias: Vec<Vec<Vec<f64>>> = r
            .iter()
            .map(|rt| {
                rt.iter()
                    .map(|rh| {
                        (0..rlen)
                            .map(|d| (0..dr).map(|i| rh[i] * w.rel_proj.data[i * rlen + d]).sum())
                            .collect()
                    })
                    .collect()
            })
            .collect();
        trace.push_nested(&tag("self_attn.rel_logits_proj"), &bias);
        trace.push_nested(&tag("self_attn.q"), &q);
        trace.push_nested(&tag("kv.k"), &k);
        trace.push_nested(&tag("kv.v"), &vv);

        // EI-D9: the new rows are in the store before any row reads them, itself included.
        let kv = &mut state.kv[v];
        for t in 0..n {
            kv.pos.push(pos0 + t);
            kv.k.push(k[t].concat());
            kv.v.push(vv[t].concat());
        }
        let group = hq / hkv;
        let window = w.sliding.then_some(cfg.window);
        let mut o_all = Vec::with_capacity(n);
        let mut out = Vec::with_capacity(n);
        for t in 0..n {
            let o_t = attend_row(
                &RowIn {
                    q: &q[t],
                    bias: &bias[t],
                    sink: &sink[t],
                    pos: pos0 + t,
                },
                &KeysIn {
                    pos: &kv.pos,
                    k: &kv.k,
                    v: &kv.v,
                    hd,
                    group,
                    window,
                },
                self.variant,
            );
            let gated: Vec<f64> = o_t
                .concat()
                .iter()
                .zip(&gate[t])
                .map(|(o, g)| o * sigmoid(*g))
                .collect();
            out.push(w.o.apply(&gated));
            o_all.push(o_t);
        }
        if w.sliding {
            let keep = kv.pos.len().saturating_sub(cfg.window);
            kv.pos.drain(..keep);
            kv.k.drain(..keep);
            kv.v.drain(..keep);
        }
        trace.push_nested(&tag("self_attn.o"), &o_all);
        trace.push_rows(&tag("self_attn.o_proj"), &out);
        out
    }

    fn static_conv(&self, x: &[Vec<f64>], tail: &mut Vec<Vec<f64>>, w: &Mat) -> Vec<Vec<f64>> {
        static_conv(x, tail, w, self.variant.static_taps_reversed)
    }

    fn dynamic_conv(
        &self,
        x: &[Vec<f64>],
        taps: &[Vec<f64>],
        tail: &mut Vec<Vec<f64>>,
        sw: &Mat,
        heads: usize,
    ) -> Vec<Vec<f64>> {
        dynamic_conv(x, taps, tail, sw, heads, self.variant.dynamic_lags_reversed)
    }

    /// §5.6: router, then the experts with soft caps.
    fn moe(
        &self,
        w: &Layer,
        x: &[Vec<f64>],
        tag: &dyn Fn(&str) -> String,
        trace: &mut Trace,
    ) -> Vec<Vec<f64>> {
        let cfg = self.cfg;
        let mut out = Vec::with_capacity(x.len());
        let (mut ids, mut wts) = (Vec::new(), Vec::new());
        for h in x {
            let s: Vec<f64> = w.router.apply(h).iter().map(|&v| sigmoid(v)).collect();
            let mut order: Vec<usize> = (0..cfg.experts).collect();
            order.sort_by(|&a, &b| {
                (s[b] + w.router_bias[b])
                    .total_cmp(&(s[a] + w.router_bias[a]))
                    .then(a.cmp(&b))
            });
            let mut top = order[..cfg.topk].to_vec();
            top.sort_unstable();
            let sum: f64 = top.iter().map(|&e| s[e]).sum();
            let mut acc = vec![0.0; cfg.hidden];
            let (mut row_ids, mut row_w) = (Vec::new(), Vec::new());
            for &e in &top {
                let weight = s[e] / (sum + 1e-20) * cfg.route_scale;
                let ex = &w.experts[e];
                let g = ex.gate.apply(h);
                let u = ex.up.apply(h);
                let mid: Vec<f64> = g
                    .iter()
                    .zip(&u)
                    .map(|(&g, &u)| {
                        let gc = softcap(g, cfg.gate_cap);
                        let sg = if self.variant.capped_gate_in_sigmoid {
                            sigmoid(gc)
                        } else {
                            sigmoid(g)
                        };
                        gc * sg * softcap(u, cfg.up_cap)
                    })
                    .collect();
                for (a, y) in acc.iter_mut().zip(ex.down.apply(&mid)) {
                    *a += weight * y;
                }
                row_ids.push(e as f64);
                row_w.push(weight);
            }
            ids.push(row_ids);
            wts.push(row_w);
            out.push(acc);
        }
        trace.push_rows(&tag("mlp.gate.idx"), &ids);
        trace.push_rows(&tag("mlp.gate.w"), &wts);
        out
    }
}

/// §5.3 `gate(h, m) = (1 − tanh(F·d)) · h + tanh(G·d) · m`, `d = D · concat(rms(h), rms(m))`.
pub fn msg_gate(g: &MsgGate, h: &[f64], m: &[f64]) -> Vec<f64> {
    let mut cat = rms(h, RMS_EPS);
    cat.extend(rms(m, RMS_EPS));
    let d = g.down.apply(&cat);
    let f = g.forget.apply(&d);
    let gn = g.gain.apply(&d);
    (0..h.len())
        .map(|i| (1.0 - f[i].tanh()) * h[i] + gn[i].tanh() * m[i])
        .collect()
}

/// One row's query side for [`attend_row`]: per query head `q` `[hd]` (clipped, × τ on full visits), the bias table
/// `[rel_len]` (`r · rel_logits_proj`), the sink logit; the row's position.
pub struct RowIn<'a> {
    pub q: &'a [Vec<f64>],
    pub bias: &'a [Vec<f64>],
    pub sink: &'a [f64],
    pub pos: usize,
}

/// A visit's stored rows for [`attend_row`], oldest first: positions, K and V rows `[hkv·hd]`.
pub struct KeysIn<'a> {
    pub pos: &'a [usize],
    pub k: &'a [Vec<f64>],
    pub v: &'a [Vec<f64>],
    pub hd: usize,
    /// Query heads per key head.
    pub group: usize,
    /// `Some(window)` on sliding visits.
    pub window: Option<usize>,
}

/// §5.4's softmax for one row: per query head `h` (key head `h / group`), the visible keys' scores
/// `q·k · hd^-½ + bias[pos − j]` (0 at or beyond the bias extent), the sink last, `o = Σ w_j · v_j`. Returns `[hq][hd]`.
pub fn attend_row(row: &RowIn<'_>, keys: &KeysIn<'_>, variant: Variant) -> Vec<Vec<f64>> {
    let hd = keys.hd;
    let scale = 1.0 / (hd as f64).sqrt();
    let pos = row.pos;
    let mut o_t = Vec::with_capacity(row.q.len());
    for h in 0..row.q.len() {
        let kh = h / keys.group;
        let rlen = row.bias[h].len();
        let mut logits = Vec::new();
        let mut vals: Vec<&[f64]> = Vec::new();
        for (j, &pj) in keys.pos.iter().enumerate() {
            if pj > pos || keys.window.is_some_and(|w| pos - pj >= w) {
                continue;
            }
            let d = pos - pj;
            let b = if d < rlen {
                row.bias[h][d]
            } else if variant.rel_bias_beyond_extent {
                row.bias[h][rlen - 1]
            } else {
                0.0
            };
            logits.push(dot(row.q[h].as_slice(), &keys.k[j][kh * hd..(kh + 1) * hd]) * scale + b);
            vals.push(&keys.v[j][kh * hd..(kh + 1) * hd]);
        }
        if !variant.no_sink {
            logits.push(row.sink[h]);
        }
        let p = softmax(&logits);
        let mut o = vec![0.0; hd];
        for (pi, val) in p.iter().zip(&vals) {
            for (oo, x) in o.iter_mut().zip(val.iter()) {
                *oo += pi * x;
            }
        }
        o_t.push(o);
    }
    o_t
}

/// §5.5: `(Σ_j w[c][j] · in[t − (K−1) + j] + in[t]) / √(K+1)`; the tail becomes the last K−1 inputs. `reversed`:
/// tap `j` on input `t − j` (the perturbation of [`Variant::static_taps_reversed`]).
pub fn static_conv(
    x: &[Vec<f64>],
    tail: &mut Vec<Vec<f64>>,
    w: &Mat,
    reversed: bool,
) -> Vec<Vec<f64>> {
    let k = w.cols;
    let window: Vec<&Vec<f64>> = tail.iter().chain(x.iter()).collect();
    let div = ((k + 1) as f64).sqrt();
    let out = (0..x.len())
        .map(|t| {
            (0..x[t].len())
                .map(|c| {
                    let acc: f64 = (0..k)
                        .map(|j| {
                            let tap = if reversed { k - 1 - j } else { j };
                            w.data[c * k + tap] * window[t + j][c]
                        })
                        .sum();
                    (acc + x[t][c]) / div
                })
                .collect()
        })
        .collect();
    *tail = window[window.len() - (k - 1)..]
        .iter()
        .map(|r| (*r).clone())
        .collect();
    out
}

/// §5.4 dynamic conv: tap of lag `l` on channel `c` (head `h`) = `static_w[l][c] + proj_out[h·K + l]`;
/// `(Σ_l tap[l] · in[t − l] + in[t]) / √(2K+1)`. `reversed`: [`Variant::dynamic_lags_reversed`].
pub fn dynamic_conv(
    x: &[Vec<f64>],
    taps: &[Vec<f64>],
    tail: &mut Vec<Vec<f64>>,
    sw: &Mat,
    heads: usize,
    reversed: bool,
) -> Vec<Vec<f64>> {
    let k = sw.rows;
    let window: Vec<&Vec<f64>> = tail.iter().chain(x.iter()).collect();
    let div = ((2 * k + 1) as f64).sqrt();
    let out = (0..x.len())
        .map(|t| {
            let ch = x[t].len();
            let per = ch / heads;
            (0..ch)
                .map(|c| {
                    let h = c / per;
                    let acc: f64 = (0..k)
                        .map(|lag| {
                            let i = if reversed { k - 1 - lag } else { lag };
                            (sw.data[i * ch + c] + taps[t][h * k + i]) * window[t + k - 1 - lag][c]
                        })
                        .sum();
                    (acc + x[t][c]) / div
                })
                .collect()
        })
        .collect();
    *tail = window[window.len() - (k - 1)..]
        .iter()
        .map(|r| (*r).clone())
        .collect();
    out
}
