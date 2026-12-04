//! The twin of the drafter's forward (notes §3 and §4): the context encode of one committed token, and the block
//! forward of one round.
#![allow(clippy::needless_range_loop)] // index loops over parallel buffers read clearer here

use gpu_rt::Elem;
use ops::cpu::{fmul, round};

use super::math::{Keys, attend_row, conv2tap, linear, rms, rope, rope_table};
use super::ring::{Entry, Ring};
use super::weights::Weights;
use crate::config::DrafterConfig;

/// `hidden_norm(fc(taps))` for one token: `taps` is the concatenation of its taps in capture order.
pub fn encode(cfg: &DrafterConfig, w: &Weights, taps: &[f32]) -> Vec<f32> {
    assert_eq!(taps.len(), cfg.tap_row(), "taps of one token");
    let p = linear(&w.fc, cfg.hidden, cfg.tap_row(), taps, 1);
    rms(&p, cfg.hidden, &w.hidden_norm, cfg.rms_eps)
}

/// The ring entry of one committed token at `pos`: per layer `K = RoPE(k_norm(k_proj(enc)), pos)`,
/// `V = v_proj(enc)` (notes §3.3).
pub fn context_entry(cfg: &DrafterConfig, w: &Weights, enc: &[f32], pos: u64) -> Entry {
    let table = rope_table(cfg.rope_theta, cfg.head_dim, pos);
    w.layers
        .iter()
        .map(|l| {
            let k = linear(&l.k, cfg.kv_width(), cfg.hidden, enc, 1);
            let mut k = rms(&k, cfg.head_dim, &l.k_norm, cfg.rms_eps);
            rope(&mut k, cfg.kv_heads, cfg.head_dim, &table);
            let v = linear(&l.v, cfg.kv_width(), cfg.hidden, enc, 1);
            (k, v)
        })
        .collect()
}

/// The first ring index a query at `qpos` sees: a key at `kpos` is visible iff `qpos − kpos < window` (notes §3.5).
/// The ring holds positions `[base, base + len)`, all below `qpos`.
pub fn visible_from(base: u64, len: usize, qpos: u64, window: usize) -> usize {
    let oldest = (qpos + 1).saturating_sub(window as u64);
    (oldest.saturating_sub(base) as usize).min(len)
}

/// The block forward: `x0` is `[rows][hidden]` (the target's embedding of `[root, mask × (rows − 1)]`), row `t` at
/// position `anchor + t`. The ring is read only when it ends at `anchor` (else the round drafts blind). Returns the
/// final-normed hidden rows `[rows][hidden]`.
pub fn block(cfg: &DrafterConfig, w: &Weights, ring: &Ring, x0: &[f32], anchor: u64) -> Vec<f32> {
    let h = cfg.hidden;
    let rows = x0.len() / h;
    assert_eq!(x0.len(), rows * h, "block rows");
    assert!(rows >= 1 && rows <= cfg.block_size, "block of {rows} rows");
    let mut x = x0.to_vec();
    for li in 0..w.layers.len() {
        x = layer(cfg, w, ring, li, &x, anchor);
    }
    rms(&x, h, &w.norm, cfg.rms_eps)
}

/// Layer `li` of the block forward over `x` (`[rows][hidden]`, row `t` at `anchor + t`): its output rows.
pub fn layer(
    cfg: &DrafterConfig,
    w: &Weights,
    ring: &Ring,
    li: usize,
    x: &[f32],
    anchor: u64,
) -> Vec<f32> {
    let h = cfg.hidden;
    let rows = x.len() / h;
    assert_eq!(x.len(), rows * h, "block rows");
    let use_ring = !ring.is_empty() && ring.end() == anchor;
    let tables: Vec<_> = (0..rows)
        .map(|t| rope_table(cfg.rope_theta, cfg.head_dim, anchor + t as u64))
        .collect();
    let crows = cfg.conv_projection_rows();
    let eps = cfg.rms_eps;
    let l = &w.layers[li];
    // Attention sublayer.
    let n = rms(x, h, &l.input_norm, eps);
    let delta = linear(&l.attn_conv_proj, crows, h, &n, rows);
    let a = conv2tap(&n, rows, h, cfg.conv_group, &delta, &l.attn_conv_base, 0);
    let q = linear(&l.q, cfg.q_width(), h, &a, rows);
    let k = linear(&l.k, cfg.kv_width(), h, &a, rows);
    let v = linear(&l.v, cfg.kv_width(), h, &a, rows);
    let mut q = rms(&q, cfg.head_dim, &l.q_norm, eps);
    let mut k = rms(&k, cfg.head_dim, &l.k_norm, eps);
    for t in 0..rows {
        rope(
            &mut q[t * cfg.q_width()..(t + 1) * cfg.q_width()],
            cfg.heads,
            cfg.head_dim,
            &tables[t],
        );
        rope(
            &mut k[t * cfg.kv_width()..(t + 1) * cfg.kv_width()],
            cfg.kv_heads,
            cfg.head_dim,
            &tables[t],
        );
    }
    let mut att = Vec::with_capacity(rows * cfg.q_width());
    for t in 0..rows {
        let qpos = anchor + t as u64;
        let mut keys = Keys {
            k: Vec::new(),
            v: Vec::new(),
        };
        if use_ring {
            for i in visible_from(ring.base(), ring.len(), qpos, cfg.sliding_window)..ring.len() {
                let e = &ring.get(i)[li];
                keys.k.push(&e.0);
                keys.v.push(&e.1);
            }
        }
        let block_keys = if cfg.is_causal { t + 1 } else { rows };
        for j in 0..block_keys {
            keys.k
                .push(&k[j * cfg.kv_width()..(j + 1) * cfg.kv_width()]);
            keys.v
                .push(&v[j * cfg.kv_width()..(j + 1) * cfg.kv_width()]);
        }
        att.extend(attend_row(
            &q[t * cfg.q_width()..(t + 1) * cfg.q_width()],
            cfg.heads,
            cfg.kv_heads,
            cfg.head_dim,
            &keys,
        ));
    }
    let o = linear(&l.o, h, cfg.q_width(), &att, rows);
    let o = conv2tap(&o, rows, h, cfg.conv_group, &delta, &l.attn_conv_base, 1);
    let hres = ops::cpu::add(x, &o, Elem::BF16);

    // MLP sublayer.
    let n2 = rms(&hres, h, &l.post_norm, eps);
    let delta2 = linear(&l.mlp_conv_proj, crows, h, &n2, rows);
    let f = conv2tap(&n2, rows, h, cfg.conv_group, &delta2, &l.mlp_conv_base, 0);
    let g = linear(&l.gate, cfg.intermediate, h, &f, rows);
    let u = linear(&l.up, cfg.intermediate, h, &f, rows);
    let s = ops::cpu::silu_bf16(&g);
    let mid: Vec<f32> = s
        .iter()
        .zip(&u)
        .map(|(&a, &b)| round(Elem::BF16, fmul(a, b)))
        .collect();
    let d = linear(&l.down, h, cfg.intermediate, &mid, rows);
    let d = conv2tap(&d, rows, h, cfg.conv_group, &delta2, &l.mlp_conv_base, 1);
    ops::cpu::add(&hres, &d, Elem::BF16)
}
