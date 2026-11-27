//! The FP64 CPU twin of the vision tower, written from mlx-lm `vision.py` (read, not copied):
//! the oracle the GPU tower is held to, and itself held to the reference's FP32 trace of a tiny random tower
//! (`tests/vision_twin.rs`, relative RMS ≤ 1e-4).
//!
//! Weights come from any [`WeightSource`] by checkpoint / pack name: plain `<base>.weight`, each with its
//! `<base>.bias` when present.

use model_common::WeightSource;

use super::names;
use super::preprocess::{BLOCK, Pixels};
use crate::config::VisionConfig;
use crate::twin::math::{Mat, dot};

/// The twin's failures: a weight missing or of the wrong shape, by name.
#[derive(Debug, thiserror::Error)]
pub enum VisionTwinError {
    #[error("vision twin: weight `{0}` missing")]
    Missing(String),
    #[error("vision twin: weight `{name}` has shape {got:?}, want {want:?}")]
    Shape {
        name: String,
        got: Vec<u64>,
        want: Vec<u64>,
    },
    #[error("vision twin: weight `{0}` is not a float tensor")]
    Dtype(String),
}

type R<T> = Result<T, VisionTwinError>;

/// One linear `y = W x + b`, `W` `[out][in]`.
#[derive(Clone, Debug)]
pub struct Lin {
    pub w: Mat,
    pub b: Option<Vec<f64>>,
}

impl Lin {
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        let mut y = self.w.apply(x);
        if let Some(b) = &self.b {
            for (v, bb) in y.iter_mut().zip(b) {
                *v += bb;
            }
        }
        y
    }
}

/// One encoder layer.
#[derive(Clone, Debug)]
pub struct LayerW {
    pub ln1: (Vec<f64>, Vec<f64>),
    pub ln2: (Vec<f64>, Vec<f64>),
    pub ls1: Vec<f64>,
    pub ls2: Vec<f64>,
    pub q: Lin,
    pub k: Lin,
    pub v: Lin,
    pub o: Lin,
    pub fc1: Lin,
    pub fc2: Lin,
}

/// The tower's weights in f64.
#[derive(Clone, Debug)]
pub struct TowerW {
    /// `[hidden][3·patch²]`.
    pub patch: Mat,
    /// `[grid²][hidden]`.
    pub pos: Mat,
    pub cls: Vec<f64>,
    pub cls_pos: Vec<f64>,
    pub ln_pre: (Vec<f64>, Vec<f64>),
    pub layers: Vec<LayerW>,
    pub proj_in: Lin,
    pub proj_out: Lin,
}

fn plain(src: &dyn WeightSource, name: &str, shape: &[u64]) -> R<Vec<f64>> {
    let t = src
        .plain(name)
        .ok_or_else(|| VisionTwinError::Missing(name.into()))?;
    if t.shape != shape {
        return Err(VisionTwinError::Shape {
            name: name.into(),
            got: t.shape,
            want: shape.to_vec(),
        });
    }
    let elem = t
        .elem()
        .ok_or_else(|| VisionTwinError::Dtype(name.into()))?;
    Ok(gpu_rt::elem::host::decode_f32(elem, &t.bytes)
        .into_iter()
        .map(f64::from)
        .collect())
}

fn lin(src: &dyn WeightSource, base: &str, inf: u32, outf: u32, bias: bool) -> R<Lin> {
    let w = Mat {
        rows: outf as usize,
        cols: inf as usize,
        data: plain(
            src,
            &format!("{base}.weight"),
            &[u64::from(outf), u64::from(inf)],
        )?,
    };
    let b = if bias {
        Some(plain(src, &format!("{base}.bias"), &[u64::from(outf)])?)
    } else {
        None
    };
    Ok(Lin { w, b })
}

impl TowerW {
    pub fn load(cfg: &VisionConfig, src: &dyn WeightSource) -> R<TowerW> {
        let d = cfg.hidden_size;
        let dd = u64::from(d);
        let g = u64::from(cfg.posemb_grid_size);
        let ln = |name: &str| -> R<(Vec<f64>, Vec<f64>)> {
            Ok((
                plain(src, &format!("{name}.weight"), &[dd])?,
                plain(src, &format!("{name}.bias"), &[dd])?,
            ))
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers as usize);
        for i in 0..cfg.num_hidden_layers {
            let p = names::layer(i);
            let m = cfg.mlp_width();
            layers.push(LayerW {
                ln1: ln(&format!("{p}.ln_1"))?,
                ln2: ln(&format!("{p}.ln_2"))?,
                ls1: plain(src, &format!("{p}.ls_1.gamma"), &[dd])?,
                ls2: plain(src, &format!("{p}.ls_2.gamma"), &[dd])?,
                q: lin(src, &format!("{p}.self_attn.q_proj"), d, d, true)?,
                k: lin(src, &format!("{p}.self_attn.k_proj"), d, d, true)?,
                v: lin(src, &format!("{p}.self_attn.v_proj"), d, d, true)?,
                o: lin(src, &format!("{p}.self_attn.out_proj"), d, d, true)?,
                fc1: lin(src, &format!("{p}.mlp.c_fc"), d, m, true)?,
                fc2: lin(src, &format!("{p}.mlp.c_proj"), m, d, true)?,
            });
        }
        let pin = cfg.patch_inputs();
        Ok(TowerW {
            patch: Mat {
                rows: d as usize,
                cols: pin as usize,
                data: plain(
                    src,
                    &format!("{}.weight", names::PATCH),
                    &[dd, u64::from(pin)],
                )?,
            },
            pos: Mat {
                rows: (g * g) as usize,
                cols: d as usize,
                data: plain(src, names::POS, &[g * g, dd])?,
            },
            cls: plain(src, names::CLS, &[dd])?,
            cls_pos: plain(src, names::CLS_POS, &[dd])?,
            ln_pre: ln(names::LN_PRE)?,
            layers,
            proj_in: lin(
                src,
                names::PROJ_IN,
                cfg.merged_width(),
                cfg.projection_hidden_dim,
                cfg.projector_bias,
            )?,
            proj_out: lin(
                src,
                names::PROJ_OUT,
                cfg.projection_hidden_dim,
                cfg.text_hidden_size,
                cfg.projector_bias,
            )?,
        })
    }
}

/// Every stage of one image, rows first (the fixture's `STAGES`).
#[derive(Clone, Debug, Default)]
pub struct TowerTrace {
    /// `[patches][3·patch²]`.
    pub patches: Vec<Vec<f64>>,
    /// The bilinear position term per patch.
    pub pos: Vec<Vec<f64>>,
    /// Class row then patch rows, after the embeddings.
    pub embed: Vec<Vec<f64>>,
    pub ln_pre: Vec<Vec<f64>>,
    /// Each layer's output.
    pub layers: Vec<Vec<Vec<f64>>>,
    /// `proj_in` before the GELU, one row per image token.
    pub proj_in: Vec<Vec<f64>>,
    /// The image rows (text width).
    pub rows: Vec<Vec<f64>>,
}

/// `(row, col)` on the patch grid of patch `i` in the tower's order: merge blocks in raster order, then the
/// `merge × merge` patches of each block (mlx-lm `_grid_positions`).
pub fn grid_position(i: u32, grid_w: u32, merge: u32) -> (u32, u32) {
    let blocks_w = grid_w / merge;
    let row = i / (merge * merge * blocks_w) * merge + i / merge % merge;
    let col = i / (merge * merge) % blocks_w * merge + i % merge;
    (row, col)
}

/// Bilinear taps of `index` on a grid of `size` read from a table side `side`: two (tap, weight) pairs, taps
/// clipped to the table after the weights are taken (mlx-lm `_bilinear_taps`).
pub fn bilinear_taps(index: u32, size: u32, side: u32) -> [(u32, f64); 2] {
    let src = (f64::from(index) + 0.5) * f64::from(side) / f64::from(size) - 0.5;
    let t0 = src.floor();
    [0.0, 1.0].map(|k| {
        let tap = t0 + k;
        let w = (1.0 - (src - tap).abs()).max(0.0);
        (tap.clamp(0.0, f64::from(side - 1)) as u32, w)
    })
}

/// The patches of `px` in the tower's order, each `(py, px, channel)` with the channel fastest.
pub fn patches(px: &Pixels, patch: u32, merge: u32) -> Vec<Vec<f32>> {
    let (ph, pw) = (px.rows * BLOCK, px.cols * BLOCK);
    debug_assert_eq!(patch * merge, BLOCK);
    let mut out = Vec::with_capacity((px.rows * px.cols * merge * merge) as usize);
    for by in 0..px.rows {
        for bx in 0..px.cols {
            for my in 0..merge {
                for mx in 0..merge {
                    let mut v = Vec::with_capacity((3 * patch * patch) as usize);
                    for py in 0..patch {
                        for pxx in 0..patch {
                            let y = (by * merge + my) * patch + py;
                            let x = (bx * merge + mx) * patch + pxx;
                            for c in 0..3 {
                                v.push(px.data[((c * ph + y) * pw + x) as usize]);
                            }
                        }
                    }
                    out.push(v);
                }
            }
        }
    }
    out
}

/// `inv_freq[j] = θ^(−2j / (head_dim/2))`, `j < head_dim / 4` (mlx-lm `VisionRotaryEmbedding`).
pub fn rope_inv_freq(head_dim: u32, theta: f64) -> Vec<f64> {
    let dims = head_dim / 2;
    (0..dims / 2)
        .map(|j| 1.0 / theta.powf(f64::from(2 * j) / f64::from(dims)))
        .collect()
}

/// The rotation angle of pair `i` (dims `2i`, `2i+1`) at grid position `(row, col)`: the first `head_dim/4` pairs
/// turn with the column, the rest with the row.
pub fn rope_angle(inv: &[f64], i: usize, row: u32, col: u32) -> f64 {
    let q = inv.len();
    if i < q {
        f64::from(col) * inv[i]
    } else {
        f64::from(row) * inv[i - q]
    }
}

/// The rope's fixed base (mlx-lm `VisionArgs.rope_theta`; not in `config.json`).
pub const ROPE_THETA: f64 = 10_000.0;

fn layer_norm(x: &[f64], w: &[f64], b: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter()
        .zip(w.iter().zip(b))
        .map(|(v, (ww, bb))| (v - mean) * inv * ww + bb)
        .collect()
}

/// `erf` in f64: the Maclaurin series for `|x| ≤ 3`, the continued fraction of `erfc` beyond (both to ~1e-13).
pub fn erf(x: f64) -> f64 {
    let z = x.abs();
    let r = if z <= 3.0 {
        let mut term = z;
        let mut sum = z;
        let z2 = z * z;
        for n in 1..200 {
            term *= -z2 / f64::from(n);
            let t = term / f64::from(2 * n + 1);
            sum += t;
            if t.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    } else {
        let mut t = z;
        for n in (1..=80).rev() {
            t = z + f64::from(n) / 2.0 / t;
        }
        1.0 - (-z * z).exp() / std::f64::consts::PI.sqrt() / t
    };
    r.copysign(x)
}

/// Exact GELU: `x · (1 + erf(x/√2)) / 2`.
pub fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

fn rope(x: &mut [f64], inv: &[f64], row: u32, col: u32) {
    for i in 0..x.len() / 2 {
        let a = rope_angle(inv, i, row, col);
        let (s, c) = a.sin_cos();
        let (x0, x1) = (x[2 * i], x[2 * i + 1]);
        x[2 * i] = x0 * c - x1 * s;
        x[2 * i + 1] = x1 * c + x0 * s;
    }
}

/// The tower on one image, every stage kept.
pub fn forward(cfg: &VisionConfig, w: &TowerW, px: &Pixels) -> TowerTrace {
    let (p, m, g) = (
        cfg.native_patch_size,
        cfg.adapter_merge_size,
        cfg.posemb_grid_size,
    );
    let d = cfg.hidden_size as usize;
    let (gh, gw) = (px.rows * m, px.cols * m);
    let pts: Vec<Vec<f64>> = patches(px, p, m)
        .into_iter()
        .map(|v| v.into_iter().map(f64::from).collect())
        .collect();
    let n = pts.len() as u32;
    let mut tr = TowerTrace::default();
    let mut h = Vec::with_capacity(n as usize + 1);
    h.push(
        w.cls
            .iter()
            .zip(&w.cls_pos)
            .map(|(a, b)| a + b)
            .collect::<Vec<_>>(),
    );
    let mut positions = vec![(0u32, 0u32)];
    for (i, x) in pts.iter().enumerate() {
        let (row, col) = grid_position(i as u32, gw, m);
        positions.push((row + 1, col + 1));
        let mut pos = vec![0f64; d];
        for (rt, rw) in bilinear_taps(row, gh, g) {
            for (ct, cw) in bilinear_taps(col, gw, g) {
                let e = w.pos.row((rt * g + ct) as usize);
                for (o, v) in pos.iter_mut().zip(e) {
                    *o += rw * cw * v;
                }
            }
        }
        let e = w.patch.apply(x);
        h.push(e.iter().zip(&pos).map(|(a, b)| a + b).collect());
        tr.pos.push(pos);
    }
    tr.patches = pts;
    tr.embed = h.clone();
    let eps = f64::from(cfg.layer_norm_eps);
    let mut h: Vec<Vec<f64>> = h
        .iter()
        .map(|x| layer_norm(x, &w.ln_pre.0, &w.ln_pre.1, eps))
        .collect();
    tr.ln_pre = h.clone();
    let heads = cfg.num_attention_heads as usize;
    let hd = d / heads;
    let inv = rope_inv_freq(hd as u32, ROPE_THETA);
    let scale = 1.0 / (hd as f64).sqrt();
    for lw in &w.layers {
        let x: Vec<Vec<f64>> = h
            .iter()
            .map(|r| layer_norm(r, &lw.ln1.0, &lw.ln1.1, eps))
            .collect();
        let mut q: Vec<Vec<f64>> = x.iter().map(|r| lw.q.apply(r)).collect();
        let mut k: Vec<Vec<f64>> = x.iter().map(|r| lw.k.apply(r)).collect();
        let v: Vec<Vec<f64>> = x.iter().map(|r| lw.v.apply(r)).collect();
        for (r, &(row, col)) in positions.iter().enumerate() {
            for hh in 0..heads {
                rope(&mut q[r][hh * hd..(hh + 1) * hd], &inv, row, col);
                rope(&mut k[r][hh * hd..(hh + 1) * hd], &inv, row, col);
            }
        }
        let rows = h.len();
        for r in 0..rows {
            let mut att = vec![0f64; d];
            for hh in 0..heads {
                let qs = &q[r][hh * hd..(hh + 1) * hd];
                let s: Vec<f64> = (0..rows)
                    .map(|j| dot(qs, &k[j][hh * hd..(hh + 1) * hd]) * scale)
                    .collect();
                let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = s.iter().map(|v| (v - mx).exp()).collect();
                let sum: f64 = e.iter().sum();
                for (j, ej) in e.iter().enumerate() {
                    for t in 0..hd {
                        att[hh * hd + t] += ej / sum * v[j][hh * hd + t];
                    }
                }
            }
            let a = lw.o.apply(&att);
            for t in 0..d {
                h[r][t] += lw.ls1[t] * a[t];
            }
        }
        for r in h.iter_mut() {
            let x = layer_norm(r, &lw.ln2.0, &lw.ln2.1, eps);
            let mid: Vec<f64> = lw.fc1.apply(&x).into_iter().map(gelu).collect();
            let y = lw.fc2.apply(&mid);
            for t in 0..d {
                r[t] += lw.ls2[t] * y[t];
            }
        }
        tr.layers.push(h.clone());
    }
    let per = (m * m) as usize;
    for tok in 0..(px.rows * px.cols) as usize {
        let merged: Vec<f64> = (0..per)
            .flat_map(|j| h[1 + tok * per + j].clone())
            .collect();
        let a = w.proj_in.apply(&merged);
        let mid: Vec<f64> = a.iter().map(|&v| gelu(v)).collect();
        tr.proj_in.push(a);
        tr.rows.push(w.proj_out.apply(&mid));
    }
    tr
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erf_values() {
        for (x, want) in [
            (0.0, 0.0),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (-2.5, -0.999_593_047_982_555),
            (3.0, 0.999_977_909_503_001_4),
            (3.5, 0.999_999_256_901_627_7),
        ] {
            assert!(
                (erf(x) - want).abs() < 1e-13,
                "erf({x}) = {} want {want}",
                erf(x)
            );
        }
        // erfc(4) through the fraction.
        assert!(((1.0 - erf(4.0)) / 1.541_725_790_028_002e-8 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn grid_positions_follow_blocks() {
        // A 2 × 3 block image: patch grid 4 × 6; patch 4 is block (0, 1)'s first patch.
        let got: Vec<_> = (0..8).map(|i| grid_position(i, 6, 2)).collect();
        assert_eq!(
            got,
            [
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1),
                (0, 2),
                (0, 3),
                (1, 2),
                (1, 3)
            ]
        );
        assert_eq!(grid_position(23, 6, 2), (3, 5));
    }

    #[test]
    fn taps_at_the_edges() {
        // Upsampling 4 → 2: index 0 sits at -0.25 → both taps clip to 0.
        let t = bilinear_taps(0, 4, 2);
        assert_eq!(t[0].0, 0);
        assert_eq!(t[1].0, 0);
        assert!((t[0].1 + t[1].1 - 1.0).abs() < 1e-15);
    }
}
