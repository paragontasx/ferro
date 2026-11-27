//! FP64 building blocks of the twin. Rows are `Vec<f64>`; a matrix is row-major `[out][in]`.

/// A row-major matrix `[rows][cols]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Mat {
    pub fn row(&self, r: usize) -> &[f64] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// `self · x`.
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        debug_assert_eq!(x.len(), self.cols);
        (0..self.rows).map(|r| dot(self.row(r), x)).collect()
    }

    /// `self · x` for each row of `xs`.
    pub fn apply_rows(&self, xs: &[Vec<f64>]) -> Vec<Vec<f64>> {
        xs.iter().map(|x| self.apply(x)).collect()
    }
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

/// `tanh(v / cap) · cap`.
pub fn softcap(v: f64, cap: f64) -> f64 {
    (v / cap).tanh() * cap
}

/// RMS norm without a weight.
pub fn rms(x: &[f64], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().map(|v| v * inv).collect()
}

/// RMS norm with a weight.
pub fn rms_w(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    rms(x, eps).iter().zip(w).map(|(a, b)| a * b).collect()
}

/// Softmax of `x` (max subtracted).
pub fn softmax(x: &[f64]) -> Vec<f64> {
    let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

/// `clip_s(v, s, t)` of §5.4 on one head: `u = v·s; u · min(t / (‖u‖ + 1e-6), 1)`. `scale` `None` is the unscaled clip.
pub fn l2_clip(v: &[f64], scale: Option<&[f64]>, t: f64) -> Vec<f64> {
    let u: Vec<f64> = match scale {
        Some(s) => v.iter().zip(s).map(|(a, b)| a * b).collect(),
        None => v.to_vec(),
    };
    let n = u.iter().map(|a| a * a).sum::<f64>().sqrt();
    let f = (t / (n + 1e-6)).min(1.0);
    u.iter().map(|a| a * f).collect()
}

/// Depth attention (§5.2 `depth`): over `blocks ++ [partial]`, one output row per query; scale `D^-½`.
pub fn depth(blocks: &[&[f64]], partial: &[f64], queries: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let d = partial.len();
    let scale = 1.0 / (d as f64).sqrt();
    let rows: Vec<&[f64]> = blocks
        .iter()
        .copied()
        .chain(std::iter::once(partial))
        .collect();
    queries
        .iter()
        .map(|q| {
            let w = softmax(&rows.iter().map(|r| dot(r, q) * scale).collect::<Vec<_>>());
            let mut o = vec![0.0; d];
            for (wi, r) in w.iter().zip(&rows) {
                for (oo, rv) in o.iter_mut().zip(r.iter()) {
                    *oo += wi * rv;
                }
            }
            o
        })
        .collect()
}

pub fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}
