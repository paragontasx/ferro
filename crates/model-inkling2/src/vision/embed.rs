//! Patch order and the embeddings on the GPU: the host cuts a row tile of patches out of the
//! pixels (merge blocks in raster order, then the 4 patches of a block, each `(py, px, channel)` with the channel
//! fastest), the plain BF16 patch embedding (`1200 → hidden`, `ops::matmul`, FP32 sums) turns it into rows, and
//! `iv_embed` adds the bilinear position term and writes them into the tower state, with the class row first.

use gpu_rt::{Arg, Backend, Elem, View};

use super::preprocess::{BLOCK, Pixels};
use crate::gpu::{K, Kit, Result, count, exact, shape};

const EMBED: K = K {
    name: "iv_embed",
    header: "",
    body: include_str!("../../msl/iv_embed.metal"),
    inputs: &[
        "pe", "pos", "cls", "cls_pos", "i0", "with_cls", "n", "d", "gh", "gw", "merge", "side",
    ],
    outputs: &["h"],
};

/// Patches `first..first + n` of `px` in the tower's order into `out` (`[n][3·patch²]`).
pub fn patch_tile(px: &Pixels, patch: u32, merge: u32, first: u32, n: u32, out: &mut [f32]) {
    let pw = (px.cols * BLOCK) as usize;
    let ph = (px.rows * BLOCK) as usize;
    let per = merge * merge;
    let blocks_w = px.cols;
    let width = (3 * patch * patch) as usize;
    for k in 0..n {
        let i = first + k;
        let (block, inner) = (i / per, i % per);
        let (by, bx) = (block / blocks_w, block % blocks_w);
        let (my, mx) = (inner / merge, inner % merge);
        let dst = &mut out[k as usize * width..(k as usize + 1) * width];
        let mut o = 0;
        for py in 0..patch {
            let y = ((by * merge + my) * patch + py) as usize;
            for pxx in 0..patch {
                let x = ((bx * merge + mx) * patch + pxx) as usize;
                for c in 0..3 {
                    dst[o] = px.data[(c * ph + y) * pw + x];
                    o += 1;
                }
            }
        }
    }
}

/// The embedding of one patch tile into `h` F32 (`h` starts at the tile's first tower row): `pe` `[n][D]` F32 holds the
/// patch embeddings of patches `i0..i0 + n`; when `i0 == 0` the class row is written first, so `h` covers `n + 1` rows,
/// else `n`. `pos` `[side²][D]`, `cls`, `cls_pos` `[D]`, any float types. `grid` = patch grid (rows, cols).
#[allow(clippy::too_many_arguments)]
pub fn embed<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    pe: &View<B>,
    pos: &View<B>,
    cls: &View<B>,
    cls_pos: &View<B>,
    i0: u32,
    n: u32,
    d: u32,
    grid: (u32, u32),
    merge: u32,
    side: u32,
    h: &View<B>,
) -> Result<()> {
    if n == 0 || d == 0 || merge == 0 || side == 0 || !grid.1.is_multiple_of(merge) {
        return Err(shape(format!(
            "embed of {n} patches, D {d}, grid {grid:?}, merge {merge}"
        )));
    }
    exact("pe", pe, Elem::F32, u64::from(n) * u64::from(d))?;
    let with_cls = u32::from(i0 == 0);
    let rows = u64::from(n) + u64::from(with_cls);
    exact("h", h, Elem::F32, rows * u64::from(d))?;
    let threads = count("embed", rows * u64::from(d))?;
    EMBED.run(
        kit,
        batch,
        &[],
        &[
            Arg::Buf(pe),
            Arg::Buf(pos),
            Arg::Buf(cls),
            Arg::Buf(cls_pos),
            Arg::scalar_u32(i0),
            Arg::scalar_u32(with_cls),
            Arg::scalar_u32(n),
            Arg::scalar_u32(d),
            Arg::scalar_u32(grid.0),
            Arg::scalar_u32(grid.1),
            Arg::scalar_u32(merge),
            Arg::scalar_u32(side),
        ],
        &[h],
        [threads, 1, 1],
        [256, 1, 1],
    )
}
