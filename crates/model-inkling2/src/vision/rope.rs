//! The 2-D rotary embedding of the tower: adjacent pairs turn,
//! the first quarter of a head's pairs by the column, the rest by the row; the class row at (0, 0), patch rows at
//! (grid row + 1, grid col + 1). `iv_bias_rope` adds a projection's bias first, so q and k each take one launch after
//! their linear; v takes the same kernel without the rotation.

use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};

use crate::gpu::{K, Kit, Result, count, exact, float, int, shape, ty};

const BIAS_ROPE: K = K {
    name: "iv_bias_rope",
    header: "",
    body: include_str!("../../msl/iv_bias_rope.metal"),
    inputs: &[
        "y", "bias", "inv_freq", "rows", "heads", "row0", "gw", "merge",
    ],
    outputs: &["out"],
};

/// `inv_freq[j] = 1 / θ^(2j / (head_dim/2))` rounded once to F32, `j < head_dim / 4`.
pub fn inv_freq(head_dim: u32, theta: f64) -> Vec<f32> {
    super::twin::rope_inv_freq(head_dim, theta)
        .into_iter()
        .map(|v| v as f32)
        .collect()
}

/// Where the rotation is taken: the tile's first tower row and the patch grid's width and merge.
#[derive(Clone, Copy, Debug)]
pub struct RopeAt {
    pub row0: u32,
    pub grid_w: u32,
    pub merge: u32,
}

/// `out [rows][heads·hd] = rope(y + bias)`: `y` F32, `bias` `[heads·hd]` any float or none, `inv` F32 `[hd/4]` or none
/// (no rotation), `out` F32 / BF16 / F16.
#[allow(clippy::too_many_arguments)]
pub fn bias_rope<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    y: &View<B>,
    bias: Option<&View<B>>,
    rope: Option<(&View<B>, RopeAt)>,
    rows: u32,
    heads: u32,
    hd: u32,
    out: &View<B>,
) -> Result<()> {
    if rows == 0 || heads == 0 || hd == 0 || !hd.is_multiple_of(4) {
        return Err(shape(format!(
            "bias/rope of {rows} rows, {heads} heads x {hd}"
        )));
    }
    let w = u64::from(heads) * u64::from(hd);
    let n = u64::from(rows) * w;
    exact("y", y, Elem::F32, n)?;
    let oe = float("out", out, n)?;
    if let Some(b) = bias {
        float("bias", b, w)?;
    }
    let (inv, at) = match rope {
        Some((inv, at)) => {
            exact("inv_freq", inv, Elem::F32, u64::from(hd / 4))?;
            if at.merge == 0 || !at.grid_w.is_multiple_of(at.merge) {
                return Err(shape(format!(
                    "rope on grid width {} merge {}",
                    at.grid_w, at.merge
                )));
            }
            (inv, at)
        }
        None => (
            y,
            RopeAt {
                row0: 0,
                grid_w: 1,
                merge: 1,
            },
        ),
    };
    let threads = count("bias/rope", n / 2)?;
    BIAS_ROPE.run(
        kit,
        batch,
        &[
            ("OutT", ty(oe)),
            ("HD", int(hd)),
            ("HAS_B", TemplateValue::Bool(bias.is_some())),
            ("ROPE", TemplateValue::Bool(rope.is_some())),
        ],
        &[
            Arg::Buf(y),
            Arg::Buf(bias.unwrap_or(y)),
            Arg::Buf(inv),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(heads),
            Arg::scalar_u32(at.row0),
            Arg::scalar_u32(at.grid_w),
            Arg::scalar_u32(at.merge),
        ],
        &[out],
        [threads, 1, 1],
        [256, 1, 1],
    )
}
