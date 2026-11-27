//! The merger: drop the class row, take each block's 4 patch rows as one
//! `4·hidden` row (they are adjacent in the tower's order, so this is a view, not a copy), `proj_in` → exact GELU →
//! `proj_out` → one text-width row per image token. Also the bias-and-activation kernel the MLP shares.

use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};

use crate::gpu::{K, Kit, Result, count, exact, float, shape, ty};

const BIAS_ACT: K = K {
    name: "iv_bias_act",
    header: "",
    body: include_str!("../../msl/iv_bias_act.metal"),
    inputs: &["y", "bias", "count", "N"],
    outputs: &["out"],
};

/// `out [rows][n] = act(y + bias)`: `y` F32, `bias` `[n]` any float or none, `gelu` the exact GELU or identity; `out`
/// any float type (may be `y` itself).
#[allow(clippy::too_many_arguments)]
pub fn bias_act<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    y: &View<B>,
    bias: Option<&View<B>>,
    gelu: bool,
    rows: u32,
    n: u32,
    out: &View<B>,
) -> Result<()> {
    if rows == 0 || n == 0 {
        return Err(shape(format!("bias/act of {rows} x {n}")));
    }
    let len = u64::from(rows) * u64::from(n);
    exact("y", y, Elem::F32, len)?;
    let oe = float("out", out, len)?;
    if let Some(b) = bias {
        float("bias", b, u64::from(n))?;
    }
    let threads = count("bias/act", len)?;
    BIAS_ACT.run(
        kit,
        batch,
        &[
            ("OutT", ty(oe)),
            ("HAS_B", TemplateValue::Bool(bias.is_some())),
            ("GELU", TemplateValue::Bool(gelu)),
        ],
        &[
            Arg::Buf(y),
            Arg::Buf(bias.unwrap_or(y)),
            Arg::scalar_u32(threads),
            Arg::scalar_u32(n),
        ],
        &[out],
        [threads, 1, 1],
        [256, 1, 1],
    )
}
